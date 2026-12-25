//! How busy the card is kept, for the frame-rate line, and how far the
//! title's presents run ahead of the picture.
//!
//! The clock keeps six sums of microseconds ([`Span`]), read and zeroed by
//! [`card_clock_line`]. They come from three places:
//!
//! - the thread that holds the submission lock says when it works and when
//!   it stands waiting for the card ([`working`], [`stood`]);
//! - every send of lists to a host queue is followed by a signal on a fence
//!   the clock owns for that queue ([`CardClock::sent`]); a watcher thread
//!   per queue waits for the newest such signal and marks the queue idle
//!   when the card reaches it with nothing newer behind;
//! - every wait a host queue is told to make for the other is handed to a
//!   second watcher per queue ([`CardClock::wait_put`]), which times how
//!   long the queue stands at it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Device, ID3D12Fence};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use super::now_us;

/// The clock's sums, by their slot in [`SPANS`].
#[derive(Clone, Copy)]
enum Span {
    /// Neither host queue had anything of ours queued.
    Idle = 0,
    /// Of `Idle`, while the submitting thread was working: the card idle
    /// because we were still preparing or copying back.
    IdleBehind = 1,
    /// The submitting thread stood waiting for the card.
    Stood = 2,
    /// Both host queues had work and neither stood at a wait for the other.
    Overlap = 3,
    /// The graphics queue stood at a wait for the compute queue; the
    /// compute queue's slot follows.
    HeldGraphics = 4,
}

static SPANS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Monotonic cumulative GPU idle microseconds for lock-free per-frame Chronos sampling
/// (never reset by [`say_card_clock`]).
static TOTAL_IDLE_US: AtomicU64 = AtomicU64::new(0);
/// Monotonic count of GPU queue sends observed by [`CardClock`].
static TOTAL_SIGNALS: AtomicU64 = AtomicU64::new(0);

fn add_span(slot: usize, us: u64) {
    SPANS[slot].fetch_add(us, Ordering::Relaxed);
    if slot == Span::Idle as usize {
        TOTAL_IDLE_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Non-destructive monotonic total microseconds neither host queue had work queued.
#[inline]
pub(super) fn total_idle_us() -> u64 {
    TOTAL_IDLE_US.load(Ordering::Relaxed)
}

/// Whether `CardClock` has observed at least one GPU submission in this process.
#[inline]
pub(super) fn has_observed_gpu_work() -> bool {
    TOTAL_SIGNALS.load(Ordering::Relaxed) > 0
}

/// Adds the time from `start` until now to `span`.
fn close_span(span: Span, start: Instant) {
    add_span(span as usize, micros(start.elapsed()));
}

fn micros(d: Duration) -> u64 {
    d.as_micros() as u64
}

/// The submitting thread's working time: microseconds banked so far, and
/// the start of the stretch under way as [`now_us`] plus one (so that 0
/// can mean "not working").
static BANKED_US: AtomicU64 = AtomicU64::new(0);
static WORKING_FROM: AtomicU64 = AtomicU64::new(0);

/// The thread that holds the submission lock starts (`on`) or stops
/// working. Returns whether it was working before this call, so a caller
/// that pauses the meter can put it back as it found it.
pub(super) fn submitter_working(on: bool) -> bool {
    let stamp = now_us() + 1;
    let began = WORKING_FROM.swap(if on { stamp } else { 0 }, Ordering::Relaxed);
    let was = began != 0;
    if was {
        BANKED_US.fetch_add(stamp.saturating_sub(began), Ordering::Relaxed);
    }
    was
}

/// The submitting thread's working time so far, the stretch under way
/// included.
pub(super) fn submitter_worked_us() -> u64 {
    let running = match WORKING_FROM.load(Ordering::Relaxed) {
        0 => 0,
        began => (now_us() + 1).saturating_sub(began),
    };
    BANKED_US.load(Ordering::Relaxed) + running
}

/// The thread that holds the submission lock waited for the card from
/// `start` until now.
pub(super) fn submitter_stood(start: Instant) {
    close_span(Span::Stood, start);
}

/// One host queue as the clock sees it.
#[derive(Default)]
struct Lane {
    /// Signals put on the clock's fence for this queue so far.
    signals: u64,
    /// Since when the card has run everything sent to this queue; `None`
    /// while some of it has not run.
    idle_from: Option<Instant>,
    /// Waits for the other queue told to this one and not yet timed, oldest
    /// first: how many signals preceded the wait, and the value of the
    /// other queue's host fence it waits for.
    waits: VecDeque<(u64, u64)>,
    /// Since when the queue stands at a wait for the other: what preceded
    /// the wait has run, the other has not reached its value.
    held_from: Option<Instant>,
}

impl Lane {
    fn running(&self) -> bool {
        self.idle_from.is_none() && self.held_from.is_none()
    }
}

/// Everything the clock's threads and the senders share, under one lock.
struct Ledger {
    lanes: [Lane; 2],
    /// While both lanes are idle: since when, and [`worked`] at that time.
    all_idle: Option<(Instant, u64)>,
    /// While both lanes are running: since when.
    overlap_from: Option<Instant>,
}

impl Ledger {
    /// Both lanes start idle at `start`: nothing has been sent yet.
    fn new(start: Instant) -> Self {
        let lane = || Lane {
            idle_from: Some(start),
            ..Lane::default()
        };
        Self {
            lanes: [lane(), lane()],
            all_idle: None,
            overlap_from: None,
        }
    }

    /// Called after a lane's idle or held mark moved: opens the overlap
    /// stretch when both lanes run, closes and counts it otherwise.
    fn settle_overlap(&mut self) {
        if self.lanes.iter().all(Lane::running) {
            if self.overlap_from.is_none() {
                self.overlap_from = Some(Instant::now());
            }
        } else if let Some(start) = self.overlap_from.take() {
            close_span(Span::Overlap, start);
        }
    }
}

/// The fences, shared ledger and wake-ups the clock works with.
pub(super) struct CardClock {
    /// The clock's own fence per host queue, signalled after each send.
    marks: [ID3D12Fence; 2],
    /// The host's fence per host queue (`Host::fences`); a queue's wait for
    /// the other names the other's.
    host_fences: [ID3D12Fence; 2],
    ledger: Mutex<Ledger>,
    /// Per queue: a signal went on its mark.
    signalled: [Condvar; 2],
    /// Per queue: it was told to wait for the other.
    waits_put: [Condvar; 2],
}

// SAFETY: D3D12 fences are free-threaded; the rest sits behind the lock.
unsafe impl Send for CardClock {}
// SAFETY: as for `Send`.
unsafe impl Sync for CardClock {}

impl CardClock {
    /// The clock, made with two fences of `device` at the first call and
    /// its four threads started then. `None` for good if a fence could not
    /// be made.
    pub(super) fn get(
        device: &ID3D12Device,
        host_fences: &[ID3D12Fence; 2],
    ) -> Option<&'static Self> {
        static ONE: OnceLock<Option<CardClock>> = OnceLock::new();
        static THREADS: std::sync::Once = std::sync::Once::new();
        let made = ONE.get_or_init(|| {
            let start = Instant::now();
            // SAFETY: two new fences of our own device.
            let mark =
                || unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
            let marks = [mark()?, mark()?];
            Some(CardClock {
                marks,
                host_fences: host_fences.clone(),
                ledger: Mutex::new(Ledger::new(start)),
                signalled: [Condvar::new(), Condvar::new()],
                waits_put: [Condvar::new(), Condvar::new()],
            })
        });
        let clock: &'static CardClock = made.as_ref()?;
        THREADS.call_once(|| clock.start_watchers());
        Some(clock)
    }

    fn start_watchers(&'static self) {
        let lanes = [crate::queues::MAIN, crate::queues::COMPUTE];
        for lane in lanes {
            let queue_name = crate::queues::name(lane);
            let idle = std::thread::Builder::new()
                .name(format!("card-clock-idle-{queue_name}"))
                .spawn(move || self.watch_idle(lane));
            if let Err(e) = idle {
                tracing::warn!(error = %e, "card's clock: the idle watcher did not start; idle times stay 0");
            }
            let held = std::thread::Builder::new()
                .name(format!("card-clock-held-{queue_name}"))
                .spawn(move || self.watch_held(lane));
            if let Err(e) = held {
                tracing::warn!(error = %e, "card's clock: the held watcher did not start; held times stay 0");
            }
        }
    }

    fn ledger(&self) -> MutexGuard<'_, Ledger> {
        self.ledger.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lists of ours just went to host queue `queue`. `signal` puts the
    /// mark's next value on that queue; it runs under the clock's lock, so
    /// marks reach the queue in the order of their values. If the queue was
    /// idle its idle stretch ends here, and with it the card's if the other
    /// queue was idle too.
    pub(super) fn sent(&self, queue: usize, signal: impl FnOnce(&ID3D12Fence, u64)) {
        let mut ledger = self.ledger();
        let lane = &mut ledger.lanes[queue];
        lane.signals += 1;
        TOTAL_SIGNALS.fetch_add(1, Ordering::Relaxed);
        signal(&self.marks[queue], lane.signals);
        if lane.idle_from.take().is_some() {
            if let Some((start, worked_at_start)) = ledger.all_idle.take() {
                close_span(Span::Idle, start);
                add_span(
                    Span::IdleBehind as usize,
                    submitter_worked_us().saturating_sub(worked_at_start),
                );
            }
            ledger.settle_overlap();
        }
        drop(ledger);
        self.signalled[queue].notify_one();
    }

    /// Host queue `queue` was told to wait until the other queue's host
    /// fence reaches `value`: it will stand at the wait once what was sent
    /// to it so far has run.
    pub(super) fn wait_put(&self, queue: usize, value: u64) {
        let mut ledger = self.ledger();
        let lane = &mut ledger.lanes[queue];
        let preceding = lane.signals;
        lane.waits.push_back((preceding, value));
        drop(ledger);
        self.waits_put[queue].notify_one();
    }

    /// Watcher for `queue`'s idle time: waits for the newest mark sent and,
    /// if nothing newer went to the queue meanwhile, marks it idle from
    /// then on.
    fn watch_idle(&'static self, queue: usize) {
        // SAFETY: an unnamed auto-reset event of our own.
        let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
            return;
        };
        let partner = crate::queues::other(queue);
        let mut reached = 0;
        loop {
            let newest = {
                let mut ledger = self.ledger();
                let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                while ledger.lanes[queue].signals == reached {
                    ledger = self.signalled[queue]
                        .wait(ledger)
                        .unwrap_or_else(|e| e.into_inner());
                }
                ledger.lanes[queue].signals
            };
            // SAFETY: the clock's own fence and this thread's event.
            unsafe {
                if self.marks[queue]
                    .SetEventOnCompletion(newest, event)
                    .is_ok()
                {
                    WaitForSingleObject(event, INFINITE);
                }
            }
            reached = newest;
            let mut ledger = self.ledger();
            let lane = &mut ledger.lanes[queue];
            if lane.signals != newest || lane.idle_from.is_some() {
                continue;
            }
            let at = Instant::now();
            lane.idle_from = Some(at);
            ledger.settle_overlap();
            if ledger.lanes[partner].idle_from.is_some() {
                ledger.all_idle = Some((at, submitter_worked_us()));
            }
        }
    }

    /// Watcher for the time `queue` stands at waits for the other queue:
    /// takes the waits in the order they were put, and times each from when
    /// what preceded it has run until the other queue reaches its value.
    fn watch_held(&'static self, queue: usize) {
        // SAFETY: an unnamed auto-reset event of our own.
        let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
            return;
        };
        let wait_for = |fence: &ID3D12Fence, value: u64| {
            // SAFETY: plain fence calls with this thread's event.
            unsafe {
                if fence.GetCompletedValue() < value
                    && fence.SetEventOnCompletion(value, event).is_ok()
                {
                    WaitForSingleObject(event, INFINITE);
                }
            }
        };
        let other_fence = &self.host_fences[crate::queues::other(queue)];
        loop {
            let (preceding, value) = {
                let mut ledger = self.ledger();
                let _idle = crate::stall::doing(crate::stall::Doing::Idle, 0);
                loop {
                    match ledger.lanes[queue].waits.pop_front() {
                        Some(next) => break next,
                        None => {
                            ledger = self.waits_put[queue]
                                .wait(ledger)
                                .unwrap_or_else(|e| e.into_inner())
                        }
                    }
                }
            };
            wait_for(&self.marks[queue], preceding);
            // SAFETY: a plain fence query.
            if unsafe { other_fence.GetCompletedValue() } >= value {
                // The other queue was there first: the wait cost nothing.
                continue;
            }
            {
                let mut ledger = self.ledger();
                ledger.lanes[queue].held_from = Some(Instant::now());
                ledger.settle_overlap();
            }
            wait_for(other_fence, value);
            let mut ledger = self.ledger();
            if let Some(start) = ledger.lanes[queue].held_from.take() {
                add_span(Span::HeldGraphics as usize + queue, micros(start.elapsed()));
            }
            ledger.settle_overlap();
        }
    }
}

/// The presents sent ahead since the last frame-rate line: how many earlier
/// ones were still unfinished at each, how long the swap chain's `Present`
/// call took, and how long after it the present's own flight landed (the
/// frame copied to the back buffer). Says how far the title's frames run
/// ahead of the picture.
struct AheadLog {
    /// Presents in flight: the submission each flew as, and when its
    /// `Present` came back.
    in_flight: VecDeque<(u64, Instant)>,
    sent: u64,
    /// Earlier presents unfinished at each present.
    earlier: Tally,
    /// `Present` call, microseconds.
    call_us: Tally,
    /// From `Present` returning to the flight landing, microseconds.
    landing_us: Tally,
}

/// A count, a sum and the largest value added.
#[derive(Default, Clone, Copy)]
struct Tally {
    n: u64,
    sum: u64,
    peak: u64,
}

impl Tally {
    fn add(&mut self, v: u64) {
        self.n += 1;
        self.sum += v;
        self.peak = self.peak.max(v);
    }
}

static AHEAD: Mutex<Option<AheadLog>> = Mutex::new(None);

fn ahead_log() -> MutexGuard<'static, Option<AheadLog>> {
    AHEAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A present went ahead as submission `flown`, with `earlier` presents not
/// yet finished, and its `Present` call took `call`.
pub(super) fn note_present_sent(flown: u64, earlier: u64, call: Duration) {
    let mut guard = ahead_log();
    let log = guard.get_or_insert_with(|| AheadLog {
        in_flight: VecDeque::new(),
        sent: 0,
        earlier: Tally::default(),
        call_us: Tally::default(),
        landing_us: Tally::default(),
    });
    log.sent += 1;
    log.earlier.add(earlier);
    log.call_us.add(micros(call));
    log.in_flight.push_back((flown, Instant::now()));
}

/// Every submission up to `last` has landed: so have the presents that
/// flew with them.
pub(super) fn note_presents_landed(last: u64) {
    let mut guard = ahead_log();
    let Some(log) = guard.as_mut() else {
        return;
    };
    loop {
        match log.in_flight.front() {
            Some(&(flown, returned)) if flown <= last => {
                log.in_flight.pop_front();
                log.landing_us.add(micros(returned.elapsed()));
            }
            _ => break,
        }
    }
}

/// The frame-rate line's sentence on [`AheadLog`], which then starts over
/// (the presents still in flight stay).
pub(super) fn say_presents_ahead() {
    let mut guard = ahead_log();
    let Some(log) = guard.as_mut().filter(|log| log.sent != 0) else {
        return;
    };
    let presents = log.sent as f64;
    let land = log.landing_us;
    let land_mean_ms = if land.n == 0 {
        0.0
    } else {
        land.sum as f64 / land.n as f64 / 1000.0
    };
    tracing::debug!(
        "presents sent ahead: {} since the last line; earlier presents still unfinished at each: {:.2} on \
         average, {} at most; the swap chain's Present call {:.2} ms on average, {:.1} ms the longest; from that \
         call to the present's flight landing {:.1} ms on average, {:.1} ms the longest ({} landed)",
        log.sent,
        log.earlier.sum as f64 / presents,
        log.earlier.peak,
        log.call_us.sum as f64 / presents / 1000.0,
        log.call_us.peak as f64 / 1000.0,
        land_mean_ms,
        land.peak as f64 / 1000.0,
        land.n,
    );
    log.sent = 0;
    log.earlier = Tally::default();
    log.call_us = Tally::default();
    log.landing_us = Tally::default();
}

/// The frame-rate line's sentence on the clock: each sum per frame, `ms`
/// being a frame's time; the sums start over. Returns the card's busy
/// share by this count, in percent.
pub(super) fn say_card_clock(frames: f64, ms: f64) -> f64 {
    let per_frame = |slot: &AtomicU64| slot.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames;
    let [
        idle,
        idle_behind,
        stood_ms,
        overlap,
        held_graphics,
        held_compute,
    ] = SPANS.each_ref().map(per_frame);
    let share = if ms > 0.0 {
        ((1.0 - idle / ms) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    crate::hud_telemetry::publish_card_clock(idle, held_graphics, (ms - idle).max(0.0));
    tracing::debug!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {share:.0}% busy by this \
         count), {idle_behind:.1} ms of that while the submitting thread was working (the card idle behind us), the \
         rest while the title had not submitted; the submitting thread stood waiting for the card {stood_ms:.1} ms; \
         both host queues had something of ours to run, neither standing at a wait for the other, {overlap:.1} ms; \
         standing at a wait for the other queue: the graphics queue {held_graphics:.1} ms, the compute queue \
         {held_compute:.1} ms"
    );
    share
}

#[cfg(test)]
pub(super) mod test_access {
    //! What the pins in `card_clock_tests.rs` read and set.
    use super::*;

    /// Presents, earlier unfinished (sum, most), call µs (sum, most),
    /// landings, still in flight; `None` before the first present.
    pub(in crate::host) type PresentsView = (u64, (u64, u64), (u64, u64), u64, usize);

    pub(in crate::host) fn presents_view() -> Option<PresentsView> {
        ahead_log().as_ref().map(|log| {
            (
                log.sent,
                (log.earlier.sum, log.earlier.peak),
                (log.call_us.sum, log.call_us.peak),
                log.landing_us.n,
                log.in_flight.len(),
            )
        })
    }

    pub(in crate::host) fn presents_forget() {
        *ahead_log() = None;
    }

    pub(in crate::host) fn landed_most_us() -> (u64, u64) {
        let guard = ahead_log();
        let land = guard.as_ref().map(|log| log.landing_us).unwrap_or_default();
        (land.sum, land.peak)
    }

    pub(in crate::host) fn clock_counter(i: usize) -> u64 {
        SPANS[i].load(Ordering::Relaxed)
    }

    pub(in crate::host) fn clock_counter_set(i: usize, v: u64) {
        SPANS[i].store(v, Ordering::Relaxed);
    }

    /// Runs the overlap rule on a ledger whose lanes are idle or held as
    /// given and whose overlap stretch runs or not (marks 3 ms old);
    /// returns whether a stretch runs afterwards.
    pub(in crate::host) fn both_after(idle: [bool; 2], held: [bool; 2], running: bool) -> bool {
        let start = Instant::now() - Duration::from_millis(3);
        let mut ledger = Ledger::new(start);
        for (q, lane) in ledger.lanes.iter_mut().enumerate() {
            lane.idle_from = idle[q].then_some(start);
            lane.held_from = held[q].then_some(start);
        }
        ledger.overlap_from = running.then_some(start);
        ledger.settle_overlap();
        ledger.overlap_from.is_some()
    }
}
