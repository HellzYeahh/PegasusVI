//! The threads behind the line of flights, and the calls by which a queue
//! or the title meets it.
//!
//! Three threads, started once ([`late_threads`]) in this order:
//! - the helper, which looks at what queues hold once something was
//!   settled outside a queue's own calls (it takes locks a waiter may hold);
//! - the lander, which resets landed flights' host lists and keeps them for
//!   reuse;
//! - the relay, which lands flights in line order once the card has run
//!   them (`Host::relay_land`).
//!
//! None of them takes the submission lock, so a thread holding it may wait
//! for them ([`relay_wait`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};
use windows::Win32::System::Threading::CreateEventW;

use super::card_clock::{submitter_stood, submitter_working};
use super::{
    COPY_BACK, Declared, FINISHED, LATE_STATS, LATE_WAITED, LINE_LANDED, LINE_MOVED, Late, Line,
    Prelude, RELAY_MOVED, RELAY_STATS, SUBMISSION_US, WHY_FENCE, WHY_SYNC, WHY_VALUE,
    end_on_gpu_failure, host, line, mark_frame_thread, merge_spans, sending_ahead, touches,
    wait_card,
};
#[cfg(feature = "diagnostics")]
use crate::copystat;
use crate::queue::{PassReleaser, Written, release_held};
use crate::queues;
use crate::shadow::{self, Shadow};
use crate::stall::{Doing, doing};
use crate::submitzones::{Kind, Place, enter, within};

/// A fence signal on a queue while sending ahead: queued behind the
/// flights in the air (or a settle under way) and set when they land.
/// Returns whether it was queued; if not, the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !sending_ahead() {
        return false;
    }
    let mut held = line();
    let nothing_ahead = held.line.is_empty() && !held.settling;
    if nothing_ahead {
        return false;
    }
    held.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(held);
    // A signal behind a settle under way has no flight of its own to wake
    // the helper with.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// How a write in the line answers a value wait.
enum Answer {
    /// Not at the waited bytes.
    Apart,
    /// It writes a value there the wait accepts: per host queue, the fence
    /// value the waiting work goes behind.
    Meets([u64; 2]),
    /// It writes a value there the wait does not accept.
    Refuses,
    /// It writes there in a way this cannot judge.
    Unknown,
}

/// Judges one write of `bytes` bytes at `at` against `wait`, which reads
/// `[address, address + len)`. `by` is the flight holding the write, if it
/// is still in the air: its queue, its fence value and the mark behind the
/// list ending at the write (0: none).
fn judge(
    wait: &crate::list::ValueWait,
    (address, len): (usize, usize),
    by: Option<(usize, u64, u64)>,
    (at, what, bytes): (usize, Written, usize),
) -> Answer {
    let end = address + len;
    if at >= end || address >= at + bytes {
        return Answer::Apart;
    }
    let Written::Value(value) = what else {
        return Answer::Unknown;
    };
    if at != address || bytes < len {
        return Answer::Unknown;
    }
    // The same test as for the word in title memory.
    if !wait.holds_for(value) {
        return Answer::Refuses;
    }
    LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
    let mut behind = [0u64; 2];
    if let Some((on_queue, flight_fence, list_mark)) = by {
        behind[on_queue] = match list_mark {
            0 => flight_fence,
            marked => marked.min(flight_fence),
        };
        queues::met_at(list_mark != 0 && list_mark < flight_fence);
    }
    Answer::Meets(behind)
}

/// Returns `true` once every flight up to `target_flight` (and all trailing
/// `Late::Write` / `Late::Signal` entries behind it) has finished landing into title memory.
/// When `target_flight == 0` (only an in-progress landing was observed in `in_hand`),
/// completes as soon as `settling` clears.
#[inline]
pub(super) const fn flight_watermark_landed(
    target_flight: u64,
    finished: u64,
    settling: bool,
) -> bool {
    if target_flight > 0 {
        finished >= target_flight
    } else {
        !settling
    }
}

/// A queue stands at `wait`, which memory does not meet now: whether it
/// is met once the flights in the air have run, and if so, per host queue,
/// the fence value the waiting work goes behind (0: none).
///
/// A flight's bottom-of-pipe write of an accepted value answers at once,
/// without waiting for the card: the waiting work goes to the card behind
/// the mark signalled after the list holding the write ([`super::Sent`]'s
/// `writes`), which on the flight's own queue is that queue's order and on
/// the other a wait for that fence value. Writes of flights being landed
/// (already run) are looked at first. Where the flights may write the
/// bytes in a way not known here (shaders, a timestamp, another width),
/// they are waited on up to the snapshotted flight watermark without taking
/// `Host::submitted`, then memory is asked again.
pub(crate) fn late_met(standing: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let place = standing.place();
    let target_flight: u64 = {
        let held = line();
        if held.line.is_empty() && held.in_hand.is_empty() {
            return None;
        }
        let mut unsure = touches(&held.written, place.0, place.0 + place.1);
        // Each write in turn; the first accepted value answers.
        let mut weigh = |by, write| match judge(standing, place, by, write) {
            Answer::Meets(behind) => Some(behind),
            Answer::Unknown => {
                unsure = true;
                None
            }
            Answer::Apart | Answer::Refuses => None,
        };
        for &write in &held.in_hand {
            if let Some(behind) = weigh(None, write) {
                return Some(behind);
            }
        }
        // A write in the air counts from its own mark: the fence value
        // signalled behind the list holding it, which is the flight's own
        // fence unless that list ends at the write.
        let mut flight: Option<(usize, u64)> = None;
        let mut max_flight: u64 = 0;
        for item in &held.line {
            match *item {
                Late::Run(ref f) => {
                    flight = Some((f.queue, f.fence));
                    max_flight = max_flight.max(f.number);
                }
                Late::Write(at, what, bytes, mark) => {
                    let by = flight.map(|(queue, fence)| (queue, fence, mark));
                    if let Some(behind) = weigh(by, (at, what, bytes)) {
                        return Some(behind);
                    }
                }
                Late::Signal(..) => {}
            }
        }
        if !unsure {
            return None;
        }
        max_flight
    };
    // Flush any queued async host packets and wait only for the snapshotted
    // flight watermark to land — never acquiring `Host::submitted` so concurrent
    // frame submissions stay unblocked while this memory-value wait resolves.
    crate::pegasus_submit::drain();
    RELAY_MOVED.notify_one();
    relay_wait(WHY_VALUE, |now| {
        flight_watermark_landed(
            target_flight,
            FINISHED.load(Ordering::Acquire),
            now.settling,
        )
    });
    standing.met().then_some([0, 0])
}

/// Settles the flights in the air, if any (`Host::settle`), for reason
/// `why` (a `WHY_` place). Never from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !sending_ahead() {
        return;
    }
    let Some(device) = host() else {
        return;
    };
    let lock_zone = within(Kind::Lock);
    let mut submitted = device.lock_submitted();
    drop(lock_zone);
    device.settle(&mut submitted, why);
}

/// Flushes queued async host submissions and wakes the relay thread before a title
/// thread blocks on a specific `ConsoleFence` (`WaitOnAddress` / `advanced_cv`).
///
/// Intentionally does NOT acquire `Host::submitted` (`HOST_SUBMIT_LOCK`) and does NOT
/// drain unrelated in-flight frames in `relay_wait(is_empty)`: `pegasus-relay`
/// continuously lands completed flights and fires `Late::Signal` -> `fence::set` ->
/// `WakeByAddressAll` / `advanced_cv` without taking the submission lock, keeping
/// `Host::submit` completely unblocked while the caller waits solely on its target fence.
pub(crate) fn settle_for_fence() {
    if !sending_ahead() {
        return;
    }
    crate::pegasus_submit::drain();
    RELAY_MOVED.notify_one();
    let _ = WHY_FENCE;
}

/// Settles for a queue the title suspends (`crate::queue`), so that what
/// it was given has run once this returns.
pub(crate) fn settle_before_suspend() {
    settle_now(WHY_SYNC);
}

/// Settles all flights in the air at the end of a 1-frame `F10` forensic snapshot
/// so every command-list timestamp and intermediate GPU readback has landed.
pub(crate) fn settle_for_diag_snapshot() {
    settle_now(WHY_SYNC);
}

/// Since the last frame-rate line: 0 the most host lists waiting in
/// `Line::landed` at once; 1 the longest time in microseconds from a
/// flight's landing to the reset of its lists.
pub(super) static LAND_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits, on the line's lock and `condvar`, until `ready` says so; the wait
/// is noted as idle. Returns the lock still held.
fn idle_until<'a>(
    mut held: std::sync::MutexGuard<'a, Line>,
    condvar: &std::sync::Condvar,
    ready: impl Fn(&Line) -> bool,
) -> std::sync::MutexGuard<'a, Line> {
    while !ready(&held) {
        let _idle = doing(Doing::Idle, 0);
        held = condvar.wait(held).unwrap_or_else(|e| e.into_inner());
    }
    held
}

/// The lander: resets the host lists of landed flights and keeps them for
/// reuse, as a queue does with the lists it ran (`crate::list::recycle`:
/// descriptor slots, scratch chunks, allocator leases, each behind a lock
/// of its own). A thread of its own, so a wait elsewhere (the helper's for
/// the card or a queue's release) never lets landed lists pile up with
/// what they hold. It waits only on the line's lock and [`LINE_LANDED`],
/// and takes all landed lists at once; it is the only taker, so nothing is
/// given back twice. Nothing waits for it: the count of lists in the air
/// leaves landed lists out. It runs until the process ends.
fn land_lists() {
    mark_frame_thread();
    loop {
        let lists_back = {
            let held = idle_until(line(), &LINE_LANDED, |l| !l.landed.is_empty());
            let mut held = held;
            std::mem::take(&mut held.landed)
        };
        let _land_zone = enter(Place::Land);
        for (landed_at, lists, order) in lists_back {
            crate::list::recycle(lists, &order);
            let us = landed_at.elapsed().as_micros() as u64;
            LAND_STATS[1].fetch_max(us, Ordering::Relaxed);
        }
    }
}

/// The helper: looks at what queues hold each time the line is poked
/// (something was settled outside a queue's own calls). It runs until the
/// process ends.
fn late_helper() {
    mark_frame_thread();
    loop {
        {
            let mut held = idle_until(line(), &LINE_MOVED, |l| l.poke);
            held.poke = false;
        }
        let _zone = pegasus_tracy::zone!("relay: queues after a landing");
        release_held(PassReleaser::Helper);
    }
}

/// Starts the helper, the lander and the relay, once and in that order.
/// Without the lander landed lists never come back, and without the relay
/// nothing lands, so failing to start either ends the run.
pub(super) fn late_threads() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawn = |name: &str, body: fn()| std::thread::Builder::new().name(name.into()).spawn(body);
        if let Err(e) = spawn("pegasus-line-helper", late_helper) {
            tracing::warn!(error = %e, "submissions: no helper thread to look at queues after landings");
        }
        if let Err(e) = spawn("pegasus-lander", land_lists) {
            end_on_gpu_failure(format_args!("cannot start the thread that resets landed lists: {e}"));
        }
        tracing::debug!("submissions: sent ahead without a wait each, landed by the relay thread");
        if let Err(e) = spawn("pegasus-relay", relay_worker) {
            end_on_gpu_failure(format_args!("cannot start the relay that lands submissions sent ahead: {e}"));
        }
    });
}

/// Waits until `done` holds for the line, looking again each time flights
/// have landed. Counted as a settle for `why`, its time as waiting for the
/// card. The caller may hold the submission lock: the relay never takes it.
pub(super) fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut held = line();
    if done(&held) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let compute_flying = held
        .line
        .iter()
        .any(|item| matches!(item, Late::Run(f) if f.queue == queues::COMPUTE));
    if compute_flying {
        queues::settle_waited();
    }
    let was_working = submitter_working(false);
    let landing_zone = within(Kind::Landings);
    let _inq_relay = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::FenceWait,
        "Host::relay_wait",
        why as u64,
    );
    let since = Instant::now();
    let stalled = doing(Doing::LineWait, why as u64);
    while !done(&held) {
        held = LINE_LANDED.wait(held).unwrap_or_else(|e| e.into_inner());
    }
    // Released in this order: the stall note, the line, the zone.
    drop(stalled);
    drop(held);
    drop(landing_zone);
    submitter_stood(since);
    submitter_working(was_working);
    let waited_us = since.elapsed().as_micros() as u64;
    crate::stall_prof::record_us(crate::stall_prof::StallBucket::RelayWait, waited_us);
    LATE_STATS[12].fetch_add(waited_us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(waited_us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(waited_us, Ordering::Relaxed);
}

/// What the relay fetches card copies' pieces with: a list, fence and
/// event of its own (the host's sit behind the submission lock), and the
/// memory the pieces come down to.
pub(super) struct RelayFetch {
    pub(super) list: Prelude,
    pub(super) fence: ID3D12Fence,
    pub(super) event: HANDLE,
    /// The value last signalled on `fence`.
    pub(super) sent: u64,
    /// The buffer, its mapped address and its size in bytes.
    pub(super) buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// Which GPU fence `relay_worker` must wait on before the front flight can land.
enum WaitTarget {
    Queue(usize, u64),
    AsyncRt(u64),
}

/// Takes from the front of the line everything the card has finished
/// (with the writes and signals behind it), marking a settle under way and
/// keeping those writes in hand for [`late_met`]. If the front flight is
/// not finished (on its host queue OR on `pegasus_async`), returns which fence
/// to wait for instead. Waits while the line is empty.
fn take_landable(device: &super::Host) -> Result<Vec<Late>, WaitTarget> {
    let mut held = line();
    loop {
        if held.line.is_empty() {
            let _idle = doing(Doing::Idle, 0);
            held = RELAY_MOVED.wait(held).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        // SAFETY: plain queries of our own fences.
        let reached = device
            .fences
            .each_ref()
            .map(|f| unsafe { f.GetCompletedValue() });
        let rt_reached = crate::pegasus_async::completed();
        let mut ready = 0usize;
        let mut blocker: Option<WaitTarget> = None;
        for item in &held.line {
            match item {
                Late::Run(f) => {
                    if f.fence > reached[f.queue] {
                        blocker = Some(WaitTarget::Queue(f.queue, f.fence));
                        break;
                    }
                    if f.async_rt_fence > rt_reached {
                        blocker = Some(WaitTarget::AsyncRt(f.async_rt_fence));
                        break;
                    }
                    ready += 1;
                }
                _ => ready += 1,
            }
        }
        if ready == 0 {
            return Err(blocker.unwrap_or(WaitTarget::Queue(queues::MAIN, 0)));
        }
        held.settling = true;
        let taken: Vec<Late> = held.line.drain(..ready).collect();
        let mut in_hand = Vec::new();
        for item in &taken {
            if let Late::Write(at, what, bytes, _) = *item {
                in_hand.push((at, what, bytes));
            }
        }
        held.in_hand = in_hand;
        return Ok(taken);
    }
}

/// The relay: as soon as the card has run the front flights of the line it
/// takes them, with what follows them, and does what they left to do
/// (`Host::relay_land`); otherwise it waits for the card, or for a flight.
/// It takes neither the submission lock nor anything a caller of
/// `Host::settle` may hold: resetting lists is the lander's, looking at
/// queues the helper's.
fn relay_worker() {
    mark_frame_thread();
    let Some(device) = host() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    copystat::own_thread();
    // Its merges, spread over threads, are counted apart from the
    // submitting thread's refreshes and snapshots.
    shadow::mark_landing_thread();
    // SAFETY: a plain auto-reset event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        end_on_gpu_failure(format_args!(
            "no event for the thread that lands submissions sent ahead"
        ));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let blocker = match take_landable(device) {
            Ok(items) => {
                device.relay_land(items, &mut fetch);
                continue;
            }
            Err(front) => front,
        };
        let since = Instant::now();
        let armed = match blocker {
            // SAFETY: the front flight's queue fence and this thread's event.
            WaitTarget::Queue(queue, value) => unsafe {
                device.fences[queue].SetEventOnCompletion(value, event)
            },
            WaitTarget::AsyncRt(value) => crate::pegasus_async::arm_fence_event(value, event),
        };
        match armed {
            Ok(()) => wait_card(event, "the relay"),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
        RELAY_STATS[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// With the relay: puts into title memory what shaders wrote to the
/// declared ranges `back` of copies in the PC's memory, each byte once,
/// the changed pieces found on several threads. Unlike `hand_back` the
/// merge is `Shadow::relay_merge`, which leaves the copy alone, and the
/// ranges are not released here (each flight's are, afterwards).
pub(super) fn relay_hand_back(back: &[Declared]) {
    let _zone = pegasus_tracy::zone!("relay: shader writes back to title memory");
    let mut spans: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    for (copy, declared) in back {
        if copy.carded() {
            continue;
        }
        let mut joined: Vec<(usize, usize)> = Vec::new();
        merge_spans(&mut joined, declared.iter().copied());
        for &(start, end) in &joined {
            copy.relay_compared(start, end - start);
        }
        for (start, end) in joined {
            spans.push((Arc::clone(copy), start, end));
        }
    }
    if spans.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scan_from = Instant::now();
    // Scanned without a lock: a piece changing meanwhile (a later flight
    // writing, title bytes going in) is found now or by that flight's
    // landing, and the merge looks again under the lock.
    let changed = shadow::find_all(&spans);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::BackScanUs,
        scan_from.elapsed().as_micros() as u64,
    );
    let mut scratch_now = Vec::new();
    let mut scratch_title = Vec::new();
    for ((copy, start, end), pieces) in spans.iter().zip(changed) {
        let mut merged = 0;
        for (at, len) in pieces {
            merged += copy.relay_merge(at, len, &mut scratch_now, &mut scratch_title);
        }
        COPY_BACK[1].fetch_add(merged as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        copystat::compared(*start, end - start, merged);
        #[cfg(not(feature = "diagnostics"))]
        let _ = (start, end);
    }
}

#[cfg(test)]
mod relay_unit_tests {
    use super::{flight_watermark_landed, settle_for_fence};

    #[test]
    fn flight_watermark_completes_once_target_lands_even_while_newer_flight_settles() {
        // Target flight 42 not finished yet -> keep waiting regardless of settling flag.
        assert!(!flight_watermark_landed(42, 41, false));
        assert!(!flight_watermark_landed(42, 41, true));
        // Target flight 42 finished -> done immediately even if flight 43 started settling.
        assert!(flight_watermark_landed(42, 42, false));
        assert!(flight_watermark_landed(42, 42, true));
        assert!(flight_watermark_landed(42, 50, true));
        // Target 0 (only an in-progress landing was in `in_hand`) -> wait until `settling` clears.
        assert!(!flight_watermark_landed(0, 42, true));
        assert!(flight_watermark_landed(0, 42, false));
    }

    #[test]
    fn settle_for_fence_flushes_without_blocking_when_no_host_or_in_flight() {
        // Must return immediately without touching `Host::submitted` or blocking in `relay_wait`.
        let t0 = std::time::Instant::now();
        settle_for_fence();
        assert!(t0.elapsed() < std::time::Duration::from_millis(50));
    }
}
