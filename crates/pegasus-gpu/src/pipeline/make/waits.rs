//! How a title thread waits for a pipeline that is not built yet, and the
//! thread that keeps the title's watchdog fed meanwhile.
//!
//! Three kinds of wait:
//!
//! - [`until_built`]: no limit. Used wherever the title's watchdog can be
//!   fed (its heartbeat is known for this build). Cold runs that dropped the
//!   first frames of work the title sets up once and then carries forward
//!   (hair strands, sky and light caches) stayed wrong for minutes; a warm
//!   run's late pipeline is rare and costs one load or compile, so every
//!   draw waits.
//! - [`in_frame_share`]: everything waits within one shared budget per
//!   frame; [`past_frame_share`] then lets work whose loss would last wait
//!   longer from a slowly refilling bank.
//! - [`capped`]: the opt-in per-frame budget for graphics pipelines
//!   (`PEGASUS_PIPELINE_WAIT_MS`), which only ever waits for a compile
//!   thread and never builds on the title thread.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Pending, TALLY, lanes};

/// Waiting allowed per title frame, across all threads.
const FRAME_SHARE: Duration = Duration::from_millis(500);
/// What all of one frame's waits past [`FRAME_SHARE`] may take.
const PAST_SHARE_PER_FRAME: Duration = Duration::from_secs(4);
/// The most the bank for waits past the share can hold. It refills at a
/// quarter of wall time, so once-only work that comes later (a character
/// baked as it streams in) still finds some, and no long stretch is held
/// for more than a quarter of its length. In one cold run, 15 of 17 such
/// waits were lost at 4 s a frame until a fixed 60 s allowance was gone.
const BANK_CAP: Duration = Duration::from_secs(8);

fn lock<T>(cell: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Runs `body` with what is left of `frame`'s `budget` in `cell` (the
/// frame the budget belongs to, and what has been handed out of it), and
/// gives back what it did not use. All threads share one budget: before
/// this was counted up front, each of the title's five recording threads
/// started its frame with an untouched half second and the frames waited
/// 2.5 s each.
pub(super) fn within_frame_share(
    cell: &Mutex<(u64, Duration)>,
    budget: Duration,
    frame: u64,
    body: impl FnOnce(Duration),
) {
    let granted = {
        let mut share = lock(cell);
        if share.0 != frame {
            *share = (frame, Duration::ZERO);
        }
        let granted = budget.saturating_sub(share.1);
        share.1 += granted;
        granted
    };
    if granted.is_zero() {
        return;
    }
    let began = Instant::now();
    body(granted);
    let used = began.elapsed().min(granted);
    {
        let mut share = lock(cell);
        // A frame that started meanwhile has a budget of its own.
        if share.0 == frame {
            share.1 = share.1.saturating_sub(granted - used);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        began.elapsed().as_micros() as u64,
    );
}

/// The allowance for waits past a frame's share: what this frame has had,
/// and the bank with the moment it was last topped up.
pub(super) struct Bank {
    frame: u64,
    frame_used: Duration,
    banked: Option<(Duration, Instant)>,
}

impl Bank {
    pub(super) const fn new() -> Self {
        Bank {
            frame: u64::MAX,
            frame_used: Duration::ZERO,
            banked: None,
        }
    }

    /// Hands out what `frame` may still wait at `now`; it starts full.
    pub(super) fn grant(&mut self, frame: u64, now: Instant) -> Duration {
        if self.frame != frame {
            self.frame = frame;
            self.frame_used = Duration::ZERO;
        }
        let (held, since) = self.banked.unwrap_or((BANK_CAP, now));
        let available = (held + now.duration_since(since) / 4).min(BANK_CAP);
        let granted = PAST_SHARE_PER_FRAME
            .saturating_sub(self.frame_used)
            .min(available);
        self.frame_used += granted;
        self.banked = Some((available - granted, now));
        granted
    }

    /// Returns the unused part of a grant to the bank, and to its frame if
    /// that frame is still the current one.
    pub(super) fn refund(&mut self, frame: u64, granted: Duration, used: Duration) {
        let unused = granted.saturating_sub(used);
        if self.frame == frame {
            self.frame_used = self.frame_used.saturating_sub(unused);
        }
        if let Some((held, _)) = self.banked.as_mut() {
            *held = (*held + unused).min(BANK_CAP);
        }
    }
}

/// Sleeps on the built signal until `p` is built or `limit` has passed.
/// Before each sleep the thread building `p` is raised if one has it; `p`
/// is checked under the signal's lock, and builders set it before taking
/// that lock to notify, so no wake-up is lost. A pipeline still queued when
/// the wait starts has no builder to raise: the thread that takes it raises
/// itself (`boost::Gate::raise_on_take`).
pub(super) fn until_built_or(p: &Pending, limit: Duration) {
    let began = Instant::now();
    let (signal_lock, signal) = &super::BUILT;
    loop {
        super::boost::raise_builder(p);
        let guard = lock(signal_lock);
        if p.built.get().is_some() {
            return;
        }
        let left = limit.saturating_sub(began.elapsed());
        if left.is_zero() {
            return;
        }
        let _ = signal
            .wait_timeout(guard, left)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
}

/// Builds `p` on the calling title thread, counted like a compile thread's
/// build. The last pipeline out ends the batch as a compile thread would
/// (title threads once built the last ones of world entry and the batch
/// was never reported).
pub(super) fn build_here(p: &Pending) {
    TALLY.here_now.fetch_add(1, Ordering::Relaxed);
    p.build();
    TALLY.here_now.fetch_sub(1, Ordering::Relaxed);
    TALLY.made_here.fetch_add(1, Ordering::Relaxed);
    super::progress::one_done();
}

/// The usual wait within the frame's share. A graphics pipeline nobody has
/// taken is built right here rather than behind the queue: the decoration
/// bake's first draw once waited its whole share for a free thread and was
/// dropped, though the driver needed 11 ms. Compute pipelines (up to 14 s
/// in those runs) are left to the compile threads.
pub(super) fn in_frame_share(p: &Pending, frame: u64) {
    let _zone = pegasus_tracy::zone!("pipeline: wait within the frame's share");
    static SHARE: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    within_frame_share(&SHARE, FRAME_SHARE, frame, |granted| {
        if !p.is_compute() && lanes::take_here(p) {
            build_here(p);
        } else {
            until_built_or(p, granted);
        }
    });
}

/// The opt-in capped wait: a compile thread only, never built here.
pub(super) fn capped(p: &Pending, frame: u64, cap: Duration) {
    let _zone = pegasus_tracy::zone!("pipeline: capped wait for a compile thread");
    static SHARE: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    within_frame_share(&SHARE, cap, frame, |granted| until_built_or(p, granted));
}

/// Waits made past the frame's share that ended with the pipeline built,
/// those that did not, and their milliseconds.
pub(super) static PAST_SHARE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The longer wait for work whose loss would last (`Pending::lasting`),
/// only in the frame that first asked: a program run every frame asks
/// again next frame and loses only one frame's output. The pipeline goes
/// to the very front of the queue, since behind a thousand other asks no
/// wait could outlast the queue.
pub(super) fn past_frame_share(p: &Arc<Pending>, frame: u64) {
    let _zone = pegasus_tracy::zone!("pipeline: wait past the frame's share");
    static BANK: Mutex<Bank> = Mutex::new(Bank::new());
    let granted = lock(&BANK).grant(frame, Instant::now());
    if granted.is_zero() {
        return;
    }
    let began = Instant::now();
    if !p.is_compute() && lanes::take_here(p) {
        build_here(p);
    } else {
        lanes::to_front(p);
        until_built_or(p, granted);
    }
    let used = began.elapsed().min(granted);
    lock(&BANK).refund(frame, granted, used);
    let built = p.built.get().is_some();
    static FIRST_LONG_WAIT: std::sync::Once = std::sync::Once::new();
    FIRST_LONG_WAIT.call_once(|| {
        tracing::debug!(
            frame,
            ms = used.as_millis() as u64,
            built,
            "pipeline: first wait past the frame's share for work whose loss would last"
        );
    });
    PAST_SHARE[usize::from(!built)].fetch_add(1, Ordering::Relaxed);
    PAST_SHARE[2].fetch_add(used.as_millis() as u64, Ordering::Relaxed);
}

/// The title's watchdog heartbeat address; 0 while unknown for this build.
static HEARTBEAT_ADDRESS: AtomicUsize = AtomicUsize::new(0);
/// Title threads inside [`until_built`] right now.
static WAITING_NOW: AtomicU64 = AtomicU64::new(0);
/// Times the watchdog was fed.
pub(super) static FEED_COUNT: AtomicU64 = AtomicU64::new(0);
const FEED_EVERY: Duration = Duration::from_millis(500);

/// The title's watchdog heartbeat is at `address`.
pub(super) fn heartbeat_at(address: usize) {
    HEARTBEAT_ADDRESS.store(address, Ordering::Relaxed);
    start_feeding();
}

/// Whether draws wait for their pipeline without limit: only where the
/// watchdog can be fed.
pub(super) fn waits_without_limit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT_ADDRESS.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws wait for their pipeline however long it takes (watchdog fed)"
        );
        on
    })
}

/// With GPU-based validation (`PEGASUS_D3D12_DEBUG` and `PEGASUS_D3D12_GBV`)
/// every shader is patched and first uses take up to a second each with no
/// title thread waiting here; the first world frame outlasted the
/// watchdog's 30 s. The watchdog is then fed for the whole run.
fn feed_always() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let set = |name| pegasus_core::env::var_os(name).is_some();
        set("PEGASUS_D3D12_DEBUG") && set("PEGASUS_D3D12_GBV")
    })
}

/// Starts, once, the thread that advances the title's watchdog heartbeat
/// twice a second while pipelines are queued or being built, a title
/// thread waits for one, the title stands in `block_until_built`, or
/// always under validation. Queued counts too, not only waits: at start the
/// title maps its memory pool for hundreds of frames' worth of time without
/// a frame ending, a stretch that grows with the compiles beside it (88 s
/// once with every blob refused), and the watchdog ended three runs 30 s in.
/// The same thread closes and reports wait episodes.
pub(super) fn start_feeding() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let thread = std::thread::Builder::new()
            .name("pegasus-watchdog-feed".into())
            .spawn(|| {
                let mut said = false;
                loop {
                    std::thread::sleep(FEED_EVERY);
                    let address = HEARTBEAT_ADDRESS.load(Ordering::Relaxed);
                    let busy = TALLY.queued.load(Ordering::Relaxed) != 0
                        || WAITING_NOW.load(Ordering::Relaxed) != 0
                        || super::progress::title_waits_for_all()
                        || feed_always();
                    if address != 0 && busy {
                        // SAFETY: the heartbeat of this title build, an aligned
                        // 8-byte value in its mapped data that the title only
                        // stores times into and compares.
                        unsafe { (*(address as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                        FEED_COUNT.fetch_add(1, Ordering::Relaxed);
                        if !said {
                            said = true;
                            let why = if feed_always() {
                                "for the whole run (GPU-based validation)"
                            } else {
                                "while pipelines are built"
                            };
                            tracing::info!(when = why, "title's watchdog: being fed");
                        }
                    }
                    episodes::close_if_quiet();
                    episodes::report_if_long();
                }
            });
        if let Err(error) = thread {
            tracing::warn!(%error, "title's watchdog: no thread to feed it");
        }
    });
}

/// Waits for `p` however long it takes, feeding the watchdog meanwhile.
/// Built here when no compile thread has it, compute included: once, a
/// waiting thread kept the title from issuing its next dispatch, so one
/// compute pipeline was built at a time with 7 of 8 threads idle; built
/// here, the title's next need gets a compiler of its own.
pub(super) fn until_built(p: &Arc<Pending>, frame: u64) {
    let _zone = pegasus_tracy::zone!("pipeline: wait until built");
    start_feeding();
    if WAITING_NOW.fetch_add(1, Ordering::Relaxed) == 0 {
        episodes::open(frame);
    }
    let began = Instant::now();
    if lanes::take_here(p) {
        let _note = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        build_here(p);
    } else {
        let _note = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        // A compile thread has it (the take above saw it taken, and the lane
        // tagged the thread under the same lock): raise it for this build.
        super::boost::raise_builder(p);
        let (signal_lock, signal) = &super::BUILT;
        let mut guard = lock(signal_lock);
        let mut warn_after = Duration::from_secs(60);
        while p.built.get().is_none() {
            guard = signal
                .wait_timeout(guard, Duration::from_secs(1))
                .unwrap_or_else(|e| e.into_inner())
                .0;
            if began.elapsed() >= warn_after {
                warn_after *= 2;
                tracing::warn!(
                    s = began.elapsed().as_secs(),
                    queued = TALLY.queued.load(Ordering::Relaxed),
                    stages = ?p.shaders,
                    "pipeline: a draw or dispatch has waited over a minute for it and still waits"
                );
            }
        }
    }
    episodes::wait_ended(began.elapsed(), || {
        WAITING_NOW.fetch_sub(1, Ordering::Relaxed) == 1
    });
}

/// Stretches in which title threads waited for pipelines: from the first
/// wait to the end of the last, with less than a second between waits.
mod episodes {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    use super::super::{TALLY, blobs_done};

    struct Stretch {
        opened: Instant,
        frame: u64,
        built_at_open: u64,
        here_at_open: u64,
        ended_waits: u64,
        longest_wait: Duration,
        /// When the last wait ended; `None` while one is running.
        quiet_since: Option<Instant>,
        reported: Option<Instant>,
    }

    static CURRENT: Mutex<Option<Stretch>> = Mutex::new(None);
    /// Episodes shorter than a second, and their milliseconds.
    pub(in super::super) static BRIEF: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn current() -> std::sync::MutexGuard<'static, Option<Stretch>> {
        super::lock(&CURRENT)
    }

    pub(super) fn open(frame: u64) {
        let mut slot = current();
        if let Some(running) = slot.as_mut() {
            running.quiet_since = None;
            return;
        }
        *slot = Some(Stretch {
            opened: Instant::now(),
            frame,
            built_at_open: blobs_done(),
            here_at_open: TALLY.made_here.load(Ordering::Relaxed),
            ended_waits: 0,
            longest_wait: Duration::ZERO,
            quiet_since: None,
            reported: None,
        });
    }

    /// One wait of `took` ended; `last_out` drops the waiter count and says
    /// whether it was the last waiter.
    pub(super) fn wait_ended(took: Duration, last_out: impl FnOnce() -> bool) {
        let mut slot = current();
        let was_last = last_out();
        if let Some(running) = slot.as_mut() {
            running.ended_waits += 1;
            running.longest_wait = running.longest_wait.max(took);
            if was_last {
                running.quiet_since = Some(Instant::now());
            }
        }
    }

    /// Closes the episode once no wait has run for a second; reports it if
    /// it lasted a second or more, else only counts it.
    pub(super) fn close_if_quiet() {
        let mut slot = current();
        let Some(Some(quiet)) = slot.as_ref().map(|e| e.quiet_since) else {
            return;
        };
        if super::WAITING_NOW.load(Ordering::Relaxed) != 0
            || quiet.elapsed() < Duration::from_secs(1)
        {
            return;
        }
        let Some(done) = slot.take() else { return };
        let span = quiet.duration_since(done.opened);
        if span < Duration::from_secs(1) {
            BRIEF[0].fetch_add(1, Ordering::Relaxed);
            BRIEF[1].fetch_add(span.as_millis() as u64, Ordering::Relaxed);
            return;
        }
        tracing::debug!(
            first_frame = done.frame,
            frames_meanwhile = crate::frame::frame_index().saturating_sub(done.frame),
            s = format_args!("{:.1}", span.as_secs_f64()),
            built_meanwhile = blobs_done().saturating_sub(done.built_at_open),
            built_by_title_threads = TALLY
                .made_here
                .load(Ordering::Relaxed)
                .saturating_sub(done.here_at_open),
            waits = done.ended_waits,
            longest_s = format_args!("{:.1}", done.longest_wait.as_secs_f64()),
            still_queued = TALLY.queued.load(Ordering::Relaxed),
            "pipelines: title threads waited for pipelines being built"
        );
    }

    /// Every 30 s of a running episode, says how it stands (one never ended,
    /// and no single wait reached the minute at which a wait warns).
    pub(super) fn report_if_long() {
        let mut slot = current();
        let Some(running) = slot.as_mut() else { return };
        if running.reported.unwrap_or(running.opened).elapsed() < Duration::from_secs(30) {
            return;
        }
        running.reported = Some(Instant::now());
        let threads = TALLY.threads.load(Ordering::Relaxed);
        let busy = TALLY.busy.load(Ordering::Relaxed);
        tracing::debug!(
            s = running.opened.elapsed().as_secs(),
            first_frame = running.frame,
            frames_meanwhile = crate::frame::frame_index().saturating_sub(running.frame),
            built_meanwhile = blobs_done().saturating_sub(running.built_at_open),
            built_by_title_threads = TALLY
                .made_here
                .load(Ordering::Relaxed)
                .saturating_sub(running.here_at_open),
            waits_ended = running.ended_waits,
            title_threads_waiting = super::WAITING_NOW.load(Ordering::Relaxed),
            title_threads_building = TALLY.here_now.load(Ordering::Relaxed),
            compile_threads_busy = busy,
            compile_threads_idle = threads.saturating_sub(busy),
            queued = TALLY.queued.load(Ordering::Relaxed),
            "pipelines: title threads still waiting for pipelines (said every 30 s)"
        );
    }
}

pub(super) use episodes::BRIEF as SHORT_EPISODES;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bank_starts_full_caps_a_frame_and_refills_at_a_quarter() {
        let start = Instant::now();
        let mut bank = Bank::new();
        // Full bank, fresh frame: the per-frame cap applies.
        assert_eq!(bank.grant(1, start), PAST_SHARE_PER_FRAME);
        // The same frame has nothing left.
        assert_eq!(bank.grant(1, start), Duration::ZERO);
        // A new frame at once: only what is left in the bank.
        assert_eq!(bank.grant(2, start), BANK_CAP - PAST_SHARE_PER_FRAME);
        assert_eq!(bank.grant(3, start), Duration::ZERO);
        // Eight seconds later a quarter of them, two, are back.
        assert_eq!(
            bank.grant(4, start + Duration::from_secs(8)),
            Duration::from_secs(2)
        );
        // Unused time goes back to the bank and to its frame.
        bank.refund(4, Duration::from_secs(2), Duration::from_millis(500));
        let later = start + Duration::from_secs(8);
        assert_eq!(bank.grant(4, later), Duration::from_millis(1500));
        // Never more than the cap, however long the pause.
        let mut idle = Bank::new();
        let _ = idle.grant(1, start);
        assert_eq!(
            idle.grant(2, start + Duration::from_secs(3600)),
            PAST_SHARE_PER_FRAME
        );
    }
}
