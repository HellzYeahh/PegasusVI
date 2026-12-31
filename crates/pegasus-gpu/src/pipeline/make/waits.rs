//! How a title thread waits for a pipeline that is not built yet, and the
//! thread that keeps the title's watchdog fed meanwhile when its heartbeat
//! address is known.
//!
//! Two kinds of wait:
//!
//! - [`until_built`]: unconditional wait (the default for all builds and
//!   all pipelines, including quad mask variants). Cold runs that dropped the
//!   first frames of work the title sets up once and then carries forward
//!   (hair strands, sky and light caches) stayed wrong for minutes; a warm
//!   run's late pipeline is rare and costs one load or compile, so every
//!   draw waits without silently dropping draws or falling back to a 500 ms
//!   frame share. Whenever a title build registers its watchdog heartbeat
//!   address ([`heartbeat_at`]), the background feeder thread keeps it fed
//!   throughout compilation and waits.
//! - [`capped`]: the opt-in per-frame budget for graphics pipelines
//!   (`PEGASUS_PIPELINE_WAIT_MS`), which only ever waits for a compile
//!   thread and never builds on the title thread.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Pending, TALLY, lanes};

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
        if p.attempt_finished() {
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
    let kind_slot = usize::from(p.is_compute());
    TALLY.here_now.fetch_add(1, Ordering::Relaxed);
    TALLY.making_by_kind[kind_slot].fetch_add(1, Ordering::Relaxed);
    p.build();
    TALLY.making_by_kind[kind_slot].fetch_sub(1, Ordering::Relaxed);
    TALLY.here_now.fetch_sub(1, Ordering::Relaxed);
    TALLY.made_here.fetch_add(1, Ordering::Relaxed);
    super::progress::one_done(p.is_compute());
}

/// The opt-in capped wait: a compile thread only, never built here.
pub(super) fn capped(p: &Pending, frame: u64, cap: Duration) {
    let _zone = pegasus_tracy::zone!("pipeline: capped wait for a compile thread");
    static SHARE: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    within_frame_share(&SHARE, cap, frame, |granted| until_built_or(p, granted));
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

fn handoff(p: &Pending, threads: u64, busy: u64) -> bool {
    threads > busy && p.place.load(Ordering::Relaxed) == lanes::ASKED
}

/// Give an idle compiler a short opportunity to claim the ask. If all are
/// occupied or the wakeup fails, a title thread can still make progress.
/// Only the handoff is timed. An active driver call is always waited out.
pub(super) fn until_built(p: &Arc<Pending>, frame: u64) {
    let _zone = pegasus_tracy::zone!("pipeline: wait until built");
    start_feeding();
    if WAITING_NOW.fetch_add(1, Ordering::Relaxed) == 0 {
        episodes::open(frame);
    }
    let began = Instant::now();
    if handoff(
        p,
        TALLY.threads.load(Ordering::Relaxed),
        TALLY.busy.load(Ordering::Relaxed),
    ) {
        until_built_or(p, Duration::from_millis(1));
    }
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
        while !p.attempt_finished() {
            guard = signal
                .wait_timeout(guard, Duration::from_secs(1))
                .unwrap_or_else(|e| e.into_inner())
                .0;
            if !p.attempt_finished()
                && let Some(h) = crate::host::host_if_made()
                // SAFETY: plain device-removal status query.
                && unsafe { h.device.GetDeviceRemovedReason() }.is_err()
            {
                drop(guard);
                crate::host::end_on_gpu_failure(format_args!(
                    "host GPU device removed while waiting for pipeline build"
                ));
            }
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
    fn give_idle_worker_first_claim_but_never_reclaim_an_active_driver_call() {
        let p = super::super::test_support::one_shader("mesh", "queued", 8);
        p.place.store(lanes::ASKED, Ordering::Relaxed);
        assert!(handoff(&p, 3, 1));
        assert!(!handoff(&p, 3, 3));
        assert!(!handoff(&p, 0, 0));
        p.place.store(lanes::TAKEN, Ordering::Relaxed);
        assert!(!handoff(&p, 3, 1));
        assert!(!lanes::take_here(&p));
    }

    #[test]
    fn until_built_waits_unconditionally_even_without_watchdog_heartbeat() {
        // Watchdog heartbeat address is 0 (unknown title build hash): `until_built`
        // must still block cleanly until the concurrent builder finishes without
        // timing out or falling back to a 500 ms frame share.
        assert_eq!(HEARTBEAT_ADDRESS.load(Ordering::Relaxed), 0);

        let p = super::super::test_support::one_shader("pixel", "unbounded_no_wd", 8);
        p.place.store(lanes::TAKEN, Ordering::Relaxed);

        let worker_p = Arc::clone(&p);
        let builder = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            let _ = worker_p.built.set(None);
            super::super::announce_built();
        });

        until_built(&p, 1);
        builder.join().expect("builder thread panicked");
        assert!(
            p.built.get().is_some(),
            "until_built must wait until built even when watchdog heartbeat is unset"
        );
    }
}
