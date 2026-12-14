//! PegasusVI console frame-interval clock and event pacer.
//!
//! Emulates Xbox Series `SetFrameIntervalX`, `ScheduleFrameEventX`,
//! `WaitFrameEventX`, and `GetFrameStatisticsX` using a monotonic absolute-tick
//! cadence anchored at interval changes so clock drift never accumulates.
//! Supports uncapped execution (`frame_rate = 0`) and zero-sleep catch-up when
//! a prior frame overran a tick boundary.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{self, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

const WAIT_TIMED_OUT: HRESULT = S_FALSE;
const EVENT_ORIGIN: u32 = 0;
const FLAG_ISSUE_TOKEN_ON_TIMEOUT: u32 = 2;
const DEFAULT_60HZ_INTERVAL: Duration = Duration::from_micros(16_667);

struct PacingClock {
    anchor: Instant,
    cadence: Duration,
    base_tick: u64,
}

static PACER: Mutex<Option<PacingClock>> = Mutex::new(None);
static ISSUED_FRAMES: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static UNCAPPED_MODE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static CONFIGURED_FPS: atomic::AtomicU32 = atomic::AtomicU32::new(60);
static LAST_EVENT_TICK: [atomic::AtomicU64; 3] = [const { atomic::AtomicU64::new(0) }; 3];

fn lock_pacer() -> std::sync::MutexGuard<'static, Option<PacingClock>> {
    PACER.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn event_slot(event_kind: u32) -> &'static atomic::AtomicU64 {
    let idx = (event_kind as usize).min(LAST_EVENT_TICK.len() - 1);
    &LAST_EVENT_TICK[idx]
}

/// Sets the configured target FPS (`0` for uncapped).
pub fn set_target_fps(fps: u32) {
    CONFIGURED_FPS.store(fps, Ordering::Relaxed);
}

/// Returns the configured target FPS (`0` when uncapped).
pub fn target_fps() -> u32 {
    if is_uncapped() {
        return 0;
    }
    let cfg = CONFIGURED_FPS.load(Ordering::Relaxed);
    if cfg != 60 {
        return cfg;
    }
    if let Some(clock) = lock_pacer().as_ref() {
        let period_us = clock.cadence.as_micros();
        if period_us > 0 && period_us < 15_000 {
            return (1_000_000 / period_us) as u32;
        }
    }
    cfg
}

/// Enables or disables uncapped frame pacing (`frame_rate = 0`).
pub fn set_uncapped(uncapped: bool) {
    UNCAPPED_MODE.store(uncapped, Ordering::Release);
    if uncapped {
        CONFIGURED_FPS.store(0, Ordering::Relaxed);
    }
}

/// Returns whether frame pacing is disabled (`frame_rate = 0`).
pub fn is_uncapped() -> bool {
    UNCAPPED_MODE.load(Ordering::Acquire)
}

/// Returns the number of guest frames started so far.
pub fn frame_index() -> u64 {
    ISSUED_FRAMES.load(Ordering::Relaxed)
}

struct TickSchedule {
    target_tick: u64,
    sleep_time: Duration,
    cadence: Duration,
}

fn compute_next_tick(event_kind: u32) -> TickSchedule {
    let prev = event_slot(event_kind).load(Ordering::Relaxed);
    if is_uncapped() {
        return TickSchedule {
            target_tick: prev.saturating_add(1),
            sleep_time: Duration::ZERO,
            cadence: Duration::ZERO,
        };
    }
    let mut guard = lock_pacer();
    let clock = guard.get_or_insert_with(|| PacingClock {
        anchor: Instant::now(),
        cadence: DEFAULT_60HZ_INTERVAL,
        base_tick: 0,
    });
    let elapsed_ns = clock.anchor.elapsed().as_nanos();
    let cadence = clock.cadence;
    let step_ns = cadence.as_nanos().max(1);
    let wall_tick = clock.base_tick + (elapsed_ns / step_ns + 1) as u64;
    let target_tick = wall_tick.max(prev.saturating_add(1));
    let due_ns = u128::from(target_tick.saturating_sub(clock.base_tick)) * step_ns;
    TickSchedule {
        target_tick,
        sleep_time: Duration::from_nanos(due_ns.saturating_sub(elapsed_ns) as u64),
        cadence,
    }
}

/// Device method (`SetFrameIntervalX`): configures frame interval in microseconds.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length_us: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let cadence = if length_us == 0 {
        DEFAULT_60HZ_INTERVAL
    } else {
        Duration::from_micros(u64::from(length_us))
    };
    // `tools/bench_gate/bench_parse.py` finds this line by its message and
    // reads `interval=` (the Debug form of the duration, as `16.666ms`).
    tracing::info!(interval = ?cadence, "frame interval: asked by the title");
    let highest_tick = LAST_EVENT_TICK
        .iter()
        .map(|slot| slot.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *lock_pacer() = Some(PacingClock {
        anchor: Instant::now(),
        cadence,
        base_tick: highest_tick,
    });
    S_OK
}

/// Device method (`ScheduleFrameEventX`): events tick automatically on the pacing clock.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Device method (`WaitFrameEventX`): waits for the next frame event tick or timeout
/// and returns a monotonically increasing frame token on origin events.
pub(crate) extern "system" fn wait(
    _: This,
    event_kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token_out: *mut u64,
) -> HRESULT {
    pegasus_tracy::title_thread_name("pegasus-title-frame-wait");
    let _zone_guard = crate::submitzones::enter(crate::submitzones::SubmitScope::FrameWait);

    let is_origin = event_kind == EVENT_ORIGIN;
    let mut sched = compute_next_tick(event_kind);
    let timeout_dur = Duration::from_millis(u64::from(timeout_ms));

    let wait_kind = if timeout_dur < sched.cadence {
        crate::framewaits::LayerCall::EventPoll
    } else {
        crate::framewaits::LayerCall::EventWait
    };
    let _wait_guard = crate::framewaits::call(wait_kind);

    // If a blocking wait already missed one or more ticks, retire immediately on the passed tick.
    let prior_tick = event_slot(event_kind).load(Ordering::Relaxed);
    if timeout_dur >= sched.sleep_time && sched.target_tick > prior_tick.saturating_add(1) {
        sched.target_tick -= 1;
        sched.sleep_time = Duration::ZERO;
    }

    let actual_sleep = sched.sleep_time.min(timeout_dur);
    crate::framewaits::slept(actual_sleep.as_micros() as u64);

    let status = if sched.sleep_time > timeout_dur {
        if !timeout_dur.is_zero() {
            std::thread::sleep(timeout_dur);
        }
        WAIT_TIMED_OUT
    } else {
        if !sched.sleep_time.is_zero() {
            std::thread::sleep(sched.sleep_time);
        }
        event_slot(event_kind).fetch_max(sched.target_tick, Ordering::Relaxed);
        S_OK
    };

    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::CopyMetric::PaceWaits, 1);
        crate::copystat::add(
            crate::copystat::CopyMetric::PaceUs,
            actual_sleep.as_micros() as u64,
        );
    }

    let emit_token = is_origin && (status == S_OK || (flags & FLAG_ISSUE_TOKEN_ON_TIMEOUT) != 0);
    if emit_token {
        let frame_idx = ISSUED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        pegasus_tracy::frame_mark_named!("pegasus origin frame");
        let () = crate::host::tick();
        let () = crate::stall::start();
        let () = crate::reflex::submit_begin();
        crate::csm_stagger::begin_frame(frame_idx);
        if !token_out.is_null() {
            // SAFETY: non-null caller output pointer for frame token.
            unsafe { token_out.write(frame_idx) };
        }
    }

    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        event_kind,
        timeout_ms,
        flags,
        status,
        tick = sched.target_tick,
        wait_us = sched.sleep_time.as_micros() as u64,
        frame = frame_index(),
        "pegasus frame wait completed"
    );
    status
}

/// Device method (`GetFrameStatisticsX`): reports zero historical frame statistics records.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count_out: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count_out.is_null() {
        // SAFETY: non-null caller count pointer.
        unsafe { count_out.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tools/bench_gate/bench_parse.py` finds the interval line by its
    /// message and reads `interval=`.
    #[test]
    fn interval_line_keeps_the_bench_wording() {
        let lines = crate::framewaits::log_capture::lines_of(|| {
            set_interval(std::ptr::null(), std::ptr::null(), 16_667, 0, 0);
        });
        for line in &lines {
            println!("BENCHLINE:{line}");
        }
        assert_eq!(
            lines,
            ["INFO frame interval: asked by the title interval=16.667ms"]
        );
    }

    #[test]
    fn uncapped_mode_returns_zero_wait_and_advances_ticks() {
        set_uncapped(true);
        assert!(is_uncapped());
        let sched = compute_next_tick(0);
        assert_eq!(sched.cadence, Duration::ZERO);
        assert!(sched.target_tick >= 1);
        assert_eq!(sched.sleep_time, Duration::ZERO);
        set_uncapped(false);
        assert!(!is_uncapped());
    }
}
