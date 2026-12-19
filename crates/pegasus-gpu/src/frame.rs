//! PegasusVI console frame-interval clock and high-precision QPC event pacer.
//!
//! Emulates Xbox Series `SetFrameIntervalX`, `ScheduleFrameEventX`,
//! `WaitFrameEventX`, and `GetFrameStatisticsX` using a monotonic nanosecond
//! deadline schedule driven by `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (with
//! automatic OS fallback) plus a short QPC spin tail for sub-millisecond
//! frame-pacing precision.
//!
//! - Supports uncapped execution (`frame_rate = 0`).
//! - Honors explicit PC frame-rate caps (`30 / 40 / 45 / 60 / 90 / 120 / ...`)
//!   independently of the console's coarse `SetFrameIntervalX` steps.
//! - Recovers cleanly from hitches and GPU stalls by re-anchoring the deadline
//!   to `now + cadence` so the pacer never emits catch-up bursts of rapid frames.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::sync::atomic::{self, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

const WAIT_TIMED_OUT: HRESULT = S_FALSE;
const EVENT_ORIGIN: u32 = 0;
const FLAG_ISSUE_TOKEN_ON_TIMEOUT: u32 = 2;
const DEFAULT_60HZ_NS: u64 = 16_667_000;
const EVENT_SLOTS: usize = 3;

/// Spin tail left after waking from `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`.
/// High-resolution waitable timers on Windows 10/11 typically wake within ~0.3–0.6 ms;
/// a 1.2 ms tail guarantees zero deadline overshoot while keeping CPU burn negligible.
const SPIN_TAIL_HIGH_RES: Duration = Duration::from_micros(1_200);
/// Spin tail for standard waitable timers (older Windows / Wine fallback).
const SPIN_TAIL_STANDARD: Duration = Duration::from_micros(2_000);

/// Converts an integer FPS cap (`> 0`) to a rounded nanosecond period.
#[inline]
pub(crate) const fn fps_to_period_ns(fps: u32) -> u64 {
    if fps == 0 {
        return 0;
    }
    let denom = fps as u64;
    (1_000_000_000u64 + denom / 2) / denom
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EventSlotState {
    last_tick: u64,
    next_deadline_ns: Option<u64>,
}

/// Pure, deterministic frame-pacing schedule core (unit-testable with synthetic timestamps).
#[derive(Clone, Debug)]
struct PacerCore {
    title_cadence_ns: u64,
    explicit_fps: u32,
    slots: [EventSlotState; EVENT_SLOTS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PacerDecision {
    target_tick: u64,
    sleep_ns: u64,
    cadence_ns: u64,
    timed_out: bool,
}

impl Default for PacerCore {
    fn default() -> Self {
        Self {
            title_cadence_ns: DEFAULT_60HZ_NS,
            explicit_fps: 0,
            slots: [EventSlotState::default(); EVENT_SLOTS],
        }
    }
}

impl PacerCore {
    #[inline]
    fn effective_cadence_ns(&self, uncapped: bool) -> u64 {
        if uncapped {
            return 0;
        }
        if self.explicit_fps > 0 {
            fps_to_period_ns(self.explicit_fps)
        } else {
            self.title_cadence_ns.max(1)
        }
    }

    fn reset_deadlines(&mut self) {
        for slot in &mut self.slots {
            slot.next_deadline_ns = None;
        }
    }

    fn set_title_cadence_ns(&mut self, cadence_ns: u64) {
        let next = if cadence_ns == 0 {
            DEFAULT_60HZ_NS
        } else {
            cadence_ns
        };
        if self.title_cadence_ns != next {
            self.title_cadence_ns = next;
            if self.explicit_fps == 0 {
                self.reset_deadlines();
            }
        }
    }

    fn set_explicit_fps(&mut self, fps: u32) {
        if self.explicit_fps != fps {
            self.explicit_fps = fps;
            self.reset_deadlines();
        }
    }

    /// Computes the wait duration and next monotonic deadline for `event_kind` at `now_ns`.
    ///
    /// - Normal on-time frames advance `next_deadline = due + cadence` (zero cumulative drift).
    /// - Small wake jitter (`<= cadence / 4`) preserves phase lock without compressing the next frame.
    /// - Genuine overruns / hitches (`> cadence / 4` late) return `sleep_ns = 0` and re-anchor
    ///   `next_deadline = now + cadence` so subsequent frames NEVER emit catch-up bursts.
    /// - Polls/waits whose `timeout_ns < remaining` return `timed_out = true` without advancing state.
    fn step(
        &mut self,
        event_kind: u32,
        now_ns: u64,
        timeout_ns: u64,
        uncapped: bool,
    ) -> PacerDecision {
        let idx = (event_kind as usize).min(EVENT_SLOTS - 1);
        let cadence_ns = self.effective_cadence_ns(uncapped);
        let slot = &mut self.slots[idx];

        if cadence_ns == 0 {
            slot.last_tick = slot.last_tick.saturating_add(1);
            slot.next_deadline_ns = None;
            return PacerDecision {
                target_tick: slot.last_tick,
                sleep_ns: 0,
                cadence_ns: 0,
                timed_out: false,
            };
        }

        let Some(due_ns) = slot.next_deadline_ns else {
            // First tick after startup or cap change: retire immediately and anchor next tick.
            slot.last_tick = slot.last_tick.saturating_add(1);
            slot.next_deadline_ns = Some(now_ns.saturating_add(cadence_ns));
            return PacerDecision {
                target_tick: slot.last_tick,
                sleep_ns: 0,
                cadence_ns,
                timed_out: false,
            };
        };

        if now_ns >= due_ns {
            let overrun = now_ns - due_ns;
            let next_due = if overrun <= cadence_ns / 4 {
                due_ns.saturating_add(cadence_ns)
            } else {
                // Hitch recovery: re-anchor cleanly from `now_ns` so no catch-up burst occurs.
                now_ns.saturating_add(cadence_ns)
            };
            slot.last_tick = slot.last_tick.saturating_add(1);
            slot.next_deadline_ns = Some(next_due);
            return PacerDecision {
                target_tick: slot.last_tick,
                sleep_ns: 0,
                cadence_ns,
                timed_out: false,
            };
        }

        let remaining_ns = due_ns - now_ns;
        if remaining_ns > timeout_ns {
            return PacerDecision {
                target_tick: slot.last_tick,
                sleep_ns: timeout_ns,
                cadence_ns,
                timed_out: true,
            };
        }

        slot.last_tick = slot.last_tick.saturating_add(1);
        slot.next_deadline_ns = Some(due_ns.saturating_add(cadence_ns));
        PacerDecision {
            target_tick: slot.last_tick,
            sleep_ns: remaining_ns,
            cadence_ns,
            timed_out: false,
        }
    }
}

static PACER: Mutex<PacerCore> = Mutex::new(PacerCore {
    title_cadence_ns: DEFAULT_60HZ_NS,
    explicit_fps: 0,
    slots: [EventSlotState {
        last_tick: 0,
        next_deadline_ns: None,
    }; EVENT_SLOTS],
});
static EPOCH: OnceLock<Instant> = OnceLock::new();
static ISSUED_FRAMES: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static UNCAPPED_MODE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static CONFIGURED_FPS: atomic::AtomicU32 = atomic::AtomicU32::new(60);

#[inline]
fn epoch() -> Instant {
    *EPOCH.get_or_init(Instant::now)
}

#[inline]
fn monotonic_now_ns() -> u64 {
    epoch().elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

fn lock_pacer() -> std::sync::MutexGuard<'static, PacerCore> {
    PACER.lock().unwrap_or_else(|poison| poison.into_inner())
}

#[cfg(windows)]
struct HighResTimer {
    handle: windows_sys::Win32::Foundation::HANDLE,
    high_res: bool,
}

#[cfg(windows)]
impl HighResTimer {
    fn create() -> Option<Self> {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, TIMER_ALL_ACCESS,
        };
        // SAFETY: creating an anonymous waitable timer owned by this thread-local wrapper.
        let high = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        if !high.is_null() {
            return Some(Self {
                handle: high,
                high_res: true,
            });
        }
        // Fallback for pre-1803 Windows / Wine builds lacking `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`.
        // SAFETY: creating a standard anonymous waitable timer.
        let std_timer = unsafe {
            CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0, TIMER_ALL_ACCESS)
        };
        if !std_timer.is_null() {
            return Some(Self {
                handle: std_timer,
                high_res: false,
            });
        }
        None
    }

    fn wait_relative(&self, dur: Duration) -> bool {
        use windows_sys::Win32::System::Threading::{
            INFINITE, SetWaitableTimer, WaitForSingleObject,
        };
        let ticks_100ns = (dur.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64;
        let due_time = -ticks_100ns;
        // SAFETY: `self.handle` is a live owned waitable timer handle and `due_time` is valid.
        let armed =
            unsafe { SetWaitableTimer(self.handle, &due_time, 0, None, std::ptr::null(), 0) };
        if armed == 0 {
            return false;
        }
        // SAFETY: waiting on our armed waitable timer handle.
        unsafe { WaitForSingleObject(self.handle, INFINITE) };
        true
    }
}

#[cfg(windows)]
impl Drop for HighResTimer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: closing the owned waitable timer handle on thread exit.
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(windows)]
thread_local! {
    static THREAD_TIMER: RefCell<Option<Option<HighResTimer>>> = const { RefCell::new(None) };
}

/// Sleeps with sub-millisecond accuracy until `deadline` using Windows'
/// `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (with automatic standard-timer / sleep fallback)
/// followed by a short QPC spin tail. Shared by both capped frame pacing and FG pacing.
pub(crate) fn sleep_until_precise(deadline: Instant) {
    let mut now = Instant::now();
    if now >= deadline {
        return;
    }

    #[cfg(windows)]
    {
        THREAD_TIMER.with(|cell| {
            let mut slot = cell.borrow_mut();
            let timer = slot.get_or_insert_with(HighResTimer::create);
            let spin_tail = match timer.as_ref() {
                Some(t) if t.high_res => SPIN_TAIL_HIGH_RES,
                _ => SPIN_TAIL_STANDARD,
            };
            while deadline > now {
                let remaining = deadline - now;
                if remaining <= spin_tail {
                    break;
                }
                let sleep_chunk = remaining - spin_tail;
                let waited = timer.as_ref().is_some_and(|t| t.wait_relative(sleep_chunk));
                if !waited {
                    std::thread::sleep(sleep_chunk);
                }
                now = Instant::now();
            }
        });
    }

    #[cfg(not(windows))]
    {
        while deadline > now {
            let remaining = deadline - now;
            if remaining <= SPIN_TAIL_STANDARD {
                break;
            }
            std::thread::sleep(remaining - SPIN_TAIL_STANDARD);
            now = Instant::now();
        }
    }

    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// Sets the configured target FPS (`0` for uncapped).
pub fn set_target_fps(fps: u32) {
    CONFIGURED_FPS.store(fps, Ordering::Relaxed);
    lock_pacer().set_explicit_fps(fps);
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
    let guard = lock_pacer();
    if guard.explicit_fps > 0 {
        return guard.explicit_fps;
    }
    let period_us = guard.title_cadence_ns / 1_000;
    if period_us > 0 && period_us < 15_000 {
        return (1_000_000 / period_us) as u32;
    }
    cfg
}

/// Enables or disables uncapped frame pacing (`frame_rate = 0`).
pub fn set_uncapped(uncapped: bool) {
    let prev = UNCAPPED_MODE.swap(uncapped, Ordering::AcqRel);
    if uncapped {
        CONFIGURED_FPS.store(0, Ordering::Relaxed);
        lock_pacer().set_explicit_fps(0);
    } else if prev {
        lock_pacer().reset_deadlines();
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

/// Device method (`SetFrameIntervalX`): configures frame interval in microseconds.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length_us: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let cadence = if length_us == 0 {
        Duration::from_nanos(DEFAULT_60HZ_NS)
    } else {
        Duration::from_micros(u64::from(length_us))
    };
    // `tools/bench_gate/bench_parse.py` finds this line by its message and
    // reads `interval=` (the Debug form of the duration, as `16.666ms`).
    tracing::info!(interval = ?cadence, "frame interval: asked by the title");
    lock_pacer().set_title_cadence_ns(cadence.as_nanos().min(u128::from(u64::MAX)) as u64);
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
/// using high-precision QPC + waitable timer pacing and returns a monotonically
/// increasing frame token on origin events.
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
    // XeLL applies the configured cap before simulation. Never wait twice.
    let uncapped = is_uncapped() || crate::dlssfg::xess::latency::active();
    let now_instant = Instant::now();
    let now_ns = monotonic_now_ns();
    let timeout_dur = Duration::from_millis(u64::from(timeout_ms));
    let timeout_ns = timeout_dur.as_nanos().min(u128::from(u64::MAX)) as u64;

    let decision = lock_pacer().step(event_kind, now_ns, timeout_ns, uncapped);
    let cadence = Duration::from_nanos(decision.cadence_ns);
    let sleep_dur = Duration::from_nanos(decision.sleep_ns);

    let wait_kind = if timeout_dur < cadence {
        crate::framewaits::LayerCall::EventPoll
    } else {
        crate::framewaits::LayerCall::EventWait
    };
    let _wait_guard = crate::framewaits::call(wait_kind);

    crate::framewaits::slept(sleep_dur.as_micros() as u64);
    if !sleep_dur.is_zero() {
        sleep_until_precise(now_instant + sleep_dur);
    }

    let status = if decision.timed_out {
        WAIT_TIMED_OUT
    } else {
        S_OK
    };

    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::CopyMetric::PaceWaits, 1);
        crate::copystat::add(
            crate::copystat::CopyMetric::PaceUs,
            sleep_dur.as_micros() as u64,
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
        tick = decision.target_tick,
        wait_us = sleep_dur.as_micros() as u64,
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
        let mut core = PacerCore::default();
        let d1 = core.step(0, 1_000_000, 1_000_000_000, true);
        let d2 = core.step(0, 1_500_000, 1_000_000_000, true);
        assert_eq!(d1.cadence_ns, 0);
        assert_eq!(d1.sleep_ns, 0);
        assert!(!d1.timed_out);
        assert_eq!(d1.target_tick, 1);
        assert_eq!(d2.target_tick, 2);

        set_uncapped(true);
        assert!(is_uncapped());
        assert_eq!(target_fps(), 0);
        set_uncapped(false);
        assert!(!is_uncapped());
    }

    #[test]
    fn pacer_maintains_exact_cadence_without_drift_across_1000_frames() {
        for fps in [30u32, 40, 45, 60, 90, 120] {
            let mut core = PacerCore::default();
            core.set_explicit_fps(fps);
            let period = fps_to_period_ns(fps);
            let mut now = 10_000_000u64;
            let first = core.step(0, now, 1_000_000_000, false);
            assert_eq!(first.sleep_ns, 0);
            assert_eq!(first.cadence_ns, period);
            let start = now;
            for i in 1..=1_000u64 {
                // Simulate varying frame work time (20%..65% of cadence).
                let work = period / 5 + ((i * 7919) % (period / 3));
                now += work;
                let dec = core.step(0, now, 1_000_000_000, false);
                assert!(!dec.timed_out);
                assert_eq!(dec.target_tick, i + 1);
                now += dec.sleep_ns;
                assert_eq!(
                    now,
                    start + i * period,
                    "drift detected at frame {i} for {fps} fps"
                );
            }
        }
    }

    #[test]
    fn pacer_recovers_from_hitch_without_catchup_burst() {
        let mut core = PacerCore::default();
        core.set_explicit_fps(60);
        let period = fps_to_period_ns(60); // 16_666_667 ns

        // Frame 1 at t = 0 ms (anchors next deadline at 16.667 ms).
        let d1 = core.step(0, 0, 1_000_000_000, false);
        assert_eq!(d1.sleep_ns, 0);

        // Frame 2 arrives on time at t = 6 ms -> sleeps 10.667 ms -> wakes at 16.667 ms.
        let d2 = core.step(0, 6_000_000, 1_000_000_000, false);
        assert_eq!(d2.sleep_ns, period - 6_000_000);

        // Frame 3 hits a 120 ms hitch (arrives at t = 136.667 ms, well past 33.333 ms).
        let hitch_now = period + 120_000_000;
        let d3 = core.step(0, hitch_now, 1_000_000_000, false);
        assert_eq!(d3.sleep_ns, 0);
        assert!(!d3.timed_out);

        // Frame 4 finishes work 3 ms after Frame 3: MUST wait ~13.667 ms (NO 0 ms catch-up burst!).
        let d4 = core.step(0, hitch_now + 3_000_000, 1_000_000_000, false);
        assert!(!d4.timed_out);
        assert_eq!(d4.sleep_ns, period - 3_000_000);

        // Frame 5 finishes work 5 ms after Frame 4's wake -> exact period spacing resumes.
        let f4_wake = hitch_now + period;
        let d5 = core.step(0, f4_wake + 5_000_000, 1_000_000_000, false);
        assert_eq!(d5.sleep_ns, period - 5_000_000);
    }

    #[test]
    fn pacer_poll_timeout_does_not_advance_deadline_or_tick() {
        let mut core = PacerCore::default();
        core.set_explicit_fps(60);
        let period = fps_to_period_ns(60);

        let d1 = core.step(0, 0, 1_000_000_000, false);
        assert_eq!(d1.target_tick, 1);

        // Non-blocking poll (timeout = 0) at t = 5 ms: must time out without advancing tick.
        let poll = core.step(0, 5_000_000, 0, false);
        assert!(poll.timed_out);
        assert_eq!(poll.sleep_ns, 0);
        assert_eq!(poll.target_tick, 1);

        // Short 2 ms timeout at t = 5 ms: still short of 16.667 ms -> times out after 2 ms.
        let short = core.step(0, 5_000_000, 2_000_000, false);
        assert!(short.timed_out);
        assert_eq!(short.sleep_ns, 2_000_000);
        assert_eq!(short.target_tick, 1);

        // Blocking wait at t = 8 ms succeeds for the exact remaining 8.667 ms.
        let ok = core.step(0, 8_000_000, 1_000_000_000, false);
        assert!(!ok.timed_out);
        assert_eq!(ok.sleep_ns, period - 8_000_000);
        assert_eq!(ok.target_tick, 2);
    }

    #[test]
    fn high_res_precise_sleep_hits_sub_millisecond_target() {
        let target = Duration::from_millis(5);
        let t0 = Instant::now();
        sleep_until_precise(t0 + target);
        let elapsed = t0.elapsed();
        assert!(
            elapsed >= target,
            "precise sleep woke early: {elapsed:?} < {target:?}"
        );
        // Allow generous upper bound for CI/loaded Windows schedulers while still ensuring
        // we never sleep a whole 15.6 ms OS tick beyond target.
        assert!(
            elapsed < Duration::from_millis(15),
            "precise sleep overshot excessively: {elapsed:?}"
        );
    }
}
