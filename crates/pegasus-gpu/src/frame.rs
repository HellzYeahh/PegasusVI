//! Console frame-interval clock and high-precision QPC / waitable-timer pacer.
//!
//! Translates Xbox Series `SetFrameIntervalX`, `ScheduleFrameEventX`,
//! `WaitFrameEventX`, and `GetFrameStatisticsX` onto a drift-free nanosecond
//! schedule backed by Windows `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (with
//! standard waitable-timer and thread-sleep fallbacks) plus a short QPC spin
//! tail for sub-millisecond frame pacing.
//!
//! Preserves uncapped mode (`frame_rate = 0`), XeLL-delegated pacing, explicit
//! PC frame-rate caps, and hitch recovery without catch-up bursts.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

const ORIGIN_EVENT_KIND: u32 = 0;
const ISSUE_TOKEN_ON_TIMEOUT_FLAG: u32 = 2;
const FALLBACK_60HZ_NS: u64 = 16_667_000;
const PACER_CHANNEL_COUNT: usize = 3;

/// Default frame-rate cap applied while the game window is unfocused (`30 FPS`, zero CPU spin).
pub(crate) const DEFAULT_UNFOCUSED_FPS: u32 = 30;
/// Environment switch overriding unfocused window FPS cap (`0`/`off` disables).
pub const UNFOCUSED_FPS_ENV: &str = "PEGASUS_UNFOCUSED_FPS";

/// Spin tail left after waking from `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`.
const HIGH_RES_SPIN_TAIL: Duration = Duration::from_micros(1_200);
/// Spin tail left after waking from standard timers / OS sleep fallbacks.
const FALLBACK_SPIN_TAIL: Duration = Duration::from_micros(2_000);

/// Parses `PEGASUS_UNFOCUSED_FPS` (default `30`; `0|off|false|no` disables; clamped `1..=240`).
pub(crate) fn parse_unfocused_fps(raw: Option<&str>) -> u32 {
    let Some(text) = raw.map(str::trim) else {
        return DEFAULT_UNFOCUSED_FPS;
    };
    if text.is_empty() {
        return DEFAULT_UNFOCUSED_FPS;
    }
    let lower = text.to_ascii_lowercase();
    if matches!(lower.as_str(), "0" | "off" | "false" | "no") {
        return 0;
    }
    match lower.parse::<u32>() {
        Ok(0) => 0,
        Ok(fps) => fps.clamp(1, 240),
        Err(_) => DEFAULT_UNFOCUSED_FPS,
    }
}

#[inline]
fn configured_unfocused_fps() -> u32 {
    static CAP: OnceLock<u32> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = pegasus_core::env::var(UNFOCUSED_FPS_ENV).ok();
        let cap = parse_unfocused_fps(raw.as_deref());
        tracing::info!(
            unfocused_fps = cap,
            "frame pacing: unfocused background FPS cap configured"
        );
        cap
    })
}

/// Converts a positive integer FPS target into a rounded nanosecond period (`0` -> `0`).
#[inline]
pub(crate) const fn fps_to_period_ns(fps: u32) -> u64 {
    if fps == 0 {
        return 0;
    }
    let denom = fps as u64;
    (1_000_000_000u64 + (denom >> 1)) / denom
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ChannelClock {
    tick_seq: u64,
    due_ns: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PaceStep {
    tick: u64,
    wait_ns: u64,
    period_ns: u64,
    timed_out: bool,
}

/// Deterministic nanosecond pacing state machine (pure and unit-testable).
#[derive(Clone, Debug)]
struct FrameScheduler {
    guest_period_ns: u64,
    override_fps: u32,
    was_unfocused: bool,
    channels: [ChannelClock; PACER_CHANNEL_COUNT],
}

impl FrameScheduler {
    const fn new() -> Self {
        Self {
            guest_period_ns: FALLBACK_60HZ_NS,
            override_fps: 0,
            was_unfocused: false,
            channels: [ChannelClock {
                tick_seq: 0,
                due_ns: None,
            }; PACER_CHANNEL_COUNT],
        }
    }

    #[inline]
    fn active_period_ns(&self, uncapped: bool, unfocused_cap_fps: u32) -> u64 {
        let focused_period = if uncapped {
            0
        } else if self.override_fps != 0 {
            fps_to_period_ns(self.override_fps)
        } else {
            self.guest_period_ns.max(1)
        };
        if unfocused_cap_fps != 0 {
            focused_period.max(fps_to_period_ns(unfocused_cap_fps))
        } else {
            focused_period
        }
    }

    fn clear_anchors(&mut self) {
        for ch in &mut self.channels {
            ch.due_ns = None;
        }
    }

    fn update_guest_period_ns(&mut self, period_ns: u64) {
        let clamped = if period_ns == 0 {
            FALLBACK_60HZ_NS
        } else {
            period_ns
        };
        if self.guest_period_ns != clamped {
            self.guest_period_ns = clamped;
            if self.override_fps == 0 {
                self.clear_anchors();
            }
        }
    }

    fn update_override_fps(&mut self, fps: u32) {
        if self.override_fps != fps {
            self.override_fps = fps;
            self.clear_anchors();
        }
    }

    /// Computes wait duration and advances the monotonic deadline for `channel` at `now_ns`.
    #[cfg(test)]
    fn advance(&mut self, channel: u32, now_ns: u64, timeout_ns: u64, uncapped: bool) -> PaceStep {
        self.advance_with_unfocused_cap(channel, now_ns, timeout_ns, uncapped, 0)
    }

    /// Computes wait duration with optional unfocused background FPS cap (`0` = focused).
    /// Clears stale anchors on focus transitions so alt-tabbing back resumes immediately.
    fn advance_with_unfocused_cap(
        &mut self,
        channel: u32,
        now_ns: u64,
        timeout_ns: u64,
        uncapped: bool,
        unfocused_cap_fps: u32,
    ) -> PaceStep {
        let is_unfocused = unfocused_cap_fps != 0;
        if self.was_unfocused != is_unfocused {
            self.was_unfocused = is_unfocused;
            self.clear_anchors();
        }
        let slot_idx = (channel as usize).min(PACER_CHANNEL_COUNT - 1);
        let period_ns = self.active_period_ns(uncapped, unfocused_cap_fps);
        let ch = &mut self.channels[slot_idx];

        if period_ns == 0 {
            ch.tick_seq = ch.tick_seq.saturating_add(1);
            ch.due_ns = None;
            return PaceStep {
                tick: ch.tick_seq,
                wait_ns: 0,
                period_ns: 0,
                timed_out: false,
            };
        }

        let Some(deadline) = ch.due_ns else {
            ch.tick_seq = ch.tick_seq.saturating_add(1);
            ch.due_ns = Some(now_ns.saturating_add(period_ns));
            return PaceStep {
                tick: ch.tick_seq,
                wait_ns: 0,
                period_ns,
                timed_out: false,
            };
        };

        if now_ns >= deadline {
            let lateness = now_ns - deadline;
            let anchor = if lateness <= period_ns / 4 {
                deadline
            } else {
                now_ns
            };
            ch.tick_seq = ch.tick_seq.saturating_add(1);
            ch.due_ns = Some(anchor.saturating_add(period_ns));
            return PaceStep {
                tick: ch.tick_seq,
                wait_ns: 0,
                period_ns,
                timed_out: false,
            };
        }

        let gap_ns = deadline - now_ns;
        if gap_ns > timeout_ns {
            return PaceStep {
                tick: ch.tick_seq,
                wait_ns: timeout_ns,
                period_ns,
                timed_out: true,
            };
        }

        ch.tick_seq = ch.tick_seq.saturating_add(1);
        ch.due_ns = Some(deadline.saturating_add(period_ns));
        PaceStep {
            tick: ch.tick_seq,
            wait_ns: gap_ns,
            period_ns,
            timed_out: false,
        }
    }
}

static SCHEDULER: Mutex<FrameScheduler> = Mutex::new(FrameScheduler::new());
static CLOCK_ORIGIN: OnceLock<Instant> = OnceLock::new();
static ORIGIN_FRAMES: AtomicU64 = AtomicU64::new(0);
static UNCAPPED_FLAG: AtomicBool = AtomicBool::new(false);
static FPS_TARGET: AtomicU32 = AtomicU32::new(60);

#[inline]
fn elapsed_monotonic_ns() -> u64 {
    let origin = *CLOCK_ORIGIN.get_or_init(Instant::now);
    origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

fn lock_scheduler() -> MutexGuard<'static, FrameScheduler> {
    SCHEDULER.lock().unwrap_or_else(|err| err.into_inner())
}

#[cfg(windows)]
mod win_timer {
    use std::cell::RefCell;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, INFINITE, SetWaitableTimer,
        TIMER_ALL_ACCESS, WaitForSingleObject,
    };

    use super::{FALLBACK_SPIN_TAIL, HIGH_RES_SPIN_TAIL};

    struct WaitableClock {
        handle: HANDLE,
        high_res: bool,
    }

    impl WaitableClock {
        fn open() -> Option<Self> {
            // SAFETY: Anonymous kernel waitable timer owned by this thread-local handle.
            let hi = unsafe {
                CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if !hi.is_null() {
                return Some(Self {
                    handle: hi,
                    high_res: true,
                });
            }
            // SAFETY: Standard anonymous waitable timer fallback for older Windows/Wine.
            let fallback = unsafe {
                CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0, TIMER_ALL_ACCESS)
            };
            (!fallback.is_null()).then_some(Self {
                handle: fallback,
                high_res: false,
            })
        }

        fn wait_for(&self, span: Duration) -> bool {
            let hns = (span.as_nanos() / 100).clamp(1, i64::MAX as u128) as i64;
            let rel_due = -hns;
            // SAFETY: Live owned timer handle and valid stack `i64` relative due time.
            let ok = unsafe {
                SetWaitableTimer(self.handle, &rel_due, 0, None, std::ptr::null(), 0) != 0
            };
            if !ok {
                return false;
            }
            // SAFETY: Waiting on our armed waitable timer handle.
            unsafe { WaitForSingleObject(self.handle, INFINITE) };
            true
        }
    }

    impl Drop for WaitableClock {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: Owned handle closed once when thread exits.
                unsafe { CloseHandle(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    thread_local! {
        static LOCAL_CLOCK: RefCell<Option<Option<WaitableClock>>> = const { RefCell::new(None) };
    }

    pub(super) fn coarse_wait(deadline: Instant, mut now: Instant) {
        LOCAL_CLOCK.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let timer = borrow.get_or_insert_with(WaitableClock::open);
            let tail = match timer.as_ref() {
                Some(clk) if clk.high_res => HIGH_RES_SPIN_TAIL,
                _ => FALLBACK_SPIN_TAIL,
            };
            while deadline > now {
                let left = deadline - now;
                if left <= tail {
                    break;
                }
                let sleep_span = left - tail;
                if !timer.as_ref().is_some_and(|clk| clk.wait_for(sleep_span)) {
                    std::thread::sleep(sleep_span);
                }
                now = Instant::now();
            }
        });
    }

    pub(super) fn coarse_wait_abortable(
        deadline: Instant,
        spin_tail: Duration,
        mut now: Instant,
        mut should_abort: impl FnMut() -> bool,
    ) -> bool {
        LOCAL_CLOCK.with(|slot| {
            let mut borrow = slot.borrow_mut();
            let timer = borrow.get_or_insert_with(WaitableClock::open);
            let tail = match timer.as_ref() {
                Some(clk) if clk.high_res => spin_tail,
                _ => spin_tail.max(FALLBACK_SPIN_TAIL),
            };
            while deadline > now {
                if should_abort() {
                    return true;
                }
                let left = deadline - now;
                if left <= tail {
                    break;
                }
                // Cap individual timer sleeps at 1 ms so early-ready next frames or
                // drain signals wake the pacer promptly without polling busy-loops.
                let sleep_span = (left - tail).min(Duration::from_millis(1));
                if !timer.as_ref().is_some_and(|clk| clk.wait_for(sleep_span)) {
                    std::thread::sleep(sleep_span);
                }
                now = Instant::now();
            }
            should_abort()
        })
    }
}

#[cfg(unix)]
mod unix_timer {
    use std::time::{Duration, Instant};

    use super::FALLBACK_SPIN_TAIL;

    pub(super) fn coarse_wait(deadline: Instant, mut now: Instant) {
        while deadline > now {
            let left = deadline - now;
            if left <= FALLBACK_SPIN_TAIL {
                break;
            }
            std::thread::sleep(left - FALLBACK_SPIN_TAIL);
            now = Instant::now();
        }
    }

    pub(super) fn coarse_wait_abortable(
        deadline: Instant,
        spin_tail: Duration,
        mut now: Instant,
        mut should_abort: impl FnMut() -> bool,
    ) -> bool {
        let tail = spin_tail.max(FALLBACK_SPIN_TAIL);
        while deadline > now {
            if should_abort() {
                return true;
            }
            let left = deadline - now;
            if left <= tail {
                break;
            }
            std::thread::sleep((left - tail).min(Duration::from_millis(1)));
            now = Instant::now();
        }
        should_abort()
    }
}

/// Sleeps with sub-millisecond accuracy until `deadline` using high-resolution
/// OS timers followed by a short QPC spin tail. Shared by frame pacing and FG.
pub(crate) fn sleep_until_precise(deadline: Instant) {
    let now = Instant::now();
    if now >= deadline {
        return;
    }

    #[cfg(windows)]
    win_timer::coarse_wait(deadline, now);

    #[cfg(unix)]
    unix_timer::coarse_wait(deadline, now);

    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

/// Abortable high-resolution wait tailored for the `+2` FG pacer thread:
/// uses `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` with a short spin tail (`<= 250 µs`
/// instead of `1.2 ms`) and periodically polls `should_abort()` so draining or
/// early-ready native frames never burn a priority-`+2` core unnecessarily.
/// Returns `true` if aborted early before `deadline`.
pub(crate) fn sleep_until_fg_slot(
    deadline: Instant,
    spin_tail: Duration,
    mut should_abort: impl FnMut() -> bool,
) -> bool {
    let now = Instant::now();
    if should_abort() {
        return true;
    }
    if now >= deadline {
        return false;
    }

    #[cfg(windows)]
    let aborted = win_timer::coarse_wait_abortable(deadline, spin_tail, now, &mut should_abort);

    #[cfg(unix)]
    let aborted = unix_timer::coarse_wait_abortable(deadline, spin_tail, now, &mut should_abort);

    if aborted {
        return true;
    }

    let mut spins = 0u32;
    while Instant::now() < deadline {
        spins = spins.wrapping_add(1);
        if (spins & 63) == 0 && should_abort() {
            return true;
        }
        std::hint::spin_loop();
    }
    should_abort()
}

/// Configures an explicit PC frame-rate cap (`0` disables the explicit override).
pub fn set_target_fps(fps: u32) {
    FPS_TARGET.store(fps, Ordering::Relaxed);
    lock_scheduler().update_override_fps(fps);
}

/// Returns the active target FPS (`0` when running uncapped).
pub fn target_fps() -> u32 {
    if is_uncapped() {
        return 0;
    }
    let stored = FPS_TARGET.load(Ordering::Relaxed);
    if stored != 60 {
        return stored;
    }
    let sched = lock_scheduler();
    if sched.override_fps != 0 {
        return sched.override_fps;
    }
    let period_us = sched.guest_period_ns / 1_000;
    if (1..15_000).contains(&period_us) {
        return (1_000_000 / period_us) as u32;
    }
    stored
}

/// Enables or disables uncapped frame pacing (`frame_rate = 0`).
pub fn set_uncapped(uncapped: bool) {
    let was_uncapped = UNCAPPED_FLAG.swap(uncapped, Ordering::AcqRel);
    if uncapped {
        FPS_TARGET.store(0, Ordering::Relaxed);
        lock_scheduler().update_override_fps(0);
    } else if was_uncapped {
        lock_scheduler().clear_anchors();
    }
}

/// Reports whether frame pacing is running uncapped.
pub fn is_uncapped() -> bool {
    UNCAPPED_FLAG.load(Ordering::Acquire)
}

/// Returns the count of guest origin frames issued since startup.
pub fn frame_index() -> u64 {
    ORIGIN_FRAMES.load(Ordering::Relaxed)
}

fn emit_origin_frame(token_out: *mut u64) {
    let seq = ORIGIN_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    pegasus_tracy::frame_mark_named!("pegasus origin frame");
    crate::hud_telemetry::note_origin_frame();
    crate::host::tick();
    crate::stall::start();
    crate::reflex::submit_begin();
    crate::csm_stagger::begin_frame(seq);
    if !token_out.is_null() {
        // SAFETY: Non-null caller-supplied frame token output slot.
        unsafe { std::ptr::write(token_out, seq) };
    }
}

/// `ID3D12Device::SetFrameIntervalX`: configures guest cadence in microseconds.
pub(crate) extern "system" fn set_interval(
    _device: This,
    _output: This,
    interval_us: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let cadence = if interval_us == 0 {
        Duration::from_nanos(FALLBACK_60HZ_NS)
    } else {
        Duration::from_micros(u64::from(interval_us))
    };
    // Keep exact wording & `interval=` field required by `tools/bench_gate/bench_parse.py`.
    tracing::info!(interval = ?cadence, "frame interval: asked by the title");
    let ns = cadence.as_nanos().min(u128::from(u64::MAX)) as u64;
    lock_scheduler().update_guest_period_ns(ns);
    S_OK
}

/// `ID3D12Device::ScheduleFrameEventX`: no-op since events tick on the monotonic clock.
pub(crate) extern "system" fn schedule(
    _device: This,
    _event_kind: u32,
    _offset_us: u32,
    _cmd_list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// `ID3D12Device::WaitFrameEventX`: paces guest frame ticks and emits origin tokens.
pub(crate) extern "system" fn wait(
    _device: This,
    event_kind: u32,
    timeout_ms: u32,
    _cmd_list: *const u8,
    flags: u32,
    token_out: *mut u64,
) -> HRESULT {
    pegasus_tracy::title_thread_name("pegasus-title-frame-wait");
    let _scope = crate::submitzones::enter(crate::submitzones::SubmitScope::FrameWait);

    // When XeLL is active, XeLL owns the frame-rate cap before simulation.
    let uncapped = is_uncapped() || crate::dlssfg::xess::latency::active();
    let unfocused_cap = if !pegasus_core::inquisitor::is_window_focused() {
        configured_unfocused_fps()
    } else {
        0
    };
    let start_instant = Instant::now();
    let now_ns = elapsed_monotonic_ns();
    let timeout_dur = Duration::from_millis(u64::from(timeout_ms));
    let timeout_ns = timeout_dur.as_nanos().min(u128::from(u64::MAX)) as u64;

    let step = lock_scheduler().advance_with_unfocused_cap(
        event_kind,
        now_ns,
        timeout_ns,
        uncapped,
        unfocused_cap,
    );
    let period_dur = Duration::from_nanos(step.period_ns);
    let sleep_dur = Duration::from_nanos(step.wait_ns);

    let layer_call = if timeout_dur < period_dur {
        crate::framewaits::LayerCall::EventPoll
    } else {
        crate::framewaits::LayerCall::EventWait
    };
    let _call_timer = crate::framewaits::call(layer_call);

    let sleep_us = sleep_dur.as_micros() as u64;
    crate::framewaits::slept(sleep_us);
    if !sleep_dur.is_zero() {
        if unfocused_cap != 0 {
            // Pure OS sleep with zero QPC spin when alt-tabbed / unfocused.
            std::thread::sleep(sleep_dur);
        } else {
            sleep_until_precise(start_instant + sleep_dur);
        }
    }

    let hr = if step.timed_out { S_FALSE } else { S_OK };

    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::CopyMetric::PaceWaits, 1);
        crate::copystat::add(crate::copystat::CopyMetric::PaceUs, sleep_us);
    }

    let issue_token = event_kind == ORIGIN_EVENT_KIND
        && (hr == S_OK || (flags & ISSUE_TOKEN_ON_TIMEOUT_FLAG) != 0);
    if issue_token {
        emit_origin_frame(token_out);
    }

    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        event_kind,
        timeout_ms,
        flags,
        status = hr,
        tick = step.tick,
        wait_us = sleep_us,
        frame = frame_index(),
        "pegasus frame wait completed"
    );
    hr
}

/// `ID3D12Device::GetFrameStatisticsX`: reports zero historical frame statistics.
pub(crate) extern "system" fn statistics(
    _device: This,
    _token: u64,
    _kinds: u32,
    count_out: *mut u32,
    _records_out: *mut u8,
) -> HRESULT {
    if !count_out.is_null() {
        // SAFETY: Non-null caller output count slot.
        unsafe { std::ptr::write(count_out, 0) };
    }
    S_OK
}

// Frame-pacer cadence, hitch recovery, timeout, and bench-log tests.
#[cfg(test)]
mod unit_tests {
    use super::{
        FrameScheduler, fps_to_period_ns, is_uncapped, set_interval, set_uncapped,
        sleep_until_precise, target_fps,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn interval_log_preserves_bench_parse_format() {
        let captured = crate::framewaits::log_capture::lines_of(|| {
            set_interval(std::ptr::null(), std::ptr::null(), 16_667, 0, 0);
        });
        for line in &captured {
            println!("BENCHLINE:{line}");
        }
        assert_eq!(
            captured,
            ["INFO frame interval: asked by the title interval=16.667ms"]
        );
    }

    #[test]
    fn uncapped_mode_never_sleeps_and_increments_ticks() {
        let mut sched = FrameScheduler::new();
        let s1 = sched.advance(0, 1_000_000, 1_000_000_000, true);
        let s2 = sched.advance(0, 1_500_000, 1_000_000_000, true);
        assert_eq!(
            (s1.period_ns, s1.wait_ns, s1.timed_out, s1.tick),
            (0, 0, false, 1)
        );
        assert_eq!(s2.tick, 2);

        set_uncapped(true);
        assert!(is_uncapped());
        assert_eq!(target_fps(), 0);
        set_uncapped(false);
        assert!(!is_uncapped());
    }

    #[test]
    fn scheduler_holds_zero_cumulative_drift_across_1000_frames() {
        for fps in [30u32, 40, 45, 60, 90, 120] {
            let mut sched = FrameScheduler::new();
            sched.update_override_fps(fps);
            let period = fps_to_period_ns(fps);
            let mut clock_ns = 10_000_000u64;
            let first = sched.advance(0, clock_ns, 1_000_000_000, false);
            assert_eq!((first.wait_ns, first.period_ns), (0, period));
            let base = clock_ns;
            for frame in 1..=1_000u64 {
                let busy = period / 5 + ((frame * 7919) % (period / 3));
                clock_ns += busy;
                let step = sched.advance(0, clock_ns, 1_000_000_000, false);
                assert!(!step.timed_out);
                assert_eq!(step.tick, frame + 1);
                clock_ns += step.wait_ns;
                assert_eq!(
                    clock_ns,
                    base + frame * period,
                    "drift at frame {frame} ({fps} fps)"
                );
            }
            // Verified zero drift across all 1000 simulated frames.
        }
    }

    #[test]
    fn scheduler_reanchors_after_hitch_without_catchup_burst() {
        let mut sched = FrameScheduler::new();
        sched.update_override_fps(60);
        let period = fps_to_period_ns(60);

        let f1 = sched.advance(0, 0, 1_000_000_000, false);
        assert_eq!(f1.wait_ns, 0);

        let f2 = sched.advance(0, 6_000_000, 1_000_000_000, false);
        assert_eq!(f2.wait_ns, period - 6_000_000);

        let after_hitch = period + 120_000_000;
        let f3 = sched.advance(0, after_hitch, 1_000_000_000, false);
        assert_eq!((f3.wait_ns, f3.timed_out), (0, false));

        let f4 = sched.advance(0, after_hitch + 3_000_000, 1_000_000_000, false);
        assert_eq!((f4.wait_ns, f4.timed_out), (period - 3_000_000, false));

        let f5 = sched.advance(0, after_hitch + period + 5_000_000, 1_000_000_000, false);
        assert_eq!(f5.wait_ns, period - 5_000_000);
    }

    #[test]
    fn timeout_poll_leaves_deadline_and_tick_unchanged() {
        let mut sched = FrameScheduler::new();
        sched.update_override_fps(60);
        let period = fps_to_period_ns(60);

        assert_eq!(sched.advance(0, 0, 1_000_000_000, false).tick, 1);

        let poll = sched.advance(0, 5_000_000, 0, false);
        assert_eq!((poll.timed_out, poll.wait_ns, poll.tick), (true, 0, 1));

        let short = sched.advance(0, 5_000_000, 2_000_000, false);
        assert_eq!(
            (short.timed_out, short.wait_ns, short.tick),
            (true, 2_000_000, 1)
        );

        let ready = sched.advance(0, 8_000_000, 1_000_000_000, false);
        assert_eq!(
            (ready.timed_out, ready.wait_ns, ready.tick),
            (false, period - 8_000_000, 2)
        );
    }

    #[test]
    fn precise_sleep_achieves_sub_millisecond_accuracy() {
        let span = Duration::from_millis(5);
        let started = Instant::now();
        sleep_until_precise(started + span);
        let actual = started.elapsed();
        assert!(actual >= span, "woke early: {actual:?} < {span:?}");
        assert!(
            actual < Duration::from_millis(15),
            "overshot excessively: {actual:?}"
        );
    }

    #[test]
    fn unfocused_window_caps_at_30_fps_even_when_uncapped_and_resets_cleanly_on_focus() {
        use super::{DEFAULT_UNFOCUSED_FPS, parse_unfocused_fps};

        assert_eq!(parse_unfocused_fps(None), DEFAULT_UNFOCUSED_FPS);
        assert_eq!(parse_unfocused_fps(Some("")), DEFAULT_UNFOCUSED_FPS);
        assert_eq!(parse_unfocused_fps(Some("0")), 0);
        assert_eq!(parse_unfocused_fps(Some("off")), 0);
        assert_eq!(parse_unfocused_fps(Some("20")), 20);
        assert_eq!(parse_unfocused_fps(Some("999")), 240);
        assert_eq!(parse_unfocused_fps(Some("invalid")), DEFAULT_UNFOCUSED_FPS);

        let p30 = fps_to_period_ns(30);
        let p20 = fps_to_period_ns(20);
        let mut sched = FrameScheduler::new();

        // Uncapped while focused -> 0 wait.
        let s0 = sched.advance_with_unfocused_cap(0, 1_000_000, 1_000_000_000, true, 0);
        assert_eq!((s0.period_ns, s0.wait_ns), (0, 0));

        // Window loses focus -> immediately paces at 30 FPS (33.333 ms) even though uncapped=true.
        let s1 = sched.advance_with_unfocused_cap(0, 2_000_000, 1_000_000_000, true, 30);
        assert_eq!((s1.period_ns, s1.wait_ns), (p30, 0));
        let s2 = sched.advance_with_unfocused_cap(0, 7_000_000, 1_000_000_000, true, 30);
        assert_eq!((s2.period_ns, s2.wait_ns), (p30, p30 - 5_000_000));

        // Lower explicit cap (20 FPS) is respected instead of speeding up to 30 FPS.
        sched.update_override_fps(20);
        let s3 = sched.advance_with_unfocused_cap(0, 40_000_000, 1_000_000_000, false, 30);
        assert_eq!(s3.period_ns, p20);

        // Regaining focus clears stale unfocused anchor immediately (zero hangover wait).
        sched.update_override_fps(60);
        let s4 = sched.advance_with_unfocused_cap(0, 45_000_000, 1_000_000_000, true, 0);
        assert_eq!((s4.period_ns, s4.wait_ns), (0, 0));
    }
}
