//! Clean-room lock-free Frame Generation Latency Lead Pacer (`FgLatencyLeadPacer`).
//!
//! When Multi-Frame Generation (`2x–6x`) is active, NVIDIA Reflex counts synthesized
//! presents alongside native presents and stops throttling CPU simulation submission,
//! allowing the CPU to run 2–3 native frames ahead of the GPU and inflating
//! click-to-photon latency.
//!
//! [`FgLatencyLeadPacer`] measures actual GPU batch submission-to-completion lead
//! (`eval_fence` submit -> `eval_fence` complete) via a lock-free atomic ring buffer,
//! clamps lead error at `1.75x` the smoothed native frame interval, and applies a
//! slew-rate-limited proportional feedback law with a `[1.10x, 1.25x]` hysteresis
//! deadband so CPU simulation converges smoothly with zero oscillation and zero
//! GPU starvation.
//!
//! Strict NO-OP invariant:
//! - When Frame Generation is OFF (`fg_active == false`) or `PEGASUS_FG_LEAD_PACER=0`,
//!   [`pace_sim_tick`] exits on a single relaxed atomic load without sleeping or locking.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Environment switch (`PEGASUS_FG_LEAD_PACER=0|off|false|no` disables pacing cleanly).
pub const FG_LEAD_PACER_ENV: &str = "PEGASUS_FG_LEAD_PACER";

/// Power-of-two ring size storing recent `(eval_fence, submit_timestamp_ns)` pairs.
const SUBMIT_RING_LEN: usize = 16;
const SUBMIT_RING_MASK: usize = SUBMIT_RING_LEN - 1;

/// Clamped bounds for the native GPU frame interval (`4 ms..=160 ms`).
const MIN_FRAME_INTERVAL_NS: u64 = 4_000_000;
const MAX_FRAME_INTERVAL_NS: u64 = 160_000_000;

/// Hard upper clamp on effective GPU lead (`1.75x` target frame interval = `7 / 4`).
const LEAD_CLAMP_NUM: u64 = 7;
const LEAD_CLAMP_DEN: u64 = 4;

/// Hysteresis deadband around ideal pipeline lead (`[1.10x, 1.25x]` frame interval):
/// - Below `1.10x`: GPU is close to draining -> rapidly release CPU pacing sleep.
/// - Inside `[1.10x, 1.25x]`: hold current pacing offset steady (zero oscillation).
/// - Above `1.25x`: smoothly increase CPU pacing sleep up to the clamped cap.
const HYSTERESIS_LOW_PCT: u64 = 110;
const HYSTERESIS_HIGH_PCT: u64 = 125;

/// Absolute per-tick sleep ceiling (`10 ms`) and relative ceiling (`0.75x` frame interval).
/// Kept strictly bounded so pacing can still pull 1.85x lead into `[1.10x, 1.25x]` at 60 FPS
/// without ever compounding a CPU/streaming hitch into a stutter spiral.
const MAX_SLEEP_PCT: u64 = 75;
const MAX_SLEEP_ABS_NS: u64 = 10_000_000;

/// Sub-100 us pacing targets are skipped to avoid timer wake overhead.
const MIN_EFFECTIVE_SLEEP_NS: u64 = 100_000;

/// Maximum staleness (`250 ms`) before pacing automatically decays to zero during
/// loading screens, cutscenes, or pauses.
const STALE_SAMPLE_WINDOW_NS: u64 = 250_000_000;

/// Snapshot of [`FgLatencyLeadPacer`] metrics for diagnostics and unit tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FgLeadTelemetry {
    pub active: bool,
    pub extra_frames: u32,
    pub target_interval_us: u64,
    pub smoothed_lead_us: u64,
    pub pace_delay_us: u64,
    pub samples: u64,
    pub paced_ticks: u64,
    pub total_paced_us: u64,
    pub reflex_yielded_ticks: u64,
}

/// Pure Reflex-yield predicate: whenever NVIDIA Reflex LowLatency2 pre-tick driver
/// pacing is active and driver-accepted, `fg_lead` yields simulation pacing directly
/// to Reflex so two independent pacers never stack conflicting sleep sawtooth.
/// AMD, Intel, and non-Reflex sessions automatically run the clean-room lead pacer.
#[inline]
pub(crate) const fn should_yield_to_reflex(reflex_pacing_active: bool) -> bool {
    reflex_pacing_active
}

/// Pure, deterministic control step output for unit-testing convergence & stability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlStepResult {
    pub clamped_lead_ns: u64,
    pub next_ema_lead_ns: u64,
    pub next_pace_delay_ns: u64,
    pub in_deadband: bool,
}

/// Pure adaptive feedback lead control step (zero I/O, zero locks, integer nanoseconds):
/// - Clamps observed GPU submission-to-completion lead at `1.75x` target frame interval.
/// - Smooths measured lead with asymmetric EWMA (faster downward decay to avoid GPU bubbles).
/// - Applies `[1.10x, 1.25x]` hysteresis deadband + slew-rate-limited proportional feedback.
pub(crate) fn compute_lead_control_step(
    prev_ema_lead_ns: u64,
    prev_pace_delay_ns: u64,
    observed_lead_ns: u64,
    raw_interval_ns: u64,
    has_prior_sample: bool,
) -> ControlStepResult {
    let interval = raw_interval_ns.clamp(MIN_FRAME_INTERVAL_NS, MAX_FRAME_INTERVAL_NS);
    let max_lead_ns = (interval.saturating_mul(LEAD_CLAMP_NUM)) / LEAD_CLAMP_DEN;
    let clamped_lead_ns = observed_lead_ns.min(max_lead_ns);

    let next_ema_lead_ns = if !has_prior_sample {
        clamped_lead_ns
    } else if clamped_lead_ns > prev_ema_lead_ns {
        // 25% upward EWMA absorbs single-frame GPU hitches cleanly.
        (prev_ema_lead_ns
            .saturating_mul(3)
            .saturating_add(clamped_lead_ns))
            / 4
    } else {
        // 33% downward EWMA releases sleep quickly when GPU catches up.
        (prev_ema_lead_ns
            .saturating_mul(2)
            .saturating_add(clamped_lead_ns))
            / 3
    };

    let low_band = (interval.saturating_mul(HYSTERESIS_LOW_PCT)) / 100;
    let high_band = (interval.saturating_mul(HYSTERESIS_HIGH_PCT)) / 100;
    let max_sleep = ((interval.saturating_mul(MAX_SLEEP_PCT)) / 100).min(MAX_SLEEP_ABS_NS);

    let (next_pace_delay_ns, in_deadband) = if next_ema_lead_ns > high_band {
        let excess = next_ema_lead_ns - high_band;
        // Proportional gain 0.25, slew-limited to <= 12.5% of frame interval per update.
        let step = (excess / 4).min((interval / 8).max(1));
        (
            prev_pace_delay_ns.saturating_add(step).min(max_sleep),
            false,
        )
    } else if next_ema_lead_ns < low_band {
        let deficit = low_band - next_ema_lead_ns;
        // Faster release gain 0.50, slew-limited to <= 33% of frame interval per update.
        let step = (deficit / 2).min((interval / 3).max(1));
        (prev_pace_delay_ns.saturating_sub(step), false)
    } else {
        (prev_pace_delay_ns.min(max_sleep), true)
    };

    ControlStepResult {
        clamped_lead_ns,
        next_ema_lead_ns,
        next_pace_delay_ns,
        in_deadband,
    }
}

struct SubmitStampSlot {
    fence_tag: AtomicU64,
    submit_ns: AtomicU64,
}

impl SubmitStampSlot {
    const fn empty() -> Self {
        Self {
            fence_tag: AtomicU64::new(0),
            submit_ns: AtomicU64::new(0),
        }
    }
}

/// Lock-free adaptive feedback lead controller pacing CPU simulation under Multi-FG.
pub struct FgLatencyLeadPacer {
    fg_active: AtomicBool,
    extra_frames: AtomicU32,
    target_interval_ns: AtomicU64,
    smoothed_lead_ns: AtomicU64,
    pace_delay_ns: AtomicU64,
    last_complete_ns: AtomicU64,
    samples: AtomicU64,
    paced_ticks: AtomicU64,
    total_paced_us: AtomicU64,
    reflex_yielded_ticks: AtomicU64,
    submit_ring: [SubmitStampSlot; SUBMIT_RING_LEN],
}

impl FgLatencyLeadPacer {
    pub const fn new() -> Self {
        Self {
            fg_active: AtomicBool::new(false),
            extra_frames: AtomicU32::new(0),
            target_interval_ns: AtomicU64::new(16_667_000),
            smoothed_lead_ns: AtomicU64::new(0),
            pace_delay_ns: AtomicU64::new(0),
            last_complete_ns: AtomicU64::new(0),
            samples: AtomicU64::new(0),
            paced_ticks: AtomicU64::new(0),
            total_paced_us: AtomicU64::new(0),
            reflex_yielded_ticks: AtomicU64::new(0),
            submit_ring: [const { SubmitStampSlot::empty() }; SUBMIT_RING_LEN],
        }
    }

    /// Updates FG active state. Turning FG off immediately clears all pacing state so
    /// non-FG operation incurs zero sleep and zero stale carryover.
    pub fn set_fg_active(&self, active: bool, extra_frames: u32) {
        if !active || extra_frames == 0 {
            self.fg_active.store(false, Ordering::Release);
            self.extra_frames.store(0, Ordering::Relaxed);
            self.reset_feedback();
        } else {
            self.extra_frames.store(extra_frames, Ordering::Relaxed);
            self.fg_active.store(true, Ordering::Release);
        }
    }

    /// Clears transient controller state (e.g. on FG bypass, cutscene, or swap-chain resize).
    pub fn reset_feedback(&self) {
        self.smoothed_lead_ns.store(0, Ordering::Relaxed);
        self.pace_delay_ns.store(0, Ordering::Release);
        self.last_complete_ns.store(0, Ordering::Relaxed);
        self.samples.store(0, Ordering::Relaxed);
        for slot in &self.submit_ring {
            slot.fence_tag.store(0, Ordering::Release);
        }
    }

    /// Records the monotonic submission timestamp of an FG GPU batch (`eval_fence`).
    pub fn record_submit_at(
        &self,
        fence_value: u64,
        target_interval_ns: u64,
        extra_frames: u32,
        now_ns: u64,
    ) {
        if fence_value == 0 || extra_frames == 0 {
            return;
        }
        self.extra_frames.store(extra_frames, Ordering::Relaxed);
        self.target_interval_ns.store(
            target_interval_ns.clamp(MIN_FRAME_INTERVAL_NS, MAX_FRAME_INTERVAL_NS),
            Ordering::Relaxed,
        );
        self.fg_active.store(true, Ordering::Release);

        let slot = &self.submit_ring[(fence_value as usize) & SUBMIT_RING_MASK];
        // Invalidate old tag before writing timestamp, then publish new fence tag.
        slot.fence_tag.store(0, Ordering::Release);
        slot.submit_ns.store(now_ns, Ordering::Relaxed);
        slot.fence_tag.store(fence_value, Ordering::Release);
    }

    /// Records GPU completion of `fence_value`, measures actual batch submission-to-completion
    /// lead, and updates the adaptive feedback controller lock-free.
    pub fn record_complete_at(
        &self,
        fence_value: u64,
        gpu_interval_ns: u64,
        now_ns: u64,
    ) -> Option<ControlStepResult> {
        if fence_value == 0 || !self.fg_active.load(Ordering::Acquire) {
            return None;
        }
        let slot = &self.submit_ring[(fence_value as usize) & SUBMIT_RING_MASK];
        if slot.fence_tag.load(Ordering::Acquire) != fence_value {
            return None;
        }
        let submit_ns = slot.submit_ns.load(Ordering::Relaxed);
        if slot.fence_tag.load(Ordering::Acquire) != fence_value || now_ns < submit_ns {
            return None;
        }

        let observed_lead_ns = now_ns.saturating_sub(submit_ns);
        let interval_ns = if gpu_interval_ns >= MIN_FRAME_INTERVAL_NS {
            gpu_interval_ns.clamp(MIN_FRAME_INTERVAL_NS, MAX_FRAME_INTERVAL_NS)
        } else {
            self.target_interval_ns.load(Ordering::Relaxed)
        };
        self.target_interval_ns
            .store(interval_ns, Ordering::Relaxed);

        // Reject severe CPU/streaming hitch outliers (> 3x native frame interval) and
        // immediately clear any queued sleep so a hitch never feeds back into sim pacing.
        if observed_lead_ns > interval_ns.saturating_mul(3) {
            self.pace_delay_ns.store(0, Ordering::Release);
            self.last_complete_ns.store(now_ns, Ordering::Release);
            return None;
        }

        let prev_samples = self.samples.fetch_add(1, Ordering::Relaxed);
        let prev_ema = self.smoothed_lead_ns.load(Ordering::Relaxed);
        let prev_pace = self.pace_delay_ns.load(Ordering::Relaxed);

        let step = compute_lead_control_step(
            prev_ema,
            prev_pace,
            observed_lead_ns,
            interval_ns,
            prev_samples > 0,
        );
        self.smoothed_lead_ns
            .store(step.next_ema_lead_ns, Ordering::Relaxed);
        self.pace_delay_ns
            .store(step.next_pace_delay_ns, Ordering::Release);
        self.last_complete_ns.store(now_ns, Ordering::Release);
        Some(step)
    }

    /// Computes how many nanoseconds the CPU simulation tick should wait right now (`0` when
    /// FG is off, disabled, yielded to NVIDIA Reflex, or samples are stale).
    #[inline]
    pub fn recommended_sleep_ns_with_reflex(
        &self,
        now_ns: u64,
        enabled: bool,
        reflex_pacing_active: bool,
    ) -> u64 {
        if should_yield_to_reflex(reflex_pacing_active) {
            return 0;
        }
        if !enabled || !self.fg_active.load(Ordering::Acquire) {
            return 0;
        }
        let last_done = self.last_complete_ns.load(Ordering::Acquire);
        if last_done == 0 || now_ns.saturating_sub(last_done) > STALE_SAMPLE_WINDOW_NS {
            return 0;
        }
        let delay = self.pace_delay_ns.load(Ordering::Acquire);
        if delay < MIN_EFFECTIVE_SLEEP_NS {
            0
        } else {
            delay
        }
    }

    /// Computes how many nanoseconds the CPU simulation tick should wait right now when
    /// Reflex is not owning pacing (AMD/Intel/non-Reflex fallback).
    #[inline]
    pub fn recommended_sleep_ns(&self, now_ns: u64, enabled: bool) -> u64 {
        self.recommended_sleep_ns_with_reflex(now_ns, enabled, false)
    }

    /// Returns a lock-free telemetry snapshot.
    pub fn telemetry(&self) -> FgLeadTelemetry {
        FgLeadTelemetry {
            active: self.fg_active.load(Ordering::Relaxed),
            extra_frames: self.extra_frames.load(Ordering::Relaxed),
            target_interval_us: self.target_interval_ns.load(Ordering::Relaxed) / 1_000,
            smoothed_lead_us: self.smoothed_lead_ns.load(Ordering::Relaxed) / 1_000,
            pace_delay_us: self.pace_delay_ns.load(Ordering::Relaxed) / 1_000,
            samples: self.samples.load(Ordering::Relaxed),
            paced_ticks: self.paced_ticks.load(Ordering::Relaxed),
            total_paced_us: self.total_paced_us.load(Ordering::Relaxed),
            reflex_yielded_ticks: self.reflex_yielded_ticks.load(Ordering::Relaxed),
        }
    }
}

impl Default for FgLatencyLeadPacer {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_PACER: FgLatencyLeadPacer = FgLatencyLeadPacer::new();
static CLOCK_ORIGIN: OnceLock<Instant> = OnceLock::new();

#[inline]
fn monotonic_now_ns() -> u64 {
    let origin = *CLOCK_ORIGIN.get_or_init(Instant::now);
    origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

pub(crate) fn parse_env_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[inline]
fn env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var(FG_LEAD_PACER_ENV).ok();
        parse_env_enabled(raw.as_deref())
    })
}

/// Updates live FG state on the global lead pacer.
#[inline]
pub(crate) fn set_fg_active(active: bool, extra_frames: u32) {
    GLOBAL_PACER.set_fg_active(active, extra_frames);
}

/// Clears transient feedback history on FG bypass, cutscene, or swap-chain reset.
#[inline]
pub(crate) fn reset() {
    GLOBAL_PACER.reset_feedback();
}

/// Records submission of a post-FG GPU eval batch (`eval_fence`).
#[inline]
pub(crate) fn record_gpu_submit(fence_value: u64, target_interval: Duration, extra_frames: u32) {
    if !env_enabled() || extra_frames == 0 {
        return;
    }
    let interval_ns = target_interval.as_nanos().min(u128::from(u64::MAX)) as u64;
    GLOBAL_PACER.record_submit_at(fence_value, interval_ns, extra_frames, monotonic_now_ns());
}

/// Records completion of a post-FG GPU eval batch on `pegasus-frame-pacer`.
#[inline]
pub(crate) fn record_gpu_complete(fence_value: u64, gpu_interval: Duration) {
    if !env_enabled() || !GLOBAL_PACER.fg_active.load(Ordering::Relaxed) {
        return;
    }
    let interval_ns = gpu_interval.as_nanos().min(u128::from(u64::MAX)) as u64;
    let _ = GLOBAL_PACER.record_complete_at(fence_value, interval_ns, monotonic_now_ns());
}

/// Called from `reflex::sim_tick_begin()` at the start of every CPU simulation tick.
/// Strictly a single-atomic NO-OP when FG is OFF, and yields immediately when NVIDIA
/// Reflex LowLatency2 pacing is active so two pacers never stack conflicting sleep sawtooth.
/// Returns microseconds slept.
#[inline]
pub(crate) fn pace_sim_tick() -> u64 {
    if !GLOBAL_PACER.fg_active.load(Ordering::Relaxed) {
        return 0;
    }
    let reflex_active = crate::reflex::pacing_active();
    if should_yield_to_reflex(reflex_active) {
        GLOBAL_PACER
            .reflex_yielded_ticks
            .fetch_add(1, Ordering::Relaxed);
        if GLOBAL_PACER.pace_delay_ns.load(Ordering::Relaxed) != 0 {
            GLOBAL_PACER.pace_delay_ns.store(0, Ordering::Release);
        }
        return 0;
    }
    if crate::chronos::current_regime() == crate::chronos::ChronosRegime::CpuStarved {
        return 0;
    }
    let sleep_ns =
        GLOBAL_PACER.recommended_sleep_ns_with_reflex(monotonic_now_ns(), env_enabled(), false);
    if sleep_ns == 0 {
        return 0;
    }
    let _zone = pegasus_tracy::zone!("pegasus FG latency lead pace");
    let _inq_fg = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::FgLead,
        "fg_lead::pace_sim_tick",
        sleep_ns,
    );
    let t0 = Instant::now();
    crate::frame::sleep_until_precise(t0 + Duration::from_nanos(sleep_ns));
    let actual_us = t0.elapsed().as_micros() as u64;
    crate::stall_prof::record_us(crate::stall_prof::StallBucket::FgLeadSleep, actual_us);
    GLOBAL_PACER.paced_ticks.fetch_add(1, Ordering::Relaxed);
    GLOBAL_PACER
        .total_paced_us
        .fetch_add(actual_us, Ordering::Relaxed);
    actual_us
}

/// Returns a lock-free telemetry snapshot from the global FG latency lead pacer.
#[allow(dead_code)]
pub fn telemetry_snapshot() -> FgLeadTelemetry {
    GLOBAL_PACER.telemetry()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    #[test]
    fn strictly_noop_when_fg_is_off_or_disabled() {
        let pacer = FgLatencyLeadPacer::new();
        assert_eq!(pacer.recommended_sleep_ns(100 * MS, true), 0);

        // Even after turning active and building sleep delay, disabling FG resets to strict 0.
        pacer.record_submit_at(1, 16 * MS, 3, 100 * MS);
        let step = pacer
            .record_complete_at(1, 16 * MS, 130 * MS)
            .expect("active sample");
        assert!(step.next_pace_delay_ns > 0);
        assert!(pacer.recommended_sleep_ns(135 * MS, true) > 0);
        assert_eq!(pacer.recommended_sleep_ns(135 * MS, false), 0);

        pacer.set_fg_active(false, 0);
        assert_eq!(pacer.recommended_sleep_ns(135 * MS, true), 0);
        assert!(pacer.record_complete_at(2, 16 * MS, 160 * MS).is_none());

        assert!(parse_env_enabled(None));
        assert!(parse_env_enabled(Some("1")));
        assert!(!parse_env_enabled(Some("0")));
        assert!(!parse_env_enabled(Some("OFF")));
    }

    #[test]
    fn lead_is_clamped_at_1_75x_frame_interval_and_converges_without_oscillation() {
        let frame_ns = 16_000_000u64; // 62.5 FPS native (250 FPS @ 4x MFG)
        let cap_175x = (frame_ns * 7) / 4; // 28.0 ms exact

        // Verify exact 1.75x clamp on huge runaway lead (60 ms -> 28 ms).
        let clamped = compute_lead_control_step(0, 0, 60 * MS, frame_ns, false);
        assert_eq!(clamped.clamped_lead_ns, cap_175x);
        assert_eq!(clamped.next_ema_lead_ns, cap_175x);
        assert!(!clamped.in_deadband);

        // Closed-loop simulation: CPU starts with 1.85x excessive lead (29.6 ms).
        // Each tick's effective lead is reduced by our pacing delay (`lead = raw_lead - pace_delay`).
        let mut ema = 0u64;
        let mut pace = 0u64;
        let mut raw_unpaced_lead = (frame_ns * 185) / 100; // 29.6 ms
        let mut entered_deadband_at = None;
        let mut deadband_pace_samples = Vec::new();

        for tick in 0..120u64 {
            let observed = raw_unpaced_lead.saturating_sub(pace);
            let res = compute_lead_control_step(ema, pace, observed, frame_ns, tick > 0);
            ema = res.next_ema_lead_ns;
            pace = res.next_pace_delay_ns;
            if res.in_deadband {
                entered_deadband_at.get_or_insert(tick);
                deadband_pace_samples.push(pace);
            }
            // Gently perturb raw lead slightly inside deadband tolerance later to test hysteresis.
            if tick == 80 {
                raw_unpaced_lead = raw_unpaced_lead.saturating_add(300_000); // +0.3 ms jitter
            }
        }

        let converged_tick = entered_deadband_at.expect("must converge into deadband");
        assert!(
            converged_tick < 45,
            "convergence too slow: tick {converged_tick}"
        );
        // Once settled in hysteresis deadband, pace delay stays rock-steady (zero oscillation).
        let tail = &deadband_pace_samples[deadband_pace_samples.len().saturating_sub(20)..];
        let min_p = *tail.iter().min().unwrap();
        let max_p = *tail.iter().max().unwrap();
        assert_eq!(
            min_p, max_p,
            "expected zero oscillation in deadband: {tail:?}"
        );

        // Final lead sits strictly inside [1.10x, 1.25x] frame interval.
        let final_lead = raw_unpaced_lead.saturating_sub(pace);
        let low = (frame_ns * 110) / 100;
        let high = (frame_ns * 125) / 100;
        assert!(
            final_lead >= low && final_lead <= high,
            "final_lead={final_lead} outside [{low}, {high}]"
        );
    }

    #[test]
    fn gpu_speedup_releases_sleep_rapidly_and_stale_samples_auto_expire() {
        let pacer = FgLatencyLeadPacer::new();
        let frame_ns = 20 * MS; // 50 FPS native
        let mut t = 1_000 * MS;

        // Pump excessive lead so sleep builds up across 10 frames.
        for f in 1..=10u64 {
            pacer.record_submit_at(f, frame_ns, 5, t);
            let _ = pacer.record_complete_at(f, frame_ns, t + 35 * MS);
            t += frame_ns;
        }
        let peak_sleep = pacer.recommended_sleep_ns(t, true);
        assert!(
            peak_sleep >= 2 * MS,
            "expected built-up sleep: {peak_sleep}"
        );

        // GPU suddenly finishes fast (lead drops to 0.5x = 10 ms): sleep drains cleanly to 0.
        for f in 11..=30u64 {
            pacer.record_submit_at(f, frame_ns, 5, t);
            let _ = pacer.record_complete_at(f, frame_ns, t + 10 * MS);
            t += frame_ns;
        }
        assert_eq!(pacer.recommended_sleep_ns(t, true), 0);

        // A single isolated GPU spike (35 ms) is absorbed by the 25% EWMA without falsely sleeping.
        pacer.record_submit_at(31, frame_ns, 3, t);
        let _ = pacer.record_complete_at(31, frame_ns, t + 35 * MS);
        assert_eq!(pacer.recommended_sleep_ns(t + 40 * MS, true), 0);

        // Sustained excess lead across 5 frames rebuilds non-zero sleep, then >250 ms staleness
        // automatically decays recommendation back to 0.
        let mut last_complete_t = t + 35 * MS;
        for f in 32..=36u64 {
            t += frame_ns;
            pacer.record_submit_at(f, frame_ns, 3, t);
            last_complete_t = t + 35 * MS;
            let _ = pacer.record_complete_at(f, frame_ns, last_complete_t);
        }
        assert!(pacer.recommended_sleep_ns(last_complete_t + 50 * MS, true) > 0);
        assert_eq!(
            pacer.recommended_sleep_ns(last_complete_t + STALE_SAMPLE_WINDOW_NS + 1, true),
            0
        );
    }

    #[test]
    fn ring_wraparound_matches_exact_fence_tags_over_64_frames() {
        let pacer = FgLatencyLeadPacer::new();
        let frame_ns = 16 * MS;
        for f in 1..=64u64 {
            let submit_t = f * 20 * MS;
            pacer.record_submit_at(f, frame_ns, 3, submit_t);
            let res = pacer
                .record_complete_at(f, frame_ns, submit_t + 22 * MS)
                .expect("exact ring slot match");
            assert_eq!(res.clamped_lead_ns, 22 * MS);
        }
        // Mismatched / evicted fence tag is safely ignored.
        assert!(pacer.record_complete_at(1, frame_ns, 2_000 * MS).is_none());
        assert_eq!(pacer.telemetry().samples, 64);
    }

    #[test]
    fn hitch_outlier_clears_pace_delay_and_sleep_cap_stays_at_10ms() {
        let pacer = FgLatencyLeadPacer::new();
        let frame_ns = 16 * MS;
        let mut t = 1_000 * MS;

        // Build up steady pacing sleep up to the 10 ms ceiling.
        for f in 1..=30u64 {
            pacer.record_submit_at(f, frame_ns, 1, t);
            let _ = pacer.record_complete_at(f, frame_ns, t + 30 * MS);
            t += frame_ns;
        }
        let built = pacer.recommended_sleep_ns(t, true);
        assert!(built > 0 && built <= MAX_SLEEP_ABS_NS, "built={built}");

        // Inject an 80 ms (> 3x 16 ms) hitch outlier: must reject sample & zero out sleep immediately.
        pacer.record_submit_at(31, frame_ns, 1, t);
        assert!(
            pacer
                .record_complete_at(31, frame_ns, t + 80 * MS)
                .is_none()
        );
        assert_eq!(pacer.recommended_sleep_ns(t + 85 * MS, true), 0);
    }

    #[test]
    fn yields_directly_to_nvidia_reflex_and_preserves_multivendor_fallback() {
        let pacer = FgLatencyLeadPacer::new();
        let frame_ns = 16 * MS;
        let mut t = 500 * MS;

        for f in 1..=12u64 {
            pacer.record_submit_at(f, frame_ns, 3, t);
            let _ = pacer.record_complete_at(f, frame_ns, t + 28 * MS);
            t += frame_ns;
        }
        let non_reflex_sleep = pacer.recommended_sleep_ns_with_reflex(t, true, false);
        assert!(
            non_reflex_sleep > 0,
            "AMD/Intel/non-Reflex fallback must still pace excessive lead: {non_reflex_sleep}"
        );
        // When NVIDIA Reflex LowLatency2 is active, fg_lead yields immediately (0 ns).
        assert!(should_yield_to_reflex(true));
        assert!(!should_yield_to_reflex(false));
        assert_eq!(pacer.recommended_sleep_ns_with_reflex(t, true, true), 0);
        // Switching Reflex off restores multi-vendor pacing seamlessly.
        assert_eq!(
            pacer.recommended_sleep_ns_with_reflex(t, true, false),
            non_reflex_sleep
        );
    }
}
