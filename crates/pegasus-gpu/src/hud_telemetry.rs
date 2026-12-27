//! Lock-free telemetry backing the Extended `F2` performance HUD's pipeline
//! latency breakdown (`Sim · Submit · Present · Driver · Queue · GPU`) and
//! Graphics/Compute shader-code heap pressure readout.
//!
//! Hot-path hooks (`note_sim_begin`, `note_sim_end`, `note_present_us`,
//! `note_driver_ecl_us`, `note_submit_drain_us`, `note_present_frame`) perform
//! only relaxed atomic loads/stores with zero mutexes, zero heap allocations,
//! and zero extra GPU queries or stalls.
//!
//! On native Windows NVIDIA adapters, the driver shader-code heap ceiling
//! (DRS setting `0x001ABC0F`, default `512 MiB` vs `1024`/`2048 MiB` via
//! `pegasus.exe nv-profile --mb 2048`) is probed read-only once on a background
//! thread and cached in lock-free atomics. AMD, Intel, Wine/Proton, and other
//! adapters never touch `nvapi64.dll` and render a clean vendor-neutral readout.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Once, OnceLock};
use std::time::Instant;

/// Upper clamp (ms) for any single stage sample so Alt-Tab / modal stalls cannot
/// poison the EMA or stacked bar.
pub(crate) const MAX_STAGE_MS: f32 = 500.0;

/// EMA smoothing factor applied per HUD redraw tick (`250 ms`).
const LATENCY_EMA_ALPHA: f32 = 0.25;

/// Default NVIDIA per-process compiled shader-code heap ceiling in MiB (`0x001ABC0F`).
pub(crate) const NVIDIA_DEFAULT_SHADER_HEAP_MB: u32 = 512;

/// Pressure threshold (%) at which Graphics/Compute shader code triggers an amber
/// warning (and `nv-profile --mb 2048` hint when capped at NVIDIA's 512 MiB default).
pub(crate) const SHADER_HEAP_WARN_PCT: f32 = 75.0;

/// Pressure threshold (%) at which shader-code heap pressure escalates to crimson alert.
pub(crate) const SHADER_HEAP_CRIT_PCT: f32 = 90.0;

/// Six-stage color-coded pipeline latency palette (all `max(r, g, b) >= 218` so
/// `blend.hlsl` keeps every segment and legend swatch fully opaque at 50%–70% HUD
/// transparency while backing cards stay translucent).
pub(crate) const STAGE_COLOURS: [[u8; 3]; 6] = [
    [112, 178, 244], // Sim:     sky blue
    [186, 146, 240], // Submit:  lavender violet
    [236, 146, 192], // Present: rose magenta
    [240, 168, 92],  // Driver:  warm amber-orange
    [232, 118, 108], // Queue:   coral red
    [112, 218, 164], // GPU:     emerald mint
];

/// Compact uppercase legend labels matching `STAGE_COLOURS`.
pub(crate) const STAGE_LABELS: [&str; 6] = ["SIM", "SUB", "PRS", "DRV", "QUE", "GPU"];

/// Monotonic microsecond clock origin shared across lock-free telemetry hooks.
#[inline]
pub(crate) fn mono_us() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    origin.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

/// Returns `true` when any telemetry consumer (F2 HUD, Augur Sentinel, or Inquisitor) is active.
/// Single-atomic fast path (`false` = zero work on hot frame hooks).
#[inline]
pub(crate) fn is_tracking_active() -> bool {
    crate::overlay::perf::is_shown()
        || crate::sentinel::is_enabled()
        || pegasus_core::inquisitor::is_enabled()
}

/// Clamps non-finite, negative, or Alt-Tab outlier stage durations cleanly to `0.0..=MAX_STAGE_MS`.
#[inline]
pub(crate) fn sanitize_ms(val: f32) -> f32 {
    if !val.is_finite() || val <= 0.0 {
        0.0
    } else {
        val.min(MAX_STAGE_MS)
    }
}

// ---------------------------------------------------------------------------
// Lock-free per-frame & 1 Hz pipeline latency atomics
// ---------------------------------------------------------------------------

static SIM_START_US: AtomicU64 = AtomicU64::new(0);
static SIM_ACCUM_US: AtomicU64 = AtomicU64::new(0);
static SIM_ACCUM_COUNT: AtomicU64 = AtomicU64::new(0);
static SIM_EVER_OBSERVED: AtomicBool = AtomicBool::new(false);
static LAST_SIM_US: AtomicU64 = AtomicU64::new(0);

static ORIGIN_FRAME_US: AtomicU64 = AtomicU64::new(0);
static ORIGIN_SPAN_ACCUM_US: AtomicU64 = AtomicU64::new(0);
static ORIGIN_SPAN_COUNT: AtomicU64 = AtomicU64::new(0);

static SUBMIT_DRAIN_ACCUM_US: AtomicU64 = AtomicU64::new(0);
static SUBMIT_PREP_MS_BITS: AtomicU32 = AtomicU32::new(u32::MAX);

static PRESENT_ACCUM_US: AtomicU64 = AtomicU64::new(0);
static DRIVER_ECL_ACCUM_US: AtomicU64 = AtomicU64::new(0);
static HUD_FRAMES_IN_WINDOW: AtomicU64 = AtomicU64::new(0);

// Exact cross-vendor wall-clock `SimStart -> real swap.Present() end` accumulators.
static CPU_TO_PRESENT_ACCUM_US: AtomicU64 = AtomicU64::new(0);
static CPU_TO_PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);
static CPU_TO_PRESENT_ASYNC_FG: AtomicBool = AtomicBool::new(false);

// Exact hardware GPU timestamps published by `cardzones` when `PEGASUS_CARD_TIMES=1`.
static CARD_TIMES_PUBLISHED: AtomicBool = AtomicBool::new(false);
static CARD_TIMES_UNSENT_BITS: AtomicU32 = AtomicU32::new(0);
static CARD_TIMES_QUEUED_BITS: AtomicU32 = AtomicU32::new(0);
static CARD_TIMES_GAPS_BITS: AtomicU32 = AtomicU32::new(0);
static CARD_TIMES_GPU_ACTIVE_BITS: AtomicU32 = AtomicU32::new(0);

// Always-on fence-watcher GPU timings published 1 Hz by `host::card_clock` (`CARD_TIMES=0` fallback).
static CARD_CLOCK_PUBLISHED: AtomicBool = AtomicBool::new(false);
static CARD_CLOCK_IDLE_BITS: AtomicU32 = AtomicU32::new(0);
static CARD_CLOCK_HELD_GFX_BITS: AtomicU32 = AtomicU32::new(0);
static CARD_CLOCK_GPU_ACTIVE_BITS: AtomicU32 = AtomicU32::new(0);

static LAST_SNAP_VALID: AtomicBool = AtomicBool::new(false);
static LAST_SNAP_EXACT: AtomicBool = AtomicBool::new(false);
static LAST_SNAP_STAGES_BITS: [AtomicU32; 6] = [const { AtomicU32::new(0) }; 6];
static LAST_SNAP_TOTAL_BITS: AtomicU32 = AtomicU32::new(0);
static LAST_SNAP_REFLEX_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static LAST_SNAP_C2P_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static LAST_HEADLESS_POLL_US: AtomicU64 = AtomicU64::new(0);

/// Returns the most recently published 6-stage pipeline latency snapshot lock-freely
/// (used by Augur Sentinel and F10 `state.json`).
pub(crate) fn latest_latency_snapshot() -> PipelineLatencySnapshot {
    let valid = LAST_SNAP_VALID.load(Ordering::Acquire);
    let stages_ms = std::array::from_fn(|i| f32::from_bits(LAST_SNAP_STAGES_BITS[i].load(Ordering::Relaxed)));
    let reflex_bits = LAST_SNAP_REFLEX_BITS.load(Ordering::Relaxed);
    let reflex_pc_latency_ms = (reflex_bits != u32::MAX).then(|| sanitize_ms(f32::from_bits(reflex_bits)));
    let c2p_bits = LAST_SNAP_C2P_BITS.load(Ordering::Relaxed);
    let cpu_to_present_ms = (c2p_bits != u32::MAX).then(|| sanitize_ms(f32::from_bits(c2p_bits)));
    let total_ms = if valid {
        reflex_pc_latency_ms.unwrap_or_else(|| sanitize_ms(f32::from_bits(LAST_SNAP_TOTAL_BITS.load(Ordering::Relaxed))))
    } else {
        0.0
    };
    PipelineLatencySnapshot {
        valid,
        card_times_exact: LAST_SNAP_EXACT.load(Ordering::Relaxed),
        stages_ms,
        total_ms,
        reflex_pc_latency_ms,
        cpu_to_present_ms,
    }
}

/// Returns the 1-line F2 HUD readout `(value, is_alert)` for PegasusVI Inquisitor
/// (`None` immediately via 1 relaxed atomic load and 0 allocations when OFF).
#[inline]
pub(crate) fn inquisitor_hud_line() -> Option<(String, bool)> {
    pegasus_core::inquisitor::hud_line()
}

/// Records the start of a RAGE simulation tick (called after any Reflex sleep) and returns
/// the monotonic timestamp (`mono_us() + 1`) for end-to-end `SimStart -> PresentEnd` tracking,
/// or `0` when no telemetry consumer is active.
#[inline]
pub(crate) fn note_sim_begin() -> u64 {
    if !is_tracking_active() {
        return 0;
    }
    let ts = mono_us().saturating_add(1);
    SIM_START_US.store(ts, Ordering::Relaxed);
    ts
}

/// Records completion of a real `IDXGISwapChain::Present` call (direct non-FG present or
/// Async FG `FrameSlot::Native` present) paired with the frame's `sim_start_us` token.
#[inline]
pub(crate) fn note_frame_present_end(sim_start_us: u64, async_fg_present: bool) {
    if sim_start_us == 0 {
        return;
    }
    let elapsed = mono_us().saturating_add(1).saturating_sub(sim_start_us);
    if elapsed > 0 && elapsed <= (MAX_STAGE_MS as u64) * 1_000 {
        CPU_TO_PRESENT_ACCUM_US.fetch_add(elapsed, Ordering::Relaxed);
        CPU_TO_PRESENT_COUNT.fetch_add(1, Ordering::Relaxed);
        CPU_TO_PRESENT_ASYNC_FG.store(async_fg_present, Ordering::Relaxed);
    }
}

/// Records the completion of a RAGE simulation tick.
#[inline]
pub(crate) fn note_sim_end() {
    let start = SIM_START_US.swap(0, Ordering::Relaxed);
    if start == 0 {
        return;
    }
    let elapsed = mono_us().saturating_add(1).saturating_sub(start);
    // Reject Alt-Tab / debugger pauses (> 500 ms) from polluting live averages.
    if elapsed <= (MAX_STAGE_MS as u64) * 1_000 {
        SIM_ACCUM_US.fetch_add(elapsed, Ordering::Relaxed);
        SIM_ACCUM_COUNT.fetch_add(1, Ordering::Relaxed);
        LAST_SIM_US.store(elapsed, Ordering::Relaxed);
        SIM_EVER_OBSERVED.store(true, Ordering::Release);
    }
}

/// Records the monotonic timestamp of a guest origin frame tick (`frame.rs`).
#[inline]
pub(crate) fn note_origin_frame() {
    if !crate::overlay::perf::is_shown()
        && !crate::sentinel::is_enabled()
        && !pegasus_core::inquisitor::is_enabled()
    {
        return;
    }
    ORIGIN_FRAME_US.store(mono_us().saturating_add(1), Ordering::Relaxed);
}

/// Records microseconds spent draining async submit packets prior to Present.
#[inline]
pub(crate) fn note_submit_drain_us(us: u64) {
    if us > 0 && us <= (MAX_STAGE_MS as u64) * 1_000 {
        SUBMIT_DRAIN_ACCUM_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Records microseconds spent in SwapChain Present / FG pacer wait for one frame.
#[inline]
pub(crate) fn note_present_us(us: u64) {
    if us > 0 && us <= (MAX_STAGE_MS as u64) * 1_000 {
        PRESENT_ACCUM_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Records microseconds spent inside a host D3D12 `ExecuteCommandLists` driver call.
#[inline]
pub(crate) fn note_driver_ecl_us(us: u64) {
    if us > 0 && us <= (MAX_STAGE_MS as u64) * 1_000 {
        DRIVER_ECL_ACCUM_US.fetch_add(us, Ordering::Relaxed);
    }
}

/// Counts one presented frame into the current HUD telemetry sampling window.
#[inline]
pub(crate) fn note_present_frame() {
    if !is_tracking_active() {
        return;
    }
    HUD_FRAMES_IN_WINDOW.fetch_add(1, Ordering::Relaxed);
    if !SIM_EVER_OBSERVED.load(Ordering::Relaxed) {
        let origin = ORIGIN_FRAME_US.swap(0, Ordering::Relaxed);
        if origin != 0 {
            let span = mono_us().saturating_add(1).saturating_sub(origin);
            if span <= (MAX_STAGE_MS as u64) * 1_000 {
                ORIGIN_SPAN_ACCUM_US.fetch_add(span, Ordering::Relaxed);
                ORIGIN_SPAN_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    // When the F2 HUD is hidden but Sentinel or Inquisitor is active, still keep hardware
    // Reflex PC Latency refreshed at <= 4 Hz without draining the HUD accumulators.
    if !crate::overlay::perf::is_shown() {
        let now_us = mono_us().saturating_add(1);
        let prev = LAST_HEADLESS_POLL_US.load(Ordering::Relaxed);
        if prev == 0 || now_us.saturating_sub(prev) >= 250_000 {
            LAST_HEADLESS_POLL_US.store(now_us, Ordering::Relaxed);
            match crate::reflex::poll_hardware_pc_latency_ms() {
                Some(hw_ms) => {
                    LAST_SNAP_REFLEX_BITS.store(sanitize_ms(hw_ms).to_bits(), Ordering::Relaxed);
                }
                None => {
                    LAST_SNAP_REFLEX_BITS.store(u32::MAX, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Publishes the latest 1 Hz per-frame CPU submission preparation time (`SUBMISSION_US[0]`).
#[inline]
pub(crate) fn publish_second_submit(preparing_ms: f64) {
    let clamped = sanitize_ms(preparing_ms as f32);
    SUBMIT_PREP_MS_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Publishes the latest `PEGASUS_CARD_TIMES=1` hardware MAIN-queue timing breakdown.
#[inline]
pub(crate) fn publish_card_times(
    not_yet_sent_ms: f64,
    sent_not_begun_ms: f64,
    between_lists_ms: f64,
    gpu_active_ms: f64,
) {
    CARD_TIMES_UNSENT_BITS.store(
        sanitize_ms(not_yet_sent_ms as f32).to_bits(),
        Ordering::Relaxed,
    );
    CARD_TIMES_QUEUED_BITS.store(
        sanitize_ms(sent_not_begun_ms as f32).to_bits(),
        Ordering::Relaxed,
    );
    CARD_TIMES_GAPS_BITS.store(
        sanitize_ms(between_lists_ms as f32).to_bits(),
        Ordering::Relaxed,
    );
    CARD_TIMES_GPU_ACTIVE_BITS.store(
        sanitize_ms(gpu_active_ms as f32).to_bits(),
        Ordering::Relaxed,
    );
    CARD_TIMES_PUBLISHED.store(true, Ordering::Release);
}

/// Publishes the latest 1 Hz `CardClock` fence-watcher GPU timing breakdown (`CARD_TIMES=0` fallback).
#[inline]
pub(crate) fn publish_card_clock(idle_ms: f64, held_graphics_ms: f64, gpu_active_est_ms: f64) {
    CARD_CLOCK_IDLE_BITS.store(sanitize_ms(idle_ms as f32).to_bits(), Ordering::Relaxed);
    CARD_CLOCK_HELD_GFX_BITS.store(
        sanitize_ms(held_graphics_ms as f32).to_bits(),
        Ordering::Relaxed,
    );
    CARD_CLOCK_GPU_ACTIVE_BITS.store(
        sanitize_ms(gpu_active_est_ms as f32).to_bits(),
        Ordering::Relaxed,
    );
    CARD_CLOCK_PUBLISHED.store(true, Ordering::Release);
}

/// Raw unsmooth sample of the 6 pipeline latency stages before EMA filtering.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct RawLatencySample {
    pub(crate) sim_ms: f32,
    pub(crate) submit_ms: f32,
    pub(crate) present_ms: f32,
    pub(crate) driver_ms: f32,
    pub(crate) queue_ms: f32,
    pub(crate) gpu_ms: f32,
    /// `true` when `Queue` and `GPU` come from `PEGASUS_CARD_TIMES=1` hardware timestamps;
    /// `false` when gracefully derived from live `CardClock` / GPU busy estimates.
    pub(crate) card_times_exact: bool,
    /// Wall-clock `SimStart -> real swap.Present() end` latency in milliseconds (`None` if
    /// no `sim_tick_begin` -> `Present` pair completed in this sampling window).
    pub(crate) cpu_to_present_ms: Option<f32>,
    /// `true` when `cpu_to_present_ms` was captured after Async FG's `FrameSlot::Native` present
    /// (which already waits on `eval_fence`, so GPU render time is already inside `cpu_to_present_ms`).
    pub(crate) async_fg_present: bool,
    /// Real hardware NVIDIA Reflex PC Latency (`gpu_render_end_time - sim_start_time`, ms)
    /// from `NvAPI_D3D_GetLatency`, or `None` when Reflex is inactive / non-NVIDIA / warming up.
    pub(crate) reflex_pc_latency_ms: Option<f32>,
}

/// Smoothed, sanitized per-frame pipeline latency breakdown rendered in the Extended HUD.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct PipelineLatencySnapshot {
    pub(crate) valid: bool,
    pub(crate) card_times_exact: bool,
    /// `[Sim, Submit, Present, Driver, Queue, GPU]` in milliseconds (all finite and `>= 0.0`).
    pub(crate) stages_ms: [f32; 6],
    /// Non-double-counted end-to-end latency in milliseconds: equals hardware Reflex PC Latency
    /// (`reflex_pc_latency_ms`) when live, otherwise the cross-vendor non-double-counted estimate.
    pub(crate) total_ms: f32,
    /// Live hardware NVIDIA Reflex PC Latency (`Some(ms)` when `NvAPI_D3D_GetLatency` is active;
    /// `None` on AMD/Intel or when Reflex is off / warming up).
    pub(crate) reflex_pc_latency_ms: Option<f32>,
    /// Smoothed cross-vendor `SimStart -> PresentEnd` wall-clock latency in ms (`None` if unavailable).
    pub(crate) cpu_to_present_ms: Option<f32>,
}

/// Computes non-double-counted cross-vendor pipeline latency (ms) from the 6 stage timings
/// and optional wall-clock `SimStart -> PresentEnd` span.
///
/// - When `cpu_to_present_ms` is present:
///   - On **Async FG** (`async_fg_present == true`), `FrameSlot::Native` presents *after*
///     `eval_fence` has already retired on the GPU, so `cpu_to_present_ms` already spans
///     `SimStart -> Render -> GPU Eval -> Pacer -> Native PresentEnd` (zero GPU double-count!).
///   - On **Direct non-FG** (`async_fg_present == false`), `cpu_to_present_ms` captures the
///     exact non-overlapping CPU pipeline (`SimStart -> PresentEnd` without double-counting
///     `SUB`/`DRV` or `SIM` wait backpressure), plus the GPU execution tail `gpu_ms`.
/// - When `cpu_to_present_ms` is absent (early boot / synthetic sample), absorbs overlapping
///   `DRV` (`ExecuteCommandLists`) into `SUB` (`submit_ms.max(driver_ms)`) so `SUB + DRV` is
///   never double-counted.
pub(crate) fn compute_est_pipeline_latency_ms(
    stages_ms: &[f32; 6],
    cpu_to_present_ms: Option<f32>,
    async_fg_present: bool,
) -> f32 {
    let gpu = sanitize_ms(stages_ms[5]);
    if let Some(c2p) = cpu_to_present_ms.map(sanitize_ms).filter(|&v| v > 0.0) {
        return if async_fg_present {
            sanitize_ms(c2p)
        } else {
            sanitize_ms(c2p + gpu)
        };
    }
    let sim = sanitize_ms(stages_ms[0]);
    let sub_drv = sanitize_ms(stages_ms[1]).max(sanitize_ms(stages_ms[3]));
    let prs = sanitize_ms(stages_ms[2]);
    let que = sanitize_ms(stages_ms[4]);
    sanitize_ms(sim + sub_drv + prs + que + gpu)
}

impl PipelineLatencySnapshot {
    /// Quantizes the 6 stages into `(u16, [u8; 3])` segments summing cleanly to `u16::MAX`
    /// for `RowStyle::Meter`, guaranteeing zero NaN, zero overflow, and visible non-zero slivers.
    pub(crate) fn stacked_bar_parts(&self) -> Vec<(u16, [u8; 3])> {
        quantize_stacked_bar(&self.stages_ms, &STAGE_COLOURS)
    }
}

/// Pure EMA smoother for the 6-stage pipeline latency breakdown, cross-vendor end-to-end
/// estimate, and live NVIDIA Reflex hardware PC Latency.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PipelineLatencySmoother {
    initialized: bool,
    card_times_exact: bool,
    ema_ms: [f32; 6],
    ema_est_total_ms: f32,
    ema_c2p_ms: Option<f32>,
    ema_reflex_ms: Option<f32>,
}

impl PipelineLatencySmoother {
    pub(crate) const fn new() -> Self {
        Self {
            initialized: false,
            card_times_exact: false,
            ema_ms: [0.0; 6],
            ema_est_total_ms: 0.0,
            ema_c2p_ms: None,
            ema_reflex_ms: None,
        }
    }

    /// Incorporates a new raw sample (sanitizing every stage against NaN/Inf/negative values)
    /// and returns the updated smoothed snapshot.
    pub(crate) fn update(&mut self, sample: Option<RawLatencySample>) -> PipelineLatencySnapshot {
        if let Some(raw) = sample {
            let next = [
                sanitize_ms(raw.sim_ms),
                sanitize_ms(raw.submit_ms),
                sanitize_ms(raw.present_ms),
                sanitize_ms(raw.driver_ms),
                sanitize_ms(raw.queue_ms),
                sanitize_ms(raw.gpu_ms),
            ];
            let next_c2p = raw
                .cpu_to_present_ms
                .map(sanitize_ms)
                .filter(|&v| v > 0.0);
            let next_hw = raw
                .reflex_pc_latency_ms
                .map(sanitize_ms)
                .filter(|&v| v > 0.0);
            let next_est = compute_est_pipeline_latency_ms(&next, next_c2p, raw.async_fg_present);
            let sum: f32 = next.iter().sum();
            if sum > 0.0 || next_est > 0.0 || next_hw.is_some() {
                let keep = 1.0 - LATENCY_EMA_ALPHA;
                if !self.initialized {
                    self.ema_ms = next;
                    self.ema_est_total_ms = next_est;
                    self.ema_c2p_ms = next_c2p;
                    self.ema_reflex_ms = next_hw;
                    self.initialized = true;
                } else {
                    for (cur, val) in self.ema_ms.iter_mut().zip(next) {
                        *cur = sanitize_ms(*cur * keep + val * LATENCY_EMA_ALPHA);
                    }
                    self.ema_est_total_ms =
                        sanitize_ms(self.ema_est_total_ms * keep + next_est * LATENCY_EMA_ALPHA);
                    self.ema_c2p_ms = match (self.ema_c2p_ms, next_c2p) {
                        (Some(cur), Some(val)) => {
                            Some(sanitize_ms(cur * keep + val * LATENCY_EMA_ALPHA))
                        }
                        (None, Some(val)) => Some(val),
                        (cur, None) => cur,
                    };
                    // Immediately drop hardware Reflex mode when Reflex turns off or reports none.
                    self.ema_reflex_ms = match (self.ema_reflex_ms, next_hw) {
                        (Some(cur), Some(val)) => {
                            Some(sanitize_ms(cur * keep + val * LATENCY_EMA_ALPHA))
                        }
                        (None, Some(val)) => Some(val),
                        (_, None) => None,
                    };
                }
                self.card_times_exact = raw.card_times_exact;
            }
        }
        let total_ms = if self.initialized {
            self.ema_reflex_ms.unwrap_or(self.ema_est_total_ms)
        } else {
            0.0
        };
        let snap = PipelineLatencySnapshot {
            valid: self.initialized && total_ms > 0.0,
            card_times_exact: self.card_times_exact,
            stages_ms: self.ema_ms,
            total_ms,
            reflex_pc_latency_ms: self.initialized.then_some(self.ema_reflex_ms).flatten(),
            cpu_to_present_ms: self.initialized.then_some(self.ema_c2p_ms).flatten(),
        };
        if snap.valid {
            for (dst, &val) in LAST_SNAP_STAGES_BITS.iter().zip(&snap.stages_ms) {
                dst.store(val.to_bits(), Ordering::Relaxed);
            }
            LAST_SNAP_TOTAL_BITS.store(snap.total_ms.to_bits(), Ordering::Relaxed);
            LAST_SNAP_REFLEX_BITS.store(
                snap.reflex_pc_latency_ms.map_or(u32::MAX, f32::to_bits),
                Ordering::Relaxed,
            );
            LAST_SNAP_C2P_BITS.store(
                snap.cpu_to_present_ms.map_or(u32::MAX, f32::to_bits),
                Ordering::Relaxed,
            );
            LAST_SNAP_EXACT.store(snap.card_times_exact, Ordering::Relaxed);
            LAST_SNAP_VALID.store(true, Ordering::Release);
        }
        snap
    }
}

/// Pure helper resolving `Queue` and `GPU` milliseconds cleanly across `CARD_TIMES=1`,
/// `CARD_TIMES=0` (`CardClock`), and early-boot `gpu_busy` / `frame_time_ms` fallback paths.
pub(crate) fn resolve_queue_and_gpu_ms(
    card_times: Option<(f32, f32, f32, f32)>,
    card_clock: Option<(f32, f32, f32)>,
    frame_time_ms: Option<f32>,
    gpu_busy_pct: Option<f32>,
    host_sum_ms: f32,
) -> Option<(f32, f32, bool)> {
    // Path 1: Hardware timestamp readbacks (`PEGASUS_CARD_TIMES=1`).
    if let Some((unsent, queued, between_lists, gpu_active)) = card_times {
        let queue_gap = sanitize_ms(between_lists).max(sanitize_ms(unsent) + sanitize_ms(queued));
        let gpu = sanitize_ms(gpu_active);
        if queue_gap > 0.0 || gpu > 0.0 {
            return Some((queue_gap, gpu, true));
        }
    }

    // Path 2: Always-on `CardClock` fence watchers (`CARD_TIMES=0`, zero extra GPU queries).
    if let Some((idle_ms, held_gfx_ms, active_est_ms)) = card_clock {
        let idle = sanitize_ms(idle_ms);
        let held = sanitize_ms(held_gfx_ms);
        let active = sanitize_ms(active_est_ms);
        if idle > 0.0 || held > 0.0 || active > 0.0 {
            let cap = frame_time_ms.map(sanitize_ms).filter(|&ft| ft > 0.0);
            let queue = match cap {
                Some(ft) => (idle + held).min(ft),
                None => idle + held,
            };
            return Some((sanitize_ms(queue), active, false));
        }
    }

    // Path 3: Early-warmup estimate from measured frame time and GPU busy percentage.
    let ft = frame_time_ms.map(sanitize_ms).filter(|&v| v > 0.0)?;
    if let Some(busy) = gpu_busy_pct.filter(|b| b.is_finite() && *b >= 0.0) {
        let busy_frac = (busy / 100.0).clamp(0.0, 1.0);
        let gpu = sanitize_ms(ft * busy_frac);
        let queue = sanitize_ms(ft - gpu);
        return Some((queue, gpu, false));
    }

    // Path 4: Sub-second startup before first 1 Hz tick: bound GPU estimate by residual frame time.
    let host = sanitize_ms(host_sum_ms);
    let gpu = sanitize_ms((ft - host).max(0.0));
    Some((0.0, gpu, false))
}

/// Quantizes `values` (`N` non-negative finite ms numbers) into stacked bar segments
/// in `0..=u16::MAX` units paired with `colours`, guaranteeing total `<= u16::MAX`,
/// zero panics on NaN/zero inputs, and non-zero visibility for positive stages.
pub(crate) fn quantize_stacked_bar<const N: usize>(
    values: &[f32; N],
    colours: &[[u8; 3]; N],
) -> Vec<(u16, [u8; 3])> {
    let clean: [f32; N] = std::array::from_fn(|i| sanitize_ms(values[i]));
    let total: f32 = clean.iter().sum();
    if !total.is_finite() || total <= 1e-4 {
        return Vec::new();
    }

    let budget = u32::from(u16::MAX);
    let mut widths = [0u32; N];
    let mut used = 0u32;
    let mut largest_idx = 0usize;
    let mut largest_val = -1.0f32;

    for i in 0..N {
        if clean[i] > largest_val {
            largest_val = clean[i];
            largest_idx = i;
        }
        if clean[i] > 0.0 {
            let share =
                ((f64::from(clean[i]) / f64::from(total)) * f64::from(budget)).round() as u32;
            let clamped = share.max(1);
            widths[i] = clamped;
            used = used.saturating_add(clamped);
        }
    }

    // Rebalance rounding drift on the dominant stage so total fits cleanly inside u16::MAX.
    if used > budget {
        let mut excess = used - budget;
        if widths[largest_idx] > excess {
            widths[largest_idx] -= excess;
        } else {
            for w in &mut widths {
                if *w > 1 && excess > 0 {
                    let take = (*w - 1).min(excess);
                    *w -= take;
                    excess -= take;
                }
            }
        }
    } else if used < budget && widths[largest_idx] > 0 {
        widths[largest_idx] = widths[largest_idx].saturating_add(budget - used);
    }

    let mut out = Vec::with_capacity(N);
    for i in 0..N {
        if widths[i] > 0 {
            out.push((widths[i].min(budget) as u16, colours[i]));
        }
    }
    out
}

/// Drains the current 250ms lock-free accumulators and builds a raw 6-stage sample.
pub(crate) fn sample_raw_latency(
    frame_time_ms: Option<f32>,
    gpu_busy_pct: Option<f32>,
) -> Option<RawLatencySample> {
    let frames = HUD_FRAMES_IN_WINDOW.swap(0, Ordering::Relaxed).max(1) as f32;
    let sim_us = SIM_ACCUM_US.swap(0, Ordering::Relaxed);
    let sim_cnt = SIM_ACCUM_COUNT.swap(0, Ordering::Relaxed);
    let origin_us = ORIGIN_SPAN_ACCUM_US.swap(0, Ordering::Relaxed);
    let origin_cnt = ORIGIN_SPAN_COUNT.swap(0, Ordering::Relaxed);
    let drain_us = SUBMIT_DRAIN_ACCUM_US.swap(0, Ordering::Relaxed);
    let present_us = PRESENT_ACCUM_US.swap(0, Ordering::Relaxed);
    let driver_us = DRIVER_ECL_ACCUM_US.swap(0, Ordering::Relaxed);
    let c2p_us = CPU_TO_PRESENT_ACCUM_US.swap(0, Ordering::Relaxed);
    let c2p_cnt = CPU_TO_PRESENT_COUNT.swap(0, Ordering::Relaxed);
    let async_fg_present = CPU_TO_PRESENT_ASYNC_FG.load(Ordering::Relaxed);
    let cpu_to_present_ms = (c2p_cnt > 0)
        .then(|| sanitize_ms(c2p_us as f32 / (c2p_cnt as f32 * 1000.0)))
        .filter(|&v| v > 0.0);
    let reflex_pc_latency_ms = crate::reflex::poll_hardware_pc_latency_ms();

    let prep_bits = SUBMIT_PREP_MS_BITS.load(Ordering::Relaxed);
    let prep_ms = if prep_bits == u32::MAX {
        0.0
    } else {
        sanitize_ms(f32::from_bits(prep_bits))
    };

    let submit_ms = sanitize_ms(prep_ms + (drain_us as f32 / (frames * 1000.0)));
    let present_ms = sanitize_ms(present_us as f32 / (frames * 1000.0));
    let driver_ms = sanitize_ms(driver_us as f32 / (frames * 1000.0));

    let sim_ms = if sim_cnt > 0 {
        sanitize_ms(sim_us as f32 / (sim_cnt as f32 * 1000.0))
    } else if SIM_EVER_OBSERVED.load(Ordering::Acquire) {
        sanitize_ms(LAST_SIM_US.load(Ordering::Relaxed) as f32 / 1000.0)
    } else if origin_cnt > 0 {
        let span_ms = origin_us as f32 / (origin_cnt as f32 * 1000.0);
        sanitize_ms((span_ms - submit_ms - driver_ms - present_ms).max(0.0))
    } else {
        0.0
    };

    let card_times = CARD_TIMES_PUBLISHED.load(Ordering::Acquire).then(|| {
        (
            f32::from_bits(CARD_TIMES_UNSENT_BITS.load(Ordering::Relaxed)),
            f32::from_bits(CARD_TIMES_QUEUED_BITS.load(Ordering::Relaxed)),
            f32::from_bits(CARD_TIMES_GAPS_BITS.load(Ordering::Relaxed)),
            f32::from_bits(CARD_TIMES_GPU_ACTIVE_BITS.load(Ordering::Relaxed)),
        )
    });

    let card_clock = CARD_CLOCK_PUBLISHED.load(Ordering::Acquire).then(|| {
        (
            f32::from_bits(CARD_CLOCK_IDLE_BITS.load(Ordering::Relaxed)),
            f32::from_bits(CARD_CLOCK_HELD_GFX_BITS.load(Ordering::Relaxed)),
            f32::from_bits(CARD_CLOCK_GPU_ACTIVE_BITS.load(Ordering::Relaxed)),
        )
    });

    let host_sum = sim_ms + submit_ms.max(driver_ms) + present_ms;
    let (queue_ms, gpu_ms, card_times_exact) = resolve_queue_and_gpu_ms(
        card_times,
        card_clock,
        frame_time_ms,
        gpu_busy_pct,
        host_sum,
    )?;

    Some(RawLatencySample {
        sim_ms,
        submit_ms,
        present_ms,
        driver_ms,
        queue_ms,
        gpu_ms,
        card_times_exact,
        cpu_to_present_ms,
        async_fg_present,
        reflex_pc_latency_ms,
    })
}

// ---------------------------------------------------------------------------
// Feature 2: Graphics & Compute Pipeline + Shader-Code Heap Telemetry
// ---------------------------------------------------------------------------

/// Host GPU vendor classification for vendor-aware shader-heap telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum HudGpuVendor {
    Nvidia,
    Amd,
    Intel,
    #[default]
    Other,
}

/// Severity tier for driver shader-code heap pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum HeapPressureTier {
    #[default]
    Normal,
    Warning,
    Critical,
}

/// Raw lock-free pipeline counts and compiled code/blob footprint from `crate::pipeline`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PipelineHeapStats {
    pub(crate) gfx_ready: u64,
    pub(crate) cmp_ready: u64,
    pub(crate) gfx_making: u64,
    pub(crate) cmp_making: u64,
    pub(crate) gfx_waiting: u64,
    pub(crate) cmp_waiting: u64,
    pub(crate) runtime_misses: u64,
    pub(crate) recompiled: u64,
    pub(crate) gfx_code_bytes: u64,
    pub(crate) cmp_code_bytes: u64,
    pub(crate) manifest_entries: u64,
}

/// Full evaluated Shader-Code Heap & Pipeline snapshot for the Extended F2 HUD.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ShaderHeapSnapshot {
    pub(crate) vendor: HudGpuVendor,
    pub(crate) stats: PipelineHeapStats,
    /// Configured NVIDIA `0x001ABC0F` shader-code heap ceiling in MiB (`None` on AMD/Intel/Other).
    pub(crate) cap_mb: Option<u32>,
    /// `true` when running on NVIDIA with the stock `512 MiB` driver ceiling (`<= 512 MiB`).
    pub(crate) is_default_cap: bool,
    /// Estimated total shader-code usage percentage against `cap_mb` (`0.0` when uncapped/non-NVIDIA).
    pub(crate) pressure_pct: f32,
    pub(crate) tier: HeapPressureTier,
    /// `true` on NVIDIA when capped at `<= 512 MiB` and pressure reaches `>= 75%`.
    pub(crate) show_nv_profile_hint: bool,
}

/// Pure pressure evaluator shared by live HUD capture and multi-vendor unit tests.
pub(crate) fn evaluate_shader_heap(
    vendor: HudGpuVendor,
    nv_cap_mb: Option<u32>,
    stats: PipelineHeapStats,
) -> ShaderHeapSnapshot {
    if vendor != HudGpuVendor::Nvidia {
        return ShaderHeapSnapshot {
            vendor,
            stats,
            cap_mb: None,
            is_default_cap: false,
            pressure_pct: 0.0,
            tier: HeapPressureTier::Normal,
            show_nv_profile_hint: false,
        };
    }

    let cap_mb = nv_cap_mb
        .filter(|&mb| mb > 0)
        .unwrap_or(NVIDIA_DEFAULT_SHADER_HEAP_MB);
    let is_default_cap = cap_mb <= NVIDIA_DEFAULT_SHADER_HEAP_MB;
    let cap_bytes = (u64::from(cap_mb) << 20).max(1);
    let total_bytes = stats.gfx_code_bytes.saturating_add(stats.cmp_code_bytes);
    let pressure_pct = ((total_bytes as f64 / cap_bytes as f64) * 100.0).clamp(0.0, 999.0) as f32;

    let tier = if pressure_pct >= SHADER_HEAP_CRIT_PCT {
        HeapPressureTier::Critical
    } else if pressure_pct >= SHADER_HEAP_WARN_PCT {
        HeapPressureTier::Warning
    } else {
        HeapPressureTier::Normal
    };

    let show_nv_profile_hint = is_default_cap && pressure_pct >= SHADER_HEAP_WARN_PCT;

    ShaderHeapSnapshot {
        vendor,
        stats,
        cap_mb: Some(cap_mb),
        is_default_cap,
        pressure_pct,
        tier,
        show_nv_profile_hint,
    }
}

/// Computes stacked Graphics/Compute bar segments (and optional 75% threshold tick on NVIDIA).
pub(crate) fn shader_heap_bar_parts(
    snap: &ShaderHeapSnapshot,
    gfx_colour: [u8; 3],
    cmp_colour: [u8; 3],
    warn_colour: [u8; 3],
    crit_colour: [u8; 3],
) -> (Vec<(u16, [u8; 3])>, Option<u16>) {
    let total_bytes = snap
        .stats
        .gfx_code_bytes
        .saturating_add(snap.stats.cmp_code_bytes);
    if total_bytes == 0 {
        let mark = snap.cap_mb.map(|_| (u32::from(u16::MAX) * 3 / 4) as u16);
        return (Vec::new(), mark);
    }

    let (g_col, c_col) = match snap.tier {
        HeapPressureTier::Critical => (crit_colour, warn_colour),
        HeapPressureTier::Warning => (warn_colour, cmp_colour),
        HeapPressureTier::Normal => (gfx_colour, cmp_colour),
    };

    if let Some(cap_mb) = snap.cap_mb {
        let cap_bytes = u64::from(cap_mb.max(1)) << 20;
        let denom = cap_bytes.max(total_bytes).max(1);
        let frac = |bytes: u64| -> u16 {
            if bytes == 0 {
                return 0;
            }
            let scaled = (u128::from(bytes) * u128::from(u16::MAX)) / u128::from(denom);
            scaled.clamp(1, u128::from(u16::MAX)) as u16
        };
        let g = frac(snap.stats.gfx_code_bytes);
        let c = frac(snap.stats.cmp_code_bytes).min(u16::MAX.saturating_sub(g));
        let mut parts = Vec::with_capacity(2);
        if g > 0 {
            parts.push((g, g_col));
        }
        if c > 0 {
            parts.push((c, c_col));
        }
        // Mark the 75% warning threshold against the bar denominator.
        let warn_bytes = cap_bytes * 3 / 4;
        let mark = ((u128::from(warn_bytes) * u128::from(u16::MAX)) / u128::from(denom))
            .min(u128::from(u16::MAX)) as u16;
        (parts, Some(mark))
    } else {
        // Vendor-neutral AMD / Intel / Other: Graphics vs Compute share across the full bar.
        let vals = [
            snap.stats.gfx_code_bytes as f32,
            snap.stats.cmp_code_bytes as f32,
        ];
        let cols = [g_col, c_col];
        (quantize_stacked_bar(&vals, &cols), None)
    }
}

/// Detects the active host GPU vendor cleanly without creating a D3D12 device.
pub(crate) fn detect_host_vendor() -> HudGpuVendor {
    let Some(host) = crate::host::host_if_made() else {
        return HudGpuVendor::Other;
    };
    match host.gpu_family() {
        crate::host::GpuFamily::Nvidia => HudGpuVendor::Nvidia,
        crate::host::GpuFamily::AmdRdna2
        | crate::host::GpuFamily::AmdRdna3
        | crate::host::GpuFamily::AmdRdna4
        | crate::host::GpuFamily::AmdOther => HudGpuVendor::Amd,
        crate::host::GpuFamily::Intel => HudGpuVendor::Intel,
        crate::host::GpuFamily::Other => HudGpuVendor::Other,
    }
}

// Cached NVIDIA `0x001ABC0F` shader-code heap cap in MiB (`0` = not yet resolved, `>0` = MiB).
static NV_CAP_PROBE_STARTED: Once = Once::new();
static NV_CAP_MB_CACHED: AtomicU32 = AtomicU32::new(0);

/// Returns the cached NVIDIA `0x001ABC0F` shader-heap ceiling in MiB, kicking off a
/// one-shot background read-only NVAPI DRS query on the first call (native Windows NVIDIA only).
pub(crate) fn cached_nvidia_shader_heap_cap_mb(vendor: HudGpuVendor) -> Option<u32> {
    if vendor != HudGpuVendor::Nvidia {
        return None;
    }
    if crate::host::on_wine() {
        return Some(NVIDIA_DEFAULT_SHADER_HEAP_MB);
    }
    let cached = NV_CAP_MB_CACHED.load(Ordering::Acquire);
    if cached != 0 {
        return Some(cached);
    }
    NV_CAP_PROBE_STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("pegasus-nv-heap-probe".into())
            .spawn(|| {
                let resolved = nv_drs::probe_shader_heap_cap_mb()
                    .unwrap_or(NVIDIA_DEFAULT_SHADER_HEAP_MB)
                    .max(64);
                NV_CAP_MB_CACHED.store(resolved, Ordering::Release);
            });
    });
    Some(NVIDIA_DEFAULT_SHADER_HEAP_MB)
}

/// Captures the live vendor-aware Shader-Code Heap & Pipeline snapshot for the Extended HUD.
pub(crate) fn capture_shader_heap_snapshot() -> ShaderHeapSnapshot {
    let vendor = detect_host_vendor();
    let cap_mb = cached_nvidia_shader_heap_cap_mb(vendor);
    let stats = crate::pipeline::hud_pipeline_stats();
    evaluate_shader_heap(vendor, cap_mb, stats)
}

/// Read-only NVAPI DRS query for setting `0x001ABC0F` (compiled shader-code heap ceiling).
/// Strictly loaded from System32 and invoked at most once on native Windows NVIDIA systems.
mod nv_drs {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null_mut;

    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };

    const SHADER_HEAP_SETTING_ID: u32 = 0x001A_BC0F;
    const NV_WSTR_CAPACITY: usize = 2048;

    const ID_INITIALIZE: u32 = 0x0150_E828;
    const ID_DRS_CREATE_SESSION: u32 = 0x0694_D52E;
    const ID_DRS_DESTROY_SESSION: u32 = 0xDAD9_CFF8;
    const ID_DRS_LOAD_SETTINGS: u32 = 0x375D_BD6B;
    const ID_DRS_FIND_APP: u32 = 0xEEE5_66B2;
    const ID_DRS_GET_SETTING: u32 = 0x73BF_8338;

    const fn nv_ver<T>(rev: u32) -> u32 {
        (size_of::<T>() as u32) | (rev << 16)
    }

    #[repr(transparent)]
    #[derive(Clone, Copy)]
    struct NvWideStr([u16; NV_WSTR_CAPACITY]);

    impl NvWideStr {
        fn boxed_from(text: &str) -> Box<Self> {
            let mut buf = Box::new(Self([0u16; NV_WSTR_CAPACITY]));
            for (dst, cu) in buf.0[..NV_WSTR_CAPACITY - 1]
                .iter_mut()
                .zip(text.encode_utf16())
            {
                *dst = cu;
            }
            buf
        }

        fn as_ptr(&self) -> *const u16 {
            self.0.as_ptr()
        }
    }

    #[repr(C)]
    struct NvDrsApplicationV1 {
        struct_ver: u32,
        predefined: u32,
        app_name: NvWideStr,
        friendly_name: NvWideStr,
        launcher_name: NvWideStr,
    }

    #[repr(C)]
    struct NvDrsSettingV1 {
        struct_ver: u32,
        setting_name: NvWideStr,
        setting_id: u32,
        value_type: u32,
        location: u32,
        current_predefined: u32,
        predefined_valid: u32,
        predefined_union: [u8; 4100],
        current_union: [u8; 4100],
    }

    const _: () = {
        assert!(size_of::<NvDrsApplicationV1>() == 12296);
        assert!(size_of::<NvDrsSettingV1>() == 12320);
    };

    type DrsSessionPtr = *mut c_void;
    type DrsProfilePtr = *mut c_void;
    type QueryIfaceFn = unsafe extern "C" fn(u32) -> *mut c_void;

    unsafe fn query_fn<F: Copy>(qi: QueryIfaceFn, id: u32) -> Option<F> {
        let raw = unsafe { qi(id) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: caller supplies the exact NVAPI C function pointer signature matching `id`.
        Some(unsafe { std::mem::transmute_copy(&raw) })
    }

    struct SessionGuard {
        handle: DrsSessionPtr,
        destroy: unsafe extern "C" fn(DrsSessionPtr) -> i32,
    }

    impl Drop for SessionGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: destroys the live NVAPI DRS session created in `probe_shader_heap_cap_mb`.
                unsafe { (self.destroy)(self.handle) };
            }
        }
    }

    /// Queries the configured `0x001ABC0F` shader-code heap limit in MiB for the active process
    /// (falling back across `pegasus.exe` and `game_scarlett_master.exe`), returning `None` if
    /// NVAPI is absent or no explicit override is present.
    pub(super) fn probe_shader_heap_cap_mb() -> Option<u32> {
        let dll_w: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        // SAFETY: strictly loads `nvapi64.dll` from System32.
        let module =
            unsafe { LoadLibraryExW(dll_w.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid HMODULE and NUL-terminated export symbol.
        let qi_sym = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }?;
        // SAFETY: `nvapi_QueryInterface` has signature `extern "C" fn(u32) -> *mut c_void`.
        let qi: QueryIfaceFn = unsafe { std::mem::transmute(qi_sym) };

        // SAFETY: all queried IDs match documented NVAPI DRS read-only ABI signatures.
        unsafe {
            let init: unsafe extern "C" fn() -> i32 = query_fn(qi, ID_INITIALIZE)?;
            if init() != 0 {
                return None;
            }
            let create_session: unsafe extern "C" fn(*mut DrsSessionPtr) -> i32 =
                query_fn(qi, ID_DRS_CREATE_SESSION)?;
            let destroy_session: unsafe extern "C" fn(DrsSessionPtr) -> i32 =
                query_fn(qi, ID_DRS_DESTROY_SESSION)?;
            let load_settings: unsafe extern "C" fn(DrsSessionPtr) -> i32 =
                query_fn(qi, ID_DRS_LOAD_SETTINGS)?;
            let find_app: unsafe extern "C" fn(
                DrsSessionPtr,
                *const u16,
                *mut DrsProfilePtr,
                *mut NvDrsApplicationV1,
            ) -> i32 = query_fn(qi, ID_DRS_FIND_APP)?;
            let get_setting: unsafe extern "C" fn(
                DrsSessionPtr,
                DrsProfilePtr,
                u32,
                *mut NvDrsSettingV1,
            ) -> i32 = query_fn(qi, ID_DRS_GET_SETTING)?;

            let mut handle: DrsSessionPtr = null_mut();
            if create_session(&mut handle) != 0 || handle.is_null() {
                return None;
            }
            let _guard = SessionGuard {
                handle,
                destroy: destroy_session,
            };
            if load_settings(handle) != 0 {
                return None;
            }

            let own_leaf = std::env::current_exe()
                .ok()
                .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()));
            // NVIDIA DRS applies strictly to the running process executable name; never fall
            // back to `pegasus.exe` when running under Native PE (`game_scarlett_native_*.exe`)
            // so the HUD truthfully reflects the live process's actual driver heap ceiling.
            let candidates: Vec<&str> = match own_leaf.as_deref() {
                Some(own) => vec![own],
                None => vec!["pegasus.exe", "game_scarlett_master.exe"],
            };

            for exe in candidates {
                let wide = NvWideStr::boxed_from(exe);
                let mut profile: DrsProfilePtr = null_mut();
                let mut app: Box<NvDrsApplicationV1> = Box::new(zeroed());
                app.struct_ver = nv_ver::<NvDrsApplicationV1>(1);
                if find_app(handle, wide.as_ptr(), &mut profile, &mut *app) != 0
                    || profile.is_null()
                {
                    continue;
                }
                let mut entry: Box<NvDrsSettingV1> = Box::new(zeroed());
                entry.struct_ver = nv_ver::<NvDrsSettingV1>(1);
                if get_setting(handle, profile, SHADER_HEAP_SETTING_ID, &mut *entry) == 0 {
                    let raw_bytes = u32::from_le_bytes([
                        entry.current_union[0],
                        entry.current_union[1],
                        entry.current_union[2],
                        entry.current_union[3],
                    ]);
                    let mb = raw_bytes >> 20;
                    if mb > 0 {
                        return Some(mb);
                    }
                }
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_and_smoother_reject_nan_inf_and_negatives() {
        assert_eq!(sanitize_ms(f32::NAN), 0.0);
        assert_eq!(sanitize_ms(f32::INFINITY), 0.0);
        assert_eq!(sanitize_ms(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize_ms(-4.5), 0.0);
        assert_eq!(sanitize_ms(9999.0), MAX_STAGE_MS);

        let mut smoother = PipelineLatencySmoother::new();
        // Warmup with no sample stays cleanly invalid, zero NaNs.
        let empty = smoother.update(None);
        assert!(!empty.valid);
        assert_eq!(empty.total_ms, 0.0);
        assert!(empty.stacked_bar_parts().is_empty());

        // First valid sample initializes EMA immediately (no slow ramp from zero) and avoids
        // double-counting overlapping `DRV` (1.0) inside `SUB` (1.5): 2.0 + 1.5 + 0.5 + 1.2 + 9.8 = 15.0 ms.
        let first = smoother.update(Some(RawLatencySample {
            sim_ms: 2.0,
            submit_ms: 1.5,
            present_ms: 0.5,
            driver_ms: 1.0,
            queue_ms: 1.2,
            gpu_ms: 9.8,
            card_times_exact: true,
            cpu_to_present_ms: None,
            async_fg_present: false,
            reflex_pc_latency_ms: None,
        }));
        assert!(first.valid);
        assert!(first.card_times_exact);
        assert!(first.reflex_pc_latency_ms.is_none());
        assert!((first.total_ms - 15.0).abs() < 1e-4);

        // Poisoned sample with NaN/Inf/negatives never corrupts EMA state.
        let poisoned = smoother.update(Some(RawLatencySample {
            sim_ms: f32::NAN,
            submit_ms: -10.0,
            present_ms: f32::INFINITY,
            driver_ms: f32::NEG_INFINITY,
            queue_ms: 100_000.0,
            gpu_ms: 10.0,
            card_times_exact: false,
            cpu_to_present_ms: Some(f32::NAN),
            async_fg_present: false,
            reflex_pc_latency_ms: Some(f32::INFINITY),
        }));
        assert!(poisoned.valid);
        assert!(poisoned.total_ms.is_finite() && poisoned.total_ms > 0.0);
        assert!(poisoned.reflex_pc_latency_ms.is_none());
        for v in poisoned.stages_ms {
            assert!(v.is_finite() && (0.0..=MAX_STAGE_MS).contains(&v));
        }
    }

    #[test]
    fn non_double_counted_cross_vendor_and_reflex_hardware_pc_latency_preference() {
        // Reproduce the old inflated 6-stage reading (`SIM=27.6, SUB=3.3, PRS=0.7, DRV=0.8,
        // QUE=5.6, GPU=28.5` -> naive sum = 66.5 ms) alongside real wall-clock `SimStart -> PresentEnd`.
        let stages = [27.6, 3.3, 0.7, 0.8, 5.6, 28.5];

        // 1. Direct non-FG with `cpu_to_present = 12.4 ms`: `12.4 + GPU(28.5) = 40.9 ms`
        //    (neither `SIM` backpressure nor overlapping `SUB`+`DRV` double-counted).
        let direct_est = compute_est_pipeline_latency_ms(&stages, Some(12.4), false);
        assert!((direct_est - 40.9).abs() < 1e-3, "got {direct_est}");

        // 2. Async FG (`FrameSlot::Native` already waited on `eval_fence` GPU completion):
        //    `cpu_to_present = 36.2 ms` is used directly without adding `GPU` a second time!
        let fg_est = compute_est_pipeline_latency_ms(&stages, Some(36.2), true);
        assert!((fg_est - 36.2).abs() < 1e-3, "got {fg_est}");

        // 3. Fallback without `cpu_to_present_ms`: `DRV` (0.8) absorbed into `SUB` (3.3).
        let fallback_est = compute_est_pipeline_latency_ms(&stages, None, false);
        assert!((fallback_est - 65.7).abs() < 1e-3, "got {fallback_est}");

        // 4. Hardware NVIDIA Reflex PC Latency takes strict priority when live, and reverts
        //    immediately to the cross-vendor estimate when Reflex turns off (`None`).
        let mut smoother = PipelineLatencySmoother::new();
        let hw = smoother.update(Some(RawLatencySample {
            sim_ms: 27.6,
            submit_ms: 3.3,
            present_ms: 0.7,
            driver_ms: 0.8,
            queue_ms: 5.6,
            gpu_ms: 28.5,
            card_times_exact: false,
            cpu_to_present_ms: Some(36.2),
            async_fg_present: true,
            reflex_pc_latency_ms: Some(24.8),
        }));
        assert!(hw.valid);
        assert_eq!(hw.reflex_pc_latency_ms, Some(24.8));
        assert!((hw.total_ms - 24.8).abs() < 1e-3);
        assert_eq!(hw.cpu_to_present_ms, Some(36.2));

        let reverted = smoother.update(Some(RawLatencySample {
            sim_ms: 27.6,
            submit_ms: 3.3,
            present_ms: 0.7,
            driver_ms: 0.8,
            queue_ms: 5.6,
            gpu_ms: 28.5,
            card_times_exact: false,
            cpu_to_present_ms: Some(36.2),
            async_fg_present: true,
            reflex_pc_latency_ms: None,
        }));
        assert!(reverted.valid);
        assert!(reverted.reflex_pc_latency_ms.is_none());
        assert!((reverted.total_ms - 36.2).abs() < 1e-3);
    }

    #[test]
    fn stacked_bar_quantization_sums_within_u16_max_and_keeps_small_slivers() {
        let stages = [0.15, 1.2, 0.05, 0.8, 2.0, 12.0];
        let parts = quantize_stacked_bar(&stages, &STAGE_COLOURS);
        assert_eq!(parts.len(), 6);
        let sum: u32 = parts.iter().map(|&(w, _)| u32::from(w)).sum();
        assert_eq!(sum, u32::from(u16::MAX));
        assert!(parts.iter().all(|&(w, _)| w >= 1));

        // Zero and NaN stages produce an empty bar without panic.
        assert!(quantize_stacked_bar(&[0.0; 6], &STAGE_COLOURS).is_empty());
        assert!(quantize_stacked_bar(&[f32::NAN; 6], &STAGE_COLOURS).is_empty());
    }

    #[test]
    fn card_times_off_gracefully_degrades_through_card_clock_and_gpu_busy() {
        // 1. Exact hardware timestamps (`CARD_TIMES=1`).
        let (q, g, exact) = resolve_queue_and_gpu_ms(
            Some((0.4, 0.8, 1.5, 10.2)),
            Some((3.0, 0.2, 13.0)),
            Some(16.6),
            Some(80.0),
            4.0,
        )
        .unwrap();
        assert!(exact);
        assert!((q - 1.5).abs() < 1e-4);
        assert!((g - 10.2).abs() < 1e-4);

        // 2. `CARD_TIMES=0` with live `CardClock` fence watchers.
        let (q, g, exact) =
            resolve_queue_and_gpu_ms(None, Some((2.4, 0.6, 13.8)), Some(16.2), Some(85.0), 4.0)
                .unwrap();
        assert!(!exact);
        assert!((q - 3.0).abs() < 1e-4);
        assert!((g - 13.8).abs() < 1e-4);

        // 3. `CARD_TIMES=0`, before first `CardClock` tick, using `gpu_busy` + `frame_time_ms`.
        let (q, g, exact) =
            resolve_queue_and_gpu_ms(None, None, Some(20.0), Some(75.0), 5.0).unwrap();
        assert!(!exact);
        assert!((g - 15.0).abs() < 1e-4);
        assert!((q - 5.0).abs() < 1e-4);

        // 4. First-second warmup before any 1 Hz GPU busy report: residual estimate, no bogus NaN.
        let (q, g, exact) = resolve_queue_and_gpu_ms(None, None, Some(16.0), None, 4.5).unwrap();
        assert!(!exact);
        assert_eq!(q, 0.0);
        assert!((g - 11.5).abs() < 1e-4);

        // 5. No frame time yet: cleanly returns None.
        assert_eq!(resolve_queue_and_gpu_ms(None, None, None, None, 0.0), None);
    }

    #[test]
    fn shader_heap_pressure_handles_nvidia_512_vs_2048_and_amd_intel_cleanly() {
        let mb = |n: u64| n << 20;
        let base_stats = PipelineHeapStats {
            gfx_ready: 88_412,
            cmp_ready: 2_144,
            gfx_making: 0,
            cmp_making: 0,
            gfx_waiting: 0,
            cmp_waiting: 0,
            runtime_misses: 14,
            recompiled: 2,
            gfx_code_bytes: mb(310),
            cmp_code_bytes: mb(90),
            manifest_entries: 90_556,
        };

        // NVIDIA default 512 MB at 400 MB (78.1%) -> Warning + nv-profile hint!
        let nv_warn = evaluate_shader_heap(HudGpuVendor::Nvidia, None, base_stats);
        assert_eq!(nv_warn.cap_mb, Some(512));
        assert!(nv_warn.is_default_cap);
        assert_eq!(nv_warn.tier, HeapPressureTier::Warning);
        assert!(nv_warn.show_nv_profile_hint);
        assert!((nv_warn.pressure_pct - 78.125).abs() < 0.1);

        // NVIDIA default 512 MB at 480 MB (93.75%) -> Critical + nv-profile hint!
        let mut crit_stats = base_stats;
        crit_stats.gfx_code_bytes = mb(390);
        let nv_crit = evaluate_shader_heap(HudGpuVendor::Nvidia, Some(512), crit_stats);
        assert_eq!(nv_crit.tier, HeapPressureTier::Critical);
        assert!(nv_crit.show_nv_profile_hint);

        // NVIDIA unlocked 2048 MB at 400 MB (19.5%) -> Normal + NO hint!
        let nv_2048 = evaluate_shader_heap(HudGpuVendor::Nvidia, Some(2048), base_stats);
        assert_eq!(nv_2048.cap_mb, Some(2048));
        assert!(!nv_2048.is_default_cap);
        assert_eq!(nv_2048.tier, HeapPressureTier::Normal);
        assert!(!nv_2048.show_nv_profile_hint);

        // NVIDIA unlocked 2048 MB at 1600 MB (78.1%) -> Warning, but NO `--mb 2048` hint since already unlocked!
        let mut huge_stats = base_stats;
        huge_stats.gfx_code_bytes = mb(1300);
        huge_stats.cmp_code_bytes = mb(300);
        let nv_2048_high = evaluate_shader_heap(HudGpuVendor::Nvidia, Some(2048), huge_stats);
        assert_eq!(nv_2048_high.tier, HeapPressureTier::Warning);
        assert!(!nv_2048_high.show_nv_profile_hint);

        // AMD and Intel: vendor-neutral, no NVIDIA cap, no warning hint, clean bar split.
        for vendor in [HudGpuVendor::Amd, HudGpuVendor::Intel, HudGpuVendor::Other] {
            let snap = evaluate_shader_heap(vendor, Some(512), base_stats);
            assert_eq!(snap.cap_mb, None);
            assert!(!snap.is_default_cap);
            assert_eq!(snap.tier, HeapPressureTier::Normal);
            assert!(!snap.show_nv_profile_hint);
            let (parts, mark) = shader_heap_bar_parts(
                &snap,
                [112, 172, 240],
                [188, 142, 232],
                [251, 191, 36],
                [224, 108, 98],
            );
            assert!(mark.is_none());
            assert_eq!(parts.len(), 2);
            let sum: u32 = parts.iter().map(|&(w, _)| u32::from(w)).sum();
            assert_eq!(sum, u32::from(u16::MAX));
        }
    }
}
