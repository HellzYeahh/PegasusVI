//! Operation Chronos — clean-room adaptive frame scheduling controller.
//!
//! Dynamically tunes two host submission scheduling knobs from real per-frame
//! GPU-starvation vs GPU-saturation telemetry:
//!
//! 1. **`Coalesce 2.0` execution chunk limit** (`host/queue_sends.rs` via
//!    `pegasus_coalesce::effective_exec_chunk_lists`):
//!    - **`CpuStarved`** (e.g. heavy outdoor draw scenes where `not_yet_sent_ms`
//!      is high relative to `gpu_active_ms`): lowers the chunk limit (`8 -> 4`
//!      lists) so the first `ExecuteCommandLists` kicks off GPU work twice as
//!      early while `DeferredClose` replays later chunks in parallel.
//!    - **`Balanced`** (default steady state & `PEGASUS_CHRONOS=off`): preserves
//!      the baseline `8`-list chunk limit.
//!    - **`GpuBound`** (e.g. indoor lighting scenes where `gpu_active_ms`
//!      dominates and `not_yet_sent_ms` is low): raises the chunk limit safely
//!      (`8 -> 12` lists, clamped within hard safety bounds `1..=16`) to reduce
//!      `ExecuteCommandLists` kernel/driver submission overhead.
//!
//! 2. **`pegasus_submit` Ring-3 waiter hot window** (`pegasus_submit.rs`):
//!    - **`CpuStarved`**: keeps the Ring-3 `MWAITX`/`UMWAIT` window tight
//!      (`250 us` active / `150 us` idle) so back-to-back intra-frame bursts
//!      avoid cold `Condvar` wakes without holding an SMT sibling across
//!      multi-millisecond `DRAIN_DL_WAIT` blackouts.
//!    - **`Balanced`**: uses `200 us` active / `150 us` idle.
//!    - **`GpuBound`**: trims the hot window (`150 us` active / `100 us` idle)
//!      so `pegasus-submit` parks sooner and yields SMT/L3 headroom to RAGE
//!      workers.
//!
//! All hot-path readers (`flush_chunk_limit`, `hot_window_us`,
//! `is_frame_submission_active`, `snapshot`) are strictly lock-free `O(1)` atomic
//! loads with zero heap allocations. Regime transitions require at least
//! [`HYSTERESIS_HOLD_FRAMES`] consecutive qualifying frames outside explicit
//! enter/exit deadband margins so frametime jitter never chatters.
//!
//! Controlled via `PEGASUS_CHRONOS=on|off|cpu|balanced|gpu` (default `on`),
//! registered in `RUNTIME_ONLY_KNOBS` in `pipeline/manifest.rs` so toggling it
//! never invalidates translated DXIL or the warm pipeline manifest.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::pegasus_coalesce::MAX_EXEC_CHUNK_LISTS;
use crate::pegasus_submit::DEFAULT_HOT_WINDOW_US;

/// Hard lower/upper safety bounds for `ExecuteCommandLists` chunk sizing.
pub(crate) const MIN_FLUSH_CHUNK_LISTS: usize = 1;
pub(crate) const MAX_FLUSH_CHUNK_LISTS: usize = 16;

/// Hard lower/upper safety bounds for `pegasus_submit` Ring-3 wait window (µs).
pub(crate) const MIN_HOT_WINDOW_US: u64 = 100;
pub(crate) const MAX_HOT_WINDOW_US: u64 = 500;

/// Per-regime `Coalesce 2.0` flush chunk limits.
pub(crate) const CHUNK_LIMIT_CPU_STARVED: usize = 4;
pub(crate) const CHUNK_LIMIT_BALANCED: usize = MAX_EXEC_CHUNK_LISTS; // 8
pub(crate) const CHUNK_LIMIT_GPU_BOUND: usize = 12;

/// Per-regime `pegasus_submit` Ring-3 hot wait windows (µs).
/// Bounded strictly to `100..=250 µs` so `pegasus-submit` never holds an SMT
/// sibling across multi-millisecond `DRAIN_DL_WAIT` blackouts.
pub(crate) const HOT_WINDOW_CPU_STARVED_ACTIVE_US: u64 = 250;
pub(crate) const HOT_WINDOW_CPU_STARVED_IDLE_US: u64 = 150;
pub(crate) const HOT_WINDOW_BALANCED_ACTIVE_US: u64 = DEFAULT_HOT_WINDOW_US; // 200
pub(crate) const HOT_WINDOW_BALANCED_IDLE_US: u64 = 150;
pub(crate) const HOT_WINDOW_GPU_BOUND_ACTIVE_US: u64 = 150;
pub(crate) const HOT_WINDOW_GPU_BOUND_IDLE_US: u64 = 100;

/// Consecutive qualifying frames required before switching regimes
/// (~0.5-0.6s sustained confirmation at 40-46 FPS).
pub(crate) const HYSTERESIS_HOLD_FRAMES: u32 = 24;

/// Exponential moving average smoothing factor (`alpha = 0.12`, ~8-frame time constant).
const EMA_ALPHA: f64 = 0.12;

/// Valid per-frame duration bounds (ms) to reject pause/loading/alt-tab spikes.
const MIN_VALID_FRAME_MS: f64 = 1.0;
const MAX_VALID_FRAME_MS: f64 = 250.0;

/// Low-load / menu guard: stay `Balanced` when frames are trivially fast.
const MENU_FRAME_CEILING_MS: f64 = 8.0;
const MENU_GPU_ACTIVE_CEILING_MS: f64 = 5.0;

/// Enter/exit deadband thresholds calibrated against Scene B (1440p/4K),
/// Gear Up (4K), open-road gameplay, and diverse GPU/CPU tiers.
/// Wide exit deadbands keep active regimes locked across normal frame-to-frame
/// camera and streaming variance without chattering back to `Balanced`.
const CPU_STARVED_ENTER_UNSENT_MS: f64 = 2.50;
const CPU_STARVED_ENTER_RATIO: f64 = 0.20;
const CPU_STARVED_EXIT_UNSENT_MS: f64 = 1.40;
const CPU_STARVED_EXIT_RATIO: f64 = 0.12;

const GPU_BOUND_ENTER_GPU_MS: f64 = 10.0;
const GPU_BOUND_ENTER_GPU_SHARE: f64 = 0.72;
const GPU_BOUND_ENTER_MAX_RATIO: f64 = 0.14;
const GPU_BOUND_ENTER_MAX_UNSENT_MS: f64 = 2.80;

const GPU_BOUND_EXIT_GPU_MS: f64 = 7.5;
const GPU_BOUND_EXIT_GPU_SHARE: f64 = 0.60;
const GPU_BOUND_EXIT_MAX_RATIO: f64 = 0.20;
const GPU_BOUND_EXIT_MAX_UNSENT_MS: f64 = 3.50;

/// Adaptive scheduling regime selected by Operation Chronos.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ChronosRegime {
    CpuStarved = 0,
    Balanced = 1,
    GpuBound = 2,
}

impl ChronosRegime {
    #[inline]
    pub(crate) const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::CpuStarved,
            2 => Self::GpuBound,
            _ => Self::Balanced,
        }
    }

    #[inline]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::CpuStarved => "cpu_starved",
            Self::Balanced => "balanced",
            Self::GpuBound => "gpu_bound",
        }
    }

    /// Safe `Coalesce 2.0` execution chunk size for this regime.
    #[inline]
    pub(crate) const fn flush_chunk_limit(self) -> usize {
        let raw = match self {
            Self::CpuStarved => CHUNK_LIMIT_CPU_STARVED,
            Self::Balanced => CHUNK_LIMIT_BALANCED,
            Self::GpuBound => CHUNK_LIMIT_GPU_BOUND,
        };
        if raw < MIN_FLUSH_CHUNK_LISTS {
            MIN_FLUSH_CHUNK_LISTS
        } else if raw > MAX_FLUSH_CHUNK_LISTS {
            MAX_FLUSH_CHUNK_LISTS
        } else {
            raw
        }
    }

    /// Safe `pegasus_submit` Ring-3 wait window (µs) for this regime.
    ///
    /// In `CpuStarved`, the boosted window applies **only** when
    /// `frame_in_flight` is `true` so idle waits between frames never burn
    /// extra Ring-3 spin time.
    #[inline]
    pub(crate) const fn hot_window_us(self, frame_in_flight: bool) -> u64 {
        let raw = match self {
            Self::CpuStarved => {
                if frame_in_flight {
                    HOT_WINDOW_CPU_STARVED_ACTIVE_US
                } else {
                    HOT_WINDOW_CPU_STARVED_IDLE_US
                }
            }
            Self::Balanced => {
                if frame_in_flight {
                    HOT_WINDOW_BALANCED_ACTIVE_US
                } else {
                    HOT_WINDOW_BALANCED_IDLE_US
                }
            }
            Self::GpuBound => {
                if frame_in_flight {
                    HOT_WINDOW_GPU_BOUND_ACTIVE_US
                } else {
                    HOT_WINDOW_GPU_BOUND_IDLE_US
                }
            }
        };
        if raw < MIN_HOT_WINDOW_US {
            MIN_HOT_WINDOW_US
        } else if raw > MAX_HOT_WINDOW_US {
            MAX_HOT_WINDOW_US
        } else {
            raw
        }
    }
}

/// Configured operating mode parsed from `PEGASUS_CHRONOS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChronosMode {
    /// Disabled (`PEGASUS_CHRONOS=off`): locks to baseline legacy constants.
    Off,
    /// Adaptive 3-state hysteresis controller (`PEGASUS_CHRONOS=on`, default).
    Auto,
    /// Forced regime override (`PEGASUS_CHRONOS=cpu|balanced|gpu`).
    Force(ChronosRegime),
}

impl ChronosMode {
    #[inline]
    pub(crate) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub(crate) const fn initial_regime(self) -> ChronosRegime {
        match self {
            Self::Off | Self::Auto => ChronosRegime::Balanced,
            Self::Force(r) => r,
        }
    }
}

/// Parses `PEGASUS_CHRONOS=on|off|cpu|balanced|gpu` (defaults to [`ChronosMode::Auto`]).
pub(crate) fn parse_mode(raw: Option<&str>) -> ChronosMode {
    let Some(token) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return ChronosMode::Auto;
    };
    if token.eq_ignore_ascii_case("off")
        || token == "0"
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no")
    {
        ChronosMode::Off
    } else if token.eq_ignore_ascii_case("cpu") || token.eq_ignore_ascii_case("cpu_starved") {
        ChronosMode::Force(ChronosRegime::CpuStarved)
    } else if token.eq_ignore_ascii_case("balanced") {
        ChronosMode::Force(ChronosRegime::Balanced)
    } else if token.eq_ignore_ascii_case("gpu") || token.eq_ignore_ascii_case("gpu_bound") {
        ChronosMode::Force(ChronosRegime::GpuBound)
    } else {
        ChronosMode::Auto
    }
}

/// Per-frame host/GPU timing telemetry fed into Operation Chronos once per
/// completed frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChronosFrameSample {
    pub(crate) not_yet_sent_ms: f64,
    pub(crate) between_lists_ms: f64,
    pub(crate) gpu_active_ms: f64,
    pub(crate) frame_ms: f64,
}

/// Non-destructive telemetry snapshot exported into `diag_snapshot/state.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChronosSnapshot {
    pub(crate) enabled: bool,
    pub(crate) regime: &'static str,
    pub(crate) flush_chunk_limit: usize,
    pub(crate) hot_window_us: u64,
    pub(crate) transitions: u64,
    pub(crate) ema_unsent_ms: f64,
    pub(crate) ema_gpu_active_ms: f64,
}

/// Pure, allocation-free adaptive scheduling state machine.
pub(crate) struct ChronosController {
    mode: ChronosMode,
    regime: ChronosRegime,
    pending_target: Option<ChronosRegime>,
    pending_streak: u32,
    transitions: u64,
    initialized_ema: bool,
    ema_unsent_ms: f64,
    ema_between_lists_ms: f64,
    ema_gpu_active_ms: f64,
    ema_frame_ms: f64,
}

impl ChronosController {
    pub(crate) const fn new(mode: ChronosMode) -> Self {
        Self {
            mode,
            regime: mode.initial_regime(),
            pending_target: None,
            pending_streak: 0,
            transitions: 0,
            initialized_ema: false,
            ema_unsent_ms: 0.0,
            ema_between_lists_ms: 0.0,
            ema_gpu_active_ms: 0.0,
            ema_frame_ms: 0.0,
        }
    }

    #[inline]
    pub(crate) const fn regime(&self) -> ChronosRegime {
        self.regime
    }

    #[inline]
    pub(crate) const fn flush_chunk_limit(&self) -> usize {
        if matches!(self.mode, ChronosMode::Off) {
            CHUNK_LIMIT_BALANCED
        } else {
            self.regime.flush_chunk_limit()
        }
    }

    #[inline]
    pub(crate) const fn hot_window_us(&self, frame_in_flight: bool) -> u64 {
        if matches!(self.mode, ChronosMode::Off) {
            ChronosRegime::Balanced.hot_window_us(frame_in_flight)
        } else {
            self.regime.hot_window_us(frame_in_flight)
        }
    }

    pub(crate) const fn snapshot(&self) -> ChronosSnapshot {
        ChronosSnapshot {
            enabled: self.mode.is_enabled(),
            regime: self.regime.as_str(),
            flush_chunk_limit: self.flush_chunk_limit(),
            hot_window_us: self.hot_window_us(true),
            transitions: self.transitions,
            ema_unsent_ms: self.ema_unsent_ms,
            ema_gpu_active_ms: self.ema_gpu_active_ms,
        }
    }

    /// Processes one completed frame sample in `O(1)` time with zero allocations.
    /// Returns `Some((previous_regime, new_regime))` strictly on an actual regime
    /// transition.
    pub(crate) fn observe(
        &mut self,
        sample: ChronosFrameSample,
    ) -> Option<(ChronosRegime, ChronosRegime)> {
        if !sample_is_valid(&sample) {
            return None;
        }

        let frame_ms = sample.frame_ms;
        let unsent_ms = sample.not_yet_sent_ms.clamp(0.0, frame_ms);
        let between_ms = sample.between_lists_ms.clamp(0.0, frame_ms);
        let gpu_active_ms = sample.gpu_active_ms.clamp(0.0, frame_ms * 1.5);

        if !self.initialized_ema {
            self.ema_unsent_ms = unsent_ms;
            self.ema_between_lists_ms = between_ms;
            self.ema_gpu_active_ms = gpu_active_ms;
            self.ema_frame_ms = frame_ms;
            self.initialized_ema = true;
        } else {
            let keep = 1.0 - EMA_ALPHA;
            self.ema_unsent_ms = keep * self.ema_unsent_ms + EMA_ALPHA * unsent_ms;
            self.ema_between_lists_ms = keep * self.ema_between_lists_ms + EMA_ALPHA * between_ms;
            self.ema_gpu_active_ms = keep * self.ema_gpu_active_ms + EMA_ALPHA * gpu_active_ms;
            self.ema_frame_ms = keep * self.ema_frame_ms + EMA_ALPHA * frame_ms;
        }

        if !matches!(self.mode, ChronosMode::Auto) {
            self.pending_target = None;
            self.pending_streak = 0;
            return None;
        }

        let desired = self.classify_with_hysteresis();
        if desired == self.regime {
            self.pending_target = None;
            self.pending_streak = 0;
            return None;
        }

        if self.pending_target == Some(desired) {
            self.pending_streak = self.pending_streak.saturating_add(1);
        } else {
            self.pending_target = Some(desired);
            self.pending_streak = 1;
        }

        if self.pending_streak >= HYSTERESIS_HOLD_FRAMES {
            let previous = self.regime;
            self.regime = desired;
            self.pending_target = None;
            self.pending_streak = 0;
            self.transitions = self.transitions.saturating_add(1);
            Some((previous, desired))
        } else {
            None
        }
    }

    fn classify_with_hysteresis(&self) -> ChronosRegime {
        if self.ema_frame_ms < MENU_FRAME_CEILING_MS
            && self.ema_gpu_active_ms < MENU_GPU_ACTIVE_CEILING_MS
        {
            return ChronosRegime::Balanced;
        }

        let unsent = self.ema_unsent_ms;
        let gpu = self.ema_gpu_active_ms;
        let frame = self.ema_frame_ms.max(1.0);
        let unsent_vs_gpu = unsent / gpu.max(1.0);
        let gpu_share = gpu / frame;

        let wants_cpu_starved_enter =
            unsent >= CPU_STARVED_ENTER_UNSENT_MS && unsent_vs_gpu >= CPU_STARVED_ENTER_RATIO;
        let stays_cpu_starved =
            unsent >= CPU_STARVED_EXIT_UNSENT_MS && unsent_vs_gpu >= CPU_STARVED_EXIT_RATIO;

        let wants_gpu_bound_enter = gpu >= GPU_BOUND_ENTER_GPU_MS
            && gpu_share >= GPU_BOUND_ENTER_GPU_SHARE
            && unsent_vs_gpu <= GPU_BOUND_ENTER_MAX_RATIO
            && unsent <= GPU_BOUND_ENTER_MAX_UNSENT_MS;
        let stays_gpu_bound = gpu >= GPU_BOUND_EXIT_GPU_MS
            && gpu_share >= GPU_BOUND_EXIT_GPU_SHARE
            && unsent_vs_gpu <= GPU_BOUND_EXIT_MAX_RATIO
            && unsent <= GPU_BOUND_EXIT_MAX_UNSENT_MS;

        match self.regime {
            ChronosRegime::CpuStarved => {
                if wants_gpu_bound_enter {
                    ChronosRegime::GpuBound
                } else if stays_cpu_starved {
                    ChronosRegime::CpuStarved
                } else {
                    ChronosRegime::Balanced
                }
            }
            ChronosRegime::GpuBound => {
                if wants_cpu_starved_enter {
                    ChronosRegime::CpuStarved
                } else if stays_gpu_bound {
                    ChronosRegime::GpuBound
                } else {
                    ChronosRegime::Balanced
                }
            }
            ChronosRegime::Balanced => {
                if wants_cpu_starved_enter {
                    ChronosRegime::CpuStarved
                } else if wants_gpu_bound_enter {
                    ChronosRegime::GpuBound
                } else {
                    ChronosRegime::Balanced
                }
            }
        }
    }
}

#[inline]
fn sample_is_valid(s: &ChronosFrameSample) -> bool {
    s.frame_ms.is_finite()
        && s.not_yet_sent_ms.is_finite()
        && s.between_lists_ms.is_finite()
        && s.gpu_active_ms.is_finite()
        && s.not_yet_sent_ms >= 0.0
        && s.between_lists_ms >= 0.0
        && s.gpu_active_ms >= 0.0
        && (MIN_VALID_FRAME_MS..=MAX_VALID_FRAME_MS).contains(&s.frame_ms)
}

// ---------------------------------------------------------------------------
// Global lock-free published state & once-per-frame controller handle
// ---------------------------------------------------------------------------

static INIT: OnceLock<()> = OnceLock::new();
static CONTROLLER: OnceLock<Mutex<ChronosController>> = OnceLock::new();

static PUBLISHED_ENABLED: AtomicBool = AtomicBool::new(true);
static PUBLISHED_REGIME: AtomicU8 = AtomicU8::new(ChronosRegime::Balanced as u8);
static PUBLISHED_CHUNK_LIMIT: AtomicUsize = AtomicUsize::new(CHUNK_LIMIT_BALANCED);
static PUBLISHED_HOT_ACTIVE_US: AtomicU64 = AtomicU64::new(HOT_WINDOW_BALANCED_ACTIVE_US);
static PUBLISHED_HOT_IDLE_US: AtomicU64 = AtomicU64::new(HOT_WINDOW_BALANCED_IDLE_US);
static PUBLISHED_TRANSITIONS: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_EMA_UNSENT_BITS: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_EMA_GPU_ACTIVE_BITS: AtomicU64 = AtomicU64::new(0);
static FRAME_SUBMISSION_ACTIVE: AtomicBool = AtomicBool::new(false);

fn ensure_initialized() {
    INIT.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_CHRONOS").ok();
        let mode = parse_mode(raw.as_deref());
        let ctrl = ChronosController::new(mode);
        publish(&ctrl);
        let _ = CONTROLLER.set(Mutex::new(ctrl));
    });
}

fn publish(ctrl: &ChronosController) {
    PUBLISHED_ENABLED.store(ctrl.mode.is_enabled(), Ordering::Relaxed);
    PUBLISHED_REGIME.store(ctrl.regime() as u8, Ordering::Relaxed);
    PUBLISHED_CHUNK_LIMIT.store(ctrl.flush_chunk_limit(), Ordering::Relaxed);
    PUBLISHED_HOT_ACTIVE_US.store(ctrl.hot_window_us(true), Ordering::Relaxed);
    PUBLISHED_HOT_IDLE_US.store(ctrl.hot_window_us(false), Ordering::Relaxed);
    PUBLISHED_TRANSITIONS.store(ctrl.transitions, Ordering::Relaxed);
    PUBLISHED_EMA_UNSENT_BITS.store(ctrl.ema_unsent_ms.to_bits(), Ordering::Relaxed);
    PUBLISHED_EMA_GPU_ACTIVE_BITS.store(ctrl.ema_gpu_active_ms.to_bits(), Ordering::Relaxed);
}

/// Returns the current safe `Coalesce 2.0` execution chunk limit (`O(1)` lock-free).
#[inline]
pub(crate) fn flush_chunk_limit() -> usize {
    ensure_initialized();
    PUBLISHED_CHUNK_LIMIT
        .load(Ordering::Relaxed)
        .clamp(MIN_FLUSH_CHUNK_LISTS, MAX_FLUSH_CHUNK_LISTS)
}

/// Returns the current published Operation Chronos scheduling regime (`O(1)` lock-free).
#[inline]
pub(crate) fn current_regime() -> ChronosRegime {
    ensure_initialized();
    ChronosRegime::from_u8(PUBLISHED_REGIME.load(Ordering::Relaxed))
}

/// Returns whether a multi-list submission packet should use progressive ramp-up early kickoff
/// (`1 -> 2 -> 4 -> chunk_limit`) to break pre-G-Buffer / inter-packet GPU starvation bubbles.
///
/// Strictly disabled in [`ChronosRegime::GpuBound`] so GPU-bound workloads keep full
/// `12`-list chunks with zero extra `ExecuteCommandLists` calls.
#[inline]
pub(crate) const fn should_early_kick(regime: ChronosRegime, after_idle: bool) -> bool {
    match regime {
        ChronosRegime::GpuBound => false,
        ChronosRegime::CpuStarved => true,
        ChronosRegime::Balanced => after_idle,
    }
}

/// Selects the per-op `ExecuteCommandLists` chunk ceiling for `MainExec` on `pegasus-submit`.
///
/// - When the GPU already has unfinished work queued ahead (`gpu_has_backlog && !after_idle
///   && !rt_overlap_priority`), expands the chunk limit to [`MAX_FLUSH_CHUNK_LISTS`] (`12`)
///   so mid- and late-frame submissions (such as the 8-list pre-PoissonDisc batch) execute
///   in ONE contiguous `ExecuteCommandLists` call instead of artificially splitting at 4 lists
///   with an inter-ECL WDDM/GPU end-of-pipe drain.
/// - When the GPU is idle/catching up (`!gpu_has_backlog || after_idle`) or an async-RT
///   compute batch is actively overlapping `DIRECT` (`rt_overlap_priority`), preserves
///   `regime_limit` so `DIRECT` receives immediate low-latency work.
#[inline]
pub(crate) const fn effective_chunk_limit_for_op(
    regime_limit: usize,
    after_idle: bool,
    gpu_has_backlog: bool,
    rt_overlap_priority: bool,
) -> usize {
    if gpu_has_backlog && !after_idle && !rt_overlap_priority {
        MAX_FLUSH_CHUNK_LISTS
    } else {
        regime_limit
    }
}

/// Returns the current safe `pegasus_submit` Ring-3 wait window in microseconds
/// (`O(1)` lock-free).
#[inline]
pub(crate) fn hot_window_us(frame_in_flight: bool) -> u64 {
    ensure_initialized();
    let raw = if frame_in_flight {
        PUBLISHED_HOT_ACTIVE_US.load(Ordering::Relaxed)
    } else {
        PUBLISHED_HOT_IDLE_US.load(Ordering::Relaxed)
    };
    raw.clamp(MIN_HOT_WINDOW_US, MAX_HOT_WINDOW_US)
}

/// Marks whether host command-list submissions for the current frame are
/// actively in flight (`true` on `pegasus_submit::enqueue`, `false` once
/// `Present` completes). Strictly lock-free.
#[inline]
pub(crate) fn mark_frame_submission_active(active: bool) {
    FRAME_SUBMISSION_ACTIVE.store(active, Ordering::Relaxed);
}

/// Returns whether a frame submission burst is currently active (`O(1)` lock-free).
#[inline]
pub(crate) fn is_frame_submission_active() -> bool {
    FRAME_SUBMISSION_ACTIVE.load(Ordering::Relaxed)
}

/// Updates Operation Chronos once per completed frame and publishes any updated
/// scheduling policy atomically for lock-free hot-path readers.
pub(crate) fn record_frame(sample: ChronosFrameSample) {
    ensure_initialized();
    let Some(lock) = CONTROLLER.get() else {
        return;
    };
    let mut ctrl = lock.lock().unwrap_or_else(|e| e.into_inner());
    let transition = ctrl.observe(sample);
    publish(&ctrl);
    let snap = ctrl.snapshot();
    drop(ctrl);

    if let Some((from, to)) = transition {
        tracing::debug!(
            from = from.as_str(),
            to = to.as_str(),
            flush_chunk_limit = snap.flush_chunk_limit,
            hot_window_us = snap.hot_window_us,
            transitions = snap.transitions,
            ema_unsent_ms = format_args!("{:.3}", snap.ema_unsent_ms),
            ema_gpu_active_ms = format_args!("{:.3}", snap.ema_gpu_active_ms),
            "chronos: scheduling regime transition"
        );
    }
}

/// Returns a non-destructive, lock-free snapshot of Operation Chronos for
/// `diag_snapshot/state.json`.
pub(crate) fn snapshot() -> ChronosSnapshot {
    ensure_initialized();
    let enabled = PUBLISHED_ENABLED.load(Ordering::Relaxed);
    let regime = ChronosRegime::from_u8(PUBLISHED_REGIME.load(Ordering::Relaxed));
    let flush_chunk_limit = PUBLISHED_CHUNK_LIMIT
        .load(Ordering::Relaxed)
        .clamp(MIN_FLUSH_CHUNK_LISTS, MAX_FLUSH_CHUNK_LISTS);
    let hot_window_us = PUBLISHED_HOT_ACTIVE_US
        .load(Ordering::Relaxed)
        .clamp(MIN_HOT_WINDOW_US, MAX_HOT_WINDOW_US);
    ChronosSnapshot {
        enabled,
        regime: regime.as_str(),
        flush_chunk_limit,
        hot_window_us,
        transitions: PUBLISHED_TRANSITIONS.load(Ordering::Relaxed),
        ema_unsent_ms: f64::from_bits(PUBLISHED_EMA_UNSENT_BITS.load(Ordering::Relaxed)),
        ema_gpu_active_ms: f64::from_bits(PUBLISHED_EMA_GPU_ACTIVE_BITS.load(Ordering::Relaxed)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(unsent: f64, between: f64, gpu_active: f64, frame: f64) -> ChronosFrameSample {
        ChronosFrameSample {
            not_yet_sent_ms: unsent,
            between_lists_ms: between,
            gpu_active_ms: gpu_active,
            frame_ms: frame,
        }
    }

    #[test]
    fn default_starts_balanced_with_legacy_constants() {
        let ctrl = ChronosController::new(ChronosMode::Auto);
        assert_eq!(ctrl.regime(), ChronosRegime::Balanced);
        assert_eq!(ctrl.flush_chunk_limit(), MAX_EXEC_CHUNK_LISTS);
        assert_eq!(ctrl.hot_window_us(true), DEFAULT_HOT_WINDOW_US);
        assert_eq!(ctrl.hot_window_us(false), HOT_WINDOW_BALANCED_IDLE_US);
        let snap = ctrl.snapshot();
        assert!(snap.enabled);
        assert_eq!(snap.regime, "balanced");
        assert_eq!(snap.flush_chunk_limit, 8);
        assert_eq!(snap.hot_window_us, 200);
        assert_eq!(snap.transitions, 0);
    }

    #[test]
    fn should_early_kick_gates_by_regime_and_idle_bubble() {
        assert!(should_early_kick(ChronosRegime::CpuStarved, true));
        assert!(should_early_kick(ChronosRegime::CpuStarved, false));
        assert!(should_early_kick(ChronosRegime::Balanced, true));
        assert!(!should_early_kick(ChronosRegime::Balanced, false));
        assert!(!should_early_kick(ChronosRegime::GpuBound, true));
        assert!(!should_early_kick(ChronosRegime::GpuBound, false));
        // Lock-free published regime reader is always a valid variant.
        let _ = current_regime().as_str();
    }

    #[test]
    fn env_parser_handles_all_modes_and_aliases() {
        assert_eq!(parse_mode(None), ChronosMode::Auto);
        assert_eq!(parse_mode(Some("")), ChronosMode::Auto);
        assert_eq!(parse_mode(Some("on")), ChronosMode::Auto);
        assert_eq!(parse_mode(Some("ON")), ChronosMode::Auto);
        assert_eq!(parse_mode(Some("1")), ChronosMode::Auto);
        assert_eq!(parse_mode(Some("off")), ChronosMode::Off);
        assert_eq!(parse_mode(Some("0")), ChronosMode::Off);
        assert_eq!(parse_mode(Some("false")), ChronosMode::Off);
        assert_eq!(
            parse_mode(Some("cpu")),
            ChronosMode::Force(ChronosRegime::CpuStarved)
        );
        assert_eq!(
            parse_mode(Some("CPU_STARVED")),
            ChronosMode::Force(ChronosRegime::CpuStarved)
        );
        assert_eq!(
            parse_mode(Some("balanced")),
            ChronosMode::Force(ChronosRegime::Balanced)
        );
        assert_eq!(
            parse_mode(Some("gpu")),
            ChronosMode::Force(ChronosRegime::GpuBound)
        );
        assert_eq!(
            parse_mode(Some("gpu_bound")),
            ChronosMode::Force(ChronosRegime::GpuBound)
        );
    }

    #[test]
    fn off_mode_locks_legacy_constants_regardless_of_telemetry() {
        let mut ctrl = ChronosController::new(ChronosMode::Off);
        for _ in 0..40 {
            assert_eq!(ctrl.observe(sample(6.88, 8.05, 7.59, 23.0)), None);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::Balanced);
        assert_eq!(ctrl.flush_chunk_limit(), MAX_EXEC_CHUNK_LISTS);
        assert_eq!(ctrl.hot_window_us(true), DEFAULT_HOT_WINDOW_US);
        assert_eq!(ctrl.hot_window_us(false), HOT_WINDOW_BALANCED_IDLE_US);
        let snap = ctrl.snapshot();
        assert!(!snap.enabled);
        assert_eq!(snap.transitions, 0);
    }

    #[test]
    fn forced_modes_hold_target_regime_and_gate_cpu_starved_hot_window() {
        let mut cpu = ChronosController::new(ChronosMode::Force(ChronosRegime::CpuStarved));
        assert_eq!(cpu.flush_chunk_limit(), 4);
        assert_eq!(cpu.hot_window_us(true), 250);
        assert_eq!(cpu.hot_window_us(false), 150);
        for _ in 0..30 {
            assert_eq!(cpu.observe(sample(0.70, 2.46, 16.84, 21.6)), None);
        }
        assert_eq!(cpu.regime(), ChronosRegime::CpuStarved);

        let mut gpu = ChronosController::new(ChronosMode::Force(ChronosRegime::GpuBound));
        assert_eq!(gpu.flush_chunk_limit(), 12);
        assert_eq!(gpu.hot_window_us(true), 150);
        assert_eq!(gpu.hot_window_us(false), 100);
        for _ in 0..30 {
            assert_eq!(gpu.observe(sample(6.88, 8.05, 7.59, 23.0)), None);
        }
        assert_eq!(gpu.regime(), ChronosRegime::GpuBound);

        let mut bal = ChronosController::new(ChronosMode::Force(ChronosRegime::Balanced));
        assert_eq!(bal.hot_window_us(true), 200);
        assert_eq!(bal.hot_window_us(false), 150);
        for _ in 0..30 {
            assert_eq!(bal.observe(sample(6.88, 8.05, 7.59, 23.0)), None);
        }
        assert_eq!(bal.regime(), ChronosRegime::Balanced);
        assert_eq!(bal.flush_chunk_limit(), 8);
    }

    #[test]
    fn hysteresis_requires_24_consecutive_frames_and_prevents_chatter() {
        assert_eq!(HYSTERESIS_HOLD_FRAMES, 24);

        let mut ctrl = ChronosController::new(ChronosMode::Auto);
        let scene_b = sample(3.552, 4.675, 13.59, 22.0);
        let deadband = sample(1.75, 2.80, 13.50, 22.0);

        // 23 qualifying frames must NOT switch yet.
        for _ in 0..(HYSTERESIS_HOLD_FRAMES - 1) {
            assert_eq!(ctrl.observe(scene_b), None);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::Balanced);
        assert_eq!(ctrl.snapshot().transitions, 0);

        // 24th consecutive frame switches into CpuStarved.
        assert_eq!(
            ctrl.observe(scene_b),
            Some((ChronosRegime::Balanced, ChronosRegime::CpuStarved))
        );
        assert_eq!(ctrl.flush_chunk_limit(), 4);
        assert_eq!(ctrl.hot_window_us(true), 250);
        assert_eq!(ctrl.hot_window_us(false), 150);
        assert_eq!(ctrl.snapshot().transitions, 1);

        // Settling inside the widened deadband (1.75 ms unsent, ratio ~0.13) must NOT chatter back!
        for _ in 0..60 {
            assert_eq!(ctrl.observe(deadband), None);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::CpuStarved);
        assert_eq!(ctrl.snapshot().transitions, 1);

        // Alternating 12-frame bursts between Gear Up and Scene B never sustain 24 consecutive
        // frames toward another regime -> 0 switches.
        let gear_up = sample(0.698, 2.465, 16.84, 21.6);
        let mut transitions = 0u32;
        for _ in 0..8 {
            for _ in 0..12 {
                if ctrl.observe(gear_up).is_some() {
                    transitions += 1;
                }
            }
            for _ in 0..12 {
                if ctrl.observe(scene_b).is_some() {
                    transitions += 1;
                }
            }
        }
        assert_eq!(transitions, 0, "interrupted streaks must not chatter");

        // Fresh controller entering GpuBound also requires 24 consecutive frames.
        let mut gpu_ctrl = ChronosController::new(ChronosMode::Auto);
        for _ in 0..(HYSTERESIS_HOLD_FRAMES - 1) {
            assert_eq!(gpu_ctrl.observe(gear_up), None);
        }
        assert_eq!(gpu_ctrl.regime(), ChronosRegime::Balanced);
        assert_eq!(
            gpu_ctrl.observe(gear_up),
            Some((ChronosRegime::Balanced, ChronosRegime::GpuBound))
        );
        assert_eq!(gpu_ctrl.snapshot().transitions, 1);
    }

    #[test]
    fn noisy_scene_b_enters_cpu_starved_once_with_zero_chatter() {
        let mut ctrl = ChronosController::new(ChronosMode::Auto);
        let mut chatter_after_lock = 0u32;
        let mut locked = false;
        let mut min_unsent = f64::INFINITY;
        let mut max_unsent = f64::NEG_INFINITY;
        let mut min_gpu = f64::INFINITY;
        let mut max_gpu = f64::NEG_INFINITY;

        // 3,000 noisy Scene B frames (~68s at 44 FPS): unsent 2.5..4.5 ms, gpu 11.5..14.5 ms,
        // plus periodic 10-frame camera/streaming dips to verify transient immunity.
        for i in 0..3_000usize {
            let s = if locked && i % 300 >= 285 && i % 300 < 295 {
                // Brief 10-frame transient dip right outside normal Scene B variance.
                sample(1.65, 2.75, 14.50, 23.0)
            } else {
                let u_phase = ((i * 37 + 13) % 101) as f64 / 100.0;
                let g_phase = ((i * 53 + 29) % 101) as f64 / 100.0;
                let unsent = 2.5 + 2.0 * u_phase;
                let gpu = 11.5 + 3.0 * g_phase;
                let between = unsent + 1.1;
                let frame = (gpu + between + 4.5).clamp(20.5, 26.0);
                min_unsent = min_unsent.min(unsent);
                max_unsent = max_unsent.max(unsent);
                min_gpu = min_gpu.min(gpu);
                max_gpu = max_gpu.max(gpu);
                sample(unsent, between, gpu, frame)
            };

            if let Some((from, to)) = ctrl.observe(s) {
                if !locked {
                    assert_eq!(
                        (from, to),
                        (ChronosRegime::Balanced, ChronosRegime::CpuStarved)
                    );
                    locked = true;
                } else {
                    chatter_after_lock += 1;
                }
            }
        }

        assert!(locked, "noisy Scene B must enter CpuStarved");
        assert_eq!(min_unsent, 2.5);
        assert_eq!(max_unsent, 4.5);
        assert_eq!(min_gpu, 11.5);
        assert_eq!(max_gpu, 14.5);
        assert_eq!(chatter_after_lock, 0, "noisy Scene B must not chatter");
        assert_eq!(ctrl.regime(), ChronosRegime::CpuStarved);
        assert_eq!(ctrl.flush_chunk_limit(), 4);
        assert_eq!(ctrl.hot_window_us(true), 250);
        assert_eq!(ctrl.snapshot().transitions, 1);
    }

    #[test]
    fn noisy_gear_up_enters_gpu_bound_once_with_zero_chatter() {
        let mut ctrl = ChronosController::new(ChronosMode::Auto);
        let mut chatter_after_lock = 0u32;
        let mut locked = false;
        let mut min_unsent = f64::INFINITY;
        let mut max_unsent = f64::NEG_INFINITY;
        let mut min_gpu = f64::INFINITY;
        let mut max_gpu = f64::NEG_INFINITY;

        // 3,000 noisy Gear Up frames (~65s at 46 FPS): unsent 0.4..1.1 ms, gpu 15.5..18.0 ms,
        // plus periodic 10-frame frametime bumps to verify widened GPU-bound exit deadband.
        for i in 0..3_000usize {
            let s = if locked && i % 300 >= 285 && i % 300 < 295 {
                // Brief 10-frame streaming hitch lowering instantaneous gpu_share to ~0.62.
                sample(1.75, 3.20, 15.00, 24.2)
            } else {
                let u_phase = ((i * 41 + 7) % 101) as f64 / 100.0;
                let g_phase = ((i * 67 + 19) % 101) as f64 / 100.0;
                let unsent = 0.4 + 0.7 * u_phase;
                let gpu = 15.5 + 2.5 * g_phase;
                let between = unsent + 1.7;
                let extra = 1.8 + 0.8 * (((i * 23) % 11) as f64 / 10.0);
                let frame = gpu + between + extra;
                min_unsent = min_unsent.min(unsent);
                max_unsent = max_unsent.max(unsent);
                min_gpu = min_gpu.min(gpu);
                max_gpu = max_gpu.max(gpu);
                sample(unsent, between, gpu, frame)
            };

            if let Some((from, to)) = ctrl.observe(s) {
                if !locked {
                    assert_eq!(
                        (from, to),
                        (ChronosRegime::Balanced, ChronosRegime::GpuBound)
                    );
                    locked = true;
                } else {
                    chatter_after_lock += 1;
                }
            }
        }

        assert!(locked, "noisy Gear Up must enter GpuBound");
        assert!((min_unsent - 0.4).abs() < 1e-12);
        assert!((max_unsent - 1.1).abs() < 1e-12);
        assert!((min_gpu - 15.5).abs() < 1e-12);
        assert!((max_gpu - 18.0).abs() < 1e-12);
        assert_eq!(chatter_after_lock, 0, "noisy Gear Up must not chatter");
        assert_eq!(ctrl.regime(), ChronosRegime::GpuBound);
        assert_eq!(ctrl.flush_chunk_limit(), 12);
        assert_eq!(ctrl.hot_window_us(true), 150);
        assert_eq!(ctrl.hot_window_us(false), 100);
        assert_eq!(ctrl.snapshot().transitions, 1);
    }

    #[test]
    fn global_lock_free_accessors_stay_within_hard_safety_bounds() {
        let limit = flush_chunk_limit();
        assert!((MIN_FLUSH_CHUNK_LISTS..=MAX_FLUSH_CHUNK_LISTS).contains(&limit));
        let hot_active = hot_window_us(true);
        let hot_idle = hot_window_us(false);
        assert!((MIN_HOT_WINDOW_US..=MAX_HOT_WINDOW_US).contains(&hot_active));
        assert!((MIN_HOT_WINDOW_US..=MAX_HOT_WINDOW_US).contains(&hot_idle));
        mark_frame_submission_active(true);
        assert!(is_frame_submission_active());
        mark_frame_submission_active(false);
        assert!(!is_frame_submission_active());
        let snap = snapshot();
        assert!((MIN_FLUSH_CHUNK_LISTS..=MAX_FLUSH_CHUNK_LISTS).contains(&snap.flush_chunk_limit));
        assert!((MIN_HOT_WINDOW_US..=MAX_HOT_WINDOW_US).contains(&snap.hot_window_us));
    }

    #[test]
    fn real_telemetry_replay_across_scene_b_gear_up_and_menus() {
        let mut ctrl = ChronosController::new(ChronosMode::Auto);

        // 1. Launch 4 (1440p Scene B, severe CPU starvation) -> CpuStarved.
        let scene_b_1440p = sample(6.882, 8.054, 7.59, 23.0);
        for _ in 0..HYSTERESIS_HOLD_FRAMES {
            ctrl.observe(scene_b_1440p);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::CpuStarved);
        assert_eq!(ctrl.flush_chunk_limit(), 4);

        // 2. Launch 2 (4K Scene B, moderate CPU starvation) -> remains CpuStarved.
        let scene_b_4k = sample(3.552, 4.675, 13.59, 22.0);
        for _ in 0..40 {
            ctrl.observe(scene_b_4k);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::CpuStarved);

        // 3. Launch 3 (4K Gear Up indoor, GPU-bound) -> cleanly shifts to GpuBound.
        let gear_up_4k = sample(0.698, 2.465, 16.84, 21.6);
        for _ in 0..60 {
            ctrl.observe(gear_up_4k);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::GpuBound);
        assert_eq!(ctrl.flush_chunk_limit(), 12);
        assert_eq!(ctrl.hot_window_us(true), 150);
        assert_eq!(ctrl.hot_window_us(false), 100);

        // 4. Pause / fast menu frames -> drops safely back to Balanced.
        let menu = sample(1.4, 1.5, 0.8, 3.0);
        for _ in 0..60 {
            ctrl.observe(menu);
        }
        assert_eq!(ctrl.regime(), ChronosRegime::Balanced);
        assert_eq!(ctrl.flush_chunk_limit(), 8);
        assert_eq!(ctrl.hot_window_us(true), 200);
        assert_eq!(ctrl.hot_window_us(false), 150);
    }

    #[test]
    fn default_card_clock_proxy_classifies_all_three_scenes_accurately() {
        // Simulates CARD_TIMES=0 where CardClock provides per-frame idle_ms & active_est_ms.
        let mut ctrl = ChronosController::new(ChronosMode::Auto);

        // 4K Scene B (81.8% busy @ 22.0 ms -> ~4.00 ms idle, 18.00 ms active) -> CpuStarved.
        for _ in 0..HYSTERESIS_HOLD_FRAMES {
            ctrl.observe(sample(4.00, 4.00, 18.00, 22.0));
        }
        assert_eq!(ctrl.regime(), ChronosRegime::CpuStarved);

        // 4K Gear Up (88.2% busy @ 21.6 ms -> ~2.55 ms idle, 19.05 ms active) -> GpuBound.
        for _ in 0..60 {
            ctrl.observe(sample(2.55, 2.55, 19.05, 21.6));
        }
        assert_eq!(ctrl.regime(), ChronosRegime::GpuBound);
    }

    #[test]
    fn nan_zero_negative_and_extreme_spike_immunity() {
        let mut ctrl = ChronosController::new(ChronosMode::Auto);
        let good = sample(3.552, 4.675, 13.59, 22.0);
        for _ in 0..HYSTERESIS_HOLD_FRAMES {
            ctrl.observe(good);
        }
        let before = ctrl.snapshot();
        assert_eq!(before.regime, "cpu_starved");

        for bad in [
            sample(f64::NAN, 1.0, 10.0, 20.0),
            sample(1.0, f64::INFINITY, 10.0, 20.0),
            sample(1.0, 1.0, f64::NEG_INFINITY, 20.0),
            sample(1.0, 1.0, 10.0, f64::NAN),
            sample(-1.0, 1.0, 10.0, 20.0),
            sample(1.0, -0.5, 10.0, 20.0),
            sample(1.0, 1.0, -3.0, 20.0),
            sample(0.0, 0.0, 0.0, 0.0),
            sample(0.1, 0.1, 0.1, 0.5),        // sub-1ms invalid
            sample(450.0, 450.0, 10.0, 500.0), // loading-screen hitch spike
        ] {
            assert_eq!(ctrl.observe(bad), None);
        }

        let after = ctrl.snapshot();
        assert_eq!(after.regime, before.regime);
        assert_eq!(after.transitions, before.transitions);
        assert!((after.ema_unsent_ms - before.ema_unsent_ms).abs() < 1e-12);
        assert!((after.ema_gpu_active_ms - before.ema_gpu_active_ms).abs() < 1e-12);
    }

    #[test]
    fn gpu_backlog_fuses_mid_frame_chunks_without_delaying_idle_or_async_rt_overlap() {
        // Mid/late-frame packet while GPU already has queued backlog -> fuses up to 12 lists
        // (prevents 4+4 artificial ECL split between CL 742403 and CL 742495).
        assert_eq!(
            effective_chunk_limit_for_op(4, false, true, false),
            MAX_FLUSH_CHUNK_LISTS
        );
        assert_eq!(
            effective_chunk_limit_for_op(8, false, true, false),
            MAX_FLUSH_CHUNK_LISTS
        );

        // Idle GPU / early-frame catch-up / after_idle wakeup -> preserves small regime limit.
        assert_eq!(effective_chunk_limit_for_op(4, true, true, false), 4);
        assert_eq!(effective_chunk_limit_for_op(4, false, false, false), 4);
        assert_eq!(effective_chunk_limit_for_op(8, true, false, false), 8);

        // Active async-RT overlap priority -> preserves small regime limit so DIRECT kicks fast.
        assert_eq!(effective_chunk_limit_for_op(4, false, true, true), 4);
        assert_eq!(effective_chunk_limit_for_op(8, false, true, true), 8);
    }
}
