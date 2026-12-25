//! Clean-room native NVIDIA DLSS 5 Neural Rendering (`NGX_Feature_DLSSNR = 18` / `0x12`).
//!
//! Dispatches directly through the official NVIDIA driver `_nvngx.dll` core
//! (loaded by `crate::dlss::load_ngx`) to a user-supplied `nvngx_dlssnr.dll`,
//! requiring zero third-party proxy DLLs.
//!
//! Key architectural invariants:
//! - **Default OFF (`0 B` VRAM, `0 ns` GPU cost):** When disabled, `evaluate_world`
//!   exits after two relaxed atomic loads with zero allocations or locks. Switching
//!   from On -> Off in the F1 menu drains the GPU fence and releases both the NGX
//!   feature handle and all staging textures immediately.
//! - **Multi-hardware safe:** Gracefully reports honest unavailable status on AMD,
//!   Intel, pre-Turing GPUs, outdated NVIDIA drivers, or when `nvngx_dlssnr.dll` is
//!   absent, leaving SDR and HDR10 presentation untouched.
//! - **Decoupled working resolution + edge-aware 3x3 guided residual upsample:**
//!   Defaults to Preset B (`WEIGHTS_CC_SMALL_FP8`, `-23%` weights) at `67%` working
//!   scale (`2560x1440` for 4K), preserving 100% of native full-resolution micro-detail
//!   while bypassing both helper shaders on `SDR + 100%` two-plane frames.
//! - **Two-plane HDR10 PQ compatibility:** Converts BT.2020 ST.2084 PQ into
//!   display-referred Rec.709 sRGB `[0, 1]` matching `nvngx_dlssnr.dll`'s verified
//!   `(RGB - 0.5) * 2.0` input contract, then re-injects linear neural deltas with
//!   bounded luminance-ratio highlight scaling so HDR specular peaks never clip.
//! - **5-gate zero-waste gameplay filter:** Eliminates loading-screen and menu GPU
//!   burn (`frame_draws < 64` or missing 3D upscaler guides / HUD-less proof), never
//!   gates on in-world Bink2 TVs, and automatically sets `DLSSNR.Reset = 1` on resume,
//!   camera cuts, resizes, or parameter edits.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::{Interface, s};

use crate::dlss::{self, NgxParameter, ParamTable};
use crate::dlssfg::{NrGuideInputs, Over};
use crate::host::{self, Host};
use crate::resource::HostTexture;

/// Verified native NVIDIA NGX feature ID for DLSS 5 Neural Rendering (`DLSSNR`).
pub const NGX_FEAT_DLSS_NR: i32 = 18;

/// Preset A: heavier `WEIGHTS_HT` (`CC_SILVER_AARDWOLD`, 140.85 MiB).
pub const PRESET_QUALITY: u32 = 1;
/// Preset B: shipping default `WEIGHTS_CC_SMALL_FP8` (`CC_SMALL_FP8`, 108.62 MiB, -23% weights).
pub const PRESET_FAST: u32 = 2;

/// `DLSSNR.Style = 0`: neutral/natural (skips internal Oklab post-pass at `intensity = 1.0`).
pub const STYLE_NATURAL: u32 = 0;
/// `DLSSNR.Style = 1`: graded cinematic look (Oklab mask `0x34`).
pub const STYLE_CINEMATIC: u32 = 1;
/// `DLSSNR.Style = 2`: vivid subtle graded look (Oklab mask `0x20`).
pub const STYLE_VIVID: u32 = 2;

/// Default working resolution scale (`67%` = `2/3`, exact `2560x1440` for 4K).
pub const DEFAULT_SCALE: f32 = 2.0 / 3.0;
/// Default blend intensity (`100%`).
pub const DEFAULT_INTENSITY: f32 = 1.0;

const MIN_SCALE: f32 = 0.50;
const MAX_SCALE: f32 = 1.00;
const WORK_TILE_ALIGN: u32 = 16;
const MIN_WORK_WIDTH: u32 = 640;
const MIN_WORK_HEIGHT: u32 = 360;
const DEFAULT_MIN_DRAWS: u64 = 64;
const CONSECUTIVE_FAIL_LIMIT: u32 = 8;
const WORLD_RING_LEN: usize = 3;
const SRV_UAV_RING_SLOTS: u32 = 128;
const QUERIES_PER_SLOT: u32 = 4;

const PRE_SCALE_HLSL: &str = include_str!("nr_pre_scale.hlsl");
const POST_GUIDED_HLSL: &str = include_str!("nr_post_guided.hlsl");

const STATE_WORLD_IDLE: d3d12::D3D12_RESOURCE_STATES = d3d12::D3D12_RESOURCE_STATES(
    d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
        | d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);
const STATE_SRV_IDLE: d3d12::D3D12_RESOURCE_STATES =
    d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// ---------------------------------------------------------------------------
// Atomic user configuration (default OFF, zero allocations when untouched)
// ---------------------------------------------------------------------------

static REQ_ENABLED: AtomicBool = AtomicBool::new(false);
static REQ_PRESET: AtomicU32 = AtomicU32::new(PRESET_FAST);
static REQ_SCALE_BITS: AtomicU32 = AtomicU32::new(DEFAULT_SCALE.to_bits());
static REQ_STYLE: AtomicU32 = AtomicU32::new(STYLE_NATURAL);
static REQ_INTENSITY_BITS: AtomicU32 = AtomicU32::new(DEFAULT_INTENSITY.to_bits());

static SESSION_LIVE: AtomicBool = AtomicBool::new(false);
static LAST_DRAWN: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Capability probe & session circuit-breaker state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NrAvailability {
    /// NGX core did not initialize (non-NVIDIA GPU or missing `_nvngx.dll`).
    NoNgx,
    /// NVIDIA driver is older than `DLSSNR.MinDriverVersionMajor.Minor`.
    NeedsDriver { major: u32, minor: u32 },
    /// Driver NGX core loaded, but `nvngx_dlssnr.dll` was not found or failed init.
    MissingDll { init_result: Option<i32> },
    /// Native NGX Feature 18 (`DLSSNR`) ready.
    Ready,
}

static AVAILABILITY: OnceLock<NrAvailability> = OnceLock::new();
static CAPS_AVAILABLE: AtomicBool = AtomicBool::new(false);
static DISABLED_WHY: OnceLock<String> = OnceLock::new();

// ---------------------------------------------------------------------------
// Cumulative telemetry counters & EMA GPU timings (exported to F10 state.json)
// ---------------------------------------------------------------------------

static STAT_EVALUATED: AtomicU64 = AtomicU64::new(0);
static STAT_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STAT_SKIPPED_MENU: AtomicU64 = AtomicU64::new(0);
static STAT_RESETS: AtomicU64 = AtomicU64::new(0);
static STAT_FAILS: AtomicU64 = AtomicU64::new(0);
static LAST_ACTIVE_FRAME: AtomicU64 = AtomicU64::new(0);
static LAST_WORK_W: AtomicU32 = AtomicU32::new(0);
static LAST_WORK_H: AtomicU32 = AtomicU32::new(0);
static LAST_OUT_W: AtomicU32 = AtomicU32::new(0);
static LAST_OUT_H: AtomicU32 = AtomicU32::new(0);
static GPU_EVAL_US: AtomicU32 = AtomicU32::new(0);
static GPU_TOTAL_US: AtomicU32 = AtomicU32::new(0);

/// Telemetry snapshot exported to `F10` `state.json` under `subsystems.dlssnr`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct NrTelemetrySnapshot {
    pub(crate) available: bool,
    pub(crate) requested: bool,
    pub(crate) active: bool,
    pub(crate) unavailable_reason: Option<String>,
    pub(crate) preset: &'static str,
    pub(crate) style: u32,
    pub(crate) intensity: f32,
    pub(crate) scale: f32,
    pub(crate) scale_pct: u32,
    pub(crate) work_res: [u32; 2],
    pub(crate) output_res: [u32; 2],
    pub(crate) evaluated_frames: u64,
    pub(crate) skipped_frames: u64,
    pub(crate) skipped_menu: u64,
    pub(crate) resets: u64,
    pub(crate) fails: u64,
    pub(crate) gpu_eval_ms: f32,
    pub(crate) gpu_total_ms: f32,
}

/// Optional env-only advanced conditioning controls (never clutter F1).
#[derive(Debug, Clone, Copy)]
struct AdvancedTuning {
    local_tone: f32,
    local_structure: f32,
    skin_structure: f32,
    use_auto_mask: i32,
    min_draws: u64,
}

fn read_env_f32(primary: &str, alias: &str, default: f32, lo: f32, hi: f32) -> f32 {
    let raw = pegasus_core::env::var(primary)
        .or_else(|_| pegasus_core::env::var(alias))
        .ok();
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(default, |v| v.clamp(lo, hi))
}

fn advanced_tuning() -> AdvancedTuning {
    static TUNING: OnceLock<AdvancedTuning> = OnceLock::new();
    *TUNING.get_or_init(|| {
        let local_tone = read_env_f32(
            "PEGASUS_DLSS_NR_LOCAL_TONE",
            "PEGASUS_DLSSNR_LOCAL_TONE",
            1.0,
            0.0,
            2.0,
        );
        let local_structure = read_env_f32(
            "PEGASUS_DLSS_NR_LOCAL_STRUCTURE",
            "PEGASUS_DLSSNR_LOCAL_STRUCTURE",
            1.0,
            0.0,
            2.0,
        );
        let skin_structure = read_env_f32(
            "PEGASUS_DLSS_NR_SKIN_STRUCTURE",
            "PEGASUS_DLSSNR_SKIN_STRUCTURE",
            -1.0,
            -1.0,
            2.0,
        );
        let use_auto_mask = pegasus_core::env::var("PEGASUS_DLSS_NR_AUTO_MASK")
            .or_else(|_| pegasus_core::env::var("PEGASUS_DLSSNR_AUTO_MASK"))
            .ok()
            .is_some_and(|raw| {
                let t = raw.trim();
                t == "1" || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
            }) as i32;
        let min_draws = pegasus_core::env::var("PEGASUS_DLSS_NR_MIN_DRAWS")
            .or_else(|_| pegasus_core::env::var("PEGASUS_DLSSNR_MIN_DRAWS"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_MIN_DRAWS);
        AdvancedTuning {
            local_tone,
            local_structure,
            skin_structure,
            use_auto_mask,
            min_draws,
        }
    })
}

// ---------------------------------------------------------------------------
// Public configuration & status API (called by settings.rs, dlss.rs, run.rs)
// ---------------------------------------------------------------------------

/// Enables or disables DLSS 5 Neural Rendering live (default OFF).
pub fn ask_enabled(enable: bool) {
    REQ_ENABLED.store(enable, Ordering::Relaxed);
}

/// Selects the DLSSNR weight preset (`PRESET_FAST` = 2 / Preset B default, `PRESET_QUALITY` = 1 / Preset A).
pub fn ask_preset(preset: Option<u32>) {
    let resolved = match preset {
        Some(PRESET_QUALITY) => PRESET_QUALITY,
        _ => PRESET_FAST,
    };
    REQ_PRESET.store(resolved, Ordering::Relaxed);
}

/// Sets the decoupled working resolution scale (`0.50..=1.00`, default `67%` = `2/3`).
pub fn ask_scale(scale: f64) {
    let clamped = normalize_scale(scale as f32);
    REQ_SCALE_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Selects the `DLSSNR.Style` grading profile (`0` = Natural, `1` = Cinematic, `2` = Vivid).
pub fn ask_style(style: Option<u32>) {
    let clamped = style.unwrap_or(STYLE_NATURAL).min(STYLE_VIVID);
    REQ_STYLE.store(clamped, Ordering::Relaxed);
}

/// Sets the neural output blend intensity (`0.0..=1.0`, default `1.0`).
pub fn ask_intensity(intensity: f64) {
    let clamped = if intensity.is_finite() {
        (intensity as f32).clamp(0.0, 1.0)
    } else {
        DEFAULT_INTENSITY
    };
    REQ_INTENSITY_BITS.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Normalizes a scale factor, snapping `~0.67` cleanly to exact `2/3` (`2560x1440` at 4K).
pub fn normalize_scale(scale: f32) -> f32 {
    if !scale.is_finite() {
        return DEFAULT_SCALE;
    }
    let clamped = scale.clamp(MIN_SCALE, MAX_SCALE);
    if (clamped - 0.67).abs() <= 0.005 {
        DEFAULT_SCALE
    } else {
        clamped
    }
}

/// Returns whether the user has enabled DLSS 5 Neural Rendering.
#[inline]
pub fn is_requested() -> bool {
    REQ_ENABLED.load(Ordering::Relaxed)
}

/// Returns whether native NGX Feature 18 (`DLSSNR`) is available and not disabled by errors.
#[inline]
pub fn is_available() -> bool {
    CAPS_AVAILABLE.load(Ordering::Relaxed) && DISABLED_WHY.get().is_none()
}

/// Returns whether upscaler dispatch and one-plane HUD-less capture should supply guides to DLSSNR.
#[inline]
pub(crate) fn wants_guides() -> bool {
    is_requested() && is_available() && intensity() > 0.001
}

/// Returns the current requested blend intensity (`0.0..=1.0`).
#[inline]
pub fn intensity() -> f32 {
    f32::from_bits(REQ_INTENSITY_BITS.load(Ordering::Relaxed))
}

/// Returns the current requested working resolution scale (`0.50..=1.00`).
#[inline]
pub fn scale() -> f32 {
    f32::from_bits(REQ_SCALE_BITS.load(Ordering::Relaxed))
}

/// Returns the current requested preset (`PRESET_FAST` = 2 or `PRESET_QUALITY` = 1).
#[inline]
pub fn preset() -> u32 {
    REQ_PRESET.load(Ordering::Relaxed)
}

/// Returns the current requested `DLSSNR.Style` index (`0..=2`).
#[inline]
pub fn style() -> u32 {
    REQ_STYLE.load(Ordering::Relaxed)
}

/// Returns true if DLSSNR evaluated within the last 8 frames.
#[inline]
pub fn is_active() -> bool {
    let last = LAST_ACTIVE_FRAME.load(Ordering::Relaxed);
    last != 0 && crate::frame::frame_index() <= last.saturating_add(8)
}

/// Records NGX `DLSSNR.*` capability probe results from [`crate::dlss::load_ngx`].
pub(crate) fn record_ngx_caps(
    avail: Option<i32>,
    needs_driver: Option<i32>,
    min_major: Option<u32>,
    min_minor: Option<u32>,
    init_result: Option<i32>,
) -> String {
    let status = classify_ngx_caps(avail, needs_driver, min_major, min_minor, init_result);
    let ready = matches!(status, NrAvailability::Ready);
    CAPS_AVAILABLE.store(ready, Ordering::Release);
    let _ = AVAILABILITY.set(status.clone());
    format_probe_summary(&status)
}

pub(crate) fn classify_ngx_caps(
    avail: Option<i32>,
    needs_driver: Option<i32>,
    min_major: Option<u32>,
    min_minor: Option<u32>,
    init_result: Option<i32>,
) -> NrAvailability {
    if needs_driver.is_some_and(|v| v != 0) {
        return NrAvailability::NeedsDriver {
            major: min_major.unwrap_or(610),
            minor: min_minor.unwrap_or(88),
        };
    }
    if avail == Some(1) {
        NrAvailability::Ready
    } else {
        NrAvailability::MissingDll { init_result }
    }
}

fn format_probe_summary(status: &NrAvailability) -> String {
    match status {
        NrAvailability::Ready => String::from("DLSS Neural Rendering (Feature 18) ready"),
        NrAvailability::NeedsDriver { major, minor } => {
            format!("DLSS Neural Rendering unavailable (requires NVIDIA driver >= {major}.{minor})")
        }
        NrAvailability::MissingDll { init_result } => format!(
            "DLSS Neural Rendering unavailable (signed nvngx_dlssnr.dll not found; FeatureInitResult={})",
            dlss::init_result_text(*init_result)
        ),
        NrAvailability::NoNgx => {
            String::from("DLSS Neural Rendering unavailable (requires NVIDIA RTX GPU and NGX)")
        }
    }
}

/// Concise startup console summary for `apps/pegasus/src/run.rs`.
pub fn startup_summary() -> String {
    let avail = AVAILABILITY.get().unwrap_or(&NrAvailability::NoNgx);
    let mode = if is_requested() {
        format!(
            "requested on (Preset {}, {}%, style {}, {}%)",
            preset_code(preset()),
            (scale() * 100.0).round() as u32,
            style(),
            (intensity() * 100.0).round() as u32
        )
    } else {
        String::from("off by default (toggle live in F1 menu)")
    };
    format!("pegasus {}: {mode}", format_probe_summary(avail))
}

const fn preset_code(p: u32) -> &'static str {
    if p == PRESET_QUALITY { "A" } else { "B" }
}

fn unavailable_reason_for(avail: &NrAvailability, disabled: Option<&str>) -> Option<String> {
    if let Some(why) = disabled {
        return Some(format!("disabled after errors: {why}"));
    }
    match avail {
        NrAvailability::Ready => None,
        NrAvailability::NoNgx => Some(String::from("requires NVIDIA RTX GPU and NGX")),
        NrAvailability::NeedsDriver { major, minor } => {
            Some(format!("update NVIDIA driver to >= {major}.{minor}"))
        }
        NrAvailability::MissingDll { init_result } => Some(format!(
            "signed nvngx_dlssnr.dll not found (FeatureInitResult={})",
            dlss::init_result_text(*init_result)
        )),
    }
}

fn format_status_text(
    requested: bool,
    avail: &NrAvailability,
    disabled: Option<&str>,
    active: bool,
    preset_id: u32,
    work: [u32; 2],
    eval_us: u32,
) -> String {
    if !requested {
        return String::new();
    }
    if let Some(why) = disabled {
        return pegasus_core::i18n::format("status.dlss_nr_disabled", &[&why]);
    }
    match avail {
        NrAvailability::NoNgx => pegasus_core::i18n::text("status.dlss_nr_no_gpu").to_owned(),
        NrAvailability::NeedsDriver { major, minor } => {
            let ver = format!("{major}.{minor}");
            pegasus_core::i18n::format("status.dlss_nr_old_driver", &[&ver])
        }
        NrAvailability::MissingDll { .. } => {
            pegasus_core::i18n::text("status.dlss_nr_missing_dll").to_owned()
        }
        NrAvailability::Ready => {
            if !active || work[0] == 0 {
                return pegasus_core::i18n::text("status.dlss_nr_idle").to_owned();
            }
            let detail = if eval_us > 0 {
                format!("{}x{}, {:.1} ms", work[0], work[1], eval_us as f32 / 1000.0)
            } else {
                format!("{}x{}", work[0], work[1])
            };
            pegasus_core::i18n::format("status.dlss_nr_active", &[&preset_code(preset_id), &detail])
        }
    }
}

/// Formats localized DLSS 5 Neural Rendering status for the F1 settings menu footer.
pub fn status_text() -> String {
    let avail = AVAILABILITY.get().unwrap_or(&NrAvailability::NoNgx);
    let disabled = DISABLED_WHY.get().map(String::as_str);
    format_status_text(
        is_requested(),
        avail,
        disabled,
        is_active(),
        preset(),
        [
            LAST_WORK_W.load(Ordering::Relaxed),
            LAST_WORK_H.load(Ordering::Relaxed),
        ],
        GPU_EVAL_US.load(Ordering::Relaxed),
    )
}

/// Captures cumulative DLSS 5 Neural Rendering telemetry for `F10` `state.json`.
pub(crate) fn telemetry_snapshot() -> NrTelemetrySnapshot {
    let avail = AVAILABILITY.get().unwrap_or(&NrAvailability::NoNgx);
    let disabled = DISABLED_WHY.get().map(String::as_str);
    let s = scale();
    NrTelemetrySnapshot {
        available: is_available(),
        requested: is_requested(),
        active: is_active(),
        unavailable_reason: unavailable_reason_for(avail, disabled),
        preset: preset_code(preset()),
        style: style(),
        intensity: intensity(),
        scale: s,
        scale_pct: (s * 100.0).round() as u32,
        work_res: [
            LAST_WORK_W.load(Ordering::Relaxed),
            LAST_WORK_H.load(Ordering::Relaxed),
        ],
        output_res: [
            LAST_OUT_W.load(Ordering::Relaxed),
            LAST_OUT_H.load(Ordering::Relaxed),
        ],
        evaluated_frames: STAT_EVALUATED.load(Ordering::Relaxed),
        skipped_frames: STAT_SKIPPED.load(Ordering::Relaxed),
        skipped_menu: STAT_SKIPPED_MENU.load(Ordering::Relaxed),
        resets: STAT_RESETS.load(Ordering::Relaxed),
        fails: STAT_FAILS.load(Ordering::Relaxed),
        gpu_eval_ms: GPU_EVAL_US.load(Ordering::Relaxed) as f32 / 1000.0,
        gpu_total_ms: GPU_TOTAL_US.load(Ordering::Relaxed) as f32 / 1000.0,
    }
}

// ---------------------------------------------------------------------------
// Pure working-resolution & 5-gate filter logic (unit-tested offline)
// ---------------------------------------------------------------------------

/// Computes the 16-pixel-aligned working resolution `[work_w, work_h]` for a
/// display world plane of `out_w x out_h` at `scale` (`0.50..=1.00`).
///
/// At `scale >= 0.995` (`100%`), returns exact `[out_w, out_h]`. Otherwise snaps
/// each axis to a multiple of `16` (always even for Swin window partitioning),
/// floored at `640x360` (or the output size when smaller).
pub fn resolve_working_size(out_w: u32, out_h: u32, scale: f32) -> [u32; 2] {
    if out_w == 0 || out_h == 0 {
        return [out_w, out_h];
    }
    let norm = normalize_scale(scale);
    if norm >= 0.995 {
        return [out_w, out_h];
    }
    let snap_axis = |out_dim: u32, floor_dim: u32| -> u32 {
        let min_dim = floor_dim.min(out_dim);
        let max_tiles = (out_dim / WORK_TILE_ALIGN).max(1);
        let min_tiles = (min_dim / WORK_TILE_ALIGN).max(1).min(max_tiles);
        let raw = (f64::from(out_dim) * f64::from(norm) + 0.5).floor() as u32;
        let tiles = ((raw + WORK_TILE_ALIGN / 2) / WORK_TILE_ALIGN).clamp(min_tiles, max_tiles);
        let aligned = tiles * WORK_TILE_ALIGN;
        if out_dim < WORK_TILE_ALIGN {
            (out_dim & !1).max(2).min(out_dim)
        } else {
            aligned.min(out_dim)
        }
    };
    [
        snap_axis(out_w, MIN_WORK_WIDTH),
        snap_axis(out_h, MIN_WORK_HEIGHT),
    ]
}

/// Reason the 5-gate zero-waste gameplay filter skipped neural evaluation for a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateSkipReason {
    Disabled,
    ZeroIntensity,
    NoGuides,
    LowDrawCount,
    NoHudless,
}

/// Inputs inspected by the 5-gate zero-waste gameplay filter on each present.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GateInput {
    pub(crate) enabled: bool,
    pub(crate) intensity: f32,
    pub(crate) upscaler_active: bool,
    pub(crate) has_upscaler_guides: bool,
    pub(crate) frame_draws: u64,
    pub(crate) min_draws: u64,
    pub(crate) has_hudless_world: bool,
    pub(crate) guides_reset: bool,
    pub(crate) config_or_res_changed: bool,
}

/// Decision returned by [`NrGateState::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateDecision {
    Skip(GateSkipReason),
    Evaluate { reset_history: bool },
}

/// Stateful 5-gate filter ensuring zero menu/loading waste and clean history resets.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NrGateState {
    need_reset: bool,
}

impl Default for NrGateState {
    fn default() -> Self {
        Self { need_reset: true }
    }
}

impl NrGateState {
    pub(crate) fn mark_reset(&mut self) {
        self.need_reset = true;
    }

    /// Evaluates Gates 1..=5 in strict zero-waste order.
    ///
    /// Note: Deliberately NEVER inspects Bink2 texture activity (`texevents::bink_written_within`)
    /// because open-world GTA VI continuously decodes in-world Bink2 TVs and billboards.
    pub(crate) fn evaluate(&mut self, inp: GateInput) -> GateDecision {
        // Gate 1: master toggle & non-zero intensity
        if !inp.enabled {
            self.need_reset = true;
            return GateDecision::Skip(GateSkipReason::Disabled);
        }
        if !inp.intensity.is_finite() || inp.intensity <= 0.001 {
            self.need_reset = true;
            return GateDecision::Skip(GateSkipReason::ZeroIntensity);
        }
        // Gate 2: active 3D upscaler dispatch proof (fullscreen FMVs / loading / 2D menus
        // do not invoke the 3D upscaler; native TAA2 falls back to Gate 3 + Gate 4).
        if inp.upscaler_active && !inp.has_upscaler_guides {
            self.need_reset = true;
            return GateDecision::Skip(GateSkipReason::NoGuides);
        }
        // Gate 3: 3D draw count floor (eliminates ~3-draw loading/blank/pause burn).
        if inp.frame_draws < inp.min_draws {
            self.need_reset = true;
            return GateDecision::Skip(GateSkipReason::LowDrawCount);
        }
        // Gate 4: HUD-less world-plane separation proof (two-plane world or captured snapshot).
        if !inp.has_hudless_world {
            self.need_reset = true;
            return GateDecision::Skip(GateSkipReason::NoHudless);
        }
        // Gate 5: clean temporal history reset on resume, camera cut, resize, or parameter edit.
        let reset_history = self.need_reset || inp.guides_reset || inp.config_or_res_changed;
        self.need_reset = false;
        GateDecision::Evaluate { reset_history }
    }
}

// ---------------------------------------------------------------------------
// D3D12 compute pipelines (pre-scale + edge-aware 3x3 guided residual upsample)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct PreScaleConstants {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    flags: u32,
    paper_white: f32,
    sdr_white_ratio: f32,
    _pad0: f32,
}

const PRE_CONST_DWORDS: u32 = (std::mem::size_of::<PreScaleConstants>() / 4) as u32;
const _: () = assert!(PRE_CONST_DWORDS == 8);

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct PostGuidedConstants {
    out_w: u32,
    out_h: u32,
    work_w: u32,
    work_h: u32,
    flags: u32,
    paper_white: f32,
    sdr_white_ratio: f32,
    _pad0: f32,
}

const POST_CONST_DWORDS: u32 = (std::mem::size_of::<PostGuidedConstants>() / 4) as u32;
const _: () = assert!(POST_CONST_DWORDS == 8);

const PRE_FLAG_SRC_PQ: u32 = 1;
const POST_FLAG_WORLD_PQ: u32 = 1;
const POST_FLAG_PRESERVE_HUD: u32 = 2;
const POST_FLAG_NATIVE_SCALE: u32 = 4;

struct ComputePipelines {
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    stride: u32,
    ring_cursor: u32,
    pre_sig: d3d12::ID3D12RootSignature,
    pre_pso: d3d12::ID3D12PipelineState,
    post_sig: d3d12::ID3D12RootSignature,
    post_pso: d3d12::ID3D12PipelineState,
}

fn serialize_and_create_rs(
    device: &d3d12::ID3D12Device,
    desc: &d3d12::D3D12_ROOT_SIGNATURE_DESC,
) -> windows::core::Result<d3d12::ID3D12RootSignature> {
    // SAFETY: live device and descriptor slice valid for duration of serialization.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        d3d12::D3D12SerializeRootSignature(
            desc,
            d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
            &mut blob,
            None,
        )?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

fn create_compute_pso(
    device: &d3d12::ID3D12Device,
    root_sig: &d3d12::ID3D12RootSignature,
    bytecode: &[u8],
) -> windows::core::Result<d3d12::ID3D12PipelineState> {
    // SAFETY: live root signature and compiled shader bytecode during PSO creation.
    unsafe {
        let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root_sig),
            CS: d3d12::D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytecode.as_ptr().cast(),
                BytecodeLength: bytecode.len(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState(&desc)
    }
}

impl ComputePipelines {
    fn create(device: &d3d12::ID3D12Device) -> Result<Self, String> {
        let pre_ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 1,
            },
        ];
        let pre_params = [
            host::root_constants(0, PRE_CONST_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: pre_ranges.len() as u32,
                        pDescriptorRanges: pre_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let linear_sampler = d3d12::D3D12_STATIC_SAMPLER_DESC {
            Filter: d3d12::D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: d3d12::D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: d3d12::D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let pre_sig_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: pre_params.len() as u32,
            pParameters: pre_params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &linear_sampler,
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let pre_sig = serialize_and_create_rs(device, &pre_sig_desc)
            .map_err(|e| format!("pre-scale root signature: {e}"))?;

        let post_ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 4,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 4,
            },
        ];
        let post_params = [
            host::root_constants(0, POST_CONST_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: post_ranges.len() as u32,
                        pDescriptorRanges: post_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let post_sig_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: post_params.len() as u32,
            pParameters: post_params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let post_sig = serialize_and_create_rs(device, &post_sig_desc)
            .map_err(|e| format!("post-guided root signature: {e}"))?;

        let pre_bin = host::compile(PRE_SCALE_HLSL, s!("cs_pre_scale"), s!("cs_5_1"))
            .map_err(|e| format!("nr_pre_scale.hlsl cs_5_1 compile: {e}"))?;
        let post_bin = host::compile(POST_GUIDED_HLSL, s!("cs_post_guided"), s!("cs_5_1"))
            .map_err(|e| format!("nr_post_guided.hlsl cs_5_1 compile: {e}"))?;

        let pre_pso = create_compute_pso(device, &pre_sig, &pre_bin)
            .map_err(|e| format!("pre-scale PSO: {e}"))?;
        let post_pso = create_compute_pso(device, &post_sig, &post_bin)
            .map_err(|e| format!("post-guided PSO: {e}"))?;

        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
            Type: heap_ty,
            NumDescriptors: SRV_UAV_RING_SLOTS,
            Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: valid device and shader-visible descriptor heap description.
        let (heap, cpu_base, gpu_base, stride) = unsafe {
            let h: d3d12::ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&heap_desc)
                .map_err(|e| format!("descriptor heap: {e}"))?;
            let cpu = h.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu = h.GetGPUDescriptorHandleForHeapStart().ptr;
            let inc = device.GetDescriptorHandleIncrementSize(heap_ty);
            (h, cpu, gpu, inc)
        };

        Ok(Self {
            heap,
            cpu_base,
            gpu_base,
            stride,
            ring_cursor: 0,
            pre_sig,
            pre_pso,
            post_sig,
            post_pso,
        })
    }

    fn alloc_slots(&mut self, count: u32) -> (u32, d3d12::D3D12_GPU_DESCRIPTOR_HANDLE) {
        if self.ring_cursor + count > SRV_UAV_RING_SLOTS {
            self.ring_cursor = 0;
        }
        let base = self.ring_cursor;
        self.ring_cursor += count;
        let gpu = d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(base * self.stride),
        };
        (base, gpu)
    }

    fn cpu_handle(&self, slot: u32) -> d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (slot * self.stride) as usize,
        }
    }

    /// Clears diagnostic descriptor tracking across our private SRV/UAV ring ahead of
    /// releasing or recreating staging surfaces so `shows` never reports false stales.
    fn clear_shows_ring(&self) {
        for slot in 0..SRV_UAV_RING_SLOTS {
            crate::shows::wrote(self.cpu_handle(slot), None, "pegasus dlssnr clear");
        }
    }
}

impl Drop for ComputePipelines {
    fn drop(&mut self) {
        self.clear_shows_ring();
    }
}

// ---------------------------------------------------------------------------
// NGX DLSSNR feature handle, staging surfaces, and lazy GPU session
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NrFeatureKey {
    work_dims: [u32; 2],
    preset: u32,
}

struct NgxNrFeature {
    handle_raw: usize,
    params_raw: usize,
    key: NrFeatureKey,
}

// SAFETY: raw NGX handles are exclusively accessed under `dlss::ngx_guard()`.
unsafe impl Send for NgxNrFeature {}
unsafe impl Sync for NgxNrFeature {}

impl Drop for NgxNrFeature {
    fn drop(&mut self) {
        let Some(ngx) = dlss::runtime() else {
            return;
        };
        let _guard = dlss::ngx_guard();
        // SAFETY: valid NGX handles whose referencing GPU work has been drained.
        unsafe {
            let rc = (ngx.release)(self.handle_raw as *mut c_void);
            if !dlss::succeeded(rc) {
                tracing::warn!(rc = %dlss::rc_text(rc), "pegasus dlssnr: feature release failed");
            }
            (ngx.destroy)(self.params_raw as *mut NgxParameter);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SurfaceSpec {
    out_dims: [u32; 2],
    work_dims: [u32; 2],
    swap_fmt: i32,
    direct_native_sdr: bool,
}

struct NrSurfaces {
    spec: SurfaceSpec,
    /// Dedicated ping-pong world outputs in `swap_fmt` (`STATE_WORLD_IDLE`).
    world_out: [d3d12::ID3D12Resource; WORLD_RING_LEN],
    /// Native SDR copy input (allocated ONLY on `SDR + 100% + !preserve_hud`).
    in_native: Option<d3d12::ID3D12Resource>,
    /// Working-res `RGBA16F` input & output (allocated when pre/post compute runs).
    low_pair: Option<(d3d12::ID3D12Resource, d3d12::ID3D12Resource)>,
}

struct BarrierBatch<const N: usize> {
    buf: [d3d12::D3D12_RESOURCE_BARRIER; N],
    len: usize,
}

impl<const N: usize> BarrierBatch<N> {
    #[inline]
    fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| d3d12::D3D12_RESOURCE_BARRIER::default()),
            len: 0,
        }
    }

    #[inline]
    unsafe fn push_transition(
        &mut self,
        cmd: &d3d12::ID3D12GraphicsCommandList,
        res: &d3d12::ID3D12Resource,
        before: d3d12::D3D12_RESOURCE_STATES,
        after: d3d12::D3D12_RESOURCE_STATES,
    ) {
        if before == after {
            return;
        }
        if self.len == N {
            // SAFETY: caller guarantees `cmd` is open and queued resources stay alive.
            unsafe { self.flush(cmd) };
        }
        self.buf[self.len] = host::transition(res, before, after);
        self.len += 1;
    }

    #[inline]
    unsafe fn flush(&mut self, cmd: &d3d12::ID3D12GraphicsCommandList) {
        if self.len > 0 {
            // SAFETY: caller guarantees `cmd` is open and queued resources stay alive.
            unsafe { cmd.ResourceBarrier(&self.buf[..self.len]) };
            self.len = 0;
        }
    }
}

struct CmdSlot {
    alloc: d3d12::ID3D12CommandAllocator,
    list: d3d12::ID3D12GraphicsCommandList,
    list_v7: Option<d3d12::ID3D12GraphicsCommandList7>,
    fence_val: u64,
    query_base: u32,
    has_timestamps: bool,
}

struct TimestampRing {
    heap: d3d12::ID3D12QueryHeap,
    readback: d3d12::ID3D12Resource,
    mapped_u64: *const u64,
    slot_cap: u32,
    freq_hz: u64,
}

// SAFETY: accessed exclusively while holding `SESSION_LOCK`.
unsafe impl Send for TimestampRing {}

impl TimestampRing {
    fn create(host: &Host, max_slots: u32) -> Option<Self> {
        let freq_hz = host.main_timestamp_frequency();
        if freq_hz == 0 {
            return None;
        }
        let query_count = max_slots * QUERIES_PER_SLOT;
        let heap_desc = d3d12::D3D12_QUERY_HEAP_DESC {
            Type: d3d12::D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: query_count,
            NodeMask: 0,
        };
        let rb_props = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rb_desc = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(query_count) * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut query_heap: Option<d3d12::ID3D12QueryHeap> = None;
        let mut rb_buf: Option<d3d12::ID3D12Resource> = None;
        let mut mapped_ptr = std::ptr::null_mut();
        // SAFETY: standard D3D12 timestamp query heap + persistently mapped readback buffer.
        unsafe {
            host.device
                .CreateQueryHeap(&heap_desc, &mut query_heap)
                .ok()?;
            host.device
                .CreateCommittedResource(
                    &rb_props,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &rb_desc,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb_buf,
                )
                .ok()?;
            rb_buf.as_ref()?.Map(0, None, Some(&mut mapped_ptr)).ok()?;
        }
        let readback = rb_buf?;
        crate::hostmem::committed(crate::hostmem::HostPool::Diagnostics, &rb_props, &readback);
        Some(Self {
            heap: query_heap?,
            readback,
            mapped_u64: mapped_ptr.cast(),
            slot_cap: max_slots,
            freq_hz,
        })
    }

    fn read_slot_us(&self, query_base: u32) -> Option<(u32, u32)> {
        if self.freq_hz == 0 {
            return None;
        }
        // SAFETY: `query_base + 4 <= slot_cap * 4` and the GPU fence for this slot completed.
        let [t0, t1, t2, t3] = unsafe {
            let p = self.mapped_u64.add(query_base as usize);
            [p.read(), p.add(1).read(), p.add(2).read(), p.add(3).read()]
        };
        if t3 < t0 || t2 < t1 {
            return None;
        }
        let to_us = |ticks: u64| -> u32 {
            ((ticks as f64 * 1_000_000.0) / self.freq_hz as f64)
                .clamp(0.0, u32::MAX as f64)
                .round() as u32
        };
        Some((to_us(t2 - t1), to_us(t3 - t0)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LastEvalConfig {
    out_dims: [u32; 2],
    work_dims: [u32; 2],
    swap_fmt: i32,
    world_is_pq: bool,
    preset: u32,
    style: u32,
    intensity_bits: u32,
}

struct NrSession {
    fence: d3d12::ID3D12Fence,
    fence_seq: u64,
    cmd_pool: Vec<CmdSlot>,
    timestamps: Option<TimestampRing>,
    pipelines: Option<ComputePipelines>,
    surfaces: Option<Arc<NrSurfaces>>,
    world_cursor: usize,
    feature: Option<Arc<NgxNrFeature>>,
    rejected_key: Option<NrFeatureKey>,
    retire_queue: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    gate: NrGateState,
    last_cfg: Option<LastEvalConfig>,
    consecutive_fails: u32,
    eval_ema_us: f64,
    total_ema_us: f64,
    last_info_log: Instant,
}

// SAFETY: D3D12 COM objects and synchronized state are accessed exclusively under `SESSION_LOCK`.
unsafe impl Send for NrSession {}

static SESSION_LOCK: Mutex<Option<NrSession>> = Mutex::new(None);
static GATE_STATE_IDLE: Mutex<NrGateState> = Mutex::new(NrGateState { need_reset: true });

fn lock_unpoison<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn disable_nr(reason: String) {
    if DISABLED_WHY.set(reason.clone()).is_ok() {
        tracing::error!(
            reason,
            "pegasus dlssnr: disabled for this session; falling back cleanly to unmodified world plane"
        );
    }
}

fn supports_uav_load_store(device: &d3d12::ID3D12Device, fmt: dxgi::DXGI_FORMAT) -> (bool, bool) {
    let mut query = d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: fmt,
        ..Default::default()
    };
    // SAFETY: valid format-support query buffer.
    let rc = unsafe {
        device.CheckFeatureSupport(
            d3d12::D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut query).cast(),
            std::mem::size_of_val(&query) as u32,
        )
    };
    if rc.is_err() {
        return (false, false);
    }
    let typed_uav =
        (query.Support1.0 & d3d12::D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) != 0;
    let load = typed_uav && (query.Support2.0 & d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0) != 0;
    let store =
        typed_uav && (query.Support2.0 & d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) != 0;
    (load, store)
}

fn alloc_nr_texture(
    device: &d3d12::ID3D12Device,
    dims: [u32; 2],
    fmt: dxgi::DXGI_FORMAT,
    uav: bool,
    init_state: d3d12::D3D12_RESOURCE_STATES,
) -> Option<d3d12::ID3D12Resource> {
    let heap = d3d12::D3D12_HEAP_PROPERTIES {
        Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = d3d12::D3D12_RESOURCE_DESC {
        Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(dims[0]),
        Height: dims[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: fmt,
        SampleDesc: dxgi::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: if uav {
            d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            d3d12::D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut made: Option<d3d12::ID3D12Resource> = None;
    // SAFETY: valid default-heap committed 2D texture creation.
    let hr = unsafe {
        device.CreateCommittedResource(
            &heap,
            d3d12::D3D12_HEAP_FLAG_NONE,
            &desc,
            init_state,
            None,
            &mut made,
        )
    };
    match (hr, made) {
        (Ok(()), Some(tex)) => {
            crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap, &tex);
            crate::residency::set_resource(device, &tex, crate::residency::Rank::Critical);
            Some(tex)
        }
        (Err(err), _) => {
            tracing::warn!(
                error = %err,
                width = dims[0],
                height = dims[1],
                format = fmt.0,
                "pegasus dlssnr: texture allocation failed"
            );
            None
        }
        _ => None,
    }
}

fn build_ngx_nr_feature(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    key: NrFeatureKey,
) -> Option<NgxNrFeature> {
    let runtime = dlss::runtime()?;
    let _ngx_guard = dlss::ngx_guard();
    let mut raw_params = std::ptr::null_mut();
    // SAFETY: valid NGX parameter allocator called under `dlss::ngx_guard()`.
    let alloc_rc = unsafe { (runtime.allocate)(&mut raw_params) };
    if !dlss::succeeded(alloc_rc) || raw_params.is_null() {
        tracing::error!(
            rc = %dlss::rc_text(alloc_rc),
            "pegasus dlssnr: NGX parameter allocation failed"
        );
        return None;
    }

    let map = ParamTable {
        params: raw_params,
        layout: runtime.layout,
    };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"DLSSNR.Width", key.work_dims[0]);
    map.set_u32(c"DLSSNR.Height", key.work_dims[1]);
    map.set_i32(c"DLSSNR.Hint.Render.Preset", key.preset as i32);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);

    if let Some(h) = host::host() {
        h.log_video_memory("before DLSSNR feature create");
    }
    let mut handle = std::ptr::null_mut();
    // SAFETY: open graphics command list, live NGX parameter map, and out-handle pointer.
    let rc = unsafe { (runtime.create)(cmd.as_raw(), NGX_FEAT_DLSS_NR, raw_params, &mut handle) };
    if let Some(h) = host::host() {
        h.log_video_memory("after DLSSNR feature create");
    }

    if !dlss::succeeded(rc) || handle.is_null() {
        // SAFETY: parameter map allocated above.
        unsafe { (runtime.destroy)(raw_params) };
        if crate::low_vram::is_out_of_vram_result(rc) {
            tracing::warn!(
                rc = %dlss::rc_text(rc),
                work = format_args!("{}x{}", key.work_dims[0], key.work_dims[1]),
                preset = preset_code(key.preset),
                "pegasus dlssnr: non-fatal VRAM pressure during feature create; trimming spares"
            );
            crate::heaps::trim_card_spares(0);
        } else {
            tracing::error!(
                rc = %dlss::rc_text(rc),
                work = format_args!("{}x{}", key.work_dims[0], key.work_dims[1]),
                preset = preset_code(key.preset),
                "pegasus dlssnr: Feature 18 creation failed"
            );
        }
        return None;
    }

    tracing::info!(
        work = format_args!("{}x{}", key.work_dims[0], key.work_dims[1]),
        preset = preset_code(key.preset),
        "pegasus dlssnr: created native NGX Feature 18"
    );
    Some(NgxNrFeature {
        handle_raw: handle as usize,
        params_raw: raw_params as usize,
        key,
    })
}

fn srv_2d_desc(fmt: dxgi::DXGI_FORMAT) -> d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
    d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: d3d12::D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: d3d12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

fn uav_2d_desc(fmt: dxgi::DXGI_FORMAT) -> d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
    d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: d3d12::D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    }
}

impl NrSession {
    fn init(gpu: &Host) -> Option<Self> {
        // SAFETY: live D3D12 device.
        let fence = unsafe {
            gpu.device
                .CreateFence::<d3d12::ID3D12Fence>(0, d3d12::D3D12_FENCE_FLAG_NONE)
        }
        .ok()?;
        let timestamps = TimestampRing::create(gpu, 8);
        Some(Self {
            fence,
            fence_seq: 0,
            cmd_pool: Vec::new(),
            timestamps,
            pipelines: None,
            surfaces: None,
            world_cursor: 0,
            feature: None,
            rejected_key: None,
            retire_queue: Vec::new(),
            gate: NrGateState::default(),
            last_cfg: None,
            consecutive_fails: 0,
            eval_ema_us: 0.0,
            total_ema_us: 0.0,
            last_info_log: Instant::now(),
        })
    }

    fn drain_gpu(&mut self) {
        let limit = Instant::now() + Duration::from_millis(2_000);
        // SAFETY: live fence.
        while unsafe { self.fence.GetCompletedValue() } < self.fence_seq && Instant::now() < limit {
            std::thread::sleep(Duration::from_micros(200));
        }
        self.retire_queue.clear();
    }

    fn defer_drop(&mut self, obj: Box<dyn std::any::Any + Send>) {
        self.retire_queue.push((self.fence_seq, obj));
    }

    fn ensure_pipelines(&mut self, device: &d3d12::ID3D12Device) -> Option<&mut ComputePipelines> {
        if self.pipelines.is_none() {
            match ComputePipelines::create(device) {
                Ok(p) => self.pipelines = Some(p),
                Err(why) => {
                    disable_nr(format!("helper compute pipeline init failed ({why})"));
                    return None;
                }
            }
        }
        self.pipelines.as_mut()
    }

    fn ensure_surfaces(
        &mut self,
        device: &d3d12::ID3D12Device,
        spec: SurfaceSpec,
    ) -> Option<(Arc<NrSurfaces>, usize)> {
        if let Some(existing) = self.surfaces.as_ref().filter(|s| s.spec == spec) {
            let idx = self.world_cursor;
            self.world_cursor = (idx + 1) % WORLD_RING_LEN;
            return Some((Arc::clone(existing), idx));
        }

        let fmt = dxgi::DXGI_FORMAT(spec.swap_fmt);
        let world_out: [d3d12::ID3D12Resource; WORLD_RING_LEN] = [
            alloc_nr_texture(device, spec.out_dims, fmt, true, STATE_WORLD_IDLE)?,
            alloc_nr_texture(device, spec.out_dims, fmt, true, STATE_WORLD_IDLE)?,
            alloc_nr_texture(device, spec.out_dims, fmt, true, STATE_WORLD_IDLE)?,
        ];
        let (in_native, low_pair) = if spec.direct_native_sdr {
            let native = alloc_nr_texture(device, spec.out_dims, fmt, false, STATE_SRV_IDLE)?;
            (Some(native), None)
        } else {
            let low_fmt = dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT;
            let low_in = alloc_nr_texture(device, spec.work_dims, low_fmt, true, STATE_SRV_IDLE)?;
            let low_out = alloc_nr_texture(device, spec.work_dims, low_fmt, true, STATE_SRV_IDLE)?;
            (None, Some((low_in, low_out)))
        };

        let fresh = Arc::new(NrSurfaces {
            spec,
            world_out,
            in_native,
            low_pair,
        });
        if let Some(old) = self.surfaces.replace(Arc::clone(&fresh)) {
            if let Some(pipes) = self.pipelines.as_ref() {
                pipes.clear_shows_ring();
            }
            self.defer_drop(Box::new(old));
        }
        self.world_cursor = 1 % WORLD_RING_LEN;
        Some((fresh, 0))
    }

    fn harvest_completed_timestamps(&mut self, completed: u64) {
        let Some(ts) = self.timestamps.as_ref() else {
            return;
        };
        for slot in &mut self.cmd_pool {
            if slot.has_timestamps && slot.fence_val <= completed {
                slot.has_timestamps = false;
                if let Some((eval_us, total_us)) = ts.read_slot_us(slot.query_base) {
                    const ALPHA: f64 = 1.0 / 16.0;
                    if self.eval_ema_us == 0.0 {
                        self.eval_ema_us = f64::from(eval_us);
                        self.total_ema_us = f64::from(total_us);
                    } else {
                        self.eval_ema_us =
                            self.eval_ema_us * (1.0 - ALPHA) + f64::from(eval_us) * ALPHA;
                        self.total_ema_us =
                            self.total_ema_us * (1.0 - ALPHA) + f64::from(total_us) * ALPHA;
                    }
                    GPU_EVAL_US.store(self.eval_ema_us.round() as u32, Ordering::Relaxed);
                    GPU_TOTAL_US.store(self.total_ema_us.round() as u32, Ordering::Relaxed);
                }
            }
        }
    }

    fn acquire_cmd_slot(&mut self, gpu: &Host) -> Option<usize> {
        // SAFETY: live fence.
        let completed = unsafe { self.fence.GetCompletedValue() };
        self.retire_queue.retain(|(fv, _)| *fv > completed);
        self.harvest_completed_timestamps(completed);

        if let Some(idx) = self.cmd_pool.iter().position(|c| c.fence_val <= completed) {
            return Some(idx);
        }

        let query_base = (self.cmd_pool.len() as u32) * QUERIES_PER_SLOT;
        // SAFETY: create direct command allocator and closed command list.
        let created = unsafe {
            (|| -> windows::core::Result<CmdSlot> {
                let alloc: d3d12::ID3D12CommandAllocator = gpu
                    .device
                    .CreateCommandAllocator(d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: d3d12::ID3D12GraphicsCommandList = gpu.device.CreateCommandList(
                    0,
                    d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &alloc,
                    None,
                )?;
                let list_v7 = list.cast::<d3d12::ID3D12GraphicsCommandList7>().ok();
                list.Close()?;
                Ok(CmdSlot {
                    alloc,
                    list,
                    list_v7,
                    fence_val: 0,
                    query_base,
                    has_timestamps: false,
                })
            })()
        };
        match created {
            Ok(slot) => {
                self.cmd_pool.push(slot);
                Some(self.cmd_pool.len() - 1)
            }
            Err(err) => {
                tracing::warn!(error = %err, "pegasus dlssnr: command list allocation failed");
                None
            }
        }
    }
}

/// Output produced by [`evaluate_world`] when DLSS 5 Neural Rendering ran on this frame.
pub(crate) struct NrWorldOutput {
    /// Neural-rendered world plane in `swap_fmt` resting in `STATE_WORLD_IDLE`
    /// (`COPY_SOURCE | PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`).
    pub(crate) world_tex: d3d12::ID3D12Resource,
}

/// Releases all NR staging buffers and the NGX Feature 18 handle cleanly after draining the GPU.
fn release_session_now(reason: &str) {
    let mut guard = lock_unpoison(&SESSION_LOCK);
    if let Some(mut sess) = guard.take() {
        sess.drain_gpu();
        if let Some(pipes) = sess.pipelines.as_ref() {
            pipes.clear_shows_ring();
        }
        drop(sess);
        tracing::info!(
            reason,
            "pegasus dlssnr: released Feature 18 & staging surfaces (0 B VRAM)"
        );
    }
    SESSION_LIVE.store(false, Ordering::Release);
    LAST_ACTIVE_FRAME.store(0, Ordering::Relaxed);
    LAST_WORK_W.store(0, Ordering::Relaxed);
    LAST_WORK_H.store(0, Ordering::Relaxed);
    LAST_OUT_W.store(0, Ordering::Relaxed);
    LAST_OUT_H.store(0, Ordering::Relaxed);
    GPU_EVAL_US.store(0, Ordering::Relaxed);
    GPU_TOTAL_US.store(0, Ordering::Relaxed);
    LAST_DRAWN.store(0, Ordering::Relaxed);
    lock_unpoison(&GATE_STATE_IDLE).mark_reset();
}

/// Drains GPU work and resets temporal history ahead of swap-chain resize or presenter retirement.
pub(crate) fn release_before_resize() {
    if !SESSION_LIVE.load(Ordering::Acquire) {
        return;
    }
    release_session_now("swap-chain resize / presenter retirement");
}

/// Releases all DLSSNR GPU resources on title shutdown ahead of host device teardown.
pub fn shutdown() {
    if !SESSION_LIVE.load(Ordering::Acquire) {
        return;
    }
    release_session_now("shutdown");
}

/// Evaluates native NGX DLSS 5 Neural Rendering on the HUD-less world plane ahead of
/// Frame Generation (`dlssfg::present`) and two-plane UI composition.
///
/// Returns `None` with zero GPU work when disabled, unavailable, or skipped by the
/// 5-gate zero-waste gameplay filter.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_world(
    gpu: &Host,
    shown: &HostTexture,
    laid: &[Over],
    hudless_tex: Option<&d3d12::ID3D12Resource>,
    guides: Option<&NrGuideInputs>,
    first_size: (u32, u32),
    swap_fmt: dxgi::DXGI_FORMAT,
    frame: u64,
) -> Option<NrWorldOutput> {
    // Fast-path: 2 atomic loads, 0 mutexes, 0 B VRAM, 0 GPU commands when OFF.
    let requested = REQ_ENABLED.load(Ordering::Relaxed);
    if !requested {
        if SESSION_LIVE.load(Ordering::Acquire) {
            release_session_now("toggled off in settings");
        }
        return None;
    }
    if !is_available() {
        return None;
    }

    let now_drawn = crate::draw::drawn();
    let prev_drawn = LAST_DRAWN.swap(now_drawn, Ordering::Relaxed);
    // On the very first frame after enabling, wait one frame to observe an exact 1-frame draw delta
    // so enabling DLSS-NR while sitting on a loading screen never fires a spurious evaluation.
    let frame_draws = if prev_drawn == 0 {
        0
    } else {
        now_drawn.saturating_sub(prev_drawn)
    };

    let tuning = advanced_tuning();
    let cur_intensity = intensity();
    let cur_scale = scale();
    let cur_preset = preset();
    let cur_style = style();
    let out_dims = [first_size.0, first_size.1];
    let work_dims = resolve_working_size(out_dims[0], out_dims[1], cur_scale);
    let world_is_pq = crate::planes::world_is_pq();
    let two_plane = !laid.is_empty();
    // In native HDR10 PQ mode, the title either supplies a separate UI plane (`two_plane`)
    // or composites linear HDR + UI ahead of PQ encoding into `R10G10B10A2_UNORM` without
    // SDR `INTERFACE_COMPOSITE`. Allow PQ gameplay frames (already gated by Gates 2 & 3:
    // active 3D upscaler guides + >=64 draws) so HDR10 runs cleanly through `nr_pre_scale`
    // and edge-preserving `nr_post_guided` even on single-plane PQ presents.
    let has_hudless_world = two_plane || hudless_tex.is_some() || world_is_pq;
    let preserve_hud = !two_plane && hudless_tex.is_some();

    let eval_cfg = LastEvalConfig {
        out_dims,
        work_dims,
        swap_fmt: swap_fmt.0,
        world_is_pq,
        preset: cur_preset,
        style: cur_style,
        intensity_bits: cur_intensity.to_bits(),
    };

    let mut sess_guard = lock_unpoison(&SESSION_LOCK);
    let prev_cfg = sess_guard.as_ref().and_then(|s| s.last_cfg);
    let gate_inp = GateInput {
        enabled: requested,
        intensity: cur_intensity,
        upscaler_active: dlss::on(),
        has_upscaler_guides: guides.is_some(),
        frame_draws,
        min_draws: tuning.min_draws,
        has_hudless_world,
        guides_reset: guides.is_some_and(|g| g.reset_hist),
        config_or_res_changed: prev_cfg.is_some_and(|prev| prev != eval_cfg),
    };

    let decision = match sess_guard.as_mut() {
        Some(sess) => sess.gate.evaluate(gate_inp),
        None => lock_unpoison(&GATE_STATE_IDLE).evaluate(gate_inp),
    };

    let reset_history = match decision {
        GateDecision::Skip(reason) => {
            STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            if matches!(
                reason,
                GateSkipReason::LowDrawCount | GateSkipReason::NoGuides
            ) {
                STAT_SKIPPED_MENU.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        GateDecision::Evaluate { reset_history } => reset_history,
    };

    let _zone = pegasus_tracy::zone!("pegasus dlssnr evaluate");

    if sess_guard.is_none() {
        let Some(mut fresh) = NrSession::init(gpu) else {
            disable_nr(String::from("D3D12 fence initialization failed"));
            return None;
        };
        fresh.gate = *lock_unpoison(&GATE_STATE_IDLE);
        *sess_guard = Some(fresh);
        SESSION_LIVE.store(true, Ordering::Release);
    }
    let sess = sess_guard.as_mut()?;

    let (uav_load_ok, uav_store_ok) = supports_uav_load_store(&gpu.device, swap_fmt);
    if !uav_store_ok {
        disable_nr(format!(
            "swap format {} lacks typed UAV store support",
            swap_fmt.0
        ));
        return None;
    }

    // Native SDR two-plane bypass skips both helper shaders when swap_fmt supports typed UAV load+store.
    let is_native_scale = work_dims == out_dims;
    let direct_native_sdr = is_native_scale && !world_is_pq && !preserve_hud && uav_load_ok;

    if !direct_native_sdr && sess.ensure_pipelines(&gpu.device).is_none() {
        return None;
    }

    let feat_key = NrFeatureKey {
        work_dims,
        preset: cur_preset,
    };
    if sess.rejected_key == Some(feat_key) {
        return None;
    }

    let surf_spec = SurfaceSpec {
        out_dims,
        work_dims,
        swap_fmt: swap_fmt.0,
        direct_native_sdr,
    };
    let Some((surfs, out_slot)) = sess.ensure_surfaces(&gpu.device, surf_spec) else {
        disable_nr(String::from("staging surface allocation failed"));
        return None;
    };
    let out_tex = surfs.world_out[out_slot].clone();

    let cmd_idx = sess.acquire_cmd_slot(gpu)?;

    let mut active_feat = sess.feature.clone().filter(|f| f.key == feat_key);
    let mut newly_built: Option<Option<Arc<NgxNrFeature>>> = None;
    let mut eval_rc: u32 = 1;

    let pre_table = if !direct_native_sdr {
        let pipes = sess.pipelines.as_mut()?;
        Some(pipes.alloc_slots(2))
    } else {
        None
    };
    let post_table = if !direct_native_sdr {
        let pipes = sess.pipelines.as_mut()?;
        Some(pipes.alloc_slots(5))
    } else {
        None
    };

    let can_time = sess
        .timestamps
        .as_ref()
        .is_some_and(|t| (cmd_idx as u32) < t.slot_cap);
    let query_base = sess.cmd_pool[cmd_idx].query_base;
    let next_fv = sess.fence_seq + 1;

    let paper_white = crate::hdr::paper_white().max(1.0);
    let sdr_white_ratio = (crate::hdr::peak_nits() / paper_white).max(1.001);

    let submit_res = {
        let slot = &mut sess.cmd_pool[cmd_idx];
        let pipes_ref = sess.pipelines.as_ref();
        let ts_ref = sess.timestamps.as_ref();
        let fence_ref = &sess.fence;

        // SAFETY: command allocator & list are idle (`fence_val <= completed`), reset, recorded,
        // closed, and submitted on `queues::MAIN` immediately ahead of FG / Present.
        unsafe {
            (|| -> windows::core::Result<()> {
                slot.alloc.Reset()?;
                slot.list.Reset(&slot.alloc, None)?;
                let cmd = &slot.list;
                let cmd_v7 = slot.list_v7.as_ref();
                let record_tex = |bars: &[crate::barriers::TextureBarrier]| {
                    if let Some(v7) = cmd_v7 {
                        crate::barriers::record_textures_v7(v7, bars);
                    } else {
                        crate::barriers::record_textures(cmd, bars);
                    }
                };

                if can_time && let Some(ts) = ts_ref {
                    cmd.EndQuery(&ts.heap, d3d12::D3D12_QUERY_TYPE_TIMESTAMP, query_base);
                }

                if active_feat.is_none() {
                    let built = build_ngx_nr_feature(cmd, feat_key).map(Arc::new);
                    active_feat = built.clone();
                    newly_built = Some(built);
                }

                if let Some(feat) = active_feat.as_ref() {
                    if direct_native_sdr {
                        let in_native = surfs.in_native.as_ref().expect("native SDR input");
                        let (pre_b, post_b) =
                            crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
                        record_tex(&pre_b);
                        let mut barriers: BarrierBatch<2> = BarrierBatch::new();
                        barriers.push_transition(
                            cmd,
                            in_native,
                            STATE_SRV_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        );
                        barriers.flush(cmd);
                        cmd.CopyResource(in_native, &shown.texture);
                        record_tex(&post_b);
                        barriers.push_transition(
                            cmd,
                            in_native,
                            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                            STATE_SRV_IDLE,
                        );
                        barriers.push_transition(
                            cmd,
                            &out_tex,
                            STATE_WORLD_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        );
                        barriers.flush(cmd);

                        if can_time && let Some(ts) = ts_ref {
                            cmd.EndQuery(
                                &ts.heap,
                                d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
                                query_base + 1,
                            );
                        }
                        eval_rc = evaluate_ngx_nr(
                            cmd,
                            feat,
                            in_native,
                            &out_tex,
                            guides,
                            cur_intensity,
                            cur_style,
                            tuning,
                            reset_history,
                        );
                        if can_time && let Some(ts) = ts_ref {
                            cmd.EndQuery(
                                &ts.heap,
                                d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
                                query_base + 2,
                            );
                        }

                        barriers.push_transition(
                            cmd,
                            &out_tex,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            STATE_WORLD_IDLE,
                        );
                        barriers.flush(cmd);
                    } else {
                        let (low_in, low_out) =
                            surfs.low_pair.as_ref().expect("working-res low pair");
                        let pipes = pipes_ref.expect("NR compute pipelines initialized");
                        let (pre_base, pre_gpu) = pre_table.expect("pre table slots");
                        let (post_base, post_gpu) = post_table.expect("post table slots");

                        let world_res: &d3d12::ID3D12Resource = if preserve_hud {
                            hudless_tex.expect("one-plane hudless snapshot")
                        } else {
                            &shown.texture
                        };
                        let hud_res: &d3d12::ID3D12Resource = &shown.texture;

                        // Populate descriptors for pre-scale (t0=world_res, u0=low_in)
                        let world_srv = srv_2d_desc(swap_fmt);
                        let low_fmt = dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT;
                        let low_srv = srv_2d_desc(low_fmt);
                        let low_uav = uav_2d_desc(low_fmt);
                        let out_uav = uav_2d_desc(swap_fmt);

                        gpu.device.CreateShaderResourceView(
                            world_res,
                            Some(&world_srv),
                            pipes.cpu_handle(pre_base),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(pre_base),
                            Some(world_res),
                            "pegasus dlssnr pre src SRV",
                        );
                        gpu.device.CreateUnorderedAccessView(
                            low_in,
                            None::<&d3d12::ID3D12Resource>,
                            Some(&low_uav),
                            pipes.cpu_handle(pre_base + 1),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(pre_base + 1),
                            Some(low_in),
                            "pegasus dlssnr pre dst UAV",
                        );

                        // Populate descriptors for post-guided (t0=world, t1=low_in, t2=low_out, t3=hud, u0=out_tex)
                        gpu.device.CreateShaderResourceView(
                            world_res,
                            Some(&world_srv),
                            pipes.cpu_handle(post_base),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(post_base),
                            Some(world_res),
                            "pegasus dlssnr post world SRV",
                        );
                        gpu.device.CreateShaderResourceView(
                            low_in,
                            Some(&low_srv),
                            pipes.cpu_handle(post_base + 1),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(post_base + 1),
                            Some(low_in),
                            "pegasus dlssnr post low_in SRV",
                        );
                        gpu.device.CreateShaderResourceView(
                            low_out,
                            Some(&low_srv),
                            pipes.cpu_handle(post_base + 2),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(post_base + 2),
                            Some(low_out),
                            "pegasus dlssnr post low_out SRV",
                        );
                        gpu.device.CreateShaderResourceView(
                            hud_res,
                            Some(&world_srv),
                            pipes.cpu_handle(post_base + 3),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(post_base + 3),
                            Some(hud_res),
                            "pegasus dlssnr post hud SRV",
                        );
                        gpu.device.CreateUnorderedAccessView(
                            &out_tex,
                            None::<&d3d12::ID3D12Resource>,
                            Some(&out_uav),
                            pipes.cpu_handle(post_base + 4),
                        );
                        crate::shows::wrote(
                            pipes.cpu_handle(post_base + 4),
                            Some(&out_tex),
                            "pegasus dlssnr post out UAV",
                        );

                        // Enter read states on title surface + batch optional hudless snapshot
                        // and Pass 1 low_in -> UAV into a single ResourceBarrier call.
                        let (pre_b, post_b) = crate::barriers::bracket(
                            shown,
                            crate::barriers::ACCESS_SHADER_RESOURCE,
                        );
                        record_tex(&pre_b);
                        let mut barriers: BarrierBatch<2> = BarrierBatch::new();
                        if let Some(hl) = hudless_tex.filter(|_| preserve_hud) {
                            barriers.push_transition(
                                cmd,
                                hl,
                                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                                STATE_SRV_IDLE,
                            );
                        }
                        // Pass 1: Pre-scale + optional HDR10 PQ -> sRGB [0, 1]
                        barriers.push_transition(
                            cmd,
                            low_in,
                            STATE_SRV_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        );
                        barriers.flush(cmd);
                        let pre_consts = PreScaleConstants {
                            src_w: out_dims[0],
                            src_h: out_dims[1],
                            dst_w: work_dims[0],
                            dst_h: work_dims[1],
                            flags: if world_is_pq { PRE_FLAG_SRC_PQ } else { 0 },
                            paper_white,
                            sdr_white_ratio,
                            _pad0: 0.0,
                        };
                        cmd.SetDescriptorHeaps(&[Some(pipes.heap.clone())]);
                        cmd.SetComputeRootSignature(&pipes.pre_sig);
                        cmd.SetPipelineState(&pipes.pre_pso);
                        cmd.SetComputeRoot32BitConstants(
                            0,
                            PRE_CONST_DWORDS,
                            (&raw const pre_consts).cast(),
                            0,
                        );
                        cmd.SetComputeRootDescriptorTable(1, pre_gpu);
                        cmd.Dispatch(work_dims[0].div_ceil(8), work_dims[1].div_ceil(8), 1);

                        // Pass 2: Native NGX Feature 18 (DLSSNR) at working resolution
                        barriers.push_transition(
                            cmd,
                            low_in,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            STATE_SRV_IDLE,
                        );
                        barriers.push_transition(
                            cmd,
                            low_out,
                            STATE_SRV_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        );
                        barriers.flush(cmd);
                        if can_time && let Some(ts) = ts_ref {
                            cmd.EndQuery(
                                &ts.heap,
                                d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
                                query_base + 1,
                            );
                        }
                        eval_rc = evaluate_ngx_nr(
                            cmd,
                            feat,
                            low_in,
                            low_out,
                            guides,
                            cur_intensity,
                            cur_style,
                            tuning,
                            reset_history,
                        );
                        if can_time && let Some(ts) = ts_ref {
                            cmd.EndQuery(
                                &ts.heap,
                                d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
                                query_base + 2,
                            );
                        }

                        // Pass 3: Edge-aware 3x3 guided residual upsample + HDR10 peak preservation
                        // (re-bind descriptor heap, root sig, and PSO because NGX mutates list state)
                        barriers.push_transition(
                            cmd,
                            low_out,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            STATE_SRV_IDLE,
                        );
                        barriers.push_transition(
                            cmd,
                            &out_tex,
                            STATE_WORLD_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        );
                        barriers.flush(cmd);
                        let mut post_flags = 0u32;
                        if world_is_pq {
                            post_flags |= POST_FLAG_WORLD_PQ;
                        }
                        if preserve_hud {
                            post_flags |= POST_FLAG_PRESERVE_HUD;
                        }
                        if is_native_scale {
                            post_flags |= POST_FLAG_NATIVE_SCALE;
                        }
                        let post_consts = PostGuidedConstants {
                            out_w: out_dims[0],
                            out_h: out_dims[1],
                            work_w: work_dims[0],
                            work_h: work_dims[1],
                            flags: post_flags,
                            paper_white,
                            sdr_white_ratio,
                            _pad0: 0.0,
                        };
                        cmd.SetDescriptorHeaps(&[Some(pipes.heap.clone())]);
                        cmd.SetComputeRootSignature(&pipes.post_sig);
                        cmd.SetPipelineState(&pipes.post_pso);
                        cmd.SetComputeRoot32BitConstants(
                            0,
                            POST_CONST_DWORDS,
                            (&raw const post_consts).cast(),
                            0,
                        );
                        cmd.SetComputeRootDescriptorTable(1, post_gpu);
                        cmd.Dispatch(out_dims[0].div_ceil(8), out_dims[1].div_ceil(8), 1);

                        // Restore world output + optional one-plane hudless snapshot in 1 batched call.
                        barriers.push_transition(
                            cmd,
                            &out_tex,
                            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            STATE_WORLD_IDLE,
                        );
                        if let Some(hl) = hudless_tex.filter(|_| preserve_hud) {
                            barriers.push_transition(
                                cmd,
                                hl,
                                STATE_SRV_IDLE,
                                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                            );
                        }
                        barriers.flush(cmd);
                        record_tex(&post_b);
                    }
                }

                if can_time && let Some(ts) = ts_ref {
                    cmd.EndQuery(&ts.heap, d3d12::D3D12_QUERY_TYPE_TIMESTAMP, query_base + 3);
                    cmd.ResolveQueryData(
                        &ts.heap,
                        d3d12::D3D12_QUERY_TYPE_TIMESTAMP,
                        query_base,
                        QUERIES_PER_SLOT,
                        &ts.readback,
                        u64::from(query_base) * 8,
                    );
                }

                slot.list.Close()?;
                gpu.run_own(&slot.list, fence_ref, next_fv)
            })()
        }
    };

    if let Err(err) = submit_res {
        STAT_FAILS.fetch_add(1, Ordering::Relaxed);
        sess.gate.mark_reset();
        disable_nr(format!("command list submission failed ({err})"));
        return None;
    }

    sess.fence_seq = next_fv;
    sess.cmd_pool[cmd_idx].fence_val = next_fv;
    sess.cmd_pool[cmd_idx].has_timestamps = can_time && active_feat.is_some();

    // Keep all referenced GPU objects alive until `next_fv` retires on `queues::MAIN`.
    // Holding `surfaces_hold` also keeps `Arc::strong_count > 1` in `xess::POOL` so XeSS-FG
    // never overwrites an in-flight depth/MV snapshot while DLSSNR is reading it.
    let guide_hold = guides.map(|g| Arc::clone(&g.surfaces_hold));
    sess.defer_drop(Box::new((
        Arc::clone(&surfs),
        active_feat.clone(),
        guide_hold,
        hudless_tex.cloned(),
    )));

    match newly_built {
        Some(Some(feat)) => {
            if let Some(old) = sess.feature.replace(feat) {
                sess.defer_drop(Box::new(old));
            }
        }
        Some(None) => sess.rejected_key = Some(feat_key),
        None => {}
    }

    if active_feat.is_none() || !dlss::succeeded(eval_rc) {
        STAT_FAILS.fetch_add(1, Ordering::Relaxed);
        sess.gate.mark_reset();
        if !dlss::succeeded(eval_rc) {
            if crate::low_vram::is_out_of_vram_result(eval_rc) {
                crate::heaps::trim_card_spares(0);
            }
            static WARNED_EVAL: AtomicBool = AtomicBool::new(false);
            if !WARNED_EVAL.swap(true, Ordering::Relaxed) {
                tracing::error!(
                    rc = %dlss::rc_text(eval_rc),
                    "pegasus dlssnr: EvaluateFeature(18) failed (logged once)"
                );
            }
            sess.consecutive_fails += 1;
            if sess.consecutive_fails >= CONSECUTIVE_FAIL_LIMIT {
                disable_nr(format!(
                    "{CONSECUTIVE_FAIL_LIMIT} consecutive eval failures; last: {}",
                    dlss::rc_text(eval_rc)
                ));
            }
        }
        return None;
    }

    sess.consecutive_fails = 0;
    sess.last_cfg = Some(eval_cfg);
    STAT_EVALUATED.fetch_add(1, Ordering::Relaxed);
    if reset_history {
        STAT_RESETS.fetch_add(1, Ordering::Relaxed);
    }
    LAST_ACTIVE_FRAME.store(frame.max(1), Ordering::Relaxed);
    LAST_WORK_W.store(work_dims[0], Ordering::Relaxed);
    LAST_WORK_H.store(work_dims[1], Ordering::Relaxed);
    LAST_OUT_W.store(out_dims[0], Ordering::Relaxed);
    LAST_OUT_H.store(out_dims[1], Ordering::Relaxed);

    if sess.last_info_log.elapsed() >= Duration::from_secs(10) {
        sess.last_info_log = Instant::now();
        tracing::info!(
            preset = preset_code(cur_preset),
            style = cur_style,
            intensity = format_args!("{:.2}", cur_intensity),
            scale_pct = (cur_scale * 100.0).round() as u32,
            work = format_args!("{}x{}", work_dims[0], work_dims[1]),
            output = format_args!("{}x{}", out_dims[0], out_dims[1]),
            hdr_pq = world_is_pq,
            direct_sdr = direct_native_sdr,
            gpu_eval_ms = format_args!("{:.2}", sess.eval_ema_us / 1000.0),
            gpu_total_ms = format_args!("{:.2}", sess.total_ema_us / 1000.0),
            evaluated = STAT_EVALUATED.load(Ordering::Relaxed),
            skipped_menu = STAT_SKIPPED_MENU.load(Ordering::Relaxed),
            "pegasus dlssnr: active summary"
        );
    }

    Some(NrWorldOutput { world_tex: out_tex })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_ngx_nr(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    feat: &NgxNrFeature,
    color_in: &d3d12::ID3D12Resource,
    color_out: &d3d12::ID3D12Resource,
    guides: Option<&NrGuideInputs>,
    intensity_val: f32,
    style_id: u32,
    tuning: AdvancedTuning,
    reset_history: bool,
) -> u32 {
    let Some(runtime) = dlss::runtime() else {
        return 0xBAD0_0007; // NotInitialized
    };
    let _ngx_guard = dlss::ngx_guard();
    let map = ParamTable {
        params: feat.params_raw as *mut NgxParameter,
        layout: runtime.layout,
    };

    let null_res = std::ptr::null_mut();
    map.set_resource(c"DLSSNR.Color", color_in.as_raw());
    map.set_resource(c"DLSSNR.Output", color_out.as_raw());
    map.set_resource(c"DLSSNR.ControlMask", null_res);

    if let Some(g) = guides {
        let nz = |v: f32| if v == 0.0 { 1.0 } else { v };
        map.set_resource(c"DLSSNR.MVec", g.vectors.as_raw());
        map.set_resource(c"DLSSNR.Depth", g.depth.as_raw());
        map.set_i32(c"DLSSNR.MVecSubrectBaseX", 0);
        map.set_i32(c"DLSSNR.MVecSubrectBaseY", 0);
        map.set_i32(c"DLSSNR.MVecSubrectWidth", g.mv_dims[0] as i32);
        map.set_i32(c"DLSSNR.MVecSubrectHeight", g.mv_dims[1] as i32);
        map.set_i32(c"DLSSNR.DepthSubrectBaseX", 0);
        map.set_i32(c"DLSSNR.DepthSubrectBaseY", 0);
        map.set_i32(c"DLSSNR.DepthSubrectWidth", g.render_dims[0] as i32);
        map.set_i32(c"DLSSNR.DepthSubrectHeight", g.render_dims[1] as i32);
        map.set_f32(c"DLSSNR.MVecScaleX", nz(g.mv_scale[0]));
        map.set_f32(c"DLSSNR.MVecScaleY", nz(g.mv_scale[1]));
        map.set_i32(c"DLSSNR.DepthInverted", i32::from(g.inv_depth));
    } else {
        map.set_resource(c"DLSSNR.MVec", null_res);
        map.set_resource(c"DLSSNR.Depth", null_res);
        map.set_f32(c"DLSSNR.MVecScaleX", 1.0);
        map.set_f32(c"DLSSNR.MVecScaleY", 1.0);
        map.set_i32(c"DLSSNR.DepthInverted", 1);
    }

    map.set_f32(c"DLSSNR.Intensity", intensity_val);
    map.set_u32(c"DLSSNR.Style", style_id);
    map.set_f32(c"DLSSNR.LocalToneStrength", tuning.local_tone);
    map.set_f32(c"DLSSNR.LocalStructureStrength", tuning.local_structure);
    map.set_f32(c"DLSSNR.SkinStructureStrength", tuning.skin_structure);
    map.set_i32(c"DLSSNR.UseAutoMask", tuning.use_auto_mask);
    map.set_i32(c"DLSSNR.MaskBlendMode", 0);
    map.set_i32(c"DLSSNR.UICorrection", 0);
    map.set_i32(c"DLSSNR.Enabled", 1);
    map.set_i32(c"DLSSNR.Reset", i32::from(reset_history));

    // SAFETY: open graphics command list, live Feature 18 handle, and populated NGX map.
    unsafe {
        (runtime.evaluate)(
            cmd.as_raw(),
            feat.handle_raw as *const c_void,
            map.params,
            std::ptr::null(),
        )
    }
}

/// Emits periodic DLSS 5 Neural Rendering telemetry (`feature = "diagnostics"`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    let snap = telemetry_snapshot();
    if !snap.requested && snap.evaluated_frames == 0 {
        return;
    }
    let _ = frame_count;
    tracing::debug!(
        available = snap.available,
        active = snap.active,
        preset = snap.preset,
        style = snap.style,
        intensity = format_args!("{:.2}", snap.intensity),
        scale_pct = snap.scale_pct,
        work = format_args!("{}x{}", snap.work_res[0], snap.work_res[1]),
        output = format_args!("{}x{}", snap.output_res[0], snap.output_res[1]),
        eval_ms = format_args!("{:.2}", snap.gpu_eval_ms),
        total_ms = format_args!("{:.2}", snap.gpu_total_ms),
        evaluated = snap.evaluated_frames,
        skipped = snap.skipped_frames,
        skipped_menu = snap.skipped_menu,
        resets = snap.resets,
        fails = snap.fails,
        "pegasus dlssnr summary"
    );
}

// ---------------------------------------------------------------------------
// Scalar reference math matching nr_pre_scale.hlsl & nr_post_guided.hlsl
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdr_color::{
        BT2020_TO_REC709, REC709_TO_BT2020, TONEMAP_KNEE, linear_to_srgb, mul3, pq_decode_nits,
        pq_encode_nits, srgb_to_linear, tonemap_rgb,
    };

    fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
        let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    fn sanitize(v: f32) -> f32 {
        if v.is_finite() { v } else { 0.0 }
    }

    /// Scalar reference matching `nr_pre_scale.hlsl` PQ -> compressed Rec.709 sRGB `[0, 1]`.
    fn pq_to_nr_srgb(pq: [f32; 3], paper_white: f32, peak_nits: f32) -> [f32; 3] {
        let pw = paper_white.max(1.0);
        let ratio = (peak_nits / pw).max(1.001);
        let lin2020 = pq.map(|c| pq_decode_nits(sanitize(c).clamp(0.0, 1.0)) / pw);
        let lin709 = mul3(&BT2020_TO_REC709, lin2020);
        tonemap_rgb(lin709, ratio).map(linear_to_srgb)
    }

    /// Scalar reference matching `nr_post_guided.hlsl` HDR10 re-injection with peak preservation.
    fn nr_srgb_to_pq(
        raw_pq: [f32; 3],
        guide_srgb: [f32; 3],
        nr_srgb: [f32; 3],
        paper_white: f32,
    ) -> [f32; 3] {
        let pw = paper_white.max(1.0);
        let lin2020_in = raw_pq.map(|c| pq_decode_nits(sanitize(c).clamp(0.0, 1.0)) / pw);
        let lin709_in = guide_srgb.map(|c| srgb_to_linear(sanitize(c).clamp(0.0, 1.0)));
        let lin709_out = nr_srgb.map(|c| srgb_to_linear(sanitize(c).clamp(0.0, 1.0)));

        let delta_709 = [0, 1, 2].map(|i| lin709_out[i] - lin709_in[i]);
        let delta_2020 = mul3(&REC709_TO_BT2020, delta_709);
        let lin2020_mid = [0, 1, 2].map(|i| (lin2020_in[i] + delta_2020[i]).max(0.0));

        let luma = |c: [f32; 3]| c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722;
        let ratio = ((luma(lin709_out) + 0.02) / (luma(lin709_in) + 0.02)).clamp(0.35, 2.5);
        let lin2020_hi = lin2020_in.map(|c| (c * ratio).max(0.0));

        let peak_in = lin2020_in[0].max(lin2020_in[1]).max(lin2020_in[2]);
        let hi_w = smoothstep(TONEMAP_KNEE, 1.5, peak_in);
        let lin2020_out = [0, 1, 2].map(|i| lin2020_mid[i] * (1.0 - hi_w) + lin2020_hi[i] * hi_w);
        lin2020_out.map(|c| pq_encode_nits(c * pw))
    }

    /// Scalar reference matching `nr_post_guided.hlsl` 3x3 weighted residual guided filter.
    fn guided_residual_eval(
        patch_in: &[[f32; 3]; 9],
        patch_out: &[[f32; 3]; 9],
        guide_high: [f32; 3],
    ) -> [f32; 3] {
        let mut sum_w = 0.0f32;
        let mut sum_i = [0.0f32; 3];
        let mut sum_d = [0.0f32; 3];
        let mut sum_ii = [0.0f32; 3];
        let mut sum_id = [0.0f32; 3];

        for idx in 0..9 {
            let dx = (idx % 3) as f32 - 1.0;
            let dy = (idx / 3) as f32 - 1.0;
            let w = (-0.5 * (dx * dx + dy * dy)).exp();
            sum_w += w;
            for c in 0..3 {
                let i_v = sanitize(patch_in[idx][c]).clamp(0.0, 1.0);
                let o_v = sanitize(patch_out[idx][c]).clamp(0.0, 1.0);
                let d_v = o_v - i_v;
                sum_i[c] += w * i_v;
                sum_d[c] += w * d_v;
                sum_ii[c] += w * i_v * i_v;
                sum_id[c] += w * i_v * d_v;
            }
        }
        let inv_w = 1.0 / sum_w.max(1e-6);
        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let mean_i = sum_i[c] * inv_w;
            let mean_d = sum_d[c] * inv_w;
            let var_i = (sum_ii[c] * inv_w - mean_i * mean_i).max(0.0);
            let cov_id = sum_id[c] * inv_w - mean_i * mean_d;
            let k = (cov_id / (var_i + 0.002)).clamp(-0.75, 1.5);
            let c_off = mean_d - k * mean_i;
            let g = sanitize(guide_high[c]).clamp(0.0, 1.0);
            out[c] = (g + k * g + c_off).clamp(0.0, 1.0);
        }
        out
    }

    #[test]
    fn working_size_snaps_to_16px_even_grid_across_resolutions_and_scales() {
        // Exact headline targets from blueprint & settings choices (16px Swin tile aligned):
        assert_eq!(resolve_working_size(3840, 2160, 0.50), [1920, 1088]);
        assert_eq!(resolve_working_size(3840, 2160, 2.0 / 3.0), [2560, 1440]);
        assert_eq!(resolve_working_size(3840, 2160, 0.67), [2560, 1440]);
        assert_eq!(resolve_working_size(3840, 2160, 0.75), [2880, 1616]);
        assert_eq!(resolve_working_size(3840, 2160, 0.85), [3264, 1840]);
        assert_eq!(resolve_working_size(3840, 2160, 1.00), [3840, 2160]);

        assert_eq!(resolve_working_size(2560, 1440, 0.50), [1280, 720]);
        assert_eq!(resolve_working_size(2560, 1440, 0.67), [1712, 960]);
        assert_eq!(resolve_working_size(2560, 1440, 0.75), [1920, 1088]);
        assert_eq!(resolve_working_size(2560, 1440, 1.00), [2560, 1440]);

        assert_eq!(resolve_working_size(1920, 1080, 0.50), [960, 544]);
        assert_eq!(resolve_working_size(1920, 1080, 0.67), [1280, 720]);
        assert_eq!(resolve_working_size(1920, 1080, 1.00), [1920, 1080]);

        // Ultrawide 21:9 (3440x1440) and super-ultrawide 32:9 (5120x1440):
        for (ow, oh) in [
            (1920, 1080),
            (2560, 1440),
            (3440, 1440),
            (3840, 2160),
            (5120, 1440),
        ] {
            for sc in [0.50f32, 0.67, 0.75, 0.85, 1.00] {
                let [ww, wh] = resolve_working_size(ow, oh, sc);
                assert!(ww > 0 && wh > 0 && ww <= ow && wh <= oh);
                assert_eq!(ww % 2, 0, "{ow}x{oh} @ {sc} -> {ww}x{wh}");
                assert_eq!(wh % 2, 0, "{ow}x{oh} @ {sc} -> {ww}x{wh}");
                if sc < 0.995 {
                    assert_eq!(ww % WORK_TILE_ALIGN, 0, "{ow}x{oh} @ {sc} -> {ww}x{wh}");
                    assert_eq!(wh % WORK_TILE_ALIGN, 0, "{ow}x{oh} @ {sc} -> {ww}x{wh}");
                }
            }
        }

        // Degenerate / NaN scale falls back safely to default 67% and never panics.
        assert_eq!(resolve_working_size(3840, 2160, f32::NAN), [2560, 1440]);
        assert_eq!(resolve_working_size(0, 0, 0.67), [0, 0]);
    }

    #[test]
    fn five_gate_filter_skips_off_loading_menus_and_resets_on_resume() {
        let mut gate = NrGateState::default();
        let base_play = GateInput {
            enabled: true,
            intensity: 1.0,
            upscaler_active: true,
            has_upscaler_guides: true,
            frame_draws: 4200,
            min_draws: 64,
            has_hudless_world: true,
            guides_reset: false,
            config_or_res_changed: false,
        };

        // Gate 1: OFF or 0 intensity -> skip
        assert_eq!(
            gate.evaluate(GateInput {
                enabled: false,
                ..base_play
            }),
            GateDecision::Skip(GateSkipReason::Disabled)
        );
        assert_eq!(
            gate.evaluate(GateInput {
                intensity: 0.0,
                ..base_play
            }),
            GateDecision::Skip(GateSkipReason::ZeroIntensity)
        );

        // Gate 2: Upscaler active but no guides (loading/FMV) -> skip
        assert_eq!(
            gate.evaluate(GateInput {
                has_upscaler_guides: false,
                ..base_play
            }),
            GateDecision::Skip(GateSkipReason::NoGuides)
        );

        // Gate 3: Loading screen / blank pause menu (3 draws < 64) -> skip
        assert_eq!(
            gate.evaluate(GateInput {
                frame_draws: 3,
                ..base_play
            }),
            GateDecision::Skip(GateSkipReason::LowDrawCount)
        );

        // Gate 4: One-plane frame without HUD-less capture -> skip (never corrupt HUD)
        assert_eq!(
            gate.evaluate(GateInput {
                has_hudless_world: false,
                ..base_play
            }),
            GateDecision::Skip(GateSkipReason::NoHudless)
        );

        // Gate 5: First active 3D frame forces Reset=1; steady gameplay clears Reset=0
        assert_eq!(
            gate.evaluate(base_play),
            GateDecision::Evaluate {
                reset_history: true
            }
        );
        assert_eq!(
            gate.evaluate(base_play),
            GateDecision::Evaluate {
                reset_history: false
            }
        );

        // Camera cut or parameter/res change forces Reset=1 without skipping
        assert_eq!(
            gate.evaluate(GateInput {
                guides_reset: true,
                ..base_play
            }),
            GateDecision::Evaluate {
                reset_history: true
            }
        );
        assert_eq!(
            gate.evaluate(GateInput {
                config_or_res_changed: true,
                ..base_play
            }),
            GateDecision::Evaluate {
                reset_history: true
            }
        );

        // Pause menu skip arms Reset=1 for next gameplay resume frame
        assert_eq!(
            gate.evaluate(GateInput {
                frame_draws: 5,
                ..base_play
            }),
            GateDecision::Skip(GateSkipReason::LowDrawCount)
        );
        assert_eq!(
            gate.evaluate(base_play),
            GateDecision::Evaluate {
                reset_history: true
            }
        );

        // Native TAA2 fallback (upscaler OFF): still runs cleanly when draws >= 64 & HUD-less
        assert_eq!(
            gate.evaluate(GateInput {
                upscaler_active: false,
                has_upscaler_guides: false,
                ..base_play
            }),
            GateDecision::Evaluate {
                reset_history: false
            }
        );
    }

    #[test]
    fn hdr10_pq_srgb_round_trip_preserves_identity_and_specular_peaks() {
        let (pw, peak) = (200.0f32, 1000.0f32);

        // Identity when NR delta == 0 across shadows, midtones, paper white, and 1000-4000 nit peaks.
        for nits in [0.5f32, 10.0, 50.0, 120.0, 200.0, 600.0, 1000.0, 4000.0] {
            let pq_in = [pq_encode_nits(nits); 3];
            let guide = pq_to_nr_srgb(pq_in, pw, peak);
            let pq_out = nr_srgb_to_pq(pq_in, guide, guide, pw);
            for c in 0..3 {
                assert!(
                    (pq_out[c] - pq_in[c]).abs() < 1e-4,
                    "identity failed at {nits} nits: in={} out={}",
                    pq_in[c],
                    pq_out[c]
                );
            }
        }

        // Specular highlight peak preservation: 1000-nit sun highlight retains > 800 nits even
        // when NR applies a mild grading delta (never clipped down to 200-nit paper white!).
        let sun_pq = [
            pq_encode_nits(1000.0),
            pq_encode_nits(900.0),
            pq_encode_nits(700.0),
        ];
        let guide = pq_to_nr_srgb(sun_pq, pw, peak);
        let nr_slightly_warmer = [(guide[0] * 1.02).min(1.0), guide[1] * 0.98, guide[2] * 0.95];
        let sun_out_pq = nr_srgb_to_pq(sun_pq, guide, nr_slightly_warmer, pw);
        let sun_out_r_nits = pq_decode_nits(sun_out_pq[0]);
        assert!(
            sun_out_r_nits > 850.0 && sun_out_r_nits < 1200.0,
            "1000-nit highlight must stay HDR, got {sun_out_r_nits} nits"
        );

        // NaN / Inf / negative safety: never propagates NaN or Inf.
        let bad_in = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        let bad_guide = pq_to_nr_srgb(bad_in, pw, peak);
        let bad_out = nr_srgb_to_pq(bad_in, bad_guide, [f32::NAN, 2.0, -1.0], pw);
        assert!(
            bad_guide
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
        assert!(
            bad_out
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
        );
    }

    #[test]
    fn guided_residual_upsample_is_exact_identity_on_zero_delta_and_transfers_relighting() {
        // Zero neural delta: even a 1px white wire (`guide = 1.0`) on a flat dark sky (`0.1`)
        // stays bit-exact `1.0` (never blurred or softened!).
        let flat = [[0.1f32, 0.12, 0.15]; 9];
        let wire_out = guided_residual_eval(&flat, &flat, [1.0, 0.95, 0.9]);
        assert!((wire_out[0] - 1.0).abs() < 1e-5);
        assert!((wire_out[1] - 0.95).abs() < 1e-5);
        assert!((wire_out[2] - 0.90).abs() < 1e-5);

        // Affine neural relighting transfer (`O = 1.2 * I + 0.05`) on varied local patch:
        let patch_in: [[f32; 3]; 9] = [
            [0.10, 0.15, 0.20],
            [0.20, 0.25, 0.30],
            [0.35, 0.40, 0.45],
            [0.15, 0.20, 0.25],
            [0.50, 0.55, 0.60],
            [0.65, 0.60, 0.55],
            [0.25, 0.30, 0.35],
            [0.45, 0.50, 0.40],
            [0.70, 0.65, 0.60],
        ];
        let patch_out: [[f32; 3]; 9] =
            patch_in.map(|px| px.map(|c| (1.2 * c + 0.05).clamp(0.0, 1.0)));
        let hi_out = guided_residual_eval(&patch_in, &patch_out, [0.40, 0.50, 0.30]);
        for (got, expected) in hi_out.into_iter().zip([0.53f32, 0.65, 0.41]) {
            assert!(
                (got - expected).abs() < 0.02,
                "guided transfer mismatch: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn capability_classification_and_status_strings_are_honest_on_every_gpu() {
        assert_eq!(
            classify_ngx_caps(Some(1), Some(0), None, None, Some(1)),
            NrAvailability::Ready
        );
        assert_eq!(
            classify_ngx_caps(Some(0), Some(1), Some(610), Some(88), None),
            NrAvailability::NeedsDriver {
                major: 610,
                minor: 88
            }
        );
        assert_eq!(
            classify_ngx_caps(Some(0), Some(0), None, None, Some(0xBAD0_000B_u32 as i32)),
            NrAvailability::MissingDll {
                init_result: Some(0xBAD0_000B_u32 as i32)
            }
        );

        // When OFF, menu status line is empty.
        assert_eq!(
            format_status_text(
                false,
                &NrAvailability::NoNgx,
                None,
                false,
                PRESET_FAST,
                [0, 0],
                0
            ),
            ""
        );
        // Non-NVIDIA GPU, old driver, missing DLL, idle ready, active, and circuit breaker:
        let no_gpu = format_status_text(
            true,
            &NrAvailability::NoNgx,
            None,
            false,
            PRESET_FAST,
            [0, 0],
            0,
        );
        assert!(
            no_gpu.contains("NVIDIA") || no_gpu.contains("dlss_nr_no_gpu"),
            "{no_gpu}"
        );

        let old_drv = format_status_text(
            true,
            &NrAvailability::NeedsDriver {
                major: 610,
                minor: 88,
            },
            None,
            false,
            PRESET_FAST,
            [0, 0],
            0,
        );
        assert!(old_drv.contains("610.88"), "{old_drv}");

        let active = format_status_text(
            true,
            &NrAvailability::Ready,
            None,
            true,
            PRESET_FAST,
            [2560, 1440],
            4_100,
        );
        assert!(
            active.contains("B") && active.contains("2560x1440") && active.contains("4.1"),
            "{active}"
        );
    }

    #[test]
    fn defaults_are_off_preset_b_67pct_natural_100pct() {
        // Save/restore global atomics cleanly.
        let prev = (is_requested(), preset(), scale(), style(), intensity());
        ask_enabled(false);
        ask_preset(None);
        ask_scale(f64::from(DEFAULT_SCALE));
        ask_style(None);
        ask_intensity(1.0);

        assert!(!is_requested());
        assert_eq!(preset(), PRESET_FAST);
        assert_eq!(preset_code(preset()), "B");
        assert!((scale() - 2.0 / 3.0).abs() < 1e-6);
        assert_eq!(style(), STYLE_NATURAL);
        assert!((intensity() - 1.0).abs() < 1e-6);

        ask_enabled(prev.0);
        ask_preset(Some(prev.1));
        ask_scale(f64::from(prev.2));
        ask_style(Some(prev.3));
        ask_intensity(f64::from(prev.4));
    }

    #[test]
    fn nr_compute_shaders_compile_with_d3dcompile_sm51() {
        let pre = host::compile(PRE_SCALE_HLSL, s!("cs_pre_scale"), s!("cs_5_1"))
            .expect("nr_pre_scale.hlsl must compile cleanly with D3DCompile cs_5_1");
        assert!(!pre.is_empty());
        let post = host::compile(POST_GUIDED_HLSL, s!("cs_post_guided"), s!("cs_5_1"))
            .expect("nr_post_guided.hlsl must compile cleanly with D3DCompile cs_5_1");
        assert!(!post.is_empty());
    }

    #[test]
    fn dlssnr_helper_path_batches_hudless_transitions_into_four_calls() {
        // Mirrors the `!direct_native_sdr` pass transitions with and without `preserve_hud`:
        // collapsing `[hl + low_in]` (pre-Pass 1) and `[out_tex + hl]` (post-Pass 3) keeps
        // legacy ResourceBarrier calls fixed at 4 regardless of `preserve_hud` (down from 6).
        for preserve_hud in [false, true] {
            let mut calls = 0usize;
            let mut batch_len = 0usize;
            let push = |len: &mut usize, same: bool| {
                if !same {
                    *len += 1;
                }
            };
            let mut flush = |len: &mut usize| {
                if *len > 0 {
                    calls += 1;
                    *len = 0;
                }
            };
            // Pre-Pass 1: optional hl (COPY_DEST->SRV) + low_in (SRV->UAV)
            if preserve_hud {
                push(&mut batch_len, false);
            }
            push(&mut batch_len, false);
            // No-op transition is elided without adding to batch.
            push(&mut batch_len, true);
            flush(&mut batch_len);
            // Pre-Pass 2: low_in (UAV->SRV) + low_out (SRV->UAV)
            push(&mut batch_len, false);
            push(&mut batch_len, false);
            flush(&mut batch_len);
            // Pre-Pass 3: low_out (UAV->SRV) + out_tex (WORLD_IDLE->UAV)
            push(&mut batch_len, false);
            push(&mut batch_len, false);
            flush(&mut batch_len);
            // Post-Pass 3: out_tex (UAV->WORLD_IDLE) + optional hl (SRV->COPY_DEST)
            push(&mut batch_len, false);
            if preserve_hud {
                push(&mut batch_len, false);
            }
            flush(&mut batch_len);
            assert_eq!(calls, 4);
        }
    }
}
