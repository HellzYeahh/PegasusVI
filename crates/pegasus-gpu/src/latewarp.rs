//! Clean-room PegasusVI WarpForge — Native Reflex 2 Frame Warp runtime.
//!
//! Performs sub-0.10 ms 3D spherical rotation reprojection on the pre-UI world
//! plane immediately before `VesperHDR` / UI compositing and scanout:
//! - **Default OFF (`0 B` VRAM, `0 ns` GPU cost):** Pure Xbox Series X defaults
//!   remain untouched until enabled in `F1 -> Display` or `PEGASUS_FRAME_WARP=on`.
//! - **Multi-hardware Day 1 (ZERO external DLLs required):** Runs natively on
//!   NVIDIA RTX 20/30/40/50, AMD RDNA 2/3/3.5/4, and Intel Arc via our clean-room
//!   offline-compiled SM 6.6 `frame_warp.hlsl` compute shader (with automatic
//!   `cs_5_1` fallback for legacy drivers).
//! - **Multi-FG Compatible (`2x–6x` DLSS / FSR / XeSS FG):** Warps both native
//!   frames AND synthesized Multi-FG frames seamlessly via [`record_warp_pass`],
//!   automatically routing to Native SM 6.6 whenever Frame Generation is active.
//! - **Zero HUD / UI Warping:** Two-plane HDR10 (`VesperHDR`) and two-plane SDR
//!   warp strictly the world plane ahead of UI compositing; one-plane ultrawide
//!   paths combine `hudless.rs` pre-HUD snapshots with per-pixel unwarped HUD
//!   preservation; F1/F2/F5 overlays always render AFTER warp.
//! - **Optional NVIDIA `nvngx_latewarp.dll` Bridge:** Probes `bin\dlss\nvngx_latewarp.dll`
//!   with hardened offline Authenticode NVIDIA Corporation verification (refusing
//!   unsigned/tampered DLLs) and falls back cleanly to Native SM 6.6.

pub mod math;
pub mod nvidia;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use pegasus_core::warp_input::{self, BypassReason};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::s;

use crate::host::{self, Host, transition};
use math::{
    DEFAULT_FOV_Y_RAD, FLAG_ENCODE_SRGB, FLAG_HDR10_PQ, FLAG_LINEAR_FP16, FLAG_PASS_THROUGH,
    FLAG_PRESERVE_HUD, MOTION_EPSILON_RAD, WARP_CONST_DWORDS, WarpConstants,
    build_inv_rotation_matrix, compute_tan_half_fov,
};

/// Default predictive `Draw Ahead` lead factor (`0.00..=1.00`).
pub const DEFAULT_DRAW_AHEAD: f32 = 0.50;
/// Default `Input Delay` ring-buffer lookback in milliseconds (`0.0..=10.0`).
pub const DEFAULT_INPUT_DELAY_MS: f32 = 0.0;
/// Default angular sensitivity multiplier (`0.25..=2.00`).
pub const DEFAULT_SENSITIVITY: f32 = 1.00;

/// Offline DXC-compiled SM 6.6 bytecode for `shaders/frame_warp.hlsl` (`cs_6_6 -O3`).
const FRAME_WARP_DXIL: &[u8] = include_bytes!("latewarp/frame_warp_cs66.dxil");
/// Embedded HLSL source used only as an automatic `cs_5_1` fallback on pre-SM6.6 GPUs.
const FRAME_WARP_HLSL: &str = include_str!("../../../shaders/frame_warp.hlsl");

/// Output surface ring depth: `MAX_GENERATED_FRAMES (5) + 1 native + 2 in-flight overlap = 8`,
/// preventing `present_queue` slot collisions even at `6x` Multi-FG.
pub(crate) const WARP_RING_LEN: usize = 8;
const SRV_UAV_RING_SLOTS: u32 = 256;
const DESCS_PER_DISPATCH: u32 = 3; // t0 (src_world), t1 (src_hud_composite), u0 (dst_world)

/// Default idle/readable state for owned WarpForge output textures.
pub(crate) const STATE_WARP_IDLE: d3d12::D3D12_RESOURCE_STATES = d3d12::D3D12_RESOURCE_STATES(
    d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
        | d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);

/// Frame Warp backend selection (`settings.ini` `warp_backend` / `PEGASUS_WARP_BACKEND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum WarpBackend {
    /// Native WarpForge SM 6.6 on all GPUs & whenever Multi-FG is active; probes optional
    /// signed NVIDIA `nvngx_latewarp.dll` when FG is off.
    #[default]
    Auto = 0,
    /// Force clean-room Native WarpForge SM 6.6 compute shader (all GPUs, all FG modes).
    Native = 1,
    /// Prefer Authenticode-verified NVIDIA `nvngx_latewarp.dll` when available and FG is off,
    /// falling back transparently to Native SM 6.6 otherwise.
    NvidiaLateWarp = 2,
}

impl WarpBackend {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Native,
            2 => Self::NvidiaLateWarp,
            _ => Self::Auto,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "auto" | "default" => Some(Self::Auto),
            "1" | "native" | "warpforge" | "sm66" => Some(Self::Native),
            "2" | "nvidia" | "latewarp" | "nvngx" | "nvidia_latewarp" => Some(Self::NvidiaLateWarp),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Native => "native",
            Self::NvidiaLateWarp => "nvidia",
        }
    }
}

// ---------------------------------------------------------------------------
// Atomic configuration (default OFF, zero allocations when untouched)
// ---------------------------------------------------------------------------

const REQ_UNSET: u8 = 0;
const REQ_OFF: u8 = 1;
const REQ_ON: u8 = 2;

static REQ_ENABLED: AtomicU8 = AtomicU8::new(REQ_UNSET);
static REQ_BACKEND: AtomicU8 = AtomicU8::new(u8::MAX);
static REQ_DRAW_AHEAD_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static REQ_INPUT_DELAY_BITS: AtomicU32 = AtomicU32::new(u32::MAX);
static REQ_SENSITIVITY_BITS: AtomicU32 = AtomicU32::new(u32::MAX);

// Live camera FOV / aspect updated by Track A (`update_camera_fov`).
static CAM_FOV_Y_BITS: AtomicU32 = AtomicU32::new(DEFAULT_FOV_Y_RAD.to_bits());
static CAM_ASPECT_BITS: AtomicU32 = AtomicU32::new(0); // 0 => derive from surface width/height

// Telemetry atomics (lock-free readers for F1 status & F2 Extended HUD).
static STAT_WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static STAT_WARPED_GEN_FRAMES: AtomicU64 = AtomicU64::new(0);
static STAT_BYPASSED_FRAMES: AtomicU64 = AtomicU64::new(0);
static STAT_ZERO_MOTION_SKIPS: AtomicU64 = AtomicU64::new(0);
static LAST_DELTA_DEG_BITS: AtomicU32 = AtomicU32::new(0);
static LAST_TURN_LATENCY_MS_BITS: AtomicU32 = AtomicU32::new(0);
static LAST_ACTIVE_QPC_NS: AtomicU64 = AtomicU64::new(0);
static LAST_BYPASS_REASON: AtomicU8 = AtomicU8::new(BypassReason::None as u8);
static RUNTIME_DISABLED_REASON: OnceLock<String> = OnceLock::new();
static GPU_WARP_ACTIVE_LAST_FRAME: AtomicBool = AtomicBool::new(false);
static FIRST_WARP_LOGGED: AtomicBool = AtomicBool::new(false);

fn parse_env_bool(raw: Option<&str>) -> bool {
    let Some(s) = raw.map(str::trim) else {
        return false;
    };
    s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
}

fn parse_env_f32(var: &str, default: f32, lo: f32, hi: f32) -> f32 {
    pegasus_core::env::var(var)
        .ok()
        .and_then(|raw| raw.trim().trim_end_matches("ms").trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(default, |v| v.clamp(lo, hi))
}

/// Enables or disables WarpForge Frame Warp live (default OFF — pure Series X parity).
pub fn ask_enabled(enable: bool) {
    let prev = REQ_ENABLED.swap(if enable { REQ_ON } else { REQ_OFF }, Ordering::Relaxed);
    if !enable && prev == REQ_ON {
        GPU_WARP_ACTIVE_LAST_FRAME.store(false, Ordering::Relaxed);
    }
}

/// Selects the Frame Warp backend (`Auto`, `Native`, or `NvidiaLateWarp`).
pub fn ask_backend(backend: Option<WarpBackend>) {
    let val = backend.unwrap_or(WarpBackend::Auto) as u8;
    REQ_BACKEND.store(val, Ordering::Relaxed);
}

/// Sets the predictive `Draw Ahead` factor (`0.00..=1.00`, default `0.50`).
pub fn ask_draw_ahead(amount: f64) {
    let v = if amount.is_finite() {
        (amount as f32).clamp(0.0, 1.0)
    } else {
        DEFAULT_DRAW_AHEAD
    };
    REQ_DRAW_AHEAD_BITS.store(v.to_bits(), Ordering::Relaxed);
}

/// Sets the `Input Delay` lookback window in milliseconds (`0.0..=10.0`, default `0.0`).
pub fn ask_input_delay_ms(ms: f64) {
    let v = if ms.is_finite() {
        (ms as f32).clamp(0.0, 10.0)
    } else {
        DEFAULT_INPUT_DELAY_MS
    };
    REQ_INPUT_DELAY_BITS.store(v.to_bits(), Ordering::Relaxed);
}

/// Sets the warp angular sensitivity scale (`0.25..=2.00`, default `1.00`).
pub fn ask_sensitivity(scale: f64) {
    let v = if scale.is_finite() {
        (scale as f32).clamp(0.25, 2.0)
    } else {
        DEFAULT_SENSITIVITY
    };
    REQ_SENSITIVITY_BITS.store(v.to_bits(), Ordering::Relaxed);
}

/// Returns whether Frame Warp is enabled (settings layer, else `PEGASUS_FRAME_WARP`, default OFF).
#[inline]
pub fn is_enabled() -> bool {
    static ENV_ON: OnceLock<bool> = OnceLock::new();
    match REQ_ENABLED.load(Ordering::Relaxed) {
        REQ_ON => true,
        REQ_OFF => false,
        _ => *ENV_ON.get_or_init(|| {
            let raw = pegasus_core::env::var("PEGASUS_FRAME_WARP").ok();
            parse_env_bool(raw.as_deref())
        }),
    }
}

/// Returns the active backend preference.
pub fn backend() -> WarpBackend {
    static ENV_BACKEND: OnceLock<WarpBackend> = OnceLock::new();
    let raw = REQ_BACKEND.load(Ordering::Relaxed);
    if raw != u8::MAX {
        return WarpBackend::from_u8(raw);
    }
    *ENV_BACKEND.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_WARP_BACKEND")
            .ok()
            .and_then(|s| WarpBackend::parse(&s))
            .unwrap_or(WarpBackend::Auto)
    })
}

/// Returns the active `Draw Ahead` lead (`0.00..=1.00`).
pub fn draw_ahead() -> f32 {
    static ENV_VAL: OnceLock<f32> = OnceLock::new();
    let bits = REQ_DRAW_AHEAD_BITS.load(Ordering::Relaxed);
    if bits != u32::MAX {
        return f32::from_bits(bits);
    }
    *ENV_VAL.get_or_init(|| parse_env_f32("PEGASUS_WARP_DRAW_AHEAD", DEFAULT_DRAW_AHEAD, 0.0, 1.0))
}

/// Returns the active `Input Delay` lookback in ms (`0.0..=10.0`).
pub fn input_delay_ms() -> f32 {
    static ENV_VAL: OnceLock<f32> = OnceLock::new();
    let bits = REQ_INPUT_DELAY_BITS.load(Ordering::Relaxed);
    if bits != u32::MAX {
        return f32::from_bits(bits);
    }
    *ENV_VAL.get_or_init(|| {
        parse_env_f32(
            "PEGASUS_WARP_INPUT_DELAY_MS",
            DEFAULT_INPUT_DELAY_MS,
            0.0,
            10.0,
        )
    })
}

/// Returns the active warp angular sensitivity multiplier (`0.25..=2.00`).
pub fn sensitivity() -> f32 {
    static ENV_VAL: OnceLock<f32> = OnceLock::new();
    let bits = REQ_SENSITIVITY_BITS.load(Ordering::Relaxed);
    if bits != u32::MAX {
        return f32::from_bits(bits);
    }
    *ENV_VAL
        .get_or_init(|| parse_env_f32("PEGASUS_WARP_SENSITIVITY", DEFAULT_SENSITIVITY, 0.25, 2.0))
}

/// Returns whether one-plane HUD-less snapshots should stay active so Frame Warp
/// preserves unwarped HUD/minimap/crosshair pixels on single-plane displays.
#[inline]
pub(crate) fn wants_hudless() -> bool {
    is_enabled() && RUNTIME_DISABLED_REASON.get().is_none()
}

// ---------------------------------------------------------------------------
// Cross-subsystem / Track A integration entrypoints
// ---------------------------------------------------------------------------

/// Updates the active 3D camera vertical FOV (radians) and viewport aspect ratio.
///
/// Called by the upscaler / camera hook (`dlss.rs` / `fsr.rs` / `xess.rs`) whenever
/// the title updates its projection parameters. Invalid values are ignored cleanly.
pub(crate) fn update_camera_fov(fov_y_rad: f32, aspect: f32) {
    if fov_y_rad.is_finite() && (0.25..=2.6).contains(&fov_y_rad) {
        CAM_FOV_Y_BITS.store(fov_y_rad.to_bits(), Ordering::Relaxed);
    }
    if aspect.is_finite() && (0.5..=4.5).contains(&aspect) {
        CAM_ASPECT_BITS.store(aspect.to_bits(), Ordering::Relaxed);
    }
}

/// Returns the cached `(fov_y_rad, aspect)` projection published by upscalers.
/// Feeds one rendered frame's camera projection and `world_to_view` matrix from the
/// upscaler (`dlss`/`fsr`/`xess`), updating FOV/aspect, stamping the 32-frame pose history
/// ring, and running online `WorldToViewMatrix` signed gain auto-calibration.
pub(crate) fn on_camera_frame(
    frame_seq: u64,
    fov_y_rad: f32,
    aspect: f32,
    world_to_view: &[f32; 16],
) {
    update_camera_fov(fov_y_rad, aspect);
    // Keep pose stamping & auto-calibration zero-cost when Frame Warp is OFF.
    if !is_enabled() {
        return;
    }
    let _ = warp_input::on_camera_world_to_view(frame_seq, world_to_view);
}

#[cfg(test)]
pub(crate) fn cached_camera_projection() -> (f32, f32) {
    (
        f32::from_bits(CAM_FOV_Y_BITS.load(Ordering::Relaxed)),
        f32::from_bits(CAM_ASPECT_BITS.load(Ordering::Relaxed)),
    )
}

/// Guard ensuring `presenting.rs` never double-warps a frame already handled by
/// the async Frame Generation presenter (`dlssfg` / `fsrfg`).
#[inline]
pub(crate) const fn should_present_warp_directly(fg_handled_frame: bool) -> bool {
    !fg_handled_frame
}

/// Maps a monotonic dispatch cursor to its non-overlapping WarpForge output ring slot.
#[inline]
pub(crate) const fn warp_ring_slot_for(cursor: usize) -> usize {
    cursor % WARP_RING_LEN
}

/// Periodic 5-second WarpForge telemetry line (zero-cost no-op when Frame Warp is OFF).
pub(crate) fn emit_telemetry_line() {
    if !is_enabled() {
        return;
    }
    let snap = status_snapshot();
    let fov_deg = f32::from_bits(CAM_FOV_Y_BITS.load(Ordering::Relaxed)).to_degrees();
    let cam_aspect = f32::from_bits(CAM_ASPECT_BITS.load(Ordering::Relaxed));
    tracing::info!(
        backend = snap.effective_backend.hud_tag(),
        fg_active = snap.fg_active,
        warped_frames = snap.warped_frames,
        warped_gen_frames = snap.warped_generated_frames,
        zero_motion_skips = snap.zero_motion_skips,
        bypassed_frames = snap.bypassed_frames,
        bypass = snap.bypass.hud_tag(),
        turn_latency_ms = format_args!("{:.2}", snap.turn_latency_ms),
        last_delta_deg = format_args!("{:.2}", snap.last_delta_deg),
        fov_y_deg = format_args!("{:.1}", fov_deg),
        aspect = format_args!("{:.3}", cam_aspect),
        "latewarp: WarpForge telemetry"
    );
}

/// Records the exact simulation-tick mouse accumulator snapshot when the title
/// reads/consumes mouse look input (called from `mousehook.rs`, `mouse.rs`, and
/// optionally from Track A's Reflex `SIMULATION_START` hook).
#[inline]
pub fn on_sim_input_sampled() {
    warp_input::on_sim_input_sampled();
}

/// Effective execution backend resolved for the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectiveBackend {
    NativeSm66,
    NvidiaLateWarpBridge,
}

impl EffectiveBackend {
    pub const fn hud_tag(self) -> &'static str {
        match self {
            Self::NativeSm66 => "NATIVE",
            Self::NvidiaLateWarpBridge => "NVLW",
        }
    }
}

/// Resolves the live execution backend, enforcing Multi-FG compatibility and
/// Authenticode-verified NVIDIA DLL rules.
pub fn resolve_effective_backend(
    requested: WarpBackend,
    fg_active: bool,
    nv_dll_verified: bool,
) -> EffectiveBackend {
    if fg_active || requested == WarpBackend::Native {
        return EffectiveBackend::NativeSm66;
    }
    // Even when a verified NVIDIA `nvngx_latewarp.dll` is present, Native SM 6.6
    // serves as the guaranteed execution path whenever NGX LateWarp is not bound
    // directly by the driver/swap-chain.
    if nv_dll_verified && requested == WarpBackend::NvidiaLateWarp {
        EffectiveBackend::NvidiaLateWarpBridge
    } else {
        EffectiveBackend::NativeSm66
    }
}

/// Snapshot of live WarpForge telemetry exported to F1 status, F2 Extended HUD,
/// and diagnostics (`status_snapshot()`).
#[derive(Debug, Clone, PartialEq)]
pub struct WarpStatusSnapshot {
    pub enabled: bool,
    pub requested_backend: WarpBackend,
    pub effective_backend: EffectiveBackend,
    pub fg_active: bool,
    pub bypass: BypassReason,
    pub last_delta_deg: f32,
    pub turn_latency_ms: f32,
    pub draw_ahead: f32,
    pub input_delay_ms: f32,
    pub sensitivity: f32,
    pub warped_frames: u64,
    pub warped_generated_frames: u64,
    pub bypassed_frames: u64,
    pub zero_motion_skips: u64,
    pub nv_dll_verified: bool,
    pub nv_dll_summary: String,
    pub runtime_error: Option<String>,
}

/// Captures a lock-free snapshot of live WarpForge state and turn-latency telemetry.
pub(crate) fn status_snapshot() -> WarpStatusSnapshot {
    let enabled = is_enabled();
    let requested_backend = backend();
    let fg_active = crate::dlssfg::extra_frames() != 0;
    let nv_status = if enabled || requested_backend != WarpBackend::Native {
        Some(nvidia::cached_probe())
    } else {
        None
    };
    let nv_dll_verified = nv_status.is_some_and(nvidia::LateWarpDllStatus::is_verified);
    let nv_dll_summary = nv_status.map_or_else(
        || String::from("Not Probed (Frame Warp Off)"),
        nvidia::LateWarpDllStatus::summary,
    );
    let effective_backend =
        resolve_effective_backend(requested_backend, fg_active, nv_dll_verified);
    let bypass = if enabled {
        BypassReason::from_u8(LAST_BYPASS_REASON.load(Ordering::Relaxed))
    } else {
        BypassReason::Inactive
    };
    let now_ns = warp_input::qpc_ns();
    let last_ns = LAST_ACTIVE_QPC_NS.load(Ordering::Relaxed);
    let recent = last_ns != 0 && now_ns.saturating_sub(last_ns) <= 500_000_000;
    let last_delta_deg = if recent {
        f32::from_bits(LAST_DELTA_DEG_BITS.load(Ordering::Relaxed))
    } else {
        0.0
    };
    let turn_latency_ms = if recent {
        f32::from_bits(LAST_TURN_LATENCY_MS_BITS.load(Ordering::Relaxed))
    } else {
        input_delay_ms() + 0.1
    };

    WarpStatusSnapshot {
        enabled,
        requested_backend,
        effective_backend,
        fg_active,
        bypass,
        last_delta_deg,
        turn_latency_ms,
        draw_ahead: draw_ahead(),
        input_delay_ms: input_delay_ms(),
        sensitivity: sensitivity(),
        warped_frames: STAT_WARPED_FRAMES.load(Ordering::Relaxed),
        warped_generated_frames: STAT_WARPED_GEN_FRAMES.load(Ordering::Relaxed),
        bypassed_frames: STAT_BYPASSED_FRAMES.load(Ordering::Relaxed),
        zero_motion_skips: STAT_ZERO_MOTION_SKIPS.load(Ordering::Relaxed),
        nv_dll_verified,
        nv_dll_summary,
        runtime_error: RUNTIME_DISABLED_REASON.get().cloned(),
    }
}

/// Concise F1 Settings Menu footer status string (fits cleanly inside F1 modal bounds).
pub fn status_text() -> String {
    if let Some(err) = RUNTIME_DISABLED_REASON.get() {
        return format!("WarpForge error: {err}");
    }
    if !is_enabled() {
        let nv = nvidia::cached_probe();
        return match nv {
            nvidia::LateWarpDllStatus::VerifiedSigned { .. } => {
                String::from("Off · Native SM 6.6 + signed nvngx_latewarp.dll ready")
            }
            _ => String::from("Off · Native WarpForge SM 6.6 ready (Multi-FG safe)"),
        };
    }
    let snap = status_snapshot();
    if snap.bypass != BypassReason::None {
        return format!(
            "Active ({}) · Bypass ({})",
            snap.effective_backend.hud_tag(),
            snap.bypass.hud_tag()
        );
    }
    if snap.fg_active {
        format!(
            "Active · Native SM 6.6 (Multi-FG) · {:.1} ms turn",
            snap.turn_latency_ms
        )
    } else if snap.requested_backend == WarpBackend::NvidiaLateWarp && !snap.nv_dll_verified {
        format!(
            "Native SM 6.6 fallback · {}",
            if matches!(
                nvidia::cached_probe(),
                nvidia::LateWarpDllStatus::NotInstalled
            ) {
                "nvngx_latewarp.dll not installed"
            } else {
                "nvngx_latewarp.dll signature rejected"
            }
        )
    } else {
        format!(
            "Active · {} · {:.1} ms turn · {:.1}°",
            snap.effective_backend.hud_tag(),
            snap.turn_latency_ms,
            snap.last_delta_deg
        )
    }
}

/// Returns the sleek 1-line F2 Extended HUD value `(text, is_bypass)` when Frame Warp is ON,
/// or `None` immediately (1 relaxed atomic load, zero allocation) when Frame Warp is OFF.
pub(crate) fn hud_line() -> Option<(String, bool)> {
    if !is_enabled() {
        return None;
    }
    let snap = status_snapshot();
    if snap.runtime_error.is_some() {
        return Some((String::from("ERR (FALLBACK)"), true));
    }
    if snap.bypass != BypassReason::None {
        return Some((format!("BYPASS ({})", snap.bypass.hud_tag()), true));
    }
    let text = format!(
        "{} {:.1}ms Δ{:.1}°",
        snap.effective_backend.hud_tag(),
        snap.turn_latency_ms.clamp(0.0, 99.9),
        snap.last_delta_deg.clamp(0.0, 99.9)
    );
    Some((text, false))
}

// ---------------------------------------------------------------------------
// Pre-present warp planning & D3D12 compute runtime
// ---------------------------------------------------------------------------

/// Concrete per-frame warp plan computed right before Barrier setup in `presenting.rs`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WarpFramePlan {
    pub(crate) dims: [u32; 2],
    pub(crate) tan_half_fov: [f32; 2],
    pub(crate) inv_rot: [[f32; 3]; 3],
    pub(crate) yaw_rad: f32,
    pub(crate) pitch_rad: f32,
    pub(crate) world_is_pq: bool,
    pub(crate) is_generated_frame: bool,
}

/// Owned warped world surface returned by [`record_warp_pass`] / [`record_planned_warp`].
pub(crate) struct WarpedSurface {
    pub(crate) texture: d3d12::ID3D12Resource,
    pub(crate) format: dxgi::DXGI_FORMAT,
}

/// Evaluates whether a warp pass should execute on this frame.
///
/// Returns `None` with ZERO locks and ZERO GPU work when:
/// - Frame Warp is OFF (default),
/// - Cursor / F1 / F5 / Pause / Map / Weapon Wheel auto-bypass is active, or
/// - `|Δyaw| + |Δpitch| < 1e-5` rad (stationary camera fast skip).
#[allow(dead_code)]
pub(crate) fn plan_present_warp(
    dims: [u32; 2],
    world_is_pq: bool,
    is_generated_frame: bool,
) -> Option<WarpFramePlan> {
    let anchor = warp_input::latest_frame_anchor();
    plan_present_warp_for_slot(dims, world_is_pq, is_generated_frame, anchor, 0, 1)
}

/// Evaluates a frame-anchored warp plan for direct present (`slot_index = 0, total_slots = 1`)
/// or an individual Multi-FG slot (`slot_index` in `0..total_slots`), computing the exact
/// interpolated rendered pose `M_slot = prev + alpha * (curr - prev)` and warping smoothly
/// without global `sim_snap` sawtooth snap-back.
pub(crate) fn plan_present_warp_for_slot(
    dims: [u32; 2],
    world_is_pq: bool,
    is_generated_frame: bool,
    anchor: warp_input::FramePoseAnchor,
    slot_index: u32,
    total_slots: u32,
) -> Option<WarpFramePlan> {
    if !is_enabled() || RUNTIME_DISABLED_REASON.get().is_some() || dims[0] == 0 || dims[1] == 0 {
        return None;
    }

    // Also detect F1 Settings / F5 Mod Menu open on the GPU overlay side directly so even
    // during overlay-only frames menus NEVER warp.
    let overlay_menu_open =
        crate::overlay::live_menu_rect().is_some() || crate::overlay::mod_overlay_rect().is_some();
    if overlay_menu_open {
        LAST_BYPASS_REASON.store(BypassReason::Menu as u8, Ordering::Relaxed);
        STAT_BYPASSED_FRAMES.fetch_add(1, Ordering::Relaxed);
        GPU_WARP_ACTIVE_LAST_FRAME.store(false, Ordering::Relaxed);
        return None;
    }

    let alpha = warp_input::FramePoseAnchor::slot_alpha(slot_index, total_slots);
    let sample = warp_input::sample_live_anchored(
        anchor,
        alpha,
        input_delay_ms(),
        draw_ahead(),
        sensitivity(),
    );
    if sample.bypass != BypassReason::None {
        LAST_BYPASS_REASON.store(sample.bypass as u8, Ordering::Relaxed);
        STAT_BYPASSED_FRAMES.fetch_add(1, Ordering::Relaxed);
        GPU_WARP_ACTIVE_LAST_FRAME.store(false, Ordering::Relaxed);
        return None;
    }
    LAST_BYPASS_REASON.store(BypassReason::None as u8, Ordering::Relaxed);

    let total_angle_rad = sample.yaw_rad.abs() + sample.pitch_rad.abs();
    if !total_angle_rad.is_finite() || total_angle_rad < MOTION_EPSILON_RAD {
        STAT_ZERO_MOTION_SKIPS.fetch_add(1, Ordering::Relaxed);
        GPU_WARP_ACTIVE_LAST_FRAME.store(false, Ordering::Relaxed);
        return None;
    }

    // Update live Turn-to-Photon latency and angular delta telemetry.
    let delta_deg = sample.yaw_rad.hypot(sample.pitch_rad).to_degrees();
    const EST_GPU_WARP_MS: f32 = 0.08;
    let raw_turn_ms = sample
        .input_age_ms
        .map_or(input_delay_ms() + EST_GPU_WARP_MS, |age| {
            age + EST_GPU_WARP_MS
        });
    let prev_lat = f32::from_bits(LAST_TURN_LATENCY_MS_BITS.load(Ordering::Relaxed));
    let ema_lat = if prev_lat > 0.0 && prev_lat.is_finite() {
        prev_lat * 0.75 + raw_turn_ms * 0.25
    } else {
        raw_turn_ms
    };
    LAST_DELTA_DEG_BITS.store(delta_deg.to_bits(), Ordering::Relaxed);
    LAST_TURN_LATENCY_MS_BITS.store(ema_lat.to_bits(), Ordering::Relaxed);
    LAST_ACTIVE_QPC_NS.store(warp_input::qpc_ns(), Ordering::Relaxed);

    let fov_y = f32::from_bits(CAM_FOV_Y_BITS.load(Ordering::Relaxed));
    let cam_aspect = f32::from_bits(CAM_ASPECT_BITS.load(Ordering::Relaxed));
    let aspect = if cam_aspect > 0.5 && cam_aspect.is_finite() {
        cam_aspect
    } else {
        dims[0] as f32 / dims[1].max(1) as f32
    };
    let tan_half_fov = compute_tan_half_fov(fov_y, aspect);
    let inv_rot = build_inv_rotation_matrix(sample.yaw_rad, sample.pitch_rad);

    Some(WarpFramePlan {
        dims,
        tan_half_fov,
        inv_rot,
        yaw_rad: sample.yaw_rad,
        pitch_rad: sample.pitch_rad,
        world_is_pq,
        is_generated_frame,
    })
}

/// Resolves the concrete SRV format to read `res_fmt` safely in D3D12, plus whether
/// hardware SRV sampling decodes sRGB -> linear (`true` for concrete `*_SRGB` textures).
pub(crate) fn resolve_srv_format(
    res_fmt: dxgi::DXGI_FORMAT,
    swap_fmt: dxgi::DXGI_FORMAT,
) -> (dxgi::DXGI_FORMAT, bool) {
    match res_fmt {
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | dxgi::DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
            (res_fmt, true)
        }
        dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS
        | dxgi::DXGI_FORMAT_B8G8R8A8_TYPELESS
        | dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS
        | dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => (swap_fmt, false),
        _ => (res_fmt, false),
    }
}

fn supports_uav_typed_store(device: &d3d12::ID3D12Device, fmt: dxgi::DXGI_FORMAT) -> bool {
    let mut query = d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: fmt,
        ..Default::default()
    };
    // SAFETY: valid format-support query struct.
    let rc = unsafe {
        device.CheckFeatureSupport(
            d3d12::D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut query).cast(),
            std::mem::size_of_val(&query) as u32,
        )
    };
    if rc.is_err() {
        return false;
    }
    let typed =
        (query.Support1.0 & d3d12::D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) != 0;
    let store = (query.Support2.0 & d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) != 0;
    typed && store
}

fn choose_uav_format(
    device: &d3d12::ID3D12Device,
    swap_fmt: dxgi::DXGI_FORMAT,
) -> dxgi::DXGI_FORMAT {
    if supports_uav_typed_store(device, swap_fmt) {
        return swap_fmt;
    }
    if matches!(
        swap_fmt,
        dxgi::DXGI_FORMAT_R10G10B10A2_UNORM | dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
    ) {
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
    } else {
        dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
    }
}

struct WarpPipeline {
    root_sig: d3d12::ID3D12RootSignature,
    pso: d3d12::ID3D12PipelineState,
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    stride: u32,
    cursor: u32,
}

impl WarpPipeline {
    fn create(device: &d3d12::ID3D12Device) -> Result<Self, String> {
        let ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 2,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 2,
            },
        ];
        let params = [
            host::root_constants(0, WARP_CONST_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let linear_clamp = d3d12::D3D12_STATIC_SAMPLER_DESC {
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
        let rs_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &linear_clamp,
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: live device and valid root signature description.
        let root_sig = unsafe {
            let mut blob: Option<ID3DBlob> = None;
            d3d12::D3D12SerializeRootSignature(
                &rs_desc,
                d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob,
                None,
            )
            .map_err(|e| format!("serialize root sig: {e}"))?;
            let blob = blob.ok_or_else(|| String::from("empty root sig blob"))?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            device
                .CreateRootSignature::<d3d12::ID3D12RootSignature>(0, bytes)
                .map_err(|e| format!("create root sig: {e}"))?
        };

        // Primary path: offline-compiled SM 6.6 DXIL; automatic fallback: D3DCompile cs_5_1.
        let pso = create_compute_pso(device, &root_sig, FRAME_WARP_DXIL).or_else(|sm66_err| {
            tracing::warn!(
                error = %sm66_err,
                "latewarp: SM 6.6 PSO creation failed; falling back to cs_5_1"
            );
            let fallback_bin = host::compile(FRAME_WARP_HLSL, s!("cs_frame_warp"), s!("cs_5_1"))
                .map_err(|e| format!("cs_5_1 fallback compile: {e}"))?;
            create_compute_pso(device, &root_sig, &fallback_bin)
                .map_err(|e| format!("cs_5_1 fallback PSO: {e}"))
        })?;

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

        tracing::info!("latewarp: WarpForge SM 6.6 compute pipeline initialized");
        Ok(Self {
            root_sig,
            pso,
            heap,
            cpu_base,
            gpu_base,
            stride,
            cursor: 0,
        })
    }

    fn alloc_triple(&mut self) -> (u32, d3d12::D3D12_GPU_DESCRIPTOR_HANDLE) {
        if self.cursor + DESCS_PER_DISPATCH > SRV_UAV_RING_SLOTS {
            self.cursor = 0;
        }
        let base = self.cursor;
        self.cursor += DESCS_PER_DISPATCH;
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

    fn clear_shows_ring(&self) {
        for slot in 0..SRV_UAV_RING_SLOTS {
            crate::shows::wrote(self.cpu_handle(slot), None, "pegasus latewarp clear");
        }
    }
}

impl Drop for WarpPipeline {
    fn drop(&mut self) {
        self.clear_shows_ring();
    }
}

fn create_compute_pso(
    device: &d3d12::ID3D12Device,
    root_sig: &d3d12::ID3D12RootSignature,
    bytecode: &[u8],
) -> windows::core::Result<d3d12::ID3D12PipelineState> {
    // SAFETY: live root signature and static/owned shader bytecode slice during PSO creation.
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

struct SurfaceRing {
    dims: [u32; 2],
    uav_fmt: dxgi::DXGI_FORMAT,
    textures: [d3d12::ID3D12Resource; WARP_RING_LEN],
    states: [d3d12::D3D12_RESOURCE_STATES; WARP_RING_LEN],
    cursor: usize,
}

impl SurfaceRing {
    fn create(
        device: &d3d12::ID3D12Device,
        dims: [u32; 2],
        uav_fmt: dxgi::DXGI_FORMAT,
    ) -> Option<Self> {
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
            Format: uav_fmt,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut created = Vec::with_capacity(WARP_RING_LEN);
        for _ in 0..WARP_RING_LEN {
            let mut tex: Option<d3d12::ID3D12Resource> = None;
            // SAFETY: valid default-heap UAV 2D texture creation.
            let hr = unsafe {
                device.CreateCommittedResource(
                    &heap,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &desc,
                    STATE_WARP_IDLE,
                    None,
                    &mut tex,
                )
            };
            let tex = hr.ok().and(tex)?;
            crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap, &tex);
            crate::residency::set_resource(device, &tex, crate::residency::Rank::Critical);
            created.push(tex);
        }
        let textures: [d3d12::ID3D12Resource; WARP_RING_LEN] = created.try_into().ok()?;
        Some(Self {
            dims,
            uav_fmt,
            textures,
            states: [STATE_WARP_IDLE; WARP_RING_LEN],
            cursor: 0,
        })
    }
}

struct WarpRuntime {
    pipeline: Option<WarpPipeline>,
    ring: Option<SurfaceRing>,
}

// SAFETY: accessed exclusively while holding `RUNTIME`.
unsafe impl Send for WarpRuntime {}

static RUNTIME: Mutex<Option<WarpRuntime>> = Mutex::new(None);

/// Releases persistent WarpForge ping-pong textures ahead of swap-chain resize,
/// HDR mode toggle, or presenter retirement (zero COM leaks).
pub(crate) fn release_before_resize() {
    let mut guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(rt) = guard.as_mut() {
        if let Some(pipe) = &rt.pipeline {
            pipe.clear_shows_ring();
        }
        rt.ring = None;
    }
}

/// Releases owned WarpForge output textures if the user toggled Frame Warp OFF.
pub(crate) fn drop_if_disabled() {
    if is_enabled() {
        return;
    }
    if let Ok(mut guard) = RUNTIME.try_lock()
        && let Some(rt) = guard.as_mut()
        && rt.ring.is_some()
    {
        if let Some(pipe) = &rt.pipeline {
            pipe.clear_shows_ring();
        }
        rt.ring = None;
    }
}

/// Unified single-call Frame Warp compute pass entrypoint for Track A (`dlssfg` /
/// `fsrfg` / `dlssfg/xess` per-generated-frame callback) and arbitrary D3D12 callers.
///
/// Returns `None` with ZERO GPU work when Frame Warp is disabled, auto-bypassed,
/// or angular delta is below threshold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp_pass_for_slot(
    host: &Host,
    list: &d3d12::ID3D12GraphicsCommandList,
    src: &d3d12::ID3D12Resource,
    src_format: dxgi::DXGI_FORMAT,
    src_transition: Option<d3d12::D3D12_RESOURCE_STATES>,
    hud_composite: Option<(&d3d12::ID3D12Resource, Option<d3d12::D3D12_RESOURCE_STATES>)>,
    dst_out_state: d3d12::D3D12_RESOURCE_STATES,
    is_generated_frame: bool,
    anchor: warp_input::FramePoseAnchor,
    slot_index: u32,
    total_slots: u32,
) -> Option<WarpedSurface> {
    if !is_enabled() {
        drop_if_disabled();
        return None;
    }
    // SAFETY: live D3D12 texture resource.
    let desc = unsafe { src.GetDesc() };
    let dims = [desc.Width as u32, desc.Height];
    let plan = plan_present_warp_for_slot(
        dims,
        crate::planes::world_is_pq(),
        is_generated_frame,
        anchor,
        slot_index,
        total_slots,
    )?;
    record_planned_warp(
        host,
        list,
        &plan,
        src,
        src_format,
        src_transition,
        hud_composite,
        dst_out_state,
    )
}

#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn record_warp_pass(
    host: &Host,
    list: &d3d12::ID3D12GraphicsCommandList,
    src: &d3d12::ID3D12Resource,
    src_format: dxgi::DXGI_FORMAT,
    src_transition: Option<d3d12::D3D12_RESOURCE_STATES>,
    hud_composite: Option<(&d3d12::ID3D12Resource, Option<d3d12::D3D12_RESOURCE_STATES>)>,
    dst_out_state: d3d12::D3D12_RESOURCE_STATES,
    is_generated_frame: bool,
) -> Option<WarpedSurface> {
    let anchor = warp_input::latest_frame_anchor();
    record_warp_pass_for_slot(
        host,
        list,
        src,
        src_format,
        src_transition,
        hud_composite,
        dst_out_state,
        is_generated_frame,
        anchor,
        0,
        1,
    )
}

/// Records a pre-planned WarpForge compute pass on `list` (used by `presenting.rs`
/// so Enhanced Barriers and compute dispatch share one consistent per-frame decision).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_planned_warp(
    host: &Host,
    list: &d3d12::ID3D12GraphicsCommandList,
    plan: &WarpFramePlan,
    src: &d3d12::ID3D12Resource,
    swap_fmt: dxgi::DXGI_FORMAT,
    src_transition: Option<d3d12::D3D12_RESOURCE_STATES>,
    hud_composite: Option<(&d3d12::ID3D12Resource, Option<d3d12::D3D12_RESOURCE_STATES>)>,
    dst_out_state: d3d12::D3D12_RESOURCE_STATES,
) -> Option<WarpedSurface> {
    if RUNTIME_DISABLED_REASON.get().is_some() {
        return None;
    }

    let mut guard = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let rt = guard.get_or_insert_with(|| WarpRuntime {
        pipeline: None,
        ring: None,
    });

    if rt.pipeline.is_none() {
        match WarpPipeline::create(&host.device) {
            Ok(pipe) => rt.pipeline = Some(pipe),
            Err(err) => {
                tracing::error!(error = %err, "latewarp: failed to build WarpForge compute PSO");
                let _ = RUNTIME_DISABLED_REASON.set(err);
                return None;
            }
        }
    }

    let uav_fmt = choose_uav_format(&host.device, swap_fmt);
    let need_ring = rt
        .ring
        .as_ref()
        .is_none_or(|r| r.dims != plan.dims || r.uav_fmt != uav_fmt);
    if need_ring {
        if let Some(pipe) = &rt.pipeline {
            pipe.clear_shows_ring();
        }
        rt.ring = SurfaceRing::create(&host.device, plan.dims, uav_fmt);
        if rt.ring.is_none() {
            tracing::warn!(
                width = plan.dims[0],
                height = plan.dims[1],
                format = uav_fmt.0,
                "latewarp: failed to allocate output ping-pong ring; skipping warp"
            );
            return None;
        }
    }

    let pipe = rt.pipeline.as_mut()?;
    let ring = rt.ring.as_mut()?;

    let slot_idx = warp_ring_slot_for(ring.cursor);
    ring.cursor = ring.cursor.wrapping_add(1);
    let dst_tex = ring.textures[slot_idx].clone();
    let dst_prev_state = ring.states[slot_idx];

    // SAFETY: live D3D12 resources and open command list.
    let src_desc = unsafe { src.GetDesc() };
    let (src_srv_fmt, src_is_srgb) = resolve_srv_format(src_desc.Format, swap_fmt);
    let (hud_res, hud_srv_fmt, hud_trans, preserve_hud) = match hud_composite {
        Some((hud_tex, trans)) => {
            // SAFETY: live D3D12 texture resource.
            let hdesc = unsafe { hud_tex.GetDesc() };
            let (hfmt, _) = resolve_srv_format(hdesc.Format, swap_fmt);
            (hud_tex, hfmt, trans, true)
        }
        None => (src, src_srv_fmt, None, false),
    };

    let (desc_base, gpu_table) = pipe.alloc_triple();
    let srv0_cpu = pipe.cpu_handle(desc_base);
    let srv1_cpu = pipe.cpu_handle(desc_base + 1);
    let uav0_cpu = pipe.cpu_handle(desc_base + 2);

    let mut srv0_desc = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: src_srv_fmt,
        ViewDimension: d3d12::D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: d3d12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let srv1_desc = d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: hud_srv_fmt,
        ..srv0_desc
    };
    let uav0_desc = d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: uav_fmt,
        ViewDimension: d3d12::D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    // Avoid unused mut warning when identical.
    srv0_desc.Format = src_srv_fmt;

    // SAFETY: descriptors written into our own shader-visible heap for live resources.
    unsafe {
        host.device
            .CreateShaderResourceView(src, Some(&srv0_desc), srv0_cpu);
        host.device
            .CreateShaderResourceView(hud_res, Some(&srv1_desc), srv1_cpu);
        host.device
            .CreateUnorderedAccessView(&dst_tex, None, Some(&uav0_desc), uav0_cpu);
    }
    crate::shows::wrote(srv0_cpu, Some(src), "pegasus latewarp src SRV");
    crate::shows::wrote(srv1_cpu, Some(hud_res), "pegasus latewarp hud SRV");
    crate::shows::wrote(uav0_cpu, Some(&dst_tex), "pegasus latewarp dst UAV");

    let mut flags = 0u32;
    if plan.yaw_rad.abs() + plan.pitch_rad.abs() < MOTION_EPSILON_RAD {
        flags |= FLAG_PASS_THROUGH;
    }
    if plan.world_is_pq {
        flags |= FLAG_HDR10_PQ;
    }
    if uav_fmt == dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= FLAG_LINEAR_FP16;
    }
    if preserve_hud {
        flags |= FLAG_PRESERVE_HUD;
    }
    if src_is_srgb {
        flags |= FLAG_ENCODE_SRGB;
    }

    let consts = WarpConstants::from_angles(plan.dims, plan.tan_half_fov, &plan.inv_rot, flags);
    let dwords = consts.as_dwords();

    // Batch pre-dispatch legacy transitions cleanly (skipping Enhanced-Barrier resources whose
    // `src_transition` is `None`).
    let mut pre_barriers: Vec<d3d12::D3D12_RESOURCE_BARRIER> = Vec::with_capacity(3);
    if let Some(st) = src_transition
        && (st.0 & d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0
    {
        pre_barriers.push(transition(
            src,
            st,
            d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));
    }
    if let Some(st) = hud_trans
        && (st.0 & d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0
    {
        pre_barriers.push(transition(
            hud_res,
            st,
            d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        ));
    }
    if dst_prev_state != d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        pre_barriers.push(transition(
            &dst_tex,
            dst_prev_state,
            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
    }

    let mut post_barriers: Vec<d3d12::D3D12_RESOURCE_BARRIER> = Vec::with_capacity(3);
    if dst_out_state != d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        post_barriers.push(transition(
            &dst_tex,
            d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            dst_out_state,
        ));
    }
    if let Some(st) = src_transition
        && (st.0 & d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0
    {
        post_barriers.push(transition(
            src,
            d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            st,
        ));
    }
    if let Some(st) = hud_trans
        && (st.0 & d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0) == 0
    {
        post_barriers.push(transition(
            hud_res,
            d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            st,
        ));
    }

    let groups_x = plan.dims[0].div_ceil(8);
    let groups_y = plan.dims[1].div_ceil(8);

    // SAFETY: open direct/compute command list, valid descriptors, PSO, and barriers.
    unsafe {
        if !pre_barriers.is_empty() {
            list.ResourceBarrier(&pre_barriers);
        }
        list.SetDescriptorHeaps(&[Some(pipe.heap.clone())]);
        list.SetComputeRootSignature(&pipe.root_sig);
        list.SetPipelineState(&pipe.pso);
        list.SetComputeRoot32BitConstants(0, WARP_CONST_DWORDS, dwords.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, gpu_table);
        list.Dispatch(groups_x, groups_y, 1);
        if !post_barriers.is_empty() {
            list.ResourceBarrier(&post_barriers);
        }
    }

    ring.states[slot_idx] = dst_out_state;
    STAT_WARPED_FRAMES.fetch_add(1, Ordering::Relaxed);
    if plan.is_generated_frame {
        STAT_WARPED_GEN_FRAMES.fetch_add(1, Ordering::Relaxed);
    }
    GPU_WARP_ACTIVE_LAST_FRAME.store(true, Ordering::Relaxed);
    if !FIRST_WARP_LOGGED.swap(true, Ordering::Relaxed) {
        let delta_deg = plan.yaw_rad.hypot(plan.pitch_rad).to_degrees();
        let turn_ms = f32::from_bits(LAST_TURN_LATENCY_MS_BITS.load(Ordering::Relaxed));
        let fov_deg = f32::from_bits(CAM_FOV_Y_BITS.load(Ordering::Relaxed)).to_degrees();
        tracing::info!(
            width = plan.dims[0],
            height = plan.dims[1],
            uav_fmt = uav_fmt.0,
            pq_hdr = plan.world_is_pq,
            preserve_hud,
            generated = plan.is_generated_frame,
            delta_deg = format_args!("{delta_deg:.2}"),
            turn_latency_ms = format_args!("{turn_ms:.2}"),
            fov_y_deg = format_args!("{fov_deg:.1}"),
            "latewarp: first WarpForge GPU frame warp dispatched"
        );
    }

    Some(WarpedSurface {
        texture: dst_tex,
        format: uav_fmt,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_frame_warp_sm66_dxil_is_valid_dxbc_container() {
        assert!(
            FRAME_WARP_DXIL.len() > 1024,
            "DXIL too small: {} bytes",
            FRAME_WARP_DXIL.len()
        );
        assert_eq!(&FRAME_WARP_DXIL[0..4], b"DXBC");
    }

    #[test]
    fn frame_warp_hlsl_also_compiles_cleanly_under_cs_5_1_fallback() {
        let bin = host::compile(FRAME_WARP_HLSL, s!("cs_frame_warp"), s!("cs_5_1"))
            .expect("shaders/frame_warp.hlsl must compile cleanly under cs_5_1 fallback");
        assert!(bin.len() > 256);
    }

    #[test]
    fn backend_resolution_prefers_native_sm66_under_multi_fg_and_missing_dll() {
        // Multi-FG active: ALWAYS Native SM 6.6 (overcomes NVIDIA Reflex 2 + FG block).
        assert_eq!(
            resolve_effective_backend(WarpBackend::Auto, true, true),
            EffectiveBackend::NativeSm66
        );
        assert_eq!(
            resolve_effective_backend(WarpBackend::NvidiaLateWarp, true, true),
            EffectiveBackend::NativeSm66
        );
        // Missing/unsigned DLL: ALWAYS Native SM 6.6.
        assert_eq!(
            resolve_effective_backend(WarpBackend::Auto, false, false),
            EffectiveBackend::NativeSm66
        );
        assert_eq!(
            resolve_effective_backend(WarpBackend::NvidiaLateWarp, false, false),
            EffectiveBackend::NativeSm66
        );
        // Explicit NVIDIA + verified signed DLL + FG off -> NvidiaLateWarpBridge.
        assert_eq!(
            resolve_effective_backend(WarpBackend::NvidiaLateWarp, false, true),
            EffectiveBackend::NvidiaLateWarpBridge
        );
    }

    #[test]
    fn default_config_preserves_pure_series_x_defaults() {
        assert_eq!(WarpBackend::default(), WarpBackend::Auto);
        assert_eq!(WarpBackend::parse("auto"), Some(WarpBackend::Auto));
        assert_eq!(WarpBackend::parse("native"), Some(WarpBackend::Native));
        assert_eq!(
            WarpBackend::parse("nvidia"),
            Some(WarpBackend::NvidiaLateWarp)
        );
        assert_eq!(WarpBackend::parse("invalid"), None);
        assert!((DEFAULT_DRAW_AHEAD - 0.50).abs() < 1e-6);
        assert!((DEFAULT_INPUT_DELAY_MS - 0.0).abs() < 1e-6);
        assert!((DEFAULT_SENSITIVITY - 1.00).abs() < 1e-6);
    }

    #[test]
    fn srv_format_resolution_handles_typeless_srgb_pq_and_fp16() {
        assert_eq!(
            resolve_srv_format(
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            ),
            (dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, true)
        );
        assert_eq!(
            resolve_srv_format(
                dxgi::DXGI_FORMAT_R10G10B10A2_TYPELESS,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
            ),
            (dxgi::DXGI_FORMAT_R10G10B10A2_UNORM, false)
        );
        assert_eq!(
            resolve_srv_format(
                dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
                dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
            ),
            (dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT, false)
        );
    }

    #[test]
    fn camera_fov_feed_sanitizes_and_stores_valid_projection() {
        let orig_fov = CAM_FOV_Y_BITS.load(Ordering::Relaxed);
        let orig_aspect = CAM_ASPECT_BITS.load(Ordering::Relaxed);

        let fov_65 = 65.0_f32.to_radians();
        let aspect_21_9 = 21.0_f32 / 9.0;
        update_camera_fov(fov_65, aspect_21_9);
        assert!((f32::from_bits(CAM_FOV_Y_BITS.load(Ordering::Relaxed)) - fov_65).abs() < 1e-6);
        assert!(
            (f32::from_bits(CAM_ASPECT_BITS.load(Ordering::Relaxed)) - aspect_21_9).abs() < 1e-6
        );

        // Out-of-range / NaN values must be ignored without corrupting cached projection.
        update_camera_fov(f32::NAN, 99.0);
        assert!((f32::from_bits(CAM_FOV_Y_BITS.load(Ordering::Relaxed)) - fov_65).abs() < 1e-6);
        assert!(
            (f32::from_bits(CAM_ASPECT_BITS.load(Ordering::Relaxed)) - aspect_21_9).abs() < 1e-6
        );

        CAM_FOV_Y_BITS.store(orig_fov, Ordering::Relaxed);
        CAM_ASPECT_BITS.store(orig_aspect, Ordering::Relaxed);
    }

    #[test]
    fn warp_ring_depth_supports_6x_multi_fg_without_slot_collision() {
        const {
            assert!(WARP_RING_LEN >= 8);
        }
        for base in 0..WARP_RING_LEN {
            let mut seen = [false; WARP_RING_LEN];
            for step in 0..6usize {
                let slot = warp_ring_slot_for(base.wrapping_add(step));
                assert!(
                    !seen[slot],
                    "ring slot collision at base={base} step={step} slot={slot}"
                );
                seen[slot] = true;
            }
        }
    }

    #[test]
    fn direct_present_warp_is_skipped_when_fg_handles_frame() {
        assert!(!should_present_warp_directly(true));
        assert!(should_present_warp_directly(false));
    }
}
