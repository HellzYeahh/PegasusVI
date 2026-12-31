//! Clean-room PegasusVI **Augur Sentinel** — live visual flicker, exposure-flash,
//! shadow-mask drop, NaN/Inf poison, object pop-out, and draw-error forensic tracer.
//!
//! # Zero-Overhead Public Default (`visual_sentinel = off`)
//! When disabled (default for all public builds), [`is_enabled`] is a single relaxed
//! atomic load (`0.00 ms`, `0 B` VRAM, zero GPU dispatches, zero background threads).
//! When enabled via F1 -> Overlay, Launcher, `settings.ini`, or `PEGASUS_SENTINEL=1`:
//! - Dispatches a `<0.25 ms` SM 6.6 tile-reduction shader (`shaders/sentinel_reduce.hlsl`,
//!   with automatic `cs_5_1` fallback) into a 3-slot zero-stall `READBACK` ring read 3 frames
//!   lagged (never calls `WaitForGpu`).
//! - Maintains a 120-frame rolling CPU/GPU/shader/environment ring and writes structured
//!   post-game diagnostics to `captures\sentinel_<YYYYMMDD_HHMMSS>\` on a background thread.
//! - Flushes `CRASH_BLACKBOX.json` atomically on D3D12 device removal (`0x887A0006`) and
//!   unhandled crash/panic hooks.

#[path = "sentinel/detectors.rs"]
pub(crate) mod detectors;
#[path = "sentinel/gpu.rs"]
mod gpu;
#[path = "sentinel/writer.rs"]
mod writer;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;

pub use detectors::{AnomalyEvent, AnomalyKind, FrameRecord, SessionSummary};
use detectors::{DetectorEngine, watched_shader_bucket};

use crate::host::{Host, HostList};

const REQ_UNSET: u8 = 0;
const REQ_OFF: u8 = 1;
const REQ_ON: u8 = 2;

/// Hot-path toggle checked via a single relaxed atomic load (`0.00 ms` when OFF).
static ENABLED_FAST: AtomicBool = AtomicBool::new(false);
static REQUEST_MODE: AtomicU8 = AtomicU8::new(REQ_UNSET);
static INQUISITOR_AUTO_ARM: AtomicBool = AtomicBool::new(false);
static ENV_DEFAULT: OnceLock<bool> = OnceLock::new();

/// Rate-limiting for auto-visual evidence PNG captures: max 1 every 4s, cap 25/session.
const EVIDENCE_COOLDOWN_NS: u64 = 4_000_000_000;
const EVIDENCE_SESSION_CAP: u32 = 25;

static EVIDENCE_COUNT: AtomicU32 = AtomicU32::new(0);
static LAST_EVIDENCE_QPC_NS: AtomicU64 = AtomicU64::new(0);
static PENDING_EVIDENCE_KIND: AtomicU8 = AtomicU8::new(0);
static PENDING_EVIDENCE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Live per-frame counters accumulated lock-freely during recording and swapped at Present.
static FRAME_WATCHED_SHADERS: [AtomicU32; 11] = [const { AtomicU32::new(0) }; 11];
static FRAME_MESH_DRAWS: AtomicU32 = AtomicU32::new(0);
static FRAME_COMPUTE_DISPATCHES: AtomicU32 = AtomicU32::new(0);
static FRAME_DRAWS_DROPPED: AtomicU32 = AtomicU32::new(0);
static FRAME_INDIRECT_EXECS: AtomicU32 = AtomicU32::new(0);
static FRAME_NULL_CLAMPED_VIEWS: AtomicU32 = AtomicU32::new(0);
static FRAME_RESET_MARKER: AtomicBool = AtomicBool::new(false);

/// Live HUD status atomics (updated whenever an anomaly fires; zero lock on F2 HUD read!).
static TOTAL_HITS: AtomicU64 = AtomicU64::new(0);
static LAST_HIT_KIND: AtomicU8 = AtomicU8::new(0);
static LAST_PRESENT_QPC_NS: AtomicU64 = AtomicU64::new(0);
static PREV_MEGA_COLLAPSED: AtomicU64 = AtomicU64::new(0);

/// Optional HLE provider for active `CTimecycle` overrides and non-default `settings.ini` snapshot.
type EnvContextProvider = fn() -> (Vec<(String, f32)>, Vec<(String, String)>);
static ENV_PROVIDER: OnceLock<EnvContextProvider> = OnceLock::new();

static ENGINE: OnceLock<Mutex<DetectorEngine>> = OnceLock::new();
static CAMERA_MOTION: OnceLock<Mutex<CameraMotionTracker>> = OnceLock::new();

fn engine() -> &'static Mutex<DetectorEngine> {
    ENGINE.get_or_init(|| Mutex::new(DetectorEngine::new()))
}

fn camera_motion_tracker() -> &'static Mutex<CameraMotionTracker> {
    CAMERA_MOTION.get_or_init(|| Mutex::new(CameraMotionTracker::new()))
}

const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Orthonormal world-space camera basis (`right`, `up`, `-forward`, `origin`) extracted
/// directly from a row-major `world_to_view` matrix (`crate::dlss::latest_camera_params()`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct CameraBasis {
    right: [f64; 3],
    up: [f64; 3],
    neg_fwd: [f64; 3],
    origin: [f64; 3],
}

impl CameraBasis {
    /// Extracts camera basis vectors and world-space origin from a flattened row-major
    /// `world_to_view` matrix (`cols 0..3 = right, up, -forward`, `row 3 = -dot(origin, col)`).
    pub(crate) fn from_world_to_view(m: &[f32; 16]) -> Option<Self> {
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let col = |c: usize| -> Option<[f64; 3]> {
            let v = [f64::from(m[c]), f64::from(m[4 + c]), f64::from(m[8 + c])];
            if !v.iter().all(|x| x.is_finite()) {
                return None;
            }
            let len_sq = dot(v, v);
            if !len_sq.is_finite() || !(0.90..=1.10).contains(&len_sq) {
                return None;
            }
            let inv = len_sq.sqrt().recip();
            Some([v[0] * inv, v[1] * inv, v[2] * inv])
        };
        let right = col(0)?;
        let up = col(1)?;
        let neg_fwd = col(2)?;
        if dot(right, up).abs() > 0.05
            || dot(up, neg_fwd).abs() > 0.05
            || dot(neg_fwd, right).abs() > 0.05
        {
            return None;
        }
        let (tx, ty, tz) = (f64::from(m[12]), f64::from(m[13]), f64::from(m[14]));
        if !tx.is_finite() || !ty.is_finite() || !tz.is_finite() {
            return None;
        }
        // `row3 = [-dot(origin, right), -dot(origin, up), -dot(origin, neg_fwd)]`
        // => `origin = -(tx * right + ty * up + tz * neg_fwd)` for orthonormal basis.
        let origin = [
            -(tx * right[0] + ty * up[0] + tz * neg_fwd[0]),
            -(tx * right[1] + ty * up[1] + tz * neg_fwd[1]),
            -(tx * right[2] + ty * up[2] + tz * neg_fwd[2]),
        ];
        if !origin.iter().all(|x| x.is_finite()) {
            return None;
        }
        Some(Self {
            right,
            up,
            neg_fwd,
            origin,
        })
    }

    /// Computes `(delta_yaw_deg, delta_pitch_deg, total_rot_deg, pos_delta_m)` relative to `prev`.
    pub(crate) fn delta_from(&self, prev: &Self) -> (f32, f32, f32, f32) {
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let d02 = dot(self.right, prev.neg_fwd);
        let d12 = dot(self.up, prev.neg_fwd);
        let d22 = dot(self.neg_fwd, prev.neg_fwd);
        let trace = dot(self.right, prev.right) + dot(self.up, prev.up) + d22;

        let so3_deg = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
        let fwd_deg = d22.clamp(-1.0, 1.0).acos().to_degrees();
        let total_rot_deg = so3_deg.max(fwd_deg);

        let (dyaw_deg, dpitch_deg) = if d22 > 0.5 {
            (d02.atan2(d22).to_degrees(), d12.atan2(d22).to_degrees())
        } else {
            (total_rot_deg, 0.0)
        };

        let dx = self.origin[0] - prev.origin[0];
        let dy = self.origin[1] - prev.origin[1];
        let dz = self.origin[2] - prev.origin[2];
        let pos_delta_m = (dx * dx + dy * dy + dz * dz).sqrt();

        let clean = |v: f64| if v.is_finite() { v as f32 } else { 0.0 };
        (
            clean(dyaw_deg),
            clean(dpitch_deg),
            clean(total_rot_deg),
            clean(pos_delta_m),
        )
    }
}

/// Per-frame camera rotation and world-space translation velocity derived directly from
/// `world_to_view` matrices (active even when WarpForge is OFF).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct CameraMotionSample {
    pub(crate) yaw_deg: f32,
    pub(crate) pitch_deg: f32,
    pub(crate) delta_deg: f32,
    pub(crate) speed_m_per_f: f32,
}

/// Stateful per-frame tracker computing real camera yaw/pitch/rotation-delta and
/// world-space translation speed (`m/frame`) directly from `latest_camera_params()`.
pub(crate) struct CameraMotionTracker {
    last_present_frame: Option<u64>,
    last_cam_seq: u64,
    last_basis: Option<CameraBasis>,
    accum_yaw_deg: f64,
    accum_pitch_deg: f64,
    last_sample: CameraMotionSample,
}

impl CameraMotionTracker {
    pub(crate) const fn new() -> Self {
        Self {
            last_present_frame: None,
            last_cam_seq: 0,
            last_basis: None,
            accum_yaw_deg: 0.0,
            accum_pitch_deg: 0.0,
            last_sample: CameraMotionSample {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                delta_deg: 0.0,
                speed_m_per_f: 0.0,
            },
        }
    }

    pub(crate) fn update(
        &mut self,
        present_frame: u64,
        cam_params: Option<crate::dlss::CameraFrameParams>,
        pose_opt: Option<pegasus_core::warp_input::FramePose>,
    ) -> CameraMotionSample {
        if self.last_present_frame == Some(present_frame) {
            return self.last_sample;
        }
        self.last_present_frame = Some(present_frame);

        let mut sample = CameraMotionSample {
            yaw_deg: self.accum_yaw_deg as f32,
            pitch_deg: self.accum_pitch_deg as f32,
            delta_deg: 0.0,
            speed_m_per_f: 0.0,
        };

        if let Some(c) = cam_params {
            let is_fallback_identity = c.world_to_view == IDENTITY_MAT4 && pose_opt.is_some();
            if !is_fallback_identity
                && let Some(basis) = CameraBasis::from_world_to_view(&c.world_to_view)
            {
                if c.frame_seq != self.last_cam_seq || self.last_cam_seq == 0 {
                    if let Some(prev) = self.last_basis {
                        let (dyaw, dpitch, total_rot, pos_delta) = basis.delta_from(&prev);
                        self.accum_yaw_deg += f64::from(dyaw);
                        self.accum_pitch_deg += f64::from(dpitch);
                        sample = CameraMotionSample {
                            yaw_deg: self.accum_yaw_deg as f32,
                            pitch_deg: self.accum_pitch_deg as f32,
                            delta_deg: total_rot,
                            speed_m_per_f: pos_delta,
                        };
                    }
                    self.last_basis = Some(basis);
                    self.last_cam_seq = c.frame_seq;
                }
            } else if let Some(p) = pose_opt {
                let ny = f64::from(p.cam_yaw.to_degrees());
                let np = f64::from(p.cam_pitch.to_degrees());
                let delta = (ny - self.accum_yaw_deg).hypot(np - self.accum_pitch_deg) as f32;
                self.accum_yaw_deg = ny;
                self.accum_pitch_deg = np;
                sample = CameraMotionSample {
                    yaw_deg: ny as f32,
                    pitch_deg: np as f32,
                    delta_deg: if delta.is_finite() { delta } else { 0.0 },
                    speed_m_per_f: 0.0,
                };
            }
        }

        self.last_sample = sample;
        sample
    }
}

/// Samples real camera rotation (`delta_deg`, unwrapped `yaw_deg`/`pitch_deg`) and
/// world-space translation speed (`speed_m_per_f`) for `present_frame` directly from
/// `dlss::latest_camera_params()`, even when WarpForge is OFF.
pub(crate) fn sample_camera_motion_for_frame(present_frame: u64) -> CameraMotionSample {
    let cam_params = crate::dlss::latest_camera_params();
    let pose_opt =
        cam_params.and_then(|c| pegasus_core::warp_input::lookup_frame_pose(c.frame_seq));
    let mut tracker = camera_motion_tracker()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    tracker.update(present_frame, cam_params, pose_opt)
}

fn parse_env_toggle() -> bool {
    *ENV_DEFAULT.get_or_init(|| {
        let on = pegasus_core::env::var("PEGASUS_SENTINEL")
            .ok()
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
        if on && REQUEST_MODE.load(Ordering::Relaxed) == REQ_UNSET {
            ENABLED_FAST.store(true, Ordering::Release);
        }
        on
    })
}

/// Registers an optional HLE callback supplying live `(timecycle_overrides, non_default_settings)`
/// for Sentinel's 120-frame forensic ring and `session_summary.json`.
pub fn register_env_provider(cb: EnvContextProvider) {
    let _ = ENV_PROVIDER.set(cb);
}

/// Returns whether Augur Sentinel is currently enabled (`1` relaxed atomic load = `0.00 ms` OFF).
#[inline]
pub fn is_enabled() -> bool {
    if ENABLED_FAST.load(Ordering::Relaxed) {
        return true;
    }
    if REQUEST_MODE.load(Ordering::Relaxed) == REQ_UNSET && ENV_DEFAULT.get().is_none() {
        return parse_env_toggle();
    }
    false
}

fn user_wants_sentinel() -> bool {
    let env_on = parse_env_toggle();
    match REQUEST_MODE.load(Ordering::Acquire) {
        REQ_ON => true,
        REQ_OFF => false,
        _ => env_on,
    }
}

fn recompute_enabled_state(reason: &'static str) {
    let active = user_wants_sentinel() || INQUISITOR_AUTO_ARM.load(Ordering::Acquire);
    let was = ENABLED_FAST.swap(active, Ordering::AcqRel);
    if was && !active {
        flush_session_summary();
        gpu::release_resources();
        tracing::info!(
            reason,
            "sentinel: Augur Sentinel disabled (GPU ring released, summary flushed)"
        );
    } else if !was && active {
        tracing::info!(
            reason,
            "sentinel: Augur Sentinel armed (3-slot lagged ring + 120f black-box)"
        );
    }
}

/// Applies a live `ApplyTiming::Now` toggle from F1 -> Overlay or `settings.ini`.
/// `None` returns to default (`Off`, or `PEGASUS_SENTINEL` env override if set).
pub fn ask_enabled(enabled: Option<bool>) {
    let req = match enabled {
        Some(true) => REQ_ON,
        Some(false) => REQ_OFF,
        None => REQ_UNSET,
    };
    REQUEST_MODE.store(req, Ordering::Release);
    recompute_enabled_state("user_setting");
}

/// Arms or disarms Augur Sentinel automatically on behalf of Inquisitor Mode while
/// preserving the user's explicit `visual_sentinel` preference so turning Inquisitor
/// OFF restores the user's exact setting cleanly.
pub fn set_inquisitor_auto_arm(armed: bool) {
    INQUISITOR_AUTO_ARM.store(armed, Ordering::Release);
    recompute_enabled_state(if armed {
        "inquisitor_auto_arm"
    } else {
        "inquisitor_release"
    });
}

/// Human-readable status text for F1 -> Overlay footer.
pub fn status_text() -> String {
    if !is_enabled() {
        return String::from("Off (0 ms / 0 B VRAM)");
    }
    let prefix = if INQUISITOR_AUTO_ARM.load(Ordering::Relaxed) && !user_wants_sentinel() {
        "Armed (Inquisitor)"
    } else {
        "Armed"
    };
    let hits = TOTAL_HITS.load(Ordering::Relaxed);
    if hits == 0 {
        format!("{prefix} · 0 hits")
    } else {
        let tag = kind_tag_from_u8(LAST_HIT_KIND.load(Ordering::Relaxed));
        format!("{prefix} · {hits} hits [{tag}]")
    }
}

/// Returns the 1-line F2 HUD readout `(value, is_alert)` when Sentinel is ON, or `None`
/// immediately (`1` relaxed atomic load, zero allocation) when Sentinel is OFF.
pub(crate) fn hud_line() -> Option<(String, bool)> {
    if !is_enabled() {
        return None;
    }
    let hits = TOTAL_HITS.load(Ordering::Relaxed);
    if hits == 0 {
        Some((String::from("ARMED · 0 HITS"), false))
    } else {
        let tag = kind_tag_from_u8(LAST_HIT_KIND.load(Ordering::Relaxed));
        Some((format!("{hits} HITS [{tag}]"), true))
    }
}

fn kind_to_u8(kind: AnomalyKind) -> u8 {
    match kind {
        AnomalyKind::LightFlicker => 1,
        AnomalyKind::ExposureFlash => 2,
        AnomalyKind::ShadowMaskDrop => 3,
        AnomalyKind::NanInfPoison => 4,
        AnomalyKind::ObjectPopOut => 5,
        AnomalyKind::DrawError => 6,
    }
}

fn kind_tag_from_u8(raw: u8) -> &'static str {
    match raw {
        1 => "LIGHT_FLICKER",
        2 => "EXPOSURE_FLASH",
        3 => "SHADOW_MASK_DROP",
        4 => "NAN_INF_POISON",
        5 => "OBJECT_POP_OUT",
        6 => "DRAW_ERROR",
        _ => "NONE",
    }
}

// ---------------------------------------------------------------------------
// Hot-path recording hooks (strictly 1 relaxed atomic load when OFF!)
// ---------------------------------------------------------------------------

/// Records one compute shader dispatch hash (no-op when Sentinel is OFF).
#[inline]
pub(crate) fn note_compute_shader(shader_hash: &str) {
    if !is_enabled() {
        return;
    }
    FRAME_COMPUTE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    if let Some(bucket) = watched_shader_bucket(shader_hash) {
        FRAME_WATCHED_SHADERS[bucket].fetch_add(1, Ordering::Relaxed);
    }
}

/// Records one graphics mesh/draw shader hash (no-op when Sentinel is OFF).
#[inline]
pub(crate) fn note_graphics_draw(pixel_or_vertex_hash: Option<&str>) {
    if !is_enabled() {
        return;
    }
    FRAME_MESH_DRAWS.fetch_add(1, Ordering::Relaxed);
    if let Some(hash) = pixel_or_vertex_hash
        && let Some(bucket) = watched_shader_bucket(hash)
    {
        FRAME_WATCHED_SHADERS[bucket].fetch_add(1, Ordering::Relaxed);
    }
}

/// Records a dropped draw or dispatch (no-op when Sentinel is OFF).
#[inline]
pub(crate) fn note_draw_dropped() {
    if !is_enabled() {
        return;
    }
    FRAME_DRAWS_DROPPED.fetch_add(1, Ordering::Relaxed);
}

/// Records an `ExecuteIndirect` call (no-op when Sentinel is OFF).
#[inline]
pub(crate) fn note_indirect_exec() {
    if !is_enabled() {
        return;
    }
    FRAME_INDIRECT_EXECS.fetch_add(1, Ordering::Relaxed);
}

/// Records a null-clamped descriptor view (`bufview` / `title_limit`, no-op when OFF).
#[inline]
#[allow(dead_code)]
pub(crate) fn note_null_clamped_view() {
    if !is_enabled() {
        return;
    }
    FRAME_NULL_CLAMPED_VIEWS.fetch_add(1, Ordering::Relaxed);
}

/// Marks a live `ApplyTiming::Reset` / upscaler frame reset so detectors suppress
/// expected single-frame transitions across resets.
#[inline]
pub fn note_reset_marker() {
    if !is_enabled() {
        return;
    }
    FRAME_RESET_MARKER.store(true, Ordering::Release);
}

// ---------------------------------------------------------------------------
// GPU reduction tap entrypoints (zero cost when OFF)
// ---------------------------------------------------------------------------

/// Taps `pre_upscale_color` at upscaler dispatch time (`dlss` / `fsr` / `xess`).
#[inline]
pub(crate) fn tap_pre_upscale_color(cmd_list: &HostList, color: Option<&d3d12::ID3D12Resource>) {
    if !is_enabled() {
        return;
    }
    if let Some(tex) = color {
        gpu::record_pre_upscale(cmd_list, tex);
    }
}

/// Taps unpacked `local_shadow_mask` (`R8_UINT`) in `shadow_atlas`.
#[inline]
pub(crate) fn tap_local_shadow_mask(cmd_list: &HostList, atlas: &d3d12::ID3D12Resource) {
    if !is_enabled() {
        return;
    }
    gpu::record_local_shadow_mask(cmd_list, atlas);
}

/// Taps the final pre-UI world surface during Present (returns temporary GPU buffers to retire).
#[inline]
pub(crate) fn tap_post_upscale_world(
    host: &Host,
    cmd: &d3d12::ID3D12GraphicsCommandList,
    world_tex: &d3d12::ID3D12Resource,
    swap_fmt: dxgi::DXGI_FORMAT,
    src_state: Option<d3d12::D3D12_RESOURCE_STATES>,
    on_fg_present_queue: bool,
) -> Option<(d3d12::ID3D12Resource, d3d12::ID3D12Resource)> {
    if !is_enabled() {
        return None;
    }
    gpu::record_post_upscale_world(
        host,
        cmd,
        world_tex,
        swap_fmt,
        src_state,
        on_fg_present_queue,
    )
}

/// Releases Sentinel GPU ring resources ahead of swap-chain resize or teardown.
pub(crate) fn release_before_resize() {
    if is_enabled() {
        gpu::release_resources();
    }
}

// ---------------------------------------------------------------------------
// Per-frame completion & anomaly dispatch
// ---------------------------------------------------------------------------

/// Called once per presented frame (non-blocking, zero GPU stalls!) to snapshot CPU/engine
/// telemetry into the 120-frame ring, poll the 3-frame lagged GPU readback slot, and dispatch
/// any detected anomalies to the background writer thread.
pub(crate) fn on_frame_presented(host: &Host, frame_seq: u64) {
    if !is_enabled() {
        return;
    }
    let _inq_span = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SentinelReduce,
        "sentinel::on_frame_presented",
        frame_seq,
    );
    let now_ns = pegasus_core::warp_input::qpc_ns();
    let prev_ns = LAST_PRESENT_QPC_NS.swap(now_ns, Ordering::Relaxed);
    let frame_ms = if prev_ns != 0 && now_ns > prev_ns {
        ((now_ns - prev_ns) as f64 / 1_000_000.0).min(1000.0) as f32
    } else {
        16.667
    };
    let fps_est = if frame_ms > 0.01 {
        1000.0 / frame_ms
    } else {
        0.0
    };

    let mut watched = [0u32; 11];
    for (idx, cell) in FRAME_WATCHED_SHADERS.iter().enumerate() {
        watched[idx] = cell.swap(0, Ordering::Relaxed);
    }
    let mesh_draws = FRAME_MESH_DRAWS.swap(0, Ordering::Relaxed);
    let compute_dispatches = FRAME_COMPUTE_DISPATCHES.swap(0, Ordering::Relaxed);
    let draws_dropped = FRAME_DRAWS_DROPPED.swap(0, Ordering::Relaxed);
    let indirect_execs = FRAME_INDIRECT_EXECS.swap(0, Ordering::Relaxed);
    let null_clamped_views = FRAME_NULL_CLAMPED_VIEWS.swap(0, Ordering::Relaxed);
    let reset_marker = FRAME_RESET_MARKER.swap(false, Ordering::AcqRel);

    let mega_snap = crate::omnissiah_mega_indirect::cumulative_telemetry_snapshot();
    let prev_mega = PREV_MEGA_COLLAPSED.swap(mega_snap.mega_draws_collapsed, Ordering::Relaxed);
    let mega_delta = mega_snap.mega_draws_collapsed.saturating_sub(prev_mega) as u32;

    let hud_snap = crate::hud_telemetry::latest_latency_snapshot();
    let [rw, rh, ow, oh] = crate::dlss::last_sizes();
    let pres = crate::host::present_size();
    let output_dims = if ow > 0 && oh > 0 { [ow, oh] } else { pres };
    let render_dims = if rw > 0 && rh > 0 {
        [rw, rh]
    } else {
        output_dims
    };

    let cam_params = crate::dlss::latest_camera_params();
    let (cam_fov_y_deg, cam_aspect, cam_jitter) = match cam_params {
        Some(c) => (c.fov_y_rad.to_degrees(), c.aspect, [c.jitter_x, c.jitter_y]),
        None => (55.0, 16.0 / 9.0, [0.0, 0.0]),
    };
    let cam_motion = sample_camera_motion_for_frame(frame_seq);
    let (cam_yaw_deg, cam_pitch_deg) = (cam_motion.yaw_deg, cam_motion.pitch_deg);

    let warp_snap = crate::latewarp::status_snapshot();
    let (sa_backups, sa_unpacks, sa_restores) = crate::shadow_atlas::counters_snapshot();
    let (rt_batches, rt_dxr_builds, _rt_splits) = crate::pegasus_async::counters_snapshot();
    let sb_snap = crate::rt::superbatch_telemetry_snapshot();
    let omm_snap = crate::rt::omm_telemetry_snapshot();
    let (b_globals, b_noop, b_merged) = crate::barriers::zero_work_counters();
    let (vram_used_mb, vram_budget_mb) = host
        .video_memory_groups()
        .map_or((0, 0), |[local, _]| (local[1] >> 20, local[0] >> 20));
    let commit_used_mb = crate::host::commit_status().map_or(0, |c| c.committed >> 20);
    let stock_t = crate::mips::stock_telemetry();

    let (timecycle_overrides, non_default_settings) =
        ENV_PROVIDER.get().map_or_else(Default::default, |cb| cb());

    let fg_extra = crate::dlssfg::extra_frames();
    let fg_provider = crate::dlssfg::active_provider().map_or("off", |p| p.label());

    let rec = FrameRecord {
        frame_seq,
        qpc_ns: now_ns,
        frame_ms,
        fps_est,
        hud_stages_ms: hud_snap.stages_ms,
        draws_total: mesh_draws.saturating_add(compute_dispatches),
        draws_dropped,
        indirect_execs,
        mega_indirect_collapsed: mega_delta,
        mesh_draws,
        compute_dispatches,
        null_clamped_views,
        watched_shaders: watched,
        console_profile: crate::console::current().name(),
        render_dims,
        output_dims,
        upscaler_mode: format!("{:.2}x", crate::dlss::active_scale()),
        upscaler_model: crate::dlss::active_backend_label().to_owned(),
        rr_preset: if crate::dlss::ray_reconstruction_active() {
            String::from("on")
        } else {
            String::from("off")
        },
        fg_provider,
        fg_rate_x: if fg_extra > 0 { fg_extra + 1 } else { 1 },
        fg_pacing: crate::dlssfg::pacing_mode_label(),
        cam_fov_y_deg,
        cam_aspect,
        cam_jitter,
        cam_yaw_deg,
        cam_pitch_deg,
        cam_delta_deg: cam_motion.delta_deg,
        cam_speed_m_per_f: cam_motion.speed_m_per_f,
        warp_turn_latency_ms: warp_snap.turn_latency_ms,
        warp_delta_deg: warp_snap.last_delta_deg,
        warp_bypass: warp_snap.bypass.hud_tag(),
        timecycle_overrides,
        shadow_atlas_backups: sa_backups,
        shadow_atlas_unpacks: sa_unpacks,
        shadow_atlas_restores: sa_restores,
        async_rt_batches: rt_batches,
        async_rt_blas: rt_dxr_builds,
        async_rt_tlas: sb_snap.tlases_fused,
        omm_arrays_built: omm_snap.omm_arrays_built,
        barriers_pruned_globals: b_globals,
        barriers_pruned_noop: b_noop,
        barriers_merged_calls: b_merged,
        vram_used_mb,
        vram_budget_mb,
        commit_used_mb,
        kept_evictions: stock_t.evictions,
        pressure_state: crate::resident::pressure_label(),
        reset_marker,
        non_default_settings,
        gpu: detectors::GpuSummary::default(),
        stall_breakdown: (frame_ms > crate::stall_prof::SENTINEL_SPIKE_THRESHOLD_MS)
            .then(crate::stall_prof::last_frame_snapshot),
    };

    let lagged_gpu = gpu::rotate_and_poll_lagged(
        host,
        frame_seq,
        now_ns,
        cam_yaw_deg,
        cam_pitch_deg,
        reset_marker,
        sa_unpacks,
        sa_restores,
    );

    let (events, periodic_summary) = {
        let mut eng = engine().lock().unwrap_or_else(|p| p.into_inner());
        let mut evs = eng.ingest_cpu_frame(rec);
        if let Some(gpu_rb) = lagged_gpu {
            evs.extend(eng.evaluate_gpu_frame(gpu_rb));
        }
        let summary = if !evs.is_empty() || eng.summary.frames_watched.is_multiple_of(300) {
            Some(eng.summary.clone())
        } else {
            None
        };
        (evs, summary)
    };

    for ev in events {
        TOTAL_HITS.fetch_add(1, Ordering::Relaxed);
        LAST_HIT_KIND.store(kind_to_u8(ev.kind), Ordering::Relaxed);
        if ev.kind.is_high_severity_visual() {
            arm_rate_limited_evidence(ev.kind, ev.frame_seq, now_ns);
        }
        forward_anomaly_to_inquisitor(&ev);
        writer::send_nonblocking(writer::WriterMsg::Event(ev));
    }
    if let Some(sum) = periodic_summary {
        writer::send_nonblocking(writer::WriterMsg::Summary(sum));
    }
}

/// Forwards a verified (post-Sentinel-v2 FP-filter) anomaly into `pegasus_core::inquisitor`
/// so visual, CPU, GPU, and shader/PSO incidents unify inside `captures\inquisitor_<ts>\`.
pub(crate) fn forward_anomaly_to_inquisitor(ev: &AnomalyEvent) {
    use pegasus_core::inquisitor::{self, VisualAnomalyInput, VisualAnomalyKind};

    if !inquisitor::is_enabled() {
        return;
    }

    let kind = match ev.kind {
        AnomalyKind::LightFlicker => VisualAnomalyKind::LightFlicker,
        AnomalyKind::ExposureFlash => VisualAnomalyKind::ExposureFlash,
        AnomalyKind::ShadowMaskDrop => VisualAnomalyKind::ShadowDrop,
        AnomalyKind::NanInfPoison => VisualAnomalyKind::NanPoison,
        AnomalyKind::ObjectPopOut => VisualAnomalyKind::ObjectPopout,
        AnomalyKind::DrawError => VisualAnomalyKind::DrawError,
    };

    let region = if let Some((tx, ty)) = ev.tile_xy {
        let horiz = if tx < 10 {
            "left"
        } else if tx >= 22 {
            "right"
        } else {
            "center"
        };
        let vert = if ty < 6 {
            "top"
        } else if ty >= 12 {
            "bottom"
        } else {
            "mid"
        };
        format!("{vert}_{horiz}_tile({tx},{ty})")
    } else if let Some(bb) = ev.tile_bbox {
        format!("bbox({},{}-{},{})", bb[0], bb[1], bb[2], bb[3])
    } else {
        ev.stage.to_owned()
    };

    let mut suspect_shader_hashes: Vec<u64> = ev
        .culprit_shaders
        .iter()
        .filter_map(|(prefix, _, _, _)| u64::from_str_radix(prefix, 16).ok())
        .collect();
    if suspect_shader_hashes.is_empty()
        && let Some(last) = ev.recent_5_frames.last()
    {
        for (idx, &cnt) in last.watched_shaders.iter().enumerate() {
            if cnt > 0
                && let Ok(h) = u64::from_str_radix(detectors::WATCHED_SHADER_PREFIXES[idx], 16)
            {
                suspect_shader_hashes.push(h);
            }
        }
    }

    let suspect_pass_name = Some(match (ev.kind, ev.stage) {
        (AnomalyKind::ShadowMaskDrop, _) => String::from("ShadowAtlas_LocalMask"),
        (AnomalyKind::ObjectPopOut, "cpu_draw_split") => String::from("DrawSplit_Sawtooth"),
        (AnomalyKind::LightFlicker, "post_upscale") => String::from("PostUpscale_Composite"),
        (AnomalyKind::LightFlicker, "both") => String::from("PreAndPostUpscale_Lighting"),
        (_, s) => s.to_owned(),
    });

    inquisitor::record_visual_anomaly(VisualAnomalyInput {
        kind,
        frame_seq: ev.frame_seq,
        region,
        cluster_tiles: ev.cluster_tiles.max(1),
        pre_delta: ev.pre_delta,
        post_delta: ev.post_delta,
        suspect_shader_hashes,
        suspect_pass_name,
        camera_delta_deg: ev.camera_delta_deg,
        sustained_frames: ev.sustained_frames.max(1),
    });
}

fn arm_rate_limited_evidence(kind: AnomalyKind, frame_seq: u64, now_ns: u64) {
    let used = EVIDENCE_COUNT.load(Ordering::Relaxed);
    if used >= EVIDENCE_SESSION_CAP {
        return;
    }
    let last_ns = LAST_EVIDENCE_QPC_NS.load(Ordering::Relaxed);
    if last_ns != 0 && now_ns.saturating_sub(last_ns) < EVIDENCE_COOLDOWN_NS {
        return;
    }
    if LAST_EVIDENCE_QPC_NS
        .compare_exchange(last_ns, now_ns, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
    {
        PENDING_EVIDENCE_SEQ.store(frame_seq, Ordering::Relaxed);
        PENDING_EVIDENCE_KIND.store(kind_to_u8(kind), Ordering::Release);
    }
}

/// Returns `Some((evidence_idx, kind_label, anomaly_frame_seq))` if an auto-visual evidence
/// capture is armed for this Present frame (strictly rate-limited: max 1/4s, cap 25/session).
#[inline]
pub(crate) fn take_pending_evidence_capture() -> Option<(u32, &'static str, u64)> {
    if !is_enabled() {
        return None;
    }
    let raw = PENDING_EVIDENCE_KIND.swap(0, Ordering::AcqRel);
    if raw == 0 {
        return None;
    }
    let idx = EVIDENCE_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if idx > EVIDENCE_SESSION_CAP {
        return None;
    }
    Some((
        idx,
        kind_tag_from_u8(raw),
        PENDING_EVIDENCE_SEQ.load(Ordering::Relaxed),
    ))
}

/// Submits captured raw back-buffer bytes to the Sentinel background writer thread for
/// downscaled `1280x720` PNG + `frame_ring_30.json` serialization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn submit_visual_evidence(
    idx: u32,
    kind: &'static str,
    frame_seq: u64,
    format_id: u32,
    width: usize,
    height: usize,
    row_pitch: usize,
    raw_bytes: Vec<u8>,
) {
    let ring_30 = snapshot_last_n_frames(30);
    writer::send_nonblocking(writer::WriterMsg::VisualEvidence {
        idx,
        kind,
        frame_seq,
        format_id,
        width,
        height,
        row_pitch,
        raw_bytes,
        ring_30,
    });
}

/// Returns up to the latest `n` frames from Sentinel's rolling ring (used by F10 `state.json`
/// and `Shift+F10` `USER_MARKED_ANOMALY` dumps).
pub(crate) fn snapshot_last_n_frames(n: usize) -> Vec<FrameRecord> {
    let Some(lock) = ENGINE.get() else {
        return Vec::new();
    };
    let Ok(eng) = lock.try_lock() else {
        return Vec::new();
    };
    eng.ring.last_n(n)
}

/// Immediately queues a 30-frame ring dump tagged `tag` (called on `Shift+F10` even if
/// Sentinel's auto-threshold did not fire).
pub(crate) fn dump_marked_ring_30(tag: &str, frame_seq: u64) {
    let frames = snapshot_last_n_frames(30);
    if frames.is_empty() {
        return;
    }
    writer::send_nonblocking(writer::WriterMsg::RingDump {
        filename: format!("marked_{tag}_f{frame_seq}_ring30.json"),
        tag: tag.to_owned(),
        frames,
    });
}

/// Writes the current `session_summary.json` cleanly on shutdown or toggle-off.
pub fn flush_session_summary() {
    let Some(lock) = ENGINE.get() else {
        return;
    };
    let Ok(eng) = lock.try_lock() else {
        return;
    };
    if eng.summary.frames_watched == 0 {
        return;
    }
    let dir = writer::ensure_session_dir();
    let json = eng.summary.to_json();
    let _ = writer::write_atomic(&dir.join("session_summary.json"), json.as_bytes());
}

/// Atomically flushes the full 120-frame rolling ring + settings + anomaly summary to
/// `captures\sentinel_<stamp>\CRASH_BLACKBOX.json`. Safe to call from D3D12 device-removal
/// (`host/removal.rs`) or panic / SEH crash handlers (`pegasus-loader/src/crash.rs`) without
/// risking deadlocks (`try_lock` only!).
pub fn flush_crash_blackbox(reason: &str) {
    let Some(lock) = ENGINE.get() else {
        return;
    };
    let Ok(eng) = lock.try_lock() else {
        return;
    };
    if eng.ring.len() == 0 && eng.summary.frames_watched == 0 {
        return;
    }
    let frames = eng.ring.chronological();
    let json = writer::format_crash_blackbox_json(reason, &eng.summary, &frames);
    let dir = writer::ensure_session_dir();
    let path = dir.join("CRASH_BLACKBOX.json");
    if writer::write_atomic(&path, json.as_bytes()).is_ok() {
        tracing::error!(
            path = %path.display(),
            frames = frames.len(),
            reason,
            "sentinel: flushed CRASH_BLACKBOX.json"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use detectors::{
        COLOR_TILE_COUNT, COLOR_TILES_X, DetectorEngine, GpuFrameReadback, MASK_TILE_COUNT,
        TileStats, WATCHED_SHADER_PREFIXES,
    };

    fn uniform_color_tiles(luma: f32, white_frac: f32) -> Vec<TileStats> {
        vec![
            TileStats {
                mean_luma: luma,
                max_luma: luma,
                clipped_white_frac: white_frac,
                dark_frac: if luma < 0.02 { 1.0 } else { 0.0 },
                nan_inf_count: 0,
                mean_r: luma,
                mean_g: luma,
                mean_b: luma,
            };
            COLOR_TILE_COUNT
        ]
    }

    fn uniform_mask_tiles(mean_val: f32, nonzero_frac: f32) -> Vec<TileStats> {
        vec![
            TileStats {
                mean_luma: mean_val,
                max_luma: mean_val,
                clipped_white_frac: nonzero_frac,
                dark_frac: 1.0 - nonzero_frac,
                nan_inf_count: 0,
                mean_r: 0.0,
                mean_g: 0.0,
                mean_b: 0.0,
            };
            MASK_TILE_COUNT
        ]
    }

    #[test]
    fn default_off_incurs_zero_cost_and_hud_is_none() {
        let _inq_guard = crate::inquisitor_bridge::INQUISITOR_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Default request state is OFF unless PEGASUS_SENTINEL env var is set.
        set_inquisitor_auto_arm(false);
        ask_enabled(Some(false));
        assert!(!is_enabled());
        assert!(hud_line().is_none());
        assert!(status_text().starts_with("Off"));
    }

    #[test]
    fn embedded_sentinel_sm66_dxil_and_cs51_fallback_both_valid() {
        assert!(gpu::SENTINEL_REDUCE_DXIL.len() > 512);
        assert_eq!(&gpu::SENTINEL_REDUCE_DXIL[0..4], b"DXBC");
        let cs51 = crate::host::compile(
            gpu::SENTINEL_REDUCE_HLSL,
            windows::core::s!("cs_sentinel_reduce"),
            windows::core::s!("cs_5_1"),
        )
        .expect("shaders/sentinel_reduce.hlsl must compile cleanly under cs_5_1 fallback");
        assert!(cs51.len() > 256);
    }

    #[test]
    fn detects_light_flicker_lambda_and_v_stages_and_rejects_fast_camera_pan() {
        let mut eng = DetectorEngine::new();
        let make_rb = |seq: u64, yaw: f32, pre_val: f32, post_val: f32| {
            let mut pre = uniform_color_tiles(0.20, 0.0);
            let mut post = uniform_color_tiles(0.20, 0.0);
            pre[4 * COLOR_TILES_X + 7].mean_luma = pre_val;
            post[4 * COLOR_TILES_X + 7].mean_luma = post_val;
            GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: yaw,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 10,
                shadow_restores: 10,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            }
        };

        // 1. Pre-upscale AND post-upscale Lambda strobe on steady camera -> stage="both".
        assert!(
            eng.evaluate_gpu_frame(make_rb(1, 10.0, 0.20, 0.20))
                .is_empty()
        );
        assert!(
            eng.evaluate_gpu_frame(make_rb(2, 10.2, 0.65, 0.62))
                .is_empty()
        );
        let evs = eng.evaluate_gpu_frame(make_rb(3, 10.3, 0.21, 0.20));
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].kind, AnomalyKind::LightFlicker);
        assert_eq!(evs[0].stage, "both");
        assert_eq!(evs[0].tile_xy, Some((7, 4)));

        // 2. Coherent multi-tile post-upscale-only V-shape drop (cluster >= 3) -> stage="post_upscale".
        let make_rb_cluster = |seq: u64, yaw: f32, pre_val: f32, post_val: f32, tiles: usize| {
            let mut pre = uniform_color_tiles(0.20, 0.0);
            let mut post = uniform_color_tiles(0.20, 0.0);
            for dx in 0..tiles {
                pre[4 * COLOR_TILES_X + 7 + dx].mean_luma = pre_val;
                post[4 * COLOR_TILES_X + 7 + dx].mean_luma = post_val;
            }
            GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: yaw,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 10,
                shadow_restores: 10,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            }
        };
        let mut eng2 = DetectorEngine::new();
        assert!(
            eng2.evaluate_gpu_frame(make_rb_cluster(10, 0.0, 0.50, 0.50, 3))
                .is_empty()
        );
        assert!(
            eng2.evaluate_gpu_frame(make_rb_cluster(11, 0.1, 0.50, 0.05, 3))
                .is_empty()
        );
        let evs2 = eng2.evaluate_gpu_frame(make_rb_cluster(12, 0.2, 0.50, 0.49, 3));
        assert_eq!(evs2.len(), 1);
        assert_eq!(evs2[0].kind, AnomalyKind::LightFlicker);
        assert_eq!(evs2[0].stage, "post_upscale");
        assert_eq!(evs2[0].cluster_tiles, 3);

        // 3. Fast camera pan (>1.5 deg/frame) MUST suppress LIGHT_FLICKER false positives!
        let mut eng3 = DetectorEngine::new();
        assert!(
            eng3.evaluate_gpu_frame(make_rb(20, 0.0, 0.20, 0.20))
                .is_empty()
        );
        assert!(
            eng3.evaluate_gpu_frame(make_rb(21, 4.0, 0.85, 0.85))
                .is_empty()
        );
        let evs3 = eng3.evaluate_gpu_frame(make_rb(22, 8.0, 0.20, 0.20));
        assert!(
            evs3.iter().all(|e| e.kind != AnomalyKind::LightFlicker),
            "fast camera pan must not false-positive LIGHT_FLICKER: {evs3:?}"
        );
    }

    #[test]
    fn detects_exposure_flash_shadow_mask_drop_and_nan_inf_poison() {
        let mut eng = DetectorEngine::new();
        let base = GpuFrameReadback {
            frame_seq: 1,
            qpc_ns: 1_000_000,
            cam_yaw_deg: 0.0,
            cam_pitch_deg: 0.0,
            reset_marker: false,
            shadow_unpacks: 5,
            shadow_restores: 5,
            pre_tiles: Some(uniform_color_tiles(0.25, 0.02)),
            post_tiles: Some(uniform_color_tiles(0.25, 0.02)),
            mask_tiles: Some(uniform_mask_tiles(0.75, 0.85)),
        };
        assert!(eng.evaluate_gpu_frame(base).is_empty());

        let mut poisoned_pre = uniform_color_tiles(0.25, 0.02);
        poisoned_pre[2 * COLOR_TILES_X + 5].nan_inf_count = 17;
        let mut flashed_post = uniform_color_tiles(0.85, 0.45);
        flashed_post[0].clipped_white_frac = 0.90;
        let hit = GpuFrameReadback {
            frame_seq: 2,
            qpc_ns: 17_000_000,
            cam_yaw_deg: 0.2,
            cam_pitch_deg: 0.0,
            reset_marker: false,
            shadow_unpacks: 6,
            shadow_restores: 5,
            pre_tiles: Some(poisoned_pre),
            post_tiles: Some(flashed_post),
            mask_tiles: Some(uniform_mask_tiles(0.30, 0.40)),
        };
        let evs = eng.evaluate_gpu_frame(hit);
        let kinds: Vec<AnomalyKind> = evs.iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&AnomalyKind::NanInfPoison));
        assert!(kinds.contains(&AnomalyKind::ExposureFlash));
        assert!(kinds.contains(&AnomalyKind::ShadowMaskDrop));
        let nan_ev = evs
            .iter()
            .find(|e| e.kind == AnomalyKind::NanInfPoison)
            .unwrap();
        assert_eq!(nan_ev.nan_pixel_count, 17);
        assert_eq!(nan_ev.tile_bbox, Some([5, 2, 5, 2]));
    }

    #[test]
    fn detects_object_pop_out_and_draw_error_and_wraps_120_frame_ring_for_crash_blackbox() {
        let mut eng = DetectorEngine::new();
        for seq in 1..=135u64 {
            let mut rec = FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                frame_ms: if seq == 50 { 42.5 } else { 16.0 },
                fps_est: 62.5,
                draws_total: 4000,
                ..FrameRecord::default()
            };
            rec.watched_shaders[0] = 20; // b1eb5db3
            // Frame 120: b1eb5db3 drops from 20 -> 4 (>25% drop) then recovers on 121 -> OBJECT_POP_OUT!
            if seq == 120 {
                rec.watched_shaders[0] = 4;
                rec.draws_total = 2400;
            }
            if seq == 125 {
                rec.draws_dropped = 3;
            }
            let evs = eng.ingest_cpu_frame(rec);
            if seq == 121 {
                let pop = evs
                    .iter()
                    .find(|e| e.kind == AnomalyKind::ObjectPopOut)
                    .expect("OBJECT_POP_OUT must fire on frame 121 recovery");
                assert!(
                    pop.culprit_shaders
                        .iter()
                        .any(|(s, before, during, after)| s == WATCHED_SHADER_PREFIXES[0]
                            && *before == 20
                            && *during == 4
                            && *after == 20)
                );
                // JSONL lines MUST be strictly single-line valid compact JSON.
                let jsonl = pop.to_jsonl();
                assert!(
                    !jsonl.contains('\n'),
                    "events.jsonl entry must be single-line: {jsonl}"
                );
                assert!(jsonl.contains("\"kind\":\"OBJECT_POP_OUT\""));
            }
            if seq == 125 {
                assert!(evs.iter().any(|e| e.kind == AnomalyKind::DrawError));
            }
        }

        // Ring capped strictly at 120 frames (frames 16..=135 in chronological order).
        assert_eq!(eng.ring.len(), 120);
        let chron = eng.ring.chronological();
        assert_eq!(chron.first().unwrap().frame_seq, 16);
        assert_eq!(chron.last().unwrap().frame_seq, 135);

        // Verify CRASH_BLACKBOX.json and session_summary.json serialization are clean & complete.
        let blackbox =
            writer::format_crash_blackbox_json("0x887A0006 GPU hang", &eng.summary, &chron);
        assert!(blackbox.contains("\"schema\": \"pegasus_sentinel_crash_blackbox_v1\""));
        assert!(blackbox.contains("\"reason\": \"0x887A0006 GPU hang\""));
        assert!(blackbox.contains("\"OBJECT_POP_OUT\": 1"));
        assert!(blackbox.contains("\"DRAW_ERROR\": 1"));

        let summary_json = eng.summary.to_json();
        assert!(summary_json.contains("\"frames_watched\": 135"));
        assert!(summary_json.contains("\"b1eb5db3\""));
        assert!(summary_json.contains("42.50"));
    }

    #[test]
    fn suppresses_menu_loading_hdr_specular_glint_and_pipelined_draw_beats() {
        let mut eng = DetectorEngine::new();

        // 1. Loading-screen / 2D-menu frames (`draws < 500`, `pre_tiles = None`) must not
        //    fire OBJECT_POP_OUT, LIGHT_FLICKER, or fade-in EXPOSURE_FLASH.
        for (seq, draws) in [(1, 44), (2, 4), (3, 41), (4, 14), (5, 16000)] {
            let rec = FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                frame_ms: if seq == 5 { 1000.0 } else { 1.5 },
                fps_est: 60.0,
                draws_total: draws,
                ..FrameRecord::default()
            };
            assert!(
                eng.ingest_cpu_frame(rec).is_empty(),
                "loading/menu frame {seq} must not fire OBJECT_POP_OUT"
            );
            let mut post = uniform_color_tiles(
                if seq == 5 { 0.70 } else { 0.12 },
                if seq == 5 { 0.50 } else { 0.0 },
            );
            if seq == 2 {
                post[17 * COLOR_TILES_X + 30].mean_luma = 0.0; // loading spinner
            }
            let rb = GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: 0.0,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 0,
                shadow_restores: 0,
                pre_tiles: (seq == 5).then(|| uniform_color_tiles(9.5, 0.8)),
                post_tiles: Some(post),
                mask_tiles: None,
            };
            assert!(
                eng.evaluate_gpu_frame(rb).is_empty(),
                "loading spinner / first-frame fade-in at {seq} must not false-positive"
            );
        }

        // 2. Linear-HDR pre-upscale sunlit ocean ripple (10 -> 33 -> 10) and single-tile
        //    swaying palm leaf (1.5 -> 2.8 -> 1.5) with calm post_upscale must stay silent.
        let mut eng_hdr = DetectorEngine::new();
        for (seq, ocean, leaf) in [(10, 10.0, 1.5), (11, 33.0, 2.8), (12, 10.1, 1.52)] {
            let mut pre = uniform_color_tiles(2.0, 0.4);
            pre[17 * COLOR_TILES_X + 9].mean_luma = ocean;
            pre[6 * COLOR_TILES_X + 6].mean_luma = leaf;
            let rb = GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: 0.0,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 0,
                shadow_restores: 0,
                pre_tiles: Some(pre),
                post_tiles: Some(uniform_color_tiles(0.35, 0.02)),
                mask_tiles: None,
            };
            assert!(
                eng_hdr.evaluate_gpu_frame(rb).is_empty(),
                "linear-HDR specular glint / 1-tile leaf edge at {seq} must not false-positive"
            );
        }

        // 3. Pipelined worker boundary draw conservation beat (17750 -> 12706 -> 15230)
        //    must stay silent while a real 3D pop-out (15230 -> 10000 -> 15230) still fires.
        let mut eng_pop = DetectorEngine::new();
        for (seq, draws) in [(1, 15230), (2, 17750), (3, 12706), (4, 15230)] {
            let rec = FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                frame_ms: 19.5,
                fps_est: 51.0,
                draws_total: draws,
                ..FrameRecord::default()
            };
            assert!(
                eng_pop.ingest_cpu_frame(rec).is_empty(),
                "zero-sum worker boundary shift at {seq} must not false-positive"
            );
        }
        assert!(
            eng_pop
                .ingest_cpu_frame(FrameRecord {
                    frame_seq: 5,
                    qpc_ns: 80_000_000,
                    frame_ms: 19.5,
                    fps_est: 51.0,
                    draws_total: 10000,
                    ..FrameRecord::default()
                })
                .is_empty()
        );
        let real_pop = eng_pop.ingest_cpu_frame(FrameRecord {
            frame_seq: 6,
            qpc_ns: 96_000_000,
            frame_ms: 19.5,
            fps_est: 51.0,
            draws_total: 15230,
            ..FrameRecord::default()
        });
        assert!(
            real_pop.iter().any(|e| e.kind == AnomalyKind::ObjectPopOut),
            "genuine 3D draw pop-out must still fire OBJECT_POP_OUT"
        );
    }

    #[test]
    fn sentinel_v2_rejects_single_tile_dlss_rr_glint_and_catches_severe_hitch_draw_split_into_inquisitor()
     {
        use pegasus_core::inquisitor::{self, IncidentCategory, SceneState};
        let _inq_guard = crate::inquisitor_bridge::INQUISITOR_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // 1. Single-tile (cluster=1) post-upscale DLSS-RR specular glint under driving
        //    camera motion MUST produce 0 alerts (eliminating the 1,333-hit spam).
        let mut eng = DetectorEngine::new();
        let make_glint = |seq: u64, yaw: f32, post_val: f32| {
            let pre = uniform_color_tiles(0.30, 0.0);
            let mut post = uniform_color_tiles(0.30, 0.0);
            post[5 * COLOR_TILES_X + 12].mean_luma = post_val;
            GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: yaw,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 4,
                shadow_restores: 4,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            }
        };
        assert!(eng.evaluate_gpu_frame(make_glint(1, 1.0, 0.30)).is_empty());
        assert!(eng.evaluate_gpu_frame(make_glint(2, 1.6, 0.92)).is_empty());
        let glint_evs = eng.evaluate_gpu_frame(make_glint(3, 2.2, 0.31));
        assert!(
            glint_evs.is_empty(),
            "single-tile post_upscale DLSS-RR specular glint MUST produce 0 alerts: {glint_evs:?}"
        );

        // 2. Real multi-tile (cluster=4) post-upscale flicker + pre_upscale flicker MUST fire.
        let make_multi = |seq: u64, yaw: f32, pre_val: f32, post_val: f32| {
            let mut pre = uniform_color_tiles(0.25, 0.0);
            let mut post = uniform_color_tiles(0.25, 0.0);
            for dx in 0..4 {
                pre[6 * COLOR_TILES_X + 10 + dx].mean_luma = pre_val;
                post[6 * COLOR_TILES_X + 10 + dx].mean_luma = post_val;
            }
            GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: yaw,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 4,
                shadow_restores: 4,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            }
        };
        let mut eng_multi = DetectorEngine::new();
        assert!(
            eng_multi
                .evaluate_gpu_frame(make_multi(10, 0.0, 0.25, 0.25))
                .is_empty()
        );
        assert!(
            eng_multi
                .evaluate_gpu_frame(make_multi(11, 0.4, 0.78, 0.75))
                .is_empty()
        );
        let multi_evs = eng_multi.evaluate_gpu_frame(make_multi(12, 0.8, 0.26, 0.25));
        assert_eq!(multi_evs.len(), 1);
        assert_eq!(multi_evs[0].kind, AnomalyKind::LightFlicker);
        assert_eq!(multi_evs[0].cluster_tiles, 4);

        // 3. Severe gameplay hitch (>250 ms blind spot removed!) AND `316 -> 17,104`
        //    draw-split collapse -> double-draw recovery MUST be caught and forwarded to Inquisitor!
        let mut eng_split = DetectorEngine::new();
        assert!(
            eng_split
                .ingest_cpu_frame(FrameRecord {
                    frame_seq: 100,
                    qpc_ns: 1_600_000_000,
                    frame_ms: 16.5,
                    fps_est: 60.6,
                    draws_total: 8500,
                    ..FrameRecord::default()
                })
                .is_empty()
        );
        assert!(
            eng_split
                .ingest_cpu_frame(FrameRecord {
                    frame_seq: 101,
                    qpc_ns: 1_940_000_000,
                    frame_ms: 340.0, // > 250 ms severe hitch!
                    fps_est: 2.9,
                    draws_total: 316,
                    ..FrameRecord::default()
                })
                .is_empty()
        );
        let split_evs = eng_split.ingest_cpu_frame(FrameRecord {
            frame_seq: 102,
            qpc_ns: 1_965_000_000,
            frame_ms: 25.0,
            fps_est: 40.0,
            draws_total: 17104,
            ..FrameRecord::default()
        });
        let split_ev = split_evs
            .iter()
            .find(|e| e.kind == AnomalyKind::ObjectPopOut)
            .expect("316 -> 17,104 draw split across >250ms hitch MUST be caught!");
        assert_eq!(split_ev.stage, "cpu_draw_split");

        // Also confirm GPU anomaly on a >250 ms gameplay frame is NOT dropped by MAX_STEADY_FRAME_MS.
        let mut eng_hitch_gpu = DetectorEngine::new();
        for (seq, dt) in [(200, 16.6), (201, 320.0)] {
            let _ = eng_hitch_gpu.ingest_cpu_frame(FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 20_000_000,
                frame_ms: dt,
                fps_est: 1000.0 / dt,
                draws_total: 4200,
                ..FrameRecord::default()
            });
        }
        assert!(
            eng_hitch_gpu
                .evaluate_gpu_frame(GpuFrameReadback {
                    frame_seq: 200,
                    qpc_ns: 4_000_000_000,
                    cam_yaw_deg: 0.0,
                    cam_pitch_deg: 0.0,
                    reset_marker: false,
                    shadow_unpacks: 5,
                    shadow_restores: 5,
                    pre_tiles: Some(uniform_color_tiles(0.25, 0.02)),
                    post_tiles: Some(uniform_color_tiles(0.25, 0.02)),
                    mask_tiles: Some(uniform_mask_tiles(0.80, 0.90)),
                })
                .is_empty()
        );
        let hitch_gpu_evs = eng_hitch_gpu.evaluate_gpu_frame(GpuFrameReadback {
            frame_seq: 201,
            qpc_ns: 4_320_000_000,
            cam_yaw_deg: 0.2,
            cam_pitch_deg: 0.0,
            reset_marker: false,
            shadow_unpacks: 5,
            shadow_restores: 5,
            pre_tiles: Some(uniform_color_tiles(0.25, 0.02)),
            post_tiles: Some(uniform_color_tiles(0.25, 0.02)),
            mask_tiles: Some(uniform_mask_tiles(0.20, 0.30)),
        });
        assert!(
            hitch_gpu_evs
                .iter()
                .any(|e| e.kind == AnomalyKind::ShadowMaskDrop),
            "GPU anomaly on >250ms gameplay hitch frame MUST NOT be silently dropped"
        );

        // 4. Verify forwarding into Inquisitor creates unified VisualAnomaly incidents.
        let dir = std::env::temp_dir().join(format!(
            "pegasus-sentinel-v2-inquisitor-fwd-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        inquisitor::set_scene_state(SceneState::Gameplay);
        inquisitor::set_window_focused(true);
        inquisitor::set_enabled(true, Some(dir.clone()));

        forward_anomaly_to_inquisitor(&multi_evs[0]);
        forward_anomaly_to_inquisitor(split_ev);
        inquisitor::flush_reports();

        let rows = inquisitor::current_summary_rows();
        assert!(
            rows.iter()
                .any(|r| r.category == IncidentCategory::VisualAnomaly
                    && r.primary_culprit.contains("LIGHT_FLICKER")),
            "verified multi-tile flicker must forward to Inquisitor: {rows:?}"
        );
        assert!(
            rows.iter()
                .any(|r| r.category == IncidentCategory::VisualAnomaly
                    && r.primary_culprit.contains("OBJECT_POPOUT")),
            "verified 316 -> 17,104 draw split must forward to Inquisitor: {rows:?}"
        );

        // 5. Verify auto-arm restores user Sentinel preference cleanly.
        ask_enabled(Some(false));
        assert!(!is_enabled());
        set_inquisitor_auto_arm(true);
        assert!(is_enabled());
        assert!(status_text().contains("Inquisitor"));
        set_inquisitor_auto_arm(false);
        assert!(!is_enabled());
        ask_enabled(Some(true));
        set_inquisitor_auto_arm(true);
        set_inquisitor_auto_arm(false);
        assert!(
            is_enabled(),
            "explicit user Sentinel ON must survive Inquisitor OFF"
        );
        ask_enabled(Some(false));

        inquisitor::shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn view_basis_camera_motion_works_without_warpforge_and_filters_fast_drive_glints() {
        let build_w2v = |yaw_deg: f64, origin: [f64; 3]| -> [f32; 16] {
            let rad = yaw_deg.to_radians();
            let (s, c) = rad.sin_cos();
            // Orthonormal basis rotating around world-up Z (RAGE convention):
            // right = (c, -s, 0), up = (0, 0, 1), neg_fwd = (s, c, 0)
            let rx = [c, -s, 0.0];
            let uy = [0.0, 0.0, 1.0];
            let bz = [s, c, 0.0];
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            [
                rx[0] as f32,
                uy[0] as f32,
                bz[0] as f32,
                0.0,
                rx[1] as f32,
                uy[1] as f32,
                bz[1] as f32,
                0.0,
                rx[2] as f32,
                uy[2] as f32,
                bz[2] as f32,
                0.0,
                (-dot(origin, rx)) as f32,
                (-dot(origin, uy)) as f32,
                (-dot(origin, bz)) as f32,
                1.0,
            ]
        };

        let make_cam =
            |cam_seq: u64, yaw_deg: f64, origin: [f64; 3]| crate::dlss::CameraFrameParams {
                fov_y_rad: 1.0,
                aspect: 16.0 / 9.0,
                near_plane: 0.1,
                far_plane: 1000.0,
                jitter_x: 0.0,
                jitter_y: 0.0,
                render_w: 2560,
                render_h: 1440,
                output_w: 3840,
                output_h: 2160,
                depth_inverted: true,
                frame_seq: cam_seq,
                world_to_view: build_w2v(yaw_deg, origin),
                view_to_clip: IDENTITY_MAT4,
            };

        // 1. Verify CameraMotionTracker extracts exact rotation + world translation speed
        //    with `pose_opt = None` (WarpForge OFF!).
        let mut tracker = CameraMotionTracker::new();
        let m0 = tracker.update(10, Some(make_cam(1, 0.0, [100.0, 200.0, 10.0])), None);
        assert_eq!(m0.delta_deg, 0.0);
        assert_eq!(m0.speed_m_per_f, 0.0);

        // Straight highway drive: 0.65 m/frame translation (~117 km/h @ 50 FPS), 0.1 deg yaw drift.
        let m1 = tracker.update(11, Some(make_cam(2, 0.1, [100.0, 200.65, 10.0])), None);
        assert!(
            (m1.delta_deg - 0.1).abs() < 0.02,
            "expected ~0.1 deg rotation, got {}",
            m1.delta_deg
        );
        assert!(
            (m1.speed_m_per_f - 0.65).abs() < 0.02,
            "expected ~0.65 m/frame translation speed, got {}",
            m1.speed_m_per_f
        );

        // Fast turn while driving: +3.5 deg rotation in 1 frame.
        let m2 = tracker.update(12, Some(make_cam(3, 3.6, [100.2, 201.25, 10.0])), None);
        assert!(
            (m2.delta_deg - 3.5).abs() < 0.05,
            "expected ~3.5 deg rotation with WarpForge OFF, got {}",
            m2.delta_deg
        );
        assert!(
            m2.yaw_deg.abs() > 3.0,
            "accumulated yaw_deg must track rotation"
        );

        // Deduplication on identical present_frame returns exact same sample.
        assert_eq!(
            tracker.update(12, Some(make_cam(3, 3.6, [100.2, 201.25, 10.0])), None),
            m2
        );

        // 2. Fast highway driving (`speed = 0.65 m/frame`, straight road `yaw_delta = 0.05 deg`):
        //    single-frame 1-2 tile pre+post highway streetlight pass-by glint MUST be suppressed!
        let mut eng = DetectorEngine::new();
        for (seq, luma) in [(100u64, 0.20f32), (101, 0.75), (102, 0.21)] {
            let _ = eng.ingest_cpu_frame(FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 20_000_000,
                frame_ms: 20.0,
                fps_est: 50.0,
                draws_total: 11_000,
                cam_delta_deg: 0.05,
                cam_speed_m_per_f: 0.65,
                ..FrameRecord::default()
            });
            let mut pre = uniform_color_tiles(0.20, 0.0);
            let mut post = uniform_color_tiles(0.20, 0.0);
            // 2-tile highway specular pass-by glint on frame 101.
            pre[13 * COLOR_TILES_X + 13].mean_luma = luma;
            pre[13 * COLOR_TILES_X + 14].mean_luma = luma;
            post[13 * COLOR_TILES_X + 13].mean_luma = luma;
            post[13 * COLOR_TILES_X + 14].mean_luma = luma;
            let evs = eng.evaluate_gpu_frame(GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 20_000_000,
                cam_yaw_deg: (seq - 100) as f32 * 0.05,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 5,
                shadow_restores: 5,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            });
            assert!(
                evs.is_empty(),
                "1-2 tile highway pass-by glint during fast drive MUST be suppressed: {evs:?}"
            );
        }

        // 3. Real multi-tile (4-tile) strobe during fast driving MUST STILL be caught!
        let mut eng_real = DetectorEngine::new();
        for (seq, luma) in [(200u64, 0.20f32), (201, 0.80), (202, 0.21)] {
            let _ = eng_real.ingest_cpu_frame(FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 20_000_000,
                frame_ms: 20.0,
                fps_est: 50.0,
                draws_total: 11_000,
                cam_delta_deg: 0.1,
                cam_speed_m_per_f: 0.65,
                ..FrameRecord::default()
            });
            let mut pre = uniform_color_tiles(0.20, 0.0);
            let mut post = uniform_color_tiles(0.20, 0.0);
            for dx in 0..4 {
                pre[8 * COLOR_TILES_X + 10 + dx].mean_luma = luma;
                post[8 * COLOR_TILES_X + 10 + dx].mean_luma = luma;
            }
            let evs = eng_real.evaluate_gpu_frame(GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 20_000_000,
                cam_yaw_deg: (seq - 200) as f32 * 0.1,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 5,
                shadow_restores: 5,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            });
            if seq == 202 {
                assert_eq!(evs.len(), 1, "real 4-tile strobe during driving must fire");
                assert_eq!(evs[0].kind, AnomalyKind::LightFlicker);
                assert_eq!(evs[0].cluster_tiles, 4);
                assert!((evs[0].cam_speed_m_per_f - 0.65).abs() < 0.01);
            } else {
                assert!(evs.is_empty());
            }
        }

        // 4. Static-camera 1-tile pre+post flicker (`speed = 0.0`) MUST STILL be caught!
        let mut eng_static = DetectorEngine::new();
        for (seq, luma) in [(300u64, 0.20f32), (301, 0.78), (302, 0.21)] {
            let _ = eng_static.ingest_cpu_frame(FrameRecord {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                frame_ms: 16.0,
                fps_est: 62.5,
                draws_total: 11_000,
                cam_delta_deg: 0.0,
                cam_speed_m_per_f: 0.0,
                ..FrameRecord::default()
            });
            let mut pre = uniform_color_tiles(0.20, 0.0);
            let mut post = uniform_color_tiles(0.20, 0.0);
            pre[6 * COLOR_TILES_X + 6].mean_luma = luma;
            post[6 * COLOR_TILES_X + 6].mean_luma = luma;
            let evs = eng_static.evaluate_gpu_frame(GpuFrameReadback {
                frame_seq: seq,
                qpc_ns: seq * 16_000_000,
                cam_yaw_deg: 0.0,
                cam_pitch_deg: 0.0,
                reset_marker: false,
                shadow_unpacks: 5,
                shadow_restores: 5,
                pre_tiles: Some(pre),
                post_tiles: Some(post),
                mask_tiles: Some(uniform_mask_tiles(0.7, 0.8)),
            });
            if seq == 302 {
                assert_eq!(evs.len(), 1, "static-camera 1-tile flicker must fire");
                assert_eq!(evs[0].kind, AnomalyKind::LightFlicker);
            } else {
                assert!(evs.is_empty());
            }
        }
    }

    #[test]
    fn frame_ring_zero_clone_iterators_and_last_n_handle_partial_full_and_wrapped_states() {
        use detectors::{FRAME_RING_CAP, FrameRing};

        let mut ring = FrameRing::new();
        assert_eq!(ring.len(), 0);
        assert_eq!(ring.iter_chronological().count(), 0);
        assert_eq!(ring.iter_last_n(5).count(), 0);
        assert!(ring.last_n(5).is_empty());

        let make_rec = |seq: u64| FrameRecord {
            frame_seq: seq,
            qpc_ns: seq * 16_000_000,
            frame_ms: 16.0,
            fps_est: 62.5,
            draws_total: 4000,
            ..FrameRecord::default()
        };

        // Check empty -> partial -> exact-full -> wrapped across multiple wrap offsets.
        for total in 1..=(FRAME_RING_CAP as u64 + 125) {
            ring.push(make_rec(total));
            if matches!(
                total,
                1 | 2 | 5 | 6 | 10 | 119 | 120 | 121 | 122 | 125 | 238 | 239 | 240 | 245
            ) {
                let expected_len = (total as usize).min(FRAME_RING_CAP);
                let first_seq = total - expected_len as u64 + 1;
                let expected_all: Vec<u64> = (first_seq..=total).collect();

                let fwd: Vec<u64> = ring.iter_chronological().map(|r| r.frame_seq).collect();
                assert_eq!(
                    fwd, expected_all,
                    "iter_chronological fwd mismatch at total={total}"
                );

                let rev: Vec<u64> = ring
                    .iter_chronological()
                    .rev()
                    .map(|r| r.frame_seq)
                    .collect();
                let expected_rev: Vec<u64> = expected_all.iter().copied().rev().collect();
                assert_eq!(
                    rev, expected_rev,
                    "iter_chronological rev mismatch at total={total}"
                );

                for n in [0usize, 1, 2, 5, 6, 30, 119, 120, 200] {
                    let take = expected_len.min(n);
                    let exp_slice = &expected_all[expected_len - take..];

                    let iter_fwd: Vec<u64> = ring.iter_last_n(n).map(|r| r.frame_seq).collect();
                    assert_eq!(
                        iter_fwd, exp_slice,
                        "iter_last_n({n}) fwd mismatch at total={total}"
                    );

                    let iter_rev: Vec<u64> =
                        ring.iter_last_n(n).rev().map(|r| r.frame_seq).collect();
                    let exp_slice_rev: Vec<u64> = exp_slice.iter().copied().rev().collect();
                    assert_eq!(
                        iter_rev, exp_slice_rev,
                        "iter_last_n({n}) rev mismatch at total={total}"
                    );

                    let owned: Vec<u64> = ring.last_n(n).iter().map(|r| r.frame_seq).collect();
                    assert_eq!(owned, exp_slice, "last_n({n}) mismatch at total={total}");
                }

                // Zero-clone proof: `iter_last_n(1)` returns the exact in-ring reference as `find`.
                let latest_ref = ring.iter_last_n(1).next().unwrap();
                let found_ref = ring.find(total).unwrap();
                assert!(std::ptr::eq(latest_ref, found_ref));
            }
        }

        // Verify attach_gpu_summary updates wrapped ring entries accurately.
        ring.attach_gpu_summary(
            FRAME_RING_CAP as u64 + 123,
            detectors::GpuSummary {
                has_pre: true,
                pre_mean_luma: 0.42,
                ..detectors::GpuSummary::default()
            },
        );
        let updated = ring.find(FRAME_RING_CAP as u64 + 123).unwrap();
        assert!(updated.gpu.has_pre);
        assert!((updated.gpu.pre_mean_luma - 0.42).abs() < 1e-6);
    }
}
