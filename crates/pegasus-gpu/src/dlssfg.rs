//! PegasusVI multi-vendor Frame Generation engine (`2x..=6x` DLSS-G Multi-FG & `2x` FSR-FG).
//!
//! Captures per-frame depth, motion vectors, camera projection matrices, and
//! optional HUD-less color snapshots (`crate::hudless`), synthesizes `1..=5`
//! intermediate frames on a dedicated graphics command list, and schedules even
//! presentation pacing across native + generated frames via a background pacer
//! thread (`pegasus-frame-pacer`) with bounded anchor shift and Bink2 movie gating.

use std::collections::VecDeque;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{self, Ordering};
use std::sync::{self, Arc, Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::{self as win_dxgi, Common as dxgi};
use windows::core::Interface;

use crate::dlss::{self, NgxParameter, ParamTable};
use crate::host::{self, Host, HostList};
use crate::object::This;

pub(crate) mod xess;

/// Explicit generator selection only. Auto continues to choose DLSS or FSR.
pub const XESS: u32 = 3;

pub fn shutdown_xess() {
    if let Some(host) = host::host_if_made() {
        host.shutdown_xess_fg();
    }
    for provider in FgProvider::ALL {
        let [recorded, checked, replay, discard, bad] = HostList::fg_depth_totals(provider);
        if recorded != 0 {
            tracing::info!(
                provider = provider.label(),
                recorded,
                checked,
                replay,
                discard,
                bad,
                "FG ordered depth totals"
            );
        }
    }
}

const NGX_FEAT_FRAME_GEN: i32 = 11;
const MAX_GENERATED_FRAMES: u32 = 5; // up to 6x output rate (5 generated + 1 native)
const FSR_MAX_GENERATED: u32 = 1;
const CONSECUTIVE_FAIL_LIMIT: u32 = 8;

const STATE_INPUT_IDLE: d3d12::D3D12_RESOURCE_STATES =
    d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const STATE_PICTURE_IDLE: d3d12::D3D12_RESOURCE_STATES = d3d12::D3D12_RESOURCE_STATES(
    d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE.0 | d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
);
const STATE_OVERLAY_IDLE: d3d12::D3D12_RESOURCE_STATES =
    d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Frame generation backend provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FgProvider {
    // active FG provider
    Dlss, // NVIDIA NGX DLSS-G
    Fsr,  // AMD FidelityFX FG
    Xess, // Intel proxy swap chain + XeLL
}

impl FgProvider {
    // provider helpers
    const ALL: [Self; 3] = [Self::Dlss, Self::Fsr, Self::Xess];

    pub(crate) fn slot(self) -> usize {
        match self {
            Self::Dlss => 0,
            Self::Fsr => 1,
            Self::Xess => 2,
        }
    }

    pub fn label(self) -> &'static str {
        // provider display name
        match self {
            Self::Dlss => "DLSS",
            Self::Fsr => "FSR",
            Self::Xess => "XeSS",
        }
    }
}

static REQ_COUNT: atomic::AtomicU32 = atomic::AtomicU32::new(0);
static REQ_GEN: atomic::AtomicU32 = atomic::AtomicU32::new(0);
static CAPABILITIES: [OnceLock<Result<u32, String>>; 3] = [const { OnceLock::new() }; 3];
static FSR_OFFERED_VERS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_ACTIVE_VER: Mutex<Option<String>> = Mutex::new(None);
static DISABLED_WHY: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];

const ERR_NO_UPSCALER: &str =
    "host upscaler disabled; depth and motion vectors require upscaler interception";
const ERR_NO_CAMERA: &str = "viewport camera hook unavailable for this title build";

fn lock_unpoison<T>(m: &Mutex<T>) -> sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn provider_usable(provider_kind: FgProvider) -> bool {
    DISABLED_WHY[provider_kind.slot()].get().is_none()
        && matches!(CAPABILITIES[provider_kind.slot()].get(), Some(Ok(_)))
}

fn provider_limit(provider_kind: FgProvider) -> Result<u32, String> {
    if let Some(why) = DISABLED_WHY[provider_kind.slot()].get() {
        return Err(format!("disabled for session: {why}"));
    }
    CAPABILITIES[provider_kind.slot()]
        .get()
        .cloned()
        .unwrap_or_else(|| Err(ERR_NO_UPSCALER.to_owned()))
}

fn pick_generator() -> FgProvider {
    let raw = REQ_GEN.load(Ordering::Relaxed);
    if raw == 1 {
        FgProvider::Dlss
    } else if raw == 2 {
        FgProvider::Fsr
    } else if raw == XESS {
        FgProvider::Xess
    } else if !provider_usable(FgProvider::Dlss) && provider_usable(FgProvider::Fsr) {
        FgProvider::Fsr
    } else {
        FgProvider::Dlss
    }
}

/// Returns the active frame generator and max generated frames per native frame, or an explanation.
pub fn provider_on_offer() -> Result<(FgProvider, u32), String> {
    // query FG capabilities
    let provider_kind = pick_generator();
    provider_limit(provider_kind)
        .map(|max_n| (provider_kind, max_n))
        .map_err(|why| {
            if REQ_GEN.load(Ordering::Relaxed) == 0 {
                let fsr_why = provider_limit(FgProvider::Fsr).err().unwrap_or_default();
                format!("DLSS: {why}; FSR: {fsr_why}")
            } else {
                format!("{}: {why}", provider_kind.label())
            }
        })
}

/// Requests `gen_count` generated frames per native frame (`0` = off, up to `5` = 6x).
pub fn ask(gen_count: u32) -> u32 {
    REQ_COUNT.store(gen_count.min(MAX_GENERATED_FRAMES), Ordering::Relaxed);
    resolve_target().1
}

/// Selects a frame generator (`Some(1)` = DLSS, `Some(2)` = FSR, `Some(3)` = XeSS, `None` = Auto).
pub fn ask_generator(choice: Option<u32>) {
    let encoded = match choice {
        Some(1) => 1u32,
        Some(2) => 2u32,
        Some(XESS) => XESS,
        _ => 0u32,
    };
    REQ_GEN.store(encoded, Ordering::Relaxed);
}

/// Formats localized frame-generation status for the settings menu.
pub fn status_text() -> String {
    match requested_count() {
        0 => String::new(),
        frames => requested_status(frames),
    }
}

fn requested_status(req: u32) -> String {
    let (provider_kind, max_n) = match provider_on_offer() {
        Ok(pair) => pair,
        Err(why) => return pegasus_core::i18n::format("status.not_there", &[&why]),
    };
    if !dlss::on() {
        return pegasus_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    if provider_kind == FgProvider::Xess
        && let Some(reason) = xess::blocked()
    {
        return pegasus_core::i18n::format("status.not_there", &[&reason]);
    }
    let effective = req.min(max_n);
    let mut text = if (active_provider(), extra_frames()) != (Some(provider_kind), effective) {
        pegasus_core::i18n::format("status.fg_next_present", &[&provider_kind.label()])
    } else {
        match provider_kind {
            FgProvider::Dlss => {
                pegasus_core::i18n::format("status.fg_dlss_active", &[&effective, &(effective + 1)])
            }
            FgProvider::Xess => {
                pegasus_core::i18n::format("status.fg_xess_active", &[&effective, &(effective + 1)])
            }
            FgProvider::Fsr => pegasus_core::i18n::format(
                "status.fg_fsr_active",
                &[&effective, &(effective + 1), &current_fsr_version()],
            ),
        }
    };
    if req > max_n {
        text.push(' ');
        text.push_str(&pegasus_core::i18n::format(
            "status.fg_most",
            &[&(max_n + 1)],
        ));
    }
    text
}

fn current_fsr_version() -> String {
    lock_unpoison(&FSR_ACTIVE_VER).clone().unwrap_or_else(|| {
        FSR_OFFERED_VERS
            .get()
            .and_then(|list| list.first())
            .map_or_else(|| String::from("?"), |ver| format!("{ver} (offered)"))
    })
}

fn requested_count() -> u32 {
    REQ_COUNT.load(Ordering::Relaxed)
}

fn resolve_target() -> (FgProvider, u32) {
    let provider_kind = pick_generator();
    match CAPABILITIES[provider_kind.slot()].get() {
        Some(Ok(max_n)) if provider_usable(provider_kind) => {
            (provider_kind, requested_count().min(*max_n))
        }
        _ => (provider_kind, 0),
    }
}

static LIVE_COUNT: atomic::AtomicU32 = atomic::AtomicU32::new(0);
static LIVE_GEN: atomic::AtomicU32 = atomic::AtomicU32::new(0);

/// Returns the active generated-frames-per-native-frame multiplier (`0` = off).
pub fn extra_frames() -> u32 {
    LIVE_COUNT.load(Ordering::Relaxed)
}

/// Returns the currently executing frame generator, if active.
pub fn active_provider() -> Option<FgProvider> {
    // active FG provider query
    let tag = LIVE_GEN.load(Ordering::Relaxed);
    FgProvider::ALL
        .into_iter()
        .find(|g| g.slot() as u32 + 1 == tag)
}

/// Guest viewport camera transform and projection parameters.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    // guest viewport camera state
    pub matrix: [[f32; 4]; 4], // row-major camera-to-world transform
    pub near: f32,             // near clip distance
    pub far: f32,              // far clip distance
    pub fov_degrees: f32,      // vertical FOV in degrees
    pub aspect: f32,           // viewport aspect ratio
}

static CAMERA_READER: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Registers the title viewport camera reader callback.
pub fn set_camera_source(reader: fn() -> Option<Camera>) {
    let _ = CAMERA_READER.set(reader);
}

/// Reads the live title viewport camera pose, if the title camera hook is registered.
pub(crate) fn read_camera() -> Option<Camera> {
    CAMERA_READER.get().and_then(|cb| cb())
}

/// Probes both DLSS-G (NGX) and FSR-FG (FidelityFX) capabilities at startup.
pub fn probe_providers() -> Vec<String> {
    // startup FG capability probe
    let mut summary = Vec::with_capacity(3);
    for provider_kind in FgProvider::ALL {
        if provider_kind == FgProvider::Xess && !xess::requested() {
            continue;
        }
        let probe = CAPABILITIES[provider_kind.slot()].get_or_init(|| match provider_kind {
            FgProvider::Dlss => probe_dlss_fg(),
            FgProvider::Fsr => probe_fsr_fg(),
            FgProvider::Xess => xess::probe(),
        });
        let label = provider_kind.label();
        let line = match probe.as_ref().copied() {
            Ok(max_n) => {
                let ver_suffix = if provider_kind == FgProvider::Fsr {
                    format!(
                        "; providers [{}]",
                        FSR_OFFERED_VERS
                            .get()
                            .map_or(String::new(), |v| v.join(", "))
                    )
                } else {
                    String::new()
                };
                format!(
                    "pegasus FG ({label}) ready: up to {max_n} generated/frame ({}x){ver_suffix}",
                    max_n + 1
                )
            }
            Err(why) => format!("pegasus FG ({label}) unavailable: {why}"),
        };
        summary.push(line);
    }

    let ((provider_kind, start_n), req_n) = (resolve_target(), requested_count());
    let mode_line = match start_n {
        n if provider_kind == FgProvider::Xess && req_n != 0 => {
            if n == 0 {
                "pegasus XeSS-FG unavailable, generation off".into()
            } else {
                format!(
                    "pegasus XeSS-FG requested ({}x), awaiting real frame inputs",
                    n + 1
                )
            }
        }
        0 => String::from("pegasus FG starts off (toggle live in F1 menu)"),
        n if n < req_n => {
            let (now, asked) = (n + 1, req_n + 1);
            format!(
                "pegasus FG starts with {} {now}x (clamped from {asked}x)",
                provider_kind.label()
            )
        }
        n => format!(
            "pegasus FG starts with {} {}x",
            provider_kind.label(),
            n + 1
        ),
    };
    summary.push(mode_line);
    summary
}

fn probe_dlss_fg() -> Result<u32, String> {
    let ngx = crate::dlss::runtime().ok_or_else(|| String::from("NGX core not initialized"))?;
    if CAMERA_READER.get().is_none() {
        return Err(ERR_NO_CAMERA.to_owned());
    }
    let _ngx_guard = crate::dlss::ngx_guard();
    let mut caps_ptr = std::ptr::null_mut();
    // SAFETY: valid NGX capability query under `dlss::ngx_guard()`.
    let rc = unsafe { (ngx.capability)(&mut caps_ptr) };
    if !dlss::succeeded(rc) || caps_ptr.is_null() {
        return Err(format!(
            "NGX capability query failed ({})",
            dlss::rc_text(rc)
        ));
    }
    let map = ParamTable {
        params: caps_ptr,
        layout: ngx.layout,
    };
    let avail = map.get_i32(c"FrameGeneration.Available");
    let old_drv = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_rc = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let min_maj = map.get_u32(c"FrameGeneration.MinDriverVersionMajor");
    let min_min = map.get_u32(c"FrameGeneration.MinDriverVersionMinor");
    let max_mfg = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: capability parameter map owned by caller until destroyed.
    unsafe { (ngx.destroy)(caps_ptr) };

    if old_drv.is_some_and(|v| v != 0) {
        return Err(format!("DLSS-G requires driver >= {min_maj:?}.{min_min:?}"));
    }
    if avail != Some(1) {
        return Err(format!(
            "DLSS-G unavailable (Available={avail:?}, FeatureInitResult={}, check nvngx_dlssg.dll in PEGASUS_DLSS_PATH)",
            dlss::init_result_text(init_rc)
        ));
    }
    Ok(max_mfg.unwrap_or(1).clamp(1, MAX_GENERATED_FRAMES))
}

fn probe_fsr_fg() -> Result<u32, String> {
    crate::ffx::load_once().map_err(|why| format!("FidelityFX runtime unavailable: {why}"))?;
    if CAMERA_READER.get().is_none() {
        return Err(ERR_NO_CAMERA.to_owned());
    }
    let vers: Vec<String> = crate::ffx::versions(crate::ffx::CREATE_FRAMEGENERATION)
        .into_iter()
        .map(|(_, label)| label)
        .collect();
    if vers.is_empty() {
        return Err(String::from(
            "FidelityFX runtime exposes no frame-generation provider on this GPU",
        ));
    }
    let _ = FSR_OFFERED_VERS.set(vers);
    Ok(FSR_MAX_GENERATED)
}

/// Evidence for a title shader read with no intervening local barrier.
/// NGX and FSR supply their actual binding. XeSS resolves the guest inside
/// dispatch and holds the exact Arc via HostList::uses before the callback.
pub(crate) struct DepthRead {
    guest: This,
    host: Arc<crate::resource::HostTexture>,
    declared: u32,
}

impl DepthRead {
    pub(crate) fn capture(
        slot: crate::ffx::FfxResource,
        bound: Option<*mut c_void>,
    ) -> Option<Self> {
        let guest = slot.resource as This;
        if guest.is_null() || !shader_read(slot.state) || crate::resource::alias_of(guest).is_some()
        {
            return None;
        }
        let host = crate::resource::host_copy_made(guest)?;
        if bound.is_some_and(|ptr| ptr != host.texture.as_raw()) {
            return None;
        }
        Some(Self {
            guest,
            host,
            declared: slot.state,
        })
    }

    fn matches(
        &self,
        list: &HostList,
        guest: This,
        host: &Arc<crate::resource::HostTexture>,
    ) -> bool {
        self.guest == guest
            && Arc::ptr_eq(&self.host, host)
            && shader_read(self.declared)
            && list.fg_shader_read(host)
    }
}

// Only pure input states. The host widens SHADER_RESOURCE to GENERIC_READ
// and includes COPY_SOURCE access and sync (barriers::tables::side).
fn shader_read(state: u32) -> bool {
    matches!(
        state,
        crate::ffx::STATE_COMPUTE_READ | crate::ffx::STATE_PIXEL_COMPUTE_READ
    )
}

/// Upscaler dispatch metadata handed to frame generation before presentation.
pub(crate) struct FgHandoff<'a> {
    // upscaler-to-FG handoff packet
    pub depth: This, // guest depth buffer
    // Synchronous, after the FG-on gate and only without a local barrier.
    pub depth_read: &'a dyn Fn() -> Option<DepthRead>,
    pub vectors: This,           // guest motion vector surface
    pub render: [u32; 2],        // render dims
    pub upscale: [u32; 2],       // upscaled output dims
    pub vectors_scale: [f32; 2], // MV pixel scale
    pub jitter: [f32; 2],        // subpixel camera jitter
    pub reset: bool,             // temporal reset flag
    pub planes: [f32; 2],        // [near, far] clip distances
    pub fov: f32,                // vertical FOV radians
    pub depth_inverted: bool,    // reversed-Z depth
    pub vectors_jittered: bool,  // jittered motion vectors
    pub vectors_at_output: bool, // display-resolution motion vectors
}

// Both caches hold one mip, one slice and the original format. Keep
// ALLOW_DEPTH_STENCIL in the key even for a typeless depth surface.
type InputSignature = [(u64, u32, i32, d3d12::D3D12_RESOURCE_FLAGS); 2];

pub(crate) struct SavedInputSurfaces {
    depth: d3d12::ID3D12Resource,
    vectors: d3d12::ID3D12Resource,
    signature: InputSignature,
}

struct FrameInputs {
    surfaces: Arc<SavedInputSurfaces>,
    render_dims: [u32; 2],
    mv_dims: [u32; 2],
    mv_scale: [f32; 2],
    jitter_px: [f32; 2],
    reset_hist: bool,
    clip_planes: [f32; 2],
    fov_rad: f32,
    inv_depth: bool,
    mv_jittered: bool,
    mv_at_output: bool,
    cam_snapshot: Option<Camera>,
    output_dims: [u32; 2],
    xess: bool,
    producer: usize,
    submit_id: Option<u32>,
}

/// Non-destructive upscaler guide snapshot shared with DLSS 5 Neural Rendering (`crate::dlssnr`).
pub(crate) struct NrGuideInputs {
    pub(crate) surfaces_hold: Arc<SavedInputSurfaces>,
    pub(crate) depth: d3d12::ID3D12Resource,
    pub(crate) vectors: d3d12::ID3D12Resource,
    pub(crate) render_dims: [u32; 2],
    pub(crate) mv_dims: [u32; 2],
    pub(crate) mv_scale: [f32; 2],
    pub(crate) inv_depth: bool,
    pub(crate) reset_hist: bool,
}

static INPUT_CACHE: Mutex<Option<Arc<SavedInputSurfaces>>> = Mutex::new(None);
static PENDING_BY_LIST: Mutex<Vec<(usize, FrameInputs)>> = Mutex::new(Vec::new());
static HAS_PENDING_INPUTS: atomic::AtomicBool = atomic::AtomicBool::new(false);
static READY_INPUTS: Mutex<Option<Arc<FrameInputs>>> = Mutex::new(None);

/// Peeks the current frame's ready upscaler guides non-destructively so `dlssnr` can read
/// motion vectors and depth without stealing or cloning GPU surfaces from Frame Generation.
pub(crate) fn peek_ready_inputs() -> Option<NrGuideInputs> {
    let guard = lock_unpoison(&READY_INPUTS);
    let item = guard.as_ref()?;
    Some(NrGuideInputs {
        surfaces_hold: Arc::clone(&item.surfaces),
        depth: item.surfaces.depth.clone(),
        vectors: item.surfaces.vectors.clone(),
        render_dims: item.render_dims,
        mv_dims: item.mv_dims,
        mv_scale: item.mv_scale,
        inv_depth: item.inv_depth,
        reset_hist: item.reset_hist,
    })
}

/// Drains unconsumed ready upscaler inputs when Frame Generation is inactive so stale 3D
/// guides never leak onto a subsequent loading screen or 2D menu frame.
pub(crate) fn discard_ready_inputs() {
    let _ = lock_unpoison(&READY_INPUTS).take();
}

static STAT_GEN: [atomic::AtomicU64; 2] = [atomic::AtomicU64::new(0), atomic::AtomicU64::new(0)];
static STAT_PRESENTS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_NATIVE_FRAMES: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_FAILS: [atomic::AtomicU64; 2] = [atomic::AtomicU64::new(0), atomic::AtomicU64::new(0)];
static STAT_NO_INPUT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_NO_CAM: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_BYPASSED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_RESETS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_LATE_KEPT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_DROPPED_GEN: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_COPIED_IN: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_ORPHAN_LISTS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_FEATURES_BUILT: [atomic::AtomicU64; 2] =
    [atomic::AtomicU64::new(0), atomic::AtomicU64::new(0)];
static STAT_INPUT_PAIRS: atomic::AtomicU64 = atomic::AtomicU64::new(0);

/// Cumulative frame-generation telemetry exported to `F10` `state.json`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FgTelemetrySnapshot {
    pub(crate) native_frames: u64,
    pub(crate) gen_frames: u64,
    pub(crate) presents: u64,
    pub(crate) bypassed: u64,
    pub(crate) no_input: u64,
    pub(crate) no_cam: u64,
    pub(crate) fails: u64,
    pub(crate) dropped_gen: u64,
    pub(crate) movie_gate_active: bool,
}

/// Captures cumulative (monotonic) Frame Generation telemetry counters.
pub(crate) fn telemetry_snapshot() -> FgTelemetrySnapshot {
    FgTelemetrySnapshot {
        native_frames: STAT_NATIVE_FRAMES.load(Ordering::Relaxed),
        gen_frames: STAT_GEN[0]
            .load(Ordering::Relaxed)
            .saturating_add(STAT_GEN[1].load(Ordering::Relaxed))
            .saturating_add(xess::GENERATED.load(Ordering::Relaxed)),
        presents: STAT_PRESENTS.load(Ordering::Relaxed),
        bypassed: STAT_BYPASSED.load(Ordering::Relaxed),
        no_input: STAT_NO_INPUT.load(Ordering::Relaxed),
        no_cam: STAT_NO_CAM.load(Ordering::Relaxed),
        fails: STAT_FAILS[0]
            .load(Ordering::Relaxed)
            .saturating_add(STAT_FAILS[1].load(Ordering::Relaxed))
            .saturating_add(xess::FAILS.load(Ordering::Relaxed)),
        dropped_gen: STAT_DROPPED_GEN.load(Ordering::Relaxed),
        movie_gate_active: movie_gate_active(),
    }
}

const CONSECUTIVE_BYPASS_WARN_THRESHOLD: u32 = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BypassReason {
    ForcePlain,
    MovieGate,
    NoCam,
    EvalFail,
}

impl BypassReason {
    const fn label(self) -> &'static str {
        match self {
            Self::ForcePlain => "force_plain",
            Self::MovieGate => "movie_gate",
            Self::NoCam => "no_cam",
            Self::EvalFail => "eval_fail",
        }
    }
}

/// Tracks consecutive 3D gameplay frames where Frame Generation bypassed while
/// upscaler inputs were present, firing a one-shot warning at `>= 120` frames.
#[derive(Debug, Default)]
struct BypassStreakTracker {
    consecutive: u32,
    warned: bool,
}

impl BypassStreakTracker {
    fn note_bypass(
        &mut self,
        has_inputs: bool,
        reason: BypassReason,
    ) -> Option<(u32, &'static str)> {
        if !has_inputs {
            self.consecutive = 0;
            return None;
        }
        self.consecutive = self.consecutive.saturating_add(1);
        if !self.warned && self.consecutive >= CONSECUTIVE_BYPASS_WARN_THRESHOLD {
            self.warned = true;
            return Some((self.consecutive, reason.label()));
        }
        None
    }

    fn note_non_3d(&mut self) {
        self.consecutive = 0;
    }

    fn note_generated(&mut self) {
        self.consecutive = 0;
    }
}

fn surface_shape(res: &d3d12::ID3D12Resource) -> (d3d12::D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: live D3D12 resource.
    let d = unsafe { res.GetDesc() };
    (d, (d.Width, d.Height, d.Format.0))
}

/// Allocates a default-heap D3D12 texture tagged under `HostPool::FrameGen` with `Critical` residency.
pub(crate) fn fg_texture(
    desc: &d3d12::D3D12_RESOURCE_DESC,
    init_state: d3d12::D3D12_RESOURCE_STATES,
) -> Option<d3d12::ID3D12Resource> {
    use crate::residency::Rank::Critical;
    let host = crate::host::host()?;
    let heap = d3d12::D3D12_HEAP_PROPERTIES {
        Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<d3d12::ID3D12Resource> = None;
    // SAFETY: valid default-heap committed resource creation.
    let hr = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            d3d12::D3D12_HEAP_FLAG_NONE,
            desc,
            init_state,
            None,
            &mut made,
        )
    };
    match (hr, made) {
        (Ok(()), Some(tex)) => {
            crate::hostmem::committed(crate::hostmem::HostPool::FrameGen, &heap, &tex);
            crate::residency::set_resource(&host.device, &tex, Critical);
            Some(tex)
        }
        (Err(err), _) => {
            static WARNED: atomic::AtomicBool = atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(error = %err, width = desc.Width, height = desc.Height, format = desc.Format.0, "pegasus FG: texture alloc failed");
            }
            None
        }
        _ => None,
    }
}

fn acquire_input_surfaces(
    descs: [d3d12::D3D12_RESOURCE_DESC; 2],
    xess: bool,
) -> Option<Arc<SavedInputSurfaces>> {
    let signature = descs.map(|d| (d.Width, d.Height, d.Format.0, d.Flags));
    if xess {
        return xess::acquire(descs, signature);
    }
    let mut cache = lock_unpoison(&INPUT_CACHE);
    if let Some(hit) = cache.as_ref().filter(|s| s.signature == signature) {
        return Some(Arc::clone(hit));
    }
    let pair = allocate_pair(descs, signature)?;
    *cache = Some(pair.clone());
    Some(pair)
}

fn allocate_pair(
    [dep_desc, mv_desc]: [d3d12::D3D12_RESOURCE_DESC; 2],
    signature: InputSignature,
) -> Option<Arc<SavedInputSurfaces>> {
    let [dep_sig, mv_sig] = signature;
    let pair = Arc::new(SavedInputSurfaces {
        depth: fg_texture(&dep_desc, STATE_INPUT_IDLE)?,
        vectors: fg_texture(&mv_desc, STATE_INPUT_IDLE)?,
        signature,
    });
    STAT_INPUT_PAIRS.fetch_add(1, Ordering::Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} fmt={}", dep_sig.0, dep_sig.1, dep_sig.2),
        mv = format_args!("{}x{} fmt={}", mv_sig.0, mv_sig.1, mv_sig.2),
        "pegasus FG: allocated depth/MV snapshot pair"
    );
    Some(pair)
}

// Preserve the exact format family and full dimensions of subresource 0.
// For depth/stencil pairs only the depth plane is copied and sampled.
fn snapshot_desc(
    mut d: d3d12::D3D12_RESOURCE_DESC,
    extent: [u32; 3],
    depth: bool,
) -> Result<d3d12::D3D12_RESOURCE_DESC, &'static str> {
    if d.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.MipLevels == 0
        || d.DepthOrArraySize != 1
        || d.SampleDesc.Count != 1
        || d.SampleDesc.Quality != 0
    {
        return Err("expected single-sample 2D texture, one slice");
    }
    let stencil = matches!(
        d.Format,
        dxgi::DXGI_FORMAT_R32G8X24_TYPELESS
            | dxgi::DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | dxgi::DXGI_FORMAT_R24G8_TYPELESS
            | dxgi::DXGI_FORMAT_D24_UNORM_S8_UINT
    );
    if (stencil && !depth) || extent != [u32::from(d.MipLevels), 1, if stencil { 2 } else { 1 }] {
        return Err("inconsistent extent or unsupported planes");
    }
    d.Alignment = 0;
    d.Layout = d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags &= d3d12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    d.MipLevels = 1;
    Ok(d)
}

pub(crate) fn copy_layout(layout: Option<u32>, compute: bool) -> bool {
    use d3d12::*;
    let Some(layout) = layout else { return false };
    let common = [
        D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_GENERIC_READ,
        D3D12_BARRIER_LAYOUT_COPY_SOURCE,
    ];
    let queue = if compute {
        [
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE,
        ]
    } else {
        [
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE,
        ]
    };
    common
        .into_iter()
        .chain(queue)
        .any(|v| v.0 as u32 == layout)
}

// A local barrier wins even when it conflicts with the declaration. Without
// one the recording-time submitted sample can belong to an earlier frame.
// True means the copy depends on the title contract and needs ordered audit.
fn depth_contract(
    (layout, local): (Option<u32>, bool),
    compute: bool,
    declared: impl FnOnce() -> bool,
) -> Result<bool, &'static str> {
    if local {
        return copy_layout(layout, compute)
            .then_some(false)
            .ok_or("incompatible local depth layout");
    }
    declared()
        .then_some(true)
        .ok_or("no exact title shader-read binding")
}

fn snapshot_source(
    list: &HostList,
    texture: &Arc<crate::resource::HostTexture>,
    depth_packet: Option<&FgHandoff>,
    use_xess: bool,
) -> Option<(d3d12::D3D12_RESOURCE_DESC, bool)> {
    let depth = depth_packet.is_some();
    let mut contract = false;
    // SAFETY: texture remains pinned by the Arc.
    let d = unsafe { texture.texture.GetDesc() };
    let extent = texture.extent();
    let compute = list.is_compute_type();
    let rest = texture.resting_state();
    let mut layout = None;
    let mut observed = None;
    let result = snapshot_desc(d, extent, depth).and_then(|desc| {
        if let Some(rest) = rest {
            // HostList::uses moves owned textures, except for graphics-only
            // states on compute lists.
            if compute
                && rest & (0x2 | 0x4 | 0x10 | 0x20 | 0x80 | 0x100 | 0x1000 | 0x2000 | 0x100_0000)
                    != 0
            {
                return Err("graphics-only state on compute");
            }
        } else {
            let source = list.layout_zero_with_source(texture);
            observed = Some(source);
            layout = source.0;
            if let Some(pkt) = depth_packet {
                contract = depth_contract(source, compute, || {
                    (pkt.depth_read)().is_some_and(|read| read.matches(list, pkt.depth, texture))
                })?;
            } else if !copy_layout(layout, compute) {
                return Err("subresource 0 has no proven copy-source layout");
            }
        }
        Ok(desc)
    });
    result
        .inspect_err(|reason| {
            if use_xess {
                xess::summary::declined(depth, observed);
            }
            static FIRST: Once = Once::new();
            FIRST.call_once(|| {
                tracing::warn!(
                    source = if depth { "depth" } else { "motion" }, reason = *reason,
                    width = d.Width, height = d.Height, format = d.Format.0, flags = d.Flags.0,
                    dimension = d.Dimension.0, mips_slices_planes = ?extent,
                    samples = d.SampleDesc.Count, quality = d.SampleDesc.Quality,
                    compute, ?rest, ?layout, local = ?observed.map(|(_, local)| local), "FG snapshot skipped"
                )
            });
        })
        .ok().map(|desc| (desc, contract))
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    #[test]
    fn only_an_exact_read_can_replace_a_parallel_submitted_sample() {
        let write = Some(d3d12::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32);
        let read = Some(crate::barriers::LAYOUT_GENERIC_READ);
        for declared in [4, 12] {
            assert_eq!(
                depth_contract((write, false), false, || shader_read(declared)),
                Ok(true)
            );
        }
        for uncertain in [0, 2, 6, 8, 14, 16, 0x8004] {
            assert!(depth_contract((read, false), false, || shader_read(uncertain)).is_err());
        }
        assert!(depth_contract((write, true), false, || panic!("local write wins")).is_err());
        assert_eq!(
            depth_contract((read, true), false, || panic!("local read wins")),
            Ok(false)
        );
        assert!(!copy_layout(write, false)); // ordered submission must reject the same write
    }

    #[test]
    fn copy_gate_rejects_unknown_writes_and_wrong_queue() {
        assert!(!copy_layout(None, false));
        for layout in [
            d3d12::D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            d3d12::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
            d3d12::D3D12_BARRIER_LAYOUT_COPY_DEST,
        ] {
            assert!(!copy_layout(Some(layout.0 as u32), false));
        }
        assert!(copy_layout(
            Some(crate::barriers::LAYOUT_GENERIC_READ),
            true
        ));
        let direct = Some(d3d12::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE.0 as u32);
        assert!(copy_layout(direct, false));
        assert!(!copy_layout(direct, true));
    }
    #[test]
    fn snapshot_uses_full_first_mip_and_identical_depth_format() {
        let mut d = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2560,
            Height: 1440,
            Format: dxgi::DXGI_FORMAT_R32_TYPELESS,
            DepthOrArraySize: 1,
            MipLevels: 1,
            ..Default::default()
        };
        d.SampleDesc.Count = 1;
        assert!(snapshot_desc(d, [1, 1, 1], true).is_ok());
        d.MipLevels = 12;
        let dest = snapshot_desc(d, [12, 1, 1], true).unwrap();
        assert_eq!((dest.Width, dest.Height, dest.MipLevels), (2560, 1440, 1));
        assert_eq!(dest.Format, d.Format);
        assert!(snapshot_desc(d, [12, 1, 2], true).is_err());
        d.Format = dxgi::DXGI_FORMAT_R32G8X24_TYPELESS;
        d.Flags = d3d12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let dest = snapshot_desc(d, [12, 1, 2], true).unwrap();
        assert_eq!(
            (dest.Format, dest.Flags, dest.MipLevels),
            (d.Format, d.Flags, 1)
        );
        assert!(snapshot_desc(d, [12, 1, 2], false).is_err());
        assert!(snapshot_desc(d, [12, 1, 1], true).is_err());
        d.Format = dxgi::DXGI_FORMAT_R16G16_FLOAT;
        d.Flags = d3d12::D3D12_RESOURCE_FLAG_NONE;
        assert!(snapshot_desc(d, [12, 1, 1], false).is_ok());
        d.MipLevels = 1;
        d.DepthOrArraySize = 2;
        assert!(snapshot_desc(d, [1, 2, 1], false).is_err());
        d.DepthOrArraySize = 1;
        d.SampleDesc.Count = 4;
        assert!(snapshot_desc(d, [1, 1, 1], false).is_err());
    }
}

pub(crate) fn capturing_xess() -> bool {
    xess::requested() && provider_usable(FgProvider::Xess)
}

/// Captures depth, motion vectors, and camera state immediately after an upscaler dispatch.
pub(crate) fn dispatched(cmd_list: &HostList, title_list: This, pkt: &FgHandoff) {
    let use_xess = capturing_xess();
    let fg_provider = if use_xess {
        Some(FgProvider::Xess)
    } else if extra_frames() != 0
        && let Some(p @ (FgProvider::Dlss | FgProvider::Fsr)) = active_provider()
    {
        Some(p)
    } else {
        None
    };
    if fg_provider.is_none() && !crate::dlssnr::wants_guides() {
        return;
    }
    let _zone = pegasus_tracy::zone!("pegasus FG copy inputs");
    let depth = crate::resource::host_copy(pkt.depth);
    let motion = crate::resource::host_copy(pkt.vectors);
    let (Some(dep), Some(mv)) = (&depth, &motion) else {
        if use_xess {
            xess::summary::discarded();
        }
        static FIRST: Once = Once::new();
        FIRST.call_once(|| {
            tracing::warn!(
                depth = depth.is_some(),
                motion = motion.is_some(),
                "FG snapshot skipped: unmapped input"
            )
        });
        return;
    };
    let Some((dep_desc, contract)) = snapshot_source(cmd_list, dep, Some(pkt), use_xess) else {
        return;
    };
    let Some((mv_desc, _)) = snapshot_source(cmd_list, mv, None, use_xess) else {
        return;
    };
    let Some(surfaces) = acquire_input_surfaces([dep_desc, mv_desc], use_xess) else {
        if use_xess {
            xess::summary::discarded();
        }
        static FIRST: Once = Once::new();
        FIRST.call_once(|| {
            tracing::warn!(use_xess, depth = ?dep.extent(), motion = ?mv.extent(),
            "FG snapshot skipped: no free or allocatable pair")
        });
        return;
    };

    let (dep_res, mv_res) = (&dep.texture, &mv.texture);
    if contract && let Some(provider) = fg_provider {
        cmd_list.verify_fg_depth(dep, provider);
    }
    const STATE_COPY_SRC: u32 = 0x800;
    cmd_list.uses(pkt.depth, dep, STATE_COPY_SRC);
    cmd_list.uses(pkt.vectors, mv, STATE_COPY_SRC);

    let raw_cmd = cmd_list.d3d_list();
    // SAFETY: open command list; guest inputs are readable for copy and our snapshots rest in `STATE_INPUT_IDLE`.
    unsafe {
        raw_cmd.ResourceBarrier(&[
            host::transition(
                &surfaces.depth,
                STATE_INPUT_IDLE,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            ),
            host::transition(
                &surfaces.vectors,
                STATE_INPUT_IDLE,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            ),
        ]);
        if dep.extent() != [1; 3] || mv.extent() != [1; 3] {
            // Only subresource zero was validated. No box, conversion or
            // stencil copy. Both ends name the entire same-format mip.
            let first = |tex: &d3d12::ID3D12Resource| d3d12::D3D12_TEXTURE_COPY_LOCATION {
                // Borrowed for the call, the location does not release it.
                pResource: std::mem::transmute_copy(tex),
                Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            for (dst, src) in [(&surfaces.depth, dep_res), (&surfaces.vectors, mv_res)] {
                raw_cmd.CopyTextureRegion(&first(dst), 0, 0, 0, &first(src), None);
            }
        } else if let Some(cl12) = crate::agility12::CommandList12::from_list(raw_cmd) {
            cl12.copy_resources(
                &[surfaces.depth.as_raw(), surfaces.vectors.as_raw()],
                &[dep_res.as_raw(), mv_res.as_raw()],
            );
        } else {
            raw_cmd.CopyResource(&surfaces.depth, dep_res);
            raw_cmd.CopyResource(&surfaces.vectors, mv_res);
        }
        raw_cmd.ResourceBarrier(&[
            host::transition(
                &surfaces.depth,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                STATE_INPUT_IDLE,
            ),
            host::transition(
                &surfaces.vectors,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                STATE_INPUT_IDLE,
            ),
        ]);
    }
    cmd_list.hold(Box::new(Arc::clone(&surfaces)));
    STAT_COPIED_IN.fetch_add(1, Ordering::Relaxed);
    if use_xess {
        xess::summary::copied();
    }

    let record = FrameInputs {
        surfaces,
        render_dims: pkt.render,
        mv_dims: if pkt.vectors_at_output {
            pkt.upscale
        } else {
            pkt.render
        },
        mv_scale: pkt.vectors_scale,
        jitter_px: pkt.jitter,
        reset_hist: pkt.reset,
        clip_planes: pkt.planes,
        fov_rad: pkt.fov,
        inv_depth: pkt.depth_inverted,
        mv_jittered: pkt.vectors_jittered,
        mv_at_output: pkt.vectors_at_output,
        cam_snapshot: CAMERA_READER.get().and_then(|cb| cb()),
        output_dims: pkt.upscale,
        xess: use_xess,
        producer: crate::queues::MAIN,
        submit_id: None,
    };

    let list_key = title_list as usize;
    let mut pend = lock_unpoison(&PENDING_BY_LIST);
    pend.retain(|(k, input)| {
        if *k == list_key && input.xess {
            xess::summary::discarded();
        }
        *k != list_key
    });
    if pend.len() >= 8 {
        if pend.remove(0).1.xess {
            xess::summary::discarded();
        }
        STAT_ORPHAN_LISTS.fetch_add(1, Ordering::Relaxed);
    }
    pend.push((list_key, record));
    HAS_PENDING_INPUTS.store(true, Ordering::Relaxed);
}

/// A reset can discard a recording before it ever reaches a queue.
pub(crate) fn forget_recording(list: This) {
    if REQ_GEN.load(Ordering::Relaxed) == XESS && HAS_PENDING_INPUTS.load(Ordering::Acquire) {
        let mut pending = lock_unpoison(&PENDING_BY_LIST);
        let before = pending.len();
        pending.retain(|(key, input)| !input.xess || *key != list as usize);
        if pending.len() < before {
            xess::summary::discarded();
        }
        HAS_PENDING_INPUTS.store(!pending.is_empty(), Ordering::Release);
    }
}

/// Promotes captured upscaler inputs to the active-present slot when their command lists submit.
pub(crate) fn submitted(guest_lists: &[This], producer: usize) {
    if !HAS_PENDING_INPUTS.load(Ordering::Relaxed) {
        return;
    }
    let mut pend = lock_unpoison(&PENDING_BY_LIST);
    for &gl in guest_lists {
        let key = gl as usize;
        if let Some(pos) = pend.iter().position(|(k, _)| *k == key) {
            let (_, mut item) = pend.remove(pos);
            if item.xess {
                item.producer = producer;
                item.submit_id = xess::latency::rendering();
            }
            let mut ready = lock_unpoison(&READY_INPUTS);
            if item.xess {
                xess::summary::submitted(ready.is_some());
            }
            item.reset_hist |= ready.as_ref().is_some_and(|prev| prev.reset_hist);
            *ready = Some(Arc::new(item));
        }
    }
    HAS_PENDING_INPUTS.store(!pend.is_empty(), Ordering::Relaxed);
}

type Mat4d = [[f64; 4]; 4];

fn mat4_mul(lhs: &Mat4d, rhs: &Mat4d) -> Mat4d {
    let mut res = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            res[r][c] = lhs[r][0] * rhs[0][c]
                + lhs[r][1] * rhs[1][c]
                + lhs[r][2] * rhs[2][c]
                + lhs[r][3] * rhs[3][c];
        }
    }
    res
}

fn mat4_to_f32(mat: &Mat4d) -> [[f32; 4]; 4] {
    std::array::from_fn(|r| std::array::from_fn(|c| mat[r][c] as f32))
}

#[derive(Clone, Copy)]
struct CameraTransform {
    cam_to_world: Mat4d,
    world_to_cam: Mat4d,
    cam_to_clip: Mat4d,
    clip_to_cam: Mat4d,
    z_near: f32,
    z_far: f32,
    fov_rad: f32,
    aspect_ratio: f32,
}

impl CameraTransform {
    fn from_inputs(cam: &Camera, inputs: &FrameInputs) -> Option<Self> {
        Self::validate_and_build(cam, inputs.clip_planes, inputs.fov_rad, inputs.inv_depth)
    }

    fn validate_and_build(
        cam: &Camera,
        disp_planes: [f32; 2],
        disp_fov: f32,
        inv_depth: bool,
    ) -> Option<Self> {
        let m = cam.matrix;
        let row3 = |r: usize| [f64::from(m[r][0]), f64::from(m[r][1]), f64::from(m[r][2])];
        let (rx, uy, bz, origin) = (row3(0), row3(1), row3(2), row3(3));
        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

        if ![rx, uy, bz, origin].iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        let is_unit = |v: [f64; 3]| (dot3(v, v) - 1.0).abs() < 0.02;
        let is_ortho = |a: [f64; 3], b: [f64; 3]| dot3(a, b).abs() < 0.02;
        if !(is_unit(rx)
            && is_unit(uy)
            && is_unit(bz)
            && is_ortho(rx, uy)
            && is_ortho(uy, bz)
            && is_ortho(bz, rx))
        {
            return None;
        }

        let near = f64::from(cam.near.min(cam.far));
        let far = f64::from(cam.near.max(cam.far));
        let fov = f64::from(cam.fov_degrees).to_radians();
        let aspect = f64::from(cam.aspect);
        let valid_frustum = near > 0.0
            && far > near
            && far.is_finite()
            && (0.01..3.1).contains(&fov)
            && (0.1..10.0).contains(&aspect);
        if !valid_frustum {
            return None;
        }

        let d_near = f64::from(disp_planes[0].min(disp_planes[1]));
        let d_far = f64::from(disp_planes[0].max(disp_planes[1]));
        let approx_eq = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(approx_eq(near, d_near)
            && approx_eq(far, d_far)
            && approx_eq(fov, f64::from(disp_fov)))
        {
            return None;
        }

        let cam_to_world = [
            [rx[0], rx[1], rx[2], 0.0],
            [uy[0], uy[1], uy[2], 0.0],
            [bz[0], bz[1], bz[2], 0.0],
            [origin[0], origin[1], origin[2], 1.0],
        ];
        let world_to_cam = [
            [rx[0], uy[0], bz[0], 0.0],
            [rx[1], uy[1], bz[1], 0.0],
            [rx[2], uy[2], bz[2], 0.0],
            [-dot3(origin, rx), -dot3(origin, uy), -dot3(origin, bz), 1.0],
        ];
        let tan_half = (fov * 0.5).tan();
        let sx = 1.0 / (tan_half * aspect);
        let sy = 1.0 / tan_half;
        let span = far - near;
        let (p_a, p_b) = if inv_depth {
            (near / span, (near * far) / span)
        } else {
            (-far / span, -(near * far) / span)
        };
        let cam_to_clip = [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, p_a, -1.0],
            [0.0, 0.0, p_b, 0.0],
        ];
        let clip_to_cam = [
            [1.0 / sx, 0.0, 0.0, 0.0],
            [0.0, 1.0 / sy, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / p_b],
            [0.0, 0.0, -1.0, p_a / p_b],
        ];

        Some(CameraTransform {
            cam_to_world,
            world_to_cam,
            cam_to_clip,
            clip_to_cam,
            z_near: near as f32,
            z_far: far as f32,
            fov_rad: fov as f32,
            aspect_ratio: aspect as f32,
        })
    }

    fn reproject_clip_to(&self, target: &Self) -> Mat4d {
        let clip_to_world = mat4_mul(&self.clip_to_cam, &self.cam_to_world);
        let world_to_target = mat4_mul(&target.world_to_cam, &target.cam_to_clip);
        mat4_mul(&clip_to_world, &world_to_target)
    }

    fn world_basis(&self) -> [[f32; 3]; 4] {
        let take = |r: usize, s: f64| [0, 1, 2].map(|c| (self.cam_to_world[r][c] * s) as f32);
        [take(0, 1.0), take(1, 1.0), take(2, -1.0), take(3, 1.0)]
    }
}

/// Flattened row-major view/projection matrices & world camera basis for `crate::rr`.
pub(crate) struct ViewMatrices {
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
    pub(crate) axes: [[f32; 3]; 3],
    pub(crate) tangents: [f32; 2],
}

/// Reads and validates the active guest camera matrices for an upscaler dispatch.
pub(crate) fn view_matrices(
    clip_planes: [f32; 2],
    fov_rad: f32,
    inv_depth: bool,
) -> Option<ViewMatrices> {
    let cam = CAMERA_READER.get().and_then(|cb| cb())?;
    let xform = CameraTransform::validate_and_build(&cam, clip_planes, fov_rad, inv_depth)?;
    let flatten = |m: &Mat4d| -> [f32; 16] { std::array::from_fn(|k| m[k / 4][k % 4] as f32) };
    let axis = |r: usize| [0, 1, 2].map(|c| xform.cam_to_world[r][c] as f32);
    let tan_v = (f64::from(xform.fov_rad) * 0.5).tan();
    Some(ViewMatrices {
        world_to_view: flatten(&xform.world_to_cam),
        view_to_clip: flatten(&xform.cam_to_clip),
        axes: [axis(0), axis(1), axis(2)],
        tangents: [(tan_v * f64::from(xform.aspect_ratio)) as f32, tan_v as f32],
    })
}

struct CmdSlot {
    alloc: d3d12::ID3D12CommandAllocator,
    list: d3d12::ID3D12GraphicsCommandList,
    list_v7: Option<d3d12::ID3D12GraphicsCommandList7>,
    fence_val: u64,
}

struct OutputSurfaces {
    native_copy: d3d12::ID3D12Resource,
    synth_frames: Vec<d3d12::ID3D12Resource>,
    overlay_planes: Vec<(d3d12::ID3D12Resource, dxgi::DXGI_FORMAT)>,
    color_sig: (u32, u32, i32),
    overlay_sigs: Vec<(u64, u32, i32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FeatureKey {
    provider_kind: FgProvider,
    color_sig: (u32, u32, i32),
    render_dims: [u32; 2],
    fsr_flags: u32,
}

enum ActiveBackend {
    DlssG(NgxFgHandle),
    FsrFg(crate::fsrfg::Context),
}

struct FgFeature {
    backend: ActiveBackend,
    key: FeatureKey,
}

struct NgxFgHandle {
    handle_raw: usize,
    params_raw: usize,
}

// SAFETY: NGX handles are exclusively accessed under `crate::dlss::ngx_guard()`.
unsafe impl Send for NgxFgHandle {}
unsafe impl Sync for NgxFgHandle {}

impl Drop for NgxFgHandle {
    fn drop(&mut self) {
        let Some(runtime) = dlss::runtime() else {
            return;
        };
        let _ngx_guard = dlss::ngx_guard();
        // SAFETY: valid handles whose GPU lists have retired.
        unsafe {
            let rc = (runtime.release)(self.handle_raw as *mut c_void);
            if !dlss::succeeded(rc) {
                tracing::warn!(rc = %dlss::rc_text(rc), "pegasus DLSS-G: feature release failed");
            }
            (runtime.destroy)(self.params_raw as *mut NgxParameter);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameSlot {
    Synth(usize),
    Native,
}

struct PacerSession {
    swap: win_dxgi::IDXGISwapChain3,
    win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    fence: d3d12::ID3D12Fence,
    fence_seq: u64,
    cmd_pool: Vec<CmdSlot>,
    surfaces: Option<Arc<OutputSurfaces>>,
    active_feat: Option<Arc<FgFeature>>,
    rejected_key: Option<FeatureKey>,
    retire_queue: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    pending_presents: VecDeque<(Instant, FrameSlot)>,
    prev_present_at: Option<Instant>,
    smoothed_interval: Duration,
    prev_cam: Option<CameraTransform>,
    need_reset: bool,
    last_raw_step: Duration,
    consecutive_fails: u32,
    bypass_streak: BypassStreakTracker,
    gen_anchor: Option<(u64, Instant)>,
}

// SAFETY: D3D12 COM objects and synchronized session state are accessed exclusively under `SESSION_LOCK`.
unsafe impl Send for PacerSession {}

static SESSION_LOCK: Mutex<Option<PacerSession>> = Mutex::new(None);
static PACER_WAKE: Condvar = Condvar::new();

impl PacerSession {
    fn init(
        gpu: &Host,
        sc: &win_dxgi::IDXGISwapChain3,
        win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    ) -> Option<Self> {
        // SAFETY: valid fence creation on live host device.
        let fence = unsafe {
            gpu.device
                .CreateFence::<d3d12::ID3D12Fence>(0, d3d12::D3D12_FENCE_FLAG_NONE)
        }
        .ok()?;
        Some(PacerSession {
            swap: sc.clone(),
            win_spec,
            fence,
            fence_seq: 0,
            cmd_pool: Vec::new(),
            surfaces: None,
            active_feat: None,
            rejected_key: None,
            retire_queue: Vec::new(),
            pending_presents: VecDeque::new(),
            prev_present_at: None,
            smoothed_interval: Duration::from_micros(33_333),
            prev_cam: None,
            need_reset: true,
            last_raw_step: Duration::from_micros(33_333),
            consecutive_fails: 0,
            bypass_streak: BypassStreakTracker::default(),
            gen_anchor: None,
        })
    }

    fn record_bypass_streak(
        &mut self,
        has_inputs: bool,
        reason: BypassReason,
        provider: FgProvider,
        gen_cnt: u32,
    ) {
        if gen_cnt > 0
            && let Some((streak, label)) = self.bypass_streak.note_bypass(has_inputs, reason)
        {
            tracing::warn!(
                provider = provider.label(),
                extra_frames = gen_cnt,
                consecutive_bypassed = streak,
                reason = label,
                "pegasus FG bypassed continuously while 3D upscaler inputs were present (logged once)"
            );
        }
    }

    fn execute(
        &mut self,
        gpu: &Host,
        emit: impl FnOnce(&d3d12::ID3D12GraphicsCommandList, Option<&d3d12::ID3D12GraphicsCommandList7>),
    ) -> bool {
        // SAFETY: live fence.
        let completed = unsafe { self.fence.GetCompletedValue() };
        self.retire_queue.retain(|(fv, _)| *fv > completed);

        let slot_idx = match self.cmd_pool.iter().position(|c| c.fence_val <= completed) {
            Some(idx) => idx,
            None => {
                // SAFETY: create direct command allocator and closed command list.
                let new_slot = unsafe {
                    (|| -> windows::core::Result<CmdSlot> {
                        let allocator: d3d12::ID3D12CommandAllocator = gpu
                            .device
                            .CreateCommandAllocator(d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: d3d12::ID3D12GraphicsCommandList = gpu.device.CreateCommandList(
                            0,
                            d3d12::D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &allocator,
                            None,
                        )?;
                        let list_v7 = list.cast::<d3d12::ID3D12GraphicsCommandList7>().ok();
                        list.Close()?;
                        Ok(CmdSlot {
                            alloc: allocator,
                            list,
                            list_v7,
                            fence_val: 0,
                        })
                    })()
                };
                match new_slot {
                    Ok(slot) => {
                        self.cmd_pool.push(slot);
                        self.cmd_pool.len() - 1
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "pegasus FG: failed to allocate command list");
                        return false;
                    }
                }
            }
        };

        let slot = &mut self.cmd_pool[slot_idx];
        let next_fv = self.fence_seq + 1;
        // SAFETY: allocator & list are idle (`fence_val <= completed`), reset, recorded, closed, and submitted.
        let submit_res = unsafe {
            (|| -> windows::core::Result<()> {
                slot.alloc.Reset()?;
                slot.list.Reset(&slot.alloc, None)?;
                emit(&slot.list, slot.list_v7.as_ref());
                slot.list.Close()?;
                gpu.run_own(&slot.list, &self.fence, next_fv)
            })()
        };
        match submit_res {
            Ok(()) => {
                self.fence_seq = next_fv;
                slot.fence_val = next_fv;
                true
            }
            Err(err) => {
                tracing::warn!(error = %err, "pegasus FG: command list execution failed");
                false
            }
        }
    }

    fn defer_drop(&mut self, obj: Box<dyn std::any::Any + Send>) {
        self.retire_queue.push((self.fence_seq, obj));
    }

    fn blit_and_present(&mut self, host: &Host, which: FrameSlot) {
        let Some(surfs) = self.surfaces.clone() else {
            return;
        };
        let src_tex = match which {
            FrameSlot::Native => &surfs.native_copy,
            FrameSlot::Synth(i) => &surfs.synth_frames[i],
        };
        // SAFETY: live swap chain back buffer lookup.
        let back_res = unsafe {
            let idx = self.swap.GetCurrentBackBufferIndex();
            self.swap.GetBuffer::<d3d12::ID3D12Resource>(idx)
        };
        let Ok(back) = back_res else { return };
        let (win_dims, win_fmt) = self.win_spec;

        let dims_match = [surfs.color_sig.0, surfs.color_sig.1] == win_dims;
        let exposure_off = !crate::planes::exposure_active();
        let copy_permitted = crate::planes::world_copy_ok();
        let full_viewport = crate::planes::aspect_viewport(win_dims).is_none();
        let direct_copy = dims_match && exposure_off && copy_permitted && full_viewport;

        let mut overlay_hold = None;
        let ok = self.execute(host, |cmd, _| {
            let mut cur_state = d3d12::D3D12_RESOURCE_STATE_PRESENT;
            let switch_back = |st: &mut d3d12::D3D12_RESOURCE_STATES,
                               next: d3d12::D3D12_RESOURCE_STATES| {
                if *st != next {
                    // SAFETY: open command list and swap-chain back buffer.
                    unsafe { cmd.ResourceBarrier(&[host::transition(&back, *st, next)]) };
                    *st = next;
                }
            };
            // SAFETY: open command list, live back buffer and FG surface textures in idle states.
            unsafe {
                if direct_copy {
                    switch_back(&mut cur_state, d3d12::D3D12_RESOURCE_STATE_COPY_DEST);
                    cmd.CopyResource(&back, src_tex);
                }
                if !direct_copy || !surfs.overlay_planes.is_empty() {
                    switch_back(&mut cur_state, d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !direct_copy {
                        crate::planes::record(
                            host,
                            cmd,
                            &back,
                            win_dims,
                            win_fmt,
                            src_tex,
                            dxgi::DXGI_FORMAT(surfs.color_sig.2),
                            false,
                        );
                    }
                    for (ov_tex, ov_fmt) in &surfs.overlay_planes {
                        crate::planes::record(
                            host, cmd, &back, win_dims, win_fmt, ov_tex, *ov_fmt, true,
                        );
                    }
                }
                crate::overlay::note_output_size(win_dims[0], win_dims[1]);
                if crate::overlay::menu_visible() {
                    // composite Espresso & Gold HUD/menu
                    switch_back(&mut cur_state, d3d12::D3D12_RESOURCE_STATE_COPY_DEST);
                    overlay_hold =
                        crate::overlay::record(host, cmd, &back, win_fmt, win_dims[0], win_dims[1]);
                }
                switch_back(&mut cur_state, d3d12::D3D12_RESOURCE_STATE_PRESENT);
            }
        });

        if let Some(hold) = overlay_hold {
            self.defer_drop(Box::new(hold));
        }
        if ok {
            self.present_swap_chain();
        }
    }

    fn present_swap_chain(&self) {
        let _zone = pegasus_tracy::zone!("pegasus FG swap Present");
        // SAFETY: live swap chain with completed back-buffer blit queued ahead.
        let hr = unsafe { self.swap.Present(0, host::present_flags()) };
        host::note_present_result(hr);
        STAT_PRESENTS.fetch_add(1, Ordering::Relaxed);
    }

    fn flush_remaining(&mut self, host: &Host) {
        self.gen_anchor = None;
        let leftover = std::mem::take(&mut self.pending_presents);
        for (_, slot) in leftover {
            match slot {
                FrameSlot::Synth(_) => {
                    STAT_DROPPED_GEN.fetch_add(1, Ordering::Relaxed);
                }
                FrameSlot::Native => {
                    STAT_LATE_KEPT.fetch_add(1, Ordering::Relaxed);
                    self.blit_and_present(host, FrameSlot::Native);
                }
            }
        }
    }

    fn drain_gpu(&self) {
        let limit = Instant::now() + Duration::from_millis(2_000);
        // SAFETY: live fence.
        while unsafe { self.fence.GetCompletedValue() } < self.fence_seq && Instant::now() < limit {
            std::thread::sleep(Duration::from_nanos(200_000));
        }
    }

    fn ensure_surfaces(
        &mut self,
        dims: [u32; 2],
        fmt: dxgi::DXGI_FORMAT,
        gen_cnt: usize,
        overlays: &[Over],
    ) -> Option<Arc<OutputSurfaces>> {
        let color_sig = (dims[0], dims[1], fmt.0);
        // Steady-state fast path: validate overlay signatures without allocating Vecs.
        if let Some(existing) = self.surfaces.as_ref().filter(|s| {
            s.color_sig == color_sig
                && s.synth_frames.len() == gen_cnt
                && s.overlay_sigs.len() == overlays.len()
                && s.overlay_sigs
                    .iter()
                    .zip(overlays)
                    .all(|(&sig, ov)| surface_shape(&ov.0.texture).1 == sig)
        }) {
            return Some(Arc::clone(existing));
        }
        let (ov_descs, ov_sigs): (Vec<_>, Vec<_>) = overlays
            .iter()
            .map(|ov| surface_shape(&ov.0.texture))
            .unzip();

        let tex_desc = d3d12::D3D12_RESOURCE_DESC {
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
            Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let native_copy = fg_texture(&tex_desc, STATE_PICTURE_IDLE)?;
        let mut synth_frames = Vec::with_capacity(gen_cnt as usize);
        for _ in 0..gen_cnt {
            synth_frames.push(fg_texture(&tex_desc, STATE_PICTURE_IDLE)?);
        }
        let mut overlay_planes = Vec::with_capacity(ov_descs.len());
        for (mut ov_desc, ov_meta) in ov_descs.into_iter().zip(overlays) {
            ov_desc.Alignment = 0;
            ov_desc.Flags = d3d12::D3D12_RESOURCE_FLAG_NONE;
            let tex = fg_texture(&ov_desc, STATE_OVERLAY_IDLE)?;
            overlay_planes.push((tex, ov_meta.1));
        }

        let fresh = Arc::new(OutputSurfaces {
            native_copy,
            synth_frames,
            overlay_planes,
            color_sig,
            overlay_sigs: ov_sigs,
        });
        if let Some(old) = self.surfaces.replace(Arc::clone(&fresh)) {
            self.defer_drop(Box::new(old));
        }
        Some(fresh)
    }
}

fn build_fg_feature(cmd: &d3d12::ID3D12GraphicsCommandList, key: FeatureKey) -> Option<FgFeature> {
    let _zone = pegasus_tracy::zone!("pegasus FG build_feature");
    if let Some(host) = host::host() {
        host.log_video_memory("before FG feature create");
    }
    let backend = match key.provider_kind {
        FgProvider::Xess => None, // exclusive proxy, never a legacy pacer feature
        FgProvider::Dlss => {
            build_ngx_fg(cmd, key.color_sig, key.render_dims).map(ActiveBackend::DlssG)
        }
        FgProvider::Fsr => match crate::fsrfg::Context::make(
            [key.color_sig.0, key.color_sig.1],
            dxgi::DXGI_FORMAT(key.color_sig.2),
            key.render_dims,
            key.fsr_flags,
        ) {
            Ok(ctx) => Some(ActiveBackend::FsrFg(ctx)),
            Err(err_msg) => {
                tracing::error!(
                    color = format_args!("{}x{} fmt={}", key.color_sig.0, key.color_sig.1, key.color_sig.2),
                    render = format_args!("{}x{}", key.render_dims[0], key.render_dims[1]),
                    flags = format_args!("{:#x}", key.fsr_flags),
                    error = %err_msg,
                    "pegasus FSR-FG context create failed"
                );
                None
            }
        },
    };
    if let Some(host) = host::host() {
        host.log_video_memory("after FG feature create");
    }
    let backend = backend?;
    STAT_FEATURES_BUILT[key.provider_kind.slot()].fetch_add(1, Ordering::Relaxed);
    match &backend {
        ActiveBackend::DlssG(_) => tracing::info!(
            color = format_args!(
                "{}x{} fmt={}",
                key.color_sig.0, key.color_sig.1, key.color_sig.2
            ),
            render = format_args!("{}x{}", key.render_dims[0], key.render_dims[1]),
            gen_each = extra_frames(),
            "pegasus DLSS-G feature created"
        ),
        ActiveBackend::FsrFg(ctx) => {
            *lock_unpoison(&FSR_ACTIVE_VER) = Some(ctx.provider.clone());
            tracing::info!(
                color = format_args!("{}x{} fmt={}", key.color_sig.0, key.color_sig.1, key.color_sig.2),
                render = format_args!("{}x{}", key.render_dims[0], key.render_dims[1]),
                provider = %ctx.provider,
                vram_mb = ctx.memory >> 20,
                "pegasus FSR-FG context created"
            );
        }
    }
    Some(FgFeature { backend, key })
}

fn build_ngx_fg(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    color_sig: (u32, u32, i32),
    render_dims: [u32; 2],
) -> Option<NgxFgHandle> {
    let runtime = dlss::runtime()?;
    let _ngx_guard = dlss::ngx_guard();
    let mut raw_params = std::ptr::null_mut();
    // SAFETY: valid NGX parameter allocator under `dlss::ngx_guard()`.
    let alloc_rc = unsafe { (runtime.allocate)(&mut raw_params) };
    if !dlss::succeeded(alloc_rc) || raw_params.is_null() {
        tracing::error!(rc = %dlss::rc_text(alloc_rc), "pegasus DLSS-G: parameter allocation failed");
        return None;
    }
    let map = ParamTable {
        params: raw_params,
        layout: runtime.layout,
    };
    for (k, v) in [
        (c"CreationNodeMask", 1u32),
        (c"VisibilityNodeMask", 1u32),
        (c"Width", color_sig.0),
        (c"Height", color_sig.1),
        (c"DLSSG.BackbufferFormat", color_sig.2 as u32),
        (c"DLSSG.InternalWidth", render_dims[0]),
        (c"DLSSG.InternalHeight", render_dims[1]),
        (c"DLSSG.DynamicResolution", 0u32),
    ] {
        map.set_u32(k, v);
    }

    let mut handle = std::ptr::null_mut();
    // SAFETY: open command list, live parameter map, and out-handle pointer.
    let rc = unsafe { (runtime.create)(cmd.as_raw(), NGX_FEAT_FRAME_GEN, raw_params, &mut handle) };
    if !dlss::succeeded(rc) || handle.is_null() {
        // SAFETY: parameter map allocated above.
        unsafe { (runtime.destroy)(raw_params) };
        if crate::low_vram::is_out_of_vram_result(rc) {
            tracing::warn!(
                rc = %dlss::rc_text(rc),
                color = format_args!("{}x{} fmt={}", color_sig.0, color_sig.1, color_sig.2),
                render = format_args!("{}x{}", render_dims[0], render_dims[1]),
                "pegasus DLSS-G: non-fatal VRAM warning (OutOfGPUMemory/eWarnOutOfVRAM); falling back to native present"
            );
            crate::heaps::trim_card_spares(0);
        } else {
            tracing::error!(
                rc = %dlss::rc_text(rc),
                color = format_args!("{}x{} fmt={}", color_sig.0, color_sig.1, color_sig.2),
                render = format_args!("{}x{}", render_dims[0], render_dims[1]),
                "pegasus DLSS-G: feature creation failed"
            );
        }
        return None;
    }
    Some(NgxFgHandle {
        handle_raw: handle as usize,
        params_raw: raw_params as usize,
    })
}

struct DlssGEvalParams<'a> {
    ngx_fg: &'a NgxFgHandle,
    surfs: &'a OutputSurfaces,
    frame_in: &'a FrameInputs,
    cam: &'a CameraTransform,
    clip_to_prev: [[f32; 4]; 4],
    prev_to_clip: [[f32; 4]; 4],
    reset_hist: bool,
    multi_count: u32,
    hudless: Option<&'a d3d12::ID3D12Resource>,
}

fn eval_dlss_g(
    cmd: &d3d12::ID3D12GraphicsCommandList,
    ep: &DlssGEvalParams,
    frame_idx_1based: u32,
) -> u32 {
    let Some(runtime) = dlss::runtime() else {
        return 0xBAD0_0000u32;
    };
    let map = ParamTable {
        params: ep.ngx_fg.params_raw as *mut NgxParameter,
        layout: runtime.layout,
    };
    let (inputs, cam) = (ep.frame_in, ep.cam);
    let view_to_clip = mat4_to_f32(&cam.cam_to_clip);
    let clip_to_view = mat4_to_f32(&cam.clip_to_cam);
    let ident: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let [right, up, forward, pos] = cam.world_basis();
    let rw = inputs.render_dims[0].max(1) as f32;
    let rh = inputs.render_dims[1].max(1) as f32;
    let nz = |v: f32| if v == 0.0 { 1.0 } else { v };

    let _ngx_guard = dlss::ngx_guard();
    let null_res = std::ptr::null_mut();
    for (k, res) in [
        (c"DLSSG.Backbuffer", ep.surfs.native_copy.as_raw()),
        (c"DLSSG.MVecs", inputs.surfaces.vectors.as_raw()),
        (c"DLSSG.Depth", inputs.surfaces.depth.as_raw()),
        (
            c"DLSSG.HUDLess",
            ep.hudless.map_or(null_res, d3d12::ID3D12Resource::as_raw),
        ),
        (c"DLSSG.UI", null_res),
        (c"DLSSG.UIAlpha", null_res),
        (c"DLSSG.BidirectionalDistortionField", null_res),
        (
            c"DLSSG.OutputInterpolated",
            ep.surfs.synth_frames[frame_idx_1based as usize - 1].as_raw(),
        ),
        (c"DLSSG.OutputReal", null_res),
        (c"DLSSG.OutputDisableInterpolation", null_res),
    ] {
        map.set_resource(k, res);
    }

    for (k, mat_ptr) in [
        (c"DLSSG.CameraViewToClip", view_to_clip.as_ptr().cast()),
        (c"DLSSG.ClipToCameraView", clip_to_view.as_ptr().cast()),
        (c"DLSSG.ClipToLensClip", ident.as_ptr().cast()),
        (c"DLSSG.ClipToPrevClip", ep.clip_to_prev.as_ptr().cast()),
        (c"DLSSG.PrevClipToClip", ep.prev_to_clip.as_ptr().cast()),
    ] {
        map.set_pointer(k, mat_ptr);
    }

    let f32_params: [(&CStr, f32); 22] = [
        (c"DLSSG.JitterOffsetX", 2.0 * inputs.jitter_px[0] / rw),
        (c"DLSSG.JitterOffsetY", -2.0 * inputs.jitter_px[1] / rh),
        (c"DLSSG.MvecScaleX", nz(inputs.mv_scale[0])),
        (c"DLSSG.MvecScaleY", nz(inputs.mv_scale[1])),
        (c"DLSSG.CameraPinholeOffsetX", 0.0),
        (c"DLSSG.CameraPinholeOffsetY", 0.0),
        (c"DLSSG.CameraPosX", pos[0]),
        (c"DLSSG.CameraPosY", pos[1]),
        (c"DLSSG.CameraPosZ", pos[2]),
        (c"DLSSG.CameraUpX", up[0]),
        (c"DLSSG.CameraUpY", up[1]),
        (c"DLSSG.CameraUpZ", up[2]),
        (c"DLSSG.CameraRightX", right[0]),
        (c"DLSSG.CameraRightY", right[1]),
        (c"DLSSG.CameraRightZ", right[2]),
        (c"DLSSG.CameraFwdX", forward[0]),
        (c"DLSSG.CameraFwdY", forward[1]),
        (c"DLSSG.CameraFwdZ", forward[2]),
        (c"DLSSG.CameraNear", cam.z_near),
        (c"DLSSG.CameraFar", cam.z_far),
        (c"DLSSG.CameraFOV", cam.fov_rad),
        (c"DLSSG.CameraAspectRatio", cam.aspect_ratio),
    ];
    for (k, val) in f32_params {
        map.set_f32(k, val);
    }

    let u32_params: [(&CStr, u32); 19] = [
        (c"DLSSG.MultiFrameCount", ep.multi_count),
        (c"DLSSG.MultiFrameIndex", frame_idx_1based),
        (
            c"DLSSG.ColorBuffersHDR",
            u32::from(ep.surfs.color_sig.2 == dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT.0),
        ),
        (c"DLSSG.DepthInverted", u32::from(inputs.inv_depth)),
        (c"DLSSG.CameraMotionIncluded", 1),
        (
            c"DLSSG.Reset",
            u32::from(ep.reset_hist && frame_idx_1based == 1),
        ),
        (c"DLSSG.NotRenderingGameFrames", 0),
        (c"DLSSG.OrthoProjection", 0),
        (c"DLSSG.MvecDilated", 0),
        (c"DLSSG.MvecJittered", u32::from(inputs.mv_jittered)),
        (c"DLSSG.MenuDetectionEnabled", 0),
        (c"DLSSG.MVecsSubrectBaseX", 0),
        (c"DLSSG.MVecsSubrectBaseY", 0),
        (c"DLSSG.MVecsSubrectWidth", inputs.mv_dims[0]),
        (c"DLSSG.MVecsSubrectHeight", inputs.mv_dims[1]),
        (c"DLSSG.DepthSubrectBaseX", 0),
        (c"DLSSG.DepthSubrectBaseY", 0),
        (c"DLSSG.DepthSubrectWidth", inputs.render_dims[0]),
        (c"DLSSG.DepthSubrectHeight", inputs.render_dims[1]),
    ];
    for (k, val) in u32_params {
        map.set_u32(k, val);
    }

    // SAFETY: open command list, live NGX handle, and stack-live camera matrices through call return.
    unsafe {
        (runtime.evaluate)(
            cmd.as_raw(),
            ep.ngx_fg.handle_raw as *const c_void,
            map.params,
            std::ptr::null(),
        )
    }
}

/// NGX numbers outputs from one. Stop on the first error and leave restoration
/// of all surfaces to the common presentation path.
fn evaluate_frames(count: u32, evaluate: impl FnMut(u32) -> u32) -> Option<String> {
    let rc = (1..=count).map(evaluate).find(|&rc| !dlss::succeeded(rc))?;
    if crate::low_vram::is_out_of_vram_result(rc) {
        static WARNED_FG_VRAM: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_FG_VRAM.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                rc = %dlss::rc_text(rc),
                "pegasus DLSS-G: non-fatal VRAM warning (OutOfGPUMemory/eWarnOutOfVRAM); presenting native frame"
            );
        }
        crate::heaps::trim_card_spares(0);
    }
    Some(format_eval_failure(rc))
}

#[test]
fn evaluation_stops_at_the_first_rejected_frame() {
    let mut indices = Vec::new();
    assert_eq!(
        evaluate_frames(3, |i| {
            indices.push(i);
            1
        }),
        None
    );
    assert_eq!(indices, [1, 2, 3]);
    indices.clear();
    let failure = evaluate_frames(3, |i| {
        indices.push(i);
        if i == 2 { 0xBAD0_0005 } else { 1 }
    });
    assert_eq!(failure, Some(format_eval_failure(0xBAD0_0005)));
    assert_eq!(indices, [1, 2]);
}

fn format_eval_failure(rc: u32) -> String {
    format!("NGX FG evaluation failed: {}", dlss::rc_text(rc))
}

/// Overlay plane passed alongside the main presented color texture.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, dxgi::DXGI_FORMAT);

pub(crate) fn ordered_depth_failure(provider: FgProvider, reason: String) {
    if provider == FgProvider::Xess {
        xess::fail(reason);
    } else {
        disable_provider(provider, reason);
    }
}

fn disable_provider(provider_kind: FgProvider, reason: String) {
    if DISABLED_WHY[provider_kind.slot()]
        .set(reason.clone())
        .is_ok()
    {
        let fallback = if REQ_GEN.load(Ordering::Relaxed) == 0 {
            "other provider may take over"
        } else {
            "presenting native frames directly"
        };
        tracing::error!(
            provider = provider_kind.label(),
            reason,
            fallback,
            "pegasus FG disabled for session"
        );
    }
}

fn clear_cached_inputs() {
    lock_unpoison(&PENDING_BY_LIST).clear();
    HAS_PENDING_INPUTS.store(false, Ordering::Relaxed);
    *lock_unpoison(&READY_INPUTS) = None;
    *lock_unpoison(&INPUT_CACHE) = None;
}

fn reconcile_session(
    session_opt: &mut Option<PacerSession>,
    gpu_host: &Host,
    sc: &win_dxgi::IDXGISwapChain3,
    win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    (provider_kind, target_n): (FgProvider, u32),
) -> u32 {
    let cur_n = extra_frames();
    if target_n == cur_n && (target_n == 0 || active_provider() == Some(provider_kind)) {
        return cur_n;
    }
    if target_n == 0 {
        if let Some(mut sess) = session_opt.take() {
            sess.flush_remaining(gpu_host);
            sess.drain_gpu();
        }
        clear_cached_inputs();
        LIVE_COUNT.store(0, Ordering::Relaxed);
        LIVE_GEN.store(0, Ordering::Relaxed);
        tracing::info!("pegasus FG turned off");
        return 0;
    }

    match session_opt {
        Some(sess) => {
            sess.need_reset = true;
            sess.prev_cam = None;
            sess.consecutive_fails = 0;
        }
        None => {
            clear_cached_inputs();
            let Some(sess) = PacerSession::init(gpu_host, sc, win_spec) else {
                disable_provider(provider_kind, String::from("fence creation failed"));
                return 0;
            };
            *session_opt = Some(sess);
            static SPAWN_PACER: Once = Once::new();
            SPAWN_PACER.call_once(|| {
                let _ = std::thread::Builder::new()
                    .name(String::from("pegasus-frame-pacer"))
                    .spawn(pacer_thread_main);
            });
        }
    }

    LIVE_COUNT.store(target_n, Ordering::Relaxed);
    LIVE_GEN.store(provider_kind.slot() as u32 + 1, Ordering::Relaxed);
    tracing::info!(
        provider = provider_kind.label(),
        gen_each = target_n,
        rate_x = target_n + 1,
        "pegasus FG active"
    );
    target_n
}

/// Handles a title Present call under Frame Generation.
/// Returns `true` if PegasusVI took ownership of presenting the generated + native sequence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn present(
    gpu_host: &Host,
    sc: &win_dxgi::IDXGISwapChain3,
    shown_tex: &crate::resource::HostTexture,
    overlays: &[Over],
    color_dims: [u32; 2],
    win_dims: [u32; 2],
    swap_fmt: dxgi::DXGI_FORMAT,
    force_plain: bool,
    (provider_kind, req_n): (FgProvider, u32),
    world_override: Option<&d3d12::ID3D12Resource>,
    hudless_tex: Option<d3d12::ID3D12Resource>,
) -> bool {
    if provider_kind == FgProvider::Xess {
        return false;
    }
    if req_n == 0 && extra_frames() == 0 {
        return false;
    }

    let mut guard = lock_unpoison(&SESSION_LOCK);
    let _zone = pegasus_tracy::zone!("pegasus FG present");
    let gen_cnt = reconcile_session(
        &mut guard,
        gpu_host,
        sc,
        (win_dims, swap_fmt),
        (provider_kind, req_n),
    );
    crate::reflex::set_fg_active(gen_cnt > 0);
    if gen_cnt == 0 {
        return false;
    }
    let Some(sess) = guard.as_mut() else {
        return false;
    };

    if sess.swap != *sc {
        sess.swap = sc.clone();
    }
    sess.flush_remaining(gpu_host);
    sess.win_spec = (win_dims, swap_fmt);
    STAT_NATIVE_FRAMES.fetch_add(1, Ordering::Relaxed);

    let now = Instant::now();
    if let Some(prev_t) = sess.prev_present_at.replace(now) {
        sess.last_raw_step = now.duration_since(prev_t);
        sess.smoothed_interval = smooth_frame_interval(sess.smoothed_interval, sess.last_raw_step);
    }

    let inputs_opt = lock_unpoison(&READY_INPUTS).take().filter(|i| !i.xess);
    let has_inputs = inputs_opt.is_some();
    let bypass = |s: &mut PacerSession, stat: &atomic::AtomicU64| {
        stat.fetch_add(1, Ordering::Relaxed);
        s.need_reset = true;
        s.prev_cam = None;
        false
    };

    if force_plain || movie_gate_active() {
        let reason = if force_plain {
            BypassReason::ForcePlain
        } else {
            BypassReason::MovieGate
        };
        sess.record_bypass_streak(has_inputs, reason, provider_kind, gen_cnt);
        return bypass(sess, &STAT_BYPASSED);
    }
    let Some(inputs) = inputs_opt else {
        sess.bypass_streak.note_non_3d();
        return bypass(sess, &STAT_NO_INPUT);
    };
    let Some(cam) = inputs
        .cam_snapshot
        .as_ref()
        .and_then(|c| CameraTransform::from_inputs(c, &inputs))
    else {
        static WARNED_CAM: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_CAM.swap(true, Ordering::Relaxed) {
            tracing::warn!(camera = ?inputs.cam_snapshot, planes = ?inputs.clip_planes, fov = inputs.fov_rad, "pegasus FG: camera mismatch");
        }
        sess.record_bypass_streak(true, BypassReason::NoCam, provider_kind, gen_cnt);
        return bypass(sess, &STAT_NO_CAM);
    };
    static LOGGED_FIRST_INPUTS: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if !LOGGED_FIRST_INPUTS.swap(true, Ordering::Relaxed) {
        tracing::debug!(
            camera = ?inputs.cam_snapshot,
            render = format_args!("{}x{}", inputs.render_dims[0], inputs.render_dims[1]),
            motion_vectors = format_args!(
                "{}x{} scale {} {}",
                inputs.mv_dims[0],
                inputs.mv_dims[1],
                inputs.mv_scale[0],
                inputs.mv_scale[1]
            ),
            jitter = format_args!("{} {}", inputs.jitter_px[0], inputs.jitter_px[1]),
            depth_inverted = inputs.inv_depth,
            picture = format_args!("{}x{} format {}", color_dims[0], color_dims[1], swap_fmt.0),
            window = format_args!("{}x{}", win_dims[0], win_dims[1]),
            planes_over = overlays.len(),
            "pegasus FG: first frame with inputs"
        );
    }

    let pq_world = crate::planes::world_is_pq();
    let fail_counter = &STAT_FAILS[provider_kind.slot()];
    let color_sig = (color_dims[0], color_dims[1], swap_fmt.0);
    let feat_key = FeatureKey {
        provider_kind,
        color_sig,
        render_dims: inputs.render_dims,
        fsr_flags: if provider_kind == FgProvider::Fsr {
            crate::fsrfg::flags(
                inputs.inv_depth,
                inputs.mv_jittered,
                inputs.mv_at_output,
                swap_fmt,
                pq_world,
            )
        } else {
            0
        },
    };
    if sess.rejected_key == Some(feat_key) {
        sess.record_bypass_streak(true, BypassReason::EvalFail, provider_kind, gen_cnt);
        return bypass(sess, fail_counter);
    }

    let Some(surfs) = sess.ensure_surfaces(color_dims, swap_fmt, gen_cnt as usize, overlays) else {
        disable_provider(
            provider_kind,
            String::from("output surface allocation failed"),
        );
        return bypass(sess, fail_counter);
    };

    let reset_hist = sess.need_reset || inputs.reset_hist || sess.prev_cam.is_none();
    let prev_cam = sess.prev_cam.unwrap_or(cam);
    let mut active_feat = sess.active_feat.clone().filter(|f| f.key == feat_key);
    let mut newly_built = None;
    let mut eval_err: Option<String> = None;

    let raw_sc = sess.swap.as_raw();
    let delta_ms = sess.last_raw_step.as_secs_f32() * 1000.0;
    let effective_hudless = if overlays.is_empty() {
        hudless_tex
    } else {
        None
    };

    let submitted_ok = sess.execute(gpu_host, |cmd, cmd_v7| {
        if active_feat.is_none() {
            newly_built = Some(build_fg_feature(cmd, feat_key).map(Arc::new));
            active_feat = newly_built.clone().flatten();
        }
        // SAFETY: open command list, live title & FG surfaces with matching resource states.
        unsafe {
            let (mut pre_b, mut post_b) = if world_override.is_none() {
                crate::barriers::bracket(shown_tex, crate::barriers::ACCESS_COPY_SOURCE)
            } else {
                (Vec::new(), Vec::new())
            };
            for ov in overlays {
                let (a, b) = crate::barriers::bracket(ov.0, crate::barriers::ACCESS_COPY_SOURCE);
                pre_b.extend(a);
                post_b.extend(b);
            }
            if !pre_b.is_empty() {
                if let Some(v7) = cmd_v7 {
                    crate::barriers::record_textures_v7(v7, &pre_b);
                } else {
                    crate::barriers::record_textures(cmd, &pre_b);
                }
            }
            cmd.ResourceBarrier(&[host::transition(
                &surfs.native_copy,
                STATE_PICTURE_IDLE,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            let world_src = world_override.unwrap_or(&shown_tex.texture);
            cmd.CopyResource(&surfs.native_copy, world_src);
            for ((dst_ov, _), src_ov) in surfs.overlay_planes.iter().zip(overlays) {
                cmd.ResourceBarrier(&[host::transition(
                    dst_ov,
                    STATE_OVERLAY_IDLE,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
                cmd.CopyResource(dst_ov, &src_ov.0.texture);
                cmd.ResourceBarrier(&[host::transition(
                    dst_ov,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    STATE_OVERLAY_IDLE,
                )]);
            }
            if !post_b.is_empty() {
                if let Some(v7) = cmd_v7 {
                    crate::barriers::record_textures_v7(v7, &post_b);
                } else {
                    crate::barriers::record_textures(cmd, &post_b);
                }
            }
            cmd.ResourceBarrier(&[host::transition(
                &surfs.native_copy,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);

            if let Some(feat) = &active_feat {
                let uav = d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                // Stack-backed barrier array (up to MAX_GENERATED_FRAMES = 5): zero heap allocs.
                let synth_n = surfs.synth_frames.len().min(MAX_GENERATED_FRAMES as usize);
                let mut batch: [d3d12::D3D12_RESOURCE_BARRIER; MAX_GENERATED_FRAMES as usize] =
                    std::array::from_fn(|_| d3d12::D3D12_RESOURCE_BARRIER::default());
                let mut transition_frames = |before, after| {
                    for (dst, tex) in batch[..synth_n].iter_mut().zip(&surfs.synth_frames) {
                        *dst = host::transition(tex, before, after);
                    }
                    cmd.ResourceBarrier(&batch[..synth_n]);
                };
                transition_frames(STATE_PICTURE_IDLE, uav);
                if let Some(hl) = &effective_hudless {
                    cmd.ResourceBarrier(&[host::transition(
                        hl,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }

                match &feat.backend {
                    ActiveBackend::DlssG(ngx_fg) => {
                        let ep = DlssGEvalParams {
                            ngx_fg,
                            surfs: &surfs,
                            frame_in: &inputs,
                            cam: &cam,
                            clip_to_prev: mat4_to_f32(&cam.reproject_clip_to(&prev_cam)),
                            prev_to_clip: mat4_to_f32(&prev_cam.reproject_clip_to(&cam)),
                            reset_hist,
                            multi_count: gen_cnt,
                            hudless: effective_hudless.as_ref(),
                        };
                        eval_err = evaluate_frames(gen_cnt, |idx| eval_dlss_g(cmd, &ep, idx));
                    }
                    ActiveBackend::FsrFg(ctx) => {
                        let [right, up, forward, pos] = cam.world_basis();
                        let fg_frame = crate::fsrfg::Frame {
                            swap_chain: raw_sc,
                            depth: &inputs.surfaces.depth,
                            vectors: &inputs.surfaces.vectors,
                            picture: &surfs.native_copy,
                            output: &surfs.synth_frames[0],
                            size: color_dims,
                            format: swap_fmt,
                            pq_color: pq_world,
                            render: inputs.render_dims,
                            jitter: inputs.jitter_px,
                            vectors_scale: inputs.mv_scale,
                            planes: inputs.clip_planes,
                            fov: inputs.fov_rad,
                            frame_ms: delta_ms,
                            reset: reset_hist,
                            position: pos,
                            up,
                            right,
                            forward,
                            hudless: effective_hudless.as_ref(),
                        };
                        eval_err = ctx.generate(cmd, &fg_frame).err();
                    }
                }

                transition_frames(uav, STATE_PICTURE_IDLE);
                if let Some(hl) = &effective_hudless {
                    cmd.ResourceBarrier(&[host::transition(
                        hl,
                        d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
            }

            cmd.ResourceBarrier(&[host::transition(
                &surfs.native_copy,
                d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                STATE_PICTURE_IDLE,
            )]);
        }
    });

    sess.defer_drop(Box::new((
        Arc::clone(&surfs),
        Arc::clone(&inputs.surfaces),
        active_feat.clone(),
        effective_hudless.clone(),
        world_override.cloned(),
    )));
    match newly_built {
        Some(Some(feat)) => {
            if let Some(old) = sess.active_feat.replace(feat) {
                sess.defer_drop(Box::new(old));
            }
        }
        Some(None) => sess.rejected_key = Some(feat_key),
        None => {}
    }

    if !submitted_ok {
        disable_provider(
            provider_kind,
            String::from("command list submission failed"),
        );
        sess.record_bypass_streak(true, BypassReason::EvalFail, provider_kind, gen_cnt);
        return bypass(sess, fail_counter);
    }

    if active_feat.is_none() || eval_err.is_some() {
        fail_counter.fetch_add(1, Ordering::Relaxed);
        sess.record_bypass_streak(true, BypassReason::EvalFail, provider_kind, gen_cnt);
        if let Some(err_str) = eval_err {
            static WARNED_EVAL: [atomic::AtomicBool; 2] = [
                atomic::AtomicBool::new(false),
                atomic::AtomicBool::new(false),
            ];
            if !WARNED_EVAL[provider_kind.slot()].swap(true, Ordering::Relaxed) {
                tracing::error!(provider = provider_kind.label(), error = %err_str, "pegasus FG evaluation failed (logged once)");
            }
            sess.consecutive_fails += 1;
            if sess.consecutive_fails >= CONSECUTIVE_FAIL_LIMIT {
                disable_provider(
                    provider_kind,
                    format!("{CONSECUTIVE_FAIL_LIMIT} consecutive failures; last: {err_str}"),
                );
            }
        }
        sess.need_reset = true;
        sess.prev_cam = None;
        sess.blit_and_present(gpu_host, FrameSlot::Native);
        return true;
    }

    sess.consecutive_fails = 0;
    sess.bypass_streak.note_generated();
    sess.need_reset = false;
    sess.prev_cam = Some(cam);
    STAT_RESETS.fetch_add(u64::from(reset_hist), Ordering::Relaxed);
    STAT_GEN[provider_kind.slot()].fetch_add(u64::from(gen_cnt), Ordering::Relaxed);

    sess.blit_and_present(gpu_host, FrameSlot::Synth(0));
    sess.gen_anchor = pace_from_made_enabled().then_some((sess.fence_seq, now));
    let sub_step = sess.smoothed_interval / (gen_cnt + 1);
    for k in 1..gen_cnt {
        sess.pending_presents
            .push_back((now + sub_step * k, FrameSlot::Synth(k as usize)));
    }
    sess.pending_presents
        .push_back((now + sub_step * gen_cnt, FrameSlot::Native));
    drop(guard);
    PACER_WAKE.notify_one();
    true
}

/// Flushes pending synthetic presents and drains the FG fence before a swap-chain resize.
pub(crate) fn release_before_resize() {
    // drain pacer before swap-chain resize
    crate::reflex::set_fg_active(false);
    let mut guard = lock_unpoison(&SESSION_LOCK);
    let Some(sess) = guard.as_mut() else { return };
    STAT_DROPPED_GEN.fetch_add(sess.pending_presents.len() as u64, Ordering::Relaxed);
    sess.pending_presents.clear();
    sess.gen_anchor = None;
    sess.need_reset = true;
    sess.prev_cam = None;
    sess.drain_gpu();
}

fn pace_from_made_enabled() -> bool {
    static PACE_FROM_MADE: OnceLock<bool> = OnceLock::new();
    let enabled = PACE_FROM_MADE.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_FG_PACE_MADE").map_or(true, |v| v.trim() != "0")
    });
    *enabled
}

fn clamp_frame_step(raw: Duration) -> Duration {
    raw.clamp(Duration::from_micros(4_000), Duration::from_micros(160_000))
}

/// Damped 12.5% EWMA (`7/8 prev + 1/8 bounded`) over native frame intervals.
///
/// Prevents a single fast/slow frame pair (`19 ms <-> 42 ms`) from violently swinging
/// `smoothed_interval` and self-amplifying into a period-2 present-pacing limit cycle,
/// while still converging cleanly within ~6-10 frames on genuine scene workload shifts.
fn smooth_frame_interval(prev: Duration, raw: Duration) -> Duration {
    let bounded = clamp_frame_step(raw);
    let blended_ns = (prev.as_nanos().saturating_mul(7) + bounded.as_nanos()) / 8;
    Duration::from_nanos(blended_ns.min(u128::from(u64::MAX)) as u64)
}

/// Minimum tail headroom left between the final paced `FrameSlot::Native` present and the
/// expected arrival of the next native frame (`1/6` of native period, clamped to `2..6 ms`).
///
/// Guarantees `FrameSlot::Native` finishes presenting on `pegasus-frame-pacer` before the next
/// native frame enters `dlssfg::present()`, eliminating `flush_remaining()` back-to-back
/// `swap.Present(0, 0)` flip-queue stalls on non-tearing (`4K->1440p` / VSync) swapchains.
fn tail_guard_for(interval: Duration) -> Duration {
    (interval / 6).clamp(Duration::from_millis(2), Duration::from_millis(6))
}

fn anchor_wait_cap(interval: Duration, gen_cnt: u32) -> Duration {
    let slot = interval / (gen_cnt.max(1) + 1);
    let guard_margin = Duration::from_millis(1).min(slot / 4);
    slot.saturating_sub(guard_margin)
}

/// Re-spaces every pending paced slot (`Synth(1..gen_cnt)` + `Native`) after `Synth(0)` finishes
/// on GPU at `anchor = started_at + elapsed`, strictly inside `[anchor, started_at + interval - tail_guard]`.
///
/// Unlike raw `*due_at += elapsed` (which added GPU latency ON TOP of `started_at + sub_step * gen_cnt`,
/// pushing `Native` to `started_at + interval - 1 ms` and colliding with the next frame), this keeps
/// remaining slots evenly spaced while ALWAYS preserving `tail_guard` before the next frame arrival.
fn reschedule_anchored_presents(
    started_at: Instant,
    elapsed: Duration,
    smoothed_interval: Duration,
    pending: &mut VecDeque<(Instant, FrameSlot)>,
) {
    let remaining = pending.len() as u32;
    if remaining == 0 {
        return;
    }
    let anchor = started_at + elapsed;
    let guard = tail_guard_for(smoothed_interval);
    let max_last_due = started_at + smoothed_interval.saturating_sub(guard);
    let ideal_step = smoothed_interval / (remaining + 1);
    let step = match max_last_due.checked_duration_since(anchor) {
        Some(avail) => (avail / remaining).min(ideal_step),
        None => Duration::ZERO,
    };
    for (idx, (due_at, _)) in pending.iter_mut().enumerate() {
        *due_at = anchor + step * (idx as u32 + 1);
    }
}

fn pacer_thread_main() {
    host::mark_frame_thread();
    let Some(gpu_host) = host::host() else { return };
    let mut guard = lock_unpoison(&SESSION_LOCK);
    loop {
        if let Some(sess) = guard.as_mut()
            && let Some((fence_target, started_at)) = sess.gen_anchor
        {
            // SAFETY: live fence.
            let gpu_done = unsafe { sess.fence.GetCompletedValue() } >= fence_target;
            let elapsed = started_at.elapsed();
            let queued = sess.pending_presents.len() as u32;
            let count = queued.max(extra_frames()).max(1);
            let max_shift = anchor_wait_cap(sess.smoothed_interval, count);
            if gpu_done || elapsed >= max_shift {
                sess.gen_anchor = None;
                let delta = elapsed.min(max_shift);
                reschedule_anchored_presents(
                    started_at,
                    delta,
                    sess.smoothed_interval,
                    &mut sess.pending_presents,
                );
            } else {
                let (next_guard, _) = PACER_WAKE
                    .wait_timeout(guard, Duration::from_micros(500))
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard = next_guard;
                continue;
            }
        }

        let next_due = guard
            .as_ref()
            .and_then(|s| s.pending_presents.front().map(|&(t, _)| t));
        guard = match next_due {
            None => PACER_WAKE.wait(guard).unwrap_or_else(|p| p.into_inner()),
            Some(due_at) => {
                let now = Instant::now();
                if due_at > now {
                    let rem = due_at - now;
                    const PRECISE_TAIL: Duration = Duration::from_micros(2_000);
                    if rem > PRECISE_TAIL {
                        PACER_WAKE
                            .wait_timeout(guard, rem - PRECISE_TAIL)
                            .unwrap_or_else(|p| p.into_inner())
                            .0
                    } else {
                        // Release `SESSION_LOCK` during the <=2 ms precision tail so a new
                        // native frame never stalls on the pacer, then re-verify `front()`
                        // under the lock before presenting.
                        drop(guard);
                        crate::frame::sleep_until_precise(due_at);
                        lock_unpoison(&SESSION_LOCK)
                    }
                } else {
                    if let Some(sess) = guard.as_mut()
                        && let Some((_, slot)) = sess.pending_presents.pop_front()
                    {
                        let _zone = pegasus_tracy::zone!("pegasus FG paced present");
                        sess.blit_and_present(gpu_host, slot);
                    }
                    guard
                }
            }
        };
    }
}

/// Emits periodic frame-generation telemetry (`feature = "diagnostics"`).
/// Computes interval deltas against previous monotonic counter snapshots so
/// `STAT_*` remain strictly cumulative for `F10` `state.json`.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    #[derive(Default)]
    struct ReportPrev {
        tick: Option<Instant>,
        gen_frames: [u64; 2],
        presents: u64,
        native_frames: u64,
        copied_in: u64,
        no_input: u64,
        no_cam: u64,
        bypassed: u64,
        fails: [u64; 2],
        resets: u64,
        late_kept: u64,
        dropped_gen: u64,
        orphans: u64,
    }
    static PREV: Mutex<ReportPrev> = Mutex::new(ReportPrev {
        tick: None,
        gen_frames: [0; 2],
        presents: 0,
        native_frames: 0,
        copied_in: 0,
        no_input: 0,
        no_cam: 0,
        bypassed: 0,
        fails: [0; 2],
        resets: 0,
        late_kept: 0,
        dropped_gen: 0,
        orphans: 0,
    });
    let mut prev = lock_unpoison(&PREV);
    let secs = prev
        .tick
        .replace(Instant::now())
        .map_or(0.0, |t| t.elapsed().as_secs_f64());
    if extra_frames() == 0 && STAT_NATIVE_FRAMES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let delta = |a: &atomic::AtomicU64, slot: &mut u64| -> f64 {
        let cur = a.load(Ordering::Relaxed);
        let d = cur.saturating_sub(*slot);
        *slot = cur;
        d as f64
    };
    let delta_u64 = |a: &atomic::AtomicU64, slot: &mut u64| -> u64 {
        let cur = a.load(Ordering::Relaxed);
        let d = cur.saturating_sub(*slot);
        *slot = cur;
        d
    };
    let per_sec = |v: f64| if secs > 0.0 { v / secs } else { 0.0 };
    let denom = frame_count.max(1.0);
    let dlss_i = FgProvider::Dlss.slot();
    let fsr_i = FgProvider::Fsr.slot();
    let mode_str = match (active_provider(), extra_frames()) {
        (Some(g), n) if n != 0 => format!("{} {}x", g.label(), n + 1),
        _ => String::from("off"),
    };
    let dlss_gen = delta(&STAT_GEN[dlss_i], &mut prev.gen_frames[dlss_i]);
    let fsr_gen = delta(&STAT_GEN[fsr_i], &mut prev.gen_frames[fsr_i]);
    let presents = delta(&STAT_PRESENTS, &mut prev.presents);
    let native = delta(&STAT_NATIVE_FRAMES, &mut prev.native_frames);
    let copied = delta(&STAT_COPIED_IN, &mut prev.copied_in);
    let no_input = delta(&STAT_NO_INPUT, &mut prev.no_input);
    let no_cam = delta(&STAT_NO_CAM, &mut prev.no_cam);
    let bypassed = delta(&STAT_BYPASSED, &mut prev.bypassed);
    let dlss_fail = delta(&STAT_FAILS[dlss_i], &mut prev.fails[dlss_i]);
    let fsr_fail = delta(&STAT_FAILS[fsr_i], &mut prev.fails[fsr_i]);
    let resets = delta(&STAT_RESETS, &mut prev.resets);
    let late = delta(&STAT_LATE_KEPT, &mut prev.late_kept);
    let dropped = delta(&STAT_DROPPED_GEN, &mut prev.dropped_gen);
    let orphans = delta_u64(&STAT_ORPHAN_LISTS, &mut prev.orphans);
    tracing::debug!(
        mode = %mode_str,
        dlss_gen_fps = format_args!("{:.1}", per_sec(dlss_gen)),
        fsr_gen_fps = format_args!("{:.1}", per_sec(fsr_gen)),
        present_fps = format_args!("{:.1}", per_sec(presents)),
        native_fps = format_args!("{:.1}", per_sec(native)),
        copies_pf = format_args!("{:.2}", copied / denom),
        no_input_pf = format_args!("{:.2}", no_input / denom),
        no_cam_pf = format_args!("{:.2}", no_cam / denom),
        bypassed_pf = format_args!("{:.2}", bypassed / denom),
        dlss_fail_pf = format_args!("{:.2}", dlss_fail / denom),
        fsr_fail_pf = format_args!("{:.2}", fsr_fail / denom),
        resets_pf = format_args!("{:.2}", resets / denom),
        late_pf = format_args!("{:.2}", late / denom),
        dropped_pf = format_args!("{:.2}", dropped / denom),
        orphans,
        dlss_feats = STAT_FEATURES_BUILT[dlss_i].load(Ordering::Relaxed),
        fsr_feats = STAT_FEATURES_BUILT[fsr_i].load(Ordering::Relaxed),
        input_pairs = STAT_INPUT_PAIRS.load(Ordering::Relaxed),
        "pegasus FG summary"
    );
}

/// Legacy Bink2 movie gate: **opt-in** (`PEGASUS_MOVIE_GATE=1|on|true`), defaulting to
/// `false`. Open-world GTA VI continuously plays in-world Bink2 TVs/billboards (~4/f),
/// which previously latched `LAST_VIDEO_MS` and permanently suppressed Multi-FG to 1x.
/// Genuine fullscreen pre-rendered FMVs do not run the 3D upscaler, so `READY_INPUTS`
/// (`STAT_NO_INPUT`) natively suspends FG without false positives.
fn movie_gate_enabled_from(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| {
        let t = val.trim();
        t == "1" || t.eq_ignore_ascii_case("on") || t.eq_ignore_ascii_case("true")
    })
}

fn movie_gate_active() -> bool {
    static GATE_ON: OnceLock<bool> = OnceLock::new();
    let on = *GATE_ON.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_MOVIE_GATE").ok();
        let enabled = movie_gate_enabled_from(raw.as_deref());
        tracing::info!(enabled, "pegasus FG: Bink2 fullscreen movie gate (opt-in)");
        enabled
    });
    on && crate::texevents::bink_written_within(500)
}

#[cfg(test)]
#[test]
fn failed_fg_eval_includes_ngx_result_name() {
    let line = format_eval_failure(0xBAD0_0005);
    assert!(line.contains("0xbad00005 (InvalidParameter:"));
    // The result must come right after the fixed lead-in, nothing in between; the
    // lead-in itself was reworded in the rewrite (was "an evaluation returned ").
    assert!(
        line.starts_with("NGX FG evaluation failed: 0xbad00005 (InvalidParameter: "),
        "{line}"
    );
    assert_eq!(
        line,
        "NGX FG evaluation failed: 0xbad00005 (InvalidParameter: parameter value/type invalid \
         or mandatory parameter omitted)"
    );
}

#[cfg(test)]
mod movie_gate_tests {
    use super::{BypassReason, BypassStreakTracker, CONSECUTIVE_BYPASS_WARN_THRESHOLD};

    #[test]
    fn movie_gate_defaults_off_and_supports_explicit_opt_in() {
        // Default off so in-world Bink2 TVs/billboards never suppress 3D Multi-FG.
        assert!(!super::movie_gate_enabled_from(None));
        assert!(!super::movie_gate_enabled_from(Some("")));
        assert!(!super::movie_gate_enabled_from(Some("0")));
        assert!(!super::movie_gate_enabled_from(Some(" off ")));
        assert!(!super::movie_gate_enabled_from(Some("FALSE")));
        // Explicit opt-in legacy override remains available.
        assert!(super::movie_gate_enabled_from(Some("1")));
        assert!(super::movie_gate_enabled_from(Some(" on ")));
        assert!(super::movie_gate_enabled_from(Some("TRUE")));
    }

    #[test]
    fn bypass_streak_warns_once_at_120_3d_frames_and_resets_on_non_3d_or_gen() {
        let mut tracker = BypassStreakTracker::default();
        // 119 bypassed 3D frames do not warn yet.
        for _ in 0..(CONSECUTIVE_BYPASS_WARN_THRESHOLD - 1) {
            assert_eq!(tracker.note_bypass(true, BypassReason::MovieGate), None);
        }
        // A generated frame resets the streak.
        tracker.note_generated();
        for _ in 0..(CONSECUTIVE_BYPASS_WARN_THRESHOLD - 1) {
            assert_eq!(tracker.note_bypass(true, BypassReason::NoCam), None);
        }
        // A non-3D frame (e.g. fullscreen FMV with `inputs_opt.is_none()`) resets the streak.
        assert_eq!(tracker.note_bypass(false, BypassReason::ForcePlain), None);
        for _ in 0..(CONSECUTIVE_BYPASS_WARN_THRESHOLD - 1) {
            assert_eq!(tracker.note_bypass(true, BypassReason::ForcePlain), None);
        }
        // 120th consecutive 3D bypass fires once with exact reason.
        assert_eq!(
            tracker.note_bypass(true, BypassReason::ForcePlain),
            Some((120, "force_plain"))
        );
        // Subsequent bypasses do not spam warnings.
        assert_eq!(tracker.note_bypass(true, BypassReason::EvalFail), None);
    }

    #[test]
    fn ask_clamps_to_most_generated_6x_and_allows_off() {
        let saved = super::requested_count();
        super::ask(0);
        assert_eq!(super::requested_count(), 0);
        super::ask(5);
        assert_eq!(super::requested_count(), 5);
        super::ask(99);
        assert_eq!(super::requested_count(), super::MAX_GENERATED_FRAMES);
        super::ask(saved);
    }
}

#[cfg(test)]
mod frame_pacer_tests {
    use super::{
        Duration, FrameSlot, Instant, VecDeque, anchor_wait_cap, clamp_frame_step,
        reschedule_anchored_presents, smooth_frame_interval, tail_guard_for,
    };

    #[test]
    fn frame_step_clamping_handles_extremes() {
        let cases = [
            (Duration::from_millis(1), Duration::from_millis(4)),
            (Duration::from_micros(33_333), Duration::from_micros(33_333)),
            (Duration::from_micros(66_667), Duration::from_micros(66_667)),
            (Duration::from_millis(120), Duration::from_millis(120)),
            (Duration::from_millis(250), Duration::from_millis(160)),
        ];
        for (input, expected) in cases {
            assert_eq!(clamp_frame_step(input), expected);
        }
    }

    #[test]
    fn anchor_cap_leaves_headroom_before_next_native_frame() {
        let intervals_us = [16_667u64, 33_333, 66_667, 160_000];
        for us in intervals_us {
            let period = Duration::from_micros(us);
            for gen_n in 1..=5u32 {
                let slot_step = period / (gen_n + 1);
                let limit = anchor_wait_cap(period, gen_n);
                assert!(slot_step * gen_n + limit < period);
                assert!(limit > Duration::ZERO);
            }
        }
        for (ms, n, expect_ms) in [(66u64, 1u32, 32u64), (34, 1, 16), (64, 3, 15)] {
            assert_eq!(
                anchor_wait_cap(Duration::from_millis(ms), n),
                Duration::from_millis(expect_ms)
            );
        }
    }

    #[test]
    fn anchored_reschedule_never_collides_with_next_native_frame() {
        let t0 = Instant::now();
        for period_ms in [16u64, 28, 34, 48] {
            let period = Duration::from_millis(period_ms);
            let guard = tail_guard_for(period);
            let deadline = t0 + period.saturating_sub(guard);
            for gen_cnt in 1..=5u32 {
                let max_shift = anchor_wait_cap(period, gen_cnt);
                for elapsed in [
                    Duration::ZERO,
                    Duration::from_millis(2),
                    max_shift / 2,
                    max_shift,
                ] {
                    let mut pending = VecDeque::new();
                    for k in 1..gen_cnt {
                        pending.push_back((t0, FrameSlot::Synth(k as usize)));
                    }
                    pending.push_back((t0, FrameSlot::Native));
                    reschedule_anchored_presents(t0, elapsed, period, &mut pending);

                    // Monotonic non-decreasing spacing, anchored >= t0 + elapsed,
                    // and final Native slot ALWAYS finishes >= tail_guard before next frame.
                    let mut prev = t0 + elapsed;
                    for &(due, _) in &pending {
                        assert!(
                            due >= prev,
                            "non-monotonic due for {period_ms}ms {gen_cnt}x"
                        );
                        prev = due;
                    }
                    let last = pending.back().unwrap().0;
                    assert!(
                        last <= deadline + Duration::from_micros(5),
                        "last={:?} exceeded deadline={:?} (period={period_ms}ms gen={gen_cnt} elapsed={elapsed:?})",
                        last.saturating_duration_since(t0),
                        deadline.saturating_duration_since(t0),
                    );
                }
            }
        }
    }

    #[test]
    fn smoothed_interval_damps_alternating_sawtooth_jitter() {
        // Feed an alternating 19 ms <-> 45 ms sawtooth (32 ms average): damped EWMA must keep
        // steady-state swing tightly bounded (<= 4 ms peak-to-peak, vs > 14 ms for 50/50 EWMA).
        let mut smoothed = Duration::from_millis(32);
        for _ in 0..20 {
            smoothed = smooth_frame_interval(smoothed, Duration::from_millis(19));
            let after_fast = smoothed;
            smoothed = smooth_frame_interval(smoothed, Duration::from_millis(45));
            let after_slow = smoothed;
            assert!(
                after_slow.abs_diff(after_fast) <= Duration::from_millis(4),
                "swing too wide: fast={after_fast:?} slow={after_slow:?}"
            );
        }
    }
}
