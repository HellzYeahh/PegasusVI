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

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::{self as win_dxgi, Common as dxgi};
use windows::Win32::System::Threading::{
    CreateEventW, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST, WaitForSingleObject,
};
use windows::core::Interface;

use crate::dlss::{self, NgxParameter, ParamTable};
use crate::host::{self, Host, HostList};
use crate::object::This;

#[allow(unused_imports)]
pub(crate) use crate::dlss::{CameraFrameParams, latest_camera_params};

pub(crate) mod xess;

/// Optional pre-present Frame Warp callback registered by native Frame Warp (`latewarp.rs`)
/// and invoked on `Host::present_queue` for every paced real & generated frame's HUD-less
/// world texture (`D3D12_RESOURCE_STATE_COMMON`, `ALLOW_UNORDERED_ACCESS`) right before
/// back-buffer copy/blit, UI overlay compositing, and `Present()`.
///
/// Arguments: `(cmd, world_tex, width, height, format, is_generated, slot_index, total_slots)`.
/// Contract: `world_tex` enters in `D3D12_RESOURCE_STATE_COMMON` and must be returned in
/// `D3D12_RESOURCE_STATE_COMMON`. Returns `true` if warp work was recorded.
#[allow(dead_code)]
pub(crate) type PrePresentWarpFn = fn(
    &d3d12::ID3D12GraphicsCommandList,
    &d3d12::ID3D12Resource,
    u32,
    u32,
    dxgi::DXGI_FORMAT,
    bool,
    u32,
    u32,
) -> bool;

static PRE_PRESENT_WARP_HOOK: atomic::AtomicUsize = atomic::AtomicUsize::new(0);

/// Registers (or clears with `None`) the pre-present Frame Warp hook for paced FG frames.
#[allow(dead_code)]
pub(crate) fn set_pre_present_warp_hook(hook: Option<PrePresentWarpFn>) {
    let raw = hook.map_or(0, |f| f as usize);
    PRE_PRESENT_WARP_HOOK.store(raw, Ordering::Release);
}

#[inline]
fn pre_present_warp_hook() -> Option<PrePresentWarpFn> {
    let raw = PRE_PRESENT_WARP_HOOK.load(Ordering::Acquire);
    if raw == 0 {
        None
    } else {
        // SAFETY: `PRE_PRESENT_WARP_HOOK` is only populated with valid `PrePresentWarpFn` pointers.
        Some(unsafe { std::mem::transmute::<usize, PrePresentWarpFn>(raw) })
    }
}

/// Zero-allocation stack-backed batch of legacy D3D12 transition barriers.
/// Skips no-op `before == after` transitions and flushes cleanly if capacity fills.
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

/// Presentation pacing policy for Multi-FG (`PEGASUS_FG_PACING=spaced|burst`, default `spaced`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FgPacingMode {
    /// Evenly spaces synthesized + native frames across the damped EMA base GPU interval.
    Spaced,
    /// Presents synthesized + native frames back-to-back immediately on `eval_fence` completion.
    Burst,
}

impl FgPacingMode {
    const fn label(self) -> &'static str {
        match self {
            Self::Spaced => "spaced",
            Self::Burst => "burst",
        }
    }

    fn parse_env(raw: Option<&str>) -> (Self, bool) {
        let Some(val) = raw else {
            return (Self::Spaced, true);
        };
        let t = val.trim();
        if t.is_empty()
            || t.eq_ignore_ascii_case("spaced")
            || t.eq_ignore_ascii_case("even")
            || t.eq_ignore_ascii_case("smooth")
            || t.eq_ignore_ascii_case("default")
        {
            (Self::Spaced, true)
        } else if t.eq_ignore_ascii_case("burst")
            || t.eq_ignore_ascii_case("immediate")
            || t.eq_ignore_ascii_case("unpaced")
        {
            (Self::Burst, true)
        } else {
            (Self::Spaced, false)
        }
    }
}

fn fg_pacing_mode() -> FgPacingMode {
    static MODE: OnceLock<FgPacingMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_FG_PACING").ok();
        let (mode, recognized) = FgPacingMode::parse_env(raw.as_deref());
        if !recognized && let Some(val) = raw.as_deref() {
            tracing::warn!(
                raw = val,
                fallback = mode.label(),
                "pegasus FG: unrecognized PEGASUS_FG_PACING value (expected spaced|burst), defaulting to spaced"
            );
        }
        mode
    })
}

/// Returns the active FG present-pacing mode label (`"spaced"` or `"burst"`).
pub(crate) fn pacing_mode_label() -> &'static str {
    fg_pacing_mode().label()
}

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
// Both `queues[MAIN]` and `Host::present_queue` are DIRECT queues; resting FG output and
// overlay textures in `COMMON` guarantees strict D3D12 cross-queue legality with zero debug errors.
const STATE_PICTURE_IDLE: d3d12::D3D12_RESOURCE_STATES = d3d12::D3D12_RESOURCE_STATE_COMMON;
const STATE_OVERLAY_IDLE: d3d12::D3D12_RESOURCE_STATES = d3d12::D3D12_RESOURCE_STATE_COMMON;

/// Upper bound (ms) when waiting on GPU eval/present fences inside the FG pacer or resize drain.
const FG_FENCE_WAIT_MS: u32 = 2_000;

/// Number of ping-pong FG output surface slots.
///
/// Using 2 slots lets `Host::present_queue` finish blitting & presenting Frame `N`'s
/// `Native` output concurrently while `queues[MAIN]` runs Copy + `DLSS-G`/`FSR-FG` for
/// Frame `N+1` into the opposite slot — preventing 8 GiB / low-VRAM GPUs from stalling
/// `rage-render-main` on `PACER_IDLE` mid-frame (~16–66 MiB total extra VRAM).
/// Set `PEGASUS_FG_SINGLE_SLOT=1` to force 1 slot on ultra-constrained systems.
fn fg_surface_slot_count(single_slot_override: bool) -> usize {
    if single_slot_override { 1 } else { 2 }
}

fn single_slot_override_enabled() -> bool {
    static SINGLE_SLOT: OnceLock<bool> = OnceLock::new();
    *SINGLE_SLOT.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_FG_SINGLE_SLOT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "on" | "true" | "yes"))
    })
}

/// Bounded FIFO of submitted post-`DLSS-G`/`FSR-FG` `eval_fence` values used to pace native
/// frame arrivals strictly against complete GPU frames (`Render + FG`) without ever allowing
/// DWM/DXGI `Present()` latency to drop a fence and trigger a `[C, 2G - C]` limit cycle.
#[derive(Default)]
struct EvalFencePacer {
    in_flight: VecDeque<u64>,
}

impl EvalFencePacer {
    fn prune(&mut self, completed: u64) {
        while self.in_flight.front().is_some_and(|&f| f <= completed) {
            self.in_flight.pop_front();
        }
    }

    fn fence_to_wait(&mut self, max_in_flight: usize, completed: u64) -> Option<u64> {
        self.prune(completed);
        if max_in_flight == 0 || self.in_flight.len() < max_in_flight {
            return None;
        }
        let idx = self.in_flight.len() - max_in_flight;
        self.in_flight.get(idx).copied()
    }

    fn record_submitted(&mut self, fence: u64, completed: u64) {
        self.prune(completed);
        if fence == 0 || self.in_flight.back().is_some_and(|&last| last >= fence) {
            return;
        }
        while self.in_flight.len() >= 8 {
            self.in_flight.pop_front();
        }
        self.in_flight.push_back(fence);
    }

    fn clear(&mut self) {
        self.in_flight.clear();
    }
}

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
    pub(crate) movie_gate_mode: &'static str,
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
        movie_gate_mode: movie_gate_mode().label(),
        movie_gate_active: movie_gate_active(),
    }
}

const CONSECUTIVE_BYPASS_WARN_THRESHOLD: u32 = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BypassReason {
    ForcePlain,
    MovieGate,
    MenuPause,
    NoCam,
    EvalFail,
}

impl BypassReason {
    const fn label(self) -> &'static str {
        match self {
            Self::ForcePlain => "force_plain",
            Self::MovieGate => "movie_gate",
            Self::MenuPause => "menu_pause",
            Self::NoCam => "no_cam",
            Self::EvalFail => "eval_fail",
        }
    }
}

/// Parses `PEGASUS_FG_MENU_PAUSE` (default `true`: auto-pause FG cleanly in menus,
/// pause screens, and unfocused alt-tab windows).
fn parse_menu_pause_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[inline]
fn menu_pause_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_FG_MENU_PAUSE").ok();
        parse_menu_pause_env(raw.as_deref())
    })
}

/// Pure auto-pause predicate for Frame Generation in menus, pause screens, and
/// unfocused background windows.
///
/// - Interactive overlay menus (`F1` Settings / `F5` Trainer) pause FG unless the
///   player is holding `Space` to peek at live visuals.
/// - Title menu/pause state (`SceneState::Menu`) pauses FG cleanly.
/// - Unfocused windows pause FG cleanly alongside the 30 FPS background cap.
/// - The F2 performance HUD alone and normal 3D gameplay never trigger auto-pause.
pub(crate) fn should_auto_pause_fg(
    enabled: bool,
    interactive_menu_open: bool,
    menu_peeking: bool,
    scene_state: pegasus_core::inquisitor::SceneState,
    window_focused: bool,
) -> bool {
    if !enabled {
        return false;
    }
    let overlay_menu_active = interactive_menu_open && !menu_peeking;
    overlay_menu_active
        || scene_state == pegasus_core::inquisitor::SceneState::Menu
        || !window_focused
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
    let mut barriers: BarrierBatch<2> = BarrierBatch::new();
    // SAFETY: open command list; guest inputs are readable for copy and our snapshots rest in `STATE_INPUT_IDLE`.
    unsafe {
        barriers.push_transition(
            raw_cmd,
            &surfaces.depth,
            STATE_INPUT_IDLE,
            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
        );
        barriers.push_transition(
            raw_cmd,
            &surfaces.vectors,
            STATE_INPUT_IDLE,
            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
        );
        barriers.flush(raw_cmd);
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
        barriers.push_transition(
            raw_cmd,
            &surfaces.depth,
            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            STATE_INPUT_IDLE,
        );
        barriers.push_transition(
            raw_cmd,
            &surfaces.vectors,
            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            STATE_INPUT_IDLE,
        );
        barriers.flush(raw_cmd);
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

/// Flattened row-major view/projection matrices & world camera basis for `crate::rr` and `crate::dlss`.
pub(crate) struct ViewMatrices {
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
    pub(crate) axes: [[f32; 3]; 3],
    pub(crate) cam_origin: [f32; 3],
    pub(crate) tangents: [f32; 2],
    pub(crate) aspect: f32,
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
        cam_origin: axis(3),
        tangents: [(tan_v * f64::from(xform.aspect_ratio)) as f32, tan_v as f32],
        aspect: xform.aspect_ratio,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameSlot {
    Synth(usize),
    Native,
}

#[derive(Default)]
struct SurfaceSlot {
    surfaces: Option<Arc<OutputSurfaces>>,
    last_present_fence: u64,
    in_pacer_queue: bool,
}

struct FramePacket {
    surfs: Arc<OutputSurfaces>,
    slot_idx: usize,
    eval_fence: u64,
    gen_cnt: u32,
    reflex_token: crate::reflex::PresentFrameToken,
    interval: Duration,
    win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    swap: win_dxgi::IDXGISwapChain3,
    /// Anchored `(prev_frame_accum, curr_frame_accum)` mouse pose pair for this rendered frame
    /// so every Multi-FG slot interpolates `M_slot = prev + alpha * (curr - prev)` without tremor.
    pose_anchor: pegasus_core::warp_input::FramePoseAnchor,
}

// SAFETY: D3D12/DXGI COM interfaces held by `FramePacket` are free-threaded and owned exclusively
// by the pacer until retired after `present_fence` completion.
unsafe impl Send for FramePacket {}

struct PacerSession {
    // Field drop order matters: release SDK feature contexts (`active_feat`), command lists/allocators,
    // surface slots, and pending frame packets BEFORE releasing `swap` (`IDXGISwapChain3`).
    active_feat: Option<Arc<FgFeature>>,
    rejected_key: Option<FeatureKey>,
    /// Strictly ordered FIFO of GPU-evaluated frames awaiting paced presentation on `present_queue`.
    pending_frames: VecDeque<FramePacket>,
    eval_retire_queue: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    present_retire_queue: Vec<(u64, Box<dyn std::any::Any + Send>)>,
    /// Ping-pong FG output surface slots (2 default, 1 with `PEGASUS_FG_SINGLE_SLOT=1`).
    surface_slots: Vec<SurfaceSlot>,
    next_surface_slot: usize,
    eval_cmd_pool: Vec<CmdSlot>,
    present_cmd_pool: Vec<CmdSlot>,
    /// Signalled on `queues[MAIN]` after each Copy + DLSS-G/FSR-FG evaluation.
    eval_fence: d3d12::ID3D12Fence,
    eval_seq: u64,
    eval_pacer: EvalFencePacer,
    /// Signalled on `Host::present_queue` after each blit + overlay presentation list.
    present_fence: d3d12::ID3D12Fence,
    present_seq: u64,
    win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    pacer_active: bool,
    draining: bool,
    prev_present_at: Option<Instant>,
    smoothed_interval: Duration,
    prev_cam: Option<CameraTransform>,
    need_reset: bool,
    last_raw_step: Duration,
    consecutive_fails: u32,
    bypass_streak: BypassStreakTracker,
    swap: win_dxgi::IDXGISwapChain3,
}

// SAFETY: D3D12 COM objects and synchronized session state are accessed exclusively under `SESSION_LOCK`.
unsafe impl Send for PacerSession {}

static SESSION_LOCK: Mutex<Option<PacerSession>> = Mutex::new(None);
static PACER_WAKE: Condvar = Condvar::new();
static PACER_IDLE: Condvar = Condvar::new();
static DRAINING_FLAG: atomic::AtomicBool = atomic::AtomicBool::new(false);
/// `eval_fence` target of the oldest queued `FramePacket` waiting behind the currently-active
/// packet, read locklessly by `pacer_thread_main` to avoid building presentation backlog when
/// GPU frame time suddenly drops.
static NEXT_EVAL_READY_TARGET: atomic::AtomicU64 = atomic::AtomicU64::new(0);

fn wait_fence_event(fence: &d3d12::ID3D12Fence, target: u64, event: Option<HANDLE>) {
    if target == 0 {
        return;
    }
    // SAFETY: live D3D12 fence.
    if unsafe { fence.GetCompletedValue() } >= target {
        return;
    }
    if let Some(ev) = event {
        // SAFETY: live fence and auto-reset Win32 event handle.
        if unsafe { fence.SetEventOnCompletion(target, ev) }.is_ok() {
            // SAFETY: live Win32 event handle.
            unsafe {
                WaitForSingleObject(ev, FG_FENCE_WAIT_MS);
            }
            return;
        }
    }
    let deadline = Instant::now() + Duration::from_millis(u64::from(FG_FENCE_WAIT_MS));
    // SAFETY: live fence queried within bounded timeout.
    while unsafe { fence.GetCompletedValue() } < target && Instant::now() < deadline {
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Paces `rage-render-main` against the previous frame's post-DLSS-G/FSR-FG GPU completion
/// fence (`eval_fence`), returning wait duration in microseconds for hitch telemetry.
/// Never holds `SESSION_LOCK` while waiting.
pub(crate) fn wait_for_frame_pacing(max_in_flight: usize, event: Option<HANDLE>) -> u64 {
    if max_in_flight == 0 {
        return 0;
    }
    let wait_pair = {
        let mut guard = lock_unpoison(&SESSION_LOCK);
        let Some(sess) = guard.as_mut() else {
            return 0;
        };
        // SAFETY: live eval fence.
        let completed = unsafe { sess.eval_fence.GetCompletedValue() };
        sess.eval_pacer
            .fence_to_wait(max_in_flight, completed)
            .map(|target| (sess.eval_fence.clone(), target))
    };
    let Some((fence, target)) = wait_pair else {
        return 0;
    };
    let t0 = Instant::now();
    let _zone = pegasus_tracy::zone!("pegasus FG pace eval fence");
    wait_fence_event(&fence, target, event);
    t0.elapsed().as_micros() as u64
}

/// Waits for `pacer_thread_main` to finish its in-flight packet (and drop its `IDXGISwapChain3`
/// clone) while cancelling any queued packets. Returns `true` when the pacer is confirmed idle.
fn drain_pacer_under_lock(
    mut guard: sync::MutexGuard<'_, Option<PacerSession>>,
) -> (sync::MutexGuard<'_, Option<PacerSession>>, bool) {
    let has_work = guard
        .as_ref()
        .is_some_and(|s| s.pacer_active || !s.pending_frames.is_empty());
    if !has_work {
        return (guard, true);
    }
    DRAINING_FLAG.store(true, Ordering::Release);
    NEXT_EVAL_READY_TARGET.store(0, Ordering::Release);
    let mut dropped_reflex_fid = 0u64;
    if let Some(sess) = guard.as_mut() {
        sess.draining = true;
        while let Some(pkt) = sess.pending_frames.pop_front() {
            if let Some(slot) = sess.surface_slots.get_mut(pkt.slot_idx) {
                slot.in_pacer_queue = false;
            }
            if pkt.reflex_token.frame_id != 0 {
                dropped_reflex_fid = pkt.reflex_token.frame_id;
            }
            STAT_DROPPED_GEN.fetch_add(u64::from(pkt.gen_cnt), Ordering::Relaxed);
            sess.present_retire_queue
                .push((sess.present_seq, Box::new(pkt.surfs)));
            // Explicitly drop `pkt.swap` (`IDXGISwapChain3`) immediately.
            drop(pkt.swap);
        }
    }
    if dropped_reflex_fid != 0 {
        crate::reflex::on_async_present_dropped(dropped_reflex_fid);
    }
    PACER_WAKE.notify_all();
    // Generous deadline (at least 5s) so a slow DWM `Present()` or `eval_fence` wait on the
    // pacer thread always finishes and drops `pkt.swap` before swap-chain teardown proceeds.
    let wait_ms = u64::from(FG_FENCE_WAIT_MS).max(5_000);
    let deadline = Instant::now() + Duration::from_millis(wait_ms);
    while guard.as_ref().is_some_and(|s| s.pacer_active) && Instant::now() < deadline {
        PACER_WAKE.notify_all();
        guard = PACER_IDLE
            .wait_timeout(guard, Duration::from_millis(25))
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0;
    }
    let idle = !guard.as_ref().is_some_and(|s| s.pacer_active);
    if !idle {
        tracing::warn!(
            wait_ms,
            "pegasus FG: pacer thread did not reach idle within drain timeout; swap-chain ref may still be in flight"
        );
    }
    DRAINING_FLAG.store(false, Ordering::Release);
    if let Some(sess) = guard.as_mut() {
        sess.draining = false;
        sess.eval_pacer.clear();
    }
    (guard, idle)
}

impl PacerSession {
    fn init(
        gpu: &Host,
        sc: &win_dxgi::IDXGISwapChain3,
        win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    ) -> Option<Self> {
        // SAFETY: valid fence creations on live host device.
        let (eval_fence, present_fence) = unsafe {
            let ef = gpu
                .device
                .CreateFence::<d3d12::ID3D12Fence>(0, d3d12::D3D12_FENCE_FLAG_NONE)
                .ok()?;
            let pf = gpu
                .device
                .CreateFence::<d3d12::ID3D12Fence>(0, d3d12::D3D12_FENCE_FLAG_NONE)
                .ok()?;
            (ef, pf)
        };
        let slot_count = fg_surface_slot_count(single_slot_override_enabled());
        let mut surface_slots = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            surface_slots.push(SurfaceSlot::default());
        }
        PRESENT_FENCE_NEXT.store(0, Ordering::Release);
        PRESENT_FENCE_DONE.store(0, Ordering::Release);
        Some(PacerSession {
            swap: sc.clone(),
            win_spec,
            eval_fence,
            eval_seq: 0,
            eval_cmd_pool: Vec::new(),
            eval_retire_queue: Vec::new(),
            eval_pacer: EvalFencePacer::default(),
            present_fence,
            present_seq: 0,
            present_cmd_pool: Vec::new(),
            present_retire_queue: Vec::new(),
            surface_slots,
            next_surface_slot: 0,
            active_feat: None,
            rejected_key: None,
            pending_frames: VecDeque::new(),
            pacer_active: false,
            draining: false,
            prev_present_at: None,
            smoothed_interval: Duration::from_micros(33_333),
            prev_cam: None,
            need_reset: true,
            last_raw_step: Duration::from_micros(33_333),
            consecutive_fails: 0,
            bypass_streak: BypassStreakTracker::default(),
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

    fn acquire_cmd_slot(gpu: &Host, pool: &mut Vec<CmdSlot>, completed: u64) -> Option<usize> {
        if let Some(idx) = pool.iter().position(|c| c.fence_val <= completed) {
            return Some(idx);
        }
        // SAFETY: create direct command allocator and closed command list on live device.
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
                pool.push(slot);
                Some(pool.len() - 1)
            }
            Err(err) => {
                tracing::warn!(error = %err, "pegasus FG: failed to allocate command list");
                None
            }
        }
    }

    fn execute_eval(
        &mut self,
        gpu: &Host,
        emit: impl FnOnce(&d3d12::ID3D12GraphicsCommandList, Option<&d3d12::ID3D12GraphicsCommandList7>),
    ) -> Option<u64> {
        // SAFETY: live eval fence.
        let completed = unsafe { self.eval_fence.GetCompletedValue() };
        self.eval_retire_queue.retain(|(fv, _)| *fv > completed);

        let slot_idx = Self::acquire_cmd_slot(gpu, &mut self.eval_cmd_pool, completed)?;
        let slot = &mut self.eval_cmd_pool[slot_idx];
        let next_fv = self.eval_seq + 1;
        // SAFETY: allocator & list are idle (`fence_val <= completed`), reset, recorded, closed, and submitted.
        let submit_res = unsafe {
            (|| -> windows::core::Result<()> {
                slot.alloc.Reset()?;
                slot.list.Reset(&slot.alloc, None)?;
                emit(&slot.list, slot.list_v7.as_ref());
                slot.list.Close()?;
                gpu.run_own(&slot.list, &self.eval_fence, next_fv)
            })()
        };
        match submit_res {
            Ok(()) => {
                self.eval_seq = next_fv;
                slot.fence_val = next_fv;
                Some(next_fv)
            }
            Err(err) => {
                tracing::warn!(error = %err, "pegasus FG: eval command list execution failed");
                None
            }
        }
    }

    fn defer_eval_drop(&mut self, obj: Box<dyn std::any::Any + Send>) {
        self.eval_retire_queue.push((self.eval_seq, obj));
    }

    fn execute_present(
        &mut self,
        gpu: &Host,
        wait_eval_fv: u64,
        emit: impl FnOnce(&d3d12::ID3D12GraphicsCommandList),
    ) -> Option<u64> {
        // SAFETY: live present fence.
        let completed = unsafe { self.present_fence.GetCompletedValue() };
        PRESENT_FENCE_DONE.store(completed, Ordering::Release);
        self.present_retire_queue.retain(|(fv, _)| *fv > completed);

        let slot_idx = Self::acquire_cmd_slot(gpu, &mut self.present_cmd_pool, completed)?;
        let slot = &mut self.present_cmd_pool[slot_idx];
        let next_fv = self.present_seq + 1;
        PRESENT_FENCE_NEXT.store(next_fv, Ordering::Release);
        // SAFETY: allocator & list are idle (`fence_val <= completed`), reset, recorded, closed,
        // and submitted on the dedicated high-priority `present_queue`.
        let submit_res = unsafe {
            (|| -> windows::core::Result<()> {
                slot.alloc.Reset()?;
                slot.list.Reset(&slot.alloc, None)?;
                emit(&slot.list);
                slot.list.Close()?;
                gpu.run_present_list(
                    &slot.list,
                    Some((&self.eval_fence, wait_eval_fv)),
                    &self.present_fence,
                    next_fv,
                )
            })()
        };
        match submit_res {
            Ok(()) => {
                self.present_seq = next_fv;
                slot.fence_val = next_fv;
                Some(next_fv)
            }
            Err(err) => {
                tracing::warn!(error = %err, "pegasus FG: present command list execution failed");
                None
            }
        }
    }

    fn defer_present_drop(&mut self, obj: Box<dyn std::any::Any + Send>) {
        self.present_retire_queue.push((self.present_seq, obj));
    }

    /// Blits one FG frame slot (`Synth(i)` or `Native`) + UI/overlay planes onto the current
    /// swap-chain back buffer on `Host::present_queue`. Returns the `present_fence` value if
    /// submitted; the caller MUST release `SESSION_LOCK` before calling `present_swap_chain`.
    fn blit_slot_on_present_queue(
        &mut self,
        host: &Host,
        pkt: &FramePacket,
        which: FrameSlot,
    ) -> Option<u64> {
        let surfs = &pkt.surfs;
        let src_tex = match which {
            FrameSlot::Native => &surfs.native_copy,
            FrameSlot::Synth(i) => surfs.synth_frames.get(i)?,
        };
        // SAFETY: live swap chain back buffer lookup (exclusive owner while `pacer_active == true`).
        let back_res = unsafe {
            let idx = pkt.swap.GetCurrentBackBufferIndex();
            pkt.swap.GetBuffer::<d3d12::ID3D12Resource>(idx)
        };
        let Ok(back) = back_res else { return None };
        let (win_dims, win_fmt) = pkt.win_spec;

        let dims_match = [surfs.color_sig.0, surfs.color_sig.1] == win_dims;
        let exposure_off = !crate::planes::exposure_active();
        let copy_permitted = crate::planes::world_copy_ok();
        let full_viewport = crate::planes::aspect_viewport(win_dims).is_none();
        let direct_copy = dims_match && exposure_off && copy_permitted && full_viewport;
        let (is_generated, slot_index) = match which {
            FrameSlot::Synth(i) => (true, i as u32),
            FrameSlot::Native => (false, pkt.gen_cnt),
        };
        let total_slots = pkt.gen_cnt + 1;
        let warp_hook = pre_present_warp_hook();

        let mut warped_surface: Option<crate::latewarp::WarpedSurface> = None;
        let mut overlay_hold = None;
        let mut overlay_hold_sentinel = None;
        let pfv = self.execute_present(host, pkt.eval_fence, |cmd| {
            let mut cur_state = d3d12::D3D12_RESOURCE_STATE_PRESENT;
            let mut barriers: BarrierBatch<16> = BarrierBatch::new();
            let has_overlays = !surfs.overlay_planes.is_empty();
            let menu_visible = crate::overlay::menu_visible();

            // Pre-UI native Frame Warp on the HUD-less world surface right before
            // back-buffer blit, UI overlays, and Present. When no external hook is
            // registered, invoke WarpForge directly and blit its `STATE_WARP_IDLE`
            // output texture without an extra full-frame `CopyResource`.
            if let Some(warp_fn) = warp_hook {
                let _ = warp_fn(
                    cmd,
                    src_tex,
                    surfs.color_sig.0,
                    surfs.color_sig.1,
                    dxgi::DXGI_FORMAT(surfs.color_sig.2),
                    is_generated,
                    slot_index,
                    total_slots,
                );
            } else {
                warped_surface = crate::latewarp::record_warp_pass_for_slot(
                    host,
                    cmd,
                    src_tex,
                    dxgi::DXGI_FORMAT(surfs.color_sig.2),
                    Some(STATE_PICTURE_IDLE),
                    None,
                    crate::latewarp::STATE_WARP_IDLE,
                    is_generated,
                    pkt.pose_anchor,
                    slot_index,
                    total_slots,
                );
            }

            let (blit_tex, blit_fmt, blit_is_warped) = match &warped_surface {
                Some(w) => (&w.texture, w.format, true),
                None => (src_tex, dxgi::DXGI_FORMAT(surfs.color_sig.2), false),
            };
            if !is_generated && crate::sentinel::is_enabled() {
                let src_st = if blit_is_warped {
                    None
                } else {
                    Some(STATE_PICTURE_IDLE)
                };
                if let Some((s_uav, s_rb)) = crate::sentinel::tap_post_upscale_world(
                    host, cmd, blit_tex, blit_fmt, src_st, true,
                ) {
                    overlay_hold_sentinel = Some((s_uav, s_rb));
                }
            }
            let direct_copy_now = direct_copy && blit_fmt == win_fmt;

            // SAFETY: open command list, live back buffer and FG surface textures resting in
            // `COMMON` (`STATE_PICTURE_IDLE` / `STATE_OVERLAY_IDLE`), or a WarpForge output
            // already resting in `STATE_WARP_IDLE` (`COPY_SOURCE | PSR | NPSR`).
            unsafe {
                if direct_copy_now {
                    // Batch 1 (Pre-Copy): src_tex -> COPY_SOURCE (if unwarped) + back -> COPY_DEST in 1 call.
                    if !blit_is_warped {
                        barriers.push_transition(
                            cmd,
                            blit_tex,
                            STATE_PICTURE_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                        );
                    }
                    barriers.push_transition(
                        cmd,
                        &back,
                        cur_state,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                    cur_state = d3d12::D3D12_RESOURCE_STATE_COPY_DEST;
                    barriers.flush(cmd);

                    cmd.CopyResource(&back, blit_tex);

                    if has_overlays {
                        // Batch 2 (Post-Copy + Pre-Overlay): restore unwarped src_tex, move back -> RTV,
                        // and move all overlay planes -> PIXEL_SHADER_RESOURCE in 1 single call.
                        if !blit_is_warped {
                            barriers.push_transition(
                                cmd,
                                blit_tex,
                                d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                                STATE_PICTURE_IDLE,
                            );
                        }
                        barriers.push_transition(
                            cmd,
                            &back,
                            cur_state,
                            d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET,
                        );
                        cur_state = d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET;
                        for (ov_tex, _) in &surfs.overlay_planes {
                            barriers.push_transition(
                                cmd,
                                ov_tex,
                                STATE_OVERLAY_IDLE,
                                d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            );
                        }
                        barriers.flush(cmd);

                        for (ov_tex, ov_fmt) in &surfs.overlay_planes {
                            crate::planes::record(
                                host, cmd, &back, win_dims, win_fmt, ov_tex, *ov_fmt, true,
                            );
                        }
                        for (ov_tex, _) in &surfs.overlay_planes {
                            barriers.push_transition(
                                cmd,
                                ov_tex,
                                d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                STATE_OVERLAY_IDLE,
                            );
                        }
                    } else if !blit_is_warped {
                        // Queue src_tex restore to ride in the final batch alongside back -> PRESENT.
                        barriers.push_transition(
                            cmd,
                            blit_tex,
                            d3d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                            STATE_PICTURE_IDLE,
                        );
                    }
                } else {
                    // Batch 1 (Pre-Draw): back -> RTV, unwarped src_tex -> PSR, all overlays -> PSR in 1 call.
                    barriers.push_transition(
                        cmd,
                        &back,
                        cur_state,
                        d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET,
                    );
                    cur_state = d3d12::D3D12_RESOURCE_STATE_RENDER_TARGET;
                    if !blit_is_warped {
                        barriers.push_transition(
                            cmd,
                            blit_tex,
                            STATE_PICTURE_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        );
                    }
                    for (ov_tex, _) in &surfs.overlay_planes {
                        barriers.push_transition(
                            cmd,
                            ov_tex,
                            STATE_OVERLAY_IDLE,
                            d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        );
                    }
                    barriers.flush(cmd);

                    crate::planes::record(
                        host, cmd, &back, win_dims, win_fmt, blit_tex, blit_fmt, false,
                    );
                    for (ov_tex, ov_fmt) in &surfs.overlay_planes {
                        crate::planes::record(
                            host, cmd, &back, win_dims, win_fmt, ov_tex, *ov_fmt, true,
                        );
                    }

                    // Queue unwarped src_tex + overlay restores to combine with back -> COPY_DEST / PRESENT.
                    if !blit_is_warped {
                        barriers.push_transition(
                            cmd,
                            blit_tex,
                            d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            STATE_PICTURE_IDLE,
                        );
                    }
                    for (ov_tex, _) in &surfs.overlay_planes {
                        barriers.push_transition(
                            cmd,
                            ov_tex,
                            d3d12::D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            STATE_OVERLAY_IDLE,
                        );
                    }
                }

                crate::overlay::note_output_size(win_dims[0], win_dims[1]);
                if menu_visible {
                    // Composite Espresso & Gold HUD/menu. When `cur_state` is already COPY_DEST
                    // (direct_copy with no overlays), skip an intermediate flush so `src_tex`
                    // restores in the single closing PRESENT batch.
                    if cur_state != d3d12::D3D12_RESOURCE_STATE_COPY_DEST {
                        barriers.push_transition(
                            cmd,
                            &back,
                            cur_state,
                            d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        );
                        cur_state = d3d12::D3D12_RESOURCE_STATE_COPY_DEST;
                        barriers.flush(cmd);
                    }
                    overlay_hold =
                        crate::overlay::record(host, cmd, &back, win_fmt, win_dims[0], win_dims[1]);
                }

                // Final batch: flush all remaining surface restores + back -> PRESENT in 1 call.
                barriers.push_transition(
                    cmd,
                    &back,
                    cur_state,
                    d3d12::D3D12_RESOURCE_STATE_PRESENT,
                );
                barriers.flush(cmd);
            }
        });

        if let Some(warped) = warped_surface {
            self.defer_present_drop(Box::new(warped.texture));
        }
        if let Some(hold) = overlay_hold {
            self.defer_present_drop(Box::new(hold));
        }
        if let Some(s_hold) = overlay_hold_sentinel {
            self.defer_present_drop(Box::new(s_hold));
        }
        pfv
    }

    fn drain_gpu(&self) {
        let limit = Instant::now() + Duration::from_millis(u64::from(FG_FENCE_WAIT_MS));
        // SAFETY: live eval and present fences.
        while (unsafe { self.eval_fence.GetCompletedValue() } < self.eval_seq
            || unsafe { self.present_fence.GetCompletedValue() } < self.present_seq)
            && Instant::now() < limit
        {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    fn ensure_surfaces_in_slot(
        &mut self,
        slot_idx: usize,
        dims: [u32; 2],
        fmt: dxgi::DXGI_FORMAT,
        gen_cnt: usize,
        overlays: &[Over],
    ) -> Option<Arc<OutputSurfaces>> {
        let color_sig = (dims[0], dims[1], fmt.0);
        // Steady-state fast path: validate overlay signatures without allocating Vecs.
        if let Some(existing) = self.surface_slots[slot_idx].surfaces.as_ref().filter(|s| {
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
        let mut synth_frames = Vec::with_capacity(gen_cnt);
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
        if let Some(old) = self.surface_slots[slot_idx]
            .surfaces
            .replace(Arc::clone(&fresh))
        {
            self.defer_eval_drop(Box::new(Arc::clone(&old)));
            self.defer_present_drop(Box::new(old));
        }
        Some(fresh)
    }
}

fn present_swap_chain(swap: &win_dxgi::IDXGISwapChain3) {
    let _zone = pegasus_tracy::zone!("pegasus FG swap Present");
    // SAFETY: live swap chain with completed back-buffer blit queued ahead on `present_queue`.
    let hr = unsafe { swap.Present(0, host::present_flags()) };
    host::note_present_result(hr);
    STAT_PRESENTS.fetch_add(1, Ordering::Relaxed);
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

/// Lock-free `present_fence` mirror for `sentinel::gpu` post-upscale readbacks so
/// `Pegasus PRESENT` slots are strictly fence-retired without touching `SESSION_LOCK`.
static PRESENT_FENCE_NEXT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static PRESENT_FENCE_DONE: atomic::AtomicU64 = atomic::AtomicU64::new(0);

/// Returns `(next_to_signal, last_observed_completed)` for the active FG `present_fence`.
/// Returns `(0, 0)` when no FG pacer session is active.
#[inline]
pub(crate) fn present_fence_progress() -> (u64, u64) {
    (
        PRESENT_FENCE_NEXT.load(Ordering::Acquire),
        PRESENT_FENCE_DONE.load(Ordering::Acquire),
    )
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
    let nz = |v: f32| if v.is_finite() && v != 0.0 { v } else { 1.0 };
    let fin = |v: f32| if v.is_finite() { v } else { 0.0 };

    // Shared read guard: `eval_dlss_g` uses its own dedicated `NgxFgHandle`, parameter map,
    // and graphics command list, so it must not serialize against `dlss::dispatch` on `0xF`.
    let _ngx_guard = dlss::ngx_eval_guard();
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
        (c"DLSSG.JitterOffsetX", 2.0 * fin(inputs.jitter_px[0]) / rw),
        (c"DLSSG.JitterOffsetY", -2.0 * fin(inputs.jitter_px[1]) / rh),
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
    let rc = unsafe {
        (runtime.evaluate)(
            cmd.as_raw(),
            ep.ngx_fg.handle_raw as *const c_void,
            map.params,
            std::ptr::null(),
        )
    };
    // Clear stack-borrowed matrix pointers immediately after evaluate returns so the
    // persistent `NgxParameter` table never holds dangling stack addresses.
    for k in [
        c"DLSSG.CameraViewToClip",
        c"DLSSG.ClipToCameraView",
        c"DLSSG.ClipToLensClip",
        c"DLSSG.ClipToPrevClip",
        c"DLSSG.PrevClipToClip",
    ] {
        map.set_pointer(k, std::ptr::null());
    }
    rc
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

fn reconcile_session<'a>(
    mut guard: sync::MutexGuard<'a, Option<PacerSession>>,
    gpu_host: &Host,
    sc: &win_dxgi::IDXGISwapChain3,
    win_spec: ([u32; 2], dxgi::DXGI_FORMAT),
    (provider_kind, target_n): (FgProvider, u32),
) -> (sync::MutexGuard<'a, Option<PacerSession>>, u32) {
    let cur_n = extra_frames();
    if target_n == cur_n && (target_n == 0 || active_provider() == Some(provider_kind)) {
        return (guard, cur_n);
    }
    if target_n == 0 {
        let (mut next_guard, _) = drain_pacer_under_lock(guard);
        if let Some(sess) = next_guard.take() {
            sess.drain_gpu();
            if let Some(gpu) = host::host_if_made() {
                gpu.drain_present_queue();
            }
        }
        guard = next_guard;
        clear_cached_inputs();
        LIVE_COUNT.store(0, Ordering::Relaxed);
        LIVE_GEN.store(0, Ordering::Relaxed);
        crate::fg_lead::set_fg_active(false, 0);
        tracing::info!("pegasus FG turned off");
        return (guard, 0);
    }

    match guard.as_mut() {
        Some(sess) => {
            sess.need_reset = true;
            sess.prev_cam = None;
            sess.consecutive_fails = 0;
            sess.rejected_key = None;
        }
        None => {
            clear_cached_inputs();
            let Some(sess) = PacerSession::init(gpu_host, sc, win_spec) else {
                disable_provider(provider_kind, String::from("fence creation failed"));
                return (guard, 0);
            };
            *guard = Some(sess);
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
    crate::fg_lead::set_fg_active(true, target_n);
    tracing::info!(
        provider = provider_kind.label(),
        gen_each = target_n,
        rate_x = target_n + 1,
        "pegasus FG active"
    );
    (guard, target_n)
}

fn finish_bypass(
    mut guard: sync::MutexGuard<'_, Option<PacerSession>>,
    stat: &atomic::AtomicU64,
) -> bool {
    stat.fetch_add(1, Ordering::Relaxed);
    let had_active_pacer = guard
        .as_ref()
        .is_some_and(|s| s.pacer_active || !s.pending_frames.is_empty());
    if had_active_pacer {
        let (next_guard, _) = drain_pacer_under_lock(guard);
        guard = next_guard;
    }
    if let Some(sess) = guard.as_mut() {
        if had_active_pacer {
            sess.drain_gpu();
        }
        sess.need_reset = true;
        sess.prev_cam = None;
    }
    crate::fg_lead::reset();
    false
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
    reflex_token: crate::reflex::PresentFrameToken,
) -> bool {
    if provider_kind == FgProvider::Xess {
        return false;
    }
    if req_n == 0 && extra_frames() == 0 {
        return false;
    }

    let guard = lock_unpoison(&SESSION_LOCK);
    let _zone = pegasus_tracy::zone!("pegasus FG present");
    let (mut guard, gen_cnt) = reconcile_session(
        guard,
        gpu_host,
        sc,
        (win_dims, swap_fmt),
        (provider_kind, req_n),
    );
    crate::reflex::set_fg_active(gen_cnt > 0);
    if gen_cnt == 0 {
        return false;
    }
    if guard.is_none() {
        return false;
    }

    let now = Instant::now();
    {
        let sess = guard.as_mut().unwrap();
        if sess.swap != *sc {
            sess.swap = sc.clone();
        }
        sess.win_spec = (win_dims, swap_fmt);
        STAT_NATIVE_FRAMES.fetch_add(1, Ordering::Relaxed);
        if let Some(prev_t) = sess.prev_present_at.replace(now) {
            sess.last_raw_step = now.duration_since(prev_t);
            sess.smoothed_interval =
                smooth_frame_interval(sess.smoothed_interval, sess.last_raw_step);
        }
    }

    let inputs_opt = lock_unpoison(&READY_INPUTS).take().filter(|i| !i.xess);
    let has_inputs = inputs_opt.is_some();

    let interactive_menu_open =
        crate::overlay::live_menu_rect().is_some() || crate::overlay::mod_overlay_rect().is_some();
    let auto_paused_menu = should_auto_pause_fg(
        menu_pause_enabled(),
        interactive_menu_open,
        crate::overlay::is_menu_peeking(),
        pegasus_core::inquisitor::scene_state(),
        pegasus_core::inquisitor::is_window_focused(),
    );

    if auto_paused_menu {
        if let Some(sess) = guard.as_mut() {
            // Intentional menu/pause/unfocused pause is never a broken-bypass streak.
            sess.bypass_streak.note_non_3d();
        }
        let _ = BypassReason::MenuPause.label();
        return finish_bypass(guard, &STAT_BYPASSED);
    }

    if force_plain || movie_gate_active_for_frame(has_inputs) {
        let reason = if force_plain {
            BypassReason::ForcePlain
        } else {
            BypassReason::MovieGate
        };
        if let Some(sess) = guard.as_mut() {
            sess.record_bypass_streak(has_inputs, reason, provider_kind, gen_cnt);
        }
        return finish_bypass(guard, &STAT_BYPASSED);
    }
    let Some(inputs) = inputs_opt else {
        if let Some(sess) = guard.as_mut() {
            sess.bypass_streak.note_non_3d();
        }
        return finish_bypass(guard, &STAT_NO_INPUT);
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
        if let Some(sess) = guard.as_mut() {
            sess.record_bypass_streak(true, BypassReason::NoCam, provider_kind, gen_cnt);
        }
        return finish_bypass(guard, &STAT_NO_CAM);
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
    if guard
        .as_ref()
        .is_some_and(|s| s.rejected_key == Some(feat_key))
    {
        if let Some(sess) = guard.as_mut() {
            sess.record_bypass_streak(true, BypassReason::EvalFail, provider_kind, gen_cnt);
        }
        return finish_bypass(guard, fail_counter);
    }

    // Acquire a ping-pong surface slot not currently queued on `pegasus-frame-pacer`.
    // Releases `SESSION_LOCK` cleanly if all slots are momentarily active (e.g., 1-slot override).
    let slot_deadline = Instant::now() + Duration::from_millis(u64::from(FG_FENCE_WAIT_MS));
    let slot_idx = loop {
        let Some(sess) = guard.as_ref() else {
            return false;
        };
        let n_slots = sess.surface_slots.len();
        let free = (0..n_slots).find_map(|off| {
            let idx = (sess.next_surface_slot + off) % n_slots;
            (!sess.surface_slots[idx].in_pacer_queue).then_some(idx)
        });
        if let Some(idx) = free {
            break idx;
        }
        if Instant::now() >= slot_deadline {
            break sess.next_surface_slot % n_slots;
        }
        guard = PACER_IDLE
            .wait_timeout(guard, Duration::from_millis(5))
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0;
    };

    let Some(sess) = guard.as_mut() else {
        return false;
    };
    let slot_busy_pv = sess.surface_slots[slot_idx].last_present_fence;
    // Skip redundant cross-queue GPU Wait when `present_queue` has already retired this slot.
    // SAFETY: `present_fence` lives for the session's lifetime.
    if slot_busy_pv != 0 && unsafe { sess.present_fence.GetCompletedValue() } < slot_busy_pv {
        let _ = gpu_host.wait_main_on_fence(&sess.present_fence, slot_busy_pv);
    }

    let Some(surfs) =
        sess.ensure_surfaces_in_slot(slot_idx, color_dims, swap_fmt, gen_cnt as usize, overlays)
    else {
        disable_provider(
            provider_kind,
            String::from("output surface allocation failed"),
        );
        return finish_bypass(guard, fail_counter);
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

    let eval_fv_opt = sess.execute_eval(gpu_host, |cmd, cmd_v7| {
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
            let mut barriers: BarrierBatch<16> = BarrierBatch::new();
            // Batch 1 (Pre-Copy): native_copy + all overlay staging planes -> COPY_DEST in 1 call.
            barriers.push_transition(
                cmd,
                &surfs.native_copy,
                STATE_PICTURE_IDLE,
                d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
            );
            for (dst_ov, _) in &surfs.overlay_planes {
                barriers.push_transition(
                    cmd,
                    dst_ov,
                    STATE_OVERLAY_IDLE,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                );
            }
            barriers.flush(cmd);

            let world_src = world_override.unwrap_or(&shown_tex.texture);
            cmd.CopyResource(&surfs.native_copy, world_src);
            for ((dst_ov, _), src_ov) in surfs.overlay_planes.iter().zip(overlays) {
                cmd.CopyResource(dst_ov, &src_ov.0.texture);
            }
            if !post_b.is_empty() {
                if let Some(v7) = cmd_v7 {
                    crate::barriers::record_textures_v7(v7, &post_b);
                } else {
                    crate::barriers::record_textures(cmd, &post_b);
                }
            }

            if let Some(feat) = &active_feat {
                let uav = d3d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                let synth_n = surfs.synth_frames.len().min(MAX_GENERATED_FRAMES as usize);
                // Batch 2 (Pre-Eval): restore overlay planes -> IDLE, native_copy -> NON_PIXEL_SRV,
                // synth frames -> UAV, and optional HUD-less -> NON_PIXEL_SRV in 1 single call.
                for (dst_ov, _) in &surfs.overlay_planes {
                    barriers.push_transition(
                        cmd,
                        dst_ov,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        STATE_OVERLAY_IDLE,
                    );
                }
                barriers.push_transition(
                    cmd,
                    &surfs.native_copy,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                for tex in &surfs.synth_frames[..synth_n] {
                    barriers.push_transition(cmd, tex, STATE_PICTURE_IDLE, uav);
                }
                if let Some(hl) = &effective_hudless {
                    barriers.push_transition(
                        cmd,
                        hl,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    );
                }
                barriers.flush(cmd);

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

                // Batch 3 (Post-Eval): restore synth frames -> IDLE, optional HUD-less -> COPY_DEST,
                // and native_copy -> IDLE in 1 single call.
                for tex in &surfs.synth_frames[..synth_n] {
                    barriers.push_transition(cmd, tex, uav, STATE_PICTURE_IDLE);
                }
                if let Some(hl) = &effective_hudless {
                    barriers.push_transition(
                        cmd,
                        hl,
                        d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                }
                barriers.push_transition(
                    cmd,
                    &surfs.native_copy,
                    d3d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    STATE_PICTURE_IDLE,
                );
                barriers.flush(cmd);
            } else {
                // No active FG feature: transition copied surfaces directly back to IDLE in 1 call.
                for (dst_ov, _) in &surfs.overlay_planes {
                    barriers.push_transition(
                        cmd,
                        dst_ov,
                        d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        STATE_OVERLAY_IDLE,
                    );
                }
                barriers.push_transition(
                    cmd,
                    &surfs.native_copy,
                    d3d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    STATE_PICTURE_IDLE,
                );
                barriers.flush(cmd);
            }
        }
    });

    sess.defer_eval_drop(Box::new((
        Arc::clone(&surfs),
        Arc::clone(&inputs.surfaces),
        active_feat.clone(),
        effective_hudless.clone(),
        world_override.cloned(),
    )));
    match newly_built {
        Some(Some(feat)) => {
            if let Some(old) = sess.active_feat.replace(feat) {
                sess.defer_eval_drop(Box::new(old));
            }
        }
        Some(None) => sess.rejected_key = Some(feat_key),
        None => {}
    }

    let Some(eval_fv) = eval_fv_opt else {
        disable_provider(
            provider_kind,
            String::from("command list submission failed"),
        );
        sess.record_bypass_streak(true, BypassReason::EvalFail, provider_kind, gen_cnt);
        return finish_bypass(guard, fail_counter);
    };

    // SAFETY: live eval fence.
    let eval_completed = unsafe { sess.eval_fence.GetCompletedValue() };
    sess.eval_pacer.record_submitted(eval_fv, eval_completed);

    let packet_gen_cnt = if active_feat.is_none() || eval_err.is_some() {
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
            let hard_seh_fault =
                provider_kind == FgProvider::Fsr && crate::fsrfg::runtime_faulted();
            if hard_seh_fault || sess.consecutive_fails >= CONSECUTIVE_FAIL_LIMIT {
                let msg = if hard_seh_fault {
                    format!("hardware SEH fault: {err_str}")
                } else {
                    format!("{CONSECUTIVE_FAIL_LIMIT} consecutive failures; last: {err_str}")
                };
                disable_provider(provider_kind, msg);
            }
        }
        sess.need_reset = true;
        sess.prev_cam = None;
        0
    } else {
        sess.consecutive_fails = 0;
        sess.bypass_streak.note_generated();
        sess.need_reset = false;
        sess.prev_cam = Some(cam);
        STAT_RESETS.fetch_add(u64::from(reset_hist), Ordering::Relaxed);
        STAT_GEN[provider_kind.slot()].fetch_add(u64::from(gen_cnt), Ordering::Relaxed);
        gen_cnt
    };

    // All rendering + FG evaluation work for this frame has now been submitted on `MAIN`.
    // Close the in-band Reflex game frame (`RenderSubmitEnd` + `FramePresentStart/End`)
    // immediately on `rage-render-main` (matching NVIDIA Streamline DLSS-G + Reflex): all
    // async-pacer `present_queue` blits and `swap.Present()` calls emit `OutOfBand*` (`9..=12`)
    // so `Spaced` half-frame presentation sleep never poisons `NvAPI_D3D_Sleep` into a
    // half-rate 30 FPS feedback lock.
    crate::reflex::render_submit_end(reflex_token.frame_id);
    crate::reflex::frame_present_begin(reflex_token.frame_id);
    crate::reflex::frame_present_end_marker_only(reflex_token.frame_id);

    let pose_anchor = pegasus_core::warp_input::latest_frame_anchor();
    crate::fg_lead::record_gpu_submit(eval_fv, sess.smoothed_interval, packet_gen_cnt);
    sess.surface_slots[slot_idx].in_pacer_queue = true;
    sess.next_surface_slot = (slot_idx + 1) % sess.surface_slots.len();
    sess.pending_frames.push_back(FramePacket {
        surfs,
        slot_idx,
        eval_fence: eval_fv,
        gen_cnt: packet_gen_cnt,
        reflex_token,
        interval: sess.smoothed_interval,
        win_spec: sess.win_spec,
        swap: sess.swap.clone(),
        pose_anchor,
    });
    if sess.pending_frames.len() == 1 {
        NEXT_EVAL_READY_TARGET.store(eval_fv, Ordering::Release);
    }
    drop(guard);
    PACER_WAKE.notify_one();
    true
}

/// Flushes pending synthetic presents and drains both FG fences before a swap-chain resize.
/// Resets `present_cmd_pool` allocators and frees old-resolution staging surfaces so zero
/// swap-chain back-buffer COM references or stale VRAM linger during `ResizeBuffers`.
pub(crate) fn release_before_resize() {
    crate::reflex::set_fg_active(false);
    crate::fg_lead::set_fg_active(false, 0);
    let mut guard = lock_unpoison(&SESSION_LOCK);
    let (next_guard, _) = drain_pacer_under_lock(guard);
    guard = next_guard;
    if let Some(sess) = guard.as_mut() {
        sess.need_reset = true;
        sess.prev_cam = None;
        sess.rejected_key = None;
        sess.drain_gpu();
        // `present_fence` is signalled before `swap.Present()`; also drain `present_queue`
        // so the final flip itself completes before resetting `present_cmd_pool` allocators.
        if let Some(gpu) = host::host_if_made() {
            gpu.drain_present_queue();
        }
        for slot in &mut sess.present_cmd_pool {
            // SAFETY: `drain_gpu()` + `drain_present_queue()` completed all `present_queue` work.
            let _ = unsafe { slot.alloc.Reset() };
            slot.fence_val = 0;
        }
        for slot in &mut sess.surface_slots {
            slot.surfaces = None;
            slot.last_present_fence = 0;
            slot.in_pacer_queue = false;
        }
        sess.eval_retire_queue.clear();
        sess.present_retire_queue.clear();
        PRESENT_FENCE_DONE.store(sess.present_seq, Ordering::Release);
    }
    drop(guard);
    *lock_unpoison(&INPUT_CACHE) = None;
    crate::latewarp::release_before_resize();
}

/// Completely tears down any active [`PacerSession`] before destroying and recreating the
/// host swap chain on the same `HWND` (e.g. live Frame Generation ON <-> OFF toggle or
/// oversize tearing transition). Ensures `PacerSession.swap` (`IDXGISwapChain3`), all
/// `present_cmd_pool` allocators, and any FG SDK feature references are 100% released
/// and `present_queue` is drained both before and after dropping `PacerSession` before
/// `IDXGIFactory2::CreateSwapChainForHwnd` runs.
pub(crate) fn release_for_swap_chain_recreate() {
    crate::reflex::set_fg_active(false);
    crate::fg_lead::set_fg_active(false, 0);
    let mut guard = lock_unpoison(&SESSION_LOCK);
    let (next_guard, _pacer_idle) = drain_pacer_under_lock(guard);
    guard = next_guard;
    if let Some(mut sess) = guard.take() {
        // Drain both FG fences AND `Host::present_queue` (covering any trailing `swap.Present()`
        // submitted after `present_fence`) BEFORE resetting command allocators or dropping `swap`.
        sess.drain_gpu();
        if let Some(gpu) = host::host_if_made() {
            gpu.drain_present_queue();
        }
        // Release SDK feature handles, staging surfaces, and command allocators BEFORE `sess.swap` drops.
        sess.active_feat = None;
        sess.surface_slots.clear();
        for slot in &mut sess.present_cmd_pool {
            // SAFETY: `drain_gpu()` and `drain_present_queue()` completed all work on `present_queue`.
            let _ = unsafe { slot.alloc.Reset() };
            slot.fence_val = 0;
        }
        for slot in &mut sess.eval_cmd_pool {
            // SAFETY: `drain_gpu()` completed all work on `eval_fence`.
            let _ = unsafe { slot.alloc.Reset() };
            slot.fence_val = 0;
        }
        sess.present_cmd_pool.clear();
        sess.eval_cmd_pool.clear();
        PRESENT_FENCE_NEXT.store(0, Ordering::Release);
        PRESENT_FENCE_DONE.store(0, Ordering::Release);
        sess.eval_retire_queue.clear();
        sess.present_retire_queue.clear();
        drop(sess);
        // Drain `present_queue` again AFTER `sess.swap` drops so any deferred D3D12/DXGI
        // queue-side cleanup completes immediately.
        if let Some(gpu) = host::host_if_made() {
            gpu.drain_present_queue();
        }
    }
    drop(guard);
    LIVE_COUNT.store(0, Ordering::Relaxed);
    LIVE_GEN.store(0, Ordering::Relaxed);
    clear_cached_inputs();
    crate::latewarp::release_before_resize();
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

/// Builds the exact post-GPU-completion presentation schedule for one evaluated frame packet
/// under the selected [`FgPacingMode`] (`Spaced` = evenly spaced across `interval`, `Burst` =
/// immediate back-to-back flips as soon as `eval_fence` completes).
fn schedule_post_gpu_presents_with_mode(
    ready_at: Instant,
    interval: Duration,
    gen_cnt: u32,
    mode: FgPacingMode,
) -> Vec<(Instant, FrameSlot)> {
    let clamped = clamp_frame_step(interval);
    if gen_cnt == 0 {
        return vec![(ready_at, FrameSlot::Native)];
    }
    let count = gen_cnt.min(MAX_GENERATED_FRAMES);
    let step = match mode {
        FgPacingMode::Spaced => clamped / (count + 1),
        FgPacingMode::Burst => Duration::ZERO,
    };
    let mut out = Vec::with_capacity(count as usize + 1);
    for k in 0..count {
        out.push((ready_at + step * k, FrameSlot::Synth(k as usize)));
    }
    out.push((ready_at + step * count, FrameSlot::Native));
    out
}

/// Builds the default (`Spaced`) post-GPU-completion presentation schedule for one frame packet.
#[cfg(test)]
fn schedule_post_gpu_presents(
    ready_at: Instant,
    interval: Duration,
    gen_cnt: u32,
) -> Vec<(Instant, FrameSlot)> {
    schedule_post_gpu_presents_with_mode(ready_at, interval, gen_cnt, FgPacingMode::Spaced)
}

struct OwnedEvent(HANDLE);

impl OwnedEvent {
    fn create() -> Option<Self> {
        // SAFETY: creates an unnamed auto-reset Win32 event owned by the pacer thread.
        unsafe { CreateEventW(None, false, false, None) }
            .ok()
            .map(Self)
    }

    fn handle(&self) -> HANDLE {
        self.0
    }
}

impl Drop for OwnedEvent {
    fn drop(&mut self) {
        // SAFETY: owned Win32 event handle.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

fn pacer_thread_main() {
    host::mark_frame_thread();
    // Elevate above NORMAL (0) title/streaming workers and ABOVE_NORMAL (+1) `pegasus-submit`
    // so paced FG flips hit their target timestamps cleanly on saturated CPUs.
    // SAFETY: current thread handle is always valid for `SetThreadPriority`.
    let prio_ok = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) }.is_ok();
    let pacing_mode = fg_pacing_mode();
    tracing::info!(
        elevated = prio_ok,
        pacing = pacing_mode.label(),
        "pegasus FG: async present-queue pacer thread active (THREAD_PRIORITY_HIGHEST)"
    );
    let Some(gpu_host) = host::host() else { return };
    let eval_event = OwnedEvent::create();
    let eval_handle = eval_event.as_ref().map(OwnedEvent::handle);

    let mut prev_ready_at: Option<Instant> = None;
    let mut gpu_interval = Duration::from_micros(33_333);

    loop {
        let (pkt, eval_fence) = {
            let mut guard = lock_unpoison(&SESSION_LOCK);
            loop {
                let popped = guard.as_mut().and_then(|sess| {
                    if sess.draining {
                        return None;
                    }
                    let pkt = sess.pending_frames.pop_front()?;
                    sess.pacer_active = true;
                    let next_target = sess.pending_frames.front().map_or(0, |p| p.eval_fence);
                    NEXT_EVAL_READY_TARGET.store(next_target, Ordering::Release);
                    Some((pkt, sess.eval_fence.clone()))
                });
                if let Some(item) = popped {
                    break item;
                }
                guard = PACER_WAKE.wait(guard).unwrap_or_else(|p| p.into_inner());
            }
        };

        // Wait outside `SESSION_LOCK` for GPU `Render + Copy + DLSS-G/FSR-FG` completion.
        {
            let _zone = pegasus_tracy::zone!("pegasus FG pacer wait eval");
            wait_fence_event(&eval_fence, pkt.eval_fence, eval_handle);
        }

        let mut last_pfv = 0u64;
        if DRAINING_FLAG.load(Ordering::Acquire) {
            STAT_DROPPED_GEN.fetch_add(u64::from(pkt.gen_cnt), Ordering::Relaxed);
            prev_ready_at = None;
        } else {
            let ready_at = Instant::now();
            if let Some(prev) = prev_ready_at.replace(ready_at) {
                let raw_gpu_dt = ready_at.duration_since(prev);
                if raw_gpu_dt <= Duration::from_millis(200) {
                    gpu_interval = smooth_frame_interval(gpu_interval, raw_gpu_dt);
                } else {
                    gpu_interval = pkt.interval;
                }
            } else {
                gpu_interval = pkt.interval;
            }
            crate::fg_lead::record_gpu_complete(pkt.eval_fence, gpu_interval);

            let schedule = schedule_post_gpu_presents_with_mode(
                ready_at,
                gpu_interval,
                pkt.gen_cnt,
                pacing_mode,
            );
            let total_slots = schedule.len();
            for (idx, (due_at, slot)) in schedule.into_iter().enumerate() {
                if DRAINING_FLAG.load(Ordering::Acquire) {
                    let rem_synth = total_slots.saturating_sub(idx + 1) as u64;
                    STAT_DROPPED_GEN.fetch_add(rem_synth, Ordering::Relaxed);
                    prev_ready_at = None;
                    break;
                }

                let mut next_ready_early = false;
                const FG_PACER_SPIN_TAIL: Duration = Duration::from_micros(200);
                let _ = crate::frame::sleep_until_fg_slot(due_at, FG_PACER_SPIN_TAIL, || {
                    if DRAINING_FLAG.load(Ordering::Acquire) {
                        return true;
                    }
                    let next_fv = NEXT_EVAL_READY_TARGET.load(Ordering::Acquire);
                    // SAFETY: live eval fence.
                    if next_fv != 0 && unsafe { eval_fence.GetCompletedValue() } >= next_fv {
                        next_ready_early = true;
                        return true;
                    }
                    false
                });

                if DRAINING_FLAG.load(Ordering::Acquire) {
                    let rem_synth = total_slots.saturating_sub(idx + 1) as u64;
                    STAT_DROPPED_GEN.fetch_add(rem_synth, Ordering::Relaxed);
                    prev_ready_at = None;
                    break;
                }

                if next_ready_early {
                    match slot {
                        FrameSlot::Synth(_) => {
                            STAT_DROPPED_GEN.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        FrameSlot::Native => {
                            STAT_LATE_KEPT.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }

                let is_synth = matches!(slot, FrameSlot::Synth(_));
                let marker_action = crate::reflex::classify_async_fg_slot_markers(
                    is_synth,
                    crate::reflex::oob_markers_enabled(),
                    crate::reflex::tick_sleep_active(),
                    pkt.reflex_token.frame_id,
                );
                let emit_oob = marker_action == crate::reflex::AsyncFgSlotMarkerAction::OutOfBand;
                if emit_oob {
                    crate::reflex::out_of_band_render_submit_begin(pkt.reflex_token.frame_id);
                }
                let pfv = {
                    let _zone = pegasus_tracy::zone!("pegasus FG blit present_queue");
                    let mut guard = lock_unpoison(&SESSION_LOCK);
                    guard.as_mut().and_then(|sess| {
                        let fv = sess.blit_slot_on_present_queue(gpu_host, &pkt, slot)?;
                        if let Some(s) = sess.surface_slots.get_mut(pkt.slot_idx) {
                            s.last_present_fence = fv;
                        }
                        Some(fv)
                    })
                };
                if emit_oob {
                    crate::reflex::out_of_band_render_submit_end(pkt.reflex_token.frame_id);
                }
                if let Some(fv) = pfv {
                    last_pfv = fv;
                    // Call `swap.Present()` OUTSIDE `SESSION_LOCK` so DWM/DXGI scanout latency
                    // can NEVER block `rage-render-main` from submitting Frame `N+1`!
                    match marker_action {
                        crate::reflex::AsyncFgSlotMarkerAction::OutOfBand => {
                            crate::reflex::out_of_band_present_begin(pkt.reflex_token.frame_id);
                            present_swap_chain(&pkt.swap);
                            crate::reflex::out_of_band_present_end(pkt.reflex_token.frame_id);
                        }
                        crate::reflex::AsyncFgSlotMarkerAction::None => {
                            present_swap_chain(&pkt.swap);
                        }
                    }
                    if !is_synth {
                        // Publish exact cross-vendor `SimStart -> real Native PresentEnd`
                        // latency for AMD/Intel/fallback HUD telemetry.
                        crate::reflex::note_cross_vendor_present_end(pkt.reflex_token, true);
                    }
                }
            }
        }

        let FramePacket {
            surfs,
            slot_idx,
            swap,
            ..
        } = pkt;
        // Release the pacer thread's `IDXGISwapChain3` clone BEFORE clearing `pacer_active`
        // and notifying `PACER_IDLE` so `release_for_swap_chain_recreate` never races with
        // a still-live swap-chain reference on this stack frame.
        drop(swap);
        {
            let mut guard = lock_unpoison(&SESSION_LOCK);
            if let Some(sess) = guard.as_mut() {
                if let Some(slot) = sess.surface_slots.get_mut(slot_idx) {
                    slot.in_pacer_queue = false;
                }
                let retire_fv = last_pfv.max(sess.present_seq);
                sess.present_retire_queue.push((retire_fv, Box::new(surfs)));
                sess.pacer_active = false;
                let next_target = sess.pending_frames.front().map_or(0, |p| p.eval_fence);
                NEXT_EVAL_READY_TARGET.store(next_target, Ordering::Release);
            }
        }
        PACER_IDLE.notify_all();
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

/// Active time window (ms) after a qualifying Bink2 plane write-back during
/// which Multi-FG suspends to prevent 30 FPS pre-rendered FMV motion-vector
/// smearing.
const MOVIE_GATE_WINDOW_MS: u64 = 500;

/// Policy for `PEGASUS_MOVIE_GATE` shared by DLSS-FG, FSR-FG, and XeSS-FG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MovieGateMode {
    /// Disabled (`0`, `off`, `false`, `no`).
    Off,
    /// **Default** (`unset`, `""`, `1`, `on`, `true`, `surgical`, `fmv`, or
    /// unrecognized value): Tray 14 deterministic 131-clip opaque fullscreen
    /// 16:9 Bink2 FMV gate (`1920×1080`/`1088`, `2560×1440`, `3840×2160` without
    /// alpha plane). Keeps Multi-FG active on all 384 in-world TVs, 9:16 social
    /// reels, billboards, square VFX, and `BINKALPHA` HUD/transition wipes.
    Surgical,
    /// Legacy blanket gate (`legacy`, `all`, `blanket`): suppresses FG on any
    /// Bink2 decode activity within [`MOVIE_GATE_WINDOW_MS`].
    LegacyAll,
}

impl MovieGateMode {
    const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Surgical => "surgical",
            Self::LegacyAll => "legacy_all",
        }
    }

    fn parse_env(raw: Option<&str>) -> (Self, bool) {
        let Some(val) = raw else {
            return (Self::Off, true);
        };
        let t = val.trim();
        if t.is_empty()
            || t == "0"
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("no")
        {
            (Self::Off, true)
        } else if t == "1"
            || t.eq_ignore_ascii_case("on")
            || t.eq_ignore_ascii_case("true")
            || t.eq_ignore_ascii_case("surgical")
            || t.eq_ignore_ascii_case("fmv")
        {
            (Self::Surgical, true)
        } else if t.eq_ignore_ascii_case("legacy")
            || t.eq_ignore_ascii_case("all")
            || t.eq_ignore_ascii_case("blanket")
        {
            (Self::LegacyAll, true)
        } else {
            (Self::Off, false)
        }
    }

    #[cfg(test)]
    fn from_env_value(raw: Option<&str>) -> Self {
        Self::parse_env(raw).0
    }
}

fn movie_gate_mode() -> MovieGateMode {
    static GATE_MODE: OnceLock<MovieGateMode> = OnceLock::new();
    *GATE_MODE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_MOVIE_GATE").ok();
        let (mode, recognized) = MovieGateMode::parse_env(raw.as_deref());
        if !recognized && let Some(val) = raw.as_deref() {
            tracing::warn!(
                raw = val,
                fallback = mode.label(),
                "pegasus FG: unrecognized PEGASUS_MOVIE_GATE value, defaulting to off"
            );
        }
        tracing::info!(
            mode = mode.label(),
            window_ms = MOVIE_GATE_WINDOW_MS,
            "pegasus FG: Bink2 fullscreen movie gate"
        );
        mode
    })
}

const fn eval_movie_gate_with_inputs(
    mode: MovieGateMode,
    has_3d_inputs: bool,
    surgical_active: bool,
    legacy_active: bool,
) -> bool {
    match mode {
        MovieGateMode::Off => false,
        // Surgical FMV mode must never suppress FG when live 3D upscaler inputs
        // are present (in-world Vice City billboards/TVs decode opaque 1080p Bink2
        // during live gameplay, whereas true fullscreen FMV cutscenes produce no 3D inputs).
        MovieGateMode::Surgical => !has_3d_inputs && surgical_active,
        MovieGateMode::LegacyAll => legacy_active,
    }
}

fn movie_gate_active() -> bool {
    match movie_gate_mode() {
        MovieGateMode::Off => false,
        MovieGateMode::Surgical => {
            crate::texevents::bink_fullscreen_fmv_within(MOVIE_GATE_WINDOW_MS)
        }
        MovieGateMode::LegacyAll => crate::texevents::bink_written_within(MOVIE_GATE_WINDOW_MS),
    }
}

fn movie_gate_active_for_frame(has_3d_inputs: bool) -> bool {
    let mode = movie_gate_mode();
    let surgical_active = matches!(mode, MovieGateMode::Surgical)
        && !has_3d_inputs
        && crate::texevents::bink_fullscreen_fmv_within(MOVIE_GATE_WINDOW_MS);
    let legacy_active = matches!(mode, MovieGateMode::LegacyAll)
        && crate::texevents::bink_written_within(MOVIE_GATE_WINDOW_MS);
    eval_movie_gate_with_inputs(mode, has_3d_inputs, surgical_active, legacy_active)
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
    use super::{
        BypassReason, BypassStreakTracker, CONSECUTIVE_BYPASS_WARN_THRESHOLD, MovieGateMode,
        eval_movie_gate_with_inputs,
    };

    #[test]
    fn movie_gate_mode_parses_default_off_surgical_and_legacy_all() {
        // Default / unset / empty / explicit off -> Off (native STAT_NO_INPUT suspends FMVs).
        for raw in [
            None,
            Some(""),
            Some("   "),
            Some("0"),
            Some(" off "),
            Some("FALSE"),
            Some("No"),
        ] {
            assert_eq!(
                MovieGateMode::parse_env(raw),
                (MovieGateMode::Off, true),
                "raw={raw:?}"
            );
            assert_eq!(MovieGateMode::from_env_value(raw), MovieGateMode::Off);
        }

        // Unrecognized values fail safely to default Off mode.
        assert_eq!(
            MovieGateMode::parse_env(Some("bogus")),
            (MovieGateMode::Off, false)
        );
        assert_eq!(
            MovieGateMode::from_env_value(Some("bogus")),
            MovieGateMode::Off
        );

        // Explicit opt-in surgical mode.
        for raw in [
            Some("1"),
            Some(" on "),
            Some("TRUE"),
            Some("surgical"),
            Some(" FMV "),
        ] {
            assert_eq!(
                MovieGateMode::parse_env(raw),
                (MovieGateMode::Surgical, true),
                "raw={raw:?}"
            );
            assert_eq!(MovieGateMode::from_env_value(raw), MovieGateMode::Surgical);
        }

        // Legacy blanket mode overrides.
        for raw in [Some("legacy"), Some(" ALL "), Some("Blanket")] {
            assert_eq!(
                MovieGateMode::parse_env(raw),
                (MovieGateMode::LegacyAll, true),
                "raw={raw:?}"
            );
        }
    }

    #[test]
    fn movie_gate_eval_routes_each_mode_and_never_suppresses_3d_in_surgical() {
        for has_3d in [false, true] {
            for surgical in [false, true] {
                for legacy in [false, true] {
                    assert!(!eval_movie_gate_with_inputs(
                        MovieGateMode::Off,
                        has_3d,
                        surgical,
                        legacy
                    ));
                    assert_eq!(
                        eval_movie_gate_with_inputs(
                            MovieGateMode::Surgical,
                            has_3d,
                            surgical,
                            legacy
                        ),
                        !has_3d && surgical
                    );
                    assert_eq!(
                        eval_movie_gate_with_inputs(
                            MovieGateMode::LegacyAll,
                            has_3d,
                            surgical,
                            legacy
                        ),
                        legacy
                    );
                }
            }
        }
        // Regression test: in-world 1080p Bink2 billboard/TV during live 3D gameplay
        // (`has_3d=true`, `surgical=true`) must NEVER suppress Multi-FG under Surgical.
        assert!(!eval_movie_gate_with_inputs(
            MovieGateMode::Surgical,
            true,
            true,
            true
        ));
        // True fullscreen FMV with no 3D upscaler inputs (`has_3d=false`, `surgical=true`)
        // still activates when explicitly opted into Surgical.
        assert!(eval_movie_gate_with_inputs(
            MovieGateMode::Surgical,
            false,
            true,
            true
        ));
        assert!(eval_movie_gate_with_inputs(
            MovieGateMode::LegacyAll,
            true,
            false,
            true
        ));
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
        Duration, EvalFencePacer, FgPacingMode, FrameSlot, Instant, PrePresentWarpFn,
        clamp_frame_step, fg_surface_slot_count, pre_present_warp_hook, schedule_post_gpu_presents,
        schedule_post_gpu_presents_with_mode, set_pre_present_warp_hook, smooth_frame_interval,
    };

    #[test]
    fn fg_pacing_mode_env_parsing_defaults_to_spaced_and_supports_burst() {
        for spaced in [
            None,
            Some(""),
            Some("spaced"),
            Some("EVEN"),
            Some(" smooth "),
        ] {
            assert_eq!(
                FgPacingMode::parse_env(spaced),
                (FgPacingMode::Spaced, true)
            );
        }
        for burst in [Some("burst"), Some(" IMMEDIATE "), Some("unpaced")] {
            assert_eq!(FgPacingMode::parse_env(burst), (FgPacingMode::Burst, true));
        }
        assert_eq!(
            FgPacingMode::parse_env(Some("invalid")),
            (FgPacingMode::Spaced, false)
        );
    }

    #[test]
    fn burst_and_spaced_pacing_cover_2x_through_6x_multipliers() {
        let t0 = Instant::now();
        let period = Duration::from_millis(24);
        for gen_cnt in 1..=5u32 {
            let burst =
                schedule_post_gpu_presents_with_mode(t0, period, gen_cnt, FgPacingMode::Burst);
            assert_eq!(burst.len(), gen_cnt as usize + 1);
            assert!(burst.iter().all(|(due, _)| *due == t0));
            assert_eq!(burst.last().unwrap().1, FrameSlot::Native);

            let spaced =
                schedule_post_gpu_presents_with_mode(t0, period, gen_cnt, FgPacingMode::Spaced);
            assert_eq!(spaced.len(), gen_cnt as usize + 1);
            let step = period / (gen_cnt + 1);
            for (k, (due, slot)) in spaced.iter().enumerate() {
                assert_eq!(*due, t0 + step * k as u32);
                if k < gen_cnt as usize {
                    assert_eq!(*slot, FrameSlot::Synth(k));
                } else {
                    assert_eq!(*slot, FrameSlot::Native);
                }
            }
        }
    }

    #[test]
    fn pre_present_warp_hook_registers_and_clears_atomically() {
        #[allow(clippy::too_many_arguments)]
        fn dummy_warp(
            _cmd: &super::d3d12::ID3D12GraphicsCommandList,
            _tex: &super::d3d12::ID3D12Resource,
            _w: u32,
            _h: u32,
            _fmt: super::dxgi::DXGI_FORMAT,
            _gen: bool,
            _idx: u32,
            _total: u32,
        ) -> bool {
            true
        }
        let saved = pre_present_warp_hook();
        set_pre_present_warp_hook(None);
        assert!(pre_present_warp_hook().is_none());
        let expected: PrePresentWarpFn = dummy_warp;
        set_pre_present_warp_hook(Some(expected));
        assert_eq!(
            pre_present_warp_hook().map(|f| f as usize),
            Some(expected as usize)
        );
        set_pre_present_warp_hook(saved);
    }

    #[test]
    fn latewarp_ring_covers_max_multi_fg_in_flight_slots() {
        const {
            assert!(crate::latewarp::WARP_RING_LEN >= (super::MAX_GENERATED_FRAMES as usize) + 3);
        }
    }

    #[test]
    fn batched_barrier_plan_skips_noops_and_preserves_exact_blit_and_eval_state_invariants() {
        // Pure state-machine verification mirroring `blit_slot_on_present_queue` and `present`
        // eval batching: zero no-op `before == after` barriers, exact start/end resting states,
        // and bounded legacy `ResourceBarrier` call counts.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum St {
            Present,
            Common,
            CopySrc,
            CopyDst,
            Rtv,
            Psr,
            NonPsSrv,
            Uav,
        }
        struct MockBatch {
            pending: Vec<(&'static str, St, St)>,
            calls: usize,
            total_transitions: usize,
        }
        impl MockBatch {
            fn new() -> Self {
                Self {
                    pending: Vec::new(),
                    calls: 0,
                    total_transitions: 0,
                }
            }
            fn push(&mut self, name: &'static str, before: St, after: St) {
                if before == after {
                    return;
                }
                self.pending.push((name, before, after));
            }
            fn flush(&mut self) {
                if !self.pending.is_empty() {
                    self.calls += 1;
                    self.total_transitions += self.pending.len();
                    for &(_, b, a) in &self.pending {
                        assert_ne!(b, a, "no-op transition leaked into batch");
                    }
                    self.pending.clear();
                }
            }
        }

        // Verify all 6 blit combinations: direct_copy x overlays x menu_visible.
        for direct_copy in [true, false] {
            for overlays in [0usize, 1, 2] {
                for menu in [false, true] {
                    let mut b = MockBatch::new();
                    let mut back = St::Present;
                    let mut src = St::Common;
                    let mut ovs = vec![St::Common; overlays];

                    if direct_copy {
                        b.push("src", src, St::CopySrc);
                        src = St::CopySrc;
                        b.push("back", back, St::CopyDst);
                        back = St::CopyDst;
                        b.flush();

                        if overlays > 0 {
                            b.push("src", src, St::Common);
                            src = St::Common;
                            b.push("back", back, St::Rtv);
                            back = St::Rtv;
                            for ov in &mut ovs {
                                b.push("ov", *ov, St::Psr);
                                *ov = St::Psr;
                            }
                            b.flush();
                            for ov in &mut ovs {
                                b.push("ov", *ov, St::Common);
                                *ov = St::Common;
                            }
                        } else {
                            b.push("src", src, St::Common);
                            src = St::Common;
                        }
                    } else {
                        b.push("back", back, St::Rtv);
                        back = St::Rtv;
                        b.push("src", src, St::Psr);
                        src = St::Psr;
                        for ov in &mut ovs {
                            b.push("ov", *ov, St::Psr);
                            *ov = St::Psr;
                        }
                        b.flush();
                        b.push("src", src, St::Common);
                        src = St::Common;
                        for ov in &mut ovs {
                            b.push("ov", *ov, St::Common);
                            *ov = St::Common;
                        }
                    }

                    if menu && back != St::CopyDst {
                        b.push("back", back, St::CopyDst);
                        back = St::CopyDst;
                        b.flush();
                    }
                    b.push("back", back, St::Present);
                    back = St::Present;
                    b.flush();

                    assert_eq!(back, St::Present);
                    assert_eq!(src, St::Common);
                    assert!(ovs.iter().all(|&s| s == St::Common));
                    let expected_calls = match (direct_copy, overlays > 0, menu) {
                        (true, true, false) => 3,
                        (true, true, true) => 4,
                        (true, false, _) => 2,
                        (false, _, false) => 2,
                        (false, _, true) => 3,
                    };
                    assert_eq!(
                        b.calls, expected_calls,
                        "direct={direct_copy} ov={overlays} menu={menu}"
                    );
                }
            }
        }

        // Verify eval command list batching: active_feat x overlays x hudless x synth_n (1..=5).
        for active in [false, true] {
            for overlays in [0usize, 1, 2] {
                for hudless in [false, true] {
                    for synth_n in 1..=5usize {
                        let mut b = MockBatch::new();
                        let mut native = St::Common;
                        let mut ovs = vec![St::Common; overlays];
                        let mut synths = vec![St::Common; synth_n];
                        let mut hl = hudless.then_some(St::CopyDst);

                        // Batch 1 (Pre-Copy)
                        b.push("native", native, St::CopyDst);
                        native = St::CopyDst;
                        for ov in &mut ovs {
                            b.push("ov", *ov, St::CopyDst);
                            *ov = St::CopyDst;
                        }
                        b.flush();

                        if active {
                            // Batch 2 (Pre-Eval)
                            for ov in &mut ovs {
                                b.push("ov", *ov, St::Common);
                                *ov = St::Common;
                            }
                            b.push("native", native, St::NonPsSrv);
                            native = St::NonPsSrv;
                            for s in &mut synths {
                                b.push("synth", *s, St::Uav);
                                *s = St::Uav;
                            }
                            if let Some(h) = &mut hl {
                                b.push("hl", *h, St::NonPsSrv);
                                *h = St::NonPsSrv;
                            }
                            b.flush();

                            // Batch 3 (Post-Eval)
                            for s in &mut synths {
                                b.push("synth", *s, St::Common);
                                *s = St::Common;
                            }
                            if let Some(h) = &mut hl {
                                b.push("hl", *h, St::CopyDst);
                                *h = St::CopyDst;
                            }
                            b.push("native", native, St::Common);
                            native = St::Common;
                            b.flush();
                        } else {
                            // Batch 2 (Post-Copy Idle)
                            for ov in &mut ovs {
                                b.push("ov", *ov, St::Common);
                                *ov = St::Common;
                            }
                            b.push("native", native, St::Common);
                            native = St::Common;
                            b.flush();
                        }

                        assert_eq!(native, St::Common);
                        assert!(ovs.iter().all(|&s| s == St::Common));
                        assert!(synths.iter().all(|&s| s == St::Common));
                        assert_eq!(hl, hudless.then_some(St::CopyDst));
                        assert_eq!(b.calls, if active { 3 } else { 2 });
                        assert!(b.total_transitions > 0);
                    }
                }
            }
        }
    }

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
    fn fg_surface_slot_count_enables_ping_pong_with_override() {
        assert_eq!(fg_surface_slot_count(false), 2);
        assert_eq!(fg_surface_slot_count(true), 1);
    }

    #[test]
    fn eval_fence_pacer_enforces_exact_in_flight_depth() {
        let mut pacer = EvalFencePacer::default();
        assert_eq!(pacer.fence_to_wait(1, 0), None);
        pacer.record_submitted(1, 0);
        assert_eq!(pacer.fence_to_wait(1, 0), Some(1));
        assert_eq!(pacer.fence_to_wait(1, 1), None);
        pacer.record_submitted(2, 1);
        pacer.record_submitted(3, 1);
        assert_eq!(pacer.fence_to_wait(2, 1), Some(2));
        assert_eq!(pacer.fence_to_wait(1, 1), Some(3));
        assert_eq!(pacer.fence_to_wait(0, 1), None);
        pacer.clear();
        assert_eq!(pacer.fence_to_wait(1, 1), None);
    }

    #[test]
    fn post_gpu_schedule_spaces_all_multipliers_evenly_without_tail_collision() {
        let t0 = Instant::now();
        // Zero generated frames (eval fallback): present Native immediately.
        assert_eq!(
            schedule_post_gpu_presents(t0, Duration::from_millis(20), 0),
            vec![(t0, FrameSlot::Native)]
        );
        for period_ms in [16u64, 20, 24, 33, 48] {
            let period = Duration::from_millis(period_ms);
            for gen_cnt in 1..=5u32 {
                let sched = schedule_post_gpu_presents(t0, period, gen_cnt);
                assert_eq!(sched.len(), gen_cnt as usize + 1);
                assert_eq!(sched[0], (t0, FrameSlot::Synth(0)));
                assert_eq!(sched.last().unwrap().1, FrameSlot::Native);

                let expected_step = period / (gen_cnt + 1);
                for idx in 1..sched.len() {
                    let gap = sched[idx].0.duration_since(sched[idx - 1].0);
                    assert_eq!(
                        gap,
                        expected_step,
                        "uneven gap for {period_ms}ms {}x slot {idx}",
                        gen_cnt + 1
                    );
                }
                // Full slot headroom remains before expected arrival of Frame N+1 at `t0 + period`.
                let tail_headroom =
                    (t0 + period).saturating_duration_since(sched.last().unwrap().0);
                assert!(
                    tail_headroom >= expected_step,
                    "tail_headroom={tail_headroom:?} < step={expected_step:?}"
                );
            }
        }
    }

    #[test]
    fn async_eval_pacing_never_bifurcates_into_period2_sawtooth() {
        // Discrete-time simulation of the Pass 23 failure regime:
        // Fast CPU (C = 7.0 ms) feeding a saturated GPU (G = 20.0 ms, DLSS-G 2x).
        // With async present_queue decoupling, `T_dlssfg_present = 0.15 ms << G - C`,
        // so `eval_fence` pacing locks native intervals smoothly at G = 20.0 ms with 0 sawtooth.
        let cpu_ms = 7.0f64;
        let gpu_ms = 20.0f64;
        let submit_ms = 0.15f64;

        let mut pacer = EvalFencePacer::default();
        let mut cpu_now = 0.0f64;
        let mut gpu_done_at: Vec<f64> = vec![0.0]; // index = fence value
        let mut present_times: Vec<f64> = Vec::new();

        for frame_idx in 1..=60u64 {
            cpu_now += cpu_ms;
            let completed = gpu_done_at.iter().rposition(|&t| t <= cpu_now).unwrap_or(0) as u64;
            if let Some(wait_fv) = pacer.fence_to_wait(1, completed) {
                cpu_now = cpu_now.max(gpu_done_at[wait_fv as usize]);
            }
            let gpu_start = cpu_now.max(*gpu_done_at.last().unwrap());
            let gpu_finish = gpu_start + gpu_ms;
            gpu_done_at.push(gpu_finish);

            let completed_after =
                gpu_done_at.iter().rposition(|&t| t <= cpu_now).unwrap_or(0) as u64;
            pacer.record_submitted(frame_idx, completed_after);
            cpu_now += submit_ms;
            present_times.push(cpu_now);
        }

        let dts: Vec<f64> = present_times.windows(2).map(|w| w[1] - w[0]).collect();
        // Steady-state intervals (after first frame warmup) stay rock-flat at G = 20.0 ms.
        for pair in dts[2..].windows(2) {
            let delta = (pair[1] - pair[0]).abs();
            assert!(
                delta < 0.25,
                "period-2 sawtooth detected: dt0={:.2} ms dt1={:.2} ms",
                pair[0],
                pair[1]
            );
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

    #[test]
    fn fg_auto_pauses_in_menus_pause_screens_and_unfocused_windows_but_resumes_on_peek() {
        use super::{parse_menu_pause_env, should_auto_pause_fg};
        use pegasus_core::inquisitor::SceneState;

        assert!(parse_menu_pause_env(None));
        assert!(parse_menu_pause_env(Some("1")));
        assert!(!parse_menu_pause_env(Some("0")));
        assert!(!parse_menu_pause_env(Some("off")));

        // Normal focused gameplay runs FG uninterrupted.
        assert!(!should_auto_pause_fg(
            true,
            false,
            false,
            SceneState::Gameplay,
            true
        ));
        // Cutscenes and boot/loading keep existing input/movie-gate rules without false menu pause.
        assert!(!should_auto_pause_fg(
            true,
            false,
            false,
            SceneState::Cutscene,
            true
        ));
        // Interactive F1/F5 menu pauses FG cleanly.
        assert!(should_auto_pause_fg(
            true,
            true,
            false,
            SceneState::Gameplay,
            true
        ));
        // Holding Space to peek resumes FG live so visual preview is authentic.
        assert!(!should_auto_pause_fg(
            true,
            true,
            true,
            SceneState::Gameplay,
            true
        ));
        // In-game pause/menu screen pauses FG cleanly.
        assert!(should_auto_pause_fg(
            true,
            false,
            false,
            SceneState::Menu,
            true
        ));
        // Unfocused / alt-tabbed window pauses FG cleanly.
        assert!(should_auto_pause_fg(
            true,
            false,
            false,
            SceneState::Gameplay,
            false
        ));
        // Explicit opt-out (`PEGASUS_FG_MENU_PAUSE=0`) never auto-pauses.
        assert!(!should_auto_pause_fg(
            false,
            true,
            false,
            SceneState::Menu,
            false
        ));
    }
}
