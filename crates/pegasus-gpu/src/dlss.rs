//! PegasusVI upscaler bridge: NVIDIA DLSS Super Resolution, DLSS Ray
//! Reconstruction (`nvngx_dlssd.dll`), AMD FSR and Intel XeSS-SR.
//!
//! Intercepts the title's four `amd_fidelityfx_loader_xbox.dll` entry points
//! (`create_context`, `destroy_context`, `query`, `dispatch`), routing to
//! dynamically loaded NGX, AMD FidelityFX or explicit Intel XeSS-SR,
//! with live settings switches applied cleanly on the render thread's frame reset.

use std::ffi::{CStr, c_void};
use std::sync::atomic::{self, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::core::Interface;
use windows_sys::Win32::System::LibraryLoader as loader;
use windows_sys::Win32::System::Registry as reg;

use crate::object::This;

mod xess;
/// Intel XeSS-SR is explicit only. Its FG selection is independent.
pub const XESS: u32 = 3;

/// Only startup may load the SDK. Probe an installed SR component for
/// subsequent F1 switches, without changing either Auto preference.
pub fn probe_xess_at_startup() -> Option<Result<String, String>> {
    let explicit = REQ_BACKEND.load(Ordering::Relaxed) == XESS;
    xess::probe(explicit)
}

/// Device eligibility is distinct from successful upscaling.
pub fn xess_available() -> bool {
    GLOBAL_DISABLED_WHY.get().is_none() && xess::available()
}

/// Called once title recording has stopped, before host device teardown.
pub fn shutdown_xess() {
    xess::shutdown();
}

/// Returns whether PegasusVI upscaler interception is enabled (on unless `PEGASUS_UPSCALER=off`).
pub fn upscaler_wanted() -> bool {
    // env gate for upscaler hook
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_UPSCALER")
            .map_or(true, |raw| !raw.trim().eq_ignore_ascii_case("off"))
    })
}

/// Active upscaler backend identifiers.
pub const OWN: u32 = 0u32; // title native TAA2
pub const DLSS: u32 = 1u32; // NVIDIA NGX DLSS
pub const FSR: u32 = 2u32; // AMD FidelityFX SR
const BACKEND_AUTO: u32 = u32::MAX;

/// DLSS render model preset choices exposed by settings (`Auto`, `CNN`, `Transformer`).
pub const MODEL_AUTO: u32 = 0u32;
pub const MODEL_CNN: u32 = 1u32;
pub const MODEL_TRANSFORMER: u32 = 2u32;

const RENDER_TILE_ALIGN: i32 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
struct UpscalerSelection {
    backend: u32,
    scale_bits: u32,
    packed_render_dims: u32,
    model_choice: u32,
    use_rr: bool,
}

static REQ_BACKEND: atomic::AtomicU32 = atomic::AtomicU32::new(BACKEND_AUTO);
static REQ_SCALE_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(0x3F00_0000);
static REQ_RENDER_PACKED: atomic::AtomicU32 = atomic::AtomicU32::new(0);
static REQ_MODEL: atomic::AtomicU32 = atomic::AtomicU32::new(MODEL_AUTO);
static REQ_RR: atomic::AtomicBool = atomic::AtomicBool::new(false);

static APPLIED_READY: atomic::AtomicBool = atomic::AtomicBool::new(false);
static APPLIED_GUARD: Mutex<()> = Mutex::new(());
static APPLIED_BACKEND: atomic::AtomicU32 = atomic::AtomicU32::new(OWN);
static APPLIED_SCALE_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(0x3F00_0000);
static APPLIED_RENDER_PACKED: atomic::AtomicU32 = atomic::AtomicU32::new(0);
static APPLIED_MODEL: atomic::AtomicU32 = atomic::AtomicU32::new(MODEL_AUTO);
static APPLIED_RR: atomic::AtomicBool = atomic::AtomicBool::new(false);

static RR_SUPPORTED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static RR_FAILED_ONCE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static RR_LAST_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static RESET_PENDING: atomic::AtomicBool = atomic::AtomicBool::new(false);

static UNAVAILABLE_WHY: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];
static GUEST_RESET_FLAG_ADDR: atomic::AtomicUsize = atomic::AtomicUsize::new(0);
static RENDER_HOOK_ACTIVE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static GLOBAL_DISABLED_WHY: OnceLock<String> = OnceLock::new();

fn backend_ready(backend_id: u32) -> bool {
    match backend_id {
        DLSS => NGX_STATE.get().is_some(),
        FSR => crate::fsr::runtime_ready(), // FidelityFX SR ready
        XESS => xess_available(),
        OWN => true,
        _ => false,
    }
}

fn backend_label(backend_id: u32) -> &'static str {
    if backend_id == DLSS {
        "DLSS"
    } else if backend_id == FSR {
        "FSR"
    } else if backend_id == XESS {
        "XeSS"
    } else {
        "Native TAA2"
    }
}

fn model_label(choice: u32) -> &'static str {
    match choice {
        MODEL_CNN => "CNN (Preset E)",
        MODEL_TRANSFORMER => "Transformer (Preset M)",
        _ => "Auto",
    }
}

fn encode_dims(dims: Option<(u32, u32)>) -> u32 {
    match dims {
        Some((w, h)) if w > 0 && h > 0 => ((w.min(0xFFFF)) << 16) | h.min(0xFFFF),
        _ => 0,
    }
}

fn decode_dims(packed: u32) -> Option<(u32, u32)> {
    (packed != 0).then_some((packed >> 16, packed & 0xFFFF))
}

fn resolve_requested_backend() -> u32 {
    resolve_backend(REQ_BACKEND.load(Ordering::Relaxed), backend_ready)
}

fn resolve_backend(request: u32, ready: impl Fn(u32) -> bool) -> u32 {
    match request {
        BACKEND_AUTO => [DLSS, FSR].into_iter().find(|&id| ready(id)).unwrap_or(OWN),
        id if matches!(id, DLSS | FSR | XESS) && ready(id) => id,
        _ => OWN, // fallback to native TAA2
    }
}

fn current_requested() -> UpscalerSelection {
    let backend = resolve_requested_backend();
    UpscalerSelection {
        backend,
        scale_bits: REQ_SCALE_BITS.load(Ordering::Relaxed),
        packed_render_dims: REQ_RENDER_PACKED.load(Ordering::Relaxed),
        model_choice: REQ_MODEL.load(Ordering::Relaxed),
        use_rr: backend == DLSS
            && REQ_RR.load(Ordering::Relaxed)
            && RR_SUPPORTED.load(Ordering::Relaxed)
            && !RR_FAILED_ONCE.load(Ordering::Relaxed),
    }
}

fn current_applied() -> UpscalerSelection {
    UpscalerSelection {
        backend: APPLIED_BACKEND.load(Ordering::Relaxed),
        scale_bits: APPLIED_SCALE_BITS.load(Ordering::Relaxed),
        packed_render_dims: APPLIED_RENDER_PACKED.load(Ordering::Relaxed),
        model_choice: APPLIED_MODEL.load(Ordering::Relaxed),
        use_rr: APPLIED_RR.load(Ordering::Relaxed),
    }
}

fn commit_applied(sel: UpscalerSelection) {
    if sel.backend == XESS || APPLIED_BACKEND.load(Ordering::Relaxed) == XESS {
        xess::reset_history();
        RR_LAST_FRAME.store(0, Ordering::Relaxed);
    }
    APPLIED_BACKEND.store(sel.backend, Ordering::Relaxed);
    APPLIED_SCALE_BITS.store(sel.scale_bits, Ordering::Relaxed);
    APPLIED_RENDER_PACKED.store(sel.packed_render_dims, Ordering::Relaxed);
    APPLIED_MODEL.store(sel.model_choice, Ordering::Relaxed);
    APPLIED_RR.store(sel.use_rr, Ordering::Relaxed);
    crate::rr::follow(sel.use_rr);
    APPLIED_READY.store(true, Ordering::Release);
}

fn update_reset_dirty() {
    if !APPLIED_READY.load(Ordering::Acquire) {
        return;
    }
    let changed = current_applied() != current_requested();
    RESET_PENDING.store(changed, Ordering::Release);
}

/// Requests a backend (`OWN`, `DLSS`, `FSR`, `XESS`, or `None` for Auto).
pub fn request_backend(which: Option<u32>) {
    // settings backend selector
    let resolved = which
        .filter(|&w| matches!(w, OWN | DLSS | FSR | XESS))
        .unwrap_or(BACKEND_AUTO);
    REQ_BACKEND.store(resolved, Ordering::Relaxed);
    update_reset_dirty();
}

/// Records the first backend failure for menu display.
pub fn missing(backend: u32, reason: &str) {
    if let Some(cell) = backend
        .checked_sub(1)
        .and_then(|idx| UNAVAILABLE_WHY.get(idx as usize))
    {
        let _ = cell.set(reason.to_owned());
    }
}

/// Requests a render-to-output scale ratio applied at the next frame reset.
pub fn ask_scale(ratio: f64) {
    REQ_SCALE_BITS.store((ratio as f32).to_bits(), Ordering::Relaxed);
    update_reset_dirty();
}

/// Requests an explicit render resolution (`None` = auto from quality scale).
pub fn ask_render_size(dims: Option<(u32, u32)>) {
    REQ_RENDER_PACKED.store(encode_dims(dims), Ordering::Relaxed);
    update_reset_dirty();
}

/// Requests a DLSS render preset model (`MODEL_AUTO`, `MODEL_CNN`, `MODEL_TRANSFORMER`).
pub fn ask_model(choice: Option<u32>) {
    let val = choice
        .filter(|&m| matches!(m, MODEL_AUTO | MODEL_CNN | MODEL_TRANSFORMER))
        .unwrap_or(MODEL_AUTO);
    REQ_MODEL.store(val, Ordering::Relaxed);
    update_reset_dirty();
}

/// Enables or disables DLSS Ray Reconstruction (`nvngx_dlssd.dll`) at the next frame reset.
pub fn ask_ray_reconstruction(enable: bool) {
    REQ_RR.store(enable, Ordering::Relaxed);
    update_reset_dirty();
}

/// Returns whether DLSS Ray Reconstruction is supported and has not failed this session.
pub fn ray_reconstruction_available() -> bool {
    RR_SUPPORTED.load(Ordering::Relaxed) && !RR_FAILED_ONCE.load(Ordering::Relaxed)
}

/// Formats localized Ray Reconstruction status for the settings overlay.
pub fn ray_reconstruction_status() -> String {
    if !RR_SUPPORTED.load(Ordering::Relaxed) {
        return pegasus_core::i18n::text("status.rr_missing").to_owned();
    }
    if RR_FAILED_ONCE.load(Ordering::Relaxed) {
        return pegasus_core::i18n::text("status.rr_refused").to_owned();
    }
    if !REQ_RR.load(Ordering::Relaxed) {
        return String::new();
    }
    if resolve_requested_backend() != DLSS {
        return pegasus_core::i18n::text("status.rr_needs_dlss").to_owned();
    }
    if APPLIED_READY.load(Ordering::Acquire) && current_applied() != current_requested() {
        let key = if switches_live() {
            "status.waits_frame_reset"
        } else {
            "status.taken_next_start"
        };
        return pegasus_core::i18n::text(key).to_owned();
    }
    let key = if ray_reconstruction_active() {
        "status.rr_answers"
    } else {
        "status.rr_fallback"
    };
    pegasus_core::i18n::text(key).to_owned()
}

/// Returns true if Ray Reconstruction evaluated within the last 8 frames.
pub fn ray_reconstruction_active() -> bool {
    let last_f = RR_LAST_FRAME.load(Ordering::Relaxed);
    last_f != 0 && crate::frame::frame_index() <= last_f.saturating_add(8)
}

/// Maps `model` (`MODEL_AUTO`/`MODEL_CNN`/`MODEL_TRANSFORMER`) to an NGX render preset ID.
pub const fn effective_preset_for(model: u32, env_preset: u32) -> u32 {
    match model {
        MODEL_CNN => NGX_PRESET_E,
        MODEL_TRANSFORMER => NGX_PRESET_M,
        _ => env_preset,
    }
}

/// Registers the title's `g_frame_reset_request` address for live upscaler switching.
pub fn reset_hooked(flag_addr: usize) {
    GUEST_RESET_FLAG_ADDR.store(flag_addr, Ordering::Relaxed);
}

/// Marks the render-thread frame-begin hook active so frame resets can be raised safely.
pub fn note_render_hook() {
    // called once when render-thread hook installs
    RENDER_HOOK_ACTIVE.store(true, Ordering::Relaxed);
}

/// Records a global reason why no host upscaler is hooked in this session.
pub fn not_used(reason: &str) {
    let _ = GLOBAL_DISABLED_WHY.set(reason.to_owned());
}

/// Returns whether live upscaler switching via title frame-reset is active.
pub fn switches_live() -> bool {
    // checks live switching hooks
    GLOBAL_DISABLED_WHY.get().is_none()
        && GUEST_RESET_FLAG_ADDR.load(Ordering::Relaxed) != 0
        && RENDER_HOOK_ACTIVE.load(Ordering::Relaxed)
}

/// Formats localized upscaler status text for the settings menu.
pub fn status_text() -> String {
    // settings menu upscaler status
    if let Some(why) = GLOBAL_DISABLED_WHY.get() {
        if REQ_BACKEND.load(Ordering::Relaxed) == XESS {
            let detail = UNAVAILABLE_WHY[2].get().unwrap_or(why);
            return pegasus_core::i18n::format(
                "status.upscaler_missing",
                &[&backend_label(XESS), &format!("{detail} (Native TAA2)")],
            );
        }
        return pegasus_core::i18n::format("status.not_there", &[why]);
    }
    let mut parts: Vec<String> = Vec::new();
    let req = REQ_BACKEND.load(Ordering::Relaxed);
    if req == XESS && !backend_ready(req) {
        let why = UNAVAILABLE_WHY[2]
            .get()
            .map(String::as_str)
            .unwrap_or_else(|| pegasus_core::i18n::text("status.not_readied"));
        parts.push(pegasus_core::i18n::format(
            "status.upscaler_missing",
            &[
                &backend_label(XESS),
                &format!("{why} ({})", backend_label(active_backend())),
            ],
        ));
    }
    if matches!(req, DLSS | FSR) && !backend_ready(req) {
        let why = UNAVAILABLE_WHY[req as usize - 1]
            .get()
            .map(String::as_str)
            .unwrap_or_else(|| pegasus_core::i18n::text("status.not_readied"));
        parts.push(pegasus_core::i18n::format(
            "status.upscaler_missing",
            &[&backend_label(req), &why],
        ));
    }
    let has_pending =
        APPLIED_READY.load(Ordering::Acquire) && current_applied() != current_requested();
    if has_pending {
        let key = if switches_live() {
            "status.waits_frame_reset"
        } else {
            "status.taken_next_start"
        };
        parts.push(pegasus_core::i18n::text(key).to_owned());
    } else {
        let active = if APPLIED_READY.load(Ordering::Acquire) {
            APPLIED_BACKEND.load(Ordering::Relaxed)
        } else {
            resolve_requested_backend()
        };
        match active {
            DLSS => parts.push(pegasus_core::i18n::text("status.dlss_answers").to_owned()),
            FSR => parts.push(fsr_answers_text()),
            XESS if xess_available() => {
                let key = if xess::active() {
                    "status.xess_answers"
                } else {
                    "status.xess_pending"
                };
                parts.push(pegasus_core::i18n::text(key).to_owned());
            }
            _ => {}
        }
    }
    parts.join(" ")
}

/// Menu line for FidelityFX SR answering the title; names the runtime version when it is known.
fn fsr_answers_text() -> String {
    crate::fsr::runtime_version().map_or_else(
        || pegasus_core::i18n::text("status.fsr_answers").to_owned(),
        |v| pegasus_core::i18n::format("status.fsr_version_answers", &[&v]),
    )
}

fn ensure_applied() -> UpscalerSelection {
    if APPLIED_READY.load(Ordering::Acquire) {
        return current_applied();
    }
    let _lock = APPLIED_GUARD.lock().unwrap_or_else(|p| p.into_inner());
    if !APPLIED_READY.load(Ordering::Acquire) {
        commit_applied(current_requested());
        RESET_PENDING.store(false, Ordering::Release);
    }
    current_applied()
}

/// Called by the render thread at frame start; sets `g_frame_reset_request` when settings changed.
pub fn on_render_frame() {
    // render-thread frame-start hook
    #[cfg(feature = "diagnostics")]
    poll_rr_toggle_schedule();
    let flag_addr = GUEST_RESET_FLAG_ADDR.load(Ordering::Relaxed);
    if flag_addr != 0 && RESET_PENDING.load(Ordering::Acquire) {
        // SAFETY: title global byte `g_frame_reset_request` read on render/update threads.
        unsafe { (flag_addr as *mut u8).write_volatile(1) };
    }
}

#[cfg(feature = "diagnostics")]
fn poll_rr_toggle_schedule() {
    static SCHEDULE: OnceLock<(std::time::Instant, Vec<f32>)> = OnceLock::new();
    static STEP_IDX: atomic::AtomicU32 = atomic::AtomicU32::new(0);
    let (boot, stamps) = SCHEDULE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_RR_TOGGLE_AT").unwrap_or_default();
        let times = raw
            .split(',')
            .filter_map(|tok| tok.trim().parse::<f32>().ok())
            .collect();
        (std::time::Instant::now(), times)
    });
    let idx = STEP_IDX.load(Ordering::Relaxed) as usize;
    if stamps
        .get(idx)
        .is_some_and(|&secs| boot.elapsed().as_secs_f32() >= secs)
    {
        STEP_IDX.store((idx + 1) as u32, Ordering::Relaxed);
        let next = !REQ_RR.load(Ordering::Relaxed);
        tracing::info!(
            next,
            frame = crate::frame::frame_index(),
            "pegasus dlss: scheduled RR toggle"
        );
        ask_ray_reconstruction(next);
    }
}

#[cfg(feature = "diagnostics")]
fn inject_rr_failure(is_eval: bool) -> Option<u32> {
    static MODE: OnceLock<u32> = OnceLock::new();
    static EVAL_CNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
    let mode = *MODE.get_or_init(|| {
        match pegasus_core::env::var("PEGASUS_RR_FAIL")
            .as_deref()
            .map(str::trim)
        {
            Ok("create") => 1,
            Ok("evaluate") => 2,
            _ => 0,
        }
    });
    let trigger = match (mode, is_eval) {
        (1, false) => true,
        (2, true) => EVAL_CNT.fetch_add(1, Ordering::Relaxed) >= 300,
        _ => false,
    };
    trigger.then_some(0xBAD0_0001)
}

#[cfg(not(feature = "diagnostics"))]
#[inline]
fn inject_rr_failure(_is_eval: bool) -> Option<u32> {
    None
}

fn applied_or_requested_backend() -> u32 {
    if APPLIED_READY.load(Ordering::Acquire) {
        APPLIED_BACKEND.load(Ordering::Relaxed)
    } else {
        resolve_requested_backend()
    }
}

/// XeSS is reported as active only after successful execution.
pub(crate) fn active_backend() -> u32 {
    let backend = applied_or_requested_backend();
    if backend == XESS {
        xess::effective_backend()
    } else {
        backend
    }
}

/// Returns the last observed `[render_w, render_h, output_w, output_h]` dispatch dimensions.
pub(crate) fn last_sizes() -> [u32; 4] {
    LAST_DIMS
        .each_ref()
        .map(|slot| slot.load(Ordering::Relaxed))
}

/// Returns the active render-to-output scale ratio (`0.333..=1.0`).
pub(crate) fn active_scale() -> f32 {
    let raw = if APPLIED_READY.load(Ordering::Acquire) {
        APPLIED_SCALE_BITS.load(Ordering::Relaxed)
    } else {
        REQ_SCALE_BITS.load(Ordering::Relaxed)
    };
    f32::from_bits(raw)
}

/// Returns whether DLSS or FSR is currently active in place of native TAA2.
pub(crate) fn on() -> bool {
    active_backend() != OWN
}

/// Hooked at the start of the title's frame reset: adopts pending upscaler settings atomically.
pub fn on_frame_reset() {
    // guest frame-reset callback
    crate::slotfree::new_frame(); // notify slotfree tracker
    crate::rr::forget();
    let _lock = APPLIED_GUARD.lock().unwrap_or_else(|p| p.into_inner());
    let prev = APPLIED_READY.load(Ordering::Acquire).then(current_applied);
    let next = current_requested();
    commit_applied(next);
    RESET_PENDING.store(false, Ordering::Release);
    if prev != Some(next) {
        let dims_label = decode_dims(next.packed_render_dims)
            .map_or_else(|| String::from("auto"), |(w, h)| format!("{w}x{h}"));
        tracing::info!(
            backend = backend_label(next.backend),
            scale = f32::from_bits(next.scale_bits),
            render_size = %dims_label,
            model = model_label(next.model_choice),
            rr = next.use_rr,
            "pegasus upscaler: applied configuration at frame reset"
        );
    }
}

/// Returns true when PegasusVI intercepts the title's FidelityFX upscaler path.
pub fn intercepts_ffx() -> bool {
    ensure_applied().backend != OWN
}

/// Pure helper snapping requested render dimensions (explicit or scale-derived) to the 16px tile grid.
pub fn resolve_render_size(
    explicit: Option<(u32, u32)>,
    scale: f64,
    out_w: i32,
    out_h: i32,
) -> (i32, i32) {
    if let Some((req_w, req_h)) = explicit.filter(|&(w, h)| w > 0 && h > 0) {
        let snap_axis = |req: u32, limit: i32| -> i32 {
            let max_tiles = (limit / RENDER_TILE_ALIGN).max(1);
            let clamped = (req as i32).min(limit.max(RENDER_TILE_ALIGN));
            let tiles = (clamped + RENDER_TILE_ALIGN / 2) / RENDER_TILE_ALIGN;
            tiles.clamp(1, max_tiles) * RENDER_TILE_ALIGN
        };
        return (snap_axis(req_w, out_w), snap_axis(req_h, out_h));
    }
    let scale_axis = |limit: i32| -> i32 {
        let tiles = (f64::from(limit) * scale / f64::from(RENDER_TILE_ALIGN) + 0.5).floor() as i32;
        tiles.clamp(1, (limit / RENDER_TILE_ALIGN).max(1)) * RENDER_TILE_ALIGN
    };
    (scale_axis(out_w), scale_axis(out_h))
}

/// Computes grid-snapped render dimensions for output `out_w x out_h`.
pub fn render_size(out_w: i32, out_h: i32) -> (i32, i32) {
    let sel = ensure_applied();
    resolve_render_size(
        decode_dims(sel.packed_render_dims),
        f64::from(f32::from_bits(sel.scale_bits)),
        out_w,
        out_h,
    )
}

// Guest FidelityFX ABI constants (`ffx_api.h` / `ffx_upscale.h`).
const FFX_OK_RC: u32 = 0;
const FFX_ERR_GENERIC: u32 = 1;
const FFX_ERR_UNKNOWN_DESC: u32 = 2;
const FFX_ERR_INVALID_PARAM: u32 = 6;
const FFX_DESC_CREATE_UPSCALE: u64 = 0x0001_0000;
const FFX_DESC_DISPATCH_UPSCALE: u64 = 0x0001_0001;
const FFX_DESC_QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const FFX_DESC_QUERY_JITTER_OFF: u64 = 0x0001_0005;
const FFX_DESC_QUERY_GPU_MEM: u64 = 0x0001_0008;

const FFX_FLAG_HDR: u32 = 1 << 0;
const FFX_FLAG_DISPLAY_MV: u32 = 1 << 1;
const FFX_FLAG_JITTERED_MV: u32 = 1 << 2;
const FFX_FLAG_INVERTED_DEPTH: u32 = 1 << 3;
const FFX_FLAG_AUTO_EXPOSURE: u32 = 1 << 5;

// NVIDIA NGX SDK constants (`nvsdk_ngx_defs.h`).
const NGX_API_VER: u32 = 0x15;
const NGX_ENGINE_TYPE_CUSTOM: i32 = 0;
const NGX_FEAT_DLSS_SR: i32 = 1;
const NGX_FEAT_DLSS_RR: i32 = 13;
const RR_DENOISE_UNIFIED: i32 = 1;
const RR_ROUGHNESS_PACKED: i32 = 1;
const RR_DEPTH_HARDWARE: i32 = 1;

const NGX_DLSS_HDR: i32 = 1 << 0;
const NGX_DLSS_MV_LOWRES: i32 = 1 << 1;
const NGX_DLSS_MV_JITTERED: i32 = 1 << 2;
const NGX_DLSS_DEPTH_INV: i32 = 1 << 3;
const NGX_DLSS_AUTO_EXP: i32 = 1 << 6;

const NGX_PRESET_E: u32 = 5;
const NGX_PRESET_M: u32 = 13;

/// Returns true if an `NVSDK_NGX_Result` code indicates success.
pub(crate) fn succeeded(code: u32) -> bool {
    (code & 0xFFF0_0000) != 0xBAD0_0000
}

/// Human-readable NGX failure identifier and explanation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NgxFailure {
    // NGX status name + meaning
    pub name: &'static str,    // NGX symbolic failure suffix
    pub meaning: &'static str, // concise description
}

const NGX_ERROR_TABLE: [(&str, &str); 19] = [
    ("Fail", "unspecified NGX failure"),
    (
        "FeatureNotSupported",
        "feature unsupported on this GPU, OS, or graphics API",
    ),
    (
        "PlatformError",
        "underlying OS, graphics API, or NvAPI call failed",
    ),
    (
        "FeatureAlreadyExists",
        "matching feature instance already exists",
    ),
    ("FeatureNotFound", "feature handle not recognized by NGX"),
    (
        "InvalidParameter",
        "parameter value/type invalid or mandatory parameter omitted",
    ),
    (
        "ScratchBufferTooSmall",
        "supplied scratch allocation is missing or undersized",
    ),
    ("NotInitialized", "NGX runtime has not been initialized"),
    (
        "UnsupportedInputFormat",
        "input texture DXGI format is unsupported",
    ),
    (
        "RWFlagMissing",
        "output surface lacks unordered-access flag",
    ),
    (
        "MissingInput",
        "required input texture or parameter was not bound",
    ),
    (
        "UnableToInitializeFeature",
        "feature DLL could not be loaded or initialized",
    ),
    (
        "OutOfDate",
        "display driver or NGX model DLL requires update",
    ),
    ("OutOfGPUMemory", "insufficient GPU video memory"),
    ("UnsupportedFormat", "surface format is unsupported"),
    (
        "UnableToWriteToAppDataPath",
        "NGX data folder is not writable",
    ),
    (
        "UnsupportedParameter",
        "parameter or value unsupported by this NGX version",
    ),
    ("Denied", "feature restricted by NVIDIA driver policy"),
    (
        "NotImplemented",
        "feature path unimplemented in this NGX/driver version",
    ),
];

/// Resolves an NGX failure code (`0xBAD0_0000..=0xBAD0_0012`) to its symbolic name & description.
pub(crate) fn result_name(code: u32) -> Option<NgxFailure> {
    let offset = code.checked_sub(0xBAD0_0000)? as usize;
    let &(sym, desc) = NGX_ERROR_TABLE.get(offset)?;
    Some(NgxFailure {
        name: sym,
        meaning: desc,
    })
}

/// Formats an NGX status code with symbolic name and description when known.
pub(crate) fn rc_text(code: u32) -> String {
    match result_name(code) {
        Some(info) => format!("{code:#x} ({}: {})", info.name, info.meaning),
        None => format!("{code:#x}"),
    }
}

/// Formats an optional signed `FeatureInitResult` capability integer.
pub(crate) fn init_result_text(raw: Option<i32>) -> String {
    match raw {
        Some(v) => rc_text(v as u32),
        None => String::from("not given"),
    }
}

// Dynamic NGX C entry-point signatures. Every NGX entry point returns an `NVSDK_NGX_Result`.
type NgxRc = u32;
type FnNgxInitProject = unsafe extern "C" fn(
    *const u8,
    i32,
    *const u8,
    *const u16,
    *mut c_void,
    u32,
    *const NgxCommonInfo,
) -> NgxRc;
pub(crate) type GetParams = unsafe extern "C" fn(*mut *mut NgxParameter) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(*mut NgxParameter) -> u32;
pub(crate) type FeatureCreateFn =
    unsafe extern "C" fn(*mut c_void, i32, *mut NgxParameter, *mut *mut c_void) -> u32;
pub(crate) type FeatureEvaluateFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, *const NgxParameter, *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(*mut c_void) -> u32;
type FnNgxLog = unsafe extern "C" fn(*const u8, u32, i32);

#[repr(C)]
struct NgxCommonInfo {
    search_paths: *const *const u16,
    num_paths: u32,
    internal_data: *mut c_void,
    log_cb: Option<FnNgxLog>,
    verbosity: u32,
    disable_other_sinks: bool,
}

/// Opaque C++ `NVSDK_NGX_Parameter` object starting with its virtual method table pointer.
#[repr(C)]
pub(crate) struct NgxParameter {
    // opaque NGX parameter map
    vptr: *const usize,
}

/// Probed vtable slot indices for `NVSDK_NGX_Parameter` (MSVC reverse-overload vs declared order).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotLayout {
    // probed NGX vtable slot table
    slot_set_u32: usize,
    slot_set_i32: usize,
    slot_set_f32: usize,
    slot_set_d3d12: usize,
    slot_set_ptr: usize,
    slot_get_u32: usize,
    slot_get_i32: usize,
    slot_get_f32: usize,
    desc: &'static str,
}

const VTABLE_CANDIDATES: [SlotLayout; 2] = [
    SlotLayout {
        slot_set_u32: 4,
        slot_set_i32: 3,
        slot_set_f32: 6,
        slot_set_d3d12: 1,
        slot_set_ptr: 0,
        slot_get_u32: 12,
        slot_get_i32: 11,
        slot_get_f32: 14,
        desc: "MSVC reverse overload order",
    },
    SlotLayout {
        slot_set_u32: 3,
        slot_set_i32: 4,
        slot_set_f32: 1,
        slot_set_d3d12: 6,
        slot_set_ptr: 7,
        slot_get_u32: 11,
        slot_get_i32: 12,
        slot_get_f32: 9,
        desc: "declared overload order",
    },
];

/// Typed wrapper over an `NVSDK_NGX_Parameter*` using its probed vtable layout.
#[derive(Clone, Copy)]
pub(crate) struct ParamTable {
    // typed wrapper over NGX parameter map
    pub(crate) params: *mut NgxParameter, // live NGX parameter map pointer
    pub(crate) layout: SlotLayout,        // verified vtable slot indices
}

impl ParamTable {
    // NGX vtable dispatch methods
    fn vfn(&self, idx: usize) -> usize {
        // SAFETY: live NGX parameter map whose vtable has 17 slots; `idx < 17`.
        unsafe { (*self.params).vptr.add(idx).read() }
    }

    pub(crate) fn set_u32(&self, key: &CStr, val: u32) {
        // SAFETY: probed vtable entry matches `Set(const char*, unsigned int)`.
        let method: unsafe extern "C" fn(*mut NgxParameter, *const u8, u32) =
            unsafe { std::mem::transmute(self.vfn(self.layout.slot_set_u32)) };
        unsafe { method(self.params, key.as_ptr().cast(), val) };
    }

    pub(crate) fn set_i32(&self, key: &CStr, val: i32) {
        // SAFETY: probed vtable entry matches `Set(const char*, int)`.
        let method: unsafe extern "C" fn(*mut NgxParameter, *const u8, i32) =
            unsafe { std::mem::transmute(self.vfn(self.layout.slot_set_i32)) };
        unsafe { method(self.params, key.as_ptr().cast(), val) };
    }

    pub(crate) fn set_f32(&self, key: &CStr, val: f32) {
        // SAFETY: probed vtable entry matches `Set(const char*, float)`.
        let method: unsafe extern "C" fn(*mut NgxParameter, *const u8, f32) =
            unsafe { std::mem::transmute(self.vfn(self.layout.slot_set_f32)) };
        unsafe { method(self.params, key.as_ptr().cast(), val) };
    }

    pub(crate) fn set_resource(&self, key: &CStr, ptr: *mut c_void) {
        // SAFETY: probed vtable entry matches `Set(const char*, ID3D12Resource*)`.
        let method: unsafe extern "C" fn(*mut NgxParameter, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.vfn(self.layout.slot_set_d3d12)) };
        unsafe { method(self.params, key.as_ptr().cast(), ptr) };
    }

    pub(crate) fn set_pointer(&self, key: &CStr, ptr: *const c_void) {
        // SAFETY: probed vtable entry matches `Set(const char*, void*)`.
        let method: unsafe extern "C" fn(*mut NgxParameter, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.vfn(self.layout.slot_set_ptr)) };
        unsafe { method(self.params, key.as_ptr().cast(), ptr) };
    }

    fn get_raw(&self, slot_idx: usize, key: &CStr) -> Option<u64> {
        let mut storage = 0u64;
        // SAFETY: probed getter writes at most 8 bytes into `storage`.
        let method: unsafe extern "C" fn(*const NgxParameter, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.vfn(slot_idx)) };
        let rc = unsafe { method(self.params, key.as_ptr().cast(), &mut storage) };
        succeeded(rc).then_some(storage)
    }

    pub(crate) fn get_i32(&self, key: &CStr) -> Option<i32> {
        self.get_raw(self.layout.slot_get_i32, key)
            .map(|bits| bits as u32 as i32)
    }

    pub(crate) fn get_u32(&self, key: &CStr) -> Option<u32> {
        self.get_raw(self.layout.slot_get_u32, key)
            .map(|bits| bits as u32)
    }
}

/// Loaded NGX core function table and session-wide configuration.
pub(crate) struct NgxRuntime {
    // loaded NGX runtime entry points
    pub(crate) capability: GetParams,   // capability parameter query
    pub(crate) allocate: GetParams,     // parameter block allocator
    pub(crate) destroy: DestroyParams,  // parameter block destructor
    pub(crate) create: FeatureCreateFn, // D3D12 feature creation
    pub(crate) evaluate: FeatureEvaluateFn, // D3D12 feature evaluation
    pub(crate) release: ReleaseFeature, // D3D12 feature release
    pub(crate) layout: SlotLayout,      // verified vtable slot table
    env_preset: u32,
    invert_jitter: bool,
}

// SAFETY: immutable function pointers and flags; all NGX calls synchronize via `NGX_MUTEX`.
unsafe impl Send for NgxRuntime {} // synchronized by NGX_MUTEX
unsafe impl Sync for NgxRuntime {} // synchronized by NGX_MUTEX

static NGX_STATE: OnceLock<NgxRuntime> = OnceLock::new();
static NGX_MUTEX: Mutex<()> = Mutex::new(());

/// Returns the loaded NGX runtime after [`load_ngx`] succeeds.
pub(crate) fn runtime() -> Option<&'static NgxRuntime> {
    NGX_STATE.get()
}

/// Acquires the global serialization lock required around all NGX API calls.
pub(crate) fn ngx_guard() -> std::sync::MutexGuard<'static, ()> {
    // global NGX mutex
    NGX_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
}

fn to_wide_z(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn query_hklm_string(subkey: &str, value_name: &str) -> Option<String> {
    let key_w = to_wide_z(subkey);
    let val_w = to_wide_z(value_name);
    let mut wide_buf = vec![0u16; 1024];
    let mut byte_len = (wide_buf.len() * std::mem::size_of::<u16>()) as u32;
    // SAFETY: NUL-terminated UTF-16 registry names and writable output buffer.
    let rc = unsafe {
        reg::RegGetValueW(
            reg::HKEY_LOCAL_MACHINE,
            key_w.as_ptr(),
            val_w.as_ptr(),
            reg::RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            wide_buf.as_mut_ptr().cast(),
            &mut byte_len,
        )
    };
    if rc != 0 {
        return None;
    }
    let nul_pos = wide_buf
        .iter()
        .position(|&ch| ch == 0)
        .unwrap_or(wide_buf.len());
    Some(String::from_utf16_lossy(&wide_buf[..nul_pos]))
}

fn discover_ngx_dirs() -> Vec<String> {
    const NGX_REG_KEYS: [(&str, &str); 3] = [
        (
            "SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore",
            "NGXPath",
        ),
        (
            "SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore",
            "NGXPath",
        ),
        ("SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", "FullPath"),
    ];
    NGX_REG_KEYS
        .into_iter()
        .filter_map(|(k, v)| query_hklm_string(k, v))
        .collect()
}

fn load_ngx_core_dll() -> Result<(usize, String), String> {
    let mut attempted = Vec::new();
    let registry_paths = discover_ngx_dirs()
        .into_iter()
        .map(|dir| format!(r"{}\_nvngx.dll", dir.trim_end_matches('\\')));
    for candidate in registry_paths.chain([String::from("_nvngx.dll"), String::from("nvngx.dll")]) {
        let w = to_wide_z(&candidate);
        // SAFETY: NUL-terminated UTF-16 DLL path.
        let hmod = unsafe { loader::LoadLibraryW(w.as_ptr()) };
        if !hmod.is_null() {
            return Ok((hmod as usize, candidate));
        }
        attempted.push(candidate);
    }
    Err(format!(
        "NGX core DLL not found (tried: {})",
        attempted.join(", ")
    ))
}

fn lookup_ngx_symbol(module_addr: usize, sym: &CStr) -> Result<usize, String> {
    // SAFETY: valid loaded DLL handle and NUL-terminated ASCII symbol name.
    unsafe { loader::GetProcAddress(module_addr as _, sym.as_ptr().cast()) }
        .map(|fn_ptr| fn_ptr as usize)
        .ok_or_else(|| format!("NGX core missing symbol {}", sym.to_string_lossy()))
}

unsafe extern "C" fn on_ngx_log(msg: *const u8, _lvl: u32, _feat: i32) {
    if msg.is_null() {
        return;
    }
    // SAFETY: NGX runtime passes a valid NUL-terminated log message string.
    let cstr = unsafe { CStr::from_ptr(msg.cast()) };
    tracing::debug!(msg = cstr.to_string_lossy().trim_end(), "pegasus NGX log");
}

fn probe_vtable_layout(alloc_fn: GetParams, free_fn: DestroyParams) -> Option<SlotLayout> {
    for candidate in VTABLE_CANDIDATES {
        let mut raw_params = std::ptr::null_mut();
        // SAFETY: valid NGX parameter allocator function pointer.
        if !succeeded(unsafe { alloc_fn(&mut raw_params) }) || raw_params.is_null() {
            return None;
        }
        let map = ParamTable {
            params: raw_params,
            layout: candidate,
        };
        map.set_u32(c"pegasus.probe.u32", 0x1234_5678);
        map.set_f32(c"pegasus.probe.f32", 2.5);
        let ok_u32 = map.get_u32(c"pegasus.probe.u32") == Some(0x1234_5678);
        let ok_f32 = map
            .get_raw(candidate.slot_get_f32, c"pegasus.probe.f32")
            .map(|v| v as u32)
            == Some(2.5f32.to_bits());
        // SAFETY: parameter map returned by `alloc_fn`.
        unsafe { free_fn(raw_params) };
        if ok_u32 && ok_f32 {
            return Some(candidate);
        }
    }
    None
}

fn parse_preset_token(raw: Option<&str>) -> Result<u32, &str> {
    let trimmed = raw.unwrap_or("").trim();
    if trimmed.is_empty() {
        return Ok(NGX_PRESET_M);
    }
    if let Ok(num) = trimmed.parse::<u32>() {
        return if num <= 15 { Ok(num) } else { Err(trimmed) };
    }
    match trimmed.to_ascii_uppercase().as_bytes() {
        [ch @ b'A'..=b'O'] => Ok(u32::from(ch - b'A') + 1),
        _ => Err(trimmed),
    }
}

fn resolve_env_preset() -> u32 {
    let raw = pegasus_core::env::var("PEGASUS_DLSS_PRESET").ok();
    parse_preset_token(raw.as_deref()).unwrap_or_else(|bad| {
        tracing::warn!(
            value = bad,
            "PEGASUS_DLSS_PRESET invalid (expected A..O or 0..15); using Preset M"
        );
        NGX_PRESET_M
    })
}

fn format_preset(preset_id: u32) -> String {
    match preset_id {
        1..=15 => char::from(b'A' + (preset_id - 1) as u8).to_string(),
        other => other.to_string(),
    }
}

/// Initializes NVIDIA NGX on the host D3D12 device and probes DLSS SR + RR availability.
pub fn load_ngx() -> Result<String, String> {
    // one-time NGX core init
    let _zone = pegasus_tracy::zone!("pegasus dlss prepare");
    let host = crate::host::host().ok_or_else(|| String::from("host D3D12 device missing"))?;
    let (hmod, dll_path) = load_ngx_core_dll()?;

    let s_init = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let s_caps = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let s_alloc = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let s_free = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let s_create = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let s_eval = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let s_rel = lookup_ngx_symbol(hmod, c"NVSDK_NGX_D3D12_ReleaseFeature")?;

    // SAFETY: symbol addresses match NVIDIA NGX D3D12 C ABI declarations.
    let (fn_init, fn_caps, fn_alloc, fn_free, fn_create, fn_eval, fn_rel) = unsafe {
        (
            std::mem::transmute::<usize, FnNgxInitProject>(s_init),
            std::mem::transmute::<usize, GetParams>(s_caps),
            std::mem::transmute::<usize, GetParams>(s_alloc),
            std::mem::transmute::<usize, DestroyParams>(s_free),
            std::mem::transmute::<usize, FeatureCreateFn>(s_create),
            std::mem::transmute::<usize, FeatureEvaluateFn>(s_eval),
            std::mem::transmute::<usize, ReleaseFeature>(s_rel),
        )
    };

    let model_dir = pegasus_core::env::var("PEGASUS_DLSS_PATH")
        .ok()
        .filter(|p| !p.trim().is_empty());
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
        .filter(|d| !d.trim().is_empty());
    let mut search_dirs: Vec<String> = Vec::new();
    if let Some(dir) = model_dir.as_ref() {
        search_dirs.push(dir.clone());
    }
    if let Some(dir) = exe_dir
        && !search_dirs
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(&dir))
    {
        search_dirs.push(dir);
    }
    let leaked_paths: &'static [*const u16] = Box::leak(
        search_dirs
            .iter()
            .map(|dir| Box::leak(to_wide_z(dir).into_boxed_slice()).as_ptr())
            .collect(),
    );
    let want_log = pegasus_core::env::var_os("PEGASUS_DLSS_LOG").is_some_and(|v| v == "1");
    let common_info: &'static NgxCommonInfo = Box::leak(Box::new(NgxCommonInfo {
        search_paths: if leaked_paths.is_empty() {
            std::ptr::null()
        } else {
            leaked_paths.as_ptr()
        },
        num_paths: leaked_paths.len() as u32,
        internal_data: std::ptr::null_mut(),
        log_cb: want_log.then_some(on_ngx_log as FnNgxLog),
        verbosity: u32::from(want_log),
        disable_other_sinks: false,
    }));

    let app_data_w = to_wide_z(&std::env::temp_dir().to_string_lossy());
    const PROJECT_GUID: &CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    const ENGINE_VER_Z: &CStr = c"1.0";
    let dev_raw = host.device.as_raw();
    // SAFETY: live device pointer, NUL-terminated strings, and `'static` NgxCommonInfo.
    let init_rc = unsafe {
        fn_init(
            PROJECT_GUID.as_ptr().cast(),
            NGX_ENGINE_TYPE_CUSTOM,
            ENGINE_VER_Z.as_ptr().cast(),
            app_data_w.as_ptr(),
            dev_raw,
            NGX_API_VER,
            common_info,
        )
    };
    if !succeeded(init_rc) {
        return Err(format!(
            "NGX init failed ({}; core {dll_path})",
            rc_text(init_rc)
        ));
    }

    let layout = probe_vtable_layout(fn_alloc, fn_free)
        .ok_or_else(|| String::from("NGX parameter vtable layout probe failed"))?;

    let mut caps_ptr = std::ptr::null_mut();
    // SAFETY: valid NGX capability parameter query.
    let caps_rc = unsafe { fn_caps(&mut caps_ptr) };
    if !succeeded(caps_rc) || caps_ptr.is_null() {
        return Err(format!(
            "NGX capability query failed ({})",
            rc_text(caps_rc)
        ));
    }

    let cap_map = ParamTable {
        params: caps_ptr,
        layout,
    };
    let sr_avail = cap_map.get_i32(c"SuperSampling.Available");
    let sr_old_drv = cap_map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let sr_init_res = cap_map.get_i32(c"SuperSampling.FeatureInitResult");
    let rr_avail = cap_map.get_i32(c"SuperSamplingDenoising.Available");
    let rr_old_drv = cap_map.get_i32(c"SuperSamplingDenoising.NeedsUpdatedDriver");
    let rr_init_res = cap_map.get_i32(c"SuperSamplingDenoising.FeatureInitResult");
    let nr_avail = cap_map.get_i32(c"DLSSNR.Available");
    let nr_old_drv = cap_map.get_i32(c"DLSSNR.NeedsUpdatedDriver");
    let nr_min_maj = cap_map.get_u32(c"DLSSNR.MinDriverVersionMajor");
    let nr_min_min = cap_map.get_u32(c"DLSSNR.MinDriverVersionMinor");
    let nr_init_res = cap_map.get_i32(c"DLSSNR.FeatureInitResult");
    // SAFETY: capability parameter map owned by caller until destroyed.
    unsafe { fn_free(caps_ptr) };

    if sr_old_drv.is_some_and(|v| v != 0) {
        return Err(String::from(
            "DLSS requires an updated NVIDIA display driver",
        ));
    }
    if sr_avail != Some(1) {
        return Err(format!(
            "DLSS unavailable (Available={sr_avail:?}, FeatureInitResult={}, model_dir={})",
            init_result_text(sr_init_res),
            model_dir.as_deref().unwrap_or("unset")
        ));
    }

    let env_preset = resolve_env_preset();
    let invert_jitter = pegasus_core::env::var("PEGASUS_DLSS_JITTER").as_deref() == Ok("negate");
    let rr_ok = rr_avail == Some(1) && !rr_old_drv.is_some_and(|v| v != 0);
    RR_SUPPORTED.store(rr_ok, Ordering::Relaxed);

    let rr_summary = if rr_ok {
        String::from("Ray Reconstruction ready")
    } else {
        format!(
            "Ray Reconstruction unavailable (Available={rr_avail:?}, NeedsUpdatedDriver={rr_old_drv:?}, FeatureInitResult={})",
            init_result_text(rr_init_res)
        )
    };

    let _ = NGX_STATE.set(NgxRuntime {
        capability: fn_caps,
        allocate: fn_alloc,
        destroy: fn_free,
        create: fn_create,
        evaluate: fn_eval,
        release: fn_rel,
        layout,
        env_preset,
        invert_jitter,
    });
    let nr_summary =
        crate::dlssnr::record_ngx_caps(nr_avail, nr_old_drv, nr_min_maj, nr_min_min, nr_init_res);

    let summary = format!(
        "NGX core {dll_path}, models {}, preset {}, vtable {}{}; {rr_summary}; {nr_summary}",
        model_dir.as_deref().unwrap_or("process dir"),
        format_preset(env_preset),
        layout.desc,
        if invert_jitter {
            ", jitter negated"
        } else {
            ""
        }
    );
    Ok(summary)
}

/// Logs when the title's upscaler-mode selector was redirected to the FidelityFX hook path.
pub fn mode_picked(original_mode: u32, redirected_mode: u32) {
    static LOGGED: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if original_mode != redirected_mode && !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::debug!(
            original_mode,
            redirected_mode,
            "pegasus upscaler: redirected title mode selection to FFX/DLSS path"
        );
    }
    STAT_REDIRECTED.fetch_add(
        u64::from(original_mode != redirected_mode),
        Ordering::Relaxed,
    );
}

struct DlssFeature {
    handle_raw: usize,
    params_raw: usize,
    render_dims: [u32; 2],
    output_dims: [u32; 2],
    use_auto_exposure: bool,
    preset_id: u32,
    is_rr: bool,
    last_used_frame: atomic::AtomicU64,
}

// SAFETY: raw NGX handles are exclusively accessed while holding `NGX_MUTEX`.
unsafe impl Send for DlssFeature {}
unsafe impl Sync for DlssFeature {}

impl Drop for DlssFeature {
    fn drop(&mut self) {
        let Some(ngx) = NGX_STATE.get() else { return };
        let _guard = ngx_guard();
        // SAFETY: handles created by NGX whose referencing command lists have retired.
        unsafe {
            let rc = (ngx.release)(self.handle_raw as *mut c_void);
            if !succeeded(rc) {
                tracing::warn!(rc = %rc_text(rc), "pegasus dlss: feature release failed");
            }
            (ngx.destroy)(self.params_raw as *mut NgxParameter);
        }
        STAT_RELEASED.fetch_add(1, Ordering::Relaxed);
    }
}

const IDLE_EVICT_FRAMES: u64 = 600;

struct UpscalerContext {
    create_flags: u32,
    max_in_dims: [u32; 2],
    max_output: [u32; 2],
    features: Mutex<[Option<Arc<DlssFeature>>; 2]>,
    last_rejected: Mutex<Option<([u32; 2], [u32; 2], bool, u32, bool)>>,
    fsr_backend: Option<crate::fsr::Context>,
    xess_backend: Option<xess::Context>,
}

static STAT_CREATED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_RELEASED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_REDIRECTED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_EVALUATED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_FAILED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_RESETS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_SKIPPED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_NO_EXP: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_QUERIES: [atomic::AtomicU64; 4] = [const { atomic::AtomicU64::new(0) }; 4];
static LAST_DIMS: [atomic::AtomicU32; 4] = [const { atomic::AtomicU32::new(0) }; 4];
static JITTER_BOUNDS: Mutex<Option<[f32; 4]>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
static PRE_EXP_BOUNDS: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct DispatchSignature {
    surfaces: [usize; 5],
    dims: [u32; 4],
    reset: bool,
    valid_scalars: [bool; 2],
}

#[cfg(feature = "diagnostics")]
fn track_dispatch_changes(sig: DispatchSignature, pre_exp: f32, delta_ms: f32) {
    static PREV_SIG: Mutex<Option<DispatchSignature>> = Mutex::new(None);
    static LOG_CNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
    {
        let mut bounds = PRE_EXP_BOUNDS.lock().unwrap_or_else(|p| p.into_inner());
        let entry = bounds.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exp.is_finite() {
            entry.0 = [entry.0[0].min(pre_exp), entry.0[1].max(pre_exp)];
        } else {
            entry.1 += 1;
        }
    }
    let mut prev = PREV_SIG.lock().unwrap_or_else(|p| p.into_inner());
    if *prev == Some(sig) {
        return;
    }
    let was_empty = prev.is_none();
    *prev = Some(sig);
    drop(prev);
    if was_empty || LOG_CNT.fetch_add(1, Ordering::Relaxed) >= 200 {
        return;
    }
    let [col, dep, mv, exp, out] = sig.surfaces;
    tracing::debug!(
        frame = crate::frame::frame_index(),
        col = format_args!("{col:#x}"),
        dep = format_args!("{dep:#x}"),
        mv = format_args!("{mv:#x}"),
        exp = format_args!("{exp:#x}"),
        out = format_args!("{out:#x}"),
        render = format_args!("{}x{}", sig.dims[0], sig.dims[1]),
        output = format_args!("{}x{}", sig.dims[2], sig.dims[3]),
        reset = sig.reset,
        pre_exp,
        delta_ms,
        "pegasus upscaler dispatch shape changed"
    );
}

fn read_desc_kind(ptr: *const u8) -> u64 {
    // SAFETY: guest FFX descriptor begins with a 64-bit type tag.
    unsafe { ptr.cast::<u64>().read_unaligned() }
}

fn read_field<T: Copy>(base: *const u8, byte_off: usize) -> T {
    // SAFETY: caller validates descriptor type & layout offset per `ffx_upscale.h`.
    unsafe { base.add(byte_off).cast::<T>().read_unaligned() }
}

/// Guest import shim for `ffxCreateContext`.
pub extern "system" fn create_context(
    out_ctx: *mut *mut c_void,
    desc: *const u8,
    _alloc: *const c_void,
) -> u32 {
    let _zone = pegasus_tracy::zone!("pegasus upscaler create_context");
    if out_ctx.is_null() || desc.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    if read_desc_kind(desc) != FFX_DESC_CREATE_UPSCALE {
        warn_unknown_desc("create", read_desc_kind(desc));
        return FFX_ERR_UNKNOWN_DESC;
    }

    let chosen = match ensure_applied().backend {
        OWN => [DLSS, FSR]
            .into_iter()
            .find(|&id| backend_ready(id))
            .unwrap_or(DLSS),
        active => active,
    };
    let (fsr_backend, rc) = if chosen == FSR {
        let (fsr_ctx, code) = crate::fsr::create(desc);
        (Some(fsr_ctx), code)
    } else {
        (None, FFX_OK_RC)
    };

    let ctx = UpscalerContext {
        create_flags: read_field(desc, 0x10),
        max_in_dims: [read_field(desc, 0x14), read_field(desc, 0x18)],
        max_output: [read_field(desc, 0x1C), read_field(desc, 0x20)],
        features: Mutex::new([None, None]),
        last_rejected: Mutex::new(None),
        fsr_backend,
        xess_backend: (chosen == XESS).then(xess::Context::default),
    };
    tracing::info!(
        backend = backend_label(chosen),
        flags = format_args!("{:#x}", ctx.create_flags),
        hdr = (ctx.create_flags & FFX_FLAG_HDR) != 0,
        inverted_depth = (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0,
        auto_exp = (ctx.create_flags & FFX_FLAG_AUTO_EXPOSURE) != 0,
        max_in = format_args!("{}x{}", ctx.max_in_dims[0], ctx.max_in_dims[1]),
        max_output = format_args!("{}x{}", ctx.max_output[0], ctx.max_output[1]),
        "pegasus upscaler: created context"
    );
    // SAFETY: non-null caller output slot for opaque context handle.
    unsafe { out_ctx.write(Box::into_raw(Box::new(ctx)).cast()) };
    rc
}

/// Guest import shim for `ffxDestroyContext`.
pub extern "system" fn destroy_context(ctx_slot: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if ctx_slot.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    // SAFETY: non-null context slot populated by `create_context`.
    let raw_ptr = unsafe { ctx_slot.read() };
    if raw_ptr.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    // SAFETY: context allocated via `Box::into_raw` in `create_context` and destroyed once.
    drop(unsafe { Box::from_raw(raw_ptr.cast::<UpscalerContext>()) });
    // SAFETY: clear caller slot to null after destruction.
    unsafe { ctx_slot.write(std::ptr::null_mut()) };
    tracing::debug!("pegasus upscaler: destroyed context");
    FFX_OK_RC
}

fn jitter_phases(render_w: u32, display_w: u32, xess: bool) -> i32 {
    if xess {
        // Intel specifies a minimum. Keep the quotient exact even for
        // guest values near an integer boundary, then saturate the ABI.
        let phases = (8 * u128::from(display_w).pow(2)).div_ceil(u128::from(render_w).pow(2));
        return phases.min(i32::MAX as u128) as i32;
    }
    let ratio = display_w as f32 / render_w as f32;
    (8.0f32 * ratio * ratio) as i32
}

fn halton_seq(mut idx: i32, radix: i32) -> f32 {
    let mut weight = 1.0f32;
    let mut accum = 0.0f32;
    let base_f = radix as f32;
    while idx > 0 {
        weight /= base_f;
        accum += weight * (idx % radix) as f32;
        idx /= radix;
    }
    accum
}

/// Guest import shim for `ffxQuery` (forwards to FSR runtime when active, else answers directly).
pub extern "system" fn query(ctx_slot: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    // SAFETY: optional caller context pointer slot.
    let raw = if ctx_slot.is_null() {
        std::ptr::null_mut()
    } else {
        unsafe { ctx_slot.read() }
    };
    // SAFETY: null for a context-free query, otherwise a live context
    // created by create_context.
    let context = unsafe { raw.cast::<UpscalerContext>().as_ref() };
    if let Some(fsr) = context.and_then(|ctx| ctx.fsr_backend.as_ref())
        && let Some(rc) = crate::fsr::query(fsr, desc)
    {
        let stat_slot = match read_desc_kind(desc) {
            FFX_DESC_QUERY_PHASE_COUNT => 0,
            FFX_DESC_QUERY_JITTER_OFF => 1,
            _ => 2,
        };
        STAT_QUERIES[stat_slot].fetch_add(1, Ordering::Relaxed);
        return rc;
    }

    let cdesc = desc.cast_const();
    match read_desc_kind(cdesc) {
        FFX_DESC_QUERY_PHASE_COUNT => {
            STAT_QUERIES[0].fetch_add(1, Ordering::Relaxed);
            let render_w: u32 = read_field(cdesc, 0x10);
            let display_w: u32 = read_field(cdesc, 0x14);
            let out_ptr: *mut i32 = read_field(cdesc, 0x18);
            if render_w == 0 || out_ptr.is_null() {
                return FFX_ERR_INVALID_PARAM;
            }
            // A phase query can precede the first Execute or even creation.
            let use_xess = xess_available()
                && context.map_or_else(
                    || applied_or_requested_backend() == XESS,
                    |ctx| ctx.xess_backend.is_some(),
                );
            let phases = jitter_phases(render_w, display_w, use_xess);
            // SAFETY: non-null caller output pointer.
            unsafe { out_ptr.write(phases) };
            FFX_OK_RC
        }
        FFX_DESC_QUERY_JITTER_OFF => {
            STAT_QUERIES[1].fetch_add(1, Ordering::Relaxed);
            let seq_idx: i32 = read_field(cdesc, 0x10);
            let phase_cnt: i32 = read_field(cdesc, 0x14);
            let out_x: *mut f32 = read_field(cdesc, 0x18);
            let out_y: *mut f32 = read_field(cdesc, 0x20);
            if phase_cnt <= 0 || out_x.is_null() || out_y.is_null() {
                return FFX_ERR_INVALID_PARAM;
            }
            let sample = seq_idx.rem_euclid(phase_cnt) + 1;
            // SAFETY: non-null caller jitter output pointers.
            unsafe {
                out_x.write(halton_seq(sample, 2) - 0.5);
                out_y.write(halton_seq(sample, 3) - 0.5);
            }
            FFX_OK_RC
        }
        FFX_DESC_QUERY_GPU_MEM => {
            STAT_QUERIES[2].fetch_add(1, Ordering::Relaxed);
            let out_mem: *mut u64 = read_field(cdesc, 0x10);
            if out_mem.is_null() {
                return FFX_ERR_INVALID_PARAM;
            }
            // SAFETY: non-null `FfxApiEffectMemoryUsage` (2 x u64).
            unsafe {
                out_mem.write_unaligned(0);
                out_mem.add(1).write_unaligned(0);
            }
            FFX_OK_RC
        }
        other => {
            STAT_QUERIES[3].fetch_add(1, Ordering::Relaxed);
            warn_unknown_desc("query", other);
            FFX_ERR_UNKNOWN_DESC
        }
    }
}

fn warn_unknown_desc(op: &str, kind: u64) {
    static WARNED: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            op,
            kind = format_args!("{kind:#x}"),
            "pegasus dlss: unhandled FFX descriptor type"
        );
    }
}

fn log_dlss_error(stage: &str, rc: u32) {
    STAT_FAILED.fetch_add(1, Ordering::Relaxed);
    if crate::low_vram::is_out_of_vram_result(rc) {
        static WARNED_VRAM: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_VRAM.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                stage,
                rc = %rc_text(rc),
                "pegasus dlss: non-fatal VRAM pressure (OutOfGPUMemory/eWarnOutOfVRAM); trimming spares and falling back cleanly"
            );
        }
        crate::heaps::trim_card_spares(0);
        return;
    }
    static LOGGED: atomic::AtomicBool = atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::error!(stage, rc = %rc_text(rc), "pegasus dlss: NGX call failed (logged once)");
    }
}

fn ngx_perf_quality_for_ratio(ratio: f32) -> i32 {
    if ratio >= 0.98 {
        5
    }
    // DLAA
    else if ratio >= 0.65 {
        2
    }
    // MaxQuality
    else if ratio >= 0.57 {
        1
    }
    // Balanced
    else if ratio >= 0.49 {
        0
    }
    // MaxPerf
    else {
        3
    } // UltraPerformance
}

#[allow(clippy::too_many_arguments)]
fn create_dlss_feature(
    runtime: &NgxRuntime,
    ctx: &UpscalerContext,
    raw_list: *mut c_void,
    render_dims: [u32; 2],
    output_dims: [u32; 2],
    use_auto_exposure: bool,
    preset_id: u32,
    is_rr: bool,
) -> Option<DlssFeature> {
    let _zone = pegasus_tracy::zone!("pegasus dlss create_feature");
    let mut raw_params = std::ptr::null_mut();
    // SAFETY: valid NGX parameter allocator called under `NGX_MUTEX`.
    let alloc_rc = unsafe { (runtime.allocate)(&mut raw_params) };
    if !succeeded(alloc_rc) || raw_params.is_null() {
        log_dlss_error("allocate_params", alloc_rc);
        return None;
    }

    let map = ParamTable {
        params: raw_params,
        layout: runtime.layout,
    };
    let quality = ngx_perf_quality_for_ratio(render_dims[0] as f32 / output_dims[0].max(1) as f32);
    let mut dlss_flags = 0i32;
    if (ctx.create_flags & FFX_FLAG_HDR) != 0 {
        dlss_flags |= NGX_DLSS_HDR;
    }
    if (ctx.create_flags & FFX_FLAG_DISPLAY_MV) == 0 {
        dlss_flags |= NGX_DLSS_MV_LOWRES;
    }
    if (ctx.create_flags & FFX_FLAG_JITTERED_MV) != 0 {
        dlss_flags |= NGX_DLSS_MV_JITTERED;
    }
    if (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0 {
        dlss_flags |= NGX_DLSS_DEPTH_INV;
    }
    if use_auto_exposure {
        dlss_flags |= NGX_DLSS_AUTO_EXP;
    }

    for (k, v) in [
        (c"CreationNodeMask", 1u32),
        (c"VisibilityNodeMask", 1u32),
        (c"Width", render_dims[0]),
        (c"Height", render_dims[1]),
        (c"OutWidth", output_dims[0]),
        (c"OutHeight", output_dims[1]),
    ] {
        map.set_u32(k, v);
    }
    for (k, v) in [
        (c"PerfQualityValue", quality),
        (c"DLSS.Feature.Create.Flags", dlss_flags),
        (c"DLSS.Enable.Output.Subrects", 0),
        (c"FreeMemOnReleaseFeature", 1),
    ] {
        map.set_i32(k, v);
    }

    if is_rr {
        map.set_i32(c"DLSS.Denoise.Mode", RR_DENOISE_UNIFIED);
        map.set_i32(c"DLSS.Roughness.Mode", RR_ROUGHNESS_PACKED);
        map.set_i32(c"DLSS.Use.HW.Depth", RR_DEPTH_HARDWARE);
        // Leave `RayReconstruction.Hint.Render.Preset.*` at the DLL default:
        // shipped `nvngx_dlssd.dll` 310.9.16.0 already defaults to Transformer
        // `Preset_F` (falling back to `Preset_E` on drivers < 580.00), whereas
        // forcing `Preset_D` would downgrade it.
    } else {
        const PRESET_HINT_KEYS: [&CStr; 6] = [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ];
        for preset_key in PRESET_HINT_KEYS {
            map.set_u32(preset_key, preset_id);
        }
    }

    if let Some(host) = crate::host::host() {
        host.log_video_memory("before DLSS feature create");
    }
    let feat_id = if is_rr {
        NGX_FEAT_DLSS_RR
    } else {
        NGX_FEAT_DLSS_SR
    };
    let mut handle = std::ptr::null_mut();
    let rc = match is_rr.then(|| inject_rr_failure(false)).flatten() {
        Some(forced) => forced,
        // SAFETY: open D3D12 command list, valid NGX parameter map, and out-handle slot.
        None => unsafe { (runtime.create)(raw_list, feat_id, raw_params, &mut handle) },
    };
    if let Some(host) = crate::host::host() {
        host.log_video_memory("after DLSS feature create");
    }

    if !succeeded(rc) || handle.is_null() {
        // SAFETY: parameter map allocated above.
        unsafe { (runtime.destroy)(raw_params) };
        if is_rr {
            RR_FAILED_ONCE.store(true, Ordering::Relaxed);
            update_reset_dirty();
            tracing::warn!(rc = %rc_text(rc), "pegasus dlss: RR feature creation failed; falling back to DLSS SR");
        } else {
            log_dlss_error("create_feature", rc);
        }
        return None;
    }

    STAT_CREATED.fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        render = format_args!("{}x{}", render_dims[0], render_dims[1]),
        output = format_args!("{}x{}", output_dims[0], output_dims[1]),
        quality,
        preset = if is_rr {
            String::from("RR default")
        } else {
            format_preset(preset_id)
        },
        flags = format_args!("{dlss_flags:#x}"),
        mode = if is_rr {
            "Ray Reconstruction"
        } else {
            "Super Resolution"
        },
        "pegasus dlss: created feature"
    );
    Some(DlssFeature {
        handle_raw: handle as usize,
        params_raw: raw_params as usize,
        render_dims,
        output_dims,
        use_auto_exposure,
        preset_id,
        is_rr,
        last_used_frame: atomic::AtomicU64::new(crate::frame::frame_index()),
    })
}

/// Resolves a guest input texture to its host `ID3D12Resource`, handling aliases & read state.
pub(crate) fn input_resource<'a>(
    cmd_list: &crate::host::HostList,
    guest_res: This,
) -> Option<&'a d3d12::ID3D12Resource> {
    const STATE_NON_PS_SRV: u32 = 0x40;
    if guest_res.is_null() {
        return None;
    }
    resolve_input_alias(cmd_list, guest_res);
    crate::list::uses(cmd_list, guest_res, STATE_NON_PS_SRV);
    crate::resource::host_resource(guest_res)
}

fn resolve_input_alias(cmd_list: &crate::host::HostList, guest_res: This) {
    let was_aliased = crate::resource::alias_of(guest_res)
        .is_some_and(|src| crate::texture::alias(cmd_list, guest_res, src));
    #[cfg(feature = "diagnostics")]
    if !was_aliased
        && let Some(tex) = crate::resource::host_resource(guest_res)
        && crate::texture::title_written(tex)
    {
        crate::texture::used(guest_res);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = was_aliased;
}

/// Resolves a guest output texture to its host `ID3D12Resource` in UAV state.
pub(crate) fn output_resource<'a>(
    cmd_list: &crate::host::HostList,
    guest_res: This,
) -> Option<&'a d3d12::ID3D12Resource> {
    const STATE_UAV: u32 = 0x08;
    if guest_res.is_null() {
        return None;
    }
    crate::list::uses(cmd_list, guest_res, STATE_UAV);
    crate::resource::host_resource(guest_res)
}

fn input_raw(cmd_list: &crate::host::HostList, guest_res: This) -> Option<*mut c_void> {
    input_resource(cmd_list, guest_res).map(d3d12::ID3D12Resource::as_raw)
}

fn output_raw(cmd_list: &crate::host::HostList, guest_res: This) -> Option<*mut c_void> {
    output_resource(cmd_list, guest_res).map(d3d12::ID3D12Resource::as_raw)
}

/// Guest import shim for `ffxDispatch` (routes to FSR or evaluates DLSS SR / RR).
pub extern "system" fn dispatch(ctx_slot: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = pegasus_tracy::zone!("pegasus upscaler dispatch");
    if ctx_slot.is_null() || desc.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    if read_desc_kind(desc) != FFX_DESC_DISPATCH_UPSCALE {
        warn_unknown_desc("dispatch", read_desc_kind(desc));
        return FFX_ERR_UNKNOWN_DESC;
    }
    // SAFETY: non-null caller context slot.
    let raw_ctx = unsafe { ctx_slot.read() };
    if raw_ctx.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    // SAFETY: live context created by `create_context`.
    let ctx = unsafe { &*raw_ctx.cast::<UpscalerContext>() };

    let guest_list = read_field::<usize>(desc, 0x10) as This;
    let color_guest = read_field::<usize>(desc, 0x18) as This;
    let depth_guest = read_field::<usize>(desc, 0x48) as This;
    let mv_guest = read_field::<usize>(desc, 0x78) as This;
    let exp_guest = read_field::<usize>(desc, 0xA8) as This;
    let out_guest = read_field::<usize>(desc, 0x138) as This;

    let mut jitter_xy = [
        read_field::<f32>(desc, 0x168),
        read_field::<f32>(desc, 0x16C),
    ];
    if ctx.fsr_backend.is_none()
        && ctx.xess_backend.is_none()
        && NGX_STATE.get().is_some_and(|n| n.invert_jitter)
    {
        jitter_xy = jitter_xy.map(|v| -v);
    }
    let mv_scale = [
        read_field::<f32>(desc, 0x170),
        read_field::<f32>(desc, 0x174),
    ];
    let render_dims = [
        read_field::<u32>(desc, 0x178),
        read_field::<u32>(desc, 0x17C),
    ];
    let output_dims = [
        read_field::<u32>(desc, 0x180),
        read_field::<u32>(desc, 0x184),
    ];
    let delta_ms = read_field::<f32>(desc, 0x190);
    let pre_exp = read_field::<f32>(desc, 0x194);
    let mut reset_hist = read_field::<u8>(desc, 0x198) != 0;
    let disp_flags = read_field::<u32>(desc, 0x1AC);

    if disp_flags != 0 && ctx.fsr_backend.is_none() && ctx.xess_backend.is_none() {
        static WARNED_FLAGS: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_FLAGS.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                flags = format_args!("{disp_flags:#x}"),
                "pegasus dlss: dispatch carries unused FFX flags"
            );
        }
    }

    LAST_DIMS[0].store(render_dims[0], Ordering::Relaxed);
    LAST_DIMS[1].store(render_dims[1], Ordering::Relaxed);
    LAST_DIMS[2].store(output_dims[0], Ordering::Relaxed);
    LAST_DIMS[3].store(output_dims[1], Ordering::Relaxed);

    {
        let mut jb = JITTER_BOUNDS.lock().unwrap_or_else(|p| p.into_inner());
        let acc = jb.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *acc = [
            acc[0].min(jitter_xy[0]),
            acc[1].max(jitter_xy[0]),
            acc[2].min(jitter_xy[1]),
            acc[3].max(jitter_xy[1]),
        ];
    }

    {
        static LOGGED_FIRST: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !LOGGED_FIRST.swap(true, Ordering::Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render_dims[0], render_dims[1]),
                output = format_args!("{}x{}", output_dims[0], output_dims[1]),
                jitter = format_args!("{:.3},{:.3}", jitter_xy[0], jitter_xy[1]),
                mv_scale = format_args!("{:.3},{:.3}", mv_scale[0], mv_scale[1]),
                delta_ms,
                pre_exp,
                reset = reset_hist,
                has_exposure = !exp_guest.is_null(),
                backend = if ctx.xess_backend.is_some() {
                    "XeSS"
                } else if ctx.fsr_backend.is_some() {
                    "FSR"
                } else {
                    "DLSS"
                },
                "pegasus upscaler: first dispatch"
            );
        }
    }

    #[cfg(feature = "diagnostics")]
    track_dispatch_changes(
        DispatchSignature {
            surfaces: [
                color_guest as usize,
                depth_guest as usize,
                mv_guest as usize,
                exp_guest as usize,
                out_guest as usize,
            ],
            dims: [
                render_dims[0],
                render_dims[1],
                output_dims[0],
                output_dims[1],
            ],
            reset: reset_hist,
            valid_scalars: [
                pre_exp.is_finite() && pre_exp > 0.0,
                delta_ms.is_finite() && delta_ms > 0.0,
            ],
        },
        pre_exp,
        delta_ms,
    );

    if let Some(fsr) = &ctx.fsr_backend {
        return crate::fsr::dispatch(fsr, ctx.create_flags, desc, guest_list);
    }
    if let Some(sr) = &ctx.xess_backend {
        let packet = crate::dlssfg::FgHandoff {
            depth: depth_guest,
            depth_read: &|| crate::dlssfg::DepthRead::capture(read_field(desc, 0x48), None),
            vectors: mv_guest,
            render: render_dims,
            upscale: output_dims,
            vectors_scale: mv_scale,
            jitter: jitter_xy,
            reset: reset_hist,
            planes: [read_field(desc, 0x19c), read_field(desc, 0x1a0)],
            fov: read_field(desc, 0x1a4),
            depth_inverted: ctx.create_flags & FFX_FLAG_INVERTED_DEPTH != 0,
            vectors_jittered: ctx.create_flags & FFX_FLAG_JITTERED_MV != 0,
            vectors_at_output: ctx.create_flags & FFX_FLAG_DISPLAY_MV != 0,
        };
        if sr.dispatch(ctx, desc, guest_list, packet, pre_exp, disp_flags) {
            return FFX_OK_RC;
        }
        // Late failure: the title has already selected mode 7. Use a
        // known-ready legacy renderer on this same list before resetting.
        reset_hist |= xess::effective_backend() != DLSS;
        if NGX_STATE.get().is_none() {
            return sr.recover(ctx, desc, guest_list, render_dims, output_dims);
        }
        if NGX_STATE.get().is_some_and(|n| n.invert_jitter) {
            jitter_xy = jitter_xy.map(|v| -v);
        }
    }

    let Some(ngx) = NGX_STATE.get() else {
        return FFX_ERR_GENERIC;
    };
    let mut rc_out = FFX_ERR_GENERIC;
    let mut visited = false;

    crate::list::with_state(guest_list, |cmd_list, draw_state| {
        visited = true;
        let recovery_states = if ctx.xess_backend.is_some() {
            let Ok(states) = xess::Transitions::for_recovery(cmd_list, desc) else {
                // No safe NGX binding. Continue with FSR or the spatial copy.
                return;
            };
            Some(states)
        } else {
            None
        };
        let bound = (
            input_raw(cmd_list, color_guest),
            match &recovery_states {
                Some((_, depth)) => Some(depth.as_raw()),
                None => input_raw(cmd_list, depth_guest),
            },
            input_raw(cmd_list, mv_guest),
            output_raw(cmd_list, out_guest),
        );
        let (Some(col_ptr), Some(dep_ptr), Some(mv_ptr), Some(out_ptr)) = bound else {
            STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            static WARNED_MISSING: atomic::AtomicBool = atomic::AtomicBool::new(false);
            if !WARNED_MISSING.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    has_color = bound.0.is_some(),
                    has_depth = bound.1.is_some(),
                    has_mv = bound.2.is_some(),
                    has_out = bound.3.is_some(),
                    "pegasus dlss: skipped dispatch due to missing host surface(s)"
                );
            }
            return;
        };

        let exp_ptr = input_raw(cmd_list, exp_guest);
        if exp_ptr.is_none() {
            STAT_NO_EXP.fetch_add(1, Ordering::Relaxed);
        }

        let raw_list = cmd_list.d3d_list().as_raw();
        let alloc_render = [
            ctx.max_in_dims[0].max(render_dims[0]),
            ctx.max_in_dims[1].max(render_dims[1]),
        ];
        let sel = ensure_applied();
        let clip_planes = [
            read_field::<f32>(desc, 0x19C),
            read_field::<f32>(desc, 0x1A0),
        ];
        let fov_rad = read_field::<f32>(desc, 0x1A4);
        let inv_depth = (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0;

        let rr_guides = if ctx.xess_backend.is_none()
            && sel.use_rr
            && !RR_FAILED_ONCE.load(Ordering::Relaxed)
        {
            crate::rr::record(
                cmd_list,
                draw_state,
                col_ptr,
                render_dims,
                clip_planes,
                fov_rad,
                inv_depth,
            )
        } else {
            None
        };

        if crate::diag_snapshot::is_recording() {
            crate::cardzones::own(cmd_list, crate::diag_snapshot::targets::ZONE_DIAG_READBACK);
            crate::diag_snapshot::targets::capture_upscaler_inputs(
                cmd_list,
                crate::resource::host_resource(color_guest),
                crate::resource::host_resource(depth_guest),
            );
        }

        let mut created_in_dispatch = false;
        let mut use_rr = rr_guides.is_some();
        let cur_frame = crate::frame::frame_index();

        let (feat_opt, replaced_feat) = loop {
            let mut slots = ctx.features.lock().unwrap_or_else(|p| p.into_inner());
            let slot = &mut slots[usize::from(use_rr)];
            let auto_exp = (ctx.create_flags & FFX_FLAG_AUTO_EXPOSURE) != 0 || exp_ptr.is_none();
            let preset_id = if use_rr {
                0
            } else {
                effective_preset_for(sel.model_choice, ngx.env_preset)
            };

            let reusable = slot.as_ref().is_some_and(|f| {
                f.output_dims == output_dims
                    && render_dims[0] <= f.render_dims[0]
                    && render_dims[1] <= f.render_dims[1]
                    && (f.use_auto_exposure || !auto_exp)
                    && f.preset_id == preset_id
                    && f.is_rr == use_rr
            });
            let req_key = (alloc_render, output_dims, auto_exp, preset_id, use_rr);
            let mut rej = ctx.last_rejected.lock().unwrap_or_else(|p| p.into_inner());
            if reusable {
                break (slot.clone(), None);
            }
            if *rej == Some(req_key) {
                break (None, slot.take());
            }

            created_in_dispatch = true;
            let built = {
                let _ngx_guard = ngx_guard();
                create_dlss_feature(
                    ngx,
                    ctx,
                    raw_list,
                    alloc_render,
                    output_dims,
                    auto_exp,
                    preset_id,
                    use_rr,
                )
            };
            if built.is_none() && use_rr {
                use_rr = false;
                continue;
            }
            *rej = built.is_none().then_some(req_key);
            let arc_feat = built.map(Arc::new);
            let prev = std::mem::replace(slot, arc_feat.clone());
            break (arc_feat, prev);
        };
        drop(replaced_feat);

        let stale_peer = {
            let mut slots = ctx.features.lock().unwrap_or_else(|p| p.into_inner());
            let peer = &mut slots[usize::from(!use_rr)];
            let expired = |f: &Arc<DlssFeature>| {
                (f.is_rr && !sel.use_rr)
                    || f.last_used_frame
                        .load(Ordering::Relaxed)
                        .saturating_add(IDLE_EVICT_FRAMES)
                        < cur_frame
            };
            if peer.as_ref().is_some_and(expired) {
                peer.take()
            } else {
                None
            }
        };
        drop(stale_peer);

        let Some(feat) = feat_opt else {
            if created_in_dispatch {
                draw_state.after_foreign(cmd_list);
            }
            return;
        };
        feat.last_used_frame.store(cur_frame, Ordering::Relaxed);

        let eval_rc = {
            let _ngx_guard = ngx_guard();
            let map = ParamTable {
                params: feat.params_raw as *mut NgxParameter,
                layout: ngx.layout,
            };
            map.set_resource(c"Color", col_ptr);
            map.set_resource(c"Output", out_ptr);
            map.set_resource(c"Depth", dep_ptr);
            map.set_resource(c"MotionVectors", mv_ptr);
            map.set_resource(c"ExposureTexture", exp_ptr.unwrap_or(std::ptr::null_mut()));
            for (k, v) in [
                (c"Jitter.Offset.X", jitter_xy[0]),
                (c"Jitter.Offset.Y", jitter_xy[1]),
                (
                    c"MV.Scale.X",
                    if mv_scale[0] == 0.0 { 1.0 } else { mv_scale[0] },
                ),
                (
                    c"MV.Scale.Y",
                    if mv_scale[1] == 0.0 { 1.0 } else { mv_scale[1] },
                ),
                (c"Sharpness", 0.0),
                (
                    c"DLSS.Pre.Exposure",
                    if pre_exp == 0.0 { 1.0 } else { pre_exp },
                ),
                (c"DLSS.Exposure.Scale", 1.0),
                (c"FrameTimeDeltaInMsec", delta_ms),
            ] {
                map.set_f32(k, v);
            }
            map.set_i32(c"Reset", i32::from(reset_hist));
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render_dims[0]);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render_dims[1]);

            if feat.is_rr
                && let Some(g) = rr_guides.as_ref()
            {
                map.set_resource(c"DLSS.Input.DiffuseAlbedo", g.diffuse);
                map.set_resource(c"DLSS.Input.SpecularAlbedo", g.specular);
                map.set_resource(c"GBuffer.Normals", g.normals);
                map.set_resource(
                    c"DLSSD.SpecularHitDistance",
                    g.specular_hit_distance.unwrap_or(std::ptr::null_mut()),
                );
                map.set_pointer(c"WorldToViewMatrix", g.world_to_view.as_ptr().cast());
                map.set_pointer(c"ViewToClipMatrix", g.view_to_clip.as_ptr().cast());
            }

            // Zone names keep the "layer:" prefix and the words bench_parse.py groups
            // as upscaler time.
            let zone_label = if feat.is_rr {
                "layer: upscaler (DLSS RR)"
            } else {
                "layer: upscaler (DLSS)"
            };
            crate::cardzones::own(cmd_list, zone_label);

            let rc = match feat.is_rr.then(|| inject_rr_failure(true)).flatten() {
                Some(forced) => forced,
                // SAFETY: open D3D12 command list, live feature handle, and populated NGX map.
                None => unsafe {
                    (ngx.evaluate)(
                        raw_list,
                        feat.handle_raw as *const c_void,
                        map.params,
                        std::ptr::null(),
                    )
                },
            };
            if feat.is_rr {
                map.set_pointer(c"WorldToViewMatrix", std::ptr::null());
                map.set_pointer(c"ViewToClipMatrix", std::ptr::null());
            }
            rc
        };

        let ran_rr = feat.is_rr;
        draw_state.after_foreign(cmd_list);
        cmd_list.hold(Box::new(feat));

        if succeeded(eval_rc) {
            STAT_EVALUATED.fetch_add(1, Ordering::Relaxed);
            STAT_RESETS.fetch_add(u64::from(reset_hist), Ordering::Relaxed);
            rc_out = FFX_OK_RC;
            if ctx.xess_backend.is_some() {
                xess::recovered_with(DLSS);
            }
            if ran_rr {
                RR_LAST_FRAME.store(crate::frame::frame_index().max(1), Ordering::Relaxed);
                crate::rr::show(cmd_list, draw_state, out_ptr, render_dims, output_dims);
            }
            crate::sharpen::record(
                cmd_list,
                draw_state,
                out_ptr,
                (ctx.create_flags & FFX_FLAG_HDR) != 0,
            );
            let fg_pkt = crate::dlssfg::FgHandoff {
                depth: depth_guest,
                depth_read: &|| {
                    crate::dlssfg::DepthRead::capture(read_field(desc, 0x48), Some(dep_ptr))
                },
                vectors: mv_guest,
                render: render_dims,
                upscale: output_dims,
                vectors_scale: mv_scale,
                jitter: jitter_xy,
                reset: reset_hist,
                planes: clip_planes,
                fov: fov_rad,
                depth_inverted: inv_depth,
                vectors_jittered: (ctx.create_flags & FFX_FLAG_JITTERED_MV) != 0,
                vectors_at_output: (ctx.create_flags & FFX_FLAG_DISPLAY_MV) != 0,
            };
            xess::snapshot_before_restore(recovery_states, || {
                crate::dlssfg::dispatched(cmd_list, guest_list, &fg_pkt);
            });
        } else if ran_rr {
            if !RR_FAILED_ONCE.swap(true, Ordering::Relaxed) {
                update_reset_dirty();
                tracing::warn!(rc = %rc_text(eval_rc), "pegasus dlss: RR evaluate failed; reverting to DLSS SR");
            }
            STAT_FAILED.fetch_add(1, Ordering::Relaxed);
        } else {
            if ctx.xess_backend.is_some()
                && let Some(out) = crate::resource::host_resource(out_guest)
            {
                // A failed NGX evaluation can leave writes pending on a
                // target that stays UAV for the next recovery attempt.
                let barrier =
                    crate::barriers::uav_texture_barrier(out, [0; 6], cmd_list.is_compute_type());
                crate::barriers::record_textures(cmd_list.d3d_list(), &[barrier]);
            }
            log_dlss_error("evaluate_feature", eval_rc);
        }
    });

    if !visited {
        STAT_SKIPPED.fetch_add(1, Ordering::Relaxed);
        static WARNED_LIST: atomic::AtomicBool = atomic::AtomicBool::new(false);
        if !WARNED_LIST.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", guest_list as usize),
                "pegasus dlss: unknown guest command list"
            );
        }
    }
    if rc_out != FFX_OK_RC
        && let Some(sr) = &ctx.xess_backend
    {
        return sr.recover(ctx, desc, guest_list, render_dims, output_dims);
    }
    rc_out
}

/// Emits periodic DLSS & FSR upscaler telemetry (`feature = "diagnostics"`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    if NGX_STATE.get().is_none() && !crate::fsr::runtime_ready() && !xess::available() {
        return;
    }
    let denom = frame_count.max(1.0);
    let rate = |a: &atomic::AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / denom;
    let jit = JITTER_BOUNDS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .map_or_else(
            || String::from("none"),
            |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]),
        );
    let pre = PRE_EXP_BOUNDS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .map_or_else(
            || String::from("none"),
            |(r, bad)| format!("{}..{} ({bad} non-finite)", r[0], r[1]),
        );
    let dims = last_sizes();
    let fsr_line = crate::fsr::report(denom);
    tracing::debug!(
        dlss_eval = format_args!("{:.2}", rate(&STAT_EVALUATED)),
        dlss_fail = format_args!("{:.2}", rate(&STAT_FAILED)),
        dlss_resets = format_args!("{:.2}", rate(&STAT_RESETS)),
        dlss_skip = format_args!("{:.2}", rate(&STAT_SKIPPED)),
        no_exp = format_args!("{:.2}", rate(&STAT_NO_EXP)),
        q_phase = format_args!("{:.2}", rate(&STAT_QUERIES[0])),
        q_jitter = format_args!("{:.2}", rate(&STAT_QUERIES[1])),
        q_mem = format_args!("{:.2}", rate(&STAT_QUERIES[2])),
        q_other = format_args!("{:.2}", rate(&STAT_QUERIES[3])),
        jitter = %jit,
        pre_exp = %pre,
        render = format_args!("{}x{}", dims[0], dims[1]),
        output = format_args!("{}x{}", dims[2], dims[3]),
        created = STAT_CREATED.load(Ordering::Relaxed),
        released = STAT_RELEASED.load(Ordering::Relaxed),
        redirected = STAT_REDIRECTED.load(Ordering::Relaxed),
        fsr = %fsr_line,
        "pegasus upscaler summary"
    );
}

#[cfg(test)]
mod ngx_status_tests {
    use super::{NGX_ERROR_TABLE, init_result_text, rc_text, result_name, succeeded};

    #[test]
    fn ngx_error_table_covers_every_header_code() {
        const EXPECTED_SYMS: [&str; 19] = [
            "Fail",
            "FeatureNotSupported",
            "PlatformError",
            "FeatureAlreadyExists",
            "FeatureNotFound",
            "InvalidParameter",
            "ScratchBufferTooSmall",
            "NotInitialized",
            "UnsupportedInputFormat",
            "RWFlagMissing",
            "MissingInput",
            "UnableToInitializeFeature",
            "OutOfDate",
            "OutOfGPUMemory",
            "UnsupportedFormat",
            "UnableToWriteToAppDataPath",
            "UnsupportedParameter",
            "Denied",
            "NotImplemented",
        ];
        assert_eq!(NGX_ERROR_TABLE.len(), EXPECTED_SYMS.len());
        for (offset, expected) in EXPECTED_SYMS.into_iter().enumerate() {
            let err_code = 0xBAD0_0000u32 + offset as u32;
            assert!(!succeeded(err_code), "{expected}");
            assert_eq!(result_name(err_code).map(|r| r.name), Some(expected));
        }
    }

    #[test]
    fn ngx_error_meanings_are_distinct_and_non_empty() {
        let unique: std::collections::BTreeSet<&str> = (0..19u32)
            .filter_map(|i| result_name(0xBAD0_0000 + i))
            .map(|r| r.meaning)
            .collect();
        assert_eq!(unique.len(), 19);
        assert!(unique.iter().all(|s| !s.is_empty()));
    }

    #[test]
    fn known_ngx_error_formats_name_and_meaning() {
        assert!(rc_text(0xBAD0_0005).starts_with("0xbad00005 (InvalidParameter: "));
        assert!(rc_text(0xBAD0_0000).starts_with("0xbad00000 (Fail: "));
        let unimpl = rc_text(0xBAD0_0012);
        assert!(
            unimpl.starts_with("0xbad00012 (NotImplemented: "),
            "{unimpl}"
        );

        // The whole line, as it reaches the log and the menu. These meanings were reworded
        // in the rewrite; the code, the name and the layout around them are unchanged.
        assert_eq!(
            rc_text(0xBAD0_0005),
            "0xbad00005 (InvalidParameter: parameter value/type invalid or mandatory parameter \
             omitted)"
        );
        assert_eq!(
            rc_text(0xBAD0_0000),
            "0xbad00000 (Fail: unspecified NGX failure)"
        );
        assert_eq!(
            unimpl,
            "0xbad00012 (NotImplemented: feature path unimplemented in this NGX/driver version)"
        );
    }

    #[test]
    fn unknown_ngx_code_formats_as_hex() {
        // Codes NGX never names: one past the table's end, a success code, an HRESULT.
        let unnamed: [u32; 3] = [0xBAD0_0013, 1, 0x8007_000E];
        let printed = ["0xbad00013", "0x1", "0x8007000e"];
        for (code, txt) in unnamed.into_iter().zip(printed) {
            assert_eq!(result_name(code), None);
            assert_eq!(rc_text(code), txt);
        }
    }

    #[test]
    fn feature_init_result_formats_correctly() {
        let txt = init_result_text(Some(0xBAD0_000B_u32 as i32));
        assert!(
            txt.starts_with("0xbad0000b (UnableToInitializeFeature: "),
            "{txt}"
        );
        assert_eq!(init_result_text(Some(1i32)), "0x1");
        assert_eq!(init_result_text(None::<i32>), "not given");
    }
}

#[cfg(test)]
mod preset_parse_tests {
    use super::parse_preset_token;

    #[test]
    fn dlss_preset_accepts_letters_a_to_o_and_numbers_0_to_15() {
        for empty in [None, Some(""), Some("  "), Some("\t")] {
            assert_eq!(parse_preset_token(empty), Ok(13));
        }
        assert_eq!(parse_preset_token(Some("L")), Ok(12));
        assert_eq!(parse_preset_token(Some(" k ")), Ok(11));
        assert_eq!(parse_preset_token(Some("13")), Ok(13));
        assert_eq!(parse_preset_token(Some("0")), Ok(0));
        assert_eq!(parse_preset_token(Some("15")), Ok(15));
        for bad in ["Z", " z ", "KL", "16", "99", "-1", "1.5"] {
            assert!(parse_preset_token(Some(bad)).is_err(), "{bad}");
        }
        // A refused value is handed back trimmed but otherwise as typed, for the warning.
        for (bad, echoed) in [
            ("Z", "Z"),
            (" z ", "z"),
            ("KL", "KL"),
            ("16", "16"),
            ("99", "99"),
            ("-1", "-1"),
            ("1.5", "1.5"),
        ] {
            assert_eq!(parse_preset_token(Some(bad)), Err(echoed), "{bad:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_xess_rounds_fractional_jitter_periods_up() {
        assert_eq!(jitter_phases(1712, 2560, false), 17);
        assert_eq!(jitter_phases(1712, 2560, true), 18);
        assert_eq!(jitter_phases(1280, 2560, true), 32);
        assert_eq!(jitter_phases(1280, 1280, true), 8);
        assert_eq!(jitter_phases(1, u32::MAX, true), i32::MAX);
    }

    #[test]
    fn explicit_render_size_snaps_to_16px_grid_and_clamps_to_output() {
        assert_eq!(
            resolve_render_size(Some((1920, 1080)), 0.5, 2560, 1440),
            (1920, 1088)
        );
        assert_eq!(
            resolve_render_size(Some((3840, 2160)), 0.5, 2560, 1440),
            (2560, 1440)
        );
        assert_eq!(
            resolve_render_size(Some((1920, 1080)), 0.5, 1920, 1080),
            (1920, 1072)
        );
        assert_eq!(
            resolve_render_size(Some((1280, 720)), 0.5, 2560, 1440),
            (1280, 720)
        );
        assert_eq!(
            resolve_render_size(Some((960, 544)), 0.5, 1280, 720),
            (960, 544)
        );
        assert_eq!(resolve_render_size(None, 0.5, 2560, 1440), (1280, 720));
        assert_eq!(resolve_render_size(None, 1.0, 2560, 1440), (2560, 1440));
    }

    #[test]
    fn model_preset_selects_cnn_e_and_transformer_m() {
        assert_eq!(effective_preset_for(MODEL_AUTO, NGX_PRESET_M), NGX_PRESET_M);
        assert_eq!(effective_preset_for(MODEL_AUTO, 11), 11);
        assert_eq!(effective_preset_for(MODEL_CNN, NGX_PRESET_M), NGX_PRESET_E);
        assert_eq!(
            effective_preset_for(MODEL_TRANSFORMER, NGX_PRESET_E),
            NGX_PRESET_M
        );
    }
}
