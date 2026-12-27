//! Upscaler interception bridge for NVIDIA DLSS (Super Resolution & Ray
//! Reconstruction), AMD FidelityFX SR, and explicit Intel XeSS-SR.
//!
//! Hooks the title's four `amd_fidelityfx_loader_xbox.dll` exports
//! (`create_context`, `destroy_context`, `query`, `dispatch`), routes requests
//! to dynamically loaded NGX, FidelityFX, or XeSS runtimes, and commits live
//! menu changes atomically at the render thread's frame-reset boundary.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Graphics::Direct3D12 as d3d;
use windows::core::Interface;
use windows_sys::Win32::System::LibraryLoader as libload;
use windows_sys::Win32::System::Registry as winreg;

use crate::object::This;

mod xess;

/// Backend selector IDs exposed to the settings UI and boot configuration.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
/// Intel XeSS-SR is explicit-only; its frame-generation choice is independent.
pub const XESS: u32 = 3;
const BACKEND_AUTO: u32 = u32::MAX;

/// DLSS preset choices (`Auto`, `CNN`, `Transformer`).
pub const MODEL_AUTO: u32 = 0;
pub const MODEL_CNN: u32 = 1;
pub const MODEL_TRANSFORMER: u32 = 2;

/// Console-accurate default upscaler render scale (`2/3` = Quality, matching
/// `game_scarlett_master.exe` `.rdata:0x14615d95c`: `0.6666666865348816`, giving
/// `1280x720` on Series S 1080p and `2560x1440` on Series X 4K).
pub const DEFAULT_SCALE: f32 = 2.0 / 3.0;
pub const DEFAULT_SCALE_F64: f64 = 2.0 / 3.0;

const TILE_QUANTUM: i32 = 16;
const FEATURE_STALE_FRAMES: u64 = 600;

/// Startup-only XeSS SDK probe so subsequent F1 switches work without altering Auto preference.
pub fn probe_xess_at_startup() -> Option<Result<String, String>> {
    let explicit = WANTED_BACKEND.load(Ordering::Relaxed) == XESS;
    xess::probe(explicit)
}

/// Returns `true` when XeSS-SR passed startup device eligibility and upscaling is globally enabled.
pub fn xess_available() -> bool {
    HOOK_DISABLED_REASON.get().is_none() && xess::available()
}

/// Tears down the XeSS worker thread after recording halts and before D3D12 device release.
pub fn shutdown_xess() {
    xess::shutdown();
}

/// Returns `true` unless `PEGASUS_UPSCALER=off` explicitly disables upscaler hooks.
pub fn upscaler_wanted() -> bool {
    static HOOK_ENABLED: OnceLock<bool> = OnceLock::new();
    *HOOK_ENABLED.get_or_init(|| match pegasus_core::env::var("PEGASUS_UPSCALER") {
        Ok(val) => !val.trim().eq_ignore_ascii_case("off"),
        Err(_) => true,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SettingsSnapshot {
    backend: u32,
    scale_bits: u32,
    render_dims_packed: u32,
    model: u32,
    rr_enabled: bool,
}

static WANTED_BACKEND: AtomicU32 = AtomicU32::new(BACKEND_AUTO);
static WANTED_SCALE_BITS: AtomicU32 = AtomicU32::new(DEFAULT_SCALE.to_bits());
static WANTED_DIMS_PACKED: AtomicU32 = AtomicU32::new(0);
static WANTED_MODEL: AtomicU32 = AtomicU32::new(MODEL_AUTO);
static WANTED_RR: AtomicBool = AtomicBool::new(false);

static ACTIVE_READY: AtomicBool = AtomicBool::new(false);
static ACTIVE_LOCK: Mutex<()> = Mutex::new(());
static ACTIVE_BACKEND: AtomicU32 = AtomicU32::new(OWN);
static ACTIVE_SCALE_BITS: AtomicU32 = AtomicU32::new(DEFAULT_SCALE.to_bits());
static ACTIVE_DIMS_PACKED: AtomicU32 = AtomicU32::new(0);
static ACTIVE_MODEL: AtomicU32 = AtomicU32::new(MODEL_AUTO);
static ACTIVE_RR: AtomicBool = AtomicBool::new(false);

static RR_AVAILABLE: AtomicBool = AtomicBool::new(false);
static RR_TRIPPED: AtomicBool = AtomicBool::new(false);
static RR_EVAL_FRAME: AtomicU64 = AtomicU64::new(0);
static DIRTY_RESET: AtomicBool = AtomicBool::new(false);

static BACKEND_MISSING_WHY: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];
static TITLE_RESET_BYTE: AtomicUsize = AtomicUsize::new(0);
static RENDER_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
static HOOK_DISABLED_REASON: OnceLock<String> = OnceLock::new();

// Original `amd_fidelityfx_loader_xbox.dll` export pointers saved when IAT-hooking
// so `upscaler = off` (`OWN`) forwards transparently to Xbox's own FidelityFX runtime.
type NativeFfxCreateFn = unsafe extern "system" fn(*mut *mut c_void, *const u8, *const c_void) -> u32;
type NativeFfxDestroyFn = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> u32;
type NativeFfxDispatchFn = unsafe extern "system" fn(*mut *mut c_void, *const u8) -> u32;
type NativeFfxQueryFn = unsafe extern "system" fn(*mut *mut c_void, *mut u8) -> u32;

static NATIVE_FFX_CREATE: AtomicUsize = AtomicUsize::new(0);
static NATIVE_FFX_DESTROY: AtomicUsize = AtomicUsize::new(0);
static NATIVE_FFX_DISPATCH: AtomicUsize = AtomicUsize::new(0);
static NATIVE_FFX_QUERY: AtomicUsize = AtomicUsize::new(0);
static NATIVE_FFX_CONTEXTS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Records the original Xbox `amd_fidelityfx_loader_xbox.dll` export address displaced by
/// our IAT hook so `upscaler = off` (`OWN`) runs the title's own FidelityFX upscaler cleanly.
pub fn register_native_ffx_import(symbol: &str, original_va: usize) {
    match symbol {
        "ffxCreateContext" => NATIVE_FFX_CREATE.store(original_va, Ordering::Release),
        "ffxDestroyContext" => NATIVE_FFX_DESTROY.store(original_va, Ordering::Release),
        "ffxDispatch" => NATIVE_FFX_DISPATCH.store(original_va, Ordering::Release),
        "ffxQuery" => NATIVE_FFX_QUERY.store(original_va, Ordering::Release),
        _ => {}
    }
}

#[inline]
fn native_ffx_create_fn() -> Option<NativeFfxCreateFn> {
    let va = NATIVE_FFX_CREATE.load(Ordering::Acquire);
    // SAFETY: Valid `extern "system"` function pointer captured from the title's bound IAT.
    (va != 0).then(|| unsafe { std::mem::transmute::<usize, NativeFfxCreateFn>(va) })
}

#[inline]
fn native_ffx_destroy_fn() -> Option<NativeFfxDestroyFn> {
    let va = NATIVE_FFX_DESTROY.load(Ordering::Acquire);
    // SAFETY: Valid `extern "system"` function pointer captured from the title's bound IAT.
    (va != 0).then(|| unsafe { std::mem::transmute::<usize, NativeFfxDestroyFn>(va) })
}

#[inline]
fn native_ffx_dispatch_fn() -> Option<NativeFfxDispatchFn> {
    let va = NATIVE_FFX_DISPATCH.load(Ordering::Acquire);
    // SAFETY: Valid `extern "system"` function pointer captured from the title's bound IAT.
    (va != 0).then(|| unsafe { std::mem::transmute::<usize, NativeFfxDispatchFn>(va) })
}

#[inline]
fn native_ffx_query_fn() -> Option<NativeFfxQueryFn> {
    let va = NATIVE_FFX_QUERY.load(Ordering::Acquire);
    // SAFETY: Valid `extern "system"` function pointer captured from the title's bound IAT.
    (va != 0).then(|| unsafe { std::mem::transmute::<usize, NativeFfxQueryFn>(va) })
}

fn note_native_ffx_context(raw: *mut c_void) {
    if raw.is_null() {
        return;
    }
    let addr = raw as usize;
    let mut guard = NATIVE_FFX_CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !guard.contains(&addr) {
        guard.push(addr);
    }
}

fn is_native_ffx_context(raw: *mut c_void) -> bool {
    if raw.is_null() {
        return false;
    }
    let addr = raw as usize;
    NATIVE_FFX_CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&addr)
}

fn take_native_ffx_context(raw: *mut c_void) -> bool {
    if raw.is_null() {
        return false;
    }
    let addr = raw as usize;
    let mut guard = NATIVE_FFX_CONTEXTS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = guard.iter().position(|&v| v == addr) {
        guard.swap_remove(pos);
        true
    } else {
        false
    }
}

fn is_backend_ready(id: u32) -> bool {
    match id {
        DLSS => NGX_CORE.get().is_some(),
        FSR => crate::fsr::runtime_ready(),
        XESS => xess_available(),
        OWN => true,
        _ => false,
    }
}

fn backend_label(id: u32) -> &'static str {
    match id {
        DLSS => "DLSS",
        FSR => "FSR",
        XESS => "XeSS",
        _ => "Native TAA2",
    }
}

fn model_display_name(model: u32) -> &'static str {
    match model {
        MODEL_CNN => "CNN (Preset E)",
        MODEL_TRANSFORMER => "Transformer (Preset M)",
        _ => "Auto",
    }
}

#[inline]
fn pack_dims(dims: Option<(u32, u32)>) -> u32 {
    match dims {
        Some((w, h)) if w > 0 && h > 0 => (w.min(0xFFFF) << 16) | h.min(0xFFFF),
        _ => 0,
    }
}

#[inline]
fn unpack_dims(packed: u32) -> Option<(u32, u32)> {
    (packed != 0).then_some((packed >> 16, packed & 0xFFFF))
}

fn resolve_backend(requested: u32, ready: impl Fn(u32) -> bool) -> u32 {
    if requested == BACKEND_AUTO {
        if ready(DLSS) {
            return DLSS;
        }
        if ready(FSR) {
            return FSR;
        }
        return OWN;
    }
    if matches!(requested, DLSS | FSR | XESS) && ready(requested) {
        requested
    } else {
        OWN
    }
}

fn effective_wanted_backend() -> u32 {
    resolve_backend(WANTED_BACKEND.load(Ordering::Relaxed), is_backend_ready)
}

fn read_wanted_snapshot() -> SettingsSnapshot {
    let backend = effective_wanted_backend();
    let rr_enabled = backend == DLSS
        && WANTED_RR.load(Ordering::Relaxed)
        && RR_AVAILABLE.load(Ordering::Relaxed)
        && !RR_TRIPPED.load(Ordering::Relaxed);
    SettingsSnapshot {
        backend,
        scale_bits: WANTED_SCALE_BITS.load(Ordering::Relaxed),
        render_dims_packed: WANTED_DIMS_PACKED.load(Ordering::Relaxed),
        model: WANTED_MODEL.load(Ordering::Relaxed),
        rr_enabled,
    }
}

fn read_active_snapshot() -> SettingsSnapshot {
    SettingsSnapshot {
        backend: ACTIVE_BACKEND.load(Ordering::Relaxed),
        scale_bits: ACTIVE_SCALE_BITS.load(Ordering::Relaxed),
        render_dims_packed: ACTIVE_DIMS_PACKED.load(Ordering::Relaxed),
        model: ACTIVE_MODEL.load(Ordering::Relaxed),
        rr_enabled: ACTIVE_RR.load(Ordering::Relaxed),
    }
}

fn store_active_snapshot(snap: SettingsSnapshot) {
    let prev = ACTIVE_BACKEND.load(Ordering::Relaxed);
    if snap.backend == XESS || prev == XESS {
        xess::reset_history();
        RR_EVAL_FRAME.store(0, Ordering::Relaxed);
    }
    ACTIVE_BACKEND.store(snap.backend, Ordering::Relaxed);
    ACTIVE_SCALE_BITS.store(snap.scale_bits, Ordering::Relaxed);
    ACTIVE_DIMS_PACKED.store(snap.render_dims_packed, Ordering::Relaxed);
    ACTIVE_MODEL.store(snap.model, Ordering::Relaxed);
    ACTIVE_RR.store(snap.rr_enabled, Ordering::Relaxed);
    crate::rr::follow(snap.rr_enabled);
    ACTIVE_READY.store(true, Ordering::Release);
}

fn update_reset_dirty() {
    if !ACTIVE_READY.load(Ordering::Acquire) {
        return;
    }
    let differs = read_active_snapshot() != read_wanted_snapshot();
    DIRTY_RESET.store(differs, Ordering::Release);
}

/// Marks the active upscaler dirty after a backend SEH fault so the next frame-reset
/// boundary degrades cleanly (for example FSR -> Native TAA2).
pub(crate) fn note_backend_fault() {
    update_reset_dirty();
}

/// Requests a backend (`OWN`, `DLSS`, `FSR`, `XESS`, or `None` for Auto).
pub fn request_backend(which: Option<u32>) {
    let code = match which {
        Some(id) if matches!(id, OWN | DLSS | FSR | XESS) => id,
        _ => BACKEND_AUTO,
    };
    WANTED_BACKEND.store(code, Ordering::Relaxed);
    update_reset_dirty();
}

/// Records the first initialization failure reason for `backend` (`DLSS`/`FSR`/`XESS`).
pub fn missing(backend: u32, reason: &str) {
    if let Some(slot) = backend
        .checked_sub(1)
        .and_then(|i| BACKEND_MISSING_WHY.get(i as usize))
    {
        let _ = slot.set(reason.to_owned());
    }
}

/// Requests a render-to-output scale factor for the next frame reset.
pub fn ask_scale(ratio: f64) {
    WANTED_SCALE_BITS.store((ratio as f32).to_bits(), Ordering::Relaxed);
    update_reset_dirty();
}

/// Requests an explicit render resolution (`None` = scale-derived).
pub fn ask_render_size(dims: Option<(u32, u32)>) {
    WANTED_DIMS_PACKED.store(pack_dims(dims), Ordering::Relaxed);
    update_reset_dirty();
}

/// Requests a DLSS model preset (`MODEL_AUTO`, `MODEL_CNN`, `MODEL_TRANSFORMER`).
pub fn ask_model(choice: Option<u32>) {
    let val = match choice {
        Some(m) if matches!(m, MODEL_AUTO | MODEL_CNN | MODEL_TRANSFORMER) => m,
        _ => MODEL_AUTO,
    };
    WANTED_MODEL.store(val, Ordering::Relaxed);
    update_reset_dirty();
}

/// Toggles DLSS Ray Reconstruction (`nvngx_dlssd.dll`) for the next frame reset.
pub fn ask_ray_reconstruction(enable: bool) {
    WANTED_RR.store(enable, Ordering::Relaxed);
    update_reset_dirty();
}

/// Returns `true` when DLSS Ray Reconstruction is supported and healthy this session.
pub fn ray_reconstruction_available() -> bool {
    RR_AVAILABLE.load(Ordering::Relaxed) && !RR_TRIPPED.load(Ordering::Relaxed)
}

/// Formats localized Ray Reconstruction status for the settings overlay.
pub fn ray_reconstruction_status() -> String {
    if !RR_AVAILABLE.load(Ordering::Relaxed) {
        return pegasus_core::i18n::text("status.rr_missing").to_owned();
    }
    if RR_TRIPPED.load(Ordering::Relaxed) {
        return pegasus_core::i18n::text("status.rr_refused").to_owned();
    }
    if !WANTED_RR.load(Ordering::Relaxed) {
        return String::new();
    }
    if effective_wanted_backend() != DLSS {
        return pegasus_core::i18n::text("status.rr_needs_dlss").to_owned();
    }
    if ACTIVE_READY.load(Ordering::Acquire) && read_active_snapshot() != read_wanted_snapshot() {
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

/// Returns `true` when Ray Reconstruction evaluated within the last 8 frames.
pub fn ray_reconstruction_active() -> bool {
    let seen = RR_EVAL_FRAME.load(Ordering::Relaxed);
    seen != 0 && crate::frame::frame_index() <= seen.saturating_add(8)
}

/// Maps `model` (`MODEL_AUTO`/`MODEL_CNN`/`MODEL_TRANSFORMER`) to an NGX preset ID.
pub const fn effective_preset_for(model: u32, env_preset: u32) -> u32 {
    match model {
        MODEL_CNN => NGX_PRESET_E,
        MODEL_TRANSFORMER => NGX_PRESET_M,
        _ => env_preset,
    }
}

/// Registers the title's `g_frame_reset_request` address for live upscaler switches.
pub fn reset_hooked(flag_addr: usize) {
    TITLE_RESET_BYTE.store(flag_addr, Ordering::Relaxed);
}

/// Marks the render-thread frame-start hook installed.
pub fn note_render_hook() {
    RENDER_HOOK_INSTALLED.store(true, Ordering::Relaxed);
}

/// Records why upscaler interception is disabled globally for this session.
pub fn not_used(reason: &str) {
    let _ = HOOK_DISABLED_REASON.set(reason.to_owned());
}

/// Returns `true` when live upscaler switching via frame reset is wired up.
pub fn switches_live() -> bool {
    HOOK_DISABLED_REASON.get().is_none()
        && TITLE_RESET_BYTE.load(Ordering::Relaxed) != 0
        && RENDER_HOOK_INSTALLED.load(Ordering::Relaxed)
}

/// Formats localized upscaler status for the settings overlay.
pub fn status_text() -> String {
    if let Some(reason) = HOOK_DISABLED_REASON.get() {
        if WANTED_BACKEND.load(Ordering::Relaxed) == XESS {
            let detail = BACKEND_MISSING_WHY[2].get().unwrap_or(reason);
            let combined = format!("{detail} (Native TAA2)");
            return pegasus_core::i18n::format(
                "status.upscaler_missing",
                &[&backend_label(XESS), &combined],
            );
        }
        return pegasus_core::i18n::format("status.not_there", &[reason]);
    }

    let mut segments = Vec::new();
    let req = WANTED_BACKEND.load(Ordering::Relaxed);
    if req == XESS && !is_backend_ready(req) {
        let why = match BACKEND_MISSING_WHY[2].get() {
            Some(s) => s.as_str(),
            None => pegasus_core::i18n::text("status.not_readied"),
        };
        let detail = format!("{why} ({})", backend_label(active_backend()));
        segments.push(pegasus_core::i18n::format(
            "status.upscaler_missing",
            &[&backend_label(XESS), &detail],
        ));
    } else if matches!(req, DLSS | FSR) && !is_backend_ready(req) {
        let why = match BACKEND_MISSING_WHY[(req - 1) as usize].get() {
            Some(s) => s.as_str(),
            None => pegasus_core::i18n::text("status.not_readied"),
        };
        segments.push(pegasus_core::i18n::format(
            "status.upscaler_missing",
            &[&backend_label(req), &why],
        ));
    }

    let pending_switch =
        ACTIVE_READY.load(Ordering::Acquire) && read_active_snapshot() != read_wanted_snapshot();
    if pending_switch {
        let key = if switches_live() {
            "status.waits_frame_reset"
        } else {
            "status.taken_next_start"
        };
        segments.push(pegasus_core::i18n::text(key).to_owned());
    } else {
        match live_or_wanted_backend() {
            DLSS => segments.push(pegasus_core::i18n::text("status.dlss_answers").to_owned()),
            FSR => segments.push(format_fsr_status()),
            XESS if xess_available() => {
                let key = if xess::active() {
                    "status.xess_answers"
                } else {
                    "status.xess_pending"
                };
                segments.push(pegasus_core::i18n::text(key).to_owned());
            }
            _ => {}
        }
    }
    segments.join(" ")
}

fn format_fsr_status() -> String {
    match crate::fsr::runtime_version() {
        Some(ver) => pegasus_core::i18n::format("status.fsr_version_answers", &[&ver]),
        None => pegasus_core::i18n::text("status.fsr_answers").to_owned(),
    }
}

fn latched_settings() -> SettingsSnapshot {
    if ACTIVE_READY.load(Ordering::Acquire) {
        return read_active_snapshot();
    }
    let _guard = ACTIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !ACTIVE_READY.load(Ordering::Acquire) {
        store_active_snapshot(read_wanted_snapshot());
        DIRTY_RESET.store(false, Ordering::Release);
    }
    read_active_snapshot()
}

/// Called at render-thread frame begin; raises `g_frame_reset_request` when settings differ.
pub fn on_render_frame() {
    #[cfg(feature = "diagnostics")]
    check_scheduled_rr_toggle();
    let flag_va = TITLE_RESET_BYTE.load(Ordering::Relaxed);
    if flag_va != 0 && DIRTY_RESET.load(Ordering::Acquire) {
        // SAFETY: Title global byte `g_frame_reset_request` observed by render/update threads.
        unsafe { (flag_va as *mut u8).write_volatile(1) };
    }
}

#[cfg(feature = "diagnostics")]
fn check_scheduled_rr_toggle() {
    static PLAN: OnceLock<(std::time::Instant, Vec<f32>)> = OnceLock::new();
    static CURSOR: AtomicU32 = AtomicU32::new(0);
    let (started, marks) = PLAN.get_or_init(|| {
        let env_str = pegasus_core::env::var("PEGASUS_RR_TOGGLE_AT").unwrap_or_default();
        let vals = env_str
            .split(',')
            .filter_map(|t| t.trim().parse::<f32>().ok())
            .collect();
        (std::time::Instant::now(), vals)
    });
    let idx = CURSOR.load(Ordering::Relaxed) as usize;
    if let Some(&sec) = marks.get(idx)
        && started.elapsed().as_secs_f32() >= sec
    {
        CURSOR.store((idx + 1) as u32, Ordering::Relaxed);
        let next = !WANTED_RR.load(Ordering::Relaxed);
        tracing::info!(
            next,
            frame = crate::frame::frame_index(),
            "pegasus dlss: scheduled RR toggle"
        );
        ask_ray_reconstruction(next);
    }
}

#[cfg(feature = "diagnostics")]
fn maybe_inject_rr_fault(evaluating: bool) -> Option<u32> {
    static FAULT_MODE: OnceLock<u32> = OnceLock::new();
    static EVAL_COUNT: AtomicU64 = AtomicU64::new(0);
    let mode = *FAULT_MODE.get_or_init(|| {
        match pegasus_core::env::var("PEGASUS_RR_FAIL")
            .as_deref()
            .map(str::trim)
        {
            Ok("create") => 1,
            Ok("evaluate") => 2,
            _ => 0,
        }
    });
    let hit = (mode == 1 && !evaluating)
        || (mode == 2 && evaluating && EVAL_COUNT.fetch_add(1, Ordering::Relaxed) >= 300);
    hit.then_some(0xBAD0_0001)
}

#[cfg(not(feature = "diagnostics"))]
#[inline]
fn maybe_inject_rr_fault(_evaluating: bool) -> Option<u32> {
    None
}

fn live_or_wanted_backend() -> u32 {
    if ACTIVE_READY.load(Ordering::Acquire) {
        ACTIVE_BACKEND.load(Ordering::Relaxed)
    } else {
        effective_wanted_backend()
    }
}

/// Returns the active upscaler backend (`XESS` reports active only after a clean dispatch).
pub(crate) fn active_backend() -> u32 {
    let id = live_or_wanted_backend();
    if id == XESS {
        xess::effective_backend()
    } else {
        id
    }
}

/// Returns the most recently observed `[render_w, render_h, output_w, output_h]`.
pub(crate) fn last_sizes() -> [u32; 4] {
    LAST_DISPATCH_DIMS
        .each_ref()
        .map(|a| a.load(Ordering::Relaxed))
}

/// Returns the latched render-to-output scale ratio.
pub(crate) fn active_scale() -> f32 {
    let bits = if ACTIVE_READY.load(Ordering::Acquire) {
        ACTIVE_SCALE_BITS.load(Ordering::Relaxed)
    } else {
        WANTED_SCALE_BITS.load(Ordering::Relaxed)
    };
    f32::from_bits(bits)
}

/// Returns `true` when an external upscaler is active in place of native TAA2.
pub(crate) fn on() -> bool {
    active_backend() != OWN
}

/// Called at the start of the title's frame reset to commit pending upscaler changes atomically.
pub fn on_frame_reset() {
    crate::slotfree::new_frame();
    crate::rr::forget();
    let _guard = ACTIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = ACTIVE_READY
        .load(Ordering::Acquire)
        .then(read_active_snapshot);
    let after = read_wanted_snapshot();
    store_active_snapshot(after);
    DIRTY_RESET.store(false, Ordering::Release);
    if before != Some(after) {
        let size_str = match unpack_dims(after.render_dims_packed) {
            Some((w, h)) => format!("{w}x{h}"),
            None => String::from("auto"),
        };
        crate::sentinel::note_reset_marker();
        crate::inquisitor_bridge::note_reset_marker();
        tracing::info!(
            backend = backend_label(after.backend),
            scale = f32::from_bits(after.scale_bits),
            render_size = %size_str,
            model = model_display_name(after.model),
            rr = after.rr_enabled,
            "pegasus upscaler: applied configuration at frame reset"
        );
    }
}

/// Returns the human-readable active upscaler backend label (`DLSS`, `FSR`, `XeSS`, `Native TAA2`).
pub(crate) fn active_backend_label() -> &'static str {
    backend_label(active_backend())
}

/// Returns `true` when the title's FidelityFX upscaler calls should be intercepted.
pub fn intercepts_ffx() -> bool {
    latched_settings().backend != OWN
}

/// Snaps explicit or scale-derived render dimensions onto the 16-pixel tile grid.
pub fn resolve_render_size(
    explicit: Option<(u32, u32)>,
    scale: f64,
    out_w: i32,
    out_h: i32,
) -> (i32, i32) {
    if let Some((req_w, req_h)) = explicit
        && req_w > 0
        && req_h > 0
    {
        let align_explicit = |req: u32, bound: i32| -> i32 {
            let max_t = (bound / TILE_QUANTUM).max(1);
            let capped = (req as i32).min(bound.max(TILE_QUANTUM));
            let tiles = (capped + TILE_QUANTUM / 2) / TILE_QUANTUM;
            tiles.clamp(1, max_t) * TILE_QUANTUM
        };
        return (align_explicit(req_w, out_w), align_explicit(req_h, out_h));
    }
    let align_scaled = |bound: i32| -> i32 {
        let max_t = (bound / TILE_QUANTUM).max(1);
        let tiles = ((f64::from(bound) * scale) / f64::from(TILE_QUANTUM) + 0.5).floor() as i32;
        tiles.clamp(1, max_t) * TILE_QUANTUM
    };
    (align_scaled(out_w), align_scaled(out_h))
}

/// Computes tile-aligned render dimensions for display resolution `out_w x out_h`.
pub fn render_size(out_w: i32, out_h: i32) -> (i32, i32) {
    let snap = latched_settings();
    resolve_render_size(
        unpack_dims(snap.render_dims_packed),
        f64::from(f32::from_bits(snap.scale_bits)),
        out_w,
        out_h,
    )
}

// Guest FidelityFX ABI constants (`ffx_api.h` / `ffx_upscale.h`).
const FFX_OK_RC: u32 = 0;
const FFX_ERR_GENERIC: u32 = 1;
const FFX_ERR_UNKNOWN_DESC: u32 = 2;
const FFX_ERR_INVALID_PARAM: u32 = 6;
const FFX_TAG_CREATE: u64 = 0x0001_0000;
const FFX_TAG_DISPATCH: u64 = 0x0001_0001;
const FFX_TAG_QUERY_PHASES: u64 = 0x0001_0004;
const FFX_TAG_QUERY_JITTER: u64 = 0x0001_0005;
const FFX_TAG_QUERY_VRAM: u64 = 0x0001_0008;

const FFX_FLAG_HDR: u32 = 1 << 0;
const FFX_FLAG_DISPLAY_MV: u32 = 1 << 1;
const FFX_FLAG_JITTERED_MV: u32 = 1 << 2;
const FFX_FLAG_INVERTED_DEPTH: u32 = 1 << 3;
const FFX_FLAG_AUTO_EXPOSURE: u32 = 1 << 5;

// NVIDIA NGX SDK constants (`nvsdk_ngx_defs.h`).
const NGX_API_VERSION: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SR: i32 = 1;
const NGX_FEATURE_RR: i32 = 13;
const NGX_RR_DENOISE_UNIFIED: i32 = 1;
const NGX_RR_ROUGHNESS_PACKED: i32 = 1;
const NGX_RR_HW_DEPTH: i32 = 1;

const NGX_FLAG_HDR: i32 = 1 << 0;
const NGX_FLAG_MV_LOWRES: i32 = 1 << 1;
const NGX_FLAG_MV_JITTERED: i32 = 1 << 2;
const NGX_FLAG_DEPTH_INV: i32 = 1 << 3;
const NGX_FLAG_AUTO_EXP: i32 = 1 << 6;

const NGX_PRESET_DEFAULT: u32 = 0;
const NGX_PRESET_E: u32 = 5;
#[cfg(test)]
const NGX_PRESET_K: u32 = 11;
#[cfg(test)]
const NGX_PRESET_L: u32 = 12;
const NGX_PRESET_M: u32 = 13;

// DLSS Ray Reconstruction (`nvngx_dlssd.dll 310.9.16.0`) presets are independent from SR presets:
// - 0 (Auto): runtime default (RR2 Preset F on driver >= 580.00, automatic fallback to Preset E)
// - A..C (1..3): CNN RR models (Preset C = 3)
// - D (4), E (5): Transformer RR1 models (works across all RTX drivers)
// - F (6): Transformer RR2 model (driver >= 580.00; auto-retried with E if forced on older drivers)
const NGX_RR_PRESET_AUTO: u32 = 0;
const NGX_RR_PRESET_C: u32 = 3;
#[cfg(test)]
const NGX_RR_PRESET_D: u32 = 4;
const NGX_RR_PRESET_E: u32 = 5;
const NGX_RR_PRESET_F: u32 = 6;

/// Lock-free per-frame camera projection & jitter snapshot published by every
/// upscaler backend (NVIDIA DLSS SR/RR, AMD FSR, Intel XeSS) for downstream
/// latency-critical consumers such as native Frame Warp (`latewarp.rs`).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CameraFrameParams {
    pub(crate) fov_y_rad: f32,
    pub(crate) aspect: f32,
    pub(crate) near_plane: f32,
    pub(crate) far_plane: f32,
    pub(crate) jitter_x: f32,
    pub(crate) jitter_y: f32,
    pub(crate) render_w: u32,
    pub(crate) render_h: u32,
    pub(crate) output_w: u32,
    pub(crate) output_h: u32,
    pub(crate) depth_inverted: bool,
    pub(crate) frame_seq: u64,
    pub(crate) world_to_view: [f32; 16],
    pub(crate) view_to_clip: [f32; 16],
}

const CAMERA_PARAM_WORDS: usize = 45;
static CAMERA_PARAMS_SEQ: AtomicU64 = AtomicU64::new(0);
static CAMERA_FRAME_COUNTER: AtomicU64 = AtomicU64::new(0);
static CAMERA_PARAMS_WORDS: [AtomicU32; CAMERA_PARAM_WORDS] =
    [const { AtomicU32::new(0) }; CAMERA_PARAM_WORDS];

fn pack_camera_params(p: &CameraFrameParams) -> [u32; CAMERA_PARAM_WORDS] {
    let mut w = [0u32; CAMERA_PARAM_WORDS];
    w[0] = p.fov_y_rad.to_bits();
    w[1] = p.aspect.to_bits();
    w[2] = p.near_plane.to_bits();
    w[3] = p.far_plane.to_bits();
    w[4] = p.jitter_x.to_bits();
    w[5] = p.jitter_y.to_bits();
    w[6] = p.render_w;
    w[7] = p.render_h;
    w[8] = p.output_w;
    w[9] = p.output_h;
    w[10] = u32::from(p.depth_inverted);
    w[11] = p.frame_seq as u32;
    w[12] = (p.frame_seq >> 32) as u32;
    for (i, &val) in p.world_to_view.iter().enumerate() {
        w[13 + i] = val.to_bits();
    }
    for (i, &val) in p.view_to_clip.iter().enumerate() {
        w[29 + i] = val.to_bits();
    }
    w
}

fn unpack_camera_params(w: &[u32; CAMERA_PARAM_WORDS]) -> CameraFrameParams {
    CameraFrameParams {
        fov_y_rad: f32::from_bits(w[0]),
        aspect: f32::from_bits(w[1]),
        near_plane: f32::from_bits(w[2]),
        far_plane: f32::from_bits(w[3]),
        jitter_x: f32::from_bits(w[4]),
        jitter_y: f32::from_bits(w[5]),
        render_w: w[6],
        render_h: w[7],
        output_w: w[8],
        output_h: w[9],
        depth_inverted: w[10] != 0,
        frame_seq: u64::from(w[11]) | (u64::from(w[12]) << 32),
        world_to_view: std::array::from_fn(|i| f32::from_bits(w[13 + i])),
        view_to_clip: std::array::from_fn(|i| f32::from_bits(w[29 + i])),
    }
}

fn publish_camera_params(params: CameraFrameParams) {
    let words = pack_camera_params(&params);
    // Lock-free seqlock writer: claim odd generation via CAS so even concurrent
    // writers serialize safely without a Mutex, write relaxed atomic words, then
    // publish the next even generation with Release ordering.
    let start_seq = loop {
        let cur = CAMERA_PARAMS_SEQ.load(Ordering::Acquire);
        if (cur & 1) != 0 {
            std::hint::spin_loop();
            continue;
        }
        let writing = cur.wrapping_add(1);
        if CAMERA_PARAMS_SEQ
            .compare_exchange_weak(cur, writing, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            break cur;
        }
    };
    std::sync::atomic::fence(Ordering::Release);
    for (slot, word) in CAMERA_PARAMS_WORDS.iter().zip(words) {
        slot.store(word, Ordering::Relaxed);
    }
    let next_even = start_seq.wrapping_add(2);
    // Never wrap back onto the "unpublished" 0 sentinel.
    let published = if next_even == 0 { 2 } else { next_even };
    CAMERA_PARAMS_SEQ.store(published, Ordering::Release);
    crate::latewarp::on_camera_frame(
        params.frame_seq,
        params.fov_y_rad,
        params.aspect,
        &params.world_to_view,
    );
}

/// Reads the most recently published per-frame camera projection & jitter snapshot
/// completely lock-free across NVIDIA DLSS SR/RR, AMD FSR, and Intel XeSS.
#[allow(dead_code)]
pub(crate) fn latest_camera_params() -> Option<CameraFrameParams> {
    for _ in 0..64 {
        let s1 = CAMERA_PARAMS_SEQ.load(Ordering::Acquire);
        if s1 == 0 {
            return None;
        }
        if (s1 & 1) != 0 {
            std::hint::spin_loop();
            continue;
        }
        let mut raw = [0u32; CAMERA_PARAM_WORDS];
        for (dst, src) in raw.iter_mut().zip(CAMERA_PARAMS_WORDS.iter()) {
            *dst = src.load(Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::AcqRel);
        let s2 = CAMERA_PARAMS_SEQ.load(Ordering::Acquire);
        if s1 == s2 {
            return Some(unpack_camera_params(&raw));
        }
    }
    None
}

fn build_fallback_projection(
    fov_y_rad: f32,
    aspect: f32,
    near: f32,
    far: f32,
    depth_inverted: bool,
) -> [f32; 16] {
    let tan_half = (f64::from(fov_y_rad) * 0.5).tan();
    let sx = (1.0 / (tan_half * f64::from(aspect))) as f32;
    let sy = (1.0 / tan_half) as f32;
    let near_d = f64::from(near);
    let far_d = f64::from(far);
    let span = far_d - near_d;
    let (p_a, p_b) = if depth_inverted {
        ((near_d / span) as f32, ((near_d * far_d) / span) as f32)
    } else {
        ((-far_d / span) as f32, (-(near_d * far_d) / span) as f32)
    };
    [
        sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, p_a, -1.0, 0.0, 0.0, p_b, 0.0,
    ]
}

const IDENTITY_MAT4: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// Publishes live per-frame camera projection & jitter from any upscaler dispatch
/// (NVIDIA DLSS SR/RR, AMD FSR, Intel XeSS) into [`latest_camera_params`].
pub(crate) fn publish_camera_frame_from_dispatch(
    render_dims: [u32; 2],
    output_dims: [u32; 2],
    planes: [f32; 2],
    fov_y_rad: f32,
    jitter: [f32; 2],
    depth_inverted: bool,
    precomputed: Option<([f32; 16], [f32; 16], f32)>,
) {
    let near = planes[0].min(planes[1]);
    let far = planes[0].max(planes[1]);
    if !fov_y_rad.is_finite()
        || !(0.01..3.1).contains(&fov_y_rad)
        || !near.is_finite()
        || !far.is_finite()
        || near <= 0.0
        || far <= near
        || output_dims[0] == 0
        || output_dims[1] == 0
    {
        return;
    }
    let (world_to_view, view_to_clip, aspect) = if let Some(mats) = precomputed {
        mats
    } else if let Some(vm) = crate::dlssfg::view_matrices(planes, fov_y_rad, depth_inverted) {
        (vm.world_to_view, vm.view_to_clip, vm.aspect)
    } else {
        let asp = output_dims[0] as f32 / output_dims[1] as f32;
        (
            IDENTITY_MAT4,
            build_fallback_projection(fov_y_rad, asp, near, far, depth_inverted),
            asp,
        )
    };
    let jitter_x = if jitter[0].is_finite() {
        jitter[0]
    } else {
        0.0
    };
    let jitter_y = if jitter[1].is_finite() {
        jitter[1]
    } else {
        0.0
    };
    let frame_seq = CAMERA_FRAME_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    publish_camera_params(CameraFrameParams {
        fov_y_rad,
        aspect,
        near_plane: near,
        far_plane: far,
        jitter_x,
        jitter_y,
        render_w: render_dims[0],
        render_h: render_dims[1],
        output_w: output_dims[0],
        output_h: output_dims[1],
        depth_inverted,
        frame_seq,
        world_to_view,
        view_to_clip,
    });
}

/// Maps `model` (`MODEL_AUTO`/`MODEL_CNN`/`MODEL_TRANSFORMER`) to an independent
/// NGX Ray Reconstruction preset ID (`0` = Auto RR2/E, `C` = CNN, `E` = Transformer RR1).
pub const fn effective_rr_preset_for(model: u32, env_rr_preset: u32) -> u32 {
    match model {
        MODEL_CNN => NGX_RR_PRESET_C,
        MODEL_TRANSFORMER => NGX_RR_PRESET_E,
        _ => env_rr_preset,
    }
}

/// Returns `true` when an `NVSDK_NGX_Result` code is not in the failure range (`0xBAD0_xxxx`).
pub(crate) fn succeeded(code: u32) -> bool {
    (code & 0xFFF0_0000) != 0xBAD0_0000
}

/// Symbolic name and concise explanation for a known `NVSDK_NGX_Result` failure code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NgxFailure {
    pub name: &'static str,
    pub meaning: &'static str, // human explanation
}

const NGX_ERROR_BASE: u32 = 0xBAD0_0000;
const NGX_ERROR_COUNT: usize = 19;

const NGX_ERROR_SPECS: [&str; NGX_ERROR_COUNT] = [
    "Fail:unspecified NGX failure",
    "FeatureNotSupported:feature unsupported on this GPU, OS, or graphics API",
    "PlatformError:underlying OS, graphics API, or NvAPI call failed",
    "FeatureAlreadyExists:matching feature instance already exists",
    "FeatureNotFound:feature handle not recognized by NGX",
    "InvalidParameter:parameter value/type invalid or mandatory parameter omitted",
    "ScratchBufferTooSmall:supplied scratch allocation is missing or undersized",
    "NotInitialized:NGX runtime has not been initialized",
    "UnsupportedInputFormat:input texture DXGI format is unsupported",
    "RWFlagMissing:output surface lacks unordered-access flag",
    "MissingInput:required input texture or parameter was not bound",
    "UnableToInitializeFeature:feature DLL could not be loaded or initialized",
    "OutOfDate:display driver or NGX model DLL requires update",
    "OutOfGPUMemory:insufficient GPU video memory",
    "UnsupportedFormat:surface format is unsupported",
    "UnableToWriteToAppDataPath:NGX data folder is not writable",
    "UnsupportedParameter:parameter or value unsupported by this NGX version",
    "Denied:feature restricted by NVIDIA driver policy",
    "NotImplemented:feature path unimplemented in this NGX/driver version",
];

fn lookup_ngx_error_by_offset(offset: u32) -> Option<NgxFailure> {
    let spec = *NGX_ERROR_SPECS.get(offset as usize)?;
    let (name, meaning) = spec.split_once(':')?;
    Some(NgxFailure { name, meaning })
}

/// Resolves an NGX failure code (`0xBAD0_0000..=0xBAD0_0012`) to its symbolic name & description.
pub(crate) fn result_name(code: u32) -> Option<NgxFailure> {
    lookup_ngx_error_by_offset(code.checked_sub(NGX_ERROR_BASE)?)
}

/// Formats an NGX status code with symbolic name and meaning when known.
pub(crate) fn rc_text(code: u32) -> String {
    match result_name(code) {
        Some(f) => format!("{code:#x} ({}: {})", f.name, f.meaning),
        None => format!("{code:#x}"),
    }
}

/// Formats an optional `FeatureInitResult` capability integer.
pub(crate) fn init_result_text(raw: Option<i32>) -> String {
    match raw {
        Some(val) => rc_text(val as u32),
        None => String::from("not given"),
    }
}

// Dynamic NGX C entry-point signatures.
type NgxResult = u32;
type FnInitProjectId = unsafe extern "C" fn(
    *const u8,
    i32,
    *const u8,
    *const u16,
    *mut c_void,
    u32,
    *const NgxFeatureCommonInfo,
) -> NgxResult;
pub(crate) type GetParams = unsafe extern "C" fn(*mut *mut NgxParameter) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(*mut NgxParameter) -> u32;
pub(crate) type FeatureCreateFn =
    unsafe extern "C" fn(*mut c_void, i32, *mut NgxParameter, *mut *mut c_void) -> u32;
pub(crate) type FeatureEvaluateFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, *const NgxParameter, *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(*mut c_void) -> u32;
type FnLogCallback = unsafe extern "C" fn(*const u8, u32, i32);

#[repr(C)]
struct NgxFeatureCommonInfo {
    search_paths: *const *const u16,
    path_count: u32,
    internal_data: *mut c_void,
    log_callback: Option<FnLogCallback>,
    log_level: u32,
    disable_other_sinks: bool,
}

/// Opaque C++ `NVSDK_NGX_Parameter` object headed by its virtual table pointer.
#[repr(C)]
pub(crate) struct NgxParameter {
    vtable: *const usize,
}

/// Probed vtable slot table for `NVSDK_NGX_Parameter`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotLayout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_ptr: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    label: &'static str,
}

const KNOWN_LAYOUTS: [SlotLayout; 2] = [
    SlotLayout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_ptr: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        label: "MSVC reverse overload order",
    },
    SlotLayout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_ptr: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        label: "declared overload order",
    },
];

/// Typed vtable bridge over an `NVSDK_NGX_Parameter*`.
#[derive(Clone, Copy)]
pub(crate) struct ParamTable {
    pub(crate) params: *mut NgxParameter,
    pub(crate) layout: SlotLayout,
}

impl ParamTable {
    #[inline]
    fn slot_addr(&self, slot: usize) -> usize {
        // SAFETY: Valid NGX parameter object with 17-entry vtable; `slot < 17`.
        unsafe { (*self.params).vtable.add(slot).read() }
    }

    pub(crate) fn set_u32(&self, key: &CStr, value: u32) {
        // SAFETY: Verified vtable slot for `Set(const char*, unsigned int)`.
        let f: unsafe extern "C" fn(*mut NgxParameter, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot_addr(self.layout.set_u32)) };
        unsafe { f(self.params, key.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, key: &CStr, value: i32) {
        // SAFETY: Verified vtable slot for `Set(const char*, int)`.
        let f: unsafe extern "C" fn(*mut NgxParameter, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot_addr(self.layout.set_i32)) };
        unsafe { f(self.params, key.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, key: &CStr, value: f32) {
        // SAFETY: Verified vtable slot for `Set(const char*, float)`.
        let f: unsafe extern "C" fn(*mut NgxParameter, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot_addr(self.layout.set_f32)) };
        unsafe { f(self.params, key.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, key: &CStr, res: *mut c_void) {
        // SAFETY: Verified vtable slot for `Set(const char*, ID3D12Resource*)`.
        let f: unsafe extern "C" fn(*mut NgxParameter, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot_addr(self.layout.set_d3d12)) };
        unsafe { f(self.params, key.as_ptr().cast(), res) };
    }

    pub(crate) fn set_pointer(&self, key: &CStr, ptr: *const c_void) {
        // SAFETY: Verified vtable slot for `Set(const char*, void*)`.
        let f: unsafe extern "C" fn(*mut NgxParameter, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot_addr(self.layout.set_ptr)) };
        unsafe { f(self.params, key.as_ptr().cast(), ptr) };
    }

    fn read_slot(&self, slot: usize, key: &CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: Verified getter writes at most 8 bytes to `out`.
        let f: unsafe extern "C" fn(*const NgxParameter, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot_addr(slot)) };
        let rc = unsafe { f(self.params, key.as_ptr().cast(), &mut out) };
        succeeded(rc).then_some(out)
    }

    pub(crate) fn get_i32(&self, key: &CStr) -> Option<i32> {
        self.read_slot(self.layout.get_i32, key)
            .map(|raw| raw as u32 as i32)
    }

    pub(crate) fn get_u32(&self, key: &CStr) -> Option<u32> {
        self.read_slot(self.layout.get_u32, key)
            .map(|raw| raw as u32)
    }
}

/// Loaded NGX function table and session flags.
pub(crate) struct NgxRuntime {
    pub(crate) capability: GetParams,
    pub(crate) allocate: GetParams,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: FeatureCreateFn,
    pub(crate) evaluate: FeatureEvaluateFn,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: SlotLayout,
    env_preset: u32,
    env_rr_preset: u32,
    negate_jitter: bool,
}

// SAFETY: Immutable function pointers; NGX lifecycle calls take an exclusive write guard and
// concurrent per-frame evaluations on independent feature handles & command lists take a shared
// read guard on `NGX_CALL_LOCK`.
unsafe impl Send for NgxRuntime {}
unsafe impl Sync for NgxRuntime {}

static NGX_CORE: OnceLock<NgxRuntime> = OnceLock::new();
static NGX_CALL_LOCK: RwLock<()> = RwLock::new(());

/// Returns the loaded NGX runtime after [`load_ngx`] succeeds.
pub(crate) fn runtime() -> Option<&'static NgxRuntime> {
    NGX_CORE.get()
}

/// Acquires the exclusive NGX serialization guard required around feature creation,
/// capability probing, and destruction.
pub(crate) fn ngx_guard() -> RwLockWriteGuard<'static, ()> {
    NGX_CALL_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

/// Acquires the shared NGX evaluation guard so independent per-frame `EvaluateFeature` calls
/// (e.g. DLSS-SR/RR on subrender worker `0xF` and DLSS-G on `MainRender` present, each using
/// its own `NVSDK_NGX_Handle`, `NgxParameter`, and `ID3D12GraphicsCommandList`) execute
/// concurrently without stalling each other, while remaining mutually exclusive with
/// feature creation and release.
pub(crate) fn ngx_eval_guard() -> RwLockReadGuard<'static, ()> {
    NGX_CALL_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

fn wide_nul(s: &str) -> Vec<u16> {
    let mut out: Vec<u16> = s.encode_utf16().collect();
    out.push(0);
    out
}

fn read_hklm_sz(subkey: &str, value: &str) -> Option<String> {
    let subkey_w = wide_nul(subkey);
    let value_w = wide_nul(value);
    let mut buf = vec![0u16; 1024];
    let mut byte_cap = (buf.len() * std::mem::size_of::<u16>()) as u32;
    // SAFETY: NUL-terminated UTF-16 strings and properly sized output buffer.
    let status = unsafe {
        winreg::RegGetValueW(
            winreg::HKEY_LOCAL_MACHINE,
            subkey_w.as_ptr(),
            value_w.as_ptr(),
            winreg::RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut byte_cap,
        )
    };
    if status != 0 {
        return None;
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..end]))
}

fn find_ngx_registry_dirs() -> Vec<String> {
    let locations = [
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
    locations
        .into_iter()
        .filter_map(|(k, v)| read_hklm_sz(k, v))
        .collect()
}

fn load_ngx_module() -> Result<(usize, String), String> {
    let mut tried = Vec::new();
    let mut candidates: Vec<String> = find_ngx_registry_dirs()
        .into_iter()
        .map(|d| format!(r"{}\_nvngx.dll", d.trim_end_matches('\\')))
        .collect();
    candidates.push(String::from("_nvngx.dll"));
    candidates.push(String::from("nvngx.dll"));

    for path in candidates {
        let wide = wide_nul(&path);
        // SAFETY: NUL-terminated UTF-16 module path.
        let handle = unsafe { libload::LoadLibraryW(wide.as_ptr()) };
        if !handle.is_null() {
            return Ok((handle as usize, path));
        }
        tried.push(path);
    }
    Err(format!(
        "NGX core DLL not found (tried: {})",
        tried.join(", ")
    ))
}

fn resolve_ngx_export(module: usize, name: &CStr) -> Result<usize, String> {
    // SAFETY: Loaded module handle and NUL-terminated ASCII export name.
    let ptr = unsafe { libload::GetProcAddress(module as _, name.as_ptr().cast()) };
    ptr.map(|f| f as usize)
        .ok_or_else(|| format!("NGX core missing symbol {}", name.to_string_lossy()))
}

unsafe extern "C" fn ngx_log_sink(msg: *const u8, _level: u32, _feature: i32) {
    if msg.is_null() {
        return;
    }
    // SAFETY: NGX runtime passes a valid NUL-terminated message string.
    let text = unsafe { CStr::from_ptr(msg.cast()) }.to_string_lossy();
    tracing::debug!(msg = text.trim_end(), "pegasus NGX log");
}

fn detect_vtable_layout(alloc: GetParams, destroy: DestroyParams) -> Option<SlotLayout> {
    for layout in KNOWN_LAYOUTS {
        let mut raw: *mut NgxParameter = std::ptr::null_mut();
        // SAFETY: Valid NGX parameter allocator export.
        let rc = unsafe { alloc(&mut raw) };
        if !succeeded(rc) || raw.is_null() {
            return None;
        }
        let tbl = ParamTable {
            params: raw,
            layout,
        };
        tbl.set_u32(c"pegasus.probe.u32", 0x1234_5678);
        tbl.set_f32(c"pegasus.probe.f32", 2.5);
        let u32_ok = tbl.get_u32(c"pegasus.probe.u32") == Some(0x1234_5678);
        let f32_ok = tbl
            .read_slot(layout.get_f32, c"pegasus.probe.f32")
            .map(|bits| bits as u32)
            == Some(2.5f32.to_bits());
        // SAFETY: Parameter table allocated above.
        unsafe { destroy(raw) };
        if u32_ok && f32_ok {
            return Some(layout);
        }
    }
    None
}

fn parse_preset_token(input: Option<&str>) -> Result<u32, &str> {
    let text = input.unwrap_or("").trim();
    if text.is_empty() {
        return Ok(NGX_PRESET_M);
    }
    if text.eq_ignore_ascii_case("auto") || text.eq_ignore_ascii_case("default") {
        return Ok(NGX_PRESET_DEFAULT);
    }
    if let Ok(val) = text.parse::<u32>() {
        return if val <= 15 { Ok(val) } else { Err(text) };
    }
    let upper = text.to_ascii_uppercase();
    match upper.as_bytes() {
        [ch @ b'A'..=b'O'] => Ok(u32::from(ch - b'A') + 1),
        _ => Err(text),
    }
}

fn parse_rr_preset_token(input: Option<&str>) -> Result<u32, &str> {
    let text = input.unwrap_or("").trim();
    if text.is_empty() || text.eq_ignore_ascii_case("auto") || text.eq_ignore_ascii_case("default")
    {
        return Ok(NGX_RR_PRESET_AUTO);
    }
    if let Ok(val) = text.parse::<u32>() {
        return if val <= NGX_RR_PRESET_F {
            Ok(val)
        } else {
            Err(text)
        };
    }
    let upper = text.to_ascii_uppercase();
    match upper.as_bytes() {
        [ch @ b'A'..=b'F'] => Ok(u32::from(ch - b'A') + 1),
        _ => Err(text),
    }
}

fn read_env_preset() -> u32 {
    let raw = pegasus_core::env::var("PEGASUS_DLSS_PRESET").ok();
    match parse_preset_token(raw.as_deref()) {
        Ok(id) => id,
        Err(bad) => {
            tracing::warn!(
                value = bad,
                "PEGASUS_DLSS_PRESET invalid (expected Auto, A..O, or 0..15); using Preset M"
            );
            NGX_PRESET_M
        }
    }
}

fn read_env_rr_preset() -> u32 {
    let raw = pegasus_core::env::var("PEGASUS_DLSS_RR_PRESET").ok();
    match parse_rr_preset_token(raw.as_deref()) {
        Ok(id) => id,
        Err(bad) => {
            tracing::warn!(
                value = bad,
                "PEGASUS_DLSS_RR_PRESET invalid (expected Auto, A..F, or 0..6); using Auto"
            );
            NGX_RR_PRESET_AUTO
        }
    }
}

fn preset_label(preset: u32) -> String {
    if preset == NGX_PRESET_DEFAULT {
        String::from("Auto")
    } else if (1..=15).contains(&preset) {
        char::from(b'A' + (preset - 1) as u8).to_string()
    } else {
        preset.to_string()
    }
}

fn rr_preset_label(preset: u32) -> String {
    match preset {
        NGX_RR_PRESET_AUTO => String::from("Auto (RR2/E)"),
        1..=3 => format!("{} (CNN)", char::from(b'A' + (preset - 1) as u8)),
        4 | 5 => format!("{} (Transformer)", char::from(b'A' + (preset - 1) as u8)),
        NGX_RR_PRESET_F => String::from("F (RR2)"),
        other => other.to_string(),
    }
}

#[inline]
fn sanitize_delta_ms(delta_ms: f32) -> f32 {
    if delta_ms.is_finite() && delta_ms > 0.0 {
        delta_ms.clamp(0.1, 1000.0)
    } else {
        16.666_666
    }
}

#[inline]
fn sanitize_pre_exposure(pre_exp: f32) -> f32 {
    if pre_exp.is_finite() && pre_exp > 0.0 {
        pre_exp
    } else {
        1.0
    }
}

#[inline]
fn sanitize_mv_scale(mv_scale: [f32; 2]) -> [f32; 2] {
    mv_scale.map(|v| if v.is_finite() && v != 0.0 { v } else { 1.0 })
}

#[inline]
fn sanitize_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter.map(|v| if v.is_finite() { v } else { 0.0 })
}

fn build_ngx_search_paths(
    env_dlss_path: Option<&str>,
    exe_dir: Option<&std::path::Path>,
) -> Vec<String> {
    let mut search_paths: Vec<String> = Vec::new();
    let mut push_unique = |candidate: String| {
        if !candidate.trim().is_empty()
            && !search_paths
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(&candidate))
        {
            search_paths.push(candidate);
        }
    };

    if let Some(d) = env_dlss_path.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique(d.to_owned());
        if let Some(ed) = exe_dir {
            push_unique(ed.to_string_lossy().into_owned());
        }
    } else if let Some(ed) = exe_dir {
        push_unique(ed.join("dlss").to_string_lossy().into_owned());
        push_unique(ed.to_string_lossy().into_owned());
    }
    search_paths
}

/// Initializes NVIDIA NGX on the host D3D12 device and queries DLSS SR, RR, and NR support.
pub fn load_ngx() -> Result<String, String> {
    let _zone = pegasus_tracy::zone!("pegasus dlss prepare");
    let host_ctx = crate::host::host().ok_or_else(|| String::from("host D3D12 device missing"))?;
    let (hmod, dll_path) = load_ngx_module()?;

    let p_init = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let p_caps = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let p_alloc = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let p_free = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let p_create = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let p_eval = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let p_rel = resolve_ngx_export(hmod, c"NVSDK_NGX_D3D12_ReleaseFeature")?;

    // SAFETY: Export addresses match the NVIDIA NGX D3D12 C ABI signatures.
    let fn_init: FnInitProjectId = unsafe { std::mem::transmute(p_init) };
    let fn_caps: GetParams = unsafe { std::mem::transmute(p_caps) };
    let fn_alloc: GetParams = unsafe { std::mem::transmute(p_alloc) };
    let fn_free: DestroyParams = unsafe { std::mem::transmute(p_free) };
    let fn_create: FeatureCreateFn = unsafe { std::mem::transmute(p_create) };
    let fn_eval: FeatureEvaluateFn = unsafe { std::mem::transmute(p_eval) };
    let fn_rel: ReleaseFeature = unsafe { std::mem::transmute(p_rel) };

    let model_dir = pegasus_core::env::var("PEGASUS_DLSS_PATH").ok();
    let exe_path = pegasus_core::runtime_exe_path().ok();
    let exe_dir = exe_path.as_deref().and_then(std::path::Path::parent);
    let search_paths = build_ngx_search_paths(model_dir.as_deref(), exe_dir);

    let wide_ptrs: &'static [*const u16] = Box::leak(
        search_paths
            .iter()
            .map(|d| Box::leak(wide_nul(d).into_boxed_slice()).as_ptr())
            .collect(),
    );
    let log_enabled = pegasus_core::env::var_os("PEGASUS_DLSS_LOG").is_some_and(|v| v == "1");
    let info: &'static NgxFeatureCommonInfo = Box::leak(Box::new(NgxFeatureCommonInfo {
        search_paths: if wide_ptrs.is_empty() {
            std::ptr::null()
        } else {
            wide_ptrs.as_ptr()
        },
        path_count: wide_ptrs.len() as u32,
        internal_data: std::ptr::null_mut(),
        log_callback: log_enabled.then_some(ngx_log_sink as FnLogCallback),
        log_level: u32::from(log_enabled),
        disable_other_sinks: false,
    }));

    let app_data = wide_nul(&std::env::temp_dir().to_string_lossy());
    const APP_GUID: &CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    const ENGINE_VER: &CStr = c"1.0";
    // SAFETY: Live host device pointer, NUL-terminated strings, and `'static` common info.
    let init_rc = unsafe {
        fn_init(
            APP_GUID.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            ENGINE_VER.as_ptr().cast(),
            app_data.as_ptr(),
            host_ctx.device.as_raw(),
            NGX_API_VERSION,
            info,
        )
    };
    if !succeeded(init_rc) {
        return Err(format!(
            "NGX init failed ({}; core {dll_path})",
            rc_text(init_rc)
        ));
    }

    let layout = detect_vtable_layout(fn_alloc, fn_free)
        .ok_or_else(|| String::from("NGX parameter vtable layout probe failed"))?;

    let mut caps_raw: *mut NgxParameter = std::ptr::null_mut();
    // SAFETY: Valid NGX capability query.
    let caps_rc = unsafe { fn_caps(&mut caps_raw) };
    if !succeeded(caps_rc) || caps_raw.is_null() {
        return Err(format!(
            "NGX capability query failed ({})",
            rc_text(caps_rc)
        ));
    }

    let caps = ParamTable {
        params: caps_raw,
        layout,
    };
    let sr_avail = caps.get_i32(c"SuperSampling.Available");
    let sr_old_drv = caps.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let sr_init = caps.get_i32(c"SuperSampling.FeatureInitResult");
    let rr_avail = caps.get_i32(c"SuperSamplingDenoising.Available");
    let rr_old_drv = caps.get_i32(c"SuperSamplingDenoising.NeedsUpdatedDriver");
    let rr_init = caps.get_i32(c"SuperSamplingDenoising.FeatureInitResult");
    let nr_avail = caps.get_i32(c"DLSSNR.Available");
    let nr_old_drv = caps.get_i32(c"DLSSNR.NeedsUpdatedDriver");
    let nr_min_maj = caps.get_u32(c"DLSSNR.MinDriverVersionMajor");
    let nr_min_min = caps.get_u32(c"DLSSNR.MinDriverVersionMinor");
    let nr_init = caps.get_i32(c"DLSSNR.FeatureInitResult");
    // SAFETY: Capability table allocated by `fn_caps`.
    unsafe { fn_free(caps_raw) };

    if sr_old_drv.is_some_and(|v| v != 0) {
        return Err(String::from(
            "DLSS requires an updated NVIDIA display driver",
        ));
    }
    if sr_avail != Some(1) {
        return Err(format!(
            "DLSS unavailable (Available={sr_avail:?}, FeatureInitResult={}, model_dir={})",
            init_result_text(sr_init),
            model_dir.as_deref().unwrap_or("unset")
        ));
    }

    let env_preset = read_env_preset();
    let env_rr_preset = read_env_rr_preset();
    let negate_jitter = pegasus_core::env::var("PEGASUS_DLSS_JITTER").as_deref() == Ok("negate");
    let rr_ready = rr_avail == Some(1) && !rr_old_drv.is_some_and(|v| v != 0);
    RR_AVAILABLE.store(rr_ready, Ordering::Relaxed);

    let rr_note = if rr_ready {
        format!(
            "Ray Reconstruction ready (preset {})",
            rr_preset_label(env_rr_preset)
        )
    } else {
        format!(
            "Ray Reconstruction unavailable (Available={rr_avail:?}, NeedsUpdatedDriver={rr_old_drv:?}, FeatureInitResult={})",
            init_result_text(rr_init)
        )
    };

    let _ = NGX_CORE.set(NgxRuntime {
        capability: fn_caps,
        allocate: fn_alloc,
        destroy: fn_free,
        create: fn_create,
        evaluate: fn_eval,
        release: fn_rel,
        layout,
        env_preset,
        env_rr_preset,
        negate_jitter,
    });
    let nr_note =
        crate::dlssnr::record_ngx_caps(nr_avail, nr_old_drv, nr_min_maj, nr_min_min, nr_init);

    let jitter_suffix = if negate_jitter {
        ", jitter negated"
    } else {
        ""
    };
    Ok(format!(
        "NGX core {dll_path}, models {}, SR preset {}, vtable {}{jitter_suffix}; {rr_note}; {nr_note}",
        model_dir.as_deref().unwrap_or("process dir"),
        preset_label(env_preset),
        layout.label,
    ))
}

/// Tracks redirects from the title's native upscaler mode selector onto the FFX hook path.
pub fn mode_picked(original_mode: u32, redirected_mode: u32) {
    static FIRST_LOG: AtomicBool = AtomicBool::new(false);
    let redirected = original_mode != redirected_mode;
    if redirected && !FIRST_LOG.swap(true, Ordering::Relaxed) {
        tracing::debug!(
            original_mode,
            redirected_mode,
            "pegasus upscaler: redirected title mode selection to FFX/DLSS path"
        );
    }
    let inc = u64::from(redirected);
    METRIC_REDIRECTED.fetch_add(inc, Ordering::Relaxed);
}

struct NgxFeatureHandle {
    handle_va: usize,
    params_va: usize,
    render_dims: [u32; 2],
    output_dims: [u32; 2],
    auto_exposure: bool,
    preset: u32,
    is_rr: bool,
    last_frame: AtomicU64,
}

// SAFETY: NGX handles are touched only while holding `NGX_CALL_LOCK`.
unsafe impl Send for NgxFeatureHandle {}
unsafe impl Sync for NgxFeatureHandle {}

impl Drop for NgxFeatureHandle {
    fn drop(&mut self) {
        let Some(ngx) = NGX_CORE.get() else {
            return;
        };
        let _lock = ngx_guard();
        // SAFETY: Handles allocated by NGX; caller command lists retired prior to drop.
        unsafe {
            let rc = (ngx.release)(self.handle_va as *mut c_void);
            if !succeeded(rc) {
                tracing::warn!(rc = %rc_text(rc), "pegasus dlss: feature release failed");
            }
            (ngx.destroy)(self.params_va as *mut NgxParameter);
        }
        METRIC_RELEASED.fetch_add(1, Ordering::Relaxed);
    }
}

struct UpscalerContext {
    create_flags: u32,
    max_in_dims: [u32; 2],
    max_output: [u32; 2],
    cached_features: Mutex<[Option<Arc<NgxFeatureHandle>>; 2]>,
    rejected_spec: Mutex<Option<([u32; 2], [u32; 2], bool, u32, bool)>>,
    fsr_ctx: Option<crate::fsr::Context>,
    xess_ctx: Option<xess::Context>,
}

static METRIC_CREATED: AtomicU64 = AtomicU64::new(0);
static METRIC_RELEASED: AtomicU64 = AtomicU64::new(0);
static METRIC_REDIRECTED: AtomicU64 = AtomicU64::new(0);
static METRIC_EVALUATED: AtomicU64 = AtomicU64::new(0);
static METRIC_FAILED: AtomicU64 = AtomicU64::new(0);
static METRIC_RESETS: AtomicU64 = AtomicU64::new(0);
static METRIC_SKIPPED: AtomicU64 = AtomicU64::new(0);
static METRIC_NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
static METRIC_QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LAST_DISPATCH_DIMS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static JITTER_EXTREMA: Mutex<Option<[f32; 4]>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
static PRE_EXPOSURE_EXTREMA: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct DispatchShape {
    resources: [usize; 5],
    dims: [u32; 4],
    reset: bool,
    finite_pos: [bool; 2],
}

#[cfg(feature = "diagnostics")]
fn note_dispatch_shape(shape: DispatchShape, pre_exp: f32, delta_ms: f32) {
    static LAST_SHAPE: Mutex<Option<DispatchShape>> = Mutex::new(None);
    static CHANGE_LOGS: AtomicU64 = AtomicU64::new(0);
    {
        let mut guard = PRE_EXPOSURE_EXTREMA
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let entry = guard.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exp.is_finite() {
            entry.0 = [entry.0[0].min(pre_exp), entry.0[1].max(pre_exp)];
        } else {
            entry.1 += 1;
        }
    }
    let mut prev = LAST_SHAPE.lock().unwrap_or_else(|e| e.into_inner());
    if *prev == Some(shape) {
        return;
    }
    let first = prev.is_none();
    *prev = Some(shape);
    drop(prev);
    if first || CHANGE_LOGS.fetch_add(1, Ordering::Relaxed) >= 200 {
        return;
    }
    let [col, dep, mv, exp, out] = shape.resources;
    tracing::debug!(
        frame = crate::frame::frame_index(),
        col = format_args!("{col:#x}"),
        dep = format_args!("{dep:#x}"),
        mv = format_args!("{mv:#x}"),
        exp = format_args!("{exp:#x}"),
        out = format_args!("{out:#x}"),
        render = format_args!("{}x{}", shape.dims[0], shape.dims[1]),
        output = format_args!("{}x{}", shape.dims[2], shape.dims[3]),
        reset = shape.reset,
        pre_exp,
        delta_ms,
        "pegasus upscaler dispatch shape changed"
    );
}

#[inline]
fn ffx_desc_tag(desc: *const u8) -> u64 {
    // SAFETY: Every FFX API descriptor begins with a u64 type discriminator.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

#[inline]
fn read_field<T: Copy>(base: *const u8, offset: usize) -> T {
    // SAFETY: Callers pass verified `ffx_upscale.h` struct offsets on non-null descriptors.
    unsafe { base.add(offset).cast::<T>().read_unaligned() }
}

/// Guest import shim for `ffxCreateContext`.
pub extern "system" fn create_context(
    out_ctx: *mut *mut c_void,
    desc: *const u8,
    alloc: *const c_void,
) -> u32 {
    let _zone = pegasus_tracy::zone!("pegasus upscaler create_context");
    if out_ctx.is_null() || desc.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    let requested = latched_settings().backend;
    if requested == OWN
        && let Some(orig_create) = native_ffx_create_fn()
    {
        // SAFETY: Forwarding guest call straight to the original Xbox FidelityFX loader.
        let rc = unsafe { orig_create(out_ctx, desc, alloc) };
        if rc == FFX_OK_RC {
            // SAFETY: Caller passed a non-null context output pointer just populated by Xbox FFX.
            let raw = unsafe { out_ctx.read() };
            note_native_ffx_context(raw);
        }
        tracing::info!(
            rc,
            "pegasus upscaler: created native Xbox FidelityFX context (upscaler = off)"
        );
        return rc;
    }
    let tag = ffx_desc_tag(desc);
    if tag != FFX_TAG_CREATE {
        warn_unhandled_ffx_tag("create", tag);
        return FFX_ERR_UNKNOWN_DESC;
    }

    let backend = match requested {
        OWN => {
            if is_backend_ready(DLSS) {
                DLSS
            } else if is_backend_ready(FSR) {
                FSR
            } else {
                DLSS
            }
        }
        selected => selected,
    };

    let (fsr_ctx, status) = if backend == FSR {
        let (inner, rc) = crate::fsr::create(desc);
        if rc != FFX_OK_RC {
            // SAFETY: Caller passed a non-null context output pointer; clear on failure so
            // failed FSR context creation neither leaks a Rust Box nor leaves a dangling handle.
            unsafe { out_ctx.write(std::ptr::null_mut()) };
            update_reset_dirty();
            return rc;
        }
        (Some(inner), rc)
    } else {
        (None, FFX_OK_RC)
    };

    let ctx = UpscalerContext {
        create_flags: read_field(desc, 0x10),
        max_in_dims: [read_field(desc, 0x14), read_field(desc, 0x18)],
        max_output: [read_field(desc, 0x1C), read_field(desc, 0x20)],
        cached_features: Mutex::new([None, None]),
        rejected_spec: Mutex::new(None),
        fsr_ctx,
        xess_ctx: (backend == XESS).then(xess::Context::default),
    };
    tracing::info!(
        backend = backend_label(backend),
        flags = format_args!("{:#x}", ctx.create_flags),
        hdr = (ctx.create_flags & FFX_FLAG_HDR) != 0,
        inverted_depth = (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0,
        auto_exp = (ctx.create_flags & FFX_FLAG_AUTO_EXPOSURE) != 0,
        max_in = format_args!("{}x{}", ctx.max_in_dims[0], ctx.max_in_dims[1]),
        max_output = format_args!("{}x{}", ctx.max_output[0], ctx.max_output[1]),
        "pegasus upscaler: created context"
    );
    // SAFETY: Caller passed a non-null context output pointer.
    unsafe { out_ctx.write(Box::into_raw(Box::new(ctx)).cast()) };
    status
}

/// Guest import shim for `ffxDestroyContext`.
pub extern "system" fn destroy_context(ctx_slot: *mut *mut c_void, alloc: *const c_void) -> u32 {
    if ctx_slot.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    // SAFETY: Caller passed a non-null pointer to the opaque context handle.
    let raw = unsafe { ctx_slot.read() };
    if raw.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    if take_native_ffx_context(raw) {
        let Some(orig_destroy) = native_ffx_destroy_fn() else {
            return FFX_ERR_GENERIC;
        };
        // SAFETY: Forwarding native Xbox FidelityFX context teardown to the original loader.
        return unsafe { orig_destroy(ctx_slot, alloc) };
    }
    // SAFETY: Reclaims the Box created in `create_context` exactly once.
    drop(unsafe { Box::from_raw(raw.cast::<UpscalerContext>()) });
    // SAFETY: Clears the guest context handle slot after destruction.
    unsafe { ctx_slot.write(std::ptr::null_mut()) };
    tracing::debug!("pegasus upscaler: destroyed context");
    FFX_OK_RC
}

fn jitter_phases(render_w: u32, display_w: u32, xess_ceil: bool) -> i32 {
    if xess_ceil {
        let num = 8u128 * u128::from(display_w) * u128::from(display_w);
        let den = u128::from(render_w) * u128::from(render_w);
        return num.div_ceil(den).min(i32::MAX as u128) as i32;
    }
    let scale = display_w as f32 / render_w as f32;
    (8.0f32 * scale * scale) as i32
}

fn halton_term(mut index: i32, base: i32) -> f32 {
    let mut step = 1.0f32;
    let mut sum = 0.0f32;
    let inv = 1.0f32 / (base as f32);
    while index > 0 {
        step *= inv;
        sum += step * (index % base) as f32;
        index /= base;
    }
    sum
}

/// Guest import shim for `ffxQuery`.
pub extern "system" fn query(ctx_slot: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    // SAFETY: Optional caller context pointer slot.
    let raw_ctx = if ctx_slot.is_null() {
        std::ptr::null_mut()
    } else {
        unsafe { ctx_slot.read() }
    };
    let forward_native = (!raw_ctx.is_null() && is_native_ffx_context(raw_ctx))
        || (raw_ctx.is_null() && !intercepts_ffx());
    if forward_native
        && let Some(orig_query) = native_ffx_query_fn()
    {
        // SAFETY: Forwarding native Xbox FidelityFX query to the original loader.
        return unsafe { orig_query(ctx_slot, desc) };
    }
    // SAFETY: Null for context-free query, otherwise live `UpscalerContext` from `create_context`.
    let ctx_ref = unsafe { raw_ctx.cast::<UpscalerContext>().as_ref() };

    if let Some(fsr) = ctx_ref.and_then(|c| c.fsr_ctx.as_ref())
        && let Some(rc) = crate::fsr::query(fsr, desc)
    {
        let bucket = match ffx_desc_tag(desc) {
            FFX_TAG_QUERY_PHASES => 0,
            FFX_TAG_QUERY_JITTER => 1,
            _ => 2,
        };
        METRIC_QUERIES[bucket].fetch_add(1, Ordering::Relaxed);
        return rc;
    }

    let cdesc = desc.cast_const();
    match ffx_desc_tag(cdesc) {
        FFX_TAG_QUERY_PHASES => {
            METRIC_QUERIES[0].fetch_add(1, Ordering::Relaxed);
            let render_w: u32 = read_field(cdesc, 0x10);
            let display_w: u32 = read_field(cdesc, 0x14);
            let out_phases: *mut i32 = read_field(cdesc, 0x18);
            if render_w == 0 || out_phases.is_null() {
                return FFX_ERR_INVALID_PARAM;
            }
            let xess_mode = xess_available()
                && match ctx_ref {
                    Some(c) => c.xess_ctx.is_some(),
                    None => live_or_wanted_backend() == XESS,
                };
            let count = jitter_phases(render_w, display_w, xess_mode);
            // SAFETY: Valid non-null caller output pointer.
            unsafe { out_phases.write(count) };
            FFX_OK_RC
        }
        FFX_TAG_QUERY_JITTER => {
            METRIC_QUERIES[1].fetch_add(1, Ordering::Relaxed);
            let idx: i32 = read_field(cdesc, 0x10);
            let phase_count: i32 = read_field(cdesc, 0x14);
            let out_x: *mut f32 = read_field(cdesc, 0x18);
            let out_y: *mut f32 = read_field(cdesc, 0x20);
            if phase_count <= 0 || out_x.is_null() || out_y.is_null() {
                return FFX_ERR_INVALID_PARAM;
            }
            let sample = idx.rem_euclid(phase_count) + 1;
            // SAFETY: Valid non-null caller jitter output pointers.
            unsafe {
                out_x.write(halton_term(sample, 2) - 0.5);
                out_y.write(halton_term(sample, 3) - 0.5);
            }
            FFX_OK_RC
        }
        FFX_TAG_QUERY_VRAM => {
            METRIC_QUERIES[2].fetch_add(1, Ordering::Relaxed);
            let out_mem: *mut u64 = read_field(cdesc, 0x10);
            if out_mem.is_null() {
                return FFX_ERR_INVALID_PARAM;
            }
            // SAFETY: Valid non-null `FfxApiEffectMemoryUsage` (2 x u64).
            unsafe {
                out_mem.write_unaligned(0);
                out_mem.add(1).write_unaligned(0);
            }
            FFX_OK_RC
        }
        unknown => {
            METRIC_QUERIES[3].fetch_add(1, Ordering::Relaxed);
            warn_unhandled_ffx_tag("query", unknown);
            FFX_ERR_UNKNOWN_DESC
        }
    }
}

fn warn_unhandled_ffx_tag(op: &str, tag: u64) {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            op,
            kind = format_args!("{tag:#x}"),
            "pegasus dlss: unhandled FFX descriptor type"
        );
    }
}

fn record_ngx_failure(phase: &str, rc: u32) {
    METRIC_FAILED.fetch_add(1, Ordering::Relaxed);
    if crate::low_vram::is_out_of_vram_result(rc) {
        static VRAM_LOGGED: AtomicBool = AtomicBool::new(false);
        if !VRAM_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                stage = phase,
                rc = %rc_text(rc),
                "pegasus dlss: non-fatal VRAM pressure (OutOfGPUMemory/eWarnOutOfVRAM); trimming spares and falling back cleanly"
            );
        }
        crate::heaps::trim_card_spares(0);
        return;
    }
    static ERR_LOGGED: AtomicBool = AtomicBool::new(false);
    if !ERR_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::error!(stage = phase, rc = %rc_text(rc), "pegasus dlss: NGX call failed (logged once)");
    }
}

#[inline]
fn perf_quality_bucket(ratio: f32) -> i32 {
    if ratio >= 0.98 {
        5 // DLAA
    } else if ratio >= 0.65 {
        2 // MaxQuality
    } else if ratio >= 0.57 {
        1 // Balanced
    } else if ratio >= 0.49 {
        0 // MaxPerf
    } else {
        3 // UltraPerformance
    }
}

#[allow(clippy::too_many_arguments)]
fn build_ngx_feature(
    ngx: &NgxRuntime,
    ctx: &UpscalerContext,
    raw_list: *mut c_void,
    render_dims: [u32; 2],
    output_dims: [u32; 2],
    auto_exposure: bool,
    preset: u32,
    is_rr: bool,
) -> Option<NgxFeatureHandle> {
    let _zone = pegasus_tracy::zone!("pegasus dlss create_feature");
    let mut raw_params: *mut NgxParameter = std::ptr::null_mut();
    // SAFETY: Called under `NGX_CALL_LOCK` with valid NGX allocator.
    let alloc_rc = unsafe { (ngx.allocate)(&mut raw_params) };
    if !succeeded(alloc_rc) || raw_params.is_null() {
        record_ngx_failure("allocate_params", alloc_rc);
        return None;
    }

    let tbl = ParamTable {
        params: raw_params,
        layout: ngx.layout,
    };
    let quality = perf_quality_bucket(render_dims[0] as f32 / output_dims[0].max(1) as f32);

    let mut flags = 0i32;
    if (ctx.create_flags & FFX_FLAG_HDR) != 0 {
        flags |= NGX_FLAG_HDR;
    }
    if (ctx.create_flags & FFX_FLAG_DISPLAY_MV) == 0 {
        flags |= NGX_FLAG_MV_LOWRES;
    }
    if (ctx.create_flags & FFX_FLAG_JITTERED_MV) != 0 {
        flags |= NGX_FLAG_MV_JITTERED;
    }
    if (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0 {
        flags |= NGX_FLAG_DEPTH_INV;
    }
    if auto_exposure {
        flags |= NGX_FLAG_AUTO_EXP;
    }

    tbl.set_u32(c"CreationNodeMask", 1);
    tbl.set_u32(c"VisibilityNodeMask", 1);
    tbl.set_u32(c"Width", render_dims[0]);
    tbl.set_u32(c"Height", render_dims[1]);
    tbl.set_u32(c"OutWidth", output_dims[0]);
    tbl.set_u32(c"OutHeight", output_dims[1]);

    tbl.set_i32(c"PerfQualityValue", quality);
    tbl.set_i32(c"DLSS.Feature.Create.Flags", flags);
    tbl.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    tbl.set_i32(c"FreeMemOnReleaseFeature", 1);

    const RR_HINT_KEYS: [&CStr; 6] = [
        c"RayReconstruction.Hint.Render.Preset.UltraQuality",
        c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
        c"RayReconstruction.Hint.Render.Preset.Performance",
        c"RayReconstruction.Hint.Render.Preset.Balanced",
        c"RayReconstruction.Hint.Render.Preset.Quality",
        c"RayReconstruction.Hint.Render.Preset.DLAA",
    ];
    const SR_HINT_KEYS: [&CStr; 6] = [
        c"DLSS.Hint.Render.Preset.UltraQuality",
        c"DLSS.Hint.Render.Preset.UltraPerformance",
        c"DLSS.Hint.Render.Preset.Performance",
        c"DLSS.Hint.Render.Preset.Balanced",
        c"DLSS.Hint.Render.Preset.Quality",
        c"DLSS.Hint.Render.Preset.DLAA",
    ];

    if is_rr {
        tbl.set_i32(c"DLSS.Denoise.Mode", NGX_RR_DENOISE_UNIFIED);
        tbl.set_i32(c"DLSS.Roughness.Mode", NGX_RR_ROUGHNESS_PACKED);
        tbl.set_i32(c"DLSS.Use.HW.Depth", NGX_RR_HW_DEPTH);
        for key in RR_HINT_KEYS {
            tbl.set_u32(key, preset);
        }
    } else {
        // Apply render preset across all 6 NGX quality buckets.
        for key in SR_HINT_KEYS {
            tbl.set_u32(key, preset);
        }
    }

    if let Some(h) = crate::host::host() {
        h.log_video_memory("before DLSS feature create");
    }
    let feature_kind = if is_rr {
        NGX_FEATURE_RR
    } else {
        NGX_FEATURE_SR
    };
    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut applied_preset = preset;
    let mut create_rc = match is_rr.then(|| maybe_inject_rr_fault(false)).flatten() {
        Some(injected) => injected,
        // SAFETY: Open D3D12 command list, initialized NGX parameter table, and out slot.
        None => unsafe { (ngx.create)(raw_list, feature_kind, raw_params, &mut handle) },
    };
    // `nvngx_dlssd.dll 310.9.16.0` gates explicit `Preset_F` (RR2) on driver >= 580.00 and
    // fails feature creation on older drivers. Automatically retry with Transformer `Preset_E`
    // so multi-hardware older NVIDIA drivers stay on Transformer RR instead of tripping fallback.
    if is_rr && applied_preset == NGX_RR_PRESET_F && (!succeeded(create_rc) || handle.is_null()) {
        tracing::warn!(
            rc = %rc_text(create_rc),
            "pegasus dlss: RR Preset F rejected (likely driver < 580.00); retrying with Transformer Preset E"
        );
        applied_preset = NGX_RR_PRESET_E;
        for key in RR_HINT_KEYS {
            tbl.set_u32(key, applied_preset);
        }
        handle = std::ptr::null_mut();
        // SAFETY: same open command list, parameter table, and out slot.
        create_rc = unsafe { (ngx.create)(raw_list, feature_kind, raw_params, &mut handle) };
    }
    if let Some(h) = crate::host::host() {
        h.log_video_memory("after DLSS feature create");
    }

    if !succeeded(create_rc) || handle.is_null() {
        // SAFETY: Parameter table allocated above.
        unsafe { (ngx.destroy)(raw_params) };
        if is_rr {
            RR_TRIPPED.store(true, Ordering::Relaxed);
            update_reset_dirty();
            tracing::warn!(rc = %rc_text(create_rc), "pegasus dlss: RR feature creation failed; falling back to DLSS SR");
        } else {
            record_ngx_failure("create_feature", create_rc);
        }
        return None;
    }

    METRIC_CREATED.fetch_add(1, Ordering::Relaxed);
    let preset_txt = if is_rr {
        rr_preset_label(applied_preset)
    } else {
        preset_label(applied_preset)
    };
    let mode_txt = if is_rr {
        "Ray Reconstruction"
    } else {
        "Super Resolution"
    };
    tracing::info!(
        render = format_args!("{}x{}", render_dims[0], render_dims[1]),
        output = format_args!("{}x{}", output_dims[0], output_dims[1]),
        quality,
        preset = preset_txt,
        flags = format_args!("{flags:#x}"),
        mode = mode_txt,
        "pegasus dlss: created feature"
    );
    Some(NgxFeatureHandle {
        handle_va: handle as usize,
        params_va: raw_params as usize,
        render_dims,
        output_dims,
        auto_exposure,
        preset,
        is_rr,
        last_frame: AtomicU64::new(crate::frame::frame_index()),
    })
}

/// Resolves a guest input texture to its host `ID3D12Resource`, preparing alias/SRV state.
pub(crate) fn input_resource<'a>(
    cmd_list: &crate::host::HostList,
    guest_res: This,
) -> Option<&'a d3d::ID3D12Resource> {
    const NON_PS_SRV: u32 = 0x40;
    if guest_res.is_null() {
        return None;
    }
    resolve_input_alias(cmd_list, guest_res);
    crate::list::uses(cmd_list, guest_res, NON_PS_SRV);
    crate::resource::host_resource(guest_res)
}

fn resolve_input_alias(cmd_list: &crate::host::HostList, guest_res: This) {
    let aliased = crate::resource::alias_of(guest_res)
        .is_some_and(|src| crate::texture::alias(cmd_list, guest_res, src));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(tex) = crate::resource::host_resource(guest_res)
        && crate::texture::title_written(tex)
    {
        crate::texture::used(guest_res);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
}

/// Resolves a guest output texture to its host `ID3D12Resource` in UAV state.
pub(crate) fn output_resource<'a>(
    cmd_list: &crate::host::HostList,
    guest_res: This,
) -> Option<&'a d3d::ID3D12Resource> {
    const UAV_STATE: u32 = 0x08;
    if guest_res.is_null() {
        return None;
    }
    crate::list::uses(cmd_list, guest_res, UAV_STATE);
    crate::resource::host_resource(guest_res)
}

#[inline]
fn input_ptr(cmd_list: &crate::host::HostList, guest_res: This) -> Option<*mut c_void> {
    input_resource(cmd_list, guest_res).map(d3d::ID3D12Resource::as_raw)
}

#[inline]
fn output_ptr(cmd_list: &crate::host::HostList, guest_res: This) -> Option<*mut c_void> {
    output_resource(cmd_list, guest_res).map(d3d::ID3D12Resource::as_raw)
}

/// Guest import shim for `ffxDispatch` (routes FSR / XeSS / DLSS SR & RR).
pub extern "system" fn dispatch(ctx_slot: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = pegasus_tracy::zone!("pegasus upscaler dispatch");
    if ctx_slot.is_null() || desc.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    let tag = ffx_desc_tag(desc);
    if tag != FFX_TAG_DISPATCH {
        warn_unhandled_ffx_tag("dispatch", tag);
        return FFX_ERR_UNKNOWN_DESC;
    }
    // SAFETY: Caller passed a non-null context pointer slot.
    let raw_ctx = unsafe { ctx_slot.read() };
    if raw_ctx.is_null() {
        return FFX_ERR_INVALID_PARAM;
    }
    if is_native_ffx_context(raw_ctx) {
        let Some(orig_dispatch) = native_ffx_dispatch_fn() else {
            return FFX_ERR_GENERIC;
        };
        if tag == FFX_TAG_DISPATCH {
            LAST_DISPATCH_DIMS[0].store(read_field::<u32>(desc, 0x178), Ordering::Relaxed);
            LAST_DISPATCH_DIMS[1].store(read_field::<u32>(desc, 0x17C), Ordering::Relaxed);
            LAST_DISPATCH_DIMS[2].store(read_field::<u32>(desc, 0x180), Ordering::Relaxed);
            LAST_DISPATCH_DIMS[3].store(read_field::<u32>(desc, 0x184), Ordering::Relaxed);
        }
        // SAFETY: Forwarding native Xbox FidelityFX dispatch to the original loader.
        return unsafe { orig_dispatch(ctx_slot, desc) };
    }
    // SAFETY: Live context created by `create_context`.
    let ctx = unsafe { &*raw_ctx.cast::<UpscalerContext>() };

    let guest_list = read_field::<usize>(desc, 0x10) as This;
    let color_guest = read_field::<usize>(desc, 0x18) as This;
    let depth_guest = read_field::<usize>(desc, 0x48) as This;
    let mv_guest = read_field::<usize>(desc, 0x78) as This;
    let exp_guest = read_field::<usize>(desc, 0xA8) as This;
    let out_guest = read_field::<usize>(desc, 0x138) as This;

    let mut jitter = [
        read_field::<f32>(desc, 0x168),
        read_field::<f32>(desc, 0x16C),
    ];
    let using_ngx = ctx.fsr_ctx.is_none() && ctx.xess_ctx.is_none();
    if using_ngx && NGX_CORE.get().is_some_and(|n| n.negate_jitter) {
        jitter = [-jitter[0], -jitter[1]];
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
    let mut reset = read_field::<u8>(desc, 0x198) != 0;
    let disp_flags = read_field::<u32>(desc, 0x1AC);

    if disp_flags != 0 && using_ngx {
        static WARNED_FLAGS: AtomicBool = AtomicBool::new(false);
        if !WARNED_FLAGS.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                flags = format_args!("{disp_flags:#x}"),
                "pegasus dlss: dispatch carries unused FFX flags"
            );
        }
    }

    LAST_DISPATCH_DIMS[0].store(render_dims[0], Ordering::Relaxed);
    LAST_DISPATCH_DIMS[1].store(render_dims[1], Ordering::Relaxed);
    LAST_DISPATCH_DIMS[2].store(output_dims[0], Ordering::Relaxed);
    LAST_DISPATCH_DIMS[3].store(output_dims[1], Ordering::Relaxed);

    #[cfg(feature = "diagnostics")]
    {
        let mut guard = JITTER_EXTREMA.lock().unwrap_or_else(|e| e.into_inner());
        let b = guard.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        b[0] = b[0].min(jitter[0]);
        b[1] = b[1].max(jitter[0]);
        b[2] = b[2].min(jitter[1]);
        b[3] = b[3].max(jitter[1]);
    }

    {
        static FIRST_DISPATCH: AtomicBool = AtomicBool::new(false);
        if !FIRST_DISPATCH.swap(true, Ordering::Relaxed) {
            let tag_name = if ctx.xess_ctx.is_some() {
                "XeSS"
            } else if ctx.fsr_ctx.is_some() {
                "FSR"
            } else {
                "DLSS"
            };
            tracing::debug!(
                render = format_args!("{}x{}", render_dims[0], render_dims[1]),
                output = format_args!("{}x{}", output_dims[0], output_dims[1]),
                jitter = format_args!("{:.3},{:.3}", jitter[0], jitter[1]),
                mv_scale = format_args!("{:.3},{:.3}", mv_scale[0], mv_scale[1]),
                delta_ms,
                pre_exp,
                reset,
                has_exposure = !exp_guest.is_null(),
                backend = tag_name,
                "pegasus upscaler: first dispatch"
            );
        }
    }

    #[cfg(feature = "diagnostics")]
    note_dispatch_shape(
        DispatchShape {
            resources: [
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
            reset,
            finite_pos: [
                pre_exp.is_finite() && pre_exp > 0.0,
                delta_ms.is_finite() && delta_ms > 0.0,
            ],
        },
        pre_exp,
        delta_ms,
    );

    if let Some(fsr) = ctx.fsr_ctx.as_ref() {
        return crate::fsr::dispatch(fsr, ctx.create_flags, desc, guest_list);
    }
    if let Some(xess_sr) = ctx.xess_ctx.as_ref() {
        let fg_pkt = crate::dlssfg::FgHandoff {
            depth: depth_guest,
            depth_read: &|| crate::dlssfg::DepthRead::capture(read_field(desc, 0x48), None),
            vectors: mv_guest,
            render: render_dims,
            upscale: output_dims,
            vectors_scale: mv_scale,
            jitter,
            reset,
            planes: [read_field(desc, 0x19C), read_field(desc, 0x1A0)],
            fov: read_field(desc, 0x1A4),
            depth_inverted: (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0,
            vectors_jittered: (ctx.create_flags & FFX_FLAG_JITTERED_MV) != 0,
            vectors_at_output: (ctx.create_flags & FFX_FLAG_DISPLAY_MV) != 0,
        };
        if xess_sr.dispatch(ctx, desc, guest_list, fg_pkt, pre_exp, disp_flags) {
            return FFX_OK_RC;
        }
        reset |= xess::effective_backend() != DLSS;
        if NGX_CORE.get().is_none() {
            return xess_sr.recover(ctx, desc, guest_list, render_dims, output_dims);
        }
        if NGX_CORE.get().is_some_and(|n| n.negate_jitter) {
            jitter = [-jitter[0], -jitter[1]];
        }
    }

    let Some(ngx) = NGX_CORE.get() else {
        return FFX_ERR_GENERIC;
    };
    let mut final_rc = FFX_ERR_GENERIC;
    let mut found_list = false;

    crate::list::with_state(guest_list, |cmd_list, draw_state| {
        found_list = true;
        let recovery_guard = if ctx.xess_ctx.is_some() {
            let Ok(trans) = xess::Transitions::for_recovery(cmd_list, desc) else {
                return;
            };
            Some(trans)
        } else {
            None
        };

        let col_opt = input_ptr(cmd_list, color_guest);
        let dep_opt = match recovery_guard.as_ref() {
            Some((_, depth_tex)) => Some(depth_tex.as_raw()),
            None => input_ptr(cmd_list, depth_guest),
        };
        let mv_opt = input_ptr(cmd_list, mv_guest);
        let out_opt = output_ptr(cmd_list, out_guest);

        let (Some(col_ptr), Some(dep_ptr), Some(mv_ptr), Some(out_ptr)) =
            (col_opt, dep_opt, mv_opt, out_opt)
        else {
            METRIC_SKIPPED.fetch_add(1, Ordering::Relaxed);
            static MISSING_LOG: AtomicBool = AtomicBool::new(false);
            if !MISSING_LOG.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    has_color = col_opt.is_some(),
                    has_depth = dep_opt.is_some(),
                    has_mv = mv_opt.is_some(),
                    has_out = out_opt.is_some(),
                    "pegasus dlss: skipped dispatch due to missing host surface(s)"
                );
            }
            return;
        };

        let exp_ptr = input_ptr(cmd_list, exp_guest);
        if exp_ptr.is_none() {
            METRIC_NO_EXPOSURE.fetch_add(1, Ordering::Relaxed);
        }

        let raw_list = cmd_list.d3d_list().as_raw();
        let alloc_dims = [
            ctx.max_in_dims[0].max(render_dims[0]),
            ctx.max_in_dims[1].max(render_dims[1]),
        ];
        let snap = latched_settings();
        let planes = [
            read_field::<f32>(desc, 0x19C),
            read_field::<f32>(desc, 0x1A0),
        ];
        let fov = read_field::<f32>(desc, 0x1A4);
        let depth_inv = (ctx.create_flags & FFX_FLAG_INVERTED_DEPTH) != 0;

        let rr_guides =
            if ctx.xess_ctx.is_none() && snap.rr_enabled && !RR_TRIPPED.load(Ordering::Relaxed) {
                crate::rr::record(
                    cmd_list,
                    draw_state,
                    col_ptr,
                    render_dims,
                    planes,
                    fov,
                    depth_inv,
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
        if crate::sentinel::is_enabled() {
            crate::sentinel::tap_pre_upscale_color(
                cmd_list,
                crate::resource::host_resource(color_guest),
            );
        }

        let mut built_now = false;
        let mut want_rr = rr_guides.is_some();
        let now_frame = crate::frame::frame_index();

        let (feature_opt, dropped_old) = loop {
            let mut slots = ctx
                .cached_features
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let slot = &mut slots[usize::from(want_rr)];
            let auto_exp = (ctx.create_flags & FFX_FLAG_AUTO_EXPOSURE) != 0 || exp_ptr.is_none();
            let preset_id = if want_rr {
                effective_rr_preset_for(snap.model, ngx.env_rr_preset)
            } else {
                effective_preset_for(snap.model, ngx.env_preset)
            };

            let fits = slot.as_ref().is_some_and(|f| {
                f.output_dims == output_dims
                    && render_dims[0] <= f.render_dims[0]
                    && render_dims[1] <= f.render_dims[1]
                    && (f.auto_exposure || !auto_exp)
                    && f.preset == preset_id
                    && f.is_rr == want_rr
            });
            let key = (alloc_dims, output_dims, auto_exp, preset_id, want_rr);
            let mut rej = ctx.rejected_spec.lock().unwrap_or_else(|e| e.into_inner());
            if fits {
                break (slot.clone(), None);
            }
            if *rej == Some(key) {
                break (None, slot.take());
            }

            built_now = true;
            let created = {
                let _lock = ngx_guard();
                build_ngx_feature(
                    ngx,
                    ctx,
                    raw_list,
                    alloc_dims,
                    output_dims,
                    auto_exp,
                    preset_id,
                    want_rr,
                )
            };
            if created.is_none() && want_rr {
                want_rr = false;
                continue;
            }
            *rej = created.is_none().then_some(key);
            let shared = created.map(Arc::new);
            let displaced = std::mem::replace(slot, shared.clone());
            break (shared, displaced);
        };
        drop(dropped_old);

        let expired_peer = {
            let mut slots = ctx
                .cached_features
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let other = &mut slots[usize::from(!want_rr)];
            let should_evict = other.as_ref().is_some_and(|f| {
                (f.is_rr && !snap.rr_enabled)
                    || f.last_frame
                        .load(Ordering::Relaxed)
                        .saturating_add(FEATURE_STALE_FRAMES)
                        < now_frame
            });
            if should_evict { other.take() } else { None }
        };
        drop(expired_peer);

        let Some(feat) = feature_opt else {
            if built_now {
                draw_state.after_foreign(cmd_list);
            }
            return;
        };
        feat.last_frame.store(now_frame, Ordering::Relaxed);

        let effective_reset = reset || built_now;
        let clean_jitter = sanitize_jitter(jitter);
        let [mvx, mvy] = sanitize_mv_scale(mv_scale);
        let exp_val = sanitize_pre_exposure(pre_exp);
        let clean_delta_ms = sanitize_delta_ms(delta_ms);

        let eval_rc = {
            let _lock = ngx_eval_guard();
            let tbl = ParamTable {
                params: feat.params_va as *mut NgxParameter,
                layout: ngx.layout,
            };
            tbl.set_resource(c"Color", col_ptr);
            tbl.set_resource(c"Output", out_ptr);
            tbl.set_resource(c"Depth", dep_ptr);
            tbl.set_resource(c"MotionVectors", mv_ptr);
            tbl.set_resource(c"ExposureTexture", exp_ptr.unwrap_or(std::ptr::null_mut()));

            tbl.set_f32(c"Jitter.Offset.X", clean_jitter[0]);
            tbl.set_f32(c"Jitter.Offset.Y", clean_jitter[1]);
            tbl.set_f32(c"MV.Scale.X", mvx);
            tbl.set_f32(c"MV.Scale.Y", mvy);
            tbl.set_f32(c"Sharpness", 0.0);
            tbl.set_f32(c"DLSS.Pre.Exposure", exp_val);
            tbl.set_f32(c"DLSS.Exposure.Scale", 1.0);
            tbl.set_f32(c"FrameTimeDeltaInMsec", clean_delta_ms);
            tbl.set_i32(c"Reset", i32::from(effective_reset));
            tbl.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render_dims[0]);
            tbl.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render_dims[1]);

            if feat.is_rr
                && let Some(guides) = rr_guides.as_ref()
            {
                let hit_dist = guides.specular_hit_distance.unwrap_or(std::ptr::null_mut());
                tbl.set_resource(c"DLSS.Input.DiffuseAlbedo", guides.diffuse);
                tbl.set_resource(c"DLSS.Input.SpecularAlbedo", guides.specular);
                tbl.set_resource(c"GBuffer.Normals", guides.normals);
                tbl.set_resource(c"DLSSD.SpecularHitDistance", hit_dist);
                tbl.set_pointer(c"WorldToViewMatrix", guides.world_to_view.as_ptr().cast());
                tbl.set_pointer(c"ViewToClipMatrix", guides.view_to_clip.as_ptr().cast());
            }

            // Preserve `layer: upscaler (...)` wording parsed by `bench_parse.py`.
            let zone_name = if feat.is_rr {
                "layer: upscaler (DLSS RR)"
            } else {
                "layer: upscaler (DLSS)"
            };
            crate::cardzones::own(cmd_list, zone_name);

            let rc = match feat.is_rr.then(|| maybe_inject_rr_fault(true)).flatten() {
                Some(injected) => injected,
                // SAFETY: Open command list, valid NGX handle and populated parameter table.
                None => unsafe {
                    (ngx.evaluate)(
                        raw_list,
                        feat.handle_va as *const c_void,
                        tbl.params,
                        std::ptr::null(),
                    )
                },
            };
            if feat.is_rr {
                tbl.set_pointer(c"WorldToViewMatrix", std::ptr::null());
                tbl.set_pointer(c"ViewToClipMatrix", std::ptr::null());
            }
            rc
        };

        let used_rr = feat.is_rr;
        draw_state.after_foreign(cmd_list);
        cmd_list.hold(Box::new(feat));

        if succeeded(eval_rc) {
            METRIC_EVALUATED.fetch_add(1, Ordering::Relaxed);
            METRIC_RESETS.fetch_add(u64::from(effective_reset), Ordering::Relaxed);
            final_rc = FFX_OK_RC;
            if ctx.xess_ctx.is_some() {
                xess::recovered_with(DLSS);
            }
            let precomputed_cam = rr_guides
                .as_ref()
                .filter(|_| used_rr)
                .map(|g| (g.world_to_view, g.view_to_clip, g.aspect));
            publish_camera_frame_from_dispatch(
                render_dims,
                output_dims,
                planes,
                fov,
                clean_jitter,
                depth_inv,
                precomputed_cam,
            );
            if used_rr {
                RR_EVAL_FRAME.store(crate::frame::frame_index().max(1), Ordering::Relaxed);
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
                vectors_scale: [mvx, mvy],
                jitter: clean_jitter,
                reset: effective_reset,
                planes,
                fov,
                depth_inverted: depth_inv,
                vectors_jittered: (ctx.create_flags & FFX_FLAG_JITTERED_MV) != 0,
                vectors_at_output: (ctx.create_flags & FFX_FLAG_DISPLAY_MV) != 0,
            };
            xess::snapshot_before_restore(recovery_guard, || {
                crate::dlssfg::dispatched(cmd_list, guest_list, &fg_pkt);
            });
        } else if used_rr {
            if !RR_TRIPPED.swap(true, Ordering::Relaxed) {
                update_reset_dirty();
                tracing::warn!(rc = %rc_text(eval_rc), "pegasus dlss: RR evaluate failed; reverting to DLSS SR");
            }
            METRIC_FAILED.fetch_add(1, Ordering::Relaxed);
        } else {
            if ctx.xess_ctx.is_some()
                && let Some(out_tex) = crate::resource::host_resource(out_guest)
            {
                let bar = crate::barriers::uav_texture_barrier(
                    out_tex,
                    [0; 6],
                    cmd_list.is_compute_type(),
                );
                crate::barriers::record_textures_v7(cmd_list.d3d_list_v7(), &[bar]);
            }
            record_ngx_failure("evaluate_feature", eval_rc);
        }
    });

    if !found_list {
        METRIC_SKIPPED.fetch_add(1, Ordering::Relaxed);
        static UNKNOWN_LIST: AtomicBool = AtomicBool::new(false);
        if !UNKNOWN_LIST.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", guest_list as usize),
                "pegasus dlss: unknown guest command list"
            );
        }
    }
    if final_rc != FFX_OK_RC
        && let Some(xess_sr) = ctx.xess_ctx.as_ref()
    {
        return xess_sr.recover(ctx, desc, guest_list, render_dims, output_dims);
    }
    final_rc
}

/// Emits periodic upscaler telemetry (`feature = "diagnostics"`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    if NGX_CORE.get().is_none() && !crate::fsr::runtime_ready() && !xess::available() {
        return;
    }
    let denom = frame_count.max(1.0);
    let per_frame = |ctr: &AtomicU64| ctr.swap(0, Ordering::Relaxed) as f64 / denom;
    let jit_str = match JITTER_EXTREMA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        Some(j) => format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]),
        None => String::from("none"),
    };
    let pre_str = match PRE_EXPOSURE_EXTREMA
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        Some((r, bad)) => format!("{}..{} ({bad} non-finite)", r[0], r[1]),
        None => String::from("none"),
    };
    let dims = last_sizes();
    let fsr_summary = crate::fsr::report(denom);
    tracing::debug!(
        dlss_eval = format_args!("{:.2}", per_frame(&METRIC_EVALUATED)),
        dlss_fail = format_args!("{:.2}", per_frame(&METRIC_FAILED)),
        dlss_resets = format_args!("{:.2}", per_frame(&METRIC_RESETS)),
        dlss_skip = format_args!("{:.2}", per_frame(&METRIC_SKIPPED)),
        no_exp = format_args!("{:.2}", per_frame(&METRIC_NO_EXPOSURE)),
        q_phase = format_args!("{:.2}", per_frame(&METRIC_QUERIES[0])),
        q_jitter = format_args!("{:.2}", per_frame(&METRIC_QUERIES[1])),
        q_mem = format_args!("{:.2}", per_frame(&METRIC_QUERIES[2])),
        q_other = format_args!("{:.2}", per_frame(&METRIC_QUERIES[3])),
        jitter = %jit_str,
        pre_exp = %pre_str,
        render = format_args!("{}x{}", dims[0], dims[1]),
        output = format_args!("{}x{}", dims[2], dims[3]),
        created = METRIC_CREATED.load(Ordering::Relaxed),
        released = METRIC_RELEASED.load(Ordering::Relaxed),
        redirected = METRIC_REDIRECTED.load(Ordering::Relaxed),
        fsr = %fsr_summary,
        "pegasus upscaler summary"
    );
}

#[cfg(test)]
mod ngx_status_tests {
    use super::{
        NGX_ERROR_BASE, NGX_ERROR_COUNT, init_result_text, rc_text, result_name, succeeded,
    };

    #[test]
    fn ngx_error_table_covers_every_header_code() {
        let names = [
            "Fail FeatureNotSupported PlatformError FeatureAlreadyExists",
            "FeatureNotFound InvalidParameter ScratchBufferTooSmall NotInitialized",
            "UnsupportedInputFormat RWFlagMissing MissingInput UnableToInitializeFeature",
            "OutOfDate OutOfGPUMemory UnsupportedFormat UnableToWriteToAppDataPath",
            "UnsupportedParameter Denied NotImplemented",
        ]
        .join(" ");
        let expected: Vec<&str> = names.split_whitespace().collect();
        assert_eq!(expected.len(), NGX_ERROR_COUNT);
        for (idx, sym) in expected.into_iter().enumerate() {
            let code = NGX_ERROR_BASE + idx as u32;
            assert!(!succeeded(code), "{sym}");
            assert_eq!(result_name(code).map(|f| f.name), Some(sym));
        }
    }

    #[test]
    fn ngx_error_meanings_are_distinct_and_non_empty() {
        let mut seen = std::collections::BTreeSet::new();
        for i in 0..NGX_ERROR_COUNT as u32 {
            let f = result_name(NGX_ERROR_BASE + i).expect("known code");
            assert!(!f.meaning.is_empty());
            seen.insert(f.meaning);
        }
        assert_eq!(seen.len(), NGX_ERROR_COUNT);
    }

    #[test]
    fn known_ngx_error_formats_name_and_meaning() {
        assert_eq!(
            rc_text(0xBAD0_0005),
            "0xbad00005 (InvalidParameter: parameter value/type invalid or mandatory parameter omitted)"
        );
        assert_eq!(
            rc_text(0xBAD0_0000),
            "0xbad00000 (Fail: unspecified NGX failure)"
        );
        assert_eq!(
            rc_text(0xBAD0_0012),
            "0xbad00012 (NotImplemented: feature path unimplemented in this NGX/driver version)"
        );
    }

    #[test]
    fn unknown_ngx_code_formats_as_hex() {
        for (code, text) in [
            (0xBAD0_0013u32, "0xbad00013"),
            (1u32, "0x1"),
            (0x8007_000Eu32, "0x8007000e"),
        ] {
            assert_eq!(result_name(code), None);
            assert_eq!(rc_text(code), text);
        }
    }

    #[test]
    fn feature_init_result_formats_correctly() {
        let txt = init_result_text(Some(0xBAD0_000B_u32 as i32));
        assert!(
            txt.starts_with("0xbad0000b (UnableToInitializeFeature: "),
            "{txt}"
        );
        let ok_txt = init_result_text(Some(1i32));
        assert_eq!(ok_txt, "0x1");
        let missing_txt = init_result_text(None::<i32>);
        assert_eq!(missing_txt, "not given");
    }
}

#[cfg(test)]
mod preset_parse_tests {
    use super::{
        NGX_PRESET_DEFAULT, NGX_PRESET_E, NGX_PRESET_K, NGX_PRESET_L, NGX_PRESET_M,
        NGX_RR_PRESET_AUTO, NGX_RR_PRESET_C, NGX_RR_PRESET_D, NGX_RR_PRESET_E, NGX_RR_PRESET_F,
        parse_preset_token, parse_rr_preset_token, preset_label, rr_preset_label,
    };

    #[test]
    fn dlss_preset_accepts_letters_a_to_o_auto_and_numbers_0_to_15() {
        for blank in [None, Some(""), Some("  "), Some("\t")] {
            assert_eq!(parse_preset_token(blank), Ok(NGX_PRESET_M));
        }
        assert_eq!(parse_preset_token(Some("auto")), Ok(NGX_PRESET_DEFAULT));
        assert_eq!(
            parse_preset_token(Some(" DEFAULT ")),
            Ok(NGX_PRESET_DEFAULT)
        );
        assert_eq!(parse_preset_token(Some("E")), Ok(NGX_PRESET_E));
        assert_eq!(parse_preset_token(Some(" k ")), Ok(NGX_PRESET_K));
        assert_eq!(parse_preset_token(Some("L")), Ok(NGX_PRESET_L));
        assert_eq!(parse_preset_token(Some("M")), Ok(NGX_PRESET_M));
        assert_eq!(parse_preset_token(Some("13")), Ok(13));
        assert_eq!(parse_preset_token(Some("0")), Ok(0));
        assert_eq!(parse_preset_token(Some("15")), Ok(15));
        assert_eq!(preset_label(NGX_PRESET_DEFAULT), "Auto");
        assert_eq!(preset_label(NGX_PRESET_M), "M");
        let invalid_cases = [
            ("Z", "Z"),
            (" z ", "z"),
            ("KL", "KL"),
            ("16", "16"),
            ("99", "99"),
            ("-1", "-1"),
            ("1.5", "1.5"),
        ];
        for (bad, echoed) in invalid_cases {
            assert_eq!(parse_preset_token(Some(bad)), Err(echoed), "{bad:?}");
        }
        assert_eq!(parse_preset_token(Some("A")), Ok(1));
    }

    #[test]
    fn dlss_rr_preset_is_independent_and_validates_a_to_f_and_auto() {
        for auto in [None, Some(""), Some("auto"), Some("DEFAULT"), Some("0")] {
            assert_eq!(parse_rr_preset_token(auto), Ok(NGX_RR_PRESET_AUTO));
        }
        assert_eq!(parse_rr_preset_token(Some("C")), Ok(NGX_RR_PRESET_C));
        assert_eq!(parse_rr_preset_token(Some("d")), Ok(NGX_RR_PRESET_D));
        assert_eq!(parse_rr_preset_token(Some("E")), Ok(NGX_RR_PRESET_E));
        assert_eq!(parse_rr_preset_token(Some("F")), Ok(NGX_RR_PRESET_F));
        assert_eq!(parse_rr_preset_token(Some("5")), Ok(NGX_RR_PRESET_E));
        assert_eq!(parse_rr_preset_token(Some("6")), Ok(NGX_RR_PRESET_F));
        assert!(parse_rr_preset_token(Some("G")).is_err());
        assert!(parse_rr_preset_token(Some("M")).is_err());
        assert!(parse_rr_preset_token(Some("7")).is_err());
        assert_eq!(rr_preset_label(NGX_RR_PRESET_AUTO), "Auto (RR2/E)");
        assert_eq!(rr_preset_label(NGX_RR_PRESET_E), "E (Transformer)");
        assert_eq!(rr_preset_label(NGX_RR_PRESET_F), "F (RR2)");
    }
}

#[cfg(test)]
mod dlss_unit_tests {
    use super::{
        DEFAULT_SCALE, DEFAULT_SCALE_F64, MODEL_AUTO, MODEL_CNN, MODEL_TRANSFORMER, NGX_PRESET_E,
        NGX_PRESET_M, effective_preset_for, jitter_phases, resolve_render_size,
    };

    #[test]
    fn default_scale_matches_console_quality_for_series_s_and_series_x() {
        assert_eq!(DEFAULT_SCALE, 2.0f32 / 3.0f32);
        assert_eq!(DEFAULT_SCALE_F64, 2.0f64 / 3.0f64);
        // Series S (1920x1080 output -> 1280x720 internal)
        assert_eq!(
            resolve_render_size(None, f64::from(DEFAULT_SCALE), 1920, 1080),
            (1280, 720)
        );
        assert_eq!(
            resolve_render_size(None, DEFAULT_SCALE_F64, 1920, 1080),
            (1280, 720)
        );
        // Series X (3840x2160 output -> 2560x1440 internal)
        assert_eq!(
            resolve_render_size(None, f64::from(DEFAULT_SCALE), 3840, 2160),
            (2560, 1440)
        );
        assert_eq!(
            resolve_render_size(None, DEFAULT_SCALE_F64, 3840, 2160),
            (2560, 1440)
        );
    }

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

    #[test]
    fn rr_preset_selection_is_independent_from_sr_presets() {
        use super::{
            NGX_RR_PRESET_AUTO, NGX_RR_PRESET_C, NGX_RR_PRESET_D, NGX_RR_PRESET_E, NGX_RR_PRESET_F,
            effective_rr_preset_for,
        };
        assert_eq!(
            effective_rr_preset_for(MODEL_AUTO, NGX_RR_PRESET_AUTO),
            NGX_RR_PRESET_AUTO
        );
        assert_eq!(
            effective_rr_preset_for(MODEL_AUTO, NGX_RR_PRESET_D),
            NGX_RR_PRESET_D
        );
        assert_eq!(
            effective_rr_preset_for(MODEL_AUTO, NGX_RR_PRESET_F),
            NGX_RR_PRESET_F
        );
        assert_eq!(
            effective_rr_preset_for(MODEL_CNN, NGX_RR_PRESET_F),
            NGX_RR_PRESET_C
        );
        assert_eq!(
            effective_rr_preset_for(MODEL_TRANSFORMER, NGX_RR_PRESET_AUTO),
            NGX_RR_PRESET_E
        );
    }

    #[test]
    fn camera_params_seqlock_publishes_and_reads_exact_snapshot_lock_free() {
        use super::{
            CameraFrameParams, latest_camera_params, publish_camera_frame_from_dispatch,
            publish_camera_params, sanitize_delta_ms, sanitize_jitter, sanitize_mv_scale,
            sanitize_pre_exposure,
        };

        let sample = CameraFrameParams {
            fov_y_rad: std::f32::consts::FRAC_PI_3,
            aspect: 16.0 / 9.0,
            near_plane: 0.15,
            far_plane: 10_000.0,
            jitter_x: 0.25,
            jitter_y: -0.125,
            render_w: 1712,
            render_h: 960,
            output_w: 2560,
            output_h: 1440,
            depth_inverted: true,
            frame_seq: 77,
            world_to_view: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, -20.0, 30.0, 1.0,
            ],
            view_to_clip: [
                0.97, 0.0, 0.0, 0.0, 0.0, 1.73, 0.0, 0.0, 0.0, 0.0, 0.0001, -1.0, 0.0, 0.0, 0.15,
                0.0,
            ],
        };
        publish_camera_params(sample);
        assert_eq!(latest_camera_params(), Some(sample));

        // Dispatch helper builds fallback projection when no title camera hook is installed
        // and rejects invalid/non-finite frustum inputs without clobbering the last valid snapshot.
        publish_camera_frame_from_dispatch(
            [1280, 720],
            [2560, 1440],
            [10_000.0, 0.2],
            1.1,
            [0.125, -0.25],
            true,
            None,
        );
        let published = latest_camera_params().expect("camera params published");
        assert_eq!(published.render_w, 1280);
        assert_eq!(published.output_w, 2560);
        assert!((published.near_plane - 0.2).abs() < 1e-6);
        assert!((published.far_plane - 10_000.0).abs() < 1e-3);
        assert!((published.aspect - (2560.0 / 1440.0)).abs() < 1e-5);
        assert!(published.depth_inverted);
        assert_eq!(published.view_to_clip[11], -1.0);

        let before_bad = published;
        publish_camera_frame_from_dispatch(
            [1280, 720],
            [2560, 1440],
            [0.0, 0.0],
            f32::NAN,
            [0.0, 0.0],
            true,
            None,
        );
        assert_eq!(latest_camera_params(), Some(before_bad));

        assert!((sanitize_delta_ms(0.0) - 16.666_666).abs() < 1e-4);
        assert!((sanitize_delta_ms(f32::NAN) - 16.666_666).abs() < 1e-4);
        assert_eq!(sanitize_pre_exposure(0.0), 1.0);
        assert_eq!(sanitize_pre_exposure(-2.0), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::NAN), 1.0);
        assert_eq!(sanitize_mv_scale([0.0, f32::INFINITY]), [1.0, 1.0]);
        assert_eq!(sanitize_jitter([f32::NAN, 0.5]), [0.0, 0.5]);
    }

    #[test]
    fn ngx_search_paths_auto_probe_dlss_subdir_before_exe_dir() {
        use std::path::Path;
        let exe_dir = Path::new(r"C:\Games\PegasusVI\bin");
        let auto = super::build_ngx_search_paths(None, Some(exe_dir));
        assert_eq!(
            auto,
            vec![
                r"C:\Games\PegasusVI\bin\dlss".to_owned(),
                r"C:\Games\PegasusVI\bin".to_owned(),
            ]
        );
        let explicit = super::build_ngx_search_paths(Some(r"D:\CustomDLSS"), Some(exe_dir));
        assert_eq!(
            explicit,
            vec![
                r"D:\CustomDLSS".to_owned(),
                r"C:\Games\PegasusVI\bin".to_owned(),
            ]
        );
        let dedup = super::build_ngx_search_paths(Some(r"c:\games\pegasusvi\bin"), Some(exe_dir));
        assert_eq!(dedup.len(), 1);
    }

    #[test]
    fn publish_camera_params_feeds_latewarp_fov_and_aspect() {
        let (orig_fov, orig_aspect) = crate::latewarp::cached_camera_projection();
        let target_fov = 72.5_f32.to_radians();
        let target_aspect = 3440.0_f32 / 1440.0;
        let sample = super::CameraFrameParams {
            fov_y_rad: target_fov,
            aspect: target_aspect,
            near_plane: 0.15,
            far_plane: 12_000.0,
            jitter_x: 0.0,
            jitter_y: 0.0,
            render_w: 2293,
            render_h: 960,
            output_w: 3440,
            output_h: 1440,
            depth_inverted: true,
            frame_seq: 901,
            world_to_view: super::IDENTITY_MAT4,
            view_to_clip: super::IDENTITY_MAT4,
        };
        super::publish_camera_params(sample);
        let (lw_fov, lw_aspect) = crate::latewarp::cached_camera_projection();
        assert!(
            (lw_fov - target_fov).abs() < 1e-6,
            "expected latewarp fov {target_fov}, got {lw_fov}"
        );
        assert!(
            (lw_aspect - target_aspect).abs() < 1e-6,
            "expected latewarp aspect {target_aspect}, got {lw_aspect}"
        );
        crate::latewarp::update_camera_fov(orig_fov, orig_aspect);
    }

    #[test]
    fn native_ffx_passthrough_routes_own_backend_to_original_xbox_exports() {
        use std::ffi::c_void;
        use std::sync::atomic::{AtomicU32, Ordering};

        static CALLS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
        static SENTINEL_CTX: AtomicU32 = AtomicU32::new(0x5150_FF01);

        unsafe extern "system" fn mock_create(
            out_ctx: *mut *mut c_void,
            _desc: *const u8,
            _alloc: *const c_void,
        ) -> u32 {
            CALLS[0].fetch_add(1, Ordering::Relaxed);
            // SAFETY: Test passes a valid non-null output slot.
            unsafe { out_ctx.write((&raw const SENTINEL_CTX).cast_mut().cast()) };
            super::FFX_OK_RC
        }
        unsafe extern "system" fn mock_destroy(
            ctx_slot: *mut *mut c_void,
            _alloc: *const c_void,
        ) -> u32 {
            CALLS[1].fetch_add(1, Ordering::Relaxed);
            // SAFETY: Test passes a valid non-null slot.
            unsafe { ctx_slot.write(std::ptr::null_mut()) };
            super::FFX_OK_RC
        }
        unsafe extern "system" fn mock_dispatch(
            _ctx_slot: *mut *mut c_void,
            _desc: *const u8,
        ) -> u32 {
            CALLS[2].fetch_add(1, Ordering::Relaxed);
            super::FFX_OK_RC
        }
        unsafe extern "system" fn mock_query(_ctx_slot: *mut *mut c_void, _desc: *mut u8) -> u32 {
            CALLS[3].fetch_add(1, Ordering::Relaxed);
            super::FFX_OK_RC
        }

        let prev_create = super::NATIVE_FFX_CREATE.load(Ordering::Acquire);
        let prev_destroy = super::NATIVE_FFX_DESTROY.load(Ordering::Acquire);
        let prev_dispatch = super::NATIVE_FFX_DISPATCH.load(Ordering::Acquire);
        let prev_query = super::NATIVE_FFX_QUERY.load(Ordering::Acquire);
        let prev_wanted = super::WANTED_BACKEND.load(Ordering::Relaxed);
        let prev_active_ready = super::ACTIVE_READY.load(Ordering::Acquire);
        let prev_active_backend = super::ACTIVE_BACKEND.load(Ordering::Relaxed);

        super::register_native_ffx_import("ffxCreateContext", mock_create as *const () as usize);
        super::register_native_ffx_import("ffxDestroyContext", mock_destroy as *const () as usize);
        super::register_native_ffx_import("ffxDispatch", mock_dispatch as *const () as usize);
        super::register_native_ffx_import("ffxQuery", mock_query as *const () as usize);
        super::WANTED_BACKEND.store(super::OWN, Ordering::Relaxed);
        super::ACTIVE_BACKEND.store(super::OWN, Ordering::Relaxed);
        super::ACTIVE_READY.store(true, Ordering::Release);

        let mut ctx: *mut c_void = std::ptr::null_mut();
        let mut create_desc = [0u8; 64];
        create_desc[0..8].copy_from_slice(&super::FFX_TAG_CREATE.to_le_bytes());
        assert_eq!(
            super::create_context(&mut ctx, create_desc.as_ptr(), std::ptr::null()),
            super::FFX_OK_RC
        );
        assert_eq!(ctx, (&raw const SENTINEL_CTX).cast_mut().cast());
        assert!(super::is_native_ffx_context(ctx));

        let mut query_desc = [0u8; 64];
        query_desc[0..8].copy_from_slice(&super::FFX_TAG_QUERY_PHASES.to_le_bytes());
        assert_eq!(
            super::query(&mut ctx, query_desc.as_mut_ptr()),
            super::FFX_OK_RC
        );
        assert_eq!(
            super::query(std::ptr::null_mut(), query_desc.as_mut_ptr()),
            super::FFX_OK_RC
        );

        let mut dispatch_desc = [0u8; 0x1B8];
        dispatch_desc[0..8].copy_from_slice(&super::FFX_TAG_DISPATCH.to_le_bytes());
        dispatch_desc[0x178..0x17C].copy_from_slice(&1280u32.to_le_bytes());
        dispatch_desc[0x17C..0x180].copy_from_slice(&720u32.to_le_bytes());
        dispatch_desc[0x180..0x184].copy_from_slice(&1920u32.to_le_bytes());
        dispatch_desc[0x184..0x188].copy_from_slice(&1080u32.to_le_bytes());
        assert_eq!(
            super::dispatch(&mut ctx, dispatch_desc.as_ptr()),
            super::FFX_OK_RC
        );
        assert_eq!(super::last_sizes(), [1280, 720, 1920, 1080]);

        assert_eq!(
            super::destroy_context(&mut ctx, std::ptr::null()),
            super::FFX_OK_RC
        );
        assert!(ctx.is_null());
        assert_eq!(CALLS[0].load(Ordering::Relaxed), 1);
        assert_eq!(CALLS[1].load(Ordering::Relaxed), 1);
        assert_eq!(CALLS[2].load(Ordering::Relaxed), 1);
        assert_eq!(CALLS[3].load(Ordering::Relaxed), 2);

        super::NATIVE_FFX_CREATE.store(prev_create, Ordering::Release);
        super::NATIVE_FFX_DESTROY.store(prev_destroy, Ordering::Release);
        super::NATIVE_FFX_DISPATCH.store(prev_dispatch, Ordering::Release);
        super::NATIVE_FFX_QUERY.store(prev_query, Ordering::Release);
        super::WANTED_BACKEND.store(prev_wanted, Ordering::Relaxed);
        super::ACTIVE_BACKEND.store(prev_active_backend, Ordering::Relaxed);
        super::ACTIVE_READY.store(prev_active_ready, Ordering::Release);
    }

    #[test]
    fn ngx_eval_guard_allows_concurrent_sr_and_fg_evaluations() {
        // Two independent per-frame EvaluateFeature callers (DLSS-SR/RR on subrender 0xF and
        // DLSS-G on MainRender present) must acquire shared read guards concurrently without
        // deadlocking or serializing against each other, while lifecycle `ngx_guard()` remains
        // mutually exclusive.
        let g1 = super::ngx_eval_guard();
        let g2 = super::ngx_eval_guard();
        assert!(super::NGX_CALL_LOCK.try_write().is_err());
        drop(g1);
        drop(g2);
        let w = super::ngx_guard();
        assert!(super::NGX_CALL_LOCK.try_read().is_err());
        drop(w);
    }
}
