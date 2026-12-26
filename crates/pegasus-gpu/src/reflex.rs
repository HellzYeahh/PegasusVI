//! PegasusVI NVIDIA Reflex Low Latency & Boost integration via NVAPI (`nvapi64.dll`).
//!
//! Tracks RAGE's 3-stage frame pipeline (`Update -> Render -> Submit -> Present`)
//! to emit monotonic simulation, submit, and present latency markers.
//!
//! **Anti-Starvation Physics:** When `perf_flags::opt_reflex_no_starve()`
//! is enabled (default), both `ReflexMode::On` (`reflex = default`) and `ReflexMode::Boost`
//! configure NVAPI with `(low_latency=false, boost=want_boost, use_markers=false)` and skip
//! `NvAPI_D3D_Sleep()` on `title-main` (whether Frame Generation is active or off). This
//! prevents `nvwgf2umx.dll` from starving RAGE's 3-stage pipeline by `~8–15 ms/frame` and
//! strictly avoids the NVIDIA `30.33 ms` 30 Hz `Present()` watchdog trap (which triggers if
//! `low_latency=true` is armed without `NvAPI_D3D_Sleep()`), while `Boost` keeps GPU boost
//! clocks active (with automatic fallback to `(true, true, true)` if a driver refuses
//! boost-only). Explicit `PEGASUS_OPT_REFLEX_NO_STARVE=0` restores full driver tick sleep.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{self, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::dlssfg::xess::latency as xell;
use windows::core::Interface;
use windows_sys::Win32::System::LibraryLoader as loader;

const NVAPI_ID_INITIALIZE: u32 = 0x0150_E828;
const NVAPI_ID_SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const NVAPI_ID_SLEEP: u32 = 0x852C_D1D2;
const NVAPI_ID_SET_LATENCY_MARKER: u32 = 0xD998_4C05;

#[repr(C)]
struct NvSleepModeParamsV1 {
    version: u32,
    enable_low_latency: u8,
    enable_boost: u8,
    min_interval_us: u32,
    enable_markers: u8,
    enable_min_queue: u8,
    pad: [u8; 30],
}

#[repr(C)]
struct NvLatencyMarkerParamsV1 {
    version: u32,
    frame_id: u64,
    marker_type: u32,
    pad_u64: u64,
    pad_tail: [u8; 56],
}

const _NVAPI_ABI: () = {
    assert!(std::mem::size_of::<NvSleepModeParamsV1>() == 44);
    assert!(std::mem::size_of::<NvLatencyMarkerParamsV1>() == 88);
};

const fn nvapi_struct_ver<T>() -> u32 {
    (std::mem::size_of::<T>() as u32) | (1u32 << 16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)] // NV_LATENCY_MARKER_TYPE (nvapi.h)
enum LatencyMarker {
    SimStart = 0,
    SimEnd = 1,
    RenderSubmitStart = 2,
    RenderSubmitEnd = 3,
    FramePresentStart = 4,
    FramePresentEnd = 5,
    // 6 = INPUT_SAMPLE, 7 = TRIGGER_FLASH, 8 = PC_LATENCY_PING
    OutOfBandRenderSubmitStart = 9,
    OutOfBandRenderSubmitEnd = 10,
    OutOfBandPresentStart = 11,
    OutOfBandPresentEnd = 12,
}

type FnNvInit = unsafe extern "C" fn() -> i32;
type FnNvSetSleepMode = unsafe extern "C" fn(*mut c_void, *mut NvSleepModeParamsV1) -> i32;
type FnNvSleep = unsafe extern "C" fn(*mut c_void) -> i32;
type FnNvSetMarker = unsafe extern "C" fn(*mut c_void, *mut NvLatencyMarkerParamsV1) -> i32;

struct NvapiReflex {
    device_raw: usize,
    set_sleep_mode: FnNvSetSleepMode,
    sleep: FnNvSleep,
    set_marker: FnNvSetMarker,
}

/// Requested NVIDIA Reflex operating mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)] // atomic representation
pub enum ReflexMode {
    // NVIDIA Reflex low-latency setting
    Off = 0u8,
    On = 1u8,
    Boost = 2u8,
}

const UNAPPLIED_MODE: u8 = u8::MAX;

static APPLY_LOCK: Mutex<()> = Mutex::new(());
static XELL_RESERVED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static NVAPI_CELL: OnceLock<Result<NvapiReflex, String>> = OnceLock::new();
static REQUESTED_MODE: atomic::AtomicU8 = atomic::AtomicU8::new(ReflexMode::On as u8);
static APPLIED_MODE: atomic::AtomicU8 = atomic::AtomicU8::new(UNAPPLIED_MODE);
static APPLIED_FG_ACTIVE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static FG_ACTIVE: atomic::AtomicBool = atomic::AtomicBool::new(false);
static DRIVER_ACCEPTED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static TICK_SLEEP_ENABLED: atomic::AtomicBool = atomic::AtomicBool::new(false);

/// Resolved NVAPI Reflex sleep-mode parameters `(low_latency, boost, use_markers)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReflexSleepPolicy {
    pub(crate) low_latency: bool,
    pub(crate) boost: bool,
    pub(crate) use_markers: bool,
}

/// Pure parameter resolver for `NvAPI_D3D_SetSleepMode`: returns `(low_latency, boost, use_markers)`.
///
/// - `Off`: disables all NVAPI low-latency sleep and boost clocks.
/// - `On` / `Boost` with `no_starve = true` (default `PEGASUS_OPT_REFLEX_NO_STARVE=1`,
///   both `fg_active = false` and `fg_active = true`): selects `(false, want_boost, false)`
///   so `NvAPI_D3D_Sleep()` never stalls `title-main` across RAGE's 3-stage pipeline (avoiding
///   the `~8–15 ms/frame` inter-frame sleep gap on both FG-off and Multi-FG paths) while
///   strictly preserving NVIDIA's safety invariant (never setting `low_latency=true` without
///   `NvAPI_D3D_Sleep()`, which otherwise trips `nvwgf2umx.dll`'s 30 Hz `Present()` watchdog).
///   PegasusVI's unified DXGI waitable swapchain + per-frame GPU fence pacer already bounds
///   queue depth without driver tick starvation.
/// - `On` / `Boost` with `no_starve = false` (`PEGASUS_OPT_REFLEX_NO_STARVE=0`): enables full
///   driver low-latency tick sleep + markers (`(true, want_boost, true)`).
#[inline]
pub(crate) fn select_sleep_policy(
    requested: u8,
    no_starve: bool,
    fg_active: bool,
) -> ReflexSleepPolicy {
    let _ = fg_active;
    if requested == ReflexMode::Off as u8 {
        return ReflexSleepPolicy {
            low_latency: false,
            boost: false,
            use_markers: false,
        };
    }
    let want_boost = requested == ReflexMode::Boost as u8;
    if no_starve {
        ReflexSleepPolicy {
            low_latency: false,
            boost: want_boost,
            use_markers: false,
        }
    } else {
        ReflexSleepPolicy {
            low_latency: true,
            boost: want_boost,
            use_markers: true,
        }
    }
}

/// Updates live Frame Generation active state so Reflex transitions stay coherent with FG.
pub(crate) fn set_fg_active(active: bool) {
    FG_ACTIVE.store(active, Ordering::Release);
}

/// Returns whether NVAPI Reflex tick sleep & latency markers are currently active.
#[inline]
pub(crate) fn tick_sleep_active() -> bool {
    TICK_SLEEP_ENABLED.load(Ordering::Relaxed)
}

/// Clears transient per-frame marker queues when Reflex sleep toggles on/off or FG switches,
/// ensuring latency markers never pair mismatched frame IDs across transitions.
fn reset_marker_pipeline() {
    ACTIVE_TICK_FRAME.store(0, Ordering::Relaxed);
    LAST_FLIPPED_FRAME.store(0, Ordering::Relaxed);
    STAGED_BUILT_FRAME.store(0, Ordering::Relaxed);
    LAST_PRESENT_FRAME.store(0, Ordering::Relaxed);
    let mut q = lock_queue();
    q.queued.clear();
    q.in_flight = None;
}

/// Updates the desired Reflex mode from any thread (applied on the next pipeline event).
pub fn request_mode(mode: ReflexMode) {
    REQUESTED_MODE.store(mode as u8, Ordering::Relaxed);
}

/// Serialize handoff with driver mode changes. Keep the user's request for
/// restoration by the first pipeline event after the XeLL context is gone.
pub(crate) fn reserve_xell() -> Result<(), String> {
    let _guard = APPLY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if XELL_RESERVED.load(Ordering::Acquire) {
        return Err("previous XeLL session still in use".into());
    }
    if let Some(Ok(nv)) = NVAPI_CELL.get()
        && DRIVER_ACCEPTED.load(Ordering::Relaxed)
    {
        let mut off = NvSleepModeParamsV1 {
            version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
            enable_low_latency: 0,
            enable_boost: 0,
            min_interval_us: 0,
            enable_markers: 0,
            enable_min_queue: 0,
            pad: [0; 30],
        };
        // SAFETY: same driver and device as the accepted mode.
        let rc = unsafe { (nv.set_sleep_mode)(nv.device_raw as *mut c_void, &mut off) };
        if rc != 0 {
            return Err(format!("cannot disable Reflex ({rc})"));
        }
    }
    XELL_RESERVED.store(true, Ordering::Release);
    TICK_SLEEP_ENABLED.store(false, Ordering::Release);
    DRIVER_ACCEPTED.store(false, Ordering::Relaxed);
    APPLIED_MODE.store(UNAPPLIED_MODE, Ordering::Relaxed);
    reset_marker_pipeline();
    Ok(())
}

pub(crate) fn release_xell() {
    XELL_RESERVED.store(false, Ordering::Release);
}

/// Formats localized Reflex runtime status for the settings overlay.
pub fn status_text() -> String {
    if XELL_RESERVED.load(Ordering::Acquire) {
        return pegasus_core::i18n::format("status.not_there", &[&"XeLL"]);
    }
    let want = REQUESTED_MODE.load(Ordering::Relaxed);
    if APPLIED_MODE.load(Ordering::Relaxed) != want {
        return pegasus_core::i18n::text("status.reflex_next_frame").to_owned();
    }
    if want == ReflexMode::Off as u8 {
        return String::new();
    }
    if let Some(Err(reason)) = NVAPI_CELL.get() {
        return pegasus_core::i18n::format("status.not_there", &[reason]);
    }
    if !DRIVER_ACCEPTED.load(Ordering::Relaxed) {
        return pegasus_core::i18n::text("status.reflex_refused").to_owned();
    }
    String::new()
}

fn active_sleep_api() -> Option<&'static NvapiReflex> {
    if XELL_RESERVED.load(Ordering::Acquire) {
        return None;
    }
    let want = REQUESTED_MODE.load(Ordering::Relaxed);
    let fg_now = FG_ACTIVE.load(Ordering::Acquire);
    if APPLIED_MODE.load(Ordering::Relaxed) != want
        || APPLIED_FG_ACTIVE.load(Ordering::Relaxed) != fg_now
    {
        apply_mode_change(want, fg_now);
    }
    if TICK_SLEEP_ENABLED.load(Ordering::Relaxed) {
        NVAPI_CELL.get()?.as_ref().ok()
    } else {
        None
    }
}

/// Retry boost with low latency and markers when the driver rejects boost alone.
/// Keep the requested low-latency flag independent of any driver writes to params.
fn set_sleep_policy(
    params: &mut NvSleepModeParamsV1,
    enabled: bool,
    mut apply: impl FnMut(&mut NvSleepModeParamsV1) -> i32,
) -> (i32, bool) {
    let low_latency = params.enable_low_latency != 0;
    let can_retry = enabled && params.enable_boost != 0 && !low_latency;
    let status = apply(params);
    if status == 0 || !can_retry {
        return (status, low_latency);
    }
    params.enable_low_latency = 1;
    params.enable_markers = 1;
    (apply(params), true)
}

#[cold] // infrequent mode transition
fn apply_mode_change(want: u8, fg_now: bool) {
    let _guard = APPLY_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if XELL_RESERVED.load(Ordering::Acquire) {
        return;
    }
    if APPLIED_MODE.load(Ordering::Relaxed) == want
        && APPLIED_FG_ACTIVE.load(Ordering::Relaxed) == fg_now
    {
        return;
    }

    let enabled = want != ReflexMode::Off as u8;
    let nvapi_res = if enabled {
        Some(NVAPI_CELL.get_or_init(init_nvapi))
    } else {
        NVAPI_CELL.get()
    };

    let (accepted, sleep_on) = match nvapi_res {
        None => (false, false),
        Some(Err(err)) => {
            if enabled {
                tracing::info!(reason = %err, "pegasus reflex unavailable");
            }
            (false, false)
        }
        Some(Ok(nv)) => {
            let no_starve = crate::perf_flags::opt_reflex_no_starve();
            let policy = select_sleep_policy(want, no_starve, fg_now);
            let boost_on = policy.boost;
            let markers = policy.use_markers;
            let mut params = NvSleepModeParamsV1 {
                version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
                enable_low_latency: u8::from(policy.low_latency),
                enable_boost: u8::from(boost_on),
                min_interval_us: 0,
                enable_markers: u8::from(markers),
                enable_min_queue: 0,
                pad: [0; 30],
            };
            let (status, low_lat) = set_sleep_policy(&mut params, enabled, |params| {
                // SAFETY: valid D3D12 device pointer and versioned V1 params struct.
                unsafe { (nv.set_sleep_mode)(nv.device_raw as *mut c_void, params) }
            });
            match status {
                0 if enabled && !low_lat && boost_on => {
                    tracing::info!(
                        boost_clocks = boost_on,
                        fg_active = fg_now,
                        "pegasus reflex: Boost mode active without title-main sleep (starvation-free RAGE 3-stage pipeline + GPU fence pacer); set PEGASUS_OPT_REFLEX_NO_STARVE=0 to restore driver tick sleep"
                    );
                    (true, false)
                }
                0 if enabled && !low_lat => {
                    tracing::info!(
                        boost_clocks = boost_on,
                        fg_active = fg_now,
                        "pegasus reflex: title-main tick sleep bypassed (PEGASUS_OPT_REFLEX_NO_STARVE=1 prevents RAGE 3-stage Reflex starvation); set PEGASUS_OPT_REFLEX_NO_STARVE=0 to restore driver tick sleep"
                    );
                    (true, false)
                }
                0 if enabled => {
                    tracing::info!(
                        boost = boost_on,
                        fg_active = fg_now,
                        "pegasus reflex: low-latency tick sleep & markers active"
                    );
                    (true, true)
                }
                0 => {
                    tracing::info!("pegasus reflex: disabled");
                    (false, false)
                }
                _ => {
                    tracing::warn!(
                        status,
                        "pegasus reflex: NvAPI_D3D_SetSleepMode rejected mode (status -3: the driver has none)"
                    );
                    (false, false)
                }
            }
        }
    };

    let prev_sleep = TICK_SLEEP_ENABLED.swap(sleep_on, Ordering::AcqRel);
    if prev_sleep != sleep_on || APPLIED_FG_ACTIVE.load(Ordering::Relaxed) != fg_now {
        reset_marker_pipeline();
    }
    DRIVER_ACCEPTED.store(accepted, Ordering::Relaxed);
    APPLIED_FG_ACTIVE.store(fg_now, Ordering::Relaxed);
    APPLIED_MODE.store(want, Ordering::Relaxed);
}

fn init_nvapi() -> Result<NvapiReflex, String> {
    let host = crate::host::host().ok_or_else(|| String::from("host D3D12 device missing"))?;
    let dll_w: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
    // SAFETY: NUL-terminated UTF-16 DLL name.
    let hmod = unsafe { loader::LoadLibraryW(dll_w.as_ptr()) };
    if hmod.is_null() {
        return Err(String::from("nvapi64.dll not found (non-NVIDIA driver)"));
    }
    // SAFETY: loaded NVAPI module and NUL-terminated ASCII export name.
    let qi_sym = unsafe { loader::GetProcAddress(hmod, c"nvapi_QueryInterface".as_ptr().cast()) }
        .ok_or_else(|| String::from("nvapi64.dll missing nvapi_QueryInterface"))?;
    // SAFETY: NVAPI query-interface entry point signature.
    let query_iface: unsafe extern "C" fn(u32) -> *mut c_void =
        unsafe { std::mem::transmute(qi_sym) };
    let lookup = |id: u32, label: &str| -> Result<*mut c_void, String> {
        // SAFETY: querying NVAPI function pointer by documented numeric ID.
        let ptr = unsafe { query_iface(id) };
        if ptr.is_null() {
            Err(format!("NVAPI missing {label}"))
        } else {
            Ok(ptr)
        }
    };

    // SAFETY: queried pointers correspond to the documented NVAPI D3D Reflex entry points.
    // Looked up in this order; the first one missing ends the load.
    let init_at = lookup(NVAPI_ID_INITIALIZE, "NvAPI_Initialize")?;
    let sleep_mode_at = lookup(NVAPI_ID_SET_SLEEP_MODE, "NvAPI_D3D_SetSleepMode")?;
    let sleep_at = lookup(NVAPI_ID_SLEEP, "NvAPI_D3D_Sleep")?;
    let marker_at = lookup(NVAPI_ID_SET_LATENCY_MARKER, "NvAPI_D3D_SetLatencyMarker")?;
    let (fn_init, set_sleep_mode, sleep, set_marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, FnNvInit>(init_at),
            std::mem::transmute::<*mut c_void, FnNvSetSleepMode>(sleep_mode_at),
            std::mem::transmute::<*mut c_void, FnNvSleep>(sleep_at),
            std::mem::transmute::<*mut c_void, FnNvSetMarker>(marker_at),
        )
    };
    // SAFETY: zero-argument NVAPI global initialization.
    let init_rc = unsafe { fn_init() };
    if init_rc != 0 {
        return Err(format!("NvAPI_Initialize failed with status {init_rc}"));
    }
    Ok(NvapiReflex {
        device_raw: host.device.as_raw() as usize,
        set_sleep_mode,
        sleep,
        set_marker,
    })
}

static FRAME_SEQ: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static ACTIVE_TICK_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_FLIPPED_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAGED_BUILT_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_PRESENT_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);

#[inline]
fn next_frame_id() -> u64 {
    FRAME_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

type TrackedFrame = (u64, bool);

#[derive(Default)]
struct SubmitQueue {
    queued: VecDeque<TrackedFrame>,
    in_flight: Option<TrackedFrame>,
}

const MAX_QUEUED_FRAMES: usize = 4;

fn lock_queue() -> std::sync::MutexGuard<'static, SubmitQueue> {
    static QUEUE: OnceLock<Mutex<SubmitQueue>> = OnceLock::new();
    QUEUE
        .get_or_init(|| Mutex::new(SubmitQueue::default()))
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

static STAT_SLEEPS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_SLEEP_US: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_MAX_SLEEP_US: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_TICKED_PRESENTS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_SYNTH_PRESENTS: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_DROPPED_BUILT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_DROPPED_POSTED: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAT_ERRORS: atomic::AtomicU64 = atomic::AtomicU64::new(0);

fn emit_marker(nv: &NvapiReflex, frame_id: u64, kind: LatencyMarker) {
    let mut pkt = NvLatencyMarkerParamsV1 {
        version: nvapi_struct_ver::<NvLatencyMarkerParamsV1>(),
        frame_id,
        marker_type: kind as u32,
        pad_u64: 0,
        pad_tail: [0; 56],
    };
    // SAFETY: live device handle and valid V1 marker struct.
    if unsafe { (nv.set_marker)(nv.device_raw as *mut c_void, &mut pkt) } != 0 {
        STAT_ERRORS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Invoked at the start of a RAGE update tick: performs `NvAPI_D3D_Sleep` (only when
/// low-latency sleep is enabled) and marks `SIMULATION_START`.
pub fn sim_tick_begin() {
    if xell::active() {
        xell::sim_begin();
        crate::hud_telemetry::note_sim_begin();
        return;
    }
    // Pace CPU simulation cleanly when Multi-FG (2x-6x) is active and Reflex counts
    // generated frames; strictly a single-atomic NO-OP when FG is off.
    let _ = crate::fg_lead::pace_sim_tick();
    if let Some(nv) = active_sleep_api() {
        {
            let _zone = pegasus_tracy::zone!("pegasus reflex sleep");
            let t0 = Instant::now();
            // SAFETY: live D3D12 device pointer.
            if unsafe { (nv.sleep)(nv.device_raw as *mut c_void) } != 0 {
                STAT_ERRORS.fetch_add(1, Ordering::Relaxed);
            }
            let us = t0.elapsed().as_micros() as u64;
            STAT_SLEEPS.fetch_add(1, Ordering::Relaxed);
            STAT_SLEEP_US.fetch_add(us, Ordering::Relaxed);
            STAT_MAX_SLEEP_US.fetch_max(us, Ordering::Relaxed);
        }
        let fid = next_frame_id();
        let prev = ACTIVE_TICK_FRAME.swap(fid, Ordering::Relaxed);
        if prev != 0 {
            emit_marker(nv, prev, LatencyMarker::SimEnd);
        }
        emit_marker(nv, fid, LatencyMarker::SimStart);
    }
    crate::hud_telemetry::note_sim_begin();
}

/// Invoked when a RAGE update tick completes: marks `SIMULATION_END`.
pub fn sim_tick_end() {
    crate::hud_telemetry::note_sim_end();
    if xell::active() {
        xell::sim_end();
        return;
    }
    let fid = ACTIVE_TICK_FRAME.swap(0, Ordering::Relaxed);
    if fid != 0
        && let Some(nv) = active_sleep_api()
    {
        emit_marker(nv, fid, LatencyMarker::SimEnd);
    }
}

/// Invoked when the update thread flips frame heaps to hand a frame to the render thread.
pub fn render_submitted() {
    if xell::active() {
        xell::flip();
        return;
    }
    let fid = ACTIVE_TICK_FRAME.load(Ordering::Relaxed);
    if fid != 0
        && LAST_FLIPPED_FRAME.swap(fid, Ordering::Relaxed) != fid
        && STAGED_BUILT_FRAME.swap(fid, Ordering::Relaxed) != 0
    {
        STAT_DROPPED_BUILT.fetch_add(1, Ordering::Relaxed);
    }
}

/// Invoked when the render thread posts a frame token to the submit thread.
pub fn frame_posted(existing_token: u64) {
    if xell::active() {
        xell::post(existing_token);
        return;
    }
    let built = STAGED_BUILT_FRAME.swap(0, Ordering::Relaxed);
    if existing_token != 0 {
        if built != 0 {
            STAT_DROPPED_BUILT.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    if !TICK_SLEEP_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let item = if built != 0 {
        (built, true)
    } else {
        (next_frame_id(), false)
    };
    let mut q = lock_queue();
    q.queued.push_back(item);
    while q.queued.len() > MAX_QUEUED_FRAMES {
        q.queued.pop_front();
        STAT_DROPPED_POSTED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Invoked at the origin event on the submit thread: marks `RENDERSUBMIT_START`.
pub(crate) use on_submit_start as submit_begin;

pub(crate) fn on_submit_start() {
    if xell::active() {
        xell::submit();
        return;
    }
    let Some(nv) = active_sleep_api() else { return };
    let (prev_fid, fid) = {
        let mut q = lock_queue();
        let item = q
            .queued
            .pop_front()
            .unwrap_or_else(|| (next_frame_id(), false));
        let displaced = q.in_flight.replace(item).map(|(id, _)| id);
        (displaced, item.0)
    };
    if let Some(prev) = prev_fid {
        emit_marker(nv, prev, LatencyMarker::RenderSubmitEnd);
    }
    emit_marker(nv, fid, LatencyMarker::RenderSubmitStart);
}

/// Invoked immediately prior to Present: marks `RENDERSUBMIT_END` and `PRESENT_START`.
pub(crate) use on_present_start as present_begin;

pub(crate) fn on_present_start() -> u64 {
    let Some(nv) = active_sleep_api() else {
        return 0;
    };
    let (fid, from_tick) = lock_queue()
        .in_flight
        .take()
        .unwrap_or_else(|| (next_frame_id(), false));
    if from_tick {
        STAT_TICKED_PRESENTS.fetch_add(1, Ordering::Relaxed);
    } else {
        STAT_SYNTH_PRESENTS.fetch_add(1, Ordering::Relaxed);
    }
    LAST_PRESENT_FRAME.store(fid, Ordering::Relaxed);
    emit_marker(nv, fid, LatencyMarker::RenderSubmitEnd);
    emit_marker(nv, fid, LatencyMarker::FramePresentStart);
    fid
}

/// Invoked right after Present completes: marks `PRESENT_END`.
pub(crate) fn present_end(frame_id: u64) {
    if frame_id != 0
        && let Some(nv) = active_sleep_api()
    {
        emit_marker(nv, frame_id, LatencyMarker::FramePresentEnd);
    }
}

/// Returns the active Reflex frame ID for the current real Present (`0` when Reflex
/// tick-sleep markers are inactive), used by Multi-FG's async pacer thread to tag
/// out-of-band render submits and presents cleanly without Reflex stalls.
#[inline]
pub(crate) fn current_present_frame_id() -> u64 {
    if !TICK_SLEEP_ENABLED.load(Ordering::Relaxed) {
        return 0;
    }
    LAST_PRESENT_FRAME.load(Ordering::Relaxed)
}

#[inline]
fn emit_oob_marker(frame_id: u64, kind: LatencyMarker) {
    if frame_id == 0 || !TICK_SLEEP_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    if let Some(nv) = active_sleep_api() {
        emit_marker(nv, frame_id, kind);
    }
}

/// Marks `OUT_OF_BAND_RENDERSUBMIT_START` for an async Multi-FG pacer blit submission.
#[inline]
pub(crate) fn out_of_band_render_submit_begin(frame_id: u64) {
    emit_oob_marker(frame_id, LatencyMarker::OutOfBandRenderSubmitStart);
}

/// Marks `OUT_OF_BAND_RENDERSUBMIT_END` for an async Multi-FG pacer blit submission.
#[inline]
pub(crate) fn out_of_band_render_submit_end(frame_id: u64) {
    emit_oob_marker(frame_id, LatencyMarker::OutOfBandRenderSubmitEnd);
}

/// Marks `OUT_OF_BAND_PRESENT_START` immediately before an async Multi-FG pacer `Present()`.
#[inline]
pub(crate) fn out_of_band_present_begin(frame_id: u64) {
    emit_oob_marker(frame_id, LatencyMarker::OutOfBandPresentStart);
}

/// Marks `OUT_OF_BAND_PRESENT_END` immediately after an async Multi-FG pacer `Present()`.
#[inline]
pub(crate) fn out_of_band_present_end(frame_id: u64) {
    emit_oob_marker(frame_id, LatencyMarker::OutOfBandPresentEnd);
}

/// Emits periodic Reflex sleep and marker telemetry when tick sleep is active.
pub(crate) use emit_telemetry_line as line;

pub(crate) fn emit_telemetry_line() {
    if !TICK_SLEEP_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let sleep_cnt = STAT_SLEEPS.swap(0, Ordering::Relaxed);
    let total_us = STAT_SLEEP_US.swap(0, Ordering::Relaxed);
    let avg_ms = total_us as f64 / 1000.0 / sleep_cnt.max(1) as f64;
    let max_ms = STAT_MAX_SLEEP_US.swap(0, Ordering::Relaxed) as f64 / 1000.0;
    let ticked = STAT_TICKED_PRESENTS.swap(0, Ordering::Relaxed);
    let synth = STAT_SYNTH_PRESENTS.swap(0, Ordering::Relaxed);
    let drop_built = STAT_DROPPED_BUILT.swap(0, Ordering::Relaxed);
    let drop_posted = STAT_DROPPED_POSTED.swap(0, Ordering::Relaxed);
    let errors = STAT_ERRORS.swap(0, Ordering::Relaxed);
    let loud = crate::cardzones::times();
    if loud {
        tracing::info!(
            sleep_cnt,
            avg_ms = format_args!("{avg_ms:.1}"),
            max_ms = format_args!("{max_ms:.1}"),
            ticked,
            synth,
            drop_built,
            drop_posted,
            errors,
            "pegasus reflex telemetry"
        );
    } else {
        tracing::debug!(
            sleep_cnt,
            avg_ms = format_args!("{avg_ms:.1}"),
            max_ms = format_args!("{max_ms:.1}"),
            ticked,
            synth,
            drop_built,
            drop_posted,
            errors,
            "pegasus reflex telemetry"
        );
    }
}

#[cfg(test)]
#[test]
fn sleep_policy_retries_only_boost_without_low_latency() {
    for (enabled, low, boost, initial, retry, expected) in [
        (true, 0, 1, 0, None, (0, false)),
        (true, 0, 1, -3, Some(0), (0, true)),
        (true, 0, 1, -5, Some(-3), (-3, true)),
        (true, 1, 1, -3, None, (-3, true)),
        (true, 0, 0, -5, None, (-5, false)),
        (false, 0, 1, -3, None, (-3, false)),
    ] {
        let mut params = NvSleepModeParamsV1 {
            version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
            enable_low_latency: low,
            enable_boost: boost,
            min_interval_us: 0,
            enable_markers: 0,
            enable_min_queue: 0,
            pad: [0; 30],
        };
        let mut calls = Vec::new();
        let outcome = set_sleep_policy(&mut params, enabled, |p| {
            calls.push((p.enable_low_latency, p.enable_markers));
            if calls.len() == 1 {
                initial
            } else {
                retry.unwrap()
            }
        });
        assert_eq!(outcome, expected);
        assert_eq!(calls.len(), 1 + usize::from(retry.is_some()));
        if retry.is_some() {
            assert_eq!(calls[1], (1, 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ACTIVE_TICK_FRAME, LAST_FLIPPED_FRAME, LAST_PRESENT_FRAME, LatencyMarker, Ordering,
        ReflexMode, ReflexSleepPolicy, STAGED_BUILT_FRAME, current_present_frame_id, lock_queue,
        out_of_band_present_begin, out_of_band_present_end, out_of_band_render_submit_begin,
        out_of_band_render_submit_end, reset_marker_pipeline, select_sleep_policy,
    };

    #[test]
    fn reflex_sleep_policy_matrix_covers_fg_and_no_starve_modes() {
        for fg in [false, true] {
            assert_eq!(
                select_sleep_policy(ReflexMode::Off as u8, true, fg),
                ReflexSleepPolicy {
                    low_latency: false,
                    boost: false,
                    use_markers: false,
                }
            );
            assert_eq!(
                select_sleep_policy(ReflexMode::Off as u8, false, fg),
                ReflexSleepPolicy {
                    low_latency: false,
                    boost: false,
                    use_markers: false,
                }
            );
            // Mode::On with no_starve=true (default) bypasses driver tick sleep on BOTH
            // FG-off and FG-on paths with low_latency=false and use_markers=false (never
            // enabling low_latency without Sleep, avoiding NVIDIA's 30 Hz Present watchdog).
            assert_eq!(
                select_sleep_policy(ReflexMode::On as u8, true, fg),
                ReflexSleepPolicy {
                    low_latency: false,
                    boost: false,
                    use_markers: false,
                }
            );
            // Explicit opt-out (PEGASUS_OPT_REFLEX_NO_STARVE=0) restores full driver tick sleep + markers.
            assert_eq!(
                select_sleep_policy(ReflexMode::On as u8, false, fg),
                ReflexSleepPolicy {
                    low_latency: true,
                    boost: false,
                    use_markers: true,
                }
            );
            // Mode::Boost with no_starve=true keeps GPU Boost without RAGE title-main sleep starvation.
            assert_eq!(
                select_sleep_policy(ReflexMode::Boost as u8, true, fg),
                ReflexSleepPolicy {
                    low_latency: false,
                    boost: true,
                    use_markers: false,
                }
            );
            // Opt-out (PEGASUS_OPT_REFLEX_NO_STARVE=0) restores full driver sleep + Boost + markers.
            assert_eq!(
                select_sleep_policy(ReflexMode::Boost as u8, false, fg),
                ReflexSleepPolicy {
                    low_latency: true,
                    boost: true,
                    use_markers: true,
                }
            );
        }
    }

    #[test]
    fn mode_on_no_starve_never_arms_low_latency_without_sleep() {
        use super::{NvSleepModeParamsV1, nvapi_struct_ver, set_sleep_policy};

        for fg in [false, true] {
            let policy = select_sleep_policy(ReflexMode::On as u8, true, fg);
            assert!(!policy.low_latency);
            assert!(!policy.boost);
            assert!(!policy.use_markers);

            let mut params = NvSleepModeParamsV1 {
                version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
                enable_low_latency: u8::from(policy.low_latency),
                enable_boost: u8::from(policy.boost),
                min_interval_us: 0,
                enable_markers: u8::from(policy.use_markers),
                enable_min_queue: 0,
                pad: [0; 30],
            };
            let mut seen_low_lat = Vec::new();
            let (rc, low_lat) = set_sleep_policy(&mut params, true, |p| {
                seen_low_lat.push((p.enable_low_latency, p.enable_boost, p.enable_markers));
                0
            });
            assert_eq!(rc, 0);
            assert!(!low_lat, "Mode::On + no_starve must never arm low_latency");
            assert_eq!(seen_low_lat, vec![(0, 0, 0)]);
        }
    }

    #[test]
    fn reset_marker_pipeline_clears_stale_frame_ids_across_transitions() {
        ACTIVE_TICK_FRAME.store(42, Ordering::Relaxed);
        LAST_FLIPPED_FRAME.store(41, Ordering::Relaxed);
        STAGED_BUILT_FRAME.store(40, Ordering::Relaxed);
        LAST_PRESENT_FRAME.store(37, Ordering::Relaxed);
        {
            let mut q = lock_queue();
            q.queued.push_back((39, true));
            q.in_flight = Some((38, true));
        }
        reset_marker_pipeline();
        assert_eq!(ACTIVE_TICK_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(LAST_FLIPPED_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(STAGED_BUILT_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(LAST_PRESENT_FRAME.load(Ordering::Relaxed), 0);
        let q = lock_queue();
        assert!(q.queued.is_empty());
        assert!(q.in_flight.is_none());
    }

    #[test]
    fn out_of_band_markers_match_nvapi_abi_and_noop_when_sleep_disabled() {
        // Exact NV_LATENCY_MARKER_TYPE enum values from nvapi.h:
        assert_eq!(LatencyMarker::SimStart as u32, 0);
        assert_eq!(LatencyMarker::SimEnd as u32, 1);
        assert_eq!(LatencyMarker::RenderSubmitStart as u32, 2);
        assert_eq!(LatencyMarker::RenderSubmitEnd as u32, 3);
        assert_eq!(LatencyMarker::FramePresentStart as u32, 4);
        assert_eq!(LatencyMarker::FramePresentEnd as u32, 5);
        assert_eq!(LatencyMarker::OutOfBandRenderSubmitStart as u32, 9);
        assert_eq!(LatencyMarker::OutOfBandRenderSubmitEnd as u32, 10);
        assert_eq!(LatencyMarker::OutOfBandPresentStart as u32, 11);
        assert_eq!(LatencyMarker::OutOfBandPresentEnd as u32, 12);

        // When tick sleep is inactive (default no-starve), OOB helpers are pure no-ops.
        assert_eq!(current_present_frame_id(), 0);
        out_of_band_render_submit_begin(0);
        out_of_band_render_submit_end(0);
        out_of_band_present_begin(0);
        out_of_band_present_end(0);
        out_of_band_render_submit_begin(99);
        out_of_band_render_submit_end(99);
        out_of_band_present_begin(99);
        out_of_band_present_end(99);
    }
}
