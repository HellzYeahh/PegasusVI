//! PegasusVI NVIDIA Reflex Low Latency & Boost integration via NVAPI (`nvapi64.dll`).
//!
//! Tracks RAGE's 3-stage frame pipeline (`Update -> Render -> Submit -> Present`)
//! to emit monotonic simulation, submit, and present latency markers, and polls
//! true hardware PC Latency via `NvAPI_D3D_GetLatency` at HUD cadence (`<= 4 Hz`).
//!
//! **Zero-Sawtooth Reflex / Async Frame Generation Pacing:**
//! - Both `ReflexMode::On` and `ReflexMode::Boost` configure NVAPI's
//!   `NV_SET_SLEEP_MODE_PARAMS` with `enable_low_latency = 1`, `enable_markers = 1`,
//!   and `enable_min_queue = 1` (`bUseMinQueueTime = true`, falling back cleanly to
//!   `0` on older drivers).
//! - On the **direct non-FG present path**, `RenderSubmitEnd` + `FramePresentStart`
//!   + `FramePresentEnd` bracket the real `IDXGISwapChain::Present` call.
//! - On the **Async Frame Generation path** (`dlssfg`), `rage-render-main` closes
//!   the in-band Reflex frame (`RenderSubmitEnd` + `FramePresentStart` +
//!   `FramePresentEnd`) immediately after the FG eval command list submits so
//!   `NvAPI_D3D_Sleep` tracks true native GPU cadence without positive-feedback
//!   pacing lag. `pegasus-frame-pacer` brackets all asynchronous blits & presents
//!   (`FrameSlot::Synth` and `FrameSlot::Native`) with `OutOfBandRenderSubmit*` /
//!   `OutOfBandPresent*` (`PEGASUS_REFLEX_OOB=0` opt-out).
//! - Cross-vendor `sim_start_us -> present_end_us` tracking runs alongside the same
//!   frame token whenever the HUD, Sentinel, or Inquisitor is active (zero overhead
//!   when off, works across NVIDIA, AMD, and Intel).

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
const NVAPI_ID_GET_LATENCY: u32 = 0x1A58_7F9C;

/// Minimum interval (microseconds) between `NvAPI_D3D_GetLatency` driver polls (`~4-5 Hz`),
/// keeping hardware PC Latency polling completely off the per-frame hot path.
const HW_LATENCY_POLL_INTERVAL_US: u64 = 200_000;

/// Maximum number of recent valid `NV_LATENCY_RESULT_PARAMS` frame reports averaged for the
/// live Reflex PC Latency readout.
const HW_LATENCY_AVG_WINDOW: usize = 16;

/// Upper bound (microseconds) for a single hardware frame latency report (`500 ms`), rejecting
/// Alt-Tab / debugger pause outliers.
const MAX_HW_LATENCY_US: u64 = 500_000;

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

/// Single frame entry inside `NV_LATENCY_RESULT_PARAMS_V1::frameReport[64]` (`nvapi.h`,
/// `#pragma pack(push, 8)`): 14 `u64` timestamps + 2 `u32` GPU durations + 120 reserved bytes
/// = `240` bytes (`align = 8`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NvLatencyFrameReport {
    pub(crate) frame_id: u64,
    pub(crate) input_sample_time: u64,
    pub(crate) sim_start_time: u64,
    pub(crate) sim_end_time: u64,
    pub(crate) render_submit_start_time: u64,
    pub(crate) render_submit_end_time: u64,
    pub(crate) present_start_time: u64,
    pub(crate) present_end_time: u64,
    pub(crate) driver_start_time: u64,
    pub(crate) driver_end_time: u64,
    pub(crate) os_render_queue_start_time: u64,
    pub(crate) os_render_queue_end_time: u64,
    pub(crate) gpu_render_start_time: u64,
    pub(crate) gpu_render_end_time: u64,
    pub(crate) gpu_active_render_time_us: u32,
    pub(crate) gpu_frame_time_us: u32,
    pub(crate) rsvd: [u8; 120],
}

/// Top-level `NV_LATENCY_RESULT_PARAMS_V1` (`nvapi.h`, `#pragma pack(push, 8)`):
/// `version` (`u32` + 4B alignment pad) + `frameReport[64]` (`64 * 240 = 15,360 B`) +
/// `rsvd[32]` = `15,400` bytes (`NV_LATENCY_RESULT_PARAMS_VER1 = 0x0001_3C28`).
#[repr(C)]
pub(crate) struct NvLatencyResultParamsV1 {
    pub(crate) version: u32,
    pub(crate) frame_report: [NvLatencyFrameReport; 64],
    pub(crate) rsvd: [u8; 32],
}

const _NVAPI_ABI: () = {
    assert!(std::mem::size_of::<NvSleepModeParamsV1>() == 44);
    assert!(std::mem::offset_of!(NvSleepModeParamsV1, version) == 0);
    assert!(std::mem::offset_of!(NvSleepModeParamsV1, enable_low_latency) == 4);
    assert!(std::mem::offset_of!(NvSleepModeParamsV1, enable_boost) == 5);
    assert!(std::mem::offset_of!(NvSleepModeParamsV1, min_interval_us) == 8);
    assert!(std::mem::offset_of!(NvSleepModeParamsV1, enable_markers) == 12);
    assert!(std::mem::offset_of!(NvSleepModeParamsV1, enable_min_queue) == 13);
    assert!(std::mem::size_of::<NvLatencyMarkerParamsV1>() == 88);
    assert!(std::mem::size_of::<NvLatencyFrameReport>() == 240);
    assert!(std::mem::align_of::<NvLatencyFrameReport>() == 8);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, frame_id) == 0);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, sim_start_time) == 16);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, present_end_time) == 56);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, gpu_render_start_time) == 96);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, gpu_render_end_time) == 104);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, gpu_active_render_time_us) == 112);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, gpu_frame_time_us) == 116);
    assert!(std::mem::offset_of!(NvLatencyFrameReport, rsvd) == 120);
    assert!(std::mem::size_of::<NvLatencyResultParamsV1>() == 15_400);
    assert!(std::mem::align_of::<NvLatencyResultParamsV1>() == 8);
    assert!(std::mem::offset_of!(NvLatencyResultParamsV1, version) == 0);
    assert!(std::mem::offset_of!(NvLatencyResultParamsV1, frame_report) == 8);
    assert!(std::mem::offset_of!(NvLatencyResultParamsV1, rsvd) == 15_368);
    assert!(nvapi_struct_ver::<NvLatencyResultParamsV1>() == 0x0001_3C28);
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
type FnNvGetLatency = unsafe extern "C" fn(*mut c_void, *mut NvLatencyResultParamsV1) -> i32;

struct NvapiReflex {
    device_raw: usize,
    set_sleep_mode: FnNvSetSleepMode,
    sleep: FnNvSleep,
    set_marker: FnNvSetMarker,
    get_latency: Option<FnNvGetLatency>,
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

/// Resolved NVAPI Reflex sleep-mode parameters
/// `(low_latency, boost, use_markers, use_min_queue)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReflexSleepPolicy {
    pub(crate) low_latency: bool,
    pub(crate) boost: bool,
    pub(crate) use_markers: bool,
    pub(crate) use_min_queue: bool,
}

/// Parses `PEGASUS_REFLEX_MIN_QUEUE` (default `true` for LowLatency2 `bUseMinQueueTime`).
pub(crate) fn parse_min_queue_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[inline]
fn min_queue_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_REFLEX_MIN_QUEUE").ok();
        parse_min_queue_env(raw.as_deref())
    })
}

/// Parses `PEGASUS_REFLEX_OOB` (default `true`: Async FG synthesized `FrameSlot::Synth`
/// blits and presents emit `OutOfBand*` markers so NVIDIA Reflex never mistakes generated
/// frames for real game presents; set `PEGASUS_REFLEX_OOB=0|off|false|no` to opt out).
pub(crate) fn parse_oob_markers_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Returns whether out-of-band Reflex markers are enabled for Async FG synthesized frames
/// (`true` by default; opt out via `PEGASUS_REFLEX_OOB=0`).
#[inline]
pub(crate) fn oob_markers_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_REFLEX_OOB").ok();
        parse_oob_markers_env(raw.as_deref())
    })
}

/// Pure gate deciding whether an OOB marker should be emitted for a frame.
#[inline]
pub(crate) fn should_emit_oob_markers(
    oob_enabled: bool,
    tick_sleep_on: bool,
    frame_id: u64,
) -> bool {
    oob_enabled && tick_sleep_on && frame_id != 0
}

/// Resolved Reflex marker routing action for a single slot inside Async FG's pacer loop.
///
/// Matches NVIDIA Streamline DLSS-G + Reflex LowLatency2 semantics: the in-band game frame
/// (`RenderSubmitEnd` + `FramePresentStart/End`) closes immediately on `rage-render-main`
/// once `MAIN + DLSS-G` submits so `NvAPI_D3D_Sleep` tracks true GPU throughput (`95%+` busy)
/// instead of being poisoned by `pegasus-frame-pacer`'s post-GPU `+interval/2` `Spaced`
/// pacing delay (which otherwise creates a positive-feedback lock at half FPS / 49% GPU busy).
/// All async-pacer `present_queue` blits and `swap.Present()` calls (`Synth` and `Native`)
/// emit `OutOfBand*` (`9..=12`) so Reflex never mistakes async flips for extra game frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AsyncFgSlotMarkerAction {
    /// Async pacer slot with OOB enabled: bracket blit + present with `OutOfBand*` (`9..=12`).
    OutOfBand,
    /// Reflex inactive, frame ID zero, or explicit `PEGASUS_REFLEX_OOB=0` opt-out.
    None,
}

/// Pure router deciding which Reflex markers `pacer_thread_main` emits for each Async FG slot.
#[inline]
pub(crate) const fn classify_async_fg_slot_markers(
    _is_synth: bool,
    oob_enabled: bool,
    tick_sleep_on: bool,
    frame_id: u64,
) -> AsyncFgSlotMarkerAction {
    if !tick_sleep_on || frame_id == 0 || !oob_enabled {
        AsyncFgSlotMarkerAction::None
    } else {
        AsyncFgSlotMarkerAction::OutOfBand
    }
}

/// Per-frame Reflex & cross-vendor latency correlation token carried from
/// `sim_tick_begin()` through `submit_begin()` to the real `swap.Present()` completion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PresentFrameToken {
    /// Non-zero NVAPI Reflex frame ID when Reflex tick-sleep markers are active; `0` otherwise.
    pub(crate) frame_id: u64,
    /// Non-zero monotonic microsecond timestamp (`mono_us() + 1`) recorded at `sim_tick_begin()`
    /// when HUD/Sentinel/Inquisitor latency tracking is active; `0` otherwise.
    pub(crate) sim_start_us: u64,
}

/// Pure parameter resolver for `NvAPI_D3D_SetSleepMode`: returns
/// `(low_latency, boost, use_markers, use_min_queue)`.
///
/// - `Off`: disables all NVAPI low-latency sleep, boost clocks, markers, and min-queue.
/// - `On` / `Boost` with `use_min_queue = true` (default): enables LowLatency2 pre-tick
///   driver sleep with `bUseMinQueueTime = true` + IN-BAND markers (`(true, want_boost,
///   true, true)`), bounding render-queue latency cleanly across both FG-off and FG-on
///   without starving RAGE's 3-stage pipeline.
/// - `On` / `Boost` with `use_min_queue = false` and `no_starve = true`: legacy tick-sleep
///   bypass (`(false, want_boost, false, false)`).
/// - `On` / `Boost` with `use_min_queue = false` and `no_starve = false`: classic LowLatency1
///   tick sleep (`(true, want_boost, true, false)`).
#[inline]
pub(crate) fn select_sleep_policy(
    requested: u8,
    no_starve: bool,
    fg_active: bool,
    use_min_queue: bool,
) -> ReflexSleepPolicy {
    let _ = fg_active;
    if requested == ReflexMode::Off as u8 {
        return ReflexSleepPolicy {
            low_latency: false,
            boost: false,
            use_markers: false,
            use_min_queue: false,
        };
    }
    let want_boost = requested == ReflexMode::Boost as u8;
    if use_min_queue {
        ReflexSleepPolicy {
            low_latency: true,
            boost: want_boost,
            use_markers: true,
            use_min_queue: true,
        }
    } else if no_starve {
        ReflexSleepPolicy {
            low_latency: false,
            boost: want_boost,
            use_markers: false,
            use_min_queue: false,
        }
    } else {
        ReflexSleepPolicy {
            low_latency: true,
            boost: want_boost,
            use_markers: true,
            use_min_queue: false,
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
    TICK_SLEEP_ENABLED.load(Ordering::Acquire)
}

/// Returns `true` when NVIDIA Reflex pre-tick driver pacing is live and driver-accepted
/// (in which case `fg_lead.rs` yields simulation pacing directly to Reflex).
#[inline]
pub(crate) fn pacing_active() -> bool {
    TICK_SLEEP_ENABLED.load(Ordering::Acquire) && DRIVER_ACCEPTED.load(Ordering::Acquire)
}

/// Clears transient per-frame marker queues when Reflex sleep toggles on/off, FG switches,
/// or an async FG pacer drain discards packets before their `Native` slot presents, ensuring
/// latency markers never pair mismatched frame IDs across transitions.
fn reset_marker_pipeline() {
    ACTIVE_TICK_FRAME.store(0, Ordering::Relaxed);
    LAST_FLIPPED_FRAME.store(0, Ordering::Relaxed);
    STAGED_BUILT_FRAME.store(0, Ordering::Relaxed);
    LAST_PRESENT_FRAME.store(0, Ordering::Relaxed);
    ACTIVE_TICK_SIM_US.store(0, Ordering::Relaxed);
    LAST_FLIPPED_SIM_US.store(0, Ordering::Relaxed);
    STAGED_BUILT_SIM_US.store(0, Ordering::Relaxed);
    HW_LATENCY_MS_BITS.store(u32::MAX, Ordering::Relaxed);
    LAST_HW_LATENCY_POLL_US.store(0, Ordering::Relaxed);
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

/// Retry cleanly when the driver rejects `bUseMinQueueTime = 1` (older driver fallback to
/// LowLatency1) or rejects boost alone (retry with low latency + markers).
/// Keep the resolved flags independent of any driver writes to `params`.
fn set_sleep_policy(
    params: &mut NvSleepModeParamsV1,
    enabled: bool,
    mut apply: impl FnMut(&mut NvSleepModeParamsV1) -> i32,
) -> (i32, bool, bool) {
    let low_latency = params.enable_low_latency != 0;
    let min_queue = params.enable_min_queue != 0;
    let status = apply(params);
    if status == 0 {
        return (status, low_latency, min_queue);
    }
    if enabled && low_latency && min_queue {
        params.enable_min_queue = 0;
        let retry_status = apply(params);
        return (retry_status, true, false);
    }
    let can_retry_boost = enabled && params.enable_boost != 0 && !low_latency;
    if !can_retry_boost {
        return (status, low_latency, min_queue);
    }
    params.enable_low_latency = 1;
    params.enable_markers = 1;
    params.enable_min_queue = 0;
    (apply(params), true, false)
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
            let want_min_queue = min_queue_enabled();
            let policy = select_sleep_policy(want, no_starve, fg_now, want_min_queue);
            let boost_on = policy.boost;
            let markers = policy.use_markers;
            let mut params = NvSleepModeParamsV1 {
                version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
                enable_low_latency: u8::from(policy.low_latency),
                enable_boost: u8::from(boost_on),
                min_interval_us: 0,
                enable_markers: u8::from(markers),
                enable_min_queue: u8::from(policy.use_min_queue),
                pad: [0; 30],
            };
            let (status, low_lat, min_queue_active) =
                set_sleep_policy(&mut params, enabled, |params| {
                    // SAFETY: valid D3D12 device pointer and versioned V1 params struct.
                    unsafe { (nv.set_sleep_mode)(nv.device_raw as *mut c_void, params) }
                });
            match status {
                0 if enabled && !low_lat && boost_on => {
                    tracing::info!(
                        boost_clocks = boost_on,
                        fg_active = fg_now,
                        "pegasus reflex: Boost mode active without title-main sleep (legacy PEGASUS_REFLEX_MIN_QUEUE=0 bypass)"
                    );
                    (true, false)
                }
                0 if enabled && !low_lat => {
                    tracing::info!(
                        boost_clocks = boost_on,
                        fg_active = fg_now,
                        "pegasus reflex: title-main tick sleep bypassed (PEGASUS_REFLEX_MIN_QUEUE=0 + PEGASUS_OPT_REFLEX_NO_STARVE=1)"
                    );
                    (true, false)
                }
                0 if enabled => {
                    tracing::info!(
                        boost = boost_on,
                        use_min_queue = min_queue_active,
                        oob_synth_markers = oob_markers_enabled(),
                        get_latency = nv.get_latency.is_some(),
                        fg_active = fg_now,
                        "pegasus reflex: LowLatency2 pre-tick sleep & routed markers active"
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
    DRIVER_ACCEPTED.store(accepted, Ordering::Release);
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
    // Optional hardware PC Latency query (never blocks Reflex init if absent on older drivers).
    // SAFETY: querying NVAPI function pointer by documented numeric ID.
    let get_latency_at = unsafe { query_iface(NVAPI_ID_GET_LATENCY) };
    let (fn_init, set_sleep_mode, sleep, set_marker, get_latency) = unsafe {
        (
            std::mem::transmute::<*mut c_void, FnNvInit>(init_at),
            std::mem::transmute::<*mut c_void, FnNvSetSleepMode>(sleep_mode_at),
            std::mem::transmute::<*mut c_void, FnNvSleep>(sleep_at),
            std::mem::transmute::<*mut c_void, FnNvSetMarker>(marker_at),
            (!get_latency_at.is_null())
                .then(|| std::mem::transmute::<*mut c_void, FnNvGetLatency>(get_latency_at)),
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
        get_latency,
    })
}

static FRAME_SEQ: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static ACTIVE_TICK_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_FLIPPED_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAGED_BUILT_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_PRESENT_FRAME: atomic::AtomicU64 = atomic::AtomicU64::new(0);

static ACTIVE_TICK_SIM_US: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LAST_FLIPPED_SIM_US: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static STAGED_BUILT_SIM_US: atomic::AtomicU64 = atomic::AtomicU64::new(0);

static LAST_HW_LATENCY_POLL_US: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static HW_LATENCY_MS_BITS: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
static WARNED_GET_LATENCY: atomic::AtomicBool = atomic::AtomicBool::new(false);

#[inline]
fn next_frame_id() -> u64 {
    FRAME_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TrackedFrame {
    frame_id: u64,
    from_tick: bool,
    sim_start_us: u64,
}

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
    crate::inquisitor_bridge::ensure_thread_registered(
        pegasus_core::inquisitor::ThreadRole::SimThread,
    );
    let _inq_sim = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::SimTick,
        "reflex::sim_tick_begin",
        0,
    );
    if xell::active() {
        xell::sim_begin();
        let sim_us = crate::hud_telemetry::note_sim_begin();
        ACTIVE_TICK_SIM_US.store(sim_us, Ordering::Relaxed);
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
            crate::stall_prof::record_us(crate::stall_prof::StallBucket::ReflexSleep, us);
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
    let sim_us = crate::hud_telemetry::note_sim_begin();
    ACTIVE_TICK_SIM_US.store(sim_us, Ordering::Relaxed);
}

/// Invoked when a RAGE update tick completes: marks `SIMULATION_END`.
pub fn sim_tick_end() {
    crate::hud_telemetry::note_sim_end();
    ACTIVE_TICK_SIM_US.store(0, Ordering::Relaxed);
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
    let sim_us = ACTIVE_TICK_SIM_US.load(Ordering::Relaxed);
    if sim_us != 0 && LAST_FLIPPED_SIM_US.swap(sim_us, Ordering::Relaxed) != sim_us {
        STAGED_BUILT_SIM_US.store(sim_us, Ordering::Relaxed);
    }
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
    let built_sim_us = STAGED_BUILT_SIM_US.swap(0, Ordering::Relaxed);
    if xell::active() {
        xell::post(existing_token);
        if existing_token == 0 && built_sim_us != 0 {
            let mut q = lock_queue();
            q.queued.push_back(TrackedFrame {
                frame_id: 0,
                from_tick: false,
                sim_start_us: built_sim_us,
            });
            while q.queued.len() > MAX_QUEUED_FRAMES {
                q.queued.pop_front();
            }
        }
        return;
    }
    let built = STAGED_BUILT_FRAME.swap(0, Ordering::Relaxed);
    if existing_token != 0 {
        if built != 0 {
            STAT_DROPPED_BUILT.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    let reflex_on = TICK_SLEEP_ENABLED.load(Ordering::Relaxed);
    if !reflex_on && built_sim_us == 0 {
        return;
    }
    let item = if reflex_on {
        if built != 0 {
            TrackedFrame {
                frame_id: built,
                from_tick: true,
                sim_start_us: built_sim_us,
            }
        } else {
            TrackedFrame {
                frame_id: next_frame_id(),
                from_tick: false,
                sim_start_us: built_sim_us,
            }
        }
    } else {
        TrackedFrame {
            frame_id: 0,
            from_tick: false,
            sim_start_us: built_sim_us,
        }
    };
    let mut q = lock_queue();
    q.queued.push_back(item);
    while q.queued.len() > MAX_QUEUED_FRAMES {
        q.queued.pop_front();
        if reflex_on {
            STAT_DROPPED_POSTED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Invoked at the origin event on the submit thread: marks `RENDERSUBMIT_START`.
pub(crate) use on_submit_start as submit_begin;

pub(crate) fn on_submit_start() {
    if xell::active() {
        xell::submit();
        if crate::hud_telemetry::is_tracking_active() {
            let mut q = lock_queue();
            if let Some(item) = q.queued.pop_front() {
                q.in_flight = Some(item);
            }
        }
        return;
    }
    let nv = active_sleep_api();
    let track_hud = crate::hud_telemetry::is_tracking_active();
    if nv.is_none() && !track_hud {
        return;
    }
    let (prev_fid, fid) = {
        let mut q = lock_queue();
        let item = q.queued.pop_front().unwrap_or_else(|| TrackedFrame {
            frame_id: if nv.is_some() { next_frame_id() } else { 0 },
            from_tick: false,
            sim_start_us: 0,
        });
        let item = if nv.is_some() && item.frame_id == 0 {
            TrackedFrame {
                frame_id: next_frame_id(),
                from_tick: false,
                sim_start_us: item.sim_start_us,
            }
        } else if nv.is_none() {
            TrackedFrame {
                frame_id: 0,
                from_tick: false,
                sim_start_us: item.sim_start_us,
            }
        } else {
            item
        };
        let displaced = q
            .in_flight
            .replace(item)
            .map(|f| f.frame_id)
            .filter(|&id| id != 0);
        (displaced, item.frame_id)
    };
    if let Some(nv) = nv {
        if let Some(prev) = prev_fid {
            emit_marker(nv, prev, LatencyMarker::RenderSubmitEnd);
        }
        if fid != 0 {
            emit_marker(nv, fid, LatencyMarker::RenderSubmitStart);
        }
    }
}

/// Claims the in-flight frame correlation token at `PresentX` entry without emitting
/// `RenderSubmitEnd` or `FramePresentStart` prematurely, allowing direct non-FG presents and
/// Async FG's `pegasus-frame-pacer` to emit each marker at its true hardware boundary.
pub(crate) fn take_present_frame_token() -> PresentFrameToken {
    let nv_active = active_sleep_api().is_some();
    let track_hud = crate::hud_telemetry::is_tracking_active();
    if !nv_active && !track_hud {
        return PresentFrameToken::default();
    }
    let item = lock_queue().in_flight.take();
    match (nv_active, item) {
        (true, Some(tracked)) => {
            let (fid, from_tick) = if tracked.frame_id != 0 {
                (tracked.frame_id, tracked.from_tick)
            } else {
                (next_frame_id(), false)
            };
            if from_tick {
                STAT_TICKED_PRESENTS.fetch_add(1, Ordering::Relaxed);
            } else {
                STAT_SYNTH_PRESENTS.fetch_add(1, Ordering::Relaxed);
            }
            LAST_PRESENT_FRAME.store(fid, Ordering::Relaxed);
            PresentFrameToken {
                frame_id: fid,
                sim_start_us: tracked.sim_start_us,
            }
        }
        (true, None) => {
            let fid = next_frame_id();
            STAT_SYNTH_PRESENTS.fetch_add(1, Ordering::Relaxed);
            LAST_PRESENT_FRAME.store(fid, Ordering::Relaxed);
            PresentFrameToken {
                frame_id: fid,
                sim_start_us: 0,
            }
        }
        (false, Some(tracked)) => PresentFrameToken {
            frame_id: 0,
            sim_start_us: tracked.sim_start_us,
        },
        (false, None) => PresentFrameToken::default(),
    }
}

/// Marks `RENDERSUBMIT_END` once all GPU rendering command lists for `frame_id` have been
/// submitted (`execute_eval` on Async FG, or the direct present-copy list when FG is off).
#[inline]
pub(crate) fn render_submit_end(frame_id: u64) {
    if frame_id != 0
        && let Some(nv) = active_sleep_api()
    {
        emit_marker(nv, frame_id, LatencyMarker::RenderSubmitEnd);
    }
}

/// Marks `PRESENT_START` immediately before the real `IDXGISwapChain::Present` call
/// (direct non-FG present or Async FG `FrameSlot::Native` present).
#[inline]
pub(crate) fn frame_present_begin(frame_id: u64) {
    if frame_id != 0
        && let Some(nv) = active_sleep_api()
    {
        emit_marker(nv, frame_id, LatencyMarker::FramePresentStart);
    }
}

/// Marks `PRESENT_END` without recording cross-vendor wall-clock latency yet (used on
/// `rage-render-main` when Async FG closes the in-band game frame immediately after
/// `execute_eval`, while `note_cross_vendor_present_end` fires on `pegasus-frame-pacer`
/// once the real `FrameSlot::Native` flip actually completes).
#[inline]
pub(crate) fn frame_present_end_marker_only(frame_id: u64) {
    if frame_id != 0
        && let Some(nv) = active_sleep_api()
    {
        emit_marker(nv, frame_id, LatencyMarker::FramePresentEnd);
    }
}

/// Publishes exact cross-vendor `SimStart -> PresentEnd` wall-clock latency when tracked.
#[inline]
pub(crate) fn note_cross_vendor_present_end(token: PresentFrameToken, async_fg_present: bool) {
    if token.sim_start_us != 0 {
        crate::hud_telemetry::note_frame_present_end(token.sim_start_us, async_fg_present);
    }
}

/// Marks `PRESENT_END` immediately after a direct non-FG `IDXGISwapChain::Present` call,
/// and publishes exact cross-vendor `SimStart -> PresentEnd` wall-clock latency when tracked.
#[inline]
pub(crate) fn frame_present_end(token: PresentFrameToken, async_fg_present: bool) {
    frame_present_end_marker_only(token.frame_id);
    note_cross_vendor_present_end(token, async_fg_present);
}

/// Cleans up marker state when an Async FG pacer drain discards packets (unit-tested helper).
#[allow(dead_code)]
pub(crate) fn on_async_present_dropped(frame_id: u64) {
    if frame_id != 0 {
        reset_marker_pipeline();
    }
}

#[inline]
fn emit_oob_marker(frame_id: u64, kind: LatencyMarker) {
    if !should_emit_oob_markers(
        oob_markers_enabled(),
        TICK_SLEEP_ENABLED.load(Ordering::Relaxed),
        frame_id,
    ) {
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

/// Pure extractor computing average Reflex hardware PC Latency (ms) from up to
/// [`HW_LATENCY_AVG_WINDOW`] most-recent completed reports in `NV_LATENCY_RESULT_PARAMS_V1`.
///
/// Prefers `gpu_render_end_time - sim_start_time` (full hardware PC Latency), falling back
/// cleanly to `present_end_time - sim_start_time` when GPU end timestamps are not populated.
pub(crate) fn extract_hardware_pc_latency_ms(reports: &[NvLatencyFrameReport; 64]) -> Option<f32> {
    let mut sum_us = 0u128;
    let mut count = 0usize;
    for r in reports.iter().rev() {
        if r.frame_id == 0 || r.sim_start_time == 0 {
            continue;
        }
        let delta_us = if r.gpu_render_end_time > r.sim_start_time {
            r.gpu_render_end_time - r.sim_start_time
        } else if r.present_end_time > r.sim_start_time {
            r.present_end_time - r.sim_start_time
        } else {
            continue;
        };
        if delta_us == 0 || delta_us > MAX_HW_LATENCY_US {
            continue;
        }
        sum_us += u128::from(delta_us);
        count += 1;
        if count >= HW_LATENCY_AVG_WINDOW {
            break;
        }
    }
    if count == 0 {
        return None;
    }
    let avg_ms = (sum_us as f64 / (count as f64 * 1_000.0)) as f32;
    (avg_ms.is_finite() && avg_ms > 0.0).then_some(avg_ms)
}

/// Polls NVIDIA `NvAPI_D3D_GetLatency` at most once per [`HW_LATENCY_POLL_INTERVAL_US`]
/// (`<= 5 Hz`) when HUD/Sentinel/Inquisitor telemetry is active AND Reflex pacing is live.
/// Returns `None` immediately with zero driver calls on AMD/Intel or when Reflex is off.
pub(crate) fn poll_hardware_pc_latency_ms() -> Option<f32> {
    if !crate::hud_telemetry::is_tracking_active()
        || !pacing_active()
        || XELL_RESERVED.load(Ordering::Acquire)
    {
        HW_LATENCY_MS_BITS.store(u32::MAX, Ordering::Relaxed);
        return None;
    }
    let now_us = crate::hud_telemetry::mono_us().saturating_add(1);
    let prev_poll = LAST_HW_LATENCY_POLL_US.load(Ordering::Relaxed);
    if prev_poll != 0 && now_us.saturating_sub(prev_poll) < HW_LATENCY_POLL_INTERVAL_US {
        let bits = HW_LATENCY_MS_BITS.load(Ordering::Relaxed);
        return (bits != u32::MAX).then(|| f32::from_bits(bits));
    }
    let nv = NVAPI_CELL.get()?.as_ref().ok()?;
    let get_latency = nv.get_latency?;
    LAST_HW_LATENCY_POLL_US.store(now_us, Ordering::Relaxed);

    static REPORT_BUF: OnceLock<Mutex<Box<NvLatencyResultParamsV1>>> = OnceLock::new();
    let buf_lock = REPORT_BUF.get_or_init(|| {
        // SAFETY: `NvLatencyResultParamsV1` is a POD C struct of integers and byte arrays.
        Mutex::new(Box::new(unsafe { std::mem::zeroed() }))
    });
    let mut buf = buf_lock.lock().unwrap_or_else(|p| p.into_inner());
    // SAFETY: zero-initialize POD result buffer before stamping V1 structure version.
    unsafe {
        std::ptr::write_bytes(std::ptr::from_mut(&mut **buf), 0, 1);
    }
    buf.version = nvapi_struct_ver::<NvLatencyResultParamsV1>();
    // SAFETY: live D3D12 device pointer and valid V1 `NV_LATENCY_RESULT_PARAMS` buffer.
    let rc = unsafe { get_latency(nv.device_raw as *mut c_void, &mut **buf) };
    if rc != 0 {
        if !WARNED_GET_LATENCY.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                status = rc,
                "pegasus reflex: NvAPI_D3D_GetLatency returned non-zero status (falling back to cross-vendor estimate)"
            );
        }
        HW_LATENCY_MS_BITS.store(u32::MAX, Ordering::Relaxed);
        return None;
    }
    let hw_ms = extract_hardware_pc_latency_ms(&buf.frame_report);
    match hw_ms {
        Some(ms) => {
            HW_LATENCY_MS_BITS.store(ms.to_bits(), Ordering::Relaxed);
            Some(ms)
        }
        None => {
            HW_LATENCY_MS_BITS.store(u32::MAX, Ordering::Relaxed);
            None
        }
    }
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
fn sleep_policy_retries_min_queue_and_boost_fallbacks_cleanly() {
    for (enabled, low, boost, min_q, initial, retry, expected) in [
        // LowLatency2 with bUseMinQueueTime=1 succeeds on first call.
        (true, 1, 1, 1, 0, None, (0, true, true)),
        // Driver rejects bUseMinQueueTime=1 -> cleanly retries with min_queue=0 (LowLatency1).
        (true, 1, 1, 1, -5, Some(0), (0, true, false)),
        (true, 1, 0, 1, -3, Some(-3), (-3, true, false)),
        // Legacy boost-only fallback when driver refuses boost without low_latency.
        (true, 0, 1, 0, 0, None, (0, false, false)),
        (true, 0, 1, 0, -3, Some(0), (0, true, false)),
        (true, 0, 1, 0, -5, Some(-3), (-3, true, false)),
        // Already LowLatency1 without min_queue: no second retry.
        (true, 1, 1, 0, -3, None, (-3, true, false)),
        (true, 0, 0, 0, -5, None, (-5, false, false)),
        (false, 0, 1, 0, -3, None, (-3, false, false)),
    ] {
        let mut params = NvSleepModeParamsV1 {
            version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
            enable_low_latency: low,
            enable_boost: boost,
            min_interval_us: 0,
            enable_markers: low,
            enable_min_queue: min_q,
            pad: [0; 30],
        };
        let mut calls = Vec::new();
        let outcome = set_sleep_policy(&mut params, enabled, |p| {
            calls.push((p.enable_low_latency, p.enable_markers, p.enable_min_queue));
            if calls.len() == 1 {
                initial
            } else {
                retry.unwrap()
            }
        });
        assert_eq!(outcome, expected);
        assert_eq!(calls.len(), 1 + usize::from(retry.is_some()));
        if retry.is_some() {
            assert_eq!(calls[1], (1, 1, 0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ACTIVE_TICK_FRAME, ACTIVE_TICK_SIM_US, AsyncFgSlotMarkerAction, FnNvGetLatency, FnNvInit,
        LAST_FLIPPED_FRAME, LAST_FLIPPED_SIM_US, LAST_PRESENT_FRAME, LatencyMarker,
        NVAPI_ID_GET_LATENCY, NVAPI_ID_INITIALIZE, NvLatencyFrameReport, NvLatencyResultParamsV1,
        Ordering, PresentFrameToken, ReflexMode, ReflexSleepPolicy, STAGED_BUILT_FRAME,
        STAGED_BUILT_SIM_US, TrackedFrame, classify_async_fg_slot_markers,
        extract_hardware_pc_latency_ms, frame_present_begin, frame_present_end, lock_queue,
        nvapi_struct_ver, on_async_present_dropped, out_of_band_present_begin,
        out_of_band_present_end, out_of_band_render_submit_begin, out_of_band_render_submit_end,
        parse_min_queue_env, parse_oob_markers_env, render_submit_end, reset_marker_pipeline,
        select_sleep_policy, should_emit_oob_markers,
    };

    #[test]
    fn reflex_sleep_policy_matrix_enables_min_queue_by_default_and_preserves_fallbacks() {
        assert!(parse_min_queue_env(None));
        assert!(parse_min_queue_env(Some("1")));
        assert!(!parse_min_queue_env(Some("0")));
        assert!(!parse_min_queue_env(Some("off")));

        // Async FG synthesized frames emit OOB markers by default; `PEGASUS_REFLEX_OOB=0` opts out.
        assert!(parse_oob_markers_env(None));
        assert!(parse_oob_markers_env(Some("1")));
        assert!(parse_oob_markers_env(Some("true")));
        assert!(!parse_oob_markers_env(Some("0")));
        assert!(!parse_oob_markers_env(Some("off")));
        assert!(!parse_oob_markers_env(Some("false")));
        assert!(!parse_oob_markers_env(Some("no")));
        assert!(!should_emit_oob_markers(false, true, 42));
        assert!(should_emit_oob_markers(true, true, 42));
        assert!(!should_emit_oob_markers(true, false, 42));
        assert!(!should_emit_oob_markers(true, true, 0));

        for fg in [false, true] {
            for min_q in [false, true] {
                assert_eq!(
                    select_sleep_policy(ReflexMode::Off as u8, true, fg, min_q),
                    ReflexSleepPolicy {
                        low_latency: false,
                        boost: false,
                        use_markers: false,
                        use_min_queue: false,
                    }
                );
                assert_eq!(
                    select_sleep_policy(ReflexMode::Off as u8, false, fg, min_q),
                    ReflexSleepPolicy {
                        low_latency: false,
                        boost: false,
                        use_markers: false,
                        use_min_queue: false,
                    }
                );
            }
            // Default LowLatency2 (`use_min_queue = true`): On and On+Boost both arm
            // pre-tick driver sleep with `bUseMinQueueTime = true` and routed markers.
            assert_eq!(
                select_sleep_policy(ReflexMode::On as u8, true, fg, true),
                ReflexSleepPolicy {
                    low_latency: true,
                    boost: false,
                    use_markers: true,
                    use_min_queue: true,
                }
            );
            assert_eq!(
                select_sleep_policy(ReflexMode::Boost as u8, true, fg, true),
                ReflexSleepPolicy {
                    low_latency: true,
                    boost: true,
                    use_markers: true,
                    use_min_queue: true,
                }
            );
            // Explicit opt-out of min_queue (`PEGASUS_REFLEX_MIN_QUEUE=0`): honors legacy
            // no_starve=true bypass or classic LowLatency1 when no_starve=false.
            assert_eq!(
                select_sleep_policy(ReflexMode::On as u8, true, fg, false),
                ReflexSleepPolicy {
                    low_latency: false,
                    boost: false,
                    use_markers: false,
                    use_min_queue: false,
                }
            );
            assert_eq!(
                select_sleep_policy(ReflexMode::Boost as u8, true, fg, false),
                ReflexSleepPolicy {
                    low_latency: false,
                    boost: true,
                    use_markers: false,
                    use_min_queue: false,
                }
            );
            assert_eq!(
                select_sleep_policy(ReflexMode::On as u8, false, fg, false),
                ReflexSleepPolicy {
                    low_latency: true,
                    boost: false,
                    use_markers: true,
                    use_min_queue: false,
                }
            );
            assert_eq!(
                select_sleep_policy(ReflexMode::Boost as u8, false, fg, false),
                ReflexSleepPolicy {
                    low_latency: true,
                    boost: true,
                    use_markers: true,
                    use_min_queue: false,
                }
            );
        }
    }

    #[test]
    fn async_fg_marker_routing_uses_oob_for_all_async_pacer_slots_and_respects_opt_out() {
        // Default (`PEGASUS_REFLEX_OOB` unset -> `oob_enabled = true`) with Reflex active:
        // Both Synth and Native slots on `pegasus-frame-pacer` emit OOB markers (`9..=12`)
        // while `rage-render-main` closes in-band `FramePresentStart/End` right after `execute_eval`
        // so `Spaced` half-frame pacing delays never poison `NvAPI_D3D_Sleep` into a 30 FPS lock.
        let default_oob = parse_oob_markers_env(None);
        assert!(default_oob);
        assert_eq!(
            classify_async_fg_slot_markers(true, default_oob, true, 77),
            AsyncFgSlotMarkerAction::OutOfBand
        );
        assert_eq!(
            classify_async_fg_slot_markers(false, default_oob, true, 77),
            AsyncFgSlotMarkerAction::OutOfBand
        );

        // Explicit `PEGASUS_REFLEX_OOB=0` opt-out suppresses OOB markers cleanly.
        let opt_out_oob = parse_oob_markers_env(Some("0"));
        assert!(!opt_out_oob);
        assert_eq!(
            classify_async_fg_slot_markers(true, opt_out_oob, true, 77),
            AsyncFgSlotMarkerAction::None
        );
        assert_eq!(
            classify_async_fg_slot_markers(false, opt_out_oob, true, 77),
            AsyncFgSlotMarkerAction::None
        );

        // When Reflex tick sleep is inactive or frame_id is 0, both Synth and Native are no-ops.
        for is_synth in [true, false] {
            assert_eq!(
                classify_async_fg_slot_markers(is_synth, true, false, 77),
                AsyncFgSlotMarkerAction::None
            );
            assert_eq!(
                classify_async_fg_slot_markers(is_synth, true, true, 0),
                AsyncFgSlotMarkerAction::None
            );
        }
    }

    #[test]
    fn legacy_bypass_never_arms_low_latency_without_sleep() {
        use super::{NvSleepModeParamsV1, nvapi_struct_ver, set_sleep_policy};

        for fg in [false, true] {
            let policy = select_sleep_policy(ReflexMode::On as u8, true, fg, false);
            assert!(!policy.low_latency);
            assert!(!policy.boost);
            assert!(!policy.use_markers);
            assert!(!policy.use_min_queue);

            let mut params = NvSleepModeParamsV1 {
                version: nvapi_struct_ver::<NvSleepModeParamsV1>(),
                enable_low_latency: u8::from(policy.low_latency),
                enable_boost: u8::from(policy.boost),
                min_interval_us: 0,
                enable_markers: u8::from(policy.use_markers),
                enable_min_queue: u8::from(policy.use_min_queue),
                pad: [0; 30],
            };
            let mut seen_low_lat = Vec::new();
            let (rc, low_lat, min_q) = set_sleep_policy(&mut params, true, |p| {
                seen_low_lat.push((
                    p.enable_low_latency,
                    p.enable_boost,
                    p.enable_markers,
                    p.enable_min_queue,
                ));
                0
            });
            assert_eq!(rc, 0);
            assert!(!low_lat);
            assert!(!min_q);
            assert_eq!(seen_low_lat, vec![(0, 0, 0, 0)]);
        }
    }

    #[test]
    fn reset_marker_pipeline_and_dropped_async_present_clear_stale_frame_ids() {
        ACTIVE_TICK_FRAME.store(42, Ordering::Relaxed);
        LAST_FLIPPED_FRAME.store(41, Ordering::Relaxed);
        STAGED_BUILT_FRAME.store(40, Ordering::Relaxed);
        LAST_PRESENT_FRAME.store(37, Ordering::Relaxed);
        ACTIVE_TICK_SIM_US.store(1_000, Ordering::Relaxed);
        LAST_FLIPPED_SIM_US.store(900, Ordering::Relaxed);
        STAGED_BUILT_SIM_US.store(800, Ordering::Relaxed);
        {
            let mut q = lock_queue();
            q.queued.push_back(TrackedFrame {
                frame_id: 39,
                from_tick: true,
                sim_start_us: 700,
            });
            q.in_flight = Some(TrackedFrame {
                frame_id: 38,
                from_tick: true,
                sim_start_us: 600,
            });
        }
        reset_marker_pipeline();
        assert_eq!(ACTIVE_TICK_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(LAST_FLIPPED_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(STAGED_BUILT_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(LAST_PRESENT_FRAME.load(Ordering::Relaxed), 0);
        assert_eq!(ACTIVE_TICK_SIM_US.load(Ordering::Relaxed), 0);
        assert_eq!(LAST_FLIPPED_SIM_US.load(Ordering::Relaxed), 0);
        assert_eq!(STAGED_BUILT_SIM_US.load(Ordering::Relaxed), 0);
        {
            let q = lock_queue();
            assert!(q.queued.is_empty());
            assert!(q.in_flight.is_none());
        }

        // Dropped async packet with non-zero frame_id clears stale state cleanly.
        LAST_PRESENT_FRAME.store(55, Ordering::Relaxed);
        on_async_present_dropped(55);
        assert_eq!(LAST_PRESENT_FRAME.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn out_of_band_and_present_markers_match_nvapi_abi_and_noop_when_sleep_disabled() {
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

        // When tick sleep is inactive, all marker helpers are pure no-ops.
        render_submit_end(0);
        render_submit_end(99);
        frame_present_begin(0);
        frame_present_begin(99);
        frame_present_end(PresentFrameToken::default(), false);
        frame_present_end(
            PresentFrameToken {
                frame_id: 99,
                sim_start_us: 0,
            },
            true,
        );
        out_of_band_render_submit_begin(0);
        out_of_band_render_submit_end(0);
        out_of_band_present_begin(0);
        out_of_band_present_end(0);
        out_of_band_render_submit_begin(99);
        out_of_band_render_submit_end(99);
        out_of_band_present_begin(99);
        out_of_band_present_end(99);
    }

    #[test]
    fn extract_hardware_pc_latency_prefers_gpu_end_falls_back_to_present_and_rejects_outliers() {
        // SAFETY: POD zero-initialized report array.
        let mut reports: [NvLatencyFrameReport; 64] = unsafe { std::mem::zeroed() };
        assert_eq!(extract_hardware_pc_latency_ms(&reports), None);

        // Populate 2 valid GPU-end frames (24.0 ms and 26.0 ms) + 1 fallback Present-end frame
        // (25.0 ms) + 1 >500ms Alt-Tab outlier that must be rejected.
        reports[60].frame_id = 100;
        reports[60].sim_start_time = 1_000_000;
        reports[60].gpu_render_end_time = 1_024_000; // 24.0 ms

        reports[61].frame_id = 101;
        reports[61].sim_start_time = 2_000_000;
        reports[61].gpu_render_end_time = 2_026_000; // 26.0 ms

        reports[62].frame_id = 102;
        reports[62].sim_start_time = 3_000_000;
        reports[62].present_end_time = 3_025_000; // 25.0 ms fallback (gpu_render_end_time == 0)

        reports[63].frame_id = 103;
        reports[63].sim_start_time = 4_000_000;
        reports[63].gpu_render_end_time = 4_900_000; // 900.0 ms outlier -> rejected

        let avg = extract_hardware_pc_latency_ms(&reports).expect("valid avg");
        assert!((avg - 25.0).abs() < 1e-3, "expected 25.0 ms, got {avg}");
    }

    #[test]
    fn nvapi_get_latency_struct_abi_matches_live_driver_when_nvidia_present() {
        use std::ffi::c_void;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
        use windows::core::Interface;
        use windows_sys::Win32::System::LibraryLoader as loader;

        assert_eq!(std::mem::size_of::<NvLatencyFrameReport>(), 240);
        assert_eq!(std::mem::size_of::<NvLatencyResultParamsV1>(), 15_400);
        assert_eq!(
            std::mem::offset_of!(NvLatencyResultParamsV1, frame_report),
            8
        );
        assert_eq!(std::mem::offset_of!(NvLatencyResultParamsV1, rsvd), 15_368);
        assert_eq!(nvapi_struct_ver::<NvLatencyResultParamsV1>(), 0x0001_3C28);

        // Probe live `nvapi64.dll` with a headless D3D12 device when running on an NVIDIA host
        // (gracefully skips on AMD/Intel/headless CI hosts without `nvapi64.dll` or D3D12).
        let dll_w: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated UTF-16 DLL name; test-only live ABI verification.
        let hmod = unsafe { loader::LoadLibraryW(dll_w.as_ptr()) };
        if hmod.is_null() {
            return;
        }
        // SAFETY: valid HMODULE and ASCII export name.
        let Some(qi_sym) =
            (unsafe { loader::GetProcAddress(hmod, c"nvapi_QueryInterface".as_ptr().cast()) })
        else {
            return;
        };
        // SAFETY: documented NVAPI query interface signature.
        let query_iface: unsafe extern "C" fn(u32) -> *mut c_void =
            unsafe { std::mem::transmute(qi_sym) };
        // SAFETY: querying documented NVAPI entry points.
        let init_ptr = unsafe { query_iface(NVAPI_ID_INITIALIZE) };
        let get_lat_ptr = unsafe { query_iface(NVAPI_ID_GET_LATENCY) };
        if init_ptr.is_null() || get_lat_ptr.is_null() {
            return;
        }
        // SAFETY: matching C ABI function pointers.
        let (fn_init, fn_get_lat) = unsafe {
            (
                std::mem::transmute::<*mut c_void, FnNvInit>(init_ptr),
                std::mem::transmute::<*mut c_void, FnNvGetLatency>(get_lat_ptr),
            )
        };
        // SAFETY: zero-arg NVAPI init.
        if unsafe { fn_init() } != 0 {
            return;
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: headless D3D12 device creation on default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let Some(device) = device else {
            return;
        };
        // SAFETY: POD zero-initialized params struct with V1 version stamp.
        let mut params: Box<NvLatencyResultParamsV1> = Box::new(unsafe { std::mem::zeroed() });
        let in_version = nvapi_struct_ver::<NvLatencyResultParamsV1>();
        params.version = in_version;
        // SAFETY: live D3D12 device pointer and properly versioned V1 params struct.
        let rc = unsafe { fn_get_lat(device.as_raw(), &mut *params) };
        println!(
            "live NvAPI_D3D_GetLatency probe: rc={rc} in_version={in_version:#x} size={} frame_report_offset={} rsvd_offset={}",
            std::mem::size_of::<NvLatencyResultParamsV1>(),
            std::mem::offset_of!(NvLatencyResultParamsV1, frame_report),
            std::mem::offset_of!(NvLatencyResultParamsV1, rsvd),
        );
        // Must NEVER be NVAPI_INCOMPATIBLE_STRUCT_VERSION (-9) or NVAPI_INVALID_ARGUMENT (-5).
        assert_eq!(
            rc,
            0,
            "NvAPI_D3D_GetLatency failed with rc={rc} (in_version={in_version:#x}, size={})",
            std::mem::size_of::<NvLatencyResultParamsV1>()
        );
    }
}
