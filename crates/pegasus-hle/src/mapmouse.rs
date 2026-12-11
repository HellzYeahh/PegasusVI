//! Native mouse control on the title's world map (build 1.0.2.1; RVAs from the
//! preferred base `0x140000000`), active with mouse and keyboard (`PEGASUS_MAP_MOUSE=0`
//! or `F1 -> Controls -> Map Mouse` turns it off).
//!
//! While the map is open the OS cursor is released and shown (`gameinput::mouse`
//! unlocks capture and restores it when the map closes) and:
//! - the map's own cursor tracks the Windows cursor;
//! - left click (no drag) presses A (set waypoint or select blip under cursor);
//! - left or middle drag pans the map 1:1 under the cursor
//!   (`PEGASUS_MAP_DRAG_SENS`, default 2.5; `PEGASUS_MAP_DRAG_INVERT=1`);
//! - scroll wheel zooms around the cursor (`PEGASUS_MAP_WHEEL_INVERT=1` inverts);
//!   in an interior view, wheel down returns to the world map;
//! - middle click presses X, right click presses B (back), side buttons LB / RB.
//!
//! Setting `PEGASUS_MAP_MOUSE=wheel` restricts native map handling to scroll-wheel
//! zoom pulses only: cursor capture remains active, standard gameplay bindings stay
//! in effect, and wheel turns trigger zoom in/out pulses while keys pan the map.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Instant;

use pegasus_loader::callhook::{self, Regs};
use windows_sys::Win32::Foundation::{HWND, RECT};
use windows_sys::Win32::UI::WindowsAndMessaging as winmsg;

/// What map mouse clicks press on the pad in one poll (`gameinput::mouse` merges into pad bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MapPad {
    pub a: bool,
    pub b: bool,
    pub x: bool,
    pub left_shoulder: bool,
    pub right_shoulder: bool,
    pub left_trigger: bool,
    pub right_trigger: bool,
}

const PREFERRED: usize = 0x1_4000_0000;

const MAP_MGR: usize = 0x074f_c260;
const MAP_INPUT_HANDLER_VTABLE: usize = 0x061b_ae50;
const MAP_UPDATE_ENTRY: usize = 0x0232_2ea0;
const MAP_UPDATE_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const MAP_BIND_INPUT: usize = 0x0232_3df0;
const MAP_BIND_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];
const MAP_UNBIND_INPUT: usize = 0x0232_2a20;
const MAP_UNBIND_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
const MAP_UNBIND_CHECK: [u8; 10] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0x79, 0x48, 0x00];
const MAP_DTOR_ENTRY: usize = 0x0232_2dc0;
const MAP_DTOR_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
const MAP_GET_CAM_SITE: usize = 0x0232_2ec3;
const MAP_GET_CAM_TARGET: usize = 0x0232_4020;
const MAP_CENTER_CURSOR_SITE: usize = 0x0232_3392;
const MAP_ADD_TARGET_DELTA: usize = 0x022d_aac0;
const MAP_ADD_TARGET_DELTA_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x60];
const MAP_ZOOM_STEP_PIVOT: usize = 0x022d_af20;
const MAP_ZOOM_STEP_PIVOT_PROLOGUE: [u8; 12] = [
    0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xc0, 0x01, 0x00, 0x00, 0x00,
];
const MAP_SCREEN_NORM_TO_WORLD: usize = 0x022d_a8c0;
const MAP_SCREEN_NORM_TO_WORLD_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce];
const MAP_SET_INTERIOR_MODE: usize = 0x022d_a980;
const MAP_SET_INTERIOR_MODE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48];
const MAP_ON_DRAG_POST: usize = 0x022c_9be0;
const MAP_ON_DRAG_POST_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x40, 0xc4, 0xe2, 0x79];
const MAP_SET_CURSOR_NORM: usize = 0x0232_46d0;
const MAP_SET_CURSOR_NORM_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5];
const MAP_INIT_CURSOR: usize = 0x0232_4060;
const MAP_INIT_CURSOR_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89];
const MAP_SET_CURSOR_ACTIVE: usize = 0x0232_40c0;
const MAP_SET_CURSOR_ACTIVE_PROLOGUE: [u8; 8] = [0x48, 0x81, 0xc1, 0x59, 0x01, 0x00, 0x00, 0x45];
const MAP_MARK_PANNED: usize = 0x0232_4120;
const MAP_MARK_PANNED_PROLOGUE: [u8; 8] = [0x38, 0x91, 0x5b, 0x01, 0x00, 0x00, 0x75, 0x01];
const MAP_MGR_RESET_IDLE: usize = 0x022d_dfc0;
const MAP_MGR_RESET_IDLE_PROLOGUE: [u8; 8] = [0xc7, 0x81, 0xb8, 0x04, 0x00, 0x00, 0x00, 0x00];
/// The map counts as open while its handler updated this recently.
const MAP_UPDATE_STALE_US: u64 = 250_000;

const DEFAULT_MAP_DRAG_SENS: f32 = 2.5;
const MIN_MAP_DRAG_SENS: f32 = 0.05;
const MAX_MAP_DRAG_SENS: f32 = 50.0;
/// A press moves this far (squared, client pixels) before becoming a drag.
const MAP_DRAG_THRESHOLD_SQ: i32 = 16;
/// A pulsed button is held at least this long and for this many polls of the pad.
const PULSE_MIN_US: u64 = 60_000;
const PULSE_MIN_POLLS: u32 = 2;
const PULSE_MAX_US: u64 = 150_000;

fn var_is(name: &str, value: &str) -> bool {
    pegasus_core::env::var(name).is_ok_and(|v| v.trim() == value)
}

/// World-map mouse behavior selected via `PEGASUS_MAP_MOUSE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapSteerPolicy {
    /// Disabled (`0`): world map uses keyboard/controller bindings only.
    Inactive,
    /// Scroll-wheel pulses only (`wheel`): cursor stays captured; wheel ticks emit zoom triggers.
    WheelPulses,
    /// Full pointer steering (default): free cursor, click-to-select, drag pan, and cursor-pivot zoom.
    FullPointer,
}

impl MapSteerPolicy {
    fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("0") => Self::Inactive,
            Some(s) if s.eq_ignore_ascii_case("wheel") => Self::WheelPulses,
            _ => Self::FullPointer,
        }
    }
}

static STEER_POLICY: LazyLock<MapSteerPolicy> = LazyLock::new(|| {
    let val = pegasus_core::env::var("PEGASUS_MAP_MOUSE").ok();
    MapSteerPolicy::parse(val.as_deref())
});

/// Returns `true` when `PEGASUS_MAP_MOUSE=wheel` is active so mouse capture stays locked on the map.
pub(crate) fn wheel_pulses_only() -> bool {
    // wheel-only map zoom policy
    ENABLED.load(Ordering::Relaxed) && matches!(*STEER_POLICY, MapSteerPolicy::WheelPulses)
}

/// Fallback pixel scaling for touchpad map drags when raycast-to-world projection is unavailable.
const TOUCHPAD_FALLBACK_PX: f32 = 1280.0;
static WHEEL_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("PEGASUS_MAP_WHEEL_INVERT", "1"));
static DRAG_INVERT: LazyLock<bool> = LazyLock::new(|| var_is("PEGASUS_MAP_DRAG_INVERT", "1"));
static DRAG_SENS: LazyLock<f32> = LazyLock::new(|| {
    pegasus_core::env::var("PEGASUS_MAP_DRAG_SENS")
        .ok()
        .as_deref()
        .map(str::trim)
        .and_then(|txt| txt.parse::<f32>().ok())
        .filter(|val| val.is_finite())
        .unwrap_or(DEFAULT_MAP_DRAG_SENS)
        .clamp(MIN_MAP_DRAG_SENS, MAX_MAP_DRAG_SENS)
});

/// Mapped title image base once map hooks are active (`0` when unhooked).
static MAP_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
/// Live toggle for native map mouse (`F1 -> Controls -> Map Mouse`).
static ENABLED: AtomicBool = AtomicBool::new(true);
static MAP_CAM_AFTER: AtomicUsize = AtomicUsize::new(0);
static LIVE_MAP_HANDLER: AtomicUsize = AtomicUsize::new(0);
static LIVE_MAP_CAM: AtomicUsize = AtomicUsize::new(0);
static LAST_MAP_UPDATE_US: AtomicU64 = AtomicU64::new(0);
static ZOOM_OK: AtomicBool = AtomicBool::new(false);
static HELPERS_OK: AtomicBool = AtomicBool::new(false);
static RAYCAST_OK: AtomicBool = AtomicBool::new(false);
static LOGGED_ACTIVE: AtomicBool = AtomicBool::new(false);
static LOGGED_DRAG: AtomicBool = AtomicBool::new(false);
static LOGGED_ZOOM: AtomicBool = AtomicBool::new(false);

/// The Windows cursor over the window, as a fraction of its client area.
static CURSOR_NX: AtomicU32 = AtomicU32::new(0x3f00_0000);
static CURSOR_NY: AtomicU32 = AtomicU32::new(0x3f00_0000);
/// The mouse has moved on the open map: the map's cursor tracks it.
static CURSOR_ACTIVE: AtomicBool = AtomicBool::new(false);
static WHEEL_DELTA: AtomicI32 = AtomicI32::new(0);
static DRAG_STEP: Mutex<Option<DragStep>> = Mutex::new(None);
static UI: Mutex<Ui> = Mutex::new(Ui::new());

thread_local! {
    /// Calls of the `MapCam` getter under way on this thread: their real return.
    static MAP_CAM_CALLS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn now_us() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_micros() as u64
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn bytes_match(base: usize, rva: usize, expected: &[u8]) -> bool {
    if rva.saturating_add(expected.len()) > crate::runtime::image_size(base) {
        return false;
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) == expected }
}

/// Whether the map mouse hooks are installed in the title image.
pub fn hook_installed() -> bool {
    MAP_IMAGE_BASE.load(Ordering::Acquire) != 0
}

/// Updates live map mouse enablement from `F1 -> Controls`.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Release);
    if !on {
        on_focus_lost();
        clear_pointer_cursor();
    }
}

#[inline]
fn set_pointer_cursor(active: bool) {
    CURSOR_ACTIVE.store(active, Ordering::Relaxed);
}

#[inline]
fn clear_pointer_cursor() {
    set_pointer_cursor(false);
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct AlignedVec4([f32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DragStep {
    prev_norm: [f32; 2],
    cur_norm: [f32; 2],
    dx_px: i32,
    dy_px: i32,
}

fn cursor_norm() -> [f32; 2] {
    [
        f32::from_bits(CURSOR_NX.load(Ordering::Relaxed)),
        f32::from_bits(CURSOR_NY.load(Ordering::Relaxed)),
    ]
}

// === World-map title object inspection and camera hooks ===

unsafe fn widget_from_holder(holder: u64) -> Option<u64> {
    if !ptr_ok(holder) {
        return None;
    }
    // SAFETY: a validated widget holder (`0x14530dc70` reads `+0x10`).
    let w = unsafe { ((holder + 0x10) as *const u64).read_unaligned() };
    ptr_ok(w).then_some(w)
}

unsafe fn is_widget_visible(w: u64) -> bool {
    if !ptr_ok(w) {
        return false;
    }
    // SAFETY: a validated `fwuiWidget*`: vtable pointer and visibility bytes
    // as `0x14530e200` and `0x142a2b0b9..0x142a2b0c9` read them.
    unsafe {
        let vtbl = (w as *const u64).read_unaligned();
        if !ptr_ok(vtbl) {
            return false;
        }
        let flags = ((w + 0x148) as *const u32).read_unaligned();
        (flags & 0x400) == 0
            && ((w + 0x153) as *const u8).read() == 1
            && ((w + 0x155) as *const u8).read() == 1
    }
}

/// `handler` is the map's input handler, active and bound to input.
unsafe fn is_map_handler_bound(base: usize, handler: u64) -> bool {
    if base == 0 || !ptr_ok(handler) {
        return false;
    }
    // SAFETY: pointer-validated; vtable `0x1461bae50`, the root behaviour's
    // active byte (`+0x3c`) and the live input binding (`+0x48`).
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64 {
            return false;
        }
        if ((handler + 0x3c) as *const u8).read() == 0 {
            return false;
        }
        ptr_ok(((handler + 0x48) as *const u64).read_unaligned())
    }
}

unsafe fn is_map_active_at(
    base: usize,
    handler: u64,
    map_cam_override: u64,
    recent_update: bool,
) -> bool {
    // SAFETY: the caller's base; pointers validated before each read.
    if !recent_update || !unsafe { is_map_handler_bound(base, handler) } {
        return false;
    }
    // SAFETY: `handler` was validated above, the `MapCam` is checked as a
    // visible widget with a viewport context at `+0x1c0`.
    unsafe {
        let map_cam = if ptr_ok(map_cam_override) && (map_cam_override & 0x0f) == 0 {
            map_cam_override
        } else {
            match widget_from_holder(((handler + 0x30) as *const u64).read_unaligned()) {
                Some(cam) => cam,
                None => return false,
            }
        };
        is_widget_visible(map_cam) && ptr_ok(((map_cam + 0x1c0) as *const u64).read_unaligned())
    }
}

/// Whether the title's interactive world map is open and updating (independent
/// of whether native map mouse steering is enabled, while the `F1` menu is closed).
pub fn map_is_open() -> bool {
    let base = MAP_IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || crate::settings::is_open() {
        return false;
    }
    let handler = LIVE_MAP_HANDLER.load(Ordering::Acquire) as u64;
    let map_cam = LIVE_MAP_CAM.load(Ordering::Acquire) as u64;
    let last = LAST_MAP_UPDATE_US.load(Ordering::Acquire);
    let recent = last != 0 && now_us().saturating_sub(last) <= MAP_UPDATE_STALE_US;
    // SAFETY: `MAP_IMAGE_BASE` is set only for the matching build.
    unsafe { is_map_active_at(base, handler, map_cam, recent) }
}

/// Whether the title's interactive world map is open and updating (and the
/// `F1` menu is closed and map mouse is enabled).
pub fn is_map_active() -> bool {
    ENABLED.load(Ordering::Relaxed) && map_is_open()
}

fn forget_map() {
    LIVE_MAP_HANDLER.store(0, Ordering::Release);
    LIVE_MAP_CAM.store(0, Ordering::Release);
    LAST_MAP_UPDATE_US.store(0, Ordering::Release);
    clear_pointer_cursor();
}

unsafe extern "C" fn map_update_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx };
    let base = MAP_IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(handler) {
        return;
    }
    // SAFETY: pointer-validated; vtable checked before the binding.
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64 {
            return;
        }
        if is_map_handler_bound(base, handler) {
            LIVE_MAP_HANDLER.store(handler as usize, Ordering::Release);
            LAST_MAP_UPDATE_US.store(now_us(), Ordering::Release);
        } else if LIVE_MAP_HANDLER.load(Ordering::Relaxed) == handler as usize {
            forget_map();
        }
    }
}

unsafe extern "C" fn map_bind_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx };
    let base = MAP_IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(handler) {
        return;
    }
    // SAFETY: pointer-validated; vtable and live binding checked.
    unsafe {
        if (handler as *const u64).read_unaligned() != (base + MAP_INPUT_HANDLER_VTABLE) as u64
            || !is_map_handler_bound(base, handler)
        {
            return;
        }
        LIVE_MAP_HANDLER.store(handler as usize, Ordering::Release);
        LAST_MAP_UPDATE_US.store(now_us(), Ordering::Release);
        if let Some(cam) = widget_from_holder(((handler + 0x30) as *const u64).read_unaligned())
            && (cam & 0x0f) == 0
        {
            LIVE_MAP_CAM.store(cam as usize, Ordering::Release);
        }
    }
}

unsafe extern "C" fn map_unbind_or_dtor_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved volatile registers.
    let handler = unsafe { (*regs).rcx as usize };
    if handler != 0 && LIVE_MAP_HANDLER.load(Ordering::Acquire) == handler {
        forget_map();
    }
}

/// Before the title centres the map's cursor: put it where the mouse is.
unsafe extern "C" fn map_center_cursor_before(regs: *mut Regs) {
    if !ENABLED.load(Ordering::Relaxed)
        || crate::settings::is_open()
        || !CURSOR_ACTIVE.load(Ordering::Relaxed)
    {
        return;
    }
    // SAFETY: `callhook`'s saved volatile registers at `call MAP_SET_CURSOR_NORM`.
    let regs = unsafe { &*regs };
    let base = MAP_IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || !ptr_ok(regs.rcx) || !ptr_ok(regs.rdx) {
        return;
    }
    let norm = cursor_norm();
    // SAFETY: `rdx` points to the call's `[f32; 4]` cursor buffer on the stack.
    unsafe {
        (regs.rdx as *mut [f32; 2]).write_unaligned(norm);
        if HELPERS_OK.load(Ordering::Relaxed) && ((regs.rcx + 0x159) as *const u8).read() == 0 {
            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
            set_active(regs.rcx, 1);
        }
    }
}

unsafe extern "C" fn map_get_cam_before(regs: *mut Regs) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let after = MAP_CAM_AFTER.load(Ordering::Relaxed);
    if after == 0 {
        return;
    }
    MAP_CAM_CALLS.with(|c| c.borrow_mut().push(regs.ret));
    regs.ret = after as u64;
}

/// Client-pixel drag to a world delta for `MapCam::AddTargetDelta`, rotated
/// by the map's heading and scaled by its zoom (`[MapCam + 0x314]`).
fn map_drag_world_delta(
    dx_px: i32,
    dy_px: i32,
    heading_deg: f32,
    zoom: f32,
    sens: f32,
    invert: bool,
) -> [f32; 2] {
    if dx_px == 0 && dy_px == 0 {
        return [0.0, 0.0];
    }
    let sign = if invert { -1.0 } else { 1.0 };
    let u = -(dx_px as f32) * sign;
    let v = (dy_px as f32) * sign;
    let safe_zoom = if zoom.is_finite() && zoom > 0.05 {
        zoom
    } else {
        1.0
    };
    let scale = sens / safe_zoom;
    let rad = if heading_deg.is_finite() {
        heading_deg.to_radians()
    } else {
        0.0
    };
    let (sin_h, cos_h) = rad.sin_cos();
    [
        (u * cos_h + v * sin_h) * scale,
        (v * cos_h - u * sin_h) * scale,
    ]
}

fn clamp_drag_ray_pair(prev_norm: [f32; 2], cur_norm: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let in_safe_viewport =
        |p: [f32; 2]| (0.02..=0.98).contains(&p[0]) && (0.12..=0.98).contains(&p[1]);
    if in_safe_viewport(prev_norm) && in_safe_viewport(cur_norm) {
        return (prev_norm, cur_norm);
    }
    let dnx = (cur_norm[0] - prev_norm[0]).clamp(-0.8, 0.8);
    let dny = (cur_norm[1] - prev_norm[1]).clamp(-0.7, 0.7);
    (
        [0.5 - 0.5 * dnx, 0.5 - 0.5 * dny],
        [0.5 + 0.5 * dnx, 0.5 + 0.5 * dny],
    )
}

/// The world points under the drag's two cursor positions, through the
/// map's own screen-to-world call: the map moves 1:1 with the mouse.
unsafe fn raycast_map_drag_world_delta(
    base: usize,
    map_cam: u64,
    prev_norm: [f32; 2],
    cur_norm: [f32; 2],
    sens: f32,
    invert: bool,
) -> Option<[f32; 2]> {
    if !RAYCAST_OK.load(Ordering::Relaxed)
        || prev_norm == cur_norm
        || !prev_norm
            .iter()
            .chain(cur_norm.iter())
            .all(|v| v.is_finite())
    {
        return None;
    }
    // SAFETY: `map_cam` is a live `MapCam*`; the call's prologue matched at install.
    unsafe {
        let vp_ctx = ((map_cam + 0x1c0) as *const u64).read_unaligned();
        if !ptr_ok(vp_ctx) {
            return None;
        }
        let z_plane = ((map_cam + 0x308) as *const f32).read_unaligned();
        if !z_plane.is_finite() {
            return None;
        }
        type NormToWorldFn = unsafe extern "C" fn(u64, *const [f32; 4], f32, *mut [f32; 4]) -> u8;
        let to_world: NormToWorldFn = std::mem::transmute(base + MAP_SCREEN_NORM_TO_WORLD);
        let (safe_prev, safe_cur) = clamp_drag_ray_pair(prev_norm, cur_norm);
        let a = AlignedVec4([safe_prev[0], safe_prev[1], 0.0, 0.0]);
        let b = AlignedVec4([safe_cur[0], safe_cur[1], 0.0, 0.0]);
        let mut wa = AlignedVec4([f32::NAN; 4]);
        let mut wb = AlignedVec4([f32::NAN; 4]);
        if to_world(vp_ctx, &a.0, z_plane, &mut wa.0) == 0
            || to_world(vp_ctx, &b.0, z_plane, &mut wb.0) == 0
        {
            return None;
        }
        let sign = if invert { -1.0 } else { 1.0 };
        let user_mul = (sens / DEFAULT_MAP_DRAG_SENS) * sign;
        let dx = (wa.0[0] - wb.0[0]) * user_mul;
        let dy = (wa.0[1] - wb.0[1]) * user_mul;
        if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) || dx.hypot(dy) > 8_000.0
        {
            return None;
        }
        Some([dx, dy])
    }
}

/// Turns the map's cursor on if off, as `MapInputHandler::OnInputEvent` does.
unsafe fn ensure_map_cursor_ready(base: usize, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: a live handler on the map's thread; prologues matched at install.
    unsafe {
        if ((handler + 0x159) as *const u8).read() == 0 {
            type InitCursorFn = unsafe extern "C" fn(u64);
            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
            let init_cursor: InitCursorFn = std::mem::transmute(base + MAP_INIT_CURSOR);
            let set_active: SetCursorActiveFn = std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
            init_cursor(handler);
            set_active(handler, 1);
        }
    }
}

/// Stops an easing pan so the user's drag takes immediate control.
unsafe fn cancel_map_pan_lerp(map_cam: u64) {
    // SAFETY: a live `MapCam*` on the map's thread.
    unsafe {
        if ((map_cam + 0x350) as *const u32).read_unaligned() != 0 {
            ((map_cam + 0x350) as *mut u32).write_unaligned(0);
            ((map_cam + 0x478) as *mut u32).write_unaligned(0);
        }
    }
}

/// Tells the map it was panned or zoomed (resets idle timer and marks panned).
unsafe fn notify_map_pan_or_zoom(base: usize, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: pointers validated before each call; prologues matched at install.
    unsafe {
        let map_mgr = ((base + MAP_MGR) as *const u64).read_unaligned();
        if ptr_ok(map_mgr) {
            type ResetIdleFn = unsafe extern "C" fn(u64);
            let reset_idle: ResetIdleFn = std::mem::transmute(base + MAP_MGR_RESET_IDLE);
            reset_idle(map_mgr);
        }
        type MarkPannedFn = unsafe extern "C" fn(u64, u8);
        let mark_panned: MarkPannedFn = std::mem::transmute(base + MAP_MARK_PANNED);
        mark_panned(handler, 1);
    }
}

unsafe fn after_pan_or_zoom(base: usize, map_cam: u64, handler: u64) {
    if !HELPERS_OK.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: the caller's live `MapCam*` and handler; prologues matched at install.
    unsafe {
        ((map_cam + 0x48b) as *mut u8).write(2);
        type OnDragPostFn = unsafe extern "C" fn(u64);
        let on_drag_post: OnDragPostFn = std::mem::transmute(base + MAP_ON_DRAG_POST);
        on_drag_post(map_cam);
        notify_map_pan_or_zoom(base, handler);
    }
}

fn take_map_inputs() -> (Option<DragStep>, i32) {
    (
        lock(&DRAG_STEP).take(),
        WHEEL_DELTA.swap(0, Ordering::AcqRel),
    )
}

/// The map's `MapCam` getter returned (on the title's map thread): position
/// the map cursor at the mouse, and apply queued drag and wheel zoom.
unsafe extern "C" fn map_cam_returned(rax: u64, slot: *mut u64) {
    let Some(ret) = MAP_CAM_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { slot.write(ret) };

    let base = MAP_IMAGE_BASE.load(Ordering::Acquire);
    let touchpad_map = crate::modules::gameinput::playstation_touchpad_map_enabled();
    let active_steering = ENABLED.load(Ordering::Relaxed) || touchpad_map;
    if base == 0 || !active_steering || !ptr_ok(rax) || (rax & 0x0f) != 0 {
        let _ = take_map_inputs();
        return;
    }
    LIVE_MAP_CAM.store(rax as usize, Ordering::Release);
    let handler = LIVE_MAP_HANDLER.load(Ordering::Acquire) as u64;
    // SAFETY: both pointer-validated before the map's state is read.
    if !unsafe { is_map_active_at(base, handler, rax, true) } {
        let _ = take_map_inputs();
        return;
    }
    LAST_MAP_UPDATE_US.store(now_us(), Ordering::Release);
    if !LOGGED_ACTIVE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "mouse and keyboard: world map open (mouse cursor, click, drag and wheel active)"
        );
    }
    // While the map is still opening, keep queued input.
    // SAFETY: `rax` is a validated live `MapCam*`.
    if unsafe { ((rax + 0x450) as *const u32).read_unaligned() } != 0 {
        return;
    }
    let (drag_step, wheel_delta) = take_map_inputs();
    let mouse_cursor = CURSOR_ACTIVE.load(Ordering::Relaxed);
    if !mouse_cursor && drag_step.is_none() && wheel_delta == 0 {
        return;
    }

    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `handler` and `rax` are validated this frame, and every
        // helper's prologue matched at install.
        unsafe {
            if HELPERS_OK.load(Ordering::Relaxed) && mouse_cursor {
                ensure_map_cursor_ready(base, handler);
                // Keeps the cursor from snapping onto a blip or pulling the map toward it.
                ((rax + 0x48b) as *mut u8).write(2);
                let norm = cursor_norm();
                type SetCursorNormFn = unsafe extern "C" fn(u64, *const [f32; 2]);
                type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
                let set_norm: SetCursorNormFn = std::mem::transmute(base + MAP_SET_CURSOR_NORM);
                let set_active: SetCursorActiveFn =
                    std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
                set_norm(handler, &norm);
                set_active(handler, 1);
            }

            if let Some(drag) = drag_step {
                ensure_map_cursor_ready(base, handler);
                cancel_map_pan_lerp(rax);
                let (sens, invert) = (*DRAG_SENS, *DRAG_INVERT);
                let world = raycast_map_drag_world_delta(
                    base,
                    rax,
                    drag.prev_norm,
                    drag.cur_norm,
                    sens,
                    invert,
                )
                .unwrap_or_else(|| {
                    let heading = ((rax + 0x238) as *const f32).read_unaligned();
                    let zoom = ((rax + 0x314) as *const f32).read_unaligned();
                    map_drag_world_delta(drag.dx_px, drag.dy_px, heading, zoom, sens, invert)
                });
                if world[0].is_finite()
                    && world[1].is_finite()
                    && (world[0] != 0.0 || world[1] != 0.0)
                {
                    let delta = AlignedVec4([world[0], world[1], 0.0, 0.0]);
                    type AddTargetDeltaFn = unsafe extern "C" fn(u64, *const [f32; 4]) -> u8;
                    let add_delta: AddTargetDeltaFn =
                        std::mem::transmute(base + MAP_ADD_TARGET_DELTA);
                    let _ = add_delta(rax, &delta.0);
                    after_pan_or_zoom(base, rax, handler);
                    if !LOGGED_DRAG.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            dx_px = drag.dx_px,
                            dy_px = drag.dy_px,
                            world_dx = world[0],
                            world_dy = world[1],
                            "mouse and keyboard: map dragged"
                        );
                    }
                }
            }

            if wheel_delta != 0 && ZOOM_OK.load(Ordering::Relaxed) {
                ensure_map_cursor_ready(base, handler);
                cancel_map_pan_lerp(rax);
                let in_interior = ((rax + 0x3cc) as *const u8).read() != 0;
                if in_interior {
                    // Wheel down in an interior view returns to the world map.
                    if wheel_delta < 0 && HELPERS_OK.load(Ordering::Relaxed) {
                        let map_mgr = ((base + MAP_MGR) as *const u64).read_unaligned();
                        let locked =
                            ptr_ok(map_mgr) && ((map_mgr + 0x486) as *const u8).read() != 0;
                        if !locked {
                            type SetInteriorFn = unsafe extern "C" fn(u64, u8, u8);
                            type SetCursorActiveFn = unsafe extern "C" fn(u64, u8);
                            let set_interior: SetInteriorFn =
                                std::mem::transmute(base + MAP_SET_INTERIOR_MODE);
                            let set_active: SetCursorActiveFn =
                                std::mem::transmute(base + MAP_SET_CURSOR_ACTIVE);
                            set_interior(rax, 0, 1);
                            set_active(handler, 1);
                            notify_map_pan_or_zoom(base, handler);
                        }
                    }
                } else {
                    let steps = (wheel_delta as f32 / 120.0).clamp(-12.0, 12.0);
                    let factor = 1.24_f32.powf(steps);
                    if factor.is_finite() && factor > 0.0 {
                        let [nx, ny] = cursor_norm();
                        let pivot = AlignedVec4([nx, ny, 0.0, 0.0]);
                        type ZoomStepPivotFn =
                            unsafe extern "C" fn(u64, f32, *const [f32; 4]) -> u8;
                        let zoom_step: ZoomStepPivotFn =
                            std::mem::transmute(base + MAP_ZOOM_STEP_PIVOT);
                        let _ = zoom_step(rax, factor, &pivot.0);
                        after_pan_or_zoom(base, rax, handler);
                        if !LOGGED_ZOOM.swap(true, Ordering::Relaxed) {
                            tracing::info!(
                                wheel_delta,
                                factor,
                                nx,
                                ny,
                                "mouse and keyboard: map zoomed at cursor"
                            );
                        }
                    }
                }
            }
        }
    });
}

// === Window-thread map pointer state and pad pulse emitter ===

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Press {
    A,
    B,
    X,
    LeftShoulder,
    RightShoulder,
    LeftTrigger,
    RightTrigger,
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    press: Press,
    start_us: u64,
    polls: u32,
}

/// One mouse button held on the map: where it went down and was last seen.
#[derive(Clone, Copy, Debug)]
struct Held {
    origin: (i32, i32),
    last: (i32, i32),
    last_norm: [f32; 2],
    dragged: bool,
}

#[derive(Debug)]
struct Ui {
    /// Whether the map was open at the last check.
    on_map: bool,
    lmb: Option<Held>,
    mmb: Option<Held>,
    /// Buttons held when the map opened: swallowed until released.
    swallow_lmb: bool,
    swallow_mmb: bool,
    swallow_rmb: bool,
    pulses: Vec<Pulse>,
}

impl Ui {
    const fn new() -> Self {
        Self {
            on_map: false,
            lmb: None,
            mmb: None,
            swallow_lmb: false,
            swallow_mmb: false,
            swallow_rmb: false,
            pulses: Vec::new(),
        }
    }

    fn push(&mut self, press: Press, now: u64) {
        self.pulses.retain(|p| p.press != press);
        self.pulses.push(Pulse {
            press,
            start_us: now,
            polls: 0,
        });
    }

    /// Follows the map opening and closing; returns `true` while open.
    fn sync(&mut self, on_map: bool) -> bool {
        if on_map != self.on_map {
            *self = Self::new();
            self.on_map = on_map;
            if on_map {
                // SAFETY: plain key state queries.
                let down = |vk: u16| unsafe {
                    windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState(i32::from(vk))
                        < 0
                };
                self.swallow_lmb = down(0x01);
                self.swallow_rmb = down(0x02);
                self.swallow_mmb = down(0x04);
            }
        }
        on_map
    }

    /// A move to `(x, y)`: returns `(dx, dy, prev_norm)` if dragging.
    fn moved(&mut self, x: i32, y: i32, norm: [f32; 2]) -> Option<(i32, i32, [f32; 2])> {
        let mut out = None;
        for held in [self.lmb.as_mut(), self.mmb.as_mut()].into_iter().flatten() {
            let step = if held.dragged {
                Some((x - held.last.0, y - held.last.1, held.last_norm))
            } else {
                let (dx, dy) = (x - held.origin.0, y - held.origin.1);
                (dx * dx + dy * dy >= MAP_DRAG_THRESHOLD_SQ).then(|| {
                    held.dragged = true;
                    (dx, dy, held.last_norm)
                })
            };
            if held.dragged {
                held.last = (x, y);
                held.last_norm = norm;
            }
            if out.is_none() {
                out = step;
            }
        }
        out
    }
}

fn client_norm(hwnd: HWND, x: i32, y: i32) -> Option<[f32; 2]> {
    let mut rect = RECT::default();
    // SAFETY: plain query on a live window.
    if unsafe { winmsg::GetClientRect(hwnd, &mut rect) } == 0 {
        return None;
    }
    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
    (w > 0 && h > 0).then(|| {
        [
            (x as f32 / w as f32).clamp(0.0, 1.0),
            (y as f32 / h as f32).clamp(0.0, 1.0),
        ]
    })
}

fn queue_drag(dx: i32, dy: i32, prev_norm: [f32; 2], cur_norm: [f32; 2]) {
    let mut step = lock(&DRAG_STEP);
    match step.as_mut() {
        Some(s) => {
            s.cur_norm = cur_norm;
            s.dx_px = s.dx_px.saturating_add(dx);
            s.dy_px = s.dy_px.saturating_add(dy);
        }
        None => {
            *step = Some(DragStep {
                prev_norm,
                cur_norm,
                dx_px: dx,
                dy_px: dy,
            })
        }
    }
}

fn merge_touchpad_pan(pending: &mut Option<DragStep>, delta_nx: f32, delta_ny: f32) {
    if !delta_nx.is_finite() || !delta_ny.is_finite() || (delta_nx == 0.0 && delta_ny == 0.0) {
        return;
    }
    const SAFE_X: (f32, f32) = (0.05, 0.95);
    const SAFE_Y: (f32, f32) = (0.15, 0.95);
    let step_x = (delta_nx * TOUCHPAD_FALLBACK_PX).round() as i32;
    let step_y = (delta_ny * TOUCHPAD_FALLBACK_PX).round() as i32;

    if let Some(existing) = pending.as_mut() {
        existing.cur_norm[0] = (existing.cur_norm[0] + delta_nx).clamp(SAFE_X.0, SAFE_X.1);
        existing.cur_norm[1] = (existing.cur_norm[1] + delta_ny).clamp(SAFE_Y.0, SAFE_Y.1);
        existing.dx_px = existing.dx_px.saturating_add(step_x);
        existing.dy_px = existing.dy_px.saturating_add(step_y);
    } else {
        const CENTER: [f32; 2] = [0.5, 0.5];
        *pending = Some(DragStep {
            prev_norm: CENTER,
            cur_norm: [
                (CENTER[0] + delta_nx).clamp(SAFE_X.0, SAFE_X.1),
                (CENTER[1] + delta_ny).clamp(SAFE_Y.0, SAFE_Y.1),
            ],
            dx_px: step_x,
            dy_px: step_y,
        });
    }
}

fn recenter_virtual_reticle() {
    clear_pointer_cursor();
    let center_bits = 0.5_f32.to_bits();
    CURSOR_NX.store(center_bits, Ordering::Relaxed);
    CURSOR_NY.store(center_bits, Ordering::Relaxed);
}

/// Feeds a normalized DualSense/DualShock touchpad pan delta to the open world map.
pub(crate) fn on_touchpad_drag(delta_x: f32, delta_y: f32) {
    if MAP_IMAGE_BASE.load(Ordering::Acquire) == 0 || !map_is_open() {
        return;
    }
    let valid_nonzero =
        delta_x.is_finite() && delta_y.is_finite() && (delta_x != 0.0 || delta_y != 0.0);
    if !valid_nonzero {
        return;
    }
    recenter_virtual_reticle();
    let mut slot = lock(&DRAG_STEP);
    merge_touchpad_pan(&mut slot, delta_x, delta_y);
}

/// Feeds a DualSense/DualShock touchpad pinch-zoom delta (120 units = 1 wheel notch)
/// pivoted at the viewport center while the world map is open.
pub(crate) fn on_touchpad_zoom(scroll_units: i32) {
    if scroll_units == 0 || MAP_IMAGE_BASE.load(Ordering::Acquire) == 0 || !map_is_open() {
        return;
    }
    recenter_virtual_reticle();
    let zoom_ready = ZOOM_OK.load(Ordering::Relaxed);
    if zoom_ready {
        WHEEL_DELTA.fetch_add(scroll_units, Ordering::Relaxed);
    }
}

fn mouse_hooks_ready() -> bool {
    MAP_IMAGE_BASE.load(Ordering::Relaxed) != 0
        && ENABLED.load(Ordering::Relaxed)
        && !matches!(*STEER_POLICY, MapSteerPolicy::Inactive)
}

/// Processes window mouse messages on the window thread while the map is open.
pub(crate) fn on_message(hwnd: HWND, message: u32, wparam: usize, lparam: isize) {
    if !mouse_hooks_ready() {
        return;
    }
    let mut ui = lock(&UI);
    if !ui.sync(is_map_active()) {
        return;
    }
    let (x, y) = (
        (lparam & 0xffff) as i16 as i32,
        ((lparam >> 16) & 0xffff) as i16 as i32,
    );
    let now = now_us();
    match message {
        winmsg::WM_MOUSEMOVE => {
            let Some(norm) = client_norm(hwnd, x, y) else {
                return;
            };
            CURSOR_NX.store(norm[0].to_bits(), Ordering::Relaxed);
            CURSOR_NY.store(norm[1].to_bits(), Ordering::Relaxed);
            set_pointer_cursor(true);
            if let Some((dx, dy, prev_norm)) = ui.moved(x, y, norm)
                && (dx != 0 || dy != 0)
            {
                queue_drag(dx, dy, prev_norm, norm);
            }
        }
        winmsg::WM_LBUTTONDOWN | winmsg::WM_MBUTTONDOWN => {
            let norm = client_norm(hwnd, x, y).unwrap_or_else(cursor_norm);
            CURSOR_NX.store(norm[0].to_bits(), Ordering::Relaxed);
            CURSOR_NY.store(norm[1].to_bits(), Ordering::Relaxed);
            set_pointer_cursor(true);
            let held = Some(Held {
                origin: (x, y),
                last: (x, y),
                last_norm: norm,
                dragged: false,
            });
            if message == winmsg::WM_LBUTTONDOWN {
                if !ui.swallow_lmb {
                    ui.lmb = held;
                }
            } else if !ui.swallow_mmb {
                ui.mmb = held;
            }
        }
        winmsg::WM_LBUTTONUP => {
            ui.swallow_lmb = false;
            if let Some(held) = ui.lmb.take()
                && !held.dragged
            {
                ui.push(Press::A, now);
            }
        }
        winmsg::WM_MBUTTONUP => {
            ui.swallow_mmb = false;
            if let Some(held) = ui.mmb.take()
                && !held.dragged
            {
                ui.push(Press::X, now);
            }
        }
        winmsg::WM_RBUTTONDOWN => {
            if !ui.swallow_rmb {
                ui.push(Press::B, now);
            }
        }
        winmsg::WM_RBUTTONUP => ui.swallow_rmb = false,
        winmsg::WM_XBUTTONDOWN => match (wparam >> 16) & 0xffff {
            1 => ui.push(Press::LeftShoulder, now),
            2 => ui.push(Press::RightShoulder, now),
            _ => {}
        },
        winmsg::WM_MOUSEWHEEL => {
            let scroll = decode_wheel_scroll(wparam, *WHEEL_INVERT);
            let pulses_only = matches!(*STEER_POLICY, MapSteerPolicy::WheelPulses);
            if !pulses_only {
                set_pointer_cursor(true);
            }
            if !pulses_only && ZOOM_OK.load(Ordering::Relaxed) {
                WHEEL_DELTA.fetch_add(scroll, Ordering::Relaxed);
            } else if let Some(trigger) = scroll_to_zoom_trigger(scroll) {
                // Fall back to emulated trigger presses in wheel-only mode or without zoom hook.
                ui.push(trigger, now);
            }
        }
        _ => {}
    }
}

/// Extracts signed wheel rotation units from `WM_MOUSEWHEEL`'s high `wparam` word,
/// flipping sign when `PEGASUS_MAP_WHEEL_INVERT=1`.
fn decode_wheel_scroll(wparam: usize, invert: bool) -> i32 {
    let raw = ((wparam >> 16) as u16) as i16;
    let units = i32::from(raw);
    if invert { -units } else { units }
}

/// Converts a scroll direction into a single right-trigger (zoom in) or left-trigger
/// (zoom out / exit interior) pulse for wheel-only mode.
fn scroll_to_zoom_trigger(scroll_units: i32) -> Option<Press> {
    if scroll_units > 0 {
        Some(Press::RightTrigger)
    } else if scroll_units < 0 {
        Some(Press::LeftTrigger)
    } else {
        None
    }
}

/// Clears pending map button/drag state when the window loses focus.
pub(crate) fn on_focus_lost() {
    let mut ui = lock(&UI);
    let on_map = ui.on_map;
    *ui = Ui::new();
    ui.on_map = on_map;
    *lock(&DRAG_STEP) = None;
    WHEEL_DELTA.store(0, Ordering::Relaxed);
}

/// Returns active map click pulses for one pad poll.
pub(crate) fn pad() -> MapPad {
    let mut pad = MapPad::default();
    if !mouse_hooks_ready() {
        return pad;
    }
    let mut ui = lock(&UI);
    if !ui.sync(is_map_active()) {
        return pad;
    }
    let now = now_us();
    ui.pulses.retain(|p| {
        let age = now.saturating_sub(p.start_us);
        age < PULSE_MAX_US && (age < PULSE_MIN_US || p.polls < PULSE_MIN_POLLS)
    });
    for p in &mut ui.pulses {
        p.polls += 1;
        match p.press {
            Press::A => pad.a = true,
            Press::B => pad.b = true,
            Press::X => pad.x = true,
            Press::LeftShoulder => pad.left_shoulder = true,
            Press::RightShoulder => pad.right_shoulder = true,
            Press::LeftTrigger => pad.left_trigger = true,
            Press::RightTrigger => pad.right_trigger = true,
        }
    }
    pad
}

/// Installs the world map mouse hooks on build 1.0.2.1 (all prologues verified).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    let policy_allowed = !matches!(*STEER_POLICY, MapSteerPolicy::Inactive);
    let wanted = policy_allowed && crate::modules::gameinput::mouse::map_mouse_enabled();
    ENABLED.store(wanted, Ordering::Release);
    let kbm_mode = !matches!(
        crate::modules::gameinput::mouse::controls_mode(),
        crate::modules::gameinput::mouse::ControlsMode::Pad
    );
    let should_hook = policy_allowed
        && (kbm_mode || crate::modules::gameinput::playstation_touchpad_map_enabled());
    if !should_hook {
        return;
    }
    if !bytes_match(base, MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE)
        || !bytes_match(base, MAP_BIND_INPUT, &MAP_BIND_PROLOGUE)
        || !bytes_match(base, MAP_DTOR_ENTRY, &MAP_DTOR_PROLOGUE)
    {
        tracing::info!("mouse and keyboard: not build 1.0.2.1's map: no mouse on the map");
        return;
    }
    MAP_IMAGE_BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the prologue.
    if let Err(e) = unsafe {
        callhook::hook_entry(
            base + MAP_UPDATE_ENTRY,
            &MAP_UPDATE_PROLOGUE,
            map_update_entered,
        )
    } {
        MAP_IMAGE_BASE.store(0, Ordering::Release);
        tracing::warn!(error = %e, "mouse and keyboard: no mouse on the map (its update differs)");
        return;
    }
    // SAFETY: as above, each checked.
    unsafe {
        if let Err(e) =
            callhook::hook_entry(base + MAP_BIND_INPUT, &MAP_BIND_PROLOGUE, map_bind_entered)
        {
            tracing::warn!(error = %e, "mouse and keyboard: map bind hook not placed");
        }
        if bytes_match(base, MAP_UNBIND_INPUT, &MAP_UNBIND_CHECK)
            && let Err(e) = callhook::hook_entry(
                base + MAP_UNBIND_INPUT,
                &MAP_UNBIND_PROLOGUE,
                map_unbind_or_dtor_entered,
            )
        {
            tracing::warn!(error = %e, "mouse and keyboard: map unbind hook not placed");
        }
        if let Err(e) = callhook::hook_entry(
            base + MAP_DTOR_ENTRY,
            &MAP_DTOR_PROLOGUE,
            map_unbind_or_dtor_entered,
        ) {
            tracing::warn!(error = %e, "mouse and keyboard: map destructor hook not placed");
        }
    }
    if !bytes_match(base, MAP_ADD_TARGET_DELTA, &MAP_ADD_TARGET_DELTA_PROLOGUE) {
        tracing::warn!(
            "mouse and keyboard: map pan call differs: clicks only, no cursor/drag/wheel zoom"
        );
        return;
    }
    let stub = match callhook::after_stub(map_cam_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse and keyboard: map cursor, drag and zoom off (after_stub failed)");
            return;
        }
    };
    MAP_CAM_AFTER.store(stub, Ordering::Relaxed);
    // SAFETY: the caller's promise; `redirect_call` checks the call's target.
    if let Err(e) = unsafe {
        callhook::redirect_call(
            base + MAP_GET_CAM_SITE,
            base + MAP_GET_CAM_TARGET,
            map_get_cam_before,
        )
    } {
        tracing::warn!(error = %e, "mouse and keyboard: map cursor, drag and zoom off (call site differs)");
        return;
    }
    let zoom_ok = bytes_match(base, MAP_ZOOM_STEP_PIVOT, &MAP_ZOOM_STEP_PIVOT_PROLOGUE);
    ZOOM_OK.store(zoom_ok, Ordering::Release);
    let raycast_ok = bytes_match(
        base,
        MAP_SCREEN_NORM_TO_WORLD,
        &MAP_SCREEN_NORM_TO_WORLD_PROLOGUE,
    );
    RAYCAST_OK.store(raycast_ok, Ordering::Release);
    let helpers_ok = bytes_match(base, MAP_SET_INTERIOR_MODE, &MAP_SET_INTERIOR_MODE_PROLOGUE)
        && bytes_match(base, MAP_ON_DRAG_POST, &MAP_ON_DRAG_POST_PROLOGUE)
        && bytes_match(base, MAP_SET_CURSOR_NORM, &MAP_SET_CURSOR_NORM_PROLOGUE)
        && bytes_match(base, MAP_INIT_CURSOR, &MAP_INIT_CURSOR_PROLOGUE)
        && bytes_match(base, MAP_SET_CURSOR_ACTIVE, &MAP_SET_CURSOR_ACTIVE_PROLOGUE)
        && bytes_match(base, MAP_MARK_PANNED, &MAP_MARK_PANNED_PROLOGUE)
        && bytes_match(base, MAP_MGR_RESET_IDLE, &MAP_MGR_RESET_IDLE_PROLOGUE);
    HELPERS_OK.store(helpers_ok, Ordering::Release);
    let cursor_kept = helpers_ok
        // SAFETY: the caller's promise; `redirect_call` checks the call's target.
        && match unsafe {
            callhook::redirect_call(base + MAP_CENTER_CURSOR_SITE, base + MAP_SET_CURSOR_NORM, map_center_cursor_before)
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(error = %e, "mouse and keyboard: map cursor centring hook not placed");
                false
            }
        };
    println!(
        "map mouse      hooks installed at {:#x} (enabled={wanted}, zoom={zoom_ok}, raycast={raycast_ok}, cursor={cursor_kept})",
        PREFERRED + MAP_GET_CAM_SITE
    );
    tracing::info!(
        at = format_args!("{:#x}", PREFERRED + MAP_GET_CAM_SITE),
        enabled = wanted,
        zoom_ok,
        raycast_ok,
        helpers_ok,
        cursor_kept,
        drag_sens = *DRAG_SENS,
        "mouse and keyboard: map mouse hooks installed (click = A, drag pans, wheel zooms, right click = B)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steer_policy_parses_off_wheel_and_full() {
        assert_eq!(MapSteerPolicy::parse(None), MapSteerPolicy::FullPointer);
        assert_eq!(MapSteerPolicy::parse(Some("")), MapSteerPolicy::FullPointer);
        assert_eq!(
            MapSteerPolicy::parse(Some("1")),
            MapSteerPolicy::FullPointer
        );
        assert_eq!(MapSteerPolicy::parse(Some(" 0 ")), MapSteerPolicy::Inactive);
        assert_eq!(
            MapSteerPolicy::parse(Some("wheel")),
            MapSteerPolicy::WheelPulses
        );
        assert_eq!(
            MapSteerPolicy::parse(Some("Wheel ")),
            MapSteerPolicy::WheelPulses
        );
    }

    #[test]
    fn wheel_scroll_decodes_notches_inversion_and_trigger_pulses() {
        let pack_wparam =
            |notches: i16, low_flags: usize| (usize::from(notches as u16) << 16) | low_flags;
        assert_eq!(decode_wheel_scroll(pack_wparam(120, 0), false), 120);
        assert_eq!(decode_wheel_scroll(pack_wparam(-120, 0), false), -120);
        assert_eq!(decode_wheel_scroll(pack_wparam(120, 0x0001), false), 120);
        assert_eq!(decode_wheel_scroll(pack_wparam(360, 0), false), 360);
        assert_eq!(decode_wheel_scroll(pack_wparam(-30, 0), false), -30);
        assert_eq!(decode_wheel_scroll(pack_wparam(120, 0), true), -120);
        assert_eq!(decode_wheel_scroll(pack_wparam(-240, 0), true), 240);

        assert_eq!(scroll_to_zoom_trigger(120), Some(Press::RightTrigger));
        assert_eq!(scroll_to_zoom_trigger(30), Some(Press::RightTrigger));
        assert_eq!(scroll_to_zoom_trigger(-120), Some(Press::LeftTrigger));
        assert_eq!(scroll_to_zoom_trigger(0), None);
        // Several notches in one message are still one press each way.
        assert_eq!(scroll_to_zoom_trigger(360), Some(Press::RightTrigger));
        assert_eq!(scroll_to_zoom_trigger(-240), Some(Press::LeftTrigger));

        let mut state = Ui::new();
        state.push(Press::RightTrigger, 100);
        state.push(Press::RightTrigger, 250);
        assert_eq!(state.pulses.len(), 1);
        assert_eq!(state.pulses[0].start_us, 250);

        // From the very start of the clock, too: the second push restarts the pulse.
        let mut early = Ui::new();
        early.push(Press::RightTrigger, 0);
        early.push(Press::RightTrigger, 10);
        assert_eq!(early.pulses.len(), 1);
        assert_eq!(early.pulses[0].start_us, 10);
    }

    #[test]
    fn a_short_press_is_no_drag() {
        let mut state = Ui::new();
        state.lmb = Some(Held {
            origin: (100, 100),
            last: (100, 100),
            last_norm: [0.5, 0.5],
            dragged: false,
        });
        assert_eq!(state.moved(102, 102, [0.5, 0.5]), None);
        assert!(!state.lmb.unwrap().dragged);
    }

    #[test]
    fn a_long_move_drags_from_the_origin_then_steps() {
        let mut state = Ui::new();
        state.lmb = Some(Held {
            origin: (100, 100),
            last: (100, 100),
            last_norm: [0.1, 0.1],
            dragged: false,
        });
        assert_eq!(state.moved(105, 100, [0.2, 0.1]), Some((5, 0, [0.1, 0.1])));
        assert_eq!(state.moved(107, 103, [0.3, 0.2]), Some((2, 3, [0.2, 0.1])));
    }

    #[test]
    fn the_drag_turns_with_the_map() {
        let d = map_drag_world_delta(10, 0, 0.0, 1.0, 1.0, false);
        assert!((d[0] + 10.0).abs() < 1e-4 && d[1].abs() < 1e-4);
        let d = map_drag_world_delta(10, 0, 90.0, 1.0, 1.0, false);
        assert!(d[0].abs() < 1e-3 && (d[1] - 10.0).abs() < 1e-3);
    }

    #[test]
    fn clamp_drag_ray_pair_re_centers_edge_drags() {
        let (a, b) = clamp_drag_ray_pair([0.5, 0.5], [0.6, 0.6]);
        assert_eq!((a, b), ([0.5, 0.5], [0.6, 0.6]));
        let (a, b) = clamp_drag_ray_pair([0.0, 0.0], [0.2, 0.1]);
        assert!((a[0] - 0.4).abs() < 1e-5 && (b[0] - 0.6).abs() < 1e-5);
        assert!((a[1] - 0.45).abs() < 1e-5 && (b[1] - 0.55).abs() < 1e-5);
    }

    #[test]
    fn touchpad_pan_merges_steps_clamps_bounds_and_ignores_invalid() {
        let mut pending = None;
        merge_touchpad_pan(&mut pending, 0.1, -0.05);
        merge_touchpad_pan(&mut pending, 0.15, -0.05);
        let merged = pending.expect("pan step stored");
        assert_eq!(merged.prev_norm, [0.5, 0.5]);
        assert!((merged.cur_norm[0] - 0.75).abs() < 1e-5);
        assert!((merged.cur_norm[1] - 0.40).abs() < 1e-5);
        assert_eq!(merged.dx_px, 320);
        assert_eq!(merged.dy_px, -128);

        merge_touchpad_pan(&mut pending, 4.0, -4.0);
        let clamped = pending.expect("clamped pan");
        assert_eq!(clamped.cur_norm, [0.95_f32, 0.15_f32]);

        merge_touchpad_pan(&mut pending, f32::NAN, 0.1);
        merge_touchpad_pan(&mut pending, 0.0, 0.0);
        assert_eq!(pending.unwrap().cur_norm, [0.95, 0.15]);
    }
}
