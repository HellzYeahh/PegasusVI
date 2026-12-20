//! Native PC mouse & DualSense touchpad navigation for GTA VI build 1.0.2.1's
//! interactive world map (`PEGASUS_MAP_MOUSE=0|wheel|1`, live toggleable in
//! `F1 -> Controls -> Map Mouse`).
//!
//! When active in full-pointer mode:
//! - Cursor capture unlocks while the map is visible and the map reticle follows
//!   the OS pointer directly.
//! - Left click (without dragging) pulses `A`; middle click pulses `X`; right
//!   click pulses `B`; side buttons pulse `LB` / `RB`.
//! - Left or middle drag pans 1:1 via the title's screen-to-world raycast (with
//!   heading/zoom fallback), honoring `PEGASUS_MAP_DRAG_SENS` and `PEGASUS_MAP_DRAG_INVERT`.
//! - Scroll wheel zooms smoothly around the cursor pivot (or exits an interior
//!   view on scroll down), honoring `PEGASUS_MAP_WHEEL_INVERT`.
//!
//! In `PEGASUS_MAP_MOUSE=wheel` mode, cursor capture remains active and scroll
//! ticks emit trigger zoom pulses while keyboard bindings pan.

use std::sync::{
    LazyLock, Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering},
};
use std::time::Instant;

use pegasus_loader::callhook::{self, Regs, redirect_call};
use windows_sys::Win32::Foundation as win_found;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;

/// Map click / scroll-pulse buttons merged into the emulated pad each poll.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub(crate) struct MapPadButtons {
    pub a: bool,
    pub b: bool,
    pub x: bool,
    pub lb: bool,
    pub rb: bool,
    pub lt: bool,
    pub rt: bool,
}

/// Verified build 1.0.2.1 RVAs and prologues for the map input handler and `MapCam`.
mod map_abi {
    pub const PREF_IMAGE_BASE: usize = 0x1_4000_0000;

    pub const MGR_GLOBAL_RVA: usize = 0x074f_c260;
    pub const HANDLER_VTABLE_RVA: usize = 0x061b_ae50;

    pub const HANDLER_UPDATE_RVA: usize = 0x0232_2ea0;
    pub const HANDLER_UPDATE_SIG: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];

    pub const HANDLER_BIND_RVA: usize = 0x0232_3df0;
    pub const HANDLER_BIND_SIG: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];

    pub const HANDLER_UNBIND_RVA: usize = 0x0232_2a20;
    pub const HANDLER_UNBIND_PATCH: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
    pub const HANDLER_UNBIND_VERIFY: [u8; 10] =
        [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0x79, 0x48, 0x00];

    pub const HANDLER_DTOR_RVA: usize = 0x0232_2dc0;
    pub const HANDLER_DTOR_SIG: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];

    pub const GET_CAM_CALLSITE_RVA: usize = 0x0232_2ec3;
    pub const GET_CAM_TARGET_RVA: usize = 0x0232_4020;
    pub const CENTER_CURSOR_CALLSITE_RVA: usize = 0x0232_3392;

    pub const CAM_ADD_DELTA_RVA: usize = 0x022d_aac0;
    pub const CAM_ADD_DELTA_SIG: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x60];

    pub const CAM_ZOOM_PIVOT_RVA: usize = 0x022d_af20;
    pub const CAM_ZOOM_PIVOT_SIG: [u8; 12] = [
        0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xc0, 0x01, 0x00, 0x00, 0x00,
    ];

    pub const SCREEN_TO_WORLD_RVA: usize = 0x022d_a8c0;
    pub const SCREEN_TO_WORLD_SIG: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce];

    pub const SET_INTERIOR_RVA: usize = 0x022d_a980;
    pub const SET_INTERIOR_SIG: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48];

    pub const POST_DRAG_RVA: usize = 0x022c_9be0;
    pub const POST_DRAG_SIG: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x40, 0xc4, 0xe2, 0x79];

    pub const SET_CURSOR_NORM_RVA: usize = 0x0232_46d0;
    pub const SET_CURSOR_NORM_SIG: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5];

    pub const INIT_CURSOR_RVA: usize = 0x0232_4060;
    pub const INIT_CURSOR_SIG: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89];

    pub const SET_CURSOR_ACTIVE_RVA: usize = 0x0232_40c0;
    pub const SET_CURSOR_ACTIVE_SIG: [u8; 8] = [0x48, 0x81, 0xc1, 0x59, 0x01, 0x00, 0x00, 0x45];

    pub const MARK_PANNED_RVA: usize = 0x0232_4120;
    pub const MARK_PANNED_SIG: [u8; 8] = [0x38, 0x91, 0x5b, 0x01, 0x00, 0x00, 0x75, 0x01];

    pub const RESET_IDLE_RVA: usize = 0x022d_dfc0;
    pub const RESET_IDLE_SIG: [u8; 8] = [0xc7, 0x81, 0xb8, 0x04, 0x00, 0x00, 0x00, 0x00];
}

const STALE_UPDATE_US: u64 = 250_000;
const BASE_DRAG_SENS: f32 = 2.5;
const DRAG_SENS_MIN: f32 = 0.05;
const DRAG_SENS_MAX: f32 = 50.0;
const DRAG_START_DIST_SQ: i32 = 16;
const PULSE_MIN_HOLD_US: u64 = 60_000;
const PULSE_MIN_TICKS: u32 = 2;
const PULSE_MAX_HOLD_US: u64 = 150_000;
const TOUCHPAD_PIXEL_SCALE: f32 = 1280.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PointerPolicy {
    Disabled,
    WheelOnly,
    Full,
}

impl PointerPolicy {
    fn decode(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("0") => Self::Disabled,
            Some(tok) if tok.eq_ignore_ascii_case("wheel") => Self::WheelOnly,
            _ => Self::Full,
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Vec4Aligned([f32; 4]);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PanDelta {
    start_norm: [f32; 2],
    end_norm: [f32; 2],
    delta_x_px: i32,
    delta_y_px: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapButton {
    A,
    B,
    X,
    Lb,
    Rb,
    Lt,
    Rt,
}

#[derive(Clone, Copy, Debug)]
struct ActivePulse {
    button: MapButton,
    issued_us: u64,
    delivered_polls: u32,
}

#[derive(Clone, Copy, Debug)]
struct DragAnchor {
    down_px: (i32, i32),
    prev_px: (i32, i32),
    last_uv: [f32; 2],
    dragging: bool,
}

impl DragAnchor {
    fn start(x: i32, y: i32, norm: [f32; 2]) -> Self {
        Self {
            down_px: (x, y),
            prev_px: (x, y),
            last_uv: norm,
            dragging: false,
        }
    }

    fn advance(&mut self, x: i32, y: i32, norm: [f32; 2]) -> Option<(i32, i32, [f32; 2])> {
        let step = if self.dragging {
            Some((x - self.prev_px.0, y - self.prev_px.1, self.last_uv))
        } else {
            let dx = x - self.down_px.0;
            let dy = y - self.down_px.1;
            if dx * dx + dy * dy >= DRAG_START_DIST_SQ {
                self.dragging = true;
                Some((dx, dy, self.last_uv))
            } else {
                None
            }
        };
        if self.dragging {
            self.prev_px = (x, y);
            self.last_uv = norm;
        }
        step
    }
}

#[derive(Debug, Default)]
struct PointerSession {
    map_open: bool,
    left_hold: Option<DragAnchor>,
    middle_hold: Option<DragAnchor>,
    ignore_left: bool,
    ignore_middle: bool,
    ignore_right: bool,
    queued_pulses: Vec<ActivePulse>,
}

impl PointerSession {
    const fn empty() -> Self {
        Self {
            map_open: false,
            left_hold: None,
            middle_hold: None,
            ignore_left: false,
            ignore_middle: false,
            ignore_right: false,
            queued_pulses: Vec::new(),
        }
    }

    fn enqueue_pulse(&mut self, button: MapButton, stamp_us: u64) {
        self.queued_pulses.retain(|entry| entry.button != button);
        self.queued_pulses.push(ActivePulse {
            button,
            issued_us: stamp_us,
            delivered_polls: 0,
        });
    }

    fn synchronize_open(&mut self, open_now: bool) -> bool {
        if open_now != self.map_open {
            *self = Self::empty();
            self.map_open = open_now;
            if open_now {
                let is_held = |vk: i32| -> bool {
                    // SAFETY: Pure Win32 async button state query.
                    unsafe { GetAsyncKeyState(vk) < 0 }
                };
                self.ignore_left = is_held(0x01);
                self.ignore_right = is_held(0x02);
                self.ignore_middle = is_held(0x04);
            }
        }
        open_now
    }

    fn handle_pointer_move(
        &mut self,
        x: i32,
        y: i32,
        norm: [f32; 2],
    ) -> Option<(i32, i32, [f32; 2])> {
        let mut first_step = None;
        for slot in [self.left_hold.as_mut(), self.middle_hold.as_mut()]
            .into_iter()
            .flatten()
        {
            if let Some(step) = slot.advance(x, y, norm)
                && first_step.is_none()
            {
                first_step = Some(step);
            }
        }
        first_step
    }
}

fn env_equals(name: &str, expected: &str) -> bool {
    pegasus_core::env::var(name).is_ok_and(|raw| raw.trim() == expected)
}

static POLICY: LazyLock<PointerPolicy> = LazyLock::new(|| {
    let raw = pegasus_core::env::var("PEGASUS_MAP_MOUSE").ok();
    PointerPolicy::decode(raw.as_deref())
});
static INVERT_WHEEL: LazyLock<bool> = LazyLock::new(|| env_equals("PEGASUS_MAP_WHEEL_INVERT", "1"));
static INVERT_DRAG: LazyLock<bool> = LazyLock::new(|| env_equals("PEGASUS_MAP_DRAG_INVERT", "1"));
static DRAG_SCALE: LazyLock<f32> = LazyLock::new(|| {
    pegasus_core::env::var("PEGASUS_MAP_DRAG_SENS")
        .ok()
        .and_then(|raw| raw.trim().parse::<f32>().ok().filter(|n| n.is_finite()))
        .unwrap_or(BASE_DRAG_SENS)
        .clamp(DRAG_SENS_MIN, DRAG_SENS_MAX)
});

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static LIVE_ENABLED: AtomicBool = AtomicBool::new(true);
static CAM_RET_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_HANDLER: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_CAM: AtomicUsize = AtomicUsize::new(0);
static LAST_TICK_US: AtomicU64 = AtomicU64::new(0);
static HAS_ZOOM_FN: AtomicBool = AtomicBool::new(false);
static HAS_HELPER_FNS: AtomicBool = AtomicBool::new(false);
static HAS_RAYCAST_FN: AtomicBool = AtomicBool::new(false);
static ONCE_LOG_OPEN: AtomicBool = AtomicBool::new(false);
static ONCE_LOG_DRAG: AtomicBool = AtomicBool::new(false);
static ONCE_LOG_ZOOM: AtomicBool = AtomicBool::new(false);

static RETICLE_X_BITS: AtomicU32 = AtomicU32::new(0x3f00_0000);
static RETICLE_Y_BITS: AtomicU32 = AtomicU32::new(0x3f00_0000);
static RETICLE_TRACKING: AtomicBool = AtomicBool::new(false);
static QUEUED_WHEEL: AtomicI32 = AtomicI32::new(0);
static QUEUED_PAN: Mutex<Option<PanDelta>> = Mutex::new(None);
static SESSION: Mutex<PointerSession> = Mutex::new(PointerSession::empty());

thread_local! {
    static CAM_CALL_STACK: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn acquire<T>(mtx: &Mutex<T>) -> MutexGuard<'_, T> {
    mtx.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn clock_us() -> u64 {
    static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);
    EPOCH.elapsed().as_micros() as u64
}

#[inline]
fn valid_ptr(addr: u64) -> bool {
    addr >= 0x1_0000 && (addr >> 47) == 0 && (addr & 3) == 0
}

fn prologue_equals(base: usize, rva: usize, expected: &[u8]) -> bool {
    let Some(end) = rva.checked_add(expected.len()) else {
        return false;
    };
    if end > crate::runtime::image_size(base) {
        return false;
    }
    // SAFETY: Verified `[base + rva, base + end)` fits inside the mapped image.
    let actual = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
    actual == expected
}

/// Reports whether `PEGASUS_MAP_MOUSE=wheel` is active so cursor capture stays locked on the map.
pub(crate) fn wheel_pulses_only() -> bool {
    LIVE_ENABLED.load(Ordering::Relaxed) && *POLICY == PointerPolicy::WheelOnly
}

/// Reports whether world-map mouse hooks were installed cleanly.
pub fn hook_installed() -> bool {
    IMAGE_BASE.load(Ordering::Acquire) != 0
}

/// Toggles native map mouse support live from `F1 -> Controls`.
pub fn set_enabled(on: bool) {
    LIVE_ENABLED.store(on, Ordering::Release);
    if !on {
        reset_on_focus_loss();
        RETICLE_TRACKING.store(false, Ordering::Relaxed);
    }
}

fn current_reticle_norm() -> [f32; 2] {
    [
        f32::from_bits(RETICLE_X_BITS.load(Ordering::Relaxed)),
        f32::from_bits(RETICLE_Y_BITS.load(Ordering::Relaxed)),
    ]
}

fn store_reticle_norm(norm: [f32; 2]) {
    RETICLE_X_BITS.store(norm[0].to_bits(), Ordering::Relaxed);
    RETICLE_Y_BITS.store(norm[1].to_bits(), Ordering::Relaxed);
}

fn reset_reticle_center() {
    RETICLE_TRACKING.store(false, Ordering::Relaxed);
    store_reticle_norm([0.5, 0.5]);
}

/// Title-side map object inspection and verified FFI helper calls.
#[derive(Clone, Copy)]
struct MapTitleBridge {
    base: usize,
}

impl MapTitleBridge {
    unsafe fn deref_holder(holder_ptr: u64) -> Option<u64> {
        if !valid_ptr(holder_ptr) {
            return None;
        }
        // SAFETY: Validated widget holder (`+0x10` points to `fwuiWidget*`).
        let widget = unsafe { ((holder_ptr + 0x10) as *const u64).read_unaligned() };
        valid_ptr(widget).then_some(widget)
    }

    unsafe fn widget_shown(widget: u64) -> bool {
        if !valid_ptr(widget) {
            return false;
        }
        // SAFETY: Validated `fwuiWidget*` pointer.
        unsafe {
            let vtbl = (widget as *const u64).read_unaligned();
            if !valid_ptr(vtbl) {
                return false;
            }
            let flags = ((widget + 0x148) as *const u32).read_unaligned();
            let flag_a = ((widget + 0x153) as *const u8).read();
            let flag_b = ((widget + 0x155) as *const u8).read();
            (flags & 0x400) == 0 && flag_a == 1 && flag_b == 1
        }
    }

    unsafe fn handler_is_bound(self, handler: u64) -> bool {
        if self.base == 0 || !valid_ptr(handler) {
            return false;
        }
        let expected_vtbl = (self.base + map_abi::HANDLER_VTABLE_RVA) as u64;
        // SAFETY: Validated handler pointer and vtable check.
        unsafe {
            let vtbl = (handler as *const u64).read_unaligned();
            let active_byte = ((handler + 0x3c) as *const u8).read();
            let binding_ptr = ((handler + 0x48) as *const u64).read_unaligned();
            vtbl == expected_vtbl && active_byte != 0 && valid_ptr(binding_ptr)
        }
    }

    unsafe fn map_visible(self, handler: u64, cam_hint: u64, fresh: bool) -> bool {
        if !fresh {
            return false;
        }
        // SAFETY: Validates handler and `MapCam` widget before reading viewport context.
        unsafe {
            if !self.handler_is_bound(handler) {
                return false;
            }
            let cam_ptr = if valid_ptr(cam_hint) && (cam_hint & 0x0f) == 0 {
                cam_hint
            } else {
                let holder = ((handler + 0x30) as *const u64).read_unaligned();
                let Some(resolved) = Self::deref_holder(holder) else {
                    return false;
                };
                resolved
            };
            Self::widget_shown(cam_ptr)
                && valid_ptr(((cam_ptr + 0x1c0) as *const u64).read_unaligned())
        }
    }

    unsafe fn activate_cursor_if_needed(self, handler: u64) {
        if !HAS_HELPER_FNS.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: Verified prologues on the map thread.
        unsafe {
            let cursor_active = ((handler + 0x159) as *const u8).read();
            if cursor_active == 0 {
                let init_fn: unsafe extern "C" fn(u64) =
                    std::mem::transmute(self.base + map_abi::INIT_CURSOR_RVA);
                let active_fn: unsafe extern "C" fn(u64, u8) =
                    std::mem::transmute(self.base + map_abi::SET_CURSOR_ACTIVE_RVA);
                init_fn(handler);
                active_fn(handler, 1);
            }
        }
    }

    unsafe fn set_cursor_active(self, handler: u64, active: u8) {
        // SAFETY: Verified prologue at install.
        unsafe {
            let active_fn: unsafe extern "C" fn(u64, u8) =
                std::mem::transmute(self.base + map_abi::SET_CURSOR_ACTIVE_RVA);
            active_fn(handler, active);
        }
    }

    unsafe fn set_cursor_norm(self, handler: u64, norm: &[f32; 2]) {
        // SAFETY: Verified prologue at install.
        unsafe {
            let norm_fn: unsafe extern "C" fn(u64, *const [f32; 2]) =
                std::mem::transmute(self.base + map_abi::SET_CURSOR_NORM_RVA);
            norm_fn(handler, norm);
        }
    }

    unsafe fn stop_pan_easing(cam_ptr: u64) {
        // SAFETY: Live `MapCam*` on the title map thread.
        unsafe {
            if ((cam_ptr + 0x350) as *const u32).read_unaligned() != 0 {
                ((cam_ptr + 0x350) as *mut u32).write_unaligned(0);
                ((cam_ptr + 0x478) as *mut u32).write_unaligned(0);
            }
        }
    }

    unsafe fn mark_activity(self, handler: u64) {
        if !HAS_HELPER_FNS.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: Validated globals and helper prologues.
        unsafe {
            let mgr = ((self.base + map_abi::MGR_GLOBAL_RVA) as *const u64).read_unaligned();
            if valid_ptr(mgr) {
                let reset_idle: unsafe extern "C" fn(u64) =
                    std::mem::transmute(self.base + map_abi::RESET_IDLE_RVA);
                reset_idle(mgr);
            }
            let panned_fn: unsafe extern "C" fn(u64, u8) =
                std::mem::transmute(self.base + map_abi::MARK_PANNED_RVA);
            panned_fn(handler, 1);
        }
    }

    unsafe fn finish_camera_edit(self, cam_ptr: u64, handler: u64) {
        if !HAS_HELPER_FNS.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: Live `MapCam*` and verified prologues.
        unsafe {
            ((cam_ptr + 0x48b) as *mut u8).write(2);
            let post_drag: unsafe extern "C" fn(u64) =
                std::mem::transmute(self.base + map_abi::POST_DRAG_RVA);
            post_drag(cam_ptr);
            self.mark_activity(handler);
        }
    }

    unsafe fn project_drag_world(
        self,
        cam_ptr: u64,
        start_norm: [f32; 2],
        end_norm: [f32; 2],
        sens: f32,
        invert: bool,
    ) -> Option<(f32, f32)> {
        if !HAS_RAYCAST_FN.load(Ordering::Relaxed) || start_norm == end_norm {
            return None;
        }
        let all_finite = start_norm[0].is_finite()
            && start_norm[1].is_finite()
            && end_norm[0].is_finite()
            && end_norm[1].is_finite();
        if !all_finite {
            return None;
        }
        // SAFETY: Live `MapCam*` and verified raycast helper prologue.
        unsafe {
            let vp_ctx = ((cam_ptr + 0x1c0) as *const u64).read_unaligned();
            if !valid_ptr(vp_ctx) {
                return None;
            }
            let plane_z = ((cam_ptr + 0x308) as *const f32).read_unaligned();
            if !plane_z.is_finite() {
                return None;
            }
            let project_fn: unsafe extern "C" fn(u64, *const [f32; 4], f32, *mut [f32; 4]) -> u8 =
                std::mem::transmute(self.base + map_abi::SCREEN_TO_WORLD_RVA);
            let (p0, p1) = recenter_edge_rays(start_norm, end_norm);
            let in_a = Vec4Aligned([p0[0], p0[1], 0.0, 0.0]);
            let in_b = Vec4Aligned([p1[0], p1[1], 0.0, 0.0]);
            let mut out_a = Vec4Aligned([f32::NAN; 4]);
            let mut out_b = Vec4Aligned([f32::NAN; 4]);
            if project_fn(vp_ctx, &in_a.0, plane_z, &mut out_a.0) == 0
                || project_fn(vp_ctx, &in_b.0, plane_z, &mut out_b.0) == 0
            {
                return None;
            }
            let mul = (sens / BASE_DRAG_SENS) * if invert { -1.0 } else { 1.0 };
            let wx = (out_a.0[0] - out_b.0[0]) * mul;
            let wy = (out_a.0[1] - out_b.0[1]) * mul;
            let valid_delta = wx.is_finite()
                && wy.is_finite()
                && (wx != 0.0 || wy != 0.0)
                && wx.hypot(wy) <= 8_000.0;
            valid_delta.then_some((wx, wy))
        }
    }
}

#[inline]
fn settings_overlay_open() -> bool {
    crate::settings::is_open()
}

/// Reports whether the interactive world map is currently open (independent of
/// the `Map Mouse` toggle, while the `F1` overlay is closed).
pub fn map_is_open() -> bool {
    let base = IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || settings_overlay_open() {
        return false;
    }
    let handler = ACTIVE_HANDLER.load(Ordering::Acquire) as u64;
    let cam = ACTIVE_CAM.load(Ordering::Acquire) as u64;
    let stamp = LAST_TICK_US.load(Ordering::Acquire);
    let fresh = stamp != 0 && clock_us().saturating_sub(stamp) <= STALE_UPDATE_US;
    // SAFETY: `IMAGE_BASE` is published only after build 1.0.2.1 prologue checks.
    unsafe { MapTitleBridge { base }.map_visible(handler, cam, fresh) }
}

/// Reports whether the world map is open and native map mouse steering is enabled.
pub fn is_map_active() -> bool {
    LIVE_ENABLED.load(Ordering::Relaxed) && map_is_open()
}

fn clear_live_handles() {
    ACTIVE_HANDLER.store(0, Ordering::Release);
    ACTIVE_CAM.store(0, Ordering::Release);
    LAST_TICK_US.store(0, Ordering::Release);
    RETICLE_TRACKING.store(false, Ordering::Relaxed);
}

unsafe extern "C" fn on_map_update(regs: *mut Regs) {
    // SAFETY: `callhook` saved register block.
    let handler_ptr = unsafe { (*regs).rcx };
    let base = IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || !valid_ptr(handler_ptr) {
        return;
    }
    let bridge = MapTitleBridge { base };
    // SAFETY: Handler pointer checked; vtable verified before inspecting state.
    unsafe {
        if (handler_ptr as *const u64).read_unaligned()
            != (base + map_abi::HANDLER_VTABLE_RVA) as u64
        {
            return;
        }
        if bridge.handler_is_bound(handler_ptr) {
            ACTIVE_HANDLER.store(handler_ptr as usize, Ordering::Release);
            LAST_TICK_US.store(clock_us(), Ordering::Release);
        } else if ACTIVE_HANDLER.load(Ordering::Relaxed) == handler_ptr as usize {
            clear_live_handles();
        }
    }
}

unsafe extern "C" fn on_map_bind(regs: *mut Regs) {
    // SAFETY: `callhook` saved register block.
    let handler_ptr = unsafe { (*regs).rcx };
    let base = IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || !valid_ptr(handler_ptr) {
        return;
    }
    let bridge = MapTitleBridge { base };
    // SAFETY: Handler pointer checked and bound state verified.
    unsafe {
        if !bridge.handler_is_bound(handler_ptr) {
            return;
        }
        ACTIVE_HANDLER.store(handler_ptr as usize, Ordering::Release);
        LAST_TICK_US.store(clock_us(), Ordering::Release);
        let holder = ((handler_ptr + 0x30) as *const u64).read_unaligned();
        if let Some(cam) = MapTitleBridge::deref_holder(holder)
            && (cam & 15) == 0
        {
            ACTIVE_CAM.store(cam as usize, Ordering::Release);
        }
    }
}

unsafe extern "C" fn on_map_teardown(regs: *mut Regs) {
    // SAFETY: `callhook` saved register block.
    let handler_addr = unsafe { (*regs).rcx as usize };
    if handler_addr != 0 && ACTIVE_HANDLER.load(Ordering::Acquire) == handler_addr {
        clear_live_handles();
    }
}

unsafe extern "C" fn on_center_cursor(regs: *mut Regs) {
    let steering_cursor = LIVE_ENABLED.load(Ordering::Relaxed)
        && !settings_overlay_open()
        && RETICLE_TRACKING.load(Ordering::Relaxed);
    if !steering_cursor {
        return;
    }
    // SAFETY: `callhook` registers at `call MAP_SET_CURSOR_NORM`.
    let frame = unsafe { &*regs };
    let base = IMAGE_BASE.load(Ordering::Acquire);
    if base == 0 || !valid_ptr(frame.rcx) || !valid_ptr(frame.rdx) {
        return;
    }
    let pos = current_reticle_norm();
    let bridge = MapTitleBridge { base };
    // SAFETY: `rdx` points to the title's stack `[f32; 4]` cursor coordinate.
    unsafe {
        (frame.rdx as *mut [f32; 2]).write_unaligned(pos);
        if HAS_HELPER_FNS.load(Ordering::Relaxed) && ((frame.rcx + 0x159) as *const u8).read() == 0
        {
            bridge.set_cursor_active(frame.rcx, 1);
        }
    }
}

unsafe extern "C" fn on_get_cam_enter(regs: *mut Regs) {
    if !LIVE_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let stub = CAM_RET_TRAMPOLINE.load(Ordering::Relaxed);
    if stub == 0 {
        return;
    }
    // SAFETY: `callhook` mutable register frame.
    let frame = unsafe { &mut *regs };
    CAM_CALL_STACK.with(|stack| stack.borrow_mut().push(frame.ret));
    frame.ret = stub as u64;
}

fn drag_px_to_world_fallback(
    dx_px: i32,
    dy_px: i32,
    heading_deg: f32,
    zoom: f32,
    sens: f32,
    invert: bool,
) -> (f32, f32) {
    if (dx_px | dy_px) == 0 {
        let zero = (0.0_f32, 0.0_f32);
        return zero;
    }
    let polarity = if invert { -1.0 } else { 1.0 };
    let local_x = -(dx_px as f32) * polarity;
    let local_y = (dy_px as f32) * polarity;
    let clamped_zoom = if zoom.is_finite() && zoom > 0.05 {
        zoom
    } else {
        1.0
    };
    let factor = sens / clamped_zoom;
    let angle = if heading_deg.is_finite() {
        heading_deg.to_radians()
    } else {
        0.0
    };
    let (s, c) = angle.sin_cos();
    (
        (local_x * c + local_y * s) * factor,
        (local_y * c - local_x * s) * factor,
    )
}

fn recenter_edge_rays(start_norm: [f32; 2], end_norm: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let inside = |pt: [f32; 2]| (0.02..=0.98).contains(&pt[0]) && (0.12..=0.98).contains(&pt[1]);
    if inside(start_norm) && inside(end_norm) {
        return (start_norm, end_norm);
    }
    let span_x = (end_norm[0] - start_norm[0]).clamp(-0.8, 0.8);
    let span_y = (end_norm[1] - start_norm[1]).clamp(-0.7, 0.7);
    (
        [0.5 - 0.5 * span_x, 0.5 - 0.5 * span_y],
        [0.5 + 0.5 * span_x, 0.5 + 0.5 * span_y],
    )
}

fn drain_map_motion() -> (Option<PanDelta>, i32) {
    let pan = acquire(&QUEUED_PAN).take();
    let wheel = QUEUED_WHEEL.swap(0, Ordering::AcqRel);
    (pan, wheel)
}

unsafe extern "C" fn on_get_cam_exit(cam_rax: u64, ret_slot: *mut u64) {
    let Some(saved_rip) = CAM_CALL_STACK.with(|stack| stack.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: Writable return slot owned by `after_stub`.
    unsafe { ret_slot.write(saved_rip) };

    let base = IMAGE_BASE.load(Ordering::Acquire);
    let steering_on = LIVE_ENABLED.load(Ordering::Relaxed)
        || crate::modules::gameinput::playstation_touchpad_map_enabled();
    if base == 0 || !steering_on || !valid_ptr(cam_rax) || (cam_rax & 0x0f) != 0 {
        let _ = drain_map_motion();
        return;
    }

    ACTIVE_CAM.store(cam_rax as usize, Ordering::Release);
    let handler = ACTIVE_HANDLER.load(Ordering::Acquire) as u64;
    let bridge = MapTitleBridge { base };
    // SAFETY: Handler and `cam_rax` checked before dereference.
    if !unsafe { bridge.map_visible(handler, cam_rax, true) } {
        let _ = drain_map_motion();
        return;
    }
    LAST_TICK_US.store(clock_us(), Ordering::Release);
    if !ONCE_LOG_OPEN.swap(true, Ordering::Relaxed) {
        tracing::info!("world map open: native pointer, pan, and wheel zoom active");
    }
    // Preserve queued inputs while the opening transition animation is running.
    // SAFETY: `cam_rax` validated above.
    if unsafe { ((cam_rax + 0x450) as *const u32).read_unaligned() } != 0 {
        return;
    }

    let (pan_opt, wheel_delta) = drain_map_motion();
    let tracking = RETICLE_TRACKING.load(Ordering::Relaxed);
    if !tracking && pan_opt.is_none() && wheel_delta == 0 {
        return;
    }

    drop(std::panic::catch_unwind(|| {
        // SAFETY: Live validated map objects and install-verified title helpers.
        unsafe {
            if HAS_HELPER_FNS.load(Ordering::Relaxed) && tracking {
                bridge.activate_cursor_if_needed(handler);
                ((cam_rax + 0x48b) as *mut u8).write(2);
                let norm = current_reticle_norm();
                bridge.set_cursor_norm(handler, &norm);
                bridge.set_cursor_active(handler, 1);
            }

            if let Some(pan) = pan_opt {
                bridge.activate_cursor_if_needed(handler);
                MapTitleBridge::stop_pan_easing(cam_rax);
                let sens = *DRAG_SCALE;
                let invert = *INVERT_DRAG;
                let (wx, wy) = match bridge.project_drag_world(
                    cam_rax,
                    pan.start_norm,
                    pan.end_norm,
                    sens,
                    invert,
                ) {
                    Some(delta) => delta,
                    None => {
                        let heading = ((cam_rax + 0x238) as *const f32).read_unaligned();
                        let zoom = ((cam_rax + 0x314) as *const f32).read_unaligned();
                        drag_px_to_world_fallback(
                            pan.delta_x_px,
                            pan.delta_y_px,
                            heading,
                            zoom,
                            sens,
                            invert,
                        )
                    }
                };
                if wx.is_finite() && wy.is_finite() && (wx != 0.0 || wy != 0.0) {
                    let delta4 = Vec4Aligned([wx, wy, 0.0, 0.0]);
                    let add_delta: unsafe extern "C" fn(u64, *const [f32; 4]) -> u8 =
                        std::mem::transmute(base + map_abi::CAM_ADD_DELTA_RVA);
                    let _ = add_delta(cam_rax, &delta4.0);
                    bridge.finish_camera_edit(cam_rax, handler);
                    if !ONCE_LOG_DRAG.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            dx_px = pan.delta_x_px,
                            dy_px = pan.delta_y_px,
                            pan_x = wx,
                            pan_y = wy,
                            "world map panned"
                        );
                    }
                }
            }

            if wheel_delta != 0 && HAS_ZOOM_FN.load(Ordering::Relaxed) {
                bridge.activate_cursor_if_needed(handler);
                MapTitleBridge::stop_pan_easing(cam_rax);
                let inside_interior = ((cam_rax + 0x3cc) as *const u8).read() != 0;
                if inside_interior {
                    if wheel_delta < 0 && HAS_HELPER_FNS.load(Ordering::Relaxed) {
                        let mgr = ((base + map_abi::MGR_GLOBAL_RVA) as *const u64).read_unaligned();
                        let locked = valid_ptr(mgr) && ((mgr + 0x486) as *const u8).read() != 0;
                        if !locked {
                            let set_interior: unsafe extern "C" fn(u64, u8, u8) =
                                std::mem::transmute(base + map_abi::SET_INTERIOR_RVA);
                            set_interior(cam_rax, 0, 1);
                            bridge.set_cursor_active(handler, 1);
                            bridge.mark_activity(handler);
                        }
                    }
                } else {
                    let notches = (wheel_delta as f32 / 120.0).clamp(-12.0, 12.0);
                    let zoom_mult = 1.24_f32.powf(notches);
                    if zoom_mult.is_finite() && zoom_mult > 0.0 {
                        let [nx, ny] = current_reticle_norm();
                        let pivot = Vec4Aligned([nx, ny, 0.0, 0.0]);
                        let zoom_fn: unsafe extern "C" fn(u64, f32, *const [f32; 4]) -> u8 =
                            std::mem::transmute(base + map_abi::CAM_ZOOM_PIVOT_RVA);
                        let _ = zoom_fn(cam_rax, zoom_mult, &pivot.0);
                        bridge.finish_camera_edit(cam_rax, handler);
                        if !ONCE_LOG_ZOOM.swap(true, Ordering::Relaxed) {
                            tracing::info!(
                                wheel_delta,
                                factor = zoom_mult,
                                nx,
                                ny,
                                "world map zoomed at pointer"
                            );
                        }
                    }
                }
            }
        }
    }));
}

fn window_point_to_norm(window: win_found::HWND, px_x: i32, px_y: i32) -> Option<[f32; 2]> {
    let mut bounds = win_found::RECT::default();
    // SAFETY: Standard Win32 client rectangle query.
    if unsafe { win_ui::GetClientRect(window, &mut bounds) } == 0 {
        return None;
    }
    let width = bounds.right - bounds.left;
    let height = bounds.bottom - bounds.top;
    if width <= 0 || height <= 0 {
        return None;
    }
    Some([
        (px_x as f32 / width as f32).clamp(0.0, 1.0),
        (px_y as f32 / height as f32).clamp(0.0, 1.0),
    ])
}

fn push_mouse_pan(dx: i32, dy: i32, start_norm: [f32; 2], end_norm: [f32; 2]) {
    let mut slot = acquire(&QUEUED_PAN);
    if let Some(pending) = slot.as_mut() {
        pending.end_norm = end_norm;
        pending.delta_x_px = pending.delta_x_px.saturating_add(dx);
        pending.delta_y_px = pending.delta_y_px.saturating_add(dy);
    } else {
        *slot = Some(PanDelta {
            start_norm,
            end_norm,
            delta_x_px: dx,
            delta_y_px: dy,
        });
    }
}

fn accumulate_touchpad_pan(slot: &mut Option<PanDelta>, dnx: f32, dny: f32) {
    if !dnx.is_finite() || !dny.is_finite() || (dnx == 0.0 && dny == 0.0) {
        return;
    }
    const CLAMP_X: (f32, f32) = (0.05, 0.95);
    const CLAMP_Y: (f32, f32) = (0.15, 0.95);
    let dx_px = (dnx * TOUCHPAD_PIXEL_SCALE).round() as i32;
    let dy_px = (dny * TOUCHPAD_PIXEL_SCALE).round() as i32;
    match slot.as_mut() {
        Some(existing) => {
            existing.end_norm[0] = (existing.end_norm[0] + dnx).clamp(CLAMP_X.0, CLAMP_X.1);
            existing.end_norm[1] = (existing.end_norm[1] + dny).clamp(CLAMP_Y.0, CLAMP_Y.1);
            existing.delta_x_px = existing.delta_x_px.saturating_add(dx_px);
            existing.delta_y_px = existing.delta_y_px.saturating_add(dy_px);
        }
        None => {
            let center = [0.5_f32, 0.5_f32];
            *slot = Some(PanDelta {
                start_norm: center,
                end_norm: [
                    (center[0] + dnx).clamp(CLAMP_X.0, CLAMP_X.1),
                    (center[1] + dny).clamp(CLAMP_Y.0, CLAMP_Y.1),
                ],
                delta_x_px: dx_px,
                delta_y_px: dy_px,
            });
        }
    }
}

/// Applies a normalized Sony touchpad pan step to the open world map.
pub(crate) fn on_touchpad_drag(delta_x: f32, delta_y: f32) {
    if IMAGE_BASE.load(Ordering::Acquire) == 0 || !map_is_open() {
        return;
    }
    if !delta_x.is_finite() || !delta_y.is_finite() || (delta_x == 0.0 && delta_y == 0.0) {
        return;
    }
    reset_reticle_center();
    let mut slot = acquire(&QUEUED_PAN);
    accumulate_touchpad_pan(&mut slot, delta_x, delta_y);
}

/// Applies a Sony touchpad pinch-zoom delta (120 units per wheel notch) around map center.
pub(crate) fn on_touchpad_zoom(scroll_units: i32) {
    if scroll_units == 0 || IMAGE_BASE.load(Ordering::Acquire) == 0 || !map_is_open() {
        return;
    }
    reset_reticle_center();
    if HAS_ZOOM_FN.load(Ordering::Relaxed) {
        QUEUED_WHEEL.fetch_add(scroll_units, Ordering::Relaxed);
    }
}

fn pointer_ready() -> bool {
    IMAGE_BASE.load(Ordering::Relaxed) != 0
        && LIVE_ENABLED.load(Ordering::Relaxed)
        && *POLICY != PointerPolicy::Disabled
}

fn unpack_wheel_notches(wparam: usize, invert: bool) -> i32 {
    let signed = ((wparam >> 16) as u16) as i16;
    let delta = i32::from(signed);
    if invert { -delta } else { delta }
}

fn wheel_to_trigger(units: i32) -> Option<MapButton> {
    if units > 0 {
        Some(MapButton::Rt)
    } else if units < 0 {
        Some(MapButton::Lt)
    } else {
        None
    }
}

/// Handles Win32 mouse messages on the window thread while the world map is open.
pub(crate) fn on_message(window: win_found::HWND, msg: u32, wp: usize, lp: isize) {
    if !pointer_ready() {
        return;
    }
    let mut sess = acquire(&SESSION);
    if !sess.synchronize_open(is_map_active()) {
        return;
    }
    let px_x = (lp & 0xffff) as i16 as i32;
    let px_y = ((lp >> 16) & 0xffff) as i16 as i32;
    let stamp = clock_us();

    match msg {
        win_ui::WM_MOUSEMOVE => {
            let Some(norm) = window_point_to_norm(window, px_x, px_y) else {
                return;
            };
            store_reticle_norm(norm);
            RETICLE_TRACKING.store(true, Ordering::Relaxed);
            if let Some((dx, dy, start_norm)) = sess.handle_pointer_move(px_x, px_y, norm)
                && (dx | dy) != 0
            {
                push_mouse_pan(dx, dy, start_norm, norm);
            }
        }
        win_ui::WM_LBUTTONDOWN | win_ui::WM_MBUTTONDOWN => {
            let norm =
                window_point_to_norm(window, px_x, px_y).unwrap_or_else(current_reticle_norm);
            store_reticle_norm(norm);
            RETICLE_TRACKING.store(true, Ordering::Relaxed);
            let anchor = DragAnchor::start(px_x, px_y, norm);
            if msg == win_ui::WM_LBUTTONDOWN {
                if !sess.ignore_left {
                    sess.left_hold = Some(anchor);
                }
            } else if !sess.ignore_middle {
                sess.middle_hold = Some(anchor);
            }
        }
        win_ui::WM_LBUTTONUP => {
            sess.ignore_left = false;
            if let Some(anchor) = sess.left_hold.take()
                && !anchor.dragging
            {
                sess.enqueue_pulse(MapButton::A, stamp);
            }
        }
        win_ui::WM_MBUTTONUP => {
            sess.ignore_middle = false;
            if let Some(anchor) = sess.middle_hold.take()
                && !anchor.dragging
            {
                sess.enqueue_pulse(MapButton::X, stamp);
            }
        }
        win_ui::WM_RBUTTONDOWN => {
            if !sess.ignore_right {
                sess.enqueue_pulse(MapButton::B, stamp);
            }
        }
        win_ui::WM_RBUTTONUP => {
            sess.ignore_right = false;
        }
        win_ui::WM_XBUTTONDOWN => match (wp >> 16) & 0xffff {
            1 => sess.enqueue_pulse(MapButton::Lb, stamp),
            2 => sess.enqueue_pulse(MapButton::Rb, stamp),
            _ => {}
        },
        win_ui::WM_MOUSEWHEEL => {
            let units = unpack_wheel_notches(wp, *INVERT_WHEEL);
            let wheel_only = *POLICY == PointerPolicy::WheelOnly;
            if !wheel_only {
                RETICLE_TRACKING.store(true, Ordering::Relaxed);
            }
            if !wheel_only && HAS_ZOOM_FN.load(Ordering::Relaxed) {
                QUEUED_WHEEL.fetch_add(units, Ordering::Relaxed);
            } else if let Some(btn) = wheel_to_trigger(units) {
                sess.enqueue_pulse(btn, stamp);
            }
        }
        _ => {}
    }
}

/// Drops pending drags, wheel accumulation, and held button state on focus loss.
pub(crate) fn reset_on_focus_loss() {
    let mut sess = acquire(&SESSION);
    let keep_open = sess.map_open;
    *sess = PointerSession::empty();
    sess.map_open = keep_open;
    *acquire(&QUEUED_PAN) = None;
    QUEUED_WHEEL.store(0, Ordering::Relaxed);
}

/// Samples active map button pulses for the current pad poll tick.
pub(crate) fn sample_buttons() -> MapPadButtons {
    let mut out = MapPadButtons::default();
    if !pointer_ready() {
        return out;
    }
    let mut sess = acquire(&SESSION);
    if !sess.synchronize_open(is_map_active()) {
        return out;
    }
    let now = clock_us();
    sess.queued_pulses.retain(|entry| {
        let elapsed = now.saturating_sub(entry.issued_us);
        elapsed < PULSE_MAX_HOLD_US
            && (elapsed < PULSE_MIN_HOLD_US || entry.delivered_polls < PULSE_MIN_TICKS)
    });
    for entry in &mut sess.queued_pulses {
        entry.delivered_polls += 1;
        match entry.button {
            MapButton::A => out.a = true,
            MapButton::B => out.b = true,
            MapButton::X => out.x = true,
            MapButton::Lb => out.lb = true,
            MapButton::Rb => out.rb = true,
            MapButton::Lt => out.lt = true,
            MapButton::Rt => out.rt = true,
        }
    }
    out
}

/// Installs the build 1.0.2.1 world-map hooks after verifying every prologue signature.
///
/// # Safety
/// `image_base` is the mapped title image before any title threads begin running.
pub unsafe fn install(image_base: usize) {
    let base = image_base;
    let allowed = *POLICY != PointerPolicy::Disabled;
    let enabled_now = allowed && crate::modules::gameinput::mouse::map_mouse_enabled();
    LIVE_ENABLED.store(enabled_now, Ordering::Release);

    let kbm_active = !matches!(
        crate::modules::gameinput::mouse::controls_mode(),
        crate::modules::gameinput::mouse::ControlsMode::Pad
    );
    let touchpad_active = crate::modules::gameinput::playstation_touchpad_map_enabled();
    if !allowed || (!kbm_active && !touchpad_active) {
        return;
    }

    let core_ok = prologue_equals(
        base,
        map_abi::HANDLER_UPDATE_RVA,
        &map_abi::HANDLER_UPDATE_SIG,
    ) && prologue_equals(base, map_abi::HANDLER_BIND_RVA, &map_abi::HANDLER_BIND_SIG)
        && prologue_equals(base, map_abi::HANDLER_DTOR_RVA, &map_abi::HANDLER_DTOR_SIG);
    if !core_ok {
        tracing::info!("map mouse: build 1.0.2.1 map handler signatures did not match");
        return;
    }

    IMAGE_BASE.store(base, Ordering::Release);
    // SAFETY: Caller guarantees exclusive image patch access; prologues verified.
    if let Err(err) = unsafe {
        callhook::hook_entry(
            base + map_abi::HANDLER_UPDATE_RVA,
            &map_abi::HANDLER_UPDATE_SIG,
            on_map_update,
        )
    } {
        IMAGE_BASE.store(0, Ordering::Release);
        tracing::warn!(error = %err, "map mouse: update hook failed");
        return;
    }

    // SAFETY: Exclusive startup patch window; each signature verified.
    unsafe {
        if let Err(err) = callhook::hook_entry(
            base + map_abi::HANDLER_BIND_RVA,
            &map_abi::HANDLER_BIND_SIG,
            on_map_bind,
        ) {
            tracing::warn!(error = %err, "map mouse: bind hook skipped");
        }
        if prologue_equals(
            base,
            map_abi::HANDLER_UNBIND_RVA,
            &map_abi::HANDLER_UNBIND_VERIFY,
        ) && let Err(err) = callhook::hook_entry(
            base + map_abi::HANDLER_UNBIND_RVA,
            &map_abi::HANDLER_UNBIND_PATCH,
            on_map_teardown,
        ) {
            tracing::warn!(error = %err, "map mouse: unbind hook skipped");
        }
        if let Err(err) = callhook::hook_entry(
            base + map_abi::HANDLER_DTOR_RVA,
            &map_abi::HANDLER_DTOR_SIG,
            on_map_teardown,
        ) {
            tracing::warn!(error = %err, "map mouse: dtor hook skipped");
        }
    }

    if !prologue_equals(
        base,
        map_abi::CAM_ADD_DELTA_RVA,
        &map_abi::CAM_ADD_DELTA_SIG,
    ) {
        tracing::warn!("map mouse: AddTargetDelta signature mismatch; clicks only");
        return;
    }
    let cam_stub = match callhook::after_stub(on_get_cam_exit) {
        Ok(addr) => addr,
        Err(err) => {
            tracing::warn!(error = %err, "map mouse: after_stub allocation failed");
            return;
        }
    };
    CAM_RET_TRAMPOLINE.store(cam_stub, Ordering::Relaxed);
    // SAFETY: Exclusive startup patch window; call target verified by `redirect_call`.
    if let Err(err) = unsafe {
        redirect_call(
            base + map_abi::GET_CAM_CALLSITE_RVA,
            base + map_abi::GET_CAM_TARGET_RVA,
            on_get_cam_enter,
        )
    } {
        tracing::warn!(error = %err, "map mouse: GetMapCam redirect failed");
        return;
    }

    let zoom_ready = prologue_equals(
        base,
        map_abi::CAM_ZOOM_PIVOT_RVA,
        &map_abi::CAM_ZOOM_PIVOT_SIG,
    );
    let raycast_ready = prologue_equals(
        base,
        map_abi::SCREEN_TO_WORLD_RVA,
        &map_abi::SCREEN_TO_WORLD_SIG,
    );
    let helper_checks: [(usize, &[u8]); 7] = [
        (map_abi::SET_INTERIOR_RVA, &map_abi::SET_INTERIOR_SIG),
        (map_abi::POST_DRAG_RVA, &map_abi::POST_DRAG_SIG),
        (map_abi::SET_CURSOR_NORM_RVA, &map_abi::SET_CURSOR_NORM_SIG),
        (map_abi::INIT_CURSOR_RVA, &map_abi::INIT_CURSOR_SIG),
        (
            map_abi::SET_CURSOR_ACTIVE_RVA,
            &map_abi::SET_CURSOR_ACTIVE_SIG,
        ),
        (map_abi::MARK_PANNED_RVA, &map_abi::MARK_PANNED_SIG),
        (map_abi::RESET_IDLE_RVA, &map_abi::RESET_IDLE_SIG),
    ];
    let helpers_ready = helper_checks
        .iter()
        .all(|&(rva, sig)| prologue_equals(base, rva, sig));

    HAS_ZOOM_FN.store(zoom_ready, Ordering::Release);
    HAS_RAYCAST_FN.store(raycast_ready, Ordering::Release);
    HAS_HELPER_FNS.store(helpers_ready, Ordering::Release);

    let cursor_hooked = if helpers_ready {
        // SAFETY: Exclusive startup patch window; call target checked by `redirect_call`.
        match unsafe {
            redirect_call(
                base + map_abi::CENTER_CURSOR_CALLSITE_RVA,
                base + map_abi::SET_CURSOR_NORM_RVA,
                on_center_cursor,
            )
        } {
            Ok(()) => true,
            Err(err) => {
                tracing::warn!(error = %err, "map mouse: cursor centering hook skipped");
                false
            }
        }
    } else {
        false
    };

    let site_va = map_abi::PREF_IMAGE_BASE + map_abi::GET_CAM_CALLSITE_RVA;
    println!(
        "map mouse      hooks installed at {site_va:#x} (enabled={enabled_now}, zoom={zoom_ready}, raycast={raycast_ready}, cursor={cursor_hooked})"
    );
    tracing::info!(
        va = format_args!("{site_va:#x}"),
        enabled = enabled_now,
        zoom_ready,
        raycast_ready,
        helpers_ready,
        cursor_hooked,
        drag_sens = *DRAG_SCALE,
        "map mouse hooks ready"
    );
}

#[cfg(test)]
mod mapmouse_unit_tests {
    use super::{
        DragAnchor, MapButton, PointerPolicy, PointerSession, accumulate_touchpad_pan,
        drag_px_to_world_fallback, recenter_edge_rays, unpack_wheel_notches, wheel_to_trigger,
    };

    #[test]
    fn steer_policy_parses_off_wheel_and_full() {
        assert_eq!(PointerPolicy::decode(None), PointerPolicy::Full);
        assert_eq!(PointerPolicy::decode(Some("")), PointerPolicy::Full);
        assert_eq!(PointerPolicy::decode(Some("1")), PointerPolicy::Full);
        assert_eq!(PointerPolicy::decode(Some(" 0 ")), PointerPolicy::Disabled);
        assert_eq!(
            PointerPolicy::decode(Some("wheel")),
            PointerPolicy::WheelOnly
        );
        assert_eq!(
            PointerPolicy::decode(Some("Wheel ")),
            PointerPolicy::WheelOnly
        );
    }

    #[test]
    fn wheel_scroll_decodes_notches_inversion_and_trigger_pulses() {
        let pack = |delta: i16, flags: usize| (usize::from(delta as u16) << 16) | flags;
        assert_eq!(unpack_wheel_notches(pack(120, 0), false), 120);
        assert_eq!(unpack_wheel_notches(pack(-120, 0), false), -120);
        assert_eq!(unpack_wheel_notches(pack(120, 1), false), 120);
        assert_eq!(unpack_wheel_notches(pack(360, 0), false), 360);
        assert_eq!(unpack_wheel_notches(pack(-30, 0), false), -30);
        assert_eq!(unpack_wheel_notches(pack(120, 0), true), -120);
        assert_eq!(unpack_wheel_notches(pack(-240, 0), true), 240);

        assert_eq!(wheel_to_trigger(120), Some(MapButton::Rt));
        assert_eq!(wheel_to_trigger(30), Some(MapButton::Rt));
        assert_eq!(wheel_to_trigger(-120), Some(MapButton::Lt));
        assert_eq!(wheel_to_trigger(0), None);
        assert_eq!(wheel_to_trigger(360), Some(MapButton::Rt));
        assert_eq!(wheel_to_trigger(-240), Some(MapButton::Lt));

        let mut sess = PointerSession::empty();
        sess.enqueue_pulse(MapButton::Rt, 100);
        sess.enqueue_pulse(MapButton::Rt, 250);
        assert_eq!(sess.queued_pulses.len(), 1);
        assert_eq!(sess.queued_pulses[0].issued_us, 250);

        let mut fresh = PointerSession::empty();
        fresh.enqueue_pulse(MapButton::Rt, 0);
        fresh.enqueue_pulse(MapButton::Rt, 10);
        assert_eq!(fresh.queued_pulses.len(), 1);
        assert_eq!(fresh.queued_pulses[0].issued_us, 10);
    }

    #[test]
    fn short_click_does_not_begin_drag() {
        let mut sess = PointerSession::empty();
        sess.left_hold = Some(DragAnchor::start(100, 100, [0.5, 0.5]));
        assert_eq!(sess.handle_pointer_move(102, 102, [0.5, 0.5]), None);
        assert!(!sess.left_hold.unwrap().dragging);
    }

    #[test]
    fn drag_starts_after_threshold_and_emits_deltas() {
        let mut sess = PointerSession::empty();
        sess.left_hold = Some(DragAnchor::start(100, 100, [0.1, 0.1]));
        assert_eq!(
            sess.handle_pointer_move(105, 100, [0.2, 0.1]),
            Some((5, 0, [0.1, 0.1]))
        );
        assert_eq!(
            sess.handle_pointer_move(107, 103, [0.3, 0.2]),
            Some((2, 3, [0.2, 0.1]))
        );
    }

    #[test]
    fn fallback_pan_rotates_by_map_heading() {
        let north = drag_px_to_world_fallback(10, 0, 0.0, 1.0, 1.0, false);
        assert!((north.0 + 10.0).abs() < 1e-4 && north.1.abs() < 1e-4);
        let east = drag_px_to_world_fallback(10, 0, 90.0, 1.0, 1.0, false);
        assert!(east.0.abs() < 1e-3 && (east.1 - 10.0).abs() < 1e-3);
    }

    #[test]
    fn clamp_drag_ray_pair_re_centers_edge_drags() {
        let (a, b) = recenter_edge_rays([0.5, 0.5], [0.6, 0.6]);
        assert_eq!((a, b), ([0.5, 0.5], [0.6, 0.6]));
        let (a, b) = recenter_edge_rays([0.0, 0.0], [0.2, 0.1]);
        assert!((a[0] - 0.4).abs() < 1e-5 && (b[0] - 0.6).abs() < 1e-5);
        assert!((a[1] - 0.45).abs() < 1e-5 && (b[1] - 0.55).abs() < 1e-5);
    }

    #[test]
    fn touchpad_pan_merges_steps_clamps_bounds_and_ignores_invalid() {
        let mut slot = None;
        accumulate_touchpad_pan(&mut slot, 0.1, -0.05);
        accumulate_touchpad_pan(&mut slot, 0.15, -0.05);
        let merged = slot.expect("merged step");
        assert_eq!(merged.start_norm, [0.5, 0.5]);
        assert!((merged.end_norm[0] - 0.75).abs() < 1e-5);
        assert!((merged.end_norm[1] - 0.40).abs() < 1e-5);
        assert_eq!(merged.delta_x_px, 320);
        assert_eq!(merged.delta_y_px, -128);

        accumulate_touchpad_pan(&mut slot, 4.0, -4.0);
        assert_eq!(slot.unwrap().end_norm, [0.95_f32, 0.15_f32]);

        accumulate_touchpad_pan(&mut slot, f32::NAN, 0.1);
        accumulate_touchpad_pan(&mut slot, 0.0, 0.0);
        assert_eq!(slot.unwrap().end_norm, [0.95_f32, 0.15_f32]);
    }
}
