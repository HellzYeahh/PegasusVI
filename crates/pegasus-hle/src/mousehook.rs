//! Direct 1:1 raw mouse camera (`PEGASUS_MOUSE_CAMERA=direct|stick`, default `direct`
//! when KB+M is active), for build 1.0.2.1 (RVAs from the preferred base `0x140000000`).
//!
//! Hooks `look_pull` (`0x140e4e3d0`), the single consumer that fills the
//! `LookInputBlock` `(dHeading, dPitch)` radian deltas for both of the title's
//! look cameras. When it returns, raw mouse motion since the last call, scaled
//! by sensitivity and the title's zoom scale (`[block + 0x30]`, `[block + 0x34]`),
//! is added directly to `[block + 0x00]` (heading) and `[block + 0x04]` (pitch):
//! zero stick deadzone, zero smoothing, zero acceleration. While the weapon/radio
//! wheel is open, while `right_stick_mouse` (default `Alt`) is held, or while the
//! title is not querying the look camera (menus, world map), mouse motion routes
//! back to the emulated right stick.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use pegasus_loader::callhook::{self, Regs};

use crate::modules::gameinput::mouse;

const PREFERRED: usize = 0x1_4000_0000;
const LOOK_PULL: usize = 0x00e4_e3d0;
const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

/// Radians per mouse count at `sensitivity = 1.0`.
const DEFAULT_CAMERA_SENS: f32 = 0.0015;
/// The camera counts as live while the title asked for it this recently (250 ms
/// tolerates brief frametime spikes without dropping high-rate mouse flicks).
const LIVE_US: u64 = 250_000;
/// A second look camera that asks within this time gets the same motion.
const BLEND_US: u64 = 1_500;
/// Maximum age of the cached radial-wheel hint before falling back to a live HUD check.
const RADIAL_HINT_MAX_AGE_US: u64 = 50_000;

/// Mapped title image base once the look hook is installed (`0` = not hooked).
static HOOK_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicUsize = AtomicUsize::new(0);
/// Live toggle between `Direct 1:1` (`true`) and `Stick` (`false`).
static DIRECT_ENABLED: AtomicBool = AtomicBool::new(true);
/// Live UI context polled from the title's HUD/frontend state on build 1.0.2.1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiState {
    /// Weapon / item / radio radial wheel (`hud_quick_select`) is visible and no pause/shop menu is open.
    pub radial_wheel: bool,
    /// Frontend, landing screen, pause menu, or shop menu is active (enables PC menu navigation).
    pub menu_active: bool,
}

/// Cached UI flags refreshed on the 8 ms poll so `look_returned` avoids
/// walking the HUD table on the camera thread.
static RADIAL_WHEEL_CACHED: AtomicBool = AtomicBool::new(false);
static MENU_ACTIVE_CACHED: AtomicBool = AtomicBool::new(false);
static RADIAL_WHEEL_CACHED_US: AtomicU64 = AtomicU64::new(0);
/// Raw mouse counts not yet delivered to the camera (lock-free 64-bit for 8000 Hz flicks).
static CAM_DX: AtomicI64 = AtomicI64::new(0);
static CAM_DY: AtomicI64 = AtomicI64::new(0);
/// When the title last asked for the camera (µs since [`START`]; `0` = never).
static LAST_LOOK_US: AtomicU64 = AtomicU64::new(0);
/// `(block, when, dx, dy)` of the last hand-out, for a second camera in blend.
static BLEND_LATCH: Mutex<(usize, u64, i64, i64)> = Mutex::new((0, 0, 0, 0));
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Parses `PEGASUS_MOUSE_CAMERA` / `controls.ini` `mouse_camera` (`direct` vs `stick`).
pub fn parse_direct_camera(value: Option<&str>) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        None => true,
        Some(v) if v.is_empty() => true,
        Some(v) => !matches!(
            v.as_str(),
            "0" | "off" | "false" | "no" | "stick" | "emulated"
        ),
    }
}

/// Radians per count at `sensitivity = 1.0` (`PEGASUS_MOUSE_CAMERA_SENS`).
static CAMERA_SENS: LazyLock<f32> = LazyLock::new(|| {
    pegasus_core::env::var("PEGASUS_MOUSE_CAMERA_SENS")
        .ok()
        .as_deref()
        .map(str::trim)
        .and_then(|text| text.parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.00005..=0.05).contains(v))
        .unwrap_or(DEFAULT_CAMERA_SENS)
});

thread_local! {
    /// Calls of `look_pull` under way on this thread: `(real_ret, block)`.
    static LOOK_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn bytes(base: usize, rva: usize, n: usize) -> Vec<u8> {
    if rva.saturating_add(n) > crate::runtime::image_size(base) {
        return Vec::new();
    }
    // SAFETY: inside the mapped image, whose headers gave its size.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }.to_vec()
}

/// Whether the direct 1:1 look hook is installed in the title image.
pub fn hook_installed() -> bool {
    HOOK_IMAGE_BASE.load(Ordering::Acquire) != 0
}

/// Whether direct 1:1 mouse camera is currently active (`PEGASUS_MOUSE_CAMERA=direct`).
pub fn active() -> bool {
    HOOK_IMAGE_BASE.load(Ordering::Acquire) != 0 && DIRECT_ENABLED.load(Ordering::Relaxed)
}

/// Updates the live direct-camera mode (`Direct 1:1` vs `Stick`) from `F1 -> Controls`.
pub fn set_direct_enabled(enabled: bool) {
    let prev = DIRECT_ENABLED.swap(enabled, Ordering::Release);
    if prev != enabled {
        clear_motion();
        tracing::info!(
            mode = if enabled { "direct" } else { "stick" },
            hook_installed = hook_installed(),
            "mouse camera: mode changed"
        );
    }
}

/// Refreshes the cached radial-wheel and menu flags from the 8 ms input poll thread.
pub fn refresh_ui_state() -> UiState {
    let state = query_ui_state();
    RADIAL_WHEEL_CACHED.store(state.radial_wheel, Ordering::Relaxed);
    MENU_ACTIVE_CACHED.store(state.menu_active, Ordering::Relaxed);
    RADIAL_WHEEL_CACHED_US.store(now_us(), Ordering::Release);
    state
}

/// Refreshes the cached radial-wheel state from the 8 ms input poll thread.
pub fn refresh_radial_wheel_cache() -> bool {
    refresh_ui_state().radial_wheel
}

/// Cached frontend / pause / shop menu state refreshed every 8 ms.
pub fn cached_menu_active() -> bool {
    let last = RADIAL_WHEEL_CACHED_US.load(Ordering::Acquire);
    if last != 0 && now_us().saturating_sub(last) <= RADIAL_HINT_MAX_AGE_US {
        MENU_ACTIVE_CACHED.load(Ordering::Relaxed)
    } else {
        query_ui_state().menu_active
    }
}

fn cached_radial_wheel_active() -> bool {
    let last = RADIAL_WHEEL_CACHED_US.load(Ordering::Acquire);
    if last != 0 && now_us().saturating_sub(last) <= RADIAL_HINT_MAX_AGE_US {
        RADIAL_WHEEL_CACHED.load(Ordering::Relaxed)
    } else {
        is_radial_wheel_active()
    }
}

/// Raw mouse motion (64-bit counts), from the dedicated raw-mouse thread or `WM_INPUT`.
pub fn add_motion_i64(dx: i64, dy: i64) {
    if active() {
        if dx != 0 {
            CAM_DX.fetch_add(dx, Ordering::Relaxed);
        }
        if dy != 0 {
            CAM_DY.fetch_add(dy, Ordering::Relaxed);
        }
    }
}

/// Raw mouse motion (32-bit counts), from `WM_INPUT` while the mouse is captured.
pub fn add_motion(dx: i32, dy: i32) {
    add_motion_i64(i64::from(dx), i64::from(dy));
}

/// Computes uncapped 1:1 direct mouse camera `(dHeading, dPitch)` radian deltas.
///
/// Unlike controller right-stick input (which RAGE rate-limits to console turn speeds
/// inside `look_pull`), PC mouse deltas are applied linearly in `f64` with zero angular
/// turn-rate clamp, preserving authentic zoom scaling and optional vertical inversion.
pub fn compute_direct_look_deltas(
    dx: i64,
    dy: i64,
    sens: f32,
    invert_y: bool,
    zoom_x: f32,
    zoom_y: f32,
) -> (f32, f32) {
    let sens = if sens.is_finite() && sens > 0.0 {
        f64::from(sens)
    } else {
        f64::from(DEFAULT_CAMERA_SENS)
    };
    let sx = if zoom_x.is_finite() && (0.02..=2.0).contains(&zoom_x) {
        f64::from(zoom_x)
    } else {
        1.0
    };
    let sy = if zoom_y.is_finite() && (0.02..=2.0).contains(&zoom_y) {
        f64::from(zoom_y)
    } else {
        1.0
    };
    // Z up, right handed: mouse right (+dx) turns clockwise (-heading),
    // mouse up (-dy) raises pitch.
    let dh = -(dx as f64) * sens * sx;
    let dp = (if invert_y { dy as f64 } else { -(dy as f64) }) * sens * sy;
    let dh = if dh.is_finite() { dh as f32 } else { 0.0 };
    let dp = if dp.is_finite() { dp as f32 } else { 0.0 };
    (dh, dp)
}

/// Drops motion not yet given to the camera (the mouse was released).
pub fn clear_motion() {
    CAM_DX.store(0, Ordering::Relaxed);
    CAM_DY.store(0, Ordering::Relaxed);
}

/// Whether the mouse turns the camera directly right now: the hook is active,
/// the title asked for the camera recently, and no weapon/radio wheel is open.
/// Otherwise the mouse routes to the emulated right stick.
pub fn camera_live() -> bool {
    if !active() || mouse::right_stick_mouse_active() {
        return false;
    }
    let last = LAST_LOOK_US.load(Ordering::Relaxed);
    last != 0 && now_us().saturating_sub(last) < LIVE_US && !cached_radial_wheel_active()
}

/// The motion since the last hand-out; repeated for a second camera that asks
/// within [`BLEND_US`]. Motion gathered while the camera was not queried
/// (menus, world map) is dropped so the view never jumps afterwards.
fn take_motion(block: usize) -> (i64, i64) {
    let now = now_us();
    let last = LAST_LOOK_US.swap(now, Ordering::Relaxed);
    let mut latch = BLEND_LATCH.lock().unwrap_or_else(|e| e.into_inner());
    let (last_block, last_us, last_dx, last_dy) = *latch;
    if block != last_block && last_block != 0 && now.saturating_sub(last_us) < BLEND_US {
        return (last_dx, last_dy);
    }
    let dx = CAM_DX.swap(0, Ordering::AcqRel);
    let dy = CAM_DY.swap(0, Ordering::AcqRel);
    let (dx, dy) = if last == 0 || now.saturating_sub(last) >= LIVE_US {
        (0i64, 0i64)
    } else {
        (dx, dy)
    };
    *latch = (block, now, dx, dy);
    (dx, dy)
}

unsafe extern "C" fn look_entered(regs: *mut Regs) {
    if !DIRECT_ENABLED.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: `callhook`'s saved volatile registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let block = regs.rcx;
    if !ptr_ok(block) {
        return;
    }
    LOOK_CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
    regs.ret = AFTER.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn look_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, block)) = LOOK_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_code`'s return-address slot on the stack.
    unsafe { slot.write(ret) };

    if !DIRECT_ENABLED.load(Ordering::Relaxed) || !mouse::mouse_captured() {
        clear_motion();
        LAST_LOOK_US.store(now_us(), Ordering::Relaxed);
        return;
    }
    if cached_radial_wheel_active() || mouse::right_stick_mouse_active() {
        clear_motion();
        return;
    }
    let (dx, dy) = take_motion(block as usize);
    if dx == 0 && dy == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let img_base = HOOK_IMAGE_BASE.load(Ordering::Relaxed);
        let sens = *CAMERA_SENS * mouse::camera_look_sensitivity();
        let invert_y = mouse::look_invert_y();
        // SAFETY: `block` is the live `LookInputBlock` whose callee just
        // filled `+0x00..+0x38`; `img_base + ENGINE_TIME_MS` lies inside mapped `.data`.
        unsafe {
            let zooms = (block as *const u8).add(0x30);
            let zoom_x = std::ptr::read_unaligned(zooms.cast::<f32>());
            let zoom_y = std::ptr::read_unaligned(zooms.add(4).cast::<f32>());
            let (dh, dp) = compute_direct_look_deltas(dx, dy, sens, invert_y, zoom_x, zoom_y);
            let heading_ptr = (block as *mut u8).cast::<f32>();
            let pitch_ptr = (block as *mut u8).add(0x04).cast::<f32>();
            let cur_h = heading_ptr.read_unaligned();
            let cur_p = pitch_ptr.read_unaligned();
            heading_ptr.write_unaligned(if cur_h.is_finite() { cur_h + dh } else { dh });
            pitch_ptr.write_unaligned(if cur_p.is_finite() { cur_p + dp } else { dp });
            // The block's "looked lately" fields, matching an active stick look.
            let now_ms = ((img_base + ENGINE_TIME_MS) as *const u32).read_unaligned();
            (block as *mut u8)
                .add(0x8c)
                .cast::<f32>()
                .write_unaligned(1.0);
            (block as *mut u8)
                .add(0x90)
                .cast::<u32>()
                .write_unaligned(now_ms);
            (block as *mut u8).add(0x94).write(1);
        }
    });
}

/// Whether the HUD component `hash` is shown, from the HUD manager's sorted
/// table (`count` entries at `entries`).
unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut low, mut high) = (0usize, count);
    while low < high {
        let mid = low + (high - low) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: the caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => low = mid + 1,
            std::cmp::Ordering::Greater => high = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before it is read through.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// The HUD table, when present: `(entries, count)`.
unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    // SAFETY: `base + UI_HUD_MGR` lies in the known build's `.data`; the
    // manager is checked before it is read through.
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

/// Queries live frontend/pause/shop menu and radial-wheel state in a single HUD table pass.
pub fn query_ui_state() -> UiState {
    let img_base = HOOK_IMAGE_BASE.load(Ordering::Acquire);
    if img_base == 0 {
        return UiState::default();
    }
    // SAFETY: `HOOK_IMAGE_BASE` is set only for the known build; the RVAs lie in its `.data`.
    unsafe {
        if *((img_base + UI_FRONTEND_ACTIVE) as *const u8) != 0
            || *((img_base + USER_PAUSE) as *const u8) != 0
            || *((img_base + MENU_PAUSE) as *const u8) != 0
            || *((img_base + SYS_PAUSE) as *const u8) != 0
            || ((img_base + LOCAL_PLAYER) as *const u64).read_unaligned() == 0
        {
            return UiState {
                radial_wheel: false,
                menu_active: true,
            };
        }
        if let Some((entries, count)) = hud_table(img_base) {
            if hud_comp_visible(img_base, entries, count, HUD_PAUSE_MENU)
                || hud_comp_visible(img_base, entries, count, HUD_SHOP_MENU)
            {
                return UiState {
                    radial_wheel: false,
                    menu_active: true,
                };
            }
            return UiState {
                radial_wheel: hud_comp_visible(img_base, entries, count, HUD_QUICK_SELECT),
                menu_active: false,
            };
        }
    }
    UiState::default()
}

/// Whether the title shows its weapon / equipment / radio wheel
/// (`hud_quick_select`), and no pause or shop menu.
pub fn is_radial_wheel_active() -> bool {
    query_ui_state().radial_wheel
}

/// Places the look hook on build 1.0.2.1 (prologue verified) unless startup
/// mode is strictly `Gamepad`. Initial `Direct 1:1` vs `Stick` state comes from
/// `PEGASUS_MOUSE_CAMERA` / `controls.ini` and can be toggled live in `F1 -> Controls`.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    let direct_wanted = mouse::mouse_camera_direct();
    DIRECT_ENABLED.store(direct_wanted, Ordering::Release);
    if mouse::controls_mode() == mouse::ControlsMode::Pad {
        return;
    }
    let found = bytes(base, LOOK_PULL, LOOK_PULL_PROLOGUE.len());
    if found != LOOK_PULL_PROLOGUE {
        tracing::warn!(
            ?found,
            "mouse camera: the title's look function differs (another build?): mouse stays on the right stick"
        );
        return;
    }
    let stub = match callhook::after_stub(look_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "mouse camera: no direct camera (after_stub failed)");
            return;
        }
    };
    AFTER.store(stub, Ordering::Relaxed);
    HOOK_IMAGE_BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the 8-byte prologue again.
    match unsafe { callhook::hook_entry(base + LOOK_PULL, &LOOK_PULL_PROLOGUE, look_entered) } {
        Ok(()) => {
            let mode = if direct_wanted { "direct" } else { "stick" };
            println!(
                "mouse camera   direct 1:1 hook installed at {:#x} (mode={mode}, sens={:.4})",
                PREFERRED + LOOK_PULL,
                *CAMERA_SENS
            );
            tracing::info!(
                at = format_args!("{:#x}", PREFERRED + LOOK_PULL),
                mode,
                radians_per_count = *CAMERA_SENS,
                "mouse camera: direct 1:1 camera hook installed"
            );
        }
        Err(e) => {
            HOOK_IMAGE_BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "mouse camera: hook not placed; mouse stays on the right stick");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_camera_defaults_on_with_stick_opt_out() {
        assert!(parse_direct_camera(None));
        assert!(parse_direct_camera(Some("")));
        assert!(parse_direct_camera(Some("direct")));
        assert!(parse_direct_camera(Some("1")));
        assert!(parse_direct_camera(Some("native")));
        assert!(!parse_direct_camera(Some("stick")));
        assert!(!parse_direct_camera(Some("emulated")));
        assert!(!parse_direct_camera(Some("0")));
        assert!(!parse_direct_camera(Some("off")));
        assert!(!parse_direct_camera(Some("false")));
        assert!(!parse_direct_camera(Some(" OFF ")));
    }

    #[test]
    fn set_direct_enabled_clears_motion_and_toggles_cleanly() {
        let prev = DIRECT_ENABLED.load(Ordering::Relaxed);
        set_direct_enabled(true);
        CAM_DX.store(42, Ordering::Relaxed);
        CAM_DY.store(-17, Ordering::Relaxed);
        set_direct_enabled(false);
        assert_eq!(CAM_DX.load(Ordering::Relaxed), 0);
        assert_eq!(CAM_DY.load(Ordering::Relaxed), 0);
        assert!(!active());
        set_direct_enabled(prev);
    }

    #[test]
    fn direct_look_deltas_are_uncapped_for_high_dpi_flicks_and_honor_zoom_and_invert() {
        // Fast 180+ degree flick at 8000 Hz / high DPI: zero artificial controller turn-rate clamp.
        let (dh, dp) = compute_direct_look_deltas(4_000, -1_200, 0.0015, false, 1.0, 1.0);
        assert!((dh - (-6.0)).abs() < 1e-5, "dh={dh}");
        assert!((dp - 1.8).abs() < 1e-5, "dp={dp}");

        // Zoom scale and vertical inversion applied linearly.
        let (dh_z, dp_z) = compute_direct_look_deltas(200, 100, 0.002, true, 0.5, 0.25);
        assert!((dh_z - (-0.2)).abs() < 1e-6);
        assert!((dp_z - 0.05).abs() < 1e-6);

        // Out-of-range or NaN zoom safely falls back to 1.0.
        let (dh_nan, dp_nan) = compute_direct_look_deltas(100, -50, 0.001, false, f32::NAN, 99.0);
        assert!((dh_nan - (-0.1)).abs() < 1e-6);
        assert!((dp_nan - 0.05).abs() < 1e-6);
    }
}
