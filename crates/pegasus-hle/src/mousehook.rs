//! Direct 1:1 raw mouse look injection (`PEGASUS_MOUSE_CAMERA=direct|stick`)
//! and live HUD/menu inspection for GTA VI build 1.0.2.1.
//!
//! Hooks the title's `look_pull` entry (`0x140e4e3d0` relative to `0x140000000`)
//! and adds uncapped `f64`-accumulated `(dHeading, dPitch)` deltas directly into
//! the returned `LookInputBlock`, honoring the title's per-axis zoom scale
//! (`+0x30`, `+0x34`) with zero stick deadzone or console angular rate clamp.

use std::cell::RefCell;
use std::cmp::Ordering as CmpOrdering;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

use pegasus_loader::callhook::{self, Regs};

use crate::modules::gameinput::mouse as kbm;

/// Verified build 1.0.2.1 RVAs and `LookInputBlock` / HUD layout constants.
mod abi {
    pub const IMAGE_PREF_BASE: usize = 0x1_4000_0000;
    pub const LOOK_PULL_RVA: usize = 0x00e4_e3d0;
    pub const LOOK_PULL_BYTES: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

    pub const ENGINE_CLOCK_MS_RVA: usize = 0x0abb_ef40;
    pub const FRONTEND_FLAG_RVA: usize = 0x0984_8c01;
    pub const PAUSE_USER_RVA: usize = 0x0abb_e2e0;
    pub const PAUSE_MENU_RVA: usize = 0x0abb_e2e1;
    pub const PAUSE_SYS_RVA: usize = 0x0744_6278;
    pub const LOCAL_PLAYER_RVA: usize = 0x0ab5_6e38;
    pub const HUD_MANAGER_RVA: usize = 0x0999_abd8;
    pub const HUD_STATE_VFUNC_RVA: usize = 0x04df_8430;

    pub const JOAAT_QUICK_SELECT: u32 = 0x2c79_0e9c;
    pub const JOAAT_PAUSE_MENU: u32 = 0x01c4_6ad2;
    pub const JOAAT_SHOP_MENU: u32 = 0x4ce0_2008;

    pub const LOOK_OFF_HEADING: usize = 0x00;
    pub const LOOK_OFF_PITCH: usize = 0x04;
    pub const LOOK_OFF_ZOOM_X: usize = 0x30;
    pub const LOOK_OFF_ZOOM_Y: usize = 0x34;
    pub const LOOK_OFF_ACTIVE_WEIGHT: usize = 0x8c;
    pub const LOOK_OFF_TIMESTAMP_MS: usize = 0x90;
    pub const LOOK_OFF_ACTIVE_FLAG: usize = 0x94;
}

const BASE_RAD_PER_COUNT: f32 = 0.0015;
const CAMERA_LIVE_WINDOW_US: u64 = 250_000;
const BLEND_REUSE_WINDOW_US: u64 = 1_500;
const UI_CACHE_TTL_US: u64 = 50_000;

/// Live frontend/menu and radial-wheel snapshot read from the title's HUD state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiState {
    /// Weapon / equipment / radio wheel (`hud_quick_select`) is visible without pause/shop menus.
    pub radial_wheel: bool,
    /// Frontend, landing screen, pause menu, or shop overlay is active.
    pub menu_active: bool,
}

#[derive(Clone, Copy)]
struct ActiveLookFrame {
    saved_rip: u64,
    block_addr: u64,
}

#[derive(Clone, Copy, Default)]
struct BlendCache {
    block_addr: usize,
    stamp_us: u64,
    delta_x: i64,
    delta_y: i64,
}

struct DirectMotionQueue {
    accum_x: AtomicI64,
    accum_y: AtomicI64,
    last_pull_us: AtomicU64,
    blend: Mutex<BlendCache>,
}

impl DirectMotionQueue {
    const fn new() -> Self {
        Self {
            accum_x: AtomicI64::new(0),
            accum_y: AtomicI64::new(0),
            last_pull_us: AtomicU64::new(0),
            blend: Mutex::new(BlendCache {
                block_addr: 0,
                stamp_us: 0,
                delta_x: 0,
                delta_y: 0,
            }),
        }
    }

    fn push(&self, dx: i64, dy: i64) {
        if dx != 0 {
            self.accum_x.fetch_add(dx, Ordering::Relaxed);
        }
        if dy != 0 {
            self.accum_y.fetch_add(dy, Ordering::Relaxed);
        }
    }

    fn clear(&self) {
        self.accum_x.store(0, Ordering::Relaxed);
        self.accum_y.store(0, Ordering::Relaxed);
    }

    fn touch_pull(&self, stamp: u64) {
        self.last_pull_us.store(stamp, Ordering::Relaxed);
    }

    fn recently_polled(&self, stamp: u64) -> bool {
        let prev = self.last_pull_us.load(Ordering::Relaxed);
        prev != 0 && stamp.saturating_sub(prev) < CAMERA_LIVE_WINDOW_US
    }

    fn consume_for_block(&self, block_addr: usize, stamp: u64) -> (i64, i64) {
        let prev_pull = self.last_pull_us.swap(stamp, Ordering::Relaxed);
        let mut cache = self.blend.lock().unwrap_or_else(|e| e.into_inner());
        if cache.block_addr != 0
            && cache.block_addr != block_addr
            && stamp.saturating_sub(cache.stamp_us) < BLEND_REUSE_WINDOW_US
        {
            return (cache.delta_x, cache.delta_y);
        }
        let raw_x = self.accum_x.swap(0, Ordering::AcqRel);
        let raw_y = self.accum_y.swap(0, Ordering::AcqRel);
        let stale = prev_pull == 0 || stamp.saturating_sub(prev_pull) >= CAMERA_LIVE_WINDOW_US;
        let out = if stale { (0, 0) } else { (raw_x, raw_y) };
        *cache = BlendCache {
            block_addr,
            stamp_us: stamp,
            delta_x: out.0,
            delta_y: out.1,
        };
        out
    }
}

static MAPPED_BASE: AtomicUsize = AtomicUsize::new(0);
static RETURN_TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static DIRECT_MODE: AtomicBool = AtomicBool::new(true);
static CACHED_WHEEL: AtomicBool = AtomicBool::new(false);
static CACHED_MENU: AtomicBool = AtomicBool::new(false);
static CACHED_UI_STAMP_US: AtomicU64 = AtomicU64::new(0);
static MOTION_QUEUE: DirectMotionQueue = DirectMotionQueue::new();
static CLOCK_ORIGIN: LazyLock<Instant> = LazyLock::new(Instant::now);

static RAD_PER_COUNT: LazyLock<f32> = LazyLock::new(|| {
    pegasus_core::env::var("PEGASUS_MOUSE_CAMERA_SENS")
        .ok()
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .filter(|scale| scale.is_finite() && *scale >= 0.00005 && *scale <= 0.05)
        .unwrap_or(BASE_RAD_PER_COUNT)
});

thread_local! {
    static CALL_STACK: RefCell<Vec<ActiveLookFrame>> = const { RefCell::new(Vec::new()) };
}

fn elapsed_us() -> u64 {
    CLOCK_ORIGIN.elapsed().as_micros() as u64 + 1
}

#[inline]
fn valid_aligned_ptr(addr: u64) -> bool {
    addr >= 0x1_0000 && (addr >> 47) == 0 && (addr & 3) == 0
}

/// Parses `PEGASUS_MOUSE_CAMERA` / `controls.ini` `mouse_camera` (`direct` vs `stick`).
pub fn parse_direct_camera(value: Option<&str>) -> bool {
    let Some(raw) = value else {
        return true;
    };
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    !matches!(
        lower.as_str(),
        "0" | "off" | "false" | "no" | "stick" | "emulated"
    )
}

/// Reports whether the title look hook was installed cleanly.
pub fn hook_installed() -> bool {
    MAPPED_BASE.load(Ordering::Acquire) != 0
}

/// Reports whether direct 1:1 mouse camera injection is active.
pub(crate) fn active() -> bool {
    hook_installed() && DIRECT_MODE.load(Ordering::Relaxed)
}

/// Switches live between `Direct 1:1` (`true`) and `Stick` (`false`).
pub fn set_direct_enabled(enabled: bool) {
    let prior = DIRECT_MODE.swap(enabled, Ordering::Release);
    if prior != enabled {
        clear_motion();
        let label = if enabled { "direct" } else { "stick" };
        tracing::info!(
            mode = label,
            hook_installed = hook_installed(),
            "mouse camera: mode changed"
        );
    }
}

/// Refreshes the cached radial-wheel and menu flags from the input poll thread.
pub fn refresh_ui_state() -> UiState {
    let live = query_ui_state();
    CACHED_WHEEL.store(live.radial_wheel, Ordering::Relaxed);
    CACHED_MENU.store(live.menu_active, Ordering::Relaxed);
    CACHED_UI_STAMP_US.store(elapsed_us(), Ordering::Release);
    live
}

/// Refreshes cached UI state and returns whether the radial wheel is open.
#[allow(dead_code)]
pub(crate) fn refresh_radial_wheel_cache() -> bool {
    refresh_ui_state().radial_wheel
}

fn cache_is_fresh(stamp: u64) -> bool {
    let last = CACHED_UI_STAMP_US.load(Ordering::Acquire);
    last != 0 && stamp.saturating_sub(last) <= UI_CACHE_TTL_US
}

/// Returns cached menu-open state (falling back to a live probe if stale).
pub fn cached_menu_active() -> bool {
    if cache_is_fresh(elapsed_us()) {
        CACHED_MENU.load(Ordering::Relaxed)
    } else {
        query_ui_state().menu_active
    }
}

fn wheel_active_fast() -> bool {
    if !cache_is_fresh(elapsed_us()) {
        return is_radial_wheel_active();
    }
    CACHED_WHEEL.load(Ordering::Relaxed)
}

/// Queues 64-bit relative mouse counts from the raw-mouse sink.
pub fn add_motion_i64(delta_x: i64, delta_y: i64) {
    if active() {
        MOTION_QUEUE.push(delta_x, delta_y);
    }
}

/// Queues 32-bit relative mouse counts from `WM_INPUT`.
pub fn add_motion(delta_x: i32, delta_y: i32) {
    add_motion_i64(i64::from(delta_x), i64::from(delta_y));
}

/// Discards queued camera deltas (e.g. on cursor release or mode switch).
pub(crate) fn clear_motion() {
    MOTION_QUEUE.clear();
}

/// Computes uncapped 1:1 direct mouse camera `(dHeading, dPitch)` radian deltas
/// in `f64`, applying per-axis title zoom scaling and optional vertical inversion.
pub fn compute_direct_look_deltas(
    dx: i64,
    dy: i64,
    sens: f32,
    invert_y: bool,
    zoom_x: f32,
    zoom_y: f32,
) -> (f32, f32) {
    let rad_scale = if sens.is_finite() && sens > 0.0 {
        f64::from(sens)
    } else {
        f64::from(BASE_RAD_PER_COUNT)
    };
    let sanitize_zoom = |z: f32| -> f64 {
        if z.is_finite() && (0.02..=2.0).contains(&z) {
            f64::from(z)
        } else {
            1.0
        }
    };
    let pitch_sign = if invert_y { 1.0 } else { -1.0 };
    let d_heading = -(dx as f64) * rad_scale * sanitize_zoom(zoom_x);
    let d_pitch = (dy as f64) * pitch_sign * rad_scale * sanitize_zoom(zoom_y);
    let out_h = if d_heading.is_finite() {
        d_heading as f32
    } else {
        0.0
    };
    let out_p = if d_pitch.is_finite() {
        d_pitch as f32
    } else {
        0.0
    };
    (out_h, out_p)
}

/// Reports whether raw mouse deltas currently steer the direct camera hook
/// rather than falling back to the emulated right stick.
pub(crate) fn camera_live() -> bool {
    if !active() || kbm::right_stick_mouse_active() {
        return false;
    }
    MOTION_QUEUE.recently_polled(elapsed_us()) && !wheel_active_fast()
}

/// Scoped read-only probe over the validated build 1.0.2.1 title image.
struct HudProbe {
    image_base: usize,
}

impl HudProbe {
    fn open() -> Option<Self> {
        let base = MAPPED_BASE.load(Ordering::Acquire);
        (base != 0).then_some(Self { image_base: base })
    }

    unsafe fn read_u8(&self, rva: usize) -> u8 {
        // SAFETY: Caller verified `image_base` is build 1.0.2.1 and `rva` is in `.data`.
        unsafe { ((self.image_base + rva) as *const u8).read() }
    }

    unsafe fn read_u64(&self, rva: usize) -> u64 {
        // SAFETY: Caller verified `image_base` is build 1.0.2.1 and `rva` is in `.data`.
        unsafe { ((self.image_base + rva) as *const u64).read_unaligned() }
    }

    unsafe fn frontend_or_paused(&self) -> bool {
        // SAFETY: Validated 1.0.2.1 global flags.
        unsafe {
            self.read_u8(abi::FRONTEND_FLAG_RVA) != 0
                || self.read_u8(abi::PAUSE_USER_RVA) != 0
                || self.read_u8(abi::PAUSE_MENU_RVA) != 0
                || self.read_u8(abi::PAUSE_SYS_RVA) != 0
                || self.read_u64(abi::LOCAL_PLAYER_RVA) == 0
        }
    }

    unsafe fn directory(&self) -> Option<(u64, usize)> {
        // SAFETY: Validated 1.0.2.1 HUD manager global; pointer checked before deref.
        unsafe {
            let mgr_ptr = self.read_u64(abi::HUD_MANAGER_RVA);
            if !valid_aligned_ptr(mgr_ptr) {
                return None;
            }
            let table_ptr = ((mgr_ptr + 0x20) as *const u64).read_unaligned();
            let entry_cnt = usize::from(((mgr_ptr + 0x28) as *const u16).read_unaligned());
            if entry_cnt == 0 || entry_cnt > 4096 || !valid_aligned_ptr(table_ptr) {
                return None;
            }
            Some((table_ptr, entry_cnt))
        }
    }

    unsafe fn is_component_shown(&self, table_ptr: u64, count: usize, target_hash: u32) -> bool {
        let mut lo = 0usize;
        let mut hi = count;
        let expected_vfn = (self.image_base + abi::HUD_STATE_VFUNC_RVA) as u64;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let row_addr = table_ptr + (mid as u64) * 16;
            // SAFETY: `table_ptr` holds `count` 16-byte `(hash, comp_ptr)` rows.
            let key = unsafe { (row_addr as *const u32).read_unaligned() };
            match key.cmp(&target_hash) {
                CmpOrdering::Less => lo = mid + 1,
                CmpOrdering::Greater => hi = mid,
                CmpOrdering::Equal => {
                    // SAFETY: Pointer-checked HUD component and vtable lookup.
                    let comp = unsafe { ((row_addr + 8) as *const u64).read_unaligned() };
                    return unsafe { Self::component_is_visible(comp, expected_vfn) };
                }
            }
        }
        false
    }

    unsafe fn component_is_visible(comp: u64, expected_vfn: u64) -> bool {
        if !valid_aligned_ptr(comp) {
            return false;
        }
        let vtable_ptr = unsafe { (comp as *const u64).read_unaligned() };
        if !valid_aligned_ptr(vtable_ptr) {
            return false;
        }
        let state_vfn = unsafe { ((vtable_ptr + 0x28) as *const u64).read_unaligned() };
        if state_vfn != expected_vfn {
            return false;
        }
        let stage = unsafe { ((comp + 0x3a) as *const u8).read() };
        let sub = unsafe { ((comp + 0x38) as *const u16).read_unaligned() };
        if stage != 2 || sub != 0 {
            return false;
        }
        let vis_bits = unsafe { ((comp + 0x34) as *const u32).read_unaligned() };
        (vis_bits & 2) != 0 || (vis_bits & 1) == 0
    }
}

/// Reads live frontend/pause/shop menu and radial-wheel state in one HUD scan.
pub fn query_ui_state() -> UiState {
    let Some(probe) = HudProbe::open() else {
        return UiState::default();
    };
    // SAFETY: `HudProbe::open` succeeds only after build 1.0.2.1 verification.
    unsafe {
        if probe.frontend_or_paused() {
            return UiState {
                radial_wheel: false,
                menu_active: true,
            };
        }
        let Some((table_ptr, count)) = probe.directory() else {
            return UiState::default();
        };
        let pause_or_shop = probe.is_component_shown(table_ptr, count, abi::JOAAT_PAUSE_MENU)
            || probe.is_component_shown(table_ptr, count, abi::JOAAT_SHOP_MENU);
        if pause_or_shop {
            return UiState {
                radial_wheel: false,
                menu_active: true,
            };
        }
        let quick_select = probe.is_component_shown(table_ptr, count, abi::JOAAT_QUICK_SELECT);
        UiState {
            radial_wheel: quick_select,
            menu_active: false,
        }
    }
}

/// Reports whether the weapon / equipment / radio wheel is open with no menu overlay.
pub(crate) fn is_radial_wheel_active() -> bool {
    query_ui_state().radial_wheel
}

unsafe extern "C" fn on_look_enter(regs: *mut Regs) {
    if !DIRECT_MODE.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: `callhook` passes a live mutable register frame on entry.
    let frame = unsafe { &mut *regs };
    if !valid_aligned_ptr(frame.rcx) {
        return;
    }
    CALL_STACK.with(|stack| {
        stack.borrow_mut().push(ActiveLookFrame {
            saved_rip: frame.ret,
            block_addr: frame.rcx,
        });
    });
    frame.ret = RETURN_TRAMPOLINE.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn on_look_exit(_rax: u64, ret_slot: *mut u64) {
    let frame = CALL_STACK.with(|stack| stack.borrow_mut().pop());
    let Some(ActiveLookFrame {
        saved_rip,
        block_addr,
    }) = frame
    else {
        std::process::abort();
    };
    // SAFETY: `after_stub` provides a writable return-address slot.
    unsafe { ret_slot.write(saved_rip) };

    let stamp = elapsed_us();
    if !DIRECT_MODE.load(Ordering::Relaxed)
        || (!kbm::mouse_captured() && !crate::modules::gameinput::script::synth_mouse_active())
    {
        MOTION_QUEUE.clear();
        MOTION_QUEUE.touch_pull(stamp);
        return;
    }
    if wheel_active_fast() || kbm::right_stick_mouse_active() {
        MOTION_QUEUE.clear();
        return;
    }
    let (dx, dy) = MOTION_QUEUE.consume_for_block(block_addr as usize, stamp);
    // Snapshot the exact simulation-tick mouse accumulator and live per-axis zoom scale
    // for WarpForge Frame Warp even on zero-delta ticks so sim_qpc_ns stays lock-stepped.
    if pegasus_gpu::latewarp::is_enabled() {
        let sens = *RAD_PER_COUNT * kbm::camera_look_sensitivity();
        let invert = kbm::look_invert_y();
        // SAFETY: `block_addr` is the title's live `LookInputBlock` validated at entry.
        let (zoom_x, zoom_y) = unsafe {
            let block = block_addr as *const u8;
            let zx = block
                .add(abi::LOOK_OFF_ZOOM_X)
                .cast::<f32>()
                .read_unaligned();
            let zy = block
                .add(abi::LOOK_OFF_ZOOM_Y)
                .cast::<f32>()
                .read_unaligned();
            let clean = |z: f32| {
                if z.is_finite() && (0.02..=2.0).contains(&z) {
                    z
                } else {
                    1.0
                }
            };
            (clean(zx), clean(zy))
        };
        pegasus_core::warp_input::on_sim_input_sampled_with_scale(
            sens * zoom_x,
            sens * zoom_y,
            invert,
        );
    }
    if (dx | dy) == 0 {
        return;
    }
    drop(std::panic::catch_unwind(|| {
        let base = MAPPED_BASE.load(Ordering::Relaxed);
        let sens = *RAD_PER_COUNT * kbm::camera_look_sensitivity();
        let invert = kbm::look_invert_y();
        // SAFETY: `block_addr` is the title's live `LookInputBlock`; `base` is validated 1.0.2.1.
        unsafe {
            let block = block_addr as *mut u8;
            let zoom_x = block
                .add(abi::LOOK_OFF_ZOOM_X)
                .cast::<f32>()
                .read_unaligned();
            let zoom_y = block
                .add(abi::LOOK_OFF_ZOOM_Y)
                .cast::<f32>()
                .read_unaligned();
            let (dh, dp) = compute_direct_look_deltas(dx, dy, sens, invert, zoom_x, zoom_y);

            let h_slot = block.add(abi::LOOK_OFF_HEADING).cast::<f32>();
            let p_slot = block.add(abi::LOOK_OFF_PITCH).cast::<f32>();
            let prev_h = h_slot.read_unaligned();
            let prev_p = p_slot.read_unaligned();
            h_slot.write_unaligned(if prev_h.is_finite() { prev_h + dh } else { dh });
            p_slot.write_unaligned(if prev_p.is_finite() { prev_p + dp } else { dp });

            let clock_ms = ((base + abi::ENGINE_CLOCK_MS_RVA) as *const u32).read_unaligned();
            block
                .add(abi::LOOK_OFF_ACTIVE_WEIGHT)
                .cast::<f32>()
                .write_unaligned(1.0);
            block
                .add(abi::LOOK_OFF_TIMESTAMP_MS)
                .cast::<u32>()
                .write_unaligned(clock_ms);
            block.add(abi::LOOK_OFF_ACTIVE_FLAG).write(1);
        }
    }));
}

fn read_image_slice(base: usize, rva: usize, len: usize) -> Option<Vec<u8>> {
    let end_offset = rva.checked_add(len)?;
    if end_offset > crate::runtime::image_size(base) {
        return None;
    }
    // SAFETY: Verified `[base + rva, base + end_offset)` falls inside the mapped title image.
    Some(unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) }.to_vec())
}

/// Installs the direct 1:1 mouse camera hook on build 1.0.2.1 unless startup
/// mode is strictly `ControlsMode::Pad`.
///
/// # Safety
/// `image_base` points to the mapped title image before any title threads begin running.
pub unsafe fn install(image_base: usize) {
    let want_direct = kbm::mouse_camera_direct();
    DIRECT_MODE.store(want_direct, Ordering::Release);
    if matches!(kbm::controls_mode(), kbm::ControlsMode::Pad) {
        return;
    }
    let observed = read_image_slice(image_base, abi::LOOK_PULL_RVA, abi::LOOK_PULL_BYTES.len())
        .unwrap_or_default();
    if observed != abi::LOOK_PULL_BYTES {
        tracing::warn!(
            ?observed,
            "mouse camera: look_pull prologue mismatch; keeping stick look"
        );
        return;
    }
    let trampoline = match callhook::after_stub(on_look_exit) {
        Ok(addr) => addr,
        Err(err) => {
            tracing::warn!(error = %err, "mouse camera: after_stub allocation failed");
            return;
        }
    };
    RETURN_TRAMPOLINE.store(trampoline, Ordering::Relaxed);
    MAPPED_BASE.store(image_base, Ordering::Release);
    // SAFETY: Caller guarantees exclusive image patch access; `hook_entry` re-validates bytes.
    let hook_result = unsafe {
        callhook::hook_entry(
            image_base + abi::LOOK_PULL_RVA,
            &abi::LOOK_PULL_BYTES,
            on_look_enter,
        )
    };
    if let Err(err) = hook_result {
        MAPPED_BASE.store(0, Ordering::Release);
        tracing::warn!(
            error = %err,
            "mouse camera: look_pull hook failed; falling back to stick look"
        );
        return;
    }
    let mode_name = if want_direct { "direct" } else { "stick" };
    let preferred_va = abi::IMAGE_PREF_BASE + abi::LOOK_PULL_RVA;
    println!(
        "mouse camera   direct 1:1 hook installed at {preferred_va:#x} (mode={mode_name}, sens={:.4})",
        *RAD_PER_COUNT
    );
    tracing::info!(
        va = format_args!("{preferred_va:#x}"),
        mode = mode_name,
        rad_per_count = *RAD_PER_COUNT,
        "mouse camera: direct 1:1 camera hook active"
    );
}

#[cfg(test)]
mod mousehook_tests {
    use super::{
        DIRECT_MODE, MOTION_QUEUE, Ordering, active, compute_direct_look_deltas,
        parse_direct_camera, set_direct_enabled,
    };

    #[test]
    fn parse_direct_camera_defaults_on_and_honors_stick_opt_out() {
        for raw in [None, Some(""), Some("direct"), Some("1"), Some("native")] {
            assert!(parse_direct_camera(raw), "expected direct for {raw:?}");
        }
        for raw in [
            Some("stick"),
            Some("emulated"),
            Some("0"),
            Some("off"),
            Some("false"),
            Some(" OFF "),
        ] {
            assert!(!parse_direct_camera(raw), "expected stick for {raw:?}");
        }
    }

    #[test]
    fn set_direct_enabled_clears_motion_and_toggles_cleanly() {
        let saved = DIRECT_MODE.load(Ordering::Relaxed);
        set_direct_enabled(true);
        MOTION_QUEUE.push(42, -17);
        set_direct_enabled(false);
        assert_eq!(MOTION_QUEUE.accum_x.load(Ordering::Relaxed), 0);
        assert_eq!(MOTION_QUEUE.accum_y.load(Ordering::Relaxed), 0);
        assert!(!active());
        set_direct_enabled(saved);
    }

    #[test]
    fn direct_look_deltas_are_uncapped_for_high_dpi_flicks_and_honor_zoom_and_invert() {
        let (dh, dp) = compute_direct_look_deltas(4_000, -1_200, 0.0015, false, 1.0, 1.0);
        assert!((dh + 6.0).abs() < 1e-5, "dh={dh}");
        assert!((dp - 1.8).abs() < 1e-5, "dp={dp}");

        let (dh_z, dp_z) = compute_direct_look_deltas(200, 100, 0.002, true, 0.5, 0.25);
        assert!((dh_z + 0.2).abs() < 1e-6);
        assert!((dp_z - 0.05).abs() < 1e-6);

        let (dh_nan, dp_nan) = compute_direct_look_deltas(100, -50, 0.001, false, f32::NAN, 99.0);
        assert!((dh_nan + 0.1).abs() < 1e-6);
        assert!((dp_nan - 0.05).abs() < 1e-6);
    }
}
