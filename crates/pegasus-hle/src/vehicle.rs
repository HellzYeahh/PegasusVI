//! Vehicle seating, cinematic-camera detection, equipped-weapon probing, and
//! vehicle camera auto-center hold (`on` / `auto` 1.5 s / `off`) for build 1.0.2.1.
//!
//! All title globals and call-site offsets are relative to preferred base
//! `0x140000000` and are enabled only after verifying build 1.0.2.1's BLAKE3 hash
//! and call-site target bytes.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use pegasus_loader::callhook::{self, Regs, redirect_call};

use crate::mapmouse as world_map;
use crate::modules::gameinput::mouse::{self as kbm, AutoCenterMode as CamHoldMode};

/// Verified build 1.0.2.1 RVAs, ECS indices, and struct field offsets.
mod title_abi {
    pub const BUILD_HASH_PREFIX: &str = "b99f876b74d4a77f";

    pub const FRONTEND_ACTIVE_RVA: usize = 0x0984_8c01;
    pub const USER_PAUSE_RVA: usize = 0x0abb_e2e0;
    pub const MENU_PAUSE_RVA: usize = 0x0abb_e2e1;
    pub const SYS_PAUSE_RVA: usize = 0x0744_6278;
    pub const LOCAL_PLAYER_RVA: usize = 0x0ab5_6e38;

    pub const FOLLOW_AUTOCENTER_CALL_RVA: usize = 0x007c_5ee1;
    pub const FOLLOW_AUTOCENTER_FN_RVA: usize = 0x00b6_9900;

    pub const DIR_GAMEPLAY_RVA: usize = 0x099f_ece8;
    pub const DIR_CINEMATIC_A_RVA: usize = 0x098c_1470;
    pub const DIR_CINEMATIC_B_RVA: usize = 0x098c_1478;
    pub const DIR_DOMINANT_RVA: usize = 0x098c_14e8;
    pub const DIR_RENDER_STATE_OFF: u64 = 0x258;
    pub const DIR_PAUSED_OFF: u64 = 0x25e;

    pub const ENTITY_KIND_OFF: u64 = 0x30;
    pub const ENTITY_HANDLE_OFF: u64 = 0x9c;
    pub const KIND_VEHICLE: u8 = 2;
    pub const KIND_PED: u8 = 3;
    pub const HANDLE_INDEX_MASK: u32 = 0x0001_ffff;
    pub const HANDLE_TYPE_MASK: u32 = 0x003e_0000;
    pub const HANDLE_TYPE_VEHICLE: u32 = 0x0004_0000;
    pub const HANDLE_TYPE_PED: u32 = 0x0006_0000;

    pub const VEH_MODEL_INFO_OFF: u64 = 0x20;
    pub const MODEL_KIND_OFF: u64 = 0x99;
    pub const MODEL_KIND_MASK: u8 = 0x07;
    pub const MODEL_KIND_VEHICLE: u8 = 5;
    pub const VEH_CLASS_OFF: u64 = 0x1dc;
    pub const AIRCRAFT_CLASS_BITS: u32 = 0x62; // plane (1), heli (5), blimp (6)

    pub const PED_ECS_STRIDE_RVA: usize = 0x0abb_eecc;
    pub const PED_ECS_MAP_RVA: usize = 0x0abb_eed8;
    pub const PED_ECS_POOLS_RVA: usize = 0x0abb_eee8;
    pub const COMP_PED_VEH_ALT: usize = 0x46;
    pub const COMP_PED_VEH: usize = 0x47;
    pub const COMP_PED_WEAPON: usize = 0x4b;
    pub const WEAPON_HASH_OFF: u64 = 0x1714;
    pub const JOAAT_WEAPON_UNARMED: u32 = 0xa271_9263;
    pub const PED_VEH_ACTIVE_FLAG: u32 = 0x20;

    pub const PED_POOL_PRIMARY_RVA: usize = 0x0abb_6918;
    pub const PED_POOL_FALLBACK_RVA: usize = 0x0abb_e7d8;

    pub const ECS_REGISTRY_RVA: usize = 0x0abb_f3b0;
    pub const ECS_REGISTRY_STRIDE: usize = 0x238;
    pub const ECS_REG_VEH_SEAT_OFF: usize = 0x77;
}

const AUTO_HOLD_DURATION_US: u64 = 1_500_000;

/// Local player's seating role in the current frame.
#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
pub enum Seat {
    Driver,
    AircraftPilot,
    Passenger,
    #[default]
    None,
}

#[derive(Clone, Copy)]
struct PendingAutoCenter {
    saved_rip: u64,
    ac_ptr: u64,
    heading: f32,
    pitch: f32,
}

static IMAGE_BASE_ADDR: AtomicUsize = AtomicUsize::new(0);
static AC_RET_STUB: AtomicUsize = AtomicUsize::new(0);
static AC_HOOK_READY: AtomicBool = AtomicBool::new(false);
static KBD_DRIVING_ON: AtomicBool = AtomicBool::new(true);
static AC_MODE_RAW: AtomicU8 = AtomicU8::new(CamHoldMode::On as u8);
static LAST_MOUSE_US: AtomicU64 = AtomicU64::new(0);
static CLOCK_START: LazyLock<Instant> = LazyLock::new(Instant::now);

thread_local! {
    static AC_STACK: std::cell::RefCell<Vec<PendingAutoCenter>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn monotonic_us() -> u64 {
    CLOCK_START.elapsed().as_micros() as u64 + 1
}

#[inline]
fn valid_ptr4(addr: u64) -> bool {
    addr >= 0x1_0000 && (addr >> 47) == 0 && (addr & 3) == 0
}

#[inline]
fn valid_ptr2(addr: u64) -> bool {
    addr >= 0x1_0000 && (addr >> 47) == 0 && (addr & 1) == 0
}

/// Records mouse activity so `AutoCenterMode::Auto` holds the camera free for 1.5 s.
pub(crate) fn note_mouse_motion() {
    let is_auto = AC_MODE_RAW.load(Ordering::Relaxed) == CamHoldMode::Auto as u8;
    if AC_HOOK_READY.load(Ordering::Relaxed) && is_auto {
        LAST_MOUSE_US.store(monotonic_us(), Ordering::Relaxed);
    }
}

/// Reports whether the vehicle camera auto-center call redirect is installed.
pub(crate) fn auto_center_hook_active() -> bool {
    AC_HOOK_READY.load(Ordering::Relaxed)
}

fn bypass_active_at(mode: CamHoldMode, last_motion_us: u64, now_us: u64) -> bool {
    match mode {
        CamHoldMode::Off => true,
        CamHoldMode::On => false,
        CamHoldMode::Auto => {
            last_motion_us != 0 && now_us.saturating_sub(last_motion_us) < AUTO_HOLD_DURATION_US
        }
    }
}

fn should_hold_camera() -> bool {
    let mode = CamHoldMode::from_u8(AC_MODE_RAW.load(Ordering::Relaxed));
    let moved = LAST_MOUSE_US.load(Ordering::Relaxed);
    bypass_active_at(mode, moved, monotonic_us())
}

/// Updates live vehicle camera auto-center behavior from `F1 -> Controls`.
pub(crate) fn set_auto_center_mode(next_mode: CamHoldMode) {
    AC_MODE_RAW.store(next_mode as u8, Ordering::Release);
}

/// Updates live keyboard-driving enablement from `F1 -> Controls`.
pub(crate) fn set_keyboard_driving(enabled: bool) {
    KBD_DRIVING_ON.store(enabled, Ordering::Release);
}

fn advance_hold_mode(current: CamHoldMode) -> CamHoldMode {
    match current {
        CamHoldMode::On => CamHoldMode::Auto,
        CamHoldMode::Auto => CamHoldMode::Off,
        CamHoldMode::Off => CamHoldMode::On,
    }
}

/// Cycles vehicle auto-center mode (`auto -> off -> on -> auto`) on `F8`.
pub(crate) fn cycle_auto_center() -> CamHoldMode {
    let mut observed = AC_MODE_RAW.load(Ordering::Acquire);
    let chosen = loop {
        let next = advance_hold_mode(CamHoldMode::from_u8(observed));
        let exchanged = AC_MODE_RAW.compare_exchange_weak(
            observed,
            next as u8,
            Ordering::SeqCst,
            Ordering::Relaxed,
        );
        match exchanged {
            Ok(_) => break next,
            Err(current) => observed = current,
        }
    };
    tracing::info!(
        mode = chosen.as_str(),
        "vehicle: camera auto-center cycled via F8"
    );
    chosen
}

/// Reports whether keyboard driving is active on a supported title build.
pub(crate) fn keyboard_driving() -> bool {
    IMAGE_BASE_ADDR.load(Ordering::Relaxed) != 0 && KBD_DRIVING_ON.load(Ordering::Relaxed)
}

/// Verified build 1.0.2.1 title image reader for ECS, seat, camera, and weapon queries.
#[derive(Clone, Copy)]
struct TitleMemory(usize);

/// Component lookup descriptor (`stride`, `slot_map`, `pool_table`).
#[derive(Clone, Copy)]
struct EcsDirectory {
    stride: usize,
    slot_map: u64,
    pool_table: u64,
}

impl EcsDirectory {
    unsafe fn lookup(self, entity_idx: usize, comp_id: usize) -> Option<(u64, u64)> {
        let invalid_idx = title_abi::HANDLE_INDEX_MASK as usize;
        if entity_idx == invalid_idx
            || self.stride == 0
            || self.stride > 512
            || comp_id >= self.stride
            || !valid_ptr2(self.slot_map)
            || !valid_ptr4(self.pool_table)
        {
            return None;
        }
        // SAFETY: Validated table addresses and bounds.
        unsafe {
            let slot_ptr = (self.slot_map as *const u16).add(entity_idx * self.stride + comp_id);
            let slot_idx = slot_ptr.read_unaligned();
            if slot_idx == u16::MAX {
                return None;
            }
            let entry_off = (comp_id as u64) * 16;
            let pool_ptr = ((self.pool_table + entry_off) as *const u64).read_unaligned();
            let elem_bytes = ((self.pool_table + entry_off + 8) as *const u64).read_unaligned();
            if !valid_ptr4(pool_ptr) || elem_bytes == 0 || elem_bytes > 0x4_0000 {
                return None;
            }
            let comp_addr = pool_ptr.checked_add(u64::from(slot_idx).checked_mul(elem_bytes)?)?;
            valid_ptr4(comp_addr).then_some((comp_addr, elem_bytes))
        }
    }
}

impl TitleMemory {
    fn open() -> Option<Self> {
        let img_base = IMAGE_BASE_ADDR.load(Ordering::Acquire);
        (img_base != 0).then_some(Self(img_base))
    }

    unsafe fn u8_at(self, rva: usize) -> u8 {
        // SAFETY: `self.0` is validated build 1.0.2.1 base and `rva` lies inside `.data`.
        unsafe { ((self.0 + rva) as *const u8).read() }
    }

    unsafe fn u32_at(self, rva: usize) -> u32 {
        // SAFETY: `self.0` is validated build 1.0.2.1 base and `rva` lies inside `.data`.
        unsafe { ((self.0 + rva) as *const u32).read_unaligned() }
    }

    unsafe fn u64_at(self, rva: usize) -> u64 {
        // SAFETY: `self.0` is validated build 1.0.2.1 base and `rva` lies inside `.data`.
        unsafe { ((self.0 + rva) as *const u64).read_unaligned() }
    }

    fn gameplay_active(self) -> bool {
        if world_map::is_map_active() {
            return false;
        }
        // SAFETY: Validated 1.0.2.1 `.data` globals.
        unsafe {
            let unpaused = self.u8_at(title_abi::FRONTEND_ACTIVE_RVA) == 0
                && self.u8_at(title_abi::USER_PAUSE_RVA) == 0
                && self.u8_at(title_abi::MENU_PAUSE_RVA) == 0
                && self.u8_at(title_abi::SYS_PAUSE_RVA) == 0;
            unpaused && self.u64_at(title_abi::LOCAL_PLAYER_RVA) != 0
        }
    }

    unsafe fn ped_component(self, ped_handle: u32, comp_id: usize) -> Option<(u64, u64)> {
        if (ped_handle & title_abi::HANDLE_TYPE_MASK) != title_abi::HANDLE_TYPE_PED {
            return None;
        }
        // SAFETY: Validated 1.0.2.1 ped ECS globals.
        unsafe {
            let dir = EcsDirectory {
                stride: self.u32_at(title_abi::PED_ECS_STRIDE_RVA) as usize,
                slot_map: self.u64_at(title_abi::PED_ECS_MAP_RVA),
                pool_table: self.u64_at(title_abi::PED_ECS_POOLS_RVA),
            };
            let entity_idx = (ped_handle & title_abi::HANDLE_INDEX_MASK) as usize;
            dir.lookup(entity_idx, comp_id)
        }
    }

    unsafe fn vehicle_seat_component(self, veh_handle: u32) -> Option<u64> {
        if (veh_handle & title_abi::HANDLE_TYPE_MASK) != title_abi::HANDLE_TYPE_VEHICLE {
            return None;
        }
        let ent_idx = (veh_handle & title_abi::HANDLE_INDEX_MASK) as usize;
        let bucket = ((veh_handle >> 17) & 0x1f) as usize;
        let reg_rva = title_abi::ECS_REGISTRY_RVA + bucket * title_abi::ECS_REGISTRY_STRIDE;
        // SAFETY: Validated 32-entry global component registry in `.data`.
        unsafe {
            let seat_slot = usize::from(self.u8_at(reg_rva + title_abi::ECS_REG_VEH_SEAT_OFF));
            if seat_slot == 0xff {
                return None;
            }
            let dir = EcsDirectory {
                stride: self.u32_at(reg_rva + 0x14) as usize,
                slot_map: self.u64_at(reg_rva + 0x20),
                pool_table: self.u64_at(reg_rva + 0x30),
            };
            dir.lookup(ent_idx, seat_slot).map(|(ptr, _)| ptr)
        }
    }

    unsafe fn resolve_ped_pool_ref(self, ped_ref: u32) -> Option<u64> {
        let slot_idx = ped_ref & title_abi::HANDLE_INDEX_MASK;
        if slot_idx == title_abi::HANDLE_INDEX_MASK {
            return None;
        }
        // SAFETY: Ped pool pointers checked before dereference.
        unsafe {
            let primary = self.u64_at(title_abi::PED_POOL_PRIMARY_RVA);
            let pool = if valid_ptr4(primary) {
                primary
            } else {
                self.u64_at(title_abi::PED_POOL_FALLBACK_RVA)
            };
            if !valid_ptr4(pool) {
                return None;
            }
            let base_storage = (pool as *const u64).read_unaligned();
            let stride = u64::from(((pool + 0x08) as *const u32).read_unaligned());
            let flag_arr = ((pool + 0x28) as *const u64).read_unaligned();
            let occupied_bits = ((pool + 0x30) as *const u32).read_unaligned();
            if !valid_ptr4(base_storage)
                || !valid_ptr4(flag_arr)
                || occupied_bits == 0
                || stride == 0
                || stride > 0x4_0000
            {
                return None;
            }
            let slot_flag = ((flag_arr + u64::from(slot_idx) * 4) as *const u32).read_unaligned();
            let occupied = (slot_flag & occupied_bits) == occupied_bits;
            let gen_match = (slot_flag & 0x07fe_0000) == (ped_ref & 0xfffe_0000);
            if !occupied || !gen_match {
                return None;
            }
            let ped_addr = base_storage.checked_add(u64::from(slot_idx).checked_mul(stride)?)?;
            if !valid_ptr4(ped_addr) {
                return None;
            }
            let kind = ((ped_addr + title_abi::ENTITY_KIND_OFF) as *const u8).read();
            (kind == title_abi::KIND_PED).then_some(ped_addr)
        }
    }

    unsafe fn player_vehicle(self, ped_ptr: u64, ped_handle: u32) -> Option<u64> {
        // SAFETY: `ped_ptr` validated by caller; each dereferenced pointer is verified.
        unsafe {
            if ((ped_ptr + title_abi::ENTITY_KIND_OFF) as *const u8).read() != title_abi::KIND_PED {
                return None;
            }
            if let Some((veh_comp, _)) = self.ped_component(ped_handle, title_abi::COMP_PED_VEH) {
                let state_bits = ((veh_comp + 0x10) as *const u32).read_unaligned();
                let veh_ptr = ((veh_comp + 0x898) as *const u64).read_unaligned();
                if (state_bits & title_abi::PED_VEH_ACTIVE_FLAG) != 0
                    && valid_ptr4(veh_ptr)
                    && ((veh_ptr + title_abi::ENTITY_KIND_OFF) as *const u8).read()
                        == title_abi::KIND_VEHICLE
                {
                    return Some(veh_ptr);
                }
            }
            let Some((alt_comp, _)) = self.ped_component(ped_handle, title_abi::COMP_PED_VEH_ALT)
            else {
                return None;
            };
            if (((alt_comp + 0xdb2) as *const u8).read() & 1) == 0 {
                return None;
            }
            let veh_ptr = ((alt_comp + 0xda0) as *const u64).read_unaligned();
            let valid_veh = valid_ptr4(veh_ptr)
                && ((veh_ptr + title_abi::ENTITY_KIND_OFF) as *const u8).read()
                    == title_abi::KIND_VEHICLE;
            valid_veh.then_some(veh_ptr)
        }
    }

    unsafe fn ped_is_driver(self, veh_ptr: u64, ped_ptr: u64) -> bool {
        // SAFETY: `veh_ptr` is a validated vehicle pointer; seat pointers verified.
        unsafe {
            let veh_handle =
                ((veh_ptr + title_abi::ENTITY_HANDLE_OFF) as *const u32).read_unaligned();
            let Some(seat_comp) = self.vehicle_seat_component(veh_handle) else {
                return false;
            };
            let mgr = seat_comp + 0x40;
            let driver_idx = usize::from((mgr as *const u8).read());
            if driver_idx > 0x0f {
                return false;
            }
            let driver_ref =
                ((mgr + 0x44 + (driver_idx as u64) * 4) as *const u32).read_unaligned();
            self.resolve_ped_pool_ref(driver_ref) == Some(ped_ptr)
        }
    }

    unsafe fn current_seat(self) -> Seat {
        // SAFETY: Validated 1.0.2.1 player pointer and ECS tables.
        unsafe {
            let player = self.u64_at(title_abi::LOCAL_PLAYER_RVA);
            if !valid_ptr4(player) {
                return Seat::None;
            }
            let handle = ((player + title_abi::ENTITY_HANDLE_OFF) as *const u32).read_unaligned();
            let Some(veh_ptr) = self.player_vehicle(player, handle) else {
                return Seat::None;
            };
            if !self.ped_is_driver(veh_ptr, player) {
                return Seat::Passenger;
            }
            if vehicle_is_aircraft(veh_ptr) {
                return Seat::AircraftPilot;
            }
            Seat::Driver
        }
    }

    unsafe fn active_cinematic_director(self) -> (bool, &'static str) {
        // SAFETY: Validated 1.0.2.1 camera director globals (or synthetic test buffer).
        unsafe {
            let dom = self.u64_at(title_abi::DIR_DOMINANT_RVA);
            let gameplay = self.u64_at(title_abi::DIR_GAMEPLAY_RVA);
            let cin_primary = self.u64_at(title_abi::DIR_CINEMATIC_A_RVA);
            let cin_secondary = self.u64_at(title_abi::DIR_CINEMATIC_B_RVA);
            if is_director_active(cin_primary, dom) {
                return (true, "director_cinematic_a");
            }
            if is_director_active(cin_secondary, dom) {
                return (true, "director_cinematic_b");
            }
            if valid_ptr4(dom) && valid_ptr4(gameplay) && dom != gameplay {
                return (true, "director_non_gameplay");
            }
            (false, "director_gameplay")
        }
    }

    unsafe fn read_equipped_weapon(self) -> Option<u32> {
        // SAFETY: Validated pointers, entity type check, and component stride bounds.
        unsafe {
            let player = self.u64_at(title_abi::LOCAL_PLAYER_RVA);
            if !valid_ptr4(player)
                || ((player + title_abi::ENTITY_KIND_OFF) as *const u8).read()
                    != title_abi::KIND_PED
            {
                return None;
            }
            let handle = ((player + title_abi::ENTITY_HANDLE_OFF) as *const u32).read_unaligned();
            let (comp_ptr, comp_size) = self.ped_component(handle, title_abi::COMP_PED_WEAPON)?;
            if comp_size < title_abi::WEAPON_HASH_OFF + 4 {
                return None;
            }
            Some(((comp_ptr + title_abi::WEAPON_HASH_OFF) as *const u32).read_unaligned())
        }
    }
}

unsafe fn vehicle_is_aircraft(raw_veh: u64) -> bool {
    let veh = raw_veh & !0x0f;
    if !valid_ptr4(veh) {
        return false;
    }
    // SAFETY: Pointer-checked model info lookup.
    unsafe {
        let model_ptr = ((veh + title_abi::VEH_MODEL_INFO_OFF) as *const u64).read_unaligned();
        if !valid_ptr4(model_ptr) {
            return false;
        }
        let model_kind = ((model_ptr + title_abi::MODEL_KIND_OFF) as *const u8).read()
            & title_abi::MODEL_KIND_MASK;
        if model_kind != title_abi::MODEL_KIND_VEHICLE {
            return false;
        }
        let class_id = ((model_ptr + title_abi::VEH_CLASS_OFF) as *const u32).read_unaligned();
        class_id <= 6 && ((title_abi::AIRCRAFT_CLASS_BITS >> class_id) & 1) != 0
    }
}

unsafe fn is_director_active(director_ptr: u64, dominant_ptr: u64) -> bool {
    if !valid_ptr4(director_ptr) {
        return false;
    }
    if director_ptr == dominant_ptr {
        return true;
    }
    // SAFETY: Validated `camBaseDirector*` pointer.
    unsafe {
        let state =
            ((director_ptr + title_abi::DIR_RENDER_STATE_OFF) as *const u32).read_unaligned();
        let paused = ((director_ptr + title_abi::DIR_PAUSED_OFF) as *const u8).read();
        paused == 0 && state < 3
    }
}

fn inspect_auto_center_angles(ac_ptr: u64, flags: u64) -> Option<(f32, f32)> {
    if !should_hold_camera() || (flags & 0xff) != 0 || !valid_ptr4(ac_ptr) || seat() == Seat::None {
        return None;
    }
    // SAFETY: `ac_ptr + 0xd8` and `ac_ptr + 0xe0` point to current heading/pitch floats.
    let (heading, pitch) = unsafe {
        let h_addr = ((ac_ptr + 0xd8) as *const u64).read_unaligned();
        let p_addr = ((ac_ptr + 0xe0) as *const u64).read_unaligned();
        if !valid_ptr4(h_addr) || !valid_ptr4(p_addr) {
            return None;
        }
        (
            (h_addr as *const f32).read_unaligned(),
            (p_addr as *const f32).read_unaligned(),
        )
    };
    (heading.is_finite() && pitch.is_finite()).then_some((heading, pitch))
}

unsafe fn park_damped_spring(spring_ptr: *mut u8, rest_val: f32) {
    // SAFETY: Caller supplies a valid 0x1c-byte damped spring inside `camFollowAutoCenter`.
    unsafe {
        spring_ptr.cast::<f32>().write_unaligned(rest_val);
        spring_ptr.add(0x04).cast::<f32>().write_unaligned(0.0);
        spring_ptr.add(0x10).cast::<f32>().write_unaligned(rest_val);
        spring_ptr.add(0x18).cast::<f32>().write_unaligned(1.0);
    }
}

unsafe fn freeze_auto_center(ac_ptr: u64, heading: f32, pitch: f32) {
    let locked = [heading, pitch, 0.0_f32, 0.0_f32];
    // SAFETY: `ac_ptr` was validated prior to the call and output pointer is verified.
    unsafe {
        let out_addr = ((ac_ptr + 0xe8) as *const u64).read_unaligned();
        if valid_ptr4(out_addr) {
            (out_addr as *mut [f32; 4]).write_unaligned(locked);
        }
        let base = ac_ptr as *mut u8;
        base.add(0xf0).cast::<[f32; 4]>().write_unaligned(locked);
        for &(offset, val) in &[
            (0x48usize, 0.0_f32),
            (0x64usize, 0.0_f32),
            (0x80usize, heading),
            (0x9cusize, pitch),
        ] {
            park_damped_spring(base.add(offset), val);
        }
        base.add(0x178).cast::<f32>().write_unaligned(0.0);
    }
}

unsafe extern "C" fn on_auto_center_enter(regs: *mut Regs) {
    if !should_hold_camera() {
        return;
    }
    // SAFETY: `callhook` provides mutable saved volatile registers.
    let frame = unsafe { &mut *regs };
    let Ok(Some((heading, pitch))) =
        std::panic::catch_unwind(|| inspect_auto_center_angles(frame.rcx, frame.rdx))
    else {
        return;
    };
    AC_STACK.with(|stack| {
        stack.borrow_mut().push(PendingAutoCenter {
            saved_rip: frame.ret,
            ac_ptr: frame.rcx,
            heading,
            pitch,
        });
    });
    frame.ret = AC_RET_STUB.load(Ordering::Relaxed) as u64;
}

unsafe extern "C" fn on_auto_center_exit(_rax: u64, ret_slot: *mut u64) {
    let frame = AC_STACK.with(|stack| stack.borrow_mut().pop());
    let Some(PendingAutoCenter {
        saved_rip,
        ac_ptr,
        heading,
        pitch,
    }) = frame
    else {
        std::process::abort();
    };
    // SAFETY: `after_stub` exposes the writable stack return address slot.
    unsafe { ret_slot.write(saved_rip) };
    drop(std::panic::catch_unwind(|| {
        // SAFETY: `ac_ptr` was validated on entry for this call frame.
        unsafe { freeze_auto_center(ac_ptr, heading, pitch) };
    }));
}

/// Returns where the local player is currently seated (`Seat::None` on foot or out of play).
pub(crate) fn seat() -> Seat {
    static PREV_SEAT: AtomicU8 = AtomicU8::new(0);
    let resolved = match TitleMemory::open() {
        Some(mem) if mem.gameplay_active() => {
            // SAFETY: `TitleMemory::open` succeeds only for validated build 1.0.2.1.
            unsafe { mem.current_seat() }
        }
        _ => Seat::None,
    };
    let tag = resolved as u8;
    if PREV_SEAT.swap(tag, Ordering::Relaxed) != tag {
        tracing::debug!(seat = ?resolved, "vehicle controls: seat changed");
    }
    resolved
}

/// Reports whether the Cinematic Camera (or another non-gameplay camera director) is active.
pub(crate) fn is_cinematic_camera_active() -> bool {
    static PREV_CINEMATIC: AtomicBool = AtomicBool::new(false);
    let (active, kind) = match TitleMemory::open() {
        Some(mem) if mem.gameplay_active() => {
            // SAFETY: Validated 1.0.2.1 director globals.
            unsafe { mem.active_cinematic_director() }
        }
        _ => (false, "inactive"),
    };
    if PREV_CINEMATIC.swap(active, Ordering::Relaxed) != active {
        tracing::debug!(
            cinematic = active,
            director = kind,
            "vehicle controls: cinematic camera changed"
        );
    }
    active
}

/// Reads the local player's currently equipped weapon hash from ECS component `0x4b`.
pub(crate) fn equipped_weapon_hash() -> Option<u32> {
    let mem = TitleMemory::open()?;
    if !mem.gameplay_active() {
        return None;
    }
    // SAFETY: Validated build 1.0.2.1 image in active gameplay.
    unsafe { mem.read_equipped_weapon() }
}

/// Reports `Some(true)` when unarmed (`WEAPON_UNARMED`), `Some(false)` when holding
/// a weapon, or `None` when out of play or on an unsupported build.
pub(crate) fn is_unarmed() -> Option<bool> {
    static PREV_CODE: AtomicU8 = AtomicU8::new(u8::MAX);
    let state = equipped_weapon_hash().map(|hash| hash == title_abi::JOAAT_WEAPON_UNARMED);
    let encoded = match state {
        None => 0u8,
        Some(false) => 1u8,
        Some(true) => 2u8,
    };
    if PREV_CODE.swap(encoded, Ordering::Relaxed) != encoded {
        tracing::debug!(
            unarmed = ?state,
            "vehicle controls: local player unarmed state changed"
        );
    }
    state
}

unsafe fn attach_auto_center_hook(image_base: usize, initial_mode: CamHoldMode) {
    let trampoline = match callhook::after_stub(on_auto_center_exit) {
        Ok(addr) => addr,
        Err(err) => {
            tracing::warn!(error = %err, "vehicle controls: auto-center after_stub failed");
            return;
        }
    };
    AC_RET_STUB.store(trampoline, Ordering::Relaxed);
    // SAFETY: Caller guarantees exclusive patch access; `redirect_call` verifies the 5-byte call.
    let hook_res = unsafe {
        redirect_call(
            image_base + title_abi::FOLLOW_AUTOCENTER_CALL_RVA,
            image_base + title_abi::FOLLOW_AUTOCENTER_FN_RVA,
            on_auto_center_enter,
        )
    };
    if let Err(err) = hook_res {
        tracing::warn!(
            error = %err,
            "vehicle controls: auto-center redirect failed; stock behavior retained"
        );
        return;
    }
    AC_HOOK_READY.store(true, Ordering::Release);
    let kbd_on = KBD_DRIVING_ON.load(Ordering::Relaxed);
    println!(
        "vehicle        hooks installed (keyboard_driving={kbd_on}, auto_center={})",
        initial_mode.as_str()
    );
    tracing::info!(
        mode = initial_mode.as_str(),
        "vehicle: follow-camera auto-center hook installed (F8 cycles auto/off/on)"
    );
}

/// Initializes build 1.0.2.1 vehicle/weapon probing and installs the auto-center hook
/// unless startup input mode is strictly `Gamepad` with no flight overrides.
///
/// # Safety
/// `image_base` is the mapped title image before any title thread begins running.
pub unsafe fn install(build_digest: &str, image_base: usize) {
    let kbd_wanted = kbm::keyboard_driving_wanted();
    let initial_ac = kbm::vehicle_auto_center_mode();
    KBD_DRIVING_ON.store(kbd_wanted, Ordering::Release);
    AC_MODE_RAW.store(initial_ac as u8, Ordering::Release);

    let strict_pad =
        matches!(kbm::controls_mode(), kbm::ControlsMode::Pad) && !kbm::flight_overrides_bound();
    if strict_pad {
        return;
    }
    let prefix_ok = build_digest
        .get(..title_abi::BUILD_HASH_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(title_abi::BUILD_HASH_PREFIX));
    if !prefix_ok {
        tracing::warn!(
            "vehicle controls: unsupported build hash; keyboard driving and auto-center disabled"
        );
        return;
    }
    IMAGE_BASE_ADDR.store(image_base, Ordering::Release);
    if kbd_wanted {
        tracing::info!("vehicle controls: keyboard driving enabled (W/S gas & brake)");
    }
    // SAFETY: Caller's startup invariant.
    unsafe { attach_auto_center_hook(image_base, initial_ac) };
}

#[cfg(test)]
mod vehicle_unit_tests {
    use super::{
        AC_MODE_RAW, CamHoldMode, Ordering, TitleMemory, bypass_active_at, cycle_auto_center,
        title_abi,
    };

    fn poke_u32(mem: &mut [u8], off: usize, val: u32) {
        mem[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    }

    fn poke_u64(mem: &mut [u8], off: usize, val: u64) {
        mem[off..off + 8].copy_from_slice(&val.to_ne_bytes());
    }

    #[test]
    fn auto_center_hold_delays_and_cycles_three_states() {
        assert!(!bypass_active_at(CamHoldMode::On, 100, 200));
        assert!(bypass_active_at(CamHoldMode::Off, 0, 10_000_000));
        assert!(!bypass_active_at(CamHoldMode::Auto, 0, 500_000));
        assert!(bypass_active_at(CamHoldMode::Auto, 1_000_000, 2_499_999));
        assert!(!bypass_active_at(CamHoldMode::Auto, 1_000_000, 2_500_000));

        AC_MODE_RAW.store(CamHoldMode::On as u8, Ordering::SeqCst);
        for expected in [CamHoldMode::Auto, CamHoldMode::Off, CamHoldMode::On] {
            assert_eq!(cycle_auto_center(), expected);
        }
    }

    #[test]
    fn cinematic_camera_active_matches_dominant_director_pointer() {
        let mut fake_img = vec![0u8; title_abi::DIR_GAMEPLAY_RVA + 16];
        let mem = TitleMemory(fake_img.as_ptr() as usize);

        let mut dir_cin_a = vec![0u64; 0x60];
        let mut dir_cin_b = vec![0u64; 0x60];
        let dir_gameplay = vec![0u64; 0x60];
        let dir_other = vec![0u64; 0x60];

        let set_state = |buf: &mut [u64], render_state: u32| {
            let raw = unsafe {
                std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.len() * 8)
            };
            poke_u32(raw, title_abi::DIR_RENDER_STATE_OFF as usize, render_state);
        };
        set_state(&mut dir_cin_a, 3);
        set_state(&mut dir_cin_b, 3);

        let ptr_a = dir_cin_a.as_ptr() as u64;
        let ptr_b = dir_cin_b.as_ptr() as u64;
        let ptr_gp = dir_gameplay.as_ptr() as u64;
        let ptr_misc = dir_other.as_ptr() as u64;

        let check = |img: &mut [u8], dom: u64| {
            poke_u64(img, title_abi::DIR_DOMINANT_RVA, dom);
            unsafe { TitleMemory(img.as_ptr() as usize).active_cinematic_director() }
        };

        assert!(!unsafe { mem.active_cinematic_director() }.0);
        poke_u64(&mut fake_img, title_abi::DIR_GAMEPLAY_RVA, ptr_gp);
        poke_u64(&mut fake_img, title_abi::DIR_CINEMATIC_A_RVA, ptr_a);
        poke_u64(&mut fake_img, title_abi::DIR_CINEMATIC_B_RVA, ptr_b);
        assert_eq!(check(&mut fake_img, ptr_gp), (false, "director_gameplay"));
        assert_eq!(check(&mut fake_img, ptr_a), (true, "director_cinematic_a"));
        assert_eq!(check(&mut fake_img, ptr_b), (true, "director_cinematic_b"));

        set_state(&mut dir_cin_b, 1);
        assert_eq!(check(&mut fake_img, ptr_gp), (true, "director_cinematic_b"));

        set_state(&mut dir_cin_b, 3);
        assert_eq!(
            check(&mut fake_img, ptr_misc),
            (true, "director_non_gameplay")
        );

        poke_u64(&mut fake_img, title_abi::DIR_GAMEPLAY_RVA, 0);
        poke_u64(&mut fake_img, title_abi::DIR_CINEMATIC_A_RVA, 0x100);
        poke_u64(&mut fake_img, title_abi::DIR_CINEMATIC_B_RVA, 0x100);
        assert!(!check(&mut fake_img, 0x100).0);
    }

    #[test]
    fn weapon_probe_distinguishes_unarmed_and_pistol() {
        let mut fake_img = vec![0u8; title_abi::PED_ECS_POOLS_RVA + 16];
        let mut ped_obj = vec![0u8; 0x100];
        ped_obj[title_abi::ENTITY_KIND_OFF as usize] = title_abi::KIND_PED;
        let ped_slot = 1usize;
        let handle = 0x0046_0000 | (ped_slot as u32);
        poke_u32(&mut ped_obj, title_abi::ENTITY_HANDLE_OFF as usize, handle);

        let stride = title_abi::COMP_PED_WEAPON + 2;
        let mut slot_map = vec![u16::MAX; (ped_slot + 1) * stride];
        slot_map[ped_slot * stride + title_abi::COMP_PED_WEAPON] = 0;

        let comp_bytes = 0x1930usize;
        let mut weapon_pool = vec![0u8; comp_bytes];
        poke_u32(
            &mut weapon_pool,
            title_abi::WEAPON_HASH_OFF as usize,
            title_abi::JOAAT_WEAPON_UNARMED,
        );

        let mut pool_entries = vec![0u64; stride * 2];
        pool_entries[title_abi::COMP_PED_WEAPON * 2] = weapon_pool.as_ptr() as u64;
        pool_entries[title_abi::COMP_PED_WEAPON * 2 + 1] = comp_bytes as u64;

        poke_u64(
            &mut fake_img,
            title_abi::LOCAL_PLAYER_RVA,
            ped_obj.as_ptr() as u64,
        );
        poke_u32(&mut fake_img, title_abi::PED_ECS_STRIDE_RVA, stride as u32);
        poke_u64(
            &mut fake_img,
            title_abi::PED_ECS_MAP_RVA,
            slot_map.as_ptr() as u64,
        );
        poke_u64(
            &mut fake_img,
            title_abi::PED_ECS_POOLS_RVA,
            pool_entries.as_ptr() as u64,
        );

        let mem = TitleMemory(fake_img.as_ptr() as usize);
        unsafe {
            assert_eq!(
                mem.read_equipped_weapon(),
                Some(title_abi::JOAAT_WEAPON_UNARMED)
            );
            poke_u32(
                &mut weapon_pool,
                title_abi::WEAPON_HASH_OFF as usize,
                0x1b06_d571,
            );
            assert_eq!(mem.read_equipped_weapon(), Some(0x1b06_d571));
        }
    }
}
