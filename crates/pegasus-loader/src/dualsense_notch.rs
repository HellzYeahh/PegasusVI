//! DualSense R2 adaptive-trigger vehicle throttle notch hook.
//!
//! Wraps the Series X vehicle trigger-effect producer (`0x140d1b510`, called
//! from `0x140d1ab6a`) so that when a PlayStation DualSense controller is
//! active, the existing trigger-effect source (`1937662562`) receives the
//! vehicle throttle notch profile key (skipping vehicle class 8, keeping
//! classes 9..=11 always enabled, and applying a +/-0.1 throttle hysteresis
//! band when component 17 gear flags at `+0x5d0`/`+0x5d8` clear).

use atom::Ordering;
use std::sync::atomic as atom;

// Verified game_scarlett_master.exe (1.0.2.1) RVAs for vehicle trigger-effect pipeline.
const PRODUCER_CALL_RVA: usize = 0xD1_AB6A;
const PRODUCER_FN_RVA: usize = 0xD1_B510;
const PLAYER_VEHICLE_FN_RVA: usize = 0x4DD_7540;
const CONTROL_MODE_FN_RVA: usize = 0x74_F3B0;
const PROFILE_CHOOSER_FN_RVA: usize = 0xD1_BC90;
const PRODUCER_GATE_FN_RVA: usize = 0xD1_BAB0;
const SOURCE_FIND_FN_RVA: usize = 0xD1_B0B0;
const SOURCE_GET_FN_RVA: usize = 0xD1_B010;
const COMP12_LOOKUP_FN_RVA: usize = 0x4EC_2D10;
const COMP17_LOOKUP_FN_RVA: usize = 0x4E2_4670;

const THROTTLE_NOTCH_HASH: u32 = 1_937_662_562;
const TRIGGER_SOURCE_TYPE_HASH: u32 = 3_185_043_843;

type ProducerFn = extern "system" fn(usize, usize) -> u8;
type EntityLookupFn = extern "system" fn(u32) -> usize;
type ControlModeFn = extern "system" fn(usize) -> u32;
type ProfileChooserFn = extern "system" fn(usize, *mut u32, *mut u32, u8) -> u64;
type ProducerGateFn = extern "system" fn(u32, u64, u8) -> u8;
type SourceFindFn = extern "system" fn(usize, *mut [u8; 4], u32) -> u64;
type SourceGetFn = extern "system" fn(usize, *mut [usize; 2], *const [u8; 4]) -> u64;
type IsSourceTypeFn = extern "system" fn(usize, u32) -> u8;
type ApplyKeyFn = extern "system" fn(usize, u32);

static IMAGE_BASE: atom::AtomicUsize = atom::AtomicUsize::new(0);
static LOG_ENABLED: atom::AtomicBool = atom::AtomicBool::new(false);
static HOOK_ACTIVE: atom::AtomicBool = atom::AtomicBool::new(false);
static HELD_THROTTLE_BITS: atom::AtomicU32 = atom::AtomicU32::new((-1.0f32).to_bits());
static ACTIVE_PAD_PTR: atom::AtomicUsize = atom::AtomicUsize::new(0);
static PREV_LOG_SIGNATURE: atom::AtomicU32 = atom::AtomicU32::new(u32::MAX);

/// Toggles the DualSense R2 vehicle throttle notch hook at runtime.
pub fn set_active(enabled: bool) {
    HOOK_ACTIVE.store(enabled, Ordering::Relaxed);
}

/// Stores the active title pad object pointer (right-trigger float resides at `+0x4c`).
pub fn set_pad(pad_va: usize) {
    ACTIVE_PAD_PTR.store(pad_va, Ordering::Relaxed);
}

/// Evaluates whether the notch profile stays active for the current frame,
/// updating `held_throttle` hysteresis state in place.
fn eval_notch_state(
    veh_class: u8,
    allowed: bool,
    in_gear: bool,
    r2_val: f32,
    held_throttle: &mut f32,
) -> bool {
    if !allowed {
        return false;
    }
    if veh_class >= 9 && veh_class <= 11 {
        return true;
    }
    if in_gear {
        *held_throttle = r2_val;
        return true;
    }
    let within_band = r2_val < (*held_throttle + 0.1) && r2_val > (*held_throttle - 0.1);
    if within_band {
        return true;
    }
    *held_throttle = -1.0;
    false
}

fn read_right_trigger() -> f32 {
    let pad_va = ACTIVE_PAD_PTR.load(Ordering::Relaxed);
    if pad_va == 0 {
        return -1.0;
    }
    // SAFETY: pad object pointer captured from the title's live effect callback; R2 sits at +0x4c.
    let raw = unsafe { *((pad_va + 0x4C) as *const f32) };
    if raw.is_finite() {
        raw.clamp(-1.0, 1.0)
    } else {
        -1.0f32
    }
}

#[inline]
fn resolve_fn<F>(rva: usize) -> F {
    let va = IMAGE_BASE.load(Ordering::Relaxed) + rva;
    // SAFETY: caller supplies the verified Win64 function-pointer signature matching `rva`.
    unsafe { std::mem::transmute_copy(&va) }
}

extern "system" fn producer_wrapper(owner: usize, player: usize) -> u8 {
    let orig: ProducerFn = resolve_fn(PRODUCER_FN_RVA);
    let ret = orig(owner, player);
    if HOOK_ACTIVE.load(Ordering::Relaxed) {
        // SAFETY: invoked immediately after the original producer with its live title pointers.
        unsafe { apply_vehicle_notch(owner, player) };
    }
    ret
}

unsafe fn apply_vehicle_notch(owner_va: usize, player_va: usize) {
    if owner_va == 0 || player_va == 0 {
        return;
    }
    // SAFETY: mirrors the title's own vehicle producer reads and helper invocations on the game thread.
    unsafe {
        let player_id = ((player_va + 0x9C) as *const u32).read();
        let holder = resolve_fn::<EntityLookupFn>(PLAYER_VEHICLE_FN_RVA)(player_id);
        if holder == 0 || (*((holder + 16) as *const u8) & 0x20) == 0 {
            return;
        }
        let veh_va = ((holder + 0x898) as *const usize).read();
        if veh_va == 0 {
            return;
        }
        let veh_class = *((veh_va + 0xFA) as *const u8);
        if veh_class == 8 {
            return;
        }

        let veh_id = ((veh_va + 0x9C) as *const u32).read();
        let ctrl_mode = resolve_fn::<ControlModeFn>(CONTROL_MODE_FN_RVA)(player_va);
        let simple_drive = (ctrl_mode & !2) == 0 || ctrl_mode == 3;
        let mut profile_key = 0u32;
        let mut aux_key = 0u32;
        resolve_fn::<ProfileChooserFn>(PROFILE_CHOOSER_FN_RVA)(
            veh_va,
            &mut profile_key,
            &mut aux_key,
            u8::from(simple_drive),
        );

        let gate_fn = resolve_fn::<ProducerGateFn>(PRODUCER_GATE_FN_RVA);
        let gate_ok = gate_fn(player_id, u64::from(veh_id), veh_class) != 0;
        let comp12 = resolve_fn::<EntityLookupFn>(COMP12_LOOKUP_FN_RVA)(veh_id);
        let script_flag = comp12 == 0 || *((comp12 + 0x14D) as *const u8) != 0;
        let in_gear = match resolve_fn::<EntityLookupFn>(COMP17_LOOKUP_FN_RVA)(veh_id) {
            0 => false,
            comp => {
                *((comp + 0x5D0) as *const u16) != 0xFFFF
                    && *((comp + 0x5D8) as *const u16) != 0xFFFF
            }
        };

        let r2_val = read_right_trigger();
        let mut held = f32::from_bits(HELD_THROTTLE_BITS.load(Ordering::Relaxed));
        let enable_notch = eval_notch_state(
            veh_class,
            gate_ok && script_flag,
            in_gear,
            r2_val,
            &mut held,
        );
        HELD_THROTTLE_BITS.store(held.to_bits(), Ordering::Relaxed);

        let registry_va = owner_va + 704;
        let mut found_handle = [0u8; 4];
        resolve_fn::<SourceFindFn>(SOURCE_FIND_FN_RVA)(
            registry_va,
            &mut found_handle,
            THROTTLE_NOTCH_HASH,
        );
        if found_handle[2] == 0 || u16::from_le_bytes([found_handle[0], found_handle[1]]) == 0 {
            return;
        }
        let query_handle = [found_handle[0], found_handle[1], found_handle[2], 0];
        let mut resolved = [0usize; 2];
        resolve_fn::<SourceGetFn>(SOURCE_GET_FN_RVA)(registry_va, &mut resolved, &query_handle);
        let (refcount_ptr, source_obj) = (resolved[0], resolved[1]);
        if source_obj == 0 {
            return;
        }

        let vtbl = *(source_obj as *const *const usize);
        let check_type: IsSourceTypeFn = std::mem::transmute(*vtbl);
        let busy_counter = &*((owner_va + 744) as *const atom::AtomicI32);
        if check_type(source_obj, TRIGGER_SOURCE_TYPE_HASH) != 0 {
            busy_counter.fetch_add(1, Ordering::SeqCst);
            (*(refcount_ptr as *const atom::AtomicI32)).fetch_sub(1, Ordering::SeqCst);
            if enable_notch {
                let apply_key: ApplyKeyFn = std::mem::transmute(*vtbl.add(10));
                apply_key(source_obj, profile_key);
            } else {
                *((source_obj + 24) as *mut u8) = 0;
            }
            busy_counter.fetch_sub(1, Ordering::SeqCst);
        } else {
            (*(refcount_ptr as *const atom::AtomicI32)).fetch_sub(1, Ordering::SeqCst);
        }

        if LOG_ENABLED.load(Ordering::Relaxed) {
            let sig = u32::from(veh_class)
                | (u32::from(gate_ok) << 8)
                | (u32::from(script_flag) << 9)
                | (u32::from(in_gear) << 10)
                | (u32::from(enable_notch) << 11)
                | ((profile_key & 0xFFF) << 12);
            if PREV_LOG_SIGNATURE.swap(sig, Ordering::Relaxed) != sig {
                tracing::info!(
                    veh_class,
                    gate_ok,
                    script_flag,
                    in_gear,
                    r2 = r2_val,
                    held,
                    enable_notch,
                    profile_key = format_args!("{profile_key:#010x}"),
                    "dualsense R2 vehicle notch state"
                );
            }
        }
    }
}

const VERIFIED_CALL_BYTES: [u8; 5] = {
    let disp = (PRODUCER_FN_RVA as isize - (PRODUCER_CALL_RVA + 5) as isize) as i32;
    let le = disp.to_le_bytes();
    [0xE8, le[0], le[1], le[2], le[3]]
};

/// Patches the vehicle trigger producer call site to run the DualSense notch wrapper.
///
/// # Safety
/// `image_base..image_base+image_len` must be the mapped quiescent title image.
#[cfg(windows)]
pub unsafe fn install(image_base: usize, image_len: usize, log_events: bool, start_active: bool) {
    if PRODUCER_CALL_RVA + 5 > image_len {
        return;
    }
    let call_va = image_base + PRODUCER_CALL_RVA;
    // SAFETY: mapped quiescent title image verified against `VERIFIED_CALL_BYTES`.
    if let Err(err) = unsafe {
        crate::patcher::call_site(
            call_va,
            &VERIFIED_CALL_BYTES,
            producer_wrapper as *const () as usize,
        )
    } {
        match err {
            crate::patcher::DetourError::OtherCode(_) => {
                tracing::warn!("dualsense-notch: skipped (producer call bytes mismatch)");
            }
            other => {
                tracing::warn!(error = %other, "dualsense-notch: call-site patch failed");
            }
        }
        return;
    }
    IMAGE_BASE.store(image_base, Ordering::Relaxed);
    LOG_ENABLED.store(log_events, Ordering::Relaxed);
    HOOK_ACTIVE.store(start_active, Ordering::Relaxed);
    if start_active {
        tracing::info!("dualsense-notch: active on vehicle R2 trigger producer");
    } else {
        tracing::debug!("dualsense-notch: installed in standby mode");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notch_hysteresis_and_class_override_rules() {
        let mut held = -1.0f32;
        assert!(!eval_notch_state(0, false, true, 0.6, &mut held));
        assert_eq!(held, -1.0);

        // Vehicle classes 9..=11 always keep the notch active when gated.
        assert!(eval_notch_state(10, true, false, 0.85, &mut held));
        assert_eq!(held, -1.0);

        // In gear: latches current R2 value and activates notch.
        assert!(eval_notch_state(2, true, true, 0.45, &mut held));
        assert_eq!(held, 0.45);

        // Out of gear: stays active strictly within +/-0.1 of latched value.
        assert!(eval_notch_state(2, true, false, 0.50, &mut held));
        assert!(eval_notch_state(2, true, false, 0.40, &mut held));

        // Exceeding band drops notch and resets latch to -1.0.
        assert!(!eval_notch_state(2, true, false, 0.60, &mut held));
        assert_eq!(held, -1.0);
        assert!(!eval_notch_state(2, true, false, 0.0, &mut held));
        assert!(eval_notch_state(2, true, false, -1.0, &mut held));
    }

    #[test]
    fn verified_call_instruction_decodes_to_producer_rva() {
        assert_eq!(VERIFIED_CALL_BYTES[0], 0xE8);
        let disp = i32::from_le_bytes([
            VERIFIED_CALL_BYTES[1],
            VERIFIED_CALL_BYTES[2],
            VERIFIED_CALL_BYTES[3],
            VERIFIED_CALL_BYTES[4],
        ]);
        assert_eq!(
            (PRODUCER_CALL_RVA + 5).wrapping_add_signed(disp as isize),
            PRODUCER_FN_RVA
        );
    }
}
