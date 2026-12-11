//! DualSense single-strength rumble motor-split curve hook.
//!
//! Replaces the single-strength rumble emitter vtable slot (`0x619_4e18` ->
//! `0x41c_5e30`) so that while a PlayStation DualSense pad is active, single
//! rumble intensities are split across the large and small motors using the
//! DualSense motor curve and dispatched through the title's dual-motor emitter
//! (`0xc1_6170`). When inactive, delegates directly to the stock Xbox emitter.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

// Verified game_scarlett_master.exe (1.0.2.1) rumble emitter RVAs.
const SINGLE_EMITTER_SLOT_RVA: usize = 0x619_4E18;
const SINGLE_EMITTER_FN_RVA: usize = 0x41C_5E30;
const DUAL_EMITTER_FN_RVA: usize = 0xC1_6170;
const DUAL_EMITTER_VTBL_RVA: usize = 0x65B_4C68;

type SingleEmitFn = extern "system" fn(*const u8, usize, usize);
type DualEmitFn = extern "system" fn(*mut u8, usize, usize);

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static CURVE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Enables or disables the DualSense motor-split curve at runtime.
pub fn set_active(enabled: bool) {
    CURVE_ACTIVE.store(enabled, Ordering::Relaxed);
}

/// Evaluates the DualSense piecewise motor split `(large_motor, small_motor)`
/// for normalized intensity `strength` in `[0.0, 1.0]`. NaN and anything at or
/// below zero is silence; anything above one, positive infinity included, is
/// full strength.
pub(crate) fn eval_motor_split(strength: f32) -> (f32, f32) {
    if strength.is_nan() || strength <= 0.0 {
        return (0.0f32, 0.0f32);
    }
    let clamped = strength.min(1.0);
    if clamped < 0.1 {
        (0.0, clamped * 5.833_333_5 + 0.416_666_7)
    } else if clamped < 0.9 {
        (clamped * 0.925 + 0.075, 0.0)
    } else {
        (clamped * 0.925 + 0.075, 1.0)
    }
}

extern "system" fn emitter_hook(emitter_obj: *const u8, param: usize, sink_va: usize) {
    let img_base = IMAGE_BASE.load(Ordering::Relaxed);
    if !CURVE_ACTIVE.load(Ordering::Relaxed) {
        // SAFETY: invokes the stock Xbox single-strength emitter originally stored at the vtable slot.
        let stock_fn: SingleEmitFn =
            unsafe { std::mem::transmute(img_base + SINGLE_EMITTER_FN_RVA) };
        stock_fn(emitter_obj, param, sink_va);
        return;
    }
    if sink_va == 0 || emitter_obj.is_null() {
        return;
    }
    // SAFETY: reads emitter ID (+0x08) and float strength (+0x10) from the title's live
    // single-strength emitter object, constructs a temporary stack dual-emitter payload
    // matching the title's layout, and dispatches to `DUAL_EMITTER_FN_RVA`.
    unsafe {
        let intensity = std::ptr::read_unaligned(emitter_obj.add(0x10).cast::<f32>());
        let (large_lvl, small_lvl) = eval_motor_split(intensity);
        let mut dual_obj = [0u8; 0x18];
        dual_obj[0x00..0x08].copy_from_slice(&(img_base + DUAL_EMITTER_VTBL_RVA).to_le_bytes());
        let id_bytes = std::ptr::read_unaligned(emitter_obj.add(0x08).cast::<[u8; 4]>());
        dual_obj[0x08..0x0C].copy_from_slice(&id_bytes);
        dual_obj[0x10..0x14].copy_from_slice(&small_lvl.to_le_bytes());
        dual_obj[0x14..0x18].copy_from_slice(&large_lvl.to_le_bytes());
        let dual_fn: DualEmitFn = std::mem::transmute(img_base + DUAL_EMITTER_FN_RVA);
        dual_fn(dual_obj.as_mut_ptr(), param, sink_va);
    }
}

/// Replaces the verified vtable pointer at `SINGLE_EMITTER_SLOT_RVA` with [`emitter_hook`].
///
/// # Safety
/// `image_base..image_base+image_len` must be the mapped quiescent title image.
#[cfg(windows)]
pub unsafe fn install(image_base: usize, image_len: usize, start_active: bool) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if SINGLE_EMITTER_SLOT_RVA + 8 > image_len {
        return;
    }
    let slot_ptr = (image_base + SINGLE_EMITTER_SLOT_RVA) as *mut usize;
    // SAFETY: verified within image bounds while no title code runs.
    unsafe {
        if *slot_ptr != image_base + SINGLE_EMITTER_FN_RVA {
            tracing::warn!("dualsense-rumble: skipped (unexpected vtable entry at slot)");
            return;
        }
        IMAGE_BASE.store(image_base, Ordering::Relaxed);
        CURVE_ACTIVE.store(start_active, Ordering::Relaxed);
        let mut prev_prot = 0u32;
        if VirtualProtect(slot_ptr.cast(), 8, PAGE_READWRITE, &mut prev_prot) == 0 {
            tracing::warn!("dualsense-rumble: VirtualProtect failed on vtable slot");
            return;
        }
        *slot_ptr = emitter_hook as *const () as usize;
        VirtualProtect(slot_ptr.cast(), 8, prev_prot, &mut prev_prot);
    }
    if start_active {
        tracing::info!("dualsense-rumble: DualSense motor-split curve active");
    } else {
        tracing::debug!("dualsense-rumble: installed in standby mode");
    }
}

#[cfg(test)]
mod tests {
    use super::eval_motor_split;

    #[test]
    fn motor_split_curve_matches_piecewise_thresholds() {
        assert_eq!(eval_motor_split(0.0), (0.0, 0.0));
        assert_eq!(eval_motor_split(-0.5), (0.0, 0.0));
        assert_eq!(eval_motor_split(f32::NAN), (0.0, 0.0));

        let (lo_large, lo_small) = eval_motor_split(0.05);
        assert_eq!(lo_large, 0.0);
        assert!((lo_small - 0.708_333_4).abs() < 1e-4);

        let (mid_large, mid_small) = eval_motor_split(0.5);
        assert!((mid_large - 0.5375).abs() < 1e-6);
        assert_eq!(mid_small, 0.0);

        // Positive infinity clamps to full strength on both motors, as the
        // curve did before the rewrite; negative infinity is silence.
        assert_eq!(eval_motor_split(f32::INFINITY), (1.0, 1.0));
        assert_eq!(eval_motor_split(f32::NEG_INFINITY), (0.0, 0.0));

        let (hi_large, hi_small) = eval_motor_split(1.5);
        assert!((hi_large - 1.0).abs() < 1e-6);
        assert_eq!(hi_small, 1.0);
    }
}
