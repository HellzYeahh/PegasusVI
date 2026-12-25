//! Live zero-`.rpf`-edit `CTimecycle` PC visual dials hook (`game_scarlett_master.exe` 1.0.2.1).
//!
//! Detours `TC_ApplyAllModifiers` (`title + 0x0049_4CA0`, `extern "system" fn()`),
//! letting the title complete all weather/modifier blending into `[U]`
//! `tcKeyframeUncompressed` (`title + 0x0AB4_8D40`, 1,407 `f32` slots inside
//! `0x16C0` bytes) and then applying active user overrides right before
//! returning. Both `[U]` Update-thread readers and `[R]` Render-thread readers
//! (via `TC_CopyUpdateToRender` at `title + 0x0022_9B00`) observe the mutated
//! values race-free on the very next frame.
//!
//! Safety invariants:
//! - Honors `PEGASUS_RAGE_HOOKS=0` cleanly (installs nothing; marks hook inactive).
//! - Fails closed without patching a single byte if `TC_CopyUpdateToRender`,
//!   `g_refl_rough_cap` load/store sites, alignment invariants, or any of the
//!   40 `.rdata` `tcVarInfo` `(id, joaat32_hash)` slots fail byte-exact checks.
//! - Performs **zero writes** to title memory when all 8 dials are at Console
//!   Default (`None`), keeping pure Xbox Series X behavior bit-for-bit untouched.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use pegasus_game::hooks::Timecycle as TimecycleHookSpec;
use pegasus_game::timecycle::{
    CSM_TIMECYCLE_VARS, TC_VAR_INFO_STRIDE, TIMECYCLE_VAR_COUNT, TIMECYCLE_VARS,
    apply_csm_timecycle_overrides, apply_frame_overrides,
};
use pegasus_hle::timecycle::ReflRoughCapSync;

use crate::title_mem::{TitleImage, TrampolineSlot};

static TC_APPLY_ORIG: TrampolineSlot = TrampolineSlot::empty();
static TC_UPDATE_ADDR: AtomicUsize = AtomicUsize::new(0);
static TC_VAR_COUNT: AtomicUsize = AtomicUsize::new(0);
static TC_REFL_CAP_ADDR: AtomicUsize = AtomicUsize::new(0);
static REFL_CAP_SYNC: ReflRoughCapSync = ReflRoughCapSync::new();

/// Verifies every retail code anchor, alignment invariant, and all 40 `.rdata`
/// `tcVarInfo` entries (`id` + `joaat32` hash) inside `img` before installing
/// any patch.
///
/// # Safety
/// `img` must point to a mapped readable title PE image covering the verified RVAs.
unsafe fn verify_timecycle_image(img: TitleImage, cfg: &TimecycleHookSpec) -> Result<(), String> {
    if cfg.var_count != TIMECYCLE_VAR_COUNT {
        return Err(format!(
            "unexpected var_count {} (expected {TIMECYCLE_VAR_COUNT})",
            cfg.var_count
        ));
    }
    if cfg.var_count.saturating_mul(size_of::<f32>()) > cfg.frame_bytes {
        return Err(format!(
            "var_count {} exceeds frame_bytes {:#x}",
            cfg.var_count, cfg.frame_bytes
        ));
    }
    let update_addr = img.rva(cfg.update_frame_rva);
    let cap_addr = img.rva(cfg.refl_rough_cap_rva);
    if !update_addr.is_multiple_of(align_of::<f32>()) {
        return Err(format!("unaligned [U] frame address {update_addr:#x}"));
    }
    if !cap_addr.is_multiple_of(align_of::<u64>()) {
        return Err(format!("unaligned g_refl_rough_cap address {cap_addr:#x}"));
    }

    // SAFETY: Caller guarantees `img` is mapped and readable at verified RVAs.
    let copy_live = unsafe { img.code_slice(cfg.copy_verify_rva, cfg.copy_verify_bytes.len()) };
    if copy_live != cfg.copy_verify_bytes {
        return Err(format!(
            "TC_CopyUpdateToRender anchor mismatch at title+{:#x}",
            cfg.copy_verify_rva
        ));
    }

    // SAFETY: Caller guarantees `img` is mapped and readable at verified RVAs.
    let load_live = unsafe {
        img.code_slice(
            cfg.refl_rough_load_verify_rva,
            cfg.refl_rough_load_verify_bytes.len(),
        )
    };
    if load_live != cfg.refl_rough_load_verify_bytes {
        return Err(format!(
            "g_refl_rough_cap load anchor mismatch at title+{:#x}",
            cfg.refl_rough_load_verify_rva
        ));
    }

    // SAFETY: Caller guarantees `img` is mapped and readable at verified RVAs.
    let store_live = unsafe {
        img.code_slice(
            cfg.refl_rough_store_verify_rva,
            cfg.refl_rough_store_verify_bytes.len(),
        )
    };
    if store_live != cfg.refl_rough_store_verify_bytes {
        return Err(format!(
            "g_refl_rough_cap store anchor mismatch at title+{:#x}",
            cfg.refl_rough_store_verify_rva
        ));
    }

    for spec in TIMECYCLE_VARS {
        let id = usize::from(spec.id);
        if id >= cfg.var_count {
            return Err(format!("var {} id {} out of range", spec.name, spec.id));
        }
        let entry_addr = img.rva(cfg.var_info_table_rva + id * TC_VAR_INFO_STRIDE);
        // SAFETY: `.rdata` `tcVarInfo` table has `cfg.var_count` 24-byte entries.
        let (live_id, live_hash) = unsafe {
            (
                TitleImage::read::<u32>(entry_addr),
                TitleImage::read::<u32>(entry_addr + 4),
            )
        };
        if live_id != u32::from(spec.id) || live_hash != spec.hash {
            return Err(format!(
                "tcVarInfo[{}] mismatch for `{}`: got (id={}, hash={:#010X}), expected (id={}, hash={:#010X})",
                spec.id, spec.name, live_id, live_hash, spec.id, spec.hash
            ));
        }
    }

    for spec in CSM_TIMECYCLE_VARS {
        let id = usize::from(spec.id);
        if id >= cfg.var_count {
            return Err(format!("csm var {} id {} out of range", spec.name, spec.id));
        }
        let entry_addr = img.rva(cfg.var_info_table_rva + id * TC_VAR_INFO_STRIDE);
        // SAFETY: `.rdata` `tcVarInfo` table has `cfg.var_count` 24-byte entries.
        let (live_id, live_hash) = unsafe {
            (
                TitleImage::read::<u32>(entry_addr),
                TitleImage::read::<u32>(entry_addr + 4),
            )
        };
        if live_id != u32::from(spec.id) || live_hash != spec.hash {
            return Err(format!(
                "tcVarInfo[{}] mismatch for `{}`: got (id={}, hash={:#010X}), expected (id={}, hash={:#010X})",
                spec.id, spec.name, live_id, live_hash, spec.id, spec.hash
            ));
        }
    }

    Ok(())
}

/// Detour callback for `TC_ApplyAllModifiers` (`title + 0x0049_4CA0`).
extern "system" fn hook_timecycle_apply_modifiers() {
    // SAFETY: Installed only after verifying `TC_ApplyAllModifiers` prologue;
    // signature is 0-argument `extern "system" fn()`.
    let orig: extern "system" fn() = unsafe { TC_APPLY_ORIG.load_fn() };
    orig();

    let active = pegasus_hle::timecycle::has_active_overrides();
    let csm_res = pegasus_hle::settings::csm_resolution_override();
    let need_cap_restore = REFL_CAP_SYNC.is_overriding();
    if !active && csm_res < 2048 && !need_cap_restore {
        return;
    }

    let cfg = pegasus_hle::timecycle::snapshot();
    if active || csm_res >= 2048 {
        let frame_addr = TC_UPDATE_ADDR.load(Ordering::Acquire);
        let count = TC_VAR_COUNT.load(Ordering::Acquire);
        if frame_addr != 0 && count > 0 {
            // SAFETY: `[U]` `tcKeyframeUncompressed` (`0x14AB48D40`) is exclusively
            // owned by the update thread during `TC_ApplyAllModifiers`, 4-byte aligned,
            // and covers `count` `f32` slots (`count * 4 <= 0x16C0`).
            let frame = unsafe { std::slice::from_raw_parts_mut(frame_addr as *mut f32, count) };
            if active {
                let _ = apply_frame_overrides(frame, &cfg);
            }
            if csm_res >= 2048 {
                let _ = apply_csm_timecycle_overrides(frame, csm_res);
            }
        }
    }

    let cap_addr = TC_REFL_CAP_ADDR.load(Ordering::Acquire);
    if cap_addr != 0 {
        // SAFETY: `g_refl_rough_cap` (`0x146B4DF60`) is verified 8-byte aligned
        // in `.data`; `AtomicU64` gives tear-free updates against render-thread reads.
        let cap_slot = unsafe { AtomicU64::from_ptr(cap_addr as *mut u64) };
        let _ = REFL_CAP_SYNC.sync(cap_slot, cfg.refl_rough_tier());
    }
}

/// Installs the live `CTimecycle` PC visual dials detour on verified builds.
pub fn timecycle(build_hash: &str, img: TitleImage) {
    if !super::rage_hooks_on() {
        pegasus_hle::timecycle::set_hook_state(false, true);
        tracing::info!(
            subsystem = pegasus_hle::timecycle::TIMECYCLE_IDENTITY,
            "title_hooks: CTimecycle visual dials skipped (PEGASUS_RAGE_HOOKS=0)"
        );
        return;
    }

    let Some(cfg) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.timecycle.as_ref())
    else {
        pegasus_hle::timecycle::set_hook_state(false, false);
        tracing::warn!("title_hooks: no CTimecycle hook entry for this build");
        return;
    };

    // SAFETY: `img` is mapped and idle prior to title thread start.
    if let Err(why) = unsafe { verify_timecycle_image(img, cfg) } {
        pegasus_hle::timecycle::set_hook_state(false, false);
        tracing::warn!("title_hooks: CTimecycle verification failed (fail-closed): {why}");
        return;
    }

    TC_UPDATE_ADDR.store(img.rva(cfg.update_frame_rva), Ordering::Release);
    TC_VAR_COUNT.store(cfg.var_count, Ordering::Release);
    TC_REFL_CAP_ADDR.store(img.rva(cfg.refl_rough_cap_rva), Ordering::Release);

    // SAFETY: Verified build hash, anchor bytes, and 40 `.rdata` `tcVarInfo` entries;
    // no title threads running yet.
    match unsafe {
        img.install_detour(
            &cfg.apply_modifiers,
            hook_timecycle_apply_modifiers as *const () as usize,
            &TC_APPLY_ORIG,
        )
    } {
        Ok(()) => {
            pegasus_hle::timecycle::set_hook_state(true, false);
            tracing::info!(
                subsystem = pegasus_hle::timecycle::TIMECYCLE_IDENTITY,
                rva = format_args!("{:#x}", cfg.apply_modifiers.rva),
                vars = TIMECYCLE_VARS.len(),
                "title_hooks: installed live CTimecycle PC visual dials detour"
            );
            println!(
                "timecycle      live visual dials hooked at title+{:#x} ({} verified vars, 8 dials)",
                cfg.apply_modifiers.rva,
                TIMECYCLE_VARS.len()
            );
        }
        Err(err) => {
            TC_UPDATE_ADDR.store(0, Ordering::Release);
            TC_VAR_COUNT.store(0, Ordering::Release);
            TC_REFL_CAP_ADDR.store(0, Ordering::Release);
            pegasus_hle::timecycle::set_hook_state(false, false);
            tracing::warn!(
                "title_hooks: TC_ApplyAllModifiers detour failed at title+{:#x}: {err}",
                cfg.apply_modifiers.rva
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pegasus_game::hooks::Function;
    use pegasus_game::timecycle::TIMECYCLE_FRAME_BYTES;

    #[test]
    fn verify_timecycle_image_passes_valid_layout_and_fails_closed_on_tamper() {
        // Construct a compact 16-byte-aligned synthetic image containing all anchors
        // and the full 1,407-entry `tcVarInfo` table.
        const COPY_RVA: usize = 0x100;
        const LOAD_RVA: usize = 0x200;
        const STORE_RVA: usize = 0x300;
        const CAP_RVA: usize = 0x400;
        const UPDATE_RVA: usize = 0x1000;
        const RENDER_RVA: usize = UPDATE_RVA + TIMECYCLE_FRAME_BYTES;
        const TABLE_RVA: usize = 0x4000;
        const IMG_LEN: usize = TABLE_RVA + TIMECYCLE_VAR_COUNT * TC_VAR_INFO_STRIDE + 64;

        let mut aligned = vec![0u64; IMG_LEN.div_ceil(8)];
        let buf = unsafe {
            std::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast::<u8>(), aligned.len() * 8)
        };

        let copy_bytes: &[u8] = &[0x48, 0x83, 0xEC, 0x28, 0x90, 0x90];
        let load_bytes: &[u8] = &[0xC5, 0xFB, 0x10, 0x05, 0x01, 0x02, 0x03, 0x04];
        let store_bytes: &[u8] = &[0xC5, 0xF8, 0x29, 0x05, 0x05, 0x06, 0x07, 0x08];
        buf[COPY_RVA..COPY_RVA + copy_bytes.len()].copy_from_slice(copy_bytes);
        buf[LOAD_RVA..LOAD_RVA + load_bytes.len()].copy_from_slice(load_bytes);
        buf[STORE_RVA..STORE_RVA + store_bytes.len()].copy_from_slice(store_bytes);

        for spec in TIMECYCLE_VARS {
            let off = TABLE_RVA + usize::from(spec.id) * TC_VAR_INFO_STRIDE;
            buf[off..off + 4].copy_from_slice(&u32::from(spec.id).to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&spec.hash.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&spec.stock_default.to_le_bytes());
        }
        for spec in CSM_TIMECYCLE_VARS {
            let off = TABLE_RVA + usize::from(spec.id) * TC_VAR_INFO_STRIDE;
            buf[off..off + 4].copy_from_slice(&u32::from(spec.id).to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&spec.hash.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&spec.stock_default.to_le_bytes());
        }

        let spec = TimecycleHookSpec {
            apply_modifiers: Function {
                rva: 0x40,
                entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
                rip_fixups: &[],
            },
            copy_verify_rva: COPY_RVA,
            copy_verify_bytes: copy_bytes,
            update_frame_rva: UPDATE_RVA,
            render_frame_rva: RENDER_RVA,
            frame_bytes: TIMECYCLE_FRAME_BYTES,
            var_info_table_rva: TABLE_RVA,
            var_count: TIMECYCLE_VAR_COUNT,
            refl_rough_cap_rva: CAP_RVA,
            refl_rough_load_verify_rva: LOAD_RVA,
            refl_rough_load_verify_bytes: load_bytes,
            refl_rough_store_verify_rva: STORE_RVA,
            refl_rough_store_verify_bytes: store_bytes,
        };

        let img = TitleImage::new(buf.as_ptr() as usize);
        // SAFETY: `buf` is valid for all RVAs in `spec`.
        assert!(unsafe { verify_timecycle_image(img, &spec) }.is_ok());

        // Tamper one hash in `tcVarInfo` -> must fail closed!
        let noise_off = TABLE_RVA + 655 * TC_VAR_INFO_STRIDE + 4;
        buf[noise_off] ^= 0xFF;
        assert!(unsafe { verify_timecycle_image(img, &spec) }.is_err());
        buf[noise_off] ^= 0xFF;
        assert!(unsafe { verify_timecycle_image(img, &spec) }.is_ok());

        // Tamper `g_refl_rough_cap` load site -> must fail closed!
        buf[LOAD_RVA] ^= 0x01;
        assert!(unsafe { verify_timecycle_image(img, &spec) }.is_err());
        buf[LOAD_RVA] ^= 0x01;
        assert!(unsafe { verify_timecycle_image(img, &spec) }.is_ok());

        // Tamper `TC_CopyUpdateToRender` anchor -> must fail closed!
        buf[COPY_RVA] ^= 0x01;
        assert!(unsafe { verify_timecycle_image(img, &spec) }.is_err());
    }
}
