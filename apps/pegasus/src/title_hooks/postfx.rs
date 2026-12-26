//! Zero-shader opt-in CPU PostFX toggles (`game_scarlett_master.exe`):
//! 1. **Vignette (`+0x0067_E110`):** Zeroes vignette blend/intensity fields in the packed CB.
//! 2. **Dark Edges (`+0x025F_2A60`):** Neutralizes screen-edge gradient intensities/colors.
//! 3. **Lens Flare (`+0x0049_4DCB`):** Skips lens-flare update and clears output scalars.
//! 4. **Heat Haze (`+0x00AA_1290`):** Returns `false` from heat-haze active query.
//! 5. **Cutscene Black Bars (`+0x0191_4670`):** Clears letterbox state/heights after update.
//!
//! Every single hook defaults to `on` (pure Xbox Series X console stock output) and acts as
//! a zero-mutation pass-through until the player explicitly toggles an effect off in F1/INI.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::title_mem::{TitleImage, TrampolineSlot, rel32_call_target, verify_call_site};

/// Number of 32-bit float lanes spanned by the dark-edges CB (`+0x00..+0x94`).
const DARK_EDGES_CB_F32_LANES: usize = 37;

struct PostFxLayout {
    letterbox_active_addr: usize,
    letterbox_amount_addr: usize,
    letterbox_heights_addr: usize,
    letterbox_flag_addr: usize,
}

static LAYOUT: OnceLock<PostFxLayout> = OnceLock::new();
static VIGNETTE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static DARK_EDGES_ORIG: TrampolineSlot = TrampolineSlot::empty();
static LENS_FLARE_ORIG_ADDR: AtomicUsize = AtomicUsize::new(0);
static HEAT_HAZE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static BLACK_BARS_ORIG: TrampolineSlot = TrampolineSlot::empty();

/// Neutralizes the retail dark-edges constant-buffer layout (`+0x00..+0x94`, 37 floats)
/// while keeping neutral `1.0` alpha/scale weights at `+0x0C, +0x2C, +0x50, +0x70`.
pub(crate) fn neutralize_dark_edges_cb(cb: &mut [f32; DARK_EDGES_CB_F32_LANES]) {
    // Zero RGB color triples (+0x00..+0x0C, +0x10..+0x1C, +0x20..+0x2C,
    // +0x44..+0x50, +0x54..+0x60, +0x64..+0x70).
    for base in [0usize, 4, 8, 17, 21, 25] {
        cb[base] = 0.0;
        cb[base + 1] = 0.0;
        cb[base + 2] = 0.0;
    }
    // Preserve neutral 1.0 weights (+0x0C, +0x2C, +0x50, +0x70).
    for weight_idx in [3usize, 11, 20, 28] {
        cb[weight_idx] = 1.0;
    }
    // Zero edge-darkening intensity scalars (+0x40, +0x84, +0x88, +0x8C, +0x90).
    for intensity_idx in [16usize, 33, 34, 35, 36] {
        cb[intensity_idx] = 0.0;
    }
}

extern "system" fn hook_vignette(this: usize, out_cb: usize, src: usize) -> u64 {
    // SAFETY: Matches verified 3-arg `0x14067E110(this, out_cb, src)`.
    let orig: extern "system" fn(usize, usize, usize) -> u64 = unsafe { VIGNETTE_ORIG.load_fn() };
    let ret = orig(this, out_cb, src);
    if !pegasus_hle::settings::postfx_vignette_enabled() && out_cb >= 0x10000 {
        // SAFETY: `out_cb` was just populated by `orig`; `+0x1C` and `+0x38` are vignette strength floats.
        unsafe {
            TitleImage::write::<f32>(out_cb + 0x1C, 0.0);
            TitleImage::write::<f32>(out_cb + 0x38, 0.0);
        }
    }
    ret
}

extern "system" fn hook_dark_edges(src: usize, out_cb: usize) -> u64 {
    // SAFETY: Matches verified 2-arg `0x1425F2A60(src, out_cb)`.
    let orig: extern "system" fn(usize, usize) -> u64 = unsafe { DARK_EDGES_ORIG.load_fn() };
    let ret = orig(src, out_cb);
    if !pegasus_hle::settings::postfx_dark_edges_enabled() && out_cb >= 0x10000 {
        // SAFETY: `out_cb` holds the `0x94`-byte dark-edges CB just packed by `orig`.
        unsafe {
            let cb = &mut *(out_cb as *mut [f32; DARK_EDGES_CB_F32_LANES]);
            neutralize_dark_edges_cb(cb);
        }
    }
    ret
}

extern "system" fn hook_lens_flare(ctx: usize) -> u64 {
    if !pegasus_hle::settings::postfx_lens_flare_enabled() {
        if ctx >= 0x10000 {
            // SAFETY: Retail `0x140494EB0` writes lens-flare intensity scalars at `+0x1D4` and `+0x1F4`.
            unsafe {
                TitleImage::write::<f32>(ctx + 0x1D4, 0.0);
                TitleImage::write::<f32>(ctx + 0x1F4, 0.0);
            }
        }
        return 0;
    }
    let orig_addr = LENS_FLARE_ORIG_ADDR.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 0;
    }
    // SAFETY: Matches verified 1-arg `0x140494EB0(ctx)` ABI.
    let orig = unsafe { std::mem::transmute::<usize, extern "system" fn(usize) -> u64>(orig_addr) };
    orig(ctx)
}

extern "system" fn hook_heat_haze(this: usize) -> u8 {
    if !pegasus_hle::settings::postfx_heat_haze_enabled() {
        return 0;
    }
    // SAFETY: Matches verified 1-arg `0x140AA1290(this) -> bool`.
    let orig: extern "system" fn(usize) -> u8 = unsafe { HEAT_HAZE_ORIG.load_fn() };
    orig(this)
}

extern "system" fn hook_cutscene_black_bars() -> u64 {
    // SAFETY: Matches verified 0-arg `0x141914670()`.
    let orig: extern "system" fn() -> u64 = unsafe { BLACK_BARS_ORIG.load_fn() };
    let ret = orig();
    if !pegasus_hle::settings::cutscene_black_bars_enabled()
        && let Some(layout) = LAYOUT.get()
    {
        // SAFETY: Verified `.bss` letterbox state globals written by `orig()`.
        unsafe {
            (layout.letterbox_active_addr as *mut u8).write_volatile(0);
            (layout.letterbox_amount_addr as *mut f32).write_volatile(0.0);
            (layout.letterbox_heights_addr as *mut f32).write_volatile(0.0);
            ((layout.letterbox_heights_addr + 4) as *mut f32).write_volatile(0.0);
            (layout.letterbox_flag_addr as *mut u8).write_volatile(0);
        }
    }
    ret
}

/// Installs all 5 byte-verified zero-shader CPU PostFX toggles independently.
/// Every toggle defaults to `on` (pure Xbox Series X stock behavior).
pub fn install(build_hash: &str, img: TitleImage) {
    let Some(spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.postfx) else {
        tracing::warn!("postfx: no verified PostFX hook spec for this build");
        return;
    };

    let _ = LAYOUT.set(PostFxLayout {
        letterbox_active_addr: img.rva(spec.letterbox_active_rva),
        letterbox_amount_addr: img.rva(spec.letterbox_amount_rva),
        letterbox_heights_addr: img.rva(spec.letterbox_heights_rva),
        letterbox_flag_addr: img.rva(spec.letterbox_flag_rva),
    });

    let mut installed = 0u32;

    // 1. Vignette (`+0x0067_E110`), 2. Dark Edges (`+0x025F_2A60`),
    // 4. Heat Haze (`+0x00AA_1290`), 5. Cutscene Black Bars (`+0x0191_4670`).
    for (label, target, hook_fn, slot) in [
        (
            "vignette",
            &spec.vignette,
            hook_vignette as *const () as usize,
            &VIGNETTE_ORIG,
        ),
        (
            "dark_edges",
            &spec.dark_edges,
            hook_dark_edges as *const () as usize,
            &DARK_EDGES_ORIG,
        ),
        (
            "heat_haze",
            &spec.heat_haze,
            hook_heat_haze as *const () as usize,
            &HEAT_HAZE_ORIG,
        ),
        (
            "cutscene_black_bars",
            &spec.cutscene_black_bars,
            hook_cutscene_black_bars as *const () as usize,
            &BLACK_BARS_ORIG,
        ),
    ] {
        // SAFETY: Prologue bytes are strictly verified inside `install_detour` before startup.
        match unsafe { img.install_detour(target, hook_fn, slot) } {
            Ok(()) => {
                installed += 1;
                tracing::debug!(
                    hook = label,
                    rva = format_args!("{:#x}", target.rva),
                    "postfx: installed CPU toggle detour"
                );
            }
            Err(err) => tracing::warn!(
                hook = label,
                rva = format_args!("{:#x}", target.rva),
                "postfx: detour skipped ({err})"
            ),
        }
    }

    // 3. Lens Flare (`+0x0049_4DCB` call site -> `0x140494EB0`).
    // SAFETY: Mapped retail title `.text` before startup.
    let flare_ok = unsafe {
        verify_call_site(img, &spec.lens_flare_call)
            && img.code_slice(
                spec.lens_flare_fn_verify_rva,
                spec.lens_flare_fn_verify_bytes.len(),
            ) == spec.lens_flare_fn_verify_bytes
    };
    if !flare_ok {
        tracing::warn!(
            rva = format_args!("{:#x}", spec.lens_flare_call.rva),
            "postfx: lens_flare call-site/callee mismatch; skipping"
        );
    } else {
        let orig_flare = rel32_call_target(
            img.rva(spec.lens_flare_call.rva),
            &spec.lens_flare_call.bytes,
        );
        LENS_FLARE_ORIG_ADDR.store(orig_flare, Ordering::Release);
        // SAFETY: Verified 5-byte `call rel32` site before startup.
        match unsafe {
            img.install_call_site(&spec.lens_flare_call, hook_lens_flare as *const () as usize)
        } {
            Ok(()) => {
                installed += 1;
                tracing::debug!(
                    rva = format_args!("{:#x}", spec.lens_flare_call.rva),
                    "postfx: installed lens_flare CPU toggle"
                );
            }
            Err(err) => tracing::warn!(
                rva = format_args!("{:#x}", spec.lens_flare_call.rva),
                "postfx: lens_flare call-site patch failed ({err})"
            ),
        }
    }

    tracing::info!(
        installed,
        "postfx: installed zero-shader CPU PostFX toggles (Series X stock defaults)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_edges_neutralization_zeroes_intensities_and_rgb_while_preserving_unit_weights() {
        let mut cb = [0.75_f32; DARK_EDGES_CB_F32_LANES];
        neutralize_dark_edges_cb(&mut cb);

        for idx in [16usize, 33, 34, 35, 36] {
            assert_eq!(cb[idx], 0.0, "intensity lane {idx}");
        }
        for base in [0usize, 4, 8, 17, 21, 25] {
            assert_eq!(&cb[base..base + 3], &[0.0, 0.0, 0.0], "rgb base {base}");
        }
        for weight_idx in [3usize, 11, 20, 28] {
            assert_eq!(cb[weight_idx], 1.0, "neutral weight lane {weight_idx}");
        }
        // Unrelated lanes stay untouched.
        assert_eq!(cb[12], 0.75);
        assert_eq!(cb[32], 0.75);
    }
}
