//! Upscaler mip-streaming scale (`+0x00B1_8F20`) and `28 m/s` fast-driving texture
//! mip-upgrade freeze bypass (`+0x0274_2780` / `+0x098D_7830`).
//!
//! Both features are strictly opt-in (`off` by default -> pure Xbox Series X stock
//! behavior with zero title writes) and apply live without restarting.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::title_mem::{TitleImage, TrampolineSlot};

/// Stock retail speed threshold (`28.0 m/s` ~= 100 km/h) above which RAGE pauses
/// texture mip upgrades during high-speed travel.
const FAST_DRIVE_STOCK_MPS: f32 = 28.0;
/// Effectively unclamped threshold (`10_000.0 m/s`) when fast-drive mip pop-in removal is ON.
const FAST_DRIVE_BYPASS_MPS: f32 = 10_000.0;
/// Retail mip-scale ratio ceiling matching upscaler LOD clarity without shimmering.
const MAX_UPSCALER_MIP_RATIO: f32 = 2.0;

struct MipStreamingLayout {
    mip_scale_addr: usize,
    mip_scale_sq_addr: usize,
    speed_threshold_addr: usize,
}

static LAYOUT: OnceLock<MipStreamingLayout> = OnceLock::new();
static MIP_UPDATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static SPEED_INIT_ORIG: TrampolineSlot = TrampolineSlot::empty();

/// Packed `(display_w << 32) | render_w` updated by `upscaling::hook_fsr_render_size`.
static LAST_UPSCALER_DIMS: AtomicU64 = AtomicU64::new(0);
static SPEED_INIT_DONE: AtomicBool = AtomicBool::new(false);
static SPEED_OVERRIDE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Records the live upscaler `(display_w, render_w)` pair for mip-streaming ratio calculation.
pub(crate) fn note_upscaler_dims(display_w: i32, render_w: i32) {
    if display_w <= 0 || render_w <= 0 {
        return;
    }
    let packed = ((display_w as u64) << 32) | (render_w as u64);
    LAST_UPSCALER_DIMS.store(packed, Ordering::Release);
}

/// Computes `(g_mip_scale, g_mip_scale_sq)` boost for an active upscaler ratio
/// `min(display_w / render_w, 2.0)`, returning `None` when native or invalid.
#[inline]
pub(crate) fn compute_upscaler_mip_scale(
    stock_scale: f32,
    display_w: u32,
    render_w: u32,
) -> Option<(f32, f32)> {
    if display_w == 0 || render_w == 0 || display_w <= render_w || !stock_scale.is_finite() {
        return None;
    }
    let ratio = (display_w as f32 / render_w as f32).clamp(1.0, MAX_UPSCALER_MIP_RATIO);
    if ratio <= 1.001 {
        return None;
    }
    let boosted = stock_scale.max(ratio);
    Some((boosted, boosted * boosted))
}

/// Computes the target speed threshold (`10_000.0 m/s` when bypass is enabled,
/// `28.0 m/s` stock when disabled).
#[inline]
pub(crate) const fn desired_fast_drive_threshold_mps(bypass_enabled: bool) -> f32 {
    if bypass_enabled {
        FAST_DRIVE_BYPASS_MPS
    } else {
        FAST_DRIVE_STOCK_MPS
    }
}

/// Synchronizes `g_fast_drive_mip_speed_mps` (`0x1498D7830`) live from the F1 / INI
/// `fast_drive_mip_popin` setting. Strictly touches zero bytes while left at stock `off`.
pub(crate) fn sync_speed_threshold_on_frame() {
    let Some(layout) = LAYOUT.get() else {
        return;
    };
    if !SPEED_INIT_DONE.load(Ordering::Acquire) {
        return;
    }
    let want_bypass = pegasus_hle::settings::fast_drive_mip_popin_enabled();
    let was_overriding = SPEED_OVERRIDE_ACTIVE.load(Ordering::Acquire);
    if !want_bypass && !was_overriding {
        return;
    }
    let target = desired_fast_drive_threshold_mps(want_bypass);
    // SAFETY: Verified `.bss` f32 global (`0x1498D7830`) initialized by `0x142742780`.
    unsafe {
        let cur = TitleImage::read_volatile::<f32>(layout.speed_threshold_addr);
        if cur.to_bits() != target.to_bits() {
            (layout.speed_threshold_addr as *mut f32).write_volatile(target);
        }
    }
    SPEED_OVERRIDE_ACTIVE.store(want_bypass, Ordering::Release);
}

extern "system" fn hook_mip_update(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: Matches verified `0x140B18F20` per-frame mip scale updater ABI.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { MIP_UPDATE_ORIG.load_fn() };
    let ret = orig(a, b, c, d);

    if !pegasus_hle::settings::upscaler_mip_scale_enabled() {
        return ret;
    }
    let Some(layout) = LAYOUT.get() else {
        return ret;
    };
    let packed = LAST_UPSCALER_DIMS.load(Ordering::Acquire);
    let display_w = (packed >> 32) as u32;
    let render_w = (packed & 0xFFFF_FFFF) as u32;
    // SAFETY: Verified `.bss` f32 globals (`0x14712883C` / `0x147128840`) just written by `orig`.
    unsafe {
        let stock = TitleImage::read_volatile::<f32>(layout.mip_scale_addr);
        if let Some((scale, scale_sq)) = compute_upscaler_mip_scale(stock, display_w, render_w) {
            (layout.mip_scale_addr as *mut f32).write_volatile(scale);
            (layout.mip_scale_sq_addr as *mut f32).write_volatile(scale_sq);
        }
    }
    ret
}

extern "system" fn hook_speed_init(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: Matches verified `0x142742780` speed-threshold init ABI.
    let orig: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { SPEED_INIT_ORIG.load_fn() };
    let ret = orig(a, b, c, d);
    SPEED_INIT_DONE.store(true, Ordering::Release);
    sync_speed_threshold_on_frame();
    ret
}

/// Installs byte-verified opt-in upscaler mip-streaming scale and `28 m/s` fast-driving
/// mip-pop-in removal detours (both strict pass-throughs under Series X stock defaults).
pub fn install(build_hash: &str, img: TitleImage) {
    let Some(spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.mip_streaming) else {
        tracing::warn!("mip_streaming: no verified hook spec for this build");
        return;
    };

    // SAFETY: Mapped retail title image before title threads start.
    let anchors_ok = unsafe {
        img.code_slice(
            spec.mip_scale_store_verify_rva,
            spec.mip_scale_store_verify_bytes.len(),
        ) == spec.mip_scale_store_verify_bytes
            && img.code_slice(
                spec.speed_const_verify_rva,
                spec.speed_const_verify_bytes.len(),
            ) == spec.speed_const_verify_bytes
    };
    if !anchors_ok {
        tracing::warn!("mip_streaming: anchor byte mismatch; skipping detours");
        return;
    }

    let _ = LAYOUT.set(MipStreamingLayout {
        mip_scale_addr: img.rva(spec.mip_scale_rva),
        mip_scale_sq_addr: img.rva(spec.mip_scale_sq_rva),
        speed_threshold_addr: img.rva(spec.speed_threshold_rva),
    });

    // SAFETY: Verified prologues before title threads start.
    if let Err(err) = unsafe {
        img.install_detour(
            &spec.mip_update,
            hook_mip_update as *const () as usize,
            &MIP_UPDATE_ORIG,
        )
    } {
        tracing::warn!(
            "mip_streaming: mip_update detour failed at title+{:#x}: {err}",
            spec.mip_update.rva
        );
        return;
    }

    // SAFETY: Verified prologue before title threads start.
    if let Err(err) = unsafe {
        img.install_detour(
            &spec.speed_init,
            hook_speed_init as *const () as usize,
            &SPEED_INIT_ORIG,
        )
    } {
        tracing::warn!(
            "mip_streaming: speed_init detour failed at title+{:#x}: {err}",
            spec.speed_init.rva
        );
        return;
    }

    tracing::info!(
        mip_update = format_args!("{:#x}", spec.mip_update.rva),
        speed_init = format_args!("{:#x}", spec.speed_init.rva),
        "mip_streaming: installed opt-in upscaler mip-scale & 28 m/s fast-drive pop-in hooks"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upscaler_mip_scale_boosts_cleanly_and_caps_at_2x() {
        // Native / invalid dims -> no override.
        assert_eq!(compute_upscaler_mip_scale(1.0, 2560, 2560), None);
        assert_eq!(compute_upscaler_mip_scale(1.0, 0, 1280), None);
        assert_eq!(compute_upscaler_mip_scale(1.0, 2560, 0), None);
        assert_eq!(compute_upscaler_mip_scale(f32::NAN, 2560, 1707), None);

        // DLSS Quality (2560 / 1707 ~= 1.4997): scale ~= 1.5, scale_sq ~= 2.25.
        let (s, sq) = compute_upscaler_mip_scale(1.0, 2560, 1707).unwrap();
        assert!((s - 1.5).abs() < 0.01);
        assert!((sq - s * s).abs() < 1e-5);

        // DLSS Ultra Performance (3840 / 1280 = 3.0) clamps cleanly to 2.0 (sq = 4.0).
        let (s, sq) = compute_upscaler_mip_scale(1.0, 3840, 1280).unwrap();
        assert_eq!(s, 2.0);
        assert_eq!(sq, 4.0);

        // Existing higher stock scale is preserved (`max(stock, ratio)`).
        let (s, sq) = compute_upscaler_mip_scale(1.8, 2560, 1707).unwrap();
        assert_eq!(s, 1.8);
        assert!((sq - 3.24).abs() < 1e-5);
    }

    #[test]
    fn fast_drive_threshold_preserves_28_mps_stock_and_bypasses_when_enabled() {
        assert_eq!(desired_fast_drive_threshold_mps(false), 28.0);
        assert_eq!(desired_fast_drive_threshold_mps(true), 10_000.0);
    }
}
