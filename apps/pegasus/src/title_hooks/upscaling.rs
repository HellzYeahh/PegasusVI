//! Upscaler mode/render-resolution detours (`PEGASUS_UPSCALER`) and TLS viewport
//! camera extraction for DLSS/FSR Frame Generation.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use pegasus_game::hooks::{UpscalerMode, Viewports};
use pegasus_hle::{dlss as hle_dlss, dlssfg as hle_dlssfg};

use crate::title_mem::{TitleImage, TrampolineSlot};

static PICK_MODE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static FSR_SIZE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static RESET_SIZES_ORIG: TrampolineSlot = TrampolineSlot::empty();
static UPSCALER_CAPS_ADDR: AtomicUsize = AtomicUsize::new(0);

extern "system" fn hook_pick_upscaler_mode() -> u32 {
    // SAFETY: Matches 0-arg `frame_upscaler_pick_mode`.
    let orig: extern "system" fn() -> u32 = unsafe { PICK_MODE_ORIG.load_fn() };
    let stock_choice = orig();
    // SAFETY: Single-byte caps global inside mapped title image.
    let caps =
        unsafe { TitleImage::read_volatile::<u8>(UPSCALER_CAPS_ADDR.load(Ordering::Relaxed)) };
    let effective = if stock_choice == 6 && (caps & 0x40) != 0 && hle_dlss::intercepts_ffx() {
        7
    } else {
        stock_choice
    };
    hle_dlss::mode_picked(stock_choice, effective);
    effective
}

extern "system" fn hook_reset_output_render_size() {
    hle_dlss::on_frame_reset();
    // SAFETY: Matches 0-arg `frame_reset_cb_output_render_size`.
    let orig: extern "system" fn() = unsafe { RESET_SIZES_ORIG.load_fn() };
    orig();
}

extern "system" fn hook_fsr_render_size(
    fsr_obj: usize,
    out_w_ptr: *mut i32,
    out_h_ptr: *mut i32,
    display_w: i32,
    display_h: i32,
) -> i32 {
    // SAFETY: Matches 5-arg `frame_upscaler_fsr_render_size`.
    let orig: extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32 =
        unsafe { FSR_SIZE_ORIG.load_fn() };
    let ret = orig(fsr_obj, out_w_ptr, out_h_ptr, display_w, display_h);
    if !hle_dlss::intercepts_ffx() {
        // Native console upscaler (`upscaler = off`): preserve the title's own render dimensions.
        // SAFETY: Output pointers were just written by the original routine.
        let native_w = unsafe { out_w_ptr.read() };
        crate::title_hooks::mip_streaming::note_upscaler_dims(display_w, native_w);
        return ret;
    }
    let (render_w, render_h) = hle_dlss::render_size(display_w, display_h);
    crate::title_hooks::mip_streaming::note_upscaler_dims(display_w, render_w);
    // SAFETY: Output pointers were just written by the original routine.
    unsafe {
        out_w_ptr.write(render_w);
        out_h_ptr.write(render_h);
    }
    render_h
}

/// Detours upscaler render-size calculation, mode selection, and live frame-reset
/// resize callback so DLSS/FSR answers the FidelityFX path.
pub fn upscaler_mode(img: TitleImage, mode: &UpscalerMode) -> bool {
    UPSCALER_CAPS_ADDR.store(img.rva(mode.caps), Ordering::Relaxed);

    let sz_fn = &mode.render_size;
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    if let Err(err) = unsafe {
        img.install_detour(
            sz_fn,
            hook_fsr_render_size as *const () as usize,
            &FSR_SIZE_ORIG,
        )
    } {
        println!(
            "dlss           not used: frame_upscaler_fsr_render_size at title+{:#x} failed: {err}",
            sz_fn.rva
        );
        hle_dlss::not_used("upscaler render-size detour failed");
        return false;
    }
    tracing::debug!(
        "title_hooks: detoured frame_upscaler_fsr_render_size at title+{:#x}",
        sz_fn.rva
    );

    let pick_fn = &mode.pick;
    // SAFETY: Exact build hash mapped in `img`; no title threads running yet.
    if let Err(err) = unsafe {
        img.install_detour(
            pick_fn,
            hook_pick_upscaler_mode as *const () as usize,
            &PICK_MODE_ORIG,
        )
    } {
        println!(
            "dlss           not used: frame_upscaler_pick_mode at title+{:#x} failed: {err}",
            pick_fn.rva
        );
        hle_dlss::not_used("upscaler mode-pick detour failed");
        return false;
    }
    tracing::debug!(
        "title_hooks: detoured frame_upscaler_pick_mode at title+{:#x}",
        pick_fn.rva
    );

    let reset_fn = &mode.reset_sizes;
    // SAFETY: Optional live-switching detour; initial startup works even if absent.
    let reset_res = unsafe {
        img.install_detour(
            reset_fn,
            hook_reset_output_render_size as *const () as usize,
            &RESET_SIZES_ORIG,
        )
    };
    match reset_res {
        Ok(()) => {
            hle_dlss::reset_hooked(img.rva(mode.reset_request));
            tracing::debug!(
                "title_hooks: detoured frame_reset_cb_output_render_size at title+{:#x}",
                reset_fn.rva
            );
        }
        Err(err) => tracing::warn!(
            "title_hooks: frame_reset_cb_output_render_size detour failed at title+{:#x}: {err}",
            reset_fn.rva
        ),
    }

    true
}

// === Frame-Generation Camera Extraction ===

struct ViewportCameraEnv {
    vp_spec: Viewports,
    img: TitleImage,
    tls_slot: u32,
}

static CAMERA_ENV: OnceLock<ViewportCameraEnv> = OnceLock::new();

#[cfg(all(windows, target_arch = "x86_64"))]
fn read_active_camera() -> Option<hle_dlssfg::Camera> {
    let env = CAMERA_ENV.get()?;
    let tls_array: usize;
    // SAFETY: Reads Windows x64 TEB TLS pointer array from `gs:[0x58]`.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, readonly, preserves_flags),
        );
    }
    if tls_array == 0 {
        return None;
    }
    // SAFETY: Reads calling thread's static title TLS block and active viewport slot.
    unsafe {
        let tls_block = TitleImage::read::<usize>(tls_array + 8 * (env.tls_slot as usize));
        if tls_block == 0 {
            return None;
        }
        let thread_flags = TitleImage::read::<u32>(tls_block + env.vp_spec.thread_flags);
        let selector = usize::from((thread_flags & env.vp_spec.thread_mask) != 0);
        let vp_idx: i32 = env.img.global_volatile(env.vp_spec.index[selector]);
        if !(0..16).contains(&vp_idx) {
            return None;
        }
        let rec_addr = env.img.rva(env.vp_spec.table) + (vp_idx as usize) * env.vp_spec.record;
        let matrix = TitleImage::read_volatile::<[[f32; 4]; 4]>(rec_addr + env.vp_spec.camera);
        let [near, far, fov_degrees, aspect] =
            TitleImage::read_volatile::<[f32; 4]>(rec_addr + env.vp_spec.perspective);
        Some(hle_dlssfg::Camera {
            matrix,
            near,
            far,
            fov_degrees,
            aspect,
        })
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn read_active_camera() -> Option<hle_dlssfg::Camera> {
    None
}

/// Registers the title's viewport camera reader with `pegasus_hle::dlssfg`.
pub fn camera_source(build_hash: &str, img: TitleImage) -> bool {
    let Some(vp_spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.viewports) else {
        return false;
    };
    let Some(tls_slot) = pegasus_loader::title_tls_index() else {
        return false;
    };
    let _ = CAMERA_ENV.set(ViewportCameraEnv {
        vp_spec,
        img,
        tls_slot,
    });
    hle_dlssfg::set_camera_source(read_active_camera);
    true
}
