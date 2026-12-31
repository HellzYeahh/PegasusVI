//! PegasusVI modular title-binary hook subsystems (`game_scarlett_master.exe`).
//!
//! Runtime patches and detours by subsystem:
//! - [`memory`]: streaming pager, write-combined heap, capacities, range allocator,
//!   BVH arena, view-slot deferred free, and constant-upload alignment.
//! - [`rendering`]: render phases, Reflex markers, global & transient descriptor
//!   tables, texture streaming bands, rain collision height range, and video planes.
//! - [`upscaling`]: FidelityFX/DLSS/FSR upscaler selection, render scale, reset hooks,
//!   and viewport camera extraction for frame generation.
//! - [`view`]: gameplay director projection and frustum setup.
//! - [`safeframe`]: optional HUD placement on extended outputs.
//! - [`platform`]: UI resolution pool sizing, audio mix lock fix, settings manager,
//!   and Pass 4 RAGE Zen 4 AVX-512 SIMD replacements.
//! - [`timecycle`]: Pass 15B-2 live zero-`.rpf`-edit `CTimecycle` PC visual dials.
//! - [`subrender_sched`]: Pass 23B/31 deadlock-free LPT Subrender phase scheduler
//!   with `ready_at` readiness tracking and critical-path lighting priority boost.
//! - [`crash_shields`]: Seven byte-verified RAGE engine crash-prevention shields.
//! - [`high_fps_fixes`]: Phase 5A byte-verified high-FPS title survival fixes
//!   (30-Hz virtual save-wait clock, detail-points clamper, histogram UAV barriers,
//!   Swiss-table `0x80` termination, and dynamic `.ysc` script-time scaling).
//! - [`cpu_turbo`]: Pass 31 zero-spin `WaitOnAddress` GPU fence waiter, job-worker
//!   adaptive spin-before-sleep, waker-side `SetEvent` elision, and embedded `XblInitialize` stub.
//! - [`cpu_micro_kills`]: Phase 2 (v4.1) byte-verified CPU micro-kills (`batch-list-fill`
//!   `vpmaskmovd` kill, 4-slot `sound-commands` ring, cross-16B `sound-flags` `insertq` kill)
//!   and `rage-render-main` priority registration.
//! - [`mip_streaming`]: Pass 31 opt-in upscaler mip-streaming scale & `28 m/s` pop-in removal.
//! - [`postfx`]: Pass 31 zero-shader opt-in CPU PostFX toggles (Series X stock defaults).
//! - [`occlusion_simd`]: Pass 42 multi-CPU (AVX-512 / AVX2+FMA / scalar) software occlusion
//!   rasterizer, HiZ downsampler, tile clear, and vertex projection kernels.
//! - [`rt_gather_simd`]: Pass 42 multi-CPU (AVX-512 / AVX2+FMA / scalar) spatial scene
//!   gather and bounding-sphere/capsule culling kernels.
//! - [`diag`]: diagnostics-only mip streaming and speech instrumentation.

pub mod cpu_micro_kills;
mod cpu_turbo;
mod crash_shields;
#[cfg(feature = "diagnostics")]
mod diag;
pub mod high_fps_fixes;
mod memory;
pub(crate) mod mip_streaming;
pub mod native_seams;
mod occlusion_simd;
pub mod phoenix_clwb;
mod phoenix_rage;
pub mod pipeline_jobs;
mod platform;
mod postfx;
mod rendering;
mod rt_gather_simd;
mod safeframe;
pub(crate) mod subrender_sched;
mod timecycle;
mod upscaling;
mod view;

pub fn cpu_turbo(build_hash: &str, img: crate::title_mem::TitleImage) {
    cpu_turbo::install(build_hash, img);
    cpu_micro_kills::install(build_hash, img);
}

/// Installs byte-verified RAGE crash-prevention shields and Phase 5A high-FPS title
/// survival fixes on the mapped title image.
pub fn crash_shields(build_hash: &str, img: crate::title_mem::TitleImage) {
    crash_shields::install(build_hash, img);
    high_fps_fixes::install(build_hash, img);
}
#[cfg(feature = "diagnostics")]
pub use diag::{mip_counts, speech};
pub use memory::{
    bvh_memory, capacities, constant_uploads, range_allocator, stream_pager, streamed_final,
    ttdb_budget, ttdb_snapshot, view_pool_free, wcheap_final,
};
pub(crate) use memory::{read_buffer_desc, read_lock_desc};
pub use mip_streaming::install as mip_streaming;
pub use phoenix_rage::install as phoenix_rage;
pub use platform::{audio_mix_unlock, rage_accel, rage_hooks_on, settings, ui_pool_for_resolution};
pub use postfx::install as postfx;
pub use rendering::{
    csm_quality, descriptor_tables, gi_ultra_and_sr_control, global_tables, hair_tile_shadows,
    lod_scale_persist, rain_height_range, reflex, render_phases, rt_distant_full,
    sampler_live_rebuild, stream_band_choice, tree_lod_clamp, video_planes,
};

/// Installs the render-phases creation hook together with Phase 1's byte-verified
/// gameplay PSO job isolation hook (`pipeline_jobs`).
pub fn render_phases_create(build_hash: &str, img: crate::title_mem::TitleImage) {
    rendering::render_phases_create(build_hash, img);
    pipeline_jobs::install(build_hash, img);
}
pub use timecycle::timecycle;
pub use upscaling::{camera_source, upscaler_mode};
pub(crate) use view::gameplay_view;

pub(crate) fn hud_safeframe(
    build_hash: &str,
    img: crate::title_mem::TitleImage,
    (w, h): (u32, u32),
) -> anyhow::Result<()> {
    if pegasus_game::settings::is_extended_output_size(w, h) {
        safeframe::install(build_hash, img, w, h)?;
    }
    Ok(())
}
