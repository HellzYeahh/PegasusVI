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
//! - [`crash_shields`]: Pass 31 four byte-verified RAGE engine crash-prevention shields.
//! - [`cpu_turbo`]: Pass 31 zero-spin `WaitOnAddress` GPU fence waiter, job-worker
//!   adaptive spin-before-sleep, and embedded `XblInitialize` stub.
//! - [`mip_streaming`]: Pass 31 opt-in upscaler mip-streaming scale & `28 m/s` pop-in removal.
//! - [`postfx`]: Pass 31 zero-shader opt-in CPU PostFX toggles (Series X stock defaults).
//! - [`diag`]: diagnostics-only mip streaming and speech instrumentation.

mod cpu_turbo;
mod crash_shields;
#[cfg(feature = "diagnostics")]
mod diag;
mod memory;
pub(crate) mod mip_streaming;
pub mod phoenix_clwb;
mod phoenix_rage;
mod platform;
mod postfx;
mod rendering;
mod safeframe;
pub(crate) mod subrender_sched;
mod timecycle;
mod upscaling;
mod view;

pub use cpu_turbo::install as cpu_turbo;
pub use crash_shields::install as crash_shields;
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
    lod_scale_persist, rain_height_range, reflex, render_phases, render_phases_create,
    rt_distant_full, sampler_live_rebuild, stream_band_choice, tree_lod_clamp, video_planes,
};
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
