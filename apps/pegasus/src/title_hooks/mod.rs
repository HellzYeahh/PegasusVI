//! PegasusVI modular title-binary hook subsystems (`game_scarlett_master.exe`).
//!
//! Organizes runtime patches and detours into five focused domain modules:
//! - [`memory`]: streaming pager, write-combined heap, capacities, range allocator,
//!   BVH arena, view-slot deferred free, and constant-upload alignment.
//! - [`rendering`]: render phases, Reflex markers, global & transient descriptor
//!   tables, texture streaming bands, rain collision height range, and video planes.
//! - [`upscaling`]: FidelityFX/DLSS/FSR upscaler selection, render scale, reset hooks,
//!   and viewport camera extraction for frame generation.
//! - [`platform`]: UI resolution pool sizing, audio mix lock fix, settings manager,
//!   and Pass 4 RAGE Zen 4 AVX-512 SIMD replacements.
//! - [`diag`]: diagnostics-only mip streaming and speech instrumentation.

#[cfg(feature = "diagnostics")]
mod diag;
mod memory;
mod platform;
mod rendering;
mod upscaling;

#[cfg(feature = "diagnostics")]
pub use diag::{mip_counts, speech};
pub use memory::{
    bvh_memory, capacities, constant_uploads, range_allocator, stream_pager, streamed_final,
    ttdb_budget, ttdb_snapshot, view_pool_free, wcheap_final,
};
pub(crate) use memory::{read_buffer_desc, read_lock_desc};
pub use platform::{audio_mix_unlock, rage_accel, rage_hooks_on, settings, ui_pool_for_resolution};
pub use rendering::{
    descriptor_tables, global_tables, rain_height_range, reflex, render_phases,
    render_phases_create, stream_band_choice, video_planes,
};
pub use upscaling::{camera_source, upscaler_mode};
