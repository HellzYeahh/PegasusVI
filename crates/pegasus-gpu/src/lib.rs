//! D3D12.X translation layer targeting host PC D3D12 (Agility SDK 1.621.0).
//!
//! Title command lists are configured with zero inline-write limits so every
//! command recording packet enters Rust COM methods and translates onto host
//! D3D12 queues, pipelines, descriptors, and memory arenas. Because console
//! memory is unified, title GPU virtual addresses coincide with host CPU virtual
//! addresses and are synchronized selectively onto discrete VRAM.

// --- Core COM ABI, Host D3D12 Backend & Hardware Profile ---
mod agility12;
pub mod console;
pub mod device;
pub mod dxgi;
mod host;
pub mod object;
mod perf_flags;
mod pix;
mod primitive;

// --- Command Execution, Synchronization & Frame Pacing ---
mod allocators;
mod barriers;
mod chronos;
pub mod direct_native;
pub mod direct_rage;
mod draw;
pub mod fence;
mod fillclose;
pub mod frame;
pub mod framewaits;
mod indirect;
pub mod list;
mod omnissiah_mega_indirect;
mod omnissiah_parallel;
mod pegasus_async;
mod pegasus_coalesce;
mod pegasus_record;
mod pegasus_submit;
pub mod query;
pub mod queue;
mod queues;
pub mod signature;
mod stall;
pub mod stall_prof;

// --- Memory, Heaps, Residency & Unified Address Translation ---
mod bar_memory;
mod bufobj;
pub mod cardmem;
pub mod cardzones;
pub mod copyback;
mod halves;
pub mod heapfeed;
mod heaps;
mod hostmem;
pub mod low_vram;
mod made;
mod memory;
pub mod native_book;
pub mod native_desc;
mod ownedslab;
pub mod pager;
pub mod pieces;
pub mod planes;
pub mod poolheap;
pub mod regions;
mod residency;
pub mod resident;
pub mod resource;
mod safecopy;
mod shadow;
mod shadow_atlas;
mod sparse;
mod staging;
mod submitzones;
mod uma_reclaim;
mod vmcalls;
mod watch;
pub mod wcdemand;
pub mod wcheap;

// --- Pipelines, Root Signatures, Descriptors & Shaders ---
mod byteviews;
pub mod descriptor;
mod finals;
mod formatviews;
pub mod pipeline;
pub mod root;
pub mod rootsize;
pub mod sampler;
pub mod shader_cache;
pub mod shader_replace;
pub mod slotfree;
pub mod tablefill;
mod titleviews;

// --- Textures & Mip Streaming ---
pub mod hyperion_dstorage;
pub mod hyperion_pieces;
pub mod mips;
pub mod streamed;
pub mod texevents;
mod texheap;
mod texture;

// --- Upscaling, Frame Generation, HDR, Ray Tracing & Capture ---
pub mod bvh;
pub mod capture;
pub mod csm_stagger;
pub mod dlss;
pub mod dlssfg;
pub mod dlssnr;
pub mod ffx;
pub mod fg_lead;
pub mod fsr;
pub mod fsrfg;
pub mod fullrt;
pub mod hdr;
mod hdr_color;
mod hudless;
pub mod inquisitor_bridge;
pub mod latewarp;
pub mod nvapi_rt;
pub mod omnissiah_rt_plugins;
pub mod overlay;
pub mod reflex;
pub mod rr;
mod rt;
#[path = "rt/distant_shadows.rs"]
pub mod rt_distant_shadows;
#[path = "rt/rtao.rs"]
pub mod rt_rtao;
pub mod sentinel;
pub mod sharpen;

pub mod rt_omm {
    pub use crate::rt::{pair_bvh_geometry, record_hit_record_tls, register_hit_record_table};
}

pub mod rt_control {
    pub use crate::rt::{is_user_disabled, set_user_disabled, user_status_text};
}

pub mod rt_solarius {
    pub use crate::rt::solarius::{is_active, is_requested, mode, set_mode, status_text};
    pub use crate::rt::solarius_abi::{SolariusDebugView, SolariusMode};
}

/// Pass 29C-1 unified `CLWB` exact-dirty-range bus (`PEGASUS_CLWB_LEDGER`).
pub mod clwb {
    pub use crate::shadow::clwb::{
        ClwbSource, ClwbStatsSnapshot, announce_outside_fed, is_enabled, stats_snapshot,
    };
}

/// Pass 29C-1 O(1) sharded direct `HostTextureHandle` registry (`PEGASUS_DIRECT_TEX_HANDLES`).
pub mod direct_tex {
    pub use crate::resource::{
        DirectTextureInfo, HostTextureHandle, direct_handle_stats, lookup_direct_texture_by_owner,
        register_direct_placed_resource, register_direct_texture_owner, resolve_direct_texture,
    };

    #[inline]
    pub fn is_enabled() -> bool {
        crate::perf_flags::opt_direct_tex_handles()
    }
}

// --- Diagnostics & Telemetry ---
#[cfg(feature = "aftermath")]
mod aftermath;
mod askwhy;
#[cfg(feature = "diagnostics")]
mod constcheck;
#[cfg(feature = "diagnostics")]
mod copystat;
pub mod diag_snapshot;
pub(crate) mod hud_telemetry;
#[cfg(feature = "diagnostics")]
mod loopreport;
#[cfg(feature = "diagnostics")]
mod nullviews;
#[cfg(feature = "diagnostics")]
mod passes;
#[cfg(feature = "diagnostics")]
pub mod passrec;
#[cfg(feature = "diagnostics")]
mod pickwatch;
mod shows;
#[cfg(feature = "diagnostics")]
mod skinstat;
#[cfg(feature = "diagnostics")]
pub mod tableslots;
#[cfg(feature = "diagnostics")]
mod texlevels;
#[cfg(feature = "diagnostics")]
mod writers;

// --- Public Re-Exports ---
pub use host::{
    PresenterMessageHook, alt_enter, on_every_report, on_failure, on_frame_thread,
    on_presenter_message, on_report, pass_presenter_message, set_preferred_output_size,
};
pub use hostmem::note_title_wc_allocator;

/// Flushes deferred host D3D12 command submissions if the host is currently
/// pipelining ahead of a title GPU fence wait (mirrors `fence.rs` null-event wait).
pub fn settle_for_fence_if_ahead() {
    if host::sending_ahead() {
        host::settle_for_fence();
    }
}

/// Returns this process's resident private working-set bytes (falling back to
/// private commit on older OS builds / Wine where the extended counter is zero).
pub fn process_resident_private_bytes() -> u64 {
    host::resident_private_bytes()
}

/// Returns this process's current private committed virtual memory bytes.
pub fn process_commit_bytes() -> u64 {
    host::commit_bytes()
}
pub use pipeline::static_shader_abi_hex;
pub use titleviews::title_view_mapped;
pub use watch::{
    ShortView, kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_view_again, title_memory_view_call, title_memory_view_cut,
    title_memory_view_short,
};

/// Auxiliary title-memory mapping operations beyond direct view map/unmap.
#[derive(Clone, Copy)]
pub enum MapCall {
    /// Splitting or coalescing placeholder ranges surrounding a virtual view.
    PlaceholderCut,
}

/// Origin of a title-memory mapping mutation passed to [`mapping_change`].
#[derive(Clone, Copy)]
pub enum MappingSource {
    /// `XMemMapPhysicalPagesScatter` iterating single-page map calls.
    ScatterPages,
    /// Direct title invocation of `XMemMapPhysicalPages` with caller return IP
    /// and image base (`0` when unresolved).
    TitleDirect { return_at: usize, image_base: usize },
}

/// Instruments a title-memory view map (`unmap == false`) or unmap (`unmap == true`)
/// call under Tracy zones and diagnostic VM-call timers.
pub fn mapping_call<T>(unmap: bool, op: impl FnOnce() -> T) -> T {
    use vmcalls::VmCall;
    let bucket = if unmap {
        VmCall::ViewUnmap
    } else {
        VmCall::ViewMap
    };
    let _span = if unmap {
        pegasus_tracy::zone!("title memory: view taken away")
    } else {
        pegasus_tracy::zone!("title memory: view mapped")
    };
    vmcalls::timed(op, move |_| bucket)
}

/// Instruments an auxiliary title-memory mapping operation of category `kind`,
/// classifying failed outcomes separately in diagnostic builds.
pub fn mapping_call_of<T>(
    kind: MapCall,
    op: impl FnOnce() -> T,
    succeeded: impl FnOnce(&T) -> bool,
) -> T {
    use vmcalls::VmCall;
    let _span = match kind {
        MapCall::PlaceholderCut => {
            pegasus_tracy::zone!("title memory: placeholder split or merged")
        }
    };
    vmcalls::timed(op, |result| match kind {
        MapCall::PlaceholderCut => {
            if succeeded(result) {
                VmCall::PlaceholderSplit
            } else {
                VmCall::PlaceholderSplitFailed
            }
        }
    })
}

/// Records an incremental diagnostic counter for runtime title-memory mapping events
/// (0=scatter calls, 1=scatter pages, 2=contiguous runs, 3=redundant mappings,
/// 4=skipped placeholder splits, 5=failed skipped-split mappings).
pub fn mapping_note(counter: usize, delta: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(counter, delta);
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = (counter, delta);
    }
}

/// Records a diagnostic event when `source` maps (`mapped == true`) or unmaps
/// `page_count` title physical pages.
pub fn mapping_change(source: MappingSource, mapped: bool, page_count: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(source, mapped, page_count);
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = (source, mapped, page_count);
    }
}
