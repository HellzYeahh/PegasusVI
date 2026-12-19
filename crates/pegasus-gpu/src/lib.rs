//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(feature = "aftermath")]
mod aftermath;
mod agility12;
mod allocators;
mod askwhy;
mod bar_memory;
mod barriers;
mod bufobj;
pub mod bvh;
mod byteviews;
pub mod capture;
pub mod cardmem;
pub mod cardzones;
pub mod console;
#[cfg(feature = "diagnostics")]
mod constcheck;
pub mod copyback;
#[cfg(feature = "diagnostics")]
mod copystat;
pub mod csm_stagger;
pub mod descriptor;
pub mod device;
pub mod diag_snapshot;
pub mod dlss;
pub mod dlssfg;
pub mod dlssnr;
mod draw;
pub mod dxgi;
pub mod fence;
pub mod ffx;
mod fillclose;
mod finals;
mod formatviews;
pub mod frame;
pub mod framewaits;
pub mod fsr;
mod fsrfg;
pub mod fullrt;
mod halves;
pub mod hdr;
mod hdr_color;
pub mod heapfeed;
mod heaps;
mod host;
mod hostmem;
pub(crate) mod hudless;
mod indirect;
pub mod list;
#[cfg(feature = "diagnostics")]
mod loopreport;
pub mod low_vram;
mod made;
mod memory;
/// Mip levels streamed onto the card and reached through handles, instead of living in title memory.
pub mod mips;
#[cfg(feature = "diagnostics")]
mod nullviews;
pub mod object;
mod omnissiah_mega_indirect;
mod omnissiah_parallel;
pub mod omnissiah_rt_plugins;
pub mod overlay;
mod ownedslab;
pub mod pager;
/// Diagnostics: counts of the reasons the host's render passes end.
#[cfg(feature = "diagnostics")]
mod passes;
#[cfg(feature = "diagnostics")]
pub mod passrec;
mod pegasus_async;
mod pegasus_coalesce;
mod pegasus_record;
mod pegasus_submit;
mod perf_flags;
#[cfg(feature = "diagnostics")]
mod pickwatch;
pub mod pieces;
pub mod pipeline;
mod pix;
pub mod planes;
mod poolheap;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
pub mod reflex;
pub mod regions;
mod residency;
pub mod resident;
pub mod resource;
pub mod root;
pub mod rootsize;
pub mod rr;
mod rt;
pub mod rt_omm {
    pub use crate::rt::{pair_bvh_geometry, record_hit_record_tls, register_hit_record_table};
}
mod safecopy;
mod sampler;
pub mod shader_cache;
pub mod shader_replace;
mod shadow;
mod shadow_atlas;
pub mod sharpen;
/// Diagnostics: what every host descriptor points at, and which point at a destroyed object.
mod shows;
pub mod signature;
#[cfg(feature = "diagnostics")]
mod skinstat;
/// View slots the title freed, kept out of its pool while a list still in flight may name them.
pub mod slotfree;
mod sparse;
mod staging;
mod stall;
pub mod streamed;
mod submitzones;
pub mod tablefill;
/// Diagnostics: the slots a material's texture-index table refers to, sorted by what is in each.
#[cfg(feature = "diagnostics")]
pub mod tableslots;
pub mod texevents;
mod texheap;
#[cfg(feature = "diagnostics")]
mod texlevels;
mod texture;
mod titleviews;
mod uma_reclaim;
mod vmcalls;
mod watch;
pub mod wcdemand;
pub mod wcheap;
#[cfg(feature = "diagnostics")]
mod writers;

pub use host::{
    PresenterMessageHook, alt_enter, on_every_report, on_failure, on_frame_thread,
    on_presenter_message, on_report, pass_presenter_message,
};
pub use hostmem::note_title_wc_allocator;
pub use pipeline::static_shader_abi_hex;
pub use titleviews::title_view_mapped;
/// Runs `call`, one of the runtime's changes to how title memory is mapped
/// (`pegasus-hle` xmem): mapping a view (`unmap` false) or taking one away
/// (true). Diagnostics builds time it together with the layer's own
/// memory-map calls.
pub fn mapping_call<T>(unmap: bool, call: impl FnOnce() -> T) -> T {
    use vmcalls::VmCall;
    let counted_as = match unmap {
        true => VmCall::ViewUnmap,
        false => VmCall::ViewMap,
    };
    let _profiled = match unmap {
        true => pegasus_tracy::zone!("title memory: view taken away"),
        false => pegasus_tracy::zone!("title memory: view mapped"),
    };
    vmcalls::timed(call, move |_| counted_as)
}

/// The runtime's memory-map calls besides mapping and unmapping a view
/// ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MapCall {
    /// Cutting a placeholder around a range before a view is mapped there, or
    /// merging the placeholders that cover a range.
    PlaceholderCut,
}

/// Runs `call`, one of the runtime's other memory-map calls, of kind `kind`.
/// Diagnostics builds time it with the layer's own calls and count a call
/// that `succeeded` says failed on its own line; other builds never call
/// `succeeded`.
pub fn mapping_call_of<T>(
    kind: MapCall,
    call: impl FnOnce() -> T,
    succeeded: impl FnOnce(&T) -> bool,
) -> T {
    use vmcalls::VmCall;
    let _profiled = match kind {
        MapCall::PlaceholderCut => {
            pegasus_tracy::zone!("title memory: placeholder split or merged")
        }
    };
    vmcalls::timed(call, |outcome| {
        let MapCall::PlaceholderCut = kind;
        if succeeded(outcome) {
            VmCall::PlaceholderSplit
        } else {
            VmCall::PlaceholderSplitFailed
        }
    })
}

/// Diagnostics for the runtime's mapping changes: adds `amount` to counter
/// `counter`. The counters: 0 scattered mappings, 1 their pages, 2 their runs
/// of consecutive addresses, 3 pages mapped where they already show, 4
/// placeholder splits skipped because the range was known to be one
/// placeholder, 5 those mappings failing anyway. Other builds ignore it.
pub fn mapping_note(counter: usize, amount: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(counter, amount);
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ignored = (counter, amount);
    }
}

/// Who changed title memory's mapping ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingSource {
    /// `XMemMapPhysicalPagesScatter`, which calls `XMemMapPhysicalPages` once
    /// per page.
    ScatterPages,
    /// The title calling `XMemMapPhysicalPages` directly; `at` is the return
    /// address and `image` the base of the title's image (0 when unknown).
    TitleDirect { return_at: usize, image_base: usize },
}

/// Diagnostics: one change of title memory's mapping by `from`, which mapped
/// (`mapped` true) or cleared `page_count` pages. Other builds ignore it.
pub fn mapping_change(from: MappingSource, mapped: bool, page_count: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(from, mapped, page_count);
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ignored = (from, mapped, page_count);
    }
}

pub use watch::{
    ShortView, kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_view_again, title_memory_view_call, title_memory_view_cut,
    title_memory_view_short,
};
