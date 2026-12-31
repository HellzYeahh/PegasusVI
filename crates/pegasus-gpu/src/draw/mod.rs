//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::cell::Cell;
use std::cell::RefCell;
use std::sync::OnceLock;

use pegasus_shader::ResourceType;
use windows::Win32::Graphics::Direct3D12::*;

/// Runtime toggle for Pass 23C hot-path draw/bind/descriptor optimizations
/// (`PEGASUS_BIND_OPT=1` default ON; `=0` or `off` reverts to the baseline bind path).
#[inline]
pub(crate) fn bind_opt_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_BIND_OPT");
        let trimmed = raw
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
            .map(str::trim);
        let enabled = !matches!(trimmed, Some(s) if s == "0" || s.eq_ignore_ascii_case("off"));
        tracing::info!(
            flag = "PEGASUS_BIND_OPT",
            enabled,
            "pegasus-gpu perf toggle"
        );
        enabled
    })
}

use crate::descriptor::stage::ListLife;
use crate::host::{ClearKeepingRoom, FastMap, FastSet, HostList};
use crate::object::This;

/// Logs a warning the first time this call site is reached.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

mod bake;
mod bind;
mod copies;
mod counts;
mod fixed;
mod indirect_exec;
mod inputs;
mod issue;
mod picks;
#[cfg(test)]
mod pin_tests;
#[cfg(feature = "diagnostics")]
mod probe;
mod quad;
mod report;
mod roots;
mod sent;
mod tables;
mod targets;
#[cfg(feature = "diagnostics")]
mod views;

use bind::view_bias;
#[cfg(test)]
use copies::memo_slot;
use copies::{FindAnswers, Seeker, UploadBlock};
#[cfg(feature = "diagnostics")]
use copies::{kept_check, repeat_differs};
use inputs::{Feed, HeldInput};
use roots::Root;
use sent::HeldArgs;
use tables::CastTextures;

pub(crate) use bake::BAKED_PIXEL_HASHES;
pub(crate) use counts::{dispatched, drawn, drops_so_far, record_submitted_counts, take_dropped};
#[cfg(feature = "diagnostics")]
pub(crate) use counts::{input_report, take_frame, window_report};
pub(crate) use tables::{IRON_BIND_IDENTITY, report_space2_raw_srv_line};

#[cfg(feature = "diagnostics")]
pub(crate) use quad::{quad_variant_made, quad_variant_translated};

pub(crate) use indirect_exec::report_coalesce_line as indirect_coalesce_report;
#[cfg(feature = "diagnostics")]
use indirect_exec::split_report;
#[cfg(test)]
use indirect_exec::{Indirect, Shape, first_triangle_only, runs_kind};
#[cfg(test)]
use issue::{drawn_span, groups_for, sliced, slices};
pub(crate) use picks::{
    HEAP_BUFFER_MICROS, HEAP_BUFFER_PASSES, HEAP_PASS_VIEWS, HEAP_PASS_WHY, forget_heap,
};
#[cfg(feature = "diagnostics")]
pub(crate) use picks::{HEAP_SWEEP_FOUND, HEAP_VIEWS_ELSEWHERE};
#[cfg(test)]
use picks::{HeapPicks, Picked, joined, meets};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) format: u32,
}

thread_local! {
    /// Whether the program of the stage whose tables `State::bind` is
    /// walking can store to buffers (`Translated::stores`). Only then is a
    /// buffer range it names through an unordered access view handed to
    /// shaders as written: copied before the submission, compared and
    /// written back after. The title binds such views to buffers its
    /// shaders only read, and each range costs that copy and compare of its
    /// bytes (3.97 GB a frame over 31 submissions once: 0.49 s copying and
    /// 0.28 s comparing).
    static PROGRAM_STORES: Cell<bool> = const { Cell::new(true) };
    /// For the draw or dispatch `State::bind` is preparing: the title's
    /// textures its views turn to unordered access, and those it reads
    /// through a view of the texture itself in another format, which
    /// `crate::formatviews` is told of.
    static CAST_USE: RefCell<CastTextures> = const { RefCell::new(CastTextures::new()) };
    /// Set once `CAST_USE` holds anything, so that `State::bind` and
    /// `readable` leave its `RefCell` alone on the draws (about 98 %) that
    /// write no texture through an unordered access view.
    static CAST_DIRTY: Cell<bool> = const { Cell::new(false) };
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Render and depth targets ([`targets::Targets`]).
    targets: targets::Targets,
    /// Topology, viewports, scissors, blend factor, stencil reference and
    /// depth bounds, as the title set them ([`fixed::Fixed`]).
    fixed: fixed::Fixed,
    /// The quad sample mask ([`quad::QuadMask`]). A host list that continues
    /// this one after a cut needs nothing of it: every draw picks its
    /// pipeline and the variant's word afresh.
    quad: quad::QuadMask,
    /// Diagnostics: the unordered access views bound so far in the host
    /// list ([`views::UavLog`]).
    #[cfg(feature = "diagnostics")]
    uav_log: views::UavLog,
    /// What is set on the host list itself, so a bind skips what stands:
    /// the pipeline, the active dynamic depth bias (`f32::to_bits` triple),
    /// the root signatures (graphics first, then compute),
    /// the arguments under them and the descriptor heaps.
    host_pipeline: usize,
    host_depth_bias: Option<(u32, u32, u32)>,
    host_roots: [usize; 2],
    on_list: HeldArgs,
    host_heaps: [usize; 2],
    /// Stencil reference last emitted onto the host list (`None` until emitted).
    host_stencil: Option<u32>,
    /// For [`State::heap_buffers`] (first) and [`State::view_shifts`]
    /// (second): the host list id, the bound heaps and the table's GPU
    /// address they last asked the list about. Asking again for the same
    /// takes none of the list's locks.
    asked_tables: [(u64, [usize; 2], u64); 2],
    /// Per-`HostList` set of `p.pso.as_raw()` already kept on `kept_list_id`,
    /// avoiding repeated `list.pipelines` and `list.deferred` mutex locks on
    /// repeat pipeline binds within the same command list.
    kept_list_id: u64,
    kept_pso_recent: [usize; 8],
    kept_pso_cursor: u8,
    kept_pipelines: FastSet<usize>,
    /// Distinct `Arc::as_ptr(&pipeline.name)` already recorded via `list.used_pipeline_arc`
    /// on `kept_list_id`, avoiding repeat `list.pipelines` locks when variants share a name.
    kept_pipeline_names: FastSet<usize>,
    /// Dynamic descriptor slots the list borrowed, as (title heap, first
    /// slot, count), given back once it has run or at its reset or release.
    dynamic: Vec<(usize, u32, u32)>,
    /// Resources behind views the list made in single slots of its own for
    /// its tables' lists (unstaged views, unsigned twins), kept alive until
    /// the list has run.
    alive: Vec<KeptAlive>,
    /// This list's entry among the live lists
    /// (`crate::descriptor::stage::ListLife`), from its first table bound through
    /// a list until it has run or is reset: the staged slots its lists name
    /// keep showing what they showed, without the list holding them.
    staged_hold: ListLife,
    /// Root unordered access views this list binds as tables of one view,
    /// keyed by title heap and title address (0 and 0 for none): their
    /// dynamic slot and the host copy shown there. Later draws refresh that
    /// copy, even if the address would find another one by then
    /// (`shadow.rs` `tails`).
    root_uav_slots: FastMap<(usize, u64, u64), RootSlot>,
    /// Cached Tier-2 promoted `space2` compact descriptor tables built in this list,
    /// keyed by `(title_heap_ptr, plan_sig_hash, raw_words_fingerprint_128)`.
    promoted_tables: FastMap<(usize, u64, u128), bind::CachedPromotedTable>,
    /// Stage `43B` O(1) block-epoch fast-check index into `promoted_tables`, keyed by
    /// `(title_heap_ptr, plan_sig_hash, table_addr)` for single-table `PromotedTableRange`s.
    promoted_table_epochs: FastMap<(usize, u64, u64), bind::PromotedEpochHit>,
    /// Per-list promoted `space2` CBV / `RawCbvSrv` resolution cache keyed by
    /// `(title_addr, size, min_bytes, is_raw_srv)` -> `(gpu_va, size_bytes)` (backing
    /// resources held once in `self.alive`), invalidated whenever `promoted_cbv_epoch` changes.
    promoted_cbvs: FastMap<(u64, u32, u32, bool), (u64, u32)>,
    /// 4-slot inline zero-hash MRU cache checked strictly before `promoted_cbvs` (same exact
    /// key & `promoted_cbv_epoch` invalidation; catches hot per-frame view/camera CBVs in ~3 ns).
    promoted_cbv_fast: [((u64, u32, u32, bool), (u64, u32)); 4],
    promoted_cbv_fast_len: u8,
    promoted_cbv_fast_cursor: u8,
    /// Common lifetime of promoted root views and both table indexes.
    promoted_cbv_epoch: bind::PromotedCacheEpoch,
    /// Cumulative dynamic descriptor slots allocated for promoted compact tables in this list.
    promoted_slots_used: u32,
    /// The view tables the title bound and their lists ([`tables::Tables`]).
    tables: tables::Tables,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// Upload memory the list gave the title since its reset ([`UploadBlock`],
    /// `list.rs` `allocate_upload`).
    handed_uploads: Vec<UploadBlock>,
    /// How many times the recording moved on to a new host list (a cut at a
    /// wait).
    cuts: u64,
    /// Reused working vectors of a bind ([`BindScratch`]).
    scratch: BindScratch,
    /// The answers of host-copy finds for this list ([`FindAnswers`]).
    finds: FindAnswers,
    /// The keys the recorded vertex buffer views and index buffer view stand
    /// on ([`InputStand`]); None makes the next draw that reads them record
    /// them again.
    vertex_key: Option<InputStand>,
    index_key: Option<InputStand>,
    /// The host copies behind those views; a draw that finds the views
    /// standing still notes its use of each one
    /// ([`crate::shadow::Shadow::used_by`]).
    inputs_held: Vec<HeldInput>,
    /// Draws and dispatches not yet added to the totals ([`counts`]).
    counts: counts::ListCounts,
    /// Monotonic state-change fingerprint bumped whenever title pipeline/root/heap/
    /// target/fixed/input state actually mutates, enabling zero-rebind coalescing of
    /// consecutive same-state `ExecuteIndirect` calls (`PEGASUS_OPT_INDIRECT_COALESCE`).
    state_epoch: u64,
    /// Pending coalesced `ExecuteIndirect` batch awaiting either another matching call
    /// or a flush before state change / draw / barrier / close.
    pending_indirect: Option<indirect_exec::PendingIndirect>,
    /// Zero-overhead POD metadata of the most recent emitted `ExecuteIndirect(max=1)`
    /// call so single-record calls (with per-draw state mutations) incur zero COM clones
    /// or deferred flushes while consecutive same-state runs activate bind elision and
    /// Fast-path A/B coalescing immediately on call #2+.
    last_indirect: Option<indirect_exec::LastIndirectMeta>,
    /// Per-state inline cache of device-lifetime `ID3D12CommandSignature`s (`PEGASUS_FAST_INDIRECT`),
    /// eliminating per-call TLS `RefCell` borrows and COM `AddRef`/`Release` pairs across resets.
    indirect_sigs: indirect_exec::CmdSigCache,
    /// Full-epoch validation stamp of the last eligible `ExecuteIndirect` bind (`PEGASUS_FAST_INDIRECT`),
    /// skipping redundant `prepare_with`/`bind` walks on consecutive identical-state indirect
    /// draws and empty compute dispatches while keeping exact barrier/lock/descriptor soundness.
    last_fast_indirect: Option<indirect_exec::FastIndirectBindStamp>,
    /// Last `(list_id, compute_pso_raw)` whose static fail-closed framegraph metadata was pushed
    /// onto `list.coalesce.stream`, avoiding repeat stream-mutex locks across identical compute binds.
    last_fg_compute_bind: (u64, usize),
    /// Phase 4 Omnissiah Frame Graph multi-argument `MegaIndirect` draw collapser.
    mega_collector: crate::omnissiah_mega_indirect::MegaDrawCollector,
}

/// The conditions an input buffer recording holds under, besides no new set
/// call by the title (which drops it): the host list and its refresh round
/// ([`HostList::refresh_epoch_key`]; a new host list has nothing bound, and copies
/// are asked again once its refreshes were emptied), the change count and
/// frame the copies were found in (the same rule as [`FindAnswers`]), and the
/// layout's vertex slot mask (0 for the index buffer).
type InputStand = ((u64, u64), u64, u64, u32);

/// A resource kept alive for a view in one of the list's own slots
/// ([`State::alive`]); only dropping it matters.
struct KeptAlive(#[allow(dead_code)] ID3D12Resource);
// SAFETY: a D3D12 resource may be used and released from any thread.
unsafe impl Send for KeptAlive {}

/// Working vectors of a bind, kept in the list's state so binds stop
/// allocating once they have grown (allocation was 6% of the recording
/// threads' time in one profile). Whoever fills one empties it first;
/// nothing is read from one across binds.
#[derive(Default)]
struct BindScratch {
    /// [`State::bind`]: the user-data words of a stage.
    user_words: Vec<u32>,
    /// [`State::table_lists`]: per root parameter, the table words of a
    /// stage that reads its tables through lists.
    table_dwords: Vec<(u8, u32)>,
    /// [`State::memory_ready`]: root view addresses, then root constants.
    root_addresses: Vec<u64>,
    root_constants: Vec<u32>,
    /// [`State::table_lists`]: the stage's own list words, where each
    /// table's list sits in them, and the entries a single table picks.
    own_words: Vec<u32>,
    placed: Vec<tables::Placed>,
    table_picks: Vec<u32>,
    viewed: Vec<(u32, ResourceType)>,
    /// [`State::bind_promoted`]: staged dynamic runs & pending compact table inserts on miss.
    promoted_runs: Vec<(usize, u32, u32)>,
    promoted_inserts: Vec<((usize, u64, u128), bind::CachedPromotedTable)>,
    promoted_epoch_inserts: Vec<((usize, u64, u64), bind::PromotedEpochHit)>,
    promoted_resolved: Vec<bind::ResolvedCompactEntry>,
}

impl BindScratch {
    /// Empties every vector, keeping its room ([`ClearKeepingRoom`]).
    fn empty(&mut self) {
        let Self {
            user_words,
            table_dwords,
            root_addresses,
            root_constants,
            own_words,
            placed,
            table_picks,
            viewed,
            promoted_runs,
            promoted_inserts,
            promoted_epoch_inserts,
            promoted_resolved,
        } = self;
        user_words.clear_keeping_room();
        table_dwords.clear_keeping_room();
        root_addresses.clear_keeping_room();
        root_constants.clear_keeping_room();
        own_words.clear_keeping_room();
        placed.clear_keeping_room();
        table_picks.clear_keeping_room();
        viewed.clear_keeping_room();
        promoted_runs.clear_keeping_room();
        promoted_inserts.clear_keeping_room();
        promoted_epoch_inserts.clear_keeping_room();
        promoted_resolved.clear_keeping_room();
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.flush_counts();
        crate::descriptor::release_dynamic_batch(&self.dynamic);
    }
}

/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.wipe();
        self.pipeline = pipeline as usize;
    }

    /// Brings the state back to `State::default()` as a drop and a fresh
    /// state would, but keeps every container's capacity
    /// (`crate::host::ClearKeepingRoom`). As in [`Drop`], the dynamic slots go back
    /// first; then the fields are reset in declaration order, which is the
    /// order a drop releases them in, so what the slots showed (`held`, the
    /// live entry, the root slots' copies) is let go after the slots.
    /// Destructured so that a new field cannot be forgotten here.
    pub(crate) fn wipe(&mut self) {
        let Self {
            pipeline: title_pso,
            heaps: title_heaps,
            graphics: graphics_roots,
            compute: compute_roots,
            vertex: vertex_views,
            index: index_view,
            targets,
            fixed,
            quad: quad_mask,
            #[cfg(feature = "diagnostics")]
            uav_log,
            host_pipeline: pso_set,
            host_depth_bias,
            host_roots: signatures_set,
            on_list: _,
            host_heaps: heaps_set,
            host_stencil,
            asked_tables,
            dynamic: borrowed_slots,
            alive,
            staged_hold,
            root_uav_slots: root_uavs,
            promoted_tables,
            promoted_table_epochs,
            promoted_cbvs,
            promoted_cbv_fast,
            promoted_cbv_fast_len,
            promoted_cbv_fast_cursor,
            promoted_cbv_epoch,
            promoted_slots_used,
            tables,
            tables_gone: slots_returned,
            handed_uploads,
            cuts,
            scratch,
            finds,
            vertex_key,
            index_key,
            inputs_held,
            counts: unsent_counts,
            kept_list_id,
            kept_pso_recent,
            kept_pso_cursor,
            kept_pipelines,
            kept_pipeline_names,
            state_epoch,
            pending_indirect,
            last_indirect,
            // Device-lifetime command signatures stay warm across list resets.
            indirect_sigs: _,
            last_fast_indirect,
            last_fg_compute_bind,
            mega_collector,
        } = self;
        *kept_list_id = 0;
        *kept_pso_recent = [0; 8];
        *kept_pso_cursor = 0;
        kept_pipelines.clear();
        kept_pipeline_names.clear();
        *state_epoch = state_epoch.wrapping_add(1);
        *pending_indirect = None;
        *last_indirect = None;
        *last_fast_indirect = None;
        *last_fg_compute_bind = (0, 0);
        mega_collector.clear();
        unsent_counts.flush();
        crate::descriptor::release_dynamic_batch(borrowed_slots);
        *title_pso = 0;
        *title_heaps = [0; 2];
        graphics_roots.clear_keeping_room();
        compute_roots.clear_keeping_room();
        *vertex_views = [VertexView::default(); 32];
        *index_view = IndexView::default();
        targets.forget();
        fixed.forget();
        *quad_mask = quad::QuadMask::default();
        #[cfg(feature = "diagnostics")]
        uav_log.clear_keeping_room();
        *pso_set = 0;
        *host_depth_bias = None;
        *signatures_set = [0; 2];
        *heaps_set = [0; 2];
        *host_stencil = None;
        *asked_tables = Default::default();
        borrowed_slots.clear_keeping_room();
        alive.clear_keeping_room();
        staged_hold.finish();
        root_uavs.clear_keeping_room();
        promoted_tables.clear_keeping_room();
        promoted_table_epochs.clear_keeping_room();
        promoted_cbvs.clear_keeping_room();
        *promoted_cbv_fast = Default::default();
        *promoted_cbv_fast_len = 0;
        *promoted_cbv_fast_cursor = 0;
        *promoted_cbv_epoch = Default::default();
        *promoted_slots_used = 0;
        // (Lists keep bounded room: a reset forgets what they hold.)
        tables.forget();
        *slots_returned = false;
        handed_uploads.clear_keeping_room();
        *cuts = 0;
        scratch.empty();
        finds.empty();
        *vertex_key = None;
        *index_key = None;
        inputs_held.clear_keeping_room();
    }

    #[inline]
    pub(super) fn bump_state_epoch(&mut self) {
        self.state_epoch = self.state_epoch.wrapping_add(1);
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let next = pipeline as usize;
        if self.pipeline != next || self.quad.mask.is_some() {
            self.pipeline = next;
            self.bump_state_epoch();
        }
        self.quad.pipeline_set();
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        if next != self.heaps {
            self.heaps = next;
            self.asked_tables = [(0, [0; 2], 0); 2];
            self.tables.note_all_tables_changed();
            self.bump_state_epoch();
        }
    }

    /// Title `SetDescriptorHeaps` with active `HostList` so any buffered Phase 4
    /// `MegaIndirect` batches flush strictly before descriptor heaps change.
    pub(crate) fn set_heaps_on(&mut self, list: &HostList, heaps: &[This]) {
        if !self.mega_collector.is_empty() || self.pending_indirect.is_some() {
            let mut next = [0usize; 2];
            for &h in heaps {
                if !h.is_null() {
                    let samplers = crate::descriptor::heap(h).samplers();
                    next[usize::from(samplers)] = h as usize;
                }
            }
            if next != self.heaps {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::HeapChange,
                );
            } else if !self.mega_collector.is_empty() {
                crate::omnissiah_mega_indirect::note_noop_flush_elided();
            }
        }
        self.set_heaps(heaps);
    }

    /// The layer recorded work of its own into the host list under its own
    /// compute root signature and pipeline (`crate::rt`): the title's are
    /// set again at its next dispatch.
    pub(crate) fn compute_state_taken(&mut self) {
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots[1] = 0;
        self.bump_state_epoch();
    }

    /// The layer recorded compute work that also called `SetDescriptorHeaps`
    /// (`crate::rt::omm` baking): unset cached heaps, both root signatures,
    /// and pipeline so the next title draw or dispatch rebinds cleanly.
    pub(crate) fn compute_heaps_taken(&mut self) {
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.bump_state_epoch();
    }

    /// `next` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw in any case. Dynamic descriptor slots, and the lists naming
    /// them, are kept: the parts before the cut are yet to run, and the
    /// slots return once the title's list has run or is reset.
    pub(crate) fn replay(&mut self, next: &HostList) {
        crate::cardzones::own(next, crate::cardzones::LIST_OPEN_ZONE);
        self.cuts += 1;
        for handed in &mut self.handed_uploads {
            handed.copy = None;
        }
        self.forget_host_state(next);
    }

    /// Code not of ours (NGX, `crate::dlss`) recorded into `foreign` and
    /// left its own state set there. As on a new list ([`Self::replay`]),
    /// the next draw or dispatch sets heaps, root signatures and pipeline,
    /// and the fixed-function state the title set goes on again now.
    pub(crate) fn after_foreign(&mut self, foreign: &HostList) {
        self.forget_host_state(foreign);
    }

    /// The host list holds none of what the title set: what each command
    /// sets is set again at the next one, and the fixed-function state now.
    fn forget_host_state(&mut self, fresh: &HostList) {
        self.flush_pending_indirect(fresh);
        fresh.invalidate_direct_state();
        self.last_indirect = None;
        self.last_fast_indirect = None;
        self.last_fg_compute_bind = (0, 0);
        self.bump_state_epoch();
        self.host_pipeline = 0;
        self.host_depth_bias = None;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_stencil = None;
        self.vertex_key = None;
        self.index_key = None;
        self.targets_again(fresh);
        self.fixed.resend(fresh);
        self.host_stencil = if fresh.is_compute_type() {
            None
        } else {
            self.fixed.stencil()
        };
    }
}
