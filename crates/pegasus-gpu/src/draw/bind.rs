//! A pipeline's bind on the host list before a draw or dispatch: the view
//! and sampler heaps, the root signature and the pipeline state, then for
//! each stage of the pipeline what its translated program reads: the table
//! lists, the user-data words, and every root view, the title's and ours.
//!
//! A `false` from here drops the draw or dispatch: something it reads could
//! not be given to it.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};

use pegasus_shader::{
    ResourceType, RootType,
    emit::{self, PromotedBinding, PromotedKind, sites},
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_DEFAULT_BORDER_COLOR_COMPONENT, D3D12_DESCRIPTOR_HEAP_DESC,
    D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_FILTER_MIN_MAG_MIP_LINEAR,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_SAMPLER_DESC,
    D3D12_TEXTURE_ADDRESS_MODE_CLAMP, ID3D12DescriptorHeap,
};
use windows::core::Interface;

use super::sent::{Arg, HeldArgs};
use super::{
    CAST_DIRTY, CAST_USE, FindAnswers, KeptAlive, PROGRAM_STORES, Root, Seeker, State, UploadBlock,
};
use crate::askwhy::{self, Ask};
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::omnissiah_mega_indirect::{
    BucketBindSpec, FlushReason, InvariantRootArg, MAX_INVARIANT_ARGS, MAX_MEGA_RECORD_STRIDE,
    MegaBucketKey, MegaDrawKind, MegaDrawTail, MegaEmitSink, MegaLayoutPlan, MegaRootArg,
    MegaSourceMode, SmallVbViews,
};
#[cfg(test)]
use crate::pipeline::host::classify_stage_fg_hazards;
use crate::pipeline::host::{HostPipeline, PromotedTablePlan, Stage};
use crate::shadow::{self, Shadow};
use crate::{cardzones, rt};
#[cfg(feature = "diagnostics")]
use crate::{
    descriptor::host::{buffer_null_notes, drawstat},
    nullviews,
};

/// Sentinel error tag signaling that resolving a promoted CBV requires a GPU-side
/// `card_constants` copy/barrier and must flush pending `MegaIndirect` draws first instead
/// of mutating the command list mid-batch or downgrading to a baseline pipeline.
const MEGA_CARD_COPY_DEFERRED: &str = "mega_card_copy_deferred";

/// Minimal 1-slot shader-visible `CBV_SRV_UAV` heap bound as a fallback when a
/// command list binds a translated root signature (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`)
/// before the title has bound a view heap.
fn fallback_view_heap() -> Option<&'static ID3D12DescriptorHeap> {
    static HEAP: OnceLock<Option<ID3D12DescriptorHeap>> = OnceLock::new();
    HEAP.get_or_init(|| {
        let device = &crate::host::host()?.device;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: live host device and valid 1-slot heap description.
        unsafe { device.CreateDescriptorHeap(&desc) }.ok()
    })
    .as_ref()
}

/// Minimal 1-slot shader-visible `SAMPLER` heap bound as a fallback when
/// standard D3D12 middleware using static samplers (e.g. native Xbox FidelityFX)
/// binds only a view heap via `SetDescriptorHeaps(1, &view_heap)`.
fn fallback_sampler_heap() -> Option<&'static ID3D12DescriptorHeap> {
    static HEAP: OnceLock<Option<ID3D12DescriptorHeap>> = OnceLock::new();
    HEAP.get_or_init(|| {
        let device = &crate::host::host()?.device;
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: live host device and valid 1-slot sampler heap description.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.ok()?;
        let sampler = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MipLODBias: 0.0,
            MaxAnisotropy: 1,
            ComparisonFunc: windows::Win32::Graphics::Direct3D12::D3D12_COMPARISON_FUNC_NONE,
            BorderColor: [D3D12_DEFAULT_BORDER_COLOR_COMPONENT; 4],
            MinLOD: 0.0,
            MaxLOD: f32::MAX,
        };
        // SAFETY: live sampler heap with 1 descriptor slot.
        unsafe {
            let slot = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateSampler(&sampler, slot);
        }
        Some(heap)
    })
    .as_ref()
}

/// A root view slot a translated program reads, by who fills it.
enum ReadSlot {
    /// Ours: the directory of title memory by address.
    Memory,
    /// Ours: the host top level for structure view `k`.
    Structure(u32),
    /// Ours: the stage's table lists.
    Tables,
    /// Ours: the bound view heap's element strides.
    Strides,
    /// Ours: the bound view heap's raw view shifts.
    Shifts,
    /// The title's root constant buffer or shader resource view.
    Title,
}

impl ReadSlot {
    /// Our slots are all shader resource views; a constant buffer view is
    /// always the title's.
    fn of(slot: u8, srv: bool) -> Self {
        if !srv {
            Self::Title
        } else if slot == emit::SLOT_MEMORY {
            Self::Memory
        } else if sites::is_rtas_slot(slot) {
            Self::Structure(u32::from(slot - sites::SLOT_RTAS))
        } else if slot == emit::SLOT_TABLES {
            Self::Tables
        } else if slot == emit::SLOT_STRIDES {
            Self::Strides
        } else if slot == emit::SLOT_SHIFTS {
            Self::Shifts
        } else {
            Self::Title
        }
    }
}

/// A root unordered access view slot a translated program writes, by who
/// fills it.
enum WriteSlot {
    /// Ours: the positions' pool, or a structure view's instance array.
    Positions,
    /// Ours: comparison mode's counters (`crate::rt`).
    Counters,
    /// Ours: where shaders note the pages they found empty.
    Faults,
    /// The title's.
    Title,
}

impl WriteSlot {
    fn of(slot: u8) -> Self {
        if rt::is_positions_slot(slot) {
            Self::Positions
        } else if slot == sites::SLOT_RT_COUNTS {
            Self::Counters
        } else if slot == emit::SLOT_FAULTS {
            Self::Faults
        } else {
            Self::Title
        }
    }
}

/// Minimum free slots kept in the view heap's dynamic ring before allocating
/// promoted `space2` compact descriptor tables (preserves headroom for `t252`
/// single-slot fallbacks and root UAVs).
const PROMOTED_RING_HEADROOM: u32 = 8192;
/// Maximum dynamic descriptor slots a single command list may allocate for
/// promoted `space2` compact descriptor tables before falling back to baseline.
const PROMOTED_PER_LIST_CAP: u32 = 16384;

/// Maximum stages handled on the stack in [`State::bind_promoted`].
const MAX_PROMOTED_STAGES: usize = 6;
/// Maximum entries in a single Tier-2 compact `space2` table (`<= MAX_PROMOTED_VIEWS + MAX_PROMOTED_CBVS`).
const MAX_COMPACT_TABLE_ENTRIES: usize = emit::MAX_PROMOTED_VIEWS + emit::MAX_PROMOTED_CBVS;

/// Per-stage promoted `space2` root bindings validated and staged on the stack before committing a draw.
/// Each entry stores `(root_param, gpu_va, is_raw_srv)`.
#[derive(Clone, Copy)]
struct StagedPromotedStage {
    cbvs: [(u32, u64, bool); emit::MAX_PROMOTED_ROOT_VIEWS],
    cbv_len: u8,
    table: Option<(u32, D3D12_GPU_DESCRIPTOR_HANDLE)>,
}

impl Default for StagedPromotedStage {
    fn default() -> Self {
        Self {
            cbvs: [(0, 0, false); emit::MAX_PROMOTED_ROOT_VIEWS],
            cbv_len: 0,
            table: None,
        }
    }
}

/// Cached Tier-2 promoted `space2` compact descriptor table outcome for one raw-record fingerprint.
pub(super) enum CachedPromotedTable {
    Ready {
        gpu_handle: D3D12_GPU_DESCRIPTOR_HANDLE,
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        first_slot: u32,
        /// `(list_id, refresh_0, refresh_1, tex_turns, cuts, code_writes)` at which all
        /// `tex_reads` were made readable and reported reusable (`Some(_)`).
        readable_epoch: Option<(u64, u64, u64, u64, u64, bool)>,
        tex_reads: Vec<(bool, ResourceType, View)>,
    },
    /// Draw-time validation rejected this raw descriptor combination (e.g. integer texture format).
    Fallback(&'static str),
}

/// Resolved descriptor payload for one slot of a Tier-2 compact `space2` table.
pub(super) enum ResolvedCompactEntry {
    Cbv { gpu_va: u64, size_bytes: u32 },
    Texture { view: View },
    Null { kind: PromotedKind, dxil_shape: u32 },
}

fn note_space2_fallback(pipeline: &str, reason: &'static str) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
        std::sync::Mutex::new(None);
    let key = format!("{pipeline}|{reason}");
    let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = guard.get_or_insert_with(std::collections::HashSet::new);
    if set.len() < 24 && set.insert(key) {
        tracing::warn!(
            pipeline,
            reason,
            "space2: draw-time validation fell back to baseline"
        );
    }
}

/// Two-lane 128-bit fingerprint over raw 32-byte title descriptor records so cache
/// hits bypass `view_from_words`, `host_resource` locks, `GetDesc`, and `make_readable`.
#[inline]
fn raw_table_fingerprint(
    list_id: u64,
    refresh_epoch: (u64, u64),
    moved: u64,
    cuts: u64,
    raw_words: &[Option<[u32; 8]>],
) -> u128 {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    let mut mix = |v: u64| {
        h1 ^= v;
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
        h2 = (h2 ^ v.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .rotate_left(27)
            .wrapping_mul(0x94d0_49bb_1331_11eb);
    };
    mix(list_id);
    mix(refresh_epoch.0);
    mix(refresh_epoch.1);
    mix(moved);
    mix(cuts);
    mix(raw_words.len() as u64);
    for entry in raw_words {
        match entry {
            Some(words) => {
                mix(1);
                mix(u64::from(words[0]) | (u64::from(words[1]) << 32));
                mix(u64::from(words[2]) | (u64::from(words[3]) << 32));
                mix(u64::from(words[4]) | (u64::from(words[5]) << 32));
                mix(u64::from(words[6]) | (u64::from(words[7]) << 32));
            }
            None => mix(0),
        }
    }
    (u128::from(h1) << 64) | u128::from(h2)
}

#[inline]
fn replay_promoted_tex_reads(list: &HostList, tex_reads: &[(bool, ResourceType, View)]) -> bool {
    let mut all_reusable = true;
    for (writes, class, view) in tex_reads {
        PROGRAM_STORES.set(*writes);
        if super::tables::make_readable(list, *class, view, None).is_none() {
            all_reusable = false;
        }
    }
    PROGRAM_STORES.set(true);
    all_reusable
}

/// What a stage's root views are bound from besides the title's roots.
struct Ours<'a> {
    stage: &'a Stage,
    /// Title memory by address, for a program that reads it so.
    memory: Option<crate::memory::Ready>,
    /// The one-view table of the stage's table lists.
    lists: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// What the shader stores is copied back into title memory.
    writes: bool,
    /// The instance array of each structure view's host top level, from the
    /// same look-up as the top level.
    arrays: [Option<u64>; sites::RTAS_VIEWS as usize],
}

/// Maximum distinct `(res_id, range)` accesses captured on the stack for one compute dispatch
/// before failing closed to conservative serialization (`OpaqueWriteFence` / `reads_opaque`).
const MAX_FG_NODE_ACCESSES: usize = 64;

/// Maximum distinct sub-ranges kept for one shared backing buffer (e.g. `heapfeed`) on a single
/// compute dispatch before collapsing that buffer's accesses to whole-resource (`size = 0`).
const MAX_FG_SUBRANGES_PER_RES: usize = 8;

/// Inserts or merges one resource access into the fixed-capacity stack buffer `out[..*len]`.
/// Returns `false` if the access cannot be represented within `MAX_FG_NODE_ACCESSES` (fail closed).
#[inline]
fn push_fg_access(
    out: &mut [pegasus_framegraph::dag::FgResAccess; MAX_FG_NODE_ACCESSES],
    len: &mut usize,
    acc: pegasus_framegraph::dag::FgResAccess,
) -> bool {
    if acc.res_id == 0 {
        return false;
    }
    let mut same_res_count = 0usize;
    let mut first_same: Option<usize> = None;
    for i in 0..*len {
        if out[i].res_id == acc.res_id {
            if first_same.is_none() {
                first_same = Some(i);
            }
            same_res_count += 1;
            if out[i].size == 0
                || (acc.size != 0 && out[i].offset == acc.offset && out[i].size == acc.size)
            {
                out[i].is_write |= acc.is_write;
                out[i].sync |= acc.sync;
                out[i].access |= acc.access;
                return true;
            }
        }
    }
    // Collapse all existing sub-ranges of `acc.res_id` into one whole-resource entry when
    // incoming is whole-resource (`size == 0`), when per-resource sub-ranges exceed the cap,
    // or when total entries are full and `acc.res_id` already exists in `out`.
    if let Some(first) = first_same
        && (acc.size == 0
            || same_res_count >= MAX_FG_SUBRANGES_PER_RES
            || *len >= MAX_FG_NODE_ACCESSES)
    {
        let mut merged_write = acc.is_write;
        let mut merged_sync = acc.sync;
        let mut merged_access = acc.access;
        let mut write_idx = 0usize;
        for read_idx in 0..*len {
            let entry = out[read_idx];
            if entry.res_id == acc.res_id {
                merged_write |= entry.is_write;
                merged_sync |= entry.sync;
                merged_access |= entry.access;
                if read_idx == first {
                    out[write_idx] = entry;
                    write_idx += 1;
                }
            } else {
                out[write_idx] = entry;
                write_idx += 1;
            }
        }
        *len = write_idx;
        out[first].offset = 0;
        out[first].size = 0;
        out[first].is_write = merged_write;
        out[first].sync = merged_sync;
        out[first].access = merged_access;
        return true;
    }
    if *len >= MAX_FG_NODE_ACCESSES {
        return false;
    }
    out[*len] = acc;
    *len += 1;
    true
}

/// Resolves a non-staged / slow-path [`View`] to its alias-sound host `res_id` (with optional
/// `heapfeed` sub-range) and appends it into `out`. Returns `false` to fail closed.
#[allow(clippy::too_many_arguments)]
fn resolve_fg_view(
    view: &View,
    is_write: bool,
    writes_buffers: bool,
    writes_images: bool,
    fed_id_info: Option<(u64, u64, u64)>,
    handed_uploads: &[UploadBlock],
    finds: &mut FindAnswers,
    out: &mut [pegasus_framegraph::dag::FgResAccess; MAX_FG_NODE_ACCESSES],
    len: &mut usize,
) -> bool {
    use pegasus_framegraph::dag::FgResAccess;
    use pegasus_framegraph::hazard::{access as fg_a, sync as fg_s};

    match view {
        View::Sampler(_) | View::ConsoleSampler(_) => true,
        View::Shader(0, _) | View::Unordered(0, 0, _) => true,
        View::Constant(addr, size) => {
            if *addr == 0 || *size == 0 || shadow::in_null_page(*addr) {
                return true;
            }
            if handed_uploads.iter().any(|b| b.holds(*addr)) {
                return true;
            }
            let bytes = u64::from(*size);
            if let Some((fed_id, fed_lo, fed_size)) = fed_id_info
                && *addr >= fed_lo
                && addr.saturating_add(bytes) <= fed_lo.saturating_add(fed_size)
            {
                return push_fg_access(
                    out,
                    len,
                    FgResAccess::buffer_range(
                        fed_id,
                        *addr - fed_lo,
                        bytes,
                        false,
                        fg_s::COMPUTE_SHADING,
                        fg_a::CONSTANT_BUFFER | fg_a::SHADER_RESOURCE,
                    ),
                );
            }
            if let Some(copy) = finds.find_ref(*addr, bytes.max(1), Seeker::Constants) {
                if copy.pool_placed() {
                    return false;
                }
                let res_id = copy.buffer.as_raw() as u64;
                let (off, span) = if copy.fed() {
                    (copy.offset(*addr), bytes)
                } else {
                    (0, 0)
                };
                return push_fg_access(
                    out,
                    len,
                    FgResAccess::buffer_range(
                        res_id,
                        off,
                        span,
                        false,
                        fg_s::COMPUTE_SHADING,
                        fg_a::CONSTANT_BUFFER | fg_a::SHADER_RESOURCE,
                    ),
                );
            }
            // CPU scratch constant copy from title memory has no in-stream GPU producer.
            true
        }
        View::Shader(..) | View::Unordered(..) | View::Placed(..) => {
            if crate::descriptor::structure_address(view).is_some() {
                return false;
            }
            if let View::Unordered(_, counter, _) = view
                && *counter != 0
            {
                return false;
            }
            let view_uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
            if crate::descriptor::host::is_texture_view(view) {
                let effective_write = (is_write || view_uav) && writes_images;
                let Some(tiu) = crate::descriptor::host::texture_use(view) else {
                    return !effective_write;
                };
                if tiu.host_objects.shares_with.is_some() || tiu.host_objects.colour_twin.is_some()
                {
                    return false;
                }
                let Some(hc) = &tiu.host_objects.host_copy else {
                    return !effective_write;
                };
                if hc.pool_placed() {
                    return false;
                }
                let res_id = hc.texture.as_raw() as u64;
                let access_mask = if effective_write {
                    fg_a::UNORDERED_ACCESS
                } else {
                    fg_a::SHADER_RESOURCE
                };
                push_fg_access(
                    out,
                    len,
                    FgResAccess::buffer(
                        res_id,
                        effective_write,
                        fg_s::COMPUTE_SHADING,
                        access_mask,
                    ),
                )
            } else {
                let effective_write = (is_write || view_uav) && writes_buffers;
                let Some((found, title_at, title_len)) = crate::descriptor::host::buffer_copy(view)
                else {
                    return !effective_write;
                };
                if found.pool_placed() {
                    return false;
                }
                let res_id = found.buffer.as_raw() as u64;
                let (off, span) = if found.fed() && title_len > 0 {
                    (found.offset(title_at), title_len)
                } else {
                    (0, 0)
                };
                let access_mask = if effective_write {
                    fg_a::UNORDERED_ACCESS
                } else {
                    fg_a::SHADER_RESOURCE
                };
                push_fg_access(
                    out,
                    len,
                    FgResAccess::buffer_range(
                        res_id,
                        off,
                        span,
                        effective_write,
                        fg_s::COMPUTE_SHADING,
                        access_mask,
                    ),
                )
            }
        }
    }
}

/// Records Phase 3/3C `OpaqueWriteFence`, opaque-read, semantic `FgPassTag`, and (for compute
/// dispatches when `PEGASUS_FG_DAG_WAVE_PACK` is ON) exact alias-sound per-dispatch SRV/UAV/CBV
/// resource accesses onto `list`'s captured `CmdStream`.
#[inline]
fn note_framegraph_bind(
    state: &mut State,
    list: &HostList,
    pipeline: &HostPipeline,
    compute: bool,
) {
    if compute && pegasus_framegraph::dag_wave_pack_enabled() {
        note_framegraph_bind_wave_pack(state, list, pipeline);
        return;
    }

    if crate::perf_flags::opt_fast_indirect() {
        let key = (list.id(), pipeline.pso.as_raw() as usize);
        if compute && state.last_fg_compute_bind == key {
            return;
        }
        let haz = pipeline.fg_static_hazards;
        list.coalesce.note_fg_bind_with_accesses(
            haz.tag,
            haz.hard_opaque_write,
            haz.dag_opaque_write,
            haz.has_writes,
            haz.reads_opaque,
            false,
            &[],
        );
        if compute {
            state.last_fg_compute_bind = key;
        }
        return;
    }

    // Legacy fallback when `PEGASUS_FAST_INDIRECT=0`.
    let haz = crate::pipeline::host::FgPipelineStaticHazards::from_stages(&pipeline.stages);
    list.coalesce.note_fg_bind_with_accesses(
        haz.tag,
        haz.hard_opaque_write,
        haz.dag_opaque_write,
        haz.has_writes,
        haz.reads_opaque,
        false,
        &[],
    );
}

/// Cold out-of-line Phase 3C compute hazard extractor (`PEGASUS_FG_DAG_WAVE_PACK=1`).
///
/// Kept `#[inline(never)]` so `State::bind` keeps a minimal stack frame and tight i-cache
/// footprint across all graphics draws, and uses a reusable thread-local scratch array plus an
/// early-out pre-scan so opaque/override compute pipelines skip descriptor walks completely.
#[inline(never)]
fn note_framegraph_bind_wave_pack(state: &mut State, list: &HostList, pipeline: &HostPipeline) {
    use pegasus_framegraph::dag::FgResAccess;
    use pegasus_framegraph::hazard::{access as fg_a, sync as fg_s};

    thread_local! {
        static FG_ACCESS_SCRATCH: std::cell::RefCell<[FgResAccess; MAX_FG_NODE_ACCESSES]> =
            const { std::cell::RefCell::new([FgResAccess::buffer(0, false, 0, 0); MAX_FG_NODE_ACCESSES]) };
    }

    let haz = if crate::perf_flags::opt_fast_indirect() {
        pipeline.fg_static_hazards
    } else {
        crate::pipeline::host::FgPipelineStaticHazards::from_stages(&pipeline.stages)
    };
    let tag = haz.tag;
    let hard_opaque_write = haz.hard_opaque_write;
    let mut dag_opaque_write = haz.dag_opaque_write;
    let mut reads_opaque = haz.reads_opaque;
    let mut accesses_complete = !(dag_opaque_write || reads_opaque);
    let any_stage_writes = haz.has_writes;

    if !accesses_complete {
        let key = (list.id(), pipeline.pso.as_raw() as usize);
        if crate::perf_flags::opt_fast_indirect() && state.last_fg_compute_bind == key {
            return;
        }
        list.coalesce.note_fg_bind_with_accesses(
            tag,
            hard_opaque_write,
            dag_opaque_write,
            any_stage_writes,
            reads_opaque,
            false,
            &[],
        );
        state.last_fg_compute_bind = key;
        return;
    }
    state.last_fg_compute_bind = (0, 0);

    let State {
        heaps,
        compute: compute_roots,
        tables,
        staged_hold,
        finds,
        root_uav_slots,
        handed_uploads,
        ..
    } = state;

    let title_heap_ptr = heaps[0];
    let view_heap = (title_heap_ptr != 0).then(|| crate::descriptor::heap(title_heap_ptr as This));
    let heap_id = view_heap.map_or(0, |h| std::ptr::from_ref(h) as usize);
    let staged_active = heap_id != 0
        && staged_hold.number() != 0
        && tables.staged_in.0 == heap_id
        && tables.staged_in.1;
    let fed_id_info = crate::heapfeed::fed_buffer_id();
    let roots: &[Root] = compute_roots.as_slice();

    FG_ACCESS_SCRATCH.with_borrow_mut(|accesses_buf| {
        let accesses: &mut [FgResAccess; MAX_FG_NODE_ACCESSES] = accesses_buf;
        let mut access_len = 0usize;

        for stage in &pipeline.stages {
            let code = stage.translated();
            let stage_writes_any = code.writes || code.writes_images;

            let mut stage_ok = !(stage_writes_any
                && stage.bind_plan.table_plans.is_empty()
                && stage.root_uavs.is_empty());

            // 1. Enumerate every bound view table's entries from the already-built `TableList`
            //    (covering fixed entries, root-picked entries, promoted `space2` entries, and
            //    dynamic arrays with zero extra global mutexes on the staged fast path).
            if !stage.bind_plan.tables_by_list {
                if stage
                    .bind_plan
                    .table_entries
                    .iter()
                    .any(|u| u.kind != ResourceType::Sampler)
                {
                    stage_ok = false;
                }
            } else if !stage.bind_plan.table_plans.is_empty() {
                let Some((heap, host)) = view_heap.and_then(|h| Some((h, h.host()?))) else {
                    accesses_complete = false;
                    if stage_writes_any {
                        dag_opaque_write = true;
                    } else {
                        reads_opaque = true;
                    }
                    continue;
                };
                let null_slot = host.null_slot();
                for tp in &stage.bind_plan.table_plans {
                    if !stage_ok {
                        break;
                    }
                    let Some(&Root::Table(table)) = roots.get(usize::from(tp.table_slot)) else {
                        continue;
                    };
                    if heap.index(table).is_none() {
                        // Sampler table: zero GPU memory read/write hazards.
                        continue;
                    }
                    let described = match tables.roots[1].get(usize::from(tp.table_slot)) {
                        Some(root) if root.table == table => root.described,
                        _ => crate::tablefill::TableSource::Unknown,
                    };
                    let tl_opt = match described {
                        crate::tablefill::TableSource::Filled(_) => tables.roots[1]
                            .get(usize::from(tp.table_slot))
                            .map(|r| &*r.list),
                        crate::tablefill::TableSource::Global(i) => {
                            tables.persistent.get(&i).map(|l| &**l)
                        }
                        crate::tablefill::TableSource::Unknown => None,
                    };
                    let Some(tl) = tl_opt.filter(|l| l.made) else {
                        stage_ok = false;
                        break;
                    };
                    let in_heap = u32::try_from(heap.past_end().saturating_sub(table).div_ceil(32))
                        .unwrap_or(u32::MAX);
                    // AegisDAG 2.0: when this compute shader statically indexes its table
                    // (`!all_slot_only && root_picked.is_empty()`), walk ONLY the slots the
                    // shader actually reads/writes instead of polluting the footprint with
                    // 50-200 unrelated descriptors in a shared frame table.
                    let filter_shader_slots = !tp.all_slot_only && tp.root_picked.is_empty();
                    for (ix, &e) in tl.entries.iter().enumerate() {
                        let pos = super::tables::mark::slot(e);
                        if filter_shader_slots {
                            let named = tp
                                .entry_kinds
                                .get(pos as usize)
                                .is_some_and(Option::is_some);
                            if !named && tp.half_entries.binary_search(&pos).is_err() {
                                continue;
                            }
                        }
                        let word = tl.words.get(pos as usize).copied().unwrap_or(null_slot);
                        if word == null_slot
                            || super::tables::mark::kind(e) == super::tables::WordKind::NullOwn
                        {
                            continue;
                        }
                        let class = super::tables::mark::class(e);
                        let raw_opt = if tl.layout != 0 && super::tables::mark::recorded(e) {
                            tl.records.get(ix).copied()
                        } else if pos < in_heap {
                            Some(crate::descriptor::read_record::<8>(
                                table + 32 * u64::from(pos),
                            ))
                        } else {
                            None
                        };

                        // Fast path A: fed-heap byte place (`BYTES_IN_HEAP`) or constant place
                        // (`CONSTANTS_IN_HEAP`) — canonical `FED_COPY.buffer` + exact sub-range.
                        if word & emit::BYTES_IN_HEAP != 0 {
                            let Some((fed_id, fed_lo, fed_size)) = fed_id_info else {
                                stage_ok = false;
                                break;
                            };
                            let is_write = class == ResourceType::Uav && code.writes;
                            let (off, span) = raw_opt
                                .and_then(crate::descriptor::record_from_words)
                                .and_then(|rec| crate::descriptor::stage::fed_bytes_of(&rec))
                                .filter(|&(addr, bytes)| {
                                    bytes > 0
                                        && addr >= fed_lo
                                        && addr.saturating_add(u64::from(bytes))
                                            <= fed_lo.saturating_add(fed_size)
                                })
                                .map_or((0, 0), |(addr, bytes)| (addr - fed_lo, u64::from(bytes)));
                            let access_mask = if is_write {
                                fg_a::UNORDERED_ACCESS
                            } else {
                                fg_a::SHADER_RESOURCE
                            };
                            if !push_fg_access(
                                accesses,
                                &mut access_len,
                                FgResAccess::buffer_range(
                                    fed_id,
                                    off,
                                    span,
                                    is_write,
                                    fg_s::COMPUTE_SHADING,
                                    access_mask,
                                ),
                            ) {
                                stage_ok = false;
                                break;
                            }
                            continue;
                        }
                        if word & emit::CONSTANTS_IN_HEAP != 0 {
                            let Some((fed_id, fed_lo, fed_size)) = fed_id_info else {
                                stage_ok = false;
                                break;
                            };
                            let (off, span) = raw_opt
                                .and_then(crate::descriptor::view_from_words)
                                .and_then(|v| match v {
                                    View::Constant(addr, size)
                                        if size > 0
                                            && addr >= fed_lo
                                            && addr.saturating_add(u64::from(size))
                                                <= fed_lo.saturating_add(fed_size) =>
                                    {
                                        Some((addr - fed_lo, u64::from(size)))
                                    }
                                    _ => None,
                                })
                                .unwrap_or((0, 0));
                            if !push_fg_access(
                                accesses,
                                &mut access_len,
                                FgResAccess::buffer_range(
                                    fed_id,
                                    off,
                                    span,
                                    false,
                                    fg_s::COMPUTE_SHADING,
                                    fg_a::CONSTANT_BUFFER | fg_a::SHADER_RESOURCE,
                                ),
                            ) {
                                stage_ok = false;
                                break;
                            }
                            continue;
                        }

                        let Some(raw) = raw_opt else {
                            if class == ResourceType::Uav && stage_writes_any {
                                stage_ok = false;
                                break;
                            }
                            continue;
                        };

                        // Fast path B: lock-free staged view (`stage::find`) -> `TakenSlot::answer()`
                        // or `TakenSlot::texture()` (zero global locks, zero COM refcounting).
                        if class != ResourceType::Cbv
                            && staged_active
                            && let Some(rec) = crate::descriptor::record_from_words(raw)
                            && let Some(taken) = crate::descriptor::stage::find(&rec, staged_hold)
                        {
                            let shown = taken.shown_view();
                            if crate::descriptor::structure_address(shown).is_some() {
                                stage_ok = false;
                                break;
                            }
                            if let View::Unordered(_, counter, _) = shown
                                && *counter != 0
                            {
                                stage_ok = false;
                                break;
                            }
                            let view_uav =
                                matches!(shown, View::Unordered(..) | View::Placed(true, ..));
                            if let Some(((copy, title_at, title_len), _, _)) = taken.answer() {
                                if copy.pool_placed() {
                                    stage_ok = false;
                                    break;
                                }
                                let is_write =
                                    (class == ResourceType::Uav || view_uav) && code.writes;
                                let res_id = copy.buffer.as_raw() as u64;
                                let (off, span) = if copy.fed() && title_len > 0 {
                                    (copy.offset(title_at), title_len)
                                } else {
                                    (0, 0)
                                };
                                let access_mask = if is_write {
                                    fg_a::UNORDERED_ACCESS
                                } else {
                                    fg_a::SHADER_RESOURCE
                                };
                                if !push_fg_access(
                                    accesses,
                                    &mut access_len,
                                    FgResAccess::buffer_range(
                                        res_id,
                                        off,
                                        span,
                                        is_write,
                                        fg_s::COMPUTE_SHADING,
                                        access_mask,
                                    ),
                                ) {
                                    stage_ok = false;
                                    break;
                                }
                                continue;
                            }
                            if let Some(tiu) = taken.texture() {
                                if tiu.host_objects.shares_with.is_some()
                                    || tiu.host_objects.colour_twin.is_some()
                                {
                                    stage_ok = false;
                                    break;
                                }
                                let is_write =
                                    (class == ResourceType::Uav || view_uav) && code.writes_images;
                                let Some(hc) = &tiu.host_objects.host_copy else {
                                    if is_write {
                                        stage_ok = false;
                                        break;
                                    }
                                    continue;
                                };
                                if hc.pool_placed() {
                                    stage_ok = false;
                                    break;
                                }
                                let res_id = hc.texture.as_raw() as u64;
                                let access_mask = if is_write {
                                    fg_a::UNORDERED_ACCESS
                                } else {
                                    fg_a::SHADER_RESOURCE
                                };
                                if !push_fg_access(
                                    accesses,
                                    &mut access_len,
                                    FgResAccess::buffer(
                                        res_id,
                                        is_write,
                                        fg_s::COMPUTE_SHADING,
                                        access_mask,
                                    ),
                                ) {
                                    stage_ok = false;
                                    break;
                                }
                                continue;
                            }
                            // Staged view without cached answer/texture (e.g. twinned depth texture
                            // or null view): resolve via `shown` directly.
                            if !resolve_fg_view(
                                shown,
                                class == ResourceType::Uav,
                                code.writes,
                                code.writes_images,
                                fed_id_info,
                                handed_uploads,
                                finds,
                                accesses,
                                &mut access_len,
                            ) {
                                stage_ok = false;
                                break;
                            }
                            continue;
                        }

                        // Slow path: non-byte-place CBVs, unstaged views, or single own-slot views.
                        let Some(view) = crate::descriptor::view_from_words(raw) else {
                            continue;
                        };
                        if !resolve_fg_view(
                            &view,
                            class == ResourceType::Uav,
                            code.writes,
                            code.writes_images,
                            fed_id_info,
                            handed_uploads,
                            finds,
                            accesses,
                            &mut access_len,
                        ) {
                            stage_ok = false;
                            break;
                        }
                    }
                }
            }

            // 2. Root UAVs (`stage.root_uavs`): already cached in `root_uav_slots` by `bind_write`.
            if stage_ok {
                for &(slot, _param) in &stage.root_uavs {
                    match WriteSlot::of(slot) {
                        WriteSlot::Positions | WriteSlot::Counters | WriteSlot::Faults => {
                            stage_ok = false;
                            break;
                        }
                        WriteSlot::Title => {
                            let Some(&Root::Address(addr, _)) = roots.get(usize::from(slot)) else {
                                continue;
                            };
                            if addr == 0 || shadow::in_null_page(addr) {
                                continue;
                            }
                            let key = (heap_id, addr, 0);
                            match root_uav_slots.get(&key) {
                                Some((_, Some(copy))) => {
                                    if copy.pool_placed() {
                                        stage_ok = false;
                                        break;
                                    }
                                    let res_id = copy.buffer.as_raw() as u64;
                                    // Root UAVs are sizeless (`addr..copy.end()`): whole-resource.
                                    if !push_fg_access(
                                        accesses,
                                        &mut access_len,
                                        FgResAccess::buffer(
                                            res_id,
                                            code.writes,
                                            fg_s::COMPUTE_SHADING,
                                            fg_a::UNORDERED_ACCESS,
                                        ),
                                    ) {
                                        stage_ok = false;
                                        break;
                                    }
                                }
                                _ => {
                                    if code.writes {
                                        stage_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 3. Root SRVs (`stage.root_srvs`): warmed in `finds` by `bind_read`.
            if stage_ok {
                for &(slot, _param) in &stage.root_srvs {
                    match ReadSlot::of(slot, true) {
                        ReadSlot::Tables | ReadSlot::Shifts => {}
                        ReadSlot::Memory | ReadSlot::Strides | ReadSlot::Structure(_) => {
                            stage_ok = false;
                            break;
                        }
                        ReadSlot::Title => {
                            let Some(&Root::Address(addr, _)) = roots.get(usize::from(slot)) else {
                                continue;
                            };
                            if addr == 0
                                || shadow::in_null_page(addr)
                                || handed_uploads.iter().any(|b| b.holds(addr))
                            {
                                continue;
                            }
                            if let Some(copy) = finds.find_ref(addr, 1, Seeker::RootShaderView) {
                                if copy.pool_placed() {
                                    stage_ok = false;
                                    break;
                                }
                                let res_id = copy.buffer.as_raw() as u64;
                                if !push_fg_access(
                                    accesses,
                                    &mut access_len,
                                    FgResAccess::buffer(
                                        res_id,
                                        false,
                                        fg_s::COMPUTE_SHADING,
                                        fg_a::SHADER_RESOURCE,
                                    ),
                                ) {
                                    stage_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // 4. Root CBVs (`stage.root_cbvs`): warmed in `finds` / `heapfeed` by `bind_title_cbv`.
            if stage_ok {
                for &(slot, _param) in &stage.root_cbvs {
                    let Some(&Root::Address(addr, size)) = roots.get(usize::from(slot)) else {
                        continue;
                    };
                    if addr == 0
                        || shadow::in_null_page(addr)
                        || handed_uploads.iter().any(|b| b.holds(addr))
                    {
                        continue;
                    }
                    if let Some((fed_id, fed_lo, fed_size)) = fed_id_info
                        && addr >= fed_lo
                        && addr.saturating_add(size.max(1)) <= fed_lo.saturating_add(fed_size)
                    {
                        let (off, span) = if size > 0 {
                            (addr - fed_lo, size)
                        } else {
                            (0, 0)
                        };
                        if !push_fg_access(
                            accesses,
                            &mut access_len,
                            FgResAccess::buffer_range(
                                fed_id,
                                off,
                                span,
                                false,
                                fg_s::COMPUTE_SHADING,
                                fg_a::CONSTANT_BUFFER | fg_a::SHADER_RESOURCE,
                            ),
                        ) {
                            stage_ok = false;
                            break;
                        }
                        continue;
                    }
                    if let Some(copy) = finds.find_ref(addr, size.max(1), Seeker::RootConstantView)
                    {
                        if copy.pool_placed() {
                            stage_ok = false;
                            break;
                        }
                        let res_id = copy.buffer.as_raw() as u64;
                        if !push_fg_access(
                            accesses,
                            &mut access_len,
                            FgResAccess::buffer(
                                res_id,
                                false,
                                fg_s::COMPUTE_SHADING,
                                fg_a::CONSTANT_BUFFER | fg_a::SHADER_RESOURCE,
                            ),
                        ) {
                            stage_ok = false;
                            break;
                        }
                    }
                }
            }

            if !stage_ok {
                accesses_complete = false;
                if stage_writes_any {
                    dag_opaque_write = true;
                } else {
                    reads_opaque = true;
                }
            }
        }

        list.coalesce.note_fg_bind_with_accesses(
            tag,
            hard_opaque_write,
            dag_opaque_write,
            any_stage_writes,
            reads_opaque,
            accesses_complete && !dag_opaque_write && !reads_opaque,
            if accesses_complete && !dag_opaque_write {
                &accesses[..access_len]
            } else {
                &[]
            },
        );
    });
}

impl State {
    /// Binds `pipeline` on `list` with the compute or the graphics roots.
    /// False: the draw or dispatch must be dropped.
    pub(crate) fn bind(&mut self, list: &HostList, pipeline: &HostPipeline, compute: bool) -> bool {
        let _zone = pegasus_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // A pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left state of its own on the list.
        let state_left = list.take_plane_pass_state_left();
        if state_left {
            self.forget_host_state(list);
        }
        let by_pipeline = compute || cardzones::draws_by_pipeline();
        if by_pipeline {
            cardzones::mark(list, pipeline.pso.as_raw() as u64, || {
                cardzones::pipeline(pipeline)
            });
        } else {
            cardzones::mark(list, self.targets.zone | 2, || self.targets_name());
        }
        if crate::diag_snapshot::is_recording() {
            self.record_forensic_bind(list, pipeline, compute);
        }
        if CAST_DIRTY.replace(false) {
            CAST_USE.with_borrow_mut(|cast| cast.restart());
        }
        #[cfg(feature = "diagnostics")]
        self.watch_picks(pipeline, compute);
        if pipeline.has_promoted {
            if !self.bind_promoted(list, pipeline, compute) {
                return false;
            }
        } else {
            self.bind_host_objects(list, pipeline, compute);
            for stage in &pipeline.stages {
                if !self.bind_stage(list, stage, compute) {
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|cast| cast.read_and_written) {
            crate::formatviews::both_ways(&pipeline.name);
        }
        // Graphics draws never read `CmdStream::fg_*` metadata, and `is_auto_async_compute_eligible`
        // already excludes any stream containing graphics commands (`has_graphics`). Under
        // `PEGASUS_FAST_INDIRECT=1`, skip the per-draw stream mutex lock on graphics binds completely.
        if (compute || !crate::perf_flags::opt_fast_indirect())
            && (pegasus_framegraph::dag_enabled() || pegasus_framegraph::auto_async_enabled())
            && list.coalesce.is_stream_capturing()
        {
            note_framegraph_bind(self, list, pipeline, compute);
        }
        true
    }

    /// Reads the raw 32-byte title descriptor record at `binding`'s table slot
    /// without decoding `View`, verifying it lies inside `title_heap`.
    #[inline]
    fn read_promoted_raw(
        &self,
        binding: &PromotedBinding,
        compute: bool,
        title_heap: &crate::descriptor::Heap,
    ) -> Option<[u32; 8]> {
        let slot = usize::from(binding.table_slot);
        let &Root::Table(table_addr) = self.roots_ref(compute).get(slot)? else {
            return None;
        };
        if table_addr == 0 {
            return None;
        }
        let handle = table_addr.checked_add(4 * u64::from(binding.table_dword))?;
        title_heap.index(handle)?;
        // A transient table (`TableSource::Filled`) is filled whole by this thread right
        // before bind and never written afterwards (`tablefill.rs`), so one plain unaligned
        // load suffices without seqlock stripe checks (matching `draw/tables/build.rs`).
        if super::bind_opt_enabled()
            && self.tables.roots[usize::from(compute)]
                .get(slot)
                .is_some_and(|r| {
                    r.table == table_addr
                        && matches!(r.described, crate::tablefill::TableSource::Filled(_))
                })
        {
            // SAFETY: `title_heap.index(handle)` verified the 32-byte slot lies inside `title_heap`.
            return Some(unsafe { (handle as *const [u32; 8]).read_unaligned() });
        }
        Some(crate::descriptor::read_record::<8>(handle))
    }

    /// Resolves a promoted `space2` CBV (`is_raw_srv = false`) or Direct Iron
    /// `RawCbvSrv` (`is_raw_srv = true`) through the per-list cache, avoiding
    /// duplicate `scratch_view`/`defer_fill` copies, global locks, and COM
    /// `AddRef`/`Release` across draws sharing a constant buffer.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve_promoted_cbv(
        &mut self,
        list: &HostList,
        addr: u64,
        size: u32,
        min_bytes: u32,
        cur_cbv_epoch: (u64, u64, u64, u64),
        allow_card_copy: bool,
        is_raw_srv: bool,
    ) -> Result<(u64, u32), &'static str> {
        if addr == 0 || size == 0 {
            if is_raw_srv {
                super::tables::note_raw_srv_zero_null();
            }
            return super::tables::promoted_zero_cbv_va(min_bytes).ok_or("root_zero_cbv");
        }
        if self.promoted_cbv_epoch != cur_cbv_epoch {
            self.promoted_cbvs.clear();
            self.promoted_cbv_fast_len = 0;
            self.promoted_cbv_fast_cursor = 0;
            self.promoted_cbv_epoch = cur_cbv_epoch;
        }
        // When `size >= min_bytes`, a `RawCbvSrv` zero-copy bind depends only on `(addr, size)`
        // (not per-shader `min_bytes`), allowing shaders with different static CBV bounds sharing
        // the same frame/view constant buffer to hit the per-list cache without re-refreshing.
        let key_min = if is_raw_srv && size >= min_bytes {
            0
        } else {
            min_bytes
        };
        let key = (addr, size, key_min, is_raw_srv);
        // Inline 4-slot zero-hash fast probe before `FastMap::get` (identical epoch invalidation).
        let fast_len = usize::from(self.promoted_cbv_fast_len);
        for &(k, val) in &self.promoted_cbv_fast[..fast_len] {
            if k == key {
                if is_raw_srv {
                    super::tables::note_raw_srv_cache_hit();
                }
                return Ok(val);
            }
        }
        if let Some(&cached) = self.promoted_cbvs.get(&key) {
            let slot = usize::from(self.promoted_cbv_fast_cursor) & 3;
            self.promoted_cbv_fast[slot] = (key, cached);
            self.promoted_cbv_fast_cursor = self.promoted_cbv_fast_cursor.wrapping_add(1);
            if self.promoted_cbv_fast_len < 4 {
                self.promoted_cbv_fast_len += 1;
            }
            if is_raw_srv {
                super::tables::note_raw_srv_cache_hit();
            }
            return Ok(cached);
        }
        let fetched = if is_raw_srv {
            super::tables::promoted_raw_cbv_srv_source(
                list,
                &mut self.finds,
                addr,
                size,
                min_bytes,
                allow_card_copy,
            )
        } else {
            super::tables::promoted_cbv_source(
                list,
                &mut self.finds,
                addr,
                size,
                min_bytes,
                allow_card_copy,
            )
        };
        match fetched {
            super::tables::PromotedCbvFetch::Ready(res, gpu_va, size_bytes) => {
                self.alive.push(KeptAlive(res));
                self.promoted_cbvs.insert(key, (gpu_va, size_bytes));
                let slot = usize::from(self.promoted_cbv_fast_cursor) & 3;
                self.promoted_cbv_fast[slot] = (key, (gpu_va, size_bytes));
                self.promoted_cbv_fast_cursor = self.promoted_cbv_fast_cursor.wrapping_add(1);
                if self.promoted_cbv_fast_len < 4 {
                    self.promoted_cbv_fast_len += 1;
                }
                Ok((gpu_va, size_bytes))
            }
            super::tables::PromotedCbvFetch::ReadyStatic(gpu_va, size_bytes) => {
                self.promoted_cbvs.insert(key, (gpu_va, size_bytes));
                let slot = usize::from(self.promoted_cbv_fast_cursor) & 3;
                self.promoted_cbv_fast[slot] = (key, (gpu_va, size_bytes));
                self.promoted_cbv_fast_cursor = self.promoted_cbv_fast_cursor.wrapping_add(1);
                if self.promoted_cbv_fast_len < 4 {
                    self.promoted_cbv_fast_len += 1;
                }
                Ok((gpu_va, size_bytes))
            }
            super::tables::PromotedCbvFetch::DeferredCardCopy => Err(MEGA_CARD_COPY_DEFERRED),
            super::tables::PromotedCbvFetch::Unavailable => {
                if is_raw_srv {
                    super::tables::note_raw_srv_fallback();
                }
                Err(if is_raw_srv {
                    "root_raw_cbv_srv_source"
                } else {
                    "root_cbv_source"
                })
            }
        }
    }

    /// Resolves and stages one stage's Tier-2 compact `space2` descriptor table.
    ///
    /// Fast path hashes raw 32-byte title descriptor records first so cache hits
    /// skip `view_from_words`, `host_resource` locks, `GetDesc`, `promoted_cbv_source`,
    /// `Create*View`, and (when `readable_epoch` matches) `make_readable` with zero
    /// heap allocations.
    #[allow(clippy::too_many_arguments)]
    fn stage_promoted_table(
        &mut self,
        list: &HostList,
        code: &crate::pipeline::Translated,
        plan: &PromotedTablePlan,
        compute: bool,
        title_heap_ptr: usize,
        title_heap: &crate::descriptor::Heap,
        host_heap: &crate::descriptor::host::HostHeap,
        cur_cbv_epoch: (u64, u64, u64, u64),
        refresh_epoch: (u64, u64),
        tex_turns: u64,
        moved: u64,
        staged_runs: &mut Vec<(usize, u32, u32)>,
        staged_inserts: &mut Vec<((usize, u64, u128), CachedPromotedTable)>,
        staged_resolved: &mut Vec<ResolvedCompactEntry>,
        staged_slots_added: &mut u32,
        allow_card_copy: bool,
    ) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE, &'static str> {
        let entry_count = plan.entries.len();
        if entry_count > MAX_COMPACT_TABLE_ENTRIES {
            return Err("table_too_large");
        }
        let mut raw_words: [Option<[u32; 8]>; MAX_COMPACT_TABLE_ENTRIES] =
            [None; MAX_COMPACT_TABLE_ENTRIES];
        for (dst, binding) in raw_words[..entry_count].iter_mut().zip(&plan.entries) {
            *dst = self.read_promoted_raw(binding, compute, title_heap);
        }
        let fp = raw_table_fingerprint(
            list.id(),
            refresh_epoch,
            moved,
            self.cuts,
            &raw_words[..entry_count],
        );
        let cache_key = (title_heap_ptr, plan.sig_hash, fp);
        let cur_readable_epoch = (
            list.id(),
            refresh_epoch.0,
            refresh_epoch.1,
            tex_turns,
            self.cuts,
            code.writes,
        );

        // Fast path 1: already committed in `self.promoted_tables`.
        if let Some(entry) = self.promoted_tables.get_mut(&cache_key) {
            return match entry {
                CachedPromotedTable::Fallback(why) => Err(*why),
                CachedPromotedTable::Ready {
                    gpu_handle,
                    first_slot,
                    readable_epoch,
                    tex_reads,
                } => {
                    #[cfg(feature = "diagnostics")]
                    if crate::shows::stale_any() {
                        let slots: Vec<u32> =
                            (*first_slot..*first_slot + entry_count as u32).collect();
                        crate::shows::listed(
                            &slots,
                            |slot| host_heap.cpu(slot).ptr,
                            || super::report::program_of(self.pipeline, code),
                        );
                    }
                    let _ = first_slot;
                    if !tex_reads.is_empty() && *readable_epoch != Some(cur_readable_epoch) {
                        let reusable = replay_promoted_tex_reads(list, tex_reads);
                        *readable_epoch = reusable.then_some(cur_readable_epoch);
                    }
                    Ok(*gpu_handle)
                }
            };
        }

        // Fast path 2: just built by an earlier stage of this same bind.
        if let Some((_, entry)) = staged_inserts.iter_mut().find(|(k, _)| *k == cache_key) {
            return match entry {
                CachedPromotedTable::Fallback(why) => Err(*why),
                CachedPromotedTable::Ready {
                    gpu_handle,
                    readable_epoch,
                    tex_reads,
                    ..
                } => {
                    if !tex_reads.is_empty() && *readable_epoch != Some(cur_readable_epoch) {
                        let reusable = replay_promoted_tex_reads(list, tex_reads);
                        *readable_epoch = reusable.then_some(cur_readable_epoch);
                    }
                    Ok(*gpu_handle)
                }
            };
        }

        // Cold path (cache miss): decode, validate, allocate dynamic slots, populate views.
        let stage_writes = code.writes;
        staged_resolved.clear();
        let mut table_tex_reads = Vec::new();
        for (raw, binding) in raw_words[..entry_count].iter().zip(&plan.entries) {
            let decoded = raw.and_then(crate::descriptor::view_from_words);
            let Some(view) = decoded else {
                match binding.kind {
                    PromotedKind::Cbv | PromotedKind::RawCbvSrv => {
                        let (gpu_va, size_bytes) =
                            super::tables::promoted_zero_cbv_va(binding.cbv_bytes)
                                .ok_or("table_zero_cbv")?;
                        staged_resolved.push(ResolvedCompactEntry::Cbv { gpu_va, size_bytes });
                    }
                    PromotedKind::Srv | PromotedKind::Uav => {
                        staged_resolved.push(ResolvedCompactEntry::Null {
                            kind: binding.kind,
                            dxil_shape: binding.dxil_shape,
                        });
                    }
                }
                continue;
            };
            match binding.kind {
                PromotedKind::Cbv | PromotedKind::RawCbvSrv => {
                    let View::Constant(addr, size) = view else {
                        self.promoted_tables.insert(
                            cache_key,
                            CachedPromotedTable::Fallback("table_cbv_kind_mismatch"),
                        );
                        return Err("table_cbv_kind_mismatch");
                    };
                    let (gpu_va, size_bytes) = match self.resolve_promoted_cbv(
                        list,
                        addr,
                        size,
                        binding.cbv_bytes,
                        cur_cbv_epoch,
                        allow_card_copy,
                        false,
                    ) {
                        Ok(pair) => pair,
                        Err(MEGA_CARD_COPY_DEFERRED) => return Err(MEGA_CARD_COPY_DEFERRED),
                        Err(_) => return Err("table_cbv_source"),
                    };
                    staged_resolved.push(ResolvedCompactEntry::Cbv { gpu_va, size_bytes });
                }
                PromotedKind::Srv | PromotedKind::Uav => {
                    let is_uav = binding.kind == PromotedKind::Uav;
                    match crate::descriptor::host::classify_promoted_texture(
                        &view,
                        is_uav,
                        binding.dxil_shape,
                    ) {
                        crate::descriptor::host::PromotedTextureCheck::Null => {
                            staged_resolved.push(ResolvedCompactEntry::Null {
                                kind: binding.kind,
                                dxil_shape: binding.dxil_shape,
                            });
                        }
                        crate::descriptor::host::PromotedTextureCheck::Incompatible => {
                            self.promoted_tables.insert(
                                cache_key,
                                CachedPromotedTable::Fallback("table_tex_incompatible"),
                            );
                            return Err("table_tex_incompatible");
                        }
                        crate::descriptor::host::PromotedTextureCheck::Compatible => {
                            let class = if is_uav {
                                ResourceType::Uav
                            } else {
                                ResourceType::Srv
                            };
                            table_tex_reads.push((stage_writes, class, view.clone()));
                            staged_resolved.push(ResolvedCompactEntry::Texture { view });
                        }
                    }
                }
            }
        }

        let need = entry_count as u32;
        if host_heap.dynamic_free() < PROMOTED_RING_HEADROOM.saturating_add(need)
            || self
                .promoted_slots_used
                .saturating_add(*staged_slots_added)
                .saturating_add(need)
                > PROMOTED_PER_LIST_CAP
        {
            return Err("table_ring_pressure");
        }
        let first_slot = host_heap.dynamic(need).ok_or("table_ring_alloc")?;
        // Record immediately so any failure below releases the full dynamic run.
        staged_runs.push((title_heap_ptr, first_slot, need));
        for (offset, (entry, binding)) in staged_resolved.drain(..).zip(&plan.entries).enumerate() {
            let slot = first_slot + offset as u32;
            match entry {
                ResolvedCompactEntry::Cbv { gpu_va, size_bytes } => {
                    host_heap.make_cbv(slot, gpu_va, size_bytes, None);
                }
                ResolvedCompactEntry::Texture { view } => {
                    if let Some(resource) = host_heap.make_held_strict(slot, &view) {
                        self.alive.push(KeptAlive(resource));
                    } else {
                        host_heap.make_null_promoted(slot, binding.kind, binding.dxil_shape);
                    }
                }
                ResolvedCompactEntry::Null { kind, dxil_shape } => {
                    host_heap.make_null_promoted(slot, kind, dxil_shape);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            let slots: Vec<u32> = (first_slot..first_slot + need).collect();
            crate::shows::listed(
                &slots,
                |slot| host_heap.cpu(slot).ptr,
                || super::report::program_of(self.pipeline, code),
            );
        }
        let gpu_handle = host_heap.gpu_handle(first_slot);
        staged_inserts.push((
            cache_key,
            CachedPromotedTable::Ready {
                gpu_handle,
                first_slot,
                readable_epoch: None,
                tex_reads: table_tex_reads,
            },
        ));
        *staged_slots_added = staged_slots_added.saturating_add(need);
        Ok(gpu_handle)
    }

    /// Validates, stages, and commits all Compiler 3.0 promoted `space2` Tier-1
    /// Root CBVs and Tier-2 compact descriptor tables for `pipeline`. On any
    /// failure, releases uncommitted dynamic runs and returns `Err(reason)`.
    fn stage_and_commit_promoted(
        &mut self,
        list: &HostList,
        pipeline: &HostPipeline,
        compute: bool,
        allow_card_copy: bool,
    ) -> Result<[StagedPromotedStage; MAX_PROMOTED_STAGES], &'static str> {
        let stage_count = pipeline.stages.len();
        if stage_count > MAX_PROMOTED_STAGES {
            return Err("too_many_stages");
        }

        let mut staged_stages = [StagedPromotedStage::default(); MAX_PROMOTED_STAGES];
        let title_heap_ptr = self.heaps[0];
        let refresh_epoch = list.refresh_epoch_key();
        let cur_cbv_epoch = (list.id(), refresh_epoch.0, refresh_epoch.1, self.cuts);

        // Fast path for Root-Only promoted pipelines (100% of Direct Iron graphics pipelines
        // and pure Tier-1 compute pipelines): skip host-heap lookup, texture-turn/move queries,
        // and Tier-2 staging scratch shuffling completely.
        let any_table = pipeline.stages.iter().any(|s| s.promoted_table.is_some());
        if !any_table {
            let title_heap =
                (title_heap_ptr != 0).then(|| crate::descriptor::heap(title_heap_ptr as This));
            for (stage_idx, stage) in pipeline.stages.iter().enumerate() {
                if stage.promoted_cbvs.is_empty() {
                    continue;
                }
                let Some(title_heap) = title_heap else {
                    return Err("no_view_heap");
                };
                if stage.promoted_cbvs.len() > emit::MAX_PROMOTED_ROOT_VIEWS {
                    return Err("too_many_root_cbvs");
                }
                let staged = &mut staged_stages[stage_idx];
                for &(binding, param) in &stage.promoted_cbvs {
                    let is_raw_srv = binding.kind == PromotedKind::RawCbvSrv;
                    let (gpu_va, _) = match self
                        .read_promoted_raw(&binding, compute, title_heap)
                        .and_then(crate::descriptor::view_from_words)
                    {
                        None => {
                            if is_raw_srv {
                                super::tables::note_raw_srv_zero_null();
                            }
                            super::tables::promoted_zero_cbv_va(binding.cbv_bytes)
                                .ok_or("root_zero_cbv")?
                        }
                        Some(View::Constant(addr, size)) => self.resolve_promoted_cbv(
                            list,
                            addr,
                            size,
                            binding.cbv_bytes,
                            cur_cbv_epoch,
                            allow_card_copy,
                            is_raw_srv,
                        )?,
                        Some(_) => {
                            if is_raw_srv {
                                super::tables::note_raw_srv_fallback();
                            }
                            return Err("root_cbv_kind_mismatch");
                        }
                    };
                    staged.cbvs[usize::from(staged.cbv_len)] = (param, gpu_va, is_raw_srv);
                    staged.cbv_len += 1;
                }
            }
            return Ok(staged_stages);
        }

        let mut staged_runs = std::mem::take(&mut self.scratch.promoted_runs);
        staged_runs.clear();
        let mut staged_inserts = std::mem::take(&mut self.scratch.promoted_inserts);
        staged_inserts.clear();
        let mut staged_resolved = std::mem::take(&mut self.scratch.promoted_resolved);
        staged_resolved.clear();
        let mut staged_slots_added = 0u32;
        let mut fallback_reason: Option<&'static str> = None;

        let heap_pair = (title_heap_ptr != 0)
            .then(|| {
                let h = crate::descriptor::heap(title_heap_ptr as This);
                h.host().map(|host| (h, host))
            })
            .flatten();

        let tex_turns = list.texture_write_turns();
        let moved = crate::descriptor::stage::move_count();

        // Phase 1: Validate and stage all promoted Tier-1 CBVs and Tier-2 compact tables.
        for (stage_idx, stage) in pipeline.stages.iter().enumerate() {
            let code = stage.translated();
            let staged = &mut staged_stages[stage_idx];
            if !stage.promoted_cbvs.is_empty() || stage.promoted_table.is_some() {
                if let Some((title_heap, host_heap)) = heap_pair {
                    if stage.promoted_cbvs.len() > emit::MAX_PROMOTED_ROOT_VIEWS {
                        fallback_reason = Some("too_many_root_cbvs");
                        break;
                    }
                    for &(binding, param) in &stage.promoted_cbvs {
                        let is_raw_srv = binding.kind == PromotedKind::RawCbvSrv;
                        let resolved = match self
                            .read_promoted_raw(&binding, compute, title_heap)
                            .and_then(crate::descriptor::view_from_words)
                        {
                            None => {
                                if is_raw_srv {
                                    super::tables::note_raw_srv_zero_null();
                                }
                                super::tables::promoted_zero_cbv_va(binding.cbv_bytes)
                                    .ok_or("root_zero_cbv")
                            }
                            Some(View::Constant(addr, size)) => self.resolve_promoted_cbv(
                                list,
                                addr,
                                size,
                                binding.cbv_bytes,
                                cur_cbv_epoch,
                                allow_card_copy,
                                is_raw_srv,
                            ),
                            Some(_) => {
                                if is_raw_srv {
                                    super::tables::note_raw_srv_fallback();
                                }
                                Err("root_cbv_kind_mismatch")
                            }
                        };
                        match resolved {
                            Ok((gpu_va, _)) => {
                                staged.cbvs[usize::from(staged.cbv_len)] =
                                    (param, gpu_va, is_raw_srv);
                                staged.cbv_len += 1;
                            }
                            Err(why) => {
                                fallback_reason = Some(why);
                                break;
                            }
                        }
                    }
                    if fallback_reason.is_none()
                        && let Some(plan) = stage.promoted_table.as_ref()
                    {
                        match self.stage_promoted_table(
                            list,
                            code,
                            plan,
                            compute,
                            title_heap_ptr,
                            title_heap,
                            host_heap,
                            cur_cbv_epoch,
                            refresh_epoch,
                            tex_turns,
                            moved,
                            &mut staged_runs,
                            &mut staged_inserts,
                            &mut staged_resolved,
                            &mut staged_slots_added,
                            allow_card_copy,
                        ) {
                            Ok(gpu_handle) => staged.table = Some((plan.param, gpu_handle)),
                            Err(why) => fallback_reason = Some(why),
                        }
                    }
                } else {
                    fallback_reason = Some("no_view_heap");
                }
            }
            if fallback_reason.is_some() {
                break;
            }
        }

        if let Some(why) = fallback_reason {
            for (heap, first, n) in staged_runs.drain(..) {
                crate::descriptor::release_dynamic(heap, first, n);
            }
            staged_inserts.clear();
            staged_resolved.clear();
            self.scratch.promoted_runs = staged_runs;
            self.scratch.promoted_inserts = staged_inserts;
            self.scratch.promoted_resolved = staged_resolved;
            return Err(why);
        }

        // Phase 2: Commit any newly staged dynamic runs & run `make_readable` on cache misses.
        if !staged_runs.is_empty() {
            self.dynamic.append(&mut staged_runs);
            self.promoted_slots_used = self.promoted_slots_used.saturating_add(staged_slots_added);
        }
        for (k, mut entry) in staged_inserts.drain(..) {
            if let CachedPromotedTable::Ready {
                ref mut readable_epoch,
                ref tex_reads,
                ..
            } = entry
                && !tex_reads.is_empty()
            {
                let writes = tex_reads[0].0;
                let reusable = replay_promoted_tex_reads(list, tex_reads);
                *readable_epoch = reusable.then_some((
                    list.id(),
                    refresh_epoch.0,
                    refresh_epoch.1,
                    list.texture_write_turns(),
                    self.cuts,
                    writes,
                ));
            }
            self.promoted_tables.insert(k, entry);
        }
        staged_resolved.clear();
        self.scratch.promoted_runs = staged_runs;
        self.scratch.promoted_inserts = staged_inserts;
        self.scratch.promoted_resolved = staged_resolved;
        Ok(staged_stages)
    }

    /// Atomic zero-allocation bind for pipelines using Compiler 3.0 promoted `space2` bindings.
    ///
    /// Phase 1 validates and stages all Tier-1 Root CBVs and Tier-2 compact
    /// tables on the stack BEFORE touching host root/PSO state or baseline `stage_tables`.
    /// On ANY failure, uncommitted dynamic runs are released and the paired
    /// baseline fallback pipeline is bound cleanly via [`State::bind_stage`].
    fn bind_promoted(&mut self, list: &HostList, pipeline: &HostPipeline, compute: bool) -> bool {
        let stage_count = pipeline.stages.len();
        let staged_stages = match self.stage_and_commit_promoted(list, pipeline, compute, true) {
            Ok(staged) => staged,
            Err(why) => {
                note_space2_fallback(&pipeline.name, why);
                let Some(baseline) = pipeline.baseline_fallback() else {
                    return false;
                };
                self.bind_host_objects(list, baseline, compute);
                for stage in &baseline.stages {
                    if !self.bind_stage(list, stage, compute) {
                        return false;
                    }
                }
                return true;
            }
        };

        // Phase 3: Emit host PSO/root signature & bind each stage back-to-back so
        // `self.scratch.table_dwords` is reused across stages with zero heap allocations.
        self.bind_host_objects(list, pipeline, compute);
        for (stage, staged) in pipeline.stages.iter().zip(&staged_stages[..stage_count]) {
            let code = stage.translated();
            let Some((lists, listed)) = self.prepare_stage_preamble(list, stage, code, compute)
            else {
                return false;
            };
            let cbvs = &staged.cbvs[..usize::from(staged.cbv_len)];
            if !self.finish_stage_bind(
                list,
                stage,
                code,
                compute,
                lists,
                listed,
                Some((cbvs, staged.table)),
            ) {
                return false;
            }
        }
        true
    }

    /// Cold-path metadata capture for the 1-frame `F10` forensic GPU Pass X-Ray.
    #[cold]
    #[inline(never)]
    fn record_forensic_bind(&self, list: &HostList, pipeline: &HostPipeline, compute: bool) {
        use crate::diag_snapshot::passes::{TargetInfo, shaders_of_pipeline};
        let target_info = |guest_addr: usize| -> Option<TargetInfo> {
            let res = crate::resource::host_resource(guest_addr as This)?;
            // SAFETY: live host D3D12 resource.
            let desc = unsafe { res.GetDesc() };
            Some(TargetInfo {
                format: crate::diag_snapshot::passes::dxgi_format_name(desc.Format),
                format_id: desc.Format.0,
                width: desc.Width as u32,
                height: desc.Height,
            })
        };

        let render_targets: Vec<TargetInfo> = if compute {
            Vec::new()
        } else {
            self.targets
                .colour
                .iter()
                .filter_map(|&addr| target_info(addr))
                .collect()
        };
        let depth_target = if compute || self.targets.depth == 0 {
            None
        } else {
            target_info(self.targets.depth)
        };
        let mut uavs: Vec<TargetInfo> = Vec::new();
        if compute {
            let mut seen_addrs: [usize; 8] = [0; 8];
            let mut seen_n = 0usize;
            for root in self.roots_ref(true) {
                if let Root::Table(table) = *root
                    && table != 0
                {
                    for slot in 0u64..32 {
                        let addr = table.wrapping_add(slot * 32);
                        if let Some(crate::descriptor::View::Unordered(r, _, _)) =
                            crate::descriptor::view(addr)
                            && r != 0
                            && !seen_addrs[..seen_n].contains(&r)
                            && let Some(info) = target_info(r)
                        {
                            seen_addrs[seen_n] = r;
                            seen_n += 1;
                            uavs.push(info);
                            if seen_n >= 8 {
                                break;
                            }
                        }
                    }
                    if seen_n >= 8 {
                        break;
                    }
                }
            }
        }
        let shaders = shaders_of_pipeline(pipeline);
        cardzones::set_current_forensic_meta(list, |m| {
            if m.shaders.is_empty() {
                m.shaders = shaders;
            }
            if !render_targets.is_empty() && m.render_targets.is_empty() {
                m.render_targets = render_targets;
            }
            if m.depth_target.is_none() {
                m.depth_target = depth_target;
            }
            if !uavs.is_empty() && m.uav_targets.is_empty() {
                m.uav_targets = uavs;
            }
        });
    }

    /// The descriptor heaps, root signature and pipeline state, each set only
    /// when the host list has another. The heaps come first: a root signature
    /// that indexes heaps directly must be set after them.
    fn bind_host_objects(&mut self, list: &HostList, pipeline: &HostPipeline, compute: bool) {
        if self.host_heaps != self.heaps {
            let mut given: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut given_n = 0;
            let mut has_view = false;
            let mut has_sampler = false;
            for (slot_idx, &h) in self.heaps.iter().enumerate() {
                if h == 0 {
                    continue;
                }
                if let Some(host) = crate::descriptor::heap(h as This).host() {
                    list.keep(&host.heap);
                    if let Some(place) = given.get_mut(given_n) {
                        *place = Some(host.heap.clone());
                        given_n += 1;
                    }
                    if slot_idx == 0 {
                        has_view = true;
                    } else {
                        has_sampler = true;
                    }
                }
            }
            // Translated root signatures set both `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`
            // and `SAMPLER_HEAP_DIRECTLY_INDEXED`. Standard D3D12 middleware using
            // static samplers (such as native Xbox FidelityFX upscalers) often binds
            // only a view heap via `SetDescriptorHeaps(1, &view_heap)`. Supply a tiny
            // fallback shader-visible heap for whichever slot is absent so
            // `SetComputeRootSignature` / `SetGraphicsRootSignature` never fails with
            // D3D12 error #1419.
            if !has_view
                && let Some(fallback) = fallback_view_heap()
                && let Some(place) = given.get_mut(given_n)
            {
                *place = Some(fallback.clone());
                given_n += 1;
            }
            if !has_sampler
                && let Some(fallback) = fallback_sampler_heap()
                && let Some(place) = given.get_mut(given_n)
            {
                *place = Some(fallback.clone());
                given_n += 1;
            }
            if !list.coalesce.push_descriptor_heaps(list, &given[..given_n]) {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { list.d3d_list().SetDescriptorHeaps(&given[..given_n]) };
            }
            self.host_heaps = self.heaps;
            // New heaps unset the root signatures.
            self.host_roots = [0; 2];
        }
        self.bind_root_if_changed(compute, pipeline.root.as_raw() as usize, || {
            if !list
                .coalesce
                .push_root_signature(list, compute, &pipeline.root)
            {
                let cmd = list.d3d_list();
                // SAFETY: an open list and a live root signature.
                unsafe {
                    match compute {
                        true => cmd.SetComputeRootSignature(&pipeline.root),
                        false => cmd.SetGraphicsRootSignature(&pipeline.root),
                    }
                }
            }
        });
        // By host object: a title pipeline released and another made at
        // its address is another host pipeline.
        let pso = pipeline.pso.as_raw() as usize;
        if self.host_pipeline == pso {
            return;
        }
        if !list.coalesce.push_pipeline_state(list, &pipeline.pso) {
            // SAFETY: an open list and a live pipeline.
            unsafe { list.d3d_list().SetPipelineState(&pipeline.pso) };
        }
        self.host_pipeline = pso;
        if self.first_in_list(list.id(), pso) {
            let name_key = std::sync::Arc::as_ptr(&pipeline.name) as *const () as usize;
            if !super::bind_opt_enabled() || self.kept_pipeline_names.insert(name_key) {
                list.used_pipeline_arc(&pipeline.name);
            }
            // The title may release the pipeline before it submits the list.
            list.keep_pair(&pipeline.pso, &pipeline.root);
        }
    }

    /// Whether host pipeline `pso` is set for the first time in list
    /// `list_id`; the set is emptied when another list comes.
    #[inline]
    fn first_in_list(&mut self, list_id: u64, pso: usize) -> bool {
        if self.kept_list_id != list_id {
            self.kept_list_id = list_id;
            self.kept_pso_recent = [0; 8];
            self.kept_pso_cursor = 0;
            self.kept_pipelines.clear();
            self.kept_pipeline_names.clear();
        } else if super::bind_opt_enabled() && pso != 0 && self.kept_pso_recent.contains(&pso) {
            return false;
        }
        let inserted = self.kept_pipelines.insert(pso);
        let idx = usize::from(self.kept_pso_cursor) & 7;
        self.kept_pso_recent[idx] = pso;
        self.kept_pso_cursor = self.kept_pso_cursor.wrapping_add(1);
        inserted
    }

    /// Pre-bind validation and table list preparation for one stage.
    fn prepare_stage_preamble(
        &mut self,
        list: &HostList,
        stage: &Stage,
        code: &crate::pipeline::Translated,
        compute: bool,
    ) -> Option<(Option<D3D12_GPU_DESCRIPTOR_HANDLE>, Vec<(u8, u32)>)> {
        let Stage {
            bind_plan: plan,
            shader: title_shader,
            walks_by_sites: walks_listed,
            heap_holds_structures: heap_structures,
            ..
        } = stage;
        let hash = &title_shader.hash;
        let (by_address, traces) = (plan.reads_memory, plan.traces_structures);
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Binding::stage(title_shader.stage, hash);
        #[cfg(feature = "diagnostics")]
        if by_address || traces {
            crate::bvh::walker_bound(hash);
        }
        if *walks_listed {
            rt::walks_bound(hash);
        }
        if *heap_structures && !rt::heap_structures(list, hash) {
            return None;
        }
        if by_address && !traces {
            rt::walks_unbuilt(hash);
        }
        let (lists, listed) = self.stage_tables(list, stage, code, compute);
        let lists_failed = listed.iter().any(|&(_, offset)| offset == u32::MAX);
        if lists_failed {
            once!(
                "draw: dropped, the lists of its tables were not made (an undescribed table, or no scratch \
                 memory or free slot left)"
            );
            return None;
        }
        Some((lists, listed))
    }

    /// Emits root constants, root views, and optional promoted `space2` bindings
    /// for a stage whose table lists were already prepared.
    #[allow(clippy::too_many_arguments)]
    fn finish_stage_bind(
        &mut self,
        list: &HostList,
        stage: &Stage,
        code: &crate::pipeline::Translated,
        compute: bool,
        lists: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
        listed: Vec<(u8, u32)>,
        promoted_args: Option<(
            &[(u32, u64, bool)],
            Option<(u32, D3D12_GPU_DESCRIPTOR_HANDLE)>,
        )>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
        let by_address = stage.bind_plan.reads_memory;
        let writes = code.writes;
        let memory = match by_address {
            false => None,
            true => match self.memory_ready(list, compute, writes && code.writes_by_address) {
                Some(ready) => Some(ready),
                None => {
                    once!(
                        "draw: dropped, its shader reads title memory by address and no view heap holds its views"
                    );
                    return false;
                }
            },
        };
        if let Some((param, dwords)) = stage.user_data {
            self.user_data(
                list,
                code,
                compute,
                (param, dwords),
                &listed,
                memory.as_ref(),
            );
        }
        self.scratch.table_dwords = listed;
        let mut ours = Ours {
            stage,
            memory,
            lists,
            writes,
            arrays: [None; sites::RTAS_VIEWS as usize],
        };
        for &(slot, param) in &stage.root_cbvs {
            if !self.bind_read(list, &mut ours, slot, param, false, compute) {
                return false;
            }
        }
        for &(slot, param) in &stage.root_srvs {
            if !self.bind_read(list, &mut ours, slot, param, true, compute) {
                return false;
            }
        }
        for &(slot, param) in &stage.root_uavs {
            if !self.bind_write(list, &ours, slot, param, compute) {
                return false;
            }
        }
        if let Some((cbvs, table)) = promoted_args {
            for &(param, gpu_va, is_raw_srv) in cbvs {
                let arg = if is_raw_srv { Arg::Srv } else { Arg::Cbv };
                // SAFETY: open list; `gpu_va` is validated (4B-aligned for RawCbvSrv, 256B-aligned
                // for Cbv) in a resource kept alive in `self.alive` or static zero backing.
                unsafe { self.on_list.set(list, compute, param, arg, gpu_va) };
            }
            if let Some((param, gpu_handle)) = table {
                // SAFETY: open list; compact table run is owned in `self.dynamic` and resources in `self.alive`.
                unsafe {
                    self.on_list
                        .set(list, compute, param, Arg::Table, gpu_handle.ptr)
                };
            }
        }
        true
    }

    /// One stage of the pipeline: its table lists, user data and root views.
    fn bind_stage(&mut self, list: &HostList, stage: &Stage, compute: bool) -> bool {
        let code = stage.translated();
        let Some((lists, listed)) = self.prepare_stage_preamble(list, stage, code, compute) else {
            return false;
        };
        self.finish_stage_bind(list, stage, code, compute, lists, listed, None)
    }

    /// The stage's tables: through lists for a program that reads a view
    /// descriptor through a table (`t<SLOT_TABLES>`, the one-view table
    /// returned), else bound as tables. With them, the user-data words of
    /// the listed tables by root parameter (taken from the scratch vectors;
    /// a `u32::MAX` offset: a list could not be made).
    fn stage_tables(
        &mut self,
        list: &HostList,
        stage: &Stage,
        code: &crate::pipeline::Translated,
        compute: bool,
    ) -> (Option<D3D12_GPU_DESCRIPTOR_HANDLE>, Vec<(u8, u32)>) {
        let table_used = &stage.bind_plan.table_entries;
        PROGRAM_STORES.set(code.writes);
        #[cfg(feature = "diagnostics")]
        nullviews::start_command();
        let mut listed = std::mem::take(&mut self.scratch.table_dwords);
        listed.clear();
        let lists = if stage.bind_plan.tables_by_list {
            let view = self.table_lists(list, code, &stage.bind_plan, compute, &mut listed);
            if view.is_none() {
                // One word no list was made for drops the stage.
                listed.clear();
                listed.push((0, u32::MAX));
            }
            view
        } else {
            #[cfg(feature = "diagnostics")]
            if !table_used.is_empty() {
                drawstat::add(drawstat::LIST_NONE, 1);
            }
            self.sampler_tables(list, table_used, compute);
            None
        };
        #[cfg(feature = "diagnostics")]
        nullviews::end(stage.shader.stage, &stage.shader.hash);
        PROGRAM_STORES.set(true);
        (lists, listed)
    }

    /// Fills `words` with a stage's user-data words (`b0`), shared identically
    /// by direct binding ([`State::user_data`]) and Phase 4 `MegaIndirect` capture.
    fn fill_user_data_words(
        &mut self,
        code: &crate::pipeline::Translated,
        compute: bool,
        made: &[(u8, u32)],
        memory: Option<&crate::memory::Ready>,
        words: &mut [u32],
    ) {
        // Direct-indexed O(1) slot map for root table dwords (`slot < 16`) avoids
        // repeated linear scans over `made` inside the per-draw user-data loop.
        let mut fast_made = [u32::MAX; 16];
        let mut has_high_slot = false;
        for &(slot, offset) in made {
            let idx = usize::from(slot);
            if idx < fast_made.len() {
                if fast_made[idx] == u32::MAX {
                    fast_made[idx] = offset;
                }
            } else {
                has_high_slot = true;
            }
        }
        for entry in &code.host.user_data {
            let word = match entry.root {
                RootType::Other(emit::USER_VIEW_BIAS) => {
                    let roots = if compute {
                        &self.compute
                    } else {
                        &self.graphics
                    };
                    view_bias(
                        roots,
                        &self.handed_uploads,
                        entry.slot,
                        Some(&mut self.finds),
                    )
                }
                RootType::Other(kind) => {
                    self.host_word(compute, kind, entry.slot, entry.dword, memory)
                }
                RootType::Table => {
                    if made.is_empty() {
                        self.user_value(compute, entry.slot, entry.root, entry.dword)
                    } else {
                        let idx = usize::from(entry.slot);
                        if idx < fast_made.len() {
                            let off = fast_made[idx];
                            if off != u32::MAX {
                                off
                            } else {
                                self.user_value(compute, entry.slot, entry.root, entry.dword)
                            }
                        } else if has_high_slot {
                            match made.iter().find(|&&(slot, _)| slot == entry.slot) {
                                Some(&(_, offset)) => offset,
                                None => {
                                    self.user_value(compute, entry.slot, entry.root, entry.dword)
                                }
                            }
                        } else {
                            self.user_value(compute, entry.slot, entry.root, entry.dword)
                        }
                    }
                }
                _ => self.user_value(compute, entry.slot, entry.root, entry.dword),
            };
            words[entry.index as usize] = word;
        }
    }

    /// The stage's user-data words, set as root constants at `param`.
    fn user_data(
        &mut self,
        list: &HostList,
        code: &crate::pipeline::Translated,
        compute: bool,
        (param, dwords): (u32, u32),
        made: &[(u8, u32)],
        memory: Option<&crate::memory::Ready>,
    ) {
        let n = dwords as usize;
        // Most stages fit on the stack; a longer one borrows the scratch
        // vector and gives it back.
        let mut on_stack = [0u32; 64];
        let mut spilled = (n > on_stack.len()).then(|| {
            let mut spill = std::mem::take(&mut self.scratch.user_words);
            spill.clear();
            spill.resize(n, 0);
            spill
        });
        let words: &mut [u32] = match spilled.as_mut() {
            Some(words) => words,
            None => &mut on_stack[..n],
        };
        self.fill_user_data_words(code, compute, made, memory, words);
        // SAFETY: an open list; `words` covers the parameter.
        unsafe { self.on_list.constants(list, compute, param, words) };
        if let Some(words) = spilled {
            self.scratch.user_words = words;
        }
    }

    /// A root constant buffer or shader resource view the program reads.
    fn bind_read(
        &mut self,
        list: &HostList,
        ours: &mut Ours<'_>,
        slot: u8,
        param: u32,
        srv: bool,
        compute: bool,
    ) -> bool {
        let hash = &ours.stage.shader.hash;
        // SAFETY (every `set` below): an open list; what is bound lives as
        // long as the process, or while the list holds it.
        match ReadSlot::of(slot, srv) {
            ReadSlot::Memory => {
                if let Some(directory) = ours.memory.as_ref().map(|m| m.directory) {
                    unsafe { self.on_list.set(list, compute, param, Arg::Srv, directory) };
                }
            }
            ReadSlot::Structure(k) => {
                let user = ours.stage.bind_plan.structure_user[k as usize];
                let title =
                    user.and_then(|(at, dword)| self.structure_view_address(compute, at, dword));
                let Some((top, instances)) = rt::structure(list, title, hash, k) else {
                    return false;
                };
                // For `u<SLOT_INSTANCES + k>`.
                ours.arrays[k as usize] = Some(instances);
                unsafe { self.on_list.set(list, compute, param, Arg::Srv, top) };
            }
            ReadSlot::Tables => {
                if let Some(table) = ours.lists {
                    unsafe {
                        self.on_list
                            .set(list, compute, param, Arg::Table, table.ptr)
                    };
                }
            }
            ReadSlot::Strides => match self.heap_buffers(list) {
                Some(table) => unsafe { self.on_list.set(list, compute, param, Arg::Srv, table) },
                None => {
                    once!("view heap: none is bound, yet a shader picks buffers by index from it")
                }
            },
            ReadSlot::Shifts => match self.view_shifts(list) {
                Some(table) => unsafe { self.on_list.set(list, compute, param, Arg::Srv, table) },
                None => once!("view heap: none bound, a shader reads buffers by place in it"),
            },
            ReadSlot::Title => {
                return self.bind_title_read(list, ours.stage, slot, param, srv, compute);
            }
        }
        true
    }

    /// A root view of the title's that the program reads.
    fn bind_title_read(
        &mut self,
        list: &HostList,
        stage: &Stage,
        slot: u8,
        param: u32,
        srv: bool,
        compute: bool,
    ) -> bool {
        let set = self.roots_ref(compute).get(usize::from(slot));
        let Some(&Root::Address(title, size)) = set else {
            once!(slot, "root view: unset by the title, yet a shader reads it");
            // Undefined: a shader resource view reads zeros.
            return !srv || bind_root_srv(&mut self.on_list, list, None, param, compute);
        };
        match srv {
            true => self.bind_title_srv(list, stage, (slot, param), (title, size), compute),
            false => {
                self.bind_title_cbv(list, param, (title, size), compute);
                true
            }
        }
    }

    /// The title's root SRV at `title` (`size` from the engine's setter).
    fn bind_title_srv(
        &mut self,
        list: &HostList,
        stage: &Stage,
        (slot, param): (u8, u32),
        (title, size): (u64, u64),
        compute: bool,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        nullviews::forget_note();
        // The program adds the bytes a raw view begins early by.
        let at = self.root_srv(list, title, size, stage.bind_plan.slot_biased(slot));
        let given = bind_root_srv(&mut self.on_list, list, at, param, compute);
        #[cfg(feature = "diagnostics")]
        if given {
            nullviews::root_made(stage.shader.stage, &stage.shader.hash);
        }
        given
    }

    /// The title's root CBV at `title`: inside a block the list handed out,
    /// the block's bytes where they lie on 256 bytes; else the host address
    /// [`cbv_address`] gives. Nothing is bound without one.
    fn bind_title_cbv(
        &mut self,
        list: &HostList,
        param: u32,
        (title, size): (u64, u64),
        compute: bool,
    ) {
        let block = self.upload_view(list, title);
        let in_block = block.map(|bytes| bytes.2).filter(|&at| at % 256 == 0);
        if let Some(at) = in_block.or_else(|| cbv_address(list, &mut self.finds, title, size, true))
        {
            // SAFETY: an open list; the address is in live memory.
            unsafe { self.on_list.set(list, compute, param, Arg::Cbv, at) };
        }
    }

    /// A root unordered access view the program writes.
    fn bind_write(
        &mut self,
        list: &HostList,
        ours: &Ours<'_>,
        slot: u8,
        param: u32,
        compute: bool,
    ) -> bool {
        // SAFETY (every `set` below): an open list; what is bound lives as
        // long as the process, or while the list holds it.
        match WriteSlot::of(slot) {
            WriteSlot::Positions => {
                // Structure view k's instance array (a replacement that
                // declares positions), or the positions' pool.
                let target = match rt::instances_view(slot) {
                    Some(k) => ours.arrays[k],
                    None => rt::pool(),
                };
                let Some(target) = target else {
                    once!(
                        slot,
                        "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)"
                    );
                    return false;
                };
                unsafe { self.on_list.set(list, compute, param, Arg::Uav, target) };
            }
            WriteSlot::Counters => {
                let Some(counters) = rt::counters() else {
                    return false;
                };
                unsafe { self.on_list.set(list, compute, param, Arg::Uav, counters) };
            }
            WriteSlot::Faults => {
                if let Some(faults) = ours.memory.as_ref().map(|m| m.faults) {
                    unsafe { self.on_list.set(list, compute, param, Arg::Uav, faults) };
                }
            }
            WriteSlot::Title => {
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Address(at, _)) => Some(at),
                    _ => {
                        once!(
                            slot,
                            "root view: a shader writes through one the title did not set"
                        );
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                nullviews::forget_note();
                if !self.root_uav(list, address, param, compute, ours.writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                nullviews::root_made(ours.stage.shader.stage, &ours.stage.shader.hash);
            }
        }
        true
    }

    /// Binds a root UAV as a one-view table: a raw unordered access view of
    /// the host copy of the title buffer at `address` (from there to its
    /// end), or a null view without an address or a copy shaders can write.
    /// The list keeps one slot per heap and address and the copy it showed;
    /// later binds bring that copy up to date. With `writes`, what the
    /// shader stored is copied back into title memory when the list has run.
    /// False: the draw must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the copy
    /// back cover all that is left of the title's buffer.
    /// Resolves a root UAV one-view descriptor handle (creating its dynamic slot
    /// and refreshing its host copy as needed) without emitting `Set*RootDescriptorTable`.
    fn resolve_root_uav_handle(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        writes: bool,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = match self.heaps[0] {
            0 => None,
            bound => Some(crate::descriptor::heap(bound as This)),
        };
        let Some((heap, host)) = heap.and_then(|heap| Some((heap, heap.host()?))) else {
            once!("draw: dropped, its root UAV needs a view heap and none is bound");
            return None;
        };
        let key = (std::ptr::from_ref(heap).addr(), address.unwrap_or(0), 0);
        let (slot, shown) = match self.root_uav_slots.get(&key) {
            Some((slot, copy)) => (*slot, address.zip(copy.clone())),
            None => {
                let shown = address.and_then(|at| writable_copy(at).map(|copy| (at, copy)));
                let slot = host.dynamic(1)?;
                #[cfg(feature = "diagnostics")]
                {
                    drawstat::add(drawstat::SLOTS_ROOT_UAVS, 1);
                }
                self.dynamic.push((key.0, slot, 1));
                make_root_uav(host, slot, shown.as_ref(), address);
                self.root_uav_slots
                    .insert(key, (slot, shown.as_ref().map(|(_, copy)| copy.clone())));
                (slot, shown)
            }
        };
        if let Some((at, copy)) = &shown {
            let rest = copy.left(*at);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, *at, 0, rest, copy.left(*at));
            copy.refresh(list, *at, rest, Ask::sizeless(askwhy::Who::RootUav));
            if writes {
                copy.gpu_writes(list, *at, rest);
            }
        }
        Some(host.gpu_handle(slot))
    }

    pub(super) fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        let Some(table) = self.resolve_root_uav_handle(list, address, writes) else {
            return false;
        };
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            self.on_list
                .set(list, compute, param, Arg::Table, table.ptr)
        };
        true
    }

    /// Attempts to capture a graphics/mesh draw into Phase 4's [`MegaDrawCollector`]
    /// without emitting `SetPipelineState` / `SetGraphicsRoot*` / `Draw*` onto `list`.
    ///
    /// Returns `Some(true)` if captured cleanly, or `None` if ineligible (caller must
    /// flush any pending mega-batches and fall through to the normal draw path).
    pub(super) fn capture_mega_draw(
        &mut self,
        list: &HostList,
        host: &'static HostPipeline,
        kind: MegaDrawKind,
        source_mode: MegaSourceMode,
        tail: MegaDrawTail,
    ) -> Option<bool> {
        #[cfg(feature = "diagnostics")]
        let diag_active = crate::passrec::is_recording()
            || crate::capture::bytes_wanted().is_some()
            || crate::capture::listed(crate::queue::presented().saturating_add(1));
        #[cfg(not(feature = "diagnostics"))]
        let diag_active = false;

        if list.is_compute_type()
            || list.has_plane_pass_state_left()
            || list.queries().any_open()
            || crate::host::dred_on()
            || diag_active
        {
            return None;
        }

        let candidate = self.quad_pipeline(host);
        let initial_plan = MegaLayoutPlan::from_pipeline(candidate, kind)?;

        let (pipeline, plan, staged_promoted): (
            &'static HostPipeline,
            MegaLayoutPlan,
            Option<[StagedPromotedStage; MAX_PROMOTED_STAGES]>,
        ) = if candidate.has_promoted {
            match self.stage_and_commit_promoted(list, candidate, false, false) {
                Ok(staged) => (candidate, initial_plan, Some(staged)),
                Err(MEGA_CARD_COPY_DEFERRED) => return None,
                Err(why) => {
                    note_space2_fallback(&candidate.name, why);
                    let baseline = candidate.baseline_fallback()?;
                    let base_plan = MegaLayoutPlan::from_pipeline(baseline, kind)?;
                    (baseline, base_plan, None)
                }
            }
        } else {
            (candidate, initial_plan, None)
        };

        if self.pending_indirect.is_some() {
            self.flush_pending_with(list, FlushReason::IneligibleDraw);
        }
        self.last_indirect = None;
        self.last_fast_indirect = None;
        if !self.mega_collector.is_empty() && self.mega_collector.list_id() != list.id() {
            self.flush_pending_with(list, FlushReason::Barrier);
        }

        let (vb_views, ib_view, vb_ib_hash) = if kind.uses_ia() {
            self.capture_mega_inputs(list, pipeline.slots, kind == MegaDrawKind::DrawIndexed)?
        } else {
            (SmallVbViews::EMPTY, None, 0)
        };

        if CAST_DIRTY.replace(false) {
            CAST_USE.with_borrow_mut(|cast| cast.restart());
        }

        // Resolve every stage's varying root arguments directly into a stack-allocated
        // prefix buffer in strictly-increasing `RootParameterIndex` order (matching
        // `MegaLayoutPlan::arg_offsets`, zero heap allocations per draw) and collect
        // bucket-invariant root bindings.
        let prefix_len = plan.prefix_dwords as usize;
        let mut prefix_buf = [0u32; (MAX_MEGA_RECORD_STRIDE / 4) as usize];
        let mut written_mask = 0u32;
        let expected_mask = (1u32 << plan.root_args().len()) - 1;
        let mut invariants = [InvariantRootArg::EMPTY; MAX_INVARIANT_ARGS];
        let mut invariant_count = 0usize;

        let mut push_invariant = |param: u32, raw_kind: u8, value: u64| -> Option<()> {
            if invariant_count >= MAX_INVARIANT_ARGS {
                return None;
            }
            invariants[invariant_count] = InvariantRootArg {
                param,
                raw_kind,
                value,
            };
            invariant_count += 1;
            Some(())
        };

        for (stage_idx, stage) in pipeline.stages.iter().enumerate() {
            let code = stage.translated();
            let (lists, listed) = self.prepare_stage_preamble(list, stage, code, false)?;
            let memory = if stage.bind_plan.reads_memory {
                Some(self.memory_ready(list, false, false)?)
            } else {
                None
            };

            if let Some((param, dwords)) = stage.user_data
                && dwords > 0
            {
                let (arg_idx, off) = plan.slot_for_param(param)?;
                self.fill_user_data_words(
                    code,
                    false,
                    &listed,
                    memory.as_ref(),
                    &mut prefix_buf[off..off + dwords as usize],
                );
                written_mask |= 1u32 << arg_idx;
            }
            self.scratch.table_dwords = listed;

            for &(slot, param) in &stage.root_cbvs {
                let &Root::Address(title, size) = self.graphics.get(usize::from(slot))? else {
                    return None;
                };
                let block = self.upload_view(list, title);
                let in_block = block.map(|bytes| bytes.2).filter(|&at| at % 256 == 0);
                let va =
                    in_block.or_else(|| cbv_address(list, &mut self.finds, title, size, false))?;
                let (arg_idx, off) = plan.slot_for_param(param)?;
                prefix_buf[off] = va as u32;
                prefix_buf[off + 1] = (va >> 32) as u32;
                written_mask |= 1u32 << arg_idx;
            }

            if let Some(ref staged_all) = staged_promoted {
                let staged = &staged_all[stage_idx];
                for &(param, va, _is_raw_srv) in &staged.cbvs[..usize::from(staged.cbv_len)] {
                    let (arg_idx, off) = plan.slot_for_param(param)?;
                    prefix_buf[off] = va as u32;
                    prefix_buf[off + 1] = (va >> 32) as u32;
                    written_mask |= 1u32 << arg_idx;
                }
                if let Some((param, handle)) = staged.table {
                    push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_TABLE, handle.ptr)?;
                }
            }

            for &(slot, param) in &stage.root_srvs {
                match ReadSlot::of(slot, true) {
                    ReadSlot::Memory => {
                        let dir = memory.as_ref()?.directory;
                        push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_SRV, dir)?;
                    }
                    ReadSlot::Tables => {
                        let table = lists?;
                        push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_TABLE, table.ptr)?;
                    }
                    ReadSlot::Strides => {
                        let table = self.heap_buffers(list)?;
                        push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_SRV, table)?;
                    }
                    ReadSlot::Shifts => {
                        let table = self.view_shifts(list)?;
                        push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_SRV, table)?;
                    }
                    ReadSlot::Structure(_) => return None,
                    ReadSlot::Title => {
                        let at = match self.graphics.get(usize::from(slot)) {
                            Some(&Root::Address(title, size)) => {
                                self.root_srv(list, title, size, stage.bind_plan.slot_biased(slot))
                            }
                            _ => None,
                        };
                        let va = at.or_else(shadow::null_page)?;
                        let (arg_idx, off) = plan.slot_for_param(param)?;
                        prefix_buf[off] = va as u32;
                        prefix_buf[off + 1] = (va >> 32) as u32;
                        written_mask |= 1u32 << arg_idx;
                    }
                }
            }

            for &(slot, param) in &stage.root_uavs {
                match WriteSlot::of(slot) {
                    WriteSlot::Faults => {
                        let faults = memory.as_ref()?.faults;
                        push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_UAV, faults)?;
                    }
                    WriteSlot::Title => {
                        let address = match self.graphics.get(usize::from(slot)) {
                            Some(&Root::Address(at, _)) => Some(at),
                            _ => None,
                        };
                        let handle = self.resolve_root_uav_handle(list, address, false)?;
                        push_invariant(param, crate::pegasus_coalesce::ROOT_ARG_TABLE, handle.ptr)?;
                    }
                    WriteSlot::Positions | WriteSlot::Counters => return None,
                }
            }
        }

        if written_mask != expected_mask {
            return None;
        }
        let prefix_words = &prefix_buf[..prefix_len];

        self.note_targets_used(list);
        #[cfg(feature = "diagnostics")]
        crate::barriers::drawn(list, self.targets.chosen_hash());

        let stencil_ref = pipeline
            .stencil_enable
            .then_some(self.fixed.stencil().unwrap_or(0));
        let key = MegaBucketKey {
            pso_raw: pipeline.pso.as_raw() as usize,
            root_raw: pipeline.root.as_raw() as usize,
            kind,
            source_mode,
            stencil_ref,
            invariant_count: invariant_count as u8,
            invariants,
            vb_ib_hash,
        };
        let reached_cap = self.mega_collector.push_draw(
            list.id(),
            key,
            pipeline,
            plan,
            vb_views,
            ib_view,
            prefix_words,
            tail,
        );
        list.set_pending_indirect(true);
        if reached_cap {
            self.flush_pending_with(list, FlushReason::CapacityLimit);
        }
        Some(true)
    }

    /// Where the root SRV at title address `address` is bound
    /// ([`bind_root_srv`]), or None for zeros. Inside a block the list
    /// handed out it is the block's bytes in the host list's upload memory,
    /// with nothing to copy; else the title buffer's host copy, brought up
    /// to date ([`refresh_root_srv`]). A program that adds the bytes a raw
    /// view begins past 16 (`pegasus_shader::emit::USER_VIEW_BIAS`) is
    /// given the 16-byte place below; one that adds nothing gets zeros for
    /// an address off 16 bytes, since its every read would be shifted. So
    /// does a null address, or memory with no host copy.
    ///
    /// The title sets root SRVs by address at every draw. The host binds the
    /// matching address in the copy as a root descriptor: no slot, no view,
    /// and nothing bounds the reads, which may run to the buffer's end.
    /// shortcut: a root view has no size. Without the engine's
    /// (`crate::rootsize`), the whole rest of the buffer is brought up to
    /// date: when 1 MiB was taken instead, 1,452 of a cutscene frame's 2,021
    /// mesh vertex streams reached further and read stale bytes there
    /// (meshes without bodies, exploded triangles).
    pub(super) fn root_srv(
        &mut self,
        list: &HostList,
        address: u64,
        size: u64,
        biased: bool,
    ) -> Option<u64> {
        if shadow::in_null_page(address) {
            return None;
        }
        let Some((at, offset)) = self.root_srv_bytes(list, address, size) else {
            #[cfg(feature = "diagnostics")]
            null_root(buffer_null_notes::NO_COPY);
            return None;
        };
        let past_16 = offset & 15;
        if biased {
            return Some(at - past_16);
        }
        if past_16 == 0 {
            return Some(at);
        }
        once!(
            address = format_args!("{address:#x}"),
            "root SRV: not on 16 bytes, it reads zeros"
        );
        #[cfg(feature = "diagnostics")]
        null_root(buffer_null_notes::ROOT_OFF_16);
        None
    }

    /// Where a root SRV's bytes are on the host: their GPU address and their
    /// offset in the buffer that holds them.
    fn root_srv_bytes(&mut self, list: &HostList, address: u64, size: u64) -> Option<(u64, u64)> {
        if self.in_upload_block(address) {
            let (_, offset, at, _) = self.upload_view(list, address)?;
            return Some((at, offset));
        }
        let copy = self.finds.find(address, 1, Seeker::RootShaderView)?;
        refresh_root_srv(list, &copy, address, size, copy.left(address));
        let at = copy.gpu(address);
        // SAFETY: a live buffer.
        let start = unsafe { copy.buffer.GetGPUVirtualAddress() };
        Some((at, at - start))
    }

    /// Diagnostics, for the frame listing after a dropped dispatch's line:
    /// its group counts and the compute roots it was recorded with (root
    /// constants as hex words, root views with the title buffer they point
    /// into). A program that does not translate binds nothing; these say
    /// what memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    pub(super) fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            let [x, y, z] = groups;
            let mut line = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                root_text(&mut line, slot, root);
            }
            line
        });
    }
}

/// Diagnostics: one root argument as the frame listing gives it.
#[cfg(feature = "diagnostics")]
fn root_text(line: &mut String, slot: usize, root: &Root) {
    use std::fmt::Write;
    let _ = match root {
        Root::None => Ok(()),
        Root::Table(table) => write!(line, " {slot}=table {table:#x}"),
        Root::Constants(words) => write!(
            line,
            " {slot}=constants {:x?}",
            &words[..words.len().min(48)]
        ),
        Root::Address(at, bytes) => {
            let _ = write!(line, " {slot}=view {at:#x}");
            if *bytes != 0 {
                let _ = write!(line, " of {bytes} bytes");
            }
            match shadow::extent(*at) {
                Some((start, len)) => write!(line, " in buffer {start:#x}+{len:#x}"),
                None => write!(line, " in no buffer"),
            }
        }
    };
}

/// Diagnostics: a root view was made null, and why.
#[cfg(feature = "diagnostics")]
fn null_root(why: u8) {
    nullviews::path(nullviews::PATH_ROOT);
    nullviews::made_null(why);
}

/// The host copy at `address` if shaders can write it.
fn writable_copy(address: u64) -> Option<Arc<Shadow>> {
    let copy = shadow::find(address, 1)?;
    let writable = copy.host_shape().1.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0;
    if !writable {
        once!("root UAV: the host copy of its buffer does not allow unordered access");
    }
    writable.then_some(copy)
}

/// Makes root UAV slot `slot`: a raw view of `shown`'s copy from the title
/// address on, or a null view.
fn make_root_uav(
    host: &crate::descriptor::host::HostHeap,
    slot: u32,
    shown: Option<&(u64, Arc<Shadow>)>,
    address: Option<u64>,
) {
    let Some((at, copy)) = shown else {
        host.null_raw_uav_at(slot);
        #[cfg(feature = "diagnostics")]
        if let Some(at) = address {
            nullviews::path(nullviews::PATH_ROOT);
            let why = if shadow::find(at, 1).is_some() {
                buffer_null_notes::NOT_WRITABLE
            } else {
                buffer_null_notes::NO_COPY
            };
            nullviews::made_null(why);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = address;
        return;
    };
    // SAFETY: a live buffer.
    let start = unsafe { copy.buffer.GetGPUVirtualAddress() };
    let offset = copy.gpu(*at) - start;
    // A raw view starts on 16 bytes: from the 16 below, and the shader adds
    // the rest to its offsets (`pegasus_shader::emit::USER_VIEW_BIAS`).
    let below = offset & 15;
    host.raw_uav_at(slot, &copy.buffer, offset - below, copy.left(*at) + below);
}

/// The host address of a root constant buffer view at `title`: in its
/// buffer's host copy where that lies on 256 bytes; for a buffer the GPU
/// owns, a copy of the bytes on the card where the list stands; else a copy
/// in upload memory filled at submission. (The console needs 16 bytes.)
/// shortcut: root views carry no size, so a constant buffer is read as up
/// to 64 KiB, or to the end of its buffer if that comes first.
///
/// `set_size`: the bytes the engine's setter stored for the view, or 0.
fn cbv_address(
    list: &HostList,
    memo: &mut FindAnswers,
    title: u64,
    set_size: u64,
    allow_card_copy: bool,
) -> Option<u64> {
    // A null title reads what a null view reads: zeros, not a copy of the
    // memory from 0 on.
    if shadow::in_null_page(title) {
        return shadow::null_page();
    }
    let copy = memo.find_ref(title, 1, Seeker::RootConstantView)?;
    let bytes = copy.left(title).min(64 << 10);
    let at = copy.gpu(title);
    // With the engine's size, the reader may read that much.
    let ask = match set_size {
        0 => Ask::sizeless(askwhy::Who::RootCbv),
        bytes_set => Ask::sized(askwhy::Who::RootCbv, bytes_set),
    };
    if at % 256 == 0 {
        copy.refresh(list, title, bytes, ask);
        return Some(at);
    }
    // A buffer the GPU owns: its bytes from the host copy, placed on the
    // card that runs the list. Mid-`MegaIndirect` capture (`allow_card_copy == false`)
    // defers to the caller so pending draws flush before `card_constants` emits barriers/copies.
    if copy.owned() {
        if !allow_card_copy {
            return None;
        }
        copy.refresh(list, title, bytes, ask);
        if let Some(card) = list.card_constants(copy, title, bytes) {
            crate::host::CARD_CONSTANTS[6].fetch_add(1, Relaxed);
            return Some(card);
        }
        crate::regions::refused(
            crate::regions::FellBack::Constants,
            title as usize,
            bytes as usize,
        );
    }
    let (upload, fill) = list.scratch(bytes)?;
    list.defer_fill(
        fill,
        title as *const u8,
        bytes as usize,
        crate::host::StepSource::RootFill,
    );
    Some(upload)
}

/// The user-data word `USER_VIEW_BIAS` for the root view at `slot` of
/// `roots`: the bytes it begins past 16, in the block of `blocks` the list
/// handed out that holds it (16-byte places agree in title memory and the
/// list's upload memory) or in the host copy its address finds (`memo`'s
/// if given), as `State::root_uav` and `State::root_srv` bind it.
/// shortcut: found again here, not taken from the slot the list bound.
pub(super) fn view_bias(
    set: &[Root],
    handed_out: &[UploadBlock],
    slot: u8,
    memo: Option<&mut FindAnswers>,
) -> u32 {
    let Some(&Root::Address(title, _)) = set.get(usize::from(slot)) else {
        return 0;
    };
    let in_block = |block: &UploadBlock| title >= block.start && title - block.start < block.len;
    if handed_out.iter().any(in_block) {
        return (title % 16) as u32;
    }
    let past_16 = |copy: &Shadow| {
        // SAFETY: a live buffer.
        let start = unsafe { copy.buffer.GetGPUVirtualAddress() };
        ((copy.gpu(title) - start) & 15) as u32
    };
    let found = match memo {
        Some(memo) => memo
            .find_ref(title, 1, Seeker::RootBias)
            .map(|copy| past_16(copy)),
        None => shadow::find(title, 1).map(|copy| past_16(&copy)),
    };
    found.unwrap_or(0)
}

/// Brings the root SRV at `address` in `copy` up to date for a draw: with
/// the engine's `size` (`crate::rootsize`), that many bytes copied whole at
/// submission with nothing asked of the guards (`Shadow::refresh_exact`);
/// without one, `len` bytes from there, as root views always were. Counted
/// either way in a diagnostics build.
fn refresh_root_srv(list: &HostList, copy: &Arc<Shadow>, address: u64, size: u64, len: u64) {
    let rest = copy.left(address);
    let exact = (size != 0).then(|| size.min(rest));
    #[cfg(feature = "diagnostics")]
    {
        crate::rootsize::used(false, address, size, exact.unwrap_or(len), rest);
        if let Some(bytes) = exact {
            crate::finals::view_bound(address as usize, bytes as usize);
        }
    }
    match exact {
        Some(bytes) => copy.refresh_exact(
            list,
            address,
            bytes,
            Ask::sized(askwhy::Who::RootSrvSized, size),
        ),
        None => copy.refresh(list, address, len, Ask::sizeless(askwhy::Who::RootSrv)),
    }
}

/// Binds host address `at` as the root SRV at `param`, or with none the
/// buffer of zeros (`shadow::null_page`), what a null view reads. False
/// if there is not even that.
fn bind_root_srv(
    sent: &mut HeldArgs,
    list: &HostList,
    at: Option<u64>,
    param: u32,
    compute: bool,
) -> bool {
    let Some(at) = at.or_else(shadow::null_page) else {
        return false;
    };
    // SAFETY: an open list; `at` lies in a buffer the list holds or in the
    // zeros buffer, which is never freed.
    unsafe { sent.set(list, compute, param, Arg::Srv, at) };
    true
}

impl MegaEmitSink for State {
    fn on_compute_gather_dispatched(&mut self) {
        self.compute_state_taken();
    }

    fn set_bucket_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.host_stencil != Some(reference) {
            super::fixed::stencil_ref(list, reference);
            self.host_stencil = Some(reference);
        }
    }

    fn restore_stencil_ref(&mut self, list: &HostList) {
        if let Some(wanted) = self.fixed.stencil()
            && self.host_stencil != Some(wanted)
        {
            super::fixed::stencil_ref(list, wanted);
            self.host_stencil = Some(wanted);
        }
    }

    fn bind_bucket_state(&mut self, list: &HostList, spec: &BucketBindSpec<'_>) {
        if spec.rebind_pipeline {
            if cardzones::draws_by_pipeline() {
                cardzones::mark(list, spec.pipeline.pso.as_raw() as u64, || {
                    cardzones::pipeline(spec.pipeline)
                });
            } else {
                cardzones::mark(list, self.targets.zone | 2, || self.targets_name());
            }
            if crate::diag_snapshot::is_recording() {
                self.record_forensic_bind(list, spec.pipeline, false);
            }
            self.bind_host_objects(list, spec.pipeline, false);
        }
        if spec.bind_invariants {
            for inv in spec.invariants {
                let arg = match inv.raw_kind {
                    crate::pegasus_coalesce::ROOT_ARG_SRV => Arg::Srv,
                    crate::pegasus_coalesce::ROOT_ARG_CBV => Arg::Cbv,
                    crate::pegasus_coalesce::ROOT_ARG_UAV => Arg::Uav,
                    _ => Arg::Table,
                };
                // SAFETY: open list with `spec.pipeline.root` bound and live GPU VA / descriptor handle.
                unsafe { self.on_list.set(list, false, inv.param, arg, inv.value) };
            }
        }
        if spec.kind.uses_ia() {
            if spec.bind_vb && !spec.vb_views.is_empty() {
                if !list.coalesce.push_vertex_buffers(list, 0, spec.vb_views) {
                    // SAFETY: open graphics list with live host VB views.
                    unsafe { list.d3d_list().IASetVertexBuffers(0, Some(spec.vb_views)) };
                }
                self.vertex_key = None;
            }
            if spec.bind_ib
                && let Some(ib) = spec.ib_view
            {
                if !list.coalesce.push_index_buffer(list, Some(ib)) {
                    // SAFETY: open graphics list with live host IB view.
                    unsafe { list.d3d_list().IASetIndexBuffer(Some(&ib)) };
                }
                self.index_key = None;
            }
        }
    }

    fn forget_mutated_root_param(&mut self, param: u32) {
        self.on_list.forget(false, param);
    }

    fn set_passthrough_root_arg(&mut self, list: &HostList, arg: MegaRootArg, words: &[u32]) {
        match arg {
            MegaRootArg::Cbv { param } => {
                let va = u64::from(words[0]) | (u64::from(words[1]) << 32);
                // SAFETY: open list with `pipeline.root` bound and validated 256B-aligned CBV VA.
                unsafe { self.on_list.set(list, false, param, Arg::Cbv, va) };
            }
            MegaRootArg::Srv { param } => {
                let va = u64::from(words[0]) | (u64::from(words[1]) << 32);
                // SAFETY: open list with `pipeline.root` bound and live host SRV VA.
                unsafe { self.on_list.set(list, false, param, Arg::Srv, va) };
            }
            MegaRootArg::Constants { param, .. } => {
                // SAFETY: open list with `pipeline.root` bound; `words` matches parameter dword count.
                unsafe { self.on_list.constants(list, false, param, words) };
            }
        }
    }

    fn emit_passthrough_draw(&mut self, list: &HostList, tail: &MegaDrawTail) {
        match tail {
            MegaDrawTail::DirectDraw {
                vtx,
                inst,
                start_vtx,
                start_inst,
            } => {
                if !list
                    .coalesce
                    .push_draw_instanced(list, *vtx, *inst, *start_vtx, *start_inst)
                {
                    // SAFETY: open list with bound graphics state.
                    unsafe {
                        list.d3d_list()
                            .DrawInstanced(*vtx, *inst, *start_vtx, *start_inst);
                    }
                }
                if crate::diag_snapshot::is_recording() {
                    crate::cardzones::set_current_forensic_meta(list, |m| {
                        m.kind = crate::diag_snapshot::passes::PassKind::Draw;
                        m.draw_count = m.draw_count.saturating_add(1);
                    });
                }
            }
            MegaDrawTail::DirectIndexed {
                idx,
                inst,
                start_idx,
                base_vtx,
                start_inst,
            } => {
                if !list.coalesce.push_draw_indexed_instanced(
                    list,
                    *idx,
                    *inst,
                    *start_idx,
                    *base_vtx,
                    *start_inst,
                ) {
                    // SAFETY: open list with bound graphics state.
                    unsafe {
                        list.d3d_list().DrawIndexedInstanced(
                            *idx,
                            *inst,
                            *start_idx,
                            *base_vtx,
                            *start_inst,
                        );
                    }
                }
                if crate::diag_snapshot::is_recording() {
                    crate::cardzones::set_current_forensic_meta(list, |m| {
                        m.kind = crate::diag_snapshot::passes::PassKind::Draw;
                        m.draw_count = m.draw_count.saturating_add(1);
                    });
                }
            }
            MegaDrawTail::DirectMesh { x, y, z } => {
                if !list.coalesce.push_dispatch_mesh(list, *x, *y, *z) {
                    // SAFETY: open list with bound mesh graphics state; `d3d_list_v7()`
                    // materializes any captured stream and inherits `List6::DispatchMesh`.
                    unsafe { list.d3d_list_v7().DispatchMesh(*x, *y, *z) };
                }
                if crate::diag_snapshot::is_recording() {
                    crate::cardzones::set_current_forensic_meta(list, |m| {
                        m.kind = crate::diag_snapshot::passes::PassKind::Mesh;
                        m.draw_count = m.draw_count.saturating_add(1);
                    });
                }
            }
            MegaDrawTail::Indirect {
                buf,
                offset,
                stride,
                kind_u32,
            } => {
                super::indirect_exec::emit_passthrough_indirect(
                    list, *kind_u32, *stride, buf, *offset,
                );
                if crate::diag_snapshot::is_recording() {
                    crate::cardzones::set_current_forensic_meta(list, |m| {
                        m.kind = crate::diag_snapshot::passes::PassKind::IndirectDraw;
                        m.draw_count = m.draw_count.saturating_add(1);
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod fg_hazard_tests {
    use super::classify_stage_fg_hazards;

    #[test]
    fn slot_strides_readonly_and_enumerated_uav_writes_avoid_opaque_write_fence() {
        // 1. Pure read-only shader reading `SLOT_STRIDES` (`t255`): opaque read, zero writes, NOT an OpaqueWriteFence.
        let ro_strides = classify_stage_fg_hazards(
            false, false, false, false, true, false, false, false, false, false, false,
        );
        assert!(ro_strides.reads_opaque);
        assert!(!ro_strides.has_writes);
        assert!(!ro_strides.hard_opaque_write);
        assert!(!ro_strides.dag_opaque_write);

        // 2. Compute shader reading `SLOT_STRIDES` (`t255`) SRVs AND writing statically enumerated table UAVs:
        //    `writes_resource_heap == false`, `has_enumerated_uav == true` -> NOT an OpaqueWriteFence!
        let enum_write = classify_stage_fg_hazards(
            false, false, false, false, true, true, false, false, false, false, true,
        );
        assert!(enum_write.reads_opaque);
        assert!(enum_write.has_writes);
        assert!(!enum_write.hard_opaque_write);
        assert!(!enum_write.dag_opaque_write);

        // 3. Dynamic `RootType::ResourceHeap` UAV write -> MUST be hard & DAG opaque write fence!
        let heap_write = classify_stage_fg_hazards(
            false, false, false, false, true, true, false, false, true, false, true,
        );
        assert!(heap_write.hard_opaque_write);
        assert!(heap_write.dag_opaque_write);
        assert!(heap_write.has_writes);

        // 4. `SLOT_MEMORY` raw-address write -> MUST be hard & DAG opaque write fence!
        let mem_write = classify_stage_fg_hazards(
            true, false, false, false, false, true, true, false, false, false, true,
        );
        assert!(mem_write.hard_opaque_write);
        assert!(mem_write.dag_opaque_write);

        // 5. Write with NO statically enumerated UAV -> fail closed to `dag_opaque_write = true`.
        let unknown_write = classify_stage_fg_hazards(
            false, false, false, false, false, true, false, false, false, false, false,
        );
        assert!(!unknown_write.hard_opaque_write);
        assert!(unknown_write.dag_opaque_write);
    }

    #[test]
    fn first_in_list_recent_cache_matches_full_set_and_resets_per_list() {
        let mut st = super::State::default();
        // First occurrence of each distinct PSO returns true; repeat returns false.
        for p in [0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000] {
            assert!(st.first_in_list(1, p));
            assert!(!st.first_in_list(1, p));
        }
        // Evicted from 4-slot recent array still deduplicated by `kept_pipelines` backing set.
        assert!(!st.first_in_list(1, 0x1000));
        assert!(!st.first_in_list(1, 0x2000));
        // Switching to a new host list resets both recent cache and backing sets.
        assert!(st.first_in_list(2, 0x1000));
        assert!(!st.first_in_list(2, 0x1000));
        // Defensive: zero sentinel never false-hits uninitialized `[0; 4]` slots.
        assert!(st.first_in_list(3, 0));
        assert!(!st.first_in_list(3, 0));
    }
}
