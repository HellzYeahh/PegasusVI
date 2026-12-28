//! O(N) linear-time Omnissiah Frame-Graph DAG compiler (Phase 3).
//!
//! Operates strictly over reusable flat arena `Vec`s and a generation-stamped
//! open-addressed resource slot table — **zero per-frame `HashMap` allocations**
//! once warmed.
//!
//! Three compiler passes run in linear `O(N + E)` time:
//! 1. **Pass 1 — Redundant-Barrier & Duplicate-Clear Pruning:** Elides
//!    dominated global/buffer barriers with no intervening invalidating GPU
//!    work, and elides back-to-back identical whole-resource clears with zero
//!    intervening reads, writes, or walls.
//! 2. **Pass 2 — Maximal Barrier-Free SM Wave Packing:** Partitions nodes
//!    between hard serialization walls (`OpaqueWriteFence`, `opaque_write`,
//!    `GraphicsPass`, `RtBuild`, layout transitions, and `FULL` pipeline syncs)
//!    into minimal-depth barrier-free waves `W_0, W_1, ..., W_k` via Kahn's
//!    topological leveling (`compile`) or state-order-preserving wave packing
//!    (`compile_in_order`), fusing wave-boundary barriers into a single batched
//!    barrier group while enforcing D3D12 `#1334` (at most one buffer barrier
//!    per resource per `Barrier()` call).
//! 3. **Pass 3 — Cold-Wire Extension Hook Dispatch (`hooks::has_hooks()`):**
//!    Compiles to a single predictable untaken atomic branch (`0 ns`, `0 B`
//!    alloc) when no [`crate::hooks::FgPassHook`] is registered.

use crate::hazard::{
    BufferBarrierDesc, access, is_read_access, is_redundant_same_domain_rar, is_write_access,
    merge_same_resource_barrier, sanitize_buffer_barrier, sync, sync_covers,
};
use crate::hooks::{FgCustomDispatch, HookAction};
use crate::scene::FgSceneHandles;
use crate::tags::FgPassTag;

/// Semantic category of one node recorded into [`FgGraph`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FgNodeKind {
    /// Direct compute shader dispatch.
    Dispatch = 0,
    /// Indirect compute dispatch (`ExecuteIndirect`).
    IndirectDispatch = 1,
    /// Graphics draw / mesh dispatch / graphics indirect pass (strictly sequential in Phase 3).
    GraphicsPass = 2,
    /// Raytracing acceleration structure build/refit/copy (hard wall).
    RtBuild = 3,
    /// Buffer or resource copy (`CopyBufferRegion` / `CopyResource`).
    Copy = 4,
    /// Render-target or depth-stencil clear (`ClearRenderTargetView` / `ClearDepthStencilView`).
    Clear = 5,
    /// Standalone or mixed enhanced barrier command.
    BarrierOnly = 6,
    /// Hard serialization wall (raw `SLOT_MEMORY` write, dynamic `SLOT_STRIDES` UAV write,
    /// or untracked resource access). Never reordered across.
    OpaqueWriteFence = 7,
}

/// Compact resource access edge attached to an [`FgNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FgResAccess {
    /// Physical resource identity (e.g., `ID3D12Resource::as_raw() as u64`, or `0` for global).
    pub res_id: u64,
    /// Optional byte offset inside `res_id` when `size != 0` (e.g. a sub-buffer inside
    /// `heapfeed`'s shared graphics-heap buffer). Ignored when `size == 0`.
    pub offset: u64,
    /// Optional byte length inside `res_id`. `0` means the whole resource (conservative).
    pub size: u64,
    /// `true` if the node writes (or read-modifies-writes) `res_id`; `false` for pure reads.
    pub is_write: bool,
    /// `D3D12_BARRIER_SYNC` stage mask for this access.
    pub sync: u32,
    /// `D3D12_BARRIER_ACCESS` mask for this access.
    pub access: u32,
    /// Texture layout before the access (`0` / `COMMON` for buffers).
    pub layout_before: u32,
    /// Texture layout after the access (`0` / `COMMON` for buffers).
    pub layout_after: u32,
}

impl FgResAccess {
    /// Convenience constructor for a whole-buffer read or write access.
    #[inline]
    pub const fn buffer(res_id: u64, is_write: bool, sync_mask: u32, access_mask: u32) -> Self {
        Self {
            res_id,
            offset: 0,
            size: 0,
            is_write,
            sync: sync_mask,
            access: access_mask,
            layout_before: 0,
            layout_after: 0,
        }
    }

    /// Convenience constructor for a sub-range buffer read or write access inside a shared
    /// backing buffer (`size == 0` degrades conservatively to the whole resource).
    #[inline]
    pub const fn buffer_range(
        res_id: u64,
        offset: u64,
        size: u64,
        is_write: bool,
        sync_mask: u32,
        access_mask: u32,
    ) -> Self {
        Self {
            res_id,
            offset: if size == 0 { 0 } else { offset },
            size,
            is_write,
            sync: sync_mask,
            access: access_mask,
            layout_before: 0,
            layout_after: 0,
        }
    }

    /// Convenience constructor for a texture access carrying layout state.
    #[inline]
    pub const fn texture(
        res_id: u64,
        is_write: bool,
        sync_mask: u32,
        access_mask: u32,
        layout_before: u32,
        layout_after: u32,
    ) -> Self {
        Self {
            res_id,
            offset: 0,
            size: 0,
            is_write,
            sync: sync_mask,
            access: access_mask,
            layout_before,
            layout_after,
        }
    }
}

/// Returns `true` iff two byte sub-ranges of the same resource may overlap.
/// A `len == 0` sentinel represents the whole resource and conservatively overlaps everything.
#[inline]
const fn ranges_overlap(off_a: u64, len_a: u64, off_b: u64, len_b: u64) -> bool {
    if len_a == 0 || len_b == 0 {
        return true;
    }
    let end_a = off_a.saturating_add(len_a);
    let end_b = off_b.saturating_add(len_b);
    off_a < end_b && off_b < end_a
}

/// One node recorded into [`FgGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FgNode {
    pub kind: FgNodeKind,
    pub tag: FgPassTag,
    /// Hard zero-false-negative write wall (`SLOT_MEMORY` store/atomic, `ResourceHeap` dynamic UAV
    /// write, or untracked table write).
    pub opaque_write: bool,
    /// True when this node performs at least one GPU memory/image write (even when not an
    /// `OpaqueWriteFence`, so incomplete-access writers still invalidate Pass 1 dominance).
    pub has_writes: bool,
    /// Reads untracked memory (`SLOT_MEMORY`, `SLOT_STRIDES`, or RTAS); depends on all prior
    /// writes in the region and blocks subsequent writes in the same wave.
    pub reads_opaque: bool,
    /// `true` when every GPU resource read or written by this node was completely resolved
    /// into `accesses` (even if `access_len == 0` for a pure-constant dispatch). Only regions
    /// composed exclusively of `accesses_complete` nodes may absorb inter-dispatch barriers.
    pub accesses_complete: bool,
    /// Caller-defined payload range (e.g., slice of commands in `CmdStream`).
    pub payload_start: u32,
    pub payload_len: u32,
    /// Slice into [`FgGraph::accesses`].
    pub access_start: u32,
    pub access_len: u32,
    /// For [`FgNodeKind::BarrierOnly`]: `true` when carrying a global barrier.
    pub barrier_is_global: bool,
    /// For [`FgNodeKind::BarrierOnly`]: `true` when this global barrier originated purely from
    /// resolved title buffer entries (`accesses` holds the provably complete set of target
    /// host buffer `(res_id, offset, size)` spans) and may participate in Phase 3C wave packing.
    pub barrier_is_buffer_global: bool,
    /// For [`FgNodeKind::BarrierOnly`]: before/after sync & access masks.
    pub barrier_sync_before: u32,
    pub barrier_sync_after: u32,
    pub barrier_access_before: u32,
    pub barrier_access_after: u32,
    /// `true` if this node carries a texture layout transition, discard flag, split barrier,
    /// or `SYNC_NONE`/`NO_ACCESS` endpoint (treated as a hard wall).
    pub has_layout_transition: bool,
    /// Non-zero fingerprint for whole-resource [`FgNodeKind::Clear`] deduplication (`0` disables
    /// clear pruning, e.g., partial-rect clears).
    pub clear_fingerprint: u64,
}

impl FgNode {
    #[inline]
    pub const fn is_hard_wall(&self) -> bool {
        if self.opaque_write || self.has_layout_transition {
            return true;
        }
        match self.kind {
            FgNodeKind::OpaqueWriteFence
            | FgNodeKind::GraphicsPass
            | FgNodeKind::RtBuild
            | FgNodeKind::Clear => true,
            FgNodeKind::BarrierOnly => {
                // `FULL` pipeline syncs, split barriers, and NONE/NO_ACCESS endpoints are walls.
                if self.barrier_sync_before == sync::NONE
                    || self.barrier_sync_after == sync::NONE
                    || ((self.barrier_sync_before | self.barrier_sync_after) & sync::SPLIT) != 0
                    || ((self.barrier_access_before | self.barrier_access_after)
                        & access::NO_ACCESS)
                        != 0
                {
                    return true;
                }
                self.barrier_is_global
                    && self.barrier_sync_before == sync::ALL
                    && self.barrier_sync_after == sync::ALL
                    && self.barrier_access_before == access::COMMON
                    && self.barrier_access_after == access::COMMON
            }
            FgNodeKind::Dispatch | FgNodeKind::IndirectDispatch | FgNodeKind::Copy => false,
        }
    }

    #[inline]
    pub const fn is_packable_work(&self) -> bool {
        !self.opaque_write
            && !self.has_layout_transition
            && matches!(
                self.kind,
                FgNodeKind::Dispatch | FgNodeKind::IndirectDispatch | FgNodeKind::Copy
            )
    }
}

/// One synthesized or fused wave-boundary barrier emitted by [`FgGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FgEmittedBarrier {
    /// `0` denotes a global barrier; non-zero denotes a scoped resource barrier on `res_id`.
    pub res_id: u64,
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
}

impl FgEmittedBarrier {
    #[inline]
    pub const fn global(
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
    ) -> Self {
        Self {
            res_id: 0,
            sync_before,
            sync_after,
            access_before,
            access_after,
        }
    }

    #[inline]
    pub const fn buffer(res_id: u64, desc: BufferBarrierDesc) -> Self {
        Self {
            res_id,
            sync_before: desc.sync_before,
            sync_after: desc.sync_after,
            access_before: desc.access_before,
            access_after: desc.access_after,
        }
    }
}

/// One step in the compiled execution plan produced by [`FgGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FgPlanOp {
    /// Execute original node `node_idx` (indexes into [`FgGraph::nodes`]).
    Node(u32),
    /// Emit a single batched `Barrier()` call over `barriers[start .. start + len]`
    /// (deduplicated per resource to uphold D3D12 `#1334`).
    WaveBarrier { start: u32, len: u32 },
    /// Execute a custom dispatch supplied by a registered [`crate::hooks::FgPassHook`].
    CustomDispatch(FgCustomDispatch),
}

/// Compilation options controlling wave-packing order and target queue legality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileOptions {
    /// `true`: full Kahn's topological leveling across the region (may reorder independent
    /// non-adjacent nodes into earlier waves).
    /// `false`: strict in-order wave packing (preserves relative program order of all stateful
    /// commands while sinking/fusing barriers between consecutive independent nodes).
    pub allow_reorder: bool,
    /// `true` when compiling for a `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list.
    pub compute_queue: bool,
    /// `true` to absorb pure-buffer `GlobalBarrier`s carrying complete target `res_id` spans
    /// into compute wave packing (Phase 3C / AegisDAG 2.0, controlled by `PEGASUS_DAG_WAVEPACK`).
    pub allow_buffer_global_wave_pack: bool,
    /// `true` to activate AegisDAG 2.0 Disjoint-UAV Compute Wave-Packing: absorbs untagged
    /// pure-compute UAV/SRV global barriers inside complete compute bursts preceded by a
    /// covering synchronization barrier, eliding intervening UAV drains whenever consecutive
    /// dispatches have provably disjoint RAW/WAR/WAW resource footprints.
    pub allow_disjoint_uav_wave_pack: bool,
    /// `true` to emit coalesced `GlobalBarrier`s at wave boundaries instead of per-resource
    /// `D3D12_BUFFER_BARRIER`s (NVIDIA optimal path when `PEGASUS_FG_SCOPED_BARRIERS` is OFF).
    pub prefer_global_wave_barriers: bool,
    /// Optional dominating global barrier `(sync_before, sync_after, access_before, access_after)`
    /// already active with zero intervening GPU work before node 0 (e.g. from a preceding
    /// `ReplaySegment::Barriers` or previous segment's trailing barrier).
    pub initial_global_dom: Option<(u32, u32, u32, u32)>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            allow_reorder: true,
            compute_queue: false,
            allow_buffer_global_wave_pack: false,
            allow_disjoint_uav_wave_pack: false,
            prefer_global_wave_barriers: false,
            initial_global_dom: None,
        }
    }
}

/// Per-compile statistics returned alongside the compiled plan.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CompileStats {
    pub nodes_compiled: u32,
    pub waves_packed: u32,
    pub barriers_pruned: u32,
    pub clears_pruned: u32,
    pub opaque_fences: u32,
    pub wave_barriers_emitted: u32,
    /// Phase 3C: compute `Dispatch`/`IndirectDispatch` nodes with complete exact accesses.
    pub compute_nodes_tracked: u32,
    /// Phase 3C: pure-buffer global barriers pruned or fused across independent compute waves.
    pub buffer_globals_pruned: u32,
    /// AegisDAG 2.0: untagged pure-compute UAV barriers elided/fused across provably disjoint
    /// compute dispatches inside wave-packed bursts.
    pub uav_barriers_elided: u32,
}

/// Compiled output view borrowed from [`FgGraph`] (zero allocations; reused next frame).
pub struct CompiledPlan<'a> {
    pub nodes: &'a [FgNode],
    pub ops: &'a [FgPlanOp],
    pub barriers: &'a [FgEmittedBarrier],
    pub stats: CompileStats,
}

// ---- O(1) Generation-Stamped Flat Resource Slot Table (Zero Per-Frame HashMap Alloc) ----

#[derive(Clone, Copy, Default)]
struct SlotBucket {
    key: u64,
    slot: u32,
    generation: u32,
}

struct SlotTable {
    buckets: Vec<SlotBucket>,
    mask: usize,
    generation: u32,
    used: u32,
}

impl SlotTable {
    const INITIAL_CAP: usize = 256;

    fn new() -> Self {
        Self {
            buckets: vec![SlotBucket::default(); Self::INITIAL_CAP],
            mask: Self::INITIAL_CAP - 1,
            generation: 1,
            used: 0,
        }
    }

    #[inline]
    fn hash(key: u64) -> usize {
        // Splitmix-style golden-ratio multiply spreads aligned pointer addresses uniformly.
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h ^ (h >> 32)) as usize).wrapping_add((key >> 6) as usize)
    }

    #[inline]
    fn reset(&mut self) {
        self.used = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.buckets.fill(SlotBucket::default());
            self.generation = 1;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.buckets.len() * 2).max(Self::INITIAL_CAP);
        let new_mask = new_cap - 1;
        let cur_gen = self.generation;
        let mut next = vec![SlotBucket::default(); new_cap];
        for b in &self.buckets {
            if b.generation != cur_gen {
                continue;
            }
            let mut idx = Self::hash(b.key) & new_mask;
            while next[idx].generation == cur_gen {
                idx = (idx + 1) & new_mask;
            }
            next[idx] = *b;
        }
        self.buckets = next;
        self.mask = new_mask;
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u32> {
        let cur_gen = self.generation;
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let bucket = self.buckets[idx];
            if bucket.generation != cur_gen {
                return None;
            }
            if bucket.key == key {
                return Some(bucket.slot);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get_or_insert(&mut self, key: u64) -> u32 {
        if ((self.used as usize) + 1) * 2 >= self.buckets.len() {
            self.grow();
        }
        let cur_gen = self.generation;
        let mut idx = Self::hash(key) & self.mask;
        loop {
            let bucket = &mut self.buckets[idx];
            if bucket.generation != cur_gen {
                let slot = self.used;
                self.used += 1;
                *bucket = SlotBucket {
                    key,
                    slot,
                    generation: cur_gen,
                };
                return slot;
            }
            if bucket.key == key {
                return bucket.slot;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy)]
struct ResTrack {
    /// Generation stamp matching `FgGraph::track_gen` for Pass 2 wave leveling.
    wave_gen: u32,
    /// Generation stamp matching `FgGraph::acc_gen` for the per-region
    /// `wave_accesses` intrusive index (independent of Step 3's `emit_gen`).
    acc_gen: u32,
    /// Original `res_id` stored for barrier synthesis.
    res_id: u64,
    /// Highest wave in current packable region that wrote this resource (`u32::MAX` = none).
    last_write_wave: u32,
    /// Highest wave in current packable region that read this resource (`u32::MAX` = none).
    last_read_wave: u32,
    /// Minimum wave in current packable region that wrote this resource (`u32::MAX` = none).
    min_write_wave: u32,
    /// Minimum wave in current packable region that read this resource (`u32::MAX` = none).
    min_read_wave: u32,
    /// Head index into `FgGraph::wave_accesses` for this resource's intrusive list (`u32::MAX` = empty).
    wave_acc_head: u32,
    /// `true` iff any recorded `wave_accesses` entry for this resource in this region had `size != 0`.
    has_subrange: bool,
    /// Accumulated sync/access of writes in `last_write_wave`.
    write_sync: u32,
    write_access: u32,
    /// Accumulated sync/access of reads in `last_read_wave`.
    read_sync: u32,
    read_access: u32,
    /// Highest wave whose write has already been flushed by a wave barrier (`u32::MAX` = none).
    flushed_write_wave: u32,
    /// Highest wave whose read has already been flushed by a wave barrier (`u32::MAX` = none).
    flushed_read_wave: u32,
    /// Highest wave in current packable region that has an active absorbed barrier targeting
    /// this resource (`u32::MAX` = none).
    pending_barrier_wave: u32,
    /// `true` if any active absorbed barrier on this resource carried a finite sub-range
    /// (`size != 0`), requiring exact sub-range overlap checks against `absorbed_barriers`.
    pending_barrier_has_range: bool,
    /// Pass 1 barrier dominance tracking (valid iff `dom_gen == pass1_epoch`).
    dom_gen: u32,
    dom_sync_before: u32,
    dom_sync_after: u32,
    dom_access_before: u32,
    dom_access_after: u32,
    /// `true` iff zero reads AND zero writes touched this resource since the dominating barrier.
    dom_no_work_since: bool,
    /// Pass 1 back-to-back identical clear tracking (valid iff `clear_gen == pass1_epoch`).
    clear_gen: u32,
    clear_fingerprint: u64,
}

impl Default for ResTrack {
    #[inline]
    fn default() -> Self {
        Self {
            wave_gen: 0,
            acc_gen: 0,
            res_id: 0,
            last_write_wave: u32::MAX,
            last_read_wave: u32::MAX,
            min_write_wave: u32::MAX,
            min_read_wave: u32::MAX,
            wave_acc_head: u32::MAX,
            has_subrange: false,
            write_sync: 0,
            write_access: 0,
            read_sync: 0,
            read_access: 0,
            flushed_write_wave: u32::MAX,
            flushed_read_wave: u32::MAX,
            pending_barrier_wave: u32::MAX,
            pending_barrier_has_range: false,
            dom_gen: 0,
            dom_sync_before: 0,
            dom_sync_after: 0,
            dom_access_before: 0,
            dom_access_after: 0,
            dom_no_work_since: false,
            clear_gen: 0,
            clear_fingerprint: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum RegionItem {
    Work(u32),
    Barrier(u32),
}

#[derive(Clone, Copy)]
struct AbsorbedBarrier {
    node_idx: u32,
    barrier_wave: u32,
    done: bool,
    /// `true` for an AegisDAG 2.0 untagged pure-compute UAV barrier promoted under
    /// pre-region barrier dominance; triggers strictly on RAW/WAR/WAW resource overlap.
    is_disjoint_uav: bool,
}

#[derive(Clone, Copy, Default)]
struct GlobalDom {
    active: bool,
    no_work_since: bool,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

/// Reusable linear-time frame-graph DAG compiler arena.
pub struct FgGraph {
    nodes: Vec<FgNode>,
    accesses: Vec<FgResAccess>,
    slots: SlotTable,
    tracks: Vec<ResTrack>,
    track_gen: u32,
    acc_gen: u32,
    pass1_epoch: u32,
    pruned: Vec<bool>,
    node_wave: Vec<u32>,
    region_items: Vec<RegionItem>,
    region_work: Vec<u32>,
    region_barriers: Vec<u32>,
    absorbed_barriers: Vec<AbsorbedBarrier>,
    /// Flat per-region ledger of `(assigned_wave, access)` entries for exact sub-range
    /// RAW/WAR/WAW disjointness proofs in AegisDAG 2.0 (reused across frames, zero alloc).
    wave_accesses: Vec<(u32, FgResAccess)>,
    /// Intrusive per-resource next pointers parallel to `wave_accesses` (`u32::MAX` = end).
    wave_acc_next: Vec<u32>,
    wave_counts: Vec<u32>,
    wave_offsets: Vec<u32>,
    sorted_work: Vec<u32>,
    dirty_slots: Vec<u32>,
    pending_barriers: Vec<FgEmittedBarrier>,
    plan_ops: Vec<FgPlanOp>,
    plan_barriers: Vec<FgEmittedBarrier>,
}

impl Default for FgGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl FgGraph {
    /// Creates an empty reusable DAG compiler arena.
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(64),
            accesses: Vec::with_capacity(256),
            slots: SlotTable::new(),
            tracks: Vec::with_capacity(128),
            track_gen: 1,
            acc_gen: 1,
            pass1_epoch: 1,
            pruned: Vec::with_capacity(64),
            node_wave: Vec::with_capacity(64),
            region_items: Vec::with_capacity(96),
            region_work: Vec::with_capacity(64),
            region_barriers: Vec::with_capacity(32),
            absorbed_barriers: Vec::with_capacity(32),
            wave_accesses: Vec::with_capacity(128),
            wave_acc_next: Vec::with_capacity(128),
            wave_counts: Vec::with_capacity(16),
            wave_offsets: Vec::with_capacity(16),
            sorted_work: Vec::with_capacity(64),
            dirty_slots: Vec::with_capacity(64),
            pending_barriers: Vec::with_capacity(32),
            plan_ops: Vec::with_capacity(128),
            plan_barriers: Vec::with_capacity(64),
        }
    }

    /// Resets the graph for the next command stream / frame while retaining all heap capacities.
    #[inline]
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.accesses.clear();
        self.slots.reset();
        self.pruned.clear();
        self.node_wave.clear();
        self.region_items.clear();
        self.region_work.clear();
        self.region_barriers.clear();
        self.absorbed_barriers.clear();
        self.wave_accesses.clear();
        self.wave_acc_next.clear();
        self.wave_counts.clear();
        self.wave_offsets.clear();
        self.sorted_work.clear();
        self.dirty_slots.clear();
        self.pending_barriers.clear();
        self.plan_ops.clear();
        self.plan_barriers.clear();
        self.bump_track_gen();
        self.bump_acc_gen();
        self.bump_pass1_epoch();
    }

    #[inline]
    fn bump_track_gen(&mut self) {
        self.track_gen = self.track_gen.wrapping_add(1);
        if self.track_gen == 0 {
            for t in &mut self.tracks {
                t.wave_gen = 0;
            }
            self.track_gen = 1;
        }
    }

    #[inline]
    fn bump_acc_gen(&mut self) {
        self.acc_gen = self.acc_gen.wrapping_add(1);
        if self.acc_gen == 0 {
            for t in &mut self.tracks {
                t.acc_gen = 0;
            }
            self.acc_gen = 1;
        }
    }

    /// Returns `true` iff any prior recorded access on `tracks[slot]` in the current region
    /// (`tr.acc_gen == region_acc_gen`) occurred at wave `<= max_wave`, conflicts in RAW/WAR/WAW
    /// with `acc`, and overlaps `acc`'s byte range.
    ///
    /// Runs in O(1) for whole-resource accesses (and fast-rejects in O(1) when no conflicting
    /// access exists at or before `max_wave`), falling back to an O(K_res) walk strictly over
    /// `acc.res_id`'s intrusive list for sub-range accesses.
    #[inline]
    fn has_prior_wave_overlap_slot(
        &self,
        slot: usize,
        region_acc_gen: u32,
        acc: FgResAccess,
        max_wave: u32,
    ) -> bool {
        let tr = self.tracks[slot];
        if tr.acc_gen != region_acc_gen {
            return false;
        }
        let has_in_window = (tr.min_write_wave != u32::MAX && tr.min_write_wave <= max_wave)
            || (acc.is_write && tr.min_read_wave != u32::MAX && tr.min_read_wave <= max_wave);
        if !has_in_window {
            return false;
        }
        if !tr.has_subrange || acc.size == 0 {
            return true;
        }
        let mut idx = tr.wave_acc_head;
        while idx != u32::MAX {
            let (pw, pa) = self.wave_accesses[idx as usize];
            if pw <= max_wave
                && (pa.is_write || acc.is_write)
                && ranges_overlap(pa.offset, pa.size, acc.offset, acc.size)
            {
                return true;
            }
            idx = self.wave_acc_next[idx as usize];
        }
        false
    }

    /// Keyed wrapper over [`Self::has_prior_wave_overlap_slot`] for Step 3a wave-boundary checks.
    #[inline]
    fn has_prior_wave_overlap(&self, region_acc_gen: u32, acc: FgResAccess, max_wave: u32) -> bool {
        let Some(slot) = self.slots.get(acc.res_id) else {
            return false;
        };
        self.has_prior_wave_overlap_slot(slot as usize, region_acc_gen, acc, max_wave)
    }

    #[inline]
    fn bump_pass1_epoch(&mut self) {
        self.pass1_epoch = self.pass1_epoch.wrapping_add(1);
        if self.pass1_epoch == 0 {
            for t in &mut self.tracks {
                t.dom_gen = 0;
                t.clear_gen = 0;
            }
            self.pass1_epoch = 1;
        }
    }

    #[inline]
    fn ensure_slot(&mut self, res_id: u64) -> u32 {
        let slot = self.slots.get_or_insert(res_id);
        let idx = slot as usize;
        if idx >= self.tracks.len() {
            self.tracks.resize(idx + 1, ResTrack::default());
        }
        slot
    }

    /// Returns the recorded nodes slice.
    #[inline]
    pub fn nodes(&self) -> &[FgNode] {
        &self.nodes
    }

    /// Returns the access slice for `node`.
    #[inline]
    pub fn node_accesses(&self, node: &FgNode) -> &[FgResAccess] {
        let start = node.access_start as usize;
        let end = start + node.access_len as usize;
        &self.accesses[start..end]
    }

    /// Appends a work or wall node with explicit resource accesses, returning its node index.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_node(
        &mut self,
        kind: FgNodeKind,
        tag: FgPassTag,
        opaque_write: bool,
        reads_opaque: bool,
        payload_start: u32,
        payload_len: u32,
        accesses: &[FgResAccess],
    ) -> u32 {
        let complete = !opaque_write
            && kind != FgNodeKind::OpaqueWriteFence
            && !reads_opaque
            && !accesses.is_empty();
        self.push_node_tracked(
            kind,
            tag,
            opaque_write,
            reads_opaque,
            complete,
            payload_start,
            payload_len,
            accesses,
        )
    }

    /// Appends a work or wall node with explicit `accesses_complete` tracking metadata.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_node_tracked(
        &mut self,
        kind: FgNodeKind,
        tag: FgPassTag,
        opaque_write: bool,
        reads_opaque: bool,
        accesses_complete: bool,
        payload_start: u32,
        payload_len: u32,
        accesses: &[FgResAccess],
    ) -> u32 {
        let has_writes = opaque_write || accesses.iter().any(|a| a.is_write);
        self.push_node_classified(
            kind,
            tag,
            opaque_write,
            has_writes,
            reads_opaque,
            accesses_complete,
            payload_start,
            payload_len,
            accesses,
        )
    }

    /// Appends a work or wall node with explicit write classification (`opaque_write` vs
    /// statically-known non-opaque `has_writes`) and `accesses_complete` tracking metadata.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_node_classified(
        &mut self,
        kind: FgNodeKind,
        tag: FgPassTag,
        opaque_write: bool,
        has_writes: bool,
        reads_opaque: bool,
        accesses_complete: bool,
        payload_start: u32,
        payload_len: u32,
        accesses: &[FgResAccess],
    ) -> u32 {
        let access_start = self.accesses.len() as u32;
        self.accesses.extend_from_slice(accesses);
        let idx = self.nodes.len() as u32;
        let is_opaque = opaque_write || kind == FgNodeKind::OpaqueWriteFence;
        let writes_any = is_opaque || has_writes || accesses.iter().any(|a| a.is_write);
        self.nodes.push(FgNode {
            kind,
            tag,
            opaque_write: is_opaque,
            has_writes: writes_any,
            reads_opaque,
            accesses_complete: accesses_complete && !is_opaque && !reads_opaque,
            payload_start,
            payload_len,
            access_start,
            access_len: accesses.len() as u32,
            barrier_is_global: false,
            barrier_is_buffer_global: false,
            barrier_sync_before: 0,
            barrier_sync_after: 0,
            barrier_access_before: 0,
            barrier_access_after: 0,
            has_layout_transition: false,
            clear_fingerprint: 0,
        });
        idx
    }

    /// Appends a [`FgNodeKind::Clear`] node with a whole-resource clear fingerprint (`0` for partial rect).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_clear(
        &mut self,
        tag: FgPassTag,
        res_id: u64,
        clear_fingerprint: u64,
        sync_mask: u32,
        access_mask: u32,
        payload_start: u32,
        payload_len: u32,
    ) -> u32 {
        let access_start = self.accesses.len() as u32;
        if res_id != 0 {
            self.accesses
                .push(FgResAccess::buffer(res_id, true, sync_mask, access_mask));
        }
        let access_len = (self.accesses.len() as u32) - access_start;
        let idx = self.nodes.len() as u32;
        self.nodes.push(FgNode {
            kind: FgNodeKind::Clear,
            tag,
            opaque_write: false,
            has_writes: true,
            reads_opaque: false,
            accesses_complete: false,
            payload_start,
            payload_len,
            access_start,
            access_len,
            barrier_is_global: false,
            barrier_is_buffer_global: false,
            barrier_sync_before: 0,
            barrier_sync_after: 0,
            barrier_access_before: 0,
            barrier_access_after: 0,
            has_layout_transition: false,
            clear_fingerprint,
        });
        idx
    }

    /// Appends a [`FgNodeKind::BarrierOnly`] node carrying global, buffer, and/or texture entries.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_barrier(
        &mut self,
        is_global: bool,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        has_layout_transition: bool,
        payload_start: u32,
        payload_len: u32,
        resources: &[FgResAccess],
    ) -> u32 {
        let access_start = self.accesses.len() as u32;
        self.accesses.extend_from_slice(resources);
        let idx = self.nodes.len() as u32;
        self.nodes.push(FgNode {
            kind: FgNodeKind::BarrierOnly,
            tag: FgPassTag::Unknown,
            opaque_write: false,
            has_writes: false,
            reads_opaque: false,
            accesses_complete: false,
            payload_start,
            payload_len,
            access_start,
            access_len: resources.len() as u32,
            barrier_is_global: is_global,
            barrier_is_buffer_global: false,
            barrier_sync_before: sync_before,
            barrier_sync_after: sync_after,
            barrier_access_before: access_before,
            barrier_access_after: access_after,
            has_layout_transition,
            clear_fingerprint: 0,
        });
        idx
    }

    /// Appends a pure-buffer [`FgNodeKind::BarrierOnly`] global barrier carrying the provably
    /// complete set of target host buffer `(res_id, offset, size)` spans (Phase 3C).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn push_buffer_global_barrier(
        &mut self,
        sync_before: u32,
        sync_after: u32,
        access_before: u32,
        access_after: u32,
        payload_start: u32,
        payload_len: u32,
        targets: &[FgResAccess],
    ) -> u32 {
        let access_start = self.accesses.len() as u32;
        self.accesses.extend_from_slice(targets);
        let idx = self.nodes.len() as u32;
        let is_tagged = !targets.is_empty() && targets.iter().all(|a| a.res_id != 0);
        self.nodes.push(FgNode {
            kind: FgNodeKind::BarrierOnly,
            tag: FgPassTag::Unknown,
            opaque_write: false,
            has_writes: false,
            reads_opaque: false,
            accesses_complete: false,
            payload_start,
            payload_len,
            access_start,
            access_len: if is_tagged { targets.len() as u32 } else { 0 },
            barrier_is_global: true,
            barrier_is_buffer_global: is_tagged,
            barrier_sync_before: sync_before,
            barrier_sync_after: sync_after,
            barrier_access_before: access_before,
            barrier_access_after: access_after,
            has_layout_transition: false,
            clear_fingerprint: 0,
        });
        idx
    }

    /// Compiles the recorded graph using default Kahn's topological wave packing.
    pub fn compile(&mut self) -> CompiledPlan<'_> {
        let scene = FgSceneHandles::default();
        self.compile_with_options(CompileOptions::default(), &scene)
    }

    /// Compiles the recorded graph using state-safe in-order wave packing (`allow_reorder = false`).
    pub fn compile_in_order(&mut self, compute_queue: bool) -> CompiledPlan<'_> {
        let scene = FgSceneHandles::default();
        self.compile_with_options(
            CompileOptions {
                allow_reorder: false,
                compute_queue,
                allow_buffer_global_wave_pack: false,
                allow_disjoint_uav_wave_pack: false,
                prefer_global_wave_barriers: false,
                initial_global_dom: None,
            },
            &scene,
        )
    }

    /// Compiles the recorded graph using Phase 3C / AegisDAG 2.0 in-order SM wave packing
    /// with configurable pure-buffer global & disjoint-UAV barrier absorption.
    pub fn compile_in_order_wave_pack(
        &mut self,
        compute_queue: bool,
        allow_buffer_global_wave_pack: bool,
        prefer_global_wave_barriers: bool,
    ) -> CompiledPlan<'_> {
        self.compile_in_order_aegis_v2(
            compute_queue,
            allow_buffer_global_wave_pack,
            prefer_global_wave_barriers,
            None,
        )
    }

    /// Compiles the recorded graph using AegisDAG 2.0 in-order SM wave packing, optionally
    /// seeded with a dominating cross-segment global barrier (`initial_global_dom`).
    pub fn compile_in_order_aegis_v2(
        &mut self,
        compute_queue: bool,
        allow_wave_pack: bool,
        prefer_global_wave_barriers: bool,
        initial_global_dom: Option<(u32, u32, u32, u32)>,
    ) -> CompiledPlan<'_> {
        let scene = FgSceneHandles::default();
        self.compile_with_options(
            CompileOptions {
                allow_reorder: false,
                compute_queue,
                allow_buffer_global_wave_pack: allow_wave_pack,
                allow_disjoint_uav_wave_pack: allow_wave_pack,
                prefer_global_wave_barriers,
                initial_global_dom,
            },
            &scene,
        )
    }

    /// Runs Passes 1, 2, and 3 over all recorded nodes and returns the compiled execution plan.
    pub fn compile_with_options(
        &mut self,
        opts: CompileOptions,
        scene: &FgSceneHandles,
    ) -> CompiledPlan<'_> {
        let _inq = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::FramegraphCompile,
            "FgGraph::compile",
            self.nodes.len() as u64,
        );
        let n = self.nodes.len();
        self.plan_ops.clear();
        self.plan_barriers.clear();
        if n == 0 {
            return CompiledPlan {
                nodes: &self.nodes,
                ops: &self.plan_ops,
                barriers: &self.plan_barriers,
                stats: CompileStats::default(),
            };
        }

        self.pruned.clear();
        self.pruned.resize(n, false);
        self.node_wave.clear();
        self.node_wave.resize(n, 0);

        let mut stats = CompileStats {
            nodes_compiled: n as u32,
            ..CompileStats::default()
        };

        // ---- Pass 1: Redundant-Barrier & Duplicate-Clear Pruning ----
        self.run_pass1_prune(&mut stats);

        // ---- Pass 2 + Pass 3: Region Partitioning, Wave Packing, & Hook Dispatch ----
        let has_hooks = crate::hooks::has_hooks();
        let mut pre_region_dom = match opts.initial_global_dom {
            Some((sb, sa, ab, aa)) => GlobalDom {
                active: true,
                no_work_since: true,
                sync_before: sb,
                sync_after: sa,
                access_before: ab,
                access_after: aa,
            },
            None => GlobalDom::default(),
        };
        let mut i = 0usize;
        while i < n {
            if self.pruned[i] {
                i += 1;
                continue;
            }
            let node = self.nodes[i];
            if node.is_hard_wall() {
                if node.opaque_write || node.kind == FgNodeKind::OpaqueWriteFence {
                    stats.opaque_fences += 1;
                }
                self.emit_single_node(i as u32, has_hooks, scene);
                // Track dominating full global barriers across hard walls so an immediately
                // following disjoint compute burst knows all pre-burst writes are visible.
                if node.kind == FgNodeKind::BarrierOnly
                    && node.barrier_is_global
                    && !node.has_layout_transition
                    && is_prunable_barrier(&node)
                {
                    record_dom_global(
                        &mut pre_region_dom,
                        node.barrier_sync_before,
                        node.barrier_sync_after,
                        node.barrier_access_before,
                        node.barrier_access_after,
                    );
                } else {
                    pre_region_dom.active = false;
                }
                i += 1;
                continue;
            }

            // Consecutive standalone non-wall barriers (with no preceding work in this region)
            // are fused in place and emitted STRICTLY BEFORE any subsequent work node so a
            // pre-region barrier is never sunk past its downstream consumer.
            self.region_items.clear();
            self.region_work.clear();
            self.region_barriers.clear();
            self.absorbed_barriers.clear();
            if node.kind == FgNodeKind::BarrierOnly {
                while i < n {
                    if self.pruned[i] {
                        i += 1;
                        continue;
                    }
                    let cur = self.nodes[i];
                    if cur.kind == FgNodeKind::BarrierOnly && !cur.is_hard_wall() {
                        if cur.barrier_is_global
                            && !cur.barrier_is_buffer_global
                            && is_prunable_barrier(&cur)
                        {
                            record_dom_global(
                                &mut pre_region_dom,
                                cur.barrier_sync_before,
                                cur.barrier_sync_after,
                                cur.barrier_access_before,
                                cur.barrier_access_after,
                            );
                        }
                        self.region_barriers.push(i as u32);
                        i += 1;
                    } else {
                        break;
                    }
                }
                self.compile_packable_region(opts, has_hooks, scene, &mut stats);
                continue;
            }

            // Gather maximal contiguous packable work region up to the next hard wall or
            // non-absorbable barrier. Scoped buffer barriers, tagged pure-buffer global barriers,
            // and (under AegisDAG 2.0 `allow_disjoint_uav_wave_pack`) untagged pure-compute
            // UAV barriers strictly covered by `region_entry_dom` are absorbed in program order.
            let region_entry_dom = pre_region_dom;
            let mut region_all_complete = true;
            while i < n {
                if self.pruned[i] {
                    i += 1;
                    continue;
                }
                let cur = self.nodes[i];
                if cur.is_hard_wall() {
                    break;
                }
                if cur.is_packable_work() {
                    let is_complete = cur.accesses_complete && !cur.reads_opaque;
                    if !is_complete && !self.region_barriers.is_empty() {
                        break;
                    }
                    region_all_complete &= is_complete;
                    if matches!(
                        cur.kind,
                        FgNodeKind::Dispatch | FgNodeKind::IndirectDispatch
                    ) && cur.accesses_complete
                    {
                        stats.compute_nodes_tracked += 1;
                    }
                    self.region_work.push(i as u32);
                    self.region_items.push(RegionItem::Work(i as u32));
                } else if cur.kind == FgNodeKind::BarrierOnly {
                    let acc_len = cur.access_len as usize;
                    let absorbable_scoped = !cur.barrier_is_global && acc_len > 0;
                    let absorbable_buf_global = opts.allow_buffer_global_wave_pack
                        && cur.barrier_is_buffer_global
                        && acc_len > 0;
                    let absorbable_disjoint_uav = opts.allow_disjoint_uav_wave_pack
                        && is_disjoint_uav_barrier_eligible(&cur)
                        && region_entry_dom.active
                        && barrier_dominates(
                            region_entry_dom.sync_before,
                            region_entry_dom.sync_after,
                            region_entry_dom.access_before,
                            region_entry_dom.access_after,
                            true,
                            cur.barrier_sync_before,
                            cur.barrier_sync_after,
                            cur.barrier_access_before,
                            cur.barrier_access_after,
                        );
                    if !(region_all_complete
                        && (absorbable_scoped || absorbable_buf_global || absorbable_disjoint_uav))
                    {
                        break;
                    }
                    self.region_barriers.push(i as u32);
                    self.region_items.push(RegionItem::Barrier(i as u32));
                } else {
                    break;
                }
                i += 1;
            }

            let ops_before = self.plan_ops.len();
            self.compile_packable_region(opts, has_hooks, scene, &mut stats);
            // Update `pre_region_dom` from the final emitted op of the compiled region.
            pre_region_dom.active = false;
            if self.plan_ops.len() > ops_before
                && let Some(&FgPlanOp::WaveBarrier { start, len }) = self.plan_ops.last()
            {
                let bs = start as usize;
                let be = bs + len as usize;
                for eb in &self.plan_barriers[bs..be] {
                    if eb.res_id == 0 {
                        record_dom_global(
                            &mut pre_region_dom,
                            eb.sync_before,
                            eb.sync_after,
                            eb.access_before,
                            eb.access_after,
                        );
                    }
                }
            }
        }

        CompiledPlan {
            nodes: &self.nodes,
            ops: &self.plan_ops,
            barriers: &self.plan_barriers,
            stats,
        }
    }

    /// Pass 1: Linear-time redundant dominating-barrier pruning and back-to-back
    /// identical whole-resource clear pruning.
    fn run_pass1_prune(&mut self, stats: &mut CompileStats) {
        self.bump_pass1_epoch();
        let mut global_dom = GlobalDom::default();
        let n = self.nodes.len();

        for idx in 0..n {
            let node = self.nodes[idx];
            match node.kind {
                FgNodeKind::BarrierOnly => {
                    if node.has_layout_transition || !is_prunable_barrier(&node) {
                        // Layout transition / discard / split / NONE / NO_ACCESS: invalidate dominance.
                        global_dom.active = false;
                        self.bump_pass1_epoch();
                        continue;
                    }
                    // Strictly same-domain, covered-stage Read-After-Read non-layout barrier:
                    // zero writes, no new read cache domain, and no new consumer stage.
                    if is_redundant_same_domain_rar(
                        node.barrier_sync_before,
                        node.barrier_sync_after,
                        node.barrier_access_before,
                        node.barrier_access_after,
                    ) {
                        self.pruned[idx] = true;
                        stats.barriers_pruned += 1;
                        if node.barrier_is_buffer_global {
                            stats.buffer_globals_pruned += 1;
                        }
                        continue;
                    }
                    let acc_start = node.access_start as usize;
                    let acc_len = node.access_len as usize;

                    if node.barrier_is_global && !node.barrier_is_buffer_global && acc_len == 0 {
                        let next_sb = node.barrier_sync_before;
                        let next_sa = node.barrier_sync_after;
                        let next_ab = node.barrier_access_before;
                        let next_aa = node.barrier_access_after;
                        if global_dom.active
                            && barrier_dominates(
                                global_dom.sync_before,
                                global_dom.sync_after,
                                global_dom.access_before,
                                global_dom.access_after,
                                global_dom.no_work_since,
                                next_sb,
                                next_sa,
                                next_ab,
                                next_aa,
                            )
                        {
                            self.pruned[idx] = true;
                            stats.barriers_pruned += 1;
                            continue;
                        }
                        // Record new global dominance (strengthen if no work intervened).
                        if global_dom.active && global_dom.no_work_since {
                            global_dom.sync_before = join_sync(global_dom.sync_before, next_sb);
                            global_dom.sync_after = join_sync(global_dom.sync_after, next_sa);
                            global_dom.access_before =
                                join_access_safe(global_dom.access_before, next_ab);
                            global_dom.access_after =
                                join_access_safe(global_dom.access_after, next_aa);
                        } else {
                            global_dom = GlobalDom {
                                active: true,
                                no_work_since: true,
                                sync_before: next_sb,
                                sync_after: next_sa,
                                access_before: next_ab,
                                access_after: next_aa,
                            };
                        }
                    } else if (!node.barrier_is_global || node.barrier_is_buffer_global)
                        && acc_len > 0
                    {
                        // Resource-scoped buffer barrier(s) or tagged pure-buffer global barrier:
                        // prune iff EVERY target resource is strictly dominated by either
                        // `global_dom` or a prior whole-resource barrier on that resource.
                        // Never promote a `barrier_is_buffer_global` into `global_dom`, because
                        // Pass 2 may sink/reorder it relative to unrelated resources.
                        let epoch = self.pass1_epoch;
                        let mut all_dominated = true;
                        for k in 0..acc_len {
                            let acc = self.accesses[acc_start + k];
                            if acc.res_id == 0 || acc.layout_before != acc.layout_after {
                                all_dominated = false;
                                break;
                            }
                            let nb = node.barrier_sync_before;
                            let na = node.barrier_sync_after;
                            let nab = node.barrier_access_before;
                            let naa = node.barrier_access_after;
                            let dom_by_global = global_dom.active
                                && barrier_dominates(
                                    global_dom.sync_before,
                                    global_dom.sync_after,
                                    global_dom.access_before,
                                    global_dom.access_after,
                                    global_dom.no_work_since,
                                    nb,
                                    na,
                                    nab,
                                    naa,
                                );
                            if dom_by_global {
                                continue;
                            }
                            let slot = self.ensure_slot(acc.res_id) as usize;
                            let tr = self.tracks[slot];
                            let dom_by_res = tr.dom_gen == epoch
                                && barrier_dominates(
                                    tr.dom_sync_before,
                                    tr.dom_sync_after,
                                    tr.dom_access_before,
                                    tr.dom_access_after,
                                    tr.dom_no_work_since,
                                    nb,
                                    na,
                                    nab,
                                    naa,
                                );
                            if !dom_by_res {
                                all_dominated = false;
                                break;
                            }
                        }
                        if all_dominated {
                            self.pruned[idx] = true;
                            stats.barriers_pruned += 1;
                            if node.barrier_is_buffer_global {
                                stats.buffer_globals_pruned += 1;
                            }
                            continue;
                        }
                        // Update per-resource dominance stamps only for whole-resource entries
                        // (`acc.size == 0`) so a sub-range barrier never falsely dominates a
                        // disjoint sub-range barrier on the same shared heap buffer.
                        let nb = node.barrier_sync_before;
                        let na = node.barrier_sync_after;
                        let nab = node.barrier_access_before;
                        let naa = node.barrier_access_after;
                        for k in 0..acc_len {
                            let acc = self.accesses[acc_start + k];
                            if acc.res_id == 0 || acc.size != 0 {
                                continue;
                            }
                            let slot = self.ensure_slot(acc.res_id) as usize;
                            let tr = &mut self.tracks[slot];
                            if tr.dom_gen == epoch && tr.dom_no_work_since {
                                tr.dom_sync_before = join_sync(tr.dom_sync_before, nb);
                                tr.dom_sync_after = join_sync(tr.dom_sync_after, na);
                                tr.dom_access_before = join_access_safe(tr.dom_access_before, nab);
                                tr.dom_access_after = join_access_safe(tr.dom_access_after, naa);
                            } else {
                                tr.dom_gen = epoch;
                                tr.dom_no_work_since = true;
                                tr.dom_sync_before = nb;
                                tr.dom_sync_after = na;
                                tr.dom_access_before = nab;
                                tr.dom_access_after = naa;
                            }
                        }
                    } else {
                        // Mixed global + resources: keep conservatively and invalidate prior dominance.
                        global_dom.active = false;
                    }
                }
                FgNodeKind::Clear => {
                    global_dom.active = false;
                    let acc_start = node.access_start as usize;
                    let acc_len = node.access_len as usize;
                    if node.clear_fingerprint != 0 && acc_len == 1 {
                        let res_id = self.accesses[acc_start].res_id;
                        if res_id != 0 {
                            let slot = self.ensure_slot(res_id) as usize;
                            let epoch = self.pass1_epoch;
                            let tr = &mut self.tracks[slot];
                            if tr.clear_gen == epoch
                                && tr.clear_fingerprint == node.clear_fingerprint
                            {
                                self.pruned[idx] = true;
                                stats.clears_pruned += 1;
                                continue;
                            }
                            tr.clear_gen = epoch;
                            tr.clear_fingerprint = node.clear_fingerprint;
                            tr.dom_gen = 0;
                            continue;
                        }
                    }
                    // Untracked or partial-rect clear invalidates all resource clear/dom states.
                    self.bump_pass1_epoch();
                }
                FgNodeKind::OpaqueWriteFence | FgNodeKind::GraphicsPass | FgNodeKind::RtBuild => {
                    // Hard serialization walls invalidate all barrier & clear dominance.
                    global_dom.active = false;
                    self.bump_pass1_epoch();
                }
                FgNodeKind::Dispatch | FgNodeKind::IndirectDispatch | FgNodeKind::Copy => {
                    if node.opaque_write || (node.has_writes && !node.accesses_complete) {
                        global_dom.active = false;
                        self.bump_pass1_epoch();
                        continue;
                    }
                    let acc_start = node.access_start as usize;
                    let acc_len = node.access_len as usize;
                    let mut wrote_any = false;
                    for k in 0..acc_len {
                        let acc = self.accesses[acc_start + k];
                        if acc.res_id == 0 {
                            wrote_any |= acc.is_write;
                            continue;
                        }
                        let slot = self.ensure_slot(acc.res_id) as usize;
                        let tr = &mut self.tracks[slot];
                        tr.clear_gen = 0;
                        if acc.is_write {
                            wrote_any = true;
                            tr.dom_gen = 0;
                        } else {
                            tr.dom_no_work_since = false;
                        }
                    }
                    if node.reads_opaque {
                        // Opaque reads may read any previously cleared target.
                        self.bump_pass1_epoch();
                        global_dom.no_work_since = false;
                    }
                    if wrote_any {
                        global_dom.active = false;
                    } else {
                        global_dom.no_work_since = false;
                    }
                }
            }
        }
    }

    /// Pass 2: Packs a maximal contiguous region of work & non-wall barrier nodes into
    /// barrier-free SM waves `W_0, W_1, ..., W_k`.
    fn compile_packable_region(
        &mut self,
        opts: CompileOptions,
        has_hooks: bool,
        scene: &FgSceneHandles,
        stats: &mut CompileStats,
    ) {
        let work_len = self.region_work.len();
        if work_len == 0 {
            // Only non-wall barrier nodes remained in this segment: coalesce/emit them once.
            self.emit_standalone_region_barriers(opts, stats);
            return;
        }
        if work_len == 1 && self.region_barriers.is_empty() {
            // Single work node with zero absorbed barriers: emit in O(1) without wave-table churn.
            stats.waves_packed += 1;
            let node_idx = self.region_work[0];
            self.emit_single_node(node_idx, has_hooks, scene);
            return;
        }

        self.bump_track_gen();
        let cur_gen = self.track_gen;
        self.bump_acc_gen();
        let region_acc_gen = self.acc_gen;
        let mut region_last_write_wave = u32::MAX;
        let mut region_last_untracked_write_wave = u32::MAX;
        let mut region_last_opaque_read_wave = u32::MAX;
        let mut latest_absorbed_barrier_wave = u32::MAX;
        let mut latest_disjoint_uav_wave = u32::MAX;
        let mut cur_wave = 0u32;
        let mut max_wave = 0u32;
        self.absorbed_barriers.clear();
        self.wave_accesses.clear();
        self.wave_acc_next.clear();

        // 1. O(N + E) program-order wave leveling with exact per-barrier pending-wave tracking.
        //    - Under `allow_reorder == true`: full Kahn leveling over RAW/WAR/WAW + pending barriers.
        //    - Under `allow_reorder == false` (in-order CmdStream): monotonic greedy wave packing
        //      driven by active absorbed barriers, exact RAW/WAR/WAW sub-range conflicts for
        //      AegisDAG 2.0 disjoint-UAV barriers, and `INDIRECT_ARGUMENT` RAW hazards.
        let items_len = self.region_items.len();
        for ii in 0..items_len {
            match self.region_items[ii] {
                RegionItem::Barrier(bar_idx) => {
                    let b_node = self.nodes[bar_idx as usize];
                    let acc_start = b_node.access_start as usize;
                    let acc_len = b_node.access_len as usize;
                    let is_disjoint_uav = b_node.barrier_is_global
                        && !b_node.barrier_is_buffer_global
                        && acc_len == 0;

                    let barrier_wave = if opts.allow_reorder {
                        let mut bw = 0u32;
                        if is_disjoint_uav {
                            if region_last_write_wave != u32::MAX {
                                bw = bw.max(region_last_write_wave);
                            }
                        } else {
                            for k in 0..acc_len {
                                let acc = self.accesses[acc_start + k];
                                if acc.res_id == 0 {
                                    continue;
                                }
                                if let Some(slot) = self.slots.get(acc.res_id) {
                                    let tr = self.tracks[slot as usize];
                                    if tr.wave_gen == cur_gen {
                                        if tr.last_write_wave != u32::MAX {
                                            bw = bw.max(tr.last_write_wave);
                                        }
                                        if tr.last_read_wave != u32::MAX {
                                            bw = bw.max(tr.last_read_wave);
                                        }
                                    }
                                }
                            }
                        }
                        bw
                    } else {
                        cur_wave
                    };

                    self.absorbed_barriers.push(AbsorbedBarrier {
                        node_idx: bar_idx,
                        barrier_wave,
                        done: false,
                        is_disjoint_uav,
                    });
                    latest_absorbed_barrier_wave = if latest_absorbed_barrier_wave == u32::MAX {
                        barrier_wave
                    } else {
                        latest_absorbed_barrier_wave.max(barrier_wave)
                    };
                    if is_disjoint_uav {
                        latest_disjoint_uav_wave = if latest_disjoint_uav_wave == u32::MAX {
                            barrier_wave
                        } else {
                            latest_disjoint_uav_wave.max(barrier_wave)
                        };
                    }

                    for k in 0..acc_len {
                        let acc = self.accesses[acc_start + k];
                        if acc.res_id == 0 {
                            continue;
                        }
                        let slot = self.ensure_slot(acc.res_id) as usize;
                        let tr = &mut self.tracks[slot];
                        if tr.wave_gen != cur_gen {
                            reset_wave_track(tr, cur_gen, acc.res_id);
                        }
                        tr.pending_barrier_wave = if tr.pending_barrier_wave == u32::MAX {
                            barrier_wave
                        } else {
                            tr.pending_barrier_wave.max(barrier_wave)
                        };
                        if acc.size != 0 {
                            tr.pending_barrier_has_range = true;
                        }
                    }
                }
                RegionItem::Work(node_idx_u32) => {
                    let node_idx = node_idx_u32 as usize;
                    let node = self.nodes[node_idx];
                    let acc_start = node.access_start as usize;
                    let acc_len = node.access_len as usize;
                    let is_indirect = node.kind == FgNodeKind::IndirectDispatch;

                    let mut dep_wave = 0u32;
                    let mut writes_any = node.has_writes;
                    let untracked_write = node.has_writes && !node.accesses_complete;
                    for k in 0..acc_len {
                        let acc = self.accesses[acc_start + k];
                        if acc.res_id == 0 {
                            writes_any |= acc.is_write;
                            continue;
                        }
                        let slot = self.ensure_slot(acc.res_id) as usize;
                        let tr = self.tracks[slot];
                        if tr.wave_gen == cur_gen {
                            if tr.pending_barrier_wave != u32::MAX {
                                if !tr.pending_barrier_has_range {
                                    dep_wave = dep_wave.max(tr.pending_barrier_wave + 1);
                                } else {
                                    for ab in &self.absorbed_barriers {
                                        if ab.is_disjoint_uav {
                                            continue;
                                        }
                                        let bn = self.nodes[ab.node_idx as usize];
                                        let bs = bn.access_start as usize;
                                        let bl = bn.access_len as usize;
                                        for bk in 0..bl {
                                            let ba = self.accesses[bs + bk];
                                            if ba.res_id == acc.res_id
                                                && ranges_overlap(
                                                    ba.offset, ba.size, acc.offset, acc.size,
                                                )
                                            {
                                                dep_wave = dep_wave.max(ab.barrier_wave + 1);
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            // AegisDAG 2.0 exact RAW/WAR/WAW sub-range disjointness check across
                            // any active absorbed disjoint-UAV compute barrier.
                            if latest_disjoint_uav_wave != u32::MAX
                                && self.has_prior_wave_overlap_slot(
                                    slot,
                                    region_acc_gen,
                                    acc,
                                    latest_disjoint_uav_wave,
                                )
                            {
                                dep_wave = dep_wave.max(latest_disjoint_uav_wave + 1);
                            }
                            if opts.allow_reorder {
                                if tr.last_write_wave != u32::MAX {
                                    // RAW (write -> read) and WAW (write -> write).
                                    dep_wave = dep_wave.max(tr.last_write_wave + 1);
                                }
                                if acc.is_write && tr.last_read_wave != u32::MAX {
                                    // WAR (read -> write).
                                    dep_wave = dep_wave.max(tr.last_read_wave + 1);
                                }
                            } else if is_indirect
                                && (acc.access & access::INDIRECT_ARGUMENT) != 0
                                && tr.last_write_wave != u32::MAX
                            {
                                // An IndirectDispatch MUST NEVER pack into the same wave as a
                                // prior shader that wrote its indirect argument/count buffer.
                                dep_wave = dep_wave.max(tr.last_write_wave + 1);
                            }
                        }
                        writes_any |= acc.is_write;
                    }
                    if opts.allow_reorder {
                        if node.reads_opaque && region_last_write_wave != u32::MAX {
                            dep_wave = dep_wave.max(region_last_write_wave + 1);
                        }
                        if is_indirect && region_last_untracked_write_wave != u32::MAX {
                            dep_wave = dep_wave.max(region_last_untracked_write_wave + 1);
                        }
                        if writes_any && region_last_opaque_read_wave != u32::MAX {
                            dep_wave = dep_wave.max(region_last_opaque_read_wave + 1);
                        }
                        if untracked_write && region_last_write_wave != u32::MAX {
                            dep_wave = dep_wave.max(region_last_write_wave + 1);
                        }
                    } else if node.reads_opaque && latest_absorbed_barrier_wave != u32::MAX {
                        // In-order mode already preserves exact program order between consecutive
                        // work nodes; an opaque reader only needs to advance past any active
                        // absorbed barrier so step 3a flushes it before the read.
                        dep_wave = dep_wave.max(latest_absorbed_barrier_wave + 1);
                    }

                    let assigned = if opts.allow_reorder {
                        dep_wave
                    } else {
                        cur_wave = cur_wave.max(dep_wave);
                        cur_wave
                    };
                    self.node_wave[node_idx] = assigned;
                    if assigned > max_wave {
                        max_wave = assigned;
                    }

                    // Record this node's accesses at `assigned`.
                    for k in 0..acc_len {
                        let acc = self.accesses[acc_start + k];
                        if acc.res_id == 0 {
                            continue;
                        }
                        let acc_idx = self.wave_accesses.len() as u32;
                        self.wave_accesses.push((assigned, acc));
                        let slot = self.ensure_slot(acc.res_id) as usize;
                        let tr = &mut self.tracks[slot];
                        if tr.wave_gen != cur_gen {
                            reset_wave_track(tr, cur_gen, acc.res_id);
                        }
                        if tr.acc_gen != region_acc_gen {
                            tr.acc_gen = region_acc_gen;
                            tr.has_subrange = false;
                            tr.min_write_wave = u32::MAX;
                            tr.min_read_wave = u32::MAX;
                            tr.wave_acc_head = u32::MAX;
                        }
                        self.wave_acc_next.push(tr.wave_acc_head);
                        tr.wave_acc_head = acc_idx;
                        if acc.size != 0 {
                            tr.has_subrange = true;
                        }
                        if acc.is_write {
                            if assigned < tr.min_write_wave {
                                tr.min_write_wave = assigned;
                            }
                            tr.last_write_wave = assigned;
                            tr.write_sync = acc.sync;
                            tr.write_access = acc.access;
                        } else {
                            if assigned < tr.min_read_wave {
                                tr.min_read_wave = assigned;
                            }
                            if tr.last_read_wave == u32::MAX || assigned >= tr.last_read_wave {
                                tr.last_read_wave = assigned;
                                tr.read_sync = acc.sync;
                                tr.read_access = acc.access;
                            }
                        }
                    }
                    if writes_any {
                        region_last_write_wave = if region_last_write_wave == u32::MAX {
                            assigned
                        } else {
                            region_last_write_wave.max(assigned)
                        };
                    }
                    if untracked_write {
                        region_last_untracked_write_wave =
                            if region_last_untracked_write_wave == u32::MAX {
                                assigned
                            } else {
                                region_last_untracked_write_wave.max(assigned)
                            };
                    }
                    if node.reads_opaque {
                        region_last_opaque_read_wave = if region_last_opaque_read_wave == u32::MAX {
                            assigned
                        } else {
                            region_last_opaque_read_wave.max(assigned)
                        };
                    }
                }
            }
        }

        let num_waves = (max_wave as usize) + 1;
        stats.waves_packed += num_waves as u32;

        // Fast path: single in-order wave with zero absorbed barriers needs no counting sort
        // or cross-wave barrier replay.
        if !opts.allow_reorder && max_wave == 0 && self.absorbed_barriers.is_empty() {
            for pos in 0..work_len {
                let node_idx = self.region_work[pos];
                self.emit_single_node(node_idx, has_hooks, scene);
            }
            return;
        }

        // 2. O(N) stable counting sort of `region_work` by `node_wave`.
        self.wave_counts.clear();
        self.wave_counts.resize(num_waves, 0);
        for &node_idx in &self.region_work {
            let w = self.node_wave[node_idx as usize] as usize;
            self.wave_counts[w] += 1;
        }
        self.wave_offsets.clear();
        self.wave_offsets.resize(num_waves + 1, 0);
        let mut running = 0u32;
        for w in 0..num_waves {
            self.wave_offsets[w] = running;
            running += self.wave_counts[w];
        }
        self.wave_offsets[num_waves] = running;

        self.sorted_work.clear();
        self.sorted_work.resize(work_len, 0);
        // Reuse `wave_counts` as write cursors.
        self.wave_counts
            .copy_from_slice(&self.wave_offsets[..num_waves]);
        for &node_idx in &self.region_work {
            let w = self.node_wave[node_idx as usize] as usize;
            let dst = self.wave_counts[w] as usize;
            self.sorted_work[dst] = node_idx;
            self.wave_counts[w] += 1;
        }

        // 3. Replay waves 0..num_waves, emitting coalesced wave-boundary barriers merging
        //    triggered absorbed title barriers and (when reordering or guarding indirect args)
        //    synthesized cross-wave RAW/WAR/WAW edges.
        self.bump_track_gen();
        let emit_gen = self.track_gen;
        self.dirty_slots.clear();
        let barriers_before_region = stats.wave_barriers_emitted;

        for w in 0..num_waves {
            let start = self.wave_offsets[w] as usize;
            let end = self.wave_offsets[w + 1] as usize;

            if w > 0 {
                let wave_u32 = w as u32;
                self.pending_barriers.clear();

                // 3a. Emit any active absorbed title barrier from wave `< w` whose target
                //     resource(s) are touched by a node in wave `w` (or any opaque reader).
                let wave_has_opaque_read =
                    (start..end).any(|pos| self.nodes[self.sorted_work[pos] as usize].reads_opaque);
                let wave_has_indirect = (start..end).any(|pos| {
                    self.nodes[self.sorted_work[pos] as usize].kind == FgNodeKind::IndirectDispatch
                });
                for bi in 0..self.absorbed_barriers.len() {
                    let ab = self.absorbed_barriers[bi];
                    if ab.done || ab.barrier_wave >= wave_u32 {
                        continue;
                    }
                    let bn = self.nodes[ab.node_idx as usize];
                    let b_start = bn.access_start as usize;
                    let b_len = bn.access_len as usize;
                    let triggered = if ab.is_disjoint_uav {
                        wave_has_opaque_read
                            || (start..end).any(|pos| {
                                let wn = self.nodes[self.sorted_work[pos] as usize];
                                let w_start = wn.access_start as usize;
                                let w_len = wn.access_len as usize;
                                (0..w_len).any(|wk| {
                                    let wa = self.accesses[w_start + wk];
                                    wa.res_id != 0
                                        && self.has_prior_wave_overlap(
                                            region_acc_gen,
                                            wa,
                                            ab.barrier_wave,
                                        )
                                })
                            })
                    } else {
                        wave_has_opaque_read
                            || (start..end).any(|pos| {
                                let wn = self.nodes[self.sorted_work[pos] as usize];
                                let w_start = wn.access_start as usize;
                                let w_len = wn.access_len as usize;
                                (0..w_len).any(|wk| {
                                    let wa = self.accesses[w_start + wk];
                                    wa.res_id != 0
                                        && (0..b_len).any(|bk| {
                                            let ba = self.accesses[b_start + bk];
                                            ba.res_id == wa.res_id
                                                && ranges_overlap(
                                                    ba.offset, ba.size, wa.offset, wa.size,
                                                )
                                        })
                                })
                            })
                    };
                    if !triggered {
                        continue;
                    }
                    emit_barrier_node_into(
                        &mut self.pending_barriers,
                        &bn,
                        &self.accesses[b_start..b_start + b_len],
                        opts,
                    );
                    self.absorbed_barriers[bi].done = true;
                    // Mark covered writes/reads as flushed so Step 3b does not duplicate an
                    // edge already synchronized by this absorbed barrier (preserving indirect
                    // argument upgrades if an indirect consumer follows without INDIRECT_ARGUMENT).
                    let covers_indirect = !wave_has_indirect
                        || ((bn.barrier_access_after & access::INDIRECT_ARGUMENT) != 0
                            || bn.barrier_access_after == access::COMMON);
                    if ab.is_disjoint_uav {
                        for &slot in &self.dirty_slots {
                            let tr = &mut self.tracks[slot as usize];
                            if tr.wave_gen == emit_gen {
                                if covers_indirect && tr.last_write_wave != u32::MAX {
                                    tr.flushed_write_wave = tr.last_write_wave;
                                }
                                if tr.last_read_wave != u32::MAX {
                                    tr.flushed_read_wave = tr.last_read_wave;
                                }
                            }
                        }
                    } else {
                        for bk in 0..b_len {
                            let ba = self.accesses[b_start + bk];
                            if ba.res_id == 0 {
                                continue;
                            }
                            if let Some(slot) = self.slots.get(ba.res_id) {
                                let tr = &mut self.tracks[slot as usize];
                                if tr.wave_gen == emit_gen {
                                    if covers_indirect && tr.last_write_wave != u32::MAX {
                                        tr.flushed_write_wave = tr.last_write_wave;
                                    }
                                    if tr.last_read_wave != u32::MAX {
                                        tr.flushed_read_wave = tr.last_read_wave;
                                    }
                                }
                            }
                        }
                    }
                }

                // 3b. Synthesize cross-wave RAW/WAR/WAW barriers when reordering (`allow_reorder`)
                //     or for `IndirectDispatch` argument-buffer RAW edges under in-order mode.
                let mut need_all_dirty_writes = false;
                for pos in start..end {
                    let node_idx = self.sorted_work[pos] as usize;
                    let node = self.nodes[node_idx];
                    let is_indirect = node.kind == FgNodeKind::IndirectDispatch;
                    if opts.allow_reorder && node.reads_opaque {
                        need_all_dirty_writes = true;
                    }
                    if !opts.allow_reorder && !is_indirect {
                        continue;
                    }
                    let acc_start = node.access_start as usize;
                    let acc_len = node.access_len as usize;
                    for k in 0..acc_len {
                        let acc = self.accesses[acc_start + k];
                        if acc.res_id == 0 {
                            continue;
                        }
                        if !opts.allow_reorder && (acc.access & access::INDIRECT_ARGUMENT) == 0 {
                            continue;
                        }
                        let slot = self.ensure_slot(acc.res_id) as usize;
                        let tr = &mut self.tracks[slot];
                        if tr.wave_gen != emit_gen {
                            continue;
                        }
                        // Cross-wave RAW / WAW edge: resource written since last flush.
                        if tr.last_write_wave != u32::MAX
                            && (tr.flushed_write_wave == u32::MAX
                                || tr.last_write_wave > tr.flushed_write_wave)
                        {
                            let sb = non_zero_sync(tr.write_sync, opts.compute_queue);
                            let sa = non_zero_sync(acc.sync, opts.compute_queue);
                            let ab = tr.write_access;
                            let aa = acc.access;
                            let desc = BufferBarrierDesc::new(sb, sa, ab, aa);
                            push_wave_edge_barrier(
                                &mut self.pending_barriers,
                                acc.res_id,
                                desc,
                                opts,
                            );
                            tr.flushed_write_wave = tr.last_write_wave;
                        }
                        // Cross-wave WAR edge (reordering mode only): resource read since last flush.
                        if opts.allow_reorder
                            && acc.is_write
                            && tr.last_read_wave != u32::MAX
                            && (tr.flushed_read_wave == u32::MAX
                                || tr.last_read_wave > tr.flushed_read_wave)
                        {
                            let sb = non_zero_sync(tr.read_sync, opts.compute_queue);
                            let sa = non_zero_sync(acc.sync, opts.compute_queue);
                            let ab = tr.read_access;
                            let aa = acc.access;
                            let desc = BufferBarrierDesc::new(sb, sa, ab, aa);
                            push_wave_edge_barrier(
                                &mut self.pending_barriers,
                                acc.res_id,
                                desc,
                                opts,
                            );
                            tr.flushed_read_wave = tr.last_read_wave;
                        }
                    }
                }
                if need_all_dirty_writes {
                    let after_sync = if opts.compute_queue {
                        sync::COMPUTE_SHADING
                    } else {
                        sync::ALL_SHADING
                    };
                    for &slot in &self.dirty_slots {
                        let tr = &mut self.tracks[slot as usize];
                        if tr.wave_gen == emit_gen
                            && tr.last_write_wave != u32::MAX
                            && (tr.flushed_write_wave == u32::MAX
                                || tr.last_write_wave > tr.flushed_write_wave)
                        {
                            let desc = BufferBarrierDesc::new(
                                non_zero_sync(tr.write_sync, opts.compute_queue),
                                after_sync,
                                tr.write_access,
                                access::SHADER_RESOURCE | access::UNORDERED_ACCESS,
                            );
                            push_wave_edge_barrier(
                                &mut self.pending_barriers,
                                tr.res_id,
                                desc,
                                opts,
                            );
                            tr.flushed_write_wave = tr.last_write_wave;
                        }
                    }
                }

                // 3c. Dominance sweep: any earlier unconsumed absorbed barrier (`barrier_wave < w`)
                //     strictly covered by a global barrier (or matching whole-resource barrier)
                //     emitted at this wave boundary is already satisfied and needs no trailing flush.
                if !self.pending_barriers.is_empty() {
                    for bi in 0..self.absorbed_barriers.len() {
                        let ab = self.absorbed_barriers[bi];
                        if ab.done || ab.barrier_wave >= wave_u32 {
                            continue;
                        }
                        let bn = self.nodes[ab.node_idx as usize];
                        let b_start = bn.access_start as usize;
                        let b_len = bn.access_len as usize;
                        let dom_by_global = self.pending_barriers.iter().any(|eb| {
                            eb.res_id == 0
                                && barrier_dominates(
                                    eb.sync_before,
                                    eb.sync_after,
                                    eb.access_before,
                                    eb.access_after,
                                    true,
                                    bn.barrier_sync_before,
                                    bn.barrier_sync_after,
                                    bn.barrier_access_before,
                                    bn.barrier_access_after,
                                )
                        });
                        let dom_by_scoped = !dom_by_global
                            && b_len > 0
                            && (0..b_len).all(|bk| {
                                let ba = self.accesses[b_start + bk];
                                ba.res_id != 0
                                    && self.pending_barriers.iter().any(|eb| {
                                        eb.res_id == ba.res_id
                                            && barrier_dominates(
                                                eb.sync_before,
                                                eb.sync_after,
                                                eb.access_before,
                                                eb.access_after,
                                                true,
                                                bn.barrier_sync_before,
                                                bn.barrier_sync_after,
                                                bn.barrier_access_before,
                                                bn.barrier_access_after,
                                            )
                                    })
                            });
                        if dom_by_global || dom_by_scoped {
                            self.absorbed_barriers[bi].done = true;
                        }
                    }
                }

                self.flush_pending_wave_barriers(stats);
            }

            // Emit all nodes in wave `w` (barrier-free concurrent SM execution!) and update
            // live dirty resource tracking for the next wave boundary.
            for pos in start..end {
                let node_idx = self.sorted_work[pos];
                let node = self.nodes[node_idx as usize];
                self.emit_single_node(node_idx, has_hooks, scene);

                let acc_start = node.access_start as usize;
                let acc_len = node.access_len as usize;
                for k in 0..acc_len {
                    let acc = self.accesses[acc_start + k];
                    if acc.res_id == 0 {
                        continue;
                    }
                    let slot = self.ensure_slot(acc.res_id) as usize;
                    let tr = &mut self.tracks[slot];
                    if tr.wave_gen != emit_gen {
                        reset_wave_track(tr, emit_gen, acc.res_id);
                        self.dirty_slots.push(slot as u32);
                    }
                    let wave_u32 = w as u32;
                    if acc.is_write {
                        if tr.last_write_wave == wave_u32 {
                            tr.write_sync = join_sync(tr.write_sync, acc.sync);
                            tr.write_access = join_access_safe(tr.write_access, acc.access);
                        } else {
                            tr.last_write_wave = wave_u32;
                            tr.write_sync = acc.sync;
                            tr.write_access = acc.access;
                        }
                    } else if tr.last_read_wave == wave_u32 {
                        tr.read_sync = join_sync(tr.read_sync, acc.sync);
                        tr.read_access = join_access_safe(tr.read_access, acc.access);
                    } else {
                        tr.last_read_wave = wave_u32;
                        tr.read_sync = acc.sync;
                        tr.read_access = acc.access;
                    }
                }
            }
        }

        // 4. Emit any remaining unconsumed absorbed barriers in ONE fused trailing WaveBarrier
        //    so downstream command lists and hard walls see 100% identical post-conditions.
        self.pending_barriers.clear();
        for bi in 0..self.absorbed_barriers.len() {
            let ab = self.absorbed_barriers[bi];
            if ab.done {
                continue;
            }
            let bn = self.nodes[ab.node_idx as usize];
            let b_start = bn.access_start as usize;
            let b_len = bn.access_len as usize;
            emit_barrier_node_into(
                &mut self.pending_barriers,
                &bn,
                &self.accesses[b_start..b_start + b_len],
                opts,
            );
        }
        self.flush_pending_wave_barriers(stats);

        // 5. Account net barriers eliminated across this region (never double-counting).
        let orig_count = self.absorbed_barriers.len() as u32;
        if orig_count > 0 {
            let emitted_in_region = stats.wave_barriers_emitted - barriers_before_region;
            if orig_count > emitted_in_region {
                let pruned = orig_count - emitted_in_region;
                let orig_bg_count = self
                    .absorbed_barriers
                    .iter()
                    .filter(|ab| self.nodes[ab.node_idx as usize].barrier_is_buffer_global)
                    .count() as u32;
                let orig_uav_count = self
                    .absorbed_barriers
                    .iter()
                    .filter(|ab| ab.is_disjoint_uav)
                    .count() as u32;
                stats.barriers_pruned += pruned;
                stats.buffer_globals_pruned += pruned.min(orig_bg_count);
                stats.uav_barriers_elided += pruned.min(orig_uav_count);
            }
        }
    }

    fn emit_standalone_region_barriers(&mut self, opts: CompileOptions, stats: &mut CompileStats) {
        let orig_count = self.region_barriers.len();
        if orig_count == 0 {
            return;
        }
        self.pending_barriers.clear();
        let mut orig_bg_count = 0u32;
        for bi in 0..orig_count {
            let node_idx = self.region_barriers[bi] as usize;
            let node = self.nodes[node_idx];
            if node.barrier_is_buffer_global {
                orig_bg_count += 1;
            }
            let acc_start = node.access_start as usize;
            let acc_len = node.access_len as usize;
            emit_barrier_node_into(
                &mut self.pending_barriers,
                &node,
                &self.accesses[acc_start..acc_start + acc_len],
                opts,
            );
        }
        if orig_count > 1 && !self.pending_barriers.is_empty() {
            let pruned = (orig_count - 1) as u32;
            stats.barriers_pruned += pruned;
            stats.buffer_globals_pruned += pruned.min(orig_bg_count);
        }
        self.flush_pending_wave_barriers(stats);
    }

    #[inline]
    fn flush_pending_wave_barriers(&mut self, stats: &mut CompileStats) {
        if self.pending_barriers.is_empty() {
            return;
        }
        let start = self.plan_barriers.len() as u32;
        let len = self.pending_barriers.len() as u32;
        self.plan_barriers.extend_from_slice(&self.pending_barriers);
        self.pending_barriers.clear();
        self.plan_ops.push(FgPlanOp::WaveBarrier { start, len });
        stats.wave_barriers_emitted += 1;
    }

    /// Pass 3: Emits one node into `plan_ops`, running registered cold-wire hooks iff
    /// `has_hooks` is true (single predictable untaken branch when empty).
    #[inline]
    fn emit_single_node(&mut self, node_idx: u32, has_hooks: bool, scene: &FgSceneHandles) {
        if !has_hooks {
            self.plan_ops.push(FgPlanOp::Node(node_idx));
            return;
        }
        let tag = self.nodes[node_idx as usize].tag;
        match crate::hooks::evaluate_hooks(tag, None, scene) {
            HookAction::Keep | HookAction::SwapPipelineVariant(_) => {
                self.plan_ops.push(FgPlanOp::Node(node_idx));
            }
            HookAction::Suppress => {}
            HookAction::InjectAfter(custom) => {
                self.plan_ops.push(FgPlanOp::Node(node_idx));
                self.plan_ops.push(FgPlanOp::CustomDispatch(custom));
            }
            HookAction::ReplaceWith(custom) => {
                self.plan_ops.push(FgPlanOp::CustomDispatch(custom));
            }
        }
    }
}

#[inline]
const fn is_prunable_barrier(node: &FgNode) -> bool {
    if node.barrier_sync_before == sync::NONE || node.barrier_sync_after == sync::NONE {
        return false;
    }
    if ((node.barrier_sync_before | node.barrier_sync_after) & sync::SPLIT) != 0 {
        return false;
    }
    if ((node.barrier_access_before | node.barrier_access_after) & access::NO_ACCESS) != 0 {
        return false;
    }
    true
}

/// Returns `true` iff `node` is an untagged pure-compute/buffer UAV/SRV global barrier
/// eligible for AegisDAG 2.0 Disjoint-UAV Wave-Packing when preceded by a covering barrier.
#[inline]
const fn is_disjoint_uav_barrier_eligible(node: &FgNode) -> bool {
    const ELIGIBLE_SYNCS: u32 = sync::COMPUTE_SHADING
        | sync::ALL_SHADING
        | sync::NON_PIXEL_SHADING
        | sync::COPY
        | sync::EXECUTE_INDIRECT;
    const ELIGIBLE_ACCESSES: u32 = access::UNORDERED_ACCESS
        | access::SHADER_RESOURCE
        | access::CONSTANT_BUFFER
        | access::COPY_SOURCE
        | access::COPY_DEST
        | access::INDIRECT_ARGUMENT;

    matches!(node.kind, FgNodeKind::BarrierOnly)
        && node.barrier_is_global
        && !node.barrier_is_buffer_global
        && !node.has_layout_transition
        && node.access_len == 0
        && is_prunable_barrier(node)
        && (node.barrier_sync_before & !ELIGIBLE_SYNCS) == 0
        && (node.barrier_sync_after & !ELIGIBLE_SYNCS) == 0
        && node.barrier_access_before != access::COMMON
        && node.barrier_access_after != access::COMMON
        && (node.barrier_access_before & !ELIGIBLE_ACCESSES) == 0
        && (node.barrier_access_after & !ELIGIBLE_ACCESSES) == 0
}

#[inline]
fn record_dom_global(dom: &mut GlobalDom, sb: u32, sa: u32, ab: u32, aa: u32) {
    if dom.active && dom.no_work_since {
        dom.sync_before = join_sync(dom.sync_before, sb);
        dom.sync_after = join_sync(dom.sync_after, sa);
        dom.access_before = join_access_safe(dom.access_before, ab);
        dom.access_after = join_access_safe(dom.access_after, aa);
    } else {
        *dom = GlobalDom {
            active: true,
            no_work_since: true,
            sync_before: sb,
            sync_after: sa,
            access_before: ab,
            access_after: aa,
        };
    }
}

#[inline]
const fn access_covers(outer: u32, inner: u32) -> bool {
    if outer == access::NO_ACCESS || inner == access::NO_ACCESS {
        return false;
    }
    if outer == access::COMMON {
        return true;
    }
    if inner == access::COMMON {
        return false;
    }
    (inner & !outer) == 0
}

/// Returns `true` iff a dominating prior barrier `(sb, sa, ab, aa)` with zero intervening
/// writes strictly renders a subsequent barrier `(nb, na, nab, naa)` redundant.
///
/// When `no_work_since == false` (pure read(s) ran after the prior barrier), any subsequent
/// barrier whose `access_after` may write memory (`is_write_access(naa)`) is **never**
/// pruned because it may represent a required WAR hazard wait behind the intervening read!
#[allow(clippy::too_many_arguments)]
#[inline]
const fn barrier_dominates(
    sb: u32,
    sa: u32,
    ab: u32,
    aa: u32,
    no_work_since: bool,
    nb: u32,
    na: u32,
    nab: u32,
    naa: u32,
) -> bool {
    if !sync_covers(sb, nb)
        || !sync_covers(sa, na)
        || !access_covers(ab, nab)
        || !access_covers(aa, naa)
    {
        return false;
    }
    if no_work_since {
        return true;
    }
    // Intervening read(s) ran since the prior barrier: only safe to prune if the new barrier
    // guards a pure read-only consumer (never a WAR barrier before a write or COMMON).
    !is_write_access(naa) && is_read_access(naa)
}

#[inline]
const fn non_zero_sync(mask: u32, compute_queue: bool) -> u32 {
    if mask == sync::NONE {
        if compute_queue {
            sync::COMPUTE_SHADING
        } else {
            sync::ALL
        }
    } else {
        mask
    }
}

#[inline]
const fn join_sync(a: u32, b: u32) -> u32 {
    if a == sync::NONE {
        return b;
    }
    if b == sync::NONE {
        return a;
    }
    if a == sync::ALL || b == sync::ALL || ((a | b) & sync::ALL) != 0 {
        sync::ALL
    } else {
        a | b
    }
}

#[inline]
const fn join_access_safe(a: u32, b: u32) -> u32 {
    if a == access::COMMON || b == access::COMMON {
        access::COMMON
    } else {
        a | b
    }
}

#[inline]
fn reset_wave_track(tr: &mut ResTrack, wave_gen: u32, res_id: u64) {
    tr.wave_gen = wave_gen;
    tr.res_id = res_id;
    tr.last_write_wave = u32::MAX;
    tr.last_read_wave = u32::MAX;
    tr.write_sync = 0;
    tr.write_access = 0;
    tr.read_sync = 0;
    tr.read_access = 0;
    tr.flushed_write_wave = u32::MAX;
    tr.flushed_read_wave = u32::MAX;
    tr.pending_barrier_wave = u32::MAX;
    tr.pending_barrier_has_range = false;
}

#[inline]
fn emit_barrier_node_into(
    out: &mut Vec<FgEmittedBarrier>,
    node: &FgNode,
    accesses: &[FgResAccess],
    opts: CompileOptions,
) {
    if opts.prefer_global_wave_barriers
        || node.barrier_is_global
        || node.barrier_is_buffer_global
        || accesses.is_empty()
    {
        push_merged_global(
            out,
            FgEmittedBarrier::global(
                node.barrier_sync_before,
                node.barrier_sync_after,
                node.barrier_access_before,
                node.barrier_access_after,
            ),
        );
        return;
    }
    let desc = BufferBarrierDesc::new(
        node.barrier_sync_before,
        node.barrier_sync_after,
        node.barrier_access_before,
        node.barrier_access_after,
    );
    for acc in accesses {
        if acc.res_id != 0 {
            push_merged_barrier(out, acc.res_id, desc, opts.compute_queue);
        }
    }
}

#[inline]
fn push_wave_edge_barrier(
    out: &mut Vec<FgEmittedBarrier>,
    res_id: u64,
    desc: BufferBarrierDesc,
    opts: CompileOptions,
) {
    if opts.prefer_global_wave_barriers {
        let valid = sanitize_buffer_barrier(desc, opts.compute_queue, false);
        let (sb, sa, ab, aa) = match valid {
            Some(v) => (v.sync_before, v.sync_after, v.access_before, v.access_after),
            None => (
                non_zero_sync(desc.sync_before, opts.compute_queue),
                non_zero_sync(desc.sync_after, opts.compute_queue),
                access::COMMON,
                access::COMMON,
            ),
        };
        push_merged_global(out, FgEmittedBarrier::global(sb, sa, ab, aa));
    } else {
        push_merged_barrier(out, res_id, desc, opts.compute_queue);
    }
}

fn push_merged_global(out: &mut Vec<FgEmittedBarrier>, next: FgEmittedBarrier) {
    // Only buffer/shader accesses may be freely OR-combined in a `GlobalBarrier` without
    // violating D3D12 `#1331` (mixed incompatible texture-layout accesses or `(COMMON, !COMMON)`).
    const MERGEABLE_GLOBAL_ACCESSES: u32 = access::VERTEX_BUFFER
        | access::CONSTANT_BUFFER
        | access::INDEX_BUFFER
        | access::SHADER_RESOURCE
        | access::UNORDERED_ACCESS
        | access::COPY_DEST
        | access::COPY_SOURCE
        | access::INDIRECT_ARGUMENT;

    for prev in out.iter_mut() {
        if prev.res_id != 0 {
            continue;
        }
        if *prev == next {
            return;
        }
        // Strict dominance: retain one original legal barrier verbatim when it covers the other.
        if sync_covers(prev.sync_before, next.sync_before)
            && sync_covers(prev.sync_after, next.sync_after)
            && access_covers(prev.access_before, next.access_before)
            && access_covers(prev.access_after, next.access_after)
        {
            return;
        }
        if sync_covers(next.sync_before, prev.sync_before)
            && sync_covers(next.sync_after, prev.sync_after)
            && access_covers(next.access_before, prev.access_before)
            && access_covers(next.access_after, prev.access_after)
        {
            *prev = next;
            return;
        }
        let all_acc =
            prev.access_before | prev.access_after | next.access_before | next.access_after;
        if prev.sync_before == next.sync_before
            && prev.sync_after == next.sync_after
            && prev.access_before != access::COMMON
            && prev.access_after != access::COMMON
            && next.access_before != access::COMMON
            && next.access_after != access::COMMON
            && prev.access_before != access::NO_ACCESS
            && prev.access_after != access::NO_ACCESS
            && next.access_before != access::NO_ACCESS
            && next.access_after != access::NO_ACCESS
            && (all_acc & !MERGEABLE_GLOBAL_ACCESSES) == 0
        {
            prev.access_before |= next.access_before;
            prev.access_after |= next.access_after;
            return;
        }
    }
    out.push(next);
}

fn push_merged_barrier(
    out: &mut Vec<FgEmittedBarrier>,
    res_id: u64,
    raw_desc: BufferBarrierDesc,
    compute_queue: bool,
) {
    let Some(valid) = sanitize_buffer_barrier(raw_desc, compute_queue, false) else {
        // Fail closed to a global barrier if sync/access cannot form a legal buffer barrier.
        let sb = if raw_desc.sync_before == sync::NONE {
            sync::ALL
        } else {
            raw_desc.sync_before
        };
        let sa = if raw_desc.sync_after == sync::NONE {
            sync::ALL
        } else {
            raw_desc.sync_after
        };
        push_merged_global(
            out,
            FgEmittedBarrier::global(sb, sa, access::COMMON, access::COMMON),
        );
        return;
    };
    for prev in out.iter_mut() {
        if prev.res_id == res_id {
            let mut merged = BufferBarrierDesc::new(
                prev.sync_before,
                prev.sync_after,
                prev.access_before,
                prev.access_after,
            );
            if merge_same_resource_barrier(&mut merged, valid, compute_queue, false) {
                prev.sync_before = merged.sync_before;
                prev.sync_after = merged.sync_after;
                prev.access_before = merged.access_before;
                prev.access_after = merged.access_after;
                return;
            }
            // Non-mergeable same-resource barrier: demote conservatively to global.
            prev.res_id = 0;
            prev.sync_before = sync::ALL;
            prev.sync_after = sync::ALL;
            prev.access_before = access::COMMON;
            prev.access_after = access::COMMON;
            return;
        }
    }
    debug_assert!(crate::hazard::is_valid_buffer_barrier(
        valid,
        compute_queue,
        false
    ));
    out.push(FgEmittedBarrier::buffer(res_id, valid));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{FgPassHook, clear_hooks, register_hook, unregister_hook};
    use std::sync::Arc;

    const CS: u32 = sync::COMPUTE_SHADING;
    const UAV: u32 = access::UNORDERED_ACCESS;
    const SRV: u32 = access::SHADER_RESOURCE;

    #[test]
    fn independent_dispatches_pack_into_single_wave_with_zero_inter_dispatch_barriers() {
        let _guard = crate::hooks::TEST_GLOBAL_HOOK_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut g = FgGraph::new();
        // Three independent dispatches sharing read-only input `0x10`, writing disjoint outputs.
        let n0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::ShadowTileRt,
            false,
            false,
            0,
            1,
            &[
                FgResAccess::buffer(0x10, false, CS, SRV),
                FgResAccess::buffer(0x20, true, CS, UAV),
            ],
        );
        let n1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::GiScreenProbeResolve,
            false,
            false,
            1,
            1,
            &[
                FgResAccess::buffer(0x10, false, CS, SRV),
                FgResAccess::buffer(0x30, true, CS, UAV),
            ],
        );
        let n2 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::ReflectionsRayPrePass,
            false,
            false,
            2,
            1,
            &[
                FgResAccess::buffer(0x10, false, CS, SRV),
                FgResAccess::buffer(0x40, true, CS, UAV),
            ],
        );

        let plan = g.compile();
        assert_eq!(plan.stats.waves_packed, 1);
        assert_eq!(plan.stats.wave_barriers_emitted, 0);
        assert!(plan.barriers.is_empty());
        assert_eq!(
            plan.ops,
            &[FgPlanOp::Node(n0), FgPlanOp::Node(n1), FgPlanOp::Node(n2)]
        );
    }

    #[test]
    fn raw_war_and_waw_chains_stay_strictly_ordered_with_exact_barriers() {
        let mut g = FgGraph::new();
        // D0 writes A (Wave 0)
        let d0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            0,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        // D1 reads A (RAW -> Wave 1)
        let d1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            1,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, SRV)],
        );
        // D2 writes A (WAR behind D1 -> Wave 2)
        let d2 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            2,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        // D3 writes A again (WAW behind D2 -> Wave 3)
        let d3 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            3,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        // D4 is completely independent (writes B -> packs into Wave 0 alongside D0!).
        let d4 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            4,
            1,
            &[FgResAccess::buffer(0xB000, true, CS, UAV)],
        );

        let plan = g.compile();
        assert_eq!(plan.stats.waves_packed, 4);
        assert_eq!(plan.stats.wave_barriers_emitted, 3);
        // Wave 0 = [D0, D4], Barrier(A: UAV->SRV), Wave 1 = [D1], Barrier(A: SRV->UAV),
        // Wave 2 = [D2], Barrier(A: UAV->UAV), Wave 3 = [D3].
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(d4),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 1, len: 1 },
                FgPlanOp::Node(d2),
                FgPlanOp::WaveBarrier { start: 2, len: 1 },
                FgPlanOp::Node(d3),
            ]
        );
        assert_eq!(plan.barriers[0].res_id, 0xA000);
        assert_eq!(
            (
                plan.barriers[0].access_before,
                plan.barriers[0].access_after
            ),
            (UAV, SRV)
        );
        assert_eq!(
            (
                plan.barriers[1].access_before,
                plan.barriers[1].access_after
            ),
            (SRV, UAV)
        );
        assert_eq!(
            (
                plan.barriers[2].access_before,
                plan.barriers[2].access_after
            ),
            (UAV, UAV)
        );
    }

    #[test]
    fn opaque_write_fence_is_unbreakable_serialization_wall() {
        let mut g = FgGraph::new();
        let d0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            0,
            1,
            &[FgResAccess::buffer(0x1000, true, CS, UAV)],
        );
        let fence = g.push_node(
            FgNodeKind::OpaqueWriteFence,
            FgPassTag::Unknown,
            true,
            true,
            1,
            1,
            &[],
        );
        // Disjoint resource `0x2000`, yet MUST stay strictly AFTER `fence`!
        let d1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            2,
            1,
            &[FgResAccess::buffer(0x2000, true, CS, UAV)],
        );
        // Dispatch with `opaque_write = true` also acts as an unbreakable wall.
        let opaque_disp = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            true,
            false,
            3,
            1,
            &[FgResAccess::buffer(0x3000, true, CS, UAV)],
        );
        let d2 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            4,
            1,
            &[FgResAccess::buffer(0x4000, true, CS, UAV)],
        );

        let plan = g.compile();
        assert_eq!(plan.stats.opaque_fences, 2);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(fence),
                FgPlanOp::Node(d1),
                FgPlanOp::Node(opaque_disp),
                FgPlanOp::Node(d2),
            ]
        );
    }

    #[test]
    fn prunes_redundant_dominating_barriers_and_duplicate_clears_while_keeping_required_ones() {
        let mut g = FgGraph::new();
        // Dominating global barrier (COMPUTE UAV -> ALL_SHADING SRV|UAV)
        let _b0 = g.push_barrier(
            true,
            CS,
            sync::ALL_SHADING,
            UAV,
            SRV | UAV,
            false,
            0,
            1,
            &[],
        );
        // Redundant narrower global barrier with zero intervening work -> PRUNED.
        let _b1 = g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        // Redundant narrower buffer barrier with zero intervening work -> PRUNED.
        let _b2 = g.push_barrier(
            false,
            CS,
            CS,
            UAV,
            SRV,
            false,
            2,
            1,
            &[FgResAccess::buffer(0x5000, false, CS, SRV)],
        );
        // Non-dominating barrier (COPY -> COPY is NOT covered by COMPUTE) -> KEPT!
        let _b3 = g.push_barrier(
            true,
            sync::COPY,
            sync::COPY,
            access::COPY_DEST,
            access::COPY_SOURCE,
            false,
            3,
            1,
            &[],
        );
        // Back-to-back identical whole-resource clears -> second PRUNED.
        let c0 = g.push_clear(
            FgPassTag::Unknown,
            0x9000,
            0xDEAD_BEEF_1234,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            4,
            1,
        );
        let _c1_dup = g.push_clear(
            FgPassTag::Unknown,
            0x9000,
            0xDEAD_BEEF_1234,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            5,
            1,
        );
        // Different clear value on same resource -> KEPT!
        let c2_diff = g.push_clear(
            FgPassTag::Unknown,
            0x9000,
            0xCAFE_BABE_5678,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            6,
            1,
        );
        // Read `0x9000`, then clear with same value as `c2_diff` -> KEPT (intervening read)!
        let reader = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            7,
            1,
            &[FgResAccess::buffer(0x9000, false, CS, SRV)],
        );
        let c3_after_read = g.push_clear(
            FgPassTag::Unknown,
            0x9000,
            0xCAFE_BABE_5678,
            sync::RENDER_TARGET,
            access::RENDER_TARGET,
            8,
            1,
        );

        let plan = g.compile();
        // b1 & b2 pruned by Pass 1; b0 & b3 fused into 1 WaveBarrier before c0 (1 more pruned).
        assert!(plan.stats.barriers_pruned >= 2);
        assert_eq!(plan.stats.clears_pruned, 1);
        assert!(plan.ops.contains(&FgPlanOp::Node(c0)));
        assert!(plan.ops.contains(&FgPlanOp::Node(c2_diff)));
        assert!(plan.ops.contains(&FgPlanOp::Node(reader)));
        assert!(plan.ops.contains(&FgPlanOp::Node(c3_after_read)));
        // Ensure b3's COPY barrier survived in `plan.barriers`.
        assert!(
            plan.barriers
                .iter()
                .any(|b| b.sync_before == sync::COPY && b.sync_after == sync::COPY)
        );
    }

    #[test]
    fn war_barrier_after_read_is_never_falsely_pruned_by_prior_full_barrier() {
        let mut g = FgGraph::new();
        let _full = g.push_barrier(
            true,
            sync::ALL,
            sync::ALL,
            access::COMMON,
            access::COMMON,
            false,
            0,
            1,
            &[],
        );
        let _read = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            1,
            1,
            &[FgResAccess::buffer(0x7000, false, CS, SRV)],
        );
        // WAR barrier after read before upcoming UAV write: MUST NOT be pruned!
        let _war = g.push_barrier(
            false,
            CS,
            CS,
            SRV,
            UAV,
            false,
            2,
            1,
            &[FgResAccess::buffer(0x7000, false, CS, UAV)],
        );
        let plan = g.compile();
        assert_eq!(plan.stats.barriers_pruned, 0);
        assert!(
            plan.barriers
                .iter()
                .any(|b| b.res_id == 0x7000 && b.access_before == SRV && b.access_after == UAV)
        );
    }

    #[test]
    fn in_order_wave_packing_fuses_inter_dispatch_barriers_without_reordering_stateful_dispatches()
    {
        let mut g = FgGraph::new();
        let d0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            0,
            1,
            &[FgResAccess::buffer(0x100, true, CS, UAV)],
        );
        let _b0 = g.push_barrier(
            false,
            CS,
            CS,
            UAV,
            SRV,
            false,
            1,
            1,
            &[FgResAccess::buffer(0x100, false, CS, SRV)],
        );
        let d1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            2,
            1,
            &[FgResAccess::buffer(0x200, true, CS, UAV)],
        );
        let _b1 = g.push_barrier(
            false,
            CS,
            CS,
            UAV,
            SRV,
            false,
            3,
            1,
            &[FgResAccess::buffer(0x200, false, CS, SRV)],
        );

        let plan = g.compile_in_order(false);
        assert_eq!(plan.stats.waves_packed, 1);
        // Both dispatches execute barrier-free in Wave 0, followed by ONE fused barrier covering both!
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 0, len: 2 },
            ]
        );
        assert_eq!(plan.stats.barriers_pruned, 1);
        assert_eq!(plan.barriers.len(), 2);

        // Producer -> Barrier -> Consumer absorbs the already-satisfied barrier without
        // emitting a redundant trailing barrier after the consumer.
        g.clear();
        let p = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            0,
            1,
            &[FgResAccess::buffer(0x300, true, CS, UAV)],
        );
        let _b = g.push_barrier(
            false,
            CS,
            CS,
            UAV,
            SRV,
            false,
            1,
            1,
            &[FgResAccess::buffer(0x300, false, CS, SRV)],
        );
        let c = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            2,
            1,
            &[FgResAccess::buffer(0x300, false, CS, SRV)],
        );
        let plan2 = g.compile_in_order(false);
        assert_eq!(plan2.stats.waves_packed, 2);
        assert_eq!(plan2.stats.wave_barriers_emitted, 1);
        assert_eq!(
            plan2.ops,
            &[
                FgPlanOp::Node(p),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(c),
            ]
        );
    }

    #[test]
    fn steady_state_100_frame_reuse_performs_zero_heap_reallocations() {
        let mut g = FgGraph::new();

        let run_synthetic_frame = |graph: &mut FgGraph| {
            graph.clear();
            for wave in 0u64..4 {
                for lane in 0u64..8 {
                    let read_id = 0x1_0000 + wave * 64 + lane;
                    let write_id = 0x1_0000 + (wave + 1) * 64 + lane;
                    graph.push_node(
                        FgNodeKind::Dispatch,
                        FgPassTag::GiScreenProbeResolve,
                        false,
                        false,
                        (wave * 8 + lane) as u32,
                        1,
                        &[
                            FgResAccess::buffer(read_id, false, CS, SRV),
                            FgResAccess::buffer(write_id, true, CS, UAV),
                        ],
                    );
                }
            }
            let plan = graph.compile();
            assert_eq!(plan.stats.waves_packed, 4);
            assert_eq!(plan.stats.wave_barriers_emitted, 3);
        };

        // Frame 0 warms capacities.
        run_synthetic_frame(&mut g);
        let snap_ptrs = (
            g.nodes.as_ptr() as usize,
            g.nodes.capacity(),
            g.accesses.as_ptr() as usize,
            g.accesses.capacity(),
            g.slots.buckets.as_ptr() as usize,
            g.slots.buckets.capacity(),
            g.tracks.as_ptr() as usize,
            g.tracks.capacity(),
            g.plan_ops.as_ptr() as usize,
            g.plan_ops.capacity(),
            g.plan_barriers.as_ptr() as usize,
            g.plan_barriers.capacity(),
        );

        // Frames 1..=100 must perform ZERO reallocations across every internal arena.
        for _ in 0..100 {
            run_synthetic_frame(&mut g);
            let now_ptrs = (
                g.nodes.as_ptr() as usize,
                g.nodes.capacity(),
                g.accesses.as_ptr() as usize,
                g.accesses.capacity(),
                g.slots.buckets.as_ptr() as usize,
                g.slots.buckets.capacity(),
                g.tracks.as_ptr() as usize,
                g.tracks.capacity(),
                g.plan_ops.as_ptr() as usize,
                g.plan_ops.capacity(),
                g.plan_barriers.as_ptr() as usize,
                g.plan_barriers.capacity(),
            );
            assert_eq!(now_ptrs, snap_ptrs, "arena reallocated during steady state");
        }
    }

    #[test]
    fn cold_wire_pass_hook_intercepts_tagged_nodes_cleanly() {
        let _guard = crate::hooks::TEST_GLOBAL_HOOK_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        struct Cleanup;
        impl Drop for Cleanup {
            fn drop(&mut self) {
                clear_hooks();
            }
        }
        let _cleanup = Cleanup;
        clear_hooks();

        struct WaterHook;
        impl FgPassHook for WaterHook {
            fn name(&self) -> &'static str {
                "test_water_hook"
            }

            fn on_pass(
                &self,
                tag: FgPassTag,
                _shader_hash: Option<&str>,
                _scene: &FgSceneHandles,
            ) -> HookAction {
                match tag {
                    FgPassTag::WaterReflections => HookAction::ReplaceWith(FgCustomDispatch {
                        label: "pure_rt_water",
                        pipeline_key: 777,
                        groups: [60, 34, 1],
                        root_constants: vec![1, 2],
                    }),
                    FgPassTag::ShadowTileRt => HookAction::Suppress,
                    _ => HookAction::Keep,
                }
            }
        }

        let id = register_hook(Arc::new(WaterHook));
        let mut g = FgGraph::new();
        let n0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::ShadowTileRt,
            false,
            false,
            0,
            1,
            &[],
        );
        let _n1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::WaterReflections,
            false,
            false,
            1,
            1,
            &[],
        );
        let n2 = g.push_node(
            FgNodeKind::GraphicsPass,
            FgPassTag::GBufferOpaque,
            false,
            false,
            2,
            1,
            &[],
        );

        let plan = g.compile();
        assert!(!plan.ops.contains(&FgPlanOp::Node(n0)));
        assert!(plan.ops.iter().any(|op| matches!(
            op,
            FgPlanOp::CustomDispatch(d) if d.label == "pure_rt_water" && d.pipeline_key == 777
        )));
        assert!(plan.ops.contains(&FgPlanOp::Node(n2)));

        assert!(unregister_hook(id));
    }

    #[test]
    fn pre_region_and_global_barriers_are_never_sunk_past_consumers() {
        // Case A: GraphicsPass -> read-only dispatch D0 -> GlobalBarrier -> read-only dispatch D1.
        // The non-pruned GlobalBarrier MUST remain strictly before D1.
        let mut g = FgGraph::new();
        let gfx = g.push_node(
            FgNodeKind::GraphicsPass,
            FgPassTag::GBufferOpaque,
            false,
            false,
            0,
            1,
            &[],
        );
        let d0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            1,
            1,
            &[],
        );
        let _gb = g.push_barrier(
            true,
            sync::RENDER_TARGET,
            CS,
            access::RENDER_TARGET,
            SRV,
            false,
            2,
            1,
            &[],
        );
        let d1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            3,
            1,
            &[],
        );
        let plan = g.compile_in_order(false);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(gfx),
                FgPlanOp::Node(d0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d1),
            ]
        );

        // Case B: GraphicsPass -> D0(writes 0x100) -> ScopedBarrier(0x999 pre-region) -> D1(reads 0x999).
        // Because 0x999 was NOT written inside this region, ScopedBarrier(0x999) MUST stay before D1.
        g.clear();
        let gfx2 = g.push_node(
            FgNodeKind::GraphicsPass,
            FgPassTag::GBufferOpaque,
            false,
            false,
            0,
            1,
            &[],
        );
        let p0 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            1,
            1,
            &[FgResAccess::buffer(0x100, true, CS, UAV)],
        );
        let _pre = g.push_barrier(
            false,
            sync::COPY,
            CS,
            access::COPY_DEST,
            SRV,
            false,
            2,
            1,
            &[FgResAccess::buffer(0x999, false, CS, SRV)],
        );
        let c1 = g.push_node(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            3,
            1,
            &[FgResAccess::buffer(0x999, false, CS, SRV)],
        );
        let plan2 = g.compile_in_order(false);
        assert_eq!(
            plan2.ops,
            &[
                FgPlanOp::Node(gfx2),
                FgPlanOp::Node(p0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(c1),
            ]
        );
        assert_eq!(plan2.barriers[0].res_id, 0x999);
    }

    #[test]
    fn phase3c_independent_dispatches_pack_across_pure_buffer_global_barriers_on_nvidia() {
        let _guard = crate::hooks::TEST_GLOBAL_HOOK_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // Two independent tracked compute dispatches separated by pure-buffer GlobalBarriers
        // pack into 1 barrier-free SM wave, fusing both barriers into ONE trailing GlobalBarrier
        // (and when followed by a consumer of both, fusing into ONE wave-boundary GlobalBarrier!).
        let mut g = FgGraph::new();
        let d0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::ShadowTileRt,
            false,
            false,
            true,
            0,
            1,
            &[
                FgResAccess::buffer(0x1000, false, CS, SRV),
                FgResAccess::buffer(0x2000, true, CS, UAV),
            ],
        );
        let _bg0 = g.push_buffer_global_barrier(
            CS,
            CS,
            UAV,
            SRV,
            1,
            1,
            &[FgResAccess::buffer(0x2000, false, CS, SRV)],
        );
        let d1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::GiScreenProbeResolve,
            false,
            false,
            true,
            2,
            1,
            &[
                FgResAccess::buffer(0x1000, false, CS, SRV),
                FgResAccess::buffer(0x3000, true, CS, UAV),
            ],
        );
        let _bg1 = g.push_buffer_global_barrier(
            CS,
            CS,
            UAV,
            SRV,
            3,
            1,
            &[FgResAccess::buffer(0x3000, false, CS, SRV)],
        );

        let plan = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan.stats.waves_packed, 1);
        assert_eq!(plan.stats.compute_nodes_tracked, 2);
        assert_eq!(plan.stats.barriers_pruned, 1);
        assert_eq!(plan.stats.buffer_globals_pruned, 1);
        assert_eq!(plan.stats.wave_barriers_emitted, 1);
        // Zero barriers between d0 and d1; ONE coalesced trailing global barrier!
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
            ]
        );
        assert_eq!(plan.barriers.len(), 1);
        assert_eq!(plan.barriers[0].res_id, 0);

        // When followed by consumer D2 reading BOTH 0x2000 and 0x3000:
        // D0 & D1 run in Wave 0, ONE global barrier fires at Wave 0 -> 1, D2 runs in Wave 1,
        // and ZERO redundant trailing barrier is emitted!
        let d2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            4,
            1,
            &[
                FgResAccess::buffer(0x2000, false, CS, SRV),
                FgResAccess::buffer(0x3000, false, CS, SRV),
                FgResAccess::buffer(0x4000, true, CS, UAV),
            ],
        );
        let plan2 = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan2.stats.waves_packed, 2);
        assert_eq!(plan2.stats.compute_nodes_tracked, 3);
        assert_eq!(plan2.stats.barriers_pruned, 1);
        assert_eq!(plan2.stats.buffer_globals_pruned, 1);
        assert_eq!(plan2.stats.wave_barriers_emitted, 1);
        assert_eq!(
            plan2.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d2),
            ]
        );

        // Kill-switch (`allow_buffer_global_wave_pack = false`) reverts strictly to Phase 3
        // serialization across global barriers.
        let plan_off = g.compile_in_order_wave_pack(false, false, true);
        assert_eq!(plan_off.stats.buffer_globals_pruned, 0);
        assert_eq!(plan_off.stats.wave_barriers_emitted, 2);
        assert_eq!(
            plan_off.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 1, len: 1 },
                FgPlanOp::Node(d2),
            ]
        );
    }

    #[test]
    fn phase3c_raw_war_and_waw_hazards_preserve_wave_boundaries_strictly() {
        // RAW (UAV -> SRV), WAR (SRV -> UAV), and WAW (UAV -> UAV) on 0xA000 with pure-buffer
        // global barriers MUST remain in 4 separate waves with 3 barriers.
        let mut g = FgGraph::new();
        let d0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        let _raw = g.push_buffer_global_barrier(
            CS,
            CS,
            UAV,
            SRV,
            1,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, SRV)],
        );
        let d1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, SRV)],
        );
        let _war = g.push_buffer_global_barrier(
            CS,
            CS,
            SRV,
            UAV,
            3,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, UAV)],
        );
        let d2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            4,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        let _waw = g.push_buffer_global_barrier(
            CS,
            CS,
            UAV,
            UAV,
            5,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, UAV)],
        );
        let d3 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            6,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );

        let plan = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan.stats.waves_packed, 4);
        assert_eq!(plan.stats.wave_barriers_emitted, 3);
        assert_eq!(plan.stats.buffer_globals_pruned, 0);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 1, len: 1 },
                FgPlanOp::Node(d2),
                FgPlanOp::WaveBarrier { start: 2, len: 1 },
                FgPlanOp::Node(d3),
            ]
        );
    }

    #[test]
    fn phase3c_indirect_dispatch_never_packs_with_argument_buffer_writer() {
        const EI: u32 = sync::EXECUTE_INDIRECT | sync::COMPUTE_SHADING;
        const IA: u32 = access::INDIRECT_ARGUMENT | access::SHADER_RESOURCE;

        // Case 1: With intervening pure-buffer global barrier on arg_buf 0x5000.
        let mut g = FgGraph::new();
        let writer = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x5000, true, CS, UAV)],
        );
        let _b = g.push_buffer_global_barrier(
            CS,
            EI,
            UAV,
            IA,
            1,
            1,
            &[FgResAccess::buffer(0x5000, false, EI, IA)],
        );
        let indirect = g.push_node_tracked(
            FgNodeKind::IndirectDispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[
                FgResAccess::buffer(0x6000, true, CS, UAV),
                FgResAccess::buffer(0x5000, false, EI, IA),
            ],
        );

        let plan = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan.stats.waves_packed, 2);
        assert_eq!(plan.stats.wave_barriers_emitted, 1);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(writer),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(indirect),
            ]
        );
        assert_eq!(plan.barriers[0].sync_after, EI);
        assert_eq!(plan.barriers[0].access_after, IA);

        // Case 2: Even WITHOUT an explicit barrier, IndirectDispatch reading an arg_buf written
        // earlier in the same region MUST split into Wave 1 with a synthesized barrier.
        g.clear();
        let w2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x5000, true, CS, UAV)],
        );
        let ind2 = g.push_node_tracked(
            FgNodeKind::IndirectDispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            1,
            1,
            &[FgResAccess::buffer(0x5000, false, EI, IA)],
        );
        let plan2 = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan2.stats.waves_packed, 2);
        assert_eq!(plan2.stats.wave_barriers_emitted, 1);
        assert_eq!(
            plan2.ops,
            &[
                FgPlanOp::Node(w2),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(ind2),
            ]
        );
    }

    #[test]
    fn phase3c_hard_walls_and_fed_heap_subranges_are_strictly_sound() {
        // A: Unbreakable walls (OpaqueWriteFence, texture barrier / layout transition, FULL
        // barrier, untagged GlobalBarrier) NEVER allow wave packing across them.
        let mut g = FgGraph::new();
        let d0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x100, true, CS, UAV)],
        );
        let tex_wall = g.push_barrier(
            false,
            sync::ALL,
            sync::ALL,
            access::COMMON,
            access::COMMON,
            true,
            1,
            1,
            &[],
        );
        let d1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0x200, true, CS, UAV)],
        );
        let full_wall = g.push_buffer_global_barrier(
            sync::ALL,
            sync::ALL,
            access::COMMON,
            access::COMMON,
            3,
            1,
            &[FgResAccess::buffer(0x200, false, sync::ALL, access::COMMON)],
        );
        let d2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            4,
            1,
            &[FgResAccess::buffer(0x300, true, CS, UAV)],
        );
        let replace_wall = g.push_node_tracked(
            FgNodeKind::OpaqueWriteFence,
            FgPassTag::Unknown,
            true,
            true,
            false,
            5,
            1,
            &[],
        );
        let d3 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            6,
            1,
            &[FgResAccess::buffer(0x400, true, CS, UAV)],
        );
        let plan = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan.stats.opaque_fences, 1);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(tex_wall),
                FgPlanOp::Node(d1),
                FgPlanOp::Node(full_wall),
                FgPlanOp::Node(d2),
                FgPlanOp::Node(replace_wall),
                FgPlanOp::Node(d3),
            ]
        );

        // B: Shared fed-heap buffer sub-ranges: a sub-buffer barrier on [0x1000, 0x2000) lets
        // an independent dispatch reading a disjoint CBV at [0x8000, 0x8400) pack into Wave 0,
        // while a consumer reading overlapping [0x1800, 0x2800) splits strictly into Wave 1!
        g.clear();
        const FED: u64 = 0xFED0_0000;
        let w0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer_range(
                FED, 0x1000, 0x1000, true, CS, UAV,
            )],
        );
        let _bg_sub = g.push_buffer_global_barrier(
            CS,
            CS,
            UAV,
            SRV,
            1,
            1,
            &[FgResAccess::buffer_range(
                FED, 0x1000, 0x1000, false, CS, SRV,
            )],
        );
        let disjoint_cbv = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[
                FgResAccess::buffer_range(FED, 0x8000, 0x400, false, CS, access::CONSTANT_BUFFER),
                FgResAccess::buffer(0x9000, true, CS, UAV),
            ],
        );
        let overlap_reader = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            3,
            1,
            &[FgResAccess::buffer_range(
                FED, 0x1800, 0x1000, false, CS, SRV,
            )],
        );
        let plan_fed = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan_fed.stats.waves_packed, 2);
        assert_eq!(plan_fed.stats.wave_barriers_emitted, 1);
        assert_eq!(
            plan_fed.ops,
            &[
                FgPlanOp::Node(w0),
                FgPlanOp::Node(disjoint_cbv),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(overlap_reader),
            ]
        );

        // C: Whole-resource alias soundness: if a barrier targets whole `FED` (size == 0),
        // even `disjoint_cbv` MUST split into Wave 1 (fail closed!).
        g.clear();
        let w0_whole = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer_range(
                FED, 0x1000, 0x1000, true, CS, UAV,
            )],
        );
        let _bg_whole = g.push_buffer_global_barrier(
            CS,
            CS,
            UAV,
            SRV,
            1,
            1,
            &[FgResAccess::buffer(FED, false, CS, SRV)],
        );
        let cbv_after_whole = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer_range(
                FED,
                0x8000,
                0x400,
                false,
                CS,
                access::CONSTANT_BUFFER,
            )],
        );
        let plan_whole = g.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan_whole.stats.waves_packed, 2);
        assert_eq!(
            plan_whole.ops,
            &[
                FgPlanOp::Node(w0_whole),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(cbv_after_whole),
            ]
        );
    }

    #[test]
    fn non_opaque_enumerated_writer_drops_opaque_fence_without_pruning_barriers() {
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;

        let mut g = FgGraph::new();
        // Barrier A before dispatch.
        let b0 = g.push_barrier(true, CS, CS, UAV, SRV, false, 0, 1, &[]);
        // Compute dispatch with statically known UAV writes (`opaque_write = false`,
        // `has_writes = true`, `accesses_complete = false`).
        let d0 = g.push_node_classified(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            true,
            true,
            false,
            1,
            1,
            &[],
        );
        // Barrier B after dispatch MUST NOT be pruned by Pass 1 even though `d0` is not an OpaqueWriteFence!
        let b1 = g.push_barrier(true, CS, CS, UAV, SRV, false, 2, 1, &[]);
        let d1 = g.push_node_classified(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            false,
            3,
            1,
            &[],
        );

        let plan = g.compile_in_order(false);
        assert_eq!(
            plan.stats.opaque_fences, 0,
            "statically known UAV writer must not inflate opaque_fences"
        );
        assert_eq!(
            plan.stats.barriers_pruned, 0,
            "barrier after non-opaque writer with incomplete accesses must NEVER be pruned"
        );
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d0),
                FgPlanOp::WaveBarrier { start: 1, len: 1 },
                FgPlanOp::Node(d1),
            ]
        );
        let _ = (b0, b1);
    }

    #[test]
    fn pass1_prunes_pure_rar_barriers_and_composite_sync_dominated_globals() {
        const ALL_SH: u32 = sync::ALL_SHADING;
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;
        const CBV: u32 = access::CONSTANT_BUFFER;

        let mut g = FgGraph::new();
        // 1. ALL_SHADING UAV->SRV strictly dominates a following COMPUTE_SHADING UAV->SRV
        //    with zero intervening work.
        let b_outer = g.push_barrier(true, ALL_SH, ALL_SH, UAV, SRV, false, 0, 1, &[]);
        let _b_inner = g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        // 2. Same-domain narrower-stage pure-RAR (ALL_SHADING/SRV -> CS/SRV) is pruned even after work.
        let d0 = g.push_node_classified(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            true,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0x100, true, CS, UAV)],
        );
        let _b_same_domain_rar = g.push_buffer_global_barrier(
            ALL_SH,
            CS,
            SRV | CBV,
            SRV,
            3,
            1,
            &[FgResAccess::buffer(0x200, false, CS, SRV)],
        );
        // 3. Cross-cache RAR (CS/SRV -> ALL_SHADING/CBV) MUST survive to invalidate K$/stage caches!
        let _b_cross_cache_rar = g.push_buffer_global_barrier(
            CS,
            ALL_SH,
            SRV,
            CBV,
            4,
            1,
            &[FgResAccess::buffer(0x300, false, ALL_SH, CBV)],
        );
        // 4. Real RAW barrier (UAV -> SRV) after d0 MUST survive!
        let _b_real = g.push_barrier(true, CS, CS, UAV, SRV, false, 5, 1, &[]);

        let plan = g.compile_in_order(false);
        // 2 barriers pruned in Pass 1 (`_b_inner` + `_b_same_domain_rar`) + 1 call fused by
        // `emit_standalone_region_barriers` batching surviving `_b_cross_cache_rar` & `_b_real`
        // into one `WaveBarrier { start: 1, len: 2 }` while preserving BOTH barriers verbatim.
        assert_eq!(plan.stats.barriers_pruned, 3);
        assert_eq!(plan.stats.buffer_globals_pruned, 2);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d0),
                FgPlanOp::WaveBarrier { start: 1, len: 2 },
            ]
        );
        assert_eq!(plan.barriers[1].sync_before, CS);
        assert_eq!(plan.barriers[1].sync_after, ALL_SH);
        assert_eq!(plan.barriers[1].access_before, SRV);
        assert_eq!(plan.barriers[1].access_after, CBV);
        assert_eq!(plan.barriers[2].access_before, UAV);
        assert_eq!(plan.barriers[2].access_after, SRV);
        let _ = b_outer;
    }

    #[test]
    fn aegisdag_v2_disjoint_uav_burst_packs_into_one_sm_wave_and_elides_intervening_drains() {
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;

        // Classic late-frame SM starvation cavity pattern:
        // [Pre-burst barrier B0] -> D1(write A) -> B_uav -> D2(write B) -> B_uav -> D3(write C) -> B_uav
        let mut g = FgGraph::new();
        let _b0 = g.push_barrier(
            true,
            sync::ALL,
            sync::ALL,
            access::COMMON,
            access::COMMON,
            false,
            0,
            1,
            &[],
        );
        let d1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            1,
            1,
            &[FgResAccess::buffer(0xA001, true, CS, UAV)],
        );
        let _b1 = g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 2, 1, &[]);
        let d2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            3,
            1,
            &[FgResAccess::buffer(0xB002, true, CS, UAV)],
        );
        let _b2 = g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 4, 1, &[]);
        let d3 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            5,
            1,
            &[FgResAccess::buffer(0xC003, true, CS, UAV)],
        );
        let _b3 = g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 6, 1, &[]);

        let plan = g.compile_in_order_aegis_v2(false, true, true, None);
        assert_eq!(plan.stats.waves_packed, 1);
        assert_eq!(plan.stats.uav_barriers_elided, 2);
        assert_eq!(plan.stats.barriers_pruned, 2);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(0), // B0
                FgPlanOp::Node(d1),
                FgPlanOp::Node(d2),
                FgPlanOp::Node(d3),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
            ]
        );

        // Now add D4 reading BOTH A and B: D1/D2/D3 stay in Wave 0, ONE fused WaveBarrier
        // flushes A/B/C, then D4 executes in Wave 1!
        let d4 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            7,
            1,
            &[
                FgResAccess::buffer(0xA001, false, CS, SRV),
                FgResAccess::buffer(0xB002, false, CS, SRV),
            ],
        );
        let plan_join = g.compile_in_order_aegis_v2(false, true, true, None);
        assert_eq!(plan_join.stats.waves_packed, 2);
        assert_eq!(plan_join.stats.uav_barriers_elided, 2);
        assert_eq!(
            plan_join.ops,
            &[
                FgPlanOp::Node(0),
                FgPlanOp::Node(d1),
                FgPlanOp::Node(d2),
                FgPlanOp::Node(d3),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d4),
            ]
        );

        // Opt-out (`allow_wave_pack = false`, i.e. PEGASUS_DAG_WAVEPACK=0) MUST keep every barrier!
        let plan_off = g.compile_in_order_aegis_v2(false, false, true, None);
        assert_eq!(plan_off.stats.uav_barriers_elided, 0);
        assert_eq!(plan_off.stats.waves_packed, 4);
    }

    #[test]
    fn aegisdag_v2_never_elides_raw_war_waw_aliased_or_uncovered_uav_barriers() {
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;
        let dom = Some((sync::ALL, sync::ALL, access::COMMON, access::COMMON));

        // 1. Overlapping WAW on same UAV handle -> NEVER elided!
        let mut g_waw = FgGraph::new();
        let w0 = g_waw.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x1000, true, CS, UAV)],
        );
        let _b = g_waw.push_barrier(true, CS, CS, UAV, UAV, false, 1, 1, &[]);
        let w1 = g_waw.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0x1000, true, CS, UAV)],
        );
        let p_waw = g_waw.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(p_waw.stats.waves_packed, 2);
        assert_eq!(p_waw.stats.uav_barriers_elided, 0);
        assert_eq!(
            p_waw.ops,
            &[
                FgPlanOp::Node(w0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(w1),
            ]
        );

        // 2. Overlapping RAW -> NEVER elided!
        let mut g_raw = FgGraph::new();
        g_raw.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x2000, true, CS, UAV)],
        );
        g_raw.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        g_raw.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0x2000, false, CS, SRV)],
        );
        let p_raw = g_raw.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(p_raw.stats.waves_packed, 2);
        assert_eq!(p_raw.stats.uav_barriers_elided, 0);

        // 3. Overlapping WAR -> NEVER elided!
        let mut g_war = FgGraph::new();
        g_war.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x3000, false, CS, SRV)],
        );
        g_war.push_barrier(true, CS, CS, SRV, UAV, false, 1, 1, &[]);
        g_war.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0x3000, true, CS, UAV)],
        );
        let p_war = g_war.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(p_war.stats.waves_packed, 2);
        assert_eq!(p_war.stats.uav_barriers_elided, 0);

        // 4. Shared heapfeed sub-ranges: disjoint packs, overlapping NEVER elided, whole-resource NEVER elided!
        let mut g_sub_ok = FgGraph::new();
        g_sub_ok.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer_range(0xFEED, 0, 4096, true, CS, UAV)],
        );
        g_sub_ok.push_barrier(true, CS, CS, UAV, UAV, false, 1, 1, &[]);
        g_sub_ok.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer_range(0xFEED, 4096, 4096, true, CS, UAV)],
        );
        let p_sub_ok = g_sub_ok.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(p_sub_ok.stats.waves_packed, 1);

        let mut g_sub_ov = FgGraph::new();
        g_sub_ov.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer_range(0xFEED, 0, 4096, true, CS, UAV)],
        );
        g_sub_ov.push_barrier(true, CS, CS, UAV, UAV, false, 1, 1, &[]);
        g_sub_ov.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer_range(0xFEED, 2048, 4096, true, CS, UAV)],
        );
        let p_sub_ov = g_sub_ov.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(p_sub_ov.stats.waves_packed, 2);
        assert_eq!(p_sub_ov.stats.uav_barriers_elided, 0);

        // 5. Missing pre-region covering barrier (initial_global_dom = None) -> fail closed!
        let p_nocov = g_sub_ok.compile_in_order_aegis_v2(false, true, true, None);
        assert_eq!(p_nocov.stats.waves_packed, 2);
        assert_eq!(p_nocov.stats.uav_barriers_elided, 0);

        // 6. Aliased / incomplete access tracking (`accesses_complete = false`) -> NEVER elided!
        let mut g_alias = FgGraph::new();
        g_alias.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            false, // incomplete (e.g. pool_placed / aliased heap!)
            0,
            1,
            &[FgResAccess::buffer(0xA001, true, CS, UAV)],
        );
        g_alias.push_barrier(true, CS, CS, UAV, UAV, false, 1, 1, &[]);
        g_alias.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0xB002, true, CS, UAV)],
        );
        let p_alias = g_alias.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(p_alias.stats.waves_packed, 2);
        assert_eq!(p_alias.stats.uav_barriers_elided, 0);
    }

    #[test]
    fn aegisdag_v2_multi_wave_min_wave_and_last_write_gt_barrier_wave_edge_cases() {
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;
        let dom = Some((sync::ALL, sync::ALL, access::COMMON, access::COMMON));

        // Edge case 1: Wave 0 writes A (D0), disjoint barrier B0 (at wave 0), Wave 1 ALSO
        // writes A (D1, forced to wave 1 by WAW on A -> A.last_write_wave == 1 > B0.barrier_wave == 0
        // while A.min_write_wave == 0 <= 0), and Wave 1 also reads A? Actually D2 in Wave 1
        // writing B + reading A: Step 3a at wave 1 MUST still trigger B0 even though
        // A.last_write_wave is 1 (from D1) because A was ALSO written at wave 0!
        let mut g = FgGraph::new();
        let d0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        let _b0 = g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 1, 1, &[]);
        let d1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        let _b1 = g.push_barrier(true, CS, CS, UAV, SRV, false, 3, 1, &[]);
        let d2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            4,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, SRV)],
        );
        let plan = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan.stats.waves_packed, 3);
        assert_eq!(plan.stats.wave_barriers_emitted, 2);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d1),
                FgPlanOp::WaveBarrier { start: 1, len: 1 },
                FgPlanOp::Node(d2),
            ]
        );

        // Edge case 2: Same barrier wave 0 where Wave 0 writes A, B0 is at wave 0, Wave 0
        // writes X, B_x is at wave 0, Wave 1 reads X and ALSO writes A (so in Pass 2 A has
        // wave 0 write + wave 1 write, last_write_wave = 1 > barrier_wave = 0), then Wave 1
        // also contains a node reading A? Wait: an in-order reader of A after B0+D1 without
        // a barrier between D1 and D2 stays in Wave 1 and checks `B0` at wave 1 boundary!
        g.clear();
        let w0_a = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0xA000, true, CS, UAV)],
        );
        let _b_a = g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        let w1_a_write = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[
                FgResAccess::buffer(0xA000, true, CS, UAV),
                FgResAccess::buffer(0xB000, true, CS, UAV),
            ],
        );
        let w1_a_read = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            3,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, SRV)],
        );
        let plan2 = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan2.stats.waves_packed, 2);
        assert_eq!(plan2.stats.wave_barriers_emitted, 1);
        assert_eq!(
            plan2.ops,
            &[
                FgPlanOp::Node(w0_a),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(w1_a_write),
                FgPlanOp::Node(w1_a_read),
            ]
        );

        // Edge case 3: Wave 0 reads A (NO write), B0 at wave 0, Wave 1 writes X (disjoint ->
        // actually forces wave 1 via WAW on X), Wave 1 also writes A (so min_read_wave == 0,
        // min_write_wave == 1). A subsequent read of A in Wave 1 MUST NOT falsely trigger B0
        // against wave 0's read, whereas a write of A in Wave 1 DOES trigger B0 (WAR)!
        g.clear();
        let r0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[
                FgResAccess::buffer(0xA000, false, CS, SRV),
                FgResAccess::buffer(0xC000, true, CS, UAV),
            ],
        );
        let _b_rar = g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        let r1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0xA000, false, CS, SRV)],
        );
        // r0 read A and wrote C; r1 ONLY reads A (disjoint from C, RAR on A) -> packs into Wave 0!
        let plan3 = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan3.stats.waves_packed, 1);
        assert_eq!(
            plan3.ops,
            &[
                FgPlanOp::Node(r0),
                FgPlanOp::Node(r1),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
            ]
        );
    }

    #[test]
    fn aegisdag_v2_subrange_intrusive_chain_packs_disjoint_and_triggers_overlap() {
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;
        const FEED: u64 = 0xFEED_0000;
        let dom = Some((sync::ALL, sync::ALL, access::COMMON, access::COMMON));

        // 3 disjoint sub-range writes on the SAME `FEED` backing resource separated by
        // disjoint-UAV barriers pack into Wave 0; an overlapping reader splits into Wave 1
        // and triggers the barrier; a disjoint slice writer after Wave 1 packs into Wave 1;
        // a reader of that slice splits into Wave 2!
        let mut g = FgGraph::new();
        let d0 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer_range(FEED, 0, 1024, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 1, 1, &[]);
        let d1 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer_range(FEED, 1024, 1024, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 3, 1, &[]);
        let d2 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            4,
            1,
            &[FgResAccess::buffer_range(FEED, 2048, 1024, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 5, 1, &[]);
        let d3_overlap = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            6,
            1,
            &[FgResAccess::buffer_range(FEED, 512, 1024, false, CS, SRV)],
        );
        g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 7, 1, &[]);
        let d4_disjoint = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            8,
            1,
            &[FgResAccess::buffer_range(FEED, 4096, 1024, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, 9, 1, &[]);
        let d5_read_d4 = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            10,
            1,
            &[FgResAccess::buffer_range(FEED, 4096, 512, false, CS, SRV)],
        );

        let plan = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan.stats.waves_packed, 3);
        assert_eq!(plan.stats.wave_barriers_emitted, 2);
        assert_eq!(plan.stats.uav_barriers_elided, 3);
        assert_eq!(
            plan.ops,
            &[
                FgPlanOp::Node(d0),
                FgPlanOp::Node(d1),
                FgPlanOp::Node(d2),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(d3_overlap),
                FgPlanOp::Node(d4_disjoint),
                FgPlanOp::WaveBarrier { start: 1, len: 1 },
                FgPlanOp::Node(d5_read_d4),
            ]
        );

        // Mixed sub-range then whole-resource (`size == 0`) on same `res_id` MUST conservatively
        // overlap and split into Wave 1 (fail closed!).
        g.clear();
        let sub_w = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer_range(FEED, 0, 1024, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        let whole_r = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(FEED, false, CS, SRV)],
        );
        let plan_mixed = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan_mixed.stats.waves_packed, 2);
        assert_eq!(
            plan_mixed.ops,
            &[
                FgPlanOp::Node(sub_w),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(whole_r),
            ]
        );

        // Reverse order: whole-resource write (`size == 0`) then sub-range read (`size != 0`)
        // MUST also split into Wave 1!
        g.clear();
        let whole_w = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(FEED, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        let sub_r = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer_range(FEED, 8192, 256, false, CS, SRV)],
        );
        let plan_rev = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan_rev.stats.waves_packed, 2);
        assert_eq!(
            plan_rev.ops,
            &[
                FgPlanOp::Node(whole_w),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(sub_r),
            ]
        );
    }

    #[test]
    fn aegisdag_v2_large_region_256_dispatches_64_resources_exact_waves_and_oracle_parity() {
        const CS: u32 = sync::COMPUTE_SHADING;
        const UAV: u32 = access::UNORDERED_ACCESS;
        const SRV: u32 = access::SHADER_RESOURCE;
        let dom = Some((sync::ALL, sync::ALL, access::COMMON, access::COMMON));

        // 1. 256 dispatches over 256 distinct resources with a disjoint-UAV barrier after each:
        //    packs all 256 dispatches into ONE SM wave and elides 255 barriers in linear time.
        let mut g = FgGraph::new();
        let mut nodes_256 = Vec::with_capacity(256);
        for i in 0u32..256 {
            let res_id = 0x20_0000 + u64::from(i) * 0x100;
            let n = g.push_node_tracked(
                FgNodeKind::Dispatch,
                FgPassTag::Unknown,
                false,
                false,
                true,
                i * 2,
                1,
                &[FgResAccess::buffer(res_id, true, CS, UAV)],
            );
            nodes_256.push(n);
            g.push_barrier(true, CS, CS, UAV, UAV | SRV, false, i * 2 + 1, 1, &[]);
        }
        let plan_256 = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan_256.stats.waves_packed, 1);
        assert_eq!(plan_256.stats.wave_barriers_emitted, 1);
        assert_eq!(plan_256.stats.uav_barriers_elided, 255);
        assert_eq!(plan_256.ops.len(), 257);
        for (k, &nid) in nodes_256.iter().enumerate() {
            assert_eq!(plan_256.ops[k], FgPlanOp::Node(nid));
        }
        assert!(matches!(
            plan_256.ops[256],
            FgPlanOp::WaveBarrier { start: 0, len: 1 }
        ));

        // 2. 256 dispatches cycling 64 resources (4 passes, barrier after every dispatch):
        //    Wave 0 packs all 64 disjoint writes (eliding 63 barriers); subsequent dispatches
        //    advance past each active `latest_disjoint_uav_wave`, producing exact 193 waves.
        g.clear();
        for i in 0u32..256 {
            let res_id = 0x10_0000 + u64::from(i % 64) * 0x100;
            let is_write = (i / 64) % 2 == 0;
            let acc_mask = if is_write { UAV } else { SRV };
            g.push_node_tracked(
                FgNodeKind::Dispatch,
                FgPassTag::Unknown,
                false,
                false,
                true,
                i * 2,
                1,
                &[FgResAccess::buffer(res_id, is_write, CS, acc_mask)],
            );
            g.push_barrier(true, CS, CS, UAV | SRV, UAV | SRV, false, i * 2 + 1, 1, &[]);
        }
        let plan_64 = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan_64.stats.waves_packed, 193);
        assert_eq!(plan_64.stats.uav_barriers_elided, 63);
        assert_eq!(plan_64.stats.barriers_pruned, 63);

        // Verify `has_prior_wave_overlap` matches a brute-force linear scan across every
        // resource, read/write polarity, and wave threshold in the compiled 256-dispatch region!
        let cur_acc_gen = g.acc_gen;
        assert_eq!(g.wave_accesses.len(), g.wave_acc_next.len());
        for res_idx in 0u64..66 {
            let res_id = 0x10_0000 + res_idx * 0x100;
            for is_write in [false, true] {
                let probe =
                    FgResAccess::buffer(res_id, is_write, CS, if is_write { UAV } else { SRV });
                for max_wave in [0u32, 1, 2, 64, 128, 192] {
                    let expected = g.wave_accesses.iter().any(|&(pw, pa)| {
                        pw <= max_wave
                            && pa.res_id == probe.res_id
                            && (pa.is_write || probe.is_write)
                            && ranges_overlap(pa.offset, pa.size, probe.offset, probe.size)
                    });
                    let actual = g.has_prior_wave_overlap(cur_acc_gen, probe, max_wave);
                    assert_eq!(
                        actual, expected,
                        "mismatch for res={res_id:#x} is_write={is_write} max_wave={max_wave}"
                    );
                }
            }
        }

        // 3. Compile a fresh region after clear() to verify generation-stamped `acc_gen` &
        //    `wave_acc_next` reuse cleanly without stale links.
        g.clear();
        let a = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            0,
            1,
            &[FgResAccess::buffer(0x10_0000, true, CS, UAV)],
        );
        g.push_barrier(true, CS, CS, UAV, SRV, false, 1, 1, &[]);
        let b = g.push_node_tracked(
            FgNodeKind::Dispatch,
            FgPassTag::Unknown,
            false,
            false,
            true,
            2,
            1,
            &[FgResAccess::buffer(0x10_0100, true, CS, UAV)],
        );
        let plan_reused = g.compile_in_order_aegis_v2(false, true, true, dom);
        assert_eq!(plan_reused.stats.waves_packed, 1);
        assert_eq!(
            plan_reused.ops,
            &[
                FgPlanOp::Node(a),
                FgPlanOp::Node(b),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
            ]
        );
    }
}
