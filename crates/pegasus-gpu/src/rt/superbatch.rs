//! Phase 3D: Frame-Graph RT BLAS Super-Batcher (`PEGASUS_FG_RT_SUPERBATCH`).
//!
//! RAGE issues ~20 consecutive bottom-level `BuildRaytracingAccelerationStructureBatched2X`
//! calls back-to-back on the exact same command list because Xbox Series X reuses a tiny
//! transient scratch buffer (`gbuf_new_rw_transient`) separated by scratch UAV barriers.
//! Recording each call separately emits ~42 full-GPU SM drains (`uav_barrier -> position copies
//! -> BLAS builds -> uav_barrier`) per frame.
//!
//! This module queues consecutive bottom-level (`!top`) `Job`s per `title_list` into a
//! [`PendingBlasBatch`], safely absorbs redundant pure-scratch UAV barriers between fused calls,
//! forces 100% disjoint `ScratchRing` slices whenever `>= 2` title calls (or overlapping scratch
//! ranges) are fused, and flushes the entire super-batch in ONE parallel GPU wave right before:
//! - any top-level (TLAS) build,
//! - any duplicate `target_name` (preventing WAW hazards on the same BLAS),
//! - any capacity ceiling (`MAX_PENDING_BLASES`, `ScratchRing` max slice, decode/transform caps),
//! - any `rt::build::copied` or `rt::build::rehydrated`,
//! - any draw, dispatch, indirect execution, copy, clear, resolve, query, non-scratch barrier,
//!   split/wait, foreign recorder, or command list close.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_NO_ACCESS,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_SYNC_COPY,
    D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_SYNC_DRAW, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
    D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_SYNC_RESOLVE,
    D3D12_BARRIER_TYPE_BUFFER, D3D12_BUFFER_BARRIER, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_TYPE_UAV,
};

use super::build::Job;
use crate::shadow::Shadow;
use std::sync::Arc;

/// Maximum bottom-level BLAS jobs accumulated in a single super-batch before flushing.
pub(super) const MAX_PENDING_BLASES: usize = 512;
/// Maximum top-level TLAS jobs accumulated in a single super-batch before flushing.
pub(super) const MAX_PENDING_TLASES: usize = 128;
/// Maximum concurrent RT builds permitted without an intervening UAV barrier on AMD RDNA 2
/// (`GpuFamily::AmdRdna2`) to prevent DXR 1.1 command-processor hangs (`0x887A0006`).
pub(crate) const RDNA2_MAX_CONCURRENT_RT_BUILDS: usize = 4;

/// Effective per-super-batch task ceiling (`4` on RDNA 2 safe mode; full `512`/`128` everywhere else).
#[inline]
pub(super) const fn effective_max_pending_tasks(is_top: bool, rdna2_rt_safe: bool) -> usize {
    if rdna2_rt_safe {
        RDNA2_MAX_CONCURRENT_RT_BUILDS
    } else if is_top {
        MAX_PENDING_TLASES
    } else {
        MAX_PENDING_BLASES
    }
}

/// Whether title scratch UAV barriers may be absorbed into a pending/async RT batch.
/// Disabled strictly under AMD RDNA 2 RT safe mode so title barriers always flush in order.
#[inline]
pub(super) const fn allow_scratch_barrier_absorption(rdna2_rt_safe: bool) -> bool {
    !rdna2_rt_safe
}
/// Hard ceiling on combined `own_scratch` bytes for one super-batch when no `ScratchRing` cap is present.
pub(super) const FALLBACK_MAX_BATCH_SCRATCH_BYTES: u64 = 16 << 20;
/// Absolute safety cap on combined `own_scratch` bytes for one super-batch (`64 MiB`).
pub(super) const HARD_MAX_BATCH_SCRATCH_BYTES: u64 = 64 << 20;
/// Maximum combined decoded-input bytes (`decode_inputs`) per super-batch (`16 MiB`).
pub(super) const MAX_PENDING_DECODE_BYTES: u64 = 16 << 20;
/// Maximum combined 3x4 geometry transforms (`place_transforms`) per super-batch (`4096 * 48 B = 192 KiB`).
pub(super) const MAX_PENDING_TRANSFORMS: usize = 4096;

/// Resolves the per-super-batch scratch ceiling (`max_scratch_bytes`) for the active execution
/// path and GPU VRAM tier:
/// - Inline DIRECT path (`!async_rt_active`, or batches carrying inline OMM bakes): strictly
///   bounded by `ring_max_single_alloc` (`8–16 MiB`) so `ScratchRing` allocations never overflow.
/// - Hardware `ASYNC_RT` path (backed by pooled `pegasus_async::alloc_scratch` buffers): scales
///   cleanly by dedicated VRAM (`64 MiB` on `>= 20 GiB`, `32 MiB` on `12..20 GiB`, and bounded
///   to `ring_max_single_alloc.min(16 MiB)` on `< 12 GiB` / pre-probe GPUs) to eliminate
///   excessive `cap=9.6/f` downtown super-batch flushes without risking OOM on 8–10 GB cards.
#[inline]
pub(super) const fn batch_scratch_cap_for_vram(
    dedicated_vram_bytes: u64,
    async_rt_active: bool,
    ring_max_single_alloc: u64,
) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    if !async_rt_active {
        return if ring_max_single_alloc < HARD_MAX_BATCH_SCRATCH_BYTES {
            ring_max_single_alloc
        } else {
            HARD_MAX_BATCH_SCRATCH_BYTES
        };
    }
    if dedicated_vram_bytes >= 20 * GIB {
        HARD_MAX_BATCH_SCRATCH_BYTES
    } else if dedicated_vram_bytes >= 12 * GIB {
        32 * MIB
    } else if ring_max_single_alloc < 16 * MIB {
        ring_max_single_alloc
    } else {
        16 * MIB
    }
}

/// Limits matching `barriers/title.rs` for safe title barrier inspection.
const MOST_BARRIER_GROUPS: u32 = 256;
const MOST_BARRIER_ENTRIES: u32 = 1024;
const BUFFER_GROUP_KIND: u32 = D3D12_BARRIER_TYPE_BUFFER.0 as u32;
const LEGACY_UAV_KIND: u32 = D3D12_RESOURCE_BARRIER_TYPE_UAV.0 as u32;

const SYNC_NONE: u32 = D3D12_BARRIER_SYNC_NONE.0 as u32;
const SYNC_NON_SCRATCH_COMMON_MASK: u32 = (D3D12_BARRIER_SYNC_COPY.0
    | D3D12_BARRIER_SYNC_RESOLVE.0
    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
    | D3D12_BARRIER_SYNC_DRAW.0
    | D3D12_BARRIER_SYNC_RENDER_TARGET.0
    | D3D12_BARRIER_SYNC_DEPTH_STENCIL.0) as u32;

const ACCESS_COMMON: u32 = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
const ACCESS_SCRATCH_UAV_MASK: u32 = (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0)
    as u32;

/// Raw title `D3D12_BARRIER_GROUP` layout (matches `barriers/title.rs`).
#[repr(C)]
struct RawBarrierGroup {
    kind: u32,
    len: u32,
    entries: *const u8,
}

/// Raw title `D3D12_BUFFER_BARRIER` layout (matches `barriers/title.rs`).
#[repr(C)]
struct RawBufferBarrier {
    stages: [u32; 2],
    accesses: [u32; 2],
    object: usize,
    offset: u64,
    bytes: u64,
}

/// Raw title legacy `D3D12_RESOURCE_BARRIER` layout (matches `list/copies.rs`).
#[repr(C)]
struct RawLegacyBarrier {
    kind: u32,
    flags: u32,
    resource: usize,
    middle: u64,
    end: u64,
}

const _BARRIER_ABI: () = {
    assert!(std::mem::size_of::<RawBarrierGroup>() == std::mem::size_of::<D3D12_BARRIER_GROUP>());
    assert!(std::mem::size_of::<RawBufferBarrier>() == std::mem::size_of::<D3D12_BUFFER_BARRIER>());
    assert!(
        std::mem::size_of::<RawLegacyBarrier>() == std::mem::size_of::<D3D12_RESOURCE_BARRIER>()
    );
};

/// Why a [`PendingBlasBatch`] was flushed onto its command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SuperBatchFlushReason {
    Tlas,
    DuplicateTarget,
    CapacityCap,
    Barrier,
    DrawOrDispatch,
    CopyOrOther,
    RtOther,
    Close,
}

/// Snapshot of Phase 3D RT BLAS super-batcher telemetry counters (cumulative for `state.json`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SuperBatchSnapshot {
    pub(crate) calls_in: u64,
    pub(crate) flushes_out: u64,
    pub(crate) blases_total: u64,
    pub(crate) blases_fused: u64,
    pub(crate) tlases_total: u64,
    pub(crate) tlases_fused: u64,
    pub(crate) scratch_barriers_absorbed: u64,
}

struct TelemetryBank {
    calls_in: AtomicU64,
    flushes_out: AtomicU64,
    blases_total: AtomicU64,
    blases_fused: AtomicU64,
    tlas_calls_in: AtomicU64,
    tlas_flushes_out: AtomicU64,
    tlases_total: AtomicU64,
    tlases_fused: AtomicU64,
    scratch_barriers_absorbed: AtomicU64,
    flush_tlas: AtomicU64,
    flush_dup: AtomicU64,
    flush_cap: AtomicU64,
    flush_barrier: AtomicU64,
    flush_draw: AtomicU64,
    flush_copy: AtomicU64,
    flush_rt_other: AtomicU64,
    flush_close: AtomicU64,
}

impl TelemetryBank {
    const fn new() -> Self {
        Self {
            calls_in: AtomicU64::new(0),
            flushes_out: AtomicU64::new(0),
            blases_total: AtomicU64::new(0),
            blases_fused: AtomicU64::new(0),
            tlas_calls_in: AtomicU64::new(0),
            tlas_flushes_out: AtomicU64::new(0),
            tlases_total: AtomicU64::new(0),
            tlases_fused: AtomicU64::new(0),
            scratch_barriers_absorbed: AtomicU64::new(0),
            flush_tlas: AtomicU64::new(0),
            flush_dup: AtomicU64::new(0),
            flush_cap: AtomicU64::new(0),
            flush_barrier: AtomicU64::new(0),
            flush_draw: AtomicU64::new(0),
            flush_copy: AtomicU64::new(0),
            flush_rt_other: AtomicU64::new(0),
            flush_close: AtomicU64::new(0),
        }
    }

    fn note_reason(&self, reason: SuperBatchFlushReason) {
        let counter = match reason {
            SuperBatchFlushReason::Tlas => &self.flush_tlas,
            SuperBatchFlushReason::DuplicateTarget => &self.flush_dup,
            SuperBatchFlushReason::CapacityCap => &self.flush_cap,
            SuperBatchFlushReason::Barrier => &self.flush_barrier,
            SuperBatchFlushReason::DrawOrDispatch => &self.flush_draw,
            SuperBatchFlushReason::CopyOrOther => &self.flush_copy,
            SuperBatchFlushReason::RtOther => &self.flush_rt_other,
            SuperBatchFlushReason::Close => &self.flush_close,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

static WINDOW_STATS: TelemetryBank = TelemetryBank::new();
static CUMULATIVE_STATS: TelemetryBank = TelemetryBank::new();
static REJECT_LOG_COUNT: AtomicU32 = AtomicU32::new(0);

#[inline]
pub(super) fn note_call_in(is_top: bool) {
    if is_top {
        WINDOW_STATS.tlas_calls_in.fetch_add(1, Ordering::Relaxed);
        CUMULATIVE_STATS
            .tlas_calls_in
            .fetch_add(1, Ordering::Relaxed);
    } else {
        WINDOW_STATS.calls_in.fetch_add(1, Ordering::Relaxed);
        CUMULATIVE_STATS.calls_in.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn note_flush_out(is_top: bool, calls_in: u32, count: usize, reason: SuperBatchFlushReason) {
    let total = count as u64;
    let fused = if calls_in >= 2 { total } else { 0 };
    if is_top {
        WINDOW_STATS
            .tlas_flushes_out
            .fetch_add(1, Ordering::Relaxed);
        WINDOW_STATS
            .tlases_total
            .fetch_add(total, Ordering::Relaxed);
        WINDOW_STATS
            .tlases_fused
            .fetch_add(fused, Ordering::Relaxed);
        CUMULATIVE_STATS
            .tlas_flushes_out
            .fetch_add(1, Ordering::Relaxed);
        CUMULATIVE_STATS
            .tlases_total
            .fetch_add(total, Ordering::Relaxed);
        CUMULATIVE_STATS
            .tlases_fused
            .fetch_add(fused, Ordering::Relaxed);
    } else {
        WINDOW_STATS.flushes_out.fetch_add(1, Ordering::Relaxed);
        WINDOW_STATS
            .blases_total
            .fetch_add(total, Ordering::Relaxed);
        WINDOW_STATS
            .blases_fused
            .fetch_add(fused, Ordering::Relaxed);
        WINDOW_STATS.note_reason(reason);
        CUMULATIVE_STATS.flushes_out.fetch_add(1, Ordering::Relaxed);
        CUMULATIVE_STATS
            .blases_total
            .fetch_add(total, Ordering::Relaxed);
        CUMULATIVE_STATS
            .blases_fused
            .fetch_add(fused, Ordering::Relaxed);
        CUMULATIVE_STATS.note_reason(reason);
    }
}

#[inline]
fn note_scratch_barrier_absorbed() {
    WINDOW_STATS
        .scratch_barriers_absorbed
        .fetch_add(1, Ordering::Relaxed);
    CUMULATIVE_STATS
        .scratch_barriers_absorbed
        .fetch_add(1, Ordering::Relaxed);
}

/// Cumulative Phase 3D super-batch telemetry snapshot for `diag_snapshot/state.json`.
pub(crate) fn superbatch_telemetry_snapshot() -> SuperBatchSnapshot {
    SuperBatchSnapshot {
        calls_in: CUMULATIVE_STATS.calls_in.load(Ordering::Relaxed),
        flushes_out: CUMULATIVE_STATS.flushes_out.load(Ordering::Relaxed),
        blases_total: CUMULATIVE_STATS.blases_total.load(Ordering::Relaxed),
        blases_fused: CUMULATIVE_STATS.blases_fused.load(Ordering::Relaxed),
        tlases_total: CUMULATIVE_STATS.tlases_total.load(Ordering::Relaxed),
        tlases_fused: CUMULATIVE_STATS.tlases_fused.load(Ordering::Relaxed),
        scratch_barriers_absorbed: CUMULATIVE_STATS
            .scratch_barriers_absorbed
            .load(Ordering::Relaxed),
    }
}

/// Emits the periodic (~5s) `framegraph: rt-superbatch:` telemetry line.
pub(crate) fn report_superbatch_line(frame_count: f64) {
    if !crate::perf_flags::opt_fg_rt_superbatch() || frame_count <= 0.0 {
        return;
    }
    let take = |c: &AtomicU64| c.swap(0, Ordering::Relaxed);
    let calls_in = take(&WINDOW_STATS.calls_in);
    let flushes_out = take(&WINDOW_STATS.flushes_out);
    let blases_total = take(&WINDOW_STATS.blases_total);
    let blases_fused = take(&WINDOW_STATS.blases_fused);
    let tlas_calls_in = take(&WINDOW_STATS.tlas_calls_in);
    let tlas_flushes_out = take(&WINDOW_STATS.tlas_flushes_out);
    let tlases_total = take(&WINDOW_STATS.tlases_total);
    let tlases_fused = take(&WINDOW_STATS.tlases_fused);
    let absorbed = take(&WINDOW_STATS.scratch_barriers_absorbed);
    let f_tlas = take(&WINDOW_STATS.flush_tlas);
    let f_dup = take(&WINDOW_STATS.flush_dup);
    let f_cap = take(&WINDOW_STATS.flush_cap);
    let f_bar = take(&WINDOW_STATS.flush_barrier);
    let f_draw = take(&WINDOW_STATS.flush_draw);
    let f_copy = take(&WINDOW_STATS.flush_copy);
    let f_rt = take(&WINDOW_STATS.flush_rt_other);
    let f_close = take(&WINDOW_STATS.flush_close);
    if calls_in == 0 && flushes_out == 0 && tlas_calls_in == 0 && tlas_flushes_out == 0 {
        return;
    }
    let d = frame_count.max(1.0);
    tracing::info!(
        "framegraph: rt-superbatch: calls_in={:.1}/f, flushes_out={:.1}/f, \
         blases_fused={:.1}/f ({:.1}/f total), tlas_calls={:.1}/f -> {:.1}/f \
         (tlases_fused={:.1}/f of {:.1}/f), scratch_barriers_absorbed={:.1}/f \
         [tlas={:.1} dup={:.1} cap={:.1} barrier={:.1} draw={:.1} copy={:.1} rt={:.1} close={:.1}]",
        calls_in as f64 / d,
        flushes_out as f64 / d,
        blases_fused as f64 / d,
        blases_total as f64 / d,
        tlas_calls_in as f64 / d,
        tlas_flushes_out as f64 / d,
        tlases_fused as f64 / d,
        tlases_total as f64 / d,
        absorbed as f64 / d,
        f_tlas as f64 / d,
        f_dup as f64 / d,
        f_cap as f64 / d,
        f_bar as f64 / d,
        f_draw as f64 / d,
        f_copy as f64 / d,
        f_rt as f64 / d,
        f_close as f64 / d,
    );
}

/// Queued homogeneous RT builds (all bottom-level `!top` BLASes, or all top-level `top` TLASes)
/// awaiting fused recording on one `title_list`. Never mixes BLAS and TLAS jobs in the same batch.
pub(super) struct PendingBlasBatch {
    pub(super) is_top: bool,
    pub(super) tasks: Vec<Job>,
    pub(super) refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    pub(super) scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    pub(super) targets: HashSet<u64>,
    /// Extra title VA read spans (e.g. TLAS instance descriptor ranges) excluded from scratch
    /// barrier absorption.
    pub(super) read_spans: Vec<(u64, u64)>,
    /// Title VA spans `[lo, hi)` of title scratch slices observed in `tasks`.
    pub(super) title_scratch_spans: Vec<(u64, u64)>,
    /// Host GPU VA spans `[lo, hi)` of `task.scratch_slice` for overlap detection.
    pub(super) host_scratch_spans: Vec<(u64, u64)>,
    pub(super) calls_in: u32,
    pub(super) absorbed_scratch_barriers: u32,
    pub(super) estimated_own_scratch: u64,
    pub(super) estimated_decode_bytes: u64,
    pub(super) transform_count: usize,
    pub(super) scratch_overlap: bool,
}

impl PendingBlasBatch {
    fn new(is_top: bool) -> Self {
        Self {
            is_top,
            tasks: Vec::with_capacity(if is_top { 40 } else { 64 }),
            refreshes: Vec::with_capacity(if is_top { 0 } else { 128 }),
            scratch_refreshes: Vec::with_capacity(if is_top { 40 } else { 64 }),
            targets: HashSet::with_capacity(if is_top { 40 } else { 64 }),
            read_spans: Vec::with_capacity(if is_top { 40 } else { 0 }),
            title_scratch_spans: Vec::with_capacity(32),
            host_scratch_spans: Vec::with_capacity(64),
            calls_in: 0,
            absorbed_scratch_barriers: 0,
            estimated_own_scratch: 0,
            estimated_decode_bytes: 0,
            transform_count: 0,
            scratch_overlap: false,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    /// True if adding a batch with these counts/bytes would exceed any safe single-batch ceiling.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn would_exceed_cap(
        &self,
        add_tasks: usize,
        add_scratch: u64,
        add_decode: u64,
        add_transforms: usize,
        max_scratch_bytes: u64,
    ) -> bool {
        self.would_exceed_cap_for(
            add_tasks,
            add_scratch,
            add_decode,
            add_transforms,
            max_scratch_bytes,
            false,
        )
    }

    /// True if adding a batch with these counts/bytes would exceed any safe single-batch ceiling
    /// under `rdna2_rt_safe` (capping concurrent RT builds at `<= 4` on RDNA 2 while preserving
    /// full `512`/`128` fusion on all other GPUs).
    pub(super) fn would_exceed_cap_for(
        &self,
        add_tasks: usize,
        add_scratch: u64,
        add_decode: u64,
        add_transforms: usize,
        max_scratch_bytes: u64,
        rdna2_rt_safe: bool,
    ) -> bool {
        if self.tasks.is_empty() {
            return false;
        }
        let max_tasks = effective_max_pending_tasks(self.is_top, rdna2_rt_safe);
        let scratch_cap = max_scratch_bytes.min(HARD_MAX_BATCH_SCRATCH_BYTES);
        self.tasks.len().saturating_add(add_tasks) > max_tasks
            || self.estimated_own_scratch.saturating_add(add_scratch) > scratch_cap
            || self.estimated_decode_bytes.saturating_add(add_decode) > MAX_PENDING_DECODE_BYTES
            || self.transform_count.saturating_add(add_transforms) > MAX_PENDING_TRANSFORMS
    }

    /// Appends one incoming homogeneous `built()` call into this pending super-batch.
    #[allow(clippy::too_many_arguments)]
    fn push_call(
        &mut self,
        tasks: Vec<Job>,
        refreshes: Vec<(Arc<Shadow>, u64, u64)>,
        scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
        title_scratch_spans: Vec<(u64, u64)>,
        host_scratch_spans: Vec<(u64, u64)>,
        scratch_est: u64,
        decode_est: u64,
        transforms: usize,
    ) {
        if !self.scratch_overlap
            && (has_internal_overlap(&host_scratch_spans)
                || has_cross_overlap(&self.host_scratch_spans, &host_scratch_spans))
        {
            self.scratch_overlap = true;
            if super::phase78_opt_enabled() {
                // Once overlap is detected, `should_force_own_scratch` is permanently true and
                // future calls skip overlap checks; free retained scratch span history immediately.
                self.host_scratch_spans.clear();
            }
        }
        for task in &tasks {
            self.targets.insert(task.target_name);
            if let Some(span) = task.instance_copy_span() {
                push_merged_span(&mut self.read_spans, span);
            }
        }
        self.tasks.extend(tasks);
        self.refreshes.extend(refreshes);
        self.scratch_refreshes.extend(scratch_refreshes);
        for span in title_scratch_spans {
            push_merged_span(&mut self.title_scratch_spans, span);
        }
        if super::phase78_opt_enabled() {
            if !self.scratch_overlap {
                // Merge contiguous/adjacent host scratch slices (`[a, b) + [b, c) -> [a, c)`)
                // so linear scratch cursors stay O(1) spans across large fused super-batches
                // while preserving 100% exact cross-overlap detection.
                for span in host_scratch_spans {
                    push_merged_span(&mut self.host_scratch_spans, span);
                }
            }
        } else {
            self.host_scratch_spans.extend(host_scratch_spans);
        }
        self.calls_in = self.calls_in.saturating_add(1);
        self.estimated_own_scratch = self.estimated_own_scratch.saturating_add(scratch_est);
        self.estimated_decode_bytes = self.estimated_decode_bytes.saturating_add(decode_est);
        self.transform_count = self.transform_count.saturating_add(transforms);
    }

    /// Prepares the batch right before `record_batch`: forces disjoint `own_scratch`
    /// (`scratch_slice = None`) whenever `>= 2` title calls were fused, any scratch slice
    /// overlapped, or any title scratch barrier was absorbed.
    pub(super) fn finalize_for_record(&mut self) -> bool {
        let force_own = should_force_own_scratch(
            self.calls_in,
            self.scratch_overlap,
            self.absorbed_scratch_barriers,
        );
        if force_own {
            for task in &mut self.tasks {
                task.clear_title_scratch();
            }
            self.scratch_refreshes.clear();
        }
        force_own
    }
}

/// Pending bottom-level BLAS super-batches keyed by title command list pointer (`usize`).
static PENDING_BLAS: OnceLock<Mutex<HashMap<usize, PendingBlasBatch>>> = OnceLock::new();

fn pending_map() -> std::sync::MutexGuard<'static, HashMap<usize, PendingBlasBatch>> {
    PENDING_BLAS
        .get_or_init(|| Mutex::new(HashMap::with_capacity(16)))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------------------------
// Pure Hazard / Overlap / Scratch-Barrier Predicates (Unit-Tested)
// ---------------------------------------------------------------------------------------------

/// True iff half-open intervals `[a_lo, a_hi)` and `[b_lo, b_hi)` are non-empty and overlap.
#[inline]
pub(super) fn spans_overlap(a_lo: u64, a_hi: u64, b_lo: u64, b_hi: u64) -> bool {
    a_lo < a_hi && b_lo < b_hi && a_lo < b_hi && b_lo < a_hi
}

/// Inserts `[lo, hi)` into `spans`, merging adjacent/overlapping intervals to keep checks O(1).
fn push_merged_span(spans: &mut Vec<(u64, u64)>, span: (u64, u64)) {
    let (mut lo, mut hi) = span;
    if lo >= hi {
        return;
    }
    let mut i = 0;
    while i < spans.len() {
        let (s_lo, s_hi) = spans[i];
        if lo <= s_hi && s_lo <= hi {
            lo = lo.min(s_lo);
            hi = hi.max(s_hi);
            spans.swap_remove(i);
        } else {
            i += 1;
        }
    }
    spans.push((lo, hi));
}

/// True if any two spans within `spans` overlap each other.
pub(super) fn has_internal_overlap(spans: &[(u64, u64)]) -> bool {
    if spans.len() < 2 {
        return false;
    }
    // O(n) fast path for RAGE's monotonically increasing non-overlapping scratch slices.
    let mut prev_hi = 0u64;
    let mut monotonic_disjoint = true;
    for &(lo, hi) in spans {
        if lo >= hi {
            continue;
        }
        if lo < prev_hi {
            monotonic_disjoint = false;
            break;
        }
        prev_hi = hi;
    }
    if monotonic_disjoint {
        return false;
    }
    for (i, &(a_lo, a_hi)) in spans.iter().enumerate() {
        for &(b_lo, b_hi) in &spans[i + 1..] {
            if spans_overlap(a_lo, a_hi, b_lo, b_hi) {
                return true;
            }
        }
    }
    false
}

/// True if any span in `a` overlaps any span in `b`.
pub(super) fn has_cross_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    for &(a_lo, a_hi) in a {
        for &(b_lo, b_hi) in b {
            if spans_overlap(a_lo, a_hi, b_lo, b_hi) {
                return true;
            }
        }
    }
    false
}

/// Whether a pending BLAS batch MUST discard title `scratch_slice` pointers and allocate
/// 100% disjoint slices from our own `ScratchRing` (`own_scratch`).
#[inline]
pub(super) const fn should_force_own_scratch(
    calls_in: u32,
    scratch_overlap: bool,
    absorbed_barriers: u32,
) -> bool {
    calls_in >= 2 || scratch_overlap || absorbed_barriers > 0
}

/// Whether `(stages, accesses)` represents a pure RT/UAV scratch barrier with zero copy,
/// indirect-argument, render-target, depth, or shader-resource transitions.
#[inline]
pub(super) fn is_pure_scratch_uav_access(stages: [u32; 2], accesses: [u32; 2]) -> bool {
    let [ab, aa] = accesses;
    if ab == ACCESS_NO_ACCESS || aa == ACCESS_NO_ACCESS {
        return false;
    }
    if ab != ACCESS_COMMON && aa != ACCESS_COMMON {
        return ((ab | aa) & !ACCESS_SCRATCH_UAV_MASK) == 0;
    }
    if ab == ACCESS_COMMON && aa == ACCESS_COMMON {
        return ((stages[0] | stages[1]) & SYNC_NON_SCRATCH_COMMON_MASK) == 0;
    }
    false
}

/// Resolves a title `D3D12_BUFFER_BARRIER` `(offset, bytes)` against its owning buffer's
/// `(base_va, total_bytes)` into half-open `[lo, hi)`.
#[inline]
pub(super) fn resolve_entry_span(
    base_va: u64,
    total_bytes: u64,
    offset: u64,
    bytes: u64,
) -> Option<(u64, u64)> {
    if total_bytes == 0 || offset >= total_bytes {
        return None;
    }
    let remaining = total_bytes - offset;
    let span_len = if bytes == u64::MAX { remaining } else { bytes };
    if span_len == 0 || span_len > remaining {
        return None;
    }
    let lo = base_va.checked_add(offset)?;
    let hi = lo.checked_add(span_len)?;
    (lo < hi).then_some((lo, hi))
}

/// Pure hazard test for absorbing one active buffer barrier entry while a `PendingBlasBatch`
/// is open:
/// 1. Access/stage pair is purely scratch-UAV/RTAS-compatible.
/// 2. The buffer entry's title VA span overlaps a known title scratch span of the pending batch.
/// 3. The buffer entry's title VA span does NOT overlap any geometry VB/IB refresh or BLAS target.
pub(super) fn can_absorb_buffer_entry(
    stages: [u32; 2],
    accesses: [u32; 2],
    entry_span: (u64, u64),
    scratch_spans: &[(u64, u64)],
    geom_spans: &[(u64, u64)],
    targets: &HashSet<u64>,
) -> bool {
    if !is_pure_scratch_uav_access(stages, accesses) {
        return false;
    }
    let (e_lo, e_hi) = entry_span;
    if e_lo >= e_hi {
        return false;
    }
    let matches_scratch = scratch_spans
        .iter()
        .any(|&(s_lo, s_hi)| spans_overlap(e_lo, e_hi, s_lo, s_hi));
    if !matches_scratch {
        return false;
    }
    let overlaps_geom = geom_spans
        .iter()
        .any(|&(g_lo, g_hi)| spans_overlap(e_lo, e_hi, g_lo, g_hi));
    if overlaps_geom {
        return false;
    }
    let overlaps_target = targets.iter().any(|&t| t >= e_lo && t < e_hi);
    !overlaps_target
}

// ---------------------------------------------------------------------------------------------
// Queue / Conflict / Flush Entry Points Called by `rt::build` and `list`
// ---------------------------------------------------------------------------------------------

/// Checks whether the incoming `built()` rows conflict with an existing pending batch on
/// `title_list` (kind transition between BLAS and TLAS, or any incoming `dest` already exists in
/// `pending.targets`). Must run BEFORE `built()` reads `RECORDS` (`standing_info`) so updates
/// to a previously queued structure observe the flushed record.
pub(super) fn flush_before_built_if_needed(
    title_list: usize,
    has_top: bool,
    all_top: bool,
    incoming_dests: &[u64],
) {
    if !crate::list::has_pending_blas(title_list as crate::object::This) {
        return;
    }
    let reason = {
        let map = pending_map();
        map.get(&title_list).and_then(|batch| {
            if !batch.is_top && has_top {
                Some(SuperBatchFlushReason::Tlas)
            } else if batch.is_top && !all_top {
                Some(SuperBatchFlushReason::RtOther)
            } else if incoming_dests.iter().any(|d| batch.targets.contains(d)) {
                Some(SuperBatchFlushReason::DuplicateTarget)
            } else {
                None
            }
        })
    };
    if let Some(why) = reason {
        flush_pending_blas(title_list, why);
    }
}

/// Queues one incoming homogeneous bottom-level (`!top`) `built()` call into `PendingBlasBatch`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub(super) fn try_queue_bottom_call(
    title_list: usize,
    tasks: Vec<Job>,
    refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    title_scratch_spans: Vec<(u64, u64)>,
    host_scratch_spans: Vec<(u64, u64)>,
    max_scratch_bytes: u64,
) -> Result<
    (),
    (
        Vec<Job>,
        Vec<(Arc<Shadow>, u64, u64)>,
        Vec<(Arc<Shadow>, u64, u64)>,
    ),
> {
    try_queue_homogeneous_call(
        title_list,
        false,
        tasks,
        refreshes,
        scratch_refreshes,
        title_scratch_spans,
        host_scratch_spans,
        max_scratch_bytes,
    )
}

/// Queues one incoming homogeneous top-level (`top`) `built()` call into `PendingBlasBatch` so
/// consecutive batched TLAS calls (`16 + 16 + 6`) fuse into one `write_instances` pass, one
/// compact instance-descriptor snapshot, one async split/launch, and one DXR TLAS wave.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub(super) fn try_queue_top_call(
    title_list: usize,
    tasks: Vec<Job>,
    refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    title_scratch_spans: Vec<(u64, u64)>,
    host_scratch_spans: Vec<(u64, u64)>,
    max_scratch_bytes: u64,
) -> Result<
    (),
    (
        Vec<Job>,
        Vec<(Arc<Shadow>, u64, u64)>,
        Vec<(Arc<Shadow>, u64, u64)>,
    ),
> {
    try_queue_homogeneous_call(
        title_list,
        true,
        tasks,
        refreshes,
        scratch_refreshes,
        title_scratch_spans,
        host_scratch_spans,
        max_scratch_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn try_queue_homogeneous_call(
    title_list: usize,
    is_top: bool,
    tasks: Vec<Job>,
    refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    scratch_refreshes: Vec<(Arc<Shadow>, u64, u64)>,
    title_scratch_spans: Vec<(u64, u64)>,
    host_scratch_spans: Vec<(u64, u64)>,
    max_scratch_bytes: u64,
) -> Result<
    (),
    (
        Vec<Job>,
        Vec<(Arc<Shadow>, u64, u64)>,
        Vec<(Arc<Shadow>, u64, u64)>,
    ),
> {
    if tasks.is_empty() {
        return Ok(());
    }
    let mut seen_incoming = HashSet::with_capacity(tasks.len());
    let mut scratch_est = 0u64;
    let mut decode_est = 0u64;
    let mut transforms = 0usize;
    for task in &tasks {
        if task.top != is_top || !seen_incoming.insert(task.target_name) {
            flush_pending_blas(title_list, SuperBatchFlushReason::DuplicateTarget);
            return Err((tasks, refreshes, scratch_refreshes));
        }
        scratch_est = scratch_est.saturating_add(task.scratch_estimate());
        decode_est = decode_est.saturating_add(task.decode_bytes_estimate());
        transforms = transforms.saturating_add(task.transform_count());
    }

    let rdna2_rt_safe = crate::host::Host::rdna2_rt_safe_enabled();
    let max_tasks = effective_max_pending_tasks(is_top, rdna2_rt_safe);
    let scratch_cap = max_scratch_bytes.min(HARD_MAX_BATCH_SCRATCH_BYTES);
    let oversized_alone = tasks.len() > max_tasks
        || scratch_est > scratch_cap
        || decode_est > MAX_PENDING_DECODE_BYTES
        || transforms > MAX_PENDING_TRANSFORMS;
    if oversized_alone {
        flush_pending_blas(title_list, SuperBatchFlushReason::CapacityCap);
        return Err((tasks, refreshes, scratch_refreshes));
    }

    // Check against existing pending batch under lock without holding lock across flush.
    let need_flush = {
        let map = pending_map();
        map.get(&title_list).and_then(|existing| {
            if existing.is_top != is_top {
                Some(if is_top {
                    SuperBatchFlushReason::Tlas
                } else {
                    SuperBatchFlushReason::RtOther
                })
            } else if seen_incoming.iter().any(|d| existing.targets.contains(d)) {
                Some(SuperBatchFlushReason::DuplicateTarget)
            } else if existing.would_exceed_cap_for(
                tasks.len(),
                scratch_est,
                decode_est,
                transforms,
                max_scratch_bytes,
                rdna2_rt_safe,
            ) {
                Some(SuperBatchFlushReason::CapacityCap)
            } else {
                None
            }
        })
    };
    if let Some(why) = need_flush {
        flush_pending_blas(title_list, why);
    }

    // Verify `title_list` is one of our active lists and flag it lock-free before returning.
    if !crate::list::set_pending_blas(title_list as crate::object::This, true) {
        return Err((tasks, refreshes, scratch_refreshes));
    }

    {
        let mut map = pending_map();
        let entry = map
            .entry(title_list)
            .or_insert_with(|| PendingBlasBatch::new(is_top));
        entry.push_call(
            tasks,
            refreshes,
            scratch_refreshes,
            title_scratch_spans,
            host_scratch_spans,
            scratch_est,
            decode_est,
            transforms,
        );
    }
    note_call_in(is_top);
    Ok(())
}

/// Inspects an incoming title Enhanced `Barrier(count, groups)` call while `title_list` has a
/// pending BLAS batch. Returns `true` iff every group is a pure title-scratch UAV barrier
/// (or a `SYNC_NONE` no-op) and has been safely absorbed into the pending batch.
pub(crate) fn try_absorb_scratch_barrier_groups(
    title_list: usize,
    count: u32,
    groups_ptr: *const u8,
) -> bool {
    if !allow_scratch_barrier_absorption(crate::host::Host::rdna2_rt_safe_enabled())
        || count == 0
        || count > MOST_BARRIER_GROUPS
        || groups_ptr.is_null()
    {
        return false;
    }
    // SAFETY: caller (`list::copies::barrier_groups`) passes `count` valid `D3D12_BARRIER_GROUP`s.
    let groups =
        unsafe { std::slice::from_raw_parts(groups_ptr.cast::<RawBarrierGroup>(), count as usize) };
    let mut map = pending_map();
    let Some(batch) = map.get_mut(&title_list) else {
        return false;
    };
    if batch.is_empty() {
        return false;
    }
    let mut geom_spans: Vec<(u64, u64)> = batch
        .refreshes
        .iter()
        .map(|(_, at, len)| (*at, at.saturating_add(*len)))
        .collect();
    geom_spans.extend_from_slice(&batch.read_spans);

    let mut active_scratch_entries = 0u32;
    for group in groups {
        if group.kind != BUFFER_GROUP_KIND
            || group.entries.is_null()
            || group.len == 0
            || group.len > MOST_BARRIER_ENTRIES
        {
            log_rejected_barrier(
                "groups",
                count,
                group.kind,
                [0, 0],
                [0, 0],
                None,
                &batch.title_scratch_spans,
                batch.calls_in,
                batch.tasks.len(),
                "non-buffer-group",
            );
            return false;
        }
        // SAFETY: `group.entries` points to `group.len` `D3D12_BUFFER_BARRIER` structs.
        let entries = unsafe {
            std::slice::from_raw_parts(group.entries.cast::<RawBufferBarrier>(), group.len as usize)
        };
        for entry in entries {
            if entry.stages[0] == SYNC_NONE || entry.stages[1] == SYNC_NONE {
                // `barriers/title.rs` skips `SYNC_NONE` entries as no-ops; do not flush.
                continue;
            }
            let Some((base_va, total_bytes)) = crate::resource::buffer_span_safe(entry.object)
            else {
                log_rejected_barrier(
                    "groups",
                    count,
                    group.kind,
                    entry.stages,
                    entry.accesses,
                    None,
                    &batch.title_scratch_spans,
                    batch.calls_in,
                    batch.tasks.len(),
                    "unresolved-buffer-object",
                );
                return false;
            };
            let Some(span) = resolve_entry_span(base_va, total_bytes, entry.offset, entry.bytes)
            else {
                log_rejected_barrier(
                    "groups",
                    count,
                    group.kind,
                    entry.stages,
                    entry.accesses,
                    Some((base_va, base_va.saturating_add(total_bytes))),
                    &batch.title_scratch_spans,
                    batch.calls_in,
                    batch.tasks.len(),
                    "invalid-entry-span",
                );
                return false;
            };
            if !can_absorb_buffer_entry(
                entry.stages,
                entry.accesses,
                span,
                &batch.title_scratch_spans,
                &geom_spans,
                &batch.targets,
            ) {
                let why = if !is_pure_scratch_uav_access(entry.stages, entry.accesses) {
                    "non-scratch-access-or-sync"
                } else if !batch
                    .title_scratch_spans
                    .iter()
                    .any(|&(lo, hi)| spans_overlap(span.0, span.1, lo, hi))
                {
                    "span-not-scratch"
                } else {
                    "overlaps-geom-or-target"
                };
                log_rejected_barrier(
                    "groups",
                    count,
                    group.kind,
                    entry.stages,
                    entry.accesses,
                    Some(span),
                    &batch.title_scratch_spans,
                    batch.calls_in,
                    batch.tasks.len(),
                    why,
                );
                return false;
            }
            active_scratch_entries += 1;
        }
    }
    if active_scratch_entries > 0 {
        batch.absorbed_scratch_barriers = batch.absorbed_scratch_barriers.saturating_add(1);
        note_scratch_barrier_absorbed();
    }
    true
}

/// Inspects an incoming legacy `ResourceBarrier(count, barriers)` call while `title_list` has a
/// pending BLAS batch. Returns `true` iff every barrier is a pure UAV barrier on a known title
/// scratch buffer or a pure null global UAV barrier (whose exact ordering is already provided by
/// `record_jobs_on`'s entry and exit `uav_barrier()`).
pub(crate) fn try_absorb_scratch_barrier_legacy(
    title_list: usize,
    count: u32,
    barriers_ptr: *const u8,
) -> bool {
    if !allow_scratch_barrier_absorption(crate::host::Host::rdna2_rt_safe_enabled())
        || count == 0
        || count > MOST_BARRIER_ENTRIES
        || barriers_ptr.is_null()
    {
        return false;
    }
    // SAFETY: caller (`list::copies::barrier`) passes `count` valid `D3D12_RESOURCE_BARRIER`s.
    let barriers = unsafe {
        std::slice::from_raw_parts(barriers_ptr.cast::<RawLegacyBarrier>(), count as usize)
    };
    let mut map = pending_map();
    let Some(batch) = map.get_mut(&title_list) else {
        return false;
    };
    if batch.is_empty() {
        return false;
    }
    let mut geom_spans: Vec<(u64, u64)> = batch
        .refreshes
        .iter()
        .map(|(_, at, len)| (*at, at.saturating_add(*len)))
        .collect();
    geom_spans.extend_from_slice(&batch.read_spans);

    for b in barriers {
        if b.kind != LEGACY_UAV_KIND {
            log_rejected_barrier(
                "legacy",
                count,
                b.kind,
                [0, 0],
                [0, 0],
                None,
                &batch.title_scratch_spans,
                batch.calls_in,
                batch.tasks.len(),
                "non-uav-legacy",
            );
            return false;
        }
        if b.resource != 0 {
            let Some((base_va, total_bytes)) = crate::resource::buffer_span_safe(b.resource) else {
                log_rejected_barrier(
                    "legacy",
                    count,
                    b.kind,
                    [0, 0],
                    [0, 0],
                    None,
                    &batch.title_scratch_spans,
                    batch.calls_in,
                    batch.tasks.len(),
                    "legacy-uav-non-buffer-or-unknown",
                );
                return false;
            };
            let span = (base_va, base_va.saturating_add(total_bytes));
            let matches_scratch = batch
                .title_scratch_spans
                .iter()
                .any(|&(s_lo, s_hi)| spans_overlap(span.0, span.1, s_lo, s_hi));
            let overlaps_geom = geom_spans
                .iter()
                .any(|&(g_lo, g_hi)| spans_overlap(span.0, span.1, g_lo, g_hi));
            let overlaps_target = batch.targets.iter().any(|&t| t >= span.0 && t < span.1);
            if !matches_scratch || overlaps_geom || overlaps_target {
                log_rejected_barrier(
                    "legacy",
                    count,
                    b.kind,
                    [0, 0],
                    [0, 0],
                    Some(span),
                    &batch.title_scratch_spans,
                    batch.calls_in,
                    batch.tasks.len(),
                    "legacy-uav-not-scratch",
                );
                return false;
            }
        }
    }
    batch.absorbed_scratch_barriers = batch.absorbed_scratch_barriers.saturating_add(1);
    note_scratch_barrier_absorbed();
    true
}

#[allow(clippy::too_many_arguments)]
fn log_rejected_barrier(
    api: &'static str,
    count: u32,
    kind: u32,
    stages: [u32; 2],
    accesses: [u32; 2],
    span: Option<(u64, u64)>,
    scratch_spans: &[(u64, u64)],
    calls_in: u32,
    tasks_len: usize,
    why: &'static str,
) {
    if REJECT_LOG_COUNT.fetch_add(1, Ordering::Relaxed) < 6 {
        tracing::info!(
            api,
            count,
            kind,
            sync_before = format_args!("{:#x}", stages[0]),
            sync_after = format_args!("{:#x}", stages[1]),
            access_before = format_args!("{:#x}", accesses[0]),
            access_after = format_args!("{:#x}", accesses[1]),
            span = ?span.map(|(lo, hi)| format!("{lo:#x}..{hi:#x}")),
            scratch_spans = ?scratch_spans
                .iter()
                .take(4)
                .map(|(lo, hi)| format!("{lo:#x}..{hi:#x}"))
                .collect::<Vec<_>>(),
            calls_in,
            tasks_len,
            why,
            "framegraph: rt-superbatch barrier flush sample"
        );
    }
}

/// Flushes any queued bottom-level BLAS super-batch for `title_list`, emitting ONE fused
/// `record_jobs_on` wave with disjoint `ScratchRing` slices.
///
/// MUST be called with neither `TitleList::draw` nor `PENDING_BLAS` held.
pub(crate) fn flush_pending_blas(title_list: usize, reason: SuperBatchFlushReason) {
    let taken = {
        let mut map = pending_map();
        map.remove(&title_list)
    };
    let _ = crate::list::set_pending_blas(title_list as crate::object::This, false);
    let Some(mut batch) = taken else {
        return;
    };
    if batch.is_empty() {
        return;
    }
    batch.finalize_for_record();
    note_flush_out(batch.is_top, batch.calls_in, batch.tasks.len(), reason);
    super::build::flush_batch_jobs(title_list, batch);
}

/// Drops any un-flushed pending BLAS batch for `title_list` without recording (called on
/// `Reset` or `TitleList::drop` when a list is discarded without `Close`).
pub(crate) fn discard_pending_blas(title_list: usize) {
    let _ = crate::list::set_pending_blas(title_list as crate::object::This, false);
    let mut map = pending_map();
    map.remove(&title_list);
}

/// Inspects an incoming title Enhanced `Barrier(count, groups)` call while `hl` has an open
/// async-RT compute recording with zero direct `MAIN` GPU commands (`hl.is_direct_gpu_empty()`).
/// Returns `true` iff every active entry is a pure title-scratch UAV barrier on a bypassed
/// scratch span (which `hl.async_rt` never touched because it used private pooled UAV scratch),
/// keeping consecutive async-RT calls (e.g. batched TLAS `16 + 16 + 6`) fused in ONE compute
/// list with ONE instance-buffer snapshot.
pub(crate) fn try_absorb_async_rt_scratch_barrier_groups(
    hl: &crate::host::HostList,
    count: u32,
    groups_ptr: *const u8,
) -> bool {
    if !allow_scratch_barrier_absorption(crate::host::Host::rdna2_rt_safe_enabled())
        || count == 0
        || count > MOST_BARRIER_GROUPS
        || groups_ptr.is_null()
        || !hl.async_rt.has_recording()
        || !hl.is_direct_gpu_empty()
    {
        return false;
    }
    // SAFETY: caller (`list::copies::barrier_groups`) passes `count` valid `D3D12_BARRIER_GROUP`s.
    let groups =
        unsafe { std::slice::from_raw_parts(groups_ptr.cast::<RawBarrierGroup>(), count as usize) };
    let mut active_scratch_entries = 0u32;
    for group in groups {
        if group.kind != BUFFER_GROUP_KIND
            || group.entries.is_null()
            || group.len == 0
            || group.len > MOST_BARRIER_ENTRIES
        {
            return false;
        }
        // SAFETY: `group.entries` points to `group.len` `D3D12_BUFFER_BARRIER` structs.
        let entries = unsafe {
            std::slice::from_raw_parts(group.entries.cast::<RawBufferBarrier>(), group.len as usize)
        };
        for entry in entries {
            if entry.stages[0] == SYNC_NONE || entry.stages[1] == SYNC_NONE {
                continue;
            }
            if !is_pure_scratch_uav_access(entry.stages, entry.accesses) {
                return false;
            }
            let Some((base_va, total_bytes)) = crate::resource::buffer_span_safe(entry.object)
            else {
                return false;
            };
            let Some(span) = resolve_entry_span(base_va, total_bytes, entry.offset, entry.bytes)
            else {
                return false;
            };
            if !hl.async_rt.matches_pure_scratch_span(span) {
                return false;
            }
            active_scratch_entries += 1;
        }
    }
    if active_scratch_entries > 0 {
        crate::pegasus_async::note_async_scratch_barrier_absorbed();
    }
    true
}

/// Legacy `ResourceBarrier(count, barriers)` counterpart to
/// [`try_absorb_async_rt_scratch_barrier_groups`]. Strictly rejects null global UAV barriers
/// (fail-closed) and only absorbs explicit buffer UAV barriers matching a bypassed title scratch
/// span on the open async-RT list.
pub(crate) fn try_absorb_async_rt_scratch_barrier_legacy(
    hl: &crate::host::HostList,
    count: u32,
    barriers_ptr: *const u8,
) -> bool {
    if !allow_scratch_barrier_absorption(crate::host::Host::rdna2_rt_safe_enabled())
        || count == 0
        || count > MOST_BARRIER_ENTRIES
        || barriers_ptr.is_null()
        || !hl.async_rt.has_recording()
        || !hl.is_direct_gpu_empty()
    {
        return false;
    }
    // SAFETY: caller (`list::copies::barrier`) passes `count` valid `D3D12_RESOURCE_BARRIER`s.
    let barriers = unsafe {
        std::slice::from_raw_parts(barriers_ptr.cast::<RawLegacyBarrier>(), count as usize)
    };
    for b in barriers {
        if b.kind != LEGACY_UAV_KIND || b.resource == 0 {
            return false;
        }
        let Some((base_va, total_bytes)) = crate::resource::buffer_span_safe(b.resource) else {
            return false;
        };
        let span = (base_va, base_va.saturating_add(total_bytes));
        if !hl.async_rt.matches_pure_scratch_span(span) {
            return false;
        }
    }
    crate::pegasus_async::note_async_scratch_barrier_absorbed();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::fake_resource::stand_in;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_SYNC_ALL,
        D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    };

    const SYNC_ALL: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32;
    const SYNC_COMPUTE: u32 = D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const SYNC_ALL_SHADING: u32 = D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const SYNC_COPY: u32 = D3D12_BARRIER_SYNC_COPY.0 as u32;
    const SYNC_INDIRECT: u32 = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32;
    const ACCESS_UAV: u32 = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    const ACCESS_SRV: u32 = D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
    const ACCESS_INDIRECT: u32 = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32;
    const ACCESS_COPY_DST: u32 = D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;

    fn blas_job(dest: u64, scratch_host: u64, scratch_len: u64, need: u64) -> Job {
        let mut job = Job::test_stub(dest, false, 0x08);
        job.set_test_scratch(scratch_host, scratch_len, need);
        job
    }

    #[test]
    fn fusing_two_calls_forces_disjoint_own_scratch_and_clears_title_scratch_refreshes() {
        let scratch_shadow = Arc::new(Shadow::pieces(stand_in(0x50000), 0x50000, 0x10000));
        let mut batch = PendingBlasBatch::new(false);
        // Call 1 uses title scratch [0x50000, 0x51000)
        batch.push_call(
            vec![blas_job(0x1000, 0x50000, 0x1000, 0x1000)],
            Vec::new(),
            vec![(Arc::clone(&scratch_shadow), 0x50000, 0x1000)],
            vec![(0x50000, 0x51000)],
            vec![(0x50000, 0x51000)],
            0x1000,
            0,
            0,
        );
        assert_eq!(batch.calls_in, 1);
        assert!(!should_force_own_scratch(
            batch.calls_in,
            batch.scratch_overlap,
            batch.absorbed_scratch_barriers
        ));

        // Call 2 reuses the exact same title scratch address [0x50000, 0x51000) for a different BLAS
        batch.push_call(
            vec![blas_job(0x2000, 0x50000, 0x1000, 0x1000)],
            Vec::new(),
            vec![(Arc::clone(&scratch_shadow), 0x50000, 0x1000)],
            vec![(0x50000, 0x51000)],
            vec![(0x50000, 0x51000)],
            0x1000,
            0,
            0,
        );
        assert_eq!(batch.calls_in, 2);
        assert!(batch.scratch_overlap);
        assert_eq!(batch.tasks.len(), 2);
        assert!(batch.targets.contains(&0x1000));
        assert!(batch.targets.contains(&0x2000));

        let forced = batch.finalize_for_record();
        assert!(forced);
        assert!(batch.scratch_refreshes.is_empty());
        assert!(batch.tasks.iter().all(|t| !t.has_title_scratch()));
    }

    #[test]
    fn single_call_without_overlap_or_absorbed_barrier_keeps_title_scratch() {
        let scratch_shadow = Arc::new(Shadow::pieces(stand_in(0x50000), 0x50000, 0x10000));
        let mut batch = PendingBlasBatch::new(false);
        batch.push_call(
            vec![
                blas_job(0x1000, 0x50000, 0x1000, 0x1000),
                blas_job(0x2000, 0x51000, 0x1000, 0x1000),
            ],
            Vec::new(),
            vec![
                (Arc::clone(&scratch_shadow), 0x50000, 0x1000),
                (Arc::clone(&scratch_shadow), 0x51000, 0x1000),
            ],
            vec![(0x50000, 0x51000), (0x51000, 0x52000)],
            vec![(0x50000, 0x51000), (0x51000, 0x52000)],
            0x2000,
            0,
            0,
        );
        assert!(!batch.scratch_overlap);
        assert!(!batch.finalize_for_record());
        assert_eq!(batch.scratch_refreshes.len(), 2);
        assert!(batch.tasks.iter().all(Job::has_title_scratch));
    }

    #[test]
    fn single_call_with_internal_scratch_overlap_forces_own_scratch() {
        let mut batch = PendingBlasBatch::new(false);
        batch.push_call(
            vec![
                blas_job(0x1000, 0x50000, 0x2000, 0x2000),
                blas_job(0x2000, 0x51000, 0x1000, 0x1000),
            ],
            Vec::new(),
            Vec::new(),
            vec![(0x50000, 0x52000)],
            vec![(0x50000, 0x52000), (0x51000, 0x52000)],
            0x3000,
            0,
            0,
        );
        assert!(batch.scratch_overlap);
        assert!(batch.finalize_for_record());
        assert!(batch.tasks.iter().all(|t| !t.has_title_scratch()));
    }

    #[test]
    fn duplicate_target_detection_and_capacity_caps_trigger_clean_flush_boundaries() {
        let mut batch = PendingBlasBatch::new(false);
        batch.push_call(
            vec![blas_job(0xAAA0, 0x50000, 0x1000, 4 << 20)],
            Vec::new(),
            Vec::new(),
            vec![(0x50000, 0x51000)],
            vec![(0x50000, 0x51000)],
            4 << 20,
            1 << 20,
            10,
        );
        assert!(batch.targets.contains(&0xAAA0));
        assert!(!batch.targets.contains(&0xBBB0));
        // Within 8 MiB scratch cap
        assert!(!batch.would_exceed_cap(1, 4 << 20, 1 << 20, 10, 8 << 20));
        // Exceeding 8 MiB scratch cap triggers flush
        assert!(batch.would_exceed_cap(1, (4 << 20) + 256, 0, 0, 8 << 20));
        // Exceeding MAX_PENDING_BLASES triggers flush
        assert!(batch.would_exceed_cap(MAX_PENDING_BLASES, 256, 0, 0, 16 << 20));
        // Exceeding MAX_PENDING_DECODE_BYTES triggers flush
        assert!(batch.would_exceed_cap(1, 256, MAX_PENDING_DECODE_BYTES, 0, 16 << 20));
        // Exceeding MAX_PENDING_TRANSFORMS triggers flush
        assert!(batch.would_exceed_cap(1, 256, 0, MAX_PENDING_TRANSFORMS, 16 << 20));
    }

    #[test]
    fn scratch_uav_barrier_absorption_accepts_only_pure_disjoint_scratch_barriers() {
        let scratch_spans = vec![(0x7000_0000u64, 0x7020_0000u64)];
        let geom_spans = vec![(0x8000_0000u64, 0x8001_0000u64)];
        let mut targets = HashSet::new();
        targets.insert(0x9000_1000u64);

        // Pure UAV -> UAV on the title scratch buffer: ABSORB.
        assert!(can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UAV, ACCESS_UAV],
            (0x7000_0000, 0x7020_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // Pure ALL_SHADING UAV -> UAV on a sub-range of title scratch: ABSORB.
        assert!(can_absorb_buffer_entry(
            [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UAV, ACCESS_UAV],
            (0x7000_0000, 0x7004_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // Pure compute COMMON -> COMMON on title scratch only: ABSORB.
        assert!(can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_COMMON, ACCESS_COMMON],
            (0x7000_0000, 0x7020_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));

        // UAV -> SRV transition (non-scratch consumer): MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_ALL_SHADING],
            [ACCESS_UAV, ACCESS_SRV],
            (0x7000_0000, 0x7020_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // UAV -> INDIRECT_ARGUMENT: MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_INDIRECT],
            [ACCESS_UAV, ACCESS_INDIRECT],
            (0x7000_0000, 0x7020_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // COPY stage with COMMON -> COMMON: MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COPY, SYNC_ALL],
            [ACCESS_COMMON, ACCESS_COMMON],
            (0x7000_0000, 0x7020_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // COPY_DEST access: MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COPY, SYNC_COMPUTE],
            [ACCESS_COPY_DST, ACCESS_UAV],
            (0x7000_0000, 0x7020_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // Barrier on unrelated buffer (e.g. BLAS arena): MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UAV, ACCESS_UAV],
            (0x9000_0000, 0x9010_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // Huge barrier spanning both scratch AND a geometry VB: MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UAV, ACCESS_UAV],
            (0x7000_0000, 0x8002_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
        // Huge barrier spanning both scratch AND a destination BLAS: MUST NOT absorb.
        assert!(!can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UAV, ACCESS_UAV],
            (0x7000_0000, 0x9001_0000),
            &scratch_spans,
            &geom_spans,
            &targets,
        ));
    }

    #[test]
    fn scratch_ring_sizing_scales_for_high_and_standard_vram_gpus() {
        use super::super::omm::ScratchRing;
        assert_eq!(ScratchRing::sizing_for_vram(32 << 30), (32 << 20, 16 << 20));
        assert_eq!(ScratchRing::sizing_for_vram(16 << 30), (32 << 20, 16 << 20));
        assert_eq!(ScratchRing::sizing_for_vram(12 << 30), (16 << 20, 8 << 20));
        assert_eq!(ScratchRing::sizing_for_vram(8 << 30), (16 << 20, 8 << 20));
    }

    #[test]
    fn anvilsim_clamped_envelopes_drive_low_vram_resident_and_rt_scratch_sizing() {
        use super::super::omm::ScratchRing;
        use crate::low_vram::{self, Policy};
        use crate::resident;

        // Simulated 8 GiB envelope (8192 MiB dedicated -> 7372 MiB WDDM 90% budget)
        let ded_8g: u64 = 8_192 << 20;
        let bud_8g: u64 = ((ded_8g as u128 * 9) / 10) as u64;
        assert_eq!(bud_8g >> 20, 7_372);
        assert!(!resident::hardware_eligible(ded_8g, bud_8g));
        assert!(low_vram::evaluate_active(Policy::Auto, ded_8g, false));
        assert_eq!(ScratchRing::sizing_for_vram(ded_8g), (16 << 20, 8 << 20));

        // Simulated 12 GiB envelope (12288 MiB dedicated -> 11059 MiB WDDM 90% budget)
        let ded_12g: u64 = 12_288 << 20;
        let bud_12g: u64 = ((ded_12g as u128 * 9) / 10) as u64;
        assert_eq!(bud_12g >> 20, 11_059);
        assert!(!resident::hardware_eligible(ded_12g, bud_12g));
        assert!(!low_vram::evaluate_active(Policy::Auto, ded_12g, false));
        assert_eq!(ScratchRing::sizing_for_vram(ded_12g), (16 << 20, 8 << 20));

        // Native 32 GiB envelope: Resident eligible, LowVRAM inactive, 32 MiB ScratchRing.
        let ded_32g: u64 = 32 << 30;
        let bud_32g: u64 = 30 << 30;
        assert!(resident::hardware_eligible(ded_32g, bud_32g));
        assert!(!low_vram::evaluate_active(Policy::Auto, ded_32g, true));
        assert_eq!(ScratchRing::sizing_for_vram(ded_32g), (32 << 20, 16 << 20));
    }

    #[test]
    fn tlas_pre_check_flushes_pending_blas_before_tlas_and_clears_map() {
        // Use a real stack-backed non-TitleList vtable pointer so `is_our_list` safely reads a
        // non-matching vtable and returns `false` without touching D3D12.
        let non_title_vtable: usize = 0;
        let fake_key = std::ptr::from_ref(&non_title_vtable) as usize;
        {
            let mut map = pending_map();
            let mut batch = PendingBlasBatch::new(false);
            batch.push_call(
                vec![blas_job(0x1000, 0x50000, 0x1000, 0x1000)],
                Vec::new(),
                Vec::new(),
                vec![(0x50000, 0x51000)],
                vec![(0x50000, 0x51000)],
                0x1000,
                0,
                0,
            );
            batch.push_call(
                vec![blas_job(0x2000, 0x50000, 0x1000, 0x1000)],
                Vec::new(),
                Vec::new(),
                vec![(0x50000, 0x51000)],
                vec![(0x50000, 0x51000)],
                0x1000,
                0,
                0,
            );
            map.insert(fake_key, batch);
        }
        assert!(pending_map().contains_key(&fake_key));
        let before = superbatch_telemetry_snapshot();
        flush_pending_blas(fake_key, SuperBatchFlushReason::Tlas);
        assert!(!pending_map().contains_key(&fake_key));
        let after = superbatch_telemetry_snapshot();
        assert_eq!(after.flushes_out, before.flushes_out + 1);
        assert_eq!(after.blases_fused, before.blases_fused + 2);
        assert_eq!(after.blases_total, before.blases_total + 2);
    }

    #[test]
    fn resolve_entry_span_handles_whole_buffer_and_bounds_checks() {
        assert_eq!(
            resolve_entry_span(0x7000_0000, 0x20_0000, 0, u64::MAX),
            Some((0x7000_0000, 0x7020_0000))
        );
        assert_eq!(
            resolve_entry_span(0x7000_0000, 0x20_0000, 0x1000, 0x4000),
            Some((0x7000_1000, 0x7000_5000))
        );
        assert_eq!(
            resolve_entry_span(0x7000_0000, 0x20_0000, 0x20_0000, u64::MAX),
            None
        );
        assert_eq!(
            resolve_entry_span(0x7000_0000, 0x20_0000, 0x1000, 0x20_0000),
            None
        );
        assert_eq!(resolve_entry_span(0x7000_0000, 0, 0, u64::MAX), None);
    }

    #[test]
    fn pending_tlas_batch_fuses_consecutive_calls_and_tracks_instance_read_spans() {
        let mut tlas1 = Job::test_stub(0xA000, true, 0x04);
        tlas1.set_test_scratch(0x60000, 0x2000, 0x2000);
        let mut tlas2 = Job::test_stub(0xB000, true, 0x04);
        tlas2.set_test_scratch(0x60000, 0x2000, 0x2000);
        let mut batch = PendingBlasBatch::new(true);
        batch.push_call(
            vec![tlas1],
            Vec::new(),
            Vec::new(),
            vec![(0x60000, 0x62000)],
            vec![(0x60000, 0x62000)],
            0x2000,
            0,
            0,
        );
        batch.push_call(
            vec![tlas2],
            Vec::new(),
            Vec::new(),
            vec![(0x60000, 0x62000)],
            vec![(0x60000, 0x62000)],
            0x2000,
            0,
            0,
        );
        assert!(batch.is_top);
        assert_eq!(batch.calls_in, 2);
        assert_eq!(batch.tasks.len(), 2);
        assert!(batch.would_exceed_cap(MAX_PENDING_TLASES, 256, 0, 0, 16 << 20));
        // Fused multi-call TLAS batch forces disjoint own_scratch for every TLAS job.
        assert!(batch.finalize_for_record());
        assert!(batch.tasks.iter().all(|t| !t.has_title_scratch()));

        // A barrier touching a TLAS instance input span in read_spans must NOT be absorbed.
        let read_spans = vec![(0x8000_0000u64, 0x8003_0000u64)];
        assert!(!can_absorb_buffer_entry(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UAV, ACCESS_UAV],
            (0x60000, 0x8003_0000),
            &batch.title_scratch_spans,
            &read_spans,
            &batch.targets,
        ));
    }

    #[test]
    fn batch_scratch_cap_scales_by_vram_tier_and_respects_inline_ring_limit() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        // Hardware async RT scales cleanly: 8 GB -> <=16 MiB, 12-16 GB -> 32 MiB, 24-32 GB -> 64 MiB.
        assert_eq!(batch_scratch_cap_for_vram(8 * GIB, true, 8 * MIB), 8 * MIB);
        assert_eq!(
            batch_scratch_cap_for_vram(8 * GIB, true, 16 * MIB),
            16 * MIB
        );
        assert_eq!(
            batch_scratch_cap_for_vram(12 * GIB, true, 16 * MIB),
            32 * MIB
        );
        assert_eq!(
            batch_scratch_cap_for_vram(16 * GIB, true, 16 * MIB),
            32 * MIB
        );
        assert_eq!(
            batch_scratch_cap_for_vram(24 * GIB, true, 16 * MIB),
            64 * MIB
        );
        assert_eq!(
            batch_scratch_cap_for_vram(32 * GIB, true, 16 * MIB),
            64 * MIB
        );
        // Pre-probe (0 VRAM) stays conservative at <= 16 MiB.
        assert_eq!(batch_scratch_cap_for_vram(0, true, 16 * MIB), 16 * MIB);
        // Inline DIRECT or OMM-bake path ALWAYS stays strictly bounded by ScratchRing max_single_alloc.
        assert_eq!(
            batch_scratch_cap_for_vram(32 * GIB, false, 16 * MIB),
            16 * MIB
        );
        assert_eq!(batch_scratch_cap_for_vram(8 * GIB, false, 8 * MIB), 8 * MIB);
    }

    #[test]
    fn rdna2_rt_safe_caps_superbatch_at_four_and_disables_barrier_absorption_with_zero_non_rdna2_impact()
     {
        assert_eq!(effective_max_pending_tasks(false, true), 4);
        assert_eq!(effective_max_pending_tasks(true, true), 4);
        assert_eq!(
            effective_max_pending_tasks(false, false),
            MAX_PENDING_BLASES
        );
        assert_eq!(effective_max_pending_tasks(true, false), MAX_PENDING_TLASES);
        assert!(!allow_scratch_barrier_absorption(true));
        assert!(allow_scratch_barrier_absorption(false));

        let mut blas_batch = PendingBlasBatch::new(false);
        for i in 0..3u64 {
            blas_batch.push_call(
                vec![blas_job(0x1000 + i * 0x100, 0x50000, 0x1000, 0x1000)],
                Vec::new(),
                Vec::new(),
                vec![(0x50000, 0x51000)],
                vec![(0x50000, 0x51000)],
                0x1000,
                0,
                0,
            );
        }
        // 3 + 1 == 4 fits RDNA 2 cap; 3 + 2 == 5 exceeds RDNA 2 cap and triggers flush.
        assert!(!blas_batch.would_exceed_cap_for(1, 0x1000, 0, 0, 16 << 20, true));
        assert!(blas_batch.would_exceed_cap_for(2, 0x2000, 0, 0, 16 << 20, true));
        // On non-RDNA 2 GPUs, 3 + 300 == 303 still fuses without capping at 4.
        assert!(!blas_batch.would_exceed_cap_for(300, 0x1000, 0, 0, 16 << 20, false));
    }

    #[test]
    fn has_internal_overlap_fast_path_matches_general_overlap_semantics() {
        // Monotonic disjoint spans (RAGE linear scratch cursor): O(n) fast path -> false.
        let linear: Vec<(u64, u64)> = (0..64u64)
            .map(|i| (0x10_0000 + i * 0x1000, 0x10_0000 + (i + 1) * 0x1000))
            .collect();
        assert!(!has_internal_overlap(&linear));

        // Out-of-order disjoint spans -> false.
        assert!(!has_internal_overlap(&[
            (0x3000, 0x4000),
            (0x1000, 0x2000),
            (0x2000, 0x3000),
        ]));

        // Monotonic with one overlapping adjacent pair -> true.
        assert!(has_internal_overlap(&[
            (0x1000, 0x2000),
            (0x1800, 0x3000),
            (0x3000, 0x4000),
        ]));

        // Out-of-order with distant overlap -> true.
        assert!(has_internal_overlap(&[
            (0x5000, 0x6000),
            (0x1000, 0x2000),
            (0x5800, 0x6800),
        ]));
    }
}
