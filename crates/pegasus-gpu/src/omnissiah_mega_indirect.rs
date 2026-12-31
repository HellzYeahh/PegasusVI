//! Operation Omnissiah Frame Graph — Phase 4: Full Multi-Argument `MegaIndirect` Draw Collapser.
//!
//! Collapses streams of graphics draws (`DispatchMesh`, `DrawIndexedInstanced`, `DrawInstanced`,
//! and single-record title `ExecuteIndirect(1)` draws) that vary per-draw `b0` 32-bit constants,
//! `space1` Root CBVs/SRVs, and Compiler 3.0 `space2` Tier-1 `promoted_cbvs` into multi-argument
//! `ID3D12CommandSignature` `ExecuteIndirect` mega-batches.
//!
//! # Key Architectural Properties
//! - **`t252` (`SLOT_TABLES`) Stays Bound Once Per Bucket:** Because `t252` is a `DESCRIPTOR_TABLE`
//!   pointing at the active `HostList` scratch chunk and per-draw table offsets live inside `b0`
//!   32-bit constants, `MegaIndirect` never needs to rebind `t252` inside `CreateCommandSignature`;
//!   buckets naturally split on rare scratch-chunk rollovers or `space2` `PromotedTable` handle
//!   changes.
//! - **8-Byte Alignment Guarantee:** Every `MegaLayoutPlan` places 8-byte GPU virtual addresses
//!   (`CONSTANT_BUFFER_VIEW`, `SHADER_RESOURCE_VIEW`) first starting at byte offset 0, followed
//!   by 4-byte `CONSTANT` blocks and the terminal execution argument (`DISPATCH_MESH` 12 B,
//!   `DRAW_INDEXED` 20 B, `DRAW` 16 B), rounding `ByteStride` up to 8 bytes whenever any 64-bit
//!   GPU VA is present and aligning output buffer bases to 16 bytes.
//! - **Strict Visual Soundness (Opaque vs Translucent Law):**
//!   - Strictly opaque reorderable pipelines (`HostPipeline::is_strictly_opaque_reorderable()`)
//!     bucket across interleaved PSOs within an uninterrupted opaque span, collapsing any bucket
//!     of `>= 3` draws (up to `512` draws/batch).
//!   - Translucent, depth-write-off, stencil-writing, depth-biased, or non-monotonic pipelines
//!     **never** reorder across draws; only strictly adjacent identical-state runs of `>= 3` draws
//!     collapse in exact submission order.
//!   - Pipelines with shader UAV writes (`has_uav_write`) are never buffered or reordered.
//! - **Zero-Switch Stencil-Keyed Pre-Pass Hoisting (Phase 4B):**
//!   - Live `OMSetStencilRef` values are captured inside [`MegaBucketKey`] (`Option<u32>`:
//!     `Some(ref)` when `pipeline.stencil_enable`, `None` when stencil is disabled) instead of
//!     flushing mid-render-pass. Stencil-writing pipelines remain strictly in `OrderedRun`
//!     (exact submission order, zero reordering), while opaque stencil-read/stencil-off spans
//!     keep full bucketing and emit `OMSetStencilRef` per bucket with zero redundant
//!     `SetPipelineState`/`SetGraphicsRootSignature` calls, restoring `fixed.stencil` once
//!     at the end of the flush.
//! - **Zero-Barrier Direct Path + Single-Burst Pre-Pass GPU Gather:**
//!   - Direct CPU draws (`Draw`, `DrawIndexed`, `DispatchMesh`) pack straight into `HostList::scratch_view`
//!     (`GENERIC_READ` includes `INDIRECT_ARGUMENT`) with zero compute dispatches and zero barriers.
//!   - GPU-written indirect draws (title `ExecuteIndirect(1)`) execute ONE single coalesced
//!     `fg_mega_gather.hlsl` compute burst ahead of all graphics buckets in a scratch-bounded wave
//!     (ONE `SetComputeRootSignature` + ONE `SetPipelineState` + `1..K` `Dispatch()` calls with
//!     zero inter-dispatch barriers + ONE post-gather scoped `D3D12_BUFFER_BARRIER` on `out_buf`),
//!     followed by all pure graphics buckets back-to-back with zero compute switches in between.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use pegasus_framegraph::hazard::{access, sync};
use pegasus_shader::emit::{SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, sites};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};

use crate::descriptor::stage::WordHasher;
use crate::host::{FastMap, HostList, root_constants, root_signature_of, root_view};
use crate::native_desc::telemetry::ShardedCounters;
use crate::pipeline::host::HostPipeline;

/// Minimum draws in a bucket required to collapse into a `MegaIndirect` `ExecuteIndirect` batch.
/// Buckets with `< 3` draws emit directly in passthrough mode so tiny draws pay zero overhead.
pub(crate) const MEGA_MIN_BATCH: usize = 3;
/// Upper bound on draws collapsed into a single `ExecuteIndirect` call.
pub(crate) const MEGA_MAX_BATCH: usize = 512;
/// Maximum buffered draws before an automatic capacity flush bounds per-list scratch usage.
/// Sized at `4096` so a full GBuffer pass (`1,000..4,000` draws across `255` deferred
/// `OMSetStencilRef` calls) stays inside one single flush and one pre-pass gather burst.
pub(crate) const MEGA_MAX_PENDING_DRAWS: usize = 4096;
/// Per-wave byte ceiling for each staging allocation (`direct_out`, `indirect_out`, gather
/// `payload_dwords`, and gather `draw_descs`). Strictly below `HostList`'s `4 MiB`
/// `SCRATCH_CHUNK` so oversized flushes split cleanly at bucket boundaries without triggering
/// standalone one-off upload allocations.
pub(crate) const MEGA_WAVE_SCRATCH_BUDGET: u64 = 2 << 20;
/// Maximum cached multi-argument `ID3D12CommandSignature` entries (bounded true-LRU).
/// Sized at `2048` so open-world streaming across Vice City never thrashes signatures; combined
/// with `HostList::keep(sig)` in `emit_execute_indirect_graphics`, even eventual LRU eviction
/// cannot release an `ID3D12CommandSignature` while any command list referencing it is in flight.
pub(crate) const MAX_CACHED_SIGNATURES: usize = 2048;
/// Soft cap on each recording thread's lock-free signature mirror, trimmed between flushes.
const TLS_SIG_CACHE_CAP: usize = 512;
/// Maximum vertex buffer slots captured inline on the stack (matches D3D12's 32 IA VB slots).
pub(crate) const MAX_MEGA_VB_VIEWS: usize = 32;
/// Stack-inline capacity for scoped buffer barriers inside `MegaIndirect` gather bursts.
const INLINE_MEGA_BARRIERS: usize = 8;
/// Sentinel intrusive linked-list index for flat zero-alloc bucket/gather draw lists.
const NO_INDEX: u32 = u32::MAX;
/// Maximum varying root arguments packed inside one `ID3D12CommandSignature`.
pub(crate) const MAX_MEGA_ROOT_ARGS: usize = 24;
/// Maximum `ByteStride` (bytes) accepted for a single `MegaIndirect` record.
pub(crate) const MAX_MEGA_RECORD_STRIDE: u32 = 512;
/// Maximum bucket-invariant root bindings (`t252`, `t253`, `t254`, `t255`, `promoted_table`, etc.).
pub(crate) const MAX_INVARIANT_ARGS: usize = 16;
/// Maximum mesh thread groups per X dimension (matches `crate::indirect::PART`).
pub(crate) const MAX_MESH_GROUPS: u32 = crate::indirect::PART;

/// Number of 32-bit root constants in `fg_mega_gather.hlsl`'s `GatherParams : register(b0)`.
const GATHER_CONSTANT_WORDS: u32 = 6;
/// Thread-group width of `fg_mega_gather.hlsl` (`[numthreads(64, 1, 1)]`).
const GATHER_GROUP_SIZE: u32 = 64;

/// Clean-room SM 6.6 / CS 5.1 portable GPU gather compute shader source.
const GATHER_HLSL: &str = include_str!("../shaders/fg_mega_gather.hlsl");

// -----------------------------------------------------------------------------
// Switchboard Toggle
// -----------------------------------------------------------------------------

/// Pure toggle evaluation helper shared by unit tests.
/// `PEGASUS_FG_MEGA_INDIRECT` defaults ON whenever `master_on` (`PEGASUS_FRAMEGRAPH`) is ON,
/// and is force-disabled when `master_on == false` or env is `0` / `off` / `false`.
#[inline]
pub(crate) fn evaluate_mega_toggle(master_on: bool, raw: Option<&OsStr>) -> bool {
    if !master_on {
        return false;
    }
    let trimmed = raw.and_then(OsStr::to_str).map(str::trim);
    !matches!(
        trimmed,
        Some(s) if s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false")
    )
}

/// Phase 4 `MegaIndirect` draw collapser switch (`PEGASUS_FG_MEGA_INDIRECT`, default ON,
/// strictly gated by `PEGASUS_FRAMEGRAPH=0` master kill-switch).
#[inline]
pub(crate) fn opt_fg_mega_indirect() -> bool {
    pegasus_framegraph::mega_indirect_enabled()
}

/// Evaluated only inside the existing Phase 4 capture gate.
#[inline]
pub(crate) fn direct_pair_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_FG_MEGA_BASELINE");
        evaluate_mega_toggle(true, raw.as_deref())
    })
}

static DIRECT_PAIR: ShardedCounters<3> = ShardedCounters::new();

pub(crate) enum DirectPairEvent {
    CopyGuard,
    Selected,
    Admitted,
}

impl DirectPairEvent {
    #[inline]
    pub(crate) fn note(self) {
        DIRECT_PAIR.add(self as usize, 1);
    }
}

/// Pure toggle evaluation helper for `PEGASUS_FG_MEGA_INDIRECT_GPU` (opt-in, default OFF).
/// Inline `fg_mega_gather.hlsl` defaults OFF until Phase 3 DAG hoists gather ahead of
/// render-pass boundaries (measured `+1.83 ms` Blackwell Graphics<->Compute switch overhead
/// across ~90 mid-GBuffer stencil-ref flushes vs `0.087 ms` shader runtime); opt-in with `=1`.
#[inline]
pub(crate) fn evaluate_mega_gpu_toggle(mega_on: bool, raw: Option<&std::ffi::OsStr>) -> bool {
    if !mega_on {
        return false;
    }
    let trimmed = raw.and_then(std::ffi::OsStr::to_str).map(str::trim);
    matches!(
        trimmed,
        Some(s) if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    )
}

/// Phase 4 GPU-indirect gather sub-mode (`PEGASUS_FG_MEGA_INDIRECT_GPU`, default OFF / opt-in
/// `=1` when `PEGASUS_FG_MEGA_INDIRECT` is ON). Default mode collapses all eligible `DirectCpu`
/// draws (`Draw`/`DrawIndexed`/`DispatchMesh`) with zero compute passes and zero barriers.
#[inline]
pub(crate) fn opt_fg_mega_indirect_gpu() -> bool {
    static STATE: OnceLock<bool> = OnceLock::new();
    *STATE.get_or_init(|| {
        let mega = opt_fg_mega_indirect();
        let raw = pegasus_core::env::var_os("PEGASUS_FG_MEGA_INDIRECT_GPU");
        let enabled = evaluate_mega_gpu_toggle(mega, raw.as_deref());
        tracing::info!(
            flag = "PEGASUS_FG_MEGA_INDIRECT_GPU",
            enabled,
            mega,
            description = "Phase 4 inline GPU-indirect gather compute pass (opt-in until Phase 3 DAG pre-pass hoist)",
            "pegasus-framegraph toggle"
        );
        enabled
    })
}

/// Minimum collapsed GPU-indirect draws inside a single flush required before paying a
/// Graphics -> Compute (`fg_mega_gather.hlsl`) -> Graphics round-trip
/// (`PEGASUS_FG_MEGA_INDIRECT_GPU_MIN`, default `3`).
#[inline]
pub(crate) fn opt_fg_mega_indirect_gpu_min() -> usize {
    static MIN_DRAWS: OnceLock<usize> = OnceLock::new();
    *MIN_DRAWS.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_FG_MEGA_INDIRECT_GPU_MIN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|v| v.max(MEGA_MIN_BATCH))
            .unwrap_or(MEGA_MIN_BATCH)
    })
}

// -----------------------------------------------------------------------------
// Lock-Free Atomic Telemetry
// -----------------------------------------------------------------------------

/// Lock-free atomic telemetry counters for Phase 4 `MegaIndirect`.
struct MegaTelemetry {
    mega_draws_in: AtomicU64,
    mega_batches_out: AtomicU64,
    mega_draws_collapsed: AtomicU64,
    mega_direct_collapsed: AtomicU64,
    mega_indirect_collapsed: AtomicU64,
    mega_gather_dispatches: AtomicU64,
    mega_gather_bursts: AtomicU64,
    mega_sigs_cached: AtomicU64,
    mega_flushes_barrier: AtomicU64,
    mega_flushes_state: AtomicU64,
    mega_flushes_noop_elided: AtomicU64,
    flush_rt: AtomicU64,
    flush_fixed: AtomicU64,
    flush_fix_topo: AtomicU64,
    flush_fix_vp: AtomicU64,
    flush_fix_scis: AtomicU64,
    flush_fix_blend: AtomicU64,
    flush_fix_sten: AtomicU64,
    flush_fix_db: AtomicU64,
    flush_heap: AtomicU64,
    flush_ia: AtomicU64,
    flush_cs: AtomicU64,
    flush_ineligible: AtomicU64,
    flush_cap: AtomicU64,
}

impl MegaTelemetry {
    const fn new() -> Self {
        Self {
            mega_draws_in: AtomicU64::new(0),
            mega_batches_out: AtomicU64::new(0),
            mega_draws_collapsed: AtomicU64::new(0),
            mega_direct_collapsed: AtomicU64::new(0),
            mega_indirect_collapsed: AtomicU64::new(0),
            mega_gather_dispatches: AtomicU64::new(0),
            mega_gather_bursts: AtomicU64::new(0),
            mega_sigs_cached: AtomicU64::new(0),
            mega_flushes_barrier: AtomicU64::new(0),
            mega_flushes_state: AtomicU64::new(0),
            mega_flushes_noop_elided: AtomicU64::new(0),
            flush_rt: AtomicU64::new(0),
            flush_fixed: AtomicU64::new(0),
            flush_fix_topo: AtomicU64::new(0),
            flush_fix_vp: AtomicU64::new(0),
            flush_fix_scis: AtomicU64::new(0),
            flush_fix_blend: AtomicU64::new(0),
            flush_fix_sten: AtomicU64::new(0),
            flush_fix_db: AtomicU64::new(0),
            flush_heap: AtomicU64::new(0),
            flush_ia: AtomicU64::new(0),
            flush_cs: AtomicU64::new(0),
            flush_ineligible: AtomicU64::new(0),
            flush_cap: AtomicU64::new(0),
        }
    }
}

static TELEMETRY: MegaTelemetry = MegaTelemetry::new();
static CUMULATIVE: MegaTelemetry = MegaTelemetry::new();

#[inline]
fn bump_stat(win: &AtomicU64, tot: &AtomicU64, n: u64) {
    if n != 0 {
        win.fetch_add(n, Ordering::Relaxed);
        tot.fetch_add(n, Ordering::Relaxed);
    }
}

/// Records one no-op fixed-state or descriptor-heap call elided while `MegaDrawCollector`
/// held pending draws (identical value repeated back-to-back with zero flush).
#[inline]
pub(crate) fn note_noop_flush_elided() {
    bump_stat(
        &TELEMETRY.mega_flushes_noop_elided,
        &CUMULATIVE.mega_flushes_noop_elided,
        1,
    );
}

/// Point-in-time snapshot of Phase 4 `MegaIndirect` telemetry.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MegaTelemetrySnapshot {
    pub(crate) mega_draws_in: u64,
    pub(crate) mega_batches_out: u64,
    pub(crate) mega_draws_collapsed: u64,
    pub(crate) mega_direct_collapsed: u64,
    pub(crate) mega_indirect_collapsed: u64,
    pub(crate) mega_gather_dispatches: u64,
    pub(crate) mega_gather_bursts: u64,
    pub(crate) mega_sigs_cached: u64,
    pub(crate) mega_flushes_barrier: u64,
    pub(crate) mega_flushes_state: u64,
    pub(crate) mega_flushes_noop_elided: u64,
}

/// Non-destructive read of cumulative session Phase 4 counters (for `diag_snapshot/state.json`).
pub(crate) fn cumulative_telemetry_snapshot() -> MegaTelemetrySnapshot {
    MegaTelemetrySnapshot {
        mega_draws_in: CUMULATIVE.mega_draws_in.load(Ordering::Relaxed),
        mega_batches_out: CUMULATIVE.mega_batches_out.load(Ordering::Relaxed),
        mega_draws_collapsed: CUMULATIVE.mega_draws_collapsed.load(Ordering::Relaxed),
        mega_direct_collapsed: CUMULATIVE.mega_direct_collapsed.load(Ordering::Relaxed),
        mega_indirect_collapsed: CUMULATIVE.mega_indirect_collapsed.load(Ordering::Relaxed),
        mega_gather_dispatches: CUMULATIVE.mega_gather_dispatches.load(Ordering::Relaxed),
        mega_gather_bursts: CUMULATIVE.mega_gather_bursts.load(Ordering::Relaxed),
        mega_sigs_cached: TELEMETRY.mega_sigs_cached.load(Ordering::Relaxed),
        mega_flushes_barrier: CUMULATIVE.mega_flushes_barrier.load(Ordering::Relaxed),
        mega_flushes_state: CUMULATIVE.mega_flushes_state.load(Ordering::Relaxed),
        mega_flushes_noop_elided: CUMULATIVE.mega_flushes_noop_elided.load(Ordering::Relaxed),
    }
}

/// Non-destructive read of the current Phase 4 window counters.
#[cfg(test)]
pub(crate) fn telemetry_snapshot() -> MegaTelemetrySnapshot {
    MegaTelemetrySnapshot {
        mega_draws_in: TELEMETRY.mega_draws_in.load(Ordering::Relaxed),
        mega_batches_out: TELEMETRY.mega_batches_out.load(Ordering::Relaxed),
        mega_draws_collapsed: TELEMETRY.mega_draws_collapsed.load(Ordering::Relaxed),
        mega_direct_collapsed: TELEMETRY.mega_direct_collapsed.load(Ordering::Relaxed),
        mega_indirect_collapsed: TELEMETRY.mega_indirect_collapsed.load(Ordering::Relaxed),
        mega_gather_dispatches: TELEMETRY.mega_gather_dispatches.load(Ordering::Relaxed),
        mega_gather_bursts: TELEMETRY.mega_gather_bursts.load(Ordering::Relaxed),
        mega_sigs_cached: TELEMETRY.mega_sigs_cached.load(Ordering::Relaxed),
        mega_flushes_barrier: TELEMETRY.mega_flushes_barrier.load(Ordering::Relaxed),
        mega_flushes_state: TELEMETRY.mega_flushes_state.load(Ordering::Relaxed),
        mega_flushes_noop_elided: TELEMETRY.mega_flushes_noop_elided.load(Ordering::Relaxed),
    }
}

fn swap_window_snapshot() -> MegaTelemetrySnapshot {
    MegaTelemetrySnapshot {
        mega_draws_in: TELEMETRY.mega_draws_in.swap(0, Ordering::Relaxed),
        mega_batches_out: TELEMETRY.mega_batches_out.swap(0, Ordering::Relaxed),
        mega_draws_collapsed: TELEMETRY.mega_draws_collapsed.swap(0, Ordering::Relaxed),
        mega_direct_collapsed: TELEMETRY.mega_direct_collapsed.swap(0, Ordering::Relaxed),
        mega_indirect_collapsed: TELEMETRY.mega_indirect_collapsed.swap(0, Ordering::Relaxed),
        mega_gather_dispatches: TELEMETRY.mega_gather_dispatches.swap(0, Ordering::Relaxed),
        mega_gather_bursts: TELEMETRY.mega_gather_bursts.swap(0, Ordering::Relaxed),
        mega_sigs_cached: TELEMETRY.mega_sigs_cached.load(Ordering::Relaxed),
        mega_flushes_barrier: TELEMETRY.mega_flushes_barrier.swap(0, Ordering::Relaxed),
        mega_flushes_state: TELEMETRY.mega_flushes_state.swap(0, Ordering::Relaxed),
        mega_flushes_noop_elided: TELEMETRY
            .mega_flushes_noop_elided
            .swap(0, Ordering::Relaxed),
    }
}

/// Periodic Phase 4 frame-meter reporting line (`framegraph: phase4`).
pub(crate) fn report_framegraph_phase4_line(frame_count: f64) {
    if !opt_fg_mega_indirect() || frame_count <= 0.0 {
        return;
    }
    let [copy_guard, selected, admitted] = DIRECT_PAIR.snapshot();
    if selected != 0 || copy_guard != 0 {
        tracing::info!(
            "direct mega baseline totals copy_guard={copy_guard} selected={selected} admitted={admitted}"
        );
    }
    let win = swap_window_snapshot();
    let f_rt = TELEMETRY.flush_rt.swap(0, Ordering::Relaxed);
    let f_fix = TELEMETRY.flush_fixed.swap(0, Ordering::Relaxed);
    let f_topo = TELEMETRY.flush_fix_topo.swap(0, Ordering::Relaxed);
    let f_vp = TELEMETRY.flush_fix_vp.swap(0, Ordering::Relaxed);
    let f_scis = TELEMETRY.flush_fix_scis.swap(0, Ordering::Relaxed);
    let f_blend = TELEMETRY.flush_fix_blend.swap(0, Ordering::Relaxed);
    let f_sten = TELEMETRY.flush_fix_sten.swap(0, Ordering::Relaxed);
    let f_db = TELEMETRY.flush_fix_db.swap(0, Ordering::Relaxed);
    let f_heap = TELEMETRY.flush_heap.swap(0, Ordering::Relaxed);
    let f_ia = TELEMETRY.flush_ia.swap(0, Ordering::Relaxed);
    let f_cs = TELEMETRY.flush_cs.swap(0, Ordering::Relaxed);
    let f_inel = TELEMETRY.flush_ineligible.swap(0, Ordering::Relaxed);
    let f_cap = TELEMETRY.flush_cap.swap(0, Ordering::Relaxed);
    if win.mega_draws_in == 0
        && win.mega_batches_out == 0
        && win.mega_draws_collapsed == 0
        && win.mega_flushes_barrier == 0
        && win.mega_flushes_state == 0
        && win.mega_flushes_noop_elided == 0
    {
        return;
    }
    let saved = win
        .mega_draws_collapsed
        .saturating_sub(win.mega_batches_out);
    tracing::info!(
        "framegraph: phase4: draws_in={:.1}/f, batches_out={:.1}/f, collapsed={:.1}/f (saved={:.1}/f, direct={:.1}/f, indirect={:.1}/f), gather_cs={:.1}/f (bursts={:.1}/f), sigs_cached={}, flushes[barrier={:.1}/f state={:.1}/f noop_elided={:.1}/f (rt={:.1} fix={:.1}[topo={:.1} vp={:.1} scis={:.1} blend={:.1} sten={:.1} db={:.1}] heap={:.1} ia={:.1} cs={:.1} inel={:.1} cap={:.1})]",
        win.mega_draws_in as f64 / frame_count,
        win.mega_batches_out as f64 / frame_count,
        win.mega_draws_collapsed as f64 / frame_count,
        saved as f64 / frame_count,
        win.mega_direct_collapsed as f64 / frame_count,
        win.mega_indirect_collapsed as f64 / frame_count,
        win.mega_gather_dispatches as f64 / frame_count,
        win.mega_gather_bursts as f64 / frame_count,
        win.mega_sigs_cached,
        win.mega_flushes_barrier as f64 / frame_count,
        win.mega_flushes_state as f64 / frame_count,
        win.mega_flushes_noop_elided as f64 / frame_count,
        f_rt as f64 / frame_count,
        f_fix as f64 / frame_count,
        f_topo as f64 / frame_count,
        f_vp as f64 / frame_count,
        f_scis as f64 / frame_count,
        f_blend as f64 / frame_count,
        f_sten as f64 / frame_count,
        f_db as f64 / frame_count,
        f_heap as f64 / frame_count,
        f_ia as f64 / frame_count,
        f_cs as f64 / frame_count,
        f_inel as f64 / frame_count,
        f_cap as f64 / frame_count,
    );
}

// -----------------------------------------------------------------------------
// Canonical CommandSignature Layout & Byte-Stride Calculator
// -----------------------------------------------------------------------------

/// Graphics execution kind supported by `MegaIndirect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MegaDrawKind {
    /// Non-indexed `D3D12_DRAW_ARGUMENTS` (16 B = 4 dwords).
    Draw,
    /// Indexed `D3D12_DRAW_INDEXED_ARGUMENTS` (20 B = 5 dwords).
    DrawIndexed,
    /// Mesh shader `D3D12_DISPATCH_MESH_ARGUMENTS` (12 B = 3 dwords).
    DispatchMesh,
}

impl MegaDrawKind {
    /// Maps a PC D3D12 indirect argument kind number (`0`, `1`, `10`) to `MegaDrawKind`.
    #[inline]
    pub(crate) const fn from_indirect_kind(kind: u32) -> Option<Self> {
        match kind {
            0 => Some(Self::Draw),
            1 => Some(Self::DrawIndexed),
            10 => Some(Self::DispatchMesh),
            _ => None,
        }
    }

    /// PC D3D12 indirect argument kind number matching `fg_mega_gather.hlsl`.
    #[inline]
    pub(crate) const fn d3d_kind_u32(self) -> u32 {
        match self {
            Self::Draw => 0,
            Self::DrawIndexed => 1,
            Self::DispatchMesh => 10,
        }
    }

    /// `D3D12_INDIRECT_ARGUMENT_TYPE` terminal execution enum value.
    #[inline]
    pub(crate) const fn d3d_arg_type(self) -> D3D12_INDIRECT_ARGUMENT_TYPE {
        match self {
            Self::Draw => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
            Self::DrawIndexed => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
            Self::DispatchMesh => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
        }
    }

    /// Number of 32-bit dwords in the terminal execution argument struct.
    #[inline]
    pub(crate) const fn tail_dwords(self) -> u32 {
        match self {
            Self::Draw => 4,
            Self::DrawIndexed => 5,
            Self::DispatchMesh => 3,
        }
    }

    /// Size in bytes of the terminal execution argument struct.
    #[inline]
    pub(crate) const fn tail_bytes(self) -> u32 {
        self.tail_dwords() * 4
    }

    /// Whether draws of this kind read Input Assembler vertex/index buffers.
    #[inline]
    pub(crate) const fn uses_ia(self) -> bool {
        !matches!(self, Self::DispatchMesh)
    }
}

/// Whether the terminal draw/mesh arguments come from CPU parameters or a GPU buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MegaSourceMode {
    /// Direct CPU draw (`DrawInstanced` / `DrawIndexedInstanced` / `DispatchMesh`):
    /// zero compute dispatch, zero barriers — packed straight into `HostList::scratch_view`.
    DirectCpu,
    /// Title `ExecuteIndirect(1)`: terminal draw/mesh args live in a GPU-written buffer
    /// and are gathered + clamped by `fg_mega_gather.hlsl` into `HostList::indirect_slot`.
    GpuIndirect,
}

/// One varying per-draw root argument encoded inside a multi-argument `CommandSignature`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MegaRootArg {
    /// 8-byte `D3D12_GPU_VIRTUAL_ADDRESS` bound to a Root CBV parameter (`space1` or `space2`).
    Cbv { param: u32 },
    /// 8-byte `D3D12_GPU_VIRTUAL_ADDRESS` bound to a title Root SRV parameter (`space1`).
    Srv { param: u32 },
    /// `4 * dwords` bytes bound to a `32BIT_CONSTANTS` (`b0`) root parameter starting at offset 0.
    Constants { param: u32, dwords: u32 },
}

impl MegaRootArg {
    const EMPTY: Self = Self::Constants {
        param: 0,
        dwords: 0,
    };

    #[inline]
    pub(crate) const fn root_param(self) -> u32 {
        match self {
            Self::Cbv { param } | Self::Srv { param } | Self::Constants { param, .. } => param,
        }
    }

    #[inline]
    pub(crate) const fn dwords(self) -> u32 {
        match self {
            Self::Cbv { .. } | Self::Srv { .. } => 2,
            Self::Constants { dwords, .. } => dwords,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn bytes(self) -> u32 {
        self.dwords() * 4
    }
}

/// Compact, allocation-free hashable key describing a pipeline's varying `CommandSignature` layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MegaRootLayoutKey {
    args: [MegaRootArg; MAX_MEGA_ROOT_ARGS],
    len: u8,
    byte_stride: u32,
}

impl MegaRootLayoutKey {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[MegaRootArg] {
        &self.args[..usize::from(self.len)]
    }
}

/// Complete validated byte/dword packing layout for a multi-argument `ID3D12CommandSignature`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MegaLayoutPlan {
    pub(crate) kind: MegaDrawKind,
    pub(crate) key: MegaRootLayoutKey,
    /// Dword offset inside the packed per-draw prefix for each sorted root argument.
    pub(crate) arg_offsets: [u16; MAX_MEGA_ROOT_ARGS],
    pub(crate) prefix_dwords: u32,
    pub(crate) tail_dwords: u32,
    pub(crate) stride_dwords: u32,
    pub(crate) byte_stride: u32,
}

/// Returns `true` when `register` in `stage.root_srvs` is a per-draw varying title Root SRV
/// (as opposed to `t252` `SLOT_TABLES` descriptor table or heap-constant `t253`/`t254`/`t255`
/// or RTAS acceleration structure views).
#[inline]
pub(crate) fn is_varying_title_root_srv(register: u8) -> bool {
    register != SLOT_TABLES
        && register != SLOT_SHIFTS
        && register != SLOT_MEMORY
        && register != SLOT_STRIDES
        && !sites::is_rtas_slot(register)
}

impl MegaLayoutPlan {
    /// Builds and validates a canonical `MegaLayoutPlan` from explicit root parameter indices.
    ///
    /// D3D12 `CreateCommandSignature` ordering invariant (Debug Layer `#743`):
    /// All root arguments (`CONSTANT`, `CONSTANT_BUFFER_VIEW`, `SHADER_RESOURCE_VIEW`) MUST
    /// appear in strictly increasing `RootParameterIndex` order, packed tightly back-to-back
    /// on 4-byte dword boundaries, followed by the terminal execution argument
    /// (`DRAW` 16 B, `DRAW_INDEXED` 20 B, `DISPATCH_MESH` 12 B).
    pub(crate) fn from_parts(
        kind: MegaDrawKind,
        cbv_params: &[u32],
        srv_params: &[u32],
        const_params: &[(u32, u32)],
    ) -> Option<Self> {
        let mut args = [MegaRootArg::EMPTY; MAX_MEGA_ROOT_ARGS];
        let mut len = 0usize;

        let mut push_unique = |arg: MegaRootArg| -> Option<()> {
            if len >= MAX_MEGA_ROOT_ARGS {
                return None;
            }
            let param = arg.root_param();
            if args[..len].iter().any(|prev| prev.root_param() == param) {
                return None;
            }
            args[len] = arg;
            len += 1;
            Some(())
        };

        for &param in cbv_params {
            push_unique(MegaRootArg::Cbv { param })?;
        }
        for &param in srv_params {
            push_unique(MegaRootArg::Srv { param })?;
        }
        for &(param, dwords) in const_params {
            if dwords == 0 {
                continue;
            }
            push_unique(MegaRootArg::Constants { param, dwords })?;
        }

        // Enforce D3D12 #743: strictly increasing RootParameterIndex across all root arguments.
        args[..len].sort_unstable_by_key(|a| a.root_param());

        let mut arg_offsets = [0u16; MAX_MEGA_ROOT_ARGS];
        let mut prefix_dwords = 0u32;
        for (idx, &arg) in args[..len].iter().enumerate() {
            arg_offsets[idx] = u16::try_from(prefix_dwords).ok()?;
            prefix_dwords = prefix_dwords.checked_add(arg.dwords())?;
        }

        let has_gpu_va = !cbv_params.is_empty() || !srv_params.is_empty();
        let tail_dwords = kind.tail_dwords();
        let packed_bytes = prefix_dwords.checked_add(tail_dwords)?.checked_mul(4)?;
        let byte_stride = if has_gpu_va {
            packed_bytes.next_multiple_of(8)
        } else {
            packed_bytes
        };
        if byte_stride == 0 || byte_stride > MAX_MEGA_RECORD_STRIDE || byte_stride % 4 != 0 {
            return None;
        }
        let stride_dwords = byte_stride / 4;
        Some(Self {
            kind,
            key: MegaRootLayoutKey {
                args,
                len: len as u8,
                byte_stride,
            },
            arg_offsets,
            prefix_dwords,
            tail_dwords,
            stride_dwords,
            byte_stride,
        })
    }

    /// Extracts the canonical `MegaLayoutPlan` for graphics/mesh `pipeline` and draw `kind`
    /// with zero heap allocations. Returns `None` if `pipeline` is compute, writes UAVs,
    /// traces RT structures, mismatches `kind`, or exceeds `MAX_MEGA_ROOT_ARGS` /
    /// `MAX_MEGA_RECORD_STRIDE`.
    pub(crate) fn from_pipeline(pipeline: &HostPipeline, kind: MegaDrawKind) -> Option<Self> {
        let wants_mesh = matches!(kind, MegaDrawKind::DispatchMesh);
        if pipeline.compute || pipeline.mesh != wants_mesh || pipeline.has_uav_write {
            return None;
        }
        let mut cbv_params = [0u32; MAX_MEGA_ROOT_ARGS];
        let mut cbv_len = 0usize;
        let mut srv_params = [0u32; MAX_MEGA_ROOT_ARGS];
        let mut srv_len = 0usize;
        let mut const_params = [(0u32, 0u32); MAX_MEGA_ROOT_ARGS];
        let mut const_len = 0usize;
        for stage in &pipeline.stages {
            if stage.bind_plan.traces_structures
                || stage.walks_by_sites
                || stage.heap_holds_structures
            {
                return None;
            }
            for &(_, param) in &stage.root_cbvs {
                if cbv_len >= MAX_MEGA_ROOT_ARGS {
                    return None;
                }
                cbv_params[cbv_len] = param;
                cbv_len += 1;
            }
            for &(binding, param) in &stage.promoted_cbvs {
                if binding.kind == pegasus_shader::emit::PromotedKind::RawCbvSrv {
                    if srv_len >= MAX_MEGA_ROOT_ARGS {
                        return None;
                    }
                    srv_params[srv_len] = param;
                    srv_len += 1;
                } else {
                    if cbv_len >= MAX_MEGA_ROOT_ARGS {
                        return None;
                    }
                    cbv_params[cbv_len] = param;
                    cbv_len += 1;
                }
            }
            for &(reg, param) in &stage.root_srvs {
                if is_varying_title_root_srv(reg) {
                    if srv_len >= MAX_MEGA_ROOT_ARGS {
                        return None;
                    }
                    srv_params[srv_len] = param;
                    srv_len += 1;
                }
            }
            if let Some((param, dwords)) = stage.user_data
                && dwords > 0
            {
                if const_len >= MAX_MEGA_ROOT_ARGS {
                    return None;
                }
                const_params[const_len] = (param, dwords);
                const_len += 1;
            }
        }
        Self::from_parts(
            kind,
            &cbv_params[..cbv_len],
            &srv_params[..srv_len],
            &const_params[..const_len],
        )
    }

    #[inline]
    pub(crate) fn root_args(&self) -> &[MegaRootArg] {
        self.key.as_slice()
    }

    /// Returns `(arg_index, prefix_dword_offset)` for `param` in this plan's sorted `root_args()`.
    #[inline]
    pub(crate) fn slot_for_param(&self, param: u32) -> Option<(usize, usize)> {
        let idx = self
            .root_args()
            .binary_search_by_key(&param, |a| a.root_param())
            .ok()?;
        Some((idx, usize::from(self.arg_offsets[idx])))
    }

    /// Builds exact D3D12 `D3D12_INDIRECT_ARGUMENT_DESC` descriptors for `CreateCommandSignature`.
    pub(crate) fn build_d3d12_arg_descs(&self) -> Vec<D3D12_INDIRECT_ARGUMENT_DESC> {
        let root_args = self.root_args();
        let mut descs = Vec::with_capacity(root_args.len() + 1);
        for &arg in root_args {
            let desc = match arg {
                MegaRootArg::Cbv { param } => D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        ConstantBufferView: D3D12_INDIRECT_ARGUMENT_DESC_0_2 {
                            RootParameterIndex: param,
                        },
                    },
                },
                MegaRootArg::Srv { param } => D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        ShaderResourceView: D3D12_INDIRECT_ARGUMENT_DESC_0_3 {
                            RootParameterIndex: param,
                        },
                    },
                },
                MegaRootArg::Constants { param, dwords } => D3D12_INDIRECT_ARGUMENT_DESC {
                    Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
                    Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                        Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                            RootParameterIndex: param,
                            DestOffsetIn32BitValues: 0,
                            Num32BitValuesToSet: dwords,
                        },
                    },
                },
            };
            descs.push(desc);
        }
        descs.push(D3D12_INDIRECT_ARGUMENT_DESC {
            Type: self.kind.d3d_arg_type(),
            ..Default::default()
        });
        descs
    }

    /// Returns `true` when this layout packs at least one 8-byte GPU virtual address.
    #[cfg(test)]
    pub(crate) fn has_gpu_va(&self) -> bool {
        self.root_args()
            .iter()
            .any(|arg| matches!(arg, MegaRootArg::Cbv { .. } | MegaRootArg::Srv { .. }))
    }

    /// Returns `(byte_offset, byte_size)` for every argument in this signature (root args then
    /// terminal draw/mesh arg), verifying contiguous packing and 8-byte VA alignment.
    #[cfg(test)]
    pub(crate) fn arg_byte_offsets(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(self.root_args().len() + 1);
        let mut off = 0u32;
        for &arg in self.root_args() {
            let size = arg.bytes();
            out.push((off, size));
            off += size;
        }
        out.push((off, self.kind.tail_bytes()));
        out
    }

    /// Packs one complete direct record (`prefix_words` + `tail_words` + zero alignment padding)
    /// into `dst_words`, returning exact `stride_dwords` written.
    pub(crate) fn pack_direct_record_into(
        &self,
        prefix_words: &[u32],
        tail_words: &[u32],
        dst_words: &mut [u32],
    ) {
        debug_assert_eq!(prefix_words.len(), self.prefix_dwords as usize);
        debug_assert_eq!(tail_words.len(), self.tail_dwords as usize);
        debug_assert_eq!(dst_words.len(), self.stride_dwords as usize);
        let p = prefix_words.len();
        let t = tail_words.len();
        dst_words[..p].copy_from_slice(prefix_words);
        dst_words[p..p + t].copy_from_slice(tail_words);
        dst_words[p + t..].fill(0);
    }
}

// -----------------------------------------------------------------------------
// Bounded Multi-Argument ID3D12CommandSignature Cache (<= 2048 Entries, True LRU)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MegaSigCacheKey {
    root_sig_ptr: usize,
    kind: MegaDrawKind,
    layout: MegaRootLayoutKey,
}

struct SigCacheEntry {
    sig: Option<ID3D12CommandSignature>,
    last_used: AtomicU64,
}

struct MegaSignatureCache {
    entries: FastMap<MegaSigCacheKey, SigCacheEntry>,
    tick: AtomicU64,
}

impl MegaSignatureCache {
    fn new() -> Self {
        Self {
            entries: FastMap::with_capacity_and_hasher(64, Default::default()),
            tick: AtomicU64::new(0),
        }
    }

    fn get(&self, key: &MegaSigCacheKey) -> Option<Option<ID3D12CommandSignature>> {
        let entry = self.entries.get(key)?;
        let now = self.tick.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        entry.last_used.store(now, Ordering::Relaxed);
        Some(entry.sig.clone())
    }

    fn insert(
        &mut self,
        key: MegaSigCacheKey,
        sig: Option<ID3D12CommandSignature>,
    ) -> Option<ID3D12CommandSignature> {
        let now = self.tick.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if let Some(existing) = self.entries.get(&key) {
            existing.last_used.store(now, Ordering::Relaxed);
            return existing.sig.clone();
        }
        if self.entries.len() >= MAX_CACHED_SIGNATURES
            && let Some((&evict_key, _)) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used.load(Ordering::Relaxed))
        {
            self.entries.remove(&evict_key);
        }
        let cloned = sig.clone();
        self.entries.insert(
            key,
            SigCacheEntry {
                sig,
                last_used: AtomicU64::new(now),
            },
        );
        TELEMETRY
            .mega_sigs_cached
            .store(self.live_count(), Ordering::Relaxed);
        cloned
    }

    fn live_count(&self) -> u64 {
        self.entries.values().filter(|e| e.sig.is_some()).count() as u64
    }
}

static SIG_CACHE: RwLock<Option<MegaSignatureCache>> = RwLock::new(None);

thread_local! {
    static TLS_SIG_CACHE: RefCell<FastMap<MegaSigCacheKey, Option<ID3D12CommandSignature>>> =
        RefCell::new(FastMap::default());
}

#[inline]
fn sig_cache_key(pipeline: &HostPipeline, plan: &MegaLayoutPlan) -> MegaSigCacheKey {
    MegaSigCacheKey {
        root_sig_ptr: pipeline.root.as_raw() as usize,
        kind: plan.kind,
        layout: plan.key,
    }
}

/// Trims the thread-local signature mirror between flushes if open-world streaming pushed it
/// past `TLS_SIG_CACHE_CAP`, keeping memory bounded while preserving active-flush hits.
#[inline]
fn maybe_trim_tls_sig_cache() {
    TLS_SIG_CACHE.with(|cell| {
        let mut map = cell.borrow_mut();
        if map.len() > TLS_SIG_CACHE_CAP {
            map.clear();
        }
    });
}

/// Retrieves or lazily constructs a multi-argument `ID3D12CommandSignature` for `pipeline` + `plan`.
/// Uses `RwLock::read()` on steady-state misses from TLS and only acquires `write()` on cold first
/// creation. Returns `None` cleanly if `CreateCommandSignature` is refused by the device/driver,
/// caching the refusal so subsequent draws fall back with zero repeated D3D12 calls.
pub(crate) fn get_or_create_mega_signature(
    pipeline: &HostPipeline,
    plan: &MegaLayoutPlan,
) -> Option<ID3D12CommandSignature> {
    let key = sig_cache_key(pipeline, plan);
    {
        let guard = SIG_CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(cache) = guard.as_ref()
            && let Some(cached) = cache.get(&key)
        {
            return cached;
        }
    }

    // Create the command signature outside `SIG_CACHE` lock so driver compilation cannot contend.
    let host = crate::host::host()?;
    let descs = plan.build_d3d12_arg_descs();
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: plan.byte_stride,
        NumArgumentDescs: descs.len() as u32,
        pArgumentDescs: descs.as_ptr(),
        NodeMask: 0,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // Per D3D12 spec: `pRootSignature` MUST be non-null when modifying any root argument
    // (`descs.len() > 1`), and MUST be null when only the terminal draw/mesh argument exists.
    let outcome = if descs.len() > 1 {
        // SAFETY: `desc` points to `descs`, `pipeline.root` is live for `'static`, `made` is local.
        unsafe {
            host.device
                .CreateCommandSignature(&desc, Some(&pipeline.root), &mut made)
        }
    } else {
        // SAFETY: single-argument signature with no root arguments; `None` root signature required.
        unsafe {
            host.device
                .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut made)
        }
    };
    let created = match outcome {
        Ok(()) => made,
        Err(error) => {
            tracing::warn!(
                %error,
                kind = ?plan.kind,
                stride = plan.byte_stride,
                args = descs.len(),
                "framegraph: mega-indirect CreateCommandSignature refused; falling back to passthrough"
            );
            None
        }
    };

    let mut guard = SIG_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let cache = guard.get_or_insert_with(MegaSignatureCache::new);
    cache.insert(key, created)
}

/// Ensures `pipeline` + `plan` has its command signature populated in this thread's lock-free
/// `TLS_SIG_CACHE` without cloning any COM reference on a hit. Returns `true` if a live signature
/// is available.
#[inline]
fn ensure_mega_signature_cached(pipeline: &HostPipeline, plan: &MegaLayoutPlan) -> bool {
    let key = sig_cache_key(pipeline, plan);
    if let Some(hit) = TLS_SIG_CACHE.with(|cell| cell.borrow().get(&key).map(Option::is_some)) {
        return hit;
    }
    let created = get_or_create_mega_signature(pipeline, plan);
    let ok = created.is_some();
    TLS_SIG_CACHE.with(|cell| {
        cell.borrow_mut().insert(key, created);
    });
    ok
}

/// Borrows the cached `ID3D12CommandSignature` directly from `TLS_SIG_CACHE` (zero locks, zero
/// COM `AddRef`/`Release` clone in steady state) and invokes `f`.
#[inline]
fn with_mega_signature<R>(
    pipeline: &HostPipeline,
    plan: &MegaLayoutPlan,
    f: impl FnOnce(&ID3D12CommandSignature) -> R,
) -> Option<R> {
    let key = sig_cache_key(pipeline, plan);
    let mut f = Some(f);
    let hit = TLS_SIG_CACHE.with(|cell| {
        let map = cell.borrow();
        match map.get(&key) {
            Some(Some(sig)) => Some(Some((f.take().unwrap())(sig))),
            Some(None) => Some(None),
            None => None,
        }
    });
    if let Some(res) = hit {
        return res;
    }
    let created = get_or_create_mega_signature(pipeline, plan);
    let res = created.as_ref().map(|sig| (f.take().unwrap())(sig));
    TLS_SIG_CACHE.with(|cell| {
        cell.borrow_mut().insert(key, created);
    });
    res
}

// -----------------------------------------------------------------------------
// GPU Gather Compute Pipeline (`fg_mega_gather.hlsl`)
// -----------------------------------------------------------------------------

mod gather_slot {
    pub(super) const PARAMS_B0: u32 = 0;
    pub(super) const DRAW_DESCS_T0: u32 = 1;
    pub(super) const PAYLOAD_T1: u32 = 2;
    pub(super) const SRC_INDIRECT_T2: u32 = 3;
    pub(super) const DST_MEGA_U0: u32 = 4;
}

struct MegaGatherPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline states are free-threaded and immutable post-creation.
unsafe impl Send for MegaGatherPipeline {}
// SAFETY: see `Send`.
unsafe impl Sync for MegaGatherPipeline {}

fn build_gather_pipeline(device: &ID3D12Device) -> windows::core::Result<MegaGatherPipeline> {
    let bytecode = crate::host::compile(GATHER_HLSL, s!("main"), s!("cs_5_1"))?;
    let params = [
        root_constants(0, GATHER_CONSTANT_WORDS),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 2),
        root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ];
    let root = root_signature_of(device, &params)?;
    // SAFETY: `bytecode` lives through the call; `pRootSignature` borrows `root` without adding
    // a COM reference (dropped as `ManuallyDrop` by `CreateComputePipelineState` desc).
    let pso = unsafe {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytecode.as_ptr().cast(),
                BytecodeLength: bytecode.len(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState(&desc)?
    };
    Ok(MegaGatherPipeline { root, pso })
}

fn gather_pipeline() -> Option<&'static MegaGatherPipeline> {
    static BUILT: OnceLock<Option<MegaGatherPipeline>> = OnceLock::new();
    BUILT
        .get_or_init(|| {
            let host = crate::host::host()?;
            match build_gather_pipeline(&host.device) {
                Ok(p) => Some(p),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "framegraph: mega-indirect fg_mega_gather.hlsl compile/PSO failed; GPU-indirect collapsing disabled"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Packs one 16-byte (`4 x u32`) per-draw descriptor matching `draw_descs` (`t0`)
/// in `fg_mega_gather.hlsl`.
#[inline]
const fn pack_gather_desc(
    payload_offset_dwords: u32,
    payload_dwords: u32,
    src_arg_offset_bytes: u32,
    dst_record_index: u32,
) -> [u32; 4] {
    [
        payload_offset_dwords,
        payload_dwords,
        src_arg_offset_bytes,
        dst_record_index,
    ]
}

/// Computes a 32-bit-indexable `(srv_gpu_va, rel_byte_offset)` window into a buffer at `base`.
#[inline]
pub(crate) fn window_gpu_va(base: u64, offset: u64, span: u64) -> Option<(u64, u32)> {
    if !base.is_multiple_of(4) || !offset.is_multiple_of(4) {
        return None;
    }
    let fits_u32 = offset
        .checked_add(span)
        .is_some_and(|end| end <= u64::from(u32::MAX));
    if fits_u32 {
        Some((base, offset as u32))
    } else {
        Some((base.checked_add(offset)?, 0))
    }
}

/// Emits scoped `D3D12_BUFFER_BARRIER`s on `list`, routing through `list.coalesce` when capturing.
/// Zero heap allocations for `<= 8` entries.
fn emit_scoped_buffer_barriers(list: &HostList, entries: &[(&ID3D12Resource, [u32; 2], [u32; 2])]) {
    if entries.is_empty() {
        return;
    }
    list.barrier_recorded();
    list.mark_non_pure_barrier();
    if list.coalesce.push_buffer_barriers(list, entries) {
        return;
    }
    let compute = list.is_compute_type();
    if entries.len() <= INLINE_MEGA_BARRIERS {
        let first = crate::barriers::BufferBarrier::whole(
            entries[0].0,
            entries[0].1,
            entries[0].2,
            compute,
        );
        let mut raw = [first; INLINE_MEGA_BARRIERS];
        for (dst, &(res, stages, accesses)) in raw[1..entries.len()].iter_mut().zip(&entries[1..]) {
            *dst = crate::barriers::BufferBarrier::whole(res, stages, accesses, compute);
        }
        crate::barriers::record_buffers_raw(list.d3d_list_v7(), &raw[..entries.len()]);
        return;
    }
    let raw: Vec<crate::barriers::BufferBarrier> = entries
        .iter()
        .map(|&(res, stages, accesses)| {
            crate::barriers::BufferBarrier::whole(res, stages, accesses, compute)
        })
        .collect();
    crate::barriers::record_buffers_raw(list.d3d_list_v7(), &raw);
}

fn emit_compute_root_sig(list: &HostList, root: &ID3D12RootSignature) {
    if list.coalesce.push_root_signature(list, true, root) {
        return;
    }
    list.direct_set_root_signature(true, root);
}

fn emit_pipeline_state(list: &HostList, pso: &ID3D12PipelineState) {
    if list.coalesce.push_pipeline_state(list, pso) {
        return;
    }
    list.direct_set_pipeline_state(pso);
}

fn emit_compute_constants(list: &HostList, param: u32, words: &[u32]) {
    if list
        .coalesce
        .push_root_constants(list, true, param, 0, words)
    {
        return;
    }
    // SAFETY: `list` is open with gather compute root signature bound.
    unsafe {
        list.d3d_list_direct().SetComputeRoot32BitConstants(
            param,
            words.len() as u32,
            words.as_ptr().cast(),
            0,
        );
    }
}

fn emit_compute_srv(list: &HostList, param: u32, gpu_va: u64) {
    if list.coalesce.push_root_address(
        list,
        true,
        crate::pegasus_coalesce::ROOT_ARG_SRV,
        param,
        gpu_va,
    ) {
        return;
    }
    // SAFETY: `list` is open with gather compute root signature bound and live GPU VA.
    unsafe {
        list.d3d_list_direct()
            .SetComputeRootShaderResourceView(param, gpu_va)
    };
}

fn emit_compute_uav(list: &HostList, param: u32, gpu_va: u64) {
    if list.coalesce.push_root_address(
        list,
        true,
        crate::pegasus_coalesce::ROOT_ARG_UAV,
        param,
        gpu_va,
    ) {
        return;
    }
    // SAFETY: `list` is open with gather compute root signature bound and live GPU VA.
    unsafe {
        list.d3d_list_direct()
            .SetComputeRootUnorderedAccessView(param, gpu_va);
    }
}

fn emit_compute_dispatch(list: &HostList, groups_x: u32) {
    if list.coalesce.push_dispatch(list, groups_x, 1, 1) {
        return;
    }
    // SAFETY: `list` is open with gather compute pipeline bound.
    unsafe { list.d3d_list_direct().Dispatch(groups_x, 1, 1) };
}

fn emit_execute_indirect_graphics(
    list: &HostList,
    sig: &ID3D12CommandSignature,
    count: u32,
    arg_buf: &ID3D12Resource,
    arg_off: u64,
) {
    // Keep both the command signature and argument buffer alive on `list` until GPU flight
    // retirement (`HostList::forget_recording`), regardless of whether this call stays in
    // `CmdStream`, materializes early, or emits directly onto D3D12.
    list.keep(sig);
    list.keep(arg_buf);
    if list
        .coalesce
        .push_execute_indirect(list, true, sig, count, arg_buf, arg_off, None, 0)
    {
        return;
    }
    // SAFETY: `list` is open with graphics state bound and `sig` / `arg_buf` are kept for flight.
    // Custom multi-argument `ExecuteIndirect` signatures invalidate `DirectStateTracker`
    // immediately afterwards so subsequent direct state setters never assume stale state.
    unsafe {
        list.d3d_list_direct()
            .ExecuteIndirect(sig, count, arg_buf, arg_off, None, 0);
    }
    list.invalidate_direct_state();
}

// -----------------------------------------------------------------------------
// Pure Ordering & Bucketing Scheduler (Zero-D3D12 Core for Production + Tests)
// -----------------------------------------------------------------------------

/// Reason a `MegaDrawCollector` flushed its pending draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlushReason {
    Barrier,
    ListClose,
    RenderTarget,
    FixedTopology,
    FixedViewport,
    FixedScissor,
    FixedBlend,
    FixedStencil,
    FixedDepthBounds,
    HeapChange,
    InputBuffer,
    ComputeDispatch,
    IneligibleDraw,
    CapacityLimit,
}

impl FlushReason {
    #[inline]
    pub(crate) const fn is_barrier_class(self) -> bool {
        matches!(self, Self::Barrier | Self::ListClose)
    }
}

/// Stack-backed vertex buffer view list avoiding a per-draw heap allocation on every IA draw.
#[derive(Clone, Copy)]
pub(crate) struct SmallVbViews {
    views: [D3D12_VERTEX_BUFFER_VIEW; MAX_MEGA_VB_VIEWS],
    len: u8,
}

impl SmallVbViews {
    pub(crate) const EMPTY: Self = Self {
        views: [D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0,
            SizeInBytes: 0,
            StrideInBytes: 0,
        }; MAX_MEGA_VB_VIEWS],
        len: 0,
    };

    #[inline]
    pub(crate) fn from_array(
        views: [D3D12_VERTEX_BUFFER_VIEW; MAX_MEGA_VB_VIEWS],
        len: usize,
    ) -> Self {
        debug_assert!(len <= MAX_MEGA_VB_VIEWS);
        Self {
            views,
            len: len.min(MAX_MEGA_VB_VIEWS) as u8,
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[D3D12_VERTEX_BUFFER_VIEW] {
        &self.views[..usize::from(self.len)]
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        usize::from(self.len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Fast non-cryptographic 64-bit pre-filter hash matching `crate::host::FastMap`.
#[inline]
fn fast_key_hash<K: Hash>(key: &K) -> u64 {
    let mut hasher = WordHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}

/// One collapsed (or passthrough) bucket stored inside [`MegaBatchScheduler`]'s flat reusable
/// arrays, pointing to its draws via an intrusive singly-linked chain in `draw_next`.
pub(crate) struct MegaBucket<K, M> {
    pub(crate) key: K,
    key_hash: u64,
    pub(crate) meta: M,
    head: u32,
    tail: u32,
    len: u32,
}

impl<K, M> MegaBucket<K, M> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }
}

/// Zero-allocation iterator yielding every draw in a [`MegaBucket`] in exact submission order.
pub(crate) struct BucketDrawIter<'a, D> {
    draws: &'a [D],
    next: &'a [u32],
    cur: u32,
    rem: usize,
}

impl<'a, D> Iterator for BucketDrawIter<'a, D> {
    type Item = &'a D;

    #[inline]
    fn next(&mut self) -> Option<&'a D> {
        if self.cur == NO_INDEX {
            return None;
        }
        let idx = self.cur as usize;
        self.cur = self.next[idx];
        self.rem -= 1;
        Some(&self.draws[idx])
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.rem, Some(self.rem))
    }
}

impl<D> ExactSizeIterator for BucketDrawIter<'_, D> {}

/// Tracks the active trailing ordering segment inside [`MegaBatchScheduler`]:
/// - `OpaqueSpan(start)`: buckets `start..` belong to an uninterrupted opaque reorderable span.
/// - `OrderedRun`: only the last bucket may absorb strictly adjacent identical-key draws.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TrailingSegment {
    None,
    OpaqueSpan(usize),
    OrderedRun,
}

/// Pure, D3D12-free, flat reusable draw bucketing scheduler used identically by live execution
/// and unit tests. Keeps all `Vec` capacities across `clear()` for zero steady-state allocations.
pub(crate) struct MegaBatchScheduler<K, M, D> {
    buckets: Vec<MegaBucket<K, M>>,
    draws: Vec<D>,
    draw_next: Vec<u32>,
    trailing: TrailingSegment,
    last_opaque_bucket: usize,
}

impl<K, M, D> Default for MegaBatchScheduler<K, M, D> {
    fn default() -> Self {
        Self {
            buckets: Vec::new(),
            draws: Vec::new(),
            draw_next: Vec::new(),
            trailing: TrailingSegment::None,
            last_opaque_bucket: 0,
        }
    }
}

impl<K: Eq + Hash, M, D> MegaBatchScheduler<K, M, D> {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }

    /// True iff non-empty and 100% of buffered draws belong to one uninterrupted strictly-opaque
    /// reorderable span (`TrailingSegment::OpaqueSpan(0)` with zero `OrderedRun` buckets).
    #[inline]
    pub(crate) fn is_pure_opaque_span(&self) -> bool {
        !self.buckets.is_empty() && self.trailing == TrailingSegment::OpaqueSpan(0)
    }

    #[inline]
    pub(crate) fn total_draws(&self) -> usize {
        self.draws.len()
    }

    /// Clears all buffered buckets and draws while retaining heap capacities for zero-alloc reuse.
    pub(crate) fn clear(&mut self) {
        self.buckets.clear();
        self.draws.clear();
        self.draw_next.clear();
        self.trailing = TrailingSegment::None;
        self.last_opaque_bucket = 0;
    }

    /// Inserts `draw` under `key`, obeying the strict opaque-reorderable vs translucent-adjacent
    /// ordering law and `MEGA_MAX_BATCH` (`512`) per-bucket cap with zero per-bucket allocations.
    pub(crate) fn push(
        &mut self,
        key: K,
        opaque_reorderable: bool,
        make_meta: impl FnOnce() -> M,
        draw: D,
    ) {
        let draw_idx = self.draws.len() as u32;
        self.draws.push(draw);
        self.draw_next.push(NO_INDEX);

        if opaque_reorderable {
            let key_hash = fast_key_hash(&key);
            if let TrailingSegment::OpaqueSpan(span_start) = self.trailing {
                if self.last_opaque_bucket >= span_start
                    && self.last_opaque_bucket < self.buckets.len()
                {
                    let b = &mut self.buckets[self.last_opaque_bucket];
                    if b.key_hash == key_hash && (b.len as usize) < MEGA_MAX_BATCH && b.key == key {
                        self.draw_next[b.tail as usize] = draw_idx;
                        b.tail = draw_idx;
                        b.len += 1;
                        return;
                    }
                }
                for idx in span_start..self.buckets.len() {
                    let existing = &mut self.buckets[idx];
                    if existing.key_hash == key_hash
                        && (existing.len as usize) < MEGA_MAX_BATCH
                        && existing.key == key
                    {
                        self.draw_next[existing.tail as usize] = draw_idx;
                        existing.tail = draw_idx;
                        existing.len += 1;
                        self.last_opaque_bucket = idx;
                        return;
                    }
                }
                let new_idx = self.buckets.len();
                self.buckets.push(MegaBucket {
                    key,
                    key_hash,
                    meta: make_meta(),
                    head: draw_idx,
                    tail: draw_idx,
                    len: 1,
                });
                self.last_opaque_bucket = new_idx;
                return;
            }
            let span_start = self.buckets.len();
            self.buckets.push(MegaBucket {
                key,
                key_hash,
                meta: make_meta(),
                head: draw_idx,
                tail: draw_idx,
                len: 1,
            });
            self.trailing = TrailingSegment::OpaqueSpan(span_start);
            self.last_opaque_bucket = span_start;
        } else {
            if self.trailing == TrailingSegment::OrderedRun
                && let Some(bucket) = self.buckets.last_mut()
                && bucket.key == key
                && (bucket.len as usize) < MEGA_MAX_BATCH
            {
                self.draw_next[bucket.tail as usize] = draw_idx;
                bucket.tail = draw_idx;
                bucket.len += 1;
                return;
            }
            self.buckets.push(MegaBucket {
                key,
                key_hash: 0,
                meta: make_meta(),
                head: draw_idx,
                tail: draw_idx,
                len: 1,
            });
            self.trailing = TrailingSegment::OrderedRun;
            self.last_opaque_bucket = self.buckets.len();
        }
    }

    /// Every bucket in deterministic flush order as a contiguous slice.
    #[inline]
    pub(crate) fn buckets(&self) -> &[MegaBucket<K, M>] {
        &self.buckets
    }

    /// Iterates every draw belonging to `bucket` in exact submission order.
    #[inline]
    pub(crate) fn bucket_draws(&self, bucket: &MegaBucket<K, M>) -> BucketDrawIter<'_, D> {
        BucketDrawIter {
            draws: &self.draws,
            next: &self.draw_next,
            cur: bucket.head,
            rem: bucket.len as usize,
        }
    }

    /// Iterates every bucket and its draws in deterministic flush order.
    #[cfg(test)]
    pub(crate) fn for_each_bucket(
        &self,
        mut f: impl FnMut(usize, &MegaBucket<K, M>, BucketDrawIter<'_, D>),
    ) {
        for (idx, bucket) in self.buckets.iter().enumerate() {
            f(idx, bucket, self.bucket_draws(bucket));
        }
    }

    /// Total number of buckets across all segments.
    #[cfg(test)]
    #[inline]
    pub(crate) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
}

/// Byte ceiling for each staging allocation inside one flush wave so no single
/// `HostList::scratch_view` or `HostList::indirect_slot` call exceeds `SCRATCH_CHUNK` (`4 MiB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MegaWaveBudget {
    pub(crate) max_direct_bytes: u64,
    pub(crate) max_indirect_bytes: u64,
    pub(crate) max_gather_payload_bytes: u64,
    pub(crate) max_gather_desc_bytes: u64,
}

impl MegaWaveBudget {
    pub(crate) const DEFAULT: Self = Self {
        max_direct_bytes: MEGA_WAVE_SCRATCH_BUDGET,
        max_indirect_bytes: MEGA_WAVE_SCRATCH_BUDGET,
        max_gather_payload_bytes: MEGA_WAVE_SCRATCH_BUDGET,
        max_gather_desc_bytes: MEGA_WAVE_SCRATCH_BUDGET,
    };
}

/// Staging byte and draw counts demanded by one bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BucketWaveDemand {
    pub(crate) direct_bytes: u64,
    pub(crate) indirect_bytes: u64,
    pub(crate) indirect_draws: usize,
    pub(crate) gather_payload_bytes: u64,
}

impl BucketWaveDemand {
    pub(crate) const PASSTHROUGH: Self = Self {
        direct_bytes: 0,
        indirect_bytes: 0,
        indirect_draws: 0,
        gather_payload_bytes: 0,
    };
}

/// Contiguous bucket slice `[bucket_start..bucket_end)` executed as one gather/pack/draw wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FlushWave {
    pub(crate) bucket_start: usize,
    pub(crate) bucket_end: usize,
    pub(crate) direct_bytes: u64,
    pub(crate) indirect_bytes: u64,
    pub(crate) indirect_draws: usize,
    pub(crate) gather_payload_bytes: u64,
}

/// Partitions buckets into contiguous scratch-bounded waves, writing directly into reusable
/// `waves` and `rel_offsets` buffers so steady-state flushes perform zero heap allocations.
pub(crate) fn plan_flush_waves_into(
    demands: &[BucketWaveDemand],
    budget: MegaWaveBudget,
    waves: &mut Vec<FlushWave>,
    rel_offsets: &mut Vec<u64>,
) {
    waves.clear();
    rel_offsets.clear();
    if demands.is_empty() {
        return;
    }
    rel_offsets.reserve(demands.len());

    let mut wave_start = 0usize;
    let mut cur_direct = 0u64;
    let mut cur_indirect = 0u64;
    let mut cur_ind_draws = 0usize;
    let mut cur_payload = 0u64;

    for (i, d) in demands.iter().enumerate() {
        let next_direct_off = if d.direct_bytes > 0 {
            cur_direct.next_multiple_of(16)
        } else {
            cur_direct
        };
        let next_direct = next_direct_off.saturating_add(d.direct_bytes);

        let next_indirect_off = if d.indirect_bytes > 0 {
            cur_indirect.next_multiple_of(16)
        } else {
            cur_indirect
        };
        let next_indirect = next_indirect_off.saturating_add(d.indirect_bytes);

        let next_ind_draws = cur_ind_draws.saturating_add(d.indirect_draws);
        let next_payload = cur_payload.saturating_add(d.gather_payload_bytes);
        let next_desc = (next_ind_draws as u64).saturating_mul(size_of::<[u32; 4]>() as u64);

        let exceeds = i > wave_start
            && ((d.direct_bytes > 0 && next_direct > budget.max_direct_bytes)
                || (d.indirect_bytes > 0 && next_indirect > budget.max_indirect_bytes)
                || (d.gather_payload_bytes > 0 && next_payload > budget.max_gather_payload_bytes)
                || (d.indirect_draws > 0 && next_desc > budget.max_gather_desc_bytes));

        if exceeds {
            waves.push(FlushWave {
                bucket_start: wave_start,
                bucket_end: i,
                direct_bytes: cur_direct,
                indirect_bytes: cur_indirect,
                indirect_draws: cur_ind_draws,
                gather_payload_bytes: cur_payload,
            });
            wave_start = i;
            cur_direct = d.direct_bytes;
            cur_indirect = d.indirect_bytes;
            cur_ind_draws = d.indirect_draws;
            cur_payload = d.gather_payload_bytes;
            rel_offsets.push(0);
        } else {
            let off = if d.direct_bytes > 0 {
                next_direct_off
            } else if d.indirect_bytes > 0 {
                next_indirect_off
            } else {
                0
            };
            rel_offsets.push(off);
            cur_direct = next_direct;
            cur_indirect = next_indirect;
            cur_ind_draws = next_ind_draws;
            cur_payload = next_payload;
        }
    }

    waves.push(FlushWave {
        bucket_start: wave_start,
        bucket_end: demands.len(),
        direct_bytes: cur_direct,
        indirect_bytes: cur_indirect,
        indirect_draws: cur_ind_draws,
        gather_payload_bytes: cur_payload,
    });
}

#[cfg(test)]
pub(crate) fn plan_flush_waves(
    demands: &[BucketWaveDemand],
    budget: MegaWaveBudget,
) -> (Vec<FlushWave>, Vec<u64>) {
    let mut waves = Vec::new();
    let mut rel_offsets = Vec::new();
    plan_flush_waves_into(demands, budget, &mut waves, &mut rel_offsets);
    (waves, rel_offsets)
}

/// Tracks PSO, RootSignature, `OMSetStencilRef`, and `RSSetDepthBias` across consecutive buckets
/// inside one flush wave so buckets differing ONLY in `stencil_ref` or `dynamic_depth_bias`
/// elide redundant `SetPipelineState` and `SetGraphicsRootSignature` calls while respecting
/// D3D12's reset of dynamic depth bias on every `SetPipelineState`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WaveEmitState {
    pub(crate) last_pso: Option<usize>,
    pub(crate) last_root_sig: Option<usize>,
    pub(crate) last_stencil_ref: Option<u32>,
    pub(crate) last_depth_bias: Option<(u32, u32, u32)>,
}

/// Minimal per-bucket binding diff computed by [`WaveEmitState::advance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BucketBindDiff {
    pub(crate) emit_stencil_ref: Option<u32>,
    pub(crate) emit_depth_bias: Option<(f32, f32, f32)>,
    pub(crate) rebind_pipeline: bool,
    pub(crate) root_changed: bool,
}

impl WaveEmitState {
    #[inline]
    pub(crate) fn advance(
        &mut self,
        pso_raw: usize,
        root_raw: usize,
        stencil_ref: Option<u32>,
        dynamic_depth_bias: Option<(u32, u32, u32)>,
    ) -> BucketBindDiff {
        let emit_stencil_ref = match stencil_ref {
            Some(sr) if self.last_stencil_ref != Some(sr) => {
                self.last_stencil_ref = Some(sr);
                Some(sr)
            }
            _ => None,
        };
        let root_changed = self.last_root_sig != Some(root_raw);
        let rebind_pipeline = self.last_pso != Some(pso_raw) || root_changed;
        let pso_changed = self.last_pso != Some(pso_raw);
        self.last_pso = Some(pso_raw);
        self.last_root_sig = Some(root_raw);
        let decode_bias =
            |(b, c, s): (u32, u32, u32)| (f32::from_bits(b), f32::from_bits(c), f32::from_bits(s));
        let emit_depth_bias = if pso_changed {
            // D3D12 resets dynamic depth bias to (0, 0, 0) on every SetPipelineState.
            self.last_depth_bias = dynamic_depth_bias;
            dynamic_depth_bias.map(decode_bias)
        } else if self.last_depth_bias != dynamic_depth_bias {
            self.last_depth_bias = dynamic_depth_bias;
            Some(dynamic_depth_bias.map_or((0.0, 0.0, 0.0), decode_bias))
        } else {
            None
        };
        BucketBindDiff {
            emit_stencil_ref,
            emit_depth_bias,
            rebind_pipeline,
            root_changed,
        }
    }
}

/// One coalesced `fg_mega_gather.hlsl` compute dispatch batch covering one or more buckets
/// sharing identical `(stride_dwords, arg_kind, src_srv_va, src_base_byte_offset)` whose
/// output bases align by exact `stride_dwords` multiples. Entries live inside reusable flat
/// [`GatherBatchPool`] storage with zero per-batch allocations.
struct GatherDispatchBatch {
    stride_dwords: u32,
    arg_kind: u32,
    dst_base_dwords: u32,
    src_srv_va: u64,
    src_base_byte_offset: u32,
    head: u32,
    tail: u32,
    len: u32,
}

/// Reusable flat storage for [`GatherDispatchBatch`] metadata and intrusive entry chains.
#[derive(Default)]
struct GatherBatchPool {
    batches: Vec<GatherDispatchBatch>,
    entries: Vec<[u32; 4]>,
    next: Vec<u32>,
}

impl GatherBatchPool {
    fn clear(&mut self) {
        self.batches.clear();
        self.entries.clear();
        self.next.clear();
    }

    /// Appends one draw into an existing compatible [`GatherDispatchBatch`] (coalescing multiple
    /// stencil/PSO buckets sharing `(stride, kind, src_buf)` into one wide 64-thread dispatch with
    /// zero inter-dispatch barriers), or opens a new batch when alignment or uniforms differ.
    fn push_entry(&mut self, input: GatherEntryInput) {
        let entry_idx = self.entries.len() as u32;
        if let Some(batch) = self.batches.iter_mut().find(|b| {
            b.stride_dwords == input.stride_dwords
                && b.arg_kind == input.arg_kind
                && b.src_srv_va == input.src_srv_va
                && b.src_base_byte_offset == input.src_base_byte_offset
                && input.dst_base_dwords >= b.dst_base_dwords
                && (input.dst_base_dwords - b.dst_base_dwords).is_multiple_of(input.stride_dwords)
        }) {
            let rec_bias = (input.dst_base_dwords - batch.dst_base_dwords) / input.stride_dwords;
            self.entries.push(pack_gather_desc(
                input.payload_offset_dwords,
                input.payload_dwords,
                input.src_arg_offset_bytes,
                rec_bias + input.draw_i,
            ));
            self.next.push(NO_INDEX);
            self.next[batch.tail as usize] = entry_idx;
            batch.tail = entry_idx;
            batch.len += 1;
            return;
        }
        self.entries.push(pack_gather_desc(
            input.payload_offset_dwords,
            input.payload_dwords,
            input.src_arg_offset_bytes,
            input.draw_i,
        ));
        self.next.push(NO_INDEX);
        self.batches.push(GatherDispatchBatch {
            stride_dwords: input.stride_dwords,
            arg_kind: input.arg_kind,
            dst_base_dwords: input.dst_base_dwords,
            src_srv_va: input.src_srv_va,
            src_base_byte_offset: input.src_base_byte_offset,
            head: entry_idx,
            tail: entry_idx,
            len: 1,
        });
    }

    #[inline]
    fn batch_entries(&self, batch: &GatherDispatchBatch) -> GatherEntryIter<'_> {
        GatherEntryIter {
            entries: &self.entries,
            next: &self.next,
            cur: batch.head,
        }
    }
}

struct GatherEntryIter<'a> {
    entries: &'a [[u32; 4]],
    next: &'a [u32],
    cur: u32,
}

impl Iterator for GatherEntryIter<'_> {
    type Item = [u32; 4];

    #[inline]
    fn next(&mut self) -> Option<[u32; 4]> {
        if self.cur == NO_INDEX {
            return None;
        }
        let idx = self.cur as usize;
        self.cur = self.next[idx];
        Some(self.entries[idx])
    }
}

/// One draw entry appended to a [`GatherDispatchBatch`] inside a single compute burst.
struct GatherEntryInput {
    stride_dwords: u32,
    arg_kind: u32,
    dst_base_dwords: u32,
    src_srv_va: u64,
    src_base_byte_offset: u32,
    payload_offset_dwords: u32,
    payload_dwords: u32,
    src_arg_offset_bytes: u32,
    draw_i: u32,
}

#[inline]
fn same_vb_views(a: &[D3D12_VERTEX_BUFFER_VIEW], b: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.BufferLocation == y.BufferLocation
                && x.SizeInBytes == y.SizeInBytes
                && x.StrideInBytes == y.StrideInBytes
        })
}

#[inline]
fn same_ib_view(a: Option<D3D12_INDEX_BUFFER_VIEW>, b: Option<D3D12_INDEX_BUFFER_VIEW>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            x.BufferLocation == y.BufferLocation
                && x.SizeInBytes == y.SizeInBytes
                && x.Format == y.Format
        }
        _ => false,
    }
}

// -----------------------------------------------------------------------------
// Live Per-List `MegaDrawCollector` & Emission Sink
// -----------------------------------------------------------------------------

/// One bucket-invariant root argument bound ONCE before the bucket's `ExecuteIndirect`
/// (`t252` `SLOT_TABLES` handle, `t253`/`t254`/`t255` root SRVs, `space2` `PromotedTable` handle,
/// or read-only `OneView` root UAV handle).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct InvariantRootArg {
    pub(crate) param: u32,
    /// `crate::pegasus_coalesce::ROOT_ARG_{SRV, CBV, UAV, TABLE}`.
    pub(crate) raw_kind: u8,
    pub(crate) value: u64,
}

impl InvariantRootArg {
    pub(crate) const EMPTY: Self = Self {
        param: 0,
        raw_kind: 0,
        value: 0,
    };
}

/// Exact bucket compatibility key. Two draws collapse into one bucket iff every field matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MegaBucketKey {
    pub(crate) pso_raw: usize,
    pub(crate) root_raw: usize,
    pub(crate) kind: MegaDrawKind,
    pub(crate) source_mode: MegaSourceMode,
    /// `Some(stencil_ref)` when `pipeline.stencil_enable` is true; `None` when stencil is disabled
    /// (allowing stencil-off opaque draws to collapse across `OMSetStencilRef` changes).
    pub(crate) stencil_ref: Option<u32>,
    /// Raw IEEE-754 bit pattern of `(bias, clamp, slope)` when the bucket's pipeline uses
    /// `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`, keeping bias variants in distinct buckets
    /// even when they share one underlying COM `ID3D12PipelineState*`.
    pub(crate) dynamic_depth_bias: Option<(u32, u32, u32)>,
    pub(crate) invariant_count: u8,
    pub(crate) invariants: [InvariantRootArg; MAX_INVARIANT_ARGS],
    /// Hash of bound host VB/IB views (`0` for `DispatchMesh`).
    pub(crate) vb_ib_hash: u64,
}

impl MegaBucketKey {
    #[inline]
    pub(crate) fn invariants_slice(&self) -> &[InvariantRootArg] {
        &self.invariants[..usize::from(self.invariant_count)]
    }
}

/// Static host metadata shared by every draw in one bucket.
pub(crate) struct MegaBucketMeta {
    pub(crate) pipeline: &'static HostPipeline,
    pub(crate) plan: MegaLayoutPlan,
    pub(crate) vb_views: SmallVbViews,
    pub(crate) ib_view: Option<D3D12_INDEX_BUFFER_VIEW>,
}

/// Terminal draw or indirect execution payload for one captured draw.
pub(crate) enum MegaDrawTail {
    DirectDraw {
        vtx: u32,
        inst: u32,
        start_vtx: u32,
        start_inst: u32,
    },
    DirectIndexed {
        idx: u32,
        inst: u32,
        start_idx: u32,
        base_vtx: i32,
        start_inst: u32,
    },
    DirectMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    Indirect {
        buf: ID3D12Resource,
        offset: u64,
        stride: u32,
        kind_u32: u32,
    },
}

impl MegaDrawTail {
    /// Packs direct draw arguments into 3..=5 dwords matching D3D12 indirect argument structs.
    #[inline]
    fn direct_words(&self, out: &mut [u32; 5]) -> usize {
        match *self {
            Self::DirectDraw {
                vtx,
                inst,
                start_vtx,
                start_inst,
            } => {
                out[0] = vtx;
                out[1] = inst;
                out[2] = start_vtx;
                out[3] = start_inst;
                4
            }
            Self::DirectIndexed {
                idx,
                inst,
                start_idx,
                base_vtx,
                start_inst,
            } => {
                out[0] = idx;
                out[1] = inst;
                out[2] = start_idx;
                out[3] = base_vtx as u32;
                out[4] = start_inst;
                5
            }
            Self::DirectMesh { x, y, z } => {
                out[0] = x;
                out[1] = y;
                out[2] = z;
                3
            }
            Self::Indirect { .. } => 0,
        }
    }
}

/// One captured eligible draw awaiting bucketed `MegaIndirect` flush.
pub(crate) struct MegaCapturedDraw {
    pub(crate) payload_offset: u32,
    pub(crate) payload_dwords: u32,
    pub(crate) tail: MegaDrawTail,
}

/// Borrowed per-bucket host binding instructions passed to [`MegaEmitSink::bind_bucket_state`].
pub(crate) struct BucketBindSpec<'a> {
    pub(crate) pipeline: &'static HostPipeline,
    pub(crate) rebind_pipeline: bool,
    pub(crate) invariants: &'a [InvariantRootArg],
    pub(crate) bind_invariants: bool,
    pub(crate) kind: MegaDrawKind,
    pub(crate) vb_views: &'a [D3D12_VERTEX_BUFFER_VIEW],
    pub(crate) bind_vb: bool,
    pub(crate) ib_view: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub(crate) bind_ib: bool,
}

/// Emission sink implemented by `draw::State` so `MegaDrawCollector::flush_into_list` reuses exact
/// `HeldArgs`, `bind_host_objects`, `cardzones`, and `list.coalesce` machinery with zero duplication.
pub(crate) trait MegaEmitSink {
    fn on_compute_gather_dispatched(&mut self);
    fn set_bucket_stencil_ref(&mut self, list: &HostList, reference: u32);
    fn restore_stencil_ref(&mut self, list: &HostList);
    fn set_bucket_depth_bias(&mut self, list: &HostList, bias: f32, clamp: f32, slope: f32);
    fn bind_bucket_state(&mut self, list: &HostList, spec: &BucketBindSpec<'_>);
    fn forget_mutated_root_param(&mut self, param: u32);
    fn set_passthrough_root_arg(&mut self, list: &HostList, arg: MegaRootArg, words: &[u32]);
    fn emit_passthrough_draw(&mut self, list: &HostList, tail: &MegaDrawTail);
}

fn record_flush_telemetry(reason: FlushReason) {
    if reason.is_barrier_class() {
        bump_stat(
            &TELEMETRY.mega_flushes_barrier,
            &CUMULATIVE.mega_flushes_barrier,
            1,
        );
        return;
    }
    bump_stat(
        &TELEMETRY.mega_flushes_state,
        &CUMULATIVE.mega_flushes_state,
        1,
    );
    match reason {
        FlushReason::RenderTarget => {
            TELEMETRY.flush_rt.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::FixedTopology => {
            TELEMETRY.flush_fixed.fetch_add(1, Ordering::Relaxed);
            TELEMETRY.flush_fix_topo.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::FixedViewport => {
            TELEMETRY.flush_fixed.fetch_add(1, Ordering::Relaxed);
            TELEMETRY.flush_fix_vp.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::FixedScissor => {
            TELEMETRY.flush_fixed.fetch_add(1, Ordering::Relaxed);
            TELEMETRY.flush_fix_scis.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::FixedBlend => {
            TELEMETRY.flush_fixed.fetch_add(1, Ordering::Relaxed);
            TELEMETRY.flush_fix_blend.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::FixedStencil => {
            TELEMETRY.flush_fixed.fetch_add(1, Ordering::Relaxed);
            TELEMETRY.flush_fix_sten.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::FixedDepthBounds => {
            TELEMETRY.flush_fixed.fetch_add(1, Ordering::Relaxed);
            TELEMETRY.flush_fix_db.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::HeapChange => {
            TELEMETRY.flush_heap.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::InputBuffer => {
            TELEMETRY.flush_ia.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::ComputeDispatch => {
            TELEMETRY.flush_cs.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::IneligibleDraw => {
            TELEMETRY.flush_ineligible.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::CapacityLimit => {
            TELEMETRY.flush_cap.fetch_add(1, Ordering::Relaxed);
        }
        FlushReason::Barrier | FlushReason::ListClose => {}
    }
}

/// Reusable per-collector flush planning & gather scratch buffers (0 heap allocations in steady state).
#[derive(Default)]
struct MegaFlushScratch {
    exec_plan: Vec<BucketExecPlan>,
    demands: Vec<BucketWaveDemand>,
    waves: Vec<FlushWave>,
    rel_offsets: Vec<u64>,
    gather: GatherBatchPool,
}

/// Per-`draw::State` collector buffering eligible draws across an active render pass.
#[derive(Default)]
pub(crate) struct MegaDrawCollector {
    list_id: u64,
    ia_draws: u32,
    blended_draws: u32,
    scheduler: MegaBatchScheduler<MegaBucketKey, MegaBucketMeta, MegaCapturedDraw>,
    payload_words: Vec<u32>,
    scratch: MegaFlushScratch,
}

impl MegaDrawCollector {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.scheduler.is_empty()
    }

    #[inline]
    pub(crate) fn is_full(&self) -> bool {
        self.scheduler.total_draws() >= MEGA_MAX_PENDING_DRAWS
    }

    #[inline]
    pub(crate) fn has_ia_draws(&self) -> bool {
        self.ia_draws > 0
    }

    #[inline]
    pub(crate) fn has_blended_draws(&self) -> bool {
        self.blended_draws > 0
    }

    /// True iff non-empty and every buffered draw is strictly opaque reorderable (depth-write,
    /// monotonic depth test, no blend, no stencil write, no depth bias, no UAV write), allowing
    /// an interleaved strictly-opaque bypassed draw to execute without flushing this collector.
    #[inline]
    pub(crate) fn is_strictly_opaque_only(&self) -> bool {
        self.blended_draws == 0 && self.scheduler.is_pure_opaque_span()
    }

    #[inline]
    pub(crate) fn list_id(&self) -> u64 {
        self.list_id
    }

    pub(crate) fn clear(&mut self) {
        self.list_id = 0;
        self.ia_draws = 0;
        self.blended_draws = 0;
        self.scheduler.clear();
        self.payload_words.clear();
    }

    /// Appends one captured draw and returns `true` when the collector reached capacity and
    /// should be flushed promptly by the caller.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_draw(
        &mut self,
        list_id: u64,
        key: MegaBucketKey,
        pipeline: &'static HostPipeline,
        plan: MegaLayoutPlan,
        vb_views: SmallVbViews,
        ib_view: Option<D3D12_INDEX_BUFFER_VIEW>,
        prefix_words: &[u32],
        tail: MegaDrawTail,
    ) -> bool {
        if self.scheduler.is_empty() {
            self.list_id = list_id;
        }
        let payload_offset = self.payload_words.len() as u32;
        self.payload_words.extend_from_slice(prefix_words);
        let draw = MegaCapturedDraw {
            payload_offset,
            payload_dwords: prefix_words.len() as u32,
            tail,
        };
        if key.kind.uses_ia() {
            self.ia_draws = self.ia_draws.saturating_add(1);
        }
        if pipeline.any_blend_enable {
            self.blended_draws = self.blended_draws.saturating_add(1);
        }
        let opaque = pipeline.is_strictly_opaque_reorderable();
        self.scheduler.push(
            key,
            opaque,
            || MegaBucketMeta {
                pipeline,
                plan,
                vb_views,
                ib_view,
            },
            draw,
        );
        bump_stat(&TELEMETRY.mega_draws_in, &CUMULATIVE.mega_draws_in, 1);
        self.is_full()
    }

    /// Flushes every buffered draw onto `list` in scratch-bounded waves (typically ONE single wave
    /// covering an entire GBuffer pass across all deferred `OMSetStencilRef` calls):
    /// 1. Ahead of graphics draws: ONE single coalesced `fg_mega_gather.hlsl` compute burst for
    ///    all collapsed GPU-indirect buckets in the wave + ONE post-gather scoped buffer barrier.
    /// 2. Direct-CPU collapsed buckets packed into one `HostList::scratch_view` + all pure
    ///    graphics buckets emitted back-to-back in exact segment order with minimal state deltas
    ///    (`OMSetStencilRef` / `SetPipelineState` / `SetGraphicsRootSignature` deduplicated).
    /// 3. Restores the latest logical `OMSetStencilRef` once at the end of the flush.
    pub(crate) fn flush_into_list(
        &mut self,
        list: &HostList,
        reason: FlushReason,
        sink: &mut impl MegaEmitSink,
    ) {
        if self.scheduler.is_empty() {
            return;
        }
        record_flush_telemetry(reason);
        maybe_trim_tls_sig_cache();

        let Self {
            scheduler,
            payload_words,
            scratch,
            ..
        } = self;

        let buckets = scheduler.buckets();
        let gather_available = gather_pipeline().is_some();
        scratch.exec_plan.clear();
        scratch.demands.clear();
        scratch.exec_plan.reserve(buckets.len());
        scratch.demands.reserve(buckets.len());

        for bucket in buckets {
            let count = bucket.len();
            if count < MEGA_MIN_BATCH
                || (bucket.key.source_mode == MegaSourceMode::GpuIndirect && !gather_available)
            {
                scratch.exec_plan.push(BucketExecPlan::Passthrough);
                scratch.demands.push(BucketWaveDemand::PASSTHROUGH);
                continue;
            }
            if !ensure_mega_signature_cached(bucket.meta.pipeline, &bucket.meta.plan) {
                scratch.exec_plan.push(BucketExecPlan::Passthrough);
                scratch.demands.push(BucketWaveDemand::PASSTHROUGH);
                continue;
            }
            let bytes = u64::from(bucket.meta.plan.byte_stride) * (count as u64);
            match bucket.key.source_mode {
                MegaSourceMode::DirectCpu => {
                    scratch
                        .exec_plan
                        .push(BucketExecPlan::DirectMega { rel_offset: 0 });
                    scratch.demands.push(BucketWaveDemand {
                        direct_bytes: bytes,
                        indirect_bytes: 0,
                        indirect_draws: 0,
                        gather_payload_bytes: 0,
                    });
                }
                MegaSourceMode::GpuIndirect => {
                    let gather_payload_bytes = scheduler
                        .bucket_draws(bucket)
                        .map(|d| u64::from(d.payload_dwords) * 4)
                        .sum::<u64>();
                    scratch
                        .exec_plan
                        .push(BucketExecPlan::IndirectMega { rel_offset: 0 });
                    scratch.demands.push(BucketWaveDemand {
                        direct_bytes: 0,
                        indirect_bytes: bytes,
                        indirect_draws: count,
                        gather_payload_bytes,
                    });
                }
            }
        }

        plan_flush_waves_into(
            &scratch.demands,
            MegaWaveBudget::DEFAULT,
            &mut scratch.waves,
            &mut scratch.rel_offsets,
        );
        for (plan, &rel_off) in scratch.exec_plan.iter_mut().zip(&scratch.rel_offsets) {
            match plan {
                BucketExecPlan::DirectMega { rel_offset }
                | BucketExecPlan::IndirectMega { rel_offset } => *rel_offset = rel_off,
                BucketExecPlan::Passthrough => {}
            }
        }

        let min_gpu_gather = opt_fg_mega_indirect_gpu_min();
        for wave_idx in 0..scratch.waves.len() {
            let wave = &scratch.waves[wave_idx];
            let range = wave.bucket_start..wave.bucket_end;
            let wave_direct_bytes = wave.direct_bytes;
            let wave_indirect_bytes = wave.indirect_bytes;
            let wave_indirect_draws = wave.indirect_draws;
            let wave_gather_payload_bytes = wave.gather_payload_bytes;

            // -----------------------------------------------------------------
            // Phase 1: Single Batched `fg_mega_gather.hlsl` Burst for This Wave
            // -----------------------------------------------------------------
            let mut indirect_out_buf: Option<(ID3D12Resource, u64)> = None;
            if wave_indirect_bytes > 0
                && wave_indirect_draws >= min_gpu_gather
                && let Some(gather) = gather_pipeline()
            {
                if let Some((out_buf, out_base)) = run_gpu_gather_phase(
                    scheduler,
                    payload_words,
                    &mut scratch.gather,
                    list,
                    gather,
                    &buckets[range.clone()],
                    &scratch.exec_plan[range.clone()],
                    wave_indirect_bytes,
                    wave_indirect_draws,
                    wave_gather_payload_bytes,
                ) {
                    indirect_out_buf = Some((out_buf, out_base));
                    sink.on_compute_gather_dispatched();
                } else {
                    // Allocation failure: gracefully downgrade indirect buckets to passthrough.
                    for plan in &mut scratch.exec_plan[range.clone()] {
                        if matches!(plan, BucketExecPlan::IndirectMega { .. }) {
                            *plan = BucketExecPlan::Passthrough;
                        }
                    }
                }
            } else if wave_indirect_bytes > 0 {
                for plan in &mut scratch.exec_plan[range.clone()] {
                    if matches!(plan, BucketExecPlan::IndirectMega { .. }) {
                        *plan = BucketExecPlan::Passthrough;
                    }
                }
            }

            // -----------------------------------------------------------------
            // Phase 2A: Pack Collapsed Direct-CPU Buckets Into One Scratch Slice
            // -----------------------------------------------------------------
            let mut direct_out_buf: Option<(ID3D12Resource, u64)> = None;
            if wave_direct_bytes > 0 {
                if let Some((lent_buf, scratch_off, _gpu_va, cpu_ptr)) =
                    list.scratch_view(wave_direct_bytes)
                {
                    let owned_buf = lent_buf.to_owned();
                    let mut tail_words = [0u32; 5];
                    for b_idx in range.clone() {
                        let BucketExecPlan::DirectMega { rel_offset } = scratch.exec_plan[b_idx]
                        else {
                            continue;
                        };
                        let bucket = &buckets[b_idx];
                        let plan = &bucket.meta.plan;
                        let stride_dw = plan.stride_dwords as usize;
                        // SAFETY: `scratch_view` allocated at least `wave_direct_bytes` starting at
                        // `cpu_ptr` (256-byte aligned), and `rel_offset` is 16-byte aligned.
                        let dst_base = unsafe { cpu_ptr.add(rel_offset as usize).cast::<u32>() };
                        for (draw_i, draw) in scheduler.bucket_draws(bucket).enumerate() {
                            let p_start = draw.payload_offset as usize;
                            let p_end = p_start + draw.payload_dwords as usize;
                            let prefix = &payload_words[p_start..p_end];
                            let t_len = draw.tail.direct_words(&mut tail_words);
                            // SAFETY: disjoint slice of `stride_dw` u32s inside the allocated scratch.
                            let dst_rec = unsafe {
                                std::slice::from_raw_parts_mut(
                                    dst_base.add(draw_i * stride_dw),
                                    stride_dw,
                                )
                            };
                            plan.pack_direct_record_into(prefix, &tail_words[..t_len], dst_rec);
                        }
                    }
                    if crate::bar_memory::direct_feed().is_active() {
                        crate::bar_memory::flush_wc();
                    }
                    direct_out_buf = Some((owned_buf, scratch_off));
                } else {
                    for plan in &mut scratch.exec_plan[range.clone()] {
                        if matches!(plan, BucketExecPlan::DirectMega { .. }) {
                            *plan = BucketExecPlan::Passthrough;
                        }
                    }
                }
            }

            // -----------------------------------------------------------------
            // Phase 2B: Emit Pure Graphics Buckets Back-to-Back (Zero CS Switches)
            // -----------------------------------------------------------------
            let mut emit_state = WaveEmitState::default();
            let mut prev_invariants: Option<&[InvariantRootArg]> = None;
            let mut last_vb_views: Option<&[D3D12_VERTEX_BUFFER_VIEW]> = None;
            let mut last_ib_view: Option<D3D12_INDEX_BUFFER_VIEW> = None;

            for b_idx in range {
                let bucket = &buckets[b_idx];
                let diff = emit_state.advance(
                    bucket.key.pso_raw,
                    bucket.key.root_raw,
                    bucket.key.stencil_ref,
                    bucket.key.dynamic_depth_bias,
                );
                if let Some(sr) = diff.emit_stencil_ref {
                    sink.set_bucket_stencil_ref(list, sr);
                }
                let inv = bucket.key.invariants_slice();
                let bind_invariants = diff.root_changed || prev_invariants != Some(inv);
                prev_invariants = Some(inv);

                let (bind_vb, bind_ib) = if bucket.key.kind.uses_ia() {
                    let vbs = bucket.meta.vb_views.as_slice();
                    let need_vb = !vbs.is_empty()
                        && last_vb_views.is_none_or(|prev| !same_vb_views(prev, vbs));
                    if need_vb {
                        last_vb_views = Some(vbs);
                    }
                    let ib = bucket.meta.ib_view;
                    let need_ib = ib.is_some()
                        && last_ib_view.is_none_or(|prev| !same_ib_view(Some(prev), ib));
                    if need_ib {
                        last_ib_view = ib;
                    }
                    (need_vb, need_ib)
                } else {
                    (false, false)
                };

                sink.bind_bucket_state(
                    list,
                    &BucketBindSpec {
                        pipeline: bucket.meta.pipeline,
                        rebind_pipeline: diff.rebind_pipeline,
                        invariants: inv,
                        bind_invariants,
                        kind: bucket.key.kind,
                        vb_views: bucket.meta.vb_views.as_slice(),
                        bind_vb,
                        ib_view: bucket.meta.ib_view,
                        bind_ib,
                    },
                );
                if let Some((bias, clamp, slope)) = diff.emit_depth_bias {
                    sink.set_bucket_depth_bias(list, bias, clamp, slope);
                }

                match scratch.exec_plan[b_idx] {
                    BucketExecPlan::DirectMega { rel_offset } => {
                        if let Some((ref buf, base_off)) = direct_out_buf
                            && with_mega_signature(bucket.meta.pipeline, &bucket.meta.plan, |sig| {
                                let count = bucket.len() as u32;
                                emit_execute_indirect_graphics(
                                    list,
                                    sig,
                                    count,
                                    buf,
                                    base_off + rel_offset,
                                );
                                count
                            })
                            .is_some()
                        {
                            let count = bucket.len() as u32;
                            if crate::diag_snapshot::is_recording() {
                                crate::cardzones::set_current_forensic_meta(list, |m| {
                                    m.kind = crate::diag_snapshot::passes::PassKind::IndirectDraw;
                                    m.draw_count = m.draw_count.saturating_add(count);
                                });
                            }
                            for &arg in bucket.meta.plan.root_args() {
                                sink.forget_mutated_root_param(arg.root_param());
                            }
                            bump_stat(&TELEMETRY.mega_batches_out, &CUMULATIVE.mega_batches_out, 1);
                            bump_stat(
                                &TELEMETRY.mega_draws_collapsed,
                                &CUMULATIVE.mega_draws_collapsed,
                                u64::from(count),
                            );
                            bump_stat(
                                &TELEMETRY.mega_direct_collapsed,
                                &CUMULATIVE.mega_direct_collapsed,
                                u64::from(count),
                            );
                            continue;
                        }
                    }
                    BucketExecPlan::IndirectMega { rel_offset } => {
                        if let Some((ref buf, base_off)) = indirect_out_buf
                            && with_mega_signature(bucket.meta.pipeline, &bucket.meta.plan, |sig| {
                                let count = bucket.len() as u32;
                                emit_execute_indirect_graphics(
                                    list,
                                    sig,
                                    count,
                                    buf,
                                    base_off + rel_offset,
                                );
                                count
                            })
                            .is_some()
                        {
                            let count = bucket.len() as u32;
                            if crate::diag_snapshot::is_recording() {
                                crate::cardzones::set_current_forensic_meta(list, |m| {
                                    m.kind = crate::diag_snapshot::passes::PassKind::IndirectDraw;
                                    m.draw_count = m.draw_count.saturating_add(count);
                                });
                            }
                            for &arg in bucket.meta.plan.root_args() {
                                sink.forget_mutated_root_param(arg.root_param());
                            }
                            bump_stat(&TELEMETRY.mega_batches_out, &CUMULATIVE.mega_batches_out, 1);
                            bump_stat(
                                &TELEMETRY.mega_draws_collapsed,
                                &CUMULATIVE.mega_draws_collapsed,
                                u64::from(count),
                            );
                            bump_stat(
                                &TELEMETRY.mega_indirect_collapsed,
                                &CUMULATIVE.mega_indirect_collapsed,
                                u64::from(count),
                            );
                            continue;
                        }
                    }
                    BucketExecPlan::Passthrough => {}
                }

                // Passthrough (< 3 draws or signature/scratch fallback): emit each draw directly.
                let root_args = bucket.meta.plan.root_args();
                for draw in scheduler.bucket_draws(bucket) {
                    let mut cursor = draw.payload_offset as usize;
                    for &arg in root_args {
                        let dw = arg.dwords() as usize;
                        let words = &payload_words[cursor..cursor + dw];
                        sink.set_passthrough_root_arg(list, arg, words);
                        cursor += dw;
                    }
                    sink.emit_passthrough_draw(list, &draw.tail);
                }
            }
        }

        sink.restore_stencil_ref(list);
        self.clear();
    }
}

/// Runs ONE single batched `fg_mega_gather.hlsl` compute burst for all collapsed GPU-indirect
/// buckets in a wave, returning `(dst_mega_args_buf, aligned_base_offset)` on success.
#[allow(clippy::too_many_arguments)]
fn run_gpu_gather_phase(
    scheduler: &MegaBatchScheduler<MegaBucketKey, MegaBucketMeta, MegaCapturedDraw>,
    payload_words: &[u32],
    gather_pool: &mut GatherBatchPool,
    list: &HostList,
    gather: &MegaGatherPipeline,
    wave_buckets: &[MegaBucket<MegaBucketKey, MegaBucketMeta>],
    wave_plan: &[BucketExecPlan],
    wave_indirect_bytes: u64,
    wave_indirect_draws: usize,
    wave_gather_payload_bytes: u64,
) -> Option<(ID3D12Resource, u64)> {
    // Reserve 16 extra bytes so `aligned_out_off` is guaranteed 16-byte aligned regardless of
    // prior `indirect_slot` callers (`bound_split` / legacy gather).
    let (out_buf, raw_out_off) = list.indirect_slot(wave_indirect_bytes.checked_add(16)?)?;
    let aligned_out_off = raw_out_off.next_multiple_of(16);
    // SAFETY: `out_buf` is a live device-local UAV buffer owned by `HostList`.
    let out_gpu_va = unsafe { out_buf.GetGPUVirtualAddress() }.checked_add(aligned_out_off)?;

    let payload_bytes = wave_gather_payload_bytes.max(4);
    let desc_bytes = ((wave_indirect_draws.max(1)) as u64) * (size_of::<[u32; 4]>() as u64);

    let (_payload_lent, _payload_off, payload_gpu_va, payload_cpu) =
        list.scratch_view(payload_bytes)?;
    let (_desc_lent, _desc_off, desc_gpu_va, desc_cpu) = list.scratch_view(desc_bytes)?;

    // Pack ONLY this wave's collapsed GPU-indirect prefixes sequentially into upload/ReBAR
    // scratch while coalescing compatible `(stride, kind, src_buf)` buckets into wide
    // 64-thread compute dispatches with zero inter-dispatch barriers.
    gather_pool.clear();
    let mut wave_payload_cursor_dw = 0u32;
    let mut any_invalid = false;

    for (bucket, &plan_entry) in wave_buckets.iter().zip(wave_plan) {
        let BucketExecPlan::IndirectMega { rel_offset } = plan_entry else {
            continue;
        };
        let Ok(dst_base_dwords) = u32::try_from(rel_offset / 4) else {
            any_invalid = true;
            break;
        };
        let stride_dwords = bucket.meta.plan.stride_dwords;
        let arg_kind = bucket.key.kind.d3d_kind_u32();
        let tail_bytes = u64::from(bucket.meta.plan.tail_dwords) * 4;

        for (draw_i, draw) in scheduler.bucket_draws(bucket).enumerate() {
            let MegaDrawTail::Indirect { buf, offset, .. } = &draw.tail else {
                any_invalid = true;
                break;
            };
            // SAFETY: `buf` is a live D3D12 resource kept alive by `draw.tail`.
            let base_va = unsafe { buf.GetGPUVirtualAddress() };
            let Some((srv_va, rel_byte)) = window_gpu_va(base_va, *offset, tail_bytes) else {
                any_invalid = true;
                break;
            };
            let p_len_dw = draw.payload_dwords;
            let wave_payload_off = wave_payload_cursor_dw;
            if p_len_dw > 0 {
                let p_start = draw.payload_offset as usize;
                let p_end = p_start + p_len_dw as usize;
                let p_bytes = (p_len_dw as usize) * 4;
                let dst_byte_off = (wave_payload_cursor_dw as usize) * 4;
                debug_assert!((dst_byte_off + p_bytes) as u64 <= payload_bytes);
                // SAFETY: `scratch_view` reserved `payload_bytes >= wave_gather_payload_bytes`;
                // each draw copies a disjoint sequential prefix slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        payload_words[p_start..p_end].as_ptr().cast::<u8>(),
                        payload_cpu.add(dst_byte_off),
                        p_bytes,
                    );
                }
                wave_payload_cursor_dw = wave_payload_cursor_dw.saturating_add(p_len_dw);
            }
            gather_pool.push_entry(GatherEntryInput {
                stride_dwords,
                arg_kind,
                dst_base_dwords,
                src_srv_va: srv_va,
                src_base_byte_offset: 0,
                payload_offset_dwords: wave_payload_off,
                payload_dwords: p_len_dw,
                src_arg_offset_bytes: rel_byte,
                draw_i: draw_i as u32,
            });
        }
        if any_invalid {
            break;
        }
    }

    let total_descs = gather_pool.entries.len();
    if any_invalid || gather_pool.batches.is_empty() || total_descs != wave_indirect_draws {
        return None;
    }

    // Write packed 16-byte draw descriptors sequentially per coalesced dispatch batch.
    let mut written_descs = 0usize;
    let desc_dst = desc_cpu.cast::<[u32; 4]>();
    for batch in &gather_pool.batches {
        for desc in gather_pool.batch_entries(batch) {
            // SAFETY: `scratch_view` reserved `desc_bytes >= total_descs * 16` at 256B alignment.
            unsafe {
                std::ptr::write(desc_dst.add(written_descs), desc);
            }
            written_descs += 1;
        }
    }
    if crate::bar_memory::direct_feed().is_active() {
        crate::bar_memory::flush_wc();
    }

    // 1. Pre-gather ordering is ALREADY guaranteed by `crate::barriers::title::widen()`,
    //    which widens every title `EXECUTE_INDIRECT / INDIRECT_ARGUMENT` barrier (both
    //    scoped buffer and global) to include `COMPUTE_SHADING / SHADER_RESOURCE` —
    //    identical to `crate::indirect.rs`.
    //
    // 2. Bind gather compute root signature, PSO, `t1` (`payload_dwords`), `u0` (`dst_mega_args`) ONCE.
    if crate::diag_snapshot::is_recording() {
        crate::cardzones::own(list, "framegraph: mega_gather");
    }
    emit_compute_root_sig(list, &gather.root);
    emit_pipeline_state(list, &gather.pso);
    emit_compute_srv(list, gather_slot::PAYLOAD_T1, payload_gpu_va);
    emit_compute_uav(list, gather_slot::DST_MEGA_U0, out_gpu_va);

    // 3. Dispatch every coalesced `(stride, kind, src_buf)` batch with ZERO inter-dispatch barriers.
    let mut desc_cursor = 0u32;
    let mut last_src_va: Option<u64> = None;
    for batch in &gather_pool.batches {
        let draw_count = batch.len;
        let desc_va = desc_gpu_va + u64::from(desc_cursor) * (size_of::<[u32; 4]>() as u64);
        let params: [u32; 6] = [
            draw_count,
            batch.stride_dwords,
            batch.arg_kind,
            MAX_MESH_GROUPS,
            batch.dst_base_dwords,
            batch.src_base_byte_offset,
        ];
        emit_compute_constants(list, gather_slot::PARAMS_B0, &params);
        emit_compute_srv(list, gather_slot::DRAW_DESCS_T0, desc_va);
        if last_src_va != Some(batch.src_srv_va) {
            emit_compute_srv(list, gather_slot::SRC_INDIRECT_T2, batch.src_srv_va);
            last_src_va = Some(batch.src_srv_va);
        }
        let groups_x = draw_count.div_ceil(GATHER_GROUP_SIZE);
        emit_compute_dispatch(list, groups_x);
        if crate::diag_snapshot::is_recording() {
            crate::cardzones::set_current_forensic_meta(list, |m| {
                m.kind = crate::diag_snapshot::passes::PassKind::Layer;
                m.dispatch_count = m.dispatch_count.saturating_add(1);
            });
        }
        desc_cursor += draw_count;
    }
    bump_stat(
        &TELEMETRY.mega_gather_dispatches,
        &CUMULATIVE.mega_gather_dispatches,
        gather_pool.batches.len() as u64,
    );
    bump_stat(
        &TELEMETRY.mega_gather_bursts,
        &CUMULATIVE.mega_gather_bursts,
        1,
    );

    // 4. Single post-gather scoped `D3D12_BUFFER_BARRIER` on `out_buf`:
    //    `COMPUTE_SHADING / UNORDERED_ACCESS` -> `EXECUTE_INDIRECT / INDIRECT_ARGUMENT`.
    emit_scoped_buffer_barriers(
        list,
        &[(
            &out_buf,
            [sync::COMPUTE_SHADING, sync::EXECUTE_INDIRECT],
            [access::UNORDERED_ACCESS, access::INDIRECT_ARGUMENT],
        )],
    );

    Some((out_buf, aligned_out_off))
}

#[derive(Clone, Copy)]
enum BucketExecPlan {
    Passthrough,
    DirectMega { rel_offset: u64 },
    IndirectMega { rel_offset: u64 },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::host::PipelineDrawMeta;
    use pegasus_framegraph::hazard::{BufferBarrierDesc, is_valid_buffer_barrier};

    #[test]
    fn toggle_defaults_on_and_obeys_framegraph_master_kill_switch() {
        assert!(evaluate_mega_toggle(true, None));
        assert!(evaluate_mega_toggle(true, Some(OsStr::new(""))));
        assert!(evaluate_mega_toggle(true, Some(OsStr::new("1"))));
        assert!(evaluate_mega_toggle(true, Some(OsStr::new("on"))));
        assert!(!evaluate_mega_toggle(true, Some(OsStr::new("0"))));
        assert!(!evaluate_mega_toggle(true, Some(OsStr::new("off"))));
        assert!(!evaluate_mega_toggle(true, Some(OsStr::new("FALSE"))));
        assert!(!evaluate_mega_toggle(true, Some(OsStr::new(" 0 \r\n"))));

        // Master PEGASUS_FRAMEGRAPH=0 force-disables even when explicitly set to 1.
        assert!(!evaluate_mega_toggle(false, None));
        assert!(!evaluate_mega_toggle(false, Some(OsStr::new("1"))));
        assert!(!evaluate_mega_toggle(false, Some(OsStr::new("on"))));

        // Inline GPU-indirect gather defaults OFF (opt-in `=1`) and obeys master kill-switch.
        assert!(!evaluate_mega_gpu_toggle(true, None));
        assert!(!evaluate_mega_gpu_toggle(true, Some(OsStr::new("0"))));
        assert!(evaluate_mega_gpu_toggle(true, Some(OsStr::new("1"))));
        assert!(evaluate_mega_gpu_toggle(true, Some(OsStr::new("on"))));
        assert!(evaluate_mega_gpu_toggle(true, Some(OsStr::new("TRUE"))));
        assert!(!evaluate_mega_gpu_toggle(false, Some(OsStr::new("1"))));
    }

    #[test]
    fn command_signature_layout_constant_plus_dispatch_mesh_exact_stride() {
        // MS b0 = 8 dwords (param 0), PS b0 = 6 dwords (param 3), terminal DISPATCH_MESH (12 B).
        // No 8-byte GPU VAs => exact 4-byte packed stride = (8 + 6) * 4 + 12 = 68 B (17 DW).
        let plan =
            MegaLayoutPlan::from_parts(MegaDrawKind::DispatchMesh, &[], &[], &[(0, 8), (3, 6)])
                .expect("valid mesh layout");
        assert!(!plan.has_gpu_va());
        assert_eq!(plan.prefix_dwords, 14);
        assert_eq!(plan.tail_dwords, 3);
        assert_eq!(plan.byte_stride, 68);
        assert_eq!(plan.stride_dwords, 17);
        assert_eq!(plan.arg_byte_offsets(), vec![(0, 32), (32, 24), (56, 12)]);

        let descs = plan.build_d3d12_arg_descs();
        assert_eq!(descs.len(), 3);
        assert_eq!(descs[0].Type, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT);
        assert_eq!(descs[1].Type, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT);
        assert_eq!(descs[2].Type, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH);
        // SAFETY: union fields match discriminant `Type` checked above.
        unsafe {
            assert_eq!(descs[0].Anonymous.Constant.RootParameterIndex, 0);
            assert_eq!(descs[0].Anonymous.Constant.DestOffsetIn32BitValues, 0);
            assert_eq!(descs[0].Anonymous.Constant.Num32BitValuesToSet, 8);
            assert_eq!(descs[1].Anonymous.Constant.RootParameterIndex, 3);
            assert_eq!(descs[1].Anonymous.Constant.DestOffsetIn32BitValues, 0);
            assert_eq!(descs[1].Anonymous.Constant.Num32BitValuesToSet, 6);
        }
    }

    #[test]
    fn command_signature_layout_cbv_srv_constant_plus_draw_indexed_enforces_increasing_root_params()
    {
        // Input in arbitrary order: CBVs (params 1, 5), SRV (param 2), b0 constants (0: 7 DW, 4: 4 DW).
        // D3D12 #743 requires strictly increasing RootParameterIndex:
        //   param 0: CONSTANT (7 DW = 28 B, off 0)
        //   param 1: CBV      (2 DW =  8 B, off 28)
        //   param 2: SRV      (2 DW =  8 B, off 36)
        //   param 4: CONSTANT (4 DW = 16 B, off 44)
        //   param 5: CBV      (2 DW =  8 B, off 60)
        //   tail:    DRAW_INDEXED (5 DW = 20 B, off 68)
        // Total = 88 B (22 DW).
        let plan_even =
            MegaLayoutPlan::from_parts(MegaDrawKind::DrawIndexed, &[1, 5], &[2], &[(0, 7), (4, 4)])
                .expect("valid indexed layout");
        assert!(plan_even.has_gpu_va());
        assert_eq!(plan_even.prefix_dwords, 17);
        assert_eq!(plan_even.tail_dwords, 5);
        assert_eq!(plan_even.byte_stride, 88);
        assert_eq!(plan_even.stride_dwords, 22);
        let params: Vec<u32> = plan_even
            .root_args()
            .iter()
            .map(|a| a.root_param())
            .collect();
        assert_eq!(params, vec![0, 1, 2, 4, 5]);
        assert!(
            params.windows(2).all(|w| w[0] < w[1]),
            "D3D12 #743 requires strictly increasing RootParameterIndex"
        );
        assert_eq!(
            plan_even.arg_byte_offsets(),
            vec![(0, 28), (28, 8), (36, 8), (44, 16), (60, 8), (68, 20)]
        );
        assert_eq!(plan_even.slot_for_param(0), Some((0, 0)));
        assert_eq!(plan_even.slot_for_param(1), Some((1, 7)));
        assert_eq!(plan_even.slot_for_param(2), Some((2, 9)));
        assert_eq!(plan_even.slot_for_param(4), Some((3, 11)));
        assert_eq!(plan_even.slot_for_param(5), Some((4, 15)));

        // Verify D3D12_INDIRECT_ARGUMENT_DESC order matches strictly increasing RootParameterIndex.
        let descs = plan_even.build_d3d12_arg_descs();
        assert_eq!(descs.len(), 6);
        assert_eq!(descs[0].Type, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT);
        assert_eq!(
            descs[1].Type,
            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW
        );
        assert_eq!(
            descs[2].Type,
            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
        );
        assert_eq!(descs[3].Type, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT);
        assert_eq!(
            descs[4].Type,
            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW
        );
        assert_eq!(descs[5].Type, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED);

        // With 1 CONSTANT (param 0, 2 DW = 8 B) + 1 CBV (param 1, 8 B) + DRAW_INDEXED (20 B) = 36 B
        // -> rounds up to 40 B (10 DW) with trailing zero pad dword.
        let plan_padded =
            MegaLayoutPlan::from_parts(MegaDrawKind::DrawIndexed, &[1], &[], &[(0, 2)])
                .expect("padded indexed layout");
        assert_eq!(plan_padded.prefix_dwords, 4);
        assert_eq!(plan_padded.tail_dwords, 5);
        assert_eq!(plan_padded.byte_stride, 40);
        assert_eq!(plan_padded.stride_dwords, 10);
        assert_eq!(plan_padded.slot_for_param(0), Some((0, 0)));
        assert_eq!(plan_padded.slot_for_param(1), Some((1, 2)));

        // Verify direct packing fills exact prefix + tail + trailing zero pad dword.
        let mut packed = [0xDEAD_BEEFu32; 10];
        let prefix = [0xAAAA_BBBB, 0xCCCC_DDDD, 0x1111_2222, 0x0000_0001];
        let tail = [36, 1, 0, (-4i32) as u32, 0];
        plan_padded.pack_direct_record_into(&prefix, &tail, &mut packed);
        assert_eq!(&packed[0..4], &prefix);
        assert_eq!(&packed[4..9], &tail);
        assert_eq!(packed[9], 0, "alignment pad dword must be zeroed");

        // Reject duplicate root parameter index (forbidden by D3D12).
        assert!(
            MegaLayoutPlan::from_parts(MegaDrawKind::Draw, &[2], &[2], &[(0, 4)]).is_none(),
            "duplicate RootParameterIndex across CBV and SRV must be rejected"
        );
        assert!(
            MegaLayoutPlan::from_parts(MegaDrawKind::Draw, &[1], &[], &[(1, 4)]).is_none(),
            "duplicate RootParameterIndex across CBV and CONSTANT must be rejected"
        );
    }

    #[test]
    fn opaque_bucketing_reorders_interleaved_psos_while_translucent_never_reorders() {
        // Key: (pso_id, t252_chunk_id)
        let mut sched: MegaBatchScheduler<(u32, u32), (), u32> = MegaBatchScheduler::default();

        // 1. Interleaved strictly opaque draws: A, B, A, B, A, B => 2 buckets: [A(0,2,4)], [B(1,3,5)].
        for (draw_id, pso) in [(0, 10), (1, 20), (2, 10), (3, 20), (4, 10), (5, 20)] {
            sched.push((pso, 1), true, || (), draw_id);
        }
        let mut opaque_out = Vec::new();
        sched.for_each_bucket(|_, b, draws| {
            opaque_out.push((b.key, draws.copied().collect::<Vec<_>>()));
        });
        assert_eq!(
            opaque_out,
            vec![((10, 1), vec![0, 2, 4]), ((20, 1), vec![1, 3, 5])]
        );

        // 2. Translucent interleaved draws: A, B, A MUST NEVER reorder to A, A, B!
        sched.clear();
        sched.push((100, 1), false, || (), 0);
        sched.push((200, 1), false, || (), 1);
        sched.push((100, 1), false, || (), 2);
        let mut trans_out = Vec::new();
        sched.for_each_bucket(|_, b, draws| {
            trans_out.push((b.key, draws.copied().collect::<Vec<_>>()));
        });
        assert_eq!(
            trans_out,
            vec![
                ((100, 1), vec![0]),
                ((200, 1), vec![1]),
                ((100, 1), vec![2]),
            ]
        );

        // 3. Adjacent identical translucent draws collapse cleanly in exact submission order.
        sched.clear();
        for draw_id in 0..4u32 {
            sched.push((100, 1), false, || (), draw_id);
        }
        sched.push((200, 1), false, || (), 4);
        let mut adj_out = Vec::new();
        sched.for_each_bucket(|_, b, draws| {
            adj_out.push((b.key, draws.copied().collect::<Vec<_>>()));
        });
        assert_eq!(
            adj_out,
            vec![((100, 1), vec![0, 1, 2, 3]), ((200, 1), vec![4])]
        );

        // 4. Opaque draw arriving AFTER a translucent draw must NEVER jump ahead of translucent!
        sched.clear();
        sched.push((10, 1), true, || (), 0); // Opaque A
        sched.push((20, 1), true, || (), 1); // Opaque B
        sched.push((99, 1), false, || (), 2); // Translucent T
        sched.push((10, 1), true, || (), 3); // Opaque A after T
        let mut mixed_out = Vec::new();
        sched.for_each_bucket(|_, b, draws| {
            mixed_out.push((b.key, draws.copied().collect::<Vec<_>>()));
        });
        assert_eq!(
            mixed_out,
            vec![
                ((10, 1), vec![0]),
                ((20, 1), vec![1]),
                ((99, 1), vec![2]),
                ((10, 1), vec![3]),
            ]
        );
    }

    #[test]
    fn chunk_rollover_splits_buckets_and_threshold_below_3_stays_passthrough() {
        let mut sched: MegaBatchScheduler<(u32, u64), (), u32> = MegaBatchScheduler::default();
        // 4 draws on t252 chunk 0x1000, then 2 draws after scratch chunk rollover to 0x2000.
        for id in 0..4u32 {
            sched.push((1, 0x1000), true, || (), id);
        }
        for id in 4..6u32 {
            sched.push((1, 0x2000), true, || (), id);
        }
        let mut collapsed = Vec::new();
        let mut passthrough = Vec::new();
        sched.for_each_bucket(|_, b, _| {
            if b.len() >= MEGA_MIN_BATCH {
                collapsed.push((b.key, b.len()));
            } else {
                passthrough.push((b.key, b.len()));
            }
        });
        assert_eq!(collapsed, vec![((1, 0x1000), 4)]);
        assert_eq!(passthrough, vec![((1, 0x2000), 2)]);

        // Exceeding MEGA_MAX_BATCH (512) splits cleanly into a second bucket.
        sched.clear();
        for id in 0..(MEGA_MAX_BATCH as u32 + 5) {
            sched.push((7, 0x1000), true, || (), id);
        }
        let mut sizes = Vec::new();
        sched.for_each_bucket(|_, b, _| sizes.push(b.len()));
        assert_eq!(sizes, vec![MEGA_MAX_BATCH, 5]);
    }

    #[test]
    fn pipeline_draw_meta_strict_opaque_truth_table() {
        // Exhaustively test all 64 combinations of the 6 boolean flags:
        // ONLY (blend=false, depth_write=true, depth_func_monotonic=true,
        //       stencil_write=false, depth_biased=false, has_uav_write=false) is true.
        let mut true_count = 0usize;
        for bits in 0u32..64u32 {
            let meta = PipelineDrawMeta {
                any_blend_enable: (bits & 1) != 0,
                depth_write: (bits & 2) != 0,
                depth_func_monotonic: (bits & 4) != 0,
                stencil_enable: (bits & 8) != 0,
                stencil_write: (bits & 8) != 0,
                depth_biased: (bits & 16) != 0,
                has_uav_write: (bits & 32) != 0,
            };
            let expected = !meta.any_blend_enable
                && meta.depth_write
                && meta.depth_func_monotonic
                && !meta.stencil_write
                && !meta.depth_biased
                && !meta.has_uav_write;
            assert_eq!(
                meta.is_strictly_opaque_reorderable(),
                expected,
                "bits={bits:#x}"
            );
            if expected {
                true_count += 1;
            }
        }
        assert_eq!(
            true_count, 1,
            "exactly one combination permits opaque reordering"
        );
    }

    #[test]
    fn gather_scoped_barriers_pass_d3d12_enhanced_barrier_validation() {
        let pre_gather = BufferBarrierDesc::new(
            sync::ALL_SHADING | sync::COPY,
            sync::COMPUTE_SHADING,
            access::UNORDERED_ACCESS | access::COPY_DEST,
            access::SHADER_RESOURCE,
        );
        assert!(
            is_valid_buffer_barrier(pre_gather, false, false),
            "pre-gather scoped buffer barrier must satisfy D3D12 #1331/#1332/#1422"
        );

        let pre_gather_copy_only = BufferBarrierDesc::new(
            sync::COPY,
            sync::COMPUTE_SHADING,
            access::COPY_DEST,
            access::SHADER_RESOURCE,
        );
        assert!(
            is_valid_buffer_barrier(pre_gather_copy_only, false, false),
            "copy-only pre-gather scoped buffer barrier must satisfy D3D12 #1331/#1332/#1422"
        );

        let post_gather = BufferBarrierDesc::new(
            sync::COMPUTE_SHADING,
            sync::EXECUTE_INDIRECT,
            access::UNORDERED_ACCESS,
            access::INDIRECT_ARGUMENT,
        );
        assert!(
            is_valid_buffer_barrier(post_gather, false, false),
            "post-gather scoped buffer barrier must satisfy D3D12 #1331/#1332/#1422"
        );
    }

    #[test]
    fn gather_hlsl_compiles_cleanly_under_cs_5_1() {
        let bytecode = crate::host::compile(GATHER_HLSL, s!("main"), s!("cs_5_1"))
            .expect("fg_mega_gather.hlsl must compile cleanly under runtime cs_5_1");
        assert!(
            bytecode.len() >= 128,
            "unexpectedly small cs_5_1 DXBC bytecode: {} bytes",
            bytecode.len()
        );
    }

    #[test]
    fn flush_reason_classifies_barrier_vs_state_and_telemetry_snapshot_reads() {
        assert!(FlushReason::Barrier.is_barrier_class());
        assert!(FlushReason::ListClose.is_barrier_class());
        assert!(!FlushReason::RenderTarget.is_barrier_class());
        assert!(!FlushReason::FixedTopology.is_barrier_class());
        assert!(!FlushReason::FixedViewport.is_barrier_class());
        assert!(!FlushReason::FixedScissor.is_barrier_class());
        assert!(!FlushReason::FixedBlend.is_barrier_class());
        assert!(!FlushReason::FixedStencil.is_barrier_class());
        assert!(!FlushReason::FixedDepthBounds.is_barrier_class());
        assert!(!FlushReason::HeapChange.is_barrier_class());
        assert!(!FlushReason::InputBuffer.is_barrier_class());
        assert!(!FlushReason::ComputeDispatch.is_barrier_class());
        assert!(!FlushReason::IneligibleDraw.is_barrier_class());
        assert!(!FlushReason::CapacityLimit.is_barrier_class());

        let _snap = telemetry_snapshot();
    }

    #[test]
    fn window_gpu_va_handles_32bit_and_64bit_offsets_and_alignment() {
        assert_eq!(
            window_gpu_va(0x1000_0000, 0x40, 12),
            Some((0x1000_0000, 0x40))
        );
        assert_eq!(window_gpu_va(0x1000_0000, 0x42, 12), None);
        assert_eq!(window_gpu_va(0x1000_0002, 0x40, 12), None);
        let big_off = (u64::from(u32::MAX) + 1) + 16;
        assert_eq!(
            window_gpu_va(0x2_0000_0000, big_off, 20),
            Some((0x2_0000_0000 + big_off, 0))
        );
    }

    #[test]
    fn stencil_keyed_opaque_draws_stay_in_one_flush_and_restore_final_stencil_ref() {
        // Key: (pso_raw, root_raw, stencil_ref)
        let mut sched: MegaBatchScheduler<(usize, usize, Option<u32>), (), (u32, Option<u32>)> =
            MegaBatchScheduler::default();

        fn apply_stencil(
            logical: &mut Option<u32>,
            host: &mut Option<u32>,
            wanted_sr: u32,
            collector_empty: bool,
        ) {
            if *logical != Some(wanted_sr) {
                *logical = Some(wanted_sr);
                if collector_empty {
                    *host = Some(wanted_sr);
                }
                // Phase 4B: non-empty collector defers OMSetStencilRef with zero flush.
            }
        }

        // Simulate empty-collector initial `OMSetStencilRef(0x01)` emitted immediately.
        let mut logical_stencil: Option<u32> = Some(0x01);
        let mut host_stencil: Option<u32> = Some(0x01);
        let mut mid_pass_flushes = 0usize;

        // Interleave opaque stencil-read draws (`PSO_A`, `stencil_enable=true`) and opaque
        // stencil-off draws (`PSO_B`, `stencil_enable=false`) across 6 `OMSetStencilRef` changes.
        const PSO_A: usize = 0x1000;
        const PSO_B: usize = 0x2000;
        const ROOT_G: usize = 0x0100;
        let sequence: &[(u32, usize, bool, u32)] = &[
            // (draw_id, pso, stencil_enable, active_stencil_ref)
            (0, PSO_A, true, 0x01),
            (1, PSO_B, false, 0x01),
            (2, PSO_A, true, 0x02),
            (3, PSO_A, true, 0x01),
            (4, PSO_B, false, 0x02),
            (5, PSO_A, true, 0x04),
            (6, PSO_A, true, 0x02),
            (7, PSO_A, true, 0x01),
            (8, PSO_A, true, 0x04),
            (9, PSO_B, false, 0x04),
            (10, PSO_A, true, 0x02),
            (11, PSO_A, true, 0x04),
        ];

        for &(draw_id, pso, stencil_en, wanted_sr) in sequence {
            apply_stencil(
                &mut logical_stencil,
                &mut host_stencil,
                wanted_sr,
                sched.is_empty(),
            );
            let key_sr = stencil_en.then_some(logical_stencil.unwrap_or(0));
            sched.push((pso, ROOT_G, key_sr), true, || (), (draw_id, key_sr));
            if sched.total_draws() >= MEGA_MAX_PENDING_DRAWS {
                mid_pass_flushes += 1;
            }
        }

        // Trailing `OMSetStencilRef(0xFF)` right before render-pass end: still zero mid-pass flush.
        apply_stencil(
            &mut logical_stencil,
            &mut host_stencil,
            0xFF,
            sched.is_empty(),
        );
        assert_eq!(mid_pass_flushes, 0);
        assert_eq!(sched.total_draws(), 12);

        let buckets = sched.buckets();
        // Expected 4 buckets in ONE flush:
        //   0: (PSO_A, ROOT_G, Some(0x01)) -> 3 draws
        //   1: (PSO_B, ROOT_G, None)       -> 3 draws (merged across 0x01, 0x02, 0x04!)
        //   2: (PSO_A, ROOT_G, Some(0x02)) -> 3 draws
        //   3: (PSO_A, ROOT_G, Some(0x04)) -> 3 draws
        assert_eq!(buckets.len(), 4);
        assert_eq!(buckets[0].key, (PSO_A, ROOT_G, Some(0x01)));
        assert_eq!(buckets[1].key, (PSO_B, ROOT_G, None));
        assert_eq!(buckets[2].key, (PSO_A, ROOT_G, Some(0x02)));
        assert_eq!(buckets[3].key, (PSO_A, ROOT_G, Some(0x04)));
        assert!(buckets.iter().all(|b| b.len() == 3));

        // Plan flush waves (80 B = 20 DW Mesh Shader stride): fits in ONE single wave (1 burst).
        let stride_bytes = 80u64;
        let stride_dw = 20u32;
        let demands: Vec<BucketWaveDemand> = buckets
            .iter()
            .map(|b| BucketWaveDemand {
                direct_bytes: 0,
                indirect_bytes: stride_bytes * b.len() as u64,
                indirect_draws: b.len(),
                gather_payload_bytes: 64 * b.len() as u64,
            })
            .collect();
        let (waves, rel_offsets) = plan_flush_waves(&demands, MegaWaveBudget::DEFAULT);
        assert_eq!(
            waves.len(),
            1,
            "all 4 stencil buckets stay in 1 gather burst"
        );

        // Coalesce gather dispatches across all 4 buckets sharing (stride=20 DW, kind=10, src VA).
        let mut gather_pool = GatherBatchPool::default();
        let mut payload_dw = 0u32;
        for (b_idx, bucket) in buckets.iter().enumerate() {
            let dst_base_dw = (rel_offsets[b_idx] / 4) as u32;
            for (draw_i, _) in sched.bucket_draws(bucket).enumerate() {
                gather_pool.push_entry(GatherEntryInput {
                    stride_dwords: stride_dw,
                    arg_kind: MegaDrawKind::DispatchMesh.d3d_kind_u32(),
                    dst_base_dwords: dst_base_dw,
                    src_srv_va: 0x0001_0000_0000,
                    src_base_byte_offset: 0,
                    payload_offset_dwords: payload_dw,
                    payload_dwords: 16,
                    src_arg_offset_bytes: (draw_i as u32) * 16,
                    draw_i: draw_i as u32,
                });
                payload_dw += 16;
            }
        }
        assert_eq!(
            gather_pool.batches.len(),
            1,
            "16-byte-aligned stride buckets coalesce into 1 single gather dispatch"
        );
        assert_eq!(gather_pool.batches[0].len, 12);

        // Emit buckets through `WaveEmitState` and track host `OMSetStencilRef` + PSO rebinds.
        let mut emit_state = WaveEmitState::default();
        let mut stencil_cmds = Vec::new();
        let mut pso_rebinds = Vec::new();
        for bucket in buckets {
            let (pso, root, sr) = bucket.key;
            let diff = emit_state.advance(pso, root, sr, None);
            if let Some(next_sr) = diff.emit_stencil_ref
                && host_stencil != Some(next_sr)
            {
                stencil_cmds.push(next_sr);
                host_stencil = Some(next_sr);
            }
            if diff.rebind_pipeline {
                pso_rebinds.push(pso);
            }
            for &(_draw_id, expected_sr) in sched.bucket_draws(bucket) {
                if let Some(exp) = expected_sr {
                    assert_eq!(host_stencil, Some(exp));
                }
            }
        }
        // Bucket 0 (`Some(0x01)`) matched initial `host_stencil` -> 0 cmd.
        // Bucket 1 (`None`) -> 0 cmd.
        // Bucket 2 (`Some(0x02)`) -> emits `0x02`, rebinds `PSO_A`.
        // Bucket 3 (`Some(0x04)`) -> emits `0x04`, SAME `PSO_A` + `ROOT_G` -> ZERO PSO rebind!
        assert_eq!(stencil_cmds, vec![0x02, 0x04]);
        assert_eq!(
            pso_rebinds,
            vec![PSO_A, PSO_B, PSO_A],
            "consecutive PSO_A buckets differing only in stencil_ref must elide SetPipelineState"
        );

        // Post-flush restore emits ONE final `OMSetStencilRef(0xFF)`.
        if let Some(wanted) = logical_stencil
            && host_stencil != Some(wanted)
        {
            stencil_cmds.push(wanted);
            host_stencil = Some(wanted);
        }
        assert_eq!(host_stencil, Some(0xFF));
        assert_eq!(stencil_cmds, vec![0x02, 0x04, 0xFF]);
    }

    #[test]
    fn ordered_run_stencil_writing_draws_preserve_exact_order_and_stencil_ref() {
        const PSO_W1: usize = 0x3000;
        const PSO_W2: usize = 0x4000;
        const PSO_OPQ: usize = 0x5000;
        const ROOT_G: usize = 0x0200;

        let mut sched: MegaBatchScheduler<(usize, usize, Option<u32>), (), u32> =
            MegaBatchScheduler::default();

        // Stencil-writing draws (`opaque_reorderable = false`) interleaved with stencil_ref changes.
        for id in 0..3u32 {
            sched.push((PSO_W1, ROOT_G, Some(1)), false, || (), id);
        }
        for id in 3..6u32 {
            sched.push((PSO_W1, ROOT_G, Some(2)), false, || (), id);
        }
        // Returning to sr=1 with < 3 draws MUST stay in order after sr=2 (never merge with 0..3!).
        for id in 6..8u32 {
            sched.push((PSO_W1, ROOT_G, Some(1)), false, || (), id);
        }
        sched.push((PSO_W2, ROOT_G, Some(3)), false, || (), 8);
        // Trailing opaque draw MUST stay strictly after all preceding stencil-writing draws.
        sched.push((PSO_OPQ, ROOT_G, Some(1)), true, || (), 9);

        let buckets = sched.buckets();
        assert_eq!(buckets.len(), 5);
        assert_eq!(
            sched.bucket_draws(&buckets[0]).copied().collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            sched.bucket_draws(&buckets[1]).copied().collect::<Vec<_>>(),
            vec![3, 4, 5]
        );
        assert_eq!(
            sched.bucket_draws(&buckets[2]).copied().collect::<Vec<_>>(),
            vec![6, 7]
        );
        assert_eq!(
            sched.bucket_draws(&buckets[3]).copied().collect::<Vec<_>>(),
            vec![8]
        );
        assert_eq!(
            sched.bucket_draws(&buckets[4]).copied().collect::<Vec<_>>(),
            vec![9]
        );

        let mut emit_state = WaveEmitState::default();
        let mut host_stencil: Option<u32> = None;
        let mut rebind_flags = Vec::new();
        let mut emitted: Vec<(u32, u32)> = Vec::new();

        for bucket in buckets {
            let (pso, root, sr) = bucket.key;
            let diff = emit_state.advance(pso, root, sr, None);
            rebind_flags.push(diff.rebind_pipeline);
            if let Some(next_sr) = diff.emit_stencil_ref {
                host_stencil = Some(next_sr);
            }
            for &draw_id in sched.bucket_draws(bucket) {
                emitted.push((draw_id, host_stencil.expect("stencil ref set")));
            }
        }

        // Exact submission order AND exact stencil_ref per draw preserved bit-for-bit.
        assert_eq!(
            emitted,
            vec![
                (0, 1),
                (1, 1),
                (2, 1),
                (3, 2),
                (4, 2),
                (5, 2),
                (6, 1),
                (7, 1),
                (8, 3),
                (9, 1),
            ]
        );
        // Consecutive `PSO_W1` runs differing only in stencil_ref skip PSO/RootSig rebind.
        assert_eq!(rebind_flags, vec![true, false, false, true, true]);
    }

    #[test]
    fn noop_fixed_state_elision_and_phase4b_telemetry_counters() {
        let before = cumulative_telemetry_snapshot();
        note_noop_flush_elided();
        note_noop_flush_elided();
        note_noop_flush_elided();
        let after = cumulative_telemetry_snapshot();
        assert!(
            after.mega_flushes_noop_elided >= before.mega_flushes_noop_elided + 3,
            "note_noop_flush_elided must increment cumulative counter"
        );

        let win = telemetry_snapshot();
        let _ = (win.mega_gather_bursts, win.mega_flushes_noop_elided);

        // Identical stencil_ref and identical PSO/RootSig elide redundant emissions.
        let mut emit_state = WaveEmitState::default();
        let d0 = emit_state.advance(0xAA, 0x11, Some(7), None);
        assert_eq!(d0.emit_stencil_ref, Some(7));
        assert_eq!(d0.emit_depth_bias, None);
        assert!(d0.rebind_pipeline);
        assert!(d0.root_changed);

        let d1 = emit_state.advance(0xAA, 0x11, Some(7), None);
        assert_eq!(d1.emit_stencil_ref, None);
        assert_eq!(d1.emit_depth_bias, None);
        assert!(!d1.rebind_pipeline);
        assert!(!d1.root_changed);

        let d2 = emit_state.advance(0xBB, 0x11, Some(7), None);
        assert_eq!(d2.emit_stencil_ref, None);
        assert_eq!(d2.emit_depth_bias, None);
        assert!(d2.rebind_pipeline);
        assert!(!d2.root_changed);
    }

    #[test]
    fn large_2500_draw_flush_splits_cleanly_at_scratch_budget_without_losing_draws() {
        const TOTAL_DRAWS: usize = 2500;
        const NUM_BUCKETS: usize = 10;
        const DRAWS_PER_BUCKET: usize = TOTAL_DRAWS / NUM_BUCKETS; // 250
        const STRIDE_BYTES: u64 = 128; // 32 DW, 16-byte aligned
        const STRIDE_DW: u32 = 32;
        const PREFIX_DW: u32 = 24; // 96 B per draw

        const {
            assert!(
                TOTAL_DRAWS < MEGA_MAX_PENDING_DRAWS,
                "2,500 draws must fit inside one MegaDrawCollector capacity window"
            );
        }

        let mut sched: MegaBatchScheduler<(usize, u32), (), u32> = MegaBatchScheduler::default();
        for draw_id in 0..TOTAL_DRAWS as u32 {
            let bucket_tag = (draw_id as usize) / DRAWS_PER_BUCKET;
            let pso = 0x1000 + (bucket_tag / 2) * 0x10;
            let stencil_ref = (bucket_tag % 2) as u32 + 1;
            sched.push((pso, stencil_ref), true, || (), draw_id);
        }
        assert_eq!(sched.total_draws(), TOTAL_DRAWS);

        let buckets = sched.buckets();
        assert_eq!(buckets.len(), NUM_BUCKETS);

        let demands: Vec<BucketWaveDemand> = buckets
            .iter()
            .map(|b| BucketWaveDemand {
                direct_bytes: 0,
                indirect_bytes: STRIDE_BYTES * (b.len() as u64),
                indirect_draws: b.len(),
                gather_payload_bytes: u64::from(PREFIX_DW) * 4 * (b.len() as u64),
            })
            .collect();

        // 1. Default 2 MiB budget holds all 2,500 draws in ONE wave (1 gather burst!).
        let (default_waves, default_offs) = plan_flush_waves(&demands, MegaWaveBudget::DEFAULT);
        assert_eq!(default_waves.len(), 1);
        assert_eq!(default_waves[0].indirect_draws, TOTAL_DRAWS);
        assert_eq!(
            default_waves[0].indirect_bytes,
            (TOTAL_DRAWS as u64) * STRIDE_BYTES
        );
        assert_eq!(default_offs.len(), NUM_BUCKETS);
        assert!(default_offs.iter().all(|&o| o % 16 == 0));

        // 2. Tight indirect budget (128 KiB): 250 * 128 B = 32,000 B/bucket -> 4 + 4 + 2 = 3 waves.
        let tight_indirect = MegaWaveBudget {
            max_indirect_bytes: 128 << 10,
            ..MegaWaveBudget::DEFAULT
        };
        let (ind_waves, ind_offs) = plan_flush_waves(&demands, tight_indirect);
        assert_eq!(ind_waves.len(), 3);
        let mut seen_draws = Vec::with_capacity(TOTAL_DRAWS);
        let mut gather_pool = GatherBatchPool::default();
        for wave in &ind_waves {
            assert!(wave.indirect_bytes <= tight_indirect.max_indirect_bytes);
            // Verify gather slot coverage inside each wave has zero collisions or gaps.
            gather_pool.clear();
            let mut payload_dw = 0u32;
            for b_idx in wave.bucket_start..wave.bucket_end {
                let rel_off = ind_offs[b_idx];
                assert_eq!(rel_off % 16, 0);
                assert!(
                    rel_off + demands[b_idx].indirect_bytes <= wave.indirect_bytes,
                    "bucket must fit inside wave output buffer"
                );
                let dst_base_dw = (rel_off / 4) as u32;
                for (draw_i, &draw_id) in sched.bucket_draws(&buckets[b_idx]).enumerate() {
                    seen_draws.push(draw_id);
                    gather_pool.push_entry(GatherEntryInput {
                        stride_dwords: STRIDE_DW,
                        arg_kind: MegaDrawKind::DispatchMesh.d3d_kind_u32(),
                        dst_base_dwords: dst_base_dw,
                        src_srv_va: 0x0002_0000_0000,
                        src_base_byte_offset: 0,
                        payload_offset_dwords: payload_dw,
                        payload_dwords: PREFIX_DW,
                        src_arg_offset_bytes: draw_id * 16,
                        draw_i: draw_i as u32,
                    });
                    payload_dw += PREFIX_DW;
                }
            }
            assert_eq!(gather_pool.batches.len(), 1);
            let mut dst_slots: Vec<u32> = gather_pool
                .batch_entries(&gather_pool.batches[0])
                .map(|e| gather_pool.batches[0].dst_base_dwords + e[3] * STRIDE_DW)
                .collect();
            dst_slots.sort_unstable();
            dst_slots.dedup();
            assert_eq!(dst_slots.len(), wave.indirect_draws);
        }
        assert_eq!(seen_draws.len(), TOTAL_DRAWS);
        assert_eq!(seen_draws, (0..TOTAL_DRAWS as u32).collect::<Vec<_>>());

        // 3. Tight payload budget (64 KiB): 250 * 96 B = 24,000 B/bucket -> 2 buckets/wave = 5 waves.
        let tight_payload = MegaWaveBudget {
            max_gather_payload_bytes: 64 << 10,
            ..MegaWaveBudget::DEFAULT
        };
        let (pay_waves, _) = plan_flush_waves(&demands, tight_payload);
        assert_eq!(pay_waves.len(), 5);
        assert!(
            pay_waves
                .iter()
                .all(|w| w.gather_payload_bytes <= tight_payload.max_gather_payload_bytes)
        );
        assert_eq!(
            pay_waves.iter().map(|w| w.indirect_draws).sum::<usize>(),
            TOTAL_DRAWS
        );

        // 4. Tight descriptor budget (16 KiB = 1024 draws/wave): 4 + 4 + 2 buckets = 3 waves.
        let tight_desc = MegaWaveBudget {
            max_gather_desc_bytes: 16 << 10,
            ..MegaWaveBudget::DEFAULT
        };
        let (desc_waves, _) = plan_flush_waves(&demands, tight_desc);
        assert_eq!(desc_waves.len(), 3);
        assert!(
            desc_waves
                .iter()
                .all(|w| (w.indirect_draws as u64) * 16 <= tight_desc.max_gather_desc_bytes)
        );
        assert_eq!(
            desc_waves.iter().map(|w| w.indirect_draws).sum::<usize>(),
            TOTAL_DRAWS
        );
    }

    #[test]
    fn sig_cache_retains_over_128_open_world_entries_and_evicts_exact_lru_past_cap() {
        let plan = MegaLayoutPlan::from_parts(MegaDrawKind::DrawIndexed, &[1], &[], &[(0, 4)])
            .expect("valid indexed layout");
        let mut cache = MegaSignatureCache::new();
        let make_key = |i: usize| MegaSigCacheKey {
            root_sig_ptr: 0x1000_0000 + i * 64,
            kind: MegaDrawKind::DrawIndexed,
            layout: plan.key,
        };

        // Populate all `MAX_CACHED_SIGNATURES` entries (`2048`, far beyond the old 128 cliff).
        const { assert!(MAX_CACHED_SIGNATURES >= 2048) };
        for i in 0..MAX_CACHED_SIGNATURES {
            let _ = cache.insert(make_key(i), None);
        }
        assert_eq!(cache.entries.len(), MAX_CACHED_SIGNATURES);

        // Touch entry 0 so entry 1 becomes the true LRU entry.
        assert!(cache.get(&make_key(0)).is_some());
        assert!(cache.get(&make_key(200)).is_some());

        // Inserting one more entry must evict entry 1 while retaining entry 0 and entry 200.
        let _ = cache.insert(make_key(MAX_CACHED_SIGNATURES), None);
        assert_eq!(cache.entries.len(), MAX_CACHED_SIGNATURES);
        assert!(
            cache.get(&make_key(1)).is_none(),
            "LRU entry 1 must be evicted"
        );
        assert!(
            cache.get(&make_key(0)).is_some(),
            "touched entry 0 must stay cached"
        );
        assert!(
            cache.get(&make_key(200)).is_some(),
            "entry 200 must stay cached"
        );
        assert!(
            cache.get(&make_key(MAX_CACHED_SIGNATURES)).is_some(),
            "newly inserted entry must be cached"
        );
    }

    #[test]
    fn mega_layout_packs_direct_iron_raw_cbv_srvs_as_indirect_srv_arguments() {
        // Simulates MS + PS graphics pipeline: MS user_data at param 0 (4 DW), MS RawCbvSrv
        // t0/t1 at params 1/2, PS user_data at param 3 (4 DW), PS RawCbvSrv t0 at param 4.
        let plan = MegaLayoutPlan::from_parts(
            MegaDrawKind::DispatchMesh,
            &[],
            &[1, 2, 4],
            &[(0, 4), (3, 4)],
        )
        .expect("Direct Iron RawCbvSrv layout fits cleanly");
        assert_eq!(
            plan.root_args(),
            &[
                MegaRootArg::Constants {
                    param: 0,
                    dwords: 4
                },
                MegaRootArg::Srv { param: 1 },
                MegaRootArg::Srv { param: 2 },
                MegaRootArg::Constants {
                    param: 3,
                    dwords: 4
                },
                MegaRootArg::Srv { param: 4 },
            ]
        );
        let descs = plan.build_d3d12_arg_descs();
        assert_eq!(descs.len(), 6);
        assert_eq!(
            descs[1].Type,
            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
        );
        assert_eq!(
            descs[2].Type,
            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
        );
        assert_eq!(
            descs[4].Type,
            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
        );
        assert_eq!(descs[5].Type, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH);
        // 4 + 2 + 2 + 4 + 2 = 14 prefix DW + 3 tail DW = 17 DW = 68 B -> 8B aligned = 72 B.
        assert_eq!(plan.prefix_dwords, 14);
        assert_eq!(plan.byte_stride, 72);
    }

    #[test]
    fn small_vb_views_and_flat_scheduler_reuse_capacity_without_reallocating() {
        assert!(SmallVbViews::EMPTY.is_empty());
        let mut raw = [D3D12_VERTEX_BUFFER_VIEW::default(); MAX_MEGA_VB_VIEWS];
        raw[0] = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0x1000,
            SizeInBytes: 256,
            StrideInBytes: 32,
        };
        raw[2] = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: 0x2000,
            SizeInBytes: 512,
            StrideInBytes: 16,
        };
        let vbs = SmallVbViews::from_array(raw, 3);
        assert_eq!(vbs.len(), 3);
        assert_eq!(vbs.as_slice()[0].BufferLocation, 0x1000);
        assert_eq!(vbs.as_slice()[2].BufferLocation, 0x2000);

        let mut sched: MegaBatchScheduler<u32, (), u32> = MegaBatchScheduler::default();
        for i in 0..64u32 {
            sched.push(i % 4, true, || (), i);
        }
        let buckets_cap = sched.buckets.capacity();
        let draws_cap = sched.draws.capacity();
        let next_cap = sched.draw_next.capacity();
        let buckets_ptr = sched.buckets.as_ptr();
        let draws_ptr = sched.draws.as_ptr();

        sched.clear();
        assert!(sched.is_empty());
        assert_eq!(sched.bucket_count(), 0);
        for i in 0..64u32 {
            sched.push(i % 4, true, || (), 100 + i);
        }
        assert_eq!(sched.buckets.capacity(), buckets_cap);
        assert_eq!(sched.draws.capacity(), draws_cap);
        assert_eq!(sched.draw_next.capacity(), next_cap);
        assert_eq!(sched.buckets.as_ptr(), buckets_ptr);
        assert_eq!(sched.draws.as_ptr(), draws_ptr);
        assert_eq!(sched.bucket_count(), 4);
        assert_eq!(
            sched
                .bucket_draws(&sched.buckets()[0])
                .copied()
                .collect::<Vec<_>>(),
            (0..16).map(|k| 100 + k * 4).collect::<Vec<_>>()
        );
    }

    #[test]
    fn pure_opaque_span_tracks_safe_interleaving_eligibility_strictly() {
        let mut sched: MegaBatchScheduler<u32, (), u32> = MegaBatchScheduler::default();
        // Empty scheduler is not an active opaque span.
        assert!(!sched.is_pure_opaque_span());

        // Strictly opaque draws across multiple keys stay in OpaqueSpan(0).
        sched.push(1, true, || (), 10);
        assert!(sched.is_pure_opaque_span());
        sched.push(2, true, || (), 20);
        sched.push(1, true, || (), 30);
        assert!(sched.is_pure_opaque_span());
        assert_eq!(sched.bucket_count(), 2);

        // Any non-opaque / ordered draw (blend, stencil-write, UAV-write, depth-write-off)
        // immediately breaks pure-opaque eligibility and forces strict flush ordering.
        sched.push(3, false, || (), 40);
        assert!(!sched.is_pure_opaque_span());

        // Subsequent opaque draws open a later span (`OpaqueSpan(start > 0)`), so the collector
        // still contains an earlier ordered segment and MUST NOT bypass flushes.
        sched.push(1, true, || (), 50);
        assert!(!sched.is_pure_opaque_span());

        // After clear, fresh opaque draws are strictly opaque again.
        sched.clear();
        assert!(!sched.is_pure_opaque_span());
        sched.push(7, true, || (), 60);
        assert!(sched.is_pure_opaque_span());
    }

    #[test]
    fn mega_batch_scheduler_mru_hash_prefilter_collision_and_max_batch_split() {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        struct CollideKey {
            id: u32,
            hash_bucket: u64,
        }
        impl Hash for CollideKey {
            fn hash<H: Hasher>(&self, state: &mut H) {
                self.hash_bucket.hash(state);
            }
        }

        let k1 = CollideKey {
            id: 1,
            hash_bucket: 42,
        };
        let k2 = CollideKey {
            id: 2,
            hash_bucket: 42,
        };
        let k3 = CollideKey {
            id: 3,
            hash_bucket: 99,
        };

        let mut sched: MegaBatchScheduler<CollideKey, (), u32> = MegaBatchScheduler::default();
        // 1. Deliberate hash collision: k1 and k2 share identical `key_hash`, must never conflate.
        sched.push(k1, true, || (), 1);
        sched.push(k1, true, || (), 2); // MRU hit
        sched.push(k2, true, || (), 10); // same hash, distinct key -> new bucket
        sched.push(k2, true, || (), 11); // MRU hit on k2
        sched.push(k3, true, || (), 20); // distinct hash -> new bucket
        sched.push(k1, true, || (), 3); // scan finds bucket 0, updates MRU to 0
        sched.push(k1, true, || (), 4); // MRU hit on bucket 0
        assert_eq!(sched.bucket_count(), 3);
        assert_eq!(sched.last_opaque_bucket, 0);
        assert_eq!(
            sched
                .bucket_draws(&sched.buckets()[0])
                .copied()
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        assert_eq!(
            sched
                .bucket_draws(&sched.buckets()[1])
                .copied()
                .collect::<Vec<_>>(),
            vec![10, 11]
        );
        assert_eq!(
            sched
                .bucket_draws(&sched.buckets()[2])
                .copied()
                .collect::<Vec<_>>(),
            vec![20]
        );

        // 2. `MEGA_MAX_BATCH` split: pushing past 512 draws starts a new bucket and moves MRU.
        sched.clear();
        assert_eq!(sched.last_opaque_bucket, 0);
        for d in 0..(MEGA_MAX_BATCH as u32 + 5) {
            sched.push(k1, true, || (), d);
        }
        assert_eq!(sched.bucket_count(), 2);
        assert_eq!(sched.buckets()[0].len(), MEGA_MAX_BATCH);
        assert_eq!(sched.buckets()[1].len(), 5);
        assert_eq!(sched.last_opaque_bucket, 1);

        // 3. `OrderedRun` barrier prevents opaque draws after it from reusing earlier MRU bucket.
        sched.push(k2, false, || (), 900);
        sched.push(k1, true, || (), 901);
        assert_eq!(sched.bucket_count(), 4);
        assert_eq!(sched.last_opaque_bucket, 3);
        assert_eq!(
            sched
                .bucket_draws(&sched.buckets()[3])
                .copied()
                .collect::<Vec<_>>(),
            vec![901]
        );
    }

    #[test]
    fn mega_bucket_key_and_wave_emit_state_separate_dynamic_depth_bias_and_elide_pso() {
        let bits = |b: f32, c: f32, s: f32| Some((b.to_bits(), c.to_bits(), s.to_bits()));
        let k_c0 = MegaBucketKey {
            pso_raw: 0xAA00,
            root_raw: 0x1100,
            kind: MegaDrawKind::DispatchMesh,
            source_mode: MegaSourceMode::DirectCpu,
            stencil_ref: None,
            dynamic_depth_bias: bits(-100.0, 0.0, 1.5),
            invariant_count: 0,
            invariants: [InvariantRootArg::EMPTY; MAX_INVARIANT_ARGS],
            vb_ib_hash: 0,
        };
        let k_c1 = MegaBucketKey {
            dynamic_depth_bias: bits(-250.0, 0.01, 3.0),
            ..k_c0
        };
        assert_ne!(
            k_c0, k_c1,
            "shared COM PSO wrappers with different dynamic depth bias MUST form separate buckets"
        );

        let mut sched: MegaBatchScheduler<MegaBucketKey, (), u32> = MegaBatchScheduler::default();
        sched.push(k_c0, false, || (), 0);
        sched.push(k_c0, false, || (), 1);
        sched.push(k_c1, false, || (), 2);
        sched.push(k_c1, false, || (), 3);
        assert_eq!(sched.bucket_count(), 2);

        let mut emit = WaveEmitState::default();
        // Bucket 0: binds PSO + emits cascade-0 depth bias.
        let d0 = emit.advance(k_c0.pso_raw, k_c0.root_raw, None, k_c0.dynamic_depth_bias);
        assert!(d0.rebind_pipeline);
        assert_eq!(d0.emit_depth_bias, Some((-100.0, 0.0, 1.5)));

        // Bucket 1: SAME COM PSO, different cascade-1 bias -> ELIDES SetPipelineState, emits ONLY RSSetDepthBias!
        let d1 = emit.advance(k_c1.pso_raw, k_c1.root_raw, None, k_c1.dynamic_depth_bias);
        assert!(!d1.rebind_pipeline);
        assert_eq!(d1.emit_depth_bias, Some((-250.0, 0.01, 3.0)));

        // Bucket 2: different COM PSO with the SAME numeric bias -> rebinds PSO AND re-emits RSSetDepthBias!
        let d2 = emit.advance(0xBB00, k_c1.root_raw, None, k_c1.dynamic_depth_bias);
        assert!(d2.rebind_pipeline);
        assert_eq!(d2.emit_depth_bias, Some((-250.0, 0.01, 3.0)));

        // Bucket 3: non-biased PSO -> rebinds PSO, emits NO RSSetDepthBias.
        let d3 = emit.advance(0xCC00, k_c1.root_raw, None, None);
        assert!(d3.rebind_pipeline);
        assert_eq!(d3.emit_depth_bias, None);
    }
}
