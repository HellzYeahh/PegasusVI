//! Clean-room PegasusVI 2.0 Command-List & Micro-Stream Coalescing (`pegasus_coalesce` 2.0).
//!
//! Eliminates D3D12 command-list fragmentation (`list start` GPU overhead, inter-list
//! `lists of one submission` bubbles, and redundant driver submissions across ~190-215
//! title command lists per frame) via three layered, 100% vendor-neutral mechanisms:
//!
//! 1. **Deferred Micro-Stream Multi-List Replay (`Coalesce 2.0`, `PEGASUS_OPT_COALESCE_V2=1`):**
//!    Title command lists start capturing lightweight typed commands into a reusable
//!    per-list [`CmdStream`] buffer (zero per-frame heap churn once warmed).
//!    - Large lists exceeding `PEGASUS_OPT_COALESCE_V2_MAX_CMDS` (default `384`) or hitting
//!      special paths (RT builds, OMM bakes, DLSS/FSR, occlusion queries, depth-twin passes,
//!      `hudless` copies, split lists) auto-materialize immediately onto their own
//!      `ID3D12GraphicsCommandList` so heavy GBuffer/shadow lists keep recording in full
//!      parallel across all RAGE worker threads.
//!    - Small/medium title lists remain in [`CmdStream`] at title `Close()`. At `Host::submit`
//!      (`Host::gather`), consecutive compatible `CmdStream` lists (matching queue type,
//!      no intervening sync/prelude/RT/write-fence boundary, within `MAX_MERGED_CMDS`) merge
//!      directly as ordered [`ReplaySegment`] entries onto the preceding open host list and
//!      replay on `pegasus-submit` inside [`DeferredClose`], eliding redundant
//!      `SetDescriptorHeaps`, `Set*RootSignature`, and `SetPipelineState` calls via
//!      [`ReplayTracker`] while preserving exact OM default boundaries and `CARD_TIMES=1`
//!      timestamp zones.
//!
//! 2. **Shadow-Capture + Lazy-Close Barrier Fusion (`Coalesce 1.0`, `PEGASUS_OPT_COALESCE_LISTS=1`):**
//!    Pure enhanced-barrier (`BARRIER_ONLY`) title lists fold their enhanced barriers onto
//!    the tail of the preceding open command list, deduplicating/coalescing global barriers
//!    (`coalesce_globals`) and splitting `Barrier()` calls only on shared texture pointers.
//!
//! 3. **Zero-GPU-Work (`WRITE_ONLY`) Command-List Skipping:**
//!    Title lists carrying only CPU-landed bottom-of-pipe `deferred.writes` stay out of
//!    `ExecuteCommandLists` while landing their writes normally when the flight completes.
//!
//! Multi-hardware & safety guarantees:
//! - 100% standard D3D12 Enhanced Barriers & GraphicsCommandList APIs (NVIDIA, AMD Windows
//!   & RADV/Proton, Intel Arc).
//! - Every COM object referenced in [`CmdStream`] is refcounted inside the stream arena for
//!   the full lifetime of the submission flight (zero dangling raw COM pointers).
//! - RTV/DSV descriptors are materialized on the replaying thread via `Host::rtv`/`Host::dsv`,
//!   preventing TLS target-view heap aliasing across threads or merged lists.
//! - Automatically disabled during PIX captures (`pix::capturing()`), synchronous
//!   submissions (`!sent_ahead`), and `PEGASUS_GPU_TIMING` per-command DRED timing.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CLEAR_FLAGS, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DEPTH_STENCIL_VIEW_DESC,
    D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_INDEX_BUFFER_VIEW, D3D12_RENDER_TARGET_VIEW_DESC,
    D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT, ID3D12CommandSignature, ID3D12DescriptorHeap,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList6, ID3D12GraphicsCommandList7,
    ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};
use windows::core::Interface;

use crate::barriers::{self, BufferBarrier, GlobalBarrier, TextureBarrier};
use crate::direct_native::RecordingEvent as Event;

/// Maximum combined replayed commands folded onto a single merged host command list.
/// Keeps `pegasus-submit` replay latency bounded while collapsing consecutive tiny lists.
pub(crate) const MAX_MERGED_CMDS: usize = 1024;

/// Expanded merged-stream command cap when Phase 3 `PEGASUS_FG_DAG` is active.
pub(crate) const MAX_MERGED_CMDS_DAG: usize = 2048;

/// Maximum consecutive micro-stream title lists merged onto a single host command list
/// (including the opening stream). Prevents 20+ list replay bursts from delaying GPU kick-off.
pub(crate) const MAX_MERGED_STREAMS: usize = 8;

/// Expanded consecutive micro-stream cap when Phase 3 `PEGASUS_FG_DAG` is active.
pub(crate) const MAX_MERGED_STREAMS_DAG: usize = 16;

/// Maximum host command lists submitted per incremental `ExecuteCommandLists` chunk on
/// `pegasus-submit`. Lets the GPU start executing early lists while later `DeferredClose`
/// micro-streams finish replaying on `pegasus-submit`.
pub(crate) const MAX_EXEC_CHUNK_LISTS: usize = 8;

/// Minimum captured `CmdStream` command count before title `Close()` offloads early
/// background pre-replay onto `pegasus-replay-0..2` (`PEGASUS_EARLY_REPLAY=1`).
///
/// Tiny/small lists (`< 384` commands when DAG is active, `< 256` otherwise) and
/// `BARRIER_ONLY` lists stay untouched in `CmdStream` so `Host::gather` still merges
/// 8–16 small streams and folds all pure-barrier lists without inflating submitted
/// `ExecuteCommandLists` list count. Medium/heavy lists (`384..2047` commands — the exact
/// tier held inside `CmdStream` by Phase 3 DAG expansion) pre-replay with full intra-stream
/// compute-wave DAG optimization during RAGE's `DRAIN_DL_WAIT` window while staying
/// deferred-open so subsequent `BARRIER_ONLY` and small streams still fold onto them.
pub(crate) const EARLY_REPLAY_MIN_CMDS: usize = 256;
pub(crate) const EARLY_REPLAY_MIN_CMDS_DAG: usize = 384;

#[inline]
pub(crate) fn early_replay_min_cmds() -> usize {
    if pegasus_framegraph::dag_enabled() {
        EARLY_REPLAY_MIN_CMDS_DAG
    } else {
        EARLY_REPLAY_MIN_CMDS
    }
}

/// Runtime toggle for Pass 23C early `DeferredClose` replay overlap (`PEGASUS_EARLY_REPLAY=1`
/// default ON; `=0` or `off` disables both title-`Close()` pre-replay and chunk pipelining).
#[inline]
pub(crate) fn early_replay_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var_os("PEGASUS_EARLY_REPLAY");
        let trimmed = raw
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
            .map(str::trim);
        let enabled = !matches!(trimmed, Some(s) if s == "0" || s.eq_ignore_ascii_case("off"));
        tracing::info!(
            flag = "PEGASUS_EARLY_REPLAY",
            enabled,
            min_cmds = early_replay_min_cmds(),
            "pegasus-gpu perf toggle"
        );
        enabled
    })
}

/// Pure eligibility predicate for title-`Close()` early background `CmdStream` pre-replay.
#[inline]
pub(crate) const fn is_early_replay_eligible(
    deferred_open: bool,
    stream_capturing: bool,
    has_pending_barriers: bool,
    has_gpu_work: bool,
    cmd_count: usize,
    min_cmds: usize,
    auto_async_eligible: bool,
) -> bool {
    deferred_open
        && stream_capturing
        && !has_pending_barriers
        && has_gpu_work
        && cmd_count >= min_cmds
        && !auto_async_eligible
}

const EARLY_IDLE: u8 = 0;
const EARLY_QUEUED: u8 = 1;
const EARLY_RUNNING: u8 = 2;
const EARLY_DONE: u8 = 3;

/// Runtime-adaptive `ExecuteCommandLists` chunk limit governed by Operation Chronos
/// (`O(1)` lock-free atomic read, clamped to hard safety bounds `1..=16`).
#[inline]
pub(crate) fn effective_exec_chunk_lists() -> usize {
    crate::chronos::flush_chunk_limit()
}

/// Returns whether a following micro-stream of `incoming_cmds` commands can merge onto
/// the active open host list carrying `current_cmds` across `current_streams` streams.
#[inline]
pub(crate) const fn can_merge_stream(
    current_cmds: usize,
    incoming_cmds: usize,
    current_streams: usize,
) -> bool {
    current_streams < MAX_MERGED_STREAMS
        && current_cmds.saturating_add(incoming_cmds) <= MAX_MERGED_CMDS
}

/// Runtime-aware stream-merge gate: uses expanded DAG caps when `PEGASUS_FG_DAG` is active
/// and falls back to baseline [`can_merge_stream`] when `PEGASUS_FG_DAG=0`.
#[inline]
pub(crate) fn can_merge_stream_effective(
    current_cmds: usize,
    incoming_cmds: usize,
    current_streams: usize,
) -> bool {
    if pegasus_framegraph::dag_enabled() {
        current_streams < MAX_MERGED_STREAMS_DAG
            && current_cmds.saturating_add(incoming_cmds) <= MAX_MERGED_CMDS_DAG
    } else {
        can_merge_stream(current_cmds, incoming_cmds, current_streams)
    }
}

/// Zero-allocation iterator yielding ordered, non-overlapping sub-ranges for
/// `ExecuteCommandLists` chunks, optionally using a `1 -> 2 -> 4 -> max_chunk`
/// progressive kickoff ramp to start GPU rasterization immediately while
/// subsequent chunks replay and close in parallel.
#[derive(Debug, Clone)]
pub(crate) struct ExecChunkIter {
    cur: usize,
    end: usize,
    next_step: usize,
    max_chunk: usize,
}

impl Iterator for ExecChunkIter {
    type Item = std::ops::Range<usize>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.cur >= self.end {
            return None;
        }
        let take = self.next_step.min(self.max_chunk);
        let chunk_end = self.cur.saturating_add(take).min(self.end);
        let out = self.cur..chunk_end;
        self.cur = chunk_end;
        if self.next_step < self.max_chunk {
            self.next_step = self.next_step.saturating_mul(2).min(self.max_chunk);
        }
        Some(out)
    }
}

/// Splits a `MainExec` list range into ordered, non-overlapping sub-ranges with zero
/// heap allocation.
///
/// When `early_kick` is active and `range.len() > 2`, ramps chunk sizes progressively
/// (`1 -> 2 -> 4 -> max_chunk`, clamped to `max_chunk`) so the opening host command list
/// fires onto the GPU immediately while `pegasus-submit` + `ReplayPool` close chunks 2+.
/// Otherwise emits uniform `max_chunk`-sized chunks with zero extra `ExecuteCommandLists` calls.
#[inline]
pub(crate) fn exec_chunks_ramp(
    range: std::ops::Range<usize>,
    max_chunk: usize,
    early_kick: bool,
) -> ExecChunkIter {
    let step = max_chunk.max(1);
    let next_step = if early_kick && range.len() > 2 && step > 1 {
        1
    } else {
        step
    };
    ExecChunkIter {
        cur: range.start,
        end: range.end,
        next_step,
        max_chunk: step,
    }
}

/// Splits a `MainExec` list range into ordered, non-overlapping sub-ranges of at most
/// `max_chunk` lists so `pegasus-submit` feeds steady GPU work instead of lump bursts.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn exec_chunks(
    range: std::ops::Range<usize>,
    max_chunk: usize,
) -> Vec<std::ops::Range<usize>> {
    exec_chunks_ramp(range, max_chunk, false).collect()
}

/// Root-argument address kind mirrored from `draw::sent::Arg`.
pub(crate) const ROOT_ARG_SRV: u8 = 0;
pub(crate) const ROOT_ARG_CBV: u8 = 1;
pub(crate) const ROOT_ARG_UAV: u8 = 2;
pub(crate) const ROOT_ARG_TABLE: u8 = 3;

/// Render-target view specification stored by resource index + optional descriptor,
/// allowing safe per-thread RTV heap materialization on the replaying thread.
#[derive(Clone)]
pub(crate) struct RtvSpec {
    /// `u32::MAX` denotes a typed null RTV (no backing `ID3D12Resource`).
    pub(crate) res_idx: u32,
    pub(crate) desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
}

/// Depth-stencil view specification stored by resource index + optional descriptor.
#[derive(Clone)]
pub(crate) struct DsvSpec {
    pub(crate) res_idx: u32,
    pub(crate) desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
}

/// Captured per-dispatch Phase 3/3C metadata and exact resource-access slice inside [`CmdStream`].
#[derive(Clone, Copy)]
struct DispatchMeta {
    cmd_idx: u32,
    tag: pegasus_framegraph::tags::FgPassTag,
    opaque_write: bool,
    has_writes: bool,
    reads_opaque: bool,
    accesses_complete: bool,
    access_start: u32,
    access_len: u16,
}

/// Captured scoped whole-buffer enhanced barrier referencing an interned resource in `CmdStream`.
#[derive(Clone, Copy)]
pub(crate) struct StreamBufferBarrier {
    res_idx: u32,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

/// Captured `cardzones` timestamp mark replayed onto the target host list.
pub(crate) struct ZoneMarkCmd {
    pub(crate) combined_key: u64,
    pub(crate) outer_scope: Option<&'static str>,
    pub(crate) label: Cow<'static, str>,
    pub(crate) is_list_open: bool,
}

/// Compact tagged command recorded into [`CmdStream`].
#[derive(Clone, Copy)]
pub(crate) enum StreamCmd {
    SetDescriptorHeaps {
        first: u32,
        count: u8,
    },
    SetRootSignature {
        compute: bool,
        idx: u32,
    },
    SetPipelineState(u32),
    SetRootAddress {
        compute: bool,
        kind: u8,
        param: u32,
        value: u64,
    },
    SetRootConstants {
        compute: bool,
        param: u32,
        first_word: u32,
        start: u32,
        count: u32,
    },
    SetRootConstant {
        compute: bool,
        param: u32,
        value: u32,
        offset: u32,
    },
    IASetPrimitiveTopology(i32),
    IASetVertexBuffers {
        start_slot: u32,
        first: u32,
        count: u32,
    },
    IASetIndexBuffer(Option<D3D12_INDEX_BUFFER_VIEW>),
    RSSetViewports {
        first: u32,
        count: u32,
    },
    RSSetScissorRects {
        first: u32,
        count: u32,
    },
    RSSetDepthBias {
        bias: f32,
        clamp: f32,
        slope: f32,
    },
    OMSetBlendFactor(Option<[f32; 4]>),
    OMSetStencilRef(u32),
    OMSetDepthBounds {
        low: f32,
        high: f32,
    },
    OMSetRenderTargets {
        first_rtv: u32,
        rtv_count: u8,
        dsv_idx: u32,
    },
    ClearRenderTargetView {
        rtv_idx: u32,
        color: [f32; 4],
        first_rect: u32,
        rect_count: u32,
        has_rects: bool,
    },
    ClearDepthStencilView {
        dsv_idx: u32,
        flags: i32,
        depth: f32,
        stencil: u8,
        first_rect: u32,
        rect_count: u32,
        has_rects: bool,
    },
    DrawInstanced {
        vtx: u32,
        inst: u32,
        start_vtx: u32,
        start_inst: u32,
    },
    DrawIndexedInstanced {
        idx: u32,
        inst: u32,
        start_idx: u32,
        base_vtx: i32,
        start_inst: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    ExecuteIndirect {
        is_graphics: bool,
        sig_idx: u32,
        max_count: u32,
        arg_res_idx: u32,
        arg_off: u64,
        count_res_idx: u32,
        count_off: u64,
    },
    EnhancedBarrier {
        g_first: u32,
        g_count: u32,
        b_first: u32,
        b_count: u32,
        t_first: u32,
        t_count: u32,
        bg_first: u32,
        bg_count: u16,
    },
    EnhancedBufferBarrier {
        b_first: u32,
        b_count: u32,
    },
    CopyBufferRegion {
        dst_idx: u32,
        dst_off: u64,
        src_idx: u32,
        src_off: u64,
        bytes: u64,
    },
    CopyResource {
        dst_idx: u32,
        src_idx: u32,
    },
    CardZoneMark {
        idx: u32,
    },
}

/// Reusable, allocation-amortized per-`HostList` micro-command stream.
#[derive(Default)]
pub(crate) struct CmdStream {
    cmds: Vec<StreamCmd>,
    heaps: Vec<ID3D12DescriptorHeap>,
    roots: Vec<ID3D12RootSignature>,
    psos: Vec<ID3D12PipelineState>,
    pso_shared: Vec<Option<std::sync::Arc<crate::pipeline::host::SharedPso>>>,
    sigs: Vec<ID3D12CommandSignature>,
    resources: Vec<ID3D12Resource>,
    dwords: Vec<u32>,
    vbvs: Vec<D3D12_VERTEX_BUFFER_VIEW>,
    viewports: Vec<D3D12_VIEWPORT>,
    rects: Vec<RECT>,
    rtvs: Vec<RtvSpec>,
    dsvs: Vec<DsvSpec>,
    globals: Vec<GlobalBarrier>,
    buffer_barriers: Vec<StreamBufferBarrier>,
    textures: Vec<TextureBarrier>,
    zones: Vec<ZoneMarkCmd>,
    /// Phase 3C: flat reusable arena of exact per-dispatch resource accesses captured at bind time.
    fg_accesses: Vec<pegasus_framegraph::dag::FgResAccess>,
    /// Phase 3C: flat reusable arena of resolved buffer targets backing pure-buffer global barriers.
    bg_targets: Vec<crate::shadow::BarrierTargetId>,
    /// True once any GPU work command (draw/dispatch/indirect/copy/clear/barrier) is pushed.
    has_gpu_work: bool,
    /// True once any graphics-pipeline command (draw/mesh/target/fixed-fn/clear) is pushed.
    has_graphics: bool,
    /// True if `OMSetRenderTargets` appeared before the first draw/mesh command.
    sets_targets_before_draw: bool,
    seen_draw: bool,
    /// Phase 3/3C active semantic tag, opacity flags, and bound access slice from `draw/bind.rs`.
    fg_tag: pegasus_framegraph::tags::FgPassTag,
    fg_dag_opaque_write: bool,
    fg_has_writes: bool,
    fg_reads_opaque: bool,
    fg_accesses_complete: bool,
    fg_bound_access_start: u32,
    fg_bound_access_len: u16,
    /// True if any bound pipeline in this stream can write arbitrary memory (`SLOT_MEMORY` / `SLOT_STRIDES`).
    has_hard_opaque_write: bool,
    /// True if this stream recorded at least one direct compute `Dispatch`.
    has_dispatch: bool,
    /// True if this stream recorded at least one compute `ExecuteIndirect`.
    has_compute_indirect: bool,
    /// Number of graphics draw commands (`DrawInstanced`, `DrawIndexedInstanced`,
    /// `DispatchMesh`, graphics `ExecuteIndirect`) captured in this stream.
    gfx_draws: u32,
    /// True if this stream recorded any `ExecuteIndirect`.
    has_indirect: bool,
    /// True if this stream recorded any `CopyResource`.
    has_copy_resource: bool,
    has_buffer_copy: bool,
    has_clear: bool,
    /// Fail-closed flag set whenever ANY command that can participate in DAG pruning,
    /// wave-packing, clear deduplication, or barrier analysis is recorded (`Dispatch`,
    /// compute `ExecuteIndirect`, clears, copies, or enhanced barriers). Pure-graphics /
    /// state-only streams leave this `false` and bypass `FgGraph` compilation directly.
    has_dag_ops: bool,
    /// Per-dispatch metadata & access slice snapshot for DAG compilation.
    dispatch_meta: Vec<DispatchMeta>,
}

// SAFETY: All COM interfaces stored in `CmdStream` are free-threaded D3D12 objects, and
// `TextureBarrier.texture` borrows an immutable `ID3D12Resource*` kept alive by the owning
// `HostList::named` map for the full lifetime of the submission flight.
unsafe impl Send for CmdStream {}

impl CmdStream {
    fn clear(&mut self) {
        self.cmds.clear();
        self.heaps.clear();
        self.roots.clear();
        self.psos.clear();
        self.pso_shared.clear();
        self.sigs.clear();
        self.resources.clear();
        self.dwords.clear();
        self.vbvs.clear();
        self.viewports.clear();
        self.rects.clear();
        self.rtvs.clear();
        self.dsvs.clear();
        self.globals.clear();
        self.buffer_barriers.clear();
        self.textures.clear();
        self.zones.clear();
        self.fg_accesses.clear();
        self.bg_targets.clear();
        self.has_gpu_work = false;
        self.has_graphics = false;
        self.sets_targets_before_draw = false;
        self.seen_draw = false;
        self.fg_tag = pegasus_framegraph::tags::FgPassTag::Unknown;
        self.fg_dag_opaque_write = false;
        self.fg_has_writes = false;
        self.fg_reads_opaque = false;
        self.fg_accesses_complete = false;
        self.fg_bound_access_start = 0;
        self.fg_bound_access_len = 0;
        self.has_hard_opaque_write = false;
        self.has_dispatch = false;
        self.has_compute_indirect = false;
        self.gfx_draws = 0;
        self.has_indirect = false;
        self.has_copy_resource = false;
        self.has_buffer_copy = false;
        self.has_clear = false;
        self.has_dag_ops = false;
        self.dispatch_meta.clear();
    }

    #[inline]
    fn push_cmd(&mut self, op: StreamCmd) {
        if is_dag_work_or_barrier(op) {
            self.has_dag_ops = true;
        }
        self.cmds.push(op);
    }

    /// Two independent partitions of the actual replay input. A stream with
    /// several kinds of work is charged once, in the priority order below.
    fn note_replay_volume(&self, cause: Event) {
        if !crate::direct_native::enabled() || self.cmds.is_empty() {
            return;
        }
        let shape = if self.has_dispatch || self.has_compute_indirect {
            Event::ComputeCmds
        } else if self.has_copy_resource || self.has_buffer_copy {
            Event::CopyCmds
        } else if self.has_clear {
            Event::ClearCmds
        } else if self.has_dag_ops {
            Event::BarrierCmds
        } else if self.gfx_draws != 0 {
            Event::GraphicsCmds
        } else {
            Event::OtherCmds
        };
        cause.add(self.len());
        shape.add(self.len());
    }

    #[inline]
    fn needs_dag_compile(&self) -> bool {
        self.has_dag_ops || pegasus_framegraph::hooks::has_hooks()
    }

    /// Resolves a physical resource pointer (`res_id`) inside `self.resources` in O(1)
    /// amortized time via `scratch.res_ptr_index` (lazily built once per stream only when
    /// `self.resources.len() > 8`, keeping NVIDIA and small streams at zero overhead).
    #[inline]
    fn find_resource_by_ptr<'a>(
        &'a self,
        res_id: u64,
        scratch: &mut ReplayScratch,
    ) -> Option<&'a ID3D12Resource> {
        if self.resources.len() <= 8 {
            return self.resources.iter().find(|r| r.as_raw() as u64 == res_id);
        }
        if !scratch.res_ptr_index_built {
            scratch.res_ptr_index.clear();
            scratch.res_ptr_index.reserve(self.resources.len());
            for (idx, r) in self.resources.iter().enumerate() {
                scratch.res_ptr_index.insert(r.as_raw() as u64, idx as u32);
            }
            scratch.res_ptr_index_built = true;
        }
        scratch
            .res_ptr_index
            .get(&res_id)
            .and_then(|&idx| self.resources.get(idx as usize))
    }

    #[inline]
    fn intern_tail<T: Interface + Clone>(table: &mut Vec<T>, item: &T) -> u32 {
        let raw = item.as_raw();
        let len = table.len();
        let start = len.saturating_sub(16);
        for idx in (start..len).rev() {
            if table[idx].as_raw() == raw {
                return idx as u32;
            }
        }
        let idx = len as u32;
        table.push(item.clone());
        idx
    }

    #[inline]
    fn intern_root(&mut self, root: &ID3D12RootSignature) -> u32 {
        Self::intern_tail(&mut self.roots, root)
    }

    #[inline]
    fn intern_pso(&mut self, pso: &ID3D12PipelineState) -> u32 {
        let before = self.psos.len();
        let idx = Self::intern_tail(&mut self.psos, pso);
        if self.psos.len() > before {
            self.pso_shared.push(None);
        }
        idx
    }

    #[inline]
    fn intern_pso_shared(
        &mut self,
        shared: &std::sync::Arc<crate::pipeline::host::SharedPso>,
    ) -> u32 {
        let before = self.psos.len();
        let idx = Self::intern_tail(&mut self.psos, &shared.pso);
        if self.psos.len() > before {
            self.pso_shared.push(Some(std::sync::Arc::clone(shared)));
        } else if let Some(slot) = self.pso_shared.get_mut(idx as usize)
            && slot.is_none()
        {
            *slot = Some(std::sync::Arc::clone(shared));
        }
        idx
    }

    #[inline]
    fn intern_sig(&mut self, sig: &ID3D12CommandSignature) -> u32 {
        Self::intern_tail(&mut self.sigs, sig)
    }

    #[inline]
    fn intern_resource(&mut self, res: &ID3D12Resource) -> u32 {
        Self::intern_tail(&mut self.resources, res)
    }

    #[inline]
    fn len(&self) -> usize {
        self.cmds.len()
    }

    /// Only adjacent, standalone globals in this recording can share a wait.
    /// A global covers aliases too. Never infer independence from resource pointers,
    /// carry a wait through a command (including a marker), or consult replay state
    /// shared by multiple lists. Native recording materializes and ends this stream.
    #[cfg_attr(not(test), allow(dead_code))]
    fn push_barrier(&mut self, globals: &[GlobalBarrier], textures: &[TextureBarrier], diet: bool) {
        self.push_barrier_all(globals, &[], &[], textures, diet, false);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn push_barrier_all(
        &mut self,
        globals: &[GlobalBarrier],
        buffer_hosts: &[ID3D12Resource],
        buffers: &[BufferBarrier],
        textures: &[TextureBarrier],
        diet: bool,
        compute: bool,
    ) {
        self.push_barrier_all_tagged(globals, buffer_hosts, buffers, textures, &[], diet, compute);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_barrier_all_tagged(
        &mut self,
        globals: &[GlobalBarrier],
        buffer_hosts: &[ID3D12Resource],
        buffers: &[BufferBarrier],
        textures: &[TextureBarrier],
        bg_targets: &[crate::shadow::BarrierTargetId],
        diet: bool,
        compute: bool,
    ) {
        self.has_dag_ops = true;
        if diet
            && buffers.is_empty()
            && textures.is_empty()
            && let [next] = globals
            && let Some(StreamCmd::EnhancedBarrier {
                g_first,
                g_count: 1,
                b_count: 0,
                t_count: 0,
                bg_first,
                bg_count,
                ..
            }) = self.cmds.last().copied()
        {
            let prev = &mut self.globals[g_first as usize];
            // Retain one original scope verbatim. Even identical waits must
            // pass the queue and marker checks before dropping a command.
            let prev_covers = prev.covers_adjacent(next);
            let next_covers = !prev_covers && next.covers_adjacent(prev);
            if prev_covers || next_covers {
                if next_covers {
                    *prev = *next;
                }
                // Soundness: if EITHER coalesced global barrier is untagged (covers arbitrary
                // resources), the merged barrier MUST become untagged (`bg_count = 0`). If BOTH
                // are tagged pure-buffer globals, union their target resource sets!
                if bg_count == 0 || bg_targets.is_empty() {
                    if let Some(StreamCmd::EnhancedBarrier { bg_count: bc, .. }) =
                        self.cmds.last_mut()
                    {
                        *bc = 0;
                    }
                    return;
                }
                let prev_end = bg_first as usize + usize::from(bg_count);
                if prev_end == self.bg_targets.len() {
                    let mut combined = usize::from(bg_count);
                    let mut overflowed = false;
                    for &t in bg_targets {
                        let dup =
                            self.bg_targets[bg_first as usize..self.bg_targets.len()].contains(&t);
                        if dup {
                            continue;
                        }
                        if combined >= 32 {
                            overflowed = true;
                            break;
                        }
                        self.bg_targets.push(t);
                        combined += 1;
                    }
                    if let Some(StreamCmd::EnhancedBarrier { bg_count: bc, .. }) =
                        self.cmds.last_mut()
                    {
                        *bc = if overflowed { 0 } else { combined as u16 };
                    }
                } else if let Some(StreamCmd::EnhancedBarrier { bg_count: bc, .. }) =
                    self.cmds.last_mut()
                {
                    *bc = 0;
                }
                return;
            }
        }
        if diet
            && globals.is_empty()
            && textures.is_empty()
            && !buffers.is_empty()
            && let Some(StreamCmd::EnhancedBarrier {
                g_count: 0,
                b_first,
                b_count,
                t_count: 0,
                ..
            }) = self.cmds.last().copied()
            && (b_first + b_count) as usize == self.buffer_barriers.len()
        {
            let prev_start = b_first as usize;
            let prev_end = self.buffer_barriers.len();
            // Verify every duplicate-resource pair can merge cleanly before mutating,
            // preserving `#1334` without ever leaving a partially fused command.
            let mut can_fuse = true;
            for (res, b) in buffer_hosts.iter().zip(buffers) {
                let raw = res.as_raw();
                if let Some(prev_b) = self.buffer_barriers[prev_start..prev_end]
                    .iter()
                    .find(|pb| self.resources[pb.res_idx as usize].as_raw() == raw)
                {
                    let mut probe = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                        prev_b.sync_before,
                        prev_b.sync_after,
                        prev_b.access_before,
                        prev_b.access_after,
                    );
                    if !pegasus_framegraph::hazard::merge_same_resource_barrier(
                        &mut probe,
                        b.desc(),
                        compute,
                        false,
                    ) {
                        can_fuse = false;
                        break;
                    }
                }
            }
            if can_fuse {
                let mut coalesced = 0u64;
                for (res, b) in buffer_hosts.iter().zip(buffers) {
                    let raw = res.as_raw();
                    if let Some(pos) = self.buffer_barriers[prev_start..]
                        .iter()
                        .position(|pb| self.resources[pb.res_idx as usize].as_raw() == raw)
                    {
                        let pb = &mut self.buffer_barriers[prev_start + pos];
                        let mut merged = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                            pb.sync_before,
                            pb.sync_after,
                            pb.access_before,
                            pb.access_after,
                        );
                        let ok = pegasus_framegraph::hazard::merge_same_resource_barrier(
                            &mut merged,
                            b.desc(),
                            compute,
                            false,
                        );
                        debug_assert!(ok);
                        pb.sync_before = merged.sync_before;
                        pb.sync_after = merged.sync_after;
                        pb.access_before = merged.access_before;
                        pb.access_after = merged.access_after;
                        coalesced += 1;
                    } else {
                        let res_idx = self.intern_resource(res);
                        self.buffer_barriers.push(StreamBufferBarrier {
                            res_idx,
                            sync_before: b.sync_before,
                            sync_after: b.sync_after,
                            access_before: b.access_before,
                            access_after: b.access_after,
                        });
                    }
                }
                if let Some(StreamCmd::EnhancedBarrier { b_count, .. }) = self.cmds.last_mut() {
                    *b_count = (self.buffer_barriers.len() - prev_start) as u32;
                }
                if coalesced > 0 {
                    pegasus_framegraph::record_buf_barriers_coalesced(coalesced);
                }
                return;
            }
        }
        let g_first = self.globals.len() as u32;
        self.globals.extend_from_slice(globals);
        let b_first = self.buffer_barriers.len() as u32;
        for (res, b) in buffer_hosts.iter().zip(buffers) {
            let res_idx = self.intern_resource(res);
            self.buffer_barriers.push(StreamBufferBarrier {
                res_idx,
                sync_before: b.sync_before,
                sync_after: b.sync_after,
                access_before: b.access_before,
                access_after: b.access_after,
            });
        }
        let b_count = self.buffer_barriers.len() as u32 - b_first;
        let t_first = self.textures.len() as u32;
        self.textures.extend_from_slice(textures);
        let (bg_first, bg_count) = if globals.len() == 1
            && b_count == 0
            && textures.is_empty()
            && !bg_targets.is_empty()
            && bg_targets.len() <= u16::MAX as usize
        {
            let first = self.bg_targets.len() as u32;
            self.bg_targets.extend_from_slice(bg_targets);
            (first, bg_targets.len() as u16)
        } else {
            (0, 0)
        };
        self.push_cmd(StreamCmd::EnhancedBarrier {
            g_first,
            g_count: globals.len() as u32,
            b_first,
            b_count,
            t_first,
            t_count: textures.len() as u32,
            bg_first,
            bg_count,
        });
    }

    /// Replays all captured commands onto `target` while updating `tracker` to elide
    /// redundant descriptor-heap, root-signature, and pipeline-state bindings across
    /// merged streams.
    ///
    /// When Phase 3 `PEGASUS_FG_DAG` is active, compiles buffered segments through the
    /// thread-local O(N) `FgGraph` DAG compiler (barrier pruning, duplicate-clear pruning,
    /// in-order barrier-free SM wave packing, wave-boundary barrier batching, and
    /// cross-list Render-Pass continuity fusion). Setting `PEGASUS_FG_DAG=0` bypasses
    /// directly to the Phase 1 linear replay loop at zero cost.
    pub(crate) fn replay_onto(
        &self,
        target: &crate::host::HostList,
        tracker: &mut ReplayTracker,
        is_merged_segment: bool,
        has_prior_work: bool,
        has_following_work: bool,
    ) {
        if self.cmds.is_empty() {
            return;
        }
        let mut scratch = ReplayScratch::take_tls();
        self.replay_onto_with_scratch(
            target,
            tracker,
            &mut scratch,
            is_merged_segment,
            has_prior_work,
            has_following_work,
        );
        scratch.return_tls();
    }

    fn replay_onto_with_scratch(
        &self,
        target: &crate::host::HostList,
        tracker: &mut ReplayTracker,
        scratch: &mut ReplayScratch,
        is_merged_segment: bool,
        has_prior_work: bool,
        has_following_work: bool,
    ) {
        if self.cmds.is_empty() {
            return;
        }
        let cmd = target.raw_d3d_list();
        let cmd_v7 = target.raw_d3d_list_v7();
        let compute_type = target.is_compute_type();

        // Preserve fresh-command-list OM defaults when appending a graphics stream
        // onto a previously recorded command list.
        if is_merged_segment && self.has_graphics && !compute_type {
            tracker.reset_om_boundary(target, cmd, cmd_v7, !self.sets_targets_before_draw);
        }

        let sanitize_barriers = has_prior_work || has_following_work;
        let dag_enabled = pegasus_framegraph::dag_enabled();

        let graph = dag_enabled && self.needs_dag_compile();
        crate::direct_native::note_replay(self.len(), graph, is_merged_segment);
        if graph {
            self.replay_onto_dag(
                target,
                cmd,
                cmd_v7,
                compute_type,
                tracker,
                scratch,
                is_merged_segment,
                has_prior_work,
                has_following_work,
                sanitize_barriers,
            );
            return;
        }

        for &op in &self.cmds {
            self.replay_single_cmd(
                op,
                target,
                cmd,
                cmd_v7,
                tracker,
                scratch,
                is_merged_segment,
                has_prior_work,
                has_following_work,
                sanitize_barriers,
                dag_enabled,
            );
        }
    }

    /// Populates `graph` from all captured commands, per-dispatch exact resource accesses,
    /// indirect argument-buffer reads, and tagged pure-buffer global barriers in `self`.
    fn build_dag_into(&self, graph: &mut pegasus_framegraph::dag::FgGraph) {
        use pegasus_framegraph::dag::{FgNodeKind, FgResAccess};
        use pegasus_framegraph::hazard::{access as fg_a, sync as fg_s};
        use pegasus_framegraph::tags::FgPassTag;

        thread_local! {
            static ACCESS_SCRATCH: std::cell::RefCell<Vec<FgResAccess>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }

        let mut dispatch_cursor = 0usize;
        let mut lookup_dispatch_meta = |cmd_idx: u32| -> DispatchMeta {
            while dispatch_cursor < self.dispatch_meta.len()
                && self.dispatch_meta[dispatch_cursor].cmd_idx < cmd_idx
            {
                dispatch_cursor += 1;
            }
            if dispatch_cursor < self.dispatch_meta.len()
                && self.dispatch_meta[dispatch_cursor].cmd_idx == cmd_idx
            {
                let meta = self.dispatch_meta[dispatch_cursor];
                dispatch_cursor += 1;
                meta
            } else {
                // Fail closed when no bind metadata was captured for this dispatch.
                DispatchMeta {
                    cmd_idx,
                    tag: FgPassTag::Unknown,
                    opaque_write: true,
                    has_writes: true,
                    reads_opaque: true,
                    accesses_complete: false,
                    access_start: 0,
                    access_len: 0,
                }
            }
        };

        graph.clear();

        for (idx, &op) in self.cmds.iter().enumerate() {
            let idx_u32 = idx as u32;
            match op {
                // Pure CPU-side state setters and timestamp marks are replayed in exact
                // monotonic program order via `state_cursor` ahead of each surviving node.
                StreamCmd::SetDescriptorHeaps { .. }
                | StreamCmd::SetRootSignature { .. }
                | StreamCmd::SetPipelineState(_)
                | StreamCmd::SetRootAddress { .. }
                | StreamCmd::SetRootConstants { .. }
                | StreamCmd::SetRootConstant { .. }
                | StreamCmd::IASetPrimitiveTopology(_)
                | StreamCmd::IASetVertexBuffers { .. }
                | StreamCmd::IASetIndexBuffer(_)
                | StreamCmd::RSSetViewports { .. }
                | StreamCmd::RSSetScissorRects { .. }
                | StreamCmd::RSSetDepthBias { .. }
                | StreamCmd::OMSetBlendFactor(_)
                | StreamCmd::OMSetStencilRef(_)
                | StreamCmd::OMSetDepthBounds { .. }
                | StreamCmd::OMSetRenderTargets { .. }
                | StreamCmd::CardZoneMark { .. } => {}

                // Graphics draws stay strictly sequential (Phase 4 handles draw bucketing).
                StreamCmd::DrawInstanced { .. }
                | StreamCmd::DrawIndexedInstanced { .. }
                | StreamCmd::DispatchMesh { .. } => {
                    graph.push_node(
                        FgNodeKind::GraphicsPass,
                        FgPassTag::Unknown,
                        false,
                        false,
                        idx_u32,
                        1,
                        &[],
                    );
                }

                // Compute dispatch: wall on `OpaqueWriteFence` / untracked writes;
                // carries exact captured SRV/UAV/CBV accesses when Phase 3C resolved them.
                StreamCmd::Dispatch { .. } => {
                    let meta = lookup_dispatch_meta(idx_u32);
                    let kind = if meta.opaque_write {
                        FgNodeKind::OpaqueWriteFence
                    } else {
                        FgNodeKind::Dispatch
                    };
                    let start = meta.access_start as usize;
                    let end = start + usize::from(meta.access_len);
                    let accesses = if meta.access_len > 0 && end <= self.fg_accesses.len() {
                        &self.fg_accesses[start..end]
                    } else {
                        &[]
                    };
                    graph.push_node_classified(
                        kind,
                        meta.tag,
                        meta.opaque_write,
                        meta.has_writes,
                        meta.reads_opaque,
                        meta.accesses_complete,
                        idx_u32,
                        1,
                        accesses,
                    );
                }

                // Indirect draw/dispatch: graphics stays `GraphicsPass`; compute injects
                // whole-resource `INDIRECT_ARGUMENT` reads on `arg_buf` (and `count_buf`) so
                // an `IndirectDispatch` NEVER packs into its argument-buffer producer's wave.
                StreamCmd::ExecuteIndirect {
                    is_graphics,
                    arg_res_idx,
                    count_res_idx,
                    ..
                } => {
                    if is_graphics {
                        graph.push_node(
                            FgNodeKind::GraphicsPass,
                            FgPassTag::Unknown,
                            false,
                            false,
                            idx_u32,
                            1,
                            &[],
                        );
                    } else {
                        let meta = lookup_dispatch_meta(idx_u32);
                        let arg_id = self
                            .resources
                            .get(arg_res_idx as usize)
                            .map_or(0, |r| r.as_raw() as u64);
                        let count_id = if count_res_idx == u32::MAX {
                            0
                        } else {
                            self.resources
                                .get(count_res_idx as usize)
                                .map_or(0, |r| r.as_raw() as u64)
                        };
                        let missing_arg =
                            arg_id == 0 || (count_res_idx != u32::MAX && count_id == 0);
                        if meta.opaque_write || missing_arg {
                            graph.push_node_tracked(
                                FgNodeKind::OpaqueWriteFence,
                                meta.tag,
                                true,
                                true,
                                false,
                                idx_u32,
                                1,
                                &[],
                            );
                        } else {
                            ACCESS_SCRATCH.with_borrow_mut(|bufs| {
                                bufs.clear();
                                let start = meta.access_start as usize;
                                let end = start + usize::from(meta.access_len);
                                if meta.access_len > 0 && end <= self.fg_accesses.len() {
                                    bufs.extend_from_slice(&self.fg_accesses[start..end]);
                                }
                                bufs.push(FgResAccess::buffer(
                                    arg_id,
                                    false,
                                    fg_s::EXECUTE_INDIRECT | fg_s::COMPUTE_SHADING,
                                    fg_a::INDIRECT_ARGUMENT | fg_a::SHADER_RESOURCE,
                                ));
                                if count_id != 0 {
                                    bufs.push(FgResAccess::buffer(
                                        count_id,
                                        false,
                                        fg_s::EXECUTE_INDIRECT | fg_s::COMPUTE_SHADING,
                                        fg_a::INDIRECT_ARGUMENT | fg_a::SHADER_RESOURCE,
                                    ));
                                }
                                graph.push_node_classified(
                                    FgNodeKind::IndirectDispatch,
                                    meta.tag,
                                    false,
                                    meta.has_writes,
                                    meta.reads_opaque,
                                    meta.accesses_complete,
                                    idx_u32,
                                    1,
                                    bufs,
                                );
                            });
                        }
                    }
                }

                // Buffer copies carry exact physical `(src, dst)` resource pointers & byte spans.
                StreamCmd::CopyBufferRegion {
                    dst_idx,
                    dst_off,
                    src_idx,
                    src_off,
                    bytes,
                } => {
                    let dst_id = self.resources[dst_idx as usize].as_raw() as u64;
                    let src_id = self.resources[src_idx as usize].as_raw() as u64;
                    if dst_id == 0 || src_id == 0 {
                        graph.push_node_tracked(
                            FgNodeKind::OpaqueWriteFence,
                            FgPassTag::Unknown,
                            true,
                            true,
                            false,
                            idx_u32,
                            1,
                            &[],
                        );
                    } else {
                        let accesses = [
                            FgResAccess::buffer_range(
                                src_id,
                                src_off,
                                bytes,
                                false,
                                fg_s::COPY,
                                fg_a::COPY_SOURCE,
                            ),
                            FgResAccess::buffer_range(
                                dst_id,
                                dst_off,
                                bytes,
                                true,
                                fg_s::COPY,
                                fg_a::COPY_DEST,
                            ),
                        ];
                        graph.push_node_tracked(
                            FgNodeKind::Copy,
                            FgPassTag::Unknown,
                            false,
                            false,
                            true,
                            idx_u32,
                            1,
                            &accesses,
                        );
                    }
                }

                // Whole-resource copies may involve texture aliases or layout transitions; keep
                // `accesses_complete = false` so barriers are never absorbed across `CopyResource`.
                StreamCmd::CopyResource { dst_idx, src_idx } => {
                    let dst_id = self.resources[dst_idx as usize].as_raw() as u64;
                    let src_id = self.resources[src_idx as usize].as_raw() as u64;
                    let accesses = [
                        FgResAccess::buffer(src_id, false, fg_s::COPY, fg_a::COPY_SOURCE),
                        FgResAccess::buffer(dst_id, true, fg_s::COPY, fg_a::COPY_DEST),
                    ];
                    graph.push_node_tracked(
                        FgNodeKind::Copy,
                        FgPassTag::Unknown,
                        false,
                        false,
                        false,
                        idx_u32,
                        1,
                        &accesses,
                    );
                }

                // Whole-target clears carry a deterministic fingerprint for Pass 1 dedup;
                // partial-rect clears pass `0` and are never elided.
                StreamCmd::ClearRenderTargetView {
                    rtv_idx,
                    color,
                    has_rects,
                    ..
                } => {
                    let spec = &self.rtvs[rtv_idx as usize];
                    let res_id = if spec.res_idx != u32::MAX {
                        self.resources[spec.res_idx as usize].as_raw() as u64
                    } else {
                        0
                    };
                    let fp = if has_rects || res_id == 0 {
                        0
                    } else {
                        clear_rtv_fingerprint(res_id, spec.desc.as_ref(), color)
                    };
                    graph.push_clear(
                        FgPassTag::Unknown,
                        res_id,
                        fp,
                        fg_s::RENDER_TARGET,
                        fg_a::RENDER_TARGET,
                        idx_u32,
                        1,
                    );
                }
                StreamCmd::ClearDepthStencilView {
                    dsv_idx,
                    flags,
                    depth,
                    stencil,
                    has_rects,
                    ..
                } => {
                    let spec = &self.dsvs[dsv_idx as usize];
                    let res_id = if spec.res_idx != u32::MAX {
                        self.resources[spec.res_idx as usize].as_raw() as u64
                    } else {
                        0
                    };
                    let fp = if has_rects || res_id == 0 {
                        0
                    } else {
                        clear_dsv_fingerprint(res_id, spec.desc.as_ref(), flags, depth, stencil)
                    };
                    graph.push_clear(
                        FgPassTag::Unknown,
                        res_id,
                        fp,
                        fg_s::DEPTH_STENCIL,
                        fg_a::DEPTH_WRITE,
                        idx_u32,
                        1,
                    );
                }

                // Enhanced barriers: any texture barrier or heterogeneous multi-barrier stays
                // a hard wall so exact texture ranges/layouts replay verbatim; homogeneous
                // scoped buffer barriers and tagged pure-buffer globals participate in Pass 1/2
                // pruning & SM wave packing.
                StreamCmd::EnhancedBarrier {
                    g_first,
                    g_count,
                    b_first,
                    b_count,
                    t_first,
                    t_count,
                    bg_first,
                    bg_count,
                } => {
                    let gs = &self.globals[g_first as usize..g_first as usize + g_count as usize];
                    let bs = &self.buffer_barriers
                        [b_first as usize..b_first as usize + b_count as usize];
                    let ts = &self.textures[t_first as usize..t_first as usize + t_count as usize];
                    if !ts.is_empty() || (!gs.is_empty() && !bs.is_empty()) || gs.len() > 1 {
                        graph.push_barrier(
                            !gs.is_empty(),
                            fg_s::ALL,
                            fg_s::ALL,
                            fg_a::COMMON,
                            fg_a::COMMON,
                            true,
                            idx_u32,
                            1,
                            &[],
                        );
                    } else if let [g] = gs {
                        let ([sb, sa], [ab, aa]) = g.parts();
                        let bg_end = bg_first as usize + usize::from(bg_count);
                        if bg_count > 0 && bg_end <= self.bg_targets.len() {
                            ACCESS_SCRATCH.with_borrow_mut(|bufs| {
                                bufs.clear();
                                for &t in &self.bg_targets[bg_first as usize..bg_end] {
                                    bufs.push(FgResAccess::buffer_range(
                                        t.res_id, t.offset, t.size, false, sa, aa,
                                    ));
                                }
                                graph.push_buffer_global_barrier(sb, sa, ab, aa, idx_u32, 1, bufs);
                            });
                        } else {
                            graph.push_barrier(true, sb, sa, ab, aa, false, idx_u32, 1, &[]);
                        }
                    } else if !bs.is_empty() {
                        let first = bs[0];
                        let homogeneous = bs.iter().all(|b| {
                            b.sync_before == first.sync_before
                                && b.sync_after == first.sync_after
                                && b.access_before == first.access_before
                                && b.access_after == first.access_after
                        });
                        if homogeneous {
                            ACCESS_SCRATCH.with_borrow_mut(|bufs| {
                                bufs.clear();
                                for b in bs {
                                    let id = self.resources[b.res_idx as usize].as_raw() as u64;
                                    bufs.push(FgResAccess::buffer(
                                        id,
                                        false,
                                        b.sync_after,
                                        b.access_after,
                                    ));
                                }
                                graph.push_barrier(
                                    false,
                                    first.sync_before,
                                    first.sync_after,
                                    first.access_before,
                                    first.access_after,
                                    false,
                                    idx_u32,
                                    1,
                                    bufs,
                                );
                            });
                        } else {
                            graph.push_barrier(
                                false,
                                fg_s::ALL,
                                fg_s::ALL,
                                fg_a::COMMON,
                                fg_a::COMMON,
                                true,
                                idx_u32,
                                1,
                                &[],
                            );
                        }
                    }
                }
                StreamCmd::EnhancedBufferBarrier { b_first, b_count } => {
                    let bs = &self.buffer_barriers
                        [b_first as usize..b_first as usize + b_count as usize];
                    if !bs.is_empty() {
                        let first = bs[0];
                        let homogeneous = bs.iter().all(|b| {
                            b.sync_before == first.sync_before
                                && b.sync_after == first.sync_after
                                && b.access_before == first.access_before
                                && b.access_after == first.access_after
                        });
                        if homogeneous {
                            ACCESS_SCRATCH.with_borrow_mut(|bufs| {
                                bufs.clear();
                                for b in bs {
                                    let id = self.resources[b.res_idx as usize].as_raw() as u64;
                                    bufs.push(FgResAccess::buffer(
                                        id,
                                        false,
                                        b.sync_after,
                                        b.access_after,
                                    ));
                                }
                                graph.push_barrier(
                                    false,
                                    first.sync_before,
                                    first.sync_after,
                                    first.access_before,
                                    first.access_after,
                                    false,
                                    idx_u32,
                                    1,
                                    bufs,
                                );
                            });
                        } else {
                            graph.push_barrier(
                                false,
                                fg_s::ALL,
                                fg_s::ALL,
                                fg_a::COMMON,
                                fg_a::COMMON,
                                true,
                                idx_u32,
                                1,
                                &[],
                            );
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn replay_onto_dag(
        &self,
        target: &crate::host::HostList,
        cmd: &ID3D12GraphicsCommandList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        compute_type: bool,
        tracker: &mut ReplayTracker,
        scratch: &mut ReplayScratch,
        is_merged_segment: bool,
        has_prior_work: bool,
        has_following_work: bool,
        sanitize_barriers: bool,
    ) {
        use pegasus_framegraph::dag::{FgGraph, FgPlanOp};

        thread_local! {
            static REPLAY_DAG: std::cell::RefCell<FgGraph> =
                std::cell::RefCell::new(FgGraph::new());
        }

        scratch.res_ptr_index_built = false;

        REPLAY_DAG.with_borrow_mut(|graph| {
            self.build_dag_into(graph);

            let wave_pack = pegasus_framegraph::dag_wave_pack_enabled();
            let prefer_global = !pegasus_framegraph::scoped_barriers_enabled();
            let initial_dom = tracker.barrier_coalescer.active_global_dom();
            let plan = graph.compile_in_order_aegis_v2(
                compute_type,
                wave_pack,
                prefer_global,
                initial_dom,
            );
            let stats = plan.stats;
            if stats.nodes_compiled > 0 {
                pegasus_framegraph::record_dag_compile(
                    u64::from(stats.nodes_compiled),
                    u64::from(stats.waves_packed),
                    u64::from(stats.barriers_pruned + stats.clears_pruned),
                    u64::from(stats.opaque_fences),
                );
            }
            if stats.compute_nodes_tracked > 0 || stats.buffer_globals_pruned > 0 {
                pegasus_framegraph::record_dag_wave_pack(
                    u64::from(stats.compute_nodes_tracked),
                    u64::from(stats.buffer_globals_pruned),
                );
            }
            if stats.uav_barriers_elided > 0 {
                pegasus_framegraph::record_dag_uav_elided(u64::from(stats.uav_barriers_elided));
            }

            // `compile_in_order` guarantees surviving nodes appear in strictly increasing
            // `payload_start` order, so a single monotonic `state_cursor` replays every
            // preceding state-setting / `CardZoneMark` command in exact original order while
            // skipping pruned or wave-fused DAG work/barrier commands.
            let nodes = plan.nodes;
            let mut state_cursor = 0usize;
            for op in plan.ops {
                match op {
                    FgPlanOp::Node(node_idx) => {
                        let cmd_idx = nodes[*node_idx as usize].payload_start as usize;
                        while state_cursor < cmd_idx {
                            let cmd_op = self.cmds[state_cursor];
                            state_cursor += 1;
                            if is_dag_node_cmd(cmd_op) {
                                continue;
                            }
                            self.replay_single_cmd(
                                cmd_op,
                                target,
                                cmd,
                                cmd_v7,
                                tracker,
                                scratch,
                                is_merged_segment,
                                has_prior_work,
                                has_following_work,
                                sanitize_barriers,
                                true,
                            );
                        }
                        self.replay_single_cmd(
                            self.cmds[cmd_idx],
                            target,
                            cmd,
                            cmd_v7,
                            tracker,
                            scratch,
                            is_merged_segment,
                            has_prior_work,
                            has_following_work,
                            sanitize_barriers,
                            true,
                        );
                        if state_cursor <= cmd_idx {
                            state_cursor = cmd_idx + 1;
                        }
                    }
                    FgPlanOp::WaveBarrier { start, len } => {
                        let slice =
                            &plan.barriers[*start as usize..(*start as usize + *len as usize)];
                        self.emit_wave_barriers(
                            target,
                            cmd_v7,
                            compute_type,
                            tracker,
                            scratch,
                            slice,
                        );
                    }
                    FgPlanOp::CustomDispatch(_) => {
                        // Cold-wire hook dispatch placeholder (future Direct RT / ReSTIR passes).
                    }
                }
            }

            // Replay any trailing non-DAG state-setting or `CardZoneMark` commands after the
            // final surviving node so cross-segment D3D12 bindings remain intact for merged followers.
            while state_cursor < self.cmds.len() {
                let cmd_op = self.cmds[state_cursor];
                state_cursor += 1;
                if is_dag_node_cmd(cmd_op) {
                    continue;
                }
                self.replay_single_cmd(
                    cmd_op,
                    target,
                    cmd,
                    cmd_v7,
                    tracker,
                    scratch,
                    is_merged_segment,
                    has_prior_work,
                    has_following_work,
                    sanitize_barriers,
                    true,
                );
            }
        });
        scratch.res_ptr_index_built = false;
    }

    fn emit_wave_barriers(
        &self,
        target: &crate::host::HostList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        compute_type: bool,
        tracker: &mut ReplayTracker,
        scratch: &mut ReplayScratch,
        barriers_in: &[pegasus_framegraph::dag::FgEmittedBarrier],
    ) {
        if barriers_in.is_empty() {
            return;
        }
        tracker.invalidate_targets();
        scratch.wave_globals.clear();
        scratch.buf_barriers.clear();
        let scoped = pegasus_framegraph::scoped_barriers_enabled();
        fn push_global(
            scratch: &mut ReplayScratch,
            compute_type: bool,
            b: &pegasus_framegraph::dag::FgEmittedBarrier,
        ) {
            let raw = GlobalBarrier::from_parts(
                [b.sync_before, b.sync_after],
                [b.access_before, b.access_after],
            );
            scratch
                .wave_globals
                .push(if compute_type { raw.for_compute() } else { raw });
        }
        fn push_buf(
            target: &crate::host::HostList,
            scratch: &mut ReplayScratch,
            compute_type: bool,
            res: &ID3D12Resource,
            b: &pegasus_framegraph::dag::FgEmittedBarrier,
        ) {
            let raw_ptr = res.as_raw() as usize;
            let candidate = BufferBarrier::whole(
                res,
                [b.sync_before, b.sync_after],
                [b.access_before, b.access_after],
                compute_type,
            );
            if let Some(prev) = scratch
                .buf_barriers
                .iter_mut()
                .find(|e| e.resource_ptr() == raw_ptr)
            {
                let mut merged = prev.desc();
                if pegasus_framegraph::hazard::merge_same_resource_barrier(
                    &mut merged,
                    candidate.desc(),
                    compute_type,
                    false,
                ) {
                    prev.set_desc(merged);
                } else {
                    scratch.wave_globals.push(candidate.as_global());
                }
            } else {
                target.keep_barrier_buffer(res);
                scratch.buf_barriers.push(candidate);
            }
        }
        for b in barriers_in {
            if b.res_id == 0 || !scoped {
                push_global(scratch, compute_type, b);
            } else {
                match crate::heapfeed::expand_fed_wave_barrier(b.res_id) {
                    crate::heapfeed::FedWaveExpansion::Exact(resolved) => {
                        for res in resolved.into_iter_owned() {
                            push_buf(target, scratch, compute_type, &res, b);
                        }
                    }
                    crate::heapfeed::FedWaveExpansion::FallbackGlobal => {
                        push_global(scratch, compute_type, b);
                    }
                    crate::heapfeed::FedWaveExpansion::NotFed => {
                        if let Some(res) = self.find_resource_by_ptr(b.res_id, scratch) {
                            push_buf(target, scratch, compute_type, res, b);
                        } else {
                            push_global(scratch, compute_type, b);
                        }
                    }
                }
            }
        }
        coalesce_globals(&mut scratch.wave_globals, compute_type);
        if crate::perf_flags::opt_prune_redundant_barriers() {
            let (pg, pr) = tracker.barrier_coalescer.push_all(
                &scratch.wave_globals,
                &scratch.buf_barriers,
                &[],
                compute_type,
                |gs, bs, ts| {
                    barriers::record_all_raw(cmd_v7, gs, bs, ts);
                },
            );
            barriers::record_pruned_globals(pg);
            barriers::record_pruned_noop_resource_barriers(pr);
            return;
        }
        barriers::record_all_raw(cmd_v7, &scratch.wave_globals, &scratch.buf_barriers, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    fn replay_single_cmd(
        &self,
        op: StreamCmd,
        target: &crate::host::HostList,
        cmd: &ID3D12GraphicsCommandList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        tracker: &mut ReplayTracker,
        scratch: &mut ReplayScratch,
        is_merged_segment: bool,
        has_prior_work: bool,
        has_following_work: bool,
        sanitize_barriers: bool,
        dag_elisions: bool,
    ) {
        match op {
            StreamCmd::SetDescriptorHeaps { first, count } => {
                let slice = &self.heaps[first as usize..first as usize + usize::from(count)];
                let mut raw_pair = [0usize; 2];
                for (i, h) in slice.iter().enumerate().take(2) {
                    raw_pair[i] = h.as_raw() as usize;
                }
                if tracker.try_elide_heaps(count, raw_pair) {
                    STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let mut opt_heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
                for (i, h) in slice.iter().enumerate().take(2) {
                    opt_heaps[i] = Some(h.clone());
                }
                // SAFETY: `cmd` is open and heaps are refcounted in `self.heaps`.
                unsafe { cmd.SetDescriptorHeaps(&opt_heaps[..usize::from(count)]) };
            }
            StreamCmd::SetRootSignature { compute, idx } => {
                let root = &self.roots[idx as usize];
                let raw = root.as_raw() as usize;
                if tracker.try_elide_root(compute, raw) {
                    STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                // SAFETY: `cmd` is open and `root` is alive in `self.roots`.
                unsafe {
                    if compute {
                        cmd.SetComputeRootSignature(root);
                    } else {
                        cmd.SetGraphicsRootSignature(root);
                    }
                }
            }
            StreamCmd::SetPipelineState(idx) => {
                let pso = &self.psos[idx as usize];
                let raw = pso.as_raw() as usize;
                if tracker.try_elide_pso(raw) {
                    STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let bound_once = self
                    .pso_shared
                    .get(idx as usize)
                    .and_then(Option::as_deref)
                    .map(|s| &s.bound_once);
                crate::pipeline::host::guard_first_bind(pso, bound_once, || {
                    // SAFETY: `cmd` is open and `pso` is alive in `self.psos`.
                    unsafe { cmd.SetPipelineState(pso) };
                });
            }
            StreamCmd::SetRootAddress {
                compute,
                kind,
                param,
                value,
            } => {
                let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value };
                // SAFETY: `cmd` is open with the active root signature matching `param`.
                unsafe {
                    if compute {
                        match kind {
                            ROOT_ARG_SRV => cmd.SetComputeRootShaderResourceView(param, value),
                            ROOT_ARG_CBV => cmd.SetComputeRootConstantBufferView(param, value),
                            ROOT_ARG_UAV => cmd.SetComputeRootUnorderedAccessView(param, value),
                            _ => cmd.SetComputeRootDescriptorTable(param, table),
                        }
                    } else {
                        match kind {
                            ROOT_ARG_SRV => cmd.SetGraphicsRootShaderResourceView(param, value),
                            ROOT_ARG_CBV => cmd.SetGraphicsRootConstantBufferView(param, value),
                            ROOT_ARG_UAV => cmd.SetGraphicsRootUnorderedAccessView(param, value),
                            _ => cmd.SetGraphicsRootDescriptorTable(param, table),
                        }
                    }
                }
            }
            StreamCmd::SetRootConstants {
                compute,
                param,
                first_word,
                start,
                count,
            } => {
                let words = &self.dwords[start as usize..start as usize + count as usize];
                // SAFETY: `cmd` is open and `words` matches the active root constant range.
                unsafe {
                    if compute {
                        cmd.SetComputeRoot32BitConstants(
                            param,
                            count,
                            words.as_ptr().cast(),
                            first_word,
                        );
                    } else {
                        cmd.SetGraphicsRoot32BitConstants(
                            param,
                            count,
                            words.as_ptr().cast(),
                            first_word,
                        );
                    }
                }
            }
            StreamCmd::SetRootConstant {
                compute,
                param,
                value,
                offset,
            } => {
                // SAFETY: `cmd` is open with matching root signature.
                unsafe {
                    if compute {
                        cmd.SetComputeRoot32BitConstant(param, value, offset);
                    } else {
                        cmd.SetGraphicsRoot32BitConstant(param, value, offset);
                    }
                }
            }
            StreamCmd::IASetPrimitiveTopology(topo) => {
                if dag_elisions && tracker.try_elide_topology(topo) {
                    STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                // SAFETY: `cmd` is an open graphics list.
                unsafe { cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(topo)) };
            }
            StreamCmd::IASetVertexBuffers {
                start_slot,
                first,
                count,
            } => {
                let views = &self.vbvs[first as usize..first as usize + count as usize];
                // SAFETY: `cmd` is open and GPU VAs cover live host buffers.
                unsafe { cmd.IASetVertexBuffers(start_slot, Some(views)) };
            }
            StreamCmd::IASetIndexBuffer(view) => {
                tracker.direct_state.record_index_buffer(view.as_ref());
                // SAFETY: `cmd` is open and GPU VA covers a live host buffer.
                unsafe { cmd.IASetIndexBuffer(view.as_ref().map(std::ptr::from_ref)) };
            }
            StreamCmd::RSSetViewports { first, count } => {
                let slice = &self.viewports[first as usize..first as usize + count as usize];
                tracker.direct_state.record_viewports(slice);
                // SAFETY: `cmd` is open.
                unsafe { cmd.RSSetViewports(slice) };
            }
            StreamCmd::RSSetScissorRects { first, count } => {
                let slice = &self.rects[first as usize..first as usize + count as usize];
                tracker.direct_state.record_scissors(slice);
                // SAFETY: `cmd` is open.
                unsafe { cmd.RSSetScissorRects(slice) };
            }
            StreamCmd::RSSetDepthBias { bias, clamp, slope } => {
                if tracker.try_elide_depth_bias(bias, clamp, slope) {
                    STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                    return;
                }
                if let Some(cmd_v9) = target.raw_d3d_list_v9() {
                    // SAFETY: `cmd_v9` is an open graphics list supporting `RSSetDepthBias`.
                    unsafe { cmd_v9.RSSetDepthBias(bias, clamp, slope) };
                }
            }
            StreamCmd::OMSetBlendFactor(factor) => {
                const DEFAULT_BLEND: [f32; 4] = [1.0; 4];
                let effective = factor.unwrap_or(DEFAULT_BLEND);
                tracker.dirty_blend = effective != DEFAULT_BLEND;
                tracker.direct_state.record_blend_factor(Some(effective));
                // SAFETY: `cmd` is open; always pass a non-null 4-float slice because
                // NVIDIA's D3D12 driver dereferences `pBlendFactor` without a null check.
                unsafe { cmd.OMSetBlendFactor(Some(&effective)) };
            }
            StreamCmd::OMSetStencilRef(reference) => {
                tracker.dirty_stencil = reference != 0;
                tracker.direct_state.record_stencil_ref(reference);
                // SAFETY: `cmd` is open.
                unsafe { cmd.OMSetStencilRef(reference) };
            }
            StreamCmd::OMSetDepthBounds { low, high } => {
                tracker.dirty_depth_bounds = low != 0.0 || high != 1.0;
                if crate::host::host().is_some_and(crate::host::Host::depth_bounds) {
                    // SAFETY: `cmd_v7` is open and device supports depth bounds test.
                    unsafe { cmd_v7.OMSetDepthBounds(low, high) };
                }
            }
            StreamCmd::OMSetRenderTargets {
                first_rtv,
                rtv_count,
                dsv_idx,
            } => {
                let n = usize::from(rtv_count).min(scratch.rtv_handles.len());
                if dag_elisions {
                    let mut key = BoundTargets {
                        rtv_count: n as u8,
                        ..BoundTargets::default()
                    };
                    for slot in 0..n {
                        let spec = &self.rtvs[first_rtv as usize + slot];
                        key.rtv_res[slot] = if spec.res_idx != u32::MAX {
                            self.resources[spec.res_idx as usize].as_raw() as usize
                        } else {
                            0
                        };
                        key.rtv_desc[slot] =
                            spec.desc.as_ref().map(crate::descriptor::host::view_words);
                    }
                    if dsv_idx != u32::MAX {
                        let spec = &self.dsvs[dsv_idx as usize];
                        key.dsv_res = self.resources[spec.res_idx as usize].as_raw() as usize;
                        key.dsv_desc = spec.desc.as_ref().map(crate::descriptor::host::view_words);
                    }
                    if tracker.try_elide_targets(&key) {
                        STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                }
                let Some(gpu) = crate::host::host() else {
                    return;
                };
                for slot in 0..n {
                    let spec = &self.rtvs[first_rtv as usize + slot];
                    let res =
                        (spec.res_idx != u32::MAX).then(|| &self.resources[spec.res_idx as usize]);
                    scratch.rtv_handles[slot] = gpu.rtv(slot as u32, res, spec.desc.as_ref());
                }
                let dsv_handle = (dsv_idx != u32::MAX).then(|| {
                    let spec = &self.dsvs[dsv_idx as usize];
                    gpu.dsv(&self.resources[spec.res_idx as usize], spec.desc.as_ref())
                });
                let first_ptr = (n > 0).then_some(scratch.rtv_handles.as_ptr());
                // SAFETY: descriptors just materialized on this thread's TLS target heap.
                unsafe {
                    cmd.OMSetRenderTargets(
                        n as u32,
                        first_ptr,
                        false,
                        dsv_handle.as_ref().map(std::ptr::from_ref),
                    );
                }
            }
            StreamCmd::ClearRenderTargetView {
                rtv_idx,
                color,
                first_rect,
                rect_count,
                has_rects,
            } => {
                tracker.on_gpu_work(cmd_v7);
                tracker.invalidate_targets();
                let Some(gpu) = crate::host::host() else {
                    return;
                };
                let spec = &self.rtvs[rtv_idx as usize];
                let res = &self.resources[spec.res_idx as usize];
                let target_view = gpu.rtv(0, Some(res), spec.desc.as_ref());
                let rects = has_rects.then(|| {
                    &self.rects[first_rect as usize..first_rect as usize + rect_count as usize]
                });
                // SAFETY: `cmd` is open and `target_view` was materialized on this thread.
                unsafe { cmd.ClearRenderTargetView(target_view, &color, rects) };
            }
            StreamCmd::ClearDepthStencilView {
                dsv_idx,
                flags,
                depth,
                stencil,
                first_rect,
                rect_count,
                has_rects,
            } => {
                tracker.on_gpu_work(cmd_v7);
                tracker.invalidate_targets();
                let Some(gpu) = crate::host::host() else {
                    return;
                };
                let spec = &self.dsvs[dsv_idx as usize];
                let res = &self.resources[spec.res_idx as usize];
                let target_view = gpu.dsv(res, spec.desc.as_ref());
                let rects = has_rects.then(|| {
                    &self.rects[first_rect as usize..first_rect as usize + rect_count as usize]
                });
                // SAFETY: `cmd` is open and `target_view` was materialized on this thread.
                unsafe {
                    cmd.ClearDepthStencilView(
                        target_view,
                        D3D12_CLEAR_FLAGS(flags),
                        depth,
                        stencil,
                        rects,
                    );
                }
            }
            StreamCmd::DrawInstanced {
                vtx,
                inst,
                start_vtx,
                start_inst,
            } => {
                tracker.on_gpu_work(cmd_v7);
                // SAFETY: `cmd` is open with draw state bound.
                unsafe { cmd.DrawInstanced(vtx, inst, start_vtx, start_inst) };
            }
            StreamCmd::DrawIndexedInstanced {
                idx,
                inst,
                start_idx,
                base_vtx,
                start_inst,
            } => {
                tracker.on_gpu_work(cmd_v7);
                // SAFETY: `cmd` is open with draw state bound.
                unsafe { cmd.DrawIndexedInstanced(idx, inst, start_idx, base_vtx, start_inst) };
            }
            StreamCmd::Dispatch { x, y, z } => {
                tracker.on_gpu_work(cmd_v7);
                // SAFETY: `cmd` is open with compute state bound.
                unsafe { cmd.Dispatch(x, y, z) };
            }
            StreamCmd::DispatchMesh { x, y, z } => {
                tracker.on_gpu_work(cmd_v7);
                let mesh_list = scratch
                    .mesh_iface
                    .get_or_insert_with(|| cmd.cast::<ID3D12GraphicsCommandList6>().unwrap());
                // SAFETY: `mesh_list` is open with mesh pipeline bound.
                unsafe { mesh_list.DispatchMesh(x, y, z) };
            }
            StreamCmd::ExecuteIndirect {
                is_graphics: _,
                sig_idx,
                max_count,
                arg_res_idx,
                arg_off,
                count_res_idx,
                count_off,
            } => {
                tracker.on_gpu_work(cmd_v7);
                let sig = &self.sigs[sig_idx as usize];
                let arg_buf = &self.resources[arg_res_idx as usize];
                let cnt_buf =
                    (count_res_idx != u32::MAX).then(|| &self.resources[count_res_idx as usize]);
                // SAFETY: `cmd` is open and all COM objects are refcounted in `self`.
                unsafe {
                    cmd.ExecuteIndirect(sig, max_count, arg_buf, arg_off, cnt_buf, count_off);
                }
            }
            StreamCmd::EnhancedBarrier {
                g_first,
                g_count,
                b_first,
                b_count,
                t_first,
                t_count,
                bg_first: _,
                bg_count: _,
            } => {
                tracker.invalidate_targets();
                let gs = &self.globals[g_first as usize..g_first as usize + g_count as usize];
                let bs =
                    &self.buffer_barriers[b_first as usize..b_first as usize + b_count as usize];
                let ts = &self.textures[t_first as usize..t_first as usize + t_count as usize];
                let compute_type = target.is_compute_type();
                scratch.buf_barriers.clear();
                for b in bs {
                    let res = &self.resources[b.res_idx as usize];
                    target.keep_barrier_buffer(res);
                    scratch.buf_barriers.push(BufferBarrier::whole(
                        res,
                        [b.sync_before, b.sync_after],
                        [b.access_before, b.access_after],
                        compute_type,
                    ));
                }
                if crate::perf_flags::opt_prune_redundant_barriers() {
                    let final_ts: &[TextureBarrier] = if !ts.is_empty() {
                        scratch.tex_barriers.clear();
                        scratch.tex_barriers.extend_from_slice(ts);
                        if sanitize_barriers {
                            for tb in &mut scratch.tex_barriers {
                                tb.sanitize_for_merge(has_prior_work, has_following_work);
                            }
                        }
                        &scratch.tex_barriers
                    } else {
                        &[]
                    };
                    let (pg, pr) = tracker.barrier_coalescer.push_all(
                        gs,
                        &scratch.buf_barriers,
                        final_ts,
                        compute_type,
                        |out_g, out_b, out_t| {
                            barriers::record_all_raw(cmd_v7, out_g, out_b, out_t);
                        },
                    );
                    barriers::record_pruned_globals(pg);
                    barriers::record_pruned_noop_resource_barriers(pr);
                } else if sanitize_barriers && !ts.is_empty() {
                    scratch.tex_barriers.clear();
                    scratch.tex_barriers.extend_from_slice(ts);
                    for tb in &mut scratch.tex_barriers {
                        tb.sanitize_for_merge(has_prior_work, has_following_work);
                    }
                    barriers::record_all_raw(
                        cmd_v7,
                        gs,
                        &scratch.buf_barriers,
                        &scratch.tex_barriers,
                    );
                } else {
                    barriers::record_all_raw(cmd_v7, gs, &scratch.buf_barriers, ts);
                }
            }
            StreamCmd::EnhancedBufferBarrier { b_first, b_count } => {
                tracker.invalidate_targets();
                let compute_type = target.is_compute_type();
                let bs =
                    &self.buffer_barriers[b_first as usize..b_first as usize + b_count as usize];
                scratch.buf_barriers.clear();
                for b in bs {
                    let res = &self.resources[b.res_idx as usize];
                    target.keep_barrier_buffer(res);
                    scratch.buf_barriers.push(BufferBarrier::whole(
                        res,
                        [b.sync_before, b.sync_after],
                        [b.access_before, b.access_after],
                        compute_type,
                    ));
                }
                if crate::perf_flags::opt_prune_redundant_barriers() {
                    let (pg, pr) = tracker.barrier_coalescer.push_all(
                        &[],
                        &scratch.buf_barriers,
                        &[],
                        compute_type,
                        |out_g, out_b, out_t| {
                            barriers::record_all_raw(cmd_v7, out_g, out_b, out_t);
                        },
                    );
                    barriers::record_pruned_globals(pg);
                    barriers::record_pruned_noop_resource_barriers(pr);
                } else {
                    barriers::record_buffers_raw(cmd_v7, &scratch.buf_barriers);
                }
            }
            StreamCmd::CopyBufferRegion {
                dst_idx,
                dst_off,
                src_idx,
                src_off,
                bytes,
            } => {
                tracker.on_gpu_work(cmd_v7);
                let dst = &self.resources[dst_idx as usize];
                let src = &self.resources[src_idx as usize];
                // SAFETY: `cmd` is open and both buffers are refcounted in `self`.
                unsafe { cmd.CopyBufferRegion(dst, dst_off, src, src_off, bytes) };
            }
            StreamCmd::CopyResource { dst_idx, src_idx } => {
                tracker.on_gpu_work(cmd_v7);
                tracker.invalidate_targets();
                let dst = &self.resources[dst_idx as usize];
                let src = &self.resources[src_idx as usize];
                // SAFETY: `cmd` is open and both resources are refcounted in `self`.
                unsafe { cmd.CopyResource(dst, src) };
            }
            StreamCmd::CardZoneMark { idx } => {
                let z = &self.zones[idx as usize];
                // Suppress redundant leading `list start` marks from merged streams so
                // `CARD_TIMES=1` reflects the true submitted command-list count.
                if is_merged_segment && z.is_list_open {
                    return;
                }
                tracker.flush_pending_barriers(cmd_v7);
                crate::cardzones::record_mark_raw(
                    cmd,
                    &target.card_zones,
                    z.combined_key,
                    z.outer_scope,
                    z.label.clone(),
                );
            }
        }
    }

    /// Returns `true` iff this captured stream is a pure compute-only, non-opaque command
    /// sequence with strictly compute-queue-legal barriers (Phase 3B `PEGASUS_FG_AUTO_ASYNC`).
    pub(crate) fn is_auto_async_compute_eligible(&self) -> bool {
        if self.cmds.is_empty()
            || self.has_graphics
            || !self.has_dispatch
            || self.has_indirect
            || self.has_copy_resource
            || self.has_hard_opaque_write
        {
            return false;
        }
        for tb in &self.textures {
            if !tb.is_compute_queue_legal() {
                return false;
            }
        }
        for bb in &self.buffer_barriers {
            let desc = pegasus_framegraph::hazard::BufferBarrierDesc::new(
                bb.sync_before,
                bb.sync_after,
                bb.access_before,
                bb.access_after,
            );
            if pegasus_framegraph::hazard::sanitize_buffer_barrier(desc, true, false).is_none() {
                return false;
            }
        }
        true
    }

    /// Replays a verified pure-compute [`CmdStream`] onto a dedicated `ASYNC_RT`
    /// `D3D12_COMMAND_LIST_TYPE_COMPUTE` slot, sanitizing all barriers for compute-queue
    /// legality and returning `(dispatch_calls, touched_resources)`.
    pub(crate) fn replay_onto_compute_slot(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        zones: &crate::cardzones::ListZones,
    ) -> (u32, Vec<usize>) {
        let mut tracker = ReplayTracker::fresh_empty();
        let mut cmp_globals: Vec<GlobalBarrier> = Vec::new();
        let mut cmp_buffers: Vec<BufferBarrier> = Vec::new();
        let mut cmp_textures: Vec<TextureBarrier> = Vec::new();
        let mut calls = 0u32;

        for &op in &self.cmds {
            match op {
                StreamCmd::SetDescriptorHeaps { first, count } => {
                    let slice = &self.heaps[first as usize..first as usize + usize::from(count)];
                    let mut raw_pair = [0usize; 2];
                    for (i, h) in slice.iter().enumerate().take(2) {
                        raw_pair[i] = h.as_raw() as usize;
                    }
                    if tracker.try_elide_heaps(count, raw_pair) {
                        continue;
                    }
                    let mut opt_heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
                    for (i, h) in slice.iter().enumerate().take(2) {
                        opt_heaps[i] = Some(h.clone());
                    }
                    // SAFETY: `cmd` is open and heaps are kept alive by `SentAhead::lists`.
                    unsafe { cmd.SetDescriptorHeaps(&opt_heaps[..usize::from(count)]) };
                }
                StreamCmd::SetRootSignature { compute: true, idx } => {
                    let root = &self.roots[idx as usize];
                    if tracker.try_elide_root(true, root.as_raw() as usize) {
                        continue;
                    }
                    // SAFETY: open compute command list and live root signature.
                    unsafe { cmd.SetComputeRootSignature(root) };
                }
                StreamCmd::SetPipelineState(idx) => {
                    let pso = &self.psos[idx as usize];
                    if tracker.try_elide_pso(pso.as_raw() as usize) {
                        continue;
                    }
                    let bound_once = self
                        .pso_shared
                        .get(idx as usize)
                        .and_then(Option::as_deref)
                        .map(|s| &s.bound_once);
                    crate::pipeline::host::guard_first_bind(pso, bound_once, || {
                        // SAFETY: open compute command list and live compute PSO.
                        unsafe { cmd.SetPipelineState(pso) };
                    });
                }
                StreamCmd::SetRootAddress {
                    compute: true,
                    kind,
                    param,
                    value,
                } => {
                    let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value };
                    // SAFETY: open compute command list with active compute root signature.
                    unsafe {
                        match kind {
                            ROOT_ARG_SRV => cmd.SetComputeRootShaderResourceView(param, value),
                            ROOT_ARG_CBV => cmd.SetComputeRootConstantBufferView(param, value),
                            ROOT_ARG_UAV => cmd.SetComputeRootUnorderedAccessView(param, value),
                            _ => cmd.SetComputeRootDescriptorTable(param, table),
                        }
                    }
                }
                StreamCmd::SetRootConstants {
                    compute: true,
                    param,
                    first_word,
                    start,
                    count,
                } => {
                    let words = &self.dwords[start as usize..start as usize + count as usize];
                    // SAFETY: open compute command list.
                    unsafe {
                        cmd.SetComputeRoot32BitConstants(
                            param,
                            count,
                            words.as_ptr().cast(),
                            first_word,
                        );
                    }
                }
                StreamCmd::SetRootConstant {
                    compute: true,
                    param,
                    value,
                    offset,
                } => {
                    // SAFETY: open compute command list.
                    unsafe { cmd.SetComputeRoot32BitConstant(param, value, offset) };
                }
                StreamCmd::Dispatch { x, y, z } => {
                    tracker.on_gpu_work(cmd_v7);
                    calls = calls.saturating_add(1);
                    // SAFETY: open compute command list with compute PSO/roots bound.
                    unsafe { cmd.Dispatch(x, y, z) };
                }
                StreamCmd::CopyBufferRegion {
                    dst_idx,
                    dst_off,
                    src_idx,
                    src_off,
                    bytes,
                } => {
                    tracker.on_gpu_work(cmd_v7);
                    let dst = &self.resources[dst_idx as usize];
                    let src = &self.resources[src_idx as usize];
                    // SAFETY: open compute command list (`CopyBufferRegion` is compute-legal).
                    unsafe { cmd.CopyBufferRegion(dst, dst_off, src, src_off, bytes) };
                }
                StreamCmd::EnhancedBarrier {
                    g_first,
                    g_count,
                    b_first,
                    b_count,
                    t_first,
                    t_count,
                    bg_first: _,
                    bg_count: _,
                } => {
                    let gs = &self.globals[g_first as usize..g_first as usize + g_count as usize];
                    let bs = &self.buffer_barriers
                        [b_first as usize..b_first as usize + b_count as usize];
                    let ts = &self.textures[t_first as usize..t_first as usize + t_count as usize];
                    cmp_globals.clear();
                    for &g in gs {
                        cmp_globals.push(g.for_compute());
                    }
                    cmp_buffers.clear();
                    for b in bs {
                        let res = &self.resources[b.res_idx as usize];
                        cmp_buffers.push(BufferBarrier::whole(
                            res,
                            [b.sync_before, b.sync_after],
                            [b.access_before, b.access_after],
                            true,
                        ));
                    }
                    cmp_textures.clear();
                    for &tb in ts {
                        cmp_textures.push(tb.for_compute());
                    }
                    if crate::perf_flags::opt_prune_redundant_barriers() {
                        let (pg, pr) = tracker.barrier_coalescer.push_all(
                            &cmp_globals,
                            &cmp_buffers,
                            &cmp_textures,
                            true,
                            |out_g, out_b, out_t| {
                                barriers::record_all_raw(cmd_v7, out_g, out_b, out_t);
                            },
                        );
                        barriers::record_pruned_globals(pg);
                        barriers::record_pruned_noop_resource_barriers(pr);
                    } else {
                        barriers::record_all_raw(cmd_v7, &cmp_globals, &cmp_buffers, &cmp_textures);
                    }
                }
                StreamCmd::EnhancedBufferBarrier { b_first, b_count } => {
                    let bs = &self.buffer_barriers
                        [b_first as usize..b_first as usize + b_count as usize];
                    cmp_buffers.clear();
                    for b in bs {
                        let res = &self.resources[b.res_idx as usize];
                        cmp_buffers.push(BufferBarrier::whole(
                            res,
                            [b.sync_before, b.sync_after],
                            [b.access_before, b.access_after],
                            true,
                        ));
                    }
                    if crate::perf_flags::opt_prune_redundant_barriers() {
                        let (pg, pr) = tracker.barrier_coalescer.push_all(
                            &[],
                            &cmp_buffers,
                            &[],
                            true,
                            |out_g, out_b, out_t| {
                                barriers::record_all_raw(cmd_v7, out_g, out_b, out_t);
                            },
                        );
                        barriers::record_pruned_globals(pg);
                        barriers::record_pruned_noop_resource_barriers(pr);
                    } else {
                        barriers::record_buffers_raw(cmd_v7, &cmp_buffers);
                    }
                }
                StreamCmd::CardZoneMark { idx } => {
                    tracker.flush_pending_barriers(cmd_v7);
                    let z = &self.zones[idx as usize];
                    crate::cardzones::record_mark_raw(
                        cmd,
                        zones,
                        z.combined_key,
                        z.outer_scope,
                        z.label.clone(),
                    );
                }
                // Graphics-only commands cannot exist in an eligible pure-compute stream.
                _ => {}
            }
        }
        tracker.flush_pending_barriers(cmd_v7);

        let mut touched: Vec<usize> = Vec::with_capacity(self.resources.len());
        for res in &self.resources {
            let p = res.as_raw() as usize;
            if p != 0 && !touched.contains(&p) {
                touched.push(p);
            }
        }
        (calls, touched)
    }
}

#[inline]
const fn is_dag_node_cmd(op: StreamCmd) -> bool {
    matches!(
        op,
        StreamCmd::DrawInstanced { .. }
            | StreamCmd::DrawIndexedInstanced { .. }
            | StreamCmd::Dispatch { .. }
            | StreamCmd::DispatchMesh { .. }
            | StreamCmd::ExecuteIndirect { .. }
            | StreamCmd::CopyBufferRegion { .. }
            | StreamCmd::CopyResource { .. }
            | StreamCmd::ClearRenderTargetView { .. }
            | StreamCmd::ClearDepthStencilView { .. }
            | StreamCmd::EnhancedBarrier { .. }
            | StreamCmd::EnhancedBufferBarrier { .. }
    )
}

/// Fail-closed predicate returning `true` for every command that can participate in
/// AegisDAG barrier/clear pruning, wave-packing, or copy/compute analysis.
/// Only pure state-setters, `CardZoneMark`, and pure graphics draws return `false`.
#[inline]
const fn is_dag_work_or_barrier(op: StreamCmd) -> bool {
    !matches!(
        op,
        StreamCmd::SetDescriptorHeaps { .. }
            | StreamCmd::SetRootSignature { .. }
            | StreamCmd::SetPipelineState(_)
            | StreamCmd::SetRootAddress { .. }
            | StreamCmd::SetRootConstants { .. }
            | StreamCmd::SetRootConstant { .. }
            | StreamCmd::IASetPrimitiveTopology(_)
            | StreamCmd::IASetVertexBuffers { .. }
            | StreamCmd::IASetIndexBuffer(_)
            | StreamCmd::RSSetViewports { .. }
            | StreamCmd::RSSetScissorRects { .. }
            | StreamCmd::RSSetDepthBias { .. }
            | StreamCmd::OMSetBlendFactor(_)
            | StreamCmd::OMSetStencilRef(_)
            | StreamCmd::OMSetDepthBounds { .. }
            | StreamCmd::OMSetRenderTargets { .. }
            | StreamCmd::CardZoneMark { .. }
            | StreamCmd::DrawInstanced { .. }
            | StreamCmd::DrawIndexedInstanced { .. }
            | StreamCmd::DispatchMesh { .. }
            | StreamCmd::ExecuteIndirect {
                is_graphics: true,
                ..
            }
    )
}

fn clear_rtv_fingerprint(
    res_ptr: u64,
    desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    color: [f32; 4],
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(1);
    mix(res_ptr);
    if let Some(d) = desc {
        mix(1);
        for w in crate::descriptor::host::view_words(d) {
            mix(u64::from(w));
        }
    } else {
        mix(0);
    }
    for c in color {
        mix(u64::from(c.to_bits()));
    }
    h | 1
}

fn clear_dsv_fingerprint(
    res_ptr: u64,
    desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    flags: i32,
    depth: f32,
    stencil: u8,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(2);
    mix(res_ptr);
    if let Some(d) = desc {
        mix(1);
        for w in crate::descriptor::host::view_words(d) {
            mix(u64::from(w));
        }
    } else {
        mix(0);
    }
    mix(u64::from(flags as u32));
    mix(u64::from(depth.to_bits()));
    mix(u64::from(stencil));
    h | 1
}

/// Reusable per-thread POD barrier scratch vectors so `DeferredClose::finish_in_place`
/// and `CmdStream::replay_onto` avoid per-segment heap allocations while never retaining
/// COM interface references (`ID3D12GraphicsCommandList6`) in TLS across list lifetimes.
#[derive(Default)]
struct ReplayBarrierVecs {
    tex_barriers: Vec<TextureBarrier>,
    buf_barriers: Vec<BufferBarrier>,
    wave_globals: Vec<GlobalBarrier>,
    res_ptr_index: crate::host::FastMap<u64, u32>,
}

thread_local! {
    static REPLAY_BARRIER_VECS: std::cell::RefCell<ReplayBarrierVecs> =
        std::cell::RefCell::new(ReplayBarrierVecs::default());
}

#[derive(Default)]
struct ReplayScratch {
    mesh_iface: Option<ID3D12GraphicsCommandList6>,
    rtv_handles: [D3D12_CPU_DESCRIPTOR_HANDLE; 8],
    tex_barriers: Vec<TextureBarrier>,
    buf_barriers: Vec<BufferBarrier>,
    wave_globals: Vec<GlobalBarrier>,
    res_ptr_index: crate::host::FastMap<u64, u32>,
    res_ptr_index_built: bool,
}

impl ReplayScratch {
    #[inline]
    fn take_tls() -> Self {
        let mut vecs = REPLAY_BARRIER_VECS
            .try_with(|cell| {
                cell.try_borrow_mut()
                    .map(|mut v| std::mem::take(&mut *v))
                    .ok()
            })
            .ok()
            .flatten()
            .unwrap_or_default();
        vecs.tex_barriers.clear();
        vecs.buf_barriers.clear();
        vecs.wave_globals.clear();
        vecs.res_ptr_index.clear();
        Self {
            mesh_iface: None,
            rtv_handles: [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8],
            tex_barriers: vecs.tex_barriers,
            buf_barriers: vecs.buf_barriers,
            wave_globals: vecs.wave_globals,
            res_ptr_index: vecs.res_ptr_index,
            res_ptr_index_built: false,
        }
    }

    #[inline]
    fn return_tls(mut self) {
        self.mesh_iface = None;
        self.tex_barriers.clear();
        self.buf_barriers.clear();
        self.wave_globals.clear();
        self.res_ptr_index.clear();
        self.res_ptr_index_built = false;
        let _ = REPLAY_BARRIER_VECS.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                slot.tex_barriers = self.tex_barriers;
                slot.buf_barriers = self.buf_barriers;
                slot.wave_globals = self.wave_globals;
                slot.res_ptr_index = self.res_ptr_index;
            }
        });
    }
}

/// Fingerprint of bound OM render-target + depth-stencil views for cross-list
/// Render-Pass continuity fusion.
#[derive(Clone, Default, PartialEq, Eq)]
struct BoundTargets {
    rtv_count: u8,
    rtv_res: [usize; 8],
    rtv_desc: [Option<[u32; 10]>; 8],
    dsv_res: usize,
    dsv_desc: Option<[u32; 10]>,
}

/// Cross-segment D3D12 state tracker used while replaying merged [`CmdStream`] segments
/// onto a single host command list.
pub(crate) struct ReplayTracker {
    direct_state: crate::direct_native::DirectStateTracker,
    bound_targets: Option<BoundTargets>,
    last_depth_bias: Option<(u32, u32, u32)>,
    dirty_depth_bias: bool,
    dirty_blend: bool,
    dirty_stencil: bool,
    dirty_depth_bounds: bool,
    barrier_coalescer: barriers::ZeroWorkBarrierBatcher,
}

impl ReplayTracker {
    /// Fresh tracker for an empty D3D12 command list (no commands recorded yet).
    pub(crate) fn fresh_empty() -> Self {
        Self {
            direct_state: crate::direct_native::DirectStateTracker::new_unknown(),
            bound_targets: None,
            last_depth_bias: None,
            dirty_depth_bias: false,
            dirty_blend: false,
            dirty_stencil: false,
            dirty_depth_bounds: false,
            barrier_coalescer: barriers::ZeroWorkBarrierBatcher::new(),
        }
    }

    /// Tracker for a host command list that already contains natively recorded commands:
    /// assumes bound objects are unknown and OM state may be non-default.
    pub(crate) fn after_native() -> Self {
        Self {
            direct_state: crate::direct_native::DirectStateTracker::new_unknown(),
            bound_targets: None,
            last_depth_bias: None,
            dirty_depth_bias: true,
            dirty_blend: true,
            dirty_stencil: true,
            dirty_depth_bounds: true,
            barrier_coalescer: barriers::ZeroWorkBarrierBatcher::new(),
        }
    }

    /// Consumes this replay tracker and yields the exact hardware-bound state snapshot
    /// for seamless handoff into [`crate::host::HostList::sync_direct_state_from_replay`].
    #[inline]
    pub(crate) fn into_direct_state(self) -> crate::direct_native::DirectStateTracker {
        self.direct_state
    }

    /// Emits any pending deferred zero-work barriers strictly before a GPU work
    /// command executes, then resets the zero-work subsumption tracker immediately.
    #[inline]
    fn on_gpu_work(&mut self, cmd_v7: &ID3D12GraphicsCommandList7) {
        self.barrier_coalescer.on_gpu_work(|gs, bs, ts| {
            barriers::record_all_raw(cmd_v7, gs, bs, ts);
        });
    }

    /// Emits any pending deferred zero-work barriers (used before `CardZoneMark`
    /// and right before `Close()` / stream materialization exit so trailing barriers
    /// ordering subsequent lists are never lost).
    #[inline]
    fn flush_pending_barriers(&mut self, cmd_v7: &ID3D12GraphicsCommandList7) {
        self.barrier_coalescer.flush_pending(|gs, bs, ts| {
            barriers::record_all_raw(cmd_v7, gs, bs, ts);
        });
    }

    #[inline]
    fn try_elide_heaps(&mut self, count: u8, raw_pair: [usize; 2]) -> bool {
        self.direct_state
            .try_elide_descriptor_heaps(count, raw_pair)
    }

    #[inline]
    fn try_elide_root(&mut self, compute: bool, raw: usize) -> bool {
        self.direct_state.try_elide_root_signature(compute, raw)
    }

    #[inline]
    fn try_elide_pso(&mut self, raw: usize) -> bool {
        if self.direct_state.try_elide_pipeline_state(raw) {
            return true;
        }
        // D3D12 resets dynamic depth bias to (0, 0, 0) on every SetPipelineState.
        self.last_depth_bias = None;
        self.dirty_depth_bias = false;
        false
    }

    #[inline]
    fn try_elide_depth_bias(&mut self, bias: f32, clamp: f32, slope: f32) -> bool {
        let bits = (bias.to_bits(), clamp.to_bits(), slope.to_bits());
        if self.last_depth_bias == Some(bits) {
            return true;
        }
        self.last_depth_bias = Some(bits);
        self.dirty_depth_bias = bias != 0.0 || clamp != 0.0 || slope != 0.0;
        false
    }

    #[inline]
    fn try_elide_topology(&mut self, topo: i32) -> bool {
        self.direct_state.try_elide_topology(topo)
    }

    #[inline]
    fn try_elide_targets(&mut self, next: &BoundTargets) -> bool {
        if self.bound_targets.as_ref() == Some(next) {
            return true;
        }
        self.bound_targets = Some(next.clone());
        false
    }

    #[inline]
    fn invalidate_targets(&mut self) {
        self.bound_targets = None;
    }

    fn reset_om_boundary(
        &mut self,
        target: &crate::host::HostList,
        cmd: &ID3D12GraphicsCommandList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        clear_targets: bool,
    ) {
        if self.dirty_depth_bias {
            if crate::host::host_if_made().is_some_and(crate::host::Host::dynamic_depth_bias)
                && let Some(cmd_v9) = target.raw_d3d_list_v9()
            {
                // SAFETY: `cmd_v9` is an open graphics list on a dynamic-depth-bias device.
                unsafe { cmd_v9.RSSetDepthBias(0.0, 0.0, 0.0) };
            }
            self.last_depth_bias = None;
            self.dirty_depth_bias = false;
        }
        if self.dirty_blend {
            const DEFAULT_BLEND: [f32; 4] = [1.0; 4];
            // SAFETY: `cmd` is an open graphics list; pass explicit `[1.0; 4]` (D3D12
            // default) because NVIDIA `nvwgf2umx.dll` dereferences NULL `pBlendFactor`.
            unsafe { cmd.OMSetBlendFactor(Some(&DEFAULT_BLEND)) };
            self.direct_state.record_blend_factor(Some(DEFAULT_BLEND));
            self.dirty_blend = false;
        }
        if self.dirty_stencil {
            // SAFETY: `cmd` is an open graphics list.
            unsafe { cmd.OMSetStencilRef(0) };
            self.direct_state.record_stencil_ref(0);
            self.dirty_stencil = false;
        }
        if self.dirty_depth_bounds {
            if crate::host::host().is_some_and(crate::host::Host::depth_bounds) {
                // SAFETY: `cmd_v7` is an open graphics list on a depth-bounds-capable device.
                unsafe { cmd_v7.OMSetDepthBounds(0.0, 1.0) };
            }
            self.dirty_depth_bounds = false;
        }
        if clear_targets {
            self.bound_targets = None;
            // SAFETY: unbinds stale render targets when the merged graphics stream draws
            // without setting new render targets first.
            unsafe { cmd.OMSetRenderTargets(0, None, false, None) };
        }
    }
}

/// Owned scoped `D3D12_BUFFER_BARRIER` entry carried across Coalesce 1.0
/// `PendingBarriers` and `BarrierBatch` so its COM resource stays alive until
/// materialized onto the target `HostList`.
#[derive(Clone)]
struct OwnedBufferBarrier {
    resource: ID3D12Resource,
    desc: pegasus_framegraph::hazard::BufferBarrierDesc,
}

/// Buffered enhanced-barrier payload shadow-captured from pure `barriers::title_groups`
/// calls on a title command list.
///
/// # Safety
/// Every raw `ID3D12Resource` pointer inside `textures` borrows a host texture whose
/// `Arc<HostTexture>` is held alive in the owning `HostList::named` until the list is
/// reset or released after its GPU flight lands.
#[derive(Default)]
struct PendingBarriers {
    globals: Vec<GlobalBarrier>,
    buffers: Vec<OwnedBufferBarrier>,
    textures: Vec<TextureBarrier>,
}

// SAFETY: `TextureBarrier.texture` is an immutable borrowed `ID3D12Resource*` kept alive by
// the owning `HostList::named` map (which is `Send + Sync`) for the lifetime of the
// recording and submission flight.
unsafe impl Send for PendingBarriers {}
// SAFETY: protected by `Mutex<PendingBarriers>` inside `ListCoalesce`.
unsafe impl Sync for PendingBarriers {}

/// Only shared/graphics state, draws and ordered enhanced barriers can
/// start a native recording. Other typed work requires graph capture.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PushKind {
    State,
    ComputeState,
    GraphicsState,
    Draw,
    Clear,
    Compute,
    Copy,
    OrderedBarrier,
}

const MIX_COMPUTE: u8 = 1;
const MIX_COPY: u8 = 2;
const MIX_CLEAR: u8 = 4;
const MIX_RAW: u8 = 8;
const ORDERED: u8 = 16;

impl PushKind {
    fn root(compute: bool) -> Self {
        if compute {
            Self::ComputeState
        } else {
            Self::State
        }
    }

    fn graphics(self) -> bool {
        matches!(self, Self::GraphicsState | Self::Draw | Self::Clear)
    }

    fn gpu_work(self) -> bool {
        matches!(
            self,
            Self::Draw | Self::Clear | Self::Compute | Self::Copy | Self::OrderedBarrier
        )
    }
}

/// Per-`HostList` coalescing, deferred micro-stream, and lazy-close lifecycle state.
pub(crate) struct ListCoalesce {
    /// True while the underlying `ID3D12GraphicsCommandList` is closed.
    host_closed: AtomicBool,
    /// True when title `Close()` left the D3D12 list open for submit-time fusion.
    deferred_close: AtomicBool,
    /// True if a non-coalesceable barrier/command disqualified `BARRIER_ONLY` folding.
    non_pure_barrier: AtomicBool,
    /// Fast lock-free flag indicating `pending` barriers are non-empty.
    has_pending: AtomicBool,
    /// True while this list is recording into `stream` instead of directly onto `HostList::list`.
    stream_capturing: AtomicBool,
    /// Lock-free flag indicating `stream` holds at least one GPU work command.
    stream_has_gpu_work: AtomicBool,
    /// Approximate command count in `stream` (read lock-free at `Host::gather`).
    stream_len: AtomicUsize,
    /// Command count already materialized onto `HostList::list` from `stream` (via
    /// background early replay or spill materialization) so `Host::gather` initializes
    /// `pending_open.merged_cmds` accurately instead of `0`.
    early_materialized_cmds: AtomicUsize,
    /// Stream pushes diverted by the graphics cutoff, including the trigger.
    /// Zero for background replay, budget spills and raw handle access.
    cutoff_commands: AtomicUsize,
    /// The phase score predicts cost only. Unkeyed recordings use title history.
    phase_slot: AtomicUsize,
    phase_pending: AtomicBool,
    prior_hot: AtomicU8,
    raw_exposed: AtomicBool,
    pub(crate) had_direct_access: AtomicBool,
    native_start: AtomicBool,
    saw_draw: AtomicBool,
    work_kinds: AtomicU8,
    native_pushes: AtomicUsize,
    /// Pass 23C background early-replay lifecycle (`EARLY_IDLE..=EARLY_DONE`).
    early_state: AtomicU8,
    /// Lock-free dirty flag set whenever `stream` is mutated so clean resets
    /// (`clear_recording` / `discard_stream`) skip locking `stream` completely.
    stream_dirty: AtomicBool,
    /// Shadow-captured enhanced barriers from `barriers::title_groups`.
    pending: Mutex<PendingBarriers>,
    /// Deferred micro-command stream (`Coalesce 2.0`).
    stream: Mutex<CmdStream>,
}

impl ListCoalesce {
    pub(crate) fn new(initially_closed: bool) -> Self {
        Self {
            host_closed: AtomicBool::new(initially_closed),
            deferred_close: AtomicBool::new(false),
            non_pure_barrier: AtomicBool::new(false),
            has_pending: AtomicBool::new(false),
            stream_capturing: AtomicBool::new(false),
            stream_has_gpu_work: AtomicBool::new(false),
            stream_len: AtomicUsize::new(0),
            early_materialized_cmds: AtomicUsize::new(0),
            cutoff_commands: AtomicUsize::new(0),
            phase_slot: AtomicUsize::new(0),
            phase_pending: AtomicBool::new(false),
            prior_hot: AtomicU8::new(0),
            raw_exposed: AtomicBool::new(false),
            had_direct_access: AtomicBool::new(false),
            native_start: AtomicBool::new(false),
            saw_draw: AtomicBool::new(false),
            work_kinds: AtomicU8::new(0),
            native_pushes: AtomicUsize::new(0),
            early_state: AtomicU8::new(EARLY_IDLE),
            stream_dirty: AtomicBool::new(false),
            pending: Mutex::default(),
            stream: Mutex::default(),
        }
    }

    #[inline]
    pub(crate) fn is_host_closed(&self) -> bool {
        self.host_closed.load(Ordering::Acquire)
    }

    /// Transitions `host_closed` from `false` to `true`; returns `true` iff this call
    /// owns closing the underlying D3D12 command list.
    #[inline]
    pub(crate) fn claim_close(&self) -> bool {
        !self.host_closed.swap(true, Ordering::AcqRel)
    }

    #[inline]
    pub(crate) fn mark_opened(&self, capture_stream: bool) {
        self.host_closed.store(false, Ordering::Release);
        self.deferred_close.store(false, Ordering::Relaxed);
        self.non_pure_barrier.store(false, Ordering::Relaxed);
        self.stream_has_gpu_work.store(false, Ordering::Relaxed);
        self.stream_len.store(0, Ordering::Relaxed);
        self.early_materialized_cmds.store(0, Ordering::Relaxed);
        self.cutoff_commands.store(0, Ordering::Relaxed);
        self.reset_profile();
        self.early_state.store(EARLY_IDLE, Ordering::Relaxed);
        self.stream_capturing
            .store(capture_stream, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_stream_capturing(&self) -> bool {
        self.stream_capturing.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn has_stream_gpu_cmds(&self) -> bool {
        self.stream_has_gpu_work.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn stream_cmd_count(&self) -> usize {
        self.stream_len.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn early_materialized_cmds(&self) -> usize {
        self.early_materialized_cmds.load(Ordering::Acquire)
    }

    fn reset_profile(&self) {
        self.prior_hot.store(0, Ordering::Relaxed);
        self.raw_exposed.store(false, Ordering::Relaxed);
        self.had_direct_access.store(false, Ordering::Relaxed);
        self.native_start.store(false, Ordering::Relaxed);
        self.saw_draw.store(false, Ordering::Relaxed);
        self.work_kinds.store(0, Ordering::Relaxed);
        self.phase_slot.store(0, Ordering::Relaxed);
        self.phase_pending.store(false, Ordering::Relaxed);
        self.native_pushes.store(0, Ordering::Relaxed);
    }

    pub(crate) fn arm_after_reset(&self, prior_hot: u8) {
        if !crate::direct_native::enabled() {
            return;
        }
        Event::Reset.note();
        if !self.is_stream_capturing() {
            Event::CaptureOff.note();
            return;
        }
        self.prior_hot.store(prior_hot, Ordering::Relaxed);
        self.arm_title_phase();
        if self.prior_hot.load(Ordering::Relaxed) >= 2 {
            Event::Armed.note();
        }
    }

    /// Called only for the initial part of a newly created or reset title
    /// list. A split continuation must not reserve another phase ordinal.
    pub(crate) fn arm_title_phase(&self) {
        if self.is_stream_capturing() && crate::direct_native::zero_replay_enabled() {
            self.bind_phase();
            self.phase_pending.store(
                self.phase_slot.load(Ordering::Relaxed) == 0,
                Ordering::Relaxed,
            );
        }
    }

    fn bind_phase(&self) {
        let slot = crate::direct_native::next_phase_slot();
        if slot != 0 {
            self.phase_slot.store(slot, Ordering::Relaxed);
            let heat = crate::direct_native::phase_heat(slot);
            self.prior_hot.store(heat, Ordering::Relaxed);
            Event::PhaseBound.note();
            if heat >= 2 {
                Event::PhaseArmed.note();
            }
        }
    }

    /// Count direct stream pushes separately from raw D3D handle accesses.
    /// Some setters never request a handle, others request more than one.
    #[inline]
    pub(crate) fn native_push_count(&self) -> usize {
        self.native_pushes.load(Ordering::Relaxed)
    }

    #[inline]
    fn note_native_push(&self, kind: PushKind) {
        if kind == PushKind::Draw {
            // Never let a draw-bearing native list become a barrier donor
            // or an empty list even if no new pipeline was bound.
            self.mark_non_pure_barrier();
        }
        let n = self.native_push_count();
        self.native_pushes
            .store(n.saturating_add(1), Ordering::Relaxed);
    }

    /// Non-draw GPU work disqualifies this recording even when its caller
    /// bypasses CmdStream or has already materialized a large draw prefix.
    /// Merely acquiring a native handle is not an operation.
    #[inline]
    pub(crate) fn note_mixed_work(&self) {
        self.note_work(MIX_RAW);
        self.expose_native_handle();
    }

    /// An untracked handle can outlive the next typed push. Once exposed,
    /// neither stream capture nor deferred native waits can safely resume.
    #[inline]
    pub(crate) fn expose_native_handle(&self) {
        if self.native_start.load(Ordering::Relaxed) {
            self.raw_exposed.store(true, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn native_handle_exposed(&self) -> bool {
        self.raw_exposed.load(Ordering::Relaxed)
    }

    #[inline]
    fn note_work(&self, bit: u8) {
        // Single recording writer. Avoid a locked RMW on each barrier.
        let bits = self.work_kinds.load(Ordering::Relaxed);
        self.work_kinds.store(bits | bit, Ordering::Relaxed);
    }

    pub(crate) fn has_draws(&self) -> bool {
        self.saw_draw.load(Ordering::Relaxed)
    }

    /// Called after the last indirect flush and before early replay can
    /// clear the stream. A split never trains the next whole recording.
    pub(crate) fn finish_title_recording(&self, split_draws: Option<bool>) -> u8 {
        if !crate::direct_native::enabled() {
            return 0;
        }
        let native = self.native_start.load(Ordering::Relaxed);
        let draws = split_draws.unwrap_or_else(|| self.has_draws());
        let commands = if native {
            self.native_push_count()
        } else {
            self.stream_cmd_count().max(self.early_materialized_cmds())
        };
        let prior = self.prior_hot.load(Ordering::Relaxed);
        let slot = self.phase_slot.load(Ordering::Relaxed);
        let kinds = self.work_kinds.load(Ordering::Relaxed);
        if native {
            Event::NativePushes.add(commands);
        }
        if draws && kinds & ORDERED != 0 {
            Event::Ordered.note();
        }
        let reason = if split_draws.is_some() {
            Some(Event::Split)
        } else if kinds & !ORDERED != 0 {
            if draws {
                for (bit, event) in [
                    (MIX_COMPUTE, Event::MixedCompute),
                    (MIX_COPY, Event::MixedCopy),
                    (MIX_CLEAR, Event::MixedClear),
                    (MIX_RAW, Event::MixedRaw),
                ] {
                    if kinds & bit != 0 {
                        event.note();
                    }
                }
            }
            Some(Event::Mixed)
        } else if !draws || commands < early_replay_min_cmds() {
            Some(Event::Small)
        } else {
            None
        };
        crate::direct_native::train_phase(slot, reason.is_none());
        if let Some(reason) = reason {
            if draws {
                reason.note();
            }
            if native {
                Event::Changed.note();
            }
            return 0;
        }
        Event::Eligible.note();
        if native {
            Event::Used.note();
            if slot != 0 {
                Event::PhaseUsed.note();
            }
            if kinds & ORDERED != 0 {
                Event::OrderedUsed.note();
            }
            Event::Pushes.add(commands);
        } else if prior < 2 {
            Event::Warming.note();
        } else {
            Event::Blocked.note();
        }
        // Never transfer a phase score into an unrelated, unkeyed reset.
        if slot == 0 {
            prior.saturating_add(1).min(2)
        } else {
            0
        }
    }

    /// Stops stream capture and drops any buffered commands without replaying
    /// them (used when discarding a GPU-empty list before closing it).
    pub(crate) fn discard_stream(&self) {
        self.stream_capturing.store(false, Ordering::Release);
        self.stream_has_gpu_work.store(false, Ordering::Relaxed);
        self.stream_len.store(0, Ordering::Relaxed);
        self.early_materialized_cmds.store(0, Ordering::Relaxed);
        self.cutoff_commands.store(0, Ordering::Relaxed);
        self.reset_profile();
        if self.stream_dirty.swap(false, Ordering::AcqRel) {
            let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            s.clear();
            self.stream_dirty.store(false, Ordering::Release);
        }
    }

    /// Drain onto the owning list before handing out a potentially retained handle.
    pub(crate) fn materialize_into(&self, target: &crate::host::HostList) {
        self.expose_native_handle();
        self.materialize_into_inner(target, Event::ForcedCmds);
    }

    /// A suffix must never be donated or submitted independently of the
    /// commands already on this list, including a part closed before a wait.
    pub(crate) fn finish_native_tail(&self, target: &crate::host::HostList) {
        if self.native_start.load(Ordering::Relaxed) && self.is_stream_capturing() {
            self.materialize_into_inner(target, Event::TailCmds);
        }
    }

    /// Background early-replay materialization: replays `CmdStream` onto `target` while
    /// leaving `target` deferred-open (`deferred_close = true`) so subsequent `BARRIER_ONLY`
    /// and tiny `CmdStream` lists still coalesce onto it at `Host::gather`, promoting any
    /// trailing `SYNC_NONE` texture barriers (`has_following_work = true`) for D3D12 `#1417`
    /// Debug Layer legality.
    fn early_materialize_into(&self, target: &crate::host::HostList) {
        if self.materialize_into_inner(target, Event::EarlyCmds) {
            self.mark_non_pure_barrier();
            STATS[EARLY_REPLAYED].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn materialize_into_inner(&self, target: &crate::host::HostList, cause: Event) -> bool {
        if self.is_host_closed() {
            self.discard_stream();
            return false;
        }
        if !self.stream_capturing.swap(false, Ordering::AcqRel) {
            return false;
        }
        let native = self.native_start.load(Ordering::Relaxed);
        let resume = native && matches!(cause, Event::SpillCmds) && !self.native_handle_exposed();
        if !self.stream_dirty.load(Ordering::Acquire) {
            self.stream_capturing.store(resume, Ordering::Release);
            return false;
        }
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        let replay = !s.cmds.is_empty();
        if replay {
            target.invalidate_native_global_barrier();
            target.card_zones.reset_last_key();
            let mut tracker = if native {
                ReplayTracker::after_native()
            } else {
                ReplayTracker::fresh_empty()
            };
            s.note_replay_volume(cause);
            // Same recording, no donor OM reset. Its prior state is unknown
            // and its last barrier may be followed by work or another donor.
            let following = native || matches!(cause, Event::EarlyCmds);
            s.replay_onto(target, &mut tracker, false, native, following);
            tracker.flush_pending_barriers(target.raw_d3d_list_v7());
            // Preserve every COM interface recorded onto `target` by `replay_onto` before
            // clearing `s`: unlike `replay_captured_onto` (whose stream stays alive until
            // GPU retirement), `materialize_into` clears `s` while `target` is still open.
            {
                let mut keep = target.keep_batch();
                keep.keep_slice(&s.sigs);
                keep.keep_slice(&s.resources);
                keep.keep_slice(&s.psos);
                keep.keep_slice(&s.roots);
                keep.keep_slice(&s.heaps);
            }
            target.sync_direct_state_from_replay(tracker.into_direct_state());
            let mat_cmds = self.early_materialized_cmds().saturating_add(s.len());
            self.early_materialized_cmds
                .store(mat_cmds, Ordering::Release);
            self.stream_len.store(0, Ordering::Relaxed);
            self.stream_has_gpu_work.store(false, Ordering::Relaxed);
            STATS[STREAMS_MATERIALIZED].fetch_add(1, Ordering::Relaxed);
        }
        let tag = s.fg_tag;
        s.clear();
        if resume {
            // Bind metadata may arrive before the next typed push. Keep the
            // tag for a repeated bind but invalidate its old access proofs.
            s.fg_tag = tag;
            s.fg_dag_opaque_write = true;
            s.fg_has_writes = true;
            s.fg_reads_opaque = true;
        }
        self.stream_dirty.store(resume, Ordering::Release);
        self.stream_capturing.store(resume, Ordering::Release);
        replay
    }

    /// Schedules asynchronous background pre-replay of `target`'s `CmdStream` onto
    /// `pegasus-replay-0..2` right after title `Close()` when eligible (`PEGASUS_EARLY_REPLAY=1`).
    ///
    /// # Safety Contract
    /// Every lifecycle transition that moves, submits, resets, or drops `target` (`detach`,
    /// `detach_parts`, `host_lists_of`, `reset`, `TitleList::drop`) MUST call
    /// [`Self::finish_or_cancel_early_replay`] first so `target` stays pinned and exclusively
    /// owned while queued or running.
    pub(crate) fn maybe_schedule_early_replay(&self, target: &crate::host::HostList) -> bool {
        if !early_replay_enabled() {
            return false;
        }
        let cmd_count = self.stream_cmd_count();
        let eligible_fast = is_early_replay_eligible(
            self.is_deferred_open(),
            self.is_stream_capturing(),
            self.has_pending_barriers(),
            self.has_stream_gpu_cmds(),
            cmd_count,
            early_replay_min_cmds(),
            false,
        );
        if !eligible_fast {
            return false;
        }
        if pegasus_framegraph::auto_async_enabled() && self.is_auto_async_compute_eligible() {
            return false;
        }
        fn on_enqueue(addr: usize) -> bool {
            // SAFETY: caller owns pinned `&HostList` inside `TitleList` until `finish_or_cancel`.
            let hl = unsafe { &*(addr as *const crate::host::HostList) };
            hl.coalesce
                .early_state
                .compare_exchange(
                    EARLY_IDLE,
                    EARLY_QUEUED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
        }
        fn claim(addr: usize) -> bool {
            // SAFETY: invoked under `wake_mu` before `cancel_or_wait_bg` can release `hl`.
            let hl = unsafe { &*(addr as *const crate::host::HostList) };
            hl.coalesce
                .early_state
                .compare_exchange(
                    EARLY_QUEUED,
                    EARLY_RUNNING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
        }
        fn run(addr: usize) {
            // SAFETY: `claim` transitioned `EARLY_QUEUED -> EARLY_RUNNING`; caller blocks in
            // `finish_or_cancel_early_replay` until `mark_done` stores `EARLY_DONE`.
            let hl = unsafe { &*(addr as *const crate::host::HostList) };
            hl.coalesce.early_materialize_into(hl);
        }
        fn mark_done(addr: usize) {
            // SAFETY: still exclusively owned until this Release store completes; worker
            // never dereferences `addr` afterwards.
            let hl = unsafe { &*(addr as *const crate::host::HostList) };
            hl.coalesce.early_state.store(EARLY_DONE, Ordering::Release);
        }
        crate::omnissiah_parallel::enqueue_early_replay(
            std::ptr::from_ref(target) as usize,
            on_enqueue,
            claim,
            run,
            mark_done,
        )
    }

    /// Cancels any pending background early-replay job or waits for an in-flight worker to
    /// finish before `target` is moved, submitted, reset, or dropped.
    ///
    /// Fast path (`EARLY_IDLE` or `EARLY_DONE`) is a single lock-free `Acquire` load.
    #[inline]
    pub(crate) fn finish_or_cancel_early_replay(&self, target: &crate::host::HostList) {
        let st = self.early_state.load(Ordering::Acquire);
        if st == EARLY_IDLE {
            return;
        }
        if st == EARLY_DONE {
            self.early_state.store(EARLY_IDLE, Ordering::Relaxed);
            return;
        }
        self.finish_or_cancel_early_replay_slow(target);
    }

    #[cold]
    fn finish_or_cancel_early_replay_slow(&self, target: &crate::host::HostList) {
        fn is_running(addr: usize) -> bool {
            // SAFETY: `target` is live for the duration of this call.
            let hl = unsafe { &*(addr as *const crate::host::HostList) };
            hl.coalesce.early_state.load(Ordering::Acquire) == EARLY_RUNNING
        }
        fn reset_idle(addr: usize) {
            // SAFETY: `target` is live for the duration of this call.
            let hl = unsafe { &*(addr as *const crate::host::HostList) };
            hl.coalesce.early_state.store(EARLY_IDLE, Ordering::Release);
        }
        let cancelled = crate::omnissiah_parallel::cancel_or_wait_early_replay(
            std::ptr::from_ref(target) as usize,
            is_running,
            reset_idle,
        );
        if cancelled {
            STATS[EARLY_REPLAY_CANCELLED].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Replays this list's captured stream onto `target` during `DeferredClose::finish`
    /// without clearing `stream` until `clear_recording` runs after flight completion.
    fn replay_captured_onto_with_scratch(
        &self,
        target: &crate::host::HostList,
        tracker: &mut ReplayTracker,
        scratch: &mut ReplayScratch,
        is_merged_segment: bool,
        has_prior_work: bool,
        has_following_work: bool,
    ) {
        let s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.note_replay_volume(if is_merged_segment {
            Event::DonorCmds
        } else {
            Event::SubmitCmds
        });
        s.replay_onto_with_scratch(
            target,
            tracker,
            scratch,
            is_merged_segment,
            has_prior_work,
            has_following_work,
        );
    }

    pub(crate) fn take_cutoff_commands(&self) -> usize {
        self.cutoff_commands.swap(0, Ordering::Relaxed)
    }

    fn native_start_allowed() -> bool {
        if !crate::direct_native::zero_replay_enabled()
            || !crate::direct_native::active_for_recording()
            || crate::direct_native::strict_mode()
        {
            Event::Gated.note();
            return false;
        }
        if !crate::direct_native::graphics_hooks_allow_native() {
            Event::Hooks.note();
            return false;
        }
        true
    }

    /// Appends a command to `stream` if capturing is still active and within the per-list
    /// command budget; if the budget is exceeded, materializes into `target` and returns
    /// `false` so the caller executes the command directly on `target.d3d_list()`.
    #[inline]
    fn with_stream_or_materialize(
        &self,
        target: &crate::host::HostList,
        kind: PushKind,
        f: impl FnOnce(&mut CmdStream),
    ) -> bool {
        match kind {
            PushKind::Draw => self.saw_draw.store(true, Ordering::Relaxed),
            PushKind::Compute | PushKind::ComputeState => self.note_work(MIX_COMPUTE),
            PushKind::Copy => self.note_work(MIX_COPY),
            PushKind::Clear => self.note_work(MIX_CLEAR),
            PushKind::OrderedBarrier => self.note_work(ORDERED),
            _ => {}
        }
        let native = self.native_start.load(Ordering::Relaxed);
        if !self.is_stream_capturing() && native && !self.is_host_closed() {
            if self.work_kinds.load(Ordering::Relaxed) & !ORDERED == 0 {
                self.note_native_push(kind);
                return false;
            }
            if self.native_handle_exposed() {
                return false;
            }
            // The prediction changed. Capture from the first incompatible op,
            // including compute state before bind metadata is collected.
            self.mark_non_pure_barrier();
            self.stream_capturing.store(true, Ordering::Release);
        }
        if !self.is_stream_capturing() {
            // Single recording writer. Count only pushes that would still
            // have fit before the ordinary coalescing budget spilled.
            let diverted = self.cutoff_commands.load(Ordering::Relaxed);
            if diverted != 0
                && self.early_materialized_cmds().saturating_add(diverted)
                    < crate::perf_flags::coalesce_v2_max_cmds()
            {
                self.cutoff_commands.store(diverted + 1, Ordering::Relaxed);
            }
            return false;
        }
        let max_cmds = crate::perf_flags::coalesce_v2_max_cmds();
        let len = self.stream_len.load(Ordering::Relaxed);
        if len == 0 && !native && self.phase_pending.load(Ordering::Relaxed) {
            // Some workers receive a list opened before entering the slot.
            self.phase_pending.store(false, Ordering::Relaxed);
            self.bind_phase();
        }
        if len == 0
            && !native
            && matches!(
                kind,
                PushKind::State
                    | PushKind::GraphicsState
                    | PushKind::Draw
                    | PushKind::OrderedBarrier
            )
            && self.work_kinds.load(Ordering::Relaxed) & !ORDERED == 0
            && self.prior_hot.load(Ordering::Relaxed) >= 2
            && target.records_for_title()
            && !target.is_compute()
            && !self.stream_dirty.load(Ordering::Relaxed)
            && !self.is_host_closed()
            && (!self.has_pending_barriers() || kind == PushKind::OrderedBarrier)
            && Self::native_start_allowed()
        {
            if kind == PushKind::State {
                Event::StateFirst.note();
            }
            // No prefix exists. The caller records this very command through
            // its existing native path, retaining the same host and allocator.
            Event::NativeStarts.note();
            self.native_start.store(true, Ordering::Relaxed);
            self.stream_capturing.store(false, Ordering::Release);
            self.note_native_push(kind);
            return false;
        }
        if len >= max_cmds {
            self.materialize_into_inner(target, Event::SpillCmds);
            if !native {
                return false;
            }
            // Capture the trigger in the resumed suffix, including a
            // dispatch whose hook decision has not yet been evaluated.
        }
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        if !self.stream_capturing.load(Ordering::Acquire) {
            return false;
        }
        // Check the runtime gates only when the stream shape reaches
        // the legacy cutoff, not for every captured setter.
        let direct_cutoff_hit = !native
            && crate::direct_native::should_materialize_for_direct_graphics(
                true,
                target.is_compute(),
                s.has_graphics || kind.graphics(),
                s.has_dispatch,
                s.has_compute_indirect,
                s.len(),
                s.gfx_draws,
            )
            && crate::direct_native::active_for_recording();
        if s.len() >= max_cmds || direct_cutoff_hit {
            drop(s);
            if direct_cutoff_hit {
                self.drop_pending();
                self.mark_non_pure_barrier();
            }
            let cause = if direct_cutoff_hit {
                Event::CutoffCmds
            } else {
                Event::SpillCmds
            };
            if self.materialize_into_inner(target, cause) && direct_cutoff_hit {
                self.cutoff_commands.store(1, Ordering::Relaxed);
                crate::direct_native::note_direct_list();
            }
            return false;
        }
        f(&mut s);
        self.stream_dirty.store(true, Ordering::Release);
        if kind.gpu_work() {
            s.has_gpu_work = true;
            self.stream_has_gpu_work.store(true, Ordering::Release);
        }
        if kind.graphics() {
            s.has_graphics = true;
        }
        self.stream_len.store(s.len(), Ordering::Release);
        true
    }

    pub(crate) fn push_descriptor_heaps(
        &self,
        target: &crate::host::HostList,
        heaps: &[Option<ID3D12DescriptorHeap>],
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::State, |s| {
            let first = s.heaps.len() as u32;
            let mut count = 0u8;
            for h in heaps.iter().flatten() {
                s.heaps.push(h.clone());
                count += 1;
            }
            s.push_cmd(StreamCmd::SetDescriptorHeaps { first, count });
        })
    }

    pub(crate) fn push_root_signature(
        &self,
        target: &crate::host::HostList,
        compute: bool,
        root: &ID3D12RootSignature,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::root(compute), |s| {
            let idx = s.intern_root(root);
            s.push_cmd(StreamCmd::SetRootSignature { compute, idx });
        })
    }

    pub(crate) fn push_pipeline_state(
        &self,
        target: &crate::host::HostList,
        pso: &ID3D12PipelineState,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::State, |s| {
            let idx = s.intern_pso(pso);
            s.push_cmd(StreamCmd::SetPipelineState(idx));
        })
    }

    pub(crate) fn push_pipeline_state_shared(
        &self,
        target: &crate::host::HostList,
        shared: &std::sync::Arc<crate::pipeline::host::SharedPso>,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::State, |s| {
            let idx = s.intern_pso_shared(shared);
            s.push_cmd(StreamCmd::SetPipelineState(idx));
        })
    }

    pub(crate) fn push_depth_bias(
        &self,
        target: &crate::host::HostList,
        bias: f32,
        clamp: f32,
        slope: f32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            s.push_cmd(StreamCmd::RSSetDepthBias { bias, clamp, slope });
        })
    }

    pub(crate) fn push_root_address(
        &self,
        target: &crate::host::HostList,
        compute: bool,
        kind: u8,
        param: u32,
        value: u64,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::root(compute), |s| {
            s.push_cmd(StreamCmd::SetRootAddress {
                compute,
                kind,
                param,
                value,
            });
        })
    }

    pub(crate) fn push_root_constants(
        &self,
        target: &crate::host::HostList,
        compute: bool,
        param: u32,
        first_word: u32,
        words: &[u32],
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::root(compute), |s| {
            let start = s.dwords.len() as u32;
            s.dwords.extend_from_slice(words);
            s.push_cmd(StreamCmd::SetRootConstants {
                compute,
                param,
                first_word,
                start,
                count: words.len() as u32,
            });
        })
    }

    pub(crate) fn push_root_constant(
        &self,
        target: &crate::host::HostList,
        compute: bool,
        param: u32,
        value: u32,
        offset: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::root(compute), |s| {
            s.push_cmd(StreamCmd::SetRootConstant {
                compute,
                param,
                value,
                offset,
            });
        })
    }

    pub(crate) fn push_topology(&self, target: &crate::host::HostList, topo: i32) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            s.push_cmd(StreamCmd::IASetPrimitiveTopology(topo));
        })
    }

    pub(crate) fn push_vertex_buffers(
        &self,
        target: &crate::host::HostList,
        start_slot: u32,
        views: &[D3D12_VERTEX_BUFFER_VIEW],
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            let first = s.vbvs.len() as u32;
            s.vbvs.extend_from_slice(views);
            s.push_cmd(StreamCmd::IASetVertexBuffers {
                start_slot,
                first,
                count: views.len() as u32,
            });
        })
    }

    pub(crate) fn push_index_buffer(
        &self,
        target: &crate::host::HostList,
        view: Option<D3D12_INDEX_BUFFER_VIEW>,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            s.push_cmd(StreamCmd::IASetIndexBuffer(view));
        })
    }

    pub(crate) fn push_viewports(
        &self,
        target: &crate::host::HostList,
        vps: &[D3D12_VIEWPORT],
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            let first = s.viewports.len() as u32;
            s.viewports.extend_from_slice(vps);
            s.push_cmd(StreamCmd::RSSetViewports {
                first,
                count: vps.len() as u32,
            });
        })
    }

    pub(crate) fn push_scissors(&self, target: &crate::host::HostList, rects: &[RECT]) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            let first = s.rects.len() as u32;
            s.rects.extend_from_slice(rects);
            s.push_cmd(StreamCmd::RSSetScissorRects {
                first,
                count: rects.len() as u32,
            });
        })
    }

    pub(crate) fn push_blend_factor(
        &self,
        target: &crate::host::HostList,
        factor: Option<[f32; 4]>,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            s.push_cmd(StreamCmd::OMSetBlendFactor(factor));
        })
    }

    pub(crate) fn push_stencil_ref(&self, target: &crate::host::HostList, reference: u32) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            s.push_cmd(StreamCmd::OMSetStencilRef(reference));
        })
    }

    pub(crate) fn push_depth_bounds(
        &self,
        target: &crate::host::HostList,
        low: f32,
        high: f32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            s.push_cmd(StreamCmd::OMSetDepthBounds { low, high });
        })
    }

    pub(crate) fn push_render_targets(
        &self,
        target: &crate::host::HostList,
        rtvs: &[(
            Option<&ID3D12Resource>,
            Option<D3D12_RENDER_TARGET_VIEW_DESC>,
        )],
        dsv: Option<(&ID3D12Resource, Option<D3D12_DEPTH_STENCIL_VIEW_DESC>)>,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::GraphicsState, |s| {
            if !s.seen_draw {
                s.sets_targets_before_draw = true;
            }
            let first_rtv = s.rtvs.len() as u32;
            for (res, desc) in rtvs {
                let res_idx = match res {
                    Some(r) => s.intern_resource(r),
                    None => u32::MAX,
                };
                s.rtvs.push(RtvSpec {
                    res_idx,
                    desc: *desc,
                });
            }
            let dsv_idx = match dsv {
                Some((r, desc)) => {
                    let res_idx = s.intern_resource(r);
                    let idx = s.dsvs.len() as u32;
                    s.dsvs.push(DsvSpec { res_idx, desc });
                    idx
                }
                None => u32::MAX,
            };
            s.push_cmd(StreamCmd::OMSetRenderTargets {
                first_rtv,
                rtv_count: rtvs.len() as u8,
                dsv_idx,
            });
        })
    }

    pub(crate) fn push_clear_rtv(
        &self,
        target: &crate::host::HostList,
        res: &ID3D12Resource,
        desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
        color: [f32; 4],
        rects: Option<&[RECT]>,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Clear, |s| {
            s.has_clear = true;
            let res_idx = s.intern_resource(res);
            let rtv_idx = s.rtvs.len() as u32;
            s.rtvs.push(RtvSpec { res_idx, desc });
            let first_rect = s.rects.len() as u32;
            let (has_rects, rect_count) = match rects {
                Some(slice) => {
                    s.rects.extend_from_slice(slice);
                    (true, slice.len() as u32)
                }
                None => (false, 0),
            };
            s.push_cmd(StreamCmd::ClearRenderTargetView {
                rtv_idx,
                color,
                first_rect,
                rect_count,
                has_rects,
            });
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_clear_dsv(
        &self,
        target: &crate::host::HostList,
        res: &ID3D12Resource,
        desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
        flags: i32,
        depth: f32,
        stencil: u8,
        rects: Option<&[RECT]>,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Clear, |s| {
            s.has_clear = true;
            let res_idx = s.intern_resource(res);
            let dsv_idx = s.dsvs.len() as u32;
            s.dsvs.push(DsvSpec { res_idx, desc });
            let first_rect = s.rects.len() as u32;
            let (has_rects, rect_count) = match rects {
                Some(slice) => {
                    s.rects.extend_from_slice(slice);
                    (true, slice.len() as u32)
                }
                None => (false, 0),
            };
            s.push_cmd(StreamCmd::ClearDepthStencilView {
                dsv_idx,
                flags,
                depth,
                stencil,
                first_rect,
                rect_count,
                has_rects,
            });
        })
    }

    pub(crate) fn push_draw_instanced(
        &self,
        target: &crate::host::HostList,
        vtx: u32,
        inst: u32,
        start_vtx: u32,
        start_inst: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Draw, |s| {
            s.seen_draw = true;
            s.gfx_draws = s.gfx_draws.saturating_add(1);
            s.push_cmd(StreamCmd::DrawInstanced {
                vtx,
                inst,
                start_vtx,
                start_inst,
            });
        })
    }

    pub(crate) fn push_draw_indexed_instanced(
        &self,
        target: &crate::host::HostList,
        idx: u32,
        inst: u32,
        start_idx: u32,
        base_vtx: i32,
        start_inst: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Draw, |s| {
            s.seen_draw = true;
            s.gfx_draws = s.gfx_draws.saturating_add(1);
            s.push_cmd(StreamCmd::DrawIndexedInstanced {
                idx,
                inst,
                start_idx,
                base_vtx,
                start_inst,
            });
        })
    }

    /// Records Phase 3/3C `OpaqueWriteFence`, semantic tag, and exact bound resource-access
    /// hints for the active pipeline bound in `draw/bind.rs`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn note_fg_bind_with_accesses(
        &self,
        tag: pegasus_framegraph::tags::FgPassTag,
        hard_opaque_write: bool,
        dag_opaque_write: bool,
        has_writes: bool,
        reads_opaque: bool,
        accesses_complete: bool,
        accesses: &[pegasus_framegraph::dag::FgResAccess],
    ) {
        if !self.stream_capturing.load(Ordering::Acquire) {
            return;
        }
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        self.stream_dirty.store(true, Ordering::Release);
        s.fg_tag = tag;
        s.fg_dag_opaque_write = dag_opaque_write;
        s.fg_has_writes = has_writes || dag_opaque_write;
        s.fg_reads_opaque = reads_opaque;
        s.fg_accesses_complete = accesses_complete && !dag_opaque_write && !reads_opaque;
        if !dag_opaque_write && !accesses.is_empty() && accesses.len() <= u16::MAX as usize {
            s.fg_bound_access_start = s.fg_accesses.len() as u32;
            s.fg_bound_access_len = accesses.len() as u16;
            s.fg_accesses.extend_from_slice(accesses);
        } else {
            s.fg_bound_access_start = 0;
            s.fg_bound_access_len = 0;
        }
        if hard_opaque_write {
            s.has_hard_opaque_write = true;
        }
    }

    /// Returns `true` iff this list's captured stream is a pure-compute, non-opaque,
    /// compute-queue-legal command sequence eligible for Phase 3B auto-async offload.
    pub(crate) fn is_auto_async_compute_eligible(&self) -> bool {
        if self.native_start.load(Ordering::Relaxed) || !self.is_stream_capturing() {
            return false;
        }
        let s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.is_auto_async_compute_eligible()
    }

    /// Replays this list's captured pure-compute stream onto an `ASYNC_RT` compute slot.
    pub(crate) fn replay_onto_compute_slot(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        zones: &crate::cardzones::ListZones,
    ) -> (u32, Vec<usize>) {
        let s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.note_replay_volume(Event::AsyncCmds);
        crate::direct_native::note_replay(s.len(), true, false);
        s.replay_onto_compute_slot(cmd, cmd_v7, zones)
    }

    pub(crate) fn push_dispatch(
        &self,
        target: &crate::host::HostList,
        x: u32,
        y: u32,
        z: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Compute, |s| {
            let cmd_idx = s.cmds.len() as u32;
            s.has_dispatch = true;
            if pegasus_framegraph::dag_enabled() {
                s.dispatch_meta.push(DispatchMeta {
                    cmd_idx,
                    tag: s.fg_tag,
                    opaque_write: s.fg_dag_opaque_write,
                    has_writes: s.fg_has_writes,
                    reads_opaque: s.fg_reads_opaque,
                    accesses_complete: s.fg_accesses_complete,
                    access_start: s.fg_bound_access_start,
                    access_len: s.fg_bound_access_len,
                });
            }
            s.push_cmd(StreamCmd::Dispatch { x, y, z });
        })
    }

    pub(crate) fn push_dispatch_mesh(
        &self,
        target: &crate::host::HostList,
        x: u32,
        y: u32,
        z: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Draw, |s| {
            s.seen_draw = true;
            s.gfx_draws = s.gfx_draws.saturating_add(1);
            s.push_cmd(StreamCmd::DispatchMesh { x, y, z });
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_execute_indirect(
        &self,
        target: &crate::host::HostList,
        is_graphics: bool,
        sig: &ID3D12CommandSignature,
        max_count: u32,
        arg_buf: &ID3D12Resource,
        arg_off: u64,
        count_buf: Option<&ID3D12Resource>,
        count_off: u64,
    ) -> bool {
        let kind = if is_graphics {
            PushKind::Draw
        } else {
            PushKind::Compute
        };
        self.with_stream_or_materialize(target, kind, |s| {
            let cmd_idx = s.cmds.len() as u32;
            s.has_indirect = true;
            if is_graphics {
                s.seen_draw = true;
                s.gfx_draws = s.gfx_draws.saturating_add(1);
            } else {
                s.has_compute_indirect = true;
                if pegasus_framegraph::dag_enabled() {
                    s.dispatch_meta.push(DispatchMeta {
                        cmd_idx,
                        tag: s.fg_tag,
                        opaque_write: s.fg_dag_opaque_write,
                        has_writes: s.fg_has_writes,
                        reads_opaque: s.fg_reads_opaque,
                        accesses_complete: s.fg_accesses_complete,
                        access_start: s.fg_bound_access_start,
                        access_len: s.fg_bound_access_len,
                    });
                }
            }
            let sig_idx = s.intern_sig(sig);
            let arg_res_idx = s.intern_resource(arg_buf);
            let count_res_idx = match count_buf {
                Some(c) => s.intern_resource(c),
                None => u32::MAX,
            };
            s.push_cmd(StreamCmd::ExecuteIndirect {
                is_graphics,
                sig_idx,
                max_count,
                arg_res_idx,
                arg_off,
                count_res_idx,
                count_off,
            });
        })
    }

    pub(crate) fn push_enhanced_barrier(
        &self,
        target: &crate::host::HostList,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
    ) -> bool {
        self.push_enhanced_barrier_tagged(target, globals, &[], &[], textures, &[])
    }

    pub(crate) fn push_enhanced_barrier_tagged(
        &self,
        target: &crate::host::HostList,
        globals: &[GlobalBarrier],
        buffer_hosts: &[ID3D12Resource],
        buffers: &[BufferBarrier],
        textures: &[TextureBarrier],
        bg_targets: &[crate::shadow::BarrierTargetId],
    ) -> bool {
        if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
            return self.is_stream_capturing();
        }
        let compute = target.is_compute_type();
        self.with_stream_or_materialize(target, PushKind::OrderedBarrier, |s| {
            s.push_barrier_all_tagged(
                globals,
                buffer_hosts,
                buffers,
                textures,
                bg_targets,
                crate::perf_flags::opt_barrier_diet(),
                compute,
            );
        })
    }

    pub(crate) fn push_buffer_barriers(
        &self,
        target: &crate::host::HostList,
        entries: &[(&ID3D12Resource, [u32; 2], [u32; 2])],
    ) -> bool {
        if entries.is_empty() {
            return self.is_stream_capturing();
        }
        self.with_stream_or_materialize(target, PushKind::OrderedBarrier, |s| {
            let b_first = s.buffer_barriers.len() as u32;
            for &(res, stages, accesses) in entries {
                let res_idx = s.intern_resource(res);
                s.buffer_barriers.push(StreamBufferBarrier {
                    res_idx,
                    sync_before: stages[0],
                    sync_after: stages[1],
                    access_before: accesses[0],
                    access_after: accesses[1],
                });
            }
            s.push_cmd(StreamCmd::EnhancedBufferBarrier {
                b_first,
                b_count: entries.len() as u32,
            });
        })
    }

    pub(crate) fn push_copy_buffer_region(
        &self,
        target: &crate::host::HostList,
        dst: &ID3D12Resource,
        dst_off: u64,
        src: &ID3D12Resource,
        src_off: u64,
        bytes: u64,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Copy, |s| {
            s.has_buffer_copy = true;
            let dst_idx = s.intern_resource(dst);
            let src_idx = s.intern_resource(src);
            s.push_cmd(StreamCmd::CopyBufferRegion {
                dst_idx,
                dst_off,
                src_idx,
                src_off,
                bytes,
            });
        })
    }

    pub(crate) fn push_copy_resource(
        &self,
        target: &crate::host::HostList,
        dst: &ID3D12Resource,
        src: &ID3D12Resource,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::Copy, |s| {
            s.has_copy_resource = true;
            let dst_idx = s.intern_resource(dst);
            let src_idx = s.intern_resource(src);
            s.push_cmd(StreamCmd::CopyResource { dst_idx, src_idx });
        })
    }

    pub(crate) fn push_card_zone(
        &self,
        target: &crate::host::HostList,
        combined_key: u64,
        outer_scope: Option<&'static str>,
        label: Cow<'static, str>,
        is_list_open: bool,
    ) -> bool {
        self.with_stream_or_materialize(target, PushKind::State, |s| {
            let idx = s.zones.len() as u32;
            s.zones.push(ZoneMarkCmd {
                combined_key,
                outer_scope,
                label,
                is_list_open,
            });
            s.push_cmd(StreamCmd::CardZoneMark { idx });
        })
    }

    #[inline]
    pub(crate) fn set_deferred_close(&self, on: bool) {
        self.deferred_close.store(on, Ordering::Release);
    }

    #[inline]
    pub(crate) fn is_deferred_open(&self) -> bool {
        self.deferred_close.load(Ordering::Acquire) && !self.host_closed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn mark_non_pure_barrier(&self) {
        self.non_pure_barrier.store(true, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn is_non_pure_barrier(&self) -> bool {
        self.non_pure_barrier.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn has_pending_barriers(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Shadow-captures a `barriers::title_groups` batch while the list is still a
    /// `BARRIER_ONLY` candidate.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn capture_barriers(&self, globals: &[GlobalBarrier], textures: &[TextureBarrier]) {
        self.capture_barriers_all(globals, &[], &[], textures);
    }

    /// Shadow-captures a `barriers::title_groups` batch including owned scoped
    /// `D3D12_BUFFER_BARRIER`s while the list is still a `BARRIER_ONLY` candidate.
    pub(crate) fn capture_barriers_all(
        &self,
        globals: &[GlobalBarrier],
        buffer_hosts: &[ID3D12Resource],
        buffers: &[BufferBarrier],
        textures: &[TextureBarrier],
    ) {
        if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
            return;
        }
        if self.non_pure_barrier.load(Ordering::Relaxed) {
            return;
        }
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !p.textures.is_empty() && has_texture_overlap(&p.textures, textures) {
            p.globals.clear();
            p.buffers.clear();
            p.textures.clear();
            self.has_pending.store(false, Ordering::Release);
            self.non_pure_barrier.store(true, Ordering::Relaxed);
            return;
        }
        p.globals.extend_from_slice(globals);
        for (res, b) in buffer_hosts.iter().zip(buffers) {
            p.buffers.push(OwnedBufferBarrier {
                resource: res.clone(),
                desc: b.desc(),
            });
        }
        p.textures.extend_from_slice(textures);
        self.has_pending.store(true, Ordering::Release);
    }

    /// Drops any shadow-captured barriers (e.g. once the list is known to be a real list).
    pub(crate) fn drop_pending(&self) {
        if self.has_pending.swap(false, Ordering::AcqRel) {
            let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            p.globals.clear();
            p.buffers.clear();
            p.textures.clear();
        }
    }

    /// Resets per-recording coalescing state (called from `HostList::forget_recording`).
    pub(crate) fn clear_recording(&self) {
        self.deferred_close.store(false, Ordering::Relaxed);
        self.non_pure_barrier.store(false, Ordering::Relaxed);
        self.stream_capturing.store(false, Ordering::Relaxed);
        self.stream_has_gpu_work.store(false, Ordering::Relaxed);
        self.stream_len.store(0, Ordering::Relaxed);
        self.early_materialized_cmds.store(0, Ordering::Relaxed);
        self.cutoff_commands.store(0, Ordering::Relaxed);
        self.reset_profile();
        self.early_state.store(EARLY_IDLE, Ordering::Relaxed);
        self.drop_pending();
        if self.stream_dirty.swap(false, Ordering::AcqRel) {
            let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            s.clear();
            self.stream_dirty.store(false, Ordering::Release);
        }
    }

    /// Appends this list's captured barriers into `accum`, splitting into `overflow` if
    /// merging would create duplicate texture-resource entries in one `Barrier()`.
    pub(crate) fn fold_into_segments(
        &self,
        accum: &mut BarrierBatch,
        segments: &mut Vec<ReplaySegment>,
    ) {
        if !self.has_pending.load(Ordering::Acquire) {
            return;
        }
        let p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !accum.textures.is_empty() && has_texture_overlap(&accum.textures, &p.textures) {
            let flushed = std::mem::take(accum);
            segments.push(ReplaySegment::Barriers(flushed));
        }
        accum.globals.extend_from_slice(&p.globals);
        accum.buffers.extend(p.buffers.iter().cloned());
        accum.textures.extend_from_slice(&p.textures);
    }
}

/// Submit-time barrier accumulator attached to the currently open preceding command list.
#[derive(Default)]
pub(crate) struct BarrierBatch {
    globals: Vec<GlobalBarrier>,
    buffers: Vec<OwnedBufferBarrier>,
    textures: Vec<TextureBarrier>,
}

// SAFETY: `TextureBarrier.texture` is an immutable borrowed `ID3D12Resource*` kept alive by
// the owning `HostList::named` map for the full duration of the submission flight (never
// recycled until `final_fence` completes on the GPU, strictly after `DeferredClose::finish`).
unsafe impl Send for BarrierBatch {}

/// Ordered replay segment executed by [`DeferredClose`] onto a single host command list.
pub(crate) enum ReplaySegment {
    /// Folded enhanced-barrier batch (coalesced + duplicate-texture-free).
    Barriers(BarrierBatch),
    /// Captured micro-stream from `source` (`*const HostList` kept alive in `SentAhead::lists`).
    Stream {
        source: *const crate::host::HostList,
        /// `false` for the opening segment of an empty host list; `true` for merged followers.
        merged: bool,
    },
}

// SAFETY: `source` points into `SentAhead::lists` which is pinned and never recycled until
// `final_fence` completes on the GPU, strictly after `DeferredClose::finish`.
unsafe impl Send for ReplaySegment {}

/// One deferred replay + `Barrier()` + `HostList::finish_close()` job produced by
/// `Host::gather` and finalized right before `ExecuteCommandLists` — offloaded onto
/// `pegasus-submit` for async late graphics submissions.
pub(crate) struct DeferredClose {
    list: *const crate::host::HostList,
    /// Raw `ID3D12CommandAllocator` COM pointer backing `list`'s `LIST_SLOT` lease
    /// captured at `Host::gather` (`0` if unknown), used to guarantee strict D3D12
    /// command-allocator disjointness during parallel replay and chunk prefetching.
    allocator_raw: usize,
    list_index: usize,
    native_prefix: bool,
    segments: Vec<ReplaySegment>,
    tail_barriers: BarrierBatch,
    finished: bool,
}

// SAFETY: see `ReplaySegment` and struct doc.
unsafe impl Send for DeferredClose {}

impl DeferredClose {
    #[inline]
    pub(crate) fn new(
        list: &crate::host::HostList,
        list_index: usize,
        native_prefix: bool,
        segments: Vec<ReplaySegment>,
        tail_barriers: BarrierBatch,
    ) -> Self {
        Self {
            list: std::ptr::from_ref(list),
            allocator_raw: list.allocator_raw(crate::host::LIST_SLOT),
            list_index,
            native_prefix,
            segments,
            tail_barriers,
            finished: false,
        }
    }

    /// Shifts this close job's position in `Bundle::lists` after prepending `front` layer lists.
    #[inline]
    pub(crate) fn shift_index(&mut self, front: usize) {
        self.list_index += front;
    }

    #[inline]
    pub(crate) fn matches(&self, target: &crate::host::HostList) -> bool {
        let raw = std::ptr::from_ref(target);
        if std::ptr::eq(self.list, raw) {
            return true;
        }
        self.segments.iter().any(|seg| match seg {
            ReplaySegment::Stream { source, .. } => std::ptr::eq(*source, raw),
            ReplaySegment::Barriers(_) => false,
        })
    }

    #[inline]
    fn finish_in_place(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        // SAFETY: `list` and all `ReplaySegment::Stream` sources outlive `self`.
        let hl = unsafe { &*self.list };
        let compute = hl.is_compute_type();
        // A native recording with no donors has no replay work at all.
        // finish_close flushes its pending barriers and closes zones once.
        if self.native_prefix && self.segments.is_empty() && self.tail_barriers.is_empty() {
            hl.finish_close();
            return;
        }
        let mut tracker = if self.native_prefix {
            // Flush any deferred native barriers on `hl` strictly before replaying
            // folded segments or merged streams onto it.
            hl.flush_native_barriers_pending();
            ReplayTracker::after_native()
        } else {
            hl.card_zones.reset_last_key();
            ReplayTracker::fresh_empty()
        };
        let mut scratch = ReplayScratch::take_tls();
        let seg_count = self.segments.len();
        let has_tail = !self.tail_barriers.is_empty();
        let mut has_prior_work = self.native_prefix;
        for (idx, seg) in self.segments.iter_mut().enumerate() {
            let has_following_work = (idx + 1 < seg_count) || has_tail;
            match seg {
                ReplaySegment::Barriers(batch) => {
                    tracker.invalidate_targets();
                    batch.flush_merged_with_tracker(
                        hl,
                        &mut tracker,
                        compute,
                        has_prior_work,
                        has_following_work,
                    );
                }
                ReplaySegment::Stream { source, merged } => {
                    // SAFETY: `source` lives inside `SentAhead::lists` until GPU fence landing.
                    let src = unsafe { &**source };
                    src.coalesce.replay_captured_onto_with_scratch(
                        hl,
                        &mut tracker,
                        &mut scratch,
                        *merged,
                        has_prior_work || *merged,
                        has_following_work,
                    );
                    has_prior_work = true;
                }
            }
        }
        scratch.return_tls();
        if has_tail {
            self.tail_barriers.flush_merged_with_tracker(
                hl,
                &mut tracker,
                compute,
                has_prior_work,
                false,
            );
        }
        tracker.flush_pending_barriers(hl.raw_d3d_list_v7());
        hl.finish_close();
    }

    #[inline]
    fn estimated_cmd_count(&self) -> usize {
        let mut total = self.tail_barriers.entry_count();
        for seg in &self.segments {
            match seg {
                ReplaySegment::Barriers(b) => total += b.entry_count(),
                ReplaySegment::Stream { source, .. } => {
                    // SAFETY: `source` lives inside `SentAhead::lists` until GPU fence landing.
                    let src = unsafe { &**source };
                    total += src.coalesce.stream_cmd_count();
                }
            }
        }
        total
    }

    /// Defense-in-depth disjointness proof before fanning out `batch` across worker threads:
    /// verifies every target has a known non-zero `ID3D12CommandAllocator`, no two items share
    /// a target `HostList` OR backing `ID3D12CommandAllocator`, and no item's target `HostList`
    /// is simultaneously a stream donor of another item in `batch`.
    fn all_disjoint_targets(batch: &[Self]) -> bool {
        for i in 0..batch.len() {
            let target_i = batch[i].list;
            let alloc_i = batch[i].allocator_raw;
            if alloc_i == 0 {
                return false;
            }
            for j in (i + 1)..batch.len() {
                if std::ptr::eq(target_i, batch[j].list) || alloc_i == batch[j].allocator_raw {
                    return false;
                }
            }
            for (j, other) in batch.iter().enumerate() {
                if i == j {
                    continue;
                }
                for seg in &other.segments {
                    if let ReplaySegment::Stream { source, .. } = seg
                        && std::ptr::eq(target_i, *source)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Proves `batch` is safe to record & `Close()` on `pegasus-replay-0..2` concurrently with
    /// `ExecuteCommandLists` on lists backed by `active_allocators`:
    /// - Every item in `batch` satisfies [`Self::all_disjoint_targets`] (known non-zero,
    ///   pairwise-distinct targets and allocators).
    /// - `active_allocators` contains no unknown (`0`) entries.
    /// - No item's backing `ID3D12CommandAllocator` appears in `active_allocators`.
    fn prefetch_allocators_disjoint(batch: &[Self], active_allocators: &[usize]) -> bool {
        if !Self::all_disjoint_targets(batch) {
            return false;
        }
        if active_allocators.contains(&0) {
            return false;
        }
        for item in batch {
            if active_allocators.contains(&item.allocator_raw) {
                return false;
            }
        }
        true
    }

    /// Finalizes `batch`, fanning out across the persistent Phase 3 replay worker pool
    /// whenever `batch` contains `>= 2` disjoint items meeting the parallel threshold.
    fn finish_slice(batch: &mut [Self]) {
        if batch.is_empty() {
            return;
        }
        if batch.len() >= 2 && pegasus_framegraph::parallel_replay_enabled() {
            let total_cmds: usize = batch.iter().map(Self::estimated_cmd_count).sum();
            if crate::omnissiah_parallel::should_fan_out(batch.len(), total_cmds)
                && Self::all_disjoint_targets(batch)
            {
                crate::omnissiah_parallel::run_deferred_batch(batch, |item| {
                    item.finish_in_place();
                });
                return;
            }
        }
        for item in batch {
            item.finish_in_place();
        }
    }

    #[inline]
    pub(crate) fn finish(mut self) {
        self.finish_in_place();
    }

    #[inline]
    pub(crate) fn finish_all(mut items: Vec<Self>) {
        Self::finish_slice(&mut items);
    }

    /// Minimum estimated `StreamCmd` count for a `DeferredClose` item to be considered
    /// "heavy" when deciding whether to split a ready prefix ahead of it onto `DIRECT`
    /// while offloading the heavy close onto `pegasus-replay-0..2`.
    pub(crate) const HEAVY_DEFERRED_CLOSE_CMDS: usize = 96;

    /// Pure split planner: given sorted `(list_index, estimated_cmds)` pairs for pending
    /// `DeferredClose` items inside `chunk`, returns `Some(split_at)` if `chunk` starts with
    /// at least one already-closed or lightweight list (`< min_heavy_cmds`) followed by a
    /// heavy unclosed list (`>= min_heavy_cmds`) at `split_at > chunk.start`.
    ///
    /// Splitting at `split_at` lets `pegasus-submit` immediately fire the ready prefix
    /// (`chunk.start..split_at`, e.g. `CL_a` in `POST` right after `LaunchRt`) onto `DIRECT`
    /// while `pegasus-replay-0..2` replay the heavy suffix (`split_at..chunk.end`, e.g. `CL_b`)
    /// concurrently — eradicating the even-frame `0.59-1.49 ms` `MID -> POST` dead-idle stall.
    #[cfg(test)]
    #[inline]
    pub(crate) fn ready_prefix_split_from_counts(
        pending_in_chunk: &[(usize, usize)],
        chunk: std::ops::Range<usize>,
        min_heavy_cmds: usize,
    ) -> Option<usize> {
        if chunk.len() < 2 {
            return None;
        }
        for &(list_index, cmds) in pending_in_chunk {
            if list_index < chunk.start {
                continue;
            }
            if list_index >= chunk.end {
                break;
            }
            if cmds >= min_heavy_cmds {
                return (list_index > chunk.start).then_some(list_index);
            }
        }
        None
    }

    /// Scans `items[cursor..]` within `chunk` and returns `Some(split_at)` when a non-empty
    /// already-closed/lightweight prefix precedes a heavy unclosed `DeferredClose` item.
    #[inline]
    pub(crate) fn ready_prefix_split(
        items: &[Self],
        cursor: usize,
        chunk: std::ops::Range<usize>,
        min_heavy_cmds: usize,
    ) -> Option<usize> {
        if chunk.len() < 2 {
            return None;
        }
        for item in &items[cursor..] {
            if item.list_index < chunk.start {
                continue;
            }
            if item.list_index >= chunk.end {
                break;
            }
            if item.estimated_cmd_count() >= min_heavy_cmds {
                return (item.list_index > chunk.start).then_some(item.list_index);
            }
        }
        None
    }

    /// Returns the exclusive index in `items` covering every sorted deferred close starting at
    /// `start` whose `list_index < end_exclusive`.
    #[inline]
    pub(crate) fn slice_end_before(items: &[Self], start: usize, end_exclusive: usize) -> usize {
        let mut end = start;
        while end < items.len() && items[end].list_index < end_exclusive {
            end += 1;
        }
        end
    }

    /// Launches a disjoint slice of upcoming `DeferredClose` items asynchronously onto
    /// `pegasus-replay-0..2` so replay of chunk `k + 1` overlaps concurrently with
    /// `ExecuteCommandLists` of chunk `k` on `pegasus-submit` (`PEGASUS_EARLY_REPLAY=1`),
    /// strictly refusing overlap whenever any backing `ID3D12CommandAllocator` is shared
    /// with `active_allocators` or unknown (`0`).
    pub(crate) fn try_start_prefetch<'a>(
        batch: &'a mut [Self],
        active_allocators: &[usize],
    ) -> Option<crate::omnissiah_parallel::AsyncBatchGuard<'static, 'a, Self>> {
        fn trampoline(base: *const (), idx: usize) {
            // SAFETY: `AsyncBatchGuard` keeps `batch` exclusively borrowed for the generation
            // and the atomic cursor assigns each `idx` to at most one worker.
            unsafe {
                let item = &mut *(base as *mut DeferredClose).add(idx);
                item.finish_in_place();
            }
        }
        if !early_replay_enabled()
            || batch.is_empty()
            || !pegasus_framegraph::parallel_replay_enabled()
        {
            return None;
        }
        if !Self::prefetch_allocators_disjoint(batch, active_allocators) {
            STATS[PREFETCH_ALLOC_SKIPS].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let guard = crate::omnissiah_parallel::start_deferred_batch(batch, trampoline)?;
        STATS[PIPELINED_CHUNKS].fetch_add(1, Ordering::Relaxed);
        Some(guard)
    }

    /// Finalizes every sorted deferred close starting at `*cursor` whose `list_index < end_exclusive`,
    /// advancing `*cursor` past the finished prefix so each incremental `ExecuteCommandLists` chunk
    /// only closes the command lists it is about to submit (in parallel when eligible).
    #[inline]
    pub(crate) fn finish_before(items: &mut [Self], cursor: &mut usize, end_exclusive: usize) {
        let start = *cursor;
        *cursor = Self::slice_end_before(items, start, end_exclusive);
        Self::finish_slice(&mut items[start..*cursor]);
    }

    /// Finalizes any remaining deferred closes from `*cursor` to the end of `items`.
    #[inline]
    pub(crate) fn finish_remaining(items: &mut [Self], cursor: &mut usize) {
        let start = *cursor;
        *cursor = items.len();
        Self::finish_slice(&mut items[start..]);
    }
}

impl Drop for DeferredClose {
    fn drop(&mut self) {
        self.finish_in_place();
    }
}

impl BarrierBatch {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.buffers.is_empty() && self.textures.is_empty()
    }

    #[inline]
    fn entry_count(&self) -> usize {
        self.globals.len() + self.buffers.len() + self.textures.len()
    }

    /// Coalesces accumulated global and scoped buffer barriers and emits a single
    /// `ID3D12GraphicsCommandList7::Barrier` call onto `target_list`, keeping every
    /// buffer resource alive on `target_list` and promoting `SYNC_NONE` texture
    /// barriers when folded into a merged list.
    pub(crate) fn flush_merged_with_tracker(
        &mut self,
        target_list: &crate::host::HostList,
        tracker: &mut ReplayTracker,
        compute: bool,
        has_prior_work: bool,
        has_following_work: bool,
    ) {
        if self.is_empty() {
            return;
        }
        if has_prior_work || has_following_work {
            for tb in &mut self.textures {
                tb.sanitize_for_merge(has_prior_work, has_following_work);
            }
        }
        let prune_22c = crate::perf_flags::opt_prune_redundant_barriers();
        if prune_22c && !self.textures.is_empty() {
            barriers::record_pruned_noop_resource_barriers(barriers::prune_redundant_textures(
                &mut self.textures,
            ));
        }
        // Always deduplicate/merge same-resource buffer barriers to uphold `#1334`.
        coalesce_owned_buffers(&mut self.buffers, &mut self.globals, compute);
        if crate::perf_flags::opt_barrier_diet() {
            coalesce_globals(&mut self.globals, compute);
        }
        if prune_22c && self.buffers.is_empty() && self.textures.is_empty() {
            let cmd_v7 = target_list.raw_d3d_list_v7();
            let (pg, pr) = tracker.barrier_coalescer.push_all(
                &self.globals,
                &[],
                &[],
                compute,
                |gs, bs, ts| {
                    barriers::record_all_raw(cmd_v7, gs, bs, ts);
                },
            );
            barriers::record_pruned_globals(pg);
            barriers::record_pruned_noop_resource_barriers(pr);
            STATS[BARRIER_CALLS_EMITTED].fetch_add(1, Ordering::Relaxed);
            self.globals.clear();
            return;
        }
        thread_local! {
            static RAW_BUFFERS: std::cell::RefCell<Vec<BufferBarrier>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        RAW_BUFFERS.with_borrow_mut(|raw_buffers| {
            raw_buffers.clear();
            for entry in &self.buffers {
                target_list.keep_barrier_buffer(&entry.resource);
                raw_buffers.push(BufferBarrier::from_desc(&entry.resource, entry.desc));
            }
            if prune_22c {
                let cmd_v7 = target_list.raw_d3d_list_v7();
                let (pg, pr) = tracker.barrier_coalescer.push_all(
                    &self.globals,
                    raw_buffers,
                    &self.textures,
                    compute,
                    |gs, bs, ts| {
                        barriers::record_all_raw(cmd_v7, gs, bs, ts);
                    },
                );
                barriers::record_pruned_globals(pg);
                barriers::record_pruned_noop_resource_barriers(pr);
            } else {
                barriers::record_all_raw(
                    target_list.raw_d3d_list_v7(),
                    &self.globals,
                    raw_buffers,
                    &self.textures,
                );
            }
            raw_buffers.clear();
        });
        STATS[BARRIER_CALLS_EMITTED].fetch_add(1, Ordering::Relaxed);
        self.globals.clear();
        self.buffers.clear();
        self.textures.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.globals.clear();
        self.buffers.clear();
        self.textures.clear();
    }
}

/// Deduplicates and merges owned scoped buffer barriers targeting the same
/// `ID3D12Resource` across folded barrier-only lists, enforcing D3D12 Debug
/// Layer rule `#1334`. Conflicting non-mergeable entries fail closed to `globals`.
fn coalesce_owned_buffers(
    buffers: &mut Vec<OwnedBufferBarrier>,
    globals: &mut Vec<GlobalBarrier>,
    compute: bool,
) {
    if buffers.len() < 2 {
        return;
    }
    let mut out_len = 0usize;
    let mut coalesced = 0u64;
    for i in 0..buffers.len() {
        let next_ptr = buffers[i].resource.as_raw() as usize;
        let next_desc = buffers[i].desc;
        if let Some(pos) = buffers[..out_len]
            .iter()
            .position(|prev| prev.resource.as_raw() as usize == next_ptr)
        {
            let mut merged = buffers[pos].desc;
            if pegasus_framegraph::hazard::merge_same_resource_barrier(
                &mut merged,
                next_desc,
                compute,
                false,
            ) {
                buffers[pos].desc = merged;
                coalesced += 1;
            } else {
                let g1 =
                    BufferBarrier::from_desc(&buffers[pos].resource, buffers[pos].desc).as_global();
                let g2 = BufferBarrier::from_desc(&buffers[i].resource, next_desc).as_global();
                globals.push(if compute { g1.for_compute() } else { g1 });
                globals.push(if compute { g2.for_compute() } else { g2 });
                out_len -= 1;
                if pos < out_len {
                    buffers.swap(pos, out_len);
                }
                pegasus_framegraph::record_global_kept(2);
            }
        } else {
            if out_len != i {
                buffers.swap(out_len, i);
            }
            out_len += 1;
        }
    }
    buffers.truncate(out_len);
    if coalesced > 0 {
        pegasus_framegraph::record_buf_barriers_coalesced(coalesced);
    }
}

/// Returns true iff `a` and `b` share any host `ID3D12Resource` pointer.
#[inline]
pub(crate) fn has_texture_overlap(a: &[TextureBarrier], b: &[TextureBarrier]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    b.iter()
        .any(|tb| a.iter().any(|ta| ta.resource_ptr() == tb.resource_ptr()))
}

/// Deduplicates and merges global barriers across folded command lists using D3D12-legal
/// access combination rules (`GlobalBarrier::try_union_zero_work` under
/// `PEGASUS_PRUNE_REDUNDANT_BARRIERS=1`, falling back to `GlobalBarrier::absorb` when disabled).
pub(crate) fn coalesce_globals(globals: &mut Vec<GlobalBarrier>, compute: bool) {
    if globals.len() <= 1 {
        return;
    }
    let full = if compute {
        barriers::FULL.for_compute()
    } else {
        barriers::FULL
    };
    let prune_22c = crate::perf_flags::opt_prune_redundant_barriers();
    if globals.contains(&full) {
        let dropped = (globals.len() - 1) as u64;
        globals.clear();
        globals.push(full);
        if prune_22c {
            barriers::record_pruned_globals(dropped);
        }
        return;
    }
    let before = globals.len();
    let mut out_len = 0usize;
    for i in 0..globals.len() {
        let g = globals[i];
        let mut merged = false;
        for prev in &mut globals[..out_len] {
            if prune_22c {
                if let Some(unioned) = prev.try_union_zero_work(g) {
                    *prev = unioned;
                    merged = true;
                    break;
                }
            } else if prev.absorb(g) {
                merged = true;
                break;
            }
        }
        if !merged {
            globals[out_len] = g;
            out_len += 1;
        }
    }
    if prune_22c && out_len >= 2 {
        let mut compacted = 0usize;
        for i in 0..out_len {
            let g = globals[i];
            let mut merged = false;
            for prev in &mut globals[..compacted] {
                if let Some(unioned) = prev.try_union_zero_work(g) {
                    *prev = unioned;
                    merged = true;
                    break;
                }
            }
            if !merged {
                globals[compacted] = g;
                compacted += 1;
            }
        }
        out_len = compacted;
    }
    globals.truncate(out_len);
    if prune_22c && before > out_len {
        barriers::record_pruned_globals((before - out_len) as u64);
    }
}

const FOLDED_BARRIER_LISTS: usize = 0;
const SKIPPED_WRITE_ONLY: usize = 1;
const BARRIER_CALLS_EMITTED: usize = 2;
const SUBMITTED_TITLE_LISTS: usize = 3;
const MERGED_STREAM_LISTS: usize = 4;
const STATE_CALLS_ELIDED: usize = 5;
const STREAMS_MATERIALIZED: usize = 6;
const EARLY_KICKS: usize = 7;
const EARLY_REPLAYED: usize = 8;
const EARLY_REPLAY_CANCELLED: usize = 9;
const PIPELINED_CHUNKS: usize = 10;
const PREFETCH_ALLOC_SKIPS: usize = 11;
const READY_PREFIX_SPLITS: usize = 12;
const CROSS_OP_PREFETCHES: usize = 13;
static STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

#[inline]
pub(crate) fn note_ready_prefix_split() {
    STATS[READY_PREFIX_SPLITS].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_cross_op_prefetch() {
    STATS[CROSS_OP_PREFETCHES].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_early_kick() {
    STATS[EARLY_KICKS].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_folded_barrier_list() {
    STATS[FOLDED_BARRIER_LISTS].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_skipped_write_only() {
    STATS[SKIPPED_WRITE_ONLY].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_submitted_title_list() {
    STATS[SUBMITTED_TITLE_LISTS].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_merged_stream_list() {
    STATS[MERGED_STREAM_LISTS].fetch_add(1, Ordering::Relaxed);
}

static LAST_RATES: Mutex<[f64; 6]> = Mutex::new([0.0; 6]);

/// Non-destructive Coalesce 2.0 snapshot for `F10` forensic diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CoalesceSnapshot {
    pub(crate) lists_enabled: bool,
    pub(crate) v2_enabled: bool,
    pub(crate) submitted_per_frame: f64,
    pub(crate) stream_merged_per_frame: f64,
    pub(crate) state_elided_per_frame: f64,
    pub(crate) materialized_per_frame: f64,
    pub(crate) barrier_folded_per_frame: f64,
    pub(crate) write_only_per_frame: f64,
}

/// Returns the latest non-destructive per-frame Coalesce 2.0 rates without resetting counters.
pub(crate) fn snapshot() -> CoalesceSnapshot {
    let r = *LAST_RATES.lock().unwrap_or_else(|e| e.into_inner());
    CoalesceSnapshot {
        lists_enabled: crate::perf_flags::opt_coalesce_lists(),
        v2_enabled: crate::perf_flags::opt_coalesce_v2(),
        submitted_per_frame: r[0],
        stream_merged_per_frame: r[1],
        state_elided_per_frame: r[2],
        materialized_per_frame: r[3],
        barrier_folded_per_frame: r[4],
        write_only_per_frame: r[5],
    }
}

/// Emits one periodic diagnostic line summarizing per-frame command-list coalescing.
pub(crate) fn report_line(frame_count: f64) {
    if !crate::perf_flags::opt_coalesce_lists() || frame_count <= 0.0 {
        return;
    }
    let folded = STATS[FOLDED_BARRIER_LISTS].swap(0, Ordering::Relaxed);
    let write_only = STATS[SKIPPED_WRITE_ONLY].swap(0, Ordering::Relaxed);
    let emitted = STATS[BARRIER_CALLS_EMITTED].swap(0, Ordering::Relaxed);
    let submitted = STATS[SUBMITTED_TITLE_LISTS].swap(0, Ordering::Relaxed);
    let merged = STATS[MERGED_STREAM_LISTS].swap(0, Ordering::Relaxed);
    let elided = STATS[STATE_CALLS_ELIDED].swap(0, Ordering::Relaxed);
    let mat = STATS[STREAMS_MATERIALIZED].swap(0, Ordering::Relaxed);
    let early_kicks = STATS[EARLY_KICKS].swap(0, Ordering::Relaxed);
    let early_replayed = STATS[EARLY_REPLAYED].swap(0, Ordering::Relaxed);
    let early_cancelled = STATS[EARLY_REPLAY_CANCELLED].swap(0, Ordering::Relaxed);
    let pipelined_chunks = STATS[PIPELINED_CHUNKS].swap(0, Ordering::Relaxed);
    let prefetch_alloc_skips = STATS[PREFETCH_ALLOC_SKIPS].swap(0, Ordering::Relaxed);
    let ready_prefix_splits = STATS[READY_PREFIX_SPLITS].swap(0, Ordering::Relaxed);
    let cross_op_prefetches = STATS[CROSS_OP_PREFETCHES].swap(0, Ordering::Relaxed);
    if folded == 0 && write_only == 0 && submitted == 0 && merged == 0 {
        return;
    }
    let sub_f = submitted as f64 / frame_count;
    let mer_f = merged as f64 / frame_count;
    let eli_f = elided as f64 / frame_count;
    let mat_f = mat as f64 / frame_count;
    let fol_f = folded as f64 / frame_count;
    let wr_f = write_only as f64 / frame_count;
    if let Ok(mut last) = LAST_RATES.lock() {
        *last = [sub_f, mer_f, eli_f, mat_f, fol_f, wr_f];
    }
    tracing::info!(
        "coalesce lists: {:.1} submitted/f, {:.1} stream-merged/f ({:.1} state elided/f, {:.1} materialized/f, {:.1} early-replayed/f [{:.1} cancelled/f], {:.1} pipelined-chunks/f [{:.1} cross-op/f, {:.1} ready-splits/f, {:.1} alloc-skips/f]), {:.1} barrier-only folded/f ({:.1} fused Barrier calls/f), {:.1} write-only skipped/f, {:.1} early-kicks/f",
        sub_f,
        mer_f,
        eli_f,
        mat_f,
        early_replayed as f64 / frame_count,
        early_cancelled as f64 / frame_count,
        pipelined_chunks as f64 / frame_count,
        cross_op_prefetches as f64 / frame_count,
        ready_prefix_splits as f64 / frame_count,
        prefetch_alloc_skips as f64 / frame_count,
        fol_f,
        emitted as f64 / frame_count,
        wr_f,
        early_kicks as f64 / frame_count,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barriers::{
        ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, WHOLE, test_global_barrier,
        test_texture_barrier,
    };

    use windows::Win32::Graphics::Direct3D12 as d3d;

    const SYNC_ALL: u32 = d3d::D3D12_BARRIER_SYNC_ALL.0 as u32;
    const SYNC_COPY: u32 = d3d::D3D12_BARRIER_SYNC_COPY.0 as u32;
    const SYNC_COMPUTE: u32 = d3d::D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
    const ACCESS_COMMON: u32 = d3d::D3D12_BARRIER_ACCESS_COMMON.0 as u32;

    #[test]
    fn d47_phase_tracks_rotating_hosts_and_isolates_ordinals_and_mispredictions() {
        use crate::direct_native::with_recording_phase;
        use crate::host::pix_test_support::mock_host_list;

        let record = |hot: bool, expect_native: bool| {
            let (mut list, journal) = mock_host_list();
            list.mark_for_title();
            let c = &list.coalesce;
            c.mark_opened(true);
            c.arm_after_reset(0);
            assert_eq!(c.push_stencil_ref(&list, 13), !expect_native);
            if expect_native {
                list.direct_set_stencil_ref(13);
            }
            if hot {
                for _ in 0..early_replay_min_cmds() {
                    if !c.push_draw_instanced(&list, 3, 1, 0, 0) {
                        // SAFETY: open fake command list.
                        unsafe { list.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
                    }
                }
            }
            c.finish_title_recording(None);
            c.discard_stream();
            journal.assert_clean();
        };
        for pass in 0..3 {
            with_recording_phase(Some(241), || {
                record(true, pass == 2);
                with_recording_phase(Some(242), || record(false, false));
                record(false, false);
            });
        }
        record(false, false);
        with_recording_phase(Some(241), || record(false, true));
        with_recording_phase(Some(241), || record(true, false));
    }

    #[test]
    fn d47_replay_cause_and_submission_distinguish_forced_from_captured() {
        use crate::host::pix_test_support::mock_host_list;

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        assert!(c.push_stencil_ref(&list, 15));
        assert!(c.push_draw_instanced(&list, 3, 1, 0, 0));
        assert!(!list.direct_submission(true));
        let before = Event::ForcedCmds.count();
        list.materialize_stream();
        assert!(list.direct_submission(true));
        assert!(list.direct_submission(false));
        assert!(Event::ForcedCmds.count() >= before + 2);
        assert_eq!(c.native_push_count(), 0);
        journal.assert_clean();
    }

    #[test]
    fn d47_review105_direct_access_survives_close_only_for_this_recording() {
        use crate::host::pix_test_support::mock_host_list;

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        list.coalesce.mark_opened(true);
        let _ = list.d3d_list_direct();
        assert!(list.direct_submission(false));
        list.close_immediate();
        assert_eq!(list.direct_cmds_avoided_count(), 0);
        assert!(list.direct_submission(false));
        list.coalesce.clear_recording();
        list.coalesce.mark_opened(false);
        assert!(!list.direct_submission(false));
        journal.assert_clean();
    }

    #[test]
    fn d47_review105_mixed_raw_access_prevents_recapture_without_a_queued_tail() {
        use crate::host::pix_test_support::mock_host_list;

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        c.arm_after_reset(2);
        assert!(!c.push_stencil_ref(&list, 12));
        list.direct_set_stencil_ref(12);
        c.note_mixed_work();
        let _ = list.d3d_list_v7();
        assert!(!c.push_enhanced_barrier(&list, &[barriers::FULL], &[]));
        assert!(!c.push_dispatch(&list, 1, 1, 1));
        assert!(!c.is_stream_capturing());
        c.discard_stream();
        journal.assert_clean();
    }

    #[test]
    fn d47_review105_forced_tail_drain_is_terminal_until_reset() {
        use crate::host::pix_test_support::{FakePixCall, mock_host_list};
        use pegasus_framegraph::tags::FgPassTag;

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        c.arm_after_reset(2);
        assert!(!c.push_stencil_ref(&list, 17));
        list.direct_set_stencil_ref(17);
        assert!(c.push_dispatch(&list, 4, 1, 1));
        c.note_fg_bind_with_accesses(
            FgPassTag::ShadowTileRt,
            false,
            false,
            false,
            false,
            true,
            &[],
        );
        // SAFETY: raw injection must observe the previous dispatch first.
        unsafe { list.d3d_list().OMSetStencilRef(7) };
        assert!(!c.is_stream_capturing());
        assert!(!c.push_dispatch(&list, 8, 1, 1));
        // SAFETY: an open fake list after the raw injection.
        unsafe { list.d3d_list_direct().Dispatch(8, 1, 1) };
        assert!(!c.push_stencil_ref(&list, 3));
        list.direct_set_stencil_ref(3);
        list.close_immediate();
        assert_eq!(c.early_materialized_cmds(), 1);
        assert_eq!(
            *journal.ops.lock().unwrap(),
            [
                FakePixCall::OMSetStencilRef(17),
                FakePixCall::Dispatch(4, 1, 1),
                FakePixCall::OMSetStencilRef(7),
                FakePixCall::Dispatch(8, 1, 1),
                FakePixCall::OMSetStencilRef(3),
                FakePixCall::Close,
            ]
        );
        c.clear_recording();
        assert_eq!(c.stream.lock().unwrap().fg_tag, FgPassTag::Unknown);
        journal.assert_clean();
    }

    #[test]
    fn d47_unarmed_split_cannot_consume_a_worker_phase_ordinal() {
        use crate::direct_native::{next_phase_slot, with_recording_phase};
        use crate::host::pix_test_support::mock_host_list;

        let first = with_recording_phase(Some(243), next_phase_slot);
        assert_ne!(first, 0);
        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        with_recording_phase(Some(243), || {
            // A split continuation never receives a title Reset.
            assert!(c.push_stencil_ref(&list, 4));
            assert_eq!(next_phase_slot(), first);
        });
        c.discard_stream();
        c.mark_opened(true);
        c.arm_after_reset(0);
        with_recording_phase(Some(243), || {
            assert!(c.push_stencil_ref(&list, 8));
            assert_eq!(next_phase_slot(), first + 1);
        });
        c.discard_stream();
        journal.assert_clean();
    }

    #[test]
    fn d47_ordered_barriers_train_and_record_without_a_replayed_prefix() {
        use crate::host::pix_test_support::{FakePixCall, mock_host_list};

        for prior in 1..=2 {
            let (mut list, journal) = mock_host_list();
            list.mark_for_title();
            let c = &list.coalesce;
            c.mark_opened(true);
            c.arm_after_reset(prior);
            let wait = [barriers::FULL];
            c.capture_barriers(&wait, &[]);
            let captured = c.push_enhanced_barrier(&list, &wait, &[]);
            assert_eq!(captured, prior == 1);
            if !captured {
                list.record_native_barriers(&wait, &[], &[]);
            }
            for _ in 0..early_replay_min_cmds() {
                assert_eq!(c.push_draw_instanced(&list, 3, 1, 0, 0), captured);
                if !captured {
                    // SAFETY: recording on an open fake list.
                    unsafe { list.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
                }
            }
            assert_eq!(c.finish_title_recording(None), 2);
            if captured {
                c.discard_stream();
            } else {
                assert_eq!(c.early_materialized_cmds(), 0);
                assert!(c.is_non_pure_barrier());
                let ops = journal.ops.lock().unwrap();
                assert_eq!(ops[0], FakePixCall::Barrier(1));
                assert_eq!(ops[1], FakePixCall::DrawInstanced(3, 1, 0, 0));
                assert_eq!(ops.len(), early_replay_min_cmds() + 1);
            }
            journal.assert_clean();
        }
    }

    #[test]
    fn d47_changed_native_prefix_captures_compute_tail_on_its_own_host() {
        use crate::host::pix_test_support::{FakePixCall, make_fake_root, mock_host_list};

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        c.arm_after_reset(2);
        assert!(!c.push_stencil_ref(&list, 17));
        list.direct_set_stencil_ref(17);
        assert!(!c.push_draw_instanced(&list, 3, 1, 0, 0));
        // SAFETY: recording on an open fake list.
        unsafe { list.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
        list.record_native_barriers(&[barriers::FULL], &[], &[]);
        let root = make_fake_root();
        assert!(c.push_root_signature(&list, true, &root));
        assert!(c.push_dispatch(&list, 5, 1, 1));
        assert!(c.push_stencil_ref(&list, 0));
        assert!(c.push_draw_instanced(&list, 9, 1, 0, 0));
        assert!(!c.is_auto_async_compute_eligible());
        assert_eq!(c.finish_title_recording(None), 0);
        list.close();
        assert!(!c.is_stream_capturing());
        assert_eq!(c.early_materialized_cmds(), 4);
        list.finish_close();
        assert_eq!(
            *journal.ops.lock().unwrap(),
            [
                FakePixCall::OMSetStencilRef(17),
                FakePixCall::DrawInstanced(3, 1, 0, 0),
                FakePixCall::Barrier(1),
                FakePixCall::SetComputeRootSignature(root.as_raw() as usize),
                FakePixCall::Dispatch(5, 1, 1),
                FakePixCall::OMSetStencilRef(0),
                FakePixCall::DrawInstanced(9, 1, 0, 0),
                FakePixCall::Close,
            ]
        );
        journal.assert_clean();
    }

    #[test]
    fn d47_changed_clear_is_captured_and_disqualifies_a_native_start() {
        use crate::host::{fake_resource::stand_in, pix_test_support::mock_host_list};

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        c.arm_after_reset(2);
        assert!(!c.push_draw_instanced(&list, 3, 1, 0, 0));
        // SAFETY: recording on an open fake list.
        unsafe { list.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
        let rt = stand_in(0x3000);
        assert!(c.push_clear_rtv(&list, &rt, None, [0.25; 4], None));
        assert_eq!(c.finish_title_recording(None), 0);
        assert_eq!(c.stream_cmd_count(), 1);
        c.discard_stream();
        journal.assert_clean();
    }

    #[test]
    fn d47_native_from_first_graphics_command_and_ordered_donor() {
        use crate::host::pix_test_support::{FakePixCall, mock_host_list};

        let (mut host, journal) = mock_host_list();
        host.mark_for_title();
        host.coalesce.mark_opened(true);
        host.coalesce.arm_after_reset(2);
        assert!(!host.coalesce.push_stencil_ref(&host, 7));
        host.direct_set_stencil_ref(7);
        assert!(!host.coalesce.push_draw_instanced(&host, 3, 1, 0, 0));
        // SAFETY: the fake list is open for recording.
        unsafe { host.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
        assert_eq!(host.coalesce.stream_cmd_count(), 0);
        assert_eq!(host.coalesce.early_materialized_cmds(), 0);
        assert!(!host.coalesce.stream_dirty.load(Ordering::Relaxed));
        assert_eq!(host.effective_materialized_cmds(), 2);
        assert!(host.coalesce.is_non_pure_barrier());
        assert!(!host.is_direct_gpu_empty());
        assert_eq!(journal.ops.lock().unwrap().len(), 2);

        let (mut donor, donor_journal) = mock_host_list();
        donor.mark_for_title();
        donor.coalesce.mark_opened(true);
        assert!(donor.coalesce.push_dispatch(&donor, 4, 1, 1));
        donor.finish_close_discard();
        DeferredClose::new(
            &host,
            0,
            true,
            vec![ReplaySegment::Stream {
                source: &donor,
                merged: true,
            }],
            BarrierBatch::default(),
        )
        .finish();
        host.finish_close();
        assert_eq!(
            *journal.ops.lock().unwrap(),
            [
                FakePixCall::OMSetStencilRef(7),
                FakePixCall::DrawInstanced(3, 1, 0, 0),
                FakePixCall::Dispatch(4, 1, 1),
                FakePixCall::Close,
            ]
        );
        assert_eq!(*donor_journal.ops.lock().unwrap(), [FakePixCall::Close]);
        journal.assert_clean();
        donor_journal.assert_clean();
    }

    #[test]
    fn d47_native_state_first_learns_across_hosts_and_rejects_changed_work() {
        use crate::host::pix_test_support::{
            FakePixCall, make_fake_heap, make_fake_pso, mock_host_list,
        };

        let heaps = [Some(make_fake_heap())];
        let pso = make_fake_pso();
        let mut prior = 0;
        for pass in 0..3 {
            let (mut list, journal) = mock_host_list();
            list.mark_for_title();
            let c = &list.coalesce;
            c.mark_opened(true);
            c.arm_after_reset(prior);
            let capture = pass < 2;
            assert_eq!(c.push_descriptor_heaps(&list, &heaps), capture);
            if !capture {
                list.direct_set_descriptor_heaps(&heaps);
            }
            assert_eq!(c.push_pipeline_state(&list, &pso), capture);
            if !capture {
                list.direct_set_pipeline_state(&pso);
            }
            for _ in 2..early_replay_min_cmds() {
                assert_eq!(c.push_draw_instanced(&list, 3, 1, 0, 0), capture);
                if !capture {
                    // SAFETY: the mock is open with the test pipeline.
                    unsafe { list.d3d_list_direct().DrawInstanced(3, 1, 0, 0) };
                }
            }
            prior = c.finish_title_recording(None);
            assert_eq!(prior, (pass + 1).min(2));
            if capture {
                assert!(journal.ops.lock().unwrap().is_empty());
                c.discard_stream();
            } else {
                assert!(!c.is_stream_capturing());
                assert_eq!(c.native_push_count(), early_replay_min_cmds());
                assert_eq!(c.early_materialized_cmds(), 0);
                assert!(!c.stream_dirty.load(Ordering::Relaxed));
                assert!(!c.maybe_schedule_early_replay(&list));
                DeferredClose::new(&list, 0, true, vec![], BarrierBatch::default()).finish();
                let ops = journal.ops.lock().unwrap();
                assert_eq!(ops.len(), early_replay_min_cmds() + 1);
                assert_eq!(ops.last(), Some(&FakePixCall::Close));
            }
            journal.assert_clean();
        }
        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        c.arm_after_reset(prior);
        assert!(c.push_dispatch(&list, 4, 1, 1));
        assert!(c.push_draw_instanced(&list, 3, 1, 0, 0));
        assert_eq!(c.finish_title_recording(None), 0);
        c.clear_recording();
        c.mark_opened(true);
        assert!(c.push_stencil_ref(&list, 7));
        assert_eq!(c.native_push_count(), 0);
        c.discard_stream();
        journal.assert_clean();
    }

    #[test]
    fn d47_native_opt_out_and_compute_root_fallback() {
        use crate::host::pix_test_support::{make_fake_root, mock_host_list};

        let (mut list, journal) = mock_host_list();
        list.mark_for_title();
        let c = &list.coalesce;
        c.mark_opened(true);
        c.arm_after_reset(2);
        let root = make_fake_root();
        assert!(c.push_root_signature(&list, true, &root));
        assert!(c.push_dispatch(&list, 1, 1, 1));
        assert_eq!(c.finish_title_recording(None), 0);
        c.discard_stream();

        c.mark_opened(true);
        c.arm_after_reset(2);
        let captured = c.push_root_signature(&list, false, &root);
        let flag = pegasus_core::env::var("PEGASUS_ZERO_REPLAY").ok();
        let on = crate::direct_native::parse_direct_native_env(flag.as_deref())
            && crate::direct_native::active_for_recording()
            && !crate::direct_native::strict_mode()
            && crate::direct_native::graphics_hooks_allow_native();
        assert_eq!(captured, !on);
        if !captured {
            list.direct_set_root_signature(false, &root);
        }
        assert_eq!(c.native_push_count(), usize::from(on));
        assert_eq!(c.finish_title_recording(Some(false)), 0);
        c.discard_stream();
        c.mark_opened(false);
        c.arm_after_reset(2);
        assert!(!c.push_stencil_ref(&list, 3));
        assert_eq!(c.native_push_count(), 0);
        journal.assert_clean();
    }

    fn compute_uav(after: u32) -> GlobalBarrier {
        test_global_barrier([SYNC_COMPUTE; 2], [ACCESS_UNORDERED_ACCESS, after])
    }

    #[test]
    fn adjacent_globals_keep_only_an_existing_covering_scope() {
        let uav = compute_uav(ACCESS_UNORDERED_ACCESS);
        let srv = compute_uav(ACCESS_SHADER_RESOURCE);
        let both = compute_uav(ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE);
        let copy = test_global_barrier(
            [SYNC_COPY, SYNC_COMPUTE],
            [barriers::ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        );
        for (first, second, keep) in [
            (uav, uav, uav),
            (both, srv, both),
            (srv, both, both),
            (uav.for_compute(), both.for_compute(), both.for_compute()),
        ] {
            let mut stream = CmdStream::default();
            stream.push_barrier(&[first], &[], true);
            stream.push_barrier(&[second], &[], true);
            assert_eq!(stream.len(), 1);
            assert_eq!(stream.globals, [keep]);
        }
        for (second, diet) in [(uav, false), (srv, true), (copy, true)] {
            let mut stream = CmdStream::default();
            stream.push_barrier(&[uav], &[], true);
            stream.push_barrier(&[second], &[], diet);
            assert_eq!(stream.len(), 2);
            assert_eq!(stream.globals, [uav, second]);
        }
    }

    #[test]
    fn opaque_and_queue_specific_waits_are_never_elided_even_next_to_full() {
        let split = d3d::D3D12_BARRIER_SYNC_SPLIT.0 as u32;
        let none = d3d::D3D12_BARRIER_SYNC_NONE.0 as u32;
        let no_access = d3d::D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
        let pixel = d3d::D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
        let uav = ACCESS_UNORDERED_ACCESS;
        let ordinary = compute_uav(uav);
        for special in [
            barriers::FULL,
            barriers::FULL.for_compute(),
            test_global_barrier([split, SYNC_COMPUTE], [uav; 2]),
            test_global_barrier([SYNC_COMPUTE, split], [uav; 2]),
            test_global_barrier([none, SYNC_COMPUTE], [no_access, uav]),
            test_global_barrier([SYNC_COMPUTE, none], [uav, no_access]),
            test_global_barrier([SYNC_COMPUTE; 2], [no_access, uav]),
            test_global_barrier([SYNC_COMPUTE; 2], [uav, no_access | uav]),
            compute_uav(ACCESS_COMMON),
            test_global_barrier([pixel; 2], [uav; 2]),
            test_global_barrier([SYNC_COPY; 2], [uav; 2]),
            test_global_barrier([u32::MAX; 2], [uav; 2]),
        ] {
            for other in [special, ordinary, barriers::FULL] {
                for pair in [[special, other], [other, special]] {
                    let mut stream = CmdStream::default();
                    for wait in pair {
                        stream.push_barrier(&[wait], &[], true);
                    }
                    assert_eq!(stream.len(), 2);
                    assert_eq!(stream.globals, pair);
                }
            }
        }
    }

    #[test]
    fn intervening_commands_and_alias_transitions_keep_both_waits() {
        let uav = compute_uav(ACCESS_UNORDERED_ACCESS);
        for cmd in [
            StreamCmd::Dispatch { x: 1, y: 1, z: 1 },
            StreamCmd::CopyResource {
                dst_idx: 0,
                src_idx: 1,
            },
            StreamCmd::EnhancedBufferBarrier {
                b_first: 0,
                b_count: 1,
            },
            StreamCmd::CardZoneMark { idx: 0 },
        ] {
            let mut stream = CmdStream::default();
            stream.push_barrier(&[uav], &[], true);
            stream.cmds.push(cmd);
            stream.push_barrier(&[uav], &[], true);
            assert_eq!(stream.len(), 3);
            assert_eq!(stream.globals, [uav, uav]);
        }

        // Distinct pointers may alias. Texture batches (including discard)
        // are opaque even when their accompanying globals are identical.
        let a = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        let b = test_texture_barrier(0x2000 as *mut core::ffi::c_void, WHOLE);
        let mut stream = CmdStream::default();
        stream.push_barrier(&[uav], &[], true);
        stream.push_barrier(&[uav], &[a], true);
        stream.push_barrier(&[uav], &[b], true);
        stream.push_barrier(&[uav], &[], true);
        assert_eq!(stream.len(), 4);
        assert_eq!(stream.textures.len(), 2);
        assert_eq!(stream.globals, [uav; 4]);

        let mut batch = CmdStream::default();
        batch.push_barrier(&[uav], &[], true);
        batch.push_barrier(&[uav, uav], &[], true);
        batch.push_barrier(&[uav], &[], true);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch.globals, [uav; 4]);
    }

    #[test]
    fn global_waits_do_not_carry_between_queues_lists_or_recordings() {
        let uav = compute_uav(ACCESS_UNORDERED_ACCESS);
        let direct = ListCoalesce::new(false);
        let compute = ListCoalesce::new(false);
        for (list, wait) in [(&direct, uav), (&compute, uav.for_compute())] {
            list.mark_opened(true);
            let mut stream = list.stream.lock().unwrap();
            stream.push_barrier(&[wait], &[], true);
            list.stream_dirty.store(true, Ordering::Release);
            assert_eq!(stream.len(), 1);
            assert_eq!(stream.globals, [wait]);
        }

        direct.clear_recording();
        direct.mark_opened(true);
        let mut recycled = direct.stream.lock().unwrap();
        assert_eq!(recycled.len(), 0);
        recycled.push_barrier(&[uav], &[], true);
        assert_eq!(recycled.len(), 1);
        assert_eq!(recycled.globals, [uav]);
        assert_eq!(compute.stream.lock().unwrap().len(), 1);
    }

    #[test]
    fn coalesce_globals_dedups_merges_and_collapses_full() {
        let g1 = test_global_barrier([SYNC_COPY, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]);
        let g2 = test_global_barrier([SYNC_COPY, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]);
        let mut v = vec![g1, g2];
        coalesce_globals(&mut v, false);
        assert_eq!(v, vec![g1]);

        let g3 = test_global_barrier(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        );
        let g4 = test_global_barrier(
            [SYNC_COMPUTE, SYNC_COMPUTE],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        );
        let mut merged = vec![g3, g4];
        coalesce_globals(&mut merged, false);
        assert_eq!(merged.len(), 1);

        v.push(barriers::FULL);
        coalesce_globals(&mut v, false);
        assert_eq!(v, vec![barriers::FULL]);

        let full_cmp = barriers::FULL.for_compute();
        let mut cmp = vec![g3, full_cmp];
        coalesce_globals(&mut cmp, true);
        assert_eq!(cmp, vec![full_cmp]);
    }

    #[test]
    fn texture_overlap_detects_shared_resource_pointers() {
        let t1 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        let t2 = test_texture_barrier(0x2000 as *mut core::ffi::c_void, WHOLE);
        let t3 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        assert!(!has_texture_overlap(&[t1], &[t2]));
        assert!(has_texture_overlap(&[t1, t2], &[t3]));
    }

    #[test]
    fn list_coalesce_rejects_same_list_duplicate_texture_capture() {
        let c = ListCoalesce::new(false);
        let t1 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        c.capture_barriers(&[], &[t1]);
        assert!(c.has_pending_barriers());
        assert!(!c.is_non_pure_barrier());

        c.capture_barriers(&[], &[t1]);
        assert!(!c.has_pending_barriers());
        assert!(c.is_non_pure_barrier());
    }

    #[test]
    fn claim_close_is_idempotent_across_deferred_and_reset_paths() {
        let c = ListCoalesce::new(false);
        assert!(!c.is_host_closed());
        c.set_deferred_close(true);
        assert!(c.is_deferred_open());
        assert!(c.claim_close());
        assert!(c.is_host_closed());
        assert!(!c.is_deferred_open());
        assert!(!c.claim_close());

        c.mark_opened(true);
        assert!(!c.is_host_closed());
        assert!(c.is_stream_capturing());
        c.discard_stream();
        assert!(!c.is_stream_capturing());
        assert_eq!(c.stream_cmd_count(), 0);
        assert!(c.claim_close());
    }

    #[test]
    fn replay_tracker_elides_redundant_heaps_roots_and_pso_with_heap_invalidation() {
        let mut tr = ReplayTracker::fresh_empty();
        // First heap bind is emitted; identical repeat is elided.
        assert!(!tr.try_elide_heaps(2, [0x100, 0x200]));
        assert!(tr.try_elide_heaps(2, [0x100, 0x200]));

        // Graphics & compute root signatures tracked independently.
        assert!(!tr.try_elide_root(false, 0xAAA));
        assert!(tr.try_elide_root(false, 0xAAA));
        assert!(!tr.try_elide_root(true, 0xBBB));
        assert!(tr.try_elide_root(true, 0xBBB));

        // PSO tracked and elided on repeat.
        assert!(!tr.try_elide_pso(0xCCC));
        assert!(tr.try_elide_pso(0xCCC));

        // Changing descriptor heaps invalidates both root signatures per D3D12 spec,
        // while PSO remains intact.
        assert!(!tr.try_elide_heaps(2, [0x300, 0x200]));
        assert!(!tr.try_elide_root(false, 0xAAA));
        assert!(!tr.try_elide_root(true, 0xBBB));
        assert!(tr.try_elide_pso(0xCCC));
    }

    #[test]
    fn fold_into_segments_splits_on_duplicate_texture_pointer() {
        let c1 = ListCoalesce::new(false);
        let c2 = ListCoalesce::new(false);
        let t1 = test_texture_barrier(0x1000 as *mut core::ffi::c_void, WHOLE);
        let t2 = test_texture_barrier(0x2000 as *mut core::ffi::c_void, WHOLE);
        c1.capture_barriers(&[], &[t1]);
        c2.capture_barriers(&[], &[t1, t2]);

        let mut accum = BarrierBatch::default();
        let mut segments = Vec::new();
        c1.fold_into_segments(&mut accum, &mut segments);
        assert!(segments.is_empty());
        assert_eq!(accum.textures.len(), 1);

        // Second barrier batch overlaps t1 -> must flush prior batch into `segments`.
        c2.fold_into_segments(&mut accum, &mut segments);
        assert_eq!(segments.len(), 1);
        assert_eq!(accum.textures.len(), 2);
    }

    #[test]
    fn can_merge_stream_enforces_command_and_stream_count_caps() {
        assert_eq!(MAX_MERGED_CMDS, 1024);
        assert_eq!(MAX_MERGED_STREAMS, 8);
        assert_eq!(MAX_EXEC_CHUNK_LISTS, 8);

        // Under both caps: merges cleanly.
        assert!(can_merge_stream(512, 512, 1));
        assert!(can_merge_stream(0, 1024, 7));

        // Exceeding MAX_MERGED_CMDS splits cleanly.
        assert!(!can_merge_stream(1000, 25, 1));
        assert!(!can_merge_stream(usize::MAX, 1, 1));

        // Reaching MAX_MERGED_STREAMS splits cleanly even with tiny streams.
        assert!(!can_merge_stream(10, 10, MAX_MERGED_STREAMS));
        assert!(!can_merge_stream(0, 1, MAX_MERGED_STREAMS + 2));
    }

    #[test]
    fn exec_chunks_bounds_execute_batches_and_covers_full_range() {
        assert!(exec_chunks(5..5, MAX_EXEC_CHUNK_LISTS).is_empty());
        assert_eq!(exec_chunks(2..7, MAX_EXEC_CHUNK_LISTS), vec![2..7]);
        assert_eq!(exec_chunks(0..8, MAX_EXEC_CHUNK_LISTS), vec![0..8]);
        assert_eq!(
            exec_chunks(0..21, MAX_EXEC_CHUNK_LISTS),
            vec![0..8, 8..16, 16..21]
        );
        assert_eq!(exec_chunks(3..12, 4), vec![3..7, 7..11, 11..12]);
        // Zero chunk size clamps to 1 rather than looping infinitely.
        assert_eq!(exec_chunks(4..7, 0), vec![4..5, 5..6, 6..7]);
    }

    #[test]
    fn exec_chunks_ramp_progressively_kicks_opening_lists_and_preserves_gpu_bound_batches() {
        // Empty, 1-list, and 2-list packets never pay an extra ExecuteCommandLists split.
        assert_eq!(
            exec_chunks_ramp(5..5, 4, true).collect::<Vec<_>>(),
            Vec::<std::ops::Range<usize>>::new()
        );
        assert_eq!(
            exec_chunks_ramp(2..3, 4, true).collect::<Vec<_>>(),
            vec![2..3]
        );
        assert_eq!(
            exec_chunks_ramp(2..4, 4, true).collect::<Vec<_>>(),
            vec![2..4]
        );

        // CpuStarved (limit = 4) ramps 1 -> 2 -> 4 -> 4...
        assert_eq!(
            exec_chunks_ramp(0..3, 4, true).collect::<Vec<_>>(),
            vec![0..1, 1..3]
        );
        assert_eq!(
            exec_chunks_ramp(0..10, 4, true).collect::<Vec<_>>(),
            vec![0..1, 1..3, 3..7, 7..10]
        );

        // Balanced post-idle (limit = 8) ramps 1 -> 2 -> 4 -> 8 -> 8...
        assert_eq!(
            exec_chunks_ramp(1..17, 8, true).collect::<Vec<_>>(),
            vec![1..2, 2..4, 4..8, 8..16, 16..17]
        );

        // GpuBound / disabled early_kick (limit = 12) stays at full 12-list steady chunks.
        assert_eq!(
            exec_chunks_ramp(0..24, 12, false).collect::<Vec<_>>(),
            vec![0..12, 12..24]
        );

        // Exhaustive contiguity + monotonicity + bound verification across range lengths and limits.
        for start in [0usize, 3] {
            for len in [0usize, 1, 2, 3, 5, 7, 10, 15, 20, 29] {
                for limit in [0usize, 1, 2, 4, 8, 12] {
                    for ramp in [false, true] {
                        let range = start..start + len;
                        let chunks: Vec<_> = exec_chunks_ramp(range.clone(), limit, ramp).collect();
                        let mut cursor = range.start;
                        let effective_max = limit.max(1);
                        for c in &chunks {
                            assert!(!c.is_empty());
                            assert_eq!(c.start, cursor);
                            assert!(c.len() <= effective_max);
                            cursor = c.end;
                        }
                        assert_eq!(cursor, range.end);
                    }
                }
            }
        }
    }

    #[test]
    fn scoped_buffer_barriers_capture_fold_and_dedup_same_resource() {
        use pegasus_framegraph::hazard::{BufferBarrierDesc, access as fg_a, sync as fg_s};

        let res_a = crate::host::fake_resource::stand_in(0x10_0000);
        let res_b = crate::host::fake_resource::stand_in(0x20_0000);
        let d1 = BufferBarrierDesc::new(
            fg_s::COMPUTE_SHADING,
            fg_s::COMPUTE_SHADING,
            fg_a::UNORDERED_ACCESS,
            fg_a::SHADER_RESOURCE,
        );
        let d2 = BufferBarrierDesc::new(
            fg_s::COPY,
            fg_s::EXECUTE_INDIRECT,
            fg_a::COPY_DEST,
            fg_a::INDIRECT_ARGUMENT,
        );

        let b_a1 = BufferBarrier::from_desc(&res_a, d1);
        let b_a2 = BufferBarrier::from_desc(&res_a, d2);
        let b_b = BufferBarrier::from_desc(&res_b, d1);

        // Coalesce 2.0 CmdStream stores buffer barriers alongside globals/textures in one op,
        // and fuses adjacent pure-buffer barriers on the same stream while merging same-resource pairs.
        let mut stream = CmdStream::default();
        stream.push_barrier_all(
            &[],
            &[res_a.clone(), res_b.clone()],
            &[b_a1, b_b],
            &[],
            true,
            false,
        );
        stream.push_barrier_all(&[], std::slice::from_ref(&res_a), &[b_a2], &[], true, false);
        assert_eq!(stream.len(), 1);
        assert_eq!(stream.buffer_barriers.len(), 2);
        assert_eq!(
            stream.buffer_barriers[0].sync_before,
            fg_s::COMPUTE_SHADING | fg_s::COPY
        );
        assert_eq!(
            stream.buffer_barriers[0].sync_after,
            fg_s::COMPUTE_SHADING | fg_s::EXECUTE_INDIRECT
        );

        // Coalesce 1.0 capture + fold keeps owned resources and merges duplicates on `res_a`.
        let c1 = ListCoalesce::new(false);
        let c2 = ListCoalesce::new(false);
        c1.capture_barriers_all(&[], std::slice::from_ref(&res_a), &[b_a1], &[]);
        c2.capture_barriers_all(&[], &[res_a.clone(), res_b.clone()], &[b_a2, b_b], &[]);
        assert!(c1.has_pending_barriers());
        assert!(c2.has_pending_barriers());

        let mut accum = BarrierBatch::default();
        let mut segments = Vec::new();
        c1.fold_into_segments(&mut accum, &mut segments);
        c2.fold_into_segments(&mut accum, &mut segments);
        assert!(segments.is_empty());
        assert_eq!(accum.buffers.len(), 3);

        coalesce_owned_buffers(&mut accum.buffers, &mut accum.globals, false);
        assert!(accum.globals.is_empty());
        assert_eq!(accum.buffers.len(), 2);
        assert_eq!(accum.buffers[0].resource.as_raw(), res_a.as_raw());
        assert_eq!(
            accum.buffers[0].desc.sync_before,
            fg_s::COMPUTE_SHADING | fg_s::COPY
        );
        assert_eq!(
            accum.buffers[0].desc.sync_after,
            fg_s::COMPUTE_SHADING | fg_s::EXECUTE_INDIRECT
        );
        assert_eq!(
            accum.buffers[0].desc.access_before,
            fg_a::UNORDERED_ACCESS | fg_a::COPY_DEST
        );
        assert_eq!(
            accum.buffers[0].desc.access_after,
            fg_a::SHADER_RESOURCE | fg_a::INDIRECT_ARGUMENT
        );
        assert_eq!(accum.buffers[1].resource.as_raw(), res_b.as_raw());
    }

    #[test]
    fn replay_tracker_render_pass_continuity_elides_identical_targets_and_topology() {
        let mut tr = ReplayTracker::fresh_empty();
        assert!(!tr.try_elide_topology(4));
        assert!(tr.try_elide_topology(4));
        assert!(!tr.try_elide_topology(3));

        let t1 = BoundTargets {
            rtv_count: 2,
            rtv_res: [0x1000, 0x2000, 0, 0, 0, 0, 0, 0],
            rtv_desc: [None; 8],
            dsv_res: 0x3000,
            dsv_desc: None,
        };
        let t2 = BoundTargets {
            rtv_count: 1,
            rtv_res: [0x1000, 0, 0, 0, 0, 0, 0, 0],
            rtv_desc: [None; 8],
            dsv_res: 0x3000,
            dsv_desc: None,
        };
        assert!(!tr.try_elide_targets(&t1));
        assert!(tr.try_elide_targets(&t1));
        // Intervening barrier invalidates Render-Pass continuity.
        tr.invalidate_targets();
        assert!(!tr.try_elide_targets(&t1));
        assert!(tr.try_elide_targets(&t1));
        // Different target set re-emits and becomes the new active target set.
        assert!(!tr.try_elide_targets(&t2));
        assert!(tr.try_elide_targets(&t2));
    }

    #[test]
    fn dag_merge_caps_expand_cleanly_while_preserving_baseline_pins() {
        assert_eq!(MAX_MERGED_CMDS_DAG, 2048);
        assert_eq!(MAX_MERGED_STREAMS_DAG, 16);
        // With default-ON DAG, streams between 1025 and 2048 cmds merge cleanly.
        if pegasus_framegraph::dag_enabled() {
            assert!(can_merge_stream_effective(1024, 1024, 1));
            assert!(!can_merge_stream_effective(1024, 1025, 1));
            assert!(can_merge_stream_effective(10, 10, 15));
            assert!(!can_merge_stream_effective(10, 10, 16));
        } else {
            assert!(!can_merge_stream_effective(1024, 1, 1));
            assert!(!can_merge_stream_effective(10, 10, 8));
        }
    }

    #[test]
    fn deferred_close_disjoint_target_check_rejects_overlap_and_donor_aliasing() {
        let a = 0x1000usize as *const crate::host::HostList;
        let b = 0x2000usize as *const crate::host::HostList;
        let c = 0x3000usize as *const crate::host::HostList;
        let make = |list, allocator_raw, segs| DeferredClose {
            list,
            allocator_raw,
            list_index: 0,
            native_prefix: false,
            segments: segs,
            tail_barriers: BarrierBatch::default(),
            finished: true, // prevent Drop from dereferencing synthetic pointers
        };

        let disjoint = [
            make(
                a,
                0xA001,
                vec![ReplaySegment::Stream {
                    source: c,
                    merged: false,
                }],
            ),
            make(b, 0xA002, Vec::new()),
        ];
        assert!(DeferredClose::all_disjoint_targets(&disjoint));

        // Duplicate target HostList must fail disjointness proof.
        let dup_target = [make(a, 0xA001, Vec::new()), make(a, 0xA002, Vec::new())];
        assert!(!DeferredClose::all_disjoint_targets(&dup_target));

        // Distinct HostLists sharing one ID3D12CommandAllocator must fail disjointness proof.
        let dup_alloc = [make(a, 0xA001, Vec::new()), make(b, 0xA001, Vec::new())];
        assert!(!DeferredClose::all_disjoint_targets(&dup_alloc));

        // Unknown (`0`) allocator must fail closed even on a single-item batch.
        let unknown_alloc = [make(a, 0, Vec::new())];
        assert!(!DeferredClose::all_disjoint_targets(&unknown_alloc));

        // One item's target appearing as another item's donor must fail disjointness proof.
        let cross_donor = [
            make(
                a,
                0xA001,
                vec![ReplaySegment::Stream {
                    source: b,
                    merged: true,
                }],
            ),
            make(b, 0xA002, Vec::new()),
        ];
        assert!(!DeferredClose::all_disjoint_targets(&cross_donor));
    }

    #[test]
    fn prefetch_allocator_guard_detects_cur_next_overlap_intra_batch_dup_and_unknown() {
        let a = 0x1000usize as *const crate::host::HostList;
        let b = 0x2000usize as *const crate::host::HostList;
        let make = |list, allocator_raw| DeferredClose {
            list,
            allocator_raw,
            list_index: 0,
            native_prefix: false,
            segments: Vec::new(),
            tail_barriers: BarrierBatch::default(),
            finished: true,
        };

        let next_disjoint = [make(a, 0xA001), make(b, 0xA002)];

        // Disjoint non-zero active vs next allocators -> allowed.
        assert!(DeferredClose::prefetch_allocators_disjoint(
            &next_disjoint,
            &[0xB001, 0xB002]
        ));
        assert!(DeferredClose::prefetch_allocators_disjoint(
            &next_disjoint,
            &[]
        ));

        // Cur chunk shares allocator with next chunk -> refused!
        assert!(!DeferredClose::prefetch_allocators_disjoint(
            &next_disjoint,
            &[0xB001, 0xA002]
        ));
        assert!(!DeferredClose::prefetch_allocators_disjoint(
            &next_disjoint,
            &[0xA001]
        ));

        // Unknown (`0`) allocator in active chunk -> refused defensively!
        assert!(!DeferredClose::prefetch_allocators_disjoint(
            &next_disjoint,
            &[0xB001, 0]
        ));

        // Intra-batch duplicate allocator -> refused even when disjoint from active chunk!
        let next_dup = [make(a, 0xA001), make(b, 0xA001)];
        assert!(!DeferredClose::prefetch_allocators_disjoint(
            &next_dup,
            &[0xB001]
        ));

        // Unknown (`0`) allocator in next batch -> refused!
        let next_zero = [make(a, 0)];
        assert!(!DeferredClose::prefetch_allocators_disjoint(
            &next_zero,
            &[0xB001]
        ));
    }

    #[test]
    fn early_materialized_cmds_tracks_materialized_count_and_resets_cleanly() {
        let (mock, _log) = crate::host::pix_test_support::mock_host_list();
        mock.coalesce.mark_opened(true);
        assert_eq!(mock.coalesce.early_materialized_cmds(), 0);
        assert_eq!(mock.coalesce.stream_cmd_count(), 0);

        // Record pure CardZoneMark commands (zero D3D12 COM calls when cardzones::times() is off)
        // so `materialize_into` replays cleanly on the mock host list and records the exact count.
        for i in 0u64..5 {
            assert!(mock.coalesce.push_card_zone(
                &mock,
                i + 1,
                None,
                Cow::Borrowed("test-zone"),
                false,
            ));
        }
        assert_eq!(mock.coalesce.stream_cmd_count(), 5);
        assert_eq!(mock.coalesce.early_materialized_cmds(), 0);

        mock.coalesce.materialize_into(&mock);
        assert!(!mock.coalesce.is_stream_capturing());
        assert_eq!(mock.coalesce.stream_cmd_count(), 0);
        assert_eq!(mock.coalesce.early_materialized_cmds(), 5);

        // clear_recording() and mark_opened() both reset early_materialized_cmds to 0.
        mock.coalesce.clear_recording();
        assert_eq!(mock.coalesce.early_materialized_cmds(), 0);

        mock.coalesce.mark_opened(true);
        assert!(
            mock.coalesce
                .push_card_zone(&mock, 99, None, Cow::Borrowed("test-zone-2"), false,)
        );
        mock.coalesce.materialize_into(&mock);
        assert_eq!(mock.coalesce.early_materialized_cmds(), 1);
        mock.coalesce.mark_opened(true);
        assert_eq!(mock.coalesce.early_materialized_cmds(), 0);

        // Prevent Drop from calling Close() on mock COM list.
        let _ = mock.coalesce.claim_close();
    }

    #[test]
    fn phase3c_cmd_stream_wave_packs_disjoint_dispatches_and_guards_indirect_arg_buffer() {
        use pegasus_framegraph::dag::{FgGraph, FgPlanOp, FgResAccess};
        use pegasus_framegraph::hazard::{access as fg_a, sync as fg_s};
        use pegasus_framegraph::tags::FgPassTag;

        let buf_a = crate::host::fake_resource::stand_in(0x1000);
        let buf_b = crate::host::fake_resource::stand_in(0x2000);
        let arg_buf = crate::host::fake_resource::stand_in(0x4000);
        let id_a = buf_a.as_raw() as u64;
        let id_b = buf_b.as_raw() as u64;
        let id_arg = arg_buf.as_raw() as u64;
        let cs = fg_s::COMPUTE_SHADING;
        let uav = fg_a::UNORDERED_ACCESS;
        let srv = fg_a::SHADER_RESOURCE;

        // 1. Two independent compute dispatches separated by pure-buffer global barriers
        //    pack into ONE barrier-free SM wave in CmdStream -> FgGraph!
        let mut s = CmdStream::default();
        let a_start = s.fg_accesses.len() as u32;
        s.fg_accesses.push(FgResAccess::buffer(id_a, true, cs, uav));
        s.dispatch_meta.push(DispatchMeta {
            cmd_idx: 0,
            tag: FgPassTag::ShadowTileRt,
            opaque_write: false,
            has_writes: true,
            reads_opaque: false,
            accesses_complete: true,
            access_start: a_start,
            access_len: 1,
        });
        s.cmds.push(StreamCmd::Dispatch { x: 8, y: 8, z: 1 });

        let g_uav_srv = crate::barriers::test_global_barrier([cs, cs], [uav, srv]);
        s.push_barrier_all_tagged(
            &[g_uav_srv],
            &[],
            &[],
            &[],
            &[crate::shadow::BarrierTargetId {
                res_id: id_a,
                offset: 0,
                size: 0,
            }],
            true,
            false,
        );

        let b_start = s.fg_accesses.len() as u32;
        s.fg_accesses.push(FgResAccess::buffer(id_b, true, cs, uav));
        s.dispatch_meta.push(DispatchMeta {
            cmd_idx: s.cmds.len() as u32,
            tag: FgPassTag::GiScreenProbeResolve,
            opaque_write: false,
            has_writes: true,
            reads_opaque: false,
            accesses_complete: true,
            access_start: b_start,
            access_len: 1,
        });
        s.cmds.push(StreamCmd::Dispatch { x: 8, y: 8, z: 1 });

        s.push_barrier_all_tagged(
            &[g_uav_srv],
            &[],
            &[],
            &[],
            &[crate::shadow::BarrierTargetId {
                res_id: id_b,
                offset: 0,
                size: 0,
            }],
            true,
            false,
        );

        let mut graph = FgGraph::new();
        s.build_dag_into(&mut graph);
        let plan = graph.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan.stats.waves_packed, 1);
        assert_eq!(plan.stats.compute_nodes_tracked, 2);
        assert_eq!(plan.stats.buffer_globals_pruned, 1);
        assert_eq!(plan.stats.wave_barriers_emitted, 1);
        assert!(matches!(
            plan.ops,
            [
                FgPlanOp::Node(0),
                FgPlanOp::Node(2),
                FgPlanOp::WaveBarrier { start: 0, len: 1 }
            ]
        ));

        // 2. Adjacent global coalescing in `push_barrier_all_tagged` unions tagged targets when
        //    both are pure-buffer globals, and demotes to untagged (`bg_count == 0`) if either
        //    global is untagged!
        let mut s2 = CmdStream::default();
        s2.push_barrier_all_tagged(
            &[g_uav_srv],
            &[],
            &[],
            &[],
            &[crate::shadow::BarrierTargetId {
                res_id: id_a,
                offset: 0,
                size: 0,
            }],
            true,
            false,
        );
        s2.push_barrier_all_tagged(
            &[g_uav_srv],
            &[],
            &[],
            &[],
            &[crate::shadow::BarrierTargetId {
                res_id: id_b,
                offset: 0,
                size: 0,
            }],
            true,
            false,
        );
        assert_eq!(s2.cmds.len(), 1);
        match s2.cmds[0] {
            StreamCmd::EnhancedBarrier {
                bg_first, bg_count, ..
            } => {
                assert_eq!(bg_count, 2);
                let targets = &s2.bg_targets[bg_first as usize..bg_first as usize + 2];
                assert_eq!(targets[0].res_id, id_a);
                assert_eq!(targets[1].res_id, id_b);
            }
            _ => panic!("expected EnhancedBarrier"),
        }
        // Coalescing an untagged global onto the tagged barrier MUST demote `bg_count` to 0!
        s2.push_barrier_all_tagged(&[g_uav_srv], &[], &[], &[], &[], true, false);
        assert_eq!(s2.cmds.len(), 1);
        match s2.cmds[0] {
            StreamCmd::EnhancedBarrier { bg_count, .. } => assert_eq!(bg_count, 0),
            _ => panic!("expected EnhancedBarrier"),
        }

        // 3. Compute `ExecuteIndirect` reading `arg_buf` written by Dispatch 0 MUST split into
        //    Wave 1 (never packs with writer of `arg_buf`!).
        let mut s3 = CmdStream::default();
        let arg_res_idx = s3.intern_resource(&arg_buf);
        let w_start = s3.fg_accesses.len() as u32;
        s3.fg_accesses
            .push(FgResAccess::buffer(id_arg, true, cs, uav));
        s3.dispatch_meta.push(DispatchMeta {
            cmd_idx: 0,
            tag: FgPassTag::Unknown,
            opaque_write: false,
            has_writes: true,
            reads_opaque: false,
            accesses_complete: true,
            access_start: w_start,
            access_len: 1,
        });
        s3.cmds.push(StreamCmd::Dispatch { x: 1, y: 1, z: 1 });

        let g_ind = crate::barriers::test_global_barrier(
            [cs, fg_s::EXECUTE_INDIRECT | cs],
            [uav, fg_a::INDIRECT_ARGUMENT | srv],
        );
        s3.push_barrier_all_tagged(
            &[g_ind],
            &[],
            &[],
            &[],
            &[crate::shadow::BarrierTargetId {
                res_id: id_arg,
                offset: 0,
                size: 0,
            }],
            true,
            false,
        );

        let ind_start = s3.fg_accesses.len() as u32;
        s3.fg_accesses
            .push(FgResAccess::buffer(id_a, true, cs, uav));
        s3.dispatch_meta.push(DispatchMeta {
            cmd_idx: s3.cmds.len() as u32,
            tag: FgPassTag::Unknown,
            opaque_write: false,
            has_writes: true,
            reads_opaque: false,
            accesses_complete: true,
            access_start: ind_start,
            access_len: 1,
        });
        s3.cmds.push(StreamCmd::ExecuteIndirect {
            is_graphics: false,
            sig_idx: 0,
            max_count: 1,
            arg_res_idx,
            arg_off: 0,
            count_res_idx: u32::MAX,
            count_off: 0,
        });

        s3.build_dag_into(&mut graph);
        let plan3 = graph.compile_in_order_wave_pack(false, true, true);
        assert_eq!(plan3.stats.waves_packed, 2);
        assert_eq!(plan3.stats.wave_barriers_emitted, 1);
        assert!(matches!(
            plan3.ops,
            [
                FgPlanOp::Node(0),
                FgPlanOp::WaveBarrier { start: 0, len: 1 },
                FgPlanOp::Node(2)
            ]
        ));
    }

    #[test]
    fn early_replay_eligibility_preserves_barrier_only_and_tiny_list_coalescing() {
        for min_cmds in [EARLY_REPLAY_MIN_CMDS, EARLY_REPLAY_MIN_CMDS_DAG] {
            // Medium/heavy non-barrier GPU stream: eligible.
            assert!(is_early_replay_eligible(
                true, true, false, true, min_cmds, min_cmds, false
            ));
            assert!(is_early_replay_eligible(
                true,
                true,
                false,
                true,
                min_cmds + 256,
                min_cmds,
                false
            ));

            // Small/tiny stream below threshold: ineligible so Host::gather still merges 8-16 lists.
            assert!(!is_early_replay_eligible(
                true,
                true,
                false,
                true,
                min_cmds - 1,
                min_cmds,
                false
            ));
            // BARRIER_ONLY list (`has_pending_barriers == true`): MUST remain foldable.
            assert!(!is_early_replay_eligible(
                true, true, true, true, 512, min_cmds, false
            ));
            // Zero GPU work or already materialized or closed or auto-async candidate: ineligible.
            assert!(!is_early_replay_eligible(
                false, true, false, true, 512, min_cmds, false
            ));
            assert!(!is_early_replay_eligible(
                true, false, false, true, 512, min_cmds, false
            ));
            assert!(!is_early_replay_eligible(
                true, true, false, false, 512, min_cmds, false
            ));
            assert!(!is_early_replay_eligible(
                true, true, false, true, 512, min_cmds, true
            ));
        }
    }

    #[test]
    fn ready_prefix_split_fires_ready_cl_a_before_heavy_cl_b_without_splitting_all_light_or_head_heavy()
     {
        // Classic even-frame POST pattern: chunk = [CL_a (idx 5, already closed), CL_b (idx 6, 420 cmds)].
        // Must split at 6 so CL_a hits DIRECT immediately while CL_b prefetches on pegasus-replay!
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[(6, 420)],
                5..7,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            Some(6)
        );
        // Light close on CL_a (12 cmds) + heavy close on CL_b (250 cmds) -> still splits at 6.
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[(5, 12), (6, 250)],
                5..7,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            Some(6)
        );
        // Multi-list chunk [0, 1 (light), 2 (heavy), 3 (heavy)] -> splits at 2.
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[(1, 16), (2, 180), (3, 300)],
                0..4,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            Some(2)
        );
        // First list is itself heavy -> cannot split a ready prefix ahead of it.
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[(5, 300), (6, 400)],
                5..7,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            None
        );
        // All lists already closed or lightweight -> zero unnecessary ECL split!
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[(5, 20), (6, 40)],
                5..7,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            None
        );
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[],
                5..7,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            None
        );
        // Single-list chunk -> never splits.
        assert_eq!(
            DeferredClose::ready_prefix_split_from_counts(
                &[(5, 300)],
                5..6,
                DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS
            ),
            None
        );
    }

    #[test]
    fn stream_dirty_skips_lock_on_clean_reset_and_discard() {
        let (mock, _journal) = crate::host::pix_test_support::mock_host_list();
        mock.coalesce.mark_opened(true);
        assert!(!mock.coalesce.stream_dirty.load(Ordering::Acquire));

        // While clean, neither `clear_recording` nor `discard_stream` may acquire `stream.lock()`.
        std::thread::scope(|scope| {
            let (locked_tx, locked_rx) = std::sync::mpsc::channel();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let coalesce = &mock.coalesce;
            scope.spawn(move || {
                let _hold = coalesce.stream.lock().unwrap();
                locked_tx.send(()).unwrap();
                done_rx.recv().unwrap();
            });
            locked_rx.recv().unwrap();
            coalesce.clear_recording();
            coalesce.discard_stream();
            done_tx.send(()).unwrap();
        });

        // `note_fg_bind_with_accesses` marks `stream_dirty` and `discard_stream` clears it.
        mock.coalesce.mark_opened(true);
        let access = pegasus_framegraph::dag::FgResAccess::buffer(0x1000, true, 1, 1);
        mock.coalesce.note_fg_bind_with_accesses(
            pegasus_framegraph::tags::FgPassTag::ShadowTileRt,
            false,
            false,
            true,
            false,
            true,
            &[access],
        );
        assert!(mock.coalesce.stream_dirty.load(Ordering::Acquire));
        mock.coalesce.discard_stream();
        assert!(!mock.coalesce.stream_dirty.load(Ordering::Acquire));
        assert!(mock.coalesce.stream.lock().unwrap().fg_accesses.is_empty());

        // Pushing a command marks `stream_dirty`; `materialize_into` clears it so a subsequent
        // `clear_recording` skips `stream.lock()` completely.
        mock.coalesce.mark_opened(true);
        assert!(
            mock.coalesce
                .push_card_zone(&mock, 7, None, Cow::Borrowed("dirty-test"), false)
        );
        assert!(mock.coalesce.stream_dirty.load(Ordering::Acquire));
        mock.coalesce.materialize_into(&mock);
        assert!(!mock.coalesce.stream_dirty.load(Ordering::Acquire));

        std::thread::scope(|scope| {
            let (locked_tx, locked_rx) = std::sync::mpsc::channel();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let coalesce = &mock.coalesce;
            scope.spawn(move || {
                let _hold = coalesce.stream.lock().unwrap();
                locked_tx.send(()).unwrap();
                done_rx.recv().unwrap();
            });
            locked_rx.recv().unwrap();
            coalesce.clear_recording();
            done_tx.send(()).unwrap();
        });

        let _ = mock.coalesce.claim_close();
    }

    #[test]
    fn cmd_stream_16_slot_tail_interning_for_root_pso_sig_and_resource() {
        let make_res = |i: usize| crate::host::fake_resource::stand_in(0x1_0000 + i as u64 * 0x100);
        // SAFETY: `fake_resource::stand_in` provides a COM vtable whose slots 0..3 implement
        // `QueryInterface(IUnknown)`, `AddRef`, and `Release`; interning only reads `as_raw`
        // and clones/drops COM references without invoking interface-specific methods.
        let make_root = |i: usize| unsafe { ID3D12RootSignature::from_raw(make_res(i).into_raw()) };
        let make_pso = |i: usize| unsafe { ID3D12PipelineState::from_raw(make_res(i).into_raw()) };
        let make_sig =
            |i: usize| unsafe { ID3D12CommandSignature::from_raw(make_res(i).into_raw()) };

        let mut s = CmdStream::default();
        let roots: Vec<_> = (0..17).map(make_root).collect();
        let psos: Vec<_> = (0..17).map(make_pso).collect();
        let sigs: Vec<_> = (0..17).map(make_sig).collect();
        let resources: Vec<_> = (0..17).map(make_res).collect();

        for i in 0..16 {
            assert_eq!(s.intern_root(&roots[i]), i as u32);
            assert_eq!(s.intern_pso(&psos[i]), i as u32);
            assert_eq!(s.intern_sig(&sigs[i]), i as u32);
            assert_eq!(s.intern_resource(&resources[i]), i as u32);
        }
        // Index 0 is inside the trailing 16-entry window (`0..16`) -> dedup hit!
        assert_eq!(s.intern_root(&roots[0]), 0);
        assert_eq!(s.intern_pso(&psos[0]), 0);
        assert_eq!(s.intern_sig(&sigs[0]), 0);
        assert_eq!(s.intern_resource(&resources[0]), 0);
        assert_eq!(s.roots.len(), 16);
        assert_eq!(s.psos.len(), 16);
        assert_eq!(s.sigs.len(), 16);
        assert_eq!(s.resources.len(), 16);

        // Intern 17th unique entry (index 16); window shifts to `1..17`.
        assert_eq!(s.intern_root(&roots[16]), 16);
        assert_eq!(s.intern_pso(&psos[16]), 16);
        assert_eq!(s.intern_sig(&sigs[16]), 16);
        assert_eq!(s.intern_resource(&resources[16]), 16);

        // Index 1 is at the oldest edge of `1..17` -> dedup hit!
        assert_eq!(s.intern_root(&roots[1]), 1);
        assert_eq!(s.intern_pso(&psos[1]), 1);
        assert_eq!(s.intern_sig(&sigs[1]), 1);
        assert_eq!(s.intern_resource(&resources[1]), 1);
        assert_eq!(s.roots.len(), 17);

        // Index 0 fell outside the trailing 16-entry window -> appended at index 17.
        assert_eq!(s.intern_root(&roots[0]), 17);
        assert_eq!(s.intern_pso(&psos[0]), 17);
        assert_eq!(s.intern_sig(&sigs[0]), 17);
        assert_eq!(s.intern_resource(&resources[0]), 17);
        assert_eq!(s.roots.len(), 18);
        assert_eq!(s.psos.len(), 18);
        assert_eq!(s.sigs.len(), 18);
        assert_eq!(s.resources.len(), 18);
    }

    #[test]
    fn cmd_stream_pure_graphics_fast_skip_is_fail_closed() {
        let mut s = CmdStream::default();
        assert!(!s.has_dag_ops);
        assert!(!s.needs_dag_compile());

        // Every pure state setter, CardZoneMark, and pure graphics draw MUST leave `has_dag_ops == false`.
        let pure_gfx_cmds = [
            StreamCmd::SetDescriptorHeaps { first: 0, count: 0 },
            StreamCmd::SetRootSignature {
                compute: false,
                idx: 0,
            },
            StreamCmd::SetPipelineState(0),
            StreamCmd::SetRootAddress {
                compute: false,
                kind: ROOT_ARG_CBV,
                param: 0,
                value: 0x1000,
            },
            StreamCmd::SetRootConstants {
                compute: false,
                param: 1,
                first_word: 0,
                start: 0,
                count: 0,
            },
            StreamCmd::SetRootConstant {
                compute: false,
                param: 1,
                value: 7,
                offset: 0,
            },
            StreamCmd::IASetPrimitiveTopology(4),
            StreamCmd::IASetVertexBuffers {
                start_slot: 0,
                first: 0,
                count: 0,
            },
            StreamCmd::IASetIndexBuffer(None),
            StreamCmd::RSSetViewports { first: 0, count: 0 },
            StreamCmd::RSSetScissorRects { first: 0, count: 0 },
            StreamCmd::OMSetBlendFactor(None),
            StreamCmd::OMSetStencilRef(0),
            StreamCmd::OMSetDepthBounds {
                low: 0.0,
                high: 1.0,
            },
            StreamCmd::OMSetRenderTargets {
                first_rtv: 0,
                rtv_count: 0,
                dsv_idx: u32::MAX,
            },
            StreamCmd::CardZoneMark { idx: 0 },
            StreamCmd::DrawInstanced {
                vtx: 3,
                inst: 1,
                start_vtx: 0,
                start_inst: 0,
            },
            StreamCmd::DrawIndexedInstanced {
                idx: 6,
                inst: 1,
                start_idx: 0,
                base_vtx: 0,
                start_inst: 0,
            },
            StreamCmd::DispatchMesh { x: 1, y: 1, z: 1 },
            StreamCmd::ExecuteIndirect {
                is_graphics: true,
                sig_idx: 0,
                max_count: 1,
                arg_res_idx: 0,
                arg_off: 0,
                count_res_idx: u32::MAX,
                count_off: 0,
            },
        ];
        for cmd in pure_gfx_cmds {
            assert!(!is_dag_work_or_barrier(cmd));
            s.push_cmd(cmd);
        }
        assert!(!s.has_dag_ops);
        assert!(!s.needs_dag_compile());

        // Every barrier, clear, compute dispatch, compute indirect, and copy MUST set `has_dag_ops = true`!
        let dag_cmds = [
            StreamCmd::Dispatch { x: 1, y: 1, z: 1 },
            StreamCmd::ExecuteIndirect {
                is_graphics: false,
                sig_idx: 0,
                max_count: 1,
                arg_res_idx: 0,
                arg_off: 0,
                count_res_idx: u32::MAX,
                count_off: 0,
            },
            StreamCmd::ClearRenderTargetView {
                rtv_idx: 0,
                color: [0.0; 4],
                first_rect: 0,
                rect_count: 0,
                has_rects: false,
            },
            StreamCmd::ClearDepthStencilView {
                dsv_idx: 0,
                flags: 1,
                depth: 1.0,
                stencil: 0,
                first_rect: 0,
                rect_count: 0,
                has_rects: false,
            },
            StreamCmd::CopyBufferRegion {
                dst_idx: 0,
                dst_off: 0,
                src_idx: 0,
                src_off: 0,
                bytes: 64,
            },
            StreamCmd::CopyResource {
                dst_idx: 0,
                src_idx: 0,
            },
            StreamCmd::EnhancedBarrier {
                g_first: 0,
                g_count: 1,
                b_first: 0,
                b_count: 0,
                t_first: 0,
                t_count: 0,
                bg_first: 0,
                bg_count: 0,
            },
            StreamCmd::EnhancedBufferBarrier {
                b_first: 0,
                b_count: 1,
            },
        ];
        for cmd in dag_cmds {
            assert!(is_dag_work_or_barrier(cmd));
            s.clear();
            assert!(!s.has_dag_ops);
            s.push_cmd(cmd);
            assert!(s.has_dag_ops);
            assert!(s.needs_dag_compile());
        }
        s.clear();
        assert!(!s.has_dag_ops);
    }

    #[test]
    fn cmd_stream_find_resource_by_ptr_uses_small_linear_and_large_lazy_index() {
        let mut scratch = ReplayScratch::default();

        // Small stream (<= 8 resources): resolves hits & misses with zero map build.
        let mut small = CmdStream::default();
        let small_res: Vec<_> = (0..8)
            .map(|i| crate::host::fake_resource::stand_in(0x10_0000 + i as u64 * 0x100))
            .collect();
        for r in &small_res {
            small.intern_resource(r);
        }
        for r in &small_res {
            let found = small
                .find_resource_by_ptr(r.as_raw() as u64, &mut scratch)
                .expect("small resource must resolve");
            assert_eq!(found.as_raw(), r.as_raw());
        }
        assert!(
            small
                .find_resource_by_ptr(0xDEAD_BEEF, &mut scratch)
                .is_none()
        );
        assert!(
            !scratch.res_ptr_index_built,
            "<= 8 resources must stay on tiny linear scan without building FastMap"
        );

        // Large stream (> 8 resources, including duplicates outside 16-slot tail window):
        // lazily builds `scratch.res_ptr_index` ONCE and resolves every resource in O(1).
        let mut large = CmdStream::default();
        let large_res: Vec<_> = (0..40)
            .map(|i| crate::host::fake_resource::stand_in(0x20_0000 + i as u64 * 0x100))
            .collect();
        for r in &large_res {
            large.intern_resource(r);
        }
        // Re-intern index 0 after 40 entries (past 16-slot tail window -> duplicate COM clone).
        large.intern_resource(&large_res[0]);
        assert_eq!(large.resources.len(), 41);

        for r in &large_res {
            let found = large
                .find_resource_by_ptr(r.as_raw() as u64, &mut scratch)
                .expect("large resource must resolve via lazy FastMap");
            assert_eq!(found.as_raw(), r.as_raw());
        }
        assert!(
            large
                .find_resource_by_ptr(0xDEAD_BEEF, &mut scratch)
                .is_none()
        );
        assert!(scratch.res_ptr_index_built);
        assert_eq!(scratch.res_ptr_index.len(), 40);

        // Resetting `res_ptr_index_built` rebuilds cleanly for a second distinct stream
        // without leaking stale pointers from the first stream.
        scratch.res_ptr_index_built = false;
        let mut large2 = CmdStream::default();
        let large2_res: Vec<_> = (0..12)
            .map(|i| crate::host::fake_resource::stand_in(0x30_0000 + i as u64 * 0x100))
            .collect();
        for r in &large2_res {
            large2.intern_resource(r);
        }
        assert!(
            large2
                .find_resource_by_ptr(large_res[0].as_raw() as u64, &mut scratch)
                .is_none(),
            "stale entries from prior stream must not leak after rebuild"
        );
        for r in &large2_res {
            let found = large2
                .find_resource_by_ptr(r.as_raw() as u64, &mut scratch)
                .expect("second stream resource must resolve");
            assert_eq!(found.as_raw(), r.as_raw());
        }
    }

    #[test]
    fn replay_tracker_elides_identical_depth_bias_and_resets_on_pso_switch() {
        assert!(!is_dag_work_or_barrier(StreamCmd::RSSetDepthBias {
            bias: -10.0,
            clamp: 0.0,
            slope: 2.0,
        }));

        let mut tr = ReplayTracker::fresh_empty();
        assert!(!tr.dirty_depth_bias);
        // First PSO bind sets tracked PSO and keeps bias clean.
        assert!(!tr.try_elide_pso(0x1000));
        // First RSSetDepthBias emits and marks dirty.
        assert!(!tr.try_elide_depth_bias(-100.0, 0.0, 1.5));
        assert!(tr.dirty_depth_bias);
        // Repeat identical RSSetDepthBias is elided.
        assert!(tr.try_elide_depth_bias(-100.0, 0.0, 1.5));
        // Changing bias on the SAME PSO (elided PSO) emits new bias.
        assert!(tr.try_elide_pso(0x1000));
        assert!(!tr.try_elide_depth_bias(-200.0, 0.01, 2.5));
        // Switching to a NEW PSO resets cached depth bias (D3D12 spec), so repeating (-200, 0.01, 2.5) MUST emit!
        assert!(!tr.try_elide_pso(0x2000));
        assert!(!tr.dirty_depth_bias);
        assert!(!tr.try_elide_depth_bias(-200.0, 0.01, 2.5));
    }
}
