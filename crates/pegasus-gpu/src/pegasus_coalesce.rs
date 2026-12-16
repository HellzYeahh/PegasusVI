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
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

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

/// Maximum combined replayed commands folded onto a single merged host command list.
/// Keeps `pegasus-submit` replay latency bounded while collapsing consecutive tiny lists.
pub(crate) const MAX_MERGED_CMDS: usize = 1024;

/// Maximum consecutive micro-stream title lists merged onto a single host command list
/// (including the opening stream). Prevents 20+ list replay bursts from delaying GPU kick-off.
pub(crate) const MAX_MERGED_STREAMS: usize = 8;

/// Maximum host command lists submitted per incremental `ExecuteCommandLists` chunk on
/// `pegasus-submit`. Lets the GPU start executing early lists while later `DeferredClose`
/// micro-streams finish replaying on `pegasus-submit`.
pub(crate) const MAX_EXEC_CHUNK_LISTS: usize = 8;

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

/// Splits a `MainExec` list range into ordered, non-overlapping sub-ranges of at most
/// `max_chunk` lists so `pegasus-submit` feeds steady GPU work instead of lump bursts.
pub(crate) fn exec_chunks(
    range: std::ops::Range<usize>,
    max_chunk: usize,
) -> Vec<std::ops::Range<usize>> {
    let step = max_chunk.max(1);
    let mut out = Vec::with_capacity(range.len().div_ceil(step));
    let mut cur = range.start;
    while cur < range.end {
        let end = cur.saturating_add(step).min(range.end);
        out.push(cur..end);
        cur = end;
    }
    out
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
        t_first: u32,
        t_count: u32,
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
    /// True once any GPU work command (draw/dispatch/indirect/copy/clear/barrier) is pushed.
    has_gpu_work: bool,
    /// True once any graphics-pipeline command (draw/mesh/target/fixed-fn/clear) is pushed.
    has_graphics: bool,
    /// True if `OMSetRenderTargets` appeared before the first draw/mesh command.
    sets_targets_before_draw: bool,
    seen_draw: bool,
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
        self.has_gpu_work = false;
        self.has_graphics = false;
        self.sets_targets_before_draw = false;
        self.seen_draw = false;
    }

    #[inline]
    fn intern_root(&mut self, root: &ID3D12RootSignature) -> u32 {
        let raw = root.as_raw();
        if let Some(last) = self.roots.last()
            && last.as_raw() == raw
        {
            return (self.roots.len() - 1) as u32;
        }
        let idx = self.roots.len() as u32;
        self.roots.push(root.clone());
        idx
    }

    #[inline]
    fn intern_pso(&mut self, pso: &ID3D12PipelineState) -> u32 {
        let raw = pso.as_raw();
        if let Some(last) = self.psos.last()
            && last.as_raw() == raw
        {
            return (self.psos.len() - 1) as u32;
        }
        let idx = self.psos.len() as u32;
        self.psos.push(pso.clone());
        idx
    }

    #[inline]
    fn intern_sig(&mut self, sig: &ID3D12CommandSignature) -> u32 {
        let raw = sig.as_raw();
        if let Some(last) = self.sigs.last()
            && last.as_raw() == raw
        {
            return (self.sigs.len() - 1) as u32;
        }
        let idx = self.sigs.len() as u32;
        self.sigs.push(sig.clone());
        idx
    }

    #[inline]
    fn intern_resource(&mut self, res: &ID3D12Resource) -> u32 {
        let raw = res.as_raw();
        if let Some(last) = self.resources.last()
            && last.as_raw() == raw
        {
            return (self.resources.len() - 1) as u32;
        }
        let idx = self.resources.len() as u32;
        self.resources.push(res.clone());
        idx
    }

    #[inline]
    fn len(&self) -> usize {
        self.cmds.len()
    }

    /// Replays all captured commands onto `target` while updating `tracker` to elide
    /// redundant descriptor-heap, root-signature, and pipeline-state bindings across
    /// merged streams.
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
        let cmd = target.raw_d3d_list();
        let cmd_v7 = target.raw_d3d_list_v7();
        let compute_type = target.is_compute_type();

        // Preserve fresh-command-list OM defaults when appending a graphics stream
        // onto a previously recorded command list.
        if is_merged_segment && self.has_graphics && !compute_type {
            tracker.reset_om_boundary(cmd, cmd_v7, !self.sets_targets_before_draw);
        }

        let mut mesh_iface: Option<ID3D12GraphicsCommandList6> = None;
        let mut rtv_scratch: [D3D12_CPU_DESCRIPTOR_HANDLE; 8] =
            [D3D12_CPU_DESCRIPTOR_HANDLE::default(); 8];
        let mut tex_barrier_scratch: Vec<TextureBarrier> = Vec::new();
        let mut buf_barrier_scratch: Vec<BufferBarrier> = Vec::new();
        let sanitize_barriers = has_prior_work || has_following_work;

        for &op in &self.cmds {
            match op {
                StreamCmd::SetDescriptorHeaps { first, count } => {
                    let slice = &self.heaps[first as usize..first as usize + usize::from(count)];
                    let mut raw_pair = [0usize; 2];
                    for (i, h) in slice.iter().enumerate().take(2) {
                        raw_pair[i] = h.as_raw() as usize;
                    }
                    if tracker.try_elide_heaps(count, raw_pair) {
                        STATS[STATE_CALLS_ELIDED].fetch_add(1, Ordering::Relaxed);
                        continue;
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
                        continue;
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
                        continue;
                    }
                    // SAFETY: `cmd` is open and `pso` is alive in `self.psos`.
                    unsafe { cmd.SetPipelineState(pso) };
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
                                ROOT_ARG_UAV => {
                                    cmd.SetGraphicsRootUnorderedAccessView(param, value)
                                }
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
                    // SAFETY: `cmd` is open and GPU VA covers a live host buffer.
                    unsafe { cmd.IASetIndexBuffer(view.as_ref().map(std::ptr::from_ref)) };
                }
                StreamCmd::RSSetViewports { first, count } => {
                    let slice = &self.viewports[first as usize..first as usize + count as usize];
                    // SAFETY: `cmd` is open.
                    unsafe { cmd.RSSetViewports(slice) };
                }
                StreamCmd::RSSetScissorRects { first, count } => {
                    let slice = &self.rects[first as usize..first as usize + count as usize];
                    // SAFETY: `cmd` is open.
                    unsafe { cmd.RSSetScissorRects(slice) };
                }
                StreamCmd::OMSetBlendFactor(factor) => {
                    const DEFAULT_BLEND: [f32; 4] = [1.0; 4];
                    let effective = factor.unwrap_or(DEFAULT_BLEND);
                    tracker.dirty_blend = effective != DEFAULT_BLEND;
                    // SAFETY: `cmd` is open; always pass a non-null 4-float slice because
                    // NVIDIA's D3D12 driver dereferences `pBlendFactor` without a null check.
                    unsafe { cmd.OMSetBlendFactor(Some(&effective)) };
                }
                StreamCmd::OMSetStencilRef(reference) => {
                    tracker.dirty_stencil = reference != 0;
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
                    let Some(gpu) = crate::host::host() else {
                        continue;
                    };
                    let n = usize::from(rtv_count).min(rtv_scratch.len());
                    for slot in 0..n {
                        let spec = &self.rtvs[first_rtv as usize + slot];
                        let res = (spec.res_idx != u32::MAX)
                            .then(|| &self.resources[spec.res_idx as usize]);
                        rtv_scratch[slot] = gpu.rtv(slot as u32, res, spec.desc.as_ref());
                    }
                    let dsv_handle = (dsv_idx != u32::MAX).then(|| {
                        let spec = &self.dsvs[dsv_idx as usize];
                        gpu.dsv(&self.resources[spec.res_idx as usize], spec.desc.as_ref())
                    });
                    let first_ptr = (n > 0).then_some(rtv_scratch.as_ptr());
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
                    let Some(gpu) = crate::host::host() else {
                        continue;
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
                    let Some(gpu) = crate::host::host() else {
                        continue;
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
                    // SAFETY: `cmd` is open with draw state bound.
                    unsafe { cmd.DrawIndexedInstanced(idx, inst, start_idx, base_vtx, start_inst) };
                }
                StreamCmd::Dispatch { x, y, z } => {
                    // SAFETY: `cmd` is open with compute state bound.
                    unsafe { cmd.Dispatch(x, y, z) };
                }
                StreamCmd::DispatchMesh { x, y, z } => {
                    let mesh_list = mesh_iface
                        .get_or_insert_with(|| cmd.cast::<ID3D12GraphicsCommandList6>().unwrap());
                    // SAFETY: `mesh_list` is open with mesh pipeline bound.
                    unsafe { mesh_list.DispatchMesh(x, y, z) };
                }
                StreamCmd::ExecuteIndirect {
                    sig_idx,
                    max_count,
                    arg_res_idx,
                    arg_off,
                    count_res_idx,
                    count_off,
                } => {
                    let sig = &self.sigs[sig_idx as usize];
                    let arg_buf = &self.resources[arg_res_idx as usize];
                    let cnt_buf = (count_res_idx != u32::MAX)
                        .then(|| &self.resources[count_res_idx as usize]);
                    // SAFETY: `cmd` is open and all COM objects are refcounted in `self`.
                    unsafe {
                        cmd.ExecuteIndirect(sig, max_count, arg_buf, arg_off, cnt_buf, count_off);
                    }
                }
                StreamCmd::EnhancedBarrier {
                    g_first,
                    g_count,
                    t_first,
                    t_count,
                } => {
                    let gs = &self.globals[g_first as usize..g_first as usize + g_count as usize];
                    let ts = &self.textures[t_first as usize..t_first as usize + t_count as usize];
                    if sanitize_barriers && !ts.is_empty() {
                        tex_barrier_scratch.clear();
                        tex_barrier_scratch.extend_from_slice(ts);
                        for tb in &mut tex_barrier_scratch {
                            tb.sanitize_for_merge(has_prior_work, has_following_work);
                        }
                        barriers::record_raw(cmd_v7, gs, &tex_barrier_scratch);
                    } else {
                        barriers::record_raw(cmd_v7, gs, ts);
                    }
                }
                StreamCmd::EnhancedBufferBarrier { b_first, b_count } => {
                    let bs = &self.buffer_barriers
                        [b_first as usize..b_first as usize + b_count as usize];
                    buf_barrier_scratch.clear();
                    for b in bs {
                        let res = &self.resources[b.res_idx as usize];
                        buf_barrier_scratch.push(BufferBarrier::whole(
                            res,
                            [b.sync_before, b.sync_after],
                            [b.access_before, b.access_after],
                            false,
                        ));
                    }
                    barriers::record_buffers_raw(cmd_v7, &buf_barrier_scratch);
                }
                StreamCmd::CopyBufferRegion {
                    dst_idx,
                    dst_off,
                    src_idx,
                    src_off,
                    bytes,
                } => {
                    let dst = &self.resources[dst_idx as usize];
                    let src = &self.resources[src_idx as usize];
                    // SAFETY: `cmd` is open and both buffers are refcounted in `self`.
                    unsafe { cmd.CopyBufferRegion(dst, dst_off, src, src_off, bytes) };
                }
                StreamCmd::CopyResource { dst_idx, src_idx } => {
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
                        continue;
                    }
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
    }
}

/// Cross-segment D3D12 state tracker used while replaying merged [`CmdStream`] segments
/// onto a single host command list.
pub(crate) struct ReplayTracker {
    heap_count: u8,
    heaps: [usize; 2],
    gfx_root: usize,
    cmp_root: usize,
    pso: usize,
    dirty_blend: bool,
    dirty_stencil: bool,
    dirty_depth_bounds: bool,
}

impl ReplayTracker {
    /// Fresh tracker for an empty D3D12 command list (no commands recorded yet).
    pub(crate) fn fresh_empty() -> Self {
        Self {
            heap_count: u8::MAX,
            heaps: [0; 2],
            gfx_root: 0,
            cmp_root: 0,
            pso: 0,
            dirty_blend: false,
            dirty_stencil: false,
            dirty_depth_bounds: false,
        }
    }

    /// Tracker for a host command list that already contains natively recorded commands:
    /// assumes bound objects are unknown and OM state may be non-default.
    pub(crate) fn after_native() -> Self {
        Self {
            heap_count: u8::MAX,
            heaps: [0; 2],
            gfx_root: 0,
            cmp_root: 0,
            pso: 0,
            dirty_blend: true,
            dirty_stencil: true,
            dirty_depth_bounds: true,
        }
    }

    #[inline]
    fn try_elide_heaps(&mut self, count: u8, raw_pair: [usize; 2]) -> bool {
        if self.heap_count == count && self.heaps == raw_pair {
            return true;
        }
        self.heap_count = count;
        self.heaps = raw_pair;
        // D3D12 invalidates root signatures whenever descriptor heaps change.
        self.gfx_root = 0;
        self.cmp_root = 0;
        false
    }

    #[inline]
    fn try_elide_root(&mut self, compute: bool, raw: usize) -> bool {
        let slot = if compute {
            &mut self.cmp_root
        } else {
            &mut self.gfx_root
        };
        if *slot == raw && raw != 0 {
            return true;
        }
        *slot = raw;
        false
    }

    #[inline]
    fn try_elide_pso(&mut self, raw: usize) -> bool {
        if self.pso == raw && raw != 0 {
            return true;
        }
        self.pso = raw;
        false
    }

    fn reset_om_boundary(
        &mut self,
        cmd: &ID3D12GraphicsCommandList,
        cmd_v7: &ID3D12GraphicsCommandList7,
        clear_targets: bool,
    ) {
        if self.dirty_blend {
            const DEFAULT_BLEND: [f32; 4] = [1.0; 4];
            // SAFETY: `cmd` is an open graphics list; pass explicit `[1.0; 4]` (D3D12
            // default) because NVIDIA `nvwgf2umx.dll` dereferences NULL `pBlendFactor`.
            unsafe { cmd.OMSetBlendFactor(Some(&DEFAULT_BLEND)) };
            self.dirty_blend = false;
        }
        if self.dirty_stencil {
            // SAFETY: `cmd` is an open graphics list.
            unsafe { cmd.OMSetStencilRef(0) };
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
            // SAFETY: unbinds stale render targets when the merged graphics stream draws
            // without setting new render targets first.
            unsafe { cmd.OMSetRenderTargets(0, None, false, None) };
        }
    }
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
    textures: Vec<TextureBarrier>,
}

// SAFETY: `TextureBarrier.texture` is an immutable borrowed `ID3D12Resource*` kept alive by
// the owning `HostList::named` map (which is `Send + Sync`) for the lifetime of the
// recording and submission flight.
unsafe impl Send for PendingBarriers {}
// SAFETY: protected by `Mutex<PendingBarriers>` inside `ListCoalesce`.
unsafe impl Sync for PendingBarriers {}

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

    /// Stops stream capture and drops any buffered commands without replaying
    /// them (used when discarding a GPU-empty list before closing it).
    pub(crate) fn discard_stream(&self) {
        self.stream_capturing.store(false, Ordering::Release);
        self.stream_has_gpu_work.store(false, Ordering::Relaxed);
        self.stream_len.store(0, Ordering::Relaxed);
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.clear();
    }

    /// Stops stream capture and drains any captured commands onto `target` directly.
    /// Safe to call multiple times (only the first transition replays).
    pub(crate) fn materialize_into(&self, target: &crate::host::HostList) {
        if self.is_host_closed() {
            self.discard_stream();
            return;
        }
        if !self.stream_capturing.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        if !s.cmds.is_empty() {
            target.card_zones.reset_last_key();
            let mut tracker = ReplayTracker::fresh_empty();
            s.replay_onto(target, &mut tracker, false, false, false);
            s.clear();
            self.stream_len.store(0, Ordering::Relaxed);
            self.stream_has_gpu_work.store(false, Ordering::Relaxed);
            STATS[STREAMS_MATERIALIZED].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Replays this list's captured stream onto `target` during `DeferredClose::finish`
    /// without clearing `stream` until `clear_recording` runs after flight completion.
    pub(crate) fn replay_captured_onto(
        &self,
        target: &crate::host::HostList,
        tracker: &mut ReplayTracker,
        is_merged_segment: bool,
        has_prior_work: bool,
        has_following_work: bool,
    ) {
        let s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.replay_onto(
            target,
            tracker,
            is_merged_segment,
            has_prior_work,
            has_following_work,
        );
    }

    /// Appends a command to `stream` if capturing is still active and within the per-list
    /// command budget; if the budget is exceeded, materializes into `target` and returns
    /// `false` so the caller executes the command directly on `target.d3d_list()`.
    #[inline]
    fn with_stream_or_materialize(
        &self,
        target: &crate::host::HostList,
        gpu_work: bool,
        graphics: bool,
        f: impl FnOnce(&mut CmdStream),
    ) -> bool {
        if !self.stream_capturing.load(Ordering::Acquire) {
            return false;
        }
        let max_cmds = crate::perf_flags::coalesce_v2_max_cmds();
        if self.stream_len.load(Ordering::Relaxed) >= max_cmds {
            self.materialize_into(target);
            return false;
        }
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        if !self.stream_capturing.load(Ordering::Acquire) {
            return false;
        }
        if s.len() >= max_cmds {
            drop(s);
            self.materialize_into(target);
            return false;
        }
        f(&mut s);
        if gpu_work {
            s.has_gpu_work = true;
            self.stream_has_gpu_work.store(true, Ordering::Release);
        }
        if graphics {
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
        self.with_stream_or_materialize(target, false, false, |s| {
            let first = s.heaps.len() as u32;
            let mut count = 0u8;
            for h in heaps.iter().flatten() {
                s.heaps.push(h.clone());
                count += 1;
            }
            s.cmds.push(StreamCmd::SetDescriptorHeaps { first, count });
        })
    }

    pub(crate) fn push_root_signature(
        &self,
        target: &crate::host::HostList,
        compute: bool,
        root: &ID3D12RootSignature,
    ) -> bool {
        self.with_stream_or_materialize(target, false, false, |s| {
            let idx = s.intern_root(root);
            s.cmds.push(StreamCmd::SetRootSignature { compute, idx });
        })
    }

    pub(crate) fn push_pipeline_state(
        &self,
        target: &crate::host::HostList,
        pso: &ID3D12PipelineState,
    ) -> bool {
        self.with_stream_or_materialize(target, false, false, |s| {
            let idx = s.intern_pso(pso);
            s.cmds.push(StreamCmd::SetPipelineState(idx));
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
        self.with_stream_or_materialize(target, false, false, |s| {
            s.cmds.push(StreamCmd::SetRootAddress {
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
        self.with_stream_or_materialize(target, false, false, |s| {
            let start = s.dwords.len() as u32;
            s.dwords.extend_from_slice(words);
            s.cmds.push(StreamCmd::SetRootConstants {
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
        self.with_stream_or_materialize(target, false, false, |s| {
            s.cmds.push(StreamCmd::SetRootConstant {
                compute,
                param,
                value,
                offset,
            });
        })
    }

    pub(crate) fn push_topology(&self, target: &crate::host::HostList, topo: i32) -> bool {
        self.with_stream_or_materialize(target, false, true, |s| {
            s.cmds.push(StreamCmd::IASetPrimitiveTopology(topo));
        })
    }

    pub(crate) fn push_vertex_buffers(
        &self,
        target: &crate::host::HostList,
        start_slot: u32,
        views: &[D3D12_VERTEX_BUFFER_VIEW],
    ) -> bool {
        self.with_stream_or_materialize(target, false, true, |s| {
            let first = s.vbvs.len() as u32;
            s.vbvs.extend_from_slice(views);
            s.cmds.push(StreamCmd::IASetVertexBuffers {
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
        self.with_stream_or_materialize(target, false, true, |s| {
            s.cmds.push(StreamCmd::IASetIndexBuffer(view));
        })
    }

    pub(crate) fn push_viewports(
        &self,
        target: &crate::host::HostList,
        vps: &[D3D12_VIEWPORT],
    ) -> bool {
        self.with_stream_or_materialize(target, false, true, |s| {
            let first = s.viewports.len() as u32;
            s.viewports.extend_from_slice(vps);
            s.cmds.push(StreamCmd::RSSetViewports {
                first,
                count: vps.len() as u32,
            });
        })
    }

    pub(crate) fn push_scissors(&self, target: &crate::host::HostList, rects: &[RECT]) -> bool {
        self.with_stream_or_materialize(target, false, true, |s| {
            let first = s.rects.len() as u32;
            s.rects.extend_from_slice(rects);
            s.cmds.push(StreamCmd::RSSetScissorRects {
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
        self.with_stream_or_materialize(target, false, true, |s| {
            s.cmds.push(StreamCmd::OMSetBlendFactor(factor));
        })
    }

    pub(crate) fn push_stencil_ref(&self, target: &crate::host::HostList, reference: u32) -> bool {
        self.with_stream_or_materialize(target, false, true, |s| {
            s.cmds.push(StreamCmd::OMSetStencilRef(reference));
        })
    }

    pub(crate) fn push_depth_bounds(
        &self,
        target: &crate::host::HostList,
        low: f32,
        high: f32,
    ) -> bool {
        self.with_stream_or_materialize(target, false, true, |s| {
            s.cmds.push(StreamCmd::OMSetDepthBounds { low, high });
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
        self.with_stream_or_materialize(target, false, true, |s| {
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
            s.cmds.push(StreamCmd::OMSetRenderTargets {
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
        self.with_stream_or_materialize(target, true, true, |s| {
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
            s.cmds.push(StreamCmd::ClearRenderTargetView {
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
        self.with_stream_or_materialize(target, true, true, |s| {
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
            s.cmds.push(StreamCmd::ClearDepthStencilView {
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
        self.with_stream_or_materialize(target, true, true, |s| {
            s.seen_draw = true;
            s.cmds.push(StreamCmd::DrawInstanced {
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
        self.with_stream_or_materialize(target, true, true, |s| {
            s.seen_draw = true;
            s.cmds.push(StreamCmd::DrawIndexedInstanced {
                idx,
                inst,
                start_idx,
                base_vtx,
                start_inst,
            });
        })
    }

    pub(crate) fn push_dispatch(
        &self,
        target: &crate::host::HostList,
        x: u32,
        y: u32,
        z: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, true, false, |s| {
            s.cmds.push(StreamCmd::Dispatch { x, y, z });
        })
    }

    pub(crate) fn push_dispatch_mesh(
        &self,
        target: &crate::host::HostList,
        x: u32,
        y: u32,
        z: u32,
    ) -> bool {
        self.with_stream_or_materialize(target, true, true, |s| {
            s.seen_draw = true;
            s.cmds.push(StreamCmd::DispatchMesh { x, y, z });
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
        self.with_stream_or_materialize(target, true, is_graphics, |s| {
            if is_graphics {
                s.seen_draw = true;
            }
            let sig_idx = s.intern_sig(sig);
            let arg_res_idx = s.intern_resource(arg_buf);
            let count_res_idx = match count_buf {
                Some(c) => s.intern_resource(c),
                None => u32::MAX,
            };
            s.cmds.push(StreamCmd::ExecuteIndirect {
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
        if globals.is_empty() && textures.is_empty() {
            return self.is_stream_capturing();
        }
        self.with_stream_or_materialize(target, true, false, |s| {
            let g_first = s.globals.len() as u32;
            s.globals.extend_from_slice(globals);
            let t_first = s.textures.len() as u32;
            s.textures.extend_from_slice(textures);
            s.cmds.push(StreamCmd::EnhancedBarrier {
                g_first,
                g_count: globals.len() as u32,
                t_first,
                t_count: textures.len() as u32,
            });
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
        self.with_stream_or_materialize(target, true, false, |s| {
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
            s.cmds.push(StreamCmd::EnhancedBufferBarrier {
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
        self.with_stream_or_materialize(target, true, false, |s| {
            let dst_idx = s.intern_resource(dst);
            let src_idx = s.intern_resource(src);
            s.cmds.push(StreamCmd::CopyBufferRegion {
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
        self.with_stream_or_materialize(target, true, false, |s| {
            let dst_idx = s.intern_resource(dst);
            let src_idx = s.intern_resource(src);
            s.cmds.push(StreamCmd::CopyResource { dst_idx, src_idx });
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
        self.with_stream_or_materialize(target, false, false, |s| {
            let idx = s.zones.len() as u32;
            s.zones.push(ZoneMarkCmd {
                combined_key,
                outer_scope,
                label,
                is_list_open,
            });
            s.cmds.push(StreamCmd::CardZoneMark { idx });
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
    pub(crate) fn capture_barriers(&self, globals: &[GlobalBarrier], textures: &[TextureBarrier]) {
        if globals.is_empty() && textures.is_empty() {
            return;
        }
        if self.non_pure_barrier.load(Ordering::Relaxed) {
            return;
        }
        let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !p.textures.is_empty() && has_texture_overlap(&p.textures, textures) {
            p.globals.clear();
            p.textures.clear();
            self.has_pending.store(false, Ordering::Release);
            self.non_pure_barrier.store(true, Ordering::Relaxed);
            return;
        }
        p.globals.extend_from_slice(globals);
        p.textures.extend_from_slice(textures);
        self.has_pending.store(true, Ordering::Release);
    }

    /// Drops any shadow-captured barriers (e.g. once the list is known to be a real list).
    pub(crate) fn drop_pending(&self) {
        if self.has_pending.swap(false, Ordering::AcqRel) {
            let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            p.globals.clear();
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
        self.drop_pending();
        let mut s = self.stream.lock().unwrap_or_else(|e| e.into_inner());
        s.clear();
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
        accum.textures.extend_from_slice(&p.textures);
    }
}

/// Submit-time barrier accumulator attached to the currently open preceding command list.
#[derive(Default)]
pub(crate) struct BarrierBatch {
    globals: Vec<GlobalBarrier>,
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
        let mut tracker = if self.native_prefix {
            ReplayTracker::after_native()
        } else {
            hl.card_zones.reset_last_key();
            ReplayTracker::fresh_empty()
        };
        let seg_count = self.segments.len();
        let has_tail = !self.tail_barriers.is_empty();
        let mut has_prior_work = self.native_prefix;
        for (idx, seg) in self.segments.iter_mut().enumerate() {
            let has_following_work = (idx + 1 < seg_count) || has_tail;
            match seg {
                ReplaySegment::Barriers(batch) => {
                    batch.flush_merged(
                        hl.raw_d3d_list_v7(),
                        compute,
                        has_prior_work,
                        has_following_work,
                    );
                }
                ReplaySegment::Stream { source, merged } => {
                    // SAFETY: `source` lives inside `SentAhead::lists` until GPU fence landing.
                    let src = unsafe { &**source };
                    src.coalesce.replay_captured_onto(
                        hl,
                        &mut tracker,
                        *merged,
                        has_prior_work || *merged,
                        has_following_work,
                    );
                    has_prior_work = true;
                }
            }
        }
        if has_tail {
            self.tail_barriers
                .flush_merged(hl.raw_d3d_list_v7(), compute, has_prior_work, false);
        }
        hl.finish_close();
    }

    #[inline]
    pub(crate) fn finish(mut self) {
        self.finish_in_place();
    }

    #[inline]
    pub(crate) fn finish_all(items: Vec<Self>) {
        for item in items {
            item.finish();
        }
    }

    /// Finalizes every sorted deferred close starting at `*cursor` whose `list_index < end_exclusive`,
    /// advancing `*cursor` past the finished prefix so each incremental `ExecuteCommandLists` chunk
    /// only closes the command lists it is about to submit.
    #[inline]
    pub(crate) fn finish_before(items: &mut [Self], cursor: &mut usize, end_exclusive: usize) {
        while *cursor < items.len() && items[*cursor].list_index < end_exclusive {
            items[*cursor].finish_in_place();
            *cursor += 1;
        }
    }

    /// Finalizes any remaining deferred closes from `*cursor` to the end of `items`.
    #[inline]
    pub(crate) fn finish_remaining(items: &mut [Self], cursor: &mut usize) {
        while *cursor < items.len() {
            items[*cursor].finish_in_place();
            *cursor += 1;
        }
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
        self.globals.is_empty() && self.textures.is_empty()
    }

    /// Coalesces accumulated global barriers and emits a single `ID3D12GraphicsCommandList7::Barrier`
    /// call onto `target`, promoting `SYNC_NONE` texture barriers when folded into a merged list.
    pub(crate) fn flush_merged(
        &mut self,
        target: &ID3D12GraphicsCommandList7,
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
        if crate::perf_flags::opt_barrier_diet() {
            coalesce_globals(&mut self.globals, compute);
        }
        barriers::record_raw(target, &self.globals, &self.textures);
        STATS[BARRIER_CALLS_EMITTED].fetch_add(1, Ordering::Relaxed);
        self.globals.clear();
        self.textures.clear();
    }

    pub(crate) fn clear(&mut self) {
        self.globals.clear();
        self.textures.clear();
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
/// access combination rules (`GlobalBarrier::absorb`).
pub(crate) fn coalesce_globals(globals: &mut Vec<GlobalBarrier>, compute: bool) {
    if globals.len() <= 1 {
        return;
    }
    let full = if compute {
        barriers::FULL.for_compute()
    } else {
        barriers::FULL
    };
    if globals.contains(&full) {
        globals.clear();
        globals.push(full);
        return;
    }
    let mut out_len = 0usize;
    for i in 0..globals.len() {
        let g = globals[i];
        let mut merged = false;
        for prev in &mut globals[..out_len] {
            if prev.absorb(g) {
                merged = true;
                break;
            }
        }
        if !merged {
            globals[out_len] = g;
            out_len += 1;
        }
    }
    globals.truncate(out_len);
}

const FOLDED_BARRIER_LISTS: usize = 0;
const SKIPPED_WRITE_ONLY: usize = 1;
const BARRIER_CALLS_EMITTED: usize = 2;
const SUBMITTED_TITLE_LISTS: usize = 3;
const MERGED_STREAM_LISTS: usize = 4;
const STATE_CALLS_ELIDED: usize = 5;
const STREAMS_MATERIALIZED: usize = 6;
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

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
        "coalesce lists: {:.1} submitted/f, {:.1} stream-merged/f ({:.1} state elided/f, {:.1} materialized/f), {:.1} barrier-only folded/f ({:.1} fused Barrier calls/f), {:.1} write-only skipped/f",
        sub_f,
        mer_f,
        eli_f,
        mat_f,
        fol_f,
        emitted as f64 / frame_count,
        wr_f,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::barriers::{
        ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, WHOLE, test_global_barrier,
        test_texture_barrier,
    };

    const SYNC_ALL: u32 = 0x1;
    const SYNC_COPY: u32 = 0x800;
    const SYNC_COMPUTE: u32 = 0x200;
    const ACCESS_COMMON: u32 = 0x0;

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
}
