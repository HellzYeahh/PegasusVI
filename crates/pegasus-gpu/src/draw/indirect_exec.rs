//! The title's indirect draws and dispatches, executed on the host from the
//! host copies of its argument buffers, with clean-room consecutive same-state
//! `ExecuteIndirect` multi-draw coalescing (`PEGASUS_OPT_INDIRECT_COALESCE=1`).
//!
//! # Same-State Multi-Draw Coalescing
//! When consecutive `ExecuteIndirect(max_count = 1, count_buffer = None)` calls share
//! identical bound pipeline/root/heap/target/fixed/input state (`state_epoch`), host list,
//! argument kind, and byte stride:
//! - **Bind Elision (runs >= 2):** skips redundant `prepare_with` / `bind` calls completely
//!   while still refreshing/holding each argument buffer slice via `FindAnswers`.
//! - **Fast-Path A (Contiguous Stride):** advances `max_count += 1` zero-copy with zero
//!   barriers, emitting a single `ExecuteIndirect(sig, N, buf, start_off, None, 0)`.
//! - **Fast-Path B (Scattered Gather, runs >= 6, stride <= 64 B):** compacts scattered
//!   argument records into a per-list device-local `HostList::indirect_slot` slice via
//!   `CopyBufferRegion` bracketed by enhanced `GlobalBarrier`s, emitting a single
//!   `ExecuteIndirect` (e.g. collapsing RAGE's 256 tiled-lighting indirect rectangles/frame).
//! - Runs < 6 with scattered offsets emit contiguous sub-runs directly (zero copies,
//!   zero barriers, still saving `N - 1` binds).
//! - Any intervening state change, non-indirect draw/dispatch, barrier, copy, clear,
//!   query, RT/OMM hook, split, or close flushes pending batches in exact program order.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::fixed::TOPOLOGY_RECTS;
use super::{Feed, Seeker, State};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Minimum scattered run length before compacting records into `HostList::indirect_slot`.
const SCATTER_GATHER_MIN_RUN: usize = 6;
/// Upper bound on records coalesced into a single batched `ExecuteIndirect`.
const MAX_COALESCED_RUN: usize = 512;
/// Maximum indirect argument stride (bytes) eligible for Fast-path B GPU gather.
const MAX_GATHER_STRIDE: u32 = 64;

const STAT_FAST_A_BATCHES: usize = 0;
const STAT_FAST_B_BATCHES: usize = 1;
const STAT_CALLS_SAVED: usize = 2;
const STAT_BINDS_ELIDED: usize = 3;
const STAT_TOTAL_INDIRECT: usize = 4;
const STAT_QUEUED_BATCHES: usize = 5;
const STAT_EPOCH_BREAKS: usize = 6;
static COALESCE_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Emits one periodic diagnostic line summarizing per-frame `ExecuteIndirect` coalescing.
pub(crate) fn report_coalesce_line(frame_count: f64) {
    if !crate::perf_flags::opt_indirect_coalesce() || frame_count <= 0.0 {
        return;
    }
    let fast_a = COALESCE_STATS[STAT_FAST_A_BATCHES].swap(0, Ordering::Relaxed);
    let fast_b = COALESCE_STATS[STAT_FAST_B_BATCHES].swap(0, Ordering::Relaxed);
    let saved = COALESCE_STATS[STAT_CALLS_SAVED].swap(0, Ordering::Relaxed);
    let binds = COALESCE_STATS[STAT_BINDS_ELIDED].swap(0, Ordering::Relaxed);
    let total = COALESCE_STATS[STAT_TOTAL_INDIRECT].swap(0, Ordering::Relaxed);
    let queued = COALESCE_STATS[STAT_QUEUED_BATCHES].swap(0, Ordering::Relaxed);
    let breaks = COALESCE_STATS[STAT_EPOCH_BREAKS].swap(0, Ordering::Relaxed);
    if total == 0 && fast_a == 0 && fast_b == 0 && saved == 0 && binds == 0 {
        return;
    }
    tracing::info!(
        "indirect coalesce: {:.1} calls saved/f, {:.1} binds elided/f ({:.1} fast-A contiguous/f, {:.1} fast-B gathered/f; total={:.1}/f queued={:.1}/f epoch-breaks={:.1}/f)",
        saved as f64 / frame_count,
        binds as f64 / frame_count,
        fast_a as f64 / frame_count,
        fast_b as f64 / frame_count,
        total as f64 / frame_count,
        queued as f64 / frame_count,
        breaks as f64 / frame_count,
    );
}

/// Pure POD metadata of the last emitted single-record `ExecuteIndirect`, allowing
/// zero-COM-clone fast rejection when every call mutates root state (`N == 1`) while
/// activating zero-rebind Fast-path A/B coalescing immediately on consecutive same-state
/// runs (`N >= 2`).
#[derive(Clone, Copy)]
pub(super) struct LastIndirectMeta {
    list_id: u64,
    state_epoch: u64,
    fence_epoch: u64,
    kind: u32,
    stride: u32,
    dispatch: bool,
}

/// Pending consecutive same-state `ExecuteIndirect` run accumulated on one `DrawState`.
pub(super) struct PendingIndirect {
    list_id: u64,
    state_epoch: u64,
    kind: u32,
    dispatch: bool,
    stride: u32,
    signature: ID3D12CommandSignature,
    first_buf: ID3D12Resource,
    first_off: u64,
    contiguous_count: u32,
    /// Non-empty once an appended record breaks contiguous `(first_buf, first_off + k * stride)`.
    entries: Vec<(ID3D12Resource, u64)>,
}

impl PendingIndirect {
    #[inline]
    fn total_count(&self) -> usize {
        if self.entries.is_empty() {
            self.contiguous_count as usize
        } else {
            self.entries.len()
        }
    }

    #[inline]
    fn push(&mut self, buf: ID3D12Resource, off: u64) {
        let stride = u64::from(self.stride);
        if self.entries.is_empty() {
            let expected_off = self.first_off + u64::from(self.contiguous_count) * stride;
            if buf.as_raw() == self.first_buf.as_raw() && off == expected_off {
                self.contiguous_count += 1;
                return;
            }
            // Transition cleanly from contiguous prefix into scattered entry list.
            self.entries.reserve((self.contiguous_count as usize) + 8);
            for i in 0..self.contiguous_count {
                self.entries.push((
                    self.first_buf.clone(),
                    self.first_off + u64::from(i) * stride,
                ));
            }
        }
        self.entries.push((buf, off));
    }
}

/// Emits one single-argument graphics `ExecuteIndirect(1)` for a Phase 4 `MegaIndirect`
/// passthrough bucket (`< 3` draws or signature fallback).
pub(super) fn emit_passthrough_indirect(
    list: &HostList,
    kind: u32,
    stride: u32,
    buf: &ID3D12Resource,
    offset: u64,
) {
    if let Some(sig) = command_signature(kind, stride) {
        emit_execute_indirect(list, false, &sig, 1, buf, offset, None, 0);
    }
}

/// Emits one `ExecuteIndirect` call either into the active `CmdStream` or directly onto D3D12.
#[allow(clippy::too_many_arguments)]
fn emit_execute_indirect(
    list: &HostList,
    dispatch: bool,
    sig: &ID3D12CommandSignature,
    max_count: u32,
    arg_buf: &ID3D12Resource,
    arg_off: u64,
    count_buf: Option<&ID3D12Resource>,
    count_off: u64,
) {
    list.keep(sig);
    list.keep(arg_buf);
    if let Some(cnt) = count_buf {
        list.keep(cnt);
    }
    if list.coalesce.push_execute_indirect(
        list, !dispatch, sig, max_count, arg_buf, arg_off, count_buf, count_off,
    ) {
        return;
    }
    // SAFETY: `list` is open with bound state; all COM objects are kept for the flight.
    unsafe {
        list.d3d_list()
            .ExecuteIndirect(sig, max_count, arg_buf, arg_off, count_buf, count_off);
    }
}

/// Emits a `CopyBufferRegion` call either into `CmdStream` or directly onto D3D12.
fn emit_copy_buffer_region(
    list: &HostList,
    dst: &ID3D12Resource,
    dst_off: u64,
    src: &ID3D12Resource,
    src_off: u64,
    bytes: u64,
) {
    if list
        .coalesce
        .push_copy_buffer_region(list, dst, dst_off, src, src_off, bytes)
    {
        return;
    }
    // SAFETY: `list` is open and both buffers are live for the flight.
    unsafe {
        list.d3d_list()
            .CopyBufferRegion(dst, dst_off, src, src_off, bytes);
    }
}

/// Groups adjacent contiguous `(resource_raw, offset)` entries advancing by `stride` into
/// `(first_index, count)` sub-runs.
fn contiguous_subruns<T>(
    entries: &[(T, u64)],
    stride: u64,
    mut same_buf: impl FnMut(&T, &T) -> bool,
) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < entries.len() {
        let mut len = 1usize;
        while i + len < entries.len()
            && same_buf(&entries[i].0, &entries[i + len].0)
            && entries[i + len].1 == entries[i].1 + (len as u64) * stride
        {
            len += 1;
        }
        runs.push((i, len));
        i += len;
    }
    runs
}

/// Classification of how a pending indirect batch will be emitted at flush time.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushStrategy {
    Single,
    FastPathAContiguous(u32),
    FastPathBGather(usize),
    ScatteredDirect(usize),
}

/// Pure decision helper mirroring `flush_pending_indirect` for unit verification.
#[cfg(test)]
fn classify_flush(contiguous_only: bool, count: usize, stride: u32) -> FlushStrategy {
    if count <= 1 {
        FlushStrategy::Single
    } else if contiguous_only {
        FlushStrategy::FastPathAContiguous(count as u32)
    } else if count >= SCATTER_GATHER_MIN_RUN && stride <= MAX_GATHER_STRIDE {
        FlushStrategy::FastPathBGather(count)
    } else {
        FlushStrategy::ScatteredDirect(count)
    }
}

/// An indirect argument kind (PC numbering) the host can execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Indirect {
    Plain,
    Indexed,
    Dispatch,
    Mesh,
}

impl Indirect {
    /// The PC number of a dispatch, as a command signature takes it.
    const DISPATCH: u32 = 2;

    pub(super) fn of(kind: u32) -> Option<Self> {
        Some(match kind {
            0 => Self::Plain,
            1 => Self::Indexed,
            Self::DISPATCH => Self::Dispatch,
            10 => Self::Mesh,
            _ => return None,
        })
    }
}

/// What an indirect execution needs to know of the bound host pipeline.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Shape {
    pub(super) compute: bool,
    pub(super) mesh: bool,
    /// Its geometry stage completes rectangles.
    pub(super) rect_stage: bool,
    /// It reads a vertex buffer per vertex. Only [`first_triangle_only`]
    /// asks, so callers may leave it false where that answer cannot matter.
    pub(super) per_vertex: bool,
}

/// Indirect rectangles a pipeline cannot complete, with no per-vertex
/// inputs: drawn as their first triangle.
pub(super) fn first_triangle_only(
    kind: Option<Indirect>,
    rect_topology: bool,
    shape: Shape,
) -> bool {
    kind == Some(Indirect::Plain) && rect_topology && !shape.rect_stage && !shape.per_vertex
}

/// Whether the pipeline can execute indirect records of `kind`.
pub(super) fn runs_kind(kind: Option<Indirect>, rect_topology: bool, shape: Shape) -> bool {
    let graphics = !shape.compute;
    match kind {
        Some(Indirect::Plain | Indirect::Indexed) => {
            let rects_ok = !rect_topology
                || shape.rect_stage
                || first_triangle_only(kind, rect_topology, shape);
            graphics && !shape.mesh && rects_ok
        }
        Some(Indirect::Mesh) => graphics && shape.mesh,
        Some(Indirect::Dispatch) => shape.compute,
        None => false,
    }
}

impl State {
    /// Flushes any pending coalesced `ExecuteIndirect` batch and any buffered
    /// Phase 4 `MegaIndirect` draws onto `list` in exact program order.
    /// Fast branch-predicted no-op (zero atomics) when nothing is pending.
    #[inline]
    pub(crate) fn flush_pending_indirect(&mut self, list: &HostList) {
        self.flush_pending_with(list, crate::omnissiah_mega_indirect::FlushReason::Barrier);
    }

    /// Flushes pending legacy indirect and Phase 4 `MegaIndirect` batches with
    /// an explicit [`crate::omnissiah_mega_indirect::FlushReason`] for telemetry.
    #[inline]
    pub(crate) fn flush_pending_with(
        &mut self,
        list: &HostList,
        reason: crate::omnissiah_mega_indirect::FlushReason,
    ) {
        self.last_indirect = None;
        let had_legacy = self.pending_indirect.is_some();
        let had_mega = !self.mega_collector.is_empty();
        if !had_legacy && !had_mega {
            return;
        }
        list.set_pending_indirect(false);
        if let Some(p) = self.pending_indirect.take() {
            self.emit_pending_indirect(list, p);
        }
        if had_mega {
            let mut batch = std::mem::take(&mut self.mega_collector);
            batch.flush_into_list(list, reason, self);
            self.mega_collector = batch;
        }
    }

    #[cold]
    fn emit_pending_indirect(&mut self, list: &HostList, p: PendingIndirect) {
        if p.entries.is_empty() {
            emit_execute_indirect(
                list,
                p.dispatch,
                &p.signature,
                p.contiguous_count,
                &p.first_buf,
                p.first_off,
                None,
                0,
            );
            if p.contiguous_count > 1 {
                COALESCE_STATS[STAT_FAST_A_BATCHES].fetch_add(1, Ordering::Relaxed);
                COALESCE_STATS[STAT_CALLS_SAVED]
                    .fetch_add(u64::from(p.contiguous_count - 1), Ordering::Relaxed);
            }
            return;
        }

        let total = p.entries.len();
        let stride = u64::from(p.stride);
        let subruns = contiguous_subruns(&p.entries, stride, |a, b| a.as_raw() == b.as_raw());

        // Fast-path B: compact scattered runs >= 6 into a single device-local indirect
        // argument slice so the GPU fetches one multi-draw ExecuteIndirect call.
        if total >= SCATTER_GATHER_MIN_RUN
            && p.stride <= MAX_GATHER_STRIDE
            && subruns.len() > 1
            && let Some((staging, staging_off)) = list.indirect_slot((total as u64) * stride)
        {
            crate::barriers::record_indirect_gather_pre(list);
            let mut dst_cursor = staging_off;
            for &(start_idx, run_len) in &subruns {
                let bytes = (run_len as u64) * stride;
                let (ref src_buf, src_off) = p.entries[start_idx];
                emit_copy_buffer_region(list, &staging, dst_cursor, src_buf, src_off, bytes);
                dst_cursor += bytes;
            }
            crate::barriers::record_indirect_gather_post(list);
            emit_execute_indirect(
                list,
                p.dispatch,
                &p.signature,
                total as u32,
                &staging,
                staging_off,
                None,
                0,
            );
            COALESCE_STATS[STAT_FAST_B_BATCHES].fetch_add(1, Ordering::Relaxed);
            COALESCE_STATS[STAT_CALLS_SAVED].fetch_add((total - 1) as u64, Ordering::Relaxed);
            return;
        }

        // Fallback for small scattered runs (< 6) or wide strides: emit each maximal
        // contiguous sub-run directly with zero copies and zero barriers (all N - 1 binds
        // were already elided).
        let mut emitted_calls = 0usize;
        for &(start_idx, run_len) in &subruns {
            let (ref src_buf, src_off) = p.entries[start_idx];
            emit_execute_indirect(
                list,
                p.dispatch,
                &p.signature,
                run_len as u32,
                src_buf,
                src_off,
                None,
                0,
            );
            emitted_calls += 1;
        }
        if total > emitted_calls {
            COALESCE_STATS[STAT_FAST_A_BATCHES].fetch_add(1, Ordering::Relaxed);
            COALESCE_STATS[STAT_CALLS_SAVED]
                .fetch_add((total - emitted_calls) as u64, Ordering::Relaxed);
        }
    }

    /// Executes title records of `kind` (PC numbering: 0 draw, 1 indexed
    /// draw, 2 dispatch, 10 mesh dispatch), `stride` bytes apart from title
    /// address `first_record`, at most `max` of them, with the count at title
    /// address `count` when the title gives one. False when the host cannot
    /// run it.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        first_record: u64,
        count: Option<u64>,
    ) -> bool {
        let pipeline = self.pipeline as This;
        // Checked before any clamp can write to the argument buffer.
        if crate::pipeline::is_skipped(pipeline) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(pipeline);
            return false;
        }
        if crate::pipeline::is_builder(pipeline) {
            return false;
        }
        let class = Indirect::of(kind);
        let dispatch = class == Some(Indirect::Dispatch);
        if list.is_compute_type() && !dispatch {
            return false;
        }
        // A masked-out or CSM-staggered draw has nothing to execute: it is done.
        if !dispatch && (self.quad_masked_out() || self.csm_cascade_skipped(list)) {
            return true;
        }

        // Phase 4 Omnissiah Frame Graph: capture single-record graphics/mesh
        // `ExecuteIndirect(1)` draws (even when `b0` constants or Root CBV/SRVs
        // change every draw!) into `MegaDrawCollector` for multi-argument collapsing.
        if !dispatch
            && max == 1
            && count.is_none()
            && crate::omnissiah_mega_indirect::opt_fg_mega_indirect_gpu()
            && let Some(mega_kind) =
                crate::omnissiah_mega_indirect::MegaDrawKind::from_indirect_kind(kind)
            && stride >= mega_kind.tail_bytes()
            && stride % 4 == 0
            && let Some(host) = crate::pipeline::host_pipeline(pipeline)
        {
            let rect_topology = self.fixed.topology() == TOPOLOGY_RECTS;
            let may_halve = class == Some(Indirect::Plain) && rect_topology && !host.rects;
            let shape = Shape {
                compute: host.compute,
                mesh: host.mesh,
                rect_stage: host.rects,
                per_vertex: may_halve && host.inputs.iter().any(|input| !input.per_instance),
            };
            if runs_kind(class, rect_topology, shape)
                && !first_triangle_only(class, rect_topology, shape)
                && let Some(records) =
                    self.finds
                        .find(first_record, u64::from(stride), Seeker::Indirect)
            {
                let offset = records.offset(first_record);
                if offset % 4 == 0 {
                    records.refresh(
                        list,
                        first_record,
                        u64::from(stride),
                        crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, u64::from(stride)),
                    );
                    let tail = crate::omnissiah_mega_indirect::MegaDrawTail::Indirect {
                        buf: records.buffer.clone(),
                        offset,
                        stride,
                        kind_u32: kind,
                    };
                    if self
                        .capture_mega_draw(
                            list,
                            host,
                            mega_kind,
                            crate::omnissiah_mega_indirect::MegaSourceMode::GpuIndirect,
                            tail,
                        )
                        .is_some()
                    {
                        self.counts.draws += 1;
                        return true;
                    }
                }
            }
        }

        let indirect_coalesce = crate::perf_flags::opt_indirect_coalesce();
        if indirect_coalesce {
            COALESCE_STATS[STAT_TOTAL_INDIRECT].fetch_add(1, Ordering::Relaxed);
        }

        // Fast same-state continuation: append onto active `PendingIndirect` batch, OR
        // promote from `last_indirect` on call #2 without re-running `prepare_with` / `bind`
        // when pipeline, roots, heaps, targets, fixed-function state, inputs, and barriers
        // are unchanged.
        if max == 1 && count.is_none() && indirect_coalesce {
            if self.pending_indirect.as_ref().is_some_and(|p| {
                p.list_id == list.id()
                    && p.state_epoch == self.state_epoch
                    && p.kind == kind
                    && p.stride == stride
                    && p.total_count() < MAX_COALESCED_RUN
                    && !list.plane_pass_state_left()
            }) {
                let span = u64::from(stride);
                let Some(records) = self.finds.find(first_record, span, Seeker::Indirect) else {
                    self.flush_pending_indirect(list);
                    #[cfg(feature = "diagnostics")]
                    crate::pipeline::note_why(format!(
                        "indirect kind {kind}: arguments outside title buffers"
                    ));
                    return false;
                };
                records.refresh(
                    list,
                    first_record,
                    span,
                    crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, span),
                );
                let offset = records.offset(first_record);
                if let Some(p) = self.pending_indirect.as_mut() {
                    p.push(records.buffer.clone(), offset);
                }
                COALESCE_STATS[STAT_BINDS_ELIDED].fetch_add(1, Ordering::Relaxed);
                if !dispatch {
                    self.counts.draws += 1;
                    return true;
                }
                self.counts.dispatches += 1;
                if list.is_compute() {
                    crate::queues::record_hw_dispatch();
                }
                return true;
            }
            if let Some(prev) = self.last_indirect
                && prev.list_id == list.id()
                && prev.state_epoch == self.state_epoch
                && prev.kind == kind
                && prev.stride == stride
                && prev.dispatch == dispatch
                && prev.fence_epoch == list.indirect_fence_epoch()
                && !list.plane_pass_state_left()
            {
                let span = u64::from(stride);
                let Some(records) = self.finds.find(first_record, span, Seeker::Indirect) else {
                    self.last_indirect = None;
                    #[cfg(feature = "diagnostics")]
                    crate::pipeline::note_why(format!(
                        "indirect kind {kind}: arguments outside title buffers"
                    ));
                    return false;
                };
                let Some(records_signature) = command_signature(kind, stride) else {
                    self.last_indirect = None;
                    return false;
                };
                records.refresh(
                    list,
                    first_record,
                    span,
                    crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, span),
                );
                let offset = records.offset(first_record);
                self.pending_indirect = Some(PendingIndirect {
                    list_id: list.id(),
                    state_epoch: self.state_epoch,
                    kind,
                    dispatch,
                    stride,
                    signature: records_signature,
                    first_buf: records.buffer.clone(),
                    first_off: offset,
                    contiguous_count: 1,
                    entries: Vec::new(),
                });
                list.set_pending_indirect(true);
                COALESCE_STATS[STAT_QUEUED_BATCHES].fetch_add(1, Ordering::Relaxed);
                COALESCE_STATS[STAT_BINDS_ELIDED].fetch_add(1, Ordering::Relaxed);
                if !dispatch {
                    self.counts.draws += 1;
                    return true;
                }
                self.counts.dispatches += 1;
                if list.is_compute() {
                    crate::queues::record_hw_dispatch();
                }
                return true;
            }
        }

        // Starting a new state / incompatible indirect call: flush any prior batch first
        // while the previous D3D12 state is still bound on `list`.
        if indirect_coalesce {
            if self
                .last_indirect
                .is_some_and(|prev| prev.state_epoch != self.state_epoch)
            {
                COALESCE_STATS[STAT_EPOCH_BREAKS].fetch_add(1, Ordering::Relaxed);
            }
            self.flush_pending_with(
                list,
                if dispatch {
                    crate::omnissiah_mega_indirect::FlushReason::ComputeDispatch
                } else {
                    crate::omnissiah_mega_indirect::FlushReason::IneligibleDraw
                },
            );
        } else if self.pending_indirect.is_some() || !self.mega_collector.is_empty() {
            self.flush_pending_with(
                list,
                if dispatch {
                    crate::omnissiah_mega_indirect::FlushReason::ComputeDispatch
                } else {
                    crate::omnissiah_mega_indirect::FlushReason::IneligibleDraw
                },
            );
        }

        let refuse = |_why: std::fmt::Arguments| {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(format!("indirect kind {kind}: {_why}"));
            false
        };
        let Some(mut host) = crate::pipeline::host_pipeline(pipeline) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(pipeline);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting issues 256 such
        // draws a frame and builds their corners from the vertex number)
        // cannot be expanded on the CPU, which never sees their count.
        let rect_topology = self.fixed.topology() == TOPOLOGY_RECTS;
        let may_halve = class == Some(Indirect::Plain) && rect_topology && !host.rects;
        let shape = Shape {
            compute: host.compute,
            mesh: host.mesh,
            rect_stage: host.rects,
            per_vertex: may_halve && host.inputs.iter().any(|input| !input.per_instance),
        };
        if first_triangle_only(class, rect_topology, shape) {
            once!(
                "rectangles: an indirect draw with no vertex inputs draws only its first triangle"
            );
        }
        if !runs_kind(class, rect_topology, shape) {
            return refuse(format_args!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                host.compute,
                host.mesh,
                self.fixed.topology()
            ));
        }
        let mut fg_hook_swapped = false;
        if dispatch
            && pegasus_framegraph::has_hooks()
            && let Some(hash) = host.stages.first().map(|stage| stage.shader.hash.as_str())
        {
            match crate::omnissiah_rt_plugins::before_compute_dispatch(self, host, hash) {
                crate::omnissiah_rt_plugins::DispatchHookOutcome::Keep => {}
                crate::omnissiah_rt_plugins::DispatchHookOutcome::Suppress => return true,
                crate::omnissiah_rt_plugins::DispatchHookOutcome::SwapPipeline(alt) => {
                    host = alt;
                    fg_hook_swapped = true;
                }
            }
        }
        let span = u64::from(stride) * u64::from(max.max(1));
        let Some(records) = self.finds.find(first_record, span, Seeker::Indirect) else {
            return refuse(format_args!("arguments outside title buffers"));
        };
        let counter = match count {
            None => None,
            Some(count_at) => match self.finds.find(count_at, 4, Seeker::Indirect) {
                Some(holder) => Some((holder, count_at)),
                None => return refuse(format_args!("count outside title buffers")),
            },
        };
        let Some(records_signature) = command_signature(kind, stride) else {
            return refuse(format_args!("no host signature"));
        };
        let offset = records.offset(first_record);
        // One dispatch by a program that takes its first group's number:
        // executed as made when its count is known to stay inside the
        // host's limit (`crate::indirect::bounded`), else in parts.
        let based = match dispatch && max == 1 && count.is_none() {
            true => group_base(host),
            false => None,
        };
        let wide_1d = crate::agility12::wide_1d_dispatch_on();
        let as_made_by = based
            .and(host.stages.first())
            .and_then(|first| crate::indirect::bounded(first.shader.hash.as_str()));
        let to_split = based.filter(|_| as_made_by.is_none());
        let parts = match wide_1d {
            true => {
                if to_split.is_some() {
                    crate::agility12::record_wide_1d_dispatch();
                }
                None
            }
            false => to_split.zip(command_signature(
                Indirect::DISPATCH,
                crate::indirect::PART_BYTES as u32,
            )),
        };
        records.refresh(
            list,
            first_record,
            span,
            crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, span),
        );
        if let Some((holder, at)) = &counter {
            holder.refresh(
                list,
                *at,
                4,
                crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, 4),
            );
        }
        let source = match parts {
            Some(_) => crate::indirect::bound_split(list, (&records.buffer, offset)),
            None => Some((records.buffer.clone(), offset)),
        };
        let Some((buffer, at)) = source else {
            return refuse(format_args!(
                "not bounded (no clamp, or arguments not 4-byte aligned)"
            ));
        };
        #[cfg(feature = "diagnostics")]
        note_based(as_made_by, parts.is_some().then_some(host));
        #[cfg(feature = "diagnostics")]
        let probed = as_made_by.is_some() && {
            let tag = host
                .stages
                .first()
                .and_then(|stage| u32::from_str_radix(stage.shader.hash.get(..8)?, 16).ok());
            crate::indirect::record_check(list, (&buffer, at), tag.unwrap_or(u32::MAX))
        };
        #[cfg(not(feature = "diagnostics"))]
        let probed = false;
        if parts.is_some() || probed {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        let program = match dispatch {
            true => host.stages.first().map(|stage| stage.shader.hash.as_str()),
            false => None,
        };
        if let Some(hash) = program {
            crate::rr::before_compute(list, self, hash);
        }
        let prepared = match class {
            Some(Indirect::Plain) => self.prepare_with(list, host, Feed::Vertices),
            Some(Indirect::Indexed) => self.prepare_with(list, host, Feed::Indexed),
            Some(Indirect::Mesh) => self.prepare_with(list, host, Feed::Mesh),
            Some(Indirect::Dispatch) => self.bind(list, host, true),
            None => false,
        };
        if !prepared {
            return refuse(format_args!("prepare failed"));
        }
        if let Some(hash) = program {
            crate::rr::note_raytrace_vbuffer(self, host, hash);
            if crate::shadow_atlas::bypass_denoise_for_rr(list, self, hash) {
                return true;
            }
            crate::shadow_atlas::restore_before_trace(list, self, hash);
        }

        // Eligible for zero-overhead speculative same-state continuation on call #2+?
        // Call #1 emits immediately with zero COM clones or deferred flushes; only if
        // call #2 arrives at identical `(list_id, state_epoch, fence_epoch, kind, stride)`
        // does `PendingIndirect` activate for zero-rebind Fast-path A/B coalescing.
        let special_compute = fg_hook_swapped
            || program.is_some_and(|h| {
                crate::shadow_atlas::touches_shader(h)
                    || crate::rr::touches_shader(h)
                    || (pegasus_framegraph::has_hooks()
                        && crate::omnissiah_rt_plugins::touches_shader(h))
            });
        #[cfg(feature = "diagnostics")]
        let diag_active = crate::passrec::is_recording()
            || crate::capture::bytes_wanted().is_some()
            || crate::capture::listed(crate::queue::presented().saturating_add(1))
            || crate::diag_snapshot::is_recording();
        #[cfg(not(feature = "diagnostics"))]
        let diag_active = crate::diag_snapshot::is_recording();
        let can_continue = indirect_coalesce
            && !diag_active
            && !host.has_promoted
            && max == 1
            && count.is_none()
            && parts.is_none()
            && !probed
            && !special_compute
            && !list.queries().any_open()
            && !crate::host::dred_on();

        if host.has_promoted {
            self.last_indirect = None;
        }

        if can_continue {
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indirect"));
            emit_execute_indirect(list, dispatch, &records_signature, 1, &buffer, at, None, 0);
            self.last_indirect = Some(LastIndirectMeta {
                list_id: list.id(),
                state_epoch: self.state_epoch,
                fence_epoch: list.indirect_fence_epoch(),
                kind,
                stride,
                dispatch,
            });
            if !dispatch {
                self.counts.draws += 1;
                return true;
            }
            self.counts.dispatches += 1;
            if list.is_compute() {
                crate::queues::record_hw_dispatch();
            }
            return true;
        }

        #[cfg(feature = "diagnostics")]
        let mut watched = {
            let in_parts = parts.is_some();
            let bytes = || {
                let host_read = match in_parts {
                    true => Err(String::from(
                        "clamped into the scratch buffer in parts: not read",
                    )),
                    false => Ok((
                        buffer.clone(),
                        at,
                        format!("copy {} {}", records.id(), records.placement()),
                        span,
                    )),
                };
                let record_bytes = crate::capture::ByteView {
                    address: first_record,
                    len: span,
                    label: String::from("indirect arguments"),
                    note: format!(
                        "kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"
                    ),
                    host: host_read,
                };
                Some(record_bytes)
            };
            let pixel_step = match dispatch {
                true => super::issue::Pixels::Forget,
                false => super::issue::Pixels::Probed,
            };
            let parted = if in_parts { " in parts" } else { "" };
            self.watch(
                list,
                dispatch,
                Some(bytes),
                pixel_step,
                || format!("indirect kind {kind} max {max} at {first_record:#x}"),
                || {
                    format!(
                        "indirect kind {kind} max {max} stride {stride} at {first_record:#x}{parted}"
                    )
                },
            )
        };
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        match &parts {
            Some(((root, word), part_signature)) => {
                for part in 0..crate::indirect::SPLIT {
                    let first_group = part * crate::indirect::PART;
                    if !list
                        .coalesce
                        .push_root_constant(list, true, *root, first_group, *word)
                    {
                        // SAFETY: open list with bound state.
                        unsafe {
                            list.d3d_list()
                                .SetComputeRoot32BitConstant(*root, first_group, *word);
                        }
                    }
                    let record = at + u64::from(part) * crate::indirect::PART_BYTES;
                    emit_execute_indirect(list, true, part_signature, 1, &buffer, record, None, 0);
                }
                if !list
                    .coalesce
                    .push_root_constant(list, true, *root, 0, *word)
                {
                    // SAFETY: open list with bound state.
                    unsafe { list.d3d_list().SetComputeRoot32BitConstant(*root, 0, *word) };
                }
                self.on_list.forget(true, *root);
            }
            None => {
                let count_buffer = counter.as_ref().map(|(holder, _)| &holder.buffer);
                let count_offset = counter
                    .as_ref()
                    .map_or(0, |(holder, at)| holder.offset(*at));
                emit_execute_indirect(
                    list,
                    dispatch,
                    &records_signature,
                    max,
                    &buffer,
                    at,
                    count_buffer,
                    count_offset,
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        Self::recorded(list, &mut watched);
        if let Some(hash) = program {
            crate::shadow_atlas::unpack_after_denoise(list, self, hash);
            crate::rr::after_compute(list, self, hash);
        }
        #[cfg(feature = "diagnostics")]
        {
            let read = match parts {
                Some(_) => None,
                None => Some((first_record, span)),
            };
            self.settle(list, watched, Some(read));
        }
        if !dispatch {
            self.counts.draws += 1;
            if crate::diag_snapshot::is_recording() {
                crate::cardzones::set_current_forensic_meta(list, |m| {
                    m.kind = crate::diag_snapshot::passes::PassKind::IndirectDraw;
                    m.draw_count = m.draw_count.saturating_add(max.max(1));
                });
            }
            return true;
        }
        self.counts.dispatches += 1;
        if crate::diag_snapshot::is_recording() {
            crate::cardzones::set_current_forensic_meta(list, |m| {
                m.kind = crate::diag_snapshot::passes::PassKind::IndirectDispatch;
                m.dispatch_count = m.dispatch_count.saturating_add(max.max(1));
            });
        }
        if list.is_compute() {
            crate::queues::record_hw_dispatch();
        }
        true
    }
}

/// Where a compute program takes the number of its first thread group
/// (`pegasus_shader::emit::USER_GROUP_BASE`): its user data's root
/// parameter and the dword within it.
pub(super) fn group_base(pipeline: &HostPipeline) -> Option<(u32, u32)> {
    if !pipeline.compute {
        return None;
    }
    let stage = pipeline.stages.first()?;
    let (param, _) = stage.user_data?;
    let wanted = pegasus_shader::RootType::Other(pegasus_shader::emit::USER_GROUP_BASE);
    let slot = stage
        .translated()
        .host
        .user_data
        .iter()
        .find(|word| word.root == wanted)?;
    Some((param, slot.index))
}

/// Command signatures made so far, by kind and stride.
type Signatures = Vec<(u32, u32, ID3D12CommandSignature)>;

fn known(signatures: &Signatures, kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    signatures
        .iter()
        .find(|(of, apart, _)| (*of, *apart) == (kind, stride))
        .map(|(_, _, signature)| signature.clone())
}

/// The command signature for single-argument records of `kind`, `stride`
/// bytes apart, with no root arguments and so no root signature. Every
/// thread keeps those it used, so the shared lock is taken only at its first
/// use of each.
fn command_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    thread_local! {
        static USED_HERE: std::cell::RefCell<Signatures> = const { std::cell::RefCell::new(Vec::new()) };
    }
    if let Some(signature) = USED_HERE.with_borrow(|used| known(used, kind, stride)) {
        return Some(signature);
    }
    let signature = shared_signature(kind, stride)?;
    USED_HERE.with_borrow_mut(|used| used.push((kind, stride, signature.clone())));
    Some(signature)
}

/// [`command_signature`] from the signatures all threads share, made under the
/// lock the first time any thread asks.
fn shared_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static SHARED: std::sync::Mutex<Signatures> = std::sync::Mutex::new(Vec::new());
    let mut shared = SHARED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(signature) = known(&shared, kind, stride) {
        return Some(signature);
    }
    let only = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let layout = D3D12_COMMAND_SIGNATURE_DESC {
        NodeMask: 0,
        pArgumentDescs: &only,
        NumArgumentDescs: 1,
        ByteStride: stride,
    };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: the layout names one argument and no root arguments.
    let outcome = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &layout,
            None::<&ID3D12RootSignature>,
            &mut made,
        )
    };
    if let Err(error) = outcome {
        once!(error = %error, kind, stride, "host command signature: refused");
        return None;
    }
    let fresh = made?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&fresh, kind);
    shared.push((kind, stride, fresh.clone()));
    Some(fresh)
}

/// Diagnostics: one-group-record dispatches by programs with a group base,
/// executed as made, by the [`crate::indirect::CountBound`] that let them; and
/// those split, by program hash.
#[cfg(feature = "diagnostics")]
static AS_MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_PROGRAMS: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> =
    std::sync::Mutex::new(None);

/// Diagnostics: counts one such dispatch, executed as made under `as_made_by`,
/// or split (`split`: its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(as_made_by: Option<crate::indirect::CountBound>, split: Option<&HostPipeline>) {
    if let Some(bound) = as_made_by {
        AS_MADE[bound as usize].fetch_add(1, Ordering::Relaxed);
    }
    let Some(pipeline) = split else {
        return;
    };
    let program = pipeline
        .stages
        .first()
        .map_or("?", |stage| stage.shader.hash.as_str());
    let mut programs = SPLIT_PROGRAMS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let programs = programs.get_or_insert_with(Default::default);
    if let Some(seen) = programs.get_mut(program) {
        *seen += 1;
    } else {
        programs.insert(program.to_owned(), 1);
    }
}

/// Diagnostics: the per-frame lines on those dispatches, and on the check of
/// the ones executed as made; the tallies start again from zero.
#[cfg(feature = "diagnostics")]
pub(super) fn split_report(frames: f64) {
    let per_frame = |n: u64| n as f64 / frames;
    let [cpu, writer, screen, unread] =
        std::array::from_fn(|bound| per_frame(AS_MADE[bound].swap(0, Ordering::Relaxed)));
    let as_made = cpu + writer + screen + unread;
    let taken = SPLIT_PROGRAMS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    let mut programs: Vec<(String, u64)> = taken.unwrap_or_default().into_iter().collect();
    programs.sort_by(|(left, many), (right, more)| more.cmp(many).then_with(|| left.cmp(right)));
    let split = per_frame(programs.iter().map(|(_, n)| n).sum());
    let kinds = programs.len();
    let mut busiest = String::new();
    for (rank, (program, n)) in programs
        .iter()
        .enumerate()
        .take_while(|(rank, _)| *rank < 16)
    {
        if rank > 0 {
            busiest.push_str(", ");
        }
        busiest.push_str(&format!("{program} {:.1}", per_frame(*n)));
    }
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {as_made:.1} executed \
         as the title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, \
         {screen:.1} by the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); \
         {split:.1} executed in two parts through our clamp pass ({kinds} programs), by program, most first: \
         {busiest}"
    );
    let [over, widest, program] = std::array::from_fn(|which| {
        crate::indirect::EXEMPT_ASKED[which].swap(0, Ordering::Relaxed)
    });
    let example = match over {
        0 => String::from("none"),
        _ => format!("{program:08x}"),
    };
    let over = per_frame(over);
    tracing::debug!(
        "  indirect records run unclamped yet asking over 65,535 groups along one axis (expected 0; such a \
         program belongs in indirect.rs OVER): {over:.1} per frame; widest x asked: {widest}; one program that \
         asked it: {example}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_subruns_groups_adjacent_stride_runs_and_splits_gaps() {
        let entries = [
            (1u32, 0u64),
            (1, 16),
            (1, 32),
            (1, 128),
            (1, 144),
            (2, 160),
            (2, 176),
        ];
        let runs = contiguous_subruns(&entries, 16, |a, b| a == b);
        assert_eq!(runs, vec![(0, 3), (3, 2), (5, 2)]);
    }

    #[test]
    fn classify_flush_picks_fast_a_fast_b_and_direct_boundaries() {
        assert_eq!(classify_flush(true, 1, 16), FlushStrategy::Single);
        assert_eq!(
            classify_flush(true, 12, 16),
            FlushStrategy::FastPathAContiguous(12)
        );
        assert_eq!(
            classify_flush(false, 5, 16),
            FlushStrategy::ScatteredDirect(5)
        );
        assert_eq!(
            classify_flush(false, 6, 16),
            FlushStrategy::FastPathBGather(6)
        );
        assert_eq!(
            classify_flush(false, 256, 32),
            FlushStrategy::FastPathBGather(256)
        );
        // Stride > MAX_GATHER_STRIDE stays direct without gather copy.
        assert_eq!(
            classify_flush(false, 20, 128),
            FlushStrategy::ScatteredDirect(20)
        );
    }

    #[test]
    fn draw_state_epoch_tracks_real_mutations_and_ignores_noops() {
        let mut st = Box::<State>::default();
        let e0 = st.state_epoch;
        st.set_constants(false, 0, &[1, 2, 3], 0);
        let e1 = st.state_epoch;
        assert_ne!(e1, e0);
        // Identical root constant write is a no-op -> keeps same epoch for coalescing.
        st.set_constants(false, 0, &[1, 2, 3], 0);
        assert_eq!(st.state_epoch, e1);
        // Changing one dword bumps epoch.
        st.set_constants(false, 0, &[9], 1);
        let e2 = st.state_epoch;
        assert_ne!(e2, e1);

        // Identical root view write is a no-op; different address bumps epoch.
        st.set_view(false, 1, 0x1000, 64);
        let e3 = st.state_epoch;
        assert_ne!(e3, e2);
        st.set_view(false, 1, 0x1000, 64);
        assert_eq!(st.state_epoch, e3);
        st.set_view(false, 1, 0x2000, 64);
        assert_ne!(st.state_epoch, e3);
    }
}
