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
use crate::native_desc::telemetry::ShardedCounters;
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

// One sharded increment per eligible call, including the disabled control.
static MESH_BASELINE: ShardedCounters<3> = ShardedCounters::new();
const BYPASSED: usize = 0;
const SELECTED: usize = 1;
const FAILED: usize = 2;

fn mesh_baseline_setting(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some(s) if s == "0" || s.eq_ignore_ascii_case("off"))
}

#[inline]
fn mesh_baseline_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_MESH_INDIRECT_BASELINE");
        mesh_baseline_setting(raw.as_deref().ok())
    })
}

#[inline]
fn single_mesh_candidate(
    max: u32,
    count: Option<u64>,
    fast: bool,
    coalesce: bool,
    pending: bool,
    masked: bool,
    special: bool,
) -> bool {
    max == 1 && count.is_none() && fast && !coalesce && !pending && !masked && !special
}

#[inline]
fn has_scalar_root(roots: impl IntoIterator<Item = pegasus_shader::emit::PromotedKind>) -> bool {
    roots
        .into_iter()
        .any(|kind| kind == pegasus_shader::emit::PromotedKind::Cbv)
}

#[inline]
fn mesh_companion(host: &HostPipeline) -> Option<&HostPipeline> {
    let base = host.baseline_fallback()?;
    // Use only the published pair with the same input feed. Compact tables
    // alongside a scalar root are fine. Table-only and raw SRV plans stay promoted.
    if !base.mesh || base.compute || base.has_promoted || base.slots != host.slots {
        return None;
    }
    if host.stages.iter().any(|s| s.masked) || base.stages.iter().any(|s| s.masked) {
        return None;
    }
    has_scalar_root(
        host.stages
            .iter()
            .flat_map(|s| s.promoted_cbvs.iter().map(|(binding, _)| binding.kind)),
    )
    .then_some(base)
}

// Preparation binds and retains the complete PSO/root pair. No draw has
// been emitted on failure, so the ordinary primary path can still run.
#[inline]
fn prepare_mesh_pair<'a, T>(
    primary: &'a T,
    companion: &'a T,
    enabled: bool,
    stats: &ShardedCounters<3>,
    mut prepare: impl FnMut(&'a T) -> bool,
) -> bool {
    if !enabled {
        stats.add(BYPASSED, 1);
    } else if prepare(companion) {
        stats.add(SELECTED, 1);
        return true;
    } else {
        stats.add(FAILED, 1);
    }
    prepare(primary)
}

#[inline]
fn indirect_diagnostics_active() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::passrec::is_recording()
        || crate::capture::bytes_wanted().is_some()
        || crate::capture::listed(crate::queue::presented().saturating_add(1))
    {
        return true;
    }
    crate::diag_snapshot::is_recording()
}

/// Reports mesh preparation totals independently of optional legacy batching.
pub(crate) fn report_coalesce_line(frame_count: f64) {
    if frame_count <= 0.0 {
        return;
    }
    if !crate::perf_flags::opt_indirect_coalesce() {
        if crate::perf_flags::opt_fast_indirect() {
            let [bypassed, selected, failed] = MESH_BASELINE.snapshot();
            tracing::info!(
                "mesh indirect baseline totals enabled={} eligible={} selected={selected} failed={failed}",
                mesh_baseline_enabled(),
                bypassed + selected + failed,
            );
        }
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

/// Inline 8-slot device-lifetime command signature cache stored directly on [`State`],
/// avoiding per-call TLS `RefCell` borrows, linear scans, and COM `AddRef`/`Release` pairs.
pub(super) struct CmdSigCache<T = ID3D12CommandSignature> {
    slots: [Option<(u32, u32, T)>; 8],
    next_evict: u8,
}

impl<T> Default for CmdSigCache<T> {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            next_evict: 0,
        }
    }
}

impl<T> CmdSigCache<T> {
    #[inline]
    pub(super) fn get(&self, kind: u32, stride: u32) -> Option<&T> {
        for entry in self.slots.iter().flatten() {
            if entry.0 == kind && entry.1 == stride {
                return Some(&entry.2);
            }
        }
        None
    }

    #[inline]
    pub(super) fn ensure(
        &mut self,
        kind: u32,
        stride: u32,
        make: impl FnOnce() -> Option<T>,
    ) -> bool {
        self.get_or_insert_with(kind, stride, make).is_some()
    }

    #[inline]
    pub(super) fn get_or_insert_with(
        &mut self,
        kind: u32,
        stride: u32,
        make: impl FnOnce() -> Option<T>,
    ) -> Option<&T> {
        for i in 0..self.slots.len() {
            if let Some((k, s, _)) = &self.slots[i]
                && *k == kind
                && *s == stride
            {
                return self.slots[i].as_ref().map(|e| &e.2);
            }
        }
        let fresh = make()?;
        for i in 0..self.slots.len() {
            if self.slots[i].is_none() {
                self.slots[i] = Some((kind, stride, fresh));
                return self.slots[i].as_ref().map(|e| &e.2);
            }
        }
        let victim = usize::from(self.next_evict) % self.slots.len();
        self.next_evict = self.next_evict.wrapping_add(1);
        self.slots[victim] = Some((kind, stride, fresh));
        self.slots[victim].as_ref().map(|e| &e.2)
    }
}

/// Complete epoch validation stamp for zero-rebind consecutive `ExecuteIndirect` fast-path
/// (`PEGASUS_FAST_INDIRECT=1`). Any mutation to title state, list resets, refreshes, texture
/// uses/writes, staged descriptor moves, title descriptor/buffer mappings, frame index,
/// buffer-object write locks, barriers/fences, pipeline, or feed kind invalidates the stamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FastIndirectBindStamp {
    pub(super) list_id: u64,
    pub(super) state_epoch: u64,
    pub(super) cuts: u64,
    pub(super) refresh_epoch: u64,
    pub(super) tex_write_turns: u64,
    pub(super) tex_use_key: (u64, u64),
    pub(super) stage_moves: u64,
    pub(super) changes_told: u64,
    pub(super) frame_index: u64,
    pub(super) bufobj_lock_epoch: u64,
    pub(super) fence_epoch: u64,
    pub(super) pipeline: usize,
    pub(super) dispatch: bool,
    pub(super) feed_kind: u8,
}

impl FastIndirectBindStamp {
    #[inline]
    fn capture(
        state: &State,
        list: &HostList,
        pipeline: usize,
        dispatch: bool,
        feed_kind: u8,
    ) -> Self {
        let (list_id, refresh_epoch) = list.refresh_epoch_key();
        Self {
            list_id,
            state_epoch: state.state_epoch,
            cuts: state.cuts,
            refresh_epoch,
            tex_write_turns: list.texture_write_turns(),
            tex_use_key: list.texture_use_key(),
            stage_moves: crate::descriptor::stage::move_count(),
            changes_told: crate::descriptor::stage::changes_told(),
            frame_index: crate::frame::frame_index(),
            bufobj_lock_epoch: crate::bufobj::lock_epoch(),
            fence_epoch: list.indirect_fence_epoch(),
            pipeline,
            dispatch,
            feed_kind,
        }
    }
}

/// Zero-refcount borrow of a fed-heap `ID3D12Resource`, falling back to an owned clone
/// only for non-fed shadow buffers (and still avoiding cross-thread `Arc<Shadow>` clones).
enum IndirectBufRef {
    Static(&'static ID3D12Resource),
    Owned(ID3D12Resource),
}

impl IndirectBufRef {
    #[inline]
    fn as_res(&self) -> &ID3D12Resource {
        match self {
            Self::Static(r) => r,
            Self::Owned(r) => r,
        }
    }
}

struct ResolvedIndirectBuf {
    buf: IndirectBufRef,
    offset: u64,
    #[cfg(feature = "diagnostics")]
    copy_id: u64,
    #[cfg(feature = "diagnostics")]
    copy_placement: &'static str,
}

#[inline]
fn resolve_indirect_buf(
    finds: &mut super::copies::FindAnswers,
    list: &HostList,
    address: u64,
    span: u64,
) -> Option<ResolvedIndirectBuf> {
    let ask = crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, span);
    if let Some(fed_copy) = crate::heapfeed::copy_holding(address, span) {
        let offset = fed_copy.offset(address);
        fed_copy.refresh(list, address, span, ask);
        return Some(ResolvedIndirectBuf {
            buf: IndirectBufRef::Static(&fed_copy.buffer),
            offset,
            #[cfg(feature = "diagnostics")]
            copy_id: fed_copy.id(),
            #[cfg(feature = "diagnostics")]
            copy_placement: fed_copy.placement(),
        });
    }
    let copy = finds.find_ref(address, span, Seeker::Indirect)?;
    let offset = copy.offset(address);
    copy.refresh(list, address, span, ask);
    Some(ResolvedIndirectBuf {
        buf: IndirectBufRef::Owned(copy.buffer.clone()),
        offset,
        #[cfg(feature = "diagnostics")]
        copy_id: copy.id(),
        #[cfg(feature = "diagnostics")]
        copy_placement: copy.placement(),
    })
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
        list.d3d_list_direct()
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
        list.d3d_list_direct()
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

#[inline]
const fn requires_indirect_rebind(promoted: bool, compute_baseline: bool) -> bool {
    promoted || compute_baseline
}

/// Pure decision helper returning `true` when a fast-indirect compute call must
/// bypass speculative `can_continue` coalescing and `last_fast_indirect` stamping.
#[inline]
pub(super) const fn is_special_compute_fast(
    fg_hook_swapped: bool,
    dispatch: bool,
    has_shadow_atlas_hook: bool,
    has_rr_hook: bool,
    has_rt_plugin_hook: bool,
    has_solarius_hook: bool,
) -> bool {
    fg_hook_swapped
        || (dispatch
            && (has_shadow_atlas_hook || has_rr_hook || has_rt_plugin_hook || has_solarius_hook))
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
        self.last_fast_indirect = None;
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

    /// Flushes `pending_indirect` (if any) and, unless both the buffered `mega_collector` AND
    /// the incoming graphics draw are strictly opaque reorderable with no open occlusion queries
    /// on the same host list, flushes `mega_collector` as `FlushReason::IneligibleDraw`.
    ///
    /// Preserves exact rendering order for every translucent, blended, stencil-writing,
    /// depth-biased, depth-read-only, UAV-writing, queried, or compute call while allowing
    /// interleaved opaque `DispatchMesh` + opaque `ExecuteIndirect` draws inside the same depth
    /// prepass / GBuffer pass to keep accumulating into larger `MegaIndirect` batches.
    #[inline]
    pub(super) fn flush_before_ineligible_draw(
        &mut self,
        list: &HostList,
        incoming_opaque_reorderable: bool,
    ) {
        self.last_indirect = None;
        self.last_fast_indirect = None;
        let can_keep_mega = incoming_opaque_reorderable
            && self.mega_collector.is_strictly_opaque_only()
            && self.mega_collector.list_id() == list.id()
            && !list.queries().any_open();
        if !can_keep_mega {
            self.flush_pending_with(
                list,
                crate::omnissiah_mega_indirect::FlushReason::IneligibleDraw,
            );
            return;
        }
        if let Some(p) = self.pending_indirect.take() {
            self.emit_pending_indirect(list, p);
        }
        // Sync any deferred `OMSetStencilRef` onto `list` before the bypassed opaque draw runs
        // (e.g. stencil-test read without stencil-write). Leave `has_pending_indirect` true so
        // any later barrier, split, or close still flushes `mega_collector`.
        if let Some(wanted) = self.fixed.stencil()
            && self.host_stencil != Some(wanted)
        {
            super::fixed::stencil_ref(list, wanted);
            self.host_stencil = Some(wanted);
        }
        crate::omnissiah_mega_indirect::note_noop_flush_elided();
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
        if crate::sentinel::is_enabled() {
            crate::sentinel::note_indirect_exec();
            if let Some(h) = crate::pipeline::host_pipeline(pipeline) {
                let hash = h.stages.last().map(|s| s.shader.hash.as_str());
                if dispatch {
                    if let Some(ch) = hash {
                        crate::sentinel::note_compute_shader(ch);
                    }
                } else {
                    crate::sentinel::note_graphics_draw(hash);
                }
            }
        }

        // Mega capture or an ordered flush below can drain a previous batch.
        // Keep such transitions on their original preparation path.
        let mesh_pending = class == Some(Indirect::Mesh)
            && (self.pending_indirect.is_some() || !self.mega_collector.is_empty());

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
                per_vertex: may_halve && host.has_per_vertex_inputs,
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

        let fast_indirect = crate::perf_flags::opt_fast_indirect();
        let indirect_coalesce = crate::perf_flags::opt_indirect_coalesce();
        if indirect_coalesce {
            COALESCE_STATS[STAT_TOTAL_INDIRECT].fetch_add(1, Ordering::Relaxed);
        }

        let feed_kind: u8 = match class {
            Some(Indirect::Dispatch) => 0,
            Some(Indirect::Plain) => 1,
            Some(Indirect::Indexed) => 2,
            Some(Indirect::Mesh) => 3,
            None => u8::MAX,
        };

        // Pass 22B fast same-state `ExecuteIndirect` path (`PEGASUS_FAST_INDIRECT=1`):
        // When pipeline, roots, heaps, targets, fixed state, inputs, refresh/write epochs,
        // descriptor moves, buffer-object locks, and barrier/fence epochs are 100% unchanged
        // from the immediately preceding eligible indirect call, emit directly with zero
        // re-bind, zero `Arc<Shadow>` clone, zero COM `AddRef`/`Release`, and lock-free `keep`.
        if fast_indirect
            && !indirect_coalesce
            && feed_kind != u8::MAX
            && self.pending_indirect.is_none()
            && self.mega_collector.is_empty()
            && let Some(prev) = self.last_fast_indirect
            && prev.list_id == list.id()
            && prev.state_epoch == self.state_epoch
            && prev.pipeline == self.pipeline
            && prev.dispatch == dispatch
            && prev.feed_kind == feed_kind
            && prev.cuts == self.cuts
            && !list.has_plane_pass_state_left()
            && !crate::diag_snapshot::is_recording()
            && prev
                == FastIndirectBindStamp::capture(self, list, self.pipeline, dispatch, feed_kind)
        {
            let span = u64::from(stride) * u64::from(max.max(1));
            let Some(resolved) = resolve_indirect_buf(&mut self.finds, list, first_record, span)
            else {
                self.last_fast_indirect = None;
                #[cfg(feature = "diagnostics")]
                crate::pipeline::note_why(format!(
                    "indirect kind {kind}: arguments outside title buffers"
                ));
                return false;
            };
            let counter_resolved = match count {
                None => None,
                Some(count_at) => {
                    let Some(c) = resolve_indirect_buf(&mut self.finds, list, count_at, 4) else {
                        self.last_fast_indirect = None;
                        #[cfg(feature = "diagnostics")]
                        crate::pipeline::note_why(format!(
                            "indirect kind {kind}: count outside title buffers"
                        ));
                        return false;
                    };
                    Some(c)
                }
            };
            if !self
                .indirect_sigs
                .ensure(kind, stride, || command_signature(kind, stride))
            {
                self.last_fast_indirect = None;
                return false;
            }
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indirect"));
            let sig = self
                .indirect_sigs
                .get(kind, stride)
                .expect("command signature ensured above");
            let cnt_buf = counter_resolved.as_ref().map(|c| c.buf.as_res());
            let cnt_off = counter_resolved.as_ref().map_or(0, |c| c.offset);
            emit_execute_indirect(
                list,
                dispatch,
                sig,
                max,
                resolved.buf.as_res(),
                resolved.offset,
                cnt_buf,
                cnt_off,
            );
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
                    && !list.has_plane_pass_state_left()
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
                && !list.has_plane_pass_state_left()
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

        let refuse = |_why: std::fmt::Arguments| {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(format!("indirect kind {kind}: {_why}"));
            false
        };
        let host_opt = crate::pipeline::host_pipeline(pipeline);

        // Starting a new state / incompatible indirect call: flush any prior batch first
        // while the previous D3D12 state is still bound on `list`. Interleaved strictly-opaque
        // graphics `ExecuteIndirect` calls (depth-write, no blend, no stencil-write, no UAV-write)
        // keep a pure-opaque `mega_collector` open across the same depth/GBuffer render pass.
        if indirect_coalesce
            && self
                .last_indirect
                .is_some_and(|prev| prev.state_epoch != self.state_epoch)
        {
            COALESCE_STATS[STAT_EPOCH_BREAKS].fetch_add(1, Ordering::Relaxed);
        }
        if dispatch {
            if indirect_coalesce
                || self.pending_indirect.is_some()
                || !self.mega_collector.is_empty()
            {
                self.flush_pending_with(
                    list,
                    crate::omnissiah_mega_indirect::FlushReason::ComputeDispatch,
                );
            }
        } else if indirect_coalesce
            || self.pending_indirect.is_some()
            || !self.mega_collector.is_empty()
        {
            let incoming_opaque =
                host_opt.is_some_and(|h| !h.compute && h.is_strictly_opaque_reorderable());
            self.flush_before_ineligible_draw(list, incoming_opaque);
        }

        let Some(mut host) = host_opt else {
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
            per_vertex: may_halve
                && if fast_indirect {
                    host.has_per_vertex_inputs
                } else {
                    host.inputs.iter().any(|input| !input.per_instance)
                },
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
            && (!fast_indirect || host.has_rt_plugin_hook)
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
        let resolved_records = if fast_indirect {
            let Some(r) = resolve_indirect_buf(&mut self.finds, list, first_record, span) else {
                return refuse(format_args!("arguments outside title buffers"));
            };
            r
        } else {
            let Some(records) = self.finds.find(first_record, span, Seeker::Indirect) else {
                return refuse(format_args!("arguments outside title buffers"));
            };
            let offset = records.offset(first_record);
            records.refresh(
                list,
                first_record,
                span,
                crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, span),
            );
            ResolvedIndirectBuf {
                buf: IndirectBufRef::Owned(records.buffer.clone()),
                offset,
                #[cfg(feature = "diagnostics")]
                copy_id: records.id(),
                #[cfg(feature = "diagnostics")]
                copy_placement: records.placement(),
            }
        };
        let resolved_counter = match count {
            None => None,
            Some(count_at) => {
                if fast_indirect {
                    let Some(c) = resolve_indirect_buf(&mut self.finds, list, count_at, 4) else {
                        return refuse(format_args!("count outside title buffers"));
                    };
                    Some(c)
                } else {
                    let Some(holder) = self.finds.find(count_at, 4, Seeker::Indirect) else {
                        return refuse(format_args!("count outside title buffers"));
                    };
                    let offset = holder.offset(count_at);
                    holder.refresh(
                        list,
                        count_at,
                        4,
                        crate::askwhy::Ask::sized(crate::askwhy::Who::Indirect, 4),
                    );
                    Some(ResolvedIndirectBuf {
                        buf: IndirectBufRef::Owned(holder.buffer.clone()),
                        offset,
                        #[cfg(feature = "diagnostics")]
                        copy_id: holder.id(),
                        #[cfg(feature = "diagnostics")]
                        copy_placement: holder.placement(),
                    })
                }
            }
        };
        let owned_sig = if fast_indirect {
            if !self
                .indirect_sigs
                .ensure(kind, stride, || command_signature(kind, stride))
            {
                return refuse(format_args!("no host signature"));
            }
            None
        } else {
            let Some(sig) = command_signature(kind, stride) else {
                return refuse(format_args!("no host signature"));
            };
            Some(sig)
        };
        let offset = resolved_records.offset;
        // One dispatch by a program that takes its first group's number:
        // executed as made when its count is known to stay inside the
        // host's limit (`crate::indirect::bounded`), else in parts.
        let based = match dispatch && max == 1 && count.is_none() {
            true => {
                if fast_indirect {
                    host.compute_group_base
                } else {
                    group_base(host)
                }
            }
            false => None,
        };
        let wide_1d = crate::agility12::wide_1d_dispatch_on();
        let as_made_by = if fast_indirect {
            based.and(host.indirect_count_bound)
        } else {
            based
                .and(host.stages.first())
                .and_then(|first| crate::indirect::bounded(first.shader.hash.as_str()))
        };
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
        let (buffer, at) = match parts {
            Some(_) => {
                match crate::indirect::bound_split(list, (resolved_records.buf.as_res(), offset)) {
                    Some((buf, off)) => (IndirectBufRef::Owned(buf), off),
                    None => {
                        return refuse(format_args!(
                            "not bounded (no clamp, or arguments not 4-byte aligned)"
                        ));
                    }
                }
            }
            None => (resolved_records.buf, offset),
        };
        #[cfg(feature = "diagnostics")]
        note_based(as_made_by, parts.is_some().then_some(host));
        #[cfg(feature = "diagnostics")]
        let probed = as_made_by.is_some() && {
            let tag = host
                .stages
                .first()
                .and_then(|stage| u32::from_str_radix(stage.shader.hash.get(..8)?, 16).ok());
            crate::indirect::record_check(list, (buffer.as_res(), at), tag.unwrap_or(u32::MAX))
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
        if let Some(hash) = program
            && (!fast_indirect || host.has_rr_hook)
        {
            crate::rr::before_compute(list, self, hash);
        }
        let prepared = match class {
            Some(Indirect::Plain) => self.prepare_with(list, host, Feed::Vertices),
            Some(Indirect::Indexed) => self.prepare_with(list, host, Feed::Indexed),
            Some(Indirect::Mesh) => {
                // Any title mask goes through normal quad resolution, including
                // masks with no available variant. Keep `host` primary for both
                // continuation guards even when the companion is bound.
                if host.has_promoted
                    && single_mesh_candidate(
                        max,
                        count,
                        fast_indirect,
                        indirect_coalesce,
                        mesh_pending,
                        self.quad.mask.is_some(),
                        fg_hook_swapped || parts.is_some() || probed,
                    )
                    && !list.has_pending_indirect()
                    && !list.has_pending_blas()
                    && !list.has_plane_pass_state_left()
                    && !list.queries().any_open()
                    && !crate::host::dred_on()
                    && !indirect_diagnostics_active()
                    && let Some(base) = mesh_companion(host)
                {
                    prepare_mesh_pair(host, base, mesh_baseline_enabled(), &MESH_BASELINE, |p| {
                        self.prepare_with(list, p, Feed::Mesh)
                    })
                } else {
                    self.prepare_with(list, host, Feed::Mesh)
                }
            }
            Some(Indirect::Dispatch) => self.bind(list, host, true),
            None => false,
        };
        if !prepared {
            self.last_fast_indirect = None;
            return refuse(format_args!("prepare failed"));
        }
        if let Some(hash) = program {
            if !fast_indirect || host.has_rr_hook {
                crate::rr::note_raytrace_vbuffer(self, host, hash);
            }
            if !fast_indirect || host.has_shadow_atlas_hook {
                if crate::shadow_atlas::bypass_denoise_for_rr(list, self, hash) {
                    self.last_fast_indirect = None;
                    return true;
                }
                crate::shadow_atlas::restore_before_trace(list, self, hash);
            }
            if (!fast_indirect || host.has_solarius_hook) && crate::rt::solarius::is_active() {
                match crate::rt::solarius_abi::classify_hook_hash(hash) {
                    crate::rt::solarius_abi::SolariusHookKind::CaptureLightsAndSky
                    | crate::rt::solarius_abi::SolariusHookKind::CaptureHitRecords => {
                        crate::rt::solarius::on_capture_compute(list, self, host, hash);
                    }
                    crate::rt::solarius_abi::SolariusHookKind::TemporalResolve => {
                        crate::rt::solarius::on_pre_dispatch_temporal_resolve(
                            list, self, host, hash,
                        );
                    }
                    crate::rt::solarius_abi::SolariusHookKind::None => {}
                }
            }
        }

        // Eligible for zero-overhead speculative same-state continuation on call #2+?
        // Call #1 emits immediately with zero COM clones or deferred flushes; only if
        // call #2 arrives at identical `(list_id, state_epoch, fence_epoch, kind, stride)`
        // does `PendingIndirect` activate for zero-rebind Fast-path A/B coalescing.
        let special_compute = if fast_indirect {
            is_special_compute_fast(
                fg_hook_swapped,
                dispatch,
                host.has_shadow_atlas_hook,
                host.has_rr_hook,
                host.has_rt_plugin_hook,
                host.has_solarius_hook,
            )
        } else {
            fg_hook_swapped
                || program.is_some_and(|h| {
                    crate::shadow_atlas::touches_shader(h)
                        || crate::rr::touches_shader(h)
                        || crate::rt::solarius_abi::is_solarius_hooked_hash(h)
                        || (pegasus_framegraph::has_hooks()
                            && crate::omnissiah_rt_plugins::touches_shader(h))
                })
        };
        let diag_active = indirect_diagnostics_active();
        // Cost selection changes the PSO, never the original continuation policy.
        let must_rebind = requires_indirect_rebind(host.has_promoted, host.cost_compute_baseline);
        let can_continue = indirect_coalesce
            && !diag_active
            && !must_rebind
            && max == 1
            && count.is_none()
            && parts.is_none()
            && !probed
            && !special_compute
            && !list.queries().any_open()
            && !crate::host::dred_on();

        if must_rebind {
            self.last_indirect = None;
            self.last_fast_indirect = None;
        }

        if can_continue {
            let sig_ref = match &owned_sig {
                Some(sig) => sig,
                None => self
                    .indirect_sigs
                    .get(kind, stride)
                    .expect("command signature ensured above"),
            };
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indirect"));
            emit_execute_indirect(list, dispatch, sig_ref, 1, buffer.as_res(), at, None, 0);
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
            let copy_id = resolved_records.copy_id;
            let copy_placement = resolved_records.copy_placement;
            let bytes = || {
                let host_read = match in_parts {
                    true => Err(String::from(
                        "clamped into the scratch buffer in parts: not read",
                    )),
                    false => Ok((
                        buffer.as_res().clone(),
                        at,
                        format!("copy {copy_id} {copy_placement}"),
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
                            list.d3d_list_direct().SetComputeRoot32BitConstant(
                                *root,
                                first_group,
                                *word,
                            );
                        }
                    }
                    let record = at + u64::from(part) * crate::indirect::PART_BYTES;
                    emit_execute_indirect(
                        list,
                        true,
                        part_signature,
                        1,
                        buffer.as_res(),
                        record,
                        None,
                        0,
                    );
                }
                if !list
                    .coalesce
                    .push_root_constant(list, true, *root, 0, *word)
                {
                    // SAFETY: open list with bound state.
                    unsafe {
                        list.d3d_list_direct()
                            .SetComputeRoot32BitConstant(*root, 0, *word)
                    };
                }
                self.on_list.forget(true, *root);
            }
            None => {
                let sig_ref = match &owned_sig {
                    Some(sig) => sig,
                    None => self
                        .indirect_sigs
                        .get(kind, stride)
                        .expect("command signature ensured above"),
                };
                let count_buffer = resolved_counter.as_ref().map(|c| c.buf.as_res());
                let count_offset = resolved_counter.as_ref().map_or(0, |c| c.offset);
                emit_execute_indirect(
                    list,
                    dispatch,
                    sig_ref,
                    max,
                    buffer.as_res(),
                    at,
                    count_buffer,
                    count_offset,
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        Self::recorded(list, &mut watched);
        if let Some(hash) = program {
            if !fast_indirect || host.has_shadow_atlas_hook {
                crate::shadow_atlas::unpack_after_denoise(list, self, hash);
            }
            if !fast_indirect || host.has_rr_hook {
                crate::rr::after_compute(list, self, hash);
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let read = match parts {
                Some(_) => None,
                None => Some((first_record, span)),
            };
            self.settle(list, watched, Some(read));
        }

        // Record full-epoch stamp for Pass 22B zero-rebind fast path on the next matching call.
        // Never stamp a compute pipeline that may require multi-part 1D splitting when `!wide_1d`.
        let may_split_single = dispatch
            && !wide_1d
            && host.compute_group_base.is_some()
            && host.indirect_count_bound.is_none();
        if fast_indirect
            && !indirect_coalesce
            && feed_kind != u8::MAX
            && !diag_active
            && !must_rebind
            && parts.is_none()
            && !may_split_single
            && !probed
            && !special_compute
            && !list.queries().any_open()
            && !crate::host::dred_on()
        {
            self.last_fast_indirect = Some(FastIndirectBindStamp::capture(
                self,
                list,
                self.pipeline,
                dispatch,
                feed_kind,
            ));
        } else {
            self.last_fast_indirect = None;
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
        host.note_cost_dispatch(true);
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
    fn d47_compute_cost_baseline_requires_the_original_indirect_rebind() {
        assert!(!requires_indirect_rebind(false, false));
        assert!(requires_indirect_rebind(true, false));
        assert!(requires_indirect_rebind(false, true));
    }

    #[test]
    fn single_mesh_baseline_is_on_by_default_with_explicit_opt_out() {
        assert!(mesh_baseline_setting(None));
        assert!(mesh_baseline_setting(Some("1")));
        assert!(!mesh_baseline_setting(Some("0")));
        assert!(!mesh_baseline_setting(Some(" OFF ")));
    }

    #[test]
    fn single_mesh_baseline_excludes_counted_batched_and_special_work() {
        let eligible = single_mesh_candidate;
        assert!(eligible(1, None, true, false, false, false, false));
        for max in [0, 2, u32::MAX] {
            assert!(!eligible(max, None, true, false, false, false, false));
        }
        assert!(!eligible(1, Some(0), true, false, false, false, false));
        assert!(!eligible(1, None, false, false, false, false, false));
        assert!(!eligible(1, None, true, true, false, false, false));
        assert!(!eligible(1, None, true, false, true, false, false));
        assert!(!eligible(1, None, true, false, false, true, false));
        assert!(!eligible(1, None, true, false, false, false, true));
    }

    #[test]
    fn single_mesh_baseline_requires_scalar_cbv_among_promoted_roots() {
        use pegasus_shader::emit::PromotedKind::{Cbv, RawCbvSrv, Srv};
        assert!(!has_scalar_root([]));
        assert!(!has_scalar_root([RawCbvSrv]));
        assert!(!has_scalar_root([Srv, RawCbvSrv]));
        assert!(has_scalar_root([Cbv]));
        assert!(has_scalar_root([RawCbvSrv, Cbv]));
    }

    #[test]
    fn single_mesh_baseline_retries_primary_only_on_failure_and_counts_outcomes() {
        let stats = ShardedCounters::new();
        let mut attempts = Vec::new();
        for (enabled, succeeds) in [(false, true), (true, true), (true, false)] {
            let prepared = prepare_mesh_pair(&0, &1, enabled, &stats, |&choice| {
                attempts.push(choice);
                choice == 0 || succeeds
            });
            assert!(prepared);
        }
        assert_eq!(attempts, [0, 1, 1, 0]);
        assert_eq!(stats.snapshot(), [1, 1, 1]);
        assert!(!prepare_mesh_pair(&0, &1, true, &stats, |_| false));
        assert_eq!(stats.snapshot(), [1, 1, 2]);
    }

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

    #[test]
    fn cmd_sig_cache_hits_without_rebuilding_and_evicts_round_robin() {
        let mut cache: CmdSigCache<u64> = CmdSigCache::default();
        let builds = std::cell::Cell::new(0u32);
        let fetch = |cache: &mut CmdSigCache<u64>, kind: u32, stride: u32| -> u64 {
            *cache
                .get_or_insert_with(kind, stride, || {
                    builds.set(builds.get() + 1);
                    Some(((u64::from(kind)) << 32) | u64::from(stride))
                })
                .unwrap()
        };

        // Fill all 8 slots.
        assert_eq!(fetch(&mut cache, 0, 16), 16);
        assert_eq!(fetch(&mut cache, 1, 20), (1 << 32) | 20);
        assert_eq!(fetch(&mut cache, 2, 12), (2 << 32) | 12);
        assert_eq!(fetch(&mut cache, 10, 12), (10 << 32) | 12);
        assert_eq!(fetch(&mut cache, 0, 24), 24);
        assert_eq!(fetch(&mut cache, 1, 28), (1 << 32) | 28);
        assert_eq!(fetch(&mut cache, 2, 16), (2 << 32) | 16);
        assert_eq!(fetch(&mut cache, 10, 24), (10 << 32) | 24);
        assert_eq!(builds.get(), 8);

        // Repeat hits never invoke builder.
        for _ in 0..16 {
            assert_eq!(fetch(&mut cache, 1, 20), (1 << 32) | 20);
            assert_eq!(fetch(&mut cache, 2, 12), (2 << 32) | 12);
            assert_eq!(cache.get(0, 16), Some(&16));
        }
        assert_eq!(builds.get(), 8);

        // 9th distinct signature evicts slot 0 and caches cleanly.
        assert_eq!(fetch(&mut cache, 1, 32), (1 << 32) | 32);
        assert_eq!(builds.get(), 9);
        assert!(cache.get(0, 16).is_none());
        assert_eq!(cache.get(1, 32), Some(&((1 << 32) | 32)));
        assert_eq!(cache.get(1, 20), Some(&((1 << 32) | 20)));
    }

    #[test]
    fn fast_indirect_bind_stamp_invalidates_on_every_epoch_dimension() {
        let base = FastIndirectBindStamp {
            list_id: 10,
            state_epoch: 100,
            cuts: 1,
            refresh_epoch: 2,
            tex_write_turns: 3,
            tex_use_key: (10, 4),
            stage_moves: 5,
            changes_told: 6,
            frame_index: 7,
            bufobj_lock_epoch: 8,
            fence_epoch: 9,
            pipeline: 0xdead_beef,
            dispatch: false,
            feed_kind: 2,
        };
        let mut mutated = [base; 14];
        mutated[0].list_id += 1;
        mutated[1].state_epoch += 1;
        mutated[2].cuts += 1;
        mutated[3].refresh_epoch += 1;
        mutated[4].tex_write_turns += 1;
        mutated[5].tex_use_key.1 += 1;
        mutated[6].stage_moves += 1;
        mutated[7].changes_told += 1;
        mutated[8].frame_index += 1;
        mutated[9].bufobj_lock_epoch += 1;
        mutated[10].fence_epoch += 1;
        mutated[11].pipeline += 8;
        mutated[12].dispatch = true;
        mutated[13].feed_kind = 1;

        for (idx, m) in mutated.iter().enumerate() {
            assert_ne!(
                *m, base,
                "dimension {idx} must invalidate FastIndirectBindStamp"
            );
        }
    }

    #[test]
    fn solarius_hook_flag_disables_fast_indirect_coalescing() {
        assert!(!is_special_compute_fast(
            false, true, false, false, false, false
        ));
        assert!(is_special_compute_fast(
            false, true, false, false, false, true
        ));
        assert!(!is_special_compute_fast(
            false, false, false, false, false, true
        ));
        assert!(is_special_compute_fast(
            false, true, true, false, false, false
        ));
        assert!(is_special_compute_fast(
            false, true, false, true, false, false
        ));
        assert!(is_special_compute_fast(
            false, true, false, false, true, false
        ));
        assert!(is_special_compute_fast(
            true, false, false, false, false, false
        ));
    }
}
