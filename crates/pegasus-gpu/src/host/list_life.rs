//! A host list's life between recordings: opened on an allocator lease,
//! closed, emptied once its last submission has run, and given back.
//!
//! The list and its two side lists (its prelude and the list that runs
//! behind it) each hold an allocator lease in `HostList::leases`; a side
//! is opened on a fresh lease of this thread's and tells the lease when
//! it is closed.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_INDEX_BUFFER_VIEW, D3D12_VIEWPORT, ID3D12DescriptorHeap, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList9, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::core::Interface;

use super::clock::next_unique_id;
use super::{
    DIRTY_AWAY, DIRTY_BARRIER_BUFFERS, DIRTY_CARD_CONSTANTS, DIRTY_CARD_FILLS, DIRTY_CARD_READS,
    DIRTY_CONST_EPOCHS, DIRTY_ENTRIES, DIRTY_NAMED, DIRTY_NOTES, DIRTY_PENDING_TLAS_READS,
    DIRTY_PIPELINES, DIRTY_SCRATCH, DIRTY_TLAS_BUILDS, DIRTY_TWINS, HostList, LIST_SLOT,
    end_on_gpu_failure, give_chunks,
};

/// `mutex` locked, taken over if a panicking holder poisoned it.
fn seize<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl HostList {
    /// Whether this title list should capture commands into the Coalesce 2.0 micro-stream.
    #[inline]
    pub(crate) fn should_capture_stream(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let diag_timing = super::timing();
        #[cfg(not(feature = "diagnostics"))]
        let diag_timing = false;
        self.for_title
            && crate::perf_flags::opt_coalesce_lists()
            && crate::perf_flags::opt_coalesce_v2()
            && !crate::pix::capturing()
            && !crate::diag_snapshot::is_recording()
            && !diag_timing
            && !super::dred_on()
    }

    /// Ensures any buffered `Coalesce 2.0` micro-stream commands have been replayed
    /// directly onto the underlying D3D12 command list in exact program order.
    #[inline]
    pub(crate) fn materialize_stream(&self) {
        if self.coalesce.is_stream_capturing() && !self.coalesce.is_host_closed() {
            self.coalesce.materialize_into(self);
        }
    }

    /// Flushes any pending native zero-work barriers onto `self.list_v7` and immediately
    /// resets the zero-work global subsumption tracker. Must run strictly before any native
    /// D3D12 command that may execute GPU work.
    #[inline]
    pub(crate) fn invalidate_native_global_barrier(&self) {
        if self.native_barriers_active.load(Ordering::Acquire) {
            let mut batcher = seize(&self.native_barrier_batcher);
            batcher.on_gpu_work(|gs, bs, ts| {
                crate::barriers::record_all_raw(&self.list_v7, gs, bs, ts);
            });
            self.native_barriers_active.store(false, Ordering::Release);
        }
    }

    /// Flushes any pending native zero-work barriers onto `self.list_v7` without clearing
    /// subsumption state (used before `EndEvent`, `cardzones::close`, and `Close()` so
    /// trailing inter-list barriers are never lost).
    #[inline]
    pub(crate) fn flush_native_barriers_pending(&self) {
        if self.native_barriers_active.load(Ordering::Acquire) {
            let mut batcher = seize(&self.native_barrier_batcher);
            batcher.flush_pending(|gs, bs, ts| {
                crate::barriers::record_all_raw(&self.list_v7, gs, bs, ts);
            });
            self.native_barriers_active
                .store(batcher.has_active_state(), Ordering::Release);
        }
    }

    /// Discards any unsubmitted pending native barriers and resets subsumption state
    /// (used when discarding/resetting a list without executing it).
    #[inline]
    fn clear_native_barriers(&self) {
        if self.native_barriers_active.swap(false, Ordering::AcqRel) {
            seize(&self.native_barrier_batcher).clear();
        }
    }

    /// Invalidates all cached direct-mode hardware state on this list (`DirectStateTracker`).
    /// Fast path when already inactive is a single Acquire load (zero `LOCK` instructions).
    #[inline]
    pub(crate) fn invalidate_direct_state(&self) {
        if self.direct_state_active.load(Ordering::Acquire)
            && self.direct_state_active.swap(false, Ordering::AcqRel)
        {
            seize(&self.direct_state).invalidate_for_layer_injection();
        }
    }

    /// Synchronizes this list's inline [`crate::direct_native::DirectStateTracker`] from the
    /// exact hardware state left on `self.list` after `CmdStream::replay_onto` materializes.
    #[inline]
    pub(crate) fn sync_direct_state_from_replay(
        &self,
        snapshot: crate::direct_native::DirectStateTracker,
    ) {
        if self.for_title
            && crate::direct_native::active_for_direct_state()
            && snapshot.has_tracked_state()
        {
            *seize(&self.direct_state) = snapshot;
            self.direct_state_active.store(true, Ordering::Release);
        } else {
            self.invalidate_direct_state();
        }
    }

    /// Flushes this list's local Stage `43C` direct-recording & state-elision counters into
    /// process-wide telemetry once per recording lifecycle (zero per-draw cross-thread RMWs).
    #[inline]
    pub(crate) fn flush_direct_native_counters(&self) {
        let direct = self.direct_cmds_avoided.swap(0, Ordering::Relaxed);
        if direct != 0 {
            self.coalesce
                .had_direct_access
                .store(true, Ordering::Relaxed);
        }
        let avoided = self.coalesce.take_cutoff_commands() as u64;
        let elided = self.direct_state_elided_local.swap(0, Ordering::Relaxed);
        if crate::direct_native::enabled() {
            crate::direct_native::add_direct_accesses(direct);
            crate::direct_native::add_replay_cmds_avoided(avoided);
            crate::direct_native::add_direct_state_elided(elided);
        }
    }

    /// Total command count already recorded directly onto `self.list` (early materialized
    /// prefix + direct zero-replay commands) for accurate `Host::gather` merge budgets.
    #[inline]
    pub(crate) fn effective_materialized_cmds(&self) -> usize {
        crate::direct_native::effective_materialized_cmds_for(
            crate::direct_native::enabled(),
            self.coalesce.early_materialized_cmds(),
            self.direct_cmds_avoided.load(Ordering::Relaxed),
        )
        .max(
            self.coalesce
                .early_materialized_cmds()
                .saturating_add(self.coalesce.native_push_count()),
        )
    }

    /// Same submit-time population as the original direct_lists metric.
    /// A pre-replayed prefix qualifies even if it saved no replay.
    pub(crate) fn direct_submission(&self, deferred: bool) -> bool {
        self.records_for_title()
            && crate::direct_native::enabled()
            && !self.coalesce.is_stream_capturing()
            && (deferred
                || self.coalesce.early_materialized_cmds() > 0
                || self.coalesce.had_direct_access.load(Ordering::Relaxed)
                || self.direct_cmds_avoided.load(Ordering::Relaxed) > 0
                || self.coalesce.native_push_count() > 0)
    }

    /// Direct handle / setter accesses used to budget further coalescing.
    #[cfg(test)]
    #[inline]
    pub(crate) fn direct_cmds_avoided_count(&self) -> u64 {
        self.direct_cmds_avoided.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn direct_state_elided_count(&self) -> u64 {
        self.direct_state_elided_local.load(Ordering::Relaxed)
    }

    /// Returns the underlying `ID3D12GraphicsCommandList`, auto-materializing any
    /// captured micro-stream first and invalidating [`HostList::direct_state`] so any
    /// out-of-band layer injection (`Solarius`, `DLSS-RR`, `Sentinel`, `OMM`, `RT builds`,
    /// `WarpForge`, `hudless`, `overlay`, `card_constant_slot`, `diag_snapshot`, etc.)
    /// can never leave stale cached state behind.
    #[inline]
    pub(crate) fn d3d_list(&self) -> &ID3D12GraphicsCommandList {
        self.coalesce.expose_native_handle();
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        self.invalidate_direct_state();
        &self.list
    }

    /// Returns the underlying `ID3D12GraphicsCommandList7`, auto-materializing any
    /// captured micro-stream first and invalidating [`HostList::direct_state`].
    #[inline]
    pub(crate) fn d3d_list_v7(
        &self,
    ) -> &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7 {
        self.coalesce.expose_native_handle();
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        self.invalidate_direct_state();
        &self.list_v7
    }

    /// Increments the per-list direct command counter without an atomic RMW (`LOCK XADD`).
    /// D3D12 command lists are strictly single-threaded while open; `flush_direct_native_counters`
    /// only swaps to zero after recording completes on close/reset.
    #[inline]
    fn bump_direct_cmds_avoided(&self) {
        let n = self.direct_cmds_avoided.load(Ordering::Relaxed);
        self.direct_cmds_avoided
            .store(n.wrapping_add(1), Ordering::Relaxed);
    }

    /// Direct title command-list handle for commands that do NOT mutate tracked
    /// [`crate::direct_native::DirectStateTracker`] slots (draws, dispatches, root args,
    /// vertex buffers, render targets, standard clears/copies, standard `ExecuteIndirect`).
    #[inline]
    pub(crate) fn d3d_list_direct(&self) -> &ID3D12GraphicsCommandList {
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        if self.for_title && crate::direct_native::enabled() {
            self.bump_direct_cmds_avoided();
        }
        &self.list
    }

    /// Direct `ID3D12GraphicsCommandList7` handle for title commands that do NOT mutate
    /// tracked [`crate::direct_native::DirectStateTracker`] slots (`DispatchMesh`, `OMSetDepthBounds`).
    #[inline]
    pub(crate) fn d3d_list_v7_direct(
        &self,
    ) -> &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7 {
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        if self.for_title && crate::direct_native::enabled() {
            self.bump_direct_cmds_avoided();
        }
        &self.list_v7
    }

    /// Direct `SetDescriptorHeaps` with optional inline [`crate::direct_native::DirectStateTracker`] elision.
    pub(crate) fn direct_set_descriptor_heaps(&self, heaps: &[Option<ID3D12DescriptorHeap>]) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            let mut raw_pair = [0usize; 2];
            let mut count = 0u8;
            for h in heaps.iter().flatten() {
                if usize::from(count) < 2 {
                    raw_pair[usize::from(count)] = h.as_raw() as usize;
                }
                count = count.saturating_add(1);
            }
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_descriptor_heaps(count, raw_pair) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open list and live shader-visible descriptor heaps.
            unsafe { self.list.SetDescriptorHeaps(heaps) };
            return;
        }
        // SAFETY: open list and live shader-visible descriptor heaps.
        unsafe { self.d3d_list_direct().SetDescriptorHeaps(heaps) };
    }

    /// Direct `SetGraphicsRootSignature` / `SetComputeRootSignature` with optional inline state elision.
    pub(crate) fn direct_set_root_signature(&self, compute: bool, root: &ID3D12RootSignature) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            let raw = root.as_raw() as usize;
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_root_signature(compute, raw) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open list and live root signature.
            unsafe {
                if compute {
                    self.list.SetComputeRootSignature(root);
                } else {
                    self.list.SetGraphicsRootSignature(root);
                }
            }
            return;
        }
        let cmd = self.d3d_list_direct();
        // SAFETY: open list and live root signature.
        unsafe {
            if compute {
                cmd.SetComputeRootSignature(root);
            } else {
                cmd.SetGraphicsRootSignature(root);
            }
        }
    }

    /// Direct `SetPipelineState` with optional inline state elision.
    pub(crate) fn direct_set_pipeline_state(&self, pso: &ID3D12PipelineState) {
        self.direct_set_pipeline_state_guarded(pso, None);
    }

    /// Direct `SetPipelineState` with inline state elision and the one-shot NVIDIA
    /// 64-shard first-bind serialization guard (`bound_once`).
    pub(crate) fn direct_set_pipeline_state_guarded(
        &self,
        pso: &ID3D12PipelineState,
        bound_once: Option<&AtomicBool>,
    ) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            let raw = pso.as_raw() as usize;
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_pipeline_state(raw) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            crate::pipeline::host::guard_first_bind(pso, bound_once, || {
                // SAFETY: open list and live pipeline state.
                unsafe { self.list.SetPipelineState(pso) };
            });
            return;
        }
        let cmd = self.d3d_list_direct();
        crate::pipeline::host::guard_first_bind(pso, bound_once, || {
            // SAFETY: open list and live pipeline state.
            unsafe { cmd.SetPipelineState(pso) };
        });
    }

    /// Direct `ID3D12GraphicsCommandList9::RSSetDepthBias` for pipelines compiled with
    /// `D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS`.
    pub(crate) fn direct_set_depth_bias(&self, bias: f32, clamp: f32, slope: f32) {
        self.materialize_stream();
        self.invalidate_native_global_barrier();
        if self.for_title && crate::direct_native::enabled() {
            self.bump_direct_cmds_avoided();
        }
        if let Some(v9) = self.raw_d3d_list_v9() {
            // SAFETY: open graphics command list supporting ID3D12GraphicsCommandList9.
            unsafe { v9.RSSetDepthBias(bias, clamp, slope) };
        }
    }

    /// Direct `IASetPrimitiveTopology` with optional inline state elision.
    pub(crate) fn direct_set_topology(&self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_topology(topology.0) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open graphics list.
            unsafe { self.list.IASetPrimitiveTopology(topology) };
            return;
        }
        // SAFETY: open graphics list.
        unsafe { self.d3d_list_direct().IASetPrimitiveTopology(topology) };
    }

    /// Direct `OMSetStencilRef` with optional inline state elision.
    pub(crate) fn direct_set_stencil_ref(&self, reference: u32) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_stencil_ref(reference) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open graphics list.
            unsafe { self.list.OMSetStencilRef(reference) };
            return;
        }
        // SAFETY: open graphics list.
        unsafe { self.d3d_list_direct().OMSetStencilRef(reference) };
    }

    /// Direct `OMSetBlendFactor` with optional inline state elision (always passing non-null
    /// `[1.0; 4]` when `None` to avoid NVIDIA driver NULL dereference).
    pub(crate) fn direct_set_blend_factor(&self, factor: Option<&[f32; 4]>) {
        self.materialize_stream();
        let effective = factor.unwrap_or(&crate::direct_native::DEFAULT_BLEND_FACTOR);
        if self.for_title && crate::direct_native::active_for_direct_state() {
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_blend_factor(factor.copied()) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open graphics list; non-null 4-float slice.
            unsafe { self.list.OMSetBlendFactor(Some(effective)) };
            return;
        }
        // SAFETY: open graphics list; non-null 4-float slice.
        unsafe { self.d3d_list_direct().OMSetBlendFactor(Some(effective)) };
    }

    /// Direct `RSSetViewports` with optional inline state elision.
    pub(crate) fn direct_set_viewports(&self, vps: &[D3D12_VIEWPORT]) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_viewports(vps) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open graphics list.
            unsafe { self.list.RSSetViewports(vps) };
            return;
        }
        // SAFETY: open graphics list.
        unsafe { self.d3d_list_direct().RSSetViewports(vps) };
    }

    /// Direct `RSSetScissorRects` with optional inline state elision.
    pub(crate) fn direct_set_scissors(&self, rects: &[RECT]) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_scissors(rects) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open graphics list.
            unsafe { self.list.RSSetScissorRects(rects) };
            return;
        }
        // SAFETY: open graphics list.
        unsafe { self.d3d_list_direct().RSSetScissorRects(rects) };
    }

    /// Direct `IASetIndexBuffer` with optional inline state elision.
    pub(crate) fn direct_set_index_buffer(&self, view: Option<&D3D12_INDEX_BUFFER_VIEW>) {
        self.materialize_stream();
        if self.for_title && crate::direct_native::active_for_direct_state() {
            self.bump_direct_cmds_avoided();
            let mut tracker = seize(&self.direct_state);
            if tracker.try_elide_index_buffer(view) {
                self.direct_state_elided_local
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.direct_state_active.store(true, Ordering::Release);
            drop(tracker);
            self.invalidate_native_global_barrier();
            // SAFETY: open graphics list and live index buffer view.
            unsafe { self.list.IASetIndexBuffer(view.map(std::ptr::from_ref)) };
            return;
        }
        // SAFETY: open graphics list and live index buffer view.
        unsafe {
            self.d3d_list_direct()
                .IASetIndexBuffer(view.map(std::ptr::from_ref))
        };
    }

    /// Emits enhanced barriers onto `self.list_v7` on the native (non-stream-captured)
    /// recording path. When `PEGASUS_PRUNE_REDUNDANT_BARRIERS=1`, batches consecutive
    /// zero-work globals, scoped buffers, and disjoint textures into ONE parallel
    /// `ID3D12GraphicsCommandList7::Barrier()` call while dropping strict/pure-RAR no-ops
    /// and strictly upholding `#1328`/`#1331`/`#1334`/placed-aliasing/discard ordering.
    pub(crate) fn record_native_barriers(
        &self,
        globals: &[crate::barriers::GlobalBarrier],
        buffers: &[crate::barriers::BufferBarrier],
        textures: &[crate::barriers::TextureBarrier],
    ) {
        self.materialize_stream();
        if self.coalesce.native_handle_exposed()
            || !crate::perf_flags::opt_prune_redundant_barriers()
        {
            self.invalidate_native_global_barrier();
            crate::barriers::record_all_raw(&self.list_v7, globals, buffers, textures);
            return;
        }
        if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
            return;
        }
        let compute = self.is_compute_type();
        let (pruned_g, pruned_r) = {
            let mut batcher = seize(&self.native_barrier_batcher);
            let counts = batcher.push_all(globals, buffers, textures, compute, |gs, bs, ts| {
                crate::barriers::record_all_raw(&self.list_v7, gs, bs, ts);
            });
            self.native_barriers_active
                .store(batcher.has_active_state(), Ordering::Release);
            counts
        };
        crate::barriers::record_pruned_globals(pruned_g);
        crate::barriers::record_pruned_noop_resource_barriers(pruned_r);
    }

    /// Raw underlying `ID3D12GraphicsCommandList` without triggering materialization
    /// (for `pegasus_coalesce` replay, `cardzones::close`, and handle identity inspection).
    #[inline]
    pub(crate) fn raw_d3d_list(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Raw underlying `ID3D12GraphicsCommandList7` without triggering materialization.
    #[inline]
    pub(crate) fn raw_d3d_list_v7(
        &self,
    ) -> &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList7 {
        &self.list_v7
    }

    /// Raw underlying `ID3D12GraphicsCommandList9` (cached lazily via `QueryInterface` once
    /// per list) without triggering materialization.
    #[inline]
    pub(crate) fn raw_d3d_list_v9(&self) -> Option<&ID3D12GraphicsCommandList9> {
        self.list_v9
            .get_or_init(|| self.list.cast::<ID3D12GraphicsCommandList9>().ok())
            .as_ref()
    }

    #[inline]
    pub(crate) fn has_pending_indirect(&self) -> bool {
        self.has_pending_indirect.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn set_pending_indirect(&self, pending: bool) {
        self.has_pending_indirect.store(pending, Ordering::Release);
    }

    #[inline]
    pub(crate) fn has_pending_blas(&self) -> bool {
        self.has_pending_blas.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn set_pending_blas(&self, pending: bool) {
        self.has_pending_blas.store(pending, Ordering::Release);
    }

    #[inline]
    pub(crate) fn indirect_fence_epoch(&self) -> u64 {
        self.indirect_fence_epoch.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn bump_indirect_fence_epoch(&self) {
        self.indirect_fence_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// Ends the recording: the pieces that must come last are recorded in
    /// this order (the query ends, the card budget's notes, the fills held
    /// for the close, the own textures' return to rest, the PIX events left
    /// open), then either defers `ID3D12GraphicsCommandList::Close` for
    /// submit-time barrier coalescing or finishes closing immediately.
    pub(crate) fn close(&self) {
        self.close_impl(true);
    }

    /// Closes this host command list immediately without deferring
    /// `ID3D12GraphicsCommandList::Close` (used for split parts at value
    /// waits/writes).
    pub(crate) fn close_immediate(&self) {
        self.close_impl(false);
    }

    fn close_impl(&self, allow_defer: bool) {
        self.async_rt.close_if_open();
        crate::query::close(self);
        self.budget_back_at_close();
        // `crate::fillclose`: run on the closing thread, with the list's
        // recorded work locked while they run.
        self.deferred().at_close.run(true);
        self.return_own_textures();
        let unbalanced = self.open_events.swap(0, Ordering::Relaxed);
        if unbalanced > 0 {
            self.materialize_stream();
            self.flush_native_barriers_pending();
            for _ in 0..unbalanced {
                // SAFETY: the list is open; each call ends one event it began.
                unsafe { self.list.EndEvent() };
            }
        }
        self.coalesce.finish_native_tail(self);
        let pure_barrier = allow_defer
            && self.for_title
            && crate::perf_flags::opt_coalesce_lists()
            && !crate::pix::capturing()
            && !crate::diag_snapshot::is_recording()
            && self.is_pure_barrier_only();
        if pure_barrier {
            // If Coalesce 2.0 captured this pure-barrier list in CmdStream without
            // writing directly to `self.list`, keep it deferred-open so it can either
            // fold onto a preceding open list OR start a new merged stream cleanly.
            if self.coalesce.is_stream_capturing() && !self.coalesce.is_host_closed() {
                self.coalesce.set_deferred_close(true);
                return;
            }
            // Coalesce 1.0 path: barriers were already written to `self.list`; close
            // immediately so the thread allocator is freed at once.
            self.finish_close();
            return;
        }
        // Not pure-barrier: drop any shadow-captured barrier copy.
        self.coalesce.drop_pending();
        let defer = allow_defer
            && self.for_title
            && crate::perf_flags::opt_coalesce_lists()
            && !crate::pix::capturing()
            && !crate::diag_snapshot::is_recording()
            && !self.closes_at_write()
            && !self.is_gpu_empty();
        if defer && !self.coalesce.is_host_closed() {
            self.coalesce.set_deferred_close(true);
            return;
        }
        // Closing immediately (non-deferred or empty/split/sync): materialize any
        // captured stream commands onto `self.list` before `Close()`.
        if self.coalesce.is_stream_capturing() {
            if self.is_gpu_empty() {
                self.coalesce.discard_stream();
                self.finish_close_discard();
                return;
            }
            self.materialize_stream();
        }
        self.finish_close();
    }

    /// Finalizes `cardzones::close`, optional diagnostic timestamps, and
    /// `ID3D12GraphicsCommandList::Close`. Idempotent across deferred-close,
    /// submit, reset, and release paths.
    pub(crate) fn finish_close(&self) {
        self.coalesce.set_deferred_close(false);
        if !self.coalesce.claim_close() {
            return;
        }
        self.flush_direct_native_counters();
        self.invalidate_direct_state();
        self.flush_native_barriers_pending();
        crate::cardzones::close(self);
        #[cfg(feature = "diagnostics")]
        self.stamps_end();
        // SAFETY: the list is ours and open.
        let closed = unsafe { self.list.Close() };
        if let Err(why) = closed {
            end_on_gpu_failure(format_args!(
                "host command list failed to close ({why}): it holds an invalid command"
            ));
        }
        self.side_closed(LIST_SLOT);
    }

    /// Discards `cardzones` and closes the underlying host command list if still open,
    /// without recording closing timestamps (used for skipped, folded, or unsubmitted lists).
    pub(crate) fn finish_close_discard(&self) {
        self.coalesce.set_deferred_close(false);
        self.flush_direct_native_counters();
        self.invalidate_direct_state();
        self.clear_native_barriers();
        crate::cardzones::discard(self);
        if !self.coalesce.claim_close() {
            return;
        }
        // SAFETY: the list is ours and open.
        let closed = unsafe { self.list.Close() };
        if let Err(why) = closed {
            end_on_gpu_failure(format_args!(
                "host command list failed to close ({why}): it holds an invalid command"
            ));
        }
        self.side_closed(LIST_SLOT);
    }

    /// Opens the list for a new recording on one of this thread's
    /// allocators, keeping nothing of the last one (unless list reuse is on
    /// and nothing was recorded since it was emptied). Only once the list
    /// is closed and its last submission has finished (a host list is not
    /// submitted again before that).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        self._alive.used();
        if !self.coalesce.is_host_closed() && !self.given_back() {
            self.finish_close_discard();
        }
        let stale =
            !crate::perf_flags::opt_list_reuse() || self.recorded_into.load(Ordering::Relaxed);
        if stale {
            self.forget_recording();
        }
        self.reopen();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::ResetNs,
            began.elapsed().as_nanos() as u64,
        );
    }

    /// [`HostList::reset`] for a list that holds nothing already: given
    /// back ([`HostList::give_back`]) or with nothing recorded since. A list
    /// that cannot be opened ends the run.
    pub(crate) fn reopen(&self) {
        let opened = self.open_side(LIST_SLOT, &self.list);
        if let Err(why) = opened {
            end_on_gpu_failure(format_args!("host command list failed to reset ({why})"));
        }
    }

    /// Once the last submission has finished and the list is closed:
    /// empties it as [`HostList::reset`] would, and gives back the leases
    /// of the list and both its sides. Until the next opening there is
    /// nothing in it to run, as [`HostList::given_back`] reports.
    pub(crate) fn give_back(&self) {
        if !self.coalesce.is_host_closed() && !self.given_back() {
            self.finish_close_discard();
        }
        self.forget_recording();
        let mut slots = seize(&self.leases);
        *slots = Default::default();
        self.list_open.store(false, Ordering::Release);
        for raw in &self.allocator_raws {
            raw.store(0, Ordering::Release);
        }
    }

    /// Returns the raw `ID3D12CommandAllocator` COM pointer currently backing lease
    /// slot `slot` (`LIST_SLOT`, `PRELUDE_SLOT`, `BEHIND_SLOT`), or `0` if none.
    #[inline]
    pub(crate) fn allocator_raw(&self, slot: usize) -> usize {
        self.allocator_raws
            .get(slot)
            .map_or(0, |raw| raw.load(Ordering::Acquire))
    }

    /// Whether the list was given back ([`HostList::give_back`]) and has not
    /// been opened since. Such a list holds nothing and its allocator may
    /// have been reset: it must not run.
    #[inline]
    pub(crate) fn given_back(&self) -> bool {
        !self.list_open.load(Ordering::Acquire)
    }

    /// Whether the list records for the compute host queue
    /// (`queues::COMPUTE`), from `allocators::COMPUTE`.
    #[inline]
    pub(crate) fn is_compute(&self) -> bool {
        self.compute
    }

    /// Whether the host list is a compute-type command list
    /// (`D3D12_COMMAND_LIST_TYPE_COMPUTE`), which only takes commands,
    /// states and barriers legal on a compute queue: a compute list when
    /// the compute queue really is one.
    #[inline]
    pub(crate) fn is_compute_type(&self) -> bool {
        if !self.compute {
            return false;
        }
        crate::queues::compute_is_true_compute()
    }

    /// The allocator family the list and its sides record from.
    #[inline]
    fn allocator_kind(&self) -> usize {
        match self.compute {
            true => crate::allocators::COMPUTE,
            false => crate::allocators::DIRECT,
        }
    }

    /// Opens `list`, the side of this list at place `side` of
    /// [`HostList::leases`], on one of this thread's allocators. The side's
    /// last lease is let go first; the leases stay locked while the new one
    /// is opened. Opening the list itself marks it as recorded into. Only
    /// once the side's last submission has finished.
    pub(super) fn open_side(
        &self,
        side: usize,
        list: &ID3D12GraphicsCommandList,
    ) -> windows::core::Result<()> {
        let mut slots = seize(&self.leases);
        slots[side].take();
        self.allocator_raws[side].store(0, Ordering::Release);
        if side == LIST_SLOT {
            self.list_open.store(false, Ordering::Release);
        }
        let family = self.allocator_kind();
        let fresh = crate::submitzones::host(|| {
            if self.for_title {
                crate::allocators::open(family, list)
            } else {
                crate::allocators::open_dedicated(family, list)
            }
        })?;
        self.allocator_raws[side].store(fresh.allocator_raw(), Ordering::Release);
        slots[side] = Some(fresh);
        if side == LIST_SLOT {
            self.list_open.store(true, Ordering::Release);
            self.recorded_into.store(true, Ordering::Relaxed);
            self.invalidate_direct_state();
            self.direct_cmds_avoided.store(0, Ordering::Relaxed);
            self.direct_state_elided_local.store(0, Ordering::Relaxed);
            self.coalesce.mark_opened(self.should_capture_stream());
        }
        Ok(())
    }

    /// Tells the lease of `side` (see [`HostList::open_side`]) that its
    /// list was closed.
    pub(super) fn side_closed(&self, side: usize) {
        let slots = seize(&self.leases);
        if let Some(holding) = slots[side].as_ref() {
            holding.list_closed();
        }
    }

    /// Lets go of everything the list kept for its last recording and gives
    /// it a new number. Only once its last submission has finished. Each
    /// of the list's locks is taken alone, in this order.
    pub(super) fn forget_recording(&self) {
        self._alive.used();
        self.id.store(next_unique_id(), Ordering::Relaxed);
        let dirty = self.dirty_mask.swap(0, Ordering::AcqRel);
        {
            // The held-copy hints are written under the deferred lock, so
            // they are zeroed under it too.
            let mut recorded = self.deferred();
            recorded.clear();
            self.held_lately
                .iter()
                .for_each(|hint| hint.store(0, Ordering::Relaxed));
            self.kept_lately
                .iter()
                .for_each(|hint| hint.store(0, Ordering::Relaxed));
        }
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset(self);
        self.card_zones.reset();
        if (dirty & DIRTY_NAMED) != 0 {
            seize(&self.named).clear();
        }
        if (dirty & DIRTY_BARRIER_BUFFERS) != 0 {
            let mut held = seize(&self.barrier_buffers);
            held.clear();
            self.barrier_held_lately
                .iter()
                .for_each(|hint| hint.store(0, Ordering::Relaxed));
        }
        if (dirty & DIRTY_ENTRIES) != 0 {
            seize(&self.entries).clear();
        }
        if (dirty & DIRTY_AWAY) != 0 {
            seize(&self.away).clear();
        }
        for flag in [&self.any_moved, &self.has_barrier, &self.recorded_into] {
            flag.store(false, Ordering::Relaxed);
        }
        self.clear_native_barriers();
        self.flush_direct_native_counters();
        self.invalidate_direct_state();
        self.coalesce.clear_recording();
        self.has_pending_indirect.store(false, Ordering::Relaxed);
        self.has_pending_blas.store(false, Ordering::Relaxed);
        self.indirect_fence_epoch.fetch_add(1, Ordering::Relaxed);
        self.recorded_draws.store(0, Ordering::Relaxed);
        self.recorded_dispatches.store(0, Ordering::Relaxed);
        self.async_rt.clear();
        if (dirty & DIRTY_TLAS_BUILDS) != 0 {
            seize(&self.tlas_builds).clear();
        }
        if (dirty & DIRTY_PENDING_TLAS_READS) != 0 {
            seize(&self.pending_tlas_reads).clear();
        }
        if (dirty & DIRTY_TWINS) != 0 {
            seize(&self.twins).clear();
        }
        self.plane_pass_left.store(false, Ordering::Relaxed);
        if (dirty & DIRTY_PIPELINES) != 0 {
            seize(&self.pipelines).clear();
        }
        if (dirty & DIRTY_CARD_READS) != 0 {
            seize(&self.card_reads).clear();
        }
        if (dirty & DIRTY_CARD_FILLS) != 0 {
            seize(&self.card_fills).clear();
        }
        self.repeat_bits.store(0, Ordering::Relaxed);
        self.hudless_copy.store(0, Ordering::Relaxed);
        if (dirty & DIRTY_CARD_CONSTANTS) != 0
            && let Some((_, used, readable)) = seize(&self.card_constants).as_mut()
        {
            // Every submission of the list has run: the buffer is free and
            // has decayed to the common state.
            *used = 0;
            *readable = false;
        }
        if (dirty & DIRTY_NOTES) != 0 {
            seize(&self.notes).clear();
        }
        self.open_events.store(0, Ordering::Relaxed);
        if (dirty & DIRTY_SCRATCH) != 0 {
            let mut scratch = seize(&self.scratch);
            scratch.current = 0;
            scratch.used = 0;
            // Nothing reads the scratch memory any more (every submission has
            // run): the chunks go back for the next list that asks.
            give_chunks(std::mem::take(&mut scratch.chunks));
        }
        if (dirty & DIRTY_CONST_EPOCHS) != 0 {
            self.release_const_epochs();
        }
    }

    fn release_const_epochs(&self) {
        self.const_epoch_last.store(0, Ordering::Relaxed);
        let epochs = {
            let mut pinned = seize(&self.const_epochs);
            if pinned.is_empty() {
                return;
            }
            std::mem::take(&mut *pinned)
        };
        if let Some(heap) = crate::native_book::global_const_heap() {
            for epoch in epochs {
                heap.unpin_epoch(epoch);
            }
        }
    }

    /// Attaches draws and dispatches recorded on a worker thread onto this host list for
    /// frame-ordered attribution at `Host::gather()`.
    #[inline]
    pub(crate) fn add_recorded_counts(&self, draws: u64, dispatches: u64) {
        if draws != 0 {
            self.recorded_draws.fetch_add(draws, Ordering::Relaxed);
        }
        if dispatches != 0 {
            self.recorded_dispatches
                .fetch_add(dispatches, Ordering::Relaxed);
        }
    }

    /// Consumes recorded `(draws, dispatches)` once on first submission (resubmits yield `(0, 0)`).
    #[inline]
    pub(crate) fn take_recorded_counts(&self) -> (u64, u64) {
        (
            self.recorded_draws.swap(0, Ordering::Relaxed),
            self.recorded_dispatches.swap(0, Ordering::Relaxed),
        )
    }
}

impl Drop for HostList {
    fn drop(&mut self) {
        if !self.coalesce.is_host_closed() && !self.given_back() {
            self.finish_close_discard();
        }
        if self.is_dirty(DIRTY_CONST_EPOCHS) {
            self.release_const_epochs();
        }
    }
}

/// The timing queries of diagnostics builds (`PEGASUS_GPU_TIMING`): a
/// timestamp before each noted command and one at the end, resolved into a
/// read-back buffer when the list closes.
#[cfg(feature = "diagnostics")]
mod timing {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    use super::seize;
    use crate::host::{HostList, TIMESTAMP_SLOTS, host, timing};
    use crate::hostmem::HostPool;

    impl HostList {
        /// The list's timestamp heap and the buffer it resolves into, made
        /// on first use; `None` with timing off or when either could not be
        /// made (and then never tried again).
        pub(in crate::host) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
            if !timing() {
                return None;
            }
            self.stamps.get_or_init(make_stamps).as_ref()
        }

        /// At the close: a last timestamp after the noted commands, and
        /// every timestamp resolved into the read-back buffer.
        pub(super) fn stamps_end(&self) {
            let Some((heap, back)) = self.stamps() else {
                return;
            };
            let noted = seize(&self.notes).len() as u32;
            let last = noted.min(TIMESTAMP_SLOTS - 1);
            // SAFETY: the list is open; the heap and buffer are its own.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, last);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, last + 1, back, 0);
            }
        }

        /// After the list ran: its `n` slowest noted commands on the card,
        /// slowest first, as (milliseconds, text), with the card's
        /// timestamp `frequency`.
        pub(in crate::host) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
            let notes = seize(&self.notes);
            let timed = notes.len().min(TIMESTAMP_SLOTS as usize - 1);
            let Some((_, back)) = self.stamps() else {
                return Vec::new();
            };
            let mut mapped = std::ptr::null_mut();
            let wanted = D3D12_RANGE {
                Begin: 0,
                End: (timed + 1) * 8,
            };
            // SAFETY: the read-back buffer the finished list resolved its
            // timestamps into, `timed + 1` of them.
            let ticks: Vec<u64> = unsafe {
                if back.Map(0, Some(&wanted), Some(&mut mapped)).is_err() {
                    return Vec::new();
                }
                let read = std::slice::from_raw_parts(mapped.cast::<u64>(), timed + 1).to_vec();
                back.Unmap(0, None);
                read
            };
            let mut ranked = Vec::with_capacity(timed);
            for (at, pair) in ticks.windows(2).enumerate() {
                let spent = pair[1].saturating_sub(pair[0]);
                let ms = spent as f64 * 1e3 / frequency.max(1) as f64;
                ranked.push((ms, note_head(&notes[at].0)));
            }
            ranked.sort_by(|one, other| other.0.total_cmp(&one.0));
            ranked.truncate(n);
            ranked
        }
    }

    /// A note's first 300 characters, and if it was cut, the placements it
    /// ends with (` {mem ...}`), which the sums by placement read: a
    /// dispatch's note runs to thousands of characters.
    fn note_head(note: &str) -> String {
        let mut head: String = note.chars().take(300).collect();
        if head.len() < note.len()
            && let Some(placements) = note.rfind(" {mem ")
        {
            head.push_str(&note[placements..]);
        }
        head
    }

    /// The timestamp heap and its read-back buffer, in system memory the
    /// CPU reads.
    fn make_stamps() -> Option<(ID3D12QueryHeap, ID3D12Resource)> {
        let device = &host()?.device;
        let heap_desc = D3D12_QUERY_HEAP_DESC {
            Count: TIMESTAMP_SLOTS,
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            NodeMask: 0,
        };
        let in_system = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let buffer = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Width: 8 * u64::from(TIMESTAMP_SLOTS),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Quality: 0,
                Count: 1,
            },
            ..Default::default()
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        let mut resolved: Option<ID3D12Resource> = None;
        // SAFETY: object creation on our device, into locals.
        unsafe {
            device.CreateQueryHeap(&heap_desc, &mut heap).ok()?;
            device
                .CreateCommittedResource(
                    &in_system,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut resolved,
                )
                .ok()?;
        }
        crate::hostmem::committed(HostPool::Diagnostics, &in_system, resolved.as_ref()?);
        Some((heap?, resolved?))
    }
}
