//! Putting lists on the host queues and the queues' fences behind them.
//!
//! A submission's lists go in one `ExecuteCommandLists` call unless the
//! submission is cut into groups (`submit_rules::Cuts`): each group then
//! gets its own call followed by a signal of the queue's fence, and the
//! rest goes in a last call followed by the submission's own signal. What
//! is put in one call is never split, and calls are never merged here.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12Fence, ID3D12GraphicsCommandList,
};
use windows::core::{Interface, Result as HResult};

use super::{COPY_WAITS, Host, end_on_gpu_failure};
use crate::cardzones;
use crate::pegasus_async::SubmitOp;
use crate::queues::{self as q, COMPUTE, MAIN};

/// Highest `final_fence` already submitted by `pegasus-submit` per host queue.
/// Used lock-freely with `fences[on].GetCompletedValue()` to distinguish early-frame
/// GPU-idle catch-up from mid/late-frame packets where the GPU already has queued backlog.
static LAST_SUBMITTED_FENCE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Cross-op `DeferredClose` prefetch plan bridging intervening non-exec ops (e.g.
/// `MainSignal`, `LaunchRt`, `MainWaitRt`) and already-closed zero-`DeferredClose`
/// `MainExec` ops (e.g. the 1-CL `MID` TLAS snapshot copy) so `pegasus-replay-0..2`
/// materialize the next unclosed `MainExec` chunk (e.g. `POST` `CL_b`) concurrently
/// with `PRE` + `LaunchRt(CMP1)` + `MID` + `LaunchRt(CMP2)`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CrossOpPrefetchPlan {
    /// Number of immediately following ops in `ops` to execute while the prefetch runs.
    bridge_ops: usize,
    /// Exclusive index into `deferred_closes` covering the prefetched target slice.
    prefetch_close_end: usize,
    /// Range of list indices executing before `guard.join()` whose backing allocators
    /// must be provably disjoint from the prefetched `DeferredClose` items.
    active_alloc_span: Range<usize>,
}

/// Pure, unit-testable planner scanning upcoming ops after the final chunk `cur_chunk` of
/// a `MainExec` to find the earliest upcoming `MainExec` that has pending `DeferredClose`
/// items, bridging intervening signals/waits/RT launches and already-closed `MainExec` ops.
fn plan_cross_op_prefetch<T>(
    upcoming_ops: &VecDeque<T>,
    cur_chunk: Range<usize>,
    close_cursor: usize,
    mut exec_range_of: impl FnMut(&T) -> Option<Range<usize>>,
    mut slice_end_before: impl FnMut(usize, usize) -> usize,
    max_target_lists: usize,
) -> Option<CrossOpPrefetchPlan> {
    let step = max_target_lists.max(1);
    for (idx, op) in upcoming_ops.iter().enumerate() {
        let Some(range) = exec_range_of(op) else {
            continue;
        };
        if range.is_empty() {
            continue;
        }
        let target_limit = range.start.saturating_add(step).min(range.end);
        let end = slice_end_before(close_cursor, target_limit);
        if end > close_cursor {
            if cur_chunk.start > range.start {
                return None;
            }
            return Some(CrossOpPrefetchPlan {
                bridge_ops: idx,
                prefetch_close_end: end,
                active_alloc_span: cur_chunk.start..range.start,
            });
        }
        // `range` itself has zero pending `DeferredClose` items in its first chunk — check if
        // the ENTIRE `range` is already closed before bridging across it (never bridge across
        // an unclosed tail chunk!).
        let full_end = slice_end_before(close_cursor, range.end);
        if full_end > close_cursor {
            return None;
        }
    }
    None
}

/// Lists as `ExecuteCommandLists` takes them.
type Lists = [Option<ID3D12CommandList>];

/// hand_on can already have published a later packet under the submit
/// lock. Finishing an older packet must not lower the first compute
/// submission's dependency, even before that submission drains the FIFO.
fn publish_packet(signalled: &AtomicU64, sends: &AtomicU64, value: u64, deferred_sends: bool) {
    signalled.fetch_max(value, Release);
    if deferred_sends {
        sends.fetch_max(value, Release);
    }
}

#[test]
fn late_fifo_completion_cannot_hide_newer_main_uploads() {
    use std::sync::atomic::Ordering::Acquire;

    let main = AtomicU64::new(12);
    let sends = AtomicU64::new(11);
    publish_packet(&main, &sends, 10, true);
    assert_eq!((main.load(Acquire), sends.load(Acquire)), (12, 11));
    publish_packet(&main, &sends, 13, false);
    assert_eq!((main.load(Acquire), sends.load(Acquire)), (13, 11));
    publish_packet(&main, &sends, 14, true);
    assert_eq!((main.load(Acquire), sends.load(Acquire)), (14, 14));
}

impl Host {
    /// One `ExecuteCommandLists` call of `lists` on host queue `on`,
    /// counted for the compute queue when it carries any list.
    fn put_on_queue(&self, on: usize, lists: &Lists) {
        if on == COMPUTE
            && let [_, ..] = lists
        {
            q::record_hw_submit(lists.len());
        }
        let started = crate::overlay::perf::is_shown().then(std::time::Instant::now);
        // SAFETY: the lists are closed and the queue is ours.
        unsafe { self.queues[on].ExecuteCommandLists(lists) };
        if let Some(t0) = started {
            crate::hud_telemetry::note_driver_ecl_us(t0.elapsed().as_micros() as u64);
        }
    }

    /// Signals host queue `on`'s fence with the next value, behind what
    /// was put on the queue so far: that value. `values` is the
    /// submission lock's; the value counts as signalled for other threads
    /// only once the signal is on the queue.
    pub(super) fn signal(&self, values: &mut [u64; 2], on: usize) -> HResult<u64> {
        values[on] += 1;
        let next = values[on];
        // SAFETY: the queue and the fence are both ours.
        unsafe { self.queues[on].Signal(&self.fences[on], next) }?;
        self.signalled[on].store(next, Release);
        Ok(next)
    }

    /// Puts `lists` on host queue `on` in one call (none if there are
    /// no lists) and signals the fence behind them; returns the value. Diagnostics
    /// count whether the other queue had work in the air that this queue
    /// was not told to wait for.
    pub(super) fn send_lists(
        &self,
        values: &mut [u64; 2],
        on: usize,
        lists: &Lists,
    ) -> HResult<u64> {
        crate::pegasus_submit::drain();
        if let [_, ..] = lists {
            cardzones::sending(self, on);
            self.put_on_queue(on, lists);
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = q::other(on);
            let told = self.waited.lock().unwrap_or_else(|e| e.into_inner())[on];
            // SAFETY: reads the fence's completed value, nothing more.
            let finished = unsafe { self.fences[other].GetCompletedValue() };
            let beside = self.signalled[other].load(std::sync::atomic::Ordering::Acquire)
                > told.max(finished);
            q::sent(on, beside);
        }
        #[cfg(not(feature = "diagnostics"))]
        q::sent(on, false);
        self.signal(values, on)
    }

    /// Executes a planned FIFO stream of `SubmitOp`s (`MainExec`, `MainSignal`,
    /// `MainWaitRt`, `LaunchRt`) synchronously on host queue `on`.
    pub(super) fn execute_ops_sync(
        &self,
        on: usize,
        lists: &Lists,
        ops: Vec<SubmitOp>,
    ) -> HResult<()> {
        crate::pegasus_submit::drain();
        let mut ran_any_list = false;
        for op in ops {
            match op {
                SubmitOp::MainExec(range) => {
                    if !range.is_empty() {
                        cardzones::sending(self, on);
                        self.put_on_queue(on, &lists[range]);
                        ran_any_list = true;
                    }
                }
                SubmitOp::MainSignal { value, is_cut } => {
                    // SAFETY: our queue and its fence.
                    unsafe { self.queues[on].Signal(&self.fences[on], value) }?;
                    self.signalled[on].store(value, Release);
                    if is_cut {
                        q::marked(on);
                    }
                }
                SubmitOp::MainWaitRt(rt_val) => {
                    crate::pegasus_async::direct_wait(&self.queues[on], on, rt_val);
                }
                SubmitOp::LaunchRt(batch) => {
                    crate::pegasus_async::launch(batch, &self.fences[on], &self.copy_fence)?;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let _ = ran_any_list;
            let other = q::other(on);
            let told = self.waited.lock().unwrap_or_else(|e| e.into_inner())[on];
            // SAFETY: reads the fence's completed value, nothing more.
            let finished = unsafe { self.fences[other].GetCompletedValue() };
            let beside = self.signalled[other].load(std::sync::atomic::Ordering::Acquire)
                > told.max(finished);
            q::sent(on, beside);
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = ran_any_list;
            q::sent(on, false);
        }
        Ok(())
    }

    /// Runs a submission prepared for the `pegasus-submit` thread, on that
    /// thread: the wait for the copy queue if the card has not got there,
    /// then the strictly ordered `SubmitOp` stream (`MainExec`, `MainSignal`,
    /// `MainWaitRt`, `LaunchRt`). Every fence value was taken under the
    /// submission lock beforehand.
    pub(crate) fn execute_async_packet(
        &self,
        packet: crate::pegasus_submit::SubmitPacket,
        after_idle: bool,
    ) {
        let on = packet.queue;
        let mut deferred_closes = packet.deferred_closes;
        let mut close_cursor = 0usize;
        let mut ops = VecDeque::from(packet.ops);
        let regime = crate::chronos::current_regime();
        let regime_limit = crate::pegasus_coalesce::effective_exec_chunk_lists();
        let mut ramp_pending = crate::perf_flags::opt_early_kick()
            && crate::chronos::should_early_kick(regime, after_idle);
        let prev_submitted = LAST_SUBMITTED_FENCE[on].load(Acquire);
        let mut just_launched_rt = false;
        let put = crate::submitzones::host(|| -> HResult<()> {
            if packet.flush_wc {
                crate::bar_memory::flush_wc();
            }
            if let Some(copies) = packet.copy_wait {
                // SAFETY: reads the fence's completed value, nothing more.
                let finished = unsafe { self.copy_fence.GetCompletedValue() };
                if finished < copies {
                    // SAFETY: this thread alone puts work on the queue now;
                    // `copies` was signalled on the copy queue.
                    unsafe { self.queues[on].Wait(&self.copy_fence, copies) }?;
                    COPY_WAITS[1].fetch_add(1, Relaxed);
                    cardzones::behind(on, cardzones::WAIT_COPY);
                }
            }
            let run_bridge_op = |op: SubmitOp, just_launched: &mut bool| -> HResult<()> {
                match op {
                    SubmitOp::MainExec(mid_range) => {
                        if !mid_range.is_empty() {
                            if let Some(slot) = &packet.sent_slot {
                                slot.record(self, on);
                            }
                            self.put_on_queue(on, &packet.lists[mid_range]);
                        }
                    }
                    SubmitOp::MainSignal { value, is_cut } => {
                        // SAFETY: our queue and its fence; this thread alone signals it now.
                        unsafe { self.queues[on].Signal(&self.fences[on], value) }?;
                        if is_cut {
                            q::marked(on);
                        }
                    }
                    SubmitOp::MainWaitRt(rt_val) => {
                        crate::pegasus_async::direct_wait(&self.queues[on], on, rt_val);
                        *just_launched = false;
                    }
                    SubmitOp::LaunchRt(batch) => {
                        crate::pegasus_async::launch(batch, &self.fences[on], &self.copy_fence)?;
                        *just_launched = true;
                    }
                }
                Ok(())
            };
            while let Some(op) = ops.pop_front() {
                match op {
                    SubmitOp::MainExec(range) => {
                        if !range.is_empty() {
                            // GPU-backlog-aware chunk sizing: when the GPU already has unfinished
                            // queued submissions ahead (`completed < prev_submitted`) and we are
                            // not recovering from idle or prioritizing async-RT overlap, fuse up to
                            // 12 lists per `ExecuteCommandLists` call so mid/late-frame batches
                            // (e.g. pre-PoissonDisc) avoid artificial 4+4 ECL EOP drains.
                            let rt_overlap_priority =
                                just_launched_rt || crate::pegasus_async::has_gpu_in_flight();
                            // SAFETY: plain read of host queue fence completion.
                            let gpu_has_backlog = prev_submitted > 0
                                && unsafe { self.fences[on].GetCompletedValue() } < prev_submitted;
                            let chunk_limit = crate::chronos::effective_chunk_limit_for_op(
                                regime_limit,
                                after_idle,
                                gpu_has_backlog,
                                rt_overlap_priority,
                            );
                            let use_ramp = ramp_pending
                                && (!gpu_has_backlog || after_idle || rt_overlap_priority);
                            if use_ramp && range.len() > 2 && chunk_limit > 1 {
                                crate::pegasus_coalesce::note_early_kick();
                            }
                            ramp_pending = false;
                            let allow_ready_prefix_split =
                                rt_overlap_priority || use_ramp || after_idle || !gpu_has_backlog;
                            let mut chunks = crate::pegasus_coalesce::exec_chunks_ramp(
                                range,
                                chunk_limit,
                                use_ramp,
                            );
                            let mut deferred_split_chunk: Option<Range<usize>> = None;
                            let mut pull_next_chunk = |split_slot: &mut Option<Range<usize>>| {
                                split_slot.take().or_else(|| chunks.next())
                            };
                            if let Some(mut cur_chunk) = pull_next_chunk(&mut deferred_split_chunk)
                            {
                                // Ready-prefix split: if `cur_chunk` opens with already-closed or
                                // lightweight list(s) (e.g. `POST` `CL_a`) followed by a heavy
                                // unclosed `DeferredClose` (e.g. `CL_b`), split ahead of `CL_b`
                                // so `CL_a` hits `DIRECT` immediately while `pegasus-replay-0..2`
                                // replay `CL_b` concurrently!
                                if allow_ready_prefix_split
                                    && let Some(split_at) =
                                        crate::pegasus_coalesce::DeferredClose::ready_prefix_split(
                                            &deferred_closes,
                                            close_cursor,
                                            cur_chunk.clone(),
                                            crate::pegasus_coalesce::DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS,
                                        )
                                {
                                    deferred_split_chunk = Some(split_at..cur_chunk.end);
                                    cur_chunk = cur_chunk.start..split_at;
                                    crate::pegasus_coalesce::note_ready_prefix_split();
                                }
                                crate::pegasus_coalesce::DeferredClose::finish_before(
                                    &mut deferred_closes,
                                    &mut close_cursor,
                                    cur_chunk.end,
                                );
                                loop {
                                    let mut next_chunk = pull_next_chunk(&mut deferred_split_chunk);
                                    if let Some(nc) = next_chunk.as_mut()
                                        && allow_ready_prefix_split
                                        && deferred_split_chunk.is_none()
                                        && let Some(split_at) =
                                            crate::pegasus_coalesce::DeferredClose::ready_prefix_split(
                                                &deferred_closes,
                                                close_cursor,
                                                nc.clone(),
                                                crate::pegasus_coalesce::DeferredClose::HEAVY_DEFERRED_CLOSE_CMDS,
                                            )
                                    {
                                        deferred_split_chunk = Some(split_at..nc.end);
                                        *nc = nc.start..split_at;
                                        crate::pegasus_coalesce::note_ready_prefix_split();
                                    }
                                    // Intra-op prefetch target (next chunk of this `MainExec`), or
                                    // cross-op prefetch target bridging `MainSignal`/`LaunchRt`/
                                    // already-closed `MID` into the next unclosed `MainExec` (`POST`).
                                    let intra_next_end = next_chunk.as_ref().map(|next| {
                                        crate::pegasus_coalesce::DeferredClose::slice_end_before(
                                            &deferred_closes,
                                            close_cursor,
                                            next.end,
                                        )
                                    });
                                    let cross_op = if next_chunk.is_none() {
                                        plan_cross_op_prefetch(
                                            &ops,
                                            cur_chunk.clone(),
                                            close_cursor,
                                            |o| match o {
                                                SubmitOp::MainExec(r) => Some(r.clone()),
                                                _ => None,
                                            },
                                            |cur, end_excl| {
                                                crate::pegasus_coalesce::DeferredClose::slice_end_before(
                                                    &deferred_closes,
                                                    cur,
                                                    end_excl,
                                                )
                                            },
                                            regime_limit,
                                        )
                                    } else {
                                        None
                                    };
                                    let prefetched_end = {
                                        let (prefetch_end, alloc_span, is_cross_op) =
                                            if let Some(end) = intra_next_end
                                                && end > close_cursor
                                            {
                                                (Some(end), cur_chunk.clone(), false)
                                            } else if let Some(ref plan) = cross_op {
                                                (
                                                    Some(plan.prefetch_close_end),
                                                    plan.active_alloc_span.clone(),
                                                    true,
                                                )
                                            } else {
                                                (None, cur_chunk.clone(), false)
                                            };
                                        let in_flight = prefetch_end.and_then(|end| {
                                            let active_allocs = packet
                                                .list_allocators
                                                .get(alloc_span)
                                                .unwrap_or(&[0]);
                                            let guard =
                                                crate::pegasus_coalesce::DeferredClose::try_start_prefetch(
                                                    &mut deferred_closes[close_cursor..end],
                                                    active_allocs,
                                                )?;
                                            if is_cross_op {
                                                crate::pegasus_coalesce::note_cross_op_prefetch();
                                            }
                                            Some(guard)
                                        });
                                        if let Some(slot) = &packet.sent_slot {
                                            slot.record(self, on);
                                        }
                                        self.put_on_queue(on, &packet.lists[cur_chunk]);
                                        if in_flight.is_some()
                                            && let Some(ref plan) = cross_op
                                        {
                                            for _ in 0..plan.bridge_ops {
                                                if let Some(bridge) = ops.pop_front() {
                                                    run_bridge_op(bridge, &mut just_launched_rt)?;
                                                }
                                            }
                                        }
                                        if let Some(guard) = in_flight {
                                            guard.join();
                                            prefetch_end
                                        } else {
                                            None
                                        }
                                    };
                                    if let Some(end) = prefetched_end {
                                        close_cursor = end;
                                    } else if let Some(next) = &next_chunk {
                                        crate::pegasus_coalesce::DeferredClose::finish_before(
                                            &mut deferred_closes,
                                            &mut close_cursor,
                                            next.end,
                                        );
                                    }
                                    let Some(next) = next_chunk else {
                                        break;
                                    };
                                    cur_chunk = next;
                                }
                            }
                            just_launched_rt = false;
                        }
                    }
                    other => {
                        run_bridge_op(other, &mut just_launched_rt)?;
                    }
                }
            }
            crate::pegasus_coalesce::DeferredClose::finish_remaining(
                &mut deferred_closes,
                &mut close_cursor,
            );
            q::sent(on, false);
            Ok(())
        });
        if let Err(e) = put {
            end_on_gpu_failure(format_args!(
                "async submission failed on host queue {on} ({e})"
            ));
        }
        LAST_SUBMITTED_FENCE[on].fetch_max(packet.final_fence, Release);
        publish_packet(
            &self.signalled[on],
            &self.sends_at,
            packet.final_fence,
            packet.deferred_sends,
        );
        self.card_sent(on);
        if self.messages.is_some() {
            self.log_messages();
        }
        drop(packet.lists);
    }

    /// Runs `list`, a closed list of frame generation's (`crate::dlssfg`),
    /// on the graphics queue behind everything put there so far, and
    /// signals the caller's `fence` with `value` behind it. It touches
    /// nothing a flight lands (the presented texture, the caller's own
    /// textures, the swap chain's buffer), so it is not a flight.
    pub(crate) fn run_own(
        &self,
        list: &ID3D12GraphicsCommandList,
        fence: &ID3D12Fence,
        value: u64,
    ) -> HResult<()> {
        crate::pegasus_submit::drain();
        let graphics = &self.queues[MAIN];
        let started = crate::overlay::perf::is_shown().then(std::time::Instant::now);
        // SAFETY: the list is closed, the queue ours, the fence the caller's.
        unsafe {
            graphics.ExecuteCommandLists(&[Some(list.cast()?)]);
            graphics.Signal(fence, value)?;
        }
        if let Some(t0) = started {
            crate::hud_telemetry::note_driver_ecl_us(t0.elapsed().as_micros() as u64);
        }
        self.card_sent(MAIN);
        Ok(())
    }

    /// Inserts a GPU wait on `queues[MAIN]` for `fence >= value` after draining pending async
    /// packets so FG surface ring slots are never overwritten while `present_queue` still reads them.
    pub(crate) fn wait_main_on_fence(&self, fence: &ID3D12Fence, value: u64) -> HResult<()> {
        if value == 0 {
            return Ok(());
        }
        // SAFETY: live fence queried locklessly before draining.
        if unsafe { fence.GetCompletedValue() } >= value {
            return Ok(());
        }
        crate::pegasus_submit::drain();
        // SAFETY: live graphics queue and caller's fence.
        unsafe { self.queues[MAIN].Wait(fence, value) }
    }

    /// Executes a closed FG blit/overlay command list on the dedicated high-priority
    /// `present_queue`, optionally waiting on `wait_fence` first and signalling `signal_fence`.
    /// Never drains `pegasus-submit` and never queues behind Frame `N+1` rendering on `MAIN`.
    pub(crate) fn run_present_list(
        &self,
        list: &ID3D12GraphicsCommandList,
        wait_fence: Option<(&ID3D12Fence, u64)>,
        signal_fence: &ID3D12Fence,
        signal_value: u64,
    ) -> HResult<()> {
        let present = &self.present_queue;
        let started = crate::overlay::perf::is_shown().then(std::time::Instant::now);
        // SAFETY: closed command list, dedicated direct present queue, live fences.
        unsafe {
            if let Some((wf, wv)) = wait_fence
                && wv > 0
                && wf.GetCompletedValue() < wv
            {
                present.Wait(wf, wv)?;
            }
            present.ExecuteCommandLists(&[Some(list.cast()?)]);
            present.Signal(signal_fence, signal_value)?;
        }
        if let Some(t0) = started {
            crate::hud_telemetry::note_driver_ecl_us(t0.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    /// Submits a closed non-FG presentation copy list on `Host::present_queue`, ordered strictly
    /// after `queues[MAIN]`'s title rendering and before Frame `N+1` on `queues[MAIN]`.
    /// Returns the `fences[MAIN]` value guaranteed to retire strictly after `list` completes on
    /// `present_queue`.
    pub(super) fn send_list_on_present(
        &self,
        values: &mut [u64; 2],
        list: &ID3D12GraphicsCommandList,
    ) -> HResult<u64> {
        crate::pegasus_submit::drain();
        let pre_main = self.signal(values, MAIN)?;
        cardzones::sending(self, MAIN);
        let pfv = self
            .present_sync_seq
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1;
        let started = crate::overlay::perf::is_shown().then(std::time::Instant::now);
        // SAFETY: closed list, dedicated direct present queue, live fences.
        unsafe {
            self.present_queue.Wait(&self.fences[MAIN], pre_main)?;
            self.present_queue
                .ExecuteCommandLists(&[Some(list.cast()?)]);
            self.present_queue.Signal(&self.present_sync_fence, pfv)?;
            self.queues[MAIN].Wait(&self.present_sync_fence, pfv)?;
        }
        if let Some(t0) = started {
            crate::hud_telemetry::note_driver_ecl_us(t0.elapsed().as_micros() as u64);
        }
        q::sent(MAIN, false);
        self.signal(values, MAIN)
    }

    /// Signals `present_sync_fence` on `present_queue` and returns the monotonic fence value.
    pub(super) fn signal_present_sync(&self) -> u64 {
        let next = self
            .present_sync_seq
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1;
        // SAFETY: live dedicated present queue and fence.
        if unsafe { self.present_queue.Signal(&self.present_sync_fence, next) }.is_ok() {
            next
        } else {
            0
        }
    }

    /// Drains all pending work on `present_queue` (used before swap-chain resize or teardown).
    pub(crate) fn drain_present_queue(&self) {
        let target = self.signal_present_sync();
        if target == 0 {
            return;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2_000);
        // SAFETY: live fence queried within bounded deadline.
        while unsafe { self.present_sync_fence.GetCompletedValue() } < target
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    /// Returns `(signalled, completed)` fence progress on host `MAIN` queue locklessly.
    pub(crate) fn main_fence_status(&self) -> (u64, u64) {
        let signalled = self.signalled[MAIN].load(Acquire);
        // SAFETY: live host MAIN fence queried locklessly (never stalls).
        let completed = unsafe { self.fences[MAIN].GetCompletedValue() };
        (signalled, completed)
    }

    /// Returns the graphics queue GPU timestamp clock frequency in ticks/second (`0` if unavailable).
    pub(crate) fn main_timestamp_frequency(&self) -> u64 {
        // SAFETY: live graphics queue.
        unsafe { self.queues[MAIN].GetTimestampFrequency() }.unwrap_or(0)
    }

    /// Lists of ours were just put on host queue `on`: the card clock's
    /// signal follows them, which ends the queue's idle stretch (and the
    /// card's, if the other queue was idle too).
    pub(super) fn card_sent(&self, on: usize) {
        let Some(card) = self.card_clock() else {
            return;
        };
        let _zone = crate::submitzones::within(crate::submitzones::Kind::Host);
        card.sent(on, |fence, at| {
            // SAFETY: our queue and the clock's fence.
            let _ = unsafe { self.queues[on].Signal(fence, at) };
        });
    }
}

#[cfg(test)]
mod pass26a_queue_sends_tests {
    use super::*;

    #[derive(Clone)]
    enum FakeOp {
        Exec(Range<usize>),
        Signal,
        LaunchRt,
    }

    #[test]
    fn cross_op_prefetch_bridges_rt_launches_and_already_closed_mid_into_post() {
        // Simulates PRE (0..4) -> Signal -> LaunchRt(CMP1) -> MID (4..5, 0 closes) ->
        // Signal -> LaunchRt(CMP2) -> POST (5..7, CL_b at list_index 6 unclosed).
        let upcoming = VecDeque::from(vec![
            FakeOp::Signal,
            FakeOp::LaunchRt,
            FakeOp::Exec(4..5),
            FakeOp::Signal,
            FakeOp::LaunchRt,
            FakeOp::Exec(5..7),
        ]);
        let close_list_indices = [6usize];
        let plan = plan_cross_op_prefetch(
            &upcoming,
            0..4,
            0,
            |o| match o {
                FakeOp::Exec(r) => Some(r.clone()),
                _ => None,
            },
            |cur, end_excl| {
                let mut e = cur;
                while e < close_list_indices.len() && close_list_indices[e] < end_excl {
                    e += 1;
                }
                e
            },
            4,
        )
        .expect("must bridge PRE->Signal->CMP1->MID->Signal->CMP2 into POST CL_b");
        assert_eq!(plan.bridge_ops, 5);
        assert_eq!(plan.prefetch_close_end, 1);
        assert_eq!(
            plan.active_alloc_span,
            0..5,
            "allocator disjointness check must cover BOTH PRE (0..4) and bridged MID (4..5)"
        );

        // If MID itself has a pending DeferredClose (idx 4), stop at MID instead of skipping it!
        let mid_unclosed = [4usize, 6usize];
        let plan_mid = plan_cross_op_prefetch(
            &upcoming,
            0..4,
            0,
            |o| match o {
                FakeOp::Exec(r) => Some(r.clone()),
                _ => None,
            },
            |cur, end_excl| {
                let mut e = cur;
                while e < mid_unclosed.len() && mid_unclosed[e] < end_excl {
                    e += 1;
                }
                e
            },
            4,
        )
        .expect("must target unclosed MID first");
        assert_eq!(plan_mid.bridge_ops, 2);
        assert_eq!(plan_mid.prefetch_close_end, 1);
        assert_eq!(plan_mid.active_alloc_span, 0..4);

        // Zero pending closes remaining -> returns None.
        let plan_none = plan_cross_op_prefetch(
            &upcoming,
            0..4,
            1,
            |o| match o {
                FakeOp::Exec(r) => Some(r.clone()),
                _ => None,
            },
            |cur, _| cur,
            4,
        );
        assert_eq!(plan_none, None);
    }
}
