//! Putting lists on the host queues and the queues' fences behind them.
//!
//! A submission's lists go in one `ExecuteCommandLists` call unless the
//! submission is cut into groups (`submit_rules::Cuts`): each group then
//! gets its own call followed by a signal of the queue's fence, and the
//! rest goes in a last call followed by the submission's own signal. What
//! is put in one call is never split, and calls are never merged here.

use std::sync::atomic::{AtomicU64, Ordering::Release};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12Fence, ID3D12GraphicsCommandList,
};
use windows::core::{Interface, Result as HResult};

use super::{COPY_WAITS, Host, end_on_gpu_failure};
use crate::cardzones;
use crate::pegasus_async::SubmitOp;
use crate::queues::{self as q, COMPUTE, MAIN};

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
        // SAFETY: the lists are closed and the queue is ours.
        unsafe { self.queues[on].ExecuteCommandLists(lists) };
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
        let mut ramp_pending = crate::perf_flags::opt_early_kick()
            && crate::chronos::should_early_kick(crate::chronos::current_regime(), after_idle);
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
                    COPY_WAITS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    cardzones::behind(on, cardzones::WAIT_COPY);
                }
            }
            for op in packet.ops {
                match op {
                    SubmitOp::MainExec(range) => {
                        if !range.is_empty() {
                            // Feed bounded chunks onto the GPU as soon as their deferred
                            // micro-streams finish closing so later closes overlap with GPU work.
                            // Under Phase 3 (`PEGASUS_FG_PARALLEL_REPLAY=1`), `finish_before` fans
                            // out `>= 2` disjoint `DeferredClose` items across `2..=4` persistent
                            // replay workers and joins before `ExecuteCommandLists` (preserving
                            // exact `0..N` command-list order).
                            let chunk_limit = crate::pegasus_coalesce::effective_exec_chunk_lists();
                            let use_ramp = ramp_pending;
                            if use_ramp && range.len() > 2 && chunk_limit > 1 {
                                crate::pegasus_coalesce::note_early_kick();
                            }
                            ramp_pending = false;
                            let mut chunks = crate::pegasus_coalesce::exec_chunks_ramp(
                                range,
                                chunk_limit,
                                use_ramp,
                            );
                            if let Some(first_chunk) = chunks.next() {
                                crate::pegasus_coalesce::DeferredClose::finish_before(
                                    &mut deferred_closes,
                                    &mut close_cursor,
                                    first_chunk.end,
                                );
                                let mut cur_chunk = first_chunk;
                                loop {
                                    let next_chunk = chunks.next();
                                    let next_end = next_chunk.as_ref().map(|next| {
                                        crate::pegasus_coalesce::DeferredClose::slice_end_before(
                                            &deferred_closes,
                                            close_cursor,
                                            next.end,
                                        )
                                    });
                                    let prefetched_end = {
                                        let in_flight = next_end.and_then(|end| {
                                            if end > close_cursor {
                                                let active_allocs = packet
                                                    .list_allocators
                                                    .get(cur_chunk.clone())
                                                    .unwrap_or(&[0]);
                                                crate::pegasus_coalesce::DeferredClose::try_start_prefetch(
                                                    &mut deferred_closes[close_cursor..end],
                                                    active_allocs,
                                                )
                                            } else {
                                                None
                                            }
                                        });
                                        if let Some(slot) = &packet.sent_slot {
                                            slot.record(self, on);
                                        }
                                        self.put_on_queue(on, &packet.lists[cur_chunk]);
                                        if let Some(guard) = in_flight {
                                            guard.join();
                                            next_end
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
                    }
                    SubmitOp::LaunchRt(batch) => {
                        crate::pegasus_async::launch(batch, &self.fences[on], &self.copy_fence)?;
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
        // SAFETY: the list is closed, the queue ours, the fence the caller's.
        unsafe {
            graphics.ExecuteCommandLists(&[Some(list.cast()?)]);
            graphics.Signal(fence, value)?;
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
        // SAFETY: closed list, dedicated direct present queue, live fences.
        unsafe {
            self.present_queue.Wait(&self.fences[MAIN], pre_main)?;
            self.present_queue
                .ExecuteCommandLists(&[Some(list.cast()?)]);
            self.present_queue.Signal(&self.present_sync_fence, pfv)?;
            self.queues[MAIN].Wait(&self.present_sync_fence, pfv)?;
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
    pub(super) fn drain_present_queue(&self) {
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
