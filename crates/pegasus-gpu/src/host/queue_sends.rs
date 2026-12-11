//! Putting lists on the host queues and the queues' fences behind them.
//!
//! A submission's lists go in one `ExecuteCommandLists` call unless the
//! submission is cut into groups (`submit_rules::Cuts`): each group then
//! gets its own call followed by a signal of the queue's fence, and the
//! rest goes in a last call followed by the submission's own signal. What
//! is put in one call is never split, and calls are never merged here.

use std::sync::atomic::Ordering::Release;

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12Fence, ID3D12GraphicsCommandList,
};
use windows::core::{Interface, Result as HResult};

use super::submit_rules::{group_calls, rest_from};
use super::{COPY_WAITS, Host, end_on_gpu_failure};
use crate::cardzones;
use crate::queues::{self as q, COMPUTE, MAIN};

/// Lists as `ExecuteCommandLists` takes them.
type Lists = [Option<ID3D12CommandList>];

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

    /// Puts `lists` on host queue `on` cut at `ends` (rising places in
    /// `lists`, each below its length): a call per group, each followed by
    /// a signal, made even for a group with no list; then the rest as
    /// [`Host::send_lists`] puts it. Returns the groups' fence values in
    /// order and the last one. A group's value is reached once the card has
    /// run everything put on the queue up to it, so a bottom-of-pipe write
    /// at the end of its last list counts from there.
    pub(super) fn send_groups(
        &self,
        values: &mut [u64; 2],
        on: usize,
        lists: &Lists,
        group_ends: &[usize],
    ) -> HResult<(Vec<u64>, u64)> {
        crate::pegasus_submit::drain();
        let mut signals = Vec::with_capacity(group_ends.len());
        for group in group_calls(group_ends) {
            cardzones::sending(self, on);
            self.put_on_queue(on, &lists[group]);
            signals.push(self.signal(values, on)?);
            q::marked(on);
        }
        let rest = &lists[rest_from(group_ends)..];
        let last = self.send_lists(values, on, rest)?;
        Ok((signals, last))
    }

    /// Runs a submission prepared for the `pegasus-submit` thread, on that
    /// thread: the wait for the copy queue if the card has not got there,
    /// the groups each with its signal, the rest, the final signal. Every
    /// fence value was taken under the submission lock beforehand.
    pub(crate) fn execute_async_packet(&self, packet: crate::pegasus_submit::SubmitPacket) {
        let on = packet.queue;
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
            for (group, &signal) in group_calls(&packet.ends).zip(&packet.marks) {
                if let Some(slot) = &packet.sent_slot {
                    slot.record(self, on);
                }
                self.put_on_queue(on, &packet.lists[group]);
                // SAFETY: our queue and its fence; this thread alone signals it now.
                unsafe { self.queues[on].Signal(&self.fences[on], signal) }?;
                q::marked(on);
            }
            let rest = &packet.lists[rest_from(&packet.ends)..];
            if let [_, ..] = rest {
                if let Some(slot) = &packet.sent_slot {
                    slot.record(self, on);
                }
                self.put_on_queue(on, rest);
            }
            q::sent(on, false);
            // SAFETY: as above; `final_fence` is above every value before it.
            unsafe { self.queues[on].Signal(&self.fences[on], packet.final_fence) }?;
            Ok(())
        });
        if let Err(e) = put {
            end_on_gpu_failure(format_args!(
                "async submission failed on host queue {on} ({e})"
            ));
        }
        self.signalled[on].store(packet.final_fence, Release);
        if packet.deferred_sends {
            self.sends_at.store(packet.final_fence, Release);
        }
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
