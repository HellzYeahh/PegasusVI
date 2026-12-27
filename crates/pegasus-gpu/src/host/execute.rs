//! The ways host lists reach the card, around [`Host::submit`]: run and
//! waited for (`execute`, `execute_on`), sent ahead as a flight the relay
//! lands later (`execute_late`), and the layer's own present copy sent as a
//! flight (`execute_own`). Also what every submission does before it
//! starts: the sweep, and waiting for flights to land (`settle`).

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Relaxed};

use super::blocking::{flying, merge_copy_spans, merge_spans};
use super::clock::{now_ms, tick};
use super::crossing::{LazyTouch, QueueReach, TexUse};
use super::line::{
    LATE_MOST, LATE_STATS, LINE_MOVED, Late, Line, RELAY_MOVED, Sent, SentAhead, WHY_MOST,
    closed_in_line, in_air_changed, line, sending_ahead,
};
use super::relay::{late_threads, relay_wait};
use super::{
    Host, HostList, end_on_gpu_failure, enter_submit_guard, note_submit_phase,
    should_sweep_before_submit, submitter_working,
};
use windows::core::Interface;

use crate::queue::Written;
use crate::queues::{self, COMPUTE, MAIN};
use crate::submitzones::{self as zones, Place};

/// A sent submission as the line keeps it: its host lists, detached from
/// the title's, and the order they ran in; with the bottom-of-pipe writes
/// it makes when it lands, which go in the line right behind it.
fn into_flight(
    done: Sent,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
) -> (SentAhead, Vec<(usize, Written, usize, u64)>) {
    let flight = SentAhead {
        number: done.number,
        queue: done.queue,
        fence: done.fence,
        async_rt_fence: done.async_rt_fence,
        lists,
        order,
        card: done.card,
        back: done.back,
        closed: done.closed,
        backs: done.backs,
        touch: done.touch,
        layers: done.layers,
        sent_at: done.sent_at,
        sent_slot: done.sent_slot,
    };
    (flight, done.writes)
}

thread_local! {
    #[allow(clippy::type_complexity)]
    static FLIGHT_SPAN_SCRATCH: RefCell<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Pure predicate deciding whether `execute_late` should apply `WHY_MOST`
/// backpressure after enqueueing a flight onto `LINE`.
#[inline]
pub(super) const fn should_backpressure_in_air(lists_in_air: usize) -> bool {
    lists_in_air >= LATE_MOST
}

impl Host {
    /// Runs closed lists on the graphics queue and waits for them; with
    /// [`sending_ahead`], everything sent to the card before them lands first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        self.execute_on(runs, MAIN);
    }

    /// Runs closed lists on host queue `queue` (`crate::queues`) and waits
    /// for them.
    pub(crate) fn execute_on(&self, runs: &[&HostList], queue: usize) {
        let _ = self.submit(runs, false, false, queue, [0; 2]);
    }

    /// Sends host lists taken from the title's (`lists`, run in `order`)
    /// to host queue `on` without waiting for them, behind the flights
    /// whose fence values `behind` names per host queue (those whose
    /// bottom-of-pipe writes met the title's waits before them). They join
    /// the line of flights and land with the others at the next point where
    /// their work can be seen ([`sending_ahead`]); their lists are reset and kept
    /// for reuse then, as a queue does with the lists it ran.
    pub(crate) fn execute_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        on: usize,
        behind: [u64; 2],
    ) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        let _zones = zones::enter(Place::Join);
        late_threads();
        let runs: Vec<&HostList> = order.iter().map(|&at| lists[at].host()).collect();
        let outcome = self.submit(&runs, true, false, on, behind);
        drop(runs);
        let Some((held, submit_lock_hold, sent)) = outcome else {
            // (A submission sent ahead always comes back: not reached.)
            crate::list::recycle(lists, &order);
            return;
        };
        let count = order.len();
        let (flight, writes) = into_flight(sent, lists, order);
        let has_writes =
            !flight.back.is_empty() || !flight.backs.is_empty() || !flight.closed.is_empty();
        let crowded = if !has_writes {
            let mut guard = line();
            guard.lists += count;
            guard.line.push(Late::Run(flight));
            guard.line.extend(
                writes
                    .into_iter()
                    .map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)),
            );
            should_backpressure_in_air(guard.lists)
        } else {
            FLIGHT_SPAN_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let (new_spans, new_owners) = &mut *scratch;
                new_spans.clear();
                new_owners.clear();
                // Pre-collect the flight's declared ranges, read-backs, and closed
                // card copies before acquiring `LINE`.
                for (copy, spans) in &flight.back {
                    let owner = Arc::as_ptr(copy) as usize;
                    for &(from, to) in spans {
                        if from < to {
                            new_spans.push((from, to));
                            new_owners.push((owner, from, to));
                        }
                    }
                }
                for &(from, to) in &flight.backs {
                    if from < to {
                        new_spans.push((from, to));
                        new_owners.push((0, from, to));
                    }
                }
                for (owner, from, to) in closed_in_line(&flight.closed) {
                    if from < to {
                        new_spans.push((from, to));
                        new_owners.push((owner, from, to));
                    }
                }
                let mut guard = line();
                let Line {
                    line: items,
                    written,
                    written_by_owner: owners,
                    lists: in_air,
                    ..
                } = &mut *guard;
                if !new_spans.is_empty() {
                    merge_spans(written, new_spans.iter().copied());
                    merge_copy_spans(owners, new_owners.iter().copied());
                    in_air_changed(written, owners);
                }
                *in_air += count;
                items.push(Late::Run(flight));
                items.extend(
                    writes
                        .into_iter()
                        .map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)),
                );
                should_backpressure_in_air(*in_air)
            })
        };
        LATE_STATS[0].fetch_add(1, Relaxed);
        RELAY_MOVED.notify_one();
        // The flight is already queued in FIFO order on `LINE` and its fence
        // values are published, so release `HOST_SUBMIT_LOCK` BEFORE waiting on
        // `WHY_MOST` backpressure — keeping `Present` (`execute_own`) and other
        // queue callers unblocked while older flights land.
        drop(held);
        drop(submit_lock_hold);
        zones::to(Place::Most);
        if crowded {
            // Until fewer are in the air, not until none are.
            relay_wait(WHY_MOST, |now| !should_backpressure_in_air(now.lists));
        } else {
            LINE_MOVED.notify_one();
        }
        // The lander resets the lists of landed flights (each landing wakes
        // it): not this thread, which the frame waits for, nor the relay,
        // whose landings every settle waits for.
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`sending_ahead`]): not waited for, landed with the others.
    /// `textures` are the title textures it reads, so that a compute flight
    /// writing one finishes first. Returns `(submission_number, main_fence_value)`.
    /// The caller keeps the list, unreset, until `submission_number` has finished,
    /// and can pace future presents against `main_fence_value` on `fences[MAIN]`.
    /// Synchronously settles all pending flights, drains `MAIN`/`COMPUTE`, executes a closed
    /// non-FG present/capture list on `Host::present_queue` (required by D3D12 whenever the
    /// swap chain is associated with `present_queue`), waits for GPU completion, and lands
    /// any `cardzones` timestamps (`F10` diagnostic snapshots).
    pub(super) fn execute_present_sync(&self, list: &HostList) {
        let mut held = self.lock_submitted();
        self.settle(&mut held, super::WHY_SYNC);
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2_000);
        for q in [MAIN, COMPUTE] {
            let target = held[q];
            if target == 0 {
                continue;
            }
            let mut spins = 128u32;
            let mut yields = 8u32;
            // SAFETY: live queue fence queried within bounded deadline.
            while unsafe { self.fences[q].GetCompletedValue() } < target
                && std::time::Instant::now() < deadline
            {
                if spins > 0 {
                    spins -= 1;
                    std::hint::spin_loop();
                } else if yields > 0 {
                    yields -= 1;
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
            }
        }
        let exec_res: windows::core::Result<()> = (|| {
            let cmd = list.list.cast()?;
            // SAFETY: closed list executed exclusively on the swap chain's associated queue.
            unsafe {
                self.present_queue.ExecuteCommandLists(&[Some(cmd)]);
            }
            Ok(())
        })();
        if let Err(e) = exec_res {
            end_on_gpu_failure(format_args!(
                "synchronous present list could not be cast/submitted on present_queue ({e})"
            ));
        }
        self.drain_present_queue();
        if crate::diag_snapshot::is_recording() || list.card_zones.has_marks() {
            let mut layers = crate::cardzones::layers_sent(1, MAIN);
            crate::cardzones::layers_landed(&mut layers, 0, crate::cardzones::Sending::default());
            crate::cardzones::landed(MAIN, list, crate::cardzones::Sending::default());
            crate::cardzones::layers_landed(&mut layers, 1, crate::cardzones::Sending::default());
        }
        crate::cardzones::layers_unread();
    }

    pub(super) fn execute_own(
        &self,
        list: &HostList,
        textures: impl IntoIterator<Item = usize>,
        on_present_queue: bool,
    ) -> (u64, u64) {
        late_threads();
        let started = enter_submit_guard();
        let mut held = self.lock_submitted();
        let was_working = submitter_working(true);
        note_submit_phase(1, 1);
        self.sweep(&mut held, true);
        let number = started.advance_started();
        queues::submitted(MAIN);
        self.object_send(number, None);
        let mut reads = QueueReach {
            from: held[MAIN],
            ..QueueReach::default()
        };
        let compute_sent = self.signalled[COMPUTE].load(Acquire);
        if compute_sent > 0 {
            // Narrow untold present waits: if the GPU compute queue has already
            // completed every signalled fence, skip building `reads.textures` and
            // issuing a redundant cross-queue wait.
            let compute_idle = queues::narrow_untold_waits_enabled()
                // SAFETY: querying our live D3D12 compute fence.
                && unsafe { self.fences[COMPUTE].GetCompletedValue() } >= compute_sent;
            if compute_idle {
                queues::note_narrowed_wait();
            } else {
                for texture in textures {
                    reads.textures.insert(
                        texture,
                        TexUse {
                            bracket: true,
                            write: false,
                        },
                    );
                }
                self.graphics_lists(&reads, 0);
            }
        }
        let fence = zones::host(|| {
            if on_present_queue {
                self.send_list_on_present(&mut held, &list.list)
            } else {
                self.send_lists(&mut held, MAIN, &[list.list.cast().ok()])
            }
        });
        self.card_sent(MAIN);
        let fence = fence.unwrap_or_else(|e| {
            end_on_gpu_failure(format_args!(
                "the present's copy could not be sent and followed by a signal ({e})"
            ))
        });
        let sent_layers = crate::cardzones::layers_sent(1, MAIN);
        let way = crate::cardzones::sent_at();
        note_submit_phase(0, 0);
        submitter_working(was_working);
        let flight = SentAhead {
            number,
            queue: MAIN,
            fence,
            async_rt_fence: 0,
            lists: Default::default(),
            order: Default::default(),
            card: None,
            back: Default::default(),
            closed: Default::default(),
            backs: Default::default(),
            touch: Some(LazyTouch::Built(Box::new(reads))),
            layers: sent_layers,
            sent_at: way,
            sent_slot: None,
        };
        {
            let mut guard = line();
            guard.lists += 1;
            guard.line.push(Late::Run(flight));
        }
        LATE_STATS[0].fetch_add(1, Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(held);
        (number, fence)
    }

    /// Before a submission counts as started, under the submission lock
    /// (`_held`): the sweep ([`super::sweep`]) lets go of what no list names
    /// any more. At once when no flight is in the air (one submission a
    /// frame, the present's, finds none); with flights in the air only
    /// once they have stayed up past `SWEEP_SETTLE_MS`, and then without
    /// waiting for the card: what the sweep lets go of is guarded by idle
    /// frames, reference counts and retirement behind the flights.
    pub(super) fn sweep(&self, _held: &mut [u64; 2], late: bool) {
        tick();
        let behind = late && flying();
        static LAST_SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let at = now_ms();
        if !should_sweep_before_submit(behind, at, LAST_SWEPT.load(Relaxed)) {
            return;
        }
        super::sweep();
        LAST_SWEPT.store(now_ms(), Relaxed);
    }

    /// Waits until the relay has landed every flight in the air ([`sending_ahead`])
    /// and is landing none, so that title memory, fences and bottom-of-pipe
    /// values read as after a synchronous submission. The caller holds the
    /// submission lock (`_held`), which the landing never takes; `why` is a
    /// `WHY_` place. Returns at once when nothing flies.
    pub(super) fn settle(&self, _held: &mut [u64; 2], why: usize) {
        crate::pegasus_submit::drain();
        if !sending_ahead() {
            crate::pegasus_async::wait_idle();
            return;
        }
        let _traced = pegasus_tracy::zone!("settle: every flight landed", "why {why}");
        let _waiting = crate::vmcalls::enter(crate::vmcalls::SubmitPhase::RelayWaiting);
        relay_wait(why, |line| line.line.is_empty() && !line.settling);
        crate::pegasus_async::wait_idle();
    }

    /// Acquires `self.submitted` with zero-cost-when-OFF Inquisitor lock-wait and
    /// lock-owner tracking (`HOST_SUBMIT_LOCK`), preserving the exact caller `file:line`.
    #[inline]
    #[track_caller]
    pub(super) fn lock_submitted(&self) -> SubmittedGuard<'_> {
        let guard = {
            let _lock_wait = pegasus_core::inquisitor::lock_wait_begin("HOST_SUBMIT_LOCK");
            self.submitted.lock().unwrap_or_else(|e| e.into_inner())
        };
        let _hold = pegasus_core::inquisitor::lock_acquired("HOST_SUBMIT_LOCK");
        SubmittedGuard { guard, _hold }
    }
}

/// RAII guard pairing `Host::submitted` mutex ownership with its Inquisitor
/// `HOST_SUBMIT_LOCK` owner record (drops the mutex guard before releasing the owner slot).
pub(super) struct SubmittedGuard<'a> {
    guard: std::sync::MutexGuard<'a, [u64; 2]>,
    _hold: pegasus_core::inquisitor::LockHoldGuard,
}

impl std::ops::Deref for SubmittedGuard<'_> {
    type Target = [u64; 2];
    #[inline]
    fn deref(&self) -> &[u64; 2] {
        &self.guard
    }
}

impl std::ops::DerefMut for SubmittedGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u64; 2] {
        &mut self.guard
    }
}

#[cfg(test)]
mod execute_unit_tests {
    use super::{LATE_MOST, should_backpressure_in_air};

    #[test]
    fn late_most_threshold_holds_multi_frame_4x_lod_bursts_without_premature_stall() {
        // 4x LOD heavy city scenes emit ~49 lists/frame; LATE_MOST must comfortably
        // hold multiple frames in flight before applying WHY_MOST backpressure.
        const { assert!(LATE_MOST >= 256) };
        assert!(!should_backpressure_in_air(0));
        assert!(!should_backpressure_in_air(49));
        assert!(!should_backpressure_in_air(LATE_MOST - 1));
        assert!(should_backpressure_in_air(LATE_MOST));
        assert!(should_backpressure_in_air(LATE_MOST + 16));
    }
}
