//! How the host's queues are kept in order against each other: the
//! graphics and compute queues, the copy queue that carries uploads, and
//! the graphics queue's tile mappings. Every wait put on a queue here is a
//! GPU-side `Wait` on another queue's fence; nothing blocks the CPU.
//!
//! Each queue remembers the highest value it was told to wait for, so a
//! second wait for the same work is never put on it. Those notes are kept
//! under a lock that is held until the `Wait` is on the queue: whatever any
//! thread sends after the lock is let go is behind the wait.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;

use super::crossing::{QueueReach, across};
use super::line::{Late, QUEUE_ORDER, RELAY_FETCH, line};
use super::submit_rules::{furthest, must_wait, send_waits_for};
use super::{
    COPIES_UNSIGNALLED, COPY_COUNTS, COPY_SIGNAL_COUNT, COPY_SIGNAL_LOCK, COPY_SIGNALLED_SEQ,
    COPY_WAITS, COPY_WORK_SEQ, Host, end_on_gpu_failure,
};
use crate::queues::{self as q, COMPUTE, MAIN};
use crate::{cardzones, pieces};

/// Stack-inline capacity for collecting in-flight queue summaries in [`Host::flights`].
const INLINE_FLIGHTS: usize = 64;

/// Collects matching flights into a stack-inline array up to [`INLINE_FLIGHTS`],
/// spilling to a `Vec` only if more than [`INLINE_FLIGHTS`] flights are
/// simultaneously in the air, then calls `f` with the slice (or returns `None`
/// if empty).
fn with_collected_flights<'a, T: 'a, R>(
    iter: impl IntoIterator<Item = (u64, Option<&'a T>)>,
    f: impl FnOnce(&[(u64, Option<&'a T>)]) -> R,
) -> Option<R> {
    let mut stack = [(0u64, None); INLINE_FLIGHTS];
    let mut len = 0usize;
    let mut heap: Option<Vec<(u64, Option<&'a T>)>> = None;
    for item in iter {
        if let Some(vec) = heap.as_mut() {
            vec.push(item);
        } else if len < INLINE_FLIGHTS {
            stack[len] = item;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(INLINE_FLIGHTS * 2);
            vec.extend_from_slice(&stack);
            vec.push(item);
            heap = Some(vec);
        }
    }
    match &heap {
        Some(vec) => Some(f(vec.as_slice())),
        None if len > 0 => Some(f(&stack[..len])),
        None => None,
    }
}

/// Atomically raises `watermark` to `sent` if strictly greater, returning
/// `Some(sent)` iff this call advanced the watermark.
#[inline]
fn advance_copy_wait(watermark: &AtomicU64, sent: u64) -> Option<u64> {
    if sent <= watermark.load(Acquire) {
        return None;
    }
    let prev = watermark.fetch_max(sent, AcqRel);
    (sent > prev).then_some(sent)
}

/// A riding submission normally publishes sends at its final signal.
/// A launch before the first MAIN list reuses the previous MAIN signal,
/// which precedes any tile updates just issued. Prepended lists shift
/// launches past a fresh producer signal in the RT planner.
fn defer_sends<T>(ahead: usize, events: &[crate::pegasus_async::RtEvent<T>]) -> bool {
    ahead != 0
        || !events
            .iter()
            .any(|event| matches!(event, crate::pegasus_async::RtEvent::Launch { pos: 0, .. }))
}

impl Host {
    /// Puts host queue `queue` behind the other host queue's fence at
    /// `value` (a value already signalled there), counted for `why` (a
    /// `WHY_` place of `crate::queues`). Nothing is put on the queue if it
    /// already waits for that much or the fence is there: then `false`.
    pub(super) fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        let other = q::other(queue);
        let mut told = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: reads the fence's completed value, nothing more.
        let reached = || unsafe { self.fences[other].GetCompletedValue() };
        if !must_wait(value, told[queue], reached) {
            return false;
        }
        crate::pegasus_submit::drain();
        // SAFETY: both are ours; `value` was signalled on the other queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[other], value) } {
            end_on_gpu_failure(format_args!(
                "a host queue could not be told to wait for the other ({e})"
            ));
        }
        told[queue] = value;
        self.waited_mirror[queue].store(value, Release);
        q::waited(queue, why);
        cardzones::behind(queue, cardzones::WAIT_OTHER);
        // The card's clock counts the queue as standing from the end of
        // what it holds until the other queue gets to `value`.
        if let Some(card) = self.card_clock() {
            card.wait_put(queue, value);
        }
        true
    }

    /// The other queue's fence value that the title's own waits already
    /// put a submission to `queue` behind: the highest that any submission
    /// to that queue was given in `after` (per host queue), this one's
    /// included. Work above it on the other queue the title did not order
    /// against this submission.
    pub(super) fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let asked = after[q::other(queue)];
        let before = self.ordered[queue].fetch_max(asked, AcqRel);
        before.max(asked)
    }

    /// Whether host queue `of` signalled work above `floor` that the card
    /// may not have finished. Takes no lock.
    pub(super) fn has_flights(&self, of: usize, floor: u64) -> bool {
        let newest = self.signalled[of].load(Acquire);
        if newest <= floor {
            return false;
        }
        // SAFETY: reads the fence's completed value, nothing more.
        let finished = unsafe { self.fences[of].GetCompletedValue() };
        newest > finished.max(floor)
    }

    /// Hands `f` the flights of host queue `of` still in the air above
    /// `floor`, oldest first, each with what it touches (`None` if not
    /// known), and the value of `of`'s fence that the other queue already
    /// waits for. Runs under the line's lock; `None` without such flights.
    pub(super) fn flights<T>(
        &self,
        of: usize,
        known_reached: u64,
        f: impl FnOnce(&[(u64, Option<&QueueReach>)], u64) -> T,
    ) -> Option<T> {
        let newest = self.signalled[of].load(Acquire);
        if newest <= known_reached {
            return None;
        }
        // SAFETY: reads the fence's completed value, nothing more.
        let finished = unsafe { self.fences[of].GetCompletedValue() };
        let above = finished.max(known_reached);
        if newest <= above {
            return None;
        }
        let told = self.waited_mirror[q::other(of)].load(Acquire);
        let held = line();
        let matching = held.line.iter().filter_map(|item| match item {
            Late::Run(flight) if flight.queue == of && flight.fence > above => {
                Some((flight.fence, flight.touch_ref()))
            }
            _ => None,
        });
        with_collected_flights(matching, |air| f(air, told))
    }

    /// Before the layer sends something of its own to the graphics queue
    /// (title bytes, textures, tile mappings, copies on the card): the
    /// graphics queue goes behind the newest compute flight in the air, as
    /// what the title's shaders reach through views picked from a heap is
    /// not known. `touches` says whether a flight is known to touch what
    /// the send writes; if none is, the wait is counted as one the layer
    /// could not tell about, by `kind` (a `SEND_` place). The send is noted
    /// for the compute queue ([`Host::sends_signal`]).
    pub(super) fn graphics_send(&self, kind: usize, touches: impl Fn(&QueueReach) -> bool) {
        self.sends_made.store(true, Relaxed);
        // Before the first compute submission no flight can need a wait.
        // Still publish this send so that first submission will see it.
        if self.signalled[COMPUTE].load(Acquire) == 0 {
            return;
        }
        let found = self.flights(COMPUTE, 0, |air, told| send_waits_for(air, told, &touches));
        let Some(Some((newest, named))) = found else {
            return;
        };
        let why = if named { q::WHY_SEND } else { q::WHY_UNTOLD };
        if self.order(MAIN, newest, why) && !named {
            q::untold_send(kind);
        }
    }

    /// Once a submission's sends to the graphics queue are on it (if it
    /// made any): the graphics fence is signalled behind them, and every
    /// compute submission from here on waits for that value
    /// ([`Host::compute_waits`]).
    /// Returns true if the submission's final signal will publish the sends.
    pub(super) fn sends_signal<T>(
        &self,
        submitted: &mut [u64; 2],
        ride: bool,
        ahead: usize,
        events: &[crate::pegasus_async::RtEvent<T>],
    ) -> bool {
        if !self.sends_made.swap(false, Relaxed) {
            return false;
        }
        if ride && defer_sends(ahead, events) {
            return true;
        }
        // A newer immediate MAIN mark cannot overtake any older packet,
        // even on the first non-riding (e.g. compute) submission.
        crate::pegasus_submit::drain();
        match self.signal(submitted, MAIN) {
            Ok(value) => self.sends_at.store(value, Release),
            Err(e) => end_on_gpu_failure(format_args!(
                "the sends to the graphics queue could not be followed by a signal ({e})"
            )),
        }
        false
    }

    /// Before a graphics submission whose lists touch `g` goes to the
    /// card: behind the compute flights they share something with, and
    /// behind all of them where the layer moves a texture to a copy layout
    /// that a flight may read unseen. `floor` is what the title's waits
    /// already order them behind ([`Host::title_ordered`]).
    pub(super) fn graphics_lists(&self, g: &QueueReach, floor: u64) {
        let meeting = self.flights(COMPUTE, floor, |air, told| {
            across(MAIN, g, air, told, floor)
        });
        let Some((shared, unseen)) = meeting else {
            return;
        };
        self.order(MAIN, shared, q::WHY_SHARED);
        if let Some((newest, textures)) = unseen {
            let put = self.order(MAIN, newest, q::WHY_UNTOLD);
            q::untold_textures(MAIN, textures, put);
        }
    }

    /// Before a compute submission goes to the card: one wait on the
    /// graphics queue, for the furthest of `title` (what the title's waits
    /// ask), everything sent so far for a `setup` list, the layer's last
    /// sends, and, given what the lists touch (`c`), the graphics flights
    /// above `base` they share something with or may read unseen. Without
    /// `c` (no graphics flight above `base`, so none is looked at) only
    /// the first three count.
    pub(super) fn compute_waits(&self, c: Option<&QueueReach>, title: u64, base: u64, setup: bool) {
        let all_sent = setup.then(|| self.signalled[MAIN].load(Acquire));
        let sends = self.sends_at.load(Acquire);
        let mut shared = None;
        let mut unseen = None;
        if let Some(c) = c
            && let Some((met, untold)) =
                self.flights(MAIN, base, |air, told| across(COMPUTE, c, air, told, base))
        {
            shared = Some(met);
            unseen = untold;
        }
        let (value, why) = furthest(title, all_sent, sends, shared, unseen.map(|(at, _)| at));
        let put = self.order(COMPUTE, value, why);
        if crate::pegasus_async::is_active() {
            crate::pegasus_async::direct_wait_pending(&self.queues[COMPUTE], COMPUTE);
        }
        if let Some((_, textures)) = unseen
            && textures != [0; 2]
        {
            q::untold_textures(COMPUTE, textures, put && why == q::WHY_UNTOLD);
        }
    }

    /// A compute submission goes behind the relay's newest fetch of card
    /// copies' pieces on the graphics queue ([`RELAY_FETCH`]) unless the
    /// card ran it: a wait on the relay's fence. The caller holds
    /// [`QUEUE_ORDER`] until the lists are on the queue, so that a fetch is
    /// either behind them or ahead of them. (The card's clock counts the
    /// compute queue as running while it stands here.)
    pub(super) fn queue_behind_fetch(&self) {
        let wanted = {
            let mut newest = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
            match newest.as_mut() {
                Some(fetch) if fetch.told < fetch.value => {
                    fetch.told = fetch.value;
                    Some((fetch.fence.clone(), fetch.value))
                }
                _ => None,
            }
        };
        let Some((fence, mark)) = wanted else { return };
        // SAFETY: reads the fence's completed value, nothing more.
        if unsafe { fence.GetCompletedValue() } >= mark {
            return;
        }
        // SAFETY: our queue; the relay signals `mark` on the graphics queue.
        if let Err(e) = unsafe { self.queues[COMPUTE].Wait(&fence, mark) } {
            end_on_gpu_failure(format_args!(
                "the compute queue could not be told to wait for the relay's fetch ({e})"
            ));
        }
        q::waited(COMPUTE, q::WHY_FETCH);
        cardzones::behind(COMPUTE, cardzones::WAIT_FETCH);
    }

    /// Issue one sparse batch under the submission lock. A deferred packet
    /// can own the copy wait already recorded in copy_waited. Put it on the
    /// queue before testing that watermark or issuing any mapping.
    pub(crate) fn tiles_send(&self, geometry: bool, put: impl FnOnce(&ID3D12CommandQueue)) {
        crate::pegasus_submit::drain();
        if geometry {
            // Preserve the geometry handoff for both new and NULL ranges.
            // Shared uploads themselves now follow these mappings on MAIN.
            self.behind_copies(MAIN);
        }
        // Bindless compute reach and offloaded AS writes are not enumerated
        // by the upload records. Guard pending users in either direction of
        // a mapping change, and publish this send to later compute work.
        //
        // `UpdateTileMappings` submits an out-of-band WDDM paging-engine page-table
        // update on `MAIN`: a GPU-only `q_main.Wait(&rt_fence)` is insufficient while
        // `ASYNC_RT` still has in-flight work touching reserved RT buffers (`positions' pool`
        // or `block of title structure memory`, triggering D3D12 ERROR id=1047 and live
        // WDDM cross-queue page-table races). Drain `ASYNC_RT` to idle first (lock-free
        // no-op when `ASYNC_RT` has already completed).
        self.graphics_send(q::SEND_TILES, |_| false);
        if crate::pegasus_async::is_active() {
            crate::pegasus_async::wait_idle();
        }
        crate::submitzones::host(|| put(&self.queues[MAIN]));
        if geometry {
            self.tiles_mapped_on_graphics();
        }
    }

    /// Signal after all geometry changes, including NULL-only batches. No
    /// subsequent copy can wait on the signal until it is on MAIN.
    fn tiles_mapped_on_graphics(&self) {
        let next = self.tiles_sent.load(Relaxed) + 1;
        // SAFETY: our queue and our fence.
        let signalled = unsafe { self.queues[MAIN].Signal(&self.tiles_fence, next) };
        if let Err(e) = signalled {
            end_on_gpu_failure(format_args!(
                "the tile mappings' fence could not be signalled on the graphics queue ({e})"
            ));
        }
        self.tiles_sent.store(next, Relaxed);
    }

    /// The copy queue goes behind every tile mapping sent to the graphics
    /// queue so far, unless it waits for that much already or the mappings
    /// are done. Under the submission lock. No queue ends up waiting for
    /// something sent after its own wait: the tile fence's signal is on
    /// the graphics queue before this wait is on the copy queue.
    pub(super) fn copies_wait_for_tiles(&self) {
        let sent = self.tiles_sent.load(Relaxed);
        if sent <= self.tiles_waited.load(Relaxed) {
            return;
        }
        self.tiles_waited.store(sent, Relaxed);
        // SAFETY: reads the fence's completed value, nothing more.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= sent {
            return;
        }
        // SAFETY: our queue and our fence; `sent` is signalled on the
        // graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, sent) } {
            end_on_gpu_failure(format_args!(
                "the copy queue could not be told to wait for the tile mappings ({e})"
            ));
        }
        pieces::copy_queue_waited();
    }

    /// Waits on the CPU until all queued reserved-buffer tile mappings have completed
    /// on `MAIN` (0 ns fast path when `tiles_fence` is already up to date).
    #[allow(dead_code)]
    pub(super) fn wait_for_tiles_cpu(&self) {
        let sent = self.tiles_sent.load(Relaxed);
        if sent == 0 {
            return;
        }
        // SAFETY: plain read of live fence's completed value.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= sent {
            return;
        }
        // SAFETY: wait on live `tiles_fence` using a temporary auto-reset Win32 event.
        unsafe {
            let ev = windows_sys::Win32::System::Threading::CreateEventW(
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
            );
            if !ev.is_null() {
                match self
                    .tiles_fence
                    .SetEventOnCompletion(sent, windows::Win32::Foundation::HANDLE(ev))
                {
                    Ok(()) => {
                        windows_sys::Win32::System::Threading::WaitForSingleObject(
                            ev,
                            windows_sys::Win32::System::Threading::INFINITE,
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            target_fence = sent,
                            error = %err,
                            "host: tiles_fence.SetEventOnCompletion failed; falling back to spin wait"
                        );
                        while self.tiles_fence.GetCompletedValue() < sent {
                            std::thread::yield_now();
                        }
                    }
                }
                windows_sys::Win32::Foundation::CloseHandle(ev);
            } else {
                while self.tiles_fence.GetCompletedValue() < sent {
                    std::thread::yield_now();
                }
            }
        }
    }

    /// Signals the copy fence once behind the copy queue's work sent since
    /// its last signal, if there is any, so that the copy engine can run
    /// it while the submission is still being prepared. Safe to invoke from
    /// both submission threads and non-submission retirement callers via leaf
    /// lock [`COPY_SIGNAL_LOCK`] (zero lock on fast path when no copies owe a signal).
    pub(super) fn signal_copy_work(&self) {
        if !COPIES_UNSIGNALLED.load(Acquire)
            && COPY_SIGNALLED_SEQ.load(Acquire) == COPY_WORK_SEQ.load(Acquire)
        {
            return;
        }
        let _guard = COPY_SIGNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let target_seq = COPY_WORK_SEQ.load(Acquire);
        let had_flag = COPIES_UNSIGNALLED.load(Acquire);
        if !had_flag && COPY_SIGNALLED_SEQ.load(Acquire) == target_seq {
            return;
        }
        let next = self.copy_sent.load(Acquire) + 1;
        // SAFETY: `COPY_SIGNAL_LOCK` strictly serializes `copy_queue.Signal` calls
        // on the free-threaded D3D12 copy queue and fence so values queue monotonically.
        if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, next) } {
            end_on_gpu_failure(format_args!(
                "the copy queue's fence could not be signalled ({e})"
            ));
        }
        self.copy_sent.store(next, Release);
        COPY_SIGNALLED_SEQ.store(target_seq, Release);
        if COPY_WORK_SEQ.load(Acquire) == target_seq {
            COPIES_UNSIGNALLED.store(false, Release);
        }
        COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Relaxed);
    }

    /// The copy fence value host queue `queue` has yet to be told to wait
    /// for, after signalling the copies sent so far; noted as told
    /// (counted in [`COPY_WAITS`]). `None` if the queue waits for that
    /// much already.
    pub(super) fn take_copy_wait(&self, queue: usize) -> Option<u64> {
        self.signal_copy_work();
        let sent = self.copy_sent.load(Acquire);
        let advanced = advance_copy_wait(&self.copy_waited[queue], sent)?;
        COPY_WAITS[0].fetch_add(1, Relaxed);
        Some(advanced)
    }

    /// Host queue `queue` runs nothing sent from here on before the copy
    /// queue has run every copy sent to it so far: a wait on the copy
    /// fence, unless the queue waits for it already or the copies are done.
    pub(super) fn behind_copies(&self, queue: usize) {
        let Some(sent) = self.take_copy_wait(queue) else {
            return;
        };
        // SAFETY: reads the fence's completed value, nothing more.
        if unsafe { self.copy_fence.GetCompletedValue() } >= sent {
            return;
        }
        crate::pegasus_submit::drain();
        // SAFETY: our queue and the copy fence; `sent` is signalled on the
        // copy queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.copy_fence, sent) } {
            end_on_gpu_failure(format_args!(
                "a host queue could not be told to wait for the copy queue ({e})"
            ));
        }
        COPY_WAITS[1].fetch_add(1, Relaxed);
        cardzones::behind(queue, cardzones::WAIT_COPY);
    }

    /// Takes the compute queue's ordering lock for a compute submission and
    /// puts it behind the relay's fetch ([`Host::queue_behind_fetch`]); `None`
    /// for the graphics queue.
    pub(super) fn compute_turn(&self, queue: usize) -> Option<std::sync::MutexGuard<'static, u64>> {
        (queue == COMPUTE).then(|| {
            let turn = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
            self.queue_behind_fetch();
            turn
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{INLINE_FLIGHTS, advance_copy_wait, defer_sends, with_collected_flights};
    use crate::pegasus_async::{PlanOp, RtEvent, RtWaitTarget, plan_submit_ops};

    #[test]
    fn immediate_tiles_precede_zero_position_rt_even_after_a_wait() {
        let mut events = vec![RtEvent::Wait {
            pos: 0,
            target: RtWaitTarget::AllPending,
        }];
        assert!(defer_sends(0, &events));
        events.push(RtEvent::Launch { pos: 0, rec: () });
        assert!(!defer_sends(0, &events));
        assert!(defer_sends(1, &events));

        let mut main = 8;
        let plan = plan_submit_ops(0, &[], None, events, Some(3), &mut main, &mut 0, &mut 0);
        assert!(matches!(
            plan.ops.first(),
            Some(PlanOp::LaunchRt {
                wait_main_fence: 8,
                wait_copy_fence: Some(3),
                ..
            })
        ));
        assert!(defer_sends(0, &[RtEvent::Launch { pos: 1, rec: () }]));
    }

    #[test]
    fn copy_wait_watermark_is_strictly_monotonic_and_atomic() {
        let watermark = AtomicU64::new(0);
        assert_eq!(advance_copy_wait(&watermark, 0), None);
        assert_eq!(advance_copy_wait(&watermark, 5), Some(5));
        assert_eq!(advance_copy_wait(&watermark, 5), None);
        assert_eq!(advance_copy_wait(&watermark, 3), None);
        assert_eq!(advance_copy_wait(&watermark, 9), Some(9));
        assert_eq!(watermark.load(Ordering::Acquire), 9);

        // Concurrent threads racing on the same target must advance it exactly once.
        let shared = Arc::new(AtomicU64::new(10));
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let shared = Arc::clone(&shared);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let mut won = 0usize;
                    for target in 11..=64 {
                        barrier.wait();
                        if advance_copy_wait(&shared, target) == Some(target) {
                            won += 1;
                        }
                    }
                    won
                })
            })
            .collect();
        let total_wins: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total_wins, 54);
        assert_eq!(shared.load(Ordering::Acquire), 64);
    }

    #[test]
    fn flight_collection_handles_empty_stack_inline_and_heap_overflow() {
        let none: Option<usize> =
            with_collected_flights(std::iter::empty::<(u64, Option<&u32>)>(), |s| s.len());
        assert_eq!(none, None);

        let payload: Vec<u32> = (0..(INLINE_FLIGHTS as u32 + 25)).collect();

        // Exact stack boundary (64 items).
        let exact = with_collected_flights(
            (0..INLINE_FLIGHTS).map(|i| (i as u64 + 1, Some(&payload[i]))),
            |slice| {
                slice
                    .iter()
                    .map(|&(f, p)| (f, p.copied()))
                    .collect::<Vec<_>>()
            },
        )
        .expect("non-empty stack slice");
        assert_eq!(exact.len(), INLINE_FLIGHTS);
        assert_eq!(exact[0], (1, Some(0)));
        assert_eq!(
            exact[INLINE_FLIGHTS - 1],
            (INLINE_FLIGHTS as u64, Some((INLINE_FLIGHTS - 1) as u32))
        );

        // Overflow past INLINE_FLIGHTS (65 and 89 items) spills seamlessly to Vec in FIFO order.
        for total in [INLINE_FLIGHTS + 1, INLINE_FLIGHTS + 25] {
            let collected = with_collected_flights(
                (0..total).map(|i| {
                    let item = if i % 3 == 0 { None } else { Some(&payload[i]) };
                    (i as u64 + 100, item)
                }),
                |slice| {
                    slice
                        .iter()
                        .map(|&(f, p)| (f, p.copied()))
                        .collect::<Vec<_>>()
                },
            )
            .expect("non-empty overflow slice");
            assert_eq!(collected.len(), total);
            for (i, &(fence, val)) in collected.iter().enumerate() {
                assert_eq!(fence, i as u64 + 100);
                let expected = if i % 3 == 0 { None } else { Some(i as u32) };
                assert_eq!(val, expected);
            }
        }
    }
}
