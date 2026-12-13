//! How the host's queues are kept in order against each other: the
//! graphics and compute queues, the copy queue that carries uploads, and
//! the graphics queue's tile mappings. Every wait put on a queue here is a
//! GPU-side `Wait` on another queue's fence; nothing blocks the CPU.
//!
//! Each queue remembers the highest value it was told to wait for, so a
//! second wait for the same work is never put on it. Those notes are kept
//! under a lock that is held until the `Wait` is on the queue: whatever any
//! thread sends after the lock is let go is behind the wait.

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;

use super::crossing::{QueueReach, across};
use super::line::{Late, QUEUE_ORDER, RELAY_FETCH, line};
use super::submit_rules::{furthest, must_wait, send_waits_for};
use super::{
    COPIES_UNSIGNALLED, COPY_COUNTS, COPY_SIGNAL_COUNT, COPY_WAITS, Host, end_on_gpu_failure,
};
use crate::queues::{self as q, COMPUTE, MAIN};
use crate::{cardzones, pieces};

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
        let told = self.waited.lock().unwrap_or_else(|e| e.into_inner())[q::other(of)];
        // SAFETY: reads the fence's completed value, nothing more.
        let finished = unsafe { self.fences[of].GetCompletedValue() };
        let above = finished.max(known_reached);
        if newest <= above {
            return None;
        }
        let held = line();
        let mut air: Vec<(u64, Option<&QueueReach>)> = Vec::new();
        for item in &held.line {
            if let Late::Run(flight) = item
                && flight.queue == of
                && flight.fence > above
            {
                air.push((flight.fence, flight.touch_ref()));
            }
        }
        if air.is_empty() {
            None
        } else {
            Some(f(&air, told))
        }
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
    pub(super) fn sends_signal(&self, submitted: &mut [u64; 2], _late: bool) {
        if !self.sends_made.swap(false, Relaxed) {
            return;
        }
        match self.signal(submitted, MAIN) {
            Ok(value) => self.sends_at.store(value, Release),
            Err(e) => end_on_gpu_failure(format_args!(
                "the sends to the graphics queue could not be followed by a signal ({e})"
            )),
        }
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

    /// Tile mappings of reserved buffers (`crate::sparse`): `put` puts
    /// them on the graphics queue, ahead of the submission's lists. Taking
    /// mappings out (`taking_out`) first puts the queue behind every copy and
    /// every compute flight sent so far, which may still use the tiles;
    /// new mappings need no wait. Either way the send is noted, so that
    /// later compute submissions go behind it ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, taking_out: bool, put: impl FnOnce(&ID3D12CommandQueue)) {
        crate::pegasus_submit::drain();
        if !taking_out {
            self.sends_made.store(true, Relaxed);
        } else {
            self.behind_copies(MAIN);
            self.graphics_send(q::SEND_TILES, |_| false);
            if crate::pegasus_async::is_active() {
                crate::pegasus_async::direct_wait_pending(&self.queues[MAIN], MAIN);
            }
        }
        crate::submitzones::host(|| put(&self.queues[MAIN]));
    }

    /// After `crate::sparse::send` mapped chunks of the pieces' buffers on
    /// the graphics queue (under the submission lock): the tile fence is
    /// signalled there behind them, for the copy queue
    /// ([`Host::copies_wait_for_tiles`]).
    pub(crate) fn tiles_mapped_on_graphics(&self) {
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

    /// Signals the copy fence once behind the copy queue's work sent since
    /// its last signal, if there is any, so that the copy engine can run
    /// it while the submission is still being prepared. Under the
    /// submission lock, as the copy sends are.
    pub(super) fn signal_copy_work(&self) {
        if !COPIES_UNSIGNALLED.swap(false, Relaxed) {
            return;
        }
        let next = self.copy_sent.load(Acquire) + 1;
        // SAFETY: the copy queue and the fence it signals.
        if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, next) } {
            end_on_gpu_failure(format_args!(
                "the copy queue's fence could not be signalled ({e})"
            ));
        }
        self.copy_sent.store(next, Release);
        COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Relaxed);
    }

    /// The copy fence value host queue `queue` has yet to be told to wait
    /// for, after signalling the copies sent so far; noted as told
    /// (counted in [`COPY_WAITS`]). `None` if the queue waits for that
    /// much already.
    pub(super) fn take_copy_wait(&self, queue: usize) -> Option<u64> {
        self.signal_copy_work();
        let sent = self.copy_sent.load(Acquire);
        let mut told = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        if sent <= told[queue] {
            return None;
        }
        told[queue] = sent;
        COPY_WAITS[0].fetch_add(1, Relaxed);
        Some(sent)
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
