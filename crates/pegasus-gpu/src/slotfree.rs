//! Holding the title's freed view slots back from its pool until no
//! submitted work can still name them.
//!
//! # Why
//!
//! `desc_view_pool_free` puts a slot on a lock-free LIFO list: the slot the
//! title gives up last is the next one any thread gets. The console can do
//! that because it keeps one frame in flight and a reused slot names no
//! memory until its new texture is complete. Two of the title's paths free a
//! slot that frames in flight still pick by index (a material whose
//! parameters change, and the release of a mip record, where lists of the
//! frame being recorded at the free also carry the index). On the host a
//! reused slot's next view shows a texture copied in at the next submission,
//! and a list sent earlier would read whatever that texture's part of the
//! heap held then.
//!
//! # How
//!
//! The front end's detour of the free calls [`defer`] instead of pushing.
//! The slot waits in [`QUEUE`] until two things hold:
//!
//! 1. [`FENCE_AFTER`] frames of the submit thread (`crate::frame::frame_index`, which
//!    counts the frame-begin items that thread has handled) have begun since
//!    the free. At that point the last submission started is taken as the
//!    slot's fence. Every list that may name the slot is submitted by then:
//!    while frame M records, the submit count is at least M-2 (the render
//!    thread waits for the present before last); once M is recorded, the
//!    update thread may build M+1 naming the slot, and the count is at least
//!    M-1. Three frames covers both.
//! 2. That fence submission has finished on the card.
//!
//! The pushes happen at the next [`defer`] or at a submission ([`on_submission`]).
//! While a slot waits the pool cannot hand it out, so no view can be written
//! there. The layer itself already treats the slot as freed: the detour told
//! `crate::descriptor` (`view_slot_freeing`, `view_slot_freed`) and
//! [`defer`] zeroes the word the push will later overwrite with its link, so
//! the record reads as no view (the title never reads a freed record).
//!
//! # The host slot
//!
//! A slot freed while it showed a registry texture of `crate::texevents`
//! keeps showing it while it waits (`crate::texevents::freed_held`), since
//! the lists above may run until the push. Just before each push the hold
//! ends and the host slot is rebuilt from its now-empty record
//! (`crate::texevents::slot_returning`, then
//! `crate::descriptor::view_slot_returning`). After the push any thread may
//! get the slot at once, and the view it writes must find the hold gone. One
//! clock, this module's, ends both the wait and the hold.
//!
//! # The limit
//!
//! The pool keeps no count, and `desc_view_pool_alloc` hands out 0 from an
//! empty list without its callers checking. So more than [`MOST_WAITING`] waiting
//! slots is treated as this module's own fault: the oldest go back early
//! (holds ended first as always), counted, with one warning.
//!
//! The push itself is the title's original function, a compare-and-swap
//! loop on the pool's globals that is safe on any thread.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Submit-thread frames that must begin after a free before the slot's
/// fence submission is fixed (see the module comment).
const FENCE_AFTER: u64 = 3;

/// Most slots allowed to wait. The title's pool has 327,680 slots; a busy
/// run frees around 2,800 per frame.
const MOST_WAITING: usize = 65_536;

/// A slot the title freed: its record's address, and the submit-thread
/// frame it was freed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreedSlot {
    record: u64,
    freed_in: u64,
}

/// A freed slot whose fence is fixed: it may go back once submission
/// `fence` has finished.
#[derive(Clone, Copy, Debug)]
struct Fenced {
    freed: FreedSlot,
    fence: u64,
}

/// The waiting slots in the order they were freed, kept as two runs: the
/// older ones whose fence is fixed, then the younger ones still inside
/// their [`FENCE_AFTER`]. A slot only ever moves from the front of `young` to the
/// back of `fenced`, so the two together stay in free order, and fences
/// never fall along `fenced`.
struct Queue {
    fenced: VecDeque<Fenced>,
    young: VecDeque<FreedSlot>,
}

impl Queue {
    const fn new() -> Self {
        Queue {
            fenced: VecDeque::new(),
            young: VecDeque::new(),
        }
    }

    fn len(&self) -> usize {
        self.fenced.len() + self.young.len()
    }

    /// A slot freed in submit-thread frame `frame` starts waiting.
    fn push(&mut self, record: u64, freed_in: u64) {
        self.young.push_back(FreedSlot { record, freed_in });
    }

    /// At submit-thread frame `frame`, with submissions up to `started`
    /// begun and up to `finished` complete: fixes the fence of every young
    /// slot whose frames have passed, then takes from the front every slot
    /// whose fence has finished, and while more than [`MOST_WAITING`] wait, the
    /// oldest regardless. Gives the slots taken (oldest first), how many of
    /// them went early for the limit, and the frames they waited in all.
    fn take_ready(&mut self, now: u64, begun: u64, done: u64) -> (Vec<u64>, u64, u64) {
        let mut taken = Vec::new();
        let (mut early, mut waited) = (0u64, 0u64);
        if self.len() == 0 {
            return (taken, early, waited);
        }
        // A fence of 0 would read as finished before any submission.
        let fence = begun.max(1);
        while let Some(&freed) = self.young.front() {
            if freed.freed_in.saturating_add(FENCE_AFTER) > now {
                break;
            }
            self.young.pop_front();
            self.fenced.push_back(Fenced { freed, fence });
        }
        loop {
            let crowded = self.len() > MOST_WAITING;
            let (oldest, safe) = if let Some(f) = self.fenced.front() {
                (f.freed, f.fence <= done)
            } else if let Some(&y) = self.young.front() {
                (y, false)
            } else {
                break;
            };
            if !(safe || crowded) {
                break;
            }
            if self.fenced.pop_front().is_none() {
                self.young.pop_front();
            }
            early += u64::from(!safe);
            waited += now.saturating_sub(oldest.freed_in);
            taken.push(oldest.record);
        }
        (taken, early, waited)
    }
    /// Earliest submit-thread frame at which a young slot can be fenced (`u64::MAX` when empty).
    #[inline]
    fn next_fence_frame(&self) -> u64 {
        self.young
            .front()
            .map_or(u64::MAX, |y| y.freed_in.saturating_add(FENCE_AFTER))
    }

    /// Earliest finished submission fence that frees the oldest fenced slot (`u64::MAX` when empty).
    #[inline]
    fn next_ready_fence(&self) -> u64 {
        self.fenced.front().map_or(u64::MAX, |f| f.fence)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());

/// The queue, locked; a poisoned lock is taken over as it stands.
fn locked_queue() -> std::sync::MutexGuard<'static, Queue> {
    QUEUE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Lock-free atomic watermarks mirroring [`QUEUE`] so [`on_submission`] skips
/// acquiring [`QUEUE`] completely when nothing can be fenced or released yet.
static WAITING_LEN: AtomicUsize = AtomicUsize::new(0);
static NEXT_FENCE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static NEXT_READY_FENCE: AtomicU64 = AtomicU64::new(u64::MAX);

#[inline]
fn publish_watermarks(queue: &Queue) {
    NEXT_FENCE_FRAME.store(queue.next_fence_frame(), Ordering::Relaxed);
    NEXT_READY_FENCE.store(queue.next_ready_fence(), Ordering::Relaxed);
    WAITING_LEN.store(queue.len(), Ordering::Release);
}

#[inline]
fn may_have_ready_work(
    waiting: usize,
    next_fence_frame: u64,
    next_ready_fence: u64,
    now_frame: u64,
    done_fence: u64,
) -> bool {
    waiting != 0
        && (waiting > MOST_WAITING
            || now_frame >= next_fence_frame
            || done_fence >= next_ready_fence)
}

/// Address of the title's own `desc_view_pool_free` (the detour's
/// trampoline); 0 until the front end has placed the detour.
static POOL_FREE: AtomicUsize = AtomicUsize::new(0);

/// What the periodic line reports, reset at each line.
struct Tally {
    /// Frees held back, and slots given back with the frames they waited.
    held: AtomicU64,
    returned: AtomicU64,
    frames_waited: AtomicU64,
    /// Slots given back early for [`MOST_WAITING`] (expected 0).
    early: AtomicU64,
    /// Host slots made null while their title slot waited here. For
    /// texture and other views this should stay 0, as
    /// `crate::texevents::freed_held` keeps a registry texture's view up.
    /// For buffer views it is expected: `crate::draw` revisits the buffer
    /// views it picks by index and nulls those whose slot was freed.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    nulled_view: AtomicU64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    nulled_buffer: AtomicU64,
}

static TALLY: Tally = Tally {
    held: AtomicU64::new(0),
    returned: AtomicU64::new(0),
    frames_waited: AtomicU64::new(0),
    early: AtomicU64::new(0),
    nulled_view: AtomicU64::new(0),
    nulled_buffer: AtomicU64::new(0),
};

/// The longest the queue has been since the start.
static LONGEST: AtomicU64 = AtomicU64::new(0);

/// Whether the limit warning has been given.
static WARNED_EARLY: AtomicBool = AtomicBool::new(false);

/// Diagnostics: the record addresses of the slots now in [`QUEUE`], for
/// [`waits`] and [`nulled`].
#[cfg(feature = "diagnostics")]
static HELD_SET: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn held_set() -> std::sync::MutexGuard<'static, Option<std::collections::HashSet<u64>>> {
    HELD_SET
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Diagnostics: true if the slot whose record is at `slot` is waiting here.
#[cfg(feature = "diagnostics")]
pub(crate) fn waits(record: u64) -> bool {
    held_set().as_ref().is_some_and(|set| set.contains(&record))
}

/// The front end placed its detour; `push` is the title's original
/// `desc_view_pool_free`.
pub fn placed(original: usize) {
    POOL_FREE.store(original, Ordering::Relaxed);
}

/// The title freed the view slot whose record is at `slot`, and the layer
/// already knows. From here the record reads as no view. The slot is held
/// back until it is safe to reuse (module comment); any slots that are safe
/// now go back to the pool.
pub fn defer(record: u64) {
    {
        // Counted like the layer's other record writes.
        let _write = crate::descriptor::writing(record);
        // SAFETY: `slot` is the record the title has just given up. No one
        // writes it until the pool hands it out again, and the push will
        // overwrite this very word with its list link.
        unsafe { (record as *mut u32).write_unaligned(0) };
    }
    TALLY.held.fetch_add(1, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    held_set()
        .get_or_insert_with(Default::default)
        .insert(record);
    let pool_free = POOL_FREE.load(Ordering::Relaxed);
    let due = {
        let mut queue = locked_queue();
        let this_frame = crate::frame::frame_index();
        queue.push(record, this_frame);
        LONGEST.fetch_max(queue.len() as u64, Ordering::Relaxed);
        let due = if pool_free == 0 {
            Default::default()
        } else {
            let begun = crate::host::started_through();
            let done = crate::host::finished_through();
            if may_have_ready_work(
                queue.len(),
                queue.next_fence_frame(),
                queue.next_ready_fence(),
                this_frame,
                done,
            ) {
                queue.take_ready(this_frame, begun, done)
            } else {
                Default::default()
            }
        };
        publish_watermarks(&queue);
        due
    };
    if pool_free != 0 {
        give_back(pool_free, due);
    }
}

/// Gives back the slots whose wait is over, each after the layer's hold on
/// its host slot ends. Called by [`defer`] and after each submission
/// (`Host::submit`). The holds end outside the queue's lock, since ending
/// one takes the registry's lock and rebuilds the host slot.
pub(crate) fn on_submission() {
    let pool_free = POOL_FREE.load(Ordering::Relaxed);
    if pool_free == 0 {
        return;
    }
    let waiting = WAITING_LEN.load(Ordering::Acquire);
    if waiting == 0 {
        return;
    }
    let this_frame = crate::frame::frame_index();
    let done = crate::host::finished_through();
    if !may_have_ready_work(
        waiting,
        NEXT_FENCE_FRAME.load(Ordering::Relaxed),
        NEXT_READY_FENCE.load(Ordering::Relaxed),
        this_frame,
        done,
    ) {
        return;
    }
    let due = {
        let mut queue = locked_queue();
        if queue.len() == 0 {
            publish_watermarks(&queue);
            return;
        }
        let this_frame = crate::frame::frame_index();
        let begun = crate::host::started_through();
        let done = crate::host::finished_through();
        let due = queue.take_ready(this_frame, begun, done);
        publish_watermarks(&queue);
        due
    };
    give_back(pool_free, due);
}

/// Counts what [`Queue::take_ready`] gave, then ends each slot's hold and
/// pushes it onto the title's pool with `pool_free`, oldest first.
fn give_back(pool_free: usize, (due_slots, early, waited): (Vec<u64>, u64, u64)) {
    if waited != 0 {
        TALLY.frames_waited.fetch_add(waited, Ordering::Relaxed);
    }
    if early != 0 {
        TALLY.early.fetch_add(early, Ordering::Relaxed);
        if !WARNED_EARLY.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "freed view slots: over {MOST_WAITING} are waiting, so the oldest are returned to the title's pool \
                 before their lists are done (warned once; the periodic line counts them)"
            );
        }
    }
    if due_slots.is_empty() {
        return;
    }
    TALLY
        .returned
        .fetch_add(due_slots.len() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    if let Some(set) = held_set().as_mut() {
        for record in &due_slots {
            set.remove(record);
        }
    }
    // SAFETY: the title's original `desc_view_pool_free`, which takes a
    // slot's record address; every slot here was freed by the title and
    // taken by no one since. It is a compare-and-swap loop, fine on any
    // thread.
    let pool_free: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(pool_free) };
    for record in due_slots {
        // The hold must be over before the pool has the slot: another
        // thread may get it and write a view at once.
        crate::texevents::slot_returning(record);
        crate::descriptor::view_slot_returning(record);
        pool_free(record);
    }
}

/// Diagnostics: the host slot of the title slot whose record is at `record`
/// was just made null; `of_buffer` says it held a buffer view. Only slots
/// waiting here count. For texture and other views the null is also
/// tallied by what the slot showed (`describe`, for the periodic line), and
/// the first [`TRACED_NULLS`] since the start or the last frame reset
/// ([`new_frame`]) are traced with `culprit` (who nulled it). Returns what
/// it showed when it was tallied.
pub(crate) fn nulled(
    record: u64,
    of_buffer: bool,
    describe: impl FnOnce() -> String,
    culprit: impl FnOnce() -> String,
) -> Option<String> {
    #[cfg(feature = "diagnostics")]
    {
        let waiting = POOL_FREE.load(Ordering::Relaxed) != 0 && waits(record);
        if waiting {
            if of_buffer {
                TALLY.nulled_buffer.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            TALLY.nulled_view.fetch_add(1, Ordering::Relaxed);
            let shown = describe();
            if NULLS_TRACED.fetch_add(1, Ordering::Relaxed) < TRACED_NULLS {
                tracing::trace!(
                    "freed view slots: host slot of {record:#x} nulled while its slot is held back; it showed \
                     {shown}; {} (frame {})",
                    culprit(),
                    crate::frame::frame_index()
                );
            }
            let mut by_what = NULLS_BY_WHAT
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *by_what
                .get_or_insert_with(Default::default)
                .entry(shown.clone())
                .or_insert(0) += 1;
            return Some(shown);
        }
        None
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = (record, of_buffer, describe, culprit);
        None
    }
}

/// The title's frame reset begins (`crate::dlss::resetting`). In diagnostics
/// builds the next [`TRACED_NULLS`] nulls of [`nulled`] are traced again, the ones
/// the reset's releases cause.
pub(crate) fn new_frame() {
    #[cfg(feature = "diagnostics")]
    {
        NULLS_TRACED.store(0, Ordering::Relaxed);
        tracing::debug!(
            "freed view slots: frame reset of the title begins (frame {})",
            crate::frame::frame_index()
        );
    }
}

/// How many nulls [`nulled`] traces, from the start and from each frame
/// reset.
#[cfg(feature = "diagnostics")]
const TRACED_NULLS: u64 = 200;

#[cfg(feature = "diagnostics")]
static NULLS_TRACED: AtomicU64 = AtomicU64::new(0);

/// Nulls of texture and other views tallied by [`nulled`] since the last
/// line, keyed by what the slot showed.
#[cfg(feature = "diagnostics")]
static NULLS_BY_WHAT: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The periodic line (diagnostics builds): per frame, the frees held back,
/// the slots given back and their average wait, those given back early for
/// the limit (expected 0), and host slots nulled while their slot waited;
/// then the texture and other views among those, by what they showed.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed) as f64;
        let held = take(&TALLY.held);
        let returned = take(&TALLY.returned);
        let early = take(&TALLY.early);
        let frames_waited = take(&TALLY.frames_waited);
        let nulled_view = take(&TALLY.nulled_view);
        let nulled_buffer = take(&TALLY.nulled_buffer);
        let waiting_now = locked_queue().len();
        if held > 0.0 || waiting_now > 0 {
            let mean_wait = if returned > 0.0 {
                frames_waited / returned
            } else {
                0.0
            };
            tracing::debug!(
                "freed view slots per frame: {:.1} kept from the title's pool, {:.1} returned (having waited \
                 {mean_wait:.1} frames on average), {:.2} returned early for the {MOST_WAITING}-slot cap (should be 0); \
                 host slots nulled while held: texture and other views {:.2} (should be 0), buffer views {:.2}; \
                 {waiting_now} waiting now, at most {} since the start",
                held / frames,
                returned / frames,
                early / frames,
                nulled_view / frames,
                nulled_buffer / frames,
                LONGEST.load(Ordering::Relaxed),
            );
        }
        let tallied = NULLS_BY_WHAT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .unwrap_or_default();
        if !tallied.is_empty() {
            let kinds = tallied.len();
            let mut ranked: Vec<(String, u64)> = tallied.into_iter().collect();
            // Most first; equal counts by name, so the line is stable.
            ranked.sort_unstable_by(|x, y| y.1.cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
            ranked.truncate(16);
            let listed: Vec<String> = ranked
                .iter()
                .map(|(shown, n)| format!("{n} of {shown}"))
                .collect();
            tracing::debug!(
                "freed view slots: texture and other views' host slots nulled while held since the last line, by \
                 what they showed ({kinds} kinds, top 16): {}",
                listed.join("; ")
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _per_frame = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One slot as the plain model keeps it; `fence` is 0 until fixed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Modelled {
        record: u64,
        freed_in: u64,
        fence: u64,
    }

    /// A plain model of [`Queue::take_ready`]: one list, rescanned from the
    /// front on every call. The two-run queue must give what it gives.
    fn model_take(list: &mut VecDeque<Modelled>, at: Clock) -> (Vec<u64>, u64, u64) {
        let mut out: (Vec<u64>, u64, u64) = Default::default();
        if list.is_empty() {
            return out;
        }
        for m in list.iter_mut().filter(|m| m.fence == 0) {
            if m.freed_in.saturating_add(FENCE_AFTER) > at.frame {
                break;
            }
            m.fence = at.begun.max(1);
        }
        while let Some(&m) = list.front() {
            let safe = m.fence != 0 && m.fence <= at.done;
            if !safe && list.len() <= MOST_WAITING {
                break;
            }
            list.pop_front();
            out.0.push(m.record);
            out.1 += u64::from(!safe);
            out.2 += at.frame.saturating_sub(m.freed_in);
        }
        out
    }

    /// The submit thread's frame, the submissions begun and those done.
    #[derive(Clone, Copy)]
    struct Clock {
        frame: u64,
        begun: u64,
        done: u64,
    }

    /// A queue and the model fed the same frees, with the record addresses
    /// handed out in steps of the view heap's.
    struct Pair {
        queue: Queue,
        model: VecDeque<Modelled>,
        next_record: u64,
    }

    impl Pair {
        fn new() -> Self {
            Pair {
                queue: Queue::new(),
                model: VecDeque::new(),
                next_record: 0x1000,
            }
        }

        fn free(&mut self, freed_in: u64) {
            self.next_record += 0x20;
            self.queue.push(self.next_record, freed_in);
            self.model.push_back(Modelled {
                record: self.next_record,
                freed_in,
                fence: 0,
            });
        }

        /// Both take at `at`; they must agree. What they took.
        fn take(&mut self, at: Clock) -> (Vec<u64>, u64, u64) {
            let mine = self.queue.take_ready(at.frame, at.begun, at.done);
            assert_eq!(mine, model_take(&mut self.model, at));
            mine
        }

        /// The queue's slots, fenced run first, match the model's one by
        /// one, and the fenced run is exactly the model's fenced prefix.
        fn check(&self) {
            let fenced = self.queue.fenced.iter().map(|f| Modelled {
                record: f.freed.record,
                freed_in: f.freed.freed_in,
                fence: f.fence,
            });
            let young = self.queue.young.iter().map(|y| Modelled {
                record: y.record,
                freed_in: y.freed_in,
                fence: 0,
            });
            let flat: Vec<Modelled> = fenced.chain(young).collect();
            assert_eq!(flat.len(), self.model.len());
            let cut = self.queue.fenced.len();
            assert!(cut <= flat.len());
            for (i, (mine, theirs)) in flat.iter().zip(&self.model).enumerate() {
                assert_eq!(mine, theirs, "slot {i} differs");
                assert_eq!(
                    mine.fence != 0,
                    i < cut,
                    "slot {i}: fenced run of {cut}, fence {}",
                    mine.fence
                );
            }
        }
    }

    #[test]
    fn two_runs_match_a_rescanning_model_and_the_cap() {
        let mut pair = Pair::new();
        let mut at = Clock {
            frame: 1,
            begun: 1,
            done: 0,
        };

        // Frames, submissions and completions each at their own pace.
        for tick in 0..400u64 {
            at.frame += u64::from(tick % 20 == 0);
            at.begun += u64::from(tick % 7 == 0);
            at.done += u64::from(tick % 11 == 0 && at.done < at.begun);
            for _ in 0..5 {
                pair.free(at.frame);
                pair.take(at);
                pair.check();
            }
        }

        // All work done and the frames past: the queue empties.
        at.frame += FENCE_AFTER + 1;
        at.begun += 1;
        at.done = at.begun;
        pair.take(at);
        assert_eq!(pair.queue.len(), 0);
        assert_eq!(pair.queue.fenced.len(), 0);

        // Over the cap with nothing fenced: the overflow goes early.
        for _ in 0..MOST_WAITING + 11 {
            pair.free(at.frame);
        }
        assert_eq!(pair.take(at).1, 11);
        assert_eq!(pair.queue.fenced.len(), 0);
        pair.check();

        // Over the cap with fenced but unfinished slots, and young ones.
        at.frame += FENCE_AFTER;
        at.begun += 10;
        pair.take(at);
        assert_eq!(pair.queue.fenced.len(), MOST_WAITING);
        for _ in 0..5 {
            pair.free(at.frame);
        }
        assert_eq!(pair.take(at).1, 5);
        assert_eq!(pair.queue.fenced.len(), MOST_WAITING - 5);
        pair.check();
    }

    /// Pinned against the code before the rewrite: the order slots come
    /// back in, when they are stamped and released, and the early push
    /// past the limit.
    #[test]
    fn pinned_release_order_and_stamps() {
        let mut q = Queue::new();
        q.push(0x100, 5);
        q.push(0x120, 5);
        q.push(0x140, 6);
        // Not three frames on from any free: nothing is stamped.
        assert_eq!(q.take_ready(7, 3, 10), (vec![], 0, 0));
        // Frame 8: the two frees of frame 5 take stamp 4, unfinished.
        assert_eq!(q.take_ready(8, 4, 3), (vec![], 0, 0));
        // Submission 4 finished: both go, in the order freed, after 3 frames each.
        assert_eq!(q.take_ready(8, 9, 4), (vec![0x100, 0x120], 0, 6));
        // Frame 9 stamps the last with 1 (no submission started yet).
        assert_eq!(q.take_ready(9, 0, 0), (vec![], 0, 0));
        assert_eq!(q.take_ready(9, 0, 1), (vec![0x140], 0, 3));
        assert_eq!(q.take_ready(100, 1, 1), (vec![], 0, 0));
        // Two past the limit: the two oldest go early, the rest wait.
        for i in 0..MOST_WAITING as u64 + 2 {
            q.push(0x10_0000 + 32 * i, 1);
        }
        assert_eq!(q.take_ready(2, 1, 0), (vec![0x10_0000, 0x10_0020], 2, 2));
        assert_eq!(q.take_ready(2, 1, 0), (vec![], 0, 0));
    }

    #[test]
    fn watermarks_skip_idle_ticks_and_never_miss_ready_or_crowded_work() {
        let mut q = Queue::new();
        assert!(!may_have_ready_work(
            q.len(),
            q.next_fence_frame(),
            q.next_ready_fence(),
            100,
            100
        ));
        q.push(0x100, 10);
        // Frame 12 < 10 + 3, nothing fenced: fast-path skips cleanly.
        assert!(!may_have_ready_work(
            q.len(),
            q.next_fence_frame(),
            q.next_ready_fence(),
            12,
            99
        ));
        // Frame 13 == 10 + 3: watermark triggers fencing.
        assert!(may_have_ready_work(
            q.len(),
            q.next_fence_frame(),
            q.next_ready_fence(),
            13,
            5
        ));
        assert_eq!(q.take_ready(13, 8, 5), (vec![], 0, 0));
        // Now fenced at 8, young is empty: done == 7 skips cleanly.
        assert!(!may_have_ready_work(
            q.len(),
            q.next_fence_frame(),
            q.next_ready_fence(),
            14,
            7
        ));
        // done == 8 triggers release!
        assert!(may_have_ready_work(
            q.len(),
            q.next_fence_frame(),
            q.next_ready_fence(),
            14,
            8
        ));
        assert_eq!(q.take_ready(14, 9, 8), (vec![0x100], 0, 4));
        assert!(!may_have_ready_work(
            q.len(),
            q.next_fence_frame(),
            q.next_ready_fence(),
            14,
            9
        ));
    }

    /// Not a check: one busy frame's frees over a queue already holding
    /// four frames of them, the two-run queue against the rescanning model
    /// (`cargo test --release -p pegasus-gpu -- --ignored --nocapture slotfree`).
    #[test]
    #[ignore = "benchmark"]
    fn time_one_busy_frame_of_frees() {
        use std::time::Instant;

        const PER_FRAME: u64 = 2_800;
        let mut pair = Pair::new();
        for frame in 1..=4u64 {
            (0..PER_FRAME).for_each(|_| pair.free(frame));
        }
        // Frame 4 fences frame 1's frees at 10; only 9 is done.
        let at = Clock {
            frame: 4,
            begun: 10,
            done: 9,
        };
        pair.take(at);

        let Pair {
            mut queue,
            mut model,
            next_record,
        } = pair;
        let clock = Instant::now();
        for k in 1..=PER_FRAME {
            model.push_back(Modelled {
                record: next_record + 0x20 * k,
                freed_in: at.frame,
                fence: 0,
            });
            std::hint::black_box(model_take(&mut model, at));
        }
        let rescanning = clock.elapsed();

        let clock = Instant::now();
        for k in 1..=PER_FRAME {
            queue.push(next_record + 0x20 * k, at.frame);
            std::hint::black_box(queue.take_ready(at.frame, at.begun, at.done));
        }
        let two_runs = clock.elapsed();

        eprintln!(
            "{PER_FRAME} frees in a frame over {} waiting slots: rescanning model {:.3} ms, two-run queue {:.3} ms \
             ({:.1}x)",
            4 * PER_FRAME,
            rescanning.as_secs_f64() * 1e3,
            two_runs.as_secs_f64() * 1e3,
            rescanning.as_secs_f64() / two_runs.as_secs_f64(),
        );
    }
}
