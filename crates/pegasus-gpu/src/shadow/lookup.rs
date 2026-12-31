//! From a title GPU address to its host copy: the copy of the innermost
//! registered buffer holding the ask, made on first use, or else a window of
//! title memory outside buffers ([`LOOSE`]).
//!
//! The table's lock covers the table only. Host calls that make a copy run
//! with no table lock held, since every recording thread's lookup waits on
//! the write lock: a lookup decides what to make under the read lock, makes
//! it unlocked, then takes the write lock, finds the buffer again and stores
//! the copy only if nothing changed meanwhile (else it starts over); if
//! another thread stored a usable copy first, that one is the answer. A copy
//! made and not stored was never named by a submission, so it is dropped
//! rather than retired, and its drop takes back what its making counted
//! (`impl Drop for Shadow`).

use std::sync::{OnceLock, PoisonError, RwLockReadGuard};
use std::{cell::RefCell, ops::Deref, panic::Location, rc::Rc};

use crate::staging::MadeUpload;

use super::table::{Ledger, Sighting, buffers, buffers_mut, heap_buffer, holding_span, stamp};
use super::uploads::{Upload, enqueue, first_sends, no_upload, refill};
use super::*;

// ---- Answers a thread remembers -------------------------------------------

/// How many table-validated answers each recording thread remembers in TLS.
const REMEMBERED: usize = 32;

const FLAG_IS_SMALL: u8 = 1 << 0;
const FLAG_CHECK_OBJECT_CLASS: u8 = 1 << 1;

/// Compact span key for a remembered answer. While the table's epoch equals
/// `AnswerCache::epoch`, every ask `[address, end)` with `starts_from <=
/// address < starts_before` and `end <= ends_by` maps to the same buffer
/// (see [`table::holding_span`](super::table::holding_span) for why).
#[derive(Clone, Copy)]
struct AnswerKey {
    starts_from: u64,
    starts_before: u64,
    ends_by: u64,
    flags: u8,
}

impl AnswerKey {
    const EMPTY: Self = Self {
        starts_from: 0,
        starts_before: 0,
        ends_by: 0,
        flags: 0,
    };

    #[inline(always)]
    fn covers(&self, address: u64, end: u64) -> bool {
        self.starts_from <= address && address < self.starts_before && end <= self.ends_by
    }

    #[inline(always)]
    fn check_object_class(&self) -> bool {
        self.flags & FLAG_CHECK_OBJECT_CLASS != 0
    }
}

/// Fixed-capacity table-validated TLS kept-answer cache.
///
/// Validated against the table's monotonic change epoch in O(1): any table
/// mutation bumps `stamp()`, which invalidates all entries and drops their
/// thread-local `Rc<Arc<Shadow>>` handles on the thread's next lookup so
/// retired buffers are never pinned. An MRU `last_hit` slot avoids scanning
/// when consecutive draws hit the same heap/buffer.
struct AnswerCache<T, const CAP: usize> {
    epoch: u64,
    len: usize,
    last_hit: usize,
    turn: usize,
    keys: [AnswerKey; CAP],
    values: [Option<T>; CAP],
}

impl<T, const CAP: usize> AnswerCache<T, CAP> {
    const fn new() -> Self {
        Self {
            epoch: u64::MAX,
            len: 0,
            last_hit: 0,
            turn: 0,
            keys: [AnswerKey::EMPTY; CAP],
            values: [const { None }; CAP],
        }
    }

    #[inline]
    fn clear(&mut self, epoch: u64) {
        for slot in &mut self.values[..self.len] {
            *slot = None;
        }
        self.len = 0;
        self.last_hit = 0;
        self.turn = 0;
        self.epoch = epoch;
    }

    #[inline(always)]
    fn sync_epoch(&mut self, now: u64) -> bool {
        if self.epoch == now {
            return true;
        }
        self.clear(now);
        false
    }

    #[inline(always)]
    fn find_slot(&self, address: u64, end: u64) -> Option<usize> {
        let len = self.len;
        if len == 0 {
            return None;
        }
        let mru = self.last_hit;
        if mru < len && self.keys[mru].covers(address, end) {
            return Some(mru);
        }
        (0..len).find(|&i| i != mru && self.keys[i].covers(address, end))
    }

    #[inline]
    fn evict(&mut self, idx: usize) {
        let last = self.len - 1;
        if idx != last {
            self.keys[idx] = self.keys[last];
            self.values[idx] = self.values[last].take();
        } else {
            self.values[idx] = None;
        }
        self.len = last;
        if self.last_hit >= self.len {
            self.last_hit = 0;
        }
    }

    /// Looks up `[address, end)` at `now`, checking `still_valid` when the
    /// entry requires per-object class validation. Returns `(value_ref_result,
    /// flags)` on hit; clears stale epoch entries in O(1) on mismatch.
    #[inline]
    fn lookup<R>(
        &mut self,
        now: u64,
        address: u64,
        end: u64,
        still_valid: impl FnOnce(&T) -> bool,
        use_it: impl FnOnce(&T) -> R,
    ) -> Option<(R, u8)> {
        if !self.sync_epoch(now) {
            return None;
        }
        let idx = self.find_slot(address, end)?;
        let flags = self.keys[idx].flags;
        if self.keys[idx].check_object_class() {
            let ok = self.values[idx].as_ref().is_some_and(still_valid);
            if !ok {
                self.evict(idx);
                return None;
            }
        }
        self.last_hit = idx;
        let value = self.values[idx].as_ref()?;
        Some((use_it(value), flags))
    }

    /// Stores a new table-validated answer for `given_at`, replacing the
    /// oldest entry via clock cursor once full.
    fn remember(&mut self, given_at: u64, key: AnswerKey, value: T) {
        if self.epoch != given_at {
            self.clear(given_at);
        }
        // Avoid duplicating an identical span if a lookup raced with itself.
        for i in 0..self.len {
            let k = self.keys[i];
            if k.starts_from == key.starts_from
                && k.starts_before == key.starts_before
                && k.ends_by == key.ends_by
            {
                self.keys[i] = key;
                self.values[i] = Some(value);
                self.last_hit = i;
                return;
            }
        }
        let at = if self.len < CAP {
            let idx = self.len;
            self.len += 1;
            idx
        } else {
            let idx = self.turn % CAP;
            self.turn = (idx + 1) % CAP;
            idx
        };
        self.keys[at] = key;
        self.values[at] = Some(value);
        self.last_hit = at;
    }
}

// Thread-local `Rc` avoids atomic refcount contention across recording threads.
#[allow(clippy::redundant_allocation)]
type ThreadAnswers = AnswerCache<Rc<Arc<Shadow>>, REMEMBERED>;

thread_local! {
    static ANSWERS: RefCell<ThreadAnswers> = const { RefCell::new(AnswerCache::new()) };
}

#[inline(always)]
#[allow(clippy::redundant_allocation)]
fn shadow_object_still_in_class(copy: &Rc<Arc<Shadow>>) -> bool {
    copy.buffer_object
        .as_ref()
        .is_some_and(|object| object.still_in_class())
}

/// `use_it` applied to the copy one of the calling thread's remembered
/// answers gives for `[address, end)`, if any does.
pub(super) fn kept<R>(
    address: u64,
    end: u64,
    use_it: impl FnOnce(&Rc<Arc<Shadow>>) -> R,
) -> Option<R> {
    let now = stamp();
    ANSWERS
        .with_borrow_mut(|answers| {
            answers.lookup(now, address, end, shadow_object_still_in_class, use_it)
        })
        .map(|(result, _)| result)
}

#[inline]
fn is_small_copy(copy: &Shadow) -> bool {
    !copy.gpu_only && !copy.bar_mapped && copy.len.next_multiple_of(1 << 16) < CARD_LEAST
}

/// A copy as [`found`] hands it out: either through one of the thread's
/// remembered answers ([`Remembered`], counted on this thread alone) or with the
/// copy's own count. [`Found::into_shared`] gives the copy with its own count,
/// for anything that outlives the ask or leaves the thread.
pub(crate) struct Found(HeldBy);

enum HeldBy {
    // Thread-local `Rc` avoids atomic refcount contention across recording threads.
    #[allow(clippy::redundant_allocation)]
    ThreadLocal(Rc<Arc<Shadow>>),
    Counted(Arc<Shadow>),
}

impl Deref for Found {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Self::Target {
        match &self.0 {
            HeldBy::ThreadLocal(local) => local,
            HeldBy::Counted(copy) => copy,
        }
    }
}

impl Found {
    /// The copy, holding a count of its own.
    pub(crate) fn into_shared(self) -> Arc<Shadow> {
        match self.0 {
            HeldBy::ThreadLocal(local) => Rc::unwrap_or_clone(local),
            HeldBy::Counted(copy) => copy,
        }
    }
}

#[cfg(feature = "diagnostics")]
mod tally {
    use std::sync::atomic::AtomicU64;

    /// Asks for the fed heap answered by a remembered answer.
    pub(super) static BY_ANSWER: AtomicU64 = AtomicU64::new(0);
    /// Asks for the fed heap answered by the table.
    pub(super) static BY_TABLE: AtomicU64 = AtomicU64::new(0);
    /// Copies a lookup made and dropped: another thread stored one first or
    /// the buffer changed meanwhile.
    pub(super) static LOST: AtomicU64 = AtomicU64::new(0);
    /// The table's change count at the previous report.
    pub(super) static STAMP_BEFORE: AtomicU64 = AtomicU64::new(0);
}

/// The diagnostics line on remembered answers and lost copies.
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_report(frame_count: f64) {
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed) as f64 / frame_count;
    let now = stamp();
    let changes =
        now.abs_diff(tally::STAMP_BEFORE.swap(now, Ordering::Relaxed)) as f64 / frame_count;
    tracing::debug!(
        "the fed heap's copy found by address per frame: {:.0} by an answer the thread kept, {:.0} by the \
         table of title buffers; the table opened for a change {changes:.1} times a frame; copies made and let \
         go, another thread's stored first or the buffer changed, {:.2} a frame",
        take(&tally::BY_ANSWER),
        take(&tally::BY_TABLE),
        take(&tally::LOST),
    );
}

// ---- Asking -----------------------------------------------------------------

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask with no length (a
/// root view, which reads on to the copy's end).
#[track_caller]
pub(crate) fn find(at: u64, bytes: u64) -> Option<Arc<Shadow>> {
    Some(found(at, bytes)?.into_shared())
}

/// [`find`], with the copy held the cheapest way the thread can ([`Found`]):
/// for an ask that uses the copy and lets it go.
#[track_caller]
pub(crate) fn found(at: u64, bytes: u64) -> Option<Found> {
    let end = at.checked_add(bytes.max(1))?;
    // Pieces (`crate::pieces`) answer for their own addresses.
    if crate::pieces::holds(at, bytes) {
        return crate::pieces::answer(at).map(|copy| Found(HeldBy::Counted(copy)));
    }
    // The streaming allocator's arena reaching the card with no piece is
    // treated as any title memory, and counted with whoever asked.
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(at as usize, 1) {
        crate::pieces::arena_asked(at, Location::caller());
    }
    let now = stamp();
    if let Some((local, flags)) = ANSWERS.with_borrow_mut(|answers| {
        answers.lookup(now, at, end, shadow_object_still_in_class, Rc::clone)
    }) {
        if (flags & FLAG_IS_SMALL) != 0 {
            note_small(&local);
        }
        #[cfg(feature = "diagnostics")]
        tally::BY_ANSWER.fetch_add(1, Ordering::Relaxed);
        return Some(Found(HeldBy::ThreadLocal(local)));
    }
    lookup(at, bytes, end).map(|copy| Found(HeldBy::Counted(copy)))
}

/// What a lookup makes for a buffer with no usable copy.
enum Make {
    /// A buffer object in its class (`crate::bufobj`): its class copy
    /// ([`Shadow::uploaded_copy`]), which title memory fills ahead of the
    /// next submission.
    Object(Arc<crate::bufobj::BufferObject>),
    /// In memory the GPU owns (`crate::regions::owned`): the copy lives in
    /// the card's memory and nowhere else ([`Shadow::owned_copy`]).
    CardOnly,
    /// The graphics heap while it is fed (`crate::heapfeed`): the fed heap's
    /// copy, made and filled as the copy of `[from, to)` if it is not yet
    /// ([`fed_for`]).
    Fed { from: u64, to: u64 },
    /// Anything else: a mirrored copy of its own ([`mirrored`]).
    Mirror,
}

/// What a look at the table under its read lock settled.
enum Step {
    Answer(Arc<Shadow>),
    Miss,
    Build {
        key: (u64, usize),
        shape: Sighting,
        make: Make,
    },
}

/// Under the read lock, which every recording thread shares: the copy if
/// it is made and still fits the buffer's class, else what to make.
fn decide(table: &Ledger, address: u64, end: u64) -> Step {
    let Some((key, low, high)) = holding_span(table, address, end) else {
        return Step::Miss;
    };
    // The key came from this same guard, so the entry is there; should it
    // not be, this panics rather than make a window for a registered buffer.
    let slot = table
        .slot(key)
        .expect("a key found under this guard is in the table");
    if let Some(copy) = &slot.copy {
        let in_class_object = slot.object().is_some_and(|object| object.still_in_class());
        let stable_non_object = slot.object().is_none() || copy.buffer_object.is_none();
        if in_class_object || stable_non_object {
            let copy = slot.for_use(copy);
            // Remember the resolved answer in the thread's 32-entry table-validated
            // TLS cache stamped with the table epoch read under this lock.
            #[cfg(feature = "diagnostics")]
            tally::BY_TABLE.fetch_add(1, Ordering::Relaxed);
            let mut flags = 0u8;
            if stable_non_object && is_small_copy(copy) {
                flags |= FLAG_IS_SMALL;
            }
            if copy.buffer_object.is_some() {
                flags |= FLAG_CHECK_OBJECT_CLASS;
            }
            let key = AnswerKey {
                starts_from: low,
                starts_before: high,
                ends_by: slot.end,
                flags,
            };
            let given_at = stamp();
            ANSWERS.with_borrow_mut(|answers| {
                answers.remember(given_at, key, Rc::new(Arc::clone(copy)));
            });
            if !in_class_object {
                note_small(copy);
            }
            return Step::Answer(Arc::clone(copy));
        }
    }
    let start = key.0;
    let bytes = slot.end - start;
    let make = if let Some(object) = slot.object().filter(|object| object.still_in_class()) {
        Make::Object(Arc::clone(object))
    } else if crate::regions::owned(start as usize, bytes as usize) {
        Make::CardOnly
    } else if crate::regions::in_graphics_heap(start as usize, slot.end as usize)
        && crate::heapfeed::feeding(start, bytes)
    {
        // Fed in the card's memory whatever its size, every buffer inside it
        // sharing its copy. Until the card buffer exists, it is the heap's
        // own title buffer that gets fed, whichever buffer is asked first.
        let first_feed = crate::heapfeed::on() && !crate::heapfeed::card_buffer_made();
        let whole = if first_feed {
            heap_buffer(table, key)
        } else {
            None
        };
        let (from, to) = whole.unwrap_or((start, slot.end));
        Make::Fed { from, to }
    } else {
        Make::Mirror
    };
    Step::Build {
        key,
        shape: slot.shape(),
        make,
    }
}

/// Makes the copy `make` describes, with no lock of the table held.
fn build(key: (u64, usize), shape: &Sighting, make: Make) -> Option<Arc<Shadow>> {
    let start = key.0;
    let bytes = shape.end() - start;
    let made = match make {
        Make::Object(object) => Shadow::uploaded_copy(object),
        Make::CardOnly => Shadow::owned_copy(start, bytes, false),
        Make::Fed { from, to } => match fed_for(start, bytes, from, to) {
            Some(shared_heap_copy) => return Some(shared_heap_copy),
            None => mirrored(start, bytes),
        },
        Make::Mirror => mirrored(start, bytes),
    };
    made.map(Arc::new)
}

enum Stored {
    Answer(Arc<Shadow>),
    /// The buffer changed while the copy was made: ask again.
    Again,
}

/// Stores `copy` in the slot `key` under the write lock, if the slot still
/// holds the ask and has `shape`. A copy whose first fill must go up has it
/// queued before the table is let go, so no other thread can see the copy
/// without it ([`first_sends`]).
fn store(
    address: u64,
    end: u64,
    key: (u64, usize),
    sighted: &Sighting,
    ours: Arc<Shadow>,
    spare: &mut Option<MadeUpload>,
) -> Stored {
    // Set when no upload memory could be made: our copy is stored without
    // its first fill.
    let mut without_memory = false;
    loop {
        let mut table = buffers_mut();
        let still_holder = table.holder(address, end) == Some(key);
        let slot = if still_holder {
            table.slot_mut(key).filter(|slot| slot.has_shape(sighted))
        } else {
            None
        };
        let Some(slot) = slot else {
            drop(table);
            discard(ours);
            return Stored::Again;
        };
        // A class copy of an object that has left its class is replaced;
        // any other copy another thread stored meanwhile is the answer.
        let replacing = !sighted.object_in_class()
            && slot
                .copy
                .as_ref()
                .is_some_and(|old| old.buffer_object.is_some());
        if !replacing && let Some(theirs) = slot.copy.clone() {
            drop(table);
            discard(ours);
            note_small(&theirs);
            return Stored::Answer(theirs);
        }
        // Buffer objects, and GPU-heap buffers whose title memory holds CPU
        // writes (read now: a close may have queued them since the decision),
        // get their bytes sent up once.
        let first_fill = ours.buffer_object.is_some() || (slot.queued() && ours.wc_taken);
        let mut cut = None;
        if first_fill && !without_memory {
            match first_sends(ours.len, spare) {
                Ok(held) => cut = Some(held),
                Err(needed) => {
                    // Nothing stored yet; both locks are let go while the
                    // memory is made.
                    drop(table);
                    without_memory = !refill(spare, needed);
                    continue;
                }
            }
        }
        if let Some(class_object) = &ours.buffer_object {
            class_object.note_first_use();
        }
        if let Some(readback) = &ours.copyback {
            readback.copy_made(&ours);
        }
        if first_fill && ours.buffer_object.is_none() {
            slot.set_queued(false);
        }
        let replaced = if replacing { slot.copy.take() } else { None };
        if replaced.is_some() {
            crate::descriptor::stage::changed(key.0, slot.end);
        }
        slot.copy = Some(Arc::clone(&ours));
        slot.bind_copy(true);
        drop(table);
        if let Some((held, piece)) = cut {
            enqueue(held, piece, &ours, Upload::FirstFill);
        } else if first_fill {
            no_upload(&ours);
        }
        if let Some(previous) = replaced {
            crate::host::retire(previous);
        }
        if ours.card.is_some() {
            CARDED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(Arc::downgrade(&ours));
        }
        if let Some(clwb) = &ours.clwb {
            super::clwb::register_shadow(clwb);
        }
        note_small(&ours);
        return Stored::Answer(ours);
    }
}

/// [`found`] through the table of title buffers.
#[track_caller]
fn lookup(at: u64, bytes: u64, end: u64) -> Option<Arc<Shadow>> {
    // Upload memory made for a first fill, carried from one try to the
    // next. Declared ahead of every table guard, so whatever is left of it
    // is dropped after they are let go.
    let mut spare: Option<MadeUpload> = None;
    loop {
        let table = buffers();
        let (key, shape, make) = match decide(&table, at, end) {
            Step::Answer(ready) => return Some(ready),
            Step::Miss => return missed(table, at, end, bytes),
            Step::Build { key, shape, make } => (key, shape, make),
        };
        drop(table);
        let fresh = build(key, &shape, make)?;
        if let Stored::Answer(stored) = store(at, end, key, &shape, fresh, &mut spare) {
            return Some(stored);
        }
    }
}

/// Drops a copy a lookup made but did not store, with no table lock held
/// (counted in diagnostics builds). The fed heap's copy is not lost: the
/// feed keeps it.
fn discard(unused: Arc<Shadow>) {
    #[cfg(feature = "diagnostics")]
    if !unused.heap_fed {
        tally::LOST.fetch_add(1, Ordering::Relaxed);
    }
    drop(unused);
}

/// Places in [`SMALL`]: small copies alive in the PC's memory alone, then
/// small copies asked for this frame with a card side and without one.
const SMALL_IN_PC: usize = 0;
const SMALL_ASKED_CARD: usize = 1;
const SMALL_ASKED_PC: usize = 2;

/// Counts a small copy once per frame it is asked for in, by where it lives
/// ([`SMALL`]).
fn note_small(copy: &Shadow) {
    if !is_small_copy(copy) {
        return;
    }
    let frame = crate::frame::frame_index();
    // A plain load first: most asks find the frame noted already, and a
    // store on every ask would have every binding thread write the line.
    if copy.asked_frame.load(Ordering::Relaxed) == frame
        || copy.asked_frame.swap(frame, Ordering::Relaxed) == frame
    {
        return;
    }
    let placement = if copy.card.is_some() {
        SMALL_ASKED_CARD
    } else {
        SMALL_ASKED_PC
    };
    SMALL[placement].fetch_add(1, Ordering::Relaxed);
}

/// The fed heap's copy for the graphics heap's title buffer `[start, start +
/// len)`, made and filled (`crate::heapfeed::fill`) as the copy of the
/// heap's title buffer `[from, to)` if it is not yet. `None` where the heap
/// is not fed, or where the card buffer exists and does not hold the
/// buffer: that buffer then gets a copy of its own.
///
/// Made with no table lock held, but one maker at a time: it happens once a
/// run, and two threads racing would each make a card buffer the heap's size
/// and the upload memory of its first fill.
fn fed_for(asked_start: u64, asked_len: u64, heap_from: u64, heap_to: u64) -> Option<Arc<Shadow>> {
    const UNMADE: &str = "its card buffer, or upload memory for its first fill, could not be made";
    static ONE_MAKER: Mutex<()> = Mutex::new(());
    let turn = ONE_MAKER.lock().unwrap_or_else(PoisonError::into_inner);
    if !crate::heapfeed::feeding(asked_start, asked_len) {
        return None;
    }
    let ready = crate::heapfeed::holding(asked_start, asked_len);
    if ready.is_some() {
        return ready;
    }
    let card_buffer_made = crate::heapfeed::card_buffer_made();
    if card_buffer_made {
        crate::heapfeed::beside(asked_start, asked_len);
        return None;
    }
    let heap_copy = Shadow::fed_copy(heap_from, heap_to - heap_from).map(Arc::new);
    if heap_copy.as_ref().is_some_and(crate::heapfeed::fill) {
        return heap_copy;
    }
    let found_now = crate::heapfeed::holding(asked_start, asked_len);
    if found_now.is_none() {
        crate::heapfeed::refused(asked_start, asked_len, UNMADE);
    }
    // What was made and not filled is dropped after the maker's turn ends.
    drop(turn);
    drop(heap_copy);
    found_now
}

/// A mirrored copy of the title buffer of `bytes` at `title_start`:
/// - Buffers eligible for [`card_for`] (`>= 256 KiB` in Resident Mode, `>= 1 MiB` otherwise)
///   allocate VRAM `on_card` directly with a demand-only `Card::cpu_side` (zero upfront L0
///   `SHARED` mirror unless CPU refresh/merge runs).
/// - Smaller title buffers stay on L0 `SHARED` (`shared_buffer`) so shader-written `declared`
///   ranges never trigger CPU reads across PCIe BAR (`0.049 GB/s` cliff).
fn mirrored(title_start: u64, bytes: u64) -> Option<Shadow> {
    let rounded = bytes.next_multiple_of(1 << 16);
    let mut card = None;

    let (seen_by_shaders, data) = if let Some(on_card) = card_for(rounded) {
        // Large VRAM-promoted buffer: allocate VRAM buffer only; `Card::cpu_side` is allocated
        // lazily on first CPU refresh/merge so GPU-only or untouched buffers pin zero `SHARED`.
        let label = || format!("title buffer {title_start:#x}+{bytes:#x} on the card");
        crate::host::name(&on_card, label);
        tracing::debug!(
            start = format_args!("{title_start:#x}"),
            len = bytes,
            "host copy: a buffer's is in the card's memory (lazy cpu_side)"
        );
        card = Some(Card::new_lazy(rounded));
        (on_card, std::ptr::null_mut())
    } else {
        // Small title buffer: L0 `SHARED` buffer in PC memory (safe for shader-write CPU merge).
        let (in_pc, ptr) = host()?.shared_buffer(crate::hostmem::HostPool::Copies, rounded)?;
        crate::host::name(&in_pc, || {
            format!("title buffer {title_start:#x}+{bytes:#x}")
        });
        (in_pc, ptr)
    };

    // SAFETY: `seen_by_shaders` is a live buffer.
    let gpu = unsafe { seen_by_shaders.GetGPUVirtualAddress() };
    let large_buffer = bytes >= 16 << 20;
    if large_buffer {
        tracing::debug!(
            start = format_args!("{title_start:#x}"),
            len = bytes,
            "host copy: a large buffer's made"
        );
    } else {
        tracing::trace!(
            start = format_args!("{title_start:#x}"),
            len = bytes,
            "host copy: a buffer's made"
        );
    }
    let mut mirror = Shadow::new(seen_by_shaders, data, gpu, title_start, bytes);
    // Small and in the PC's memory alone: counted alive until dropped.
    if card.is_none() && rounded < CARD_LEAST {
        SMALL[SMALL_IN_PC].fetch_add(1, Ordering::Relaxed);
    }
    mirror.card = card;
    mirror.clwb = Some(super::clwb::ClwbShadowState::new(
        mirror.id,
        title_start,
        bytes,
        false,
    ));
    Some(mirror)
}

// ---- The null page ----------------------------------------------------------

/// Addresses below 64 KiB: Windows (and Wine) never map them, and the
/// console never puts title memory there.
///
/// No copy is made for an ask there outside every buffer, nor for one
/// outside buffers whose window would begin there ([`loose`]). The caller
/// treats it as memory with no copy (a view stays null, a vertex buffer
/// unbound, an indexed draw dropped), and a root constant buffer or shader
/// resource view there is bound to [`zeros`], which is what a null view
/// reads. Otherwise such an ask makes the 4 MiB window at 0, holding
/// whatever the host has from 0x10000 up (under Wine, a thread's stack, read
/// through its guard page).
///
/// Measured once: the window at 0 refreshed 0.4 to 3.1 times a frame, all
/// 4 MiB each time (1.6 to 13 MB, 1 to 45 ms a frame). Only a root shader
/// resource view refreshes from its address to the copy's end (`crate::draw`,
/// `root_view`), so that was a root view at address 0. The asks seen were at
/// 0 (lengths 0, 1, 32, 80, 96, 480), at 2 (480) and at 7 (48).
const NULL_PAGE: u64 = 1 << 16;

/// Asks refused for lying in, or reaching back into, the null page.
pub(super) static NULL_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Whether `address` lies in the unmapped first 64 KiB.
pub(crate) fn in_null_page(at: u64) -> bool {
    at < NULL_PAGE
}

/// The GPU address of a 64 KiB buffer of zeros nothing ever writes, made on
/// first call: what a root view at a null address reads ([`NULL_PAGE`]).
/// `None` if it could not be made.
pub(crate) fn null_page() -> Option<u64> {
    static PAGE: OnceLock<Option<(ID3D12Resource, u64)>> = OnceLock::new();
    PAGE.get_or_init(make_zeros).as_ref().map(|&(_, gpu)| gpu)
}

fn make_zeros() -> Option<(ID3D12Resource, u64)> {
    // A committed buffer starts out zeroed.
    let (page, _) = host()?.shared_buffer(crate::hostmem::HostPool::Copies, NULL_PAGE)?;
    crate::host::name(&page, || "zeros for views at a null address".into());
    // SAFETY: `page` is a live buffer.
    let at = unsafe { page.GetGPUVirtualAddress() };
    Some((page, at))
}

/// Refuses an ask that lies in or reaches back into the null page: counted,
/// and in diagnostics builds reported by where in our code it was made.
#[track_caller]
fn refuse_null(at: u64, bytes: u64) -> Option<Arc<Shadow>> {
    #[cfg(feature = "diagnostics")]
    report_null_ask(at, bytes, Location::caller());
    #[cfg(not(feature = "diagnostics"))]
    let _reported_only_in_diagnostics = (at, bytes);
    NULL_REFUSED.fetch_add(1, Ordering::Relaxed);
    None
}

/// Diagnostics: refused null-page asks by the place in our code that called
/// [`find`] (s1's backtraces had no symbols). Each place is reported the
/// first time with its address and length, then at every power of two.
#[cfg(feature = "diagnostics")]
fn report_null_ask(address: u64, len: u64, place: &'static Location<'static>) {
    static PLACES: Mutex<Vec<(&'static Location<'static>, u64)>> = Mutex::new(Vec::new());
    let count = {
        let mut places = PLACES.lock().unwrap_or_else(PoisonError::into_inner);
        let index = match places.iter().position(|(seen, _)| *seen == place) {
            Some(index) => index,
            None => {
                places.push((place, 0));
                places.len() - 1
            }
        };
        places[index].1 += 1;
        places[index].1
    };
    if count.is_power_of_two() {
        tracing::warn!(
            address = format_args!("{address:#x}"),
            len,
            times = count,
            asked_at = %place,
            "host copy refused: the address lies in the first 64 KiB of the address space, or outside any \
             buffer with a window that would start there"
        );
    }
}

// ---- Windows outside buffers ------------------------------------------------

/// An ask no registered buffer holds; `table` is the guard the lookup read
/// under, let go here first. Refused in the null page, answered by a window
/// outside buffers ([`loose`]) anywhere else.
#[track_caller]
fn missed(
    table: RwLockReadGuard<'static, Ledger>,
    asked_at: u64,
    asked_end: u64,
    len: u64,
) -> Option<Arc<Shadow>> {
    // The miss count of `crate::bufobj`: an ask in the two heaps that finds
    // no registered object, and whether it starts inside a registered
    // buffer and runs past its end.
    #[cfg(feature = "diagnostics")]
    let crossing = crate::bufobj::counts_miss(asked_at as usize)
        .then(|| table.holder(asked_at, asked_at + 1).is_some());
    drop(table);
    // Measured once: a window at 0 refreshed 2.2 times a frame (15 ms),
    // reaching a thread's stack at 0x10000, for a refresh of 0x0+0x20.
    if in_null_page(asked_at) {
        return refuse_null(asked_at, len);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(runs_out) = crossing {
        let kind = if runs_out {
            crate::bufobj::LookupMiss::Crossing
        } else {
            crate::bufobj::LookupMiss::Unknown
        };
        crate::bufobj::missed(
            asked_at as usize,
            (asked_end - asked_at) as usize,
            Location::caller(),
            kind,
        );
    }
    let unsized_ask = len <= 1;
    loose(asked_at, asked_end, unsized_ask)
}

/// The size and alignment of a window of title memory outside buffers.
///
/// Titles use memory outside any buffer object as GPU memory too (the
/// interface's vertices, from the title's own allocator); such memory gets
/// copies of the aligned windows it touches, and a window nothing names any
/// more is let go ([`let_go_idle`]).
///
/// shortcut: a window is 4 MiB however little of it is read. One run's 803
/// windows held 3.3 GB in gameplay while everything ever asked for in them
/// lay within 1.6 GB; of another run's 3,236 MB of windows 1,988 MB were
/// ever copied, and 513 of its 782 windows (2,052 MB) were asked for with
/// no length (root views, read to the window's end). On a 256 KiB grid,
/// draws binding different ranges of the same memory each copied their own
/// range: 350 MB copied a frame against 120 MB, 7,087 write-watch askings
/// against 2,600, and 5,263 windows (4.5 GB) let go in two minutes against
/// 393 in a whole run.
pub(super) const WINDOW: u64 = 0x40_0000;

/// The windows alive, by (start, length).
pub(super) static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

/// Monotonic change stamp bumped on every insert/eviction in [`LOOSE`].
static LOOSE_STAMP: AtomicU64 = AtomicU64::new(0);

/// Current number of live windows in [`LOOSE`] (enables lock-free fast-reject when 0).
static LOOSE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Largest window length ever inserted into [`LOOSE`] (`0` when empty since start).
static LOOSE_MAX_LEN: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn loose_stamp() -> u64 {
    LOOSE_STAMP.load(Ordering::Acquire)
}

#[inline]
pub(super) fn bump_loose_stamp() {
    LOOSE_STAMP.fetch_add(1, Ordering::Release);
    super::table::bump_barrier_epoch();
}

#[inline]
pub(super) fn set_loose_count(count: usize) {
    LOOSE_COUNT.store(count, Ordering::Release);
}

/// Exact overlap check against all live windows in [`LOOSE`] for `[start, end)`.
/// Lock-free fast-reject when zero loose windows are alive.
pub(super) fn any_loose_overlap(start: u64, end: u64) -> bool {
    if start >= end || LOOSE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let max_len = LOOSE_MAX_LEN.load(Ordering::Acquire);
    if max_len == 0 {
        return false;
    }
    let lowest = start.saturating_sub(max_len);
    loose_guard()
        .range((lowest, 0)..(end, 0))
        .any(|((at, len), _)| at.saturating_add(*len) > start)
}

fn loose_guard() -> std::sync::MutexGuard<'static, BTreeMap<(u64, u64), Arc<Shadow>>> {
    LOOSE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Evicts any live loose windows overlapping `[start, end)` when a GPU-owned buffer or
/// buffer object takes over that address span (e.g., during a live settings frame reset).
/// Invalidates staged descriptors over each evicted window and returns them for retirement.
pub(super) fn evict_windows_meeting(start: u64, end: u64) -> Vec<Arc<Shadow>> {
    if start >= end || LOOSE_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let max_len = LOOSE_MAX_LEN.load(Ordering::Acquire);
    if max_len == 0 {
        return Vec::new();
    }
    let lowest = start.saturating_sub(max_len);
    let mut alive = loose_guard();
    let doomed: Vec<(u64, u64)> = alive
        .range((lowest, 0)..(end, 0))
        .filter(|((at, len), _)| at.saturating_add(*len) > start)
        .map(|(&key, _)| key)
        .collect();
    if doomed.is_empty() {
        return Vec::new();
    }
    let mut evicted = Vec::with_capacity(doomed.len());
    for key in &doomed {
        if let Some(win) = alive.remove(key) {
            evicted.push(win);
        }
    }
    set_loose_count(alive.len());
    bump_loose_stamp();
    drop(alive);
    for (at, len) in doomed {
        crate::descriptor::stage::changed(at, at.saturating_add(len));
    }
    evicted
}

/// The window holding `[address, end)`, made if it is not yet.
#[track_caller]
fn loose(from: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    let mut alive = loose_guard();
    let key = window_of(from, end, WINDOW);
    // A window that would start in the null page, for an ask just above
    // it, gets refused too. With only asks below 0x10000 refused, one run
    // still had the window at 0 (1.3 refreshes a frame, 5.6 MB, 4.6 ms),
    // made by asks at or just above 0x10000 outside every buffer. Those come
    // from the directory of title memory by address (`crate::memory`): it
    // copies the 64 KiB page a shader reached through a raw address (the
    // structure builder's stages reached page 0x10000) and asks for that
    // page's start with no length; under Wine 0x10000 is a thread's stack
    // ("a copy of title memory spans a guard page ... copy=0x0+0x400000
    // region=0x11000").
    if in_null_page(key.0) {
        drop(alive);
        return refuse_null(from, end - from);
    }
    // Noted with the lock held, as the copy is handed out: see
    // `let_go_idle`.
    let note_ask = |window: &Shadow| {
        crate::host::note_used(&window.used);
        window.asked[0].fetch_min(from, Ordering::Relaxed);
        window.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            window.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    if let Some(known) = alive.get(&key) {
        note_ask(known);
        return Some(Arc::clone(known));
    }
    let made_window = Arc::new(new_window(from, end, key)?);
    note_ask(&made_window);
    alive.insert(key, Arc::clone(&made_window));
    LOOSE_MAX_LEN.fetch_max(key.1, Ordering::Release);
    set_loose_count(alive.len());
    bump_loose_stamp();
    crate::descriptor::stage::changed(key.0, key.0 + key.1);
    Some(made_window)
}

/// Makes the window `(start, len)` for the ask `[address, end)`.
#[track_caller]
fn new_window(ask_from: u64, ask_end: u64, (base, size): (u64, u64)) -> Option<Shadow> {
    let asked = (ask_end - ask_from) as usize;
    let (low, span) = (base as usize, size as usize);
    // In memory the GPU owns the window is a card-only copy kept all run.
    // Bytes there outside buffers are seen by no buffer's copy; reported,
    // though none should exist (the title's pool holds only buffer and
    // texture objects).
    if crate::regions::owned(low, span) {
        crate::regions::refused(crate::regions::FellBack::Window, ask_from as usize, asked);
        return Shadow::owned_copy(base, size, true);
    }
    // Partly over a GPU-heap buffer (`crate::wcheap`): mirrored like any
    // window, its bytes there taken from title memory (counted and said).
    if crate::regions::touches_taken(low, span) {
        let caller = Location::caller();
        crate::regions::window_over_taken(ask_from as usize, asked, low, span, caller);
    }
    // Mapped in the card's memory while there is room (`WINDOW_MAPPED_MOST`).
    let on_card = window_mapped_for(size);
    let mapped = on_card.is_some();
    let (buffer, data) = match on_card {
        Some(pair) => pair,
        None => host()?.shared_buffer(crate::hostmem::HostPool::Copies, size)?,
    };
    crate::host::name(&buffer, || format!("title memory {base:#x}+{size:#x}"));
    // SAFETY: `buffer` is a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::trace!(
        start = format_args!("{base:#x}"),
        len = size,
        "host copy made for memory outside any buffer"
    );
    #[cfg(feature = "diagnostics")]
    if crate::bufobj::counts_miss(ask_from as usize) {
        super::table::window_made_in_heaps();
    }
    let mut fresh = Shadow::new(buffer, data, gpu, base, size);
    fresh.window = true;
    fresh.bar_mapped = mapped;
    Some(fresh)
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over, each byte once. Beside the windows' own bytes ([`memory`]), the
/// difference is memory in more than one window, copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    cover(loose_guard().keys().copied())
}

/// Diagnostics: the windows alive whose lowest ask lies in the two heaps,
/// and their bytes.
#[cfg(feature = "diagnostics")]
pub(super) fn windows_in_heaps() -> (u64, u64) {
    let alive = loose_guard();
    let in_heaps = alive
        .values()
        .filter(|w| crate::bufobj::counts_miss(w.asked[0].load(Ordering::Relaxed) as usize));
    in_heaps.fold((0, 0), |(count, bytes), w| (count + 1, bytes + w.len))
}

// ---- Device-removed reports -------------------------------------------------

/// For device-removed reports: the copy of title memory whose host range
/// starts nearest below host GPU address `va`, and where `va` falls in it.
pub(crate) fn near(va: u64) -> String {
    use std::fmt::Write;
    // (host GPU address, title start, length) of every copy alive.
    let mut spans: Vec<(u64, u64, u64)> = Vec::new();
    for copy in buffers().copies() {
        spans.push((copy.gpu, copy.start, copy.len));
    }
    for window in loose_guard().values() {
        spans.push((window.gpu, window.start, window.len));
    }
    let mut below: Option<(u64, u64, u64)> = None;
    let mut above: Option<(u64, u64, u64)> = None;
    for &span in &spans {
        let best = if span.0 <= va { &mut below } else { &mut above };
        let better = match *best {
            None => true,
            Some(current) if span.0 <= va => span > current,
            Some(current) => span < current,
        };
        if better {
            *best = Some(span);
        }
    }
    let mut text = String::new();
    match below {
        Some((gpu, start, len)) => {
            let offset = va - gpu;
            let _ = write!(
                text,
                "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {offset:#x}"
            );
        }
        None => text.push_str("; no title memory copy below it"),
    }
    if let Some((gpu, start, len)) = above {
        let total = spans.len();
        let _ = write!(
            text,
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({total} copies in all)"
        );
    }
    text
}

#[cfg(test)]
mod tls_cache_tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    struct MockCopy {
        id: u32,
        in_class: AtomicBool,
    }

    #[test]
    fn tls_answer_cache_holds_32_entries_evicts_clock_and_invalidates_in_o1() {
        let mut cache: AnswerCache<Rc<Arc<MockCopy>>, REMEMBERED> = AnswerCache::new();
        assert_eq!(REMEMBERED, 32);

        let copies: Vec<Arc<MockCopy>> = (0..34u32)
            .map(|id| {
                Arc::new(MockCopy {
                    id,
                    in_class: AtomicBool::new(true),
                })
            })
            .collect();

        // Populate all 32 slots at epoch 7.
        for i in 0..32usize {
            let base = 0x1000_0000 + (i as u64) * 0x1_0000;
            cache.remember(
                7,
                AnswerKey {
                    starts_from: base,
                    starts_before: base + 0x8000,
                    ends_by: base + 0x1_0000,
                    flags: if i % 2 == 0 { FLAG_IS_SMALL } else { 0 },
                },
                Rc::new(Arc::clone(&copies[i])),
            );
        }
        assert_eq!(cache.len, 32);

        // Every one of the 32 entries hits cleanly at epoch 7, and MRU tracks last_hit.
        for i in (0..32usize).rev() {
            let base = 0x1000_0000 + (i as u64) * 0x1_0000;
            let hit = cache
                .lookup(7, base + 0x100, base + 0x4000, |_| true, |v| v.id)
                .expect("cached hit");
            assert_eq!(hit.0, i as u32);
            assert_eq!(hit.1 & FLAG_IS_SMALL != 0, i % 2 == 0);
            assert_eq!(cache.last_hit, i);
            // Boundary misses: past starts_before or past ends_by.
            assert!(
                cache
                    .lookup(7, base + 0x8000, base + 0x8100, |_| true, |v| v.id)
                    .is_none()
            );
            assert!(
                cache
                    .lookup(7, base + 0x100, base + 0x1_0001, |_| true, |v| v.id)
                    .is_none()
            );
        }

        // Inserting 33rd entry replaces slot 0 via clock cursor.
        let base32 = 0x1000_0000 + 32 * 0x1_0000;
        cache.remember(
            7,
            AnswerKey {
                starts_from: base32,
                starts_before: base32 + 0x8000,
                ends_by: base32 + 0x1_0000,
                flags: 0,
            },
            Rc::new(Arc::clone(&copies[32])),
        );
        assert_eq!(cache.len, 32);
        assert!(
            cache
                .lookup(7, 0x1000_0100, 0x1000_0200, |_| true, |v| v.id)
                .is_none()
        );
        assert_eq!(
            cache.lookup(7, base32 + 0x100, base32 + 0x200, |_| true, |v| v.id),
            Some((32, 0))
        );
        // Slot 0's Arc refcount dropped back to 1 when evicted.
        assert_eq!(Arc::strong_count(&copies[0]), 1);

        // Epoch bump to 8 invalidates all 32 entries in O(1) and drops all cached Arcs.
        assert!(
            cache
                .lookup(8, base32 + 0x100, base32 + 0x200, |_| true, |v| v.id)
                .is_none()
        );
        assert_eq!(cache.len, 0);
        for c in &copies {
            assert_eq!(Arc::strong_count(c), 1);
        }
    }

    #[test]
    fn tls_answer_cache_evicts_object_entry_when_it_leaves_class() {
        let mut cache: AnswerCache<Rc<Arc<MockCopy>>, REMEMBERED> = AnswerCache::new();
        let obj = Arc::new(MockCopy {
            id: 99,
            in_class: AtomicBool::new(true),
        });
        cache.remember(
            12,
            AnswerKey {
                starts_from: 0x4000_0000,
                starts_before: 0x4001_0000,
                ends_by: 0x4001_0000,
                flags: FLAG_CHECK_OBJECT_CLASS,
            },
            Rc::new(Arc::clone(&obj)),
        );
        assert_eq!(
            cache.lookup(
                12,
                0x4000_0100,
                0x4000_0200,
                |c| c.in_class.load(Ordering::Acquire),
                |c| c.id
            ),
            Some((99, FLAG_CHECK_OBJECT_CLASS))
        );
        // Object leaves its class without bumping table epoch -> cache must miss & evict it.
        obj.in_class.store(false, Ordering::Release);
        assert!(
            cache
                .lookup(
                    12,
                    0x4000_0100,
                    0x4000_0200,
                    |c| c.in_class.load(Ordering::Acquire),
                    |c| c.id
                )
                .is_none()
        );
        assert_eq!(cache.len, 0);
        assert_eq!(Arc::strong_count(&obj), 1);
    }

    #[test]
    fn tls_answer_cache_concurrent_epoch_bumps_never_return_stale_hits() {
        let shared_epoch = AtomicU64::new(1);
        let gate = Barrier::new(5);
        std::thread::scope(|s| {
            for tid in 0..4u32 {
                let shared_epoch = &shared_epoch;
                let gate = &gate;
                s.spawn(move || {
                    let mut cache: AnswerCache<u64, REMEMBERED> = AnswerCache::new();
                    gate.wait();
                    for round in 0..2000u64 {
                        let ep = shared_epoch.load(Ordering::Acquire);
                        let addr = 0x2000_0000 + (u64::from(tid) << 20) + (round & 31) * 0x1000;
                        if let Some((seen_ep, _)) =
                            cache.lookup(ep, addr, addr + 0x100, |_| true, |&v| v)
                        {
                            assert_eq!(seen_ep, ep, "stale epoch hit");
                        } else {
                            cache.remember(
                                ep,
                                AnswerKey {
                                    starts_from: addr,
                                    starts_before: addr + 0x1000,
                                    ends_by: addr + 0x1000,
                                    flags: 0,
                                },
                                ep,
                            );
                        }
                    }
                });
            }
            s.spawn(|| {
                gate.wait();
                for _ in 0..200 {
                    shared_epoch.fetch_add(1, Ordering::Release);
                    std::thread::yield_now();
                }
            });
        });
    }
}
