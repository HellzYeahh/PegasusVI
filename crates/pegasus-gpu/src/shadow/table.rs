//! The registry of title buffers: every buffer the title made, keyed by
//! where it starts and which API resource registered it, with its host copy
//! once one is made.
//!
//! Recording threads read it on every ask for a copy, so it sits behind a
//! reader-writer lock. Every write section goes through [`buffers_mut`],
//! which also advances a change counter: answers a thread remembered from an
//! earlier read (`lookup::Remembered`) carry the counter they were given under and
//! are ignored once it moves.

use std::collections::btree_map;
use std::sync::{PoisonError, RwLockReadGuard, RwLockWriteGuard};

use crate::bufobj::{BufferObject, LockClose};

use super::lookup::{kept, windows_meeting};
use super::uploads::{Upload, owned_upload};
use super::*;

/// How many buffers starting at or below an address are tried when looking
/// for the one that holds it, nearest first.
const HOLDER_SCAN: usize = 64;

/// How many buffers starting below a range's end are tried when looking for
/// the ones that share a byte with it.
const OVERLAP_SCAN: usize = 256;

/// What became of a registration, as far as its copy goes.
enum Class {
    /// Copied from title memory like any other title memory.
    Plain,
    /// Part of the write-combined heap handed to the GPU (`crate::wcheap`):
    /// its copy lives in the card's memory and is never refreshed from title
    /// memory. `queued` is set while title memory holds bytes the CPU wrote
    /// (initial data, a closed write lock) that must go up once the copy
    /// exists.
    GpuHeap { queued: bool },
    /// A buffer object of `crate::bufobj`. While the object is in its class
    /// the copy is [`Shadow::uploaded_copy`], made on first use; after it
    /// leaves the class, an ordinary mirrored copy.
    Object(Arc<BufferObject>),
}

/// One registered title buffer.
pub(super) struct Registration {
    /// The first address past the buffer.
    pub(super) end: u64,
    pub(super) copy: Option<Arc<Shadow>>,
    role: Class,
}

impl Registration {
    pub(super) fn in_gpu_heap(&self) -> bool {
        matches!(self.role, Class::GpuHeap { .. })
    }

    /// A GPU-heap buffer whose CPU-written bytes still wait for its copy.
    pub(super) fn queued(&self) -> bool {
        matches!(self.role, Class::GpuHeap { queued: true })
    }

    pub(super) fn set_queued(&mut self, value: bool) {
        if let Class::GpuHeap { queued } = &mut self.role {
            *queued = value;
        }
    }

    /// The buffer object this registration belongs to, if any.
    pub(super) fn object(&self) -> Option<&Arc<BufferObject>> {
        match &self.role {
            Class::Object(object) => Some(object),
            _ => None,
        }
    }

    fn belongs_to(&self, object: &Arc<BufferObject>) -> bool {
        self.object().is_some_and(|mine| Arc::ptr_eq(mine, object))
    }

    /// What a lookup must find unchanged before it stores a copy it made
    /// from this slot with the lock let go.
    pub(super) fn shape(&self) -> Sighting {
        Sighting {
            end: self.end,
            gpu_heap: self.in_gpu_heap(),
            object: self
                .object()
                .map(|object| (Arc::clone(object), object.still_in_class())),
        }
    }

    /// Whether the slot still has `shape`. A queued upload does not count:
    /// a close may set it at any time and the store reads it afresh.
    pub(super) fn has_shape(&self, shape: &Sighting) -> bool {
        if self.end != shape.end || self.in_gpu_heap() != shape.gpu_heap {
            return false;
        }
        match (self.object(), &shape.object) {
            (Some(now), Some((then, was_in_class))) => {
                Arc::ptr_eq(now, then) && now.still_in_class() == *was_in_class
            }
            (now, then) => now.is_none() && then.is_none(),
        }
    }
}

/// A slot as a lookup saw it ([`Registration::shape`]).
pub(super) struct Sighting {
    end: u64,
    gpu_heap: bool,
    object: Option<(Arc<BufferObject>, bool)>,
}

impl Sighting {
    pub(super) fn end(&self) -> u64 {
        self.end
    }

    /// The slot belonged to a buffer object that was in its class.
    pub(super) fn object_in_class(&self) -> bool {
        self.object.as_ref().is_some_and(|(_, in_class)| *in_class)
    }
}

/// The registered buffers by (start address, registering resource).
pub(super) struct Ledger {
    slots: BTreeMap<(u64, usize), Registration>,
}

impl Ledger {
    const fn new() -> Ledger {
        Ledger {
            slots: BTreeMap::new(),
        }
    }

    pub(super) fn slot(&self, key: (u64, usize)) -> Option<&Registration> {
        self.slots.get(&key)
    }

    pub(super) fn slot_mut(&mut self, key: (u64, usize)) -> Option<&mut Registration> {
        self.slots.get_mut(&key)
    }

    /// Buffers starting at or below `address`, nearest first.
    fn at_or_below(
        &self,
        address: u64,
    ) -> std::iter::Rev<btree_map::Range<'_, (u64, usize), Registration>> {
        self.slots.range(..=(address, usize::MAX)).rev()
    }

    /// Buffers starting exactly at `start`, whatever resource.
    fn starting_at(&self, start: u64) -> btree_map::Range<'_, (u64, usize), Registration> {
        self.slots.range((start, 0)..=(start, usize::MAX))
    }

    fn starting_at_mut(
        &mut self,
        start: u64,
    ) -> btree_map::RangeMut<'_, (u64, usize), Registration> {
        self.slots.range_mut((start, 0)..=(start, usize::MAX))
    }

    /// Among the [`OVERLAP_SCAN`] buffers starting nearest below `end`, those
    /// that reach past `start`.
    fn meeting(
        &self,
        start: u64,
        end: u64,
    ) -> impl Iterator<Item = (&(u64, usize), &Registration)> {
        let candidates = self.slots.range(..(end, 0)).rev().take(OVERLAP_SCAN);
        candidates.filter(move |(_, slot)| slot.end > start)
    }

    /// The innermost buffer holding all of `[address, end)`.
    pub(super) fn holder(&self, address: u64, end: u64) -> Option<(u64, usize)> {
        for (key, slot) in self.at_or_below(address).take(HOLDER_SCAN) {
            if slot.end >= end {
                return Some(*key);
            }
        }
        None
    }

    /// Where the first buffer starting above `address` starts (`u64::MAX`
    /// if none does).
    fn next_start_above(&self, address: u64) -> u64 {
        let above = address
            .checked_add(1)
            .and_then(|first| self.slots.range((first, 0)..).next());
        above.map_or(u64::MAX, |((start, _), _)| *start)
    }

    /// The copies of buffers starting in `[from, to)`.
    #[cfg(feature = "diagnostics")]
    pub(super) fn copies_from(&self, from: u64, to: u64) -> impl Iterator<Item = &Arc<Shadow>> {
        self.slots
            .range((from, 0)..(to, 0))
            .filter_map(|(_, slot)| slot.copy.as_ref())
    }

    /// Every copy the table holds.
    pub(super) fn copies(&self) -> impl Iterator<Item = &Arc<Shadow>> {
        self.slots.values().filter_map(|slot| slot.copy.as_ref())
    }

    /// Removes the buffers starting at `start` that `which` picks, lowest
    /// resource first.
    fn take_at(&mut self, start: u64, which: impl Fn(&Registration) -> bool) -> Vec<Registration> {
        let picked: Vec<(u64, usize)> = self
            .starting_at(start)
            .filter(|(_, slot)| which(slot))
            .map(|(key, _)| *key)
            .collect();
        picked
            .iter()
            .filter_map(|key| self.slots.remove(key))
            .collect()
    }
}

static TABLE: RwLock<Ledger> = RwLock::new(Ledger::new());

/// Write sections the table has had since the start ([`buffers_mut`]).
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// The table's change count as of now.
pub(super) fn stamp() -> u64 {
    CHANGES.load(Ordering::Acquire)
}

pub(super) fn buffers() -> RwLockReadGuard<'static, Ledger> {
    TABLE.read().unwrap_or_else(PoisonError::into_inner)
}

/// The table for a change. The count moves with the lock held and before
/// the caller touches anything, so an answer remembered from before the
/// change can never be used after it.
pub(super) fn buffers_mut() -> RwLockWriteGuard<'static, Ledger> {
    let table = TABLE.write().unwrap_or_else(PoisonError::into_inner);
    CHANGES.fetch_add(1, Ordering::Release);
    table
}

/// What `crate::wcheap::registering` decided a new title buffer is.
pub(crate) enum RegisteredAs {
    /// Copied from title memory like any other.
    TitleCopied,
    /// Part of the write-combined heap handed to the GPU (`crate::wcheap`),
    /// and whether title memory already holds CPU-written initial data.
    GpuOwned(bool),
    /// The registration of a `crate::bufobj` buffer object.
    Uploaded(Arc<BufferObject>),
}

/// The title made a buffer of `len` bytes at `start`, registered by API
/// resource `resource`. Inside the title's creation of a GPU-heap buffer or
/// a buffer object (`crate::wcheap::registering`) it takes its bytes over
/// before anything can ask for them: other buffers still registered there
/// leave the table with their copies, and for a GPU-heap buffer the windows
/// outside buffers already over it are counted
/// (`crate::regions::FellBack::WindowAtTake`).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let how = crate::wcheap::registering(start as usize, len as usize);
    insert(resource, start, len, how);
}

/// A buffer object of `crate::bufobj` that no API resource registered while
/// it was being created: registered when the creation returns, under
/// resource 0, at its count x stride.
pub(crate) fn register_object(object: Arc<BufferObject>) {
    let (at, bytes) = (object.base as u64, object.bytes as u64);
    insert(0, at, bytes, RegisteredAs::Uploaded(object));
}

/// Whether some registered buffer shares a byte with `[start, start + len)`
/// (an empty range counts as one byte).
pub(crate) fn meets_registered(from: usize, bytes: usize) -> bool {
    let low = from as u64;
    let high = low + bytes.max(1) as u64;
    buffers().meeting(low, high).next().is_some()
}

pub(super) fn insert(resource: usize, start: u64, len: u64, how: RegisteredAs) {
    let end = start + len;
    let class = match how {
        RegisteredAs::TitleCopied => Class::Plain,
        RegisteredAs::GpuOwned(cpu_wrote) => Class::GpuHeap { queued: cpu_wrote },
        RegisteredAs::Uploaded(object) => Class::Object(object),
    };
    let gpu_heap = matches!(class, Class::GpuHeap { .. });
    // The new buffer's bytes as the other modules count them.
    let span = (start as usize, len as usize);
    let object = matches!(class, Class::Object(_));
    // Copies of buffers this registration pushes out: retired once the
    // table is let go.
    let mut pushed_out: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut table = buffers_mut();
        // Something other than an object landing on an object still in its
        // class: the object's entry is not this one. Expected never.
        let over_live_object = |table: &Ledger| {
            table
                .meeting(start, end)
                .any(|(_, slot)| slot.object().is_some_and(|o| o.still_in_class()))
        };
        if !object && crate::bufobj::any_registered() && over_live_object(&table) {
            crate::bufobj::registered_over(span.0, span.1);
        }
        if gpu_heap || object {
            // These own their bytes outright. A GPU-heap buffer spares other
            // registrations of its own resource; an object spares nothing.
            let doomed: Vec<(u64, usize)> = table
                .meeting(start, end)
                .map(|(key, _)| *key)
                .filter(|key| object || key.1 != resource)
                .collect();
            for key in doomed {
                let removed = table.slots.remove(&key);
                if let Some(slot) = &removed {
                    crate::descriptor::stage::changed(key.0, slot.end);
                }
                // A key already gone still counts, as a stale entry with
                // no copy.
                let copy = removed.and_then(|slot| slot.copy);
                if gpu_heap {
                    crate::wcheap::stale_entry(copy.is_some());
                }
                pushed_out.extend(copy);
            }
        }
        let fresh = Registration {
            end,
            copy: None,
            role: class,
        };
        // Re-registering the same key: the old range, if longer, changes
        // hands too. Told under the lock, like every change, so no lookup
        // pairs the new table with the old count.
        let reach = match table.slots.insert((start, resource), fresh) {
            Some(previous) => end.max(previous.end),
            None => end,
        };
        crate::descriptor::stage::changed(start, reach);
    }
    for copy in pushed_out {
        crate::host::retire(copy);
    }
    if gpu_heap {
        let already = windows_meeting(start, end);
        let refuse =
            |_| crate::regions::refused(crate::regions::FellBack::WindowAtTake, span.0, span.1);
        (0..already).for_each(refuse);
    }
}

/// Removes the buffers at `start` that `which` picks, telling the staged
/// views each range changed. Returns how many went and their copies.
fn release_at(start: u64, which: impl Fn(&Registration) -> bool) -> (usize, Vec<Arc<Shadow>>) {
    let mut table = buffers_mut();
    let gone = table.take_at(start, which);
    let count = gone.len();
    let mut copies = Vec::with_capacity(count);
    for slot in gone {
        crate::descriptor::stage::changed(start, slot.end);
        copies.extend(slot.copy);
    }
    (count, copies)
}

/// The buffer object was released, or another creation took its memory:
/// every registration of it leaves the table. Its copies are retired; lists
/// and uploads that still hold them keep them alive.
pub(crate) fn let_go_object(object: &Arc<BufferObject>) {
    let (_, copies) = release_at(object.base as u64, |slot| slot.belongs_to(object));
    for copy in copies {
        crate::host::retire(copy);
    }
}

/// A write lock on the buffer object closed. If its class copy exists, the
/// whole object goes up from title memory ahead of the next submission
/// ([`owned_sends`](super::owned_sends)); if not, its first use reads title
/// memory anyway.
pub(crate) fn object_written(object: &Arc<BufferObject>) -> LockClose {
    let copy = buffers()
        .starting_at(object.base as u64)
        .find(|(_, slot)| slot.belongs_to(object))
        .and_then(|(_, slot)| slot.copy.clone())
        .filter(|copy| copy.buffer_object.is_some());
    let Some(copy) = copy else {
        return LockClose::NotYetUsed;
    };
    owned_upload(&copy, Upload::LockClosed);
    LockClose::SentUp
}

/// Under the write lock, the first GPU-heap buffer at `start`: its copy when
/// `usable` accepts it, otherwise the buffer is marked so its bytes go up
/// when the copy is made (`Some(None)`). `None` when no GPU-heap buffer
/// starts there.
fn heap_copy_or_mark(start: u64, usable: impl Fn(&Shadow) -> bool) -> Option<Option<Arc<Shadow>>> {
    let mut table = buffers_mut();
    let slot = table
        .starting_at_mut(start)
        .map(|(_, slot)| slot)
        .find(|slot| slot.in_gpu_heap())?;
    if let Some(copy) = slot.copy.as_ref().filter(|copy| usable(copy)) {
        return Some(Some(Arc::clone(copy)));
    }
    slot.set_queued(true);
    Some(None)
}

/// The GPU-heap buffer at `start` closed a write lock: its bytes go up from
/// title memory ahead of the next submission, or once its copy is made.
/// `Some(true)` when they went up now, `Some(false)` when they wait for the
/// copy, `None` when no such buffer is registered there.
pub(crate) fn taken_written(at: u64) -> Option<bool> {
    // Usually the copy exists: the shared lock finds it without a change.
    let ready = buffers()
        .starting_at(at)
        .map(|(_, slot)| slot)
        .find(|slot| slot.in_gpu_heap())
        .and_then(|slot| slot.copy.clone())
        .filter(|copy| copy.wc_taken);
    let copy = match ready {
        Some(copy) => copy,
        None => match heap_copy_or_mark(at, |copy| copy.wc_taken)? {
            Some(copy) => copy,
            None => return Some(false),
        },
    };
    owned_upload(&copy, Upload::LockClosed);
    Some(true)
}

/// The readback object at `start` (`crate::copyback`) had a CPU write found
/// when a lock closed: its bytes go up ahead of the next submission, or once
/// its copy is made. True when they went up now.
pub(crate) fn readback_written(at: u64) -> bool {
    let Some(Some(copy)) = heap_copy_or_mark(at, |copy| copy.copyback.is_some()) else {
        return false;
    };
    owned_upload(&copy, Upload::ReadbackWrite);
    true
}

/// The GPU-heap buffer at `start` was released (`crate::wcheap`): it leaves
/// the table and its copy is retired. Whether one was registered there.
pub(crate) fn let_go_taken(at: u64) -> bool {
    let (count, copies) = release_at(at, Registration::in_gpu_heap);
    for copy in copies {
        crate::host::retire(copy);
    }
    count > 0
}

/// The title released the buffer. Its copy lives on in whatever lists hold
/// it.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut table = buffers_mut();
    // Whatever else covers the range answers for it from now on.
    if let Some(slot) = table.slots.remove(&(start, resource)) {
        crate::descriptor::stage::changed(start, slot.end);
    }
}

/// Start and length of the registered buffer holding `address`, with no
/// copy made (diagnostics: naming the buffer a dropped root view points at).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    let table = buffers();
    let key = table.holder(address, address.checked_add(1)?)?;
    table.slot(key).map(|slot| (key.0, slot.end - key.0))
}

/// [`Ledger::holder`] of `table`.
#[cfg(test)]
pub(super) fn holding(table: &Ledger, address: u64, end: u64) -> Option<(u64, usize)> {
    table.holder(address, end)
}

/// [`Ledger::holder`], with the addresses around `address` whose asks (ending
/// at or below the holder's end) are sure to find the same holder while the
/// table stays as it is: from the nearest start at or below `address`, or
/// past the furthest end of the buffers skipped on the way down if that is
/// higher, to the next start above `address`.
///
/// Why that holds: in that span the buffers starting at or below the ask are
/// the same ones in the same order, and those skipped end before the span
/// begins, so none of them can hold an ask that starts inside it.
pub(super) fn holding_span(
    table: &Ledger,
    address: u64,
    end: u64,
) -> Option<((u64, usize), u64, u64)> {
    let mut walk = table.at_or_below(address).take(HOLDER_SCAN).peekable();
    let nearest = walk.peek()?.0.0;
    let mut low = nearest;
    for (key, slot) in walk {
        if slot.end >= end {
            return Some((*key, low, table.next_start_above(address)));
        }
        low = low.max(slot.end);
    }
    None
}

/// The outermost registered buffer of the graphics heap that contains the
/// buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// resource over its transient pool, frame heaps and pools), which every
/// other buffer of the heap lies in. `None` when `key` is outside the heap.
pub(super) fn heap_buffer(table: &Ledger, key: (u64, usize)) -> Option<(u64, u64)> {
    let inner_end = table.slot(key)?.end;
    let in_heap =
        |low: u64, high: u64| crate::regions::in_graphics_heap(low as usize, high as usize);
    if !in_heap(key.0, inner_end) {
        return None;
    }
    // Lowest start first; among buffers sharing that start, the longest.
    let mut outer: Option<(u64, u64)> = None;
    for (&(start, _), slot) in table.slots.range(..=(key.0, usize::MAX)) {
        if let Some((low, _)) = outer
            && start != low
        {
            break;
        }
        if slot.end >= inner_end && in_heap(start, slot.end) {
            let reach = outer.map_or(slot.end, |(_, far)| far.max(slot.end));
            outer = Some((start, reach));
        }
    }
    outer
}

/// How many bytes from `base` a buffer view described as `[base, base +
/// width)`, whose elements end at `read_end`, should be looked up by:
/// `width`, unless the description pads the buffer registered at `base`.
///
/// For the placed views of its vertex and index buffers the title gives a
/// width of count x stride rounded up to 16 B (`desc_create_buffer_srv_r16_q`
/// 0x1415E6C70, `desc_create_buffer_srv_raw_q` 0x144EC5A70;
/// `gbuf_create_resource` 0x14006DC20 sizes their API resource the same
/// way). The memory behind them is count x stride on a 16 B allocation, and
/// a buffer with no API resource is registered at count x stride
/// (`crate::bufobj`), so the last 4 to 12 bytes of the padded width belong
/// to no registered buffer. Looked up at that width the view missed every
/// buffer and got a window outside buffers. So when no registered buffer
/// holds the padded range, the longest buffer at `base` rounds up to exactly
/// `width`, and the elements end inside it, that buffer's length is used.
pub(crate) fn view_extent(origin: u64, described: u64, elements_end: u64) -> u64 {
    trimmed_width(origin, described, elements_end).unwrap_or(described)
}

fn trimmed_width(base: u64, width: u64, read_end: u64) -> Option<u64> {
    if width == 0 || width % 16 != 0 {
        return None;
    }
    let end = base.checked_add(width)?;
    // A remembered answer covers it: some registered buffer holds the view.
    let remembered = kept(base, end, |_| ()).is_some();
    if remembered {
        return None;
    }
    let table = buffers();
    if table.holder(base, end).is_some() {
        return None;
    }
    let (_, longest) = table.starting_at(base).max_by_key(|(_, slot)| slot.end)?;
    let bytes = longest.end - base;
    let rounds_to_width = bytes.next_multiple_of(16) == width;
    let reads_inside = read_end <= longest.end;
    #[cfg(feature = "diagnostics")]
    {
        // A buffer registered in the cut-off tail would mean those bytes are
        // not alignment padding after all (expected never).
        let tail_taken = table
            .slots
            .range((longest.end, 0)..(end, 0))
            .next()
            .is_some();
        let caller_chain = longest.object().map(|object| object.writer_chain());
        drop(table);
        trims::seen(trims::Seen {
            base,
            bytes,
            width,
            rounds_to_width,
            reads_inside,
            tail_taken,
            chain: caller_chain,
        });
    }
    (rounds_to_width && reads_inside).then_some(bytes)
}

/// Diagnostics of [`view_extent`] and of windows outside buffers made in
/// the two heaps.
#[cfg(feature = "diagnostics")]
mod trims {
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::writers::{CHAIN_DEPTH, chain_text};

    /// One [`super::view_extent`] decision.
    pub(super) struct Seen {
        pub(super) base: u64,
        pub(super) bytes: u64,
        pub(super) width: u64,
        pub(super) rounds_to_width: bool,
        pub(super) reads_inside: bool,
        pub(super) tail_taken: bool,
        pub(super) chain: Option<[u64; CHAIN_DEPTH]>,
    }

    /// Running totals since the start.
    struct Running {
        /// Views trimmed, by how many bytes came off (1 to 15).
        trimmed: [AtomicU64; 16],
        /// Left at the padded width: the buffer does not round up to it.
        not_rounding: AtomicU64,
        /// Left at the padded width: the elements end past the buffer.
        past_end: AtomicU64,
        /// Trimmed although another buffer is registered in the tail.
        tail_taken: AtomicU64,
        /// Windows outside buffers made for asks in the two heaps.
        windows: AtomicU64,
    }

    static LIVE: Running = Running {
        trimmed: [const { AtomicU64::new(0) }; 16],
        not_rounding: AtomicU64::new(0),
        past_end: AtomicU64::new(0),
        tail_taken: AtomicU64::new(0),
        windows: AtomicU64::new(0),
    };

    /// A reading of [`LIVE`].
    #[derive(Clone, Copy)]
    struct Totals {
        trimmed: [u64; 16],
        not_rounding: u64,
        past_end: u64,
        tail_taken: u64,
        windows: u64,
    }

    impl Totals {
        const ZERO: Totals = Totals {
            trimmed: [0; 16],
            not_rounding: 0,
            past_end: 0,
            tail_taken: 0,
            windows: 0,
        };

        fn now() -> Totals {
            Totals {
                trimmed: std::array::from_fn(|i| LIVE.trimmed[i].load(Relaxed)),
                not_rounding: LIVE.not_rounding.load(Relaxed),
                past_end: LIVE.past_end.load(Relaxed),
                tail_taken: LIVE.tail_taken.load(Relaxed),
                windows: LIVE.windows.load(Relaxed),
            }
        }

        fn all_trimmed(&self) -> u64 {
            self.trimmed.iter().sum()
        }
    }

    /// The totals the previous report printed.
    static PREVIOUS: Mutex<Totals> = Mutex::new(Totals::ZERO);

    /// Per creation chain of the buffer trimmed to (all zeros: a buffer of
    /// the API's).
    #[derive(Default)]
    struct Origin {
        views_trimmed: u64,
        distinct: u64,
        largest_trim: u64,
    }

    static ORIGINS: Mutex<Option<HashMap<[u64; CHAIN_DEPTH], Origin>>> = Mutex::new(None);

    /// Buffers (start, bytes) trimmed to so far, up to [`DISTINCT_CAP`].
    static DISTINCT: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);
    const DISTINCT_CAP: usize = 1 << 16;

    pub(super) fn seen(what: Seen) {
        if !what.rounds_to_width {
            LIVE.not_rounding.fetch_add(1, Relaxed);
            return;
        }
        if !what.reads_inside {
            LIVE.past_end.fetch_add(1, Relaxed);
            return;
        }
        let trim = what.width - what.bytes;
        LIVE.trimmed[trim as usize].fetch_add(1, Relaxed);
        if what.tail_taken {
            LIVE.tail_taken.fetch_add(1, Relaxed);
        }
        let first_time = {
            let mut guard = DISTINCT.lock().unwrap_or_else(|e| e.into_inner());
            let set = guard.get_or_insert_with(HashSet::new);
            set.len() < DISTINCT_CAP && set.insert((what.base, what.bytes))
        };
        let mut guard = ORIGINS.lock().unwrap_or_else(|e| e.into_inner());
        let origin = guard
            .get_or_insert_with(HashMap::new)
            .entry(what.chain.unwrap_or([0; CHAIN_DEPTH]))
            .or_default();
        origin.views_trimmed += 1;
        origin.distinct += u64::from(first_time);
        origin.largest_trim = origin.largest_trim.max(trim);
    }

    pub(super) fn count_window() {
        LIVE.windows.fetch_add(1, Relaxed);
    }

    fn or_none(pieces: Vec<String>, separator: &str) -> String {
        if pieces.is_empty() {
            String::from("none")
        } else {
            pieces.join(separator)
        }
    }

    pub(super) fn print(frames: f64) {
        let now = Totals::now();
        let before = std::mem::replace(
            &mut *PREVIOUS.lock().unwrap_or_else(|e| e.into_inner()),
            now,
        );
        let frames = frames.max(1.0);
        let rate = |now: u64, before: u64| (now - before) as f64 / frames;
        let trimmed_total = now.all_trimmed();
        let by_trim: Vec<String> = (1..16)
            .filter(|&n| now.trimmed[n] > 0)
            .map(|n| format!("{n} B {}", now.trimmed[n]))
            .collect();
        let by_origin: Vec<String> = {
            let guard = ORIGINS.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows: Vec<(&[u64; CHAIN_DEPTH], &Origin)> = guard.iter().flatten().collect();
            rows.sort_by_key(|(_, origin)| std::cmp::Reverse(origin.views_trimmed));
            rows.truncate(12);
            rows.into_iter()
                .map(|(stack, origin)| {
                    let source = if stack.iter().any(|&frame| frame != 0) {
                        chain_text(stack)
                    } else {
                        String::from("a buffer of the API's")
                    };
                    format!(
                        "{} views, {} buffers, up to {} B cut: {source}",
                        origin.views_trimmed, origin.distinct, origin.largest_trim
                    )
                })
                .collect()
        };
        let (alive, alive_bytes) = super::super::lookup::windows_in_heaps();
        tracing::debug!(
            "  buffer views whose description pads their buffer (the width rounded up to 16 B past it), per \
             frame: found by the buffer cut to its size {trim_rate:.1} ({trimmed_total} since the start; by the \
             bytes cut: {by_trim}); left to the padded width: not the buffer's size rounded up to 16 B \
             {round_rate:.1} ({round_total} since the start), elements past the buffer's end {past_rate:.1} \
             ({past_total} since the start); cut with another buffer registered in the bytes left out (must be 0) \
             {tail_total} since the start; by the creation of the buffer cut to, since the start: {by_origin}. \
             Windows outside buffers for asks in the two heaps: made {window_rate:.2} a frame ({window_total} \
             since the start), alive {alive} ({alive_mb:.1} MB)",
            trim_rate = rate(trimmed_total, before.all_trimmed()),
            by_trim = or_none(by_trim, ", "),
            round_rate = rate(now.not_rounding, before.not_rounding),
            round_total = now.not_rounding,
            past_rate = rate(now.past_end, before.past_end),
            past_total = now.past_end,
            tail_total = now.tail_taken,
            by_origin = or_none(by_origin, "; "),
            window_rate = rate(now.windows, before.windows),
            window_total = now.windows,
            alive_mb = alive_bytes as f64 / 1e6,
        );
    }
}

/// Diagnostics: the frame line of [`view_extent`] and of the windows outside
/// buffers in the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn padded_report(frame_count: f64) {
    trims::print(frame_count);
}

#[cfg(feature = "diagnostics")]
pub(super) fn window_made_in_heaps() {
    trims::count_window();
}
