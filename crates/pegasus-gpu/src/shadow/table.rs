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
use std::sync::atomic::AtomicBool;
use std::sync::{PoisonError, RwLockReadGuard, RwLockWriteGuard};

use crate::bufobj::{BufferObject, LockClose};
use crate::native_book::{
    NativeHandle,
    book::{Binding, Kind},
};

use super::lookup::{evict_windows_meeting, kept};
use super::uploads::{Upload, owned_upload};
use super::*;

/// How many buffers starting at or below an address are tried when looking
/// for the one that holds it, nearest first.
const HOLDER_SCAN: usize = 64;

/// How many buffers starting below a range's end are tried when looking for
/// the ones that share a byte with it.
const OVERLAP_SCAN: usize = 256;

/// Length threshold above which a registered buffer is also indexed in
/// [`Ledger::wide_slots`] so overlap completeness scans never miss a large
/// enclosing buffer regardless of table density.
const WIDE_SLOT_BYTES: u64 = 4 << 20;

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
    native_handle: NativeHandle,
    native: Option<Binding<Arc<Shadow>>>,
    role: Class,
}

impl Registration {
    /// Only ever pin the table's winning copy. A racing allocation which
    /// lost the store, a loose window or a pieces suballocation never binds.
    pub(super) fn bind_copy(&mut self, used: bool) {
        self.native = None;
        if !self.native_handle.is_valid() {
            return;
        }
        let Some(copy) = &self.copy else { return };
        let (base, len) = copy.span();
        if copy.pieces_buffer() || copy.fed() || base.checked_add(len) != Some(self.end) {
            return;
        }
        let owner = Binding::new(
            Kind::Buffer,
            copy.gpu(base),
            Arc::clone(copy),
            self.native_handle,
        );
        if owner.handle().is_valid() {
            owner.get(used);
            self.native = Some(owner);
        }
    }

    pub(super) fn for_use<'a>(&'a self, copy: &'a Arc<Shadow>) -> &'a Arc<Shadow> {
        match &self.native {
            Some(pin) if Arc::ptr_eq(pin.get(false), copy) => pin.get(true),
            _ => copy,
        }
    }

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
            native_handle: self.native_handle,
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
        if self.native_handle != shape.native_handle
            || self.end != shape.end
            || self.in_gpu_heap() != shape.gpu_heap
        {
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
    native_handle: NativeHandle,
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
    /// Secondary index of every registration with `end - start > WIDE_SLOT_BYTES`
    /// (`(start, resource) -> end`), kept in exact lockstep with `slots`.
    wide_slots: BTreeMap<(u64, usize), u64>,
}

impl Ledger {
    const fn new() -> Ledger {
        Ledger {
            slots: BTreeMap::new(),
            wide_slots: BTreeMap::new(),
        }
    }

    fn insert_slot(&mut self, key: (u64, usize), reg: Registration) -> Option<Registration> {
        let len = reg.end.saturating_sub(key.0);
        if len > WIDE_SLOT_BYTES {
            self.wide_slots.insert(key, reg.end);
        } else {
            self.wide_slots.remove(&key);
        }
        self.slots.insert(key, reg)
    }

    fn remove_slot(&mut self, key: &(u64, usize)) -> Option<Registration> {
        self.wide_slots.remove(key);
        self.slots.remove(key)
    }

    /// Visits every registration in `self.slots` overlapping `[lo, hi)`
    /// (`slot_start < hi && slot.end > lo`), returning `true` iff every
    /// overlapping entry was visited without exceeding scan caps and every
    /// `visit` call returned `true`.
    fn visit_overlapping(
        &self,
        lo: u64,
        hi: u64,
        max_below: usize,
        max_inside: usize,
        mut visit: impl FnMut((u64, usize), &Registration) -> bool,
    ) -> bool {
        if lo >= hi {
            return true;
        }
        // 1. All wide slots (> WIDE_SLOT_BYTES) starting strictly below `lo`.
        for (&key, &end) in self.wide_slots.range(..(lo, 0)) {
            if end > lo {
                let Some(slot) = self.slots.get(&key) else {
                    return false;
                };
                if !visit(key, slot) {
                    return false;
                }
            }
        }
        // 2. Non-wide slots starting in `[lo - WIDE_SLOT_BYTES, lo)`.
        let scan_lo = lo.saturating_sub(WIDE_SLOT_BYTES);
        let mut below_seen = 0usize;
        for (&key, slot) in self.slots.range((scan_lo, 0)..(lo, 0)).rev() {
            below_seen += 1;
            if below_seen > max_below {
                return false;
            }
            if slot.end > lo
                && slot.end.saturating_sub(key.0) <= WIDE_SLOT_BYTES
                && !visit(key, slot)
            {
                return false;
            }
        }
        // 3. All slots starting in `[lo, hi)`.
        let mut inside_seen = 0usize;
        for (&key, slot) in self.slots.range((lo, 0)..(hi, 0)) {
            inside_seen += 1;
            if inside_seen > max_inside {
                return false;
            }
            if slot.end > lo && !visit(key, slot) {
                return false;
            }
        }
        true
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
            .filter_map(|key| self.remove_slot(key))
            .collect()
    }
}

static TABLE: RwLock<Ledger> = RwLock::new(Ledger::new());

/// Write sections the table has had since the start ([`buffers_mut`]).
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// Monotonic epoch bumped whenever any state read by [`resolve_barrier_buffers`]
/// changes (`TABLE`, `BUFFERS`, `LOOSE`, `BLOCK_TABLE`, `heapfeed::BOUNDS`, or
/// fed-heap typed-view aliases). Enables lock-free per-thread resolution caching.
static BARRIER_EPOCH: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn bump_barrier_epoch() {
    BARRIER_EPOCH.fetch_add(1, Ordering::Release);
}

#[inline]
fn barrier_epoch() -> u64 {
    BARRIER_EPOCH.load(Ordering::Acquire)
}

/// The table's change count as of now.
pub(super) fn stamp() -> u64 {
    CHANGES.load(Ordering::Acquire)
}

pub(super) fn buffers() -> RwLockReadGuard<'static, Ledger> {
    TABLE.read().unwrap_or_else(PoisonError::into_inner)
}

/// The API resource is normally registered before the RAGE creation seam.
/// Only a unique registration at this exact start can own it. Some title
/// buffer descriptions pad the final element out to a 16-byte boundary.
pub(crate) fn link_native_buffer(handle: NativeHandle, start: u64, bytes: u64, padded: bool) {
    let Some(end) = start.checked_add(bytes) else {
        return;
    };
    let limit = if padded {
        bytes
            .checked_next_multiple_of(16)
            .and_then(|n| start.checked_add(n))
    } else {
        None
    };
    let mut table = buffers_mut();
    let mut matching = table
        .starting_at_mut(start)
        .filter(|(_, slot)| slot.end == end || Some(slot.end) == limit);
    let Some((_, slot)) = matching.next() else {
        return;
    };
    if matching.next().is_some() || slot.native_handle == handle {
        return;
    }
    // The allocating thread can be delayed after registration. It must
    // never overwrite the winner's generation on the same table entry.
    if !crate::native_book::global_book()
        .lookup_handle(handle)
        .is_some_and(|r| !r.retiring && r.title_va == start && r.size == bytes)
    {
        return;
    }
    slot.native_handle = handle;
    slot.bind_copy(false);
}

/// The table for a change. The count moves with the lock held and before
/// the caller touches anything, so an answer remembered from before the
/// change can never be used after it.
pub(super) fn buffers_mut() -> RwLockWriteGuard<'static, Ledger> {
    let table = TABLE.write().unwrap_or_else(PoisonError::into_inner);
    CHANGES.fetch_add(1, Ordering::Release);
    bump_barrier_epoch();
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
/// leave the table with their copies, and overlapping loose windows outside
/// buffers are evicted cleanly so CPU mirrors never shadow GPU-owned memory.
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
                let removed = table.remove_slot(&key);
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
            native_handle: NativeHandle::INVALID,
            native: None,
            role: class,
        };
        // Re-registering the same key: the old range, if longer, changes
        // hands too. Told under the lock, like every change, so no lookup
        // pairs the new table with the old count.
        let reach = match table.insert_slot((start, resource), fresh) {
            Some(previous) => end.max(previous.end),
            None => end,
        };
        crate::descriptor::stage::changed(start, reach);
    }
    for copy in pushed_out {
        crate::host::retire(copy);
    }
    if gpu_heap || object {
        // Evict any loose windows overlapping the newly GPU-owned / object span so
        // staged views and refreshes never read stale CPU title memory across it.
        for window in evict_windows_meeting(start, end) {
            crate::host::retire(window);
        }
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
    if let Some(slot) = table.remove_slot(&(start, resource)) {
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
    if width == 0 || !width.is_multiple_of(16) {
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

// ---- Exact Scoped Buffer-Barrier Resolution ---------------------------------

/// Maximum distinct host `ID3D12Resource`s emitted for one title buffer barrier
/// in `shadow::TABLE` or `pieces` before failing closed to a `GlobalBarrier`.
const MAX_SCOPED_SHADOW_RESOURCES: usize = 2;

/// Maximum distinct host `ID3D12Resource`s emitted for the fed graphics heap
/// (`FED_COPY.buffer` + up to 3 `Shadow::on_element` typed-view alias buffers).
const MAX_SCOPED_FED_RESOURCES: usize = 4;

/// Fixed-capacity stack container for resolved barrier host resources
/// (avoids per-barrier heap allocation on the hot recording path).
#[derive(Clone, Default)]
pub(crate) struct ResolvedBuffers {
    slots: [Option<ID3D12Resource>; MAX_SCOPED_FED_RESOURCES],
    len: usize,
}

impl ResolvedBuffers {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        for slot in &mut self.slots[..self.len] {
            *slot = None;
        }
        self.len = 0;
    }

    #[inline]
    pub(super) fn push_unique(&mut self, res: &ID3D12Resource, max_resources: usize) -> bool {
        let raw = windows::core::Interface::as_raw(res);
        for existing in self.slots[..self.len].iter().flatten() {
            if windows::core::Interface::as_raw(existing) == raw {
                return true;
            }
        }
        let limit = max_resources.min(MAX_SCOPED_FED_RESOURCES);
        if self.len >= limit {
            return false;
        }
        self.slots[self.len] = Some(res.clone());
        self.len += 1;
        true
    }

    #[inline]
    pub(crate) fn into_iter_owned(self) -> impl Iterator<Item = ID3D12Resource> {
        self.slots.into_iter().take(self.len).flatten()
    }
}

/// Outcome of resolving a title `D3D12_BUFFER_BARRIER` `(object, offset, bytes)`
/// to the complete set of host `ID3D12Resource`s backing that guest span.
pub(crate) enum BarrierResolution {
    /// Complete host resource set from `shadow::TABLE` (non-`pool_placed`).
    Shadow(ResolvedBuffers),
    /// Complete host resource set from the fed graphics heap (`FED_COPY` + aliases).
    HeapFeed(ResolvedBuffers),
    /// Complete host resource set from `pieces` reserved/committed slots.
    Pieces(ResolvedBuffers),
    /// Unresolved, unmaterialized, aliasing, RTAS, or cap-exceeded -> fail closed
    /// to `GlobalBarrier`.
    Miss,
}

const BARRIER_CACHE_SLOTS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachedKind {
    Empty,
    Shadow,
    HeapFeed,
    Miss,
}

struct CachedBarrierSlot {
    object: usize,
    offset: u64,
    bytes: u64,
    kind: CachedKind,
    resources: ResolvedBuffers,
}

impl Default for CachedBarrierSlot {
    fn default() -> Self {
        Self {
            object: 0,
            offset: 0,
            bytes: 0,
            kind: CachedKind::Empty,
            resources: ResolvedBuffers::default(),
        }
    }
}

struct ThreadBarrierCache {
    epoch: u64,
    slots: Box<[CachedBarrierSlot]>,
    occupied: Vec<u8>,
}

impl ThreadBarrierCache {
    fn new() -> Self {
        let mut slots = Vec::with_capacity(BARRIER_CACHE_SLOTS);
        slots.resize_with(BARRIER_CACHE_SLOTS, CachedBarrierSlot::default);
        Self {
            epoch: 0,
            slots: slots.into_boxed_slice(),
            occupied: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn sync_epoch(&mut self, now: u64) {
        if self.epoch != now {
            for idx in self.occupied.drain(..) {
                let slot = &mut self.slots[idx as usize];
                slot.kind = CachedKind::Empty;
                slot.resources.clear();
            }
            self.epoch = now;
        }
    }
}

#[inline]
fn barrier_cache_index(object: usize, offset: u64, bytes: u64) -> usize {
    let mut h = (object as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ offset.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ bytes.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    (h as usize) & (BARRIER_CACHE_SLOTS - 1)
}

thread_local! {
    static BARRIER_CACHE: std::cell::RefCell<ThreadBarrierCache> =
        std::cell::RefCell::new(ThreadBarrierCache::new());
}

/// Lock-free seqlock cache for [`fed_heap_is_exclusive`], keyed by
/// `(table::stamp(), lookup::loose_stamp())`.
static FED_CACHE_SEQ: AtomicU64 = AtomicU64::new(0);
static FED_CACHE_TABLE: AtomicU64 = AtomicU64::new(0);
static FED_CACHE_LOOSE: AtomicU64 = AtomicU64::new(0);
static FED_CACHE_VALUE: AtomicBool = AtomicBool::new(false);
static FED_CACHE_LOCK: Mutex<()> = Mutex::new(());

/// Proves whether `fed_copy` (plus its own `grid.placed_by_line` aliases) is
/// the sole host backing for every byte in `[fed_copy.start, fed_copy.start + fed_copy.len)`:
/// - zero overlapping windows in `LOOSE`, and
/// - every overlapping slot in `TABLE` either shares `Arc::ptr_eq(copy, fed_copy)`
///   or is an unmaterialized `Class::Plain` sub-buffer wholly inside the fed heap
///   that `lookup::decide` is guaranteed to bind to `fed_copy`.
fn fed_heap_is_exclusive(fed_copy: &Arc<Shadow>) -> bool {
    let t_now = stamp();
    let l_now = super::lookup::loose_stamp();
    let s1 = FED_CACHE_SEQ.load(Ordering::Acquire);
    if s1 != 0 && (s1 & 1) == 0 {
        let ct = FED_CACHE_TABLE.load(Ordering::Relaxed);
        let cl = FED_CACHE_LOOSE.load(Ordering::Relaxed);
        let val = FED_CACHE_VALUE.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        let s2 = FED_CACHE_SEQ.load(Ordering::Acquire);
        if s1 == s2 && ct == t_now && cl == l_now {
            return val;
        }
    }

    let _recompute = FED_CACHE_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let t0 = stamp();
    let l0 = super::lookup::loose_stamp();
    if FED_CACHE_SEQ.load(Ordering::Relaxed) != 0
        && FED_CACHE_TABLE.load(Ordering::Relaxed) == t0
        && FED_CACHE_LOOSE.load(Ordering::Relaxed) == l0
    {
        return FED_CACHE_VALUE.load(Ordering::Relaxed);
    }

    let fed_lo = fed_copy.start;
    let Some(fed_hi) = fed_lo.checked_add(fed_copy.len) else {
        return false;
    };
    let exclusive = if super::lookup::any_loose_overlap(fed_lo, fed_hi) {
        false
    } else {
        let table = buffers();
        table.visit_overlapping(fed_lo, fed_hi, 256, 4096, |key, slot| {
            if let Some(copy) = &slot.copy {
                Arc::ptr_eq(copy, fed_copy)
            } else {
                let bytes = slot.end.saturating_sub(key.0);
                matches!(slot.role, Class::Plain)
                    && key.0 >= fed_lo
                    && slot.end <= fed_hi
                    && !crate::regions::owned(key.0 as usize, bytes as usize)
                    && crate::regions::in_graphics_heap(key.0 as usize, slot.end as usize)
                    && crate::heapfeed::on()
            }
        })
    };

    // Only publish if neither `TABLE` nor `LOOSE` moved during the check.
    let t1 = stamp();
    let l1 = super::lookup::loose_stamp();
    if t0 == t1 && l0 == l1 {
        let cur = FED_CACHE_SEQ.load(Ordering::Relaxed);
        FED_CACHE_SEQ.store(cur.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        FED_CACHE_TABLE.store(t1, Ordering::Relaxed);
        FED_CACHE_LOOSE.store(l1, Ordering::Relaxed);
        FED_CACHE_VALUE.store(exclusive, Ordering::Relaxed);
        FED_CACHE_SEQ.store(cur.wrapping_add(2), Ordering::Release);
        exclusive
    } else {
        false
    }
}

/// Resolves a title `D3D12_BUFFER_BARRIER` `(object, offset, bytes)` to the
/// provably complete set of host `ID3D12Resource`s backing `[va + offset, va + offset + len)`.
///
/// Uses a lock-free per-thread epoch-stamped direct-mapped cache (`BARRIER_EPOCH`)
/// so steady-state title buffer barriers resolve with zero global locks or heap
/// allocations, while invalidating immediately on any table/buffer/loose/RT change.
/// Never dereferences `object` as a raw pointer and fails closed to
/// [`BarrierResolution::Miss`] whenever completeness cannot be proven.
pub(crate) fn resolve_barrier_buffers(object: usize, offset: u64, bytes: u64) -> BarrierResolution {
    if object == 0 {
        return BarrierResolution::Miss;
    }
    let epoch_before = barrier_epoch();
    let idx = barrier_cache_index(object, offset, bytes);
    let cached = BARRIER_CACHE.with_borrow_mut(|cache| {
        cache.sync_epoch(epoch_before);
        let slot = &cache.slots[idx];
        if slot.kind != CachedKind::Empty
            && slot.object == object
            && slot.offset == offset
            && slot.bytes == bytes
        {
            return Some(match slot.kind {
                CachedKind::Shadow => BarrierResolution::Shadow(slot.resources.clone()),
                CachedKind::HeapFeed => BarrierResolution::HeapFeed(slot.resources.clone()),
                CachedKind::Miss => BarrierResolution::Miss,
                CachedKind::Empty => unreachable!(),
            });
        }
        None
    });
    if let Some(hit) = cached {
        return hit;
    }

    let (result, cacheable) = resolve_barrier_buffers_uncached(object, offset, bytes);
    if cacheable && barrier_epoch() == epoch_before {
        BARRIER_CACHE.with_borrow_mut(|cache| {
            cache.sync_epoch(epoch_before);
            let slot = &mut cache.slots[idx];
            if slot.kind == CachedKind::Empty {
                cache.occupied.push(idx as u8);
            }
            slot.object = object;
            slot.offset = offset;
            slot.bytes = bytes;
            match &result {
                BarrierResolution::Shadow(res) => {
                    slot.kind = CachedKind::Shadow;
                    slot.resources = res.clone();
                }
                BarrierResolution::HeapFeed(res) => {
                    slot.kind = CachedKind::HeapFeed;
                    slot.resources = res.clone();
                }
                BarrierResolution::Miss => {
                    slot.kind = CachedKind::Miss;
                    slot.resources.clear();
                }
                BarrierResolution::Pieces(_) => {
                    slot.kind = CachedKind::Empty;
                    slot.resources.clear();
                }
            }
        });
    }
    result
}

fn resolve_barrier_buffers_uncached(
    object: usize,
    offset: u64,
    bytes: u64,
) -> (BarrierResolution, bool) {
    let Some((base_va, total_bytes)) = crate::resource::buffer_span_safe(object) else {
        return (BarrierResolution::Miss, true);
    };
    if total_bytes == 0 || offset >= total_bytes {
        return (BarrierResolution::Miss, true);
    }
    let remaining = total_bytes - offset;
    let span_len = if bytes == u64::MAX { remaining } else { bytes };
    if span_len == 0 || span_len > remaining {
        return (BarrierResolution::Miss, true);
    }
    let Some(lo) = base_va.checked_add(offset) else {
        return (BarrierResolution::Miss, true);
    };
    let Some(hi) = lo.checked_add(span_len) else {
        return (BarrierResolution::Miss, true);
    };
    if lo >= hi || super::in_null_page(lo) {
        return (BarrierResolution::Miss, true);
    }

    // 1. Reject any overlap with host RT acceleration-structure blocks.
    if crate::rt::overlaps_rt_block(lo, hi) {
        return (BarrierResolution::Miss, true);
    }

    // 2. Pieces occupy a disjoint address reservation (never cached in `BARRIER_CACHE`).
    if crate::pieces::overlaps(lo, hi) {
        let Some(vec_res) = crate::pieces::barrier_resources(lo, hi, MAX_SCOPED_SHADOW_RESOURCES)
        else {
            return (BarrierResolution::Miss, false);
        };
        let mut out = ResolvedBuffers::default();
        for res in &vec_res {
            if !out.push_unique(res, MAX_SCOPED_SHADOW_RESOURCES) {
                return (BarrierResolution::Miss, false);
            }
        }
        return if out.is_empty() {
            (BarrierResolution::Miss, false)
        } else {
            (BarrierResolution::Pieces(out), false)
        };
    }

    // 3. Fed graphics heap (`BAR` GPU_UPLOAD or copy-queue fallback).
    if let Some(fed_copy) = crate::heapfeed::copy_holding(lo, span_len) {
        if fed_heap_is_exclusive(fed_copy) {
            let mut out = ResolvedBuffers::default();
            if fed_copy.collect_barrier_resources(&mut out, MAX_SCOPED_FED_RESOURCES) {
                return (BarrierResolution::HeapFeed(out), true);
            }
        }
        return (BarrierResolution::Miss, true);
    }
    if crate::heapfeed::overlaps(lo, hi) {
        return (BarrierResolution::Miss, true);
    }

    // 4. Plain / `wcheap` / `bufobj` / `ownedslab` / carded copies in `shadow::TABLE`.
    // Lock order: `LOOSE` checked and released before `TABLE.read()`, then `loose_stamp()`
    // re-verified after `TABLE.read()` drops so the check is strictly serializable.
    let loose_before = super::lookup::loose_stamp();
    if super::lookup::any_loose_overlap(lo, hi) {
        return (BarrierResolution::Miss, true);
    }

    let mut out = ResolvedBuffers::default();
    let complete = {
        let table = buffers();
        let Some(primary) = table.slot((base_va, object)) else {
            return (BarrierResolution::Miss, true);
        };
        if primary.end < hi {
            return (BarrierResolution::Miss, true);
        }
        let Some(primary_copy) = &primary.copy else {
            return (BarrierResolution::Miss, true);
        };
        if primary_copy.pool_placed || primary_copy.heap_fed || primary_copy.grid.is_some() {
            return (BarrierResolution::Miss, true);
        }
        if !out.push_unique(&primary_copy.buffer, MAX_SCOPED_SHADOW_RESOURCES) {
            return (BarrierResolution::Miss, true);
        }
        table.visit_overlapping(lo, hi, 64, 16, |_key, slot| {
            let Some(copy) = &slot.copy else {
                return false;
            };
            if copy.pool_placed || copy.heap_fed || copy.grid.is_some() {
                return false;
            }
            out.push_unique(&copy.buffer, MAX_SCOPED_SHADOW_RESOURCES)
        })
    };

    if complete && !out.is_empty() && super::lookup::loose_stamp() == loose_before {
        (BarrierResolution::Shadow(out), true)
    } else {
        (BarrierResolution::Miss, true)
    }
}

/// One canonical backing host resource identity (with optional sub-range inside
/// a shared heap buffer such as `heapfeed`) returned by [`resolve_barrier_res_ids`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BarrierTargetId {
    pub(crate) res_id: u64,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// Fixed-capacity stack container for zero-COM-refcount barrier target IDs
/// resolved for Phase 3C DAG wave packing on NVIDIA (`PEGASUS_FG_SCOPED_BARRIERS=0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ResolvedBarrierIds {
    slots: [BarrierTargetId; MAX_SCOPED_FED_RESOURCES],
    len: u8,
}

impl ResolvedBarrierIds {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[BarrierTargetId] {
        &self.slots[..usize::from(self.len)]
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn push_unique(&mut self, id: BarrierTargetId, max_resources: usize) -> bool {
        if id.res_id == 0 {
            return false;
        }
        for existing in &mut self.slots[..usize::from(self.len)] {
            if existing.res_id == id.res_id {
                if existing.size == 0 || id.size == 0 {
                    existing.offset = 0;
                    existing.size = 0;
                    return true;
                }
                if existing.offset == id.offset && existing.size == id.size {
                    return true;
                }
                // Merge disjoint/overlapping spans on the same resource into their bounding span.
                let lo = existing.offset.min(id.offset);
                let hi = existing
                    .offset
                    .saturating_add(existing.size)
                    .max(id.offset.saturating_add(id.size));
                existing.offset = lo;
                existing.size = hi.saturating_sub(lo);
                return true;
            }
        }
        let limit = max_resources.min(MAX_SCOPED_FED_RESOURCES);
        if usize::from(self.len) >= limit {
            return false;
        }
        self.slots[usize::from(self.len)] = id;
        self.len += 1;
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachedIdKind {
    Empty,
    Hit,
    Miss,
}

#[derive(Clone, Copy)]
struct CachedBarrierIdSlot {
    object: usize,
    offset: u64,
    bytes: u64,
    kind: CachedIdKind,
    ids: ResolvedBarrierIds,
}

impl Default for CachedBarrierIdSlot {
    fn default() -> Self {
        Self {
            object: 0,
            offset: 0,
            bytes: 0,
            kind: CachedIdKind::Empty,
            ids: ResolvedBarrierIds::default(),
        }
    }
}

struct ThreadBarrierIdCache {
    epoch: u64,
    slots: Box<[CachedBarrierIdSlot]>,
    occupied: Vec<u8>,
}

impl ThreadBarrierIdCache {
    fn new() -> Self {
        let mut slots = Vec::with_capacity(BARRIER_CACHE_SLOTS);
        slots.resize_with(BARRIER_CACHE_SLOTS, CachedBarrierIdSlot::default);
        Self {
            epoch: 0,
            slots: slots.into_boxed_slice(),
            occupied: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn sync_epoch(&mut self, now: u64) {
        if self.epoch != now {
            for idx in self.occupied.drain(..) {
                self.slots[idx as usize].kind = CachedIdKind::Empty;
            }
            self.epoch = now;
        }
    }
}

thread_local! {
    static BARRIER_ID_CACHE: std::cell::RefCell<ThreadBarrierIdCache> =
        std::cell::RefCell::new(ThreadBarrierIdCache::new());
}

/// Zero-COM-refcount, zero-allocation Phase 3C resolver mapping a title
/// `D3D12_BUFFER_BARRIER` `(object, offset, bytes)` to the provably complete
/// set of canonical host resource IDs `(res_id, offset, size)` backing that
/// guest VA span.
///
/// Uses the exact same alias-soundness invariants and `BARRIER_EPOCH`
/// invalidation as [`resolve_barrier_buffers`] without cloning COM pointers or
/// emitting `D3D12_BUFFER_BARRIER`s:
/// - `heapfeed`: maps every buffer wholly inside the exclusive fed graphics heap
///   to canonical `FED_COPY.buffer.as_raw()` (plus exact sub-range `(lo - start, len)`
///   when smaller than the whole heap, or `(0, 0)` for whole-heap barriers).
/// - `shadow::TABLE`: enumerates EVERY overlapping registration (`visit_overlapping`)
///   and fails closed (`None`) on any `pool_placed`, unmaterialized, `LOOSE`-overlapping,
///   RTAS-overlapping, or scan-cap-exceeded span.
/// - `pieces`: resolves each backing slot's host `ID3D12Resource` raw pointer (uncached).
pub(crate) fn resolve_barrier_res_ids(
    object: usize,
    offset: u64,
    bytes: u64,
) -> Option<ResolvedBarrierIds> {
    if object == 0 {
        return None;
    }
    let epoch_before = barrier_epoch();
    let idx = barrier_cache_index(object, offset, bytes);
    let cached = BARRIER_ID_CACHE.with_borrow_mut(|cache| {
        cache.sync_epoch(epoch_before);
        let slot = &cache.slots[idx];
        if slot.kind != CachedIdKind::Empty
            && slot.object == object
            && slot.offset == offset
            && slot.bytes == bytes
        {
            return Some(match slot.kind {
                CachedIdKind::Hit => Some(slot.ids),
                CachedIdKind::Miss => None,
                CachedIdKind::Empty => unreachable!(),
            });
        }
        None
    });
    if let Some(hit) = cached {
        return hit;
    }

    let (result, cacheable) = resolve_barrier_res_ids_uncached(object, offset, bytes);
    if cacheable && barrier_epoch() == epoch_before {
        BARRIER_ID_CACHE.with_borrow_mut(|cache| {
            cache.sync_epoch(epoch_before);
            let slot = &mut cache.slots[idx];
            if slot.kind == CachedIdKind::Empty {
                cache.occupied.push(idx as u8);
            }
            slot.object = object;
            slot.offset = offset;
            slot.bytes = bytes;
            match result {
                Some(ids) => {
                    slot.kind = CachedIdKind::Hit;
                    slot.ids = ids;
                }
                None => {
                    slot.kind = CachedIdKind::Miss;
                    slot.ids = ResolvedBarrierIds::default();
                }
            }
        });
    }
    result
}

fn resolve_barrier_res_ids_uncached(
    object: usize,
    offset: u64,
    bytes: u64,
) -> (Option<ResolvedBarrierIds>, bool) {
    let Some((base_va, total_bytes)) = crate::resource::buffer_span_safe(object) else {
        return (None, true);
    };
    if total_bytes == 0 || offset >= total_bytes {
        return (None, true);
    }
    let remaining = total_bytes - offset;
    let span_len = if bytes == u64::MAX { remaining } else { bytes };
    if span_len == 0 || span_len > remaining {
        return (None, true);
    }
    let Some(lo) = base_va.checked_add(offset) else {
        return (None, true);
    };
    let Some(hi) = lo.checked_add(span_len) else {
        return (None, true);
    };
    if lo >= hi || super::in_null_page(lo) {
        return (None, true);
    }

    // 1. Reject any overlap with host RT acceleration-structure blocks.
    if crate::rt::overlaps_rt_block(lo, hi) {
        return (None, true);
    }

    // 2. Pieces occupy a disjoint address reservation (never cached in `BARRIER_ID_CACHE`).
    if crate::pieces::overlaps(lo, hi) {
        let Some(vec_res) = crate::pieces::barrier_resources(lo, hi, MAX_SCOPED_SHADOW_RESOURCES)
        else {
            return (None, false);
        };
        let mut out = ResolvedBarrierIds::default();
        for res in &vec_res {
            let id = windows::core::Interface::as_raw(res) as u64;
            if !out.push_unique(
                BarrierTargetId {
                    res_id: id,
                    offset: 0,
                    size: 0,
                },
                MAX_SCOPED_SHADOW_RESOURCES,
            ) {
                return (None, false);
            }
        }
        return if out.is_empty() {
            (None, false)
        } else {
            (Some(out), false)
        };
    }

    // 3. Fed graphics heap: every buffer inside the exclusive fed heap maps to canonical
    //    `FED_COPY.buffer.as_raw()` (including typed-view grid aliases), with exact sub-range
    //    `(lo - fed_copy.start, span_len)` when strictly smaller than the whole heap.
    if let Some(fed_copy) = crate::heapfeed::copy_holding(lo, span_len) {
        if fed_heap_is_exclusive(fed_copy) {
            let fed_id = windows::core::Interface::as_raw(&fed_copy.buffer) as u64;
            let (range_off, range_len) = if lo == fed_copy.start && span_len >= fed_copy.len {
                (0, 0)
            } else {
                (lo - fed_copy.start, span_len)
            };
            let mut out = ResolvedBarrierIds::default();
            if out.push_unique(
                BarrierTargetId {
                    res_id: fed_id,
                    offset: range_off,
                    size: range_len,
                },
                1,
            ) {
                return (Some(out), true);
            }
        }
        return (None, true);
    }
    if crate::heapfeed::overlaps(lo, hi) {
        return (None, true);
    }

    // 4. Plain / `wcheap` / `bufobj` / `ownedslab` / carded copies in `shadow::TABLE`.
    let loose_before = super::lookup::loose_stamp();
    if super::lookup::any_loose_overlap(lo, hi) {
        return (None, true);
    }

    let mut out = ResolvedBarrierIds::default();
    let complete = {
        let table = buffers();
        let Some(primary) = table.slot((base_va, object)) else {
            return (None, true);
        };
        if primary.end < hi {
            return (None, true);
        }
        let Some(primary_copy) = &primary.copy else {
            return (None, true);
        };
        if primary_copy.pool_placed || primary_copy.heap_fed || primary_copy.grid.is_some() {
            return (None, true);
        }
        let primary_id = windows::core::Interface::as_raw(&primary_copy.buffer) as u64;
        if !out.push_unique(
            BarrierTargetId {
                res_id: primary_id,
                offset: 0,
                size: 0,
            },
            MAX_SCOPED_SHADOW_RESOURCES,
        ) {
            return (None, true);
        }
        table.visit_overlapping(lo, hi, 64, 16, |_key, slot| {
            let Some(copy) = &slot.copy else {
                return false;
            };
            if copy.pool_placed || copy.heap_fed || copy.grid.is_some() {
                return false;
            }
            let id = windows::core::Interface::as_raw(&copy.buffer) as u64;
            out.push_unique(
                BarrierTargetId {
                    res_id: id,
                    offset: 0,
                    size: 0,
                },
                MAX_SCOPED_SHADOW_RESOURCES,
            )
        })
    };

    if complete && !out.is_empty() && super::lookup::loose_stamp() == loose_before {
        (Some(out), true)
    } else {
        (None, true)
    }
}

#[cfg(test)]
mod wide_slot_tests {
    use super::*;

    fn plain_reg(end: u64) -> Registration {
        Registration {
            end,
            copy: None,
            native_handle: NativeHandle::INVALID,
            native: None,
            role: Class::Plain,
        }
    }

    #[test]
    fn physical_buffer_links_an_existing_copy_and_uses_it_without_reallocating() {
        use crate::native_book::{RageBufferCreateInfo, global_book, register_rage_buffer};

        let base = 0x71a0_1000_0000;
        let bytes = 2 << 20;
        let key = (base, 0x47);
        let gpu = 0x8800_0000;
        let copy = Arc::new(Shadow::new(
            crate::host::fake_resource::stand_in(gpu),
            std::ptr::null_mut(),
            gpu,
            base,
            bytes,
        ));
        let mut slot = plain_reg(base + bytes);
        slot.copy = Some(Arc::clone(&copy));
        buffers_mut().insert_slot(key, slot);
        let h = register_rage_buffer(RageBufferCreateInfo {
            title_va: base,
            bytes,
            mem_flags: 0,
            bind_flags: 1,
            is_ring: false,
            is_taken_ring: false,
            is_object_ring: false,
            is_readback: false,
            source_tag: "physical_buffer",
        });
        let view = global_book().lookup_handle(h).unwrap();
        let answer = crate::shadow::find(base + 32, 64).unwrap();
        unregister(key.1, key.0);
        crate::native_book::retire_by_va_current(base);
        assert!(Arc::ptr_eq(&answer, &copy));
        assert_eq!(view.gpu_va, gpu);
    }

    #[test]
    fn physical_buffer_lazy_link_rejects_late_store_and_ambiguous_registration() {
        use crate::native_book::{HeapBacking, NativeEntryDesc, ResourcePurpose, global_book};

        let base = 0x71b0_1000_0000;
        let bytes = 2 << 20;
        let gpu = 0x9900_0000;
        let key = (base, 0x48);
        let desc = |len| {
            NativeEntryDesc::new(
                base,
                len,
                ResourcePurpose::Upload,
                HeapBacking::UploadStagingFallback,
                false,
                0,
                1,
                "padded",
            )
        };
        let book = global_book();
        let old = book.register(desc(bytes - 3));
        let other = (base, 0x49);
        {
            let mut table = buffers_mut();
            table.insert_slot(key, plain_reg(base + bytes));
            table.insert_slot(other, plain_reg(base + bytes));
        }
        link_native_buffer(old, base, bytes - 3, true);
        assert!(!buffers().slot(key).unwrap().native_handle.is_valid());
        unregister(other.1, base);
        link_native_buffer(old, base, bytes - 3, true);
        let before = buffers().slot(key).unwrap().shape();
        assert_eq!(book.lookup_handle(old).unwrap().gpu_va, 0);
        let next = book.register(desc(bytes));
        link_native_buffer(next, base, bytes, false);
        link_native_buffer(old, base, bytes - 3, true);
        {
            let mut table = buffers_mut();
            let slot = table.slot_mut(key).unwrap();
            assert!(!slot.has_shape(&before));
            slot.copy = Some(Arc::new(Shadow::new(
                crate::host::fake_resource::stand_in(gpu),
                std::ptr::null_mut(),
                gpu,
                base,
                bytes,
            )));
            slot.bind_copy(true);
        }
        assert_eq!(book.lookup_span(base + 4, 16).unwrap().gpu_va, gpu);
        assert!(book.lookup_handle(old).is_none());
        unregister(key.1, base);
        assert_eq!(book.lookup_handle(next).unwrap().gpu_va, 0);
        crate::native_book::retire_by_va_current(base);
    }

    #[test]
    fn wide_slots_index_finds_enclosing_mega_buffer_across_many_small_slots() {
        let mut ledger = Ledger::new();
        // Enclosing 128 MiB buffer starting at 0x1_0000_0000.
        let big_start = 0x1_0000_0000u64;
        let big_end = big_start + (128 << 20);
        ledger.insert_slot((big_start, 1), plain_reg(big_end));
        assert_eq!(ledger.wide_slots.len(), 1);

        // Insert 200 small 4 KiB buffers well below our query point (> 4 MiB away),
        // which would have exhausted `OVERLAP_SCAN` or `max_below` without `wide_slots`.
        for i in 0..200u64 {
            let s = big_start + 0x10_0000 + i * 0x1000;
            ledger.insert_slot((s, 100 + i as usize), plain_reg(s + 0x1000));
        }
        assert_eq!(ledger.wide_slots.len(), 1);

        // Query a 64 KiB span at +64 MiB inside the big buffer.
        let query_lo = big_start + (64 << 20);
        let query_hi = query_lo + 0x1_0000;
        let mut seen = Vec::new();
        let ok = ledger.visit_overlapping(query_lo, query_hi, 16, 16, |key, _| {
            seen.push(key);
            true
        });
        assert!(ok);
        assert_eq!(seen, vec![(big_start, 1)]);

        // Removing the big buffer cleans `wide_slots` cleanly.
        assert!(ledger.remove_slot(&(big_start, 1)).is_some());
        assert!(ledger.wide_slots.is_empty());
        let mut seen_after = Vec::new();
        assert!(
            ledger.visit_overlapping(query_lo, query_hi, 16, 16, |key, _| {
                seen_after.push(key);
                true
            })
        );
        assert!(seen_after.is_empty());
    }

    #[test]
    fn visit_overlapping_fails_closed_when_scan_cap_exceeded() {
        let mut ledger = Ledger::new();
        let base = 0x2_0000_0000u64;
        for i in 0..20u64 {
            let s = base + i * 0x1000;
            ledger.insert_slot((s, i as usize + 1), plain_reg(s + 0x1000));
        }
        // `max_inside = 8` must fail closed when 20 slots start in `[lo, hi)`.
        let ok = ledger.visit_overlapping(base, base + 20 * 0x1000, 16, 8, |_, _| true);
        assert!(!ok);
    }

    #[test]
    fn resolved_buffers_dedups_and_enforces_cap() {
        let a = crate::host::fake_resource::stand_in(0x10_0000);
        let b = crate::host::fake_resource::stand_in(0x20_0000);
        let c = crate::host::fake_resource::stand_in(0x30_0000);
        let mut out = ResolvedBuffers::default();
        assert!(out.push_unique(&a, 2));
        assert!(out.push_unique(&a, 2)); // duplicate ignored without growing len
        assert_eq!(out.len(), 1);
        assert!(out.push_unique(&b, 2));
        assert_eq!(out.len(), 2);
        assert!(!out.push_unique(&c, 2)); // cap enforced
        assert_eq!(out.len(), 2);
        let owned: Vec<_> = out.into_iter_owned().collect();
        assert_eq!(owned.len(), 2);
    }

    #[test]
    fn thread_barrier_cache_clears_occupied_slots_on_epoch_advance() {
        let mut cache = ThreadBarrierCache::new();
        cache.sync_epoch(10);
        let idx = barrier_cache_index(0x1234, 0, u64::MAX);
        cache.slots[idx].object = 0x1234;
        cache.slots[idx].offset = 0;
        cache.slots[idx].bytes = u64::MAX;
        cache.slots[idx].kind = CachedKind::Miss;
        cache.occupied.push(idx as u8);
        assert_eq!(cache.occupied.len(), 1);
        cache.sync_epoch(11);
        assert!(cache.occupied.is_empty());
        assert_eq!(cache.slots[idx].kind, CachedKind::Empty);
    }

    #[test]
    fn resolved_barrier_ids_dedups_aliases_merges_subranges_and_enforces_cap() {
        let mut out = ResolvedBarrierIds::default();
        assert!(out.push_unique(
            BarrierTargetId {
                res_id: 0xFED0,
                offset: 0x1000,
                size: 0x1000,
            },
            2,
        ));
        // Second title buffer in same host heap merges into bounding range under same canonical ID.
        assert!(out.push_unique(
            BarrierTargetId {
                res_id: 0xFED0,
                offset: 0x3000,
                size: 0x1000,
            },
            2,
        ));
        assert_eq!(out.as_slice().len(), 1);
        assert_eq!(
            out.as_slice()[0],
            BarrierTargetId {
                res_id: 0xFED0,
                offset: 0x1000,
                size: 0x3000,
            }
        );
        // Whole-resource entry (`size == 0`) widens conservatively to `(0, 0)`.
        assert!(out.push_unique(
            BarrierTargetId {
                res_id: 0xFED0,
                offset: 0,
                size: 0,
            },
            2,
        ));
        assert_eq!(out.as_slice()[0].size, 0);
        // Distinct host resource takes slot 2; slot 3 fails closed against cap=2.
        assert!(out.push_unique(
            BarrierTargetId {
                res_id: 0xBEEF,
                offset: 0,
                size: 0,
            },
            2,
        ));
        assert!(!out.push_unique(
            BarrierTargetId {
                res_id: 0xCAFE,
                offset: 0,
                size: 0,
            },
            2,
        ));
        // Zero resource ID always fails closed.
        assert!(!out.push_unique(
            BarrierTargetId {
                res_id: 0,
                offset: 0,
                size: 0,
            },
            4,
        ));
    }

    #[test]
    fn thread_barrier_id_cache_invalidates_on_epoch_advance() {
        let mut cache = ThreadBarrierIdCache::new();
        cache.sync_epoch(42);
        let idx = barrier_cache_index(0x5678, 0, u64::MAX);
        cache.slots[idx].object = 0x5678;
        cache.slots[idx].offset = 0;
        cache.slots[idx].bytes = u64::MAX;
        cache.slots[idx].kind = CachedIdKind::Miss;
        cache.occupied.push(idx as u8);
        assert_eq!(cache.occupied.len(), 1);
        cache.sync_epoch(43);
        assert!(cache.occupied.is_empty());
        assert_eq!(cache.slots[idx].kind, CachedIdKind::Empty);
    }
}
