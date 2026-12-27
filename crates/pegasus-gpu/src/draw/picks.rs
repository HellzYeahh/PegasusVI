//! Buffer views a shader picks from the view heap by an index it computes
//! (SM 6.6 dynamic resources), and the two tables of the bound view heap
//! such shaders read: element strides and raw view shifts.
//!
//! Nothing tells the host which of the heap's views a computed index names,
//! so every buffer view of the heap is made ready, at most once a frame.
//! Looking at every slot is slow (83,000 of them take 0.1 s at best), so what
//! each slot's view reads is kept per host heap from pass to pass
//! ([`HeapPicks`]) and a pass looks again only at the slots something named
//! since the one before: the title wrote the slot, a release ended its view,
//! or the host copies of the memory it reads changed.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::core::Interface;

use super::State;
use crate::askwhy::{self, Ask};
use crate::descriptor::host::HostHeap;
use crate::descriptor::{Heap, View};
use crate::host::{FastMap, HostList};
use crate::object::This;
use crate::shadow::{HeldBatch, Shadow};
use crate::vmcalls;

/// Diagnostics, for the memory line: buffer views whose slot showed another
/// host buffer than the copy the pass made ready for them, since the start.
/// It stays 0 while the pass and the slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes made ([`State::heap_buffers`]) and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Slots looked at, and host copies made ready.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = zeroed();
/// The slots looked at by what named them ([`NamedBy`]).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; NAMED_KINDS] = zeroed();
/// What the sweep found changed that no event had named, by [`Unheard`].
/// While these stay 0 the events name every slot whose answer changes.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; NAMED_KINDS] = zeroed();

/// Counters, all 0.
const fn zeroed<const N: usize>() -> [AtomicU64; N] {
    [const { AtomicU64::new(0) }; N]
}

/// How many ways a slot can be named ([`NamedBy`]) or found ([`Unheard`]).
const NAMED_KINDS: usize = 5;

/// Indexes of [`HEAP_PASS_WHY`]: what named a slot to the pass.
#[derive(Clone, Copy)]
enum NamedBy {
    Written = 0,
    Released = 1,
    CopiesChanged = 2,
    /// A look at every slot: the heap's first pass, or the logs of releases
    /// or copy changes lost some since the pass before.
    Everything = 3,
    /// Diagnostics: the sweep's share.
    #[cfg(feature = "diagnostics")]
    Swept = 4,
}

/// The diagnostics sweep looks at every buffer slot of a heap once in this
/// many passes, named or not.
#[cfg(feature = "diagnostics")]
const SWEEP_ROUND: usize = 16;

/// What the pass keeps of one title slot whose record names a buffer view.
pub(super) struct Picked {
    /// The host copy the view reads and the range `[from, to)` of title
    /// memory it reads there; none while that memory has no copy.
    pub(super) copy: Option<(Arc<Shadow>, u64, u64)>,
    /// The title memory a change of host copies must meet to change
    /// `copy` (as `descriptor::host::buffer_copy_and_watch` gives it).
    pub(super) watched: (u64, u64),
    /// The view table entry the record names, if it names one.
    pub(super) entry: Option<u32>,
}

/// Ways to find the slots an event names, kept as slots come and go.
pub(super) struct Names {
    /// (entry, slot): a release of a view names the slots of its entry.
    pub(super) by_entry: BTreeSet<(u32, u32)>,
    /// A change of host copies names the slots that watch memory it meets.
    pub(super) by_watch: FastMap<(u64, u64), BTreeSet<u32>>,
    /// Conservative `[watch_min, watch_max)` bounding envelope of every watched
    /// range currently in `by_watch`; `(u64::MAX, 0)` when `by_watch` is empty.
    watch_min: u64,
    watch_max: u64,
}

impl Default for Names {
    fn default() -> Self {
        Self {
            by_entry: BTreeSet::new(),
            by_watch: FastMap::default(),
            watch_min: u64::MAX,
            watch_max: 0,
        }
    }
}

impl Names {
    fn add(&mut self, slot: u32, picked: &Picked) {
        if let Some(key) = picked.entry.map(|entry| (entry, slot)) {
            self.by_entry.insert(key);
        }
        let (w_start, w_end) = picked.watched;
        self.watch_min = self.watch_min.min(w_start);
        self.watch_max = self.watch_max.max(w_end);
        let watchers = self.by_watch.entry(picked.watched).or_default();
        watchers.insert(slot);
    }

    fn remove(&mut self, slot: u32, picked: &Picked) {
        if let Some(key) = picked.entry.map(|entry| (entry, slot)) {
            self.by_entry.remove(&key);
        }
        if let Some(watchers) = self.by_watch.get_mut(&picked.watched) {
            watchers.remove(&slot);
            if watchers.is_empty() {
                self.by_watch.remove(&picked.watched);
                if self.by_watch.is_empty() {
                    self.watch_min = u64::MAX;
                    self.watch_max = 0;
                }
            }
        }
    }

    /// Adds to `slots` those of the entries `released` names, then those
    /// that watch memory `changed` meets, counting each group in `by`.
    fn named_by(
        &self,
        released: Vec<u32>,
        changed: Vec<(u64, u64)>,
        slots: &mut Vec<u32>,
        by: &mut [u64; NAMED_KINDS],
    ) {
        let by_writes = slots.len();
        for entry in released {
            let of_entry = self.by_entry.range((entry, 0)..=(entry, u32::MAX));
            slots.extend(of_entry.map(|pair| pair.1));
        }
        let after_releases = slots.len();
        if !changed.is_empty() && !self.by_watch.is_empty() {
            let changed = joined(changed);
            if let (Some(&(chg_min, _)), Some(&(_, chg_max))) = (changed.first(), changed.last())
                && chg_max > self.watch_min
                && chg_min < self.watch_max
            {
                let met = self
                    .by_watch
                    .iter()
                    .filter(|(watch, _)| meets(&changed, **watch));
                for (_, watchers) in met {
                    slots.extend(watchers.iter().copied());
                }
            }
        }
        by[NamedBy::Written as usize] = by_writes as u64;
        by[NamedBy::Released as usize] = (after_releases - by_writes) as u64;
        by[NamedBy::CopiesChanged as usize] = (slots.len() - after_releases) as u64;
    }
}

/// How far the views that read one host copy reach into title memory: their
/// starts and ends, each counted by the views there. The copy is made ready
/// from the lowest start to the highest end.
struct Reach {
    copy: Arc<Shadow>,
    starts: BTreeMap<u64, u32>,
    ends: BTreeMap<u64, u32>,
}

impl Reach {
    fn new(copy: Arc<Shadow>) -> Self {
        Self {
            copy,
            starts: BTreeMap::new(),
            ends: BTreeMap::new(),
        }
    }

    /// The span `[lowest start, highest end)`, if any view is counted.
    fn span(&self) -> Option<(u64, u64)> {
        Some((*self.starts.keys().next()?, *self.ends.keys().next_back()?))
    }

    /// Counts a view over `[from, to)`. True if the span grew (or was none).
    fn add(&mut self, from: u64, to: u64) -> bool {
        let lower = self.starts.keys().next().is_none_or(|&low| from < low);
        let higher = self.ends.keys().next_back().is_none_or(|&high| to > high);
        *self.starts.entry(from).or_default() += 1;
        *self.ends.entry(to).or_default() += 1;
        lower || higher
    }

    /// Uncounts a view over `[from, to)`. True if the lowest start or the
    /// highest end went with it.
    fn remove(&mut self, from: u64, to: u64) -> bool {
        let lowest = self.starts.keys().next() == Some(&from);
        let highest = self.ends.keys().next_back() == Some(&to);
        let start_gone = uncount(&mut self.starts, from);
        let end_gone = uncount(&mut self.ends, to);
        (start_gone && lowest) || (end_gone && highest)
    }
}

/// Takes one from `at`'s count in `counts`; true if that emptied it (and it
/// was dropped). A key not there is left alone.
fn uncount(counts: &mut BTreeMap<u64, u32>, at: u64) -> bool {
    let std::collections::btree_map::Entry::Occupied(mut views) = counts.entry(at) else {
        return false;
    };
    if *views.get() == 1 {
        views.remove();
        return true;
    }
    *views.get_mut() -= 1;
    false
}

/// The host copies the heap's views read, each with its [`Reach`], by the
/// copy's address; and the batch made of them for the lists to hold.
#[derive(Default)]
pub(super) struct Copies {
    reach: FastMap<usize, Reach>,
    /// The last batch made, given again until a span changes.
    batch: Option<Arc<HeldBatch>>,
    pub(super) stale: bool,
    /// How many slots have a view that reads one of the copies.
    pub(super) views: u32,
}

impl Copies {
    fn add(&mut self, (shadow, from, to): &(Arc<Shadow>, u64, u64)) {
        let key = Arc::as_ptr(shadow) as usize;
        let reach = self
            .reach
            .entry(key)
            .or_insert_with(|| Reach::new(shadow.clone()));
        if reach.add(*from, *to) {
            self.stale = true;
        }
        self.views += 1;
    }

    fn remove(&mut self, (shadow, from, to): &(Arc<Shadow>, u64, u64)) {
        let key = Arc::as_ptr(shadow) as usize;
        let Some(reach) = self.reach.get_mut(&key) else {
            return;
        };
        let bound_gone = reach.remove(*from, *to);
        if reach.starts.is_empty() {
            self.reach.remove(&key);
            self.stale = true;
        } else if bound_gone {
            self.stale = true;
        }
        self.views -= 1;
    }

    /// Every copy over its span, for a list to hold and bring up to date:
    /// the last batch while no span changed, else one made anew.
    fn batch(&mut self) -> Arc<HeldBatch> {
        if !self.stale
            && let Some(made) = &self.batch
        {
            return made.clone();
        }
        let mut spans = Vec::with_capacity(self.reach.len());
        let mut held_keys = crate::host::FastSet::default();
        let mut active_indices = Vec::new();
        let mut bytes = 0u64;
        for reach in self.reach.values() {
            let Some((from, to)) = reach.span() else {
                continue;
            };
            bytes = bytes.wrapping_add(to.saturating_sub(from));
            // A copy that is only held needs no refresh of its own.
            if reach.copy.is_pure_held() {
                held_keys.insert(Arc::as_ptr(&reach.copy) as usize);
            } else {
                active_indices.push(spans.len() as u32);
            }
            spans.push((reach.copy.clone(), from, to));
        }
        let made = Arc::new(HeldBatch {
            spans: spans.into_boxed_slice(),
            bytes,
            held_keys,
            active_indices: active_indices.into_boxed_slice(),
        });
        self.batch = Some(made.clone());
        self.stale = false;
        made
    }
}

/// One host heap's slots as the passes left them.
#[derive(Default)]
pub(super) struct HeapPicks {
    passes: u64,
    /// The copy-change count (`descriptor::stage::changes_told`) and the ended-view
    /// count (`descriptor::views_ended`) the last pass began at.
    since: (u64, u64),
    /// Diagnostics: where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    sweep_from: u32,
    kept: FastMap<u32, Picked>,
    pub(super) slot_names: Names,
    pub(super) copies: Copies,
    /// Reusable `Pass::look_at` buffer recycled across frames to eliminate per-pass allocations.
    look_at_scratch: Vec<u32>,
}

/// What a pass looks at: the slots in order, and the counts it began at.
struct Pass {
    look_at: Vec<u32>,
    /// Diagnostics: the counts the pass began at, and how many of `slots`
    /// an event named (the sweep's follow).
    #[cfg(feature = "diagnostics")]
    since: (u64, u64),
    #[cfg(feature = "diagnostics")]
    by_events: usize,
}

/// What the sweep can find changed in a slot no event named, as indexes of
/// [`HEAP_SWEEP_FOUND`].
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum Unheard {
    Ended = 0,
    CopyGone = 1,
    CopyCame = 2,
    OtherCopy = 3,
    OtherRange = 4,
}

#[cfg(feature = "diagnostics")]
impl Unheard {
    fn text(self) -> &'static str {
        match self {
            Self::Ended => "its view had ended",
            Self::CopyGone => "its memory has no copy any more",
            Self::CopyCame => "its memory has a copy where it had none",
            Self::OtherCopy => "its memory has another copy",
            Self::OtherRange => "its view reads another range of the same copy",
        }
    }
}

impl HeapPicks {
    /// Takes slot `slot` out, with everything that names it.
    pub(super) fn take(&mut self, slot: u32) -> Option<Picked> {
        let picked = self.kept.remove(&slot)?;
        self.slot_names.remove(slot, &picked);
        if let Some(copy) = &picked.copy {
            self.copies.remove(copy);
        }
        Some(picked)
    }

    /// Puts slot `slot` in as `picked`.
    pub(super) fn put(&mut self, slot: u32, picked: Picked) {
        self.slot_names.add(slot, &picked);
        if let Some(copy) = &picked.copy {
            self.copies.add(copy);
        }
        self.kept.insert(slot, picked);
    }

    /// Diagnostics: the change a look found in a slot that no event named
    /// (an index of [`HEAP_SWEEP_FOUND`]), from what the pass before kept
    /// (`was`) to what it keeps now (`is`); `live`: the slot's record
    /// still names a view.
    #[cfg(feature = "diagnostics")]
    pub(super) fn unheard(was: Option<&Picked>, live: bool, is: Option<&Picked>) -> Option<usize> {
        let had = was.and_then(|before| before.copy.as_ref());
        let found = match is.and_then(|now| now.copy.as_ref()) {
            None if was.is_some() && !live => Unheard::Ended,
            None => {
                had?;
                Unheard::CopyGone
            }
            Some(has) => match had {
                None => Unheard::CopyCame,
                Some(had) if !Arc::ptr_eq(&had.0, &has.0) => Unheard::OtherCopy,
                Some(had) if (had.1, had.2) != (has.1, has.2) => Unheard::OtherRange,
                Some(_) => return None,
            },
        };
        Some(found as usize)
    }

    /// Takes the reusable `look_at` scratch buffer, cleared for the next pass.
    fn take_scratch(&mut self) -> Vec<u32> {
        let mut buf = std::mem::take(&mut self.look_at_scratch);
        buf.clear();
        buf
    }

    /// Returns a completed pass's `look_at` buffer for reuse on the next frame,
    /// returning how many slots the pass examined.
    fn return_scratch(&mut self, mut buf: Vec<u32>) -> usize {
        let len = buf.len();
        buf.clear();
        self.look_at_scratch = buf;
        len
    }

    /// Starts a pass over `host`'s buffer slots: the slots it looks at,
    /// sorted and once each. The event counts are read before anything is
    /// looked at, so that an event after them names its slots next time.
    fn begin(&mut self, host: &HostHeap) -> Pass {
        let counts = (
            crate::descriptor::stage::changes_told(),
            crate::descriptor::views_ended(),
        );
        let changed = crate::descriptor::stage::changes_in(self.since.0, counts.0);
        let released = crate::descriptor::ended_in(self.since.1, counts.1);
        let mut slots = self.take_scratch();
        let changes = host.buffer_changes();
        if slots.capacity() == 0 && !changes.is_empty() {
            slots = changes;
        } else {
            slots.extend(changes);
        }
        let mut by = [0u64; NAMED_KINDS];
        let everything = match (changed, released) {
            (Some(changed), Some(released)) if self.passes > 0 => {
                self.slot_names
                    .named_by(released, changed, &mut slots, &mut by);
                false
            }
            _ => {
                slots.append(&mut host.buffer_slots());
                slots.extend(self.kept.keys().copied());
                true
            }
        };
        slots.sort_unstable();
        slots.dedup();
        if everything {
            by[NamedBy::Everything as usize] = slots.len() as u64;
        }
        self.since = counts;
        self.passes += 1;
        #[cfg(feature = "diagnostics")]
        let by_events = slots.len();
        #[cfg(feature = "diagnostics")]
        if !everything {
            self.sweep(host, &mut slots, by_events);
            by[NamedBy::Swept as usize] = (slots.len() - by_events) as u64;
        }
        for (total, add) in HEAP_PASS_WHY.iter().zip(by) {
            total.fetch_add(add, Relaxed);
        }
        Pass {
            look_at: slots,
            #[cfg(feature = "diagnostics")]
            since: counts,
            #[cfg(feature = "diagnostics")]
            by_events,
        }
    }

    /// Diagnostics: adds the sweep's share of the heap's buffer slots to
    /// the `named` sorted ones of `slots`, so that every slot is looked at
    /// once in `SWEEP_ROUND` passes. What it finds changed that no event
    /// named is counted and said ([`State::heap_buffers`]); one run found
    /// none in 45 reports with 16,000 slots swept a frame.
    #[cfg(feature = "diagnostics")]
    fn sweep(&mut self, host: &HostHeap, slots: &mut Vec<u32>, by_events: usize) {
        let per_pass = host.buffer_views_held().div_ceil(SWEEP_ROUND);
        let swept = host.buffer_slots_from(self.sweep_from, per_pass);
        // A share cut short ends the round: the next begins at slot 0.
        self.sweep_from = if swept.len() == per_pass {
            swept.last().map_or(0, |&last| last.saturating_add(1))
        } else {
            0
        };
        for at in swept {
            let named_already = slots[..by_events].binary_search(&at).is_ok();
            if !named_already {
                slots.push(at);
            }
        }
    }
}

/// Per host view heap (by its `HostHeap`'s address): its [`HeapPicks`]. An
/// entry goes with its heap ([`forget_heap`]): a heap made later at the same
/// address must not find the old one's slots and copies.
pub(super) static HEAP_PICKS: std::sync::Mutex<Option<FastMap<usize, HeapPicks>>> =
    std::sync::Mutex::new(None);

/// Forgets a title heap's picks when its `HostHeap` is destroyed
/// (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(gone: &HostHeap) {
    forget_heap_at(picks_key(gone));
}

/// A host heap's key in [`HEAP_PICKS`]: its address.
fn picks_key(heap: &HostHeap) -> usize {
    std::ptr::from_ref(heap) as usize
}

/// [`HEAP_PICKS`], locked; a thread that panicked holding it left nothing
/// half done that the next must not see.
fn heap_picks() -> std::sync::MutexGuard<'static, Option<FastMap<usize, HeapPicks>>> {
    match HEAP_PICKS.lock() {
        Ok(open) => open,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// [`forget_heap`] by the key of [`HEAP_PICKS`].
pub(super) fn forget_heap_at(key: usize) {
    let mut kept = heap_picks();
    let gone = kept.as_mut().and_then(|heaps| heaps.remove(&key));
    // A big heap's picks hold tens of thousands of entries and copies, and
    // every recording thread takes this lock: they are dropped after it.
    drop(kept);
    drop(gone);
}

/// `ranges` sorted, with those that overlap or touch joined into one. Done
/// in place: the vector comes back with the same buffer.
pub(super) fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut kept = 0usize;
    for at in 0..ranges.len() {
        let next = ranges[at];
        match kept.checked_sub(1).map(|last| &mut ranges[last]) {
            Some(last) if next.0 <= last.1 => last.1 = last.1.max(next.1),
            _ => {
                ranges[kept] = next;
                kept += 1;
            }
        }
    }
    ranges.truncate(kept);
    ranges
}

/// Whether `[start, end)` meets one of the ranges [`joined`] gave.
pub(super) fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // Joined ranges are apart, so sorted by their ends too: the first one
    // that ends past `start` is the only one that can begin before `end`.
    let first_past = joined.partition_point(|&(_, stop)| stop <= start);
    matches!(joined.get(first_past), Some(&(begin, _)) if begin < end)
}

/// The two tables of the bound view heap a list is given, by their place in
/// `State::asked_tables`.
#[derive(Clone, Copy)]
enum HeapTable {
    /// Element strides of every buffer view (`pegasus_shader::emit::SLOT_STRIDES`).
    Strides = 0,
    /// Raw view shifts by host slot (`pegasus_shader::emit::SLOT_SHIFTS`).
    Shifts = 1,
}

/// How a table was asked for.
enum Asked {
    /// The list was given it already for the same heaps.
    Given(u64),
    /// Newly given: its address, and the heap that owns it.
    New(u64, &'static Heap, &'static HostHeap),
}

impl State {
    /// The bound view heap: the first bound heap that is not a sampler heap.
    pub(super) fn view_heap(&self) -> Option<&'static Heap> {
        for &bound in &self.heaps {
            if bound == 0 {
                continue;
            }
            let heap = crate::descriptor::heap(bound as This);
            if !heap.samplers() {
                return Some(heap);
            }
        }
        None
    }

    /// Asks for one of the bound view heap's tables for `list`. The last
    /// answer per table is kept with the list and heaps it was for, so that
    /// a bind of the same takes no lock of the list's.
    fn heap_table(&mut self, list: &HostList, table: HeapTable) -> Option<Asked> {
        let asker = list.id();
        let at = table as usize;
        // `PEGASUS_FAST_HEAP_TABLES=0` turns this early answer off.
        if crate::perf_flags::fast_heap_tables() {
            let (for_list, for_heaps, gpu) = self.asked_tables[at];
            if for_list == asker && for_heaps == self.heaps && gpu != 0 {
                return Some(Asked::Given(gpu));
            }
        }
        let heap = self.view_heap()?;
        let host = heap.host()?;
        let gpu = match table {
            HeapTable::Strides => host.strides_gpu(),
            HeapTable::Shifts => host.shift_table_address(),
        }?;
        let now = (asker, self.heaps, gpu);
        if self.asked_tables[at] == now {
            return Some(Asked::Given(gpu));
        }
        self.asked_tables[at] = now;
        Some(Asked::New(gpu, heap, host))
    }

    /// The bound view heap's table of raw view shifts (by host slot) for
    /// `list`, which holds it: read by shaders that read buffers through
    /// descriptors, from tables or the heap (`pegasus_shader::emit::SLOT_SHIFTS`).
    pub(super) fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let (gpu, host) = match self.heap_table(list, HeapTable::Shifts)? {
            Asked::Given(gpu) => return Some(gpu),
            Asked::New(gpu, _, host) => (gpu, host),
        };
        // The heap object owns the table, and the list may outlive it.
        if let Some(table) = host.shift_table_buffer()
            && list.first_use(table.as_raw() as usize)
        {
            list.keep(table);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes: the GPU address of the heap's table of element strides,
    /// with every buffer view of the heap made ready ([`HeapPicks`]) at the
    /// first such bind of a list, once a frame.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. What the title writes into them between lists of one frame is
    /// seen a frame late.
    pub(super) fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = pegasus_tracy::zone_fine!("draw: heap buffer views pass");
        let (gpu, heap, host) = match self.heap_table(list, HeapTable::Strides)? {
            Asked::Given(gpu) => return Some(gpu),
            Asked::New(gpu, heap, host) => (gpu, heap, host),
        };
        // Every table a list was given must live until it runs, a second
        // heap's too, though the pass below is made once per list.
        if let Some(table) = host.strides_buffer() {
            list.keep(table);
        }
        // A key of the list's own: no title resource has it.
        const PASS_KEY: usize = usize::MAX - 0x5e;
        if !list.first_use(PASS_KEY) {
            return Some(gpu);
        }
        // Per list it ran up to 51 times a frame over 81,000 views and
        // 4,100 host copies: 18 s of every frame.
        static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::frame_index();
        if PASS_FRAME.swap(frame, Relaxed) != frame {
            pick_pass(list, heap, host, frame);
        }
        Some(gpu)
    }
}

/// Whether the host device was removed during an earlier pass.
static DEVICE_GONE: AtomicBool = AtomicBool::new(false);

/// The pass over `host`'s buffer views: what each named slot's view reads
/// now, then every copy they read brought up to date for `list`.
fn pick_pass(list: &HostList, heap: &Heap, host: &HostHeap, frame: u64) {
    let started = std::time::Instant::now();
    // Diagnostics: a phase of its own (`crate::vmcalls`).
    let _phase = vmcalls::enter(vmcalls::SubmitPhase::HeapPassing);
    let mut kept = heap_picks();
    let heaps = kept.get_or_insert_with(FastMap::default);
    let picks = heaps.entry(picks_key(host)).or_default();
    let pass = picks.begin(host);
    let mut device_up =
        !DEVICE_GONE.load(Relaxed) && crate::descriptor::host::device_removed().is_none();
    for (n, &slot) in pass.look_at.iter().enumerate() {
        // Held to the end of the look: the copy it names stays alive meanwhile.
        let _before = picks.take(slot);
        // For a slot of the sweep's share: whether the title wrote it since
        // the pass began, and the counts now, taken before the look (which
        // may make a copy itself).
        #[cfg(feature = "diagnostics")]
        let swept = (n >= pass.by_events).then(|| {
            (
                host.buffer_changed(slot),
                crate::descriptor::stage::changes_told(),
                crate::descriptor::views_ended(),
            )
        });
        let title_handle = heap.handle(slot);
        let view = title_handle.and_then(|handle| host.mirror(slot, handle, true));
        let now = match view.as_ref().zip(title_handle) {
            Some((view, handle)) => {
                // A cheap query, at every 64th view while the device lives.
                let ask_device = device_up && (n + 1) % 64 == 0;
                if ask_device && let Some(why) = crate::descriptor::host::device_removed() {
                    device_up = false;
                    DEVICE_GONE.store(true, Relaxed);
                    say_removed(heap, &pass.look_at[n - 63..=n], slot, &why);
                }
                picked_from(host, slot, handle, view)
            }
            None => None,
        };
        #[cfg(feature = "diagnostics")]
        if let Some(swept) = swept {
            sweep_found(
                slot,
                pass.since,
                swept,
                &_before,
                view.as_ref(),
                now.as_ref(),
            );
        }
        if let Some(picked) = now {
            picks.put(slot, picked);
        }
    }
    let views = picks.copies.views;
    let batch = picks.copies.batch();
    let looked_slots = picks.return_scratch(pass.look_at);
    drop(kept);
    list.hold_copy_batch(&batch);
    // Memory that is not write-watched is copied whole at most once a
    // frame; the claim is per copy and takes no lock, so recording threads
    // do not wait on each other here.
    for &at in batch.active_indices.iter() {
        let (shadow, from, to) = &batch.spans[at as usize];
        if !shadow.unwatched() || shadow.claim_whole_refresh(frame) {
            let span = to - from;
            shadow.refresh(list, *from, span, Ask::sized(askwhy::Who::HeapViews, span));
        }
    }
    HEAP_PASS_VIEWS[0].fetch_add(looked_slots as u64, Relaxed);
    HEAP_PASS_VIEWS[1].fetch_add(batch.spans.len() as u64, Relaxed);
    HEAP_BUFFER_PASSES.fetch_add(1, Relaxed);
    HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    say_grown(looked_slots, views, &batch, started);
}

/// What slot `slot`'s view `view` reads: the copy the slot shows
/// (`buffer_copy_and_watch`), not the one the view's range alone would find.
fn picked_from(host: &HostHeap, slot: u32, handle: u64, view: &View) -> Option<Picked> {
    let (found, watched) = crate::descriptor::host::buffer_copy_and_watch(view)?;
    #[cfg(not(feature = "diagnostics"))]
    let _ = (host, slot);
    let copy = found.map(|((shown, at, bytes), _)| {
        #[cfg(feature = "diagnostics")]
        if host.shows(slot, &shown.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Relaxed);
        }
        (shown.into_shared(), at, at + bytes)
    });
    Some(Picked {
        copy,
        watched,
        entry: crate::descriptor::entry_at(handle),
    })
}

/// Says that the host device was removed while the pass made views, with
/// the views of the last 64 slots looked at (one of them did it).
fn say_removed(heap: &Heap, last_slots: &[u32], slot: u32, why: &str) {
    let suspects: Vec<String> = last_slots
        .iter()
        .filter_map(|&at| {
            let view = crate::descriptor::view(heap.handle(at)?)?;
            Some(format!("{at}: {view:?}").chars().take(200).collect())
        })
        .collect();
    tracing::error!(
        reason = why,
        slot,
        "host device: removed while buffer views of the heap were made; one of: {suspects:#?}"
    );
    crate::host::log_removal_context();
}

/// Logs a pass at the first and whenever the views that read a copy grew by
/// half since the last logged one.
fn say_grown(slots: usize, views: u32, batch: &HeldBatch, started: std::time::Instant) {
    static LOGGED_VIEWS: AtomicU64 = AtomicU64::new(0);
    let before = LOGGED_VIEWS.load(Relaxed);
    if u64::from(views) <= before + before / 2 {
        return;
    }
    LOGGED_VIEWS.store(u64::from(views), Relaxed);
    tracing::debug!(
        slots,
        views,
        copies = batch.spans.len(),
        mb = batch.bytes >> 20,
        ms = started.elapsed().as_millis(),
        "buffer views picked by index: the heap's views were made ready"
    );
}

/// Diagnostics: a slot of the sweep's share that the title did not write
/// since the pass began (`swept`: that, and the event counts taken just
/// before the look). If the look found it changed ([`HeapPicks::unheard`]) and
/// no event since the pass began names it either, the events missed it:
/// counted in [`HEAP_SWEEP_FOUND`] and the first 32 said.
#[cfg(feature = "diagnostics")]
fn sweep_found(
    slot: u32,
    (seq, ended): (u64, u64),
    (written, seq_then, ended_then): (bool, u64, u64),
    before: &Option<Picked>,
    view: Option<&View>,
    now: Option<&Picked>,
) {
    if written {
        return;
    }
    let Some(what) = HeapPicks::unheard(before.as_ref(), view.is_some(), now) else {
        return;
    };
    // A log that lost some counts as naming the slot.
    let watches = [
        before.as_ref().map(|was| was.watched),
        now.map(|is| is.watched),
    ];
    let by_copies = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|changes| {
        let met = joined(changes);
        watches
            .into_iter()
            .flatten()
            .any(|watch| meets(&met, watch))
    });
    let by_release = crate::descriptor::ended_in(ended, ended_then).is_none_or(|released| {
        let entry = before.as_ref().and_then(|was| was.entry);
        entry.is_some_and(|entry| released.contains(&entry))
    });
    if by_copies || by_release {
        return;
    }
    HEAP_SWEEP_FOUND[what].fetch_add(1, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) >= 32 {
        return;
    }
    let found = [
        Unheard::Ended,
        Unheard::CopyGone,
        Unheard::CopyCame,
        Unheard::OtherCopy,
        Unheard::OtherRange,
    ][what];
    let shown: String = view
        .map(|v| format!("{v:?}"))
        .unwrap_or_default()
        .chars()
        .take(200)
        .collect();
    let watched = before
        .as_ref()
        .map(|was| format!("{:#x}..{:#x}", was.watched.0, was.watched.1));
    let entry = before.as_ref().and_then(|was| was.entry);
    tracing::warn!(
        slot,
        found = found.text(),
        watched = ?watched,
        entry = ?entry,
        view = %shown,
        "buffer views picked by index: a sweep met a changed slot no event had told of (the first 32 \
         are said)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_that_overlap_touch_or_nest_join_in_the_same_buffer() {
        let mut input: Vec<(u64, u64)> = Vec::with_capacity(16);
        input.extend([(20, 30), (10, 20), (12, 15), (35, 40), (35, 38), (50, 60)]);
        let room = input.capacity();
        let out = joined(input);
        assert_eq!(out, [(10, 30), (35, 40), (50, 60)]);
        assert_eq!(out.capacity(), room);
    }

    #[test]
    fn no_ranges_join_into_none() {
        assert!(joined(Vec::new()).is_empty());
    }

    #[test]
    fn names_bounding_envelope_rejects_disjoint_hits_overlap_and_resets_when_emptied() {
        let mut names = Names::default();
        assert_eq!((names.watch_min, names.watch_max), (u64::MAX, 0));

        let p1 = Picked {
            copy: None,
            watched: (0x1000, 0x2000),
            entry: Some(1),
        };
        let p2 = Picked {
            copy: None,
            watched: (0x4000, 0x5000),
            entry: Some(2),
        };
        names.add(10, &p1);
        names.add(20, &p2);
        assert_eq!((names.watch_min, names.watch_max), (0x1000, 0x5000));

        // Disjoint below `watch_min` (half-open end touches `0x1000`) -> fast-rejected.
        let mut slots = Vec::new();
        let mut by = [0u64; NAMED_KINDS];
        names.named_by(Vec::new(), vec![(0x100, 0x1000)], &mut slots, &mut by);
        assert!(slots.is_empty());
        assert_eq!(by[NamedBy::CopiesChanged as usize], 0);

        // Disjoint at/above `watch_max` -> fast-rejected.
        names.named_by(Vec::new(), vec![(0x5000, 0x6000)], &mut slots, &mut by);
        assert!(slots.is_empty());
        assert_eq!(by[NamedBy::CopiesChanged as usize], 0);

        // Gap inside envelope -> scans `by_watch`, still zero hits.
        names.named_by(Vec::new(), vec![(0x2000, 0x4000)], &mut slots, &mut by);
        assert!(slots.is_empty());
        assert_eq!(by[NamedBy::CopiesChanged as usize], 0);

        // Overlapping changes hit both slots.
        names.named_by(
            Vec::new(),
            vec![(0x1FFF, 0x2001), (0x4500, 0x4600)],
            &mut slots,
            &mut by,
        );
        slots.sort_unstable();
        assert_eq!(slots, [10, 20]);
        assert_eq!(by[NamedBy::CopiesChanged as usize], 2);

        // Removing all watches resets envelope back to `(u64::MAX, 0)`.
        names.remove(10, &p1);
        assert_eq!((names.watch_min, names.watch_max), (0x1000, 0x5000));
        names.remove(20, &p2);
        assert_eq!((names.watch_min, names.watch_max), (u64::MAX, 0));

        // Adding a higher range afterwards establishes a fresh tight envelope.
        let p3 = Picked {
            copy: None,
            watched: (0x8000, 0x9000),
            entry: None,
        };
        names.add(30, &p3);
        assert_eq!((names.watch_min, names.watch_max), (0x8000, 0x9000));
        slots.clear();
        names.named_by(Vec::new(), vec![(0x1000, 0x8000)], &mut slots, &mut by);
        assert!(slots.is_empty());
        names.named_by(Vec::new(), vec![(0x8800, 0x8900)], &mut slots, &mut by);
        assert_eq!(slots, [30]);
    }

    #[test]
    fn heap_picks_reuses_look_at_scratch_buffer_across_passes() {
        let mut picks = HeapPicks::default();
        let mut buf = picks.take_scratch();
        buf.extend(0..128u32);
        let ptr = buf.as_ptr();
        let cap = buf.capacity();

        let count = picks.return_scratch(buf);
        assert_eq!(count, 128);

        let reused = picks.take_scratch();
        assert!(reused.is_empty());
        assert_eq!(reused.capacity(), cap);
        assert_eq!(reused.as_ptr(), ptr);
    }

    /// Whether the picks of the heap at `key` are kept.
    fn has_picks(key: usize) -> bool {
        heap_picks()
            .as_ref()
            .is_some_and(|heaps| heaps.contains_key(&key))
    }

    #[test]
    fn a_destroyed_heaps_picks_go_and_another_heaps_stay() {
        let (dropped, other) = (usize::MAX - 1, usize::MAX - 2);
        for key in [dropped, other] {
            heap_picks()
                .get_or_insert_with(Default::default)
                .insert(key, HeapPicks::default());
        }
        forget_heap_at(dropped);
        assert!(heap_picks().is_some(), "the cache is made");
        assert!(!has_picks(dropped), "the destroyed heap's picks must go");
        assert!(has_picks(other), "another heap's picks must stay");
        forget_heap_at(other);
    }

    #[test]
    #[ignore = "needs D3D12 and two shader-visible heaps of its own (no title)"]
    fn each_stride_table_a_list_was_given_is_kept_until_the_list_is_released() {
        let device = crate::host::host().expect("a host device");
        let list = device.new_list().expect("a host list");
        let heaps = [(); 2].map(|()| crate::descriptor::small_view_heap_for_tests());
        let strides = |heap: &Heap| heap.host().unwrap().strides_buffer().unwrap().clone();
        let mut bound = Box::<State>::default();
        for view_heap in heaps.iter() {
            bound.set_heaps(&[std::ptr::from_ref(view_heap.as_ref()).cast()]);
            assert_eq!(
                bound.heap_buffers(&list),
                view_heap.host().unwrap().strides_gpu()
            );
        }
        assert!(heaps.iter().all(|heap| list.kept_for_test(&strides(heap))));
        list.close();
        list.give_back();
        assert!(heaps.iter().all(|heap| !list.kept_for_test(&strides(heap))));
        let keys: Vec<usize> = heaps
            .iter()
            .map(|heap| picks_key(heap.host().unwrap()))
            .collect();
        for &key in &keys {
            let mut kept = heap_picks();
            let heaps = kept.get_or_insert_with(FastMap::default);
            heaps.entry(key).or_default();
        }
        drop(heaps);
        assert!(
            keys.iter().all(|&key| !has_picks(key)),
            "the picks of a destroyed heap must go"
        );
    }
}
