//! Per-thread staging: each thread's cache of free slots, and its current
//! set of views of per-frame memory.
//!
//! A placed buffer view over the title's graphics heap (transient pool and
//! frame heaps: memory handed out anew every frame) is made by the thread
//! that writes or binds it, into a slot of that thread's current set. When
//! the thread moves to another frame, or the set holds [`SET_CAP`] views,
//! the set is replaced; the old one ends when the last holder lets go and
//! then waits in the order of lists like any ended view.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release, SeqCst};
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::super::View;
use super::bind::{HostCopy, ListEntry, refused_kind, resolve_within};
use super::changes::{met_while_made, slot_moved, stamp};
use super::hash::WordMap;
use super::lists::{Retired, retire};
use super::lock;
use super::region::{Region, region};
use super::report::{Tally, tally, tally_by};

/// How many staging slots a thread grabs from the region in one go.
const REFILL: u32 = 256;
/// Upper bound on per-frame views in one set. A thread that reaches it opens
/// a fresh set mid-frame; without this, a title that never presents would
/// never end a set.
pub(super) const SET_CAP: usize = 1 << 15;

/// Set counters: [0] sets not yet ended, [2] sets given back since start,
/// [3] slots they held. [1] is unused.
pub(super) static SET_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Next set serial; serials start at 1 so 0 can mean "no owner".
static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);
/// Sets not yet ended, for changes to look through.
pub(super) static OPEN: Mutex<Vec<Weak<ThreadSet>>> = Mutex::new(Vec::new());
/// Lowest start and highest end of any per-frame view ever made; a change
/// outside looks through no set. Both only ever widen.
static SPAN_LOW: AtomicU64 = AtomicU64::new(u64::MAX);
static SPAN_HIGH: AtomicU64 = AtomicU64::new(0);

/// A view of per-frame memory in a staging slot.
pub(super) struct Framed {
    pub(super) view: View,
    pub(super) slot: u32,
    /// Heap index of `slot`.
    pub(super) index: u32,
    /// The memory it shows; a change that meets it makes it again.
    pub(super) range: (u64, u64),
    /// Change count when its making began.
    pub(super) stamp: u64,
    /// The host copy it reads, resolved after `stamp`.
    pub(super) resolved: Option<HostCopy>,
    /// Diagnostics: the note its making left (`crate::nullviews::last_note`).
    #[cfg(feature = "diagnostics")]
    pub(super) null_note: u8,
}

/// What a set holds: its slots, the distinct resources its views show, and
/// the views by their place in the set.
#[derive(Default)]
pub(super) struct SetParts {
    slot_list: Vec<u32>,
    shown_resources: Vec<ID3D12Resource>,
    views: Vec<Arc<Framed>>,
}

impl SetParts {
    /// Returns the slots to the region and retires the resources; called
    /// once no live list can name them.
    pub(super) fn give_back(self) {
        let (slot_list, shown_resources, views) =
            (self.slot_list, self.shown_resources, self.views);
        SET_COUNTS[2].fetch_add(1, Relaxed);
        SET_COUNTS[3].fetch_add(slot_list.len() as u64, Relaxed);
        if !slot_list.is_empty()
            && let Some(region) = region()
        {
            for &slot in &slot_list {
                region.framed[slot as usize].store(std::ptr::null_mut(), Relaxed);
            }
            lock(&region.returned).extend(slot_list);
        }
        drop(views);
        // Submitted work may still read through these views.
        shown_resources.into_iter().for_each(crate::host::retire);
    }
}

/// One thread's set of per-frame views. Its serial (never 0, never reused)
/// is what a record carrying one of its slots names it by.
pub(super) struct ThreadSet {
    pub(super) serial: u64,
    parts: Mutex<SetParts>,
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for ThreadSet {}
// SAFETY: see above.
unsafe impl Sync for ThreadSet {}

impl ThreadSet {
    fn open() -> Arc<Self> {
        SET_COUNTS[0].fetch_add(1, Relaxed);
        let next = NEXT_SERIAL.fetch_add(1, Relaxed);
        let fresh = Arc::new(ThreadSet {
            serial: next,
            parts: Mutex::default(),
        });
        let mut open = lock(&OPEN);
        // Forget sets that have already ended, then list this one.
        open.retain(|weak| weak.strong_count() > 0);
        open.push(Arc::downgrade(&fresh));
        fresh
    }

    /// Adds `framed` (already made in its slot) showing `resource`; returns
    /// it shared and its place in the set. The view is published in the
    /// region before the owner word, so a bind that sees the owner sees it.
    fn adopt(
        &self,
        region: &Region,
        framed: Framed,
        kept_resource: Option<ID3D12Resource>,
    ) -> (Arc<Framed>, u32) {
        let slot = framed.slot as usize;
        // Widen the span before the view is in a set: a change that misses
        // it here was told before this making's own check (`Thread::make`).
        let (low, high) = framed.range;
        if low < SPAN_LOW.load(SeqCst) {
            SPAN_LOW.fetch_min(low, SeqCst);
        }
        if high > SPAN_HIGH.load(SeqCst) {
            SPAN_HIGH.fetch_max(high, SeqCst);
        }
        let shared = Arc::new(framed);
        region.framed[slot].store(Arc::as_ptr(&shared).cast_mut(), Release);
        region.owner[slot].store(self.serial, Release);
        let mut parts = lock(&self.parts);
        parts.slot_list.push(shared.slot);
        if let Some(kept_resource) = kept_resource {
            let raw = kept_resource.as_raw();
            if parts
                .shown_resources
                .last()
                .is_none_or(|last| last.as_raw() != raw)
                && parts
                    .shown_resources
                    .iter()
                    .all(|held| held.as_raw() != raw)
            {
                parts.shown_resources.push(kept_resource);
            }
        }
        parts.views.push(Arc::clone(&shared));
        let place = parts.views.len() as u32 - 1;
        (shared, place)
    }

    /// Like [`Self::adopt`] when the caller only needs `(index, slot, place)` for carried
    /// record words, moving `shared` directly into `parts.views` with zero `Arc::clone`/`drop`.
    fn adopt_carried(
        &self,
        region: &Region,
        framed: Framed,
        kept_resource: Option<ID3D12Resource>,
    ) -> (u32, u32, u32) {
        let slot = framed.slot;
        let index = framed.index;
        let (low, high) = framed.range;
        if low < SPAN_LOW.load(SeqCst) {
            SPAN_LOW.fetch_min(low, SeqCst);
        }
        if high > SPAN_HIGH.load(SeqCst) {
            SPAN_HIGH.fetch_max(high, SeqCst);
        }
        let shared = Arc::new(framed);
        region.framed[slot as usize].store(Arc::as_ptr(&shared).cast_mut(), Release);
        region.owner[slot as usize].store(self.serial, Release);
        let mut parts = lock(&self.parts);
        parts.slot_list.push(slot);
        if let Some(kept_resource) = kept_resource {
            let raw = kept_resource.as_raw();
            if parts
                .shown_resources
                .last()
                .is_none_or(|last| last.as_raw() != raw)
                && parts
                    .shown_resources
                    .iter()
                    .all(|held| held.as_raw() != raw)
            {
                parts.shown_resources.push(kept_resource);
            }
        }
        parts.views.push(shared);
        let place = parts.views.len() as u32 - 1;
        (index, slot, place)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn slot_count(&self) -> usize {
        lock(&self.parts).slot_list.len()
    }
}

impl Drop for ThreadSet {
    /// Ends the set: its slots stop answering (owners cleared) and only then
    /// wait, with its views and resources, for the lists that may name them.
    fn drop(&mut self) {
        let parts = std::mem::take(
            self.parts
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        SET_COUNTS[0].fetch_sub(1, Relaxed);
        if let Some(region) = region() {
            for &slot in &parts.slot_list {
                region.owner[slot as usize].store(0, Release);
            }
        }
        retire(Retired::Set(parts));
    }
}

/// The per-frame part of `super::changes::changed`: views in open sets that
/// meet `[start, end)` lose their owner.
pub(super) fn changed(start: u64, end: u64) {
    // Read after the change was counted: a view made meanwhile sees the
    // change in the log instead.
    if SPAN_LOW.load(SeqCst) >= end || SPAN_HIGH.load(SeqCst) <= start {
        tally(Tally::ChangesPastFrames);
        return;
    }
    let Some(region) = region() else { return };
    let open: Vec<Arc<ThreadSet>> = lock(&OPEN).iter().filter_map(Weak::upgrade).collect();
    for set in open {
        let parts = lock(&set.parts);
        tally_by(Tally::LookedFramed, parts.views.len() as u64);
        for view in parts
            .views
            .iter()
            .filter(|v| v.range.0 < end && start < v.range.1)
        {
            let owner = &region.owner[view.slot as usize];
            if owner
                .compare_exchange(set.serial, 0, AcqRel, Relaxed)
                .is_ok()
            {
                slot_moved();
                tally(Tally::KeysCleared);
            }
        }
    }
}

/// A thread's own staging state.
pub(super) struct Thread {
    /// Free slots taken from the region and not used yet.
    pub(super) spare: Vec<u32>,
    pub(super) set: Arc<ThreadSet>,
    /// Frame the current set was begun in.
    pub(super) set_frame: u64,
    /// Per-frame views this thread made at a bind into the current set, by
    /// record key.
    pub(super) at_bind: WordMap<Arc<Framed>>,
    /// Views made into the current set.
    built_in_set: usize,
    /// Runs of the graphics heap (`crate::regions::graphics_heap_runs`), as of
    /// `heap_seen` reservations told.
    pub(super) graphics: Vec<(u64, u64)>,
    heap_seen: u64,
}

/// Every thread's state, for the sweep.
pub(super) static THREADS: Mutex<Vec<Arc<Mutex<Thread>>>> = Mutex::new(Vec::new());

thread_local! {
    static THIS_THREAD: Arc<Mutex<Thread>> = {
        let state = Arc::new(Mutex::new(Thread {
            spare: Vec::new(),
            set: ThreadSet::open(),
            set_frame: 0,
            at_bind: WordMap::default(),
            built_in_set: 0,
            graphics: Vec::new(),
            heap_seen: u64::MAX,
        }));
        lock(&THREADS).push(Arc::clone(&state));
        state
    };
}

/// Runs `f` on the calling thread's state, locked (the sweep may also try to
/// lock it, without waiting).
pub(super) fn with_thread<R>(f: impl FnOnce(&mut Thread) -> R) -> R {
    THIS_THREAD.with(|state| f(&mut lock(state)))
}

/// Whether `[start, end)` lies inside one of `runs`.
#[inline(always)]
pub(super) fn inside(runs: &[(u64, u64)], start: u64, end: u64) -> bool {
    runs.iter().any(|&(low, high)| low <= start && end <= high)
}

impl Thread {
    /// Before a per-frame view is made or looked for: start a new set on a
    /// new frame (or a full set), and refresh the graphics heap's runs.
    pub(super) fn prepare(&mut self) {
        let frame = crate::frame::frame_index();
        if self.set_frame != frame || self.built_in_set >= SET_CAP {
            self.roll(frame);
        }
        let reservations_told = crate::regions::reservations_told();
        if self.heap_seen != reservations_told {
            self.heap_seen = reservations_told;
            self.graphics = crate::regions::graphics_heap_runs();
        }
    }

    /// Starts a new set at `frame` if the current one holds anything; the
    /// old set ends when its last holder lets go.
    pub(super) fn roll(&mut self, frame: u64) {
        self.set_frame = frame;
        if self.built_in_set == 0 {
            return;
        }
        self.built_in_set = 0;
        self.at_bind.clear();
        self.set = ThreadSet::open();
        tally(Tally::SetsStarted);
    }

    /// Makes placed buffer view `view` of per-frame memory `range` into a
    /// slot of the current set. Returns the view and its place in the set,
    /// or what the list's entry should be instead.
    #[allow(clippy::result_large_err)]
    pub(super) fn make(
        &mut self,
        region: &Region,
        asked: View,
        bytes: (u64, u64),
    ) -> Result<(Arc<Framed>, u32), ListEntry> {
        let Some(slot) = self.take_slot(region) else {
            tally(Tally::NoFreeSlot);
            return Err(ListEntry::OwnSlot(asked));
        };
        // Stamped before the making: a change it does not see came later.
        let stamped = stamp();
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::forget_note();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let index = region.index_of(slot);
        let Some((kept_resource, shift)) = super::super::host::make(&asked, region.handle(slot))
        else {
            self.spare.push(slot);
            tally(Tally::RefusedShaderTexture as usize + refused_kind(&asked));
            return Err(ListEntry::HostRefused(asked));
        };
        super::super::host::write_shift(region.shifts.as_deref(), index, shift);
        #[cfg(feature = "diagnostics")]
        {
            if let Some(kept_resource) = &kept_resource {
                crate::host::shown_after_let_go(kept_resource, index, "a staged view");
            }
            super::bind::count_staged_find();
        }
        let resolved_copy = resolve_within(&asked, bytes);
        let fresh_view = Framed {
            view: asked,
            slot,
            index,
            range: bytes,
            stamp: stamped,
            resolved: resolved_copy,
            #[cfg(feature = "diagnostics")]
            null_note: crate::nullviews::last_note(),
        };
        let (shared, place) = self.set.adopt(region, fresh_view, kept_resource);
        self.built_in_set += 1;
        // A change told while it was made that meets it: the slot is no
        // longer the set's. A later change finds it in the set.
        if met_while_made(stamped, bytes) {
            let owner = &region.owner[slot as usize];
            if owner
                .compare_exchange(self.set.serial, 0, AcqRel, Relaxed)
                .is_ok()
            {
                slot_moved();
            }
            tally(Tally::MetWhileMade);
        }
        Ok((shared, place))
    }

    /// Makes placed buffer view `asked` into the current set for carried record words,
    /// returning `(index, slot, place)` with zero extra `Arc::clone`/`Arc::drop`.
    #[allow(clippy::result_large_err)]
    pub(super) fn make_carried(
        &mut self,
        region: &Region,
        asked: View,
        bytes: (u64, u64),
    ) -> Result<(u32, u32, u32), ListEntry> {
        let Some(slot) = self.take_slot(region) else {
            tally(Tally::NoFreeSlot);
            return Err(ListEntry::OwnSlot(asked));
        };
        let stamped = stamp();
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::forget_note();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let index = region.index_of(slot);
        let Some((kept_resource, shift)) = super::super::host::make(&asked, region.handle(slot))
        else {
            self.spare.push(slot);
            tally(Tally::RefusedShaderTexture as usize + refused_kind(&asked));
            return Err(ListEntry::HostRefused(asked));
        };
        super::super::host::write_shift(region.shifts.as_deref(), index, shift);
        #[cfg(feature = "diagnostics")]
        {
            if let Some(kept_resource) = &kept_resource {
                crate::host::shown_after_let_go(kept_resource, index, "a staged view");
            }
            super::bind::count_staged_find();
        }
        let resolved_copy = resolve_within(&asked, bytes);
        let fresh_view = Framed {
            view: asked,
            slot,
            index,
            range: bytes,
            stamp: stamped,
            resolved: resolved_copy,
            #[cfg(feature = "diagnostics")]
            null_note: crate::nullviews::last_note(),
        };
        let out = self.set.adopt_carried(region, fresh_view, kept_resource);
        self.built_in_set += 1;
        if met_while_made(stamped, bytes) {
            let owner = &region.owner[slot as usize];
            if owner
                .compare_exchange(self.set.serial, 0, AcqRel, Relaxed)
                .is_ok()
            {
                slot_moved();
            }
            tally(Tally::MetWhileMade);
        }
        Ok(out)
    }

    /// A free staging slot: from this thread's cache, else a batch of up to
    /// [`REFILL`] returned slots, else a fresh block of [`REFILL`].
    pub(super) fn take_slot(&mut self, region: &Region) -> Option<u32> {
        if let Some(cached) = self.spare.pop() {
            return Some(cached);
        }
        {
            let mut returned = lock(&region.returned);
            let keep = returned.len().saturating_sub(REFILL as usize);
            self.spare.extend(returned.drain(keep..));
        }
        if self.spare.is_empty() {
            let first = region.high_water.fetch_add(REFILL, Relaxed);
            let fits = first
                .checked_add(REFILL)
                .is_some_and(|end| end <= region.len);
            if !fits {
                region.high_water.fetch_sub(REFILL, Relaxed);
                warn_full(region.len);
                return None;
            }
            self.spare.extend(first..first + REFILL);
        }
        self.spare.pop()
    }
}

#[cold]
fn warn_full(slot_list: u32) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        tracing::warn!(
            slot_list,
            "staged views: no staging slot is free; views are made at single slots of their lists"
        )
    });
}
