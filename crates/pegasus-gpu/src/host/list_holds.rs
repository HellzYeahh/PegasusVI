//! What a host list holds alive until its reset, and what it has already
//! seen since then: host copies its commands read, batches of them, COM
//! objects, anything else handed over, buffer objects used under an open
//! write lock, ids and texture keys asked about once. Also its number and
//! the other small things it is asked for by key.

use std::any::Any;
use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::MutexGuard;
use std::sync::atomic::Ordering::Relaxed;

use windows::core::{IUnknown, Interface};

use super::list_notes::locked;
use super::steps::Deferred;
use super::{DIRTY_BARRIER_BUFFERS, DIRTY_NAMED, HELD_LATELY, HostList};
#[cfg(feature = "diagnostics")]
use crate::bufobj;
use crate::bufobj::BufferObject;
use crate::query::ListQueryState;
use crate::shadow::{HeldBatch, Shadow};

/// A host copy's key: where it lives.
fn key_of(copy: &Arc<Shadow>) -> usize {
    Arc::as_ptr(copy) as usize
}

/// Holds `object` in `work` unless it is held already (by its address).
fn keep_once(work: &mut Deferred, object: &impl Interface) {
    let fresh = work.kept_ids.insert(object.as_raw() as usize);
    if !fresh {
        return;
    }
    if let Ok(unknown) = object.cast::<IUnknown>() {
        work.objects.push(unknown);
    }
}

impl HostList {
    /// The list uses buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted, and counted, once per object.
    /// Whether this was the first such use in the list.
    pub(crate) fn note_open_use(&self, object: &Arc<BufferObject>) -> bool {
        {
            let mut work = self.deferred();
            if work
                .open_uses
                .iter()
                .any(|known| Arc::ptr_eq(known, object))
            {
                return false;
            }
            work.open_uses.push(Arc::clone(object));
        }
        #[cfg(feature = "diagnostics")]
        bufobj::used_open(object);
        true
    }

    /// Diagnostics (the repeat check): whether a use of `object` under an
    /// open write lock is noted ([`HostList::note_open_use`]) and not yet
    /// taken.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn noted_open_use(&self, object: &Arc<BufferObject>) -> bool {
        let work = self.deferred();
        work.open_uses
            .iter()
            .any(|known| Arc::ptr_eq(known, object))
    }

    /// The buffer objects [`HostList::note_open_use`] noted since the
    /// reset, taken from the list at its submission.
    pub(crate) fn take_open_uses(&self) -> Vec<Arc<BufferObject>> {
        let mut work = self.deferred();
        std::mem::take(&mut work.open_uses)
    }

    /// The state of the list's refreshes: its number and how often the
    /// set of ranges refreshed was emptied since. As long as it reads the
    /// same, a refresh the list asked for is still in that set.
    pub(crate) fn refresh_epoch_key(&self) -> (u64, u64) {
        let number = self.id();
        (number, self.refresh_epoch.load(Relaxed))
    }

    /// Diagnostics (the repeat check): whether the list asked to refresh
    /// `bytes` bytes at `at` of `copy` since the set of ranges refreshed
    /// was last emptied.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, copy: &Arc<Shadow>, at: usize, bytes: usize) -> bool {
        let work = self.deferred();
        work.refreshed.contains(&(key_of(copy), at, bytes))
    }

    /// Holds host copy `copy` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the reset, however often
    /// it is asked: the copy keeps its buffer alive, and the submission's
    /// plan counts it as read by the list. Whether this was the first
    /// hold. A copy found at its place in `held_lately` is held already
    /// and costs no lock: a table's entries ask once per list and view
    /// (`crate::draw`'s `Seen`), but root views, vertex buffers and the
    /// heap pass ask at every use.
    pub(crate) fn hold_copy(&self, copy: &Arc<Shadow>) -> bool {
        let key = key_of(copy);
        // A copy takes at least a cache line: its key's low 6 bits say
        // nothing.
        let place = &self.held_lately[(key >> 6) % HELD_LATELY];
        let first = place.load(Relaxed) != key && {
            let mut work = self.deferred();
            let inserted = match work.copies_held.entry(key) {
                Entry::Occupied(_) => false,
                Entry::Vacant(slot) => {
                    slot.insert(Arc::clone(copy));
                    true
                }
            };
            // Stored while `deferred` is locked: the reset empties both
            // under that lock.
            place.store(key, Relaxed);
            inserted
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat::{COPIES_HELD, COPIES_HELD_AGAIN, add};
            let held_as = [COPIES_HELD_AGAIN, COPIES_HELD][usize::from(first)];
            add(held_as, 1);
        }
        first
    }

    /// Holds a whole batch of copies that need nothing but holding, from a
    /// bindless descriptor heap (`crate::draw::State::heap_buffers`): one
    /// lock and one reference, once per batch. An empty batch is not held.
    pub(crate) fn hold_copy_batch(&self, batch: &Arc<HeldBatch>) {
        if batch.held_keys.is_empty() {
            return;
        }
        let mut work = self.deferred();
        let known = work
            .held_batches
            .iter()
            .any(|held| Arc::ptr_eq(held, batch));
        if !known {
            work.held_batches.push(Arc::clone(batch));
        }
    }

    /// Diagnostics (the repeat check): whether the list holds `copy`, by
    /// itself or in a batch.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, copy: &Arc<Shadow>) -> bool {
        let key = key_of(copy);
        let work = self.deferred();
        work.copies_held.contains_key(&key)
            || work
                .held_batches
                .iter()
                .any(|held| held.held_keys.contains(&key))
    }

    /// Holds COM object `object` until the reset, once per list: a pipeline
    /// and its root signature are named at every change of pipeline.
    #[inline]
    pub(crate) fn keep(&self, object: &impl Interface) {
        if crate::perf_flags::opt_fast_indirect() {
            let key = object.as_raw() as usize;
            if key != 0 {
                let place = &self.kept_lately[(key >> 6) % HELD_LATELY];
                if place.load(Relaxed) == key {
                    return;
                }
                let mut work = self.deferred();
                keep_once(&mut work, object);
                // Stored while `deferred` is locked: `forget_recording` clears both under it.
                place.store(key, Relaxed);
                return;
            }
        }
        keep_once(&mut self.deferred(), object);
    }

    /// Starts a lazy batched-keep scope that acquires `self.deferred()` at most
    /// once across one or more [`KeepBatch::keep_slice`] calls, fast-skipping
    /// items already cached in `kept_lately`.
    #[inline]
    pub(crate) fn keep_batch(&self) -> KeepBatch<'_> {
        KeepBatch {
            list: self,
            fast: crate::perf_flags::opt_fast_indirect(),
            work: None,
        }
    }

    /// Holds every COM object in `items` until the reset, fast-skipping items
    /// already cached in `kept_lately` (when `opt_fast_indirect()` is on) and
    /// acquiring `self.deferred()` at most once for all remaining items.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn keep_slice<T: Interface>(&self, items: &[T]) {
        if items.is_empty() {
            return;
        }
        let mut batch = self.keep_batch();
        batch.keep_slice(items);
    }

    /// Holds host buffer `buffer` alive for scoped `D3D12_BUFFER_BARRIER`s
    /// until the list resets, deduplicated by raw pointer and kept separate
    /// from `Deferred::objects` so pure-barrier lists stay foldable.
    pub(crate) fn keep_barrier_buffer(
        &self,
        buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    ) {
        let key = buffer.as_raw() as usize;
        let place = &self.barrier_held_lately[(key >> 6) % HELD_LATELY];
        if place.load(Relaxed) == key {
            return;
        }
        let mut held = locked(&self.barrier_buffers);
        held.entry(key).or_insert_with(|| buffer.clone());
        place.store(key, Relaxed);
        self.mark_dirty(DIRTY_BARRIER_BUFFERS);
    }

    /// [`HostList::keep`] of two objects (a pipeline and its root
    /// signature) under one lock.
    #[inline]
    pub(crate) fn keep_pair(&self, one: &impl Interface, other: &impl Interface) {
        if crate::perf_flags::opt_fast_indirect() {
            let k1 = one.as_raw() as usize;
            let k2 = other.as_raw() as usize;
            let p1 = &self.kept_lately[(k1 >> 6) % HELD_LATELY];
            let p2 = &self.kept_lately[(k2 >> 6) % HELD_LATELY];
            let hit1 = k1 != 0 && p1.load(Relaxed) == k1;
            let hit2 = k2 != 0 && p2.load(Relaxed) == k2;
            if hit1 && hit2 {
                return;
            }
            let mut work = self.deferred();
            if !hit1 {
                keep_once(&mut work, one);
                if k1 != 0 {
                    p1.store(k1, Relaxed);
                }
            }
            if !hit2 {
                keep_once(&mut work, other);
                if k2 != 0 {
                    p2.store(k2, Relaxed);
                }
            }
            return;
        }
        let mut work = self.deferred();
        keep_once(&mut work, one);
        keep_once(&mut work, other);
    }

    #[cfg(test)]
    pub(crate) fn kept_for_test(&self, thing: &impl Interface) -> bool {
        let work = self.deferred();
        work.kept_ids.contains(&(thing.as_raw() as usize))
    }

    /// Whether the list sees `thing` (the address of something alive that
    /// it then holds, [`HostList::hold`]) for the first time since its
    /// reset; the addresses of objects it keeps ([`HostList::keep`]) count.
    pub(crate) fn first(&self, thing: usize) -> bool {
        let mut work = self.deferred();
        work.kept_ids.insert(thing)
    }

    /// Holds `kept` until the reset, whether the list ran or not.
    pub(crate) fn hold(&self, kept: Box<dyn Any + Send>) {
        let mut work = self.deferred();
        work.held.push(kept);
    }

    /// The title's occlusion queries recorded into the list (`crate::query`).
    pub(crate) fn queries(&self) -> &ListQueryState {
        &self.occlusion
    }

    /// The list's number, taken anew at every reset.
    pub(crate) fn id(&self) -> u64 {
        self.id.load(Relaxed)
    }

    /// What `crate::barriers` keeps of the list's draws and barrier calls,
    /// locked.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> MutexGuard<'_, crate::barriers::BarrierMarks> {
        locked(&self.barrier_marks)
    }

    /// Whether the list asks about texture `key` (to bring it up to date)
    /// for the first time since its reset.
    pub(crate) fn first_use(&self, key: usize) -> bool {
        let mut work = self.deferred();
        work.textures.insert(key)
    }

    /// Snapshots this list's texture and buffer resource footprint for Phase 3B
    /// auto-async overlap checking (`PEGASUS_FG_AUTO_ASYNC=1`). Acquires each
    /// per-list mutex individually (zero nested locks).
    ///
    /// Returns `None` if any named texture is a layer-owned texture (`resting_state`)
    /// or currently sits in a graphics-only / `DIRECT_QUEUE_*` / `UNDEFINED` barrier layout
    /// that is illegal on a hardware `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue.
    pub(crate) fn auto_async_footprint(&self) -> Option<AutoAsyncFootprint> {
        let textures: Vec<(usize, bool)> = if self.is_dirty(DIRTY_NAMED) {
            let named = locked(&self.named);
            let mut out = Vec::with_capacity(named.len());
            for (&k, u) in named.iter() {
                if u._copy.resting_state().is_some() {
                    return None;
                }
                let ranges = u._copy.barrier_ranges();
                if ranges.is_empty()
                    || !ranges
                        .iter()
                        .all(|&(_, layout)| crate::barriers::is_compute_legal_layout(layout))
                {
                    return None;
                }
                out.push((k, u.write));
            }
            out
        } else {
            Vec::new()
        };
        let mut buffer_ptrs: Vec<usize> = if self.is_dirty(DIRTY_BARRIER_BUFFERS) {
            let held = locked(&self.barrier_buffers);
            held.keys().copied().collect()
        } else {
            Vec::new()
        };
        let written_ranges = self.async_rt.written_ranges();
        let mut has_buffer_writes = !written_ranges.is_empty();
        for &(res_raw, _, _) in &written_ranges {
            if res_raw != 0 && !buffer_ptrs.contains(&res_raw) {
                buffer_ptrs.push(res_raw);
            }
        }
        {
            let work = self.deferred();
            for copy in work.copies_held.values() {
                let raw = copy.buffer.as_raw() as usize;
                if raw != 0 && !buffer_ptrs.contains(&raw) {
                    buffer_ptrs.push(raw);
                }
            }
            for step in &work.copies {
                if let super::steps::Step::GpuWrite(copy, _, _) = step {
                    has_buffer_writes = true;
                    let raw = copy.buffer.as_raw() as usize;
                    if raw != 0 && !buffer_ptrs.contains(&raw) {
                        buffer_ptrs.push(raw);
                    }
                }
            }
        }
        Some(AutoAsyncFootprint {
            textures,
            buffer_ptrs,
            has_buffer_writes,
        })
    }

    /// Returns `true` if executing `self` concurrently on `MAIN` alongside an offloaded
    /// compute wave carrying `fp` on `ASYNC_RT` could introduce a RAW, WAR, or WAW hazard.
    pub(crate) fn conflicts_with_async_footprint(&self, fp: &AutoAsyncFootprint) -> bool {
        if !fp.textures.is_empty() && self.is_dirty(DIRTY_NAMED) {
            let named = locked(&self.named);
            for &(tex_key, fp_write) in &fp.textures {
                if let Some(u) = named.get(&tex_key)
                    && (fp_write || u.write)
                {
                    return true;
                }
            }
        }
        if !fp.buffer_ptrs.is_empty() {
            if self.is_dirty(DIRTY_BARRIER_BUFFERS) {
                let held = locked(&self.barrier_buffers);
                if fp.buffer_ptrs.iter().any(|p| held.contains_key(p)) {
                    return true;
                }
            }
            let written = self.async_rt.written_ranges();
            if written.iter().any(|(r, _, _)| fp.buffer_ptrs.contains(r)) {
                return true;
            }
            let work = self.deferred();
            if fp.has_buffer_writes && !work.held_batches.is_empty() {
                return true;
            }
            for copy in work.copies_held.values() {
                let raw = copy.buffer.as_raw() as usize;
                if fp.buffer_ptrs.contains(&raw) {
                    return true;
                }
            }
            for step in &work.copies {
                if let super::steps::Step::GpuWrite(copy, _, _) = step {
                    let raw = copy.buffer.as_raw() as usize;
                    if fp.buffer_ptrs.contains(&raw) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Snapshot of textures and buffers touched by a Phase 3B auto-async compute candidate.
pub(crate) struct AutoAsyncFootprint {
    pub(crate) textures: Vec<(usize, bool)>,
    pub(crate) buffer_ptrs: Vec<usize>,
    pub(crate) has_buffer_writes: bool,
}

/// Lazy guard returned by [`HostList::keep_batch`] that acquires `deferred()`
/// at most once across multiple typed slices of COM interfaces.
pub(crate) struct KeepBatch<'a> {
    list: &'a HostList,
    fast: bool,
    work: Option<MutexGuard<'a, Deferred>>,
}

impl KeepBatch<'_> {
    #[inline]
    pub(crate) fn keep_slice<T: Interface>(&mut self, items: &[T]) {
        if items.is_empty() {
            return;
        }
        for item in items {
            if self.fast {
                let key = item.as_raw() as usize;
                if key != 0 {
                    let place = &self.list.kept_lately[(key >> 6) % HELD_LATELY];
                    if place.load(Relaxed) == key {
                        continue;
                    }
                    let work = self.work.get_or_insert_with(|| self.list.deferred());
                    keep_once(work, item);
                    // Stored while `deferred` is locked: `forget_recording` clears both under it.
                    place.store(key, Relaxed);
                    continue;
                }
            }
            let work = self.work.get_or_insert_with(|| self.list.deferred());
            keep_once(work, item);
        }
    }
}

#[cfg(test)]
mod keep_slice_tests {
    use super::super::fake_resource::stand_in;
    use super::super::list_deferred::KEEP_LOCKS;
    use super::super::pix_test_support::mock_host_list;
    use super::{HELD_LATELY, HostList, Interface, Relaxed};
    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    // Run only one slice or batch at a time. No guard escapes the closure.
    fn lock_count(keep: impl FnOnce()) -> usize {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                KEEP_LOCKS.set(None);
            }
        }

        let _reset = Reset;
        KEEP_LOCKS.set(Some(0));
        keep();
        KEEP_LOCKS.get().unwrap()
    }

    fn held_counts(list: &HostList) -> (usize, usize) {
        let work = list.deferred();
        (work.kept_ids.len(), work.objects.len())
    }

    #[test]
    fn host_list_keep_slice_and_keep_batch_dedup_and_fast_skip() {
        let (mock, journal) = mock_host_list();
        let r0 = stand_in(0x1000);
        let r1 = stand_in(0x2000);
        let r2 = stand_in(0x3000);
        let r3 = stand_in(0x4000);
        let fast = crate::perf_flags::opt_fast_indirect();

        let locks = lock_count(|| mock.keep_slice(&[r0.clone(), r1.clone(), r0.clone()]));
        assert_eq!(locks, 1);
        assert!(mock.kept_for_test(&r0));
        assert!(mock.kept_for_test(&r1));
        assert!(!mock.kept_for_test(&r2));
        assert_eq!(held_counts(&mock), (2, 2));

        // Only the last key is guaranteed resident, even if r0 and r1 collide.
        let hits = [r0.clone(), r0.clone()];
        let locks = lock_count(|| mock.keep_slice(&hits));
        assert_eq!(locks, usize::from(!fast));
        let mut skipped = false;
        let locks = lock_count(|| {
            let mut batch = mock.keep_batch();
            batch.keep_slice(&hits);
            batch.keep_slice(&hits);
            skipped = batch.work.is_none();
        });
        assert_eq!(skipped, fast);
        assert_eq!(locks, usize::from(!fast));
        assert_eq!(held_counts(&mock), (2, 2));

        let locks = lock_count(|| {
            let mut batch = mock.keep_batch();
            batch.keep_slice(&[r1.clone(), r2.clone()]);
            batch.keep_slice(std::slice::from_ref(&r3));
        });
        assert_eq!(locks, 1);
        assert!(mock.kept_for_test(&r2));
        assert!(mock.kept_for_test(&r3));
        assert_eq!(held_counts(&mock), (4, 4));

        mock.forget_recording();
        assert!(!mock.kept_for_test(&r0));
        assert!(!mock.kept_for_test(&r3));
        assert_eq!(held_counts(&mock), (0, 0));
        mock.keep_slice(std::slice::from_ref(&r0));
        assert!(mock.kept_for_test(&r0));
        assert_eq!(held_counts(&mock), (1, 1));

        let _ = mock.coalesce.claim_close();
        journal.assert_clean();
    }

    #[test]
    fn colliding_keep_keys_evict_hints_without_duplicating_holds() {
        let (mock, journal) = mock_host_list();
        // Hash the real COM pointers. More live resources than slots guarantee
        // a collision regardless of allocator alignment or address reuse.
        let resources: Vec<_> = (0..=HELD_LATELY)
            .map(|i| stand_in(0x1000 + i as u64))
            .collect();
        let mut slots = [None; HELD_LATELY];
        let (slot, a, b) = resources
            .iter()
            .find_map(|item| {
                let slot = (item.as_raw() as usize >> 6) % HELD_LATELY;
                slots[slot].replace(item).map(|prior| (slot, prior, item))
            })
            .unwrap();
        assert_ne!(a.as_raw(), b.as_raw());

        // Exercise the actual cache even in the opt-out test process.
        // Only this local batch is overridden. The wrapper above uses the real flag.
        let keep = |items: &[ID3D12Resource]| {
            lock_count(|| {
                let mut batch = mock.keep_batch();
                batch.fast = true;
                batch.keep_slice(items);
            })
        };
        assert_eq!(keep(&[a.clone(), b.clone(), a.clone()]), 1);
        assert_eq!(mock.kept_lately[slot].load(Relaxed), a.as_raw() as usize);
        assert_eq!(keep(std::slice::from_ref(a)), 0);
        assert_eq!(keep(&[a.clone(), b.clone()]), 1);
        assert_eq!(mock.kept_lately[slot].load(Relaxed), b.as_raw() as usize);
        assert_eq!(keep(std::slice::from_ref(b)), 0);
        assert_eq!(keep(std::slice::from_ref(a)), 1);
        assert!(mock.kept_for_test(a));
        assert!(mock.kept_for_test(b));
        assert_eq!(held_counts(&mock), (2, 2));

        mock.forget_recording();
        assert_eq!(mock.kept_lately[slot].load(Relaxed), 0);
        assert_eq!(keep(std::slice::from_ref(a)), 1);
        assert_eq!(held_counts(&mock), (1, 1));
        let _ = mock.coalesce.claim_close();
        journal.assert_clean();
    }
}
