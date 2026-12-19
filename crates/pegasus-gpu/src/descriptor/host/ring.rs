//! The dynamic slots of a view heap: runs of slots lists take for their
//! single views, the scratch chunks' views, root UAVs' one-view tables and
//! the runs of title memory's copies, and give back when their submissions
//! have run or they are reset or released.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::HostHeap;

/// Which dynamic slots are taken, and where the next search begins.
pub(super) struct Taken {
    /// The search for a free run starts here, just past the last run taken.
    pub(super) cursor: u32,
    /// One flag per dynamic slot.
    pub(super) slots: Vec<bool>,
}

pub(super) struct SlotRing {
    /// The heap index of the first dynamic slot.
    pub(super) base: u32,
    /// How many dynamic slots there are (none in a sampler heap).
    pub(super) len: u32,
    pub(super) taken: Mutex<Taken>,
    /// How many slots are free, changed under `taken`'s lock: a taker that
    /// needs more is refused without a search.
    free: AtomicU32,
    /// The shortest run no search found since slots were last given back
    /// (`u32::MAX`: none), changed under `taken`'s lock. Until something is
    /// given back free runs only shrink, so a run that long or longer is
    /// refused without the search, which walks the whole ring under the
    /// lock every taker needs. (A free run across the place a search starts
    /// from is seen by neither.)
    too_long: AtomicU32,
}

impl SlotRing {
    /// `len` dynamic slots from heap index `base`, the first `reserved` of
    /// them never handed out.
    pub(super) fn new(base: u32, len: u32, reserved: u32) -> Self {
        SlotRing {
            base,
            len,
            taken: Mutex::new(Taken {
                cursor: 0,
                slots: (0..len).map(|slot| slot < reserved).collect(),
            }),
            free: AtomicU32::new(len.saturating_sub(reserved)),
            too_long: AtomicU32::new(u32::MAX),
        }
    }
}

/// Index of the first slot of a run of `want` consecutive free entries in
/// `slots`. The scan visits each slot once, from `start` to the end and then
/// from 0 up to `start`; with `search` false it does not scan at all. Runs
/// do not wrap from the last slot back to the first, and a run split by
/// `start` is not recognised as one.
pub(super) fn find_free_run(
    slots: &[bool],
    start: usize,
    len: usize,
    want: usize,
    search: bool,
) -> Option<usize> {
    if !search {
        return None;
    }
    let mut streak = 0;
    for slot in (start..len).chain(0..start).take(len) {
        // The walk comes back to slot 0 only by wrapping (or at its start,
        // with no streak yet).
        if slot == 0 {
            streak = 0;
        }
        if slots[slot] {
            streak = 0;
            continue;
        }
        streak += 1;
        if streak == want {
            return Some(slot + 1 - want);
        }
    }
    None
}

/// Marks ring positions `start..start + n` free again, stopping at the
/// ring's `len`. Their entries in `cells` sit at heap index `first_index`
/// plus the position. Whatever those cells held is returned so the caller
/// can retire it, and `on_freed` learns, while the ring is still locked,
/// how many of the positions had actually been taken.
///
/// Slots a list used keep nothing themselves (the list owns what they
/// show), so this is where other users' kept resources are dropped rather
/// than at the slot's next write. They are taken out while the positions
/// still count as taken and the lock is held; once a position is free,
/// another taker may claim it and park its own resource there, which a
/// later clear from here would then retire too early. Positions that were
/// not taken are left alone.
pub(super) fn give_back<Held>(
    taken: &Mutex<Taken>,
    cells: &[Mutex<Option<Held>>],
    first_index: u32,
    len: u32,
    start: u32,
    n: u32,
    on_freed: impl FnOnce(u32),
) -> Vec<Held> {
    let mut freed_resources = Vec::new();
    let mut guard = taken
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let stop = start.saturating_add(n).min(len) as usize;
    if let Some(run) = guard.slots.get_mut(start as usize..stop) {
        let mut count = 0u32;
        for (step, busy) in run.iter_mut().enumerate() {
            if !*busy {
                continue;
            }
            count += 1;
            let at = (first_index as usize).saturating_add(start as usize + step);
            // The cell's lock is let go before the vector grows.
            let held = cells
                .get(at)
                .and_then(|cell| cell.lock().unwrap_or_else(|p| p.into_inner()).take());
            freed_resources.extend(held);
            *busy = false;
        }
        on_freed(count);
    }
    drop(guard);
    freed_resources
}

impl HostHeap {
    /// Approximate number of free slots remaining in the dynamic descriptor ring.
    #[inline]
    pub(crate) fn dynamic_free(&self) -> u32 {
        self.ring.free.load(Relaxed)
    }

    /// Takes `n` free dynamic slots in a row (view heaps only) until
    /// [`HostHeap::release`]: the first one's heap index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        let _zone = pegasus_tracy::zone_fine!("descriptor: claim a run of dynamic slots");
        let ring = &self.ring;
        if self.sampler || n == 0 || n > ring.len {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let asked_at = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut state = ring
            .taken
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let worth_it = n <= ring.free.load(Relaxed) && n < ring.too_long.load(Relaxed);
        let want = n as usize;
        let Some(first) = find_free_run(
            &state.slots,
            state.cursor as usize,
            ring.len as usize,
            want,
            worth_it,
        ) else {
            if worth_it {
                ring.too_long.fetch_min(n, Relaxed);
            }
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    n,
                    "dynamic view slots: no free run that long, its user is not made"
                )
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, asked_at.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::DynamicNs,
            asked_at.elapsed().as_nanos() as u64,
        );
        state.slots[first..first + want]
            .iter_mut()
            .for_each(|busy| *busy = true);
        ring.free.fetch_sub(n, Relaxed);
        #[cfg(feature = "diagnostics")]
        super::drawstat::free_left(ring.free.load(Relaxed));
        state.cursor = ((first + want) % ring.len as usize) as u32;
        Some(ring.base + first as u32)
    }

    /// Gives back the `n` dynamic slots from `first` (an index
    /// [`HostHeap::dynamic`] gave).
    pub(crate) fn release(&self, first: u32, n: u32) {
        let ring = &self.ring;
        let Some(from) = first.checked_sub(ring.base) else {
            return;
        };
        let retired = give_back(
            &ring.taken,
            &self.kept,
            ring.base,
            ring.len,
            from,
            n,
            |freed| {
                ring.free.fetch_add(freed, Relaxed);
                ring.too_long.store(u32::MAX, Relaxed);
            },
        );
        retired.into_iter().for_each(crate::host::retire);
    }
}
