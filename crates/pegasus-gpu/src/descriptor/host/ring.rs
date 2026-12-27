//! The dynamic slots of a view heap: runs of slots lists take for their
//! single views, the scratch chunks' views, root UAVs' one-view tables and
//! the runs of title memory's copies, and give back when their submissions
//! have run or they are reset or released.
//!
//! Uses a clean-room 2-level `u64` bitset (`words` + `l2_free` summary) with
//! hardware `TZCNT` (`trailing_zeros`) scanning and word-level range updates
//! for O(1) amortized slot allocation and recycling across both `1M` NVIDIA
//! and `2M` AMD (`heap-2097152`) view heaps.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

use super::HostHeap;

/// Number of non-overlapping dynamic-slot stripes in [`SlotRing`].
/// Four stripes divide `SINGLES = 131,072` into `32,768`-slot shards (each with
/// a single-cache-line 64-byte L2 bitmap), eliminating cross-thread contention
/// across recording workers while preserving exact 1M NVIDIA and 2M AMD layout.
pub(super) const RING_STRIPES: usize = 4;

static NEXT_RING_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static PREFERRED_STRIPE: usize = NEXT_RING_STRIPE.fetch_add(1, Relaxed) % RING_STRIPES;
}

#[inline]
fn preferred_stripe() -> usize {
    PREFERRED_STRIPE.with(|&idx| idx)
}

/// Which dynamic slots are taken, and where the next search begins.
///
/// Bit `i` in `words[i >> 6]` is `1` when dynamic slot `i` is TAKEN and `0`
/// when FREE. Padding bits `>= len` in the final word are permanently set to
/// `1` (taken). Bit `w` in `l2_free[w >> 6]` is `1` iff `words[w] != u64::MAX`
/// (i.e. word `w` contains at least one free slot).
pub(super) struct Taken {
    /// The search for a free run starts here, just past the last run taken.
    pub(super) cursor: u32,
    /// Number of dynamic slots tracked by this bitset.
    len: usize,
    /// L1 taken bitmap: 1 bit per dynamic slot (16 KiB for `SINGLES = 131,072`).
    words: Vec<u64>,
    /// L2 free summary: 1 bit per L1 word (256 B for `SINGLES = 131,072`).
    l2_free: Vec<u64>,
}

impl Taken {
    /// Allocates a bitset of `len` dynamic slots with `0..reserved` marked taken.
    pub(super) fn new(len: usize, reserved: usize) -> Self {
        let word_count = len.div_ceil(64);
        let l2_count = word_count.div_ceil(64);
        let mut words = vec![0u64; word_count];
        let mut l2_free = vec![0u64; l2_count];

        // Mark padding tail bits >= len permanently taken so scans stay in bounds.
        let tail_bits = len & 63;
        if tail_bits != 0
            && let Some(last) = words.last_mut()
        {
            *last = !((1u64 << tail_bits) - 1);
        }

        // Initialize L2 free summary bits for every word that has at least one free slot.
        for (w, &word) in words.iter().enumerate() {
            if word != u64::MAX {
                l2_free[w >> 6] |= 1u64 << (w & 63);
            }
        }

        let mut out = Self {
            cursor: 0,
            len,
            words,
            l2_free,
        };
        let res = reserved.min(len);
        if res > 0 {
            out.mark_taken_range(0, res);
        }
        out
    }

    #[cfg(test)]
    pub(super) fn from_flags(flags: &[bool]) -> Self {
        let mut t = Self::new(flags.len(), 0);
        for (i, &busy) in flags.iter().enumerate() {
            if busy {
                t.set_taken(i);
            }
        }
        t
    }

    #[cfg(test)]
    pub(super) fn is_taken(&self, idx: usize) -> bool {
        if idx >= self.len {
            return true;
        }
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[cfg(test)]
    pub(super) fn set_taken(&mut self, idx: usize) {
        if idx >= self.len {
            return;
        }
        let w = idx >> 6;
        self.words[w] |= 1u64 << (idx & 63);
        if self.words[w] == u64::MAX {
            self.l2_free[w >> 6] &= !(1u64 << (w & 63));
        }
    }

    #[cfg(test)]
    pub(super) fn to_flags(&self) -> Vec<bool> {
        (0..self.len).map(|i| self.is_taken(i)).collect()
    }

    /// Marks `[first .. first + want)` as taken in word-sized batches (`O(want / 64)`).
    #[inline]
    pub(super) fn mark_taken_range(&mut self, first: usize, want: usize) {
        if want == 0 {
            return;
        }
        let end = (first + want).min(self.len);
        if first >= end {
            return;
        }
        let mut cur = first;
        while cur < end {
            let w = cur >> 6;
            let bit_lo = cur & 63;
            let take = (64 - bit_lo).min(end - cur);
            let mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit_lo
            };
            self.words[w] |= mask;
            if self.words[w] == u64::MAX {
                self.l2_free[w >> 6] &= !(1u64 << (w & 63));
            }
            cur += take;
        }
    }

    /// Finds the lowest L1 word index `>= w_min` and `<= w_max` that has at least one free slot
    /// using the 256-byte L2 summary bitmap (`TZCNT`).
    #[inline]
    fn next_word_with_free(&self, w_min: usize, w_max: usize) -> Option<usize> {
        if w_min > w_max {
            return None;
        }
        let l2_start = w_min >> 6;
        let l2_end = w_max >> 6;
        for l2_idx in l2_start..=l2_end {
            let mut m = self.l2_free[l2_idx];
            if l2_idx == l2_start {
                m &= !0u64 << (w_min & 63);
            }
            if l2_idx == l2_end {
                let end_bits = (w_max & 63) + 1;
                if end_bits < 64 {
                    m &= (1u64 << end_bits) - 1;
                }
            }
            if m != 0 {
                return Some((l2_idx << 6) + m.trailing_zeros() as usize);
            }
        }
        None
    }

    /// Scans `[lo .. hi)` for the first contiguous run of `want` free (`0`) bits.
    #[inline]
    fn find_run_in_range(&self, lo: usize, hi: usize, want: usize) -> Option<usize> {
        if want == 0 || hi.saturating_sub(lo) < want {
            return None;
        }
        let w_start = lo >> 6;
        let w_end = (hi - 1) >> 6;

        // Ultra-fast O(1) TZCNT path for single-slot allocations (`want == 1`).
        if want == 1 {
            let mut first_free = (!self.words[w_start]) & (!0u64 << (lo & 63));
            if w_start == w_end {
                let hi_rem = hi & 63;
                if hi_rem != 0 {
                    first_free &= (1u64 << hi_rem) - 1;
                }
            }
            if first_free != 0 {
                return Some((w_start << 6) + first_free.trailing_zeros() as usize);
            }
            if w_start < w_end
                && let Some(w) = self.next_word_with_free(w_start + 1, w_end)
            {
                let mut free = !self.words[w];
                if w == w_end {
                    let hi_rem = hi & 63;
                    if hi_rem != 0 {
                        free &= (1u64 << hi_rem) - 1;
                    }
                }
                if free != 0 {
                    return Some((w << 6) + free.trailing_zeros() as usize);
                }
            }
            return None;
        }

        // General multi-slot word-level TZCNT scan with L2 busy-region skipping.
        let mut streak = 0usize;
        let mut run_start = lo;
        let mut w = w_start;
        while w <= w_end {
            if streak == 0 && w > w_start && self.words[w] == u64::MAX {
                w = self.next_word_with_free(w + 1, w_end)?;
            }
            let b_lo = if w == w_start { lo & 63 } else { 0 };
            let b_hi = if w == w_end {
                let r = hi & 63;
                if r == 0 { 64 } else { r }
            } else {
                64
            };
            let width = b_hi - b_lo;
            let valid_mask = if width == 64 {
                u64::MAX
            } else {
                (1u64 << width) - 1
            };
            let free = ((!self.words[w]) >> b_lo) & valid_mask;

            if free == 0 {
                streak = 0;
                w += 1;
                continue;
            }
            if free == valid_mask {
                if streak == 0 {
                    run_start = (w << 6) + b_lo;
                }
                streak += width;
                if streak >= want {
                    return Some(run_start);
                }
                w += 1;
                continue;
            }

            let base_slot = (w << 6) + b_lo;
            // Leading free run starting at bit 0 (extends incoming streak across word boundary).
            let lead = (!free).trailing_zeros() as usize;
            if streak > 0 {
                if streak + lead >= want {
                    return Some(run_start);
                }
                streak = 0;
            } else if lead >= want {
                return Some(base_slot);
            }

            // Remaining intra-word free runs via TZCNT (`trailing_zeros`) jumps.
            let mut cur_bit = lead;
            let mut rem = free >> cur_bit;
            while rem != 0 {
                let skip_busy = rem.trailing_zeros() as usize;
                cur_bit += skip_busy;
                rem >>= skip_busy;
                let run_len = (!rem).trailing_zeros() as usize;
                if run_len >= want {
                    return Some(base_slot + cur_bit);
                }
                if cur_bit + run_len == width {
                    run_start = base_slot + cur_bit;
                    streak = run_len;
                    break;
                }
                cur_bit += run_len;
                rem >>= run_len;
            }
            w += 1;
        }
        None
    }

    /// Finds the first run of `want` consecutive free slots starting at `start`
    /// (`start..len` then `0..start`, never wrapping across `len -> 0` or bridging `start`).
    #[inline]
    pub(super) fn find_free_run(&self, start: usize, want: usize, search: bool) -> Option<usize> {
        if !search || want == 0 || want > self.len {
            return None;
        }
        let s = start.min(self.len);
        self.find_run_in_range(s, self.len, want)
            .or_else(|| self.find_run_in_range(0, s, want))
    }
}

/// One cache-line-isolated dynamic slot stripe owning `[offset .. offset + len)`.
#[repr(align(64))]
pub(super) struct RingStripe {
    /// Offset from `SlotRing::base`.
    pub(super) offset: u32,
    /// Number of dynamic slots in this stripe.
    pub(super) len: u32,
    pub(super) taken: Mutex<Taken>,
    /// Free slots remaining in this stripe (updated under `taken`).
    free: AtomicU32,
    /// Shortest run not found since the last release in this stripe (`u32::MAX` = none).
    too_long: AtomicU32,
}

impl RingStripe {
    fn new(offset: u32, len: u32, reserved: u32) -> Self {
        Self {
            offset,
            len,
            taken: Mutex::new(Taken::new(len as usize, reserved as usize)),
            free: AtomicU32::new(len.saturating_sub(reserved)),
            too_long: AtomicU32::new(u32::MAX),
        }
    }

    #[inline]
    fn may_fit(&self, n: u32) -> bool {
        n <= self.len && n <= self.free.load(Relaxed) && n < self.too_long.load(Relaxed)
    }

    fn claim_locked(&self, state: &mut Taken, n: u32) -> Option<u32> {
        let worth_it = self.may_fit(n);
        let want = n as usize;
        let Some(first) = state.find_free_run(state.cursor as usize, want, worth_it) else {
            if worth_it {
                self.too_long.fetch_min(n, Relaxed);
            }
            return None;
        };
        state.mark_taken_range(first, want);
        self.free.fetch_sub(n, Relaxed);
        state.cursor = ((first + want) % self.len as usize) as u32;
        Some(self.offset + first as u32)
    }
}

pub(super) struct SlotRing {
    /// The heap index of the first dynamic slot.
    pub(super) base: u32,
    /// How many dynamic slots there are (none in a sampler heap).
    pub(super) len: u32,
    /// Width of stripes `0 .. RING_STRIPES - 1` (last stripe takes any remainder).
    stripe_width: u32,
    /// Non-overlapping dynamic-slot stripes; stripe 0 holds `0..reserved`.
    pub(super) stripes: [RingStripe; RING_STRIPES],
    /// Aggregate free slots across all stripes for O(1) [`HostHeap::dynamic_free`].
    total_free: AtomicU32,
}

impl SlotRing {
    /// `len` dynamic slots from heap index `base`, the first `reserved` of
    /// them (at the start of stripe 0) never handed out.
    pub(super) fn new(base: u32, len: u32, reserved: u32) -> Self {
        let width = if len == 0 {
            0
        } else {
            len.div_ceil(RING_STRIPES as u32)
        };
        let mut offset = 0u32;
        let mut remaining_reserved = reserved.min(len);
        let stripes = std::array::from_fn(|idx| {
            let stripe_len = if idx + 1 == RING_STRIPES {
                len.saturating_sub(offset)
            } else {
                width.min(len.saturating_sub(offset))
            };
            let take_reserved = remaining_reserved.min(stripe_len);
            remaining_reserved -= take_reserved;
            let stripe = RingStripe::new(offset, stripe_len, take_reserved);
            offset = offset.saturating_add(stripe_len);
            stripe
        });
        SlotRing {
            base,
            len,
            stripe_width: width.max(1),
            stripes,
            total_free: AtomicU32::new(len.saturating_sub(reserved)),
        }
    }

    /// Claims `n` contiguous dynamic slots from a non-contended stripe,
    /// returning the heap index of the first slot.
    pub(super) fn claim(&self, n: u32) -> Option<u32> {
        if n == 0 || n > self.len || n > self.total_free.load(Relaxed) {
            return None;
        }
        let start = preferred_stripe();
        let mut contended_mask = 0u8;

        // Pass 1: try-lock preferred stripe first, then spill over to uncontended stripes.
        for step in 0..RING_STRIPES {
            let idx = (start + step) % RING_STRIPES;
            let stripe = &self.stripes[idx];
            if !stripe.may_fit(n) {
                continue;
            }
            match stripe.taken.try_lock() {
                Ok(mut guard) => {
                    if let Some(pos) = stripe.claim_locked(&mut guard, n) {
                        self.total_free.fetch_sub(n, Relaxed);
                        return Some(self.base + pos);
                    }
                }
                Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                    let mut guard = poisoned.into_inner();
                    if let Some(pos) = stripe.claim_locked(&mut guard, n) {
                        self.total_free.fetch_sub(n, Relaxed);
                        return Some(self.base + pos);
                    }
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    contended_mask |= 1u8 << idx;
                }
            }
        }

        // Pass 2: block only on stripes that were contended and still look viable.
        if contended_mask != 0 {
            for step in 0..RING_STRIPES {
                let idx = (start + step) % RING_STRIPES;
                if contended_mask & (1u8 << idx) == 0 {
                    continue;
                }
                let stripe = &self.stripes[idx];
                if !stripe.may_fit(n) {
                    continue;
                }
                let mut guard = stripe
                    .taken
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if let Some(pos) = stripe.claim_locked(&mut guard, n) {
                    self.total_free.fetch_sub(n, Relaxed);
                    return Some(self.base + pos);
                }
            }
        }

        None
    }

    /// Gives back `[from .. from + n)` relative to `self.base`, returning any
    /// resources held in `cells` for the freed slots.
    pub(super) fn release_slots<Held>(
        &self,
        cells: &[Mutex<Option<Held>>],
        from: u32,
        n: u32,
    ) -> Vec<Held> {
        if n == 0 || from >= self.len {
            return Vec::new();
        }
        let end = from.saturating_add(n).min(self.len);
        let first_stripe = ((from / self.stripe_width) as usize).min(RING_STRIPES - 1);
        let mut retired = Vec::new();
        for stripe in &self.stripes[first_stripe..] {
            let s_start = stripe.offset;
            let s_end = s_start.saturating_add(stripe.len);
            if s_start >= end {
                break;
            }
            if s_end <= from || stripe.len == 0 {
                continue;
            }
            let local_from = from.saturating_sub(s_start);
            let local_end = end.min(s_end) - s_start;
            let local_n = local_end - local_from;
            let mut freed_here = give_back(
                &stripe.taken,
                cells,
                self.base + s_start,
                stripe.len,
                local_from,
                local_n,
                |freed| {
                    if freed != 0 {
                        stripe.free.fetch_add(freed, Relaxed);
                        stripe.too_long.store(u32::MAX, Relaxed);
                        self.total_free.fetch_add(freed, Relaxed);
                    }
                },
            );
            retired.append(&mut freed_here);
        }
        retired
    }
}

/// Test-facing adapter preserving the legacy `&[bool]` signature for `pins.rs`
/// while routing every call through the production `Taken` TZCNT bitset scanner.
#[cfg(test)]
pub(super) fn find_free_run(
    slots: &[bool],
    start: usize,
    len: usize,
    want: usize,
    search: bool,
) -> Option<usize> {
    let bitset = Taken::from_flags(&slots[..len.min(slots.len())]);
    bitset.find_free_run(start, want, search)
}

/// Marks ring positions `start..start + n` free again, stopping at the
/// ring's `len`. Their entries in `cells` sit at heap index `first_index`
/// plus the position. Whatever those cells held is returned so the caller
/// can retire it, and `on_freed` learns, while the ring is still locked,
/// how many of the positions had actually been taken.
///
/// Uses `TZCNT` (`trailing_zeros`) + `BLSR` (`active &= active - 1`) to visit
/// ONLY actually-taken slots in O(freed_count) instead of scanning free slots.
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
    let limit = (len as usize).min(guard.len);
    let from = start as usize;
    let stop = start.saturating_add(n).min(limit as u32) as usize;
    if from < stop {
        let mut count = 0u32;
        let mut cur = from;
        while cur < stop {
            let w = cur >> 6;
            let bit_lo = cur & 63;
            let take = (64 - bit_lo).min(stop - cur);
            let range_mask = if take == 64 {
                u64::MAX
            } else {
                ((1u64 << take) - 1) << bit_lo
            };
            let mut active = guard.words[w] & range_mask;
            if active != 0 {
                // Drain held resources strictly while the slots remain marked taken.
                let mut iter_bits = active;
                while iter_bits != 0 {
                    let bit = iter_bits.trailing_zeros() as usize;
                    iter_bits &= iter_bits - 1;
                    count += 1;
                    let slot_pos = (w << 6) + bit;
                    let at = (first_index as usize).saturating_add(slot_pos);
                    let held = cells
                        .get(at)
                        .and_then(|cell| cell.lock().unwrap_or_else(|p| p.into_inner()).take());
                    freed_resources.extend(held);
                }
                guard.words[w] &= !active;
                guard.l2_free[w >> 6] |= 1u64 << (w & 63);
                active = 0;
                let _ = active;
            }
            cur += take;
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
        self.ring.total_free.load(Relaxed)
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
        let Some(first_heap_slot) = ring.claim(n) else {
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
        {
            crate::copystat::add(
                crate::copystat::C::DynamicNs,
                asked_at.elapsed().as_nanos() as u64,
            );
            super::drawstat::free_left(ring.total_free.load(Relaxed));
        }
        Some(first_heap_slot)
    }

    /// Gives back the `n` dynamic slots from `first` (an index
    /// [`HostHeap::dynamic`] gave).
    pub(crate) fn release(&self, first: u32, n: u32) {
        let ring = &self.ring;
        let Some(from) = first.checked_sub(ring.base) else {
            return;
        };
        let retired = ring.release_slots(&self.kept, from, n);
        retired.into_iter().for_each(crate::host::retire);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive `Vec<bool>` oracle mirroring the legacy linear scan for differential proof.
    fn oracle_find_free_run(
        slots: &[bool],
        start: usize,
        len: usize,
        want: usize,
        search: bool,
    ) -> Option<usize> {
        if !search || want == 0 || want > len {
            return None;
        }
        let mut streak = 0;
        for slot in (start..len).chain(0..start).take(len) {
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

    #[test]
    fn slot_ring_scales_cleanly_to_amd_2m_uncapped_view_heap() {
        use super::super::layout::{SINGLES, STAGED, UNCAPPED_VIEWS, title_end};

        // AMD RDNA 2/3/4 uncapped 2M view heap geometry:
        // total = 2,097,152, title_end = 1,703,934, ring_base = 1,703,935,
        // SINGLES = 131,072, STAGED = 262,144, held_slots = 2,097,151.
        let ring_base = title_end(UNCAPPED_VIEWS) + 1;
        let held_slots = (ring_base + SINGLES + STAGED) as usize;
        assert_eq!(ring_base, 1_703_935);
        assert_eq!(held_slots, 2_097_151);

        let ring = SlotRing::new(ring_base, SINGLES, 1);
        assert_eq!(ring.total_free.load(Relaxed), SINGLES - 1);
        {
            let guard0 = ring.stripes[0].taken.lock().unwrap();
            assert!(guard0.is_taken(0), "slot 0 reserved for heap_view");
            assert!(!guard0.is_taken(1));
        }

        let low_slot = ring.claim(16).expect("low run");
        assert!(low_slot > ring_base && low_slot + 16 <= ring_base + SINGLES);
        let high_slot = ring.claim(32).expect("second run");
        assert!(high_slot > ring_base && high_slot + 32 <= ring_base + SINGLES);
        assert_eq!(ring.total_free.load(Relaxed), SINGLES - 1 - 16 - 32);

        let cells: Vec<Mutex<Option<u32>>> = (0..held_slots).map(|_| Mutex::new(None)).collect();
        let staged_tail = held_slots - 1;
        *cells[low_slot as usize].lock().unwrap() = Some(low_slot);
        *cells[high_slot as usize].lock().unwrap() = Some(high_slot);
        *cells[staged_tail].lock().unwrap() = Some(staged_tail as u32);

        let drained_low = ring.release_slots(&cells, low_slot - ring_base, 16);
        assert_eq!(drained_low, vec![low_slot]);

        let drained_high = ring.release_slots(&cells, high_slot - ring_base, 32);
        assert_eq!(drained_high, vec![high_slot]);
        assert_eq!(ring.total_free.load(Relaxed), SINGLES - 1);
        assert_eq!(
            *cells[staged_tail].lock().unwrap(),
            Some(staged_tail as u32)
        );
    }

    #[test]
    fn striped_slot_ring_concurrent_contention_and_spillover_has_no_overlap() {
        use std::sync::{Arc, Barrier};

        const BASE: u32 = 10_000;
        const TOTAL: u32 = 1024;
        const THREADS: usize = 8;
        const ROUNDS: usize = 400;

        let ring = Arc::new(SlotRing::new(BASE, TOTAL, 2));
        // Track live ownership per dynamic slot; a double-claim panics immediately.
        let owners: Arc<Vec<AtomicU32>> = Arc::new((0..TOTAL).map(|_| AtomicU32::new(0)).collect());
        let empty_cells: Arc<Vec<Mutex<Option<u8>>>> = Arc::new(Vec::new());
        let gate = Arc::new(Barrier::new(THREADS));

        std::thread::scope(|s| {
            for tid in 1..=(THREADS as u32) {
                let (ring, owners, cells, gate) = (
                    Arc::clone(&ring),
                    Arc::clone(&owners),
                    Arc::clone(&empty_cells),
                    Arc::clone(&gate),
                );
                s.spawn(move || {
                    gate.wait();
                    let mut held: Vec<(u32, u32)> = Vec::new();
                    for round in 0..ROUNDS {
                        let want = ((round as u32 + tid) % 16) + 1;
                        if let Some(first) = ring.claim(want) {
                            assert!(first >= BASE + 2, "reserved slots must never be handed out");
                            let rel = (first - BASE) as usize;
                            for slot in rel..rel + want as usize {
                                let prev =
                                    owners[slot].swap(tid, std::sync::atomic::Ordering::AcqRel);
                                assert_eq!(prev, 0, "double allocation of slot {slot}");
                            }
                            held.push((first, want));
                        }
                        if held.len() >= 4 {
                            let (first, n) = held.remove(0);
                            let rel = (first - BASE) as usize;
                            for slot in rel..rel + n as usize {
                                let prev =
                                    owners[slot].swap(0, std::sync::atomic::Ordering::AcqRel);
                                assert_eq!(prev, tid, "slot {slot} corrupted before release");
                            }
                            let _ = ring.release_slots(&cells, first - BASE, n);
                        }
                    }
                    for (first, n) in held {
                        let rel = (first - BASE) as usize;
                        for slot in rel..rel + n as usize {
                            let prev = owners[slot].swap(0, std::sync::atomic::Ordering::AcqRel);
                            assert_eq!(prev, tid);
                        }
                        let _ = ring.release_slots(&cells, first - BASE, n);
                    }
                });
            }
        });

        assert_eq!(ring.total_free.load(Relaxed), TOTAL - 2);
        // Verify spillover across all 4 stripes even after arbitrary cursor movement:
        // stripe 0 has 2 reserved slots (254 free -> worst-case cursor split yields
        // floor(15/16) + floor(239/16) = 14 runs of 16), and stripes 1..3 each have
        // 256 free slots (worst-case >= 15 runs each) -> exact range [59, 63], far
        // exceeding any single 256-slot stripe's 16-run capacity.
        let mut drained = Vec::new();
        while let Some(first) = ring.claim(16) {
            drained.push(first);
        }
        assert!(
            drained.len() >= 14 + 15 * 3 && drained.len() <= 15 + 16 * 3,
            "unexpected drained count: {}",
            drained.len()
        );
        for first in drained {
            let _ = ring.release_slots(&empty_cells, first - BASE, 16);
        }
        assert_eq!(ring.total_free.load(Relaxed), TOTAL - 2);

        // On a fresh ring (cursor aligned at 0), stripe 0 has 2 reserved -> 15 runs of 16,
        // and stripes 1..3 yield 16 runs each -> exact 63 runs via cross-stripe spillover.
        let fresh = SlotRing::new(BASE, TOTAL, 2);
        let mut fresh_drained = Vec::new();
        while let Some(first) = fresh.claim(16) {
            fresh_drained.push(first);
        }
        assert_eq!(fresh_drained.len(), 15 + 16 * 3);
    }

    #[test]
    fn tzcnt_bitset_matches_bool_oracle_across_non_aligned_lengths_and_fuzz() {
        let mut lcg = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lcg
        };

        for len in [1usize, 7, 63, 64, 65, 127, 128, 193, 517] {
            let mut oracle = vec![false; len];
            let mut bitset = Taken::new(len, 0);
            for round in 0..200 {
                // Random busy pattern with clustered runs.
                let idx = (next() as usize) % len;
                let span = ((next() as usize) % 24).min(len - idx);
                if round % 3 != 0 {
                    for s in &mut oracle[idx..idx + span] {
                        *s = true;
                    }
                    bitset.mark_taken_range(idx, span);
                } else {
                    for s in &mut oracle[idx..idx + span] {
                        *s = false;
                    }
                    // Free via give_back with empty cells slice to verify bit + L2 maintenance.
                    let m = Mutex::new(bitset);
                    let empty: [Mutex<Option<u8>>; 0] = [];
                    let _ = give_back(&m, &empty, 0, len as u32, idx as u32, span as u32, |_| {});
                    bitset = m.into_inner().unwrap();
                }

                for want in [1usize, 2, 7, 16, 32, 63, 64, 65, 130] {
                    let start = (next() as usize) % len;
                    let got = bitset.find_free_run(start, want, true);
                    let exp = oracle_find_free_run(&oracle, start, len, want, true);
                    assert_eq!(
                        got, exp,
                        "mismatch len={len} start={start} want={want} round={round}"
                    );
                }
            }
            assert_eq!(bitset.to_flags(), oracle);
        }
    }

    #[test]
    fn microbench_tzcnt_bitset_vs_linear_bool_scan() {
        use super::super::layout::SINGLES;
        let len = SINGLES as usize; // 131,072 dynamic slots (1M NVIDIA & 2M AMD)
        let mut oracle = vec![true; len];
        // Fragmented high-occupancy ring: 95% full with free pockets near the tail.
        for pocket in [64_000usize, 96_000, 120_000, 130_000] {
            for s in &mut oracle[pocket..pocket + 32] {
                *s = false;
            }
        }
        let bitset = Taken::from_flags(&oracle);
        const ITERS: usize = 2_000;

        let t0 = std::time::Instant::now();
        let mut acc_oracle = 0usize;
        for i in 0..ITERS {
            let start = (i * 17) % 60_000;
            let want = if i & 1 == 0 { 1 } else { 16 };
            acc_oracle = acc_oracle
                .wrapping_add(oracle_find_free_run(&oracle, start, len, want, true).unwrap_or(0));
        }
        let oracle_ns = t0.elapsed().as_nanos() as f64 / ITERS as f64;

        let t1 = std::time::Instant::now();
        let mut acc_bitset = 0usize;
        for i in 0..ITERS {
            let start = (i * 17) % 60_000;
            let want = if i & 1 == 0 { 1 } else { 16 };
            acc_bitset =
                acc_bitset.wrapping_add(bitset.find_free_run(start, want, true).unwrap_or(0));
        }
        let bitset_ns = t1.elapsed().as_nanos() as f64 / ITERS as f64;

        assert_eq!(acc_oracle, acc_bitset);
        eprintln!(
            "MICROBENCH ring(131072, 95% full): bool_linear={oracle_ns:.1} ns/op vs tzcnt_bitset={bitset_ns:.1} ns/op ({:.1}x faster)",
            oracle_ns / bitset_ns.max(0.1)
        );
    }
}
