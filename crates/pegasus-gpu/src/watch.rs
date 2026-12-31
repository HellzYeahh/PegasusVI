//! Write-watch journal for title memory, the read-only guards over mapped
//! views, and the coordinator that keeps in-place reads and view remaps apart.
//!
//! # Architecture
//! 1. **Write-Watch Journal (`DirtyJournal`):** Tracks dirty 64 KiB Xbox pages
//!    via `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` for write-watched `VirtualAlloc`
//!    heaps. Supports coalesced submission-wide single-pass queries (`ask_once` /
//!    `ask_ahead`) stored in a sorted, disjoint `PageSpanSet` so parallel refresh
//!    threads answer queries lock-shared under an `RwLock` in `O(log K)` time.
//! 2. **Physical-View Guard Table (`GuardTable`):** Because mapped section views
//!    (`pegasus-hle` xmem physical pages) cannot use kernel write-watch, active
//!    64 KiB blocks (and up to `MANY_VIEWS` virtual aliases of the same physical
//!    page) are transitioned to `PAGE_READONLY`. A minimal, allocation-free,
//!    log-free first-chance VEH catches the first write fault, marks the block
//!    and its aliases dirty, and restores `PAGE_READWRITE`.
//! 3. **Remap/Read Interval Coordinator (`RemapArbiter`):** Separates concurrent
//!    in-place reads (`title_memory_reading`) from physical-view remaps
//!    (`title_memory_remapping`) strictly by intersecting byte ranges, paired
//!    with a lightweight VEH gap handler for transient Windows unmap+remap windows.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{
    Condvar, Mutex, MutexGuard, Once, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError,
};
use std::time::Instant;

use crate::vmcalls::{self, VmCall};
#[cfg(feature = "diagnostics")]
use crate::writers;

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
    VirtualQuery,
};

/// Tracked Xbox UMA page granularity (64 KiB).
pub(crate) const PAGE: usize = 64 << 10;
const HOST_PAGE_BYTES: usize = 4096;
const GUARD_BLOCK_BYTES: usize = PAGE;

const WRITE_WATCH_RESET: u32 = 1;
const COALESCE_GAP_PAGES: usize = (8 << 20) / PAGE;
const MAX_BATCH_PAGES: usize = (1 << 30) / PAGE;

/// Upper bound on virtual alias views guarded simultaneously for one physical block.
pub(crate) const MANY_VIEWS: usize = 64;

/// Telemetry counters: `[blocks_with_aliases_guarded, blocks_dirtied_by_view_map, pages_exceeding_many_views]`.
pub(crate) static ALIASES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Telemetry counters: `[guards_wait_us, journal_wait_us, guards_waits_100us, journal_waits_100us]`.
pub(crate) static LOCK_WAITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Telemetry counters: `[remap_calls, remap_wait_us, remap_hold_us]`.
pub(crate) static REMAPS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Telemetry counters for xmem view lifecycle & gap-fault recovery.
pub(crate) static VIEW_CALLS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// Live count of mapped xmem views.
pub(crate) static VIEWS_ALIVE: AtomicU64 = AtomicU64::new(0);

// Process totals. Count an answer only at consumption, never when planning
// a prefetch (multiple candidates may become one kernel call).
static PARTIAL_COPIES: AtomicU64 = AtomicU64::new(0);
static CLEAN_GUARDS: AtomicU64 = AtomicU64::new(0);
static PREFETCH_HITS: AtomicU64 = AtomicU64::new(0);
static BATCH_PROBES: AtomicU64 = AtomicU64::new(0);
static DIRECT_PROBES: AtomicU64 = AtomicU64::new(0);
static GUARD_RECHECKS: AtomicU64 = AtomicU64::new(0);
static FAILED_PROBES: AtomicU64 = AtomicU64::new(0);
static NO_WATCH: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_partial_copy() {
    PARTIAL_COPIES.fetch_add(1, Ordering::Relaxed);
    crate::direct_native::note_watch_query_elided();
    crate::native_book::note_watch_bypassed();
}

pub(crate) fn report_paths() {
    let partial = PARTIAL_COPIES.load(Ordering::Relaxed);
    let clean = CLEAN_GUARDS.load(Ordering::Relaxed);
    let prefetched = PREFETCH_HITS.load(Ordering::Relaxed);
    let batch = BATCH_PROBES.load(Ordering::Relaxed);
    let direct = DIRECT_PROBES.load(Ordering::Relaxed);
    let recheck = GUARD_RECHECKS.load(Ordering::Relaxed);
    let failed = FAILED_PROBES.load(Ordering::Relaxed);
    let unavailable = NO_WATCH.load(Ordering::Relaxed);
    tracing::info!(
        partial,
        clean,
        prefetched,
        batch,
        direct,
        recheck,
        failed,
        unavailable,
        "watch totals: partial={partial} clean={clean} prefetched={prefetched} batch={batch} direct={direct} recheck={recheck} failed={failed} unavailable={unavailable}"
    );
}

static SUBMISSION_WIDE_ACTIVE: AtomicBool = AtomicBool::new(false);
static WRITE_VEH_READY: AtomicBool = AtomicBool::new(false);
static REMAP_BOUNDS: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)];

#[cfg(feature = "diagnostics")]
static SLOW_WATCH_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Sorted, disjoint, non-adjacent half-open page intervals `[lo, hi)`.
#[derive(Default)]
struct PageSpanSet {
    spans: Vec<(usize, usize)>,
}

impl PageSpanSet {
    const fn empty() -> Self {
        Self { spans: Vec::new() }
    }

    #[inline]
    fn forget_all(&mut self) {
        self.spans.clear();
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[inline]
    fn push_raw(&mut self, lo: usize, hi: usize) {
        if lo < hi {
            self.spans.push((lo, hi));
        }
    }

    fn normalize(&mut self) {
        if self.spans.len() <= 1 {
            return;
        }
        self.spans.sort_unstable();
        let mut dst = 0usize;
        for src in 1..self.spans.len() {
            let (lo, hi) = self.spans[src];
            if lo <= self.spans[dst].1 {
                self.spans[dst].1 = self.spans[dst].1.max(hi);
            } else {
                dst += 1;
                self.spans[dst] = (lo, hi);
            }
        }
        self.spans.truncate(dst + 1);
    }

    fn insert_merged(&mut self, mut lo: usize, mut hi: usize) {
        if lo >= hi {
            return;
        }
        let first_touch = self.spans.partition_point(|&(_, end)| end < lo);
        let mut stop = first_touch;
        while stop < self.spans.len() && self.spans[stop].0 <= hi {
            lo = lo.min(self.spans[stop].0);
            hi = hi.max(self.spans[stop].1);
            stop += 1;
        }
        if first_touch == stop {
            self.spans.insert(first_touch, (lo, hi));
        } else {
            self.spans[first_touch] = (lo, hi);
            if stop > first_touch + 1 {
                self.spans.drain(first_touch + 1..stop);
            }
        }
    }

    /// First uncovered half-open run, querying the merged set afresh
    /// after each successful insert so overlapping snapshots aren't reset.
    fn next_gap(&self, mut lo: usize, hi: usize) -> Option<PageRun> {
        let i = self.spans.partition_point(|&(_, end)| end <= lo);
        for &(start, end) in &self.spans[i..] {
            if lo >= hi || start > lo {
                return (lo < hi).then_some((lo, hi.min(start)));
            }
            lo = end;
        }
        (lo < hi).then_some((lo, hi))
    }

    #[inline]
    fn covers(&self, lo: usize, hi: usize) -> bool {
        let idx = self.spans.partition_point(|&(start, _)| start <= lo);
        idx > 0 && lo <= hi && hi <= self.spans[idx - 1].1
    }
}

struct DirtyJournal {
    epoch: u64,
    page_epochs: BTreeMap<usize, u64>,
    kernel_scratch: Vec<usize>,
    prefetched: PageSpanSet,
    prefetch_epoch: u64,
    submission_locked: bool,
}

static JOURNAL: RwLock<DirtyJournal> = RwLock::new(DirtyJournal {
    epoch: 0,
    page_epochs: BTreeMap::new(),
    kernel_scratch: Vec::new(),
    prefetched: PageSpanSet::empty(),
    prefetch_epoch: 0,
    submission_locked: false,
});

const RADIX_LEAF_BITS: u32 = 12; // 4,096 pages (256 MiB) per leaf = 64 x u64 words (512 B)
const RADIX_MID_BITS: u32 = 10; // 1,024 leaves (256 GiB) per mid
const RADIX_TOP_BITS: u32 = 10; // 1,024 mids (256 TiB = full 48-bit x86-64 VA space)
const RADIX_LEAF_WORDS: usize = 1 << (RADIX_LEAF_BITS - 6); // 64
const RADIX_MID_LEN: usize = 1 << RADIX_MID_BITS; // 1024
const RADIX_TOP_LEN: usize = 1 << RADIX_TOP_BITS; // 1024
#[cfg(test)]
const RADIX_LEAF_SPAN: usize = 1 << RADIX_LEAF_BITS; // 4096
const RADIX_CAP: usize = 1usize << (RADIX_LEAF_BITS + RADIX_MID_BITS + RADIX_TOP_BITS); // 2^32 pages = 256 TiB

struct RadixLeaf {
    words: [u64; RADIX_LEAF_WORDS],
}

impl RadixLeaf {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            words: [0u64; RADIX_LEAF_WORDS],
        })
    }
}

struct RadixMid {
    leaves: Box<[Option<Box<RadixLeaf>>; RADIX_MID_LEN]>,
}

impl RadixMid {
    fn new_boxed() -> Box<Self> {
        let vec: Vec<Option<Box<RadixLeaf>>> = (0..RADIX_MID_LEN).map(|_| None).collect();
        let leaves = vec
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("radix mid length matches");
        Box::new(Self { leaves })
    }
}

/// 3-level 64 KiB page radix bitset covering the entire 48-bit user VA space (`2^32` 64 KiB
/// pages = 256 TiB) in `O(1)` lookup and 64-pages-per-word range scans, with zero heap
/// allocations on `contains`, `remove`, `remove_range`, `first_gap`, and full-range checks.
///
/// Pages `>= 2^32` (only reachable in synthetic `usize::MAX` tests) fall back to `overflow`.
struct PageBits {
    top: Option<Box<[Option<Box<RadixMid>>; RADIX_TOP_LEN]>>,
    overflow: BTreeSet<usize>,
    len: usize,
}

impl PageBits {
    const fn empty() -> Self {
        Self {
            top: None,
            overflow: BTreeSet::new(),
            len: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn split(page: usize) -> (usize, usize, usize, u64) {
        let top_i = (page >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) & (RADIX_TOP_LEN - 1);
        let mid_i = (page >> RADIX_LEAF_BITS) & (RADIX_MID_LEN - 1);
        let word_i = (page >> 6) & (RADIX_LEAF_WORDS - 1);
        let bit = 1u64 << (page & 63);
        (top_i, mid_i, word_i, bit)
    }

    #[inline]
    fn contains(&self, page: &usize) -> bool {
        let p = *page;
        if p >= RADIX_CAP {
            return self.overflow.contains(&p);
        }
        let Some(top) = self.top.as_ref() else {
            return false;
        };
        let (top_i, mid_i, word_i, bit) = Self::split(p);
        let Some(mid) = top[top_i].as_ref() else {
            return false;
        };
        let Some(leaf) = mid.leaves[mid_i].as_ref() else {
            return false;
        };
        (leaf.words[word_i] & bit) != 0
    }

    #[inline]
    fn word_mut(&mut self, top_i: usize, mid_i: usize, word_i: usize) -> &mut u64 {
        let top = self.top.get_or_insert_with(|| {
            let vec: Vec<Option<Box<RadixMid>>> = (0..RADIX_TOP_LEN).map(|_| None).collect();
            vec.into_boxed_slice()
                .try_into()
                .ok()
                .expect("radix top length matches")
        });
        let mid = top[top_i].get_or_insert_with(RadixMid::new_boxed);
        let leaf = mid.leaves[mid_i].get_or_insert_with(RadixLeaf::new_boxed);
        &mut leaf.words[word_i]
    }

    fn insert(&mut self, page: usize) -> bool {
        if page >= RADIX_CAP {
            let added = self.overflow.insert(page);
            self.len += usize::from(added);
            return added;
        }
        let (top_i, mid_i, word_i, bit) = Self::split(page);
        let w = self.word_mut(top_i, mid_i, word_i);
        if (*w & bit) != 0 {
            return false;
        }
        *w |= bit;
        self.len += 1;
        true
    }

    #[inline]
    fn remove(&mut self, page: &usize) -> bool {
        let p = *page;
        if p >= RADIX_CAP {
            let removed = self.overflow.remove(&p);
            self.len -= usize::from(removed);
            return removed;
        }
        let Some(top) = self.top.as_mut() else {
            return false;
        };
        let (top_i, mid_i, word_i, bit) = Self::split(p);
        let Some(mid) = top[top_i].as_mut() else {
            return false;
        };
        let Some(leaf) = mid.leaves[mid_i].as_mut() else {
            return false;
        };
        let w = &mut leaf.words[word_i];
        if (*w & bit) == 0 {
            return false;
        }
        *w &= !bit;
        self.len -= 1;
        true
    }

    fn insert_range(&mut self, mut cur: usize, hi: usize) {
        if cur >= hi {
            return;
        }
        let radix_hi = hi.min(RADIX_CAP);
        while cur < radix_hi {
            let (top_i, mid_i, word_i, _) = Self::split(cur);
            let bit_lo = cur & 63;
            let word_end = (cur - bit_lo) + 64;
            let bit_hi = radix_hi.min(word_end) - (cur - bit_lo);
            let mask = if bit_hi == 64 {
                u64::MAX << bit_lo
            } else {
                ((1u64 << bit_hi) - 1) & (u64::MAX << bit_lo)
            };
            let w = self.word_mut(top_i, mid_i, word_i);
            let newly_set = (mask & !*w).count_ones() as usize;
            *w |= mask;
            self.len += newly_set;
            cur = radix_hi.min(word_end);
        }
        while cur < hi {
            self.insert(cur);
            cur += 1;
        }
    }

    #[cfg(test)]
    fn extend(&mut self, iter: impl IntoIterator<Item = usize>) {
        for p in iter {
            self.insert(p);
        }
    }

    fn remove_range(&mut self, mut cur: usize, hi: usize) {
        if self.len == 0 || cur >= hi {
            return;
        }
        let radix_hi = hi.min(RADIX_CAP);
        if let Some(top) = self.top.as_mut() {
            while cur < radix_hi {
                let top_i = (cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) & (RADIX_TOP_LEN - 1);
                let Some(mid) = top[top_i].as_mut() else {
                    let next_top = ((cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) + 1)
                        << (RADIX_LEAF_BITS + RADIX_MID_BITS);
                    cur = next_top.min(radix_hi);
                    continue;
                };
                let mid_i = (cur >> RADIX_LEAF_BITS) & (RADIX_MID_LEN - 1);
                let Some(leaf) = mid.leaves[mid_i].as_mut() else {
                    let next_leaf = ((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS;
                    cur = next_leaf.min(radix_hi);
                    continue;
                };
                let leaf_end = (((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS).min(radix_hi);
                while cur < leaf_end {
                    let word_i = (cur >> 6) & (RADIX_LEAF_WORDS - 1);
                    let bit_lo = cur & 63;
                    let word_end = (cur - bit_lo) + 64;
                    let bit_hi = leaf_end.min(word_end) - (cur - bit_lo);
                    let mask = if bit_hi == 64 {
                        u64::MAX << bit_lo
                    } else {
                        ((1u64 << bit_hi) - 1) & (u64::MAX << bit_lo)
                    };
                    let w = &mut leaf.words[word_i];
                    let cleared = (*w & mask).count_ones() as usize;
                    *w &= !mask;
                    self.len -= cleared;
                    cur = leaf_end.min(word_end);
                }
            }
        }
        if !self.overflow.is_empty() && hi > RADIX_CAP {
            let ov_lo = cur.max(RADIX_CAP);
            let doomed: Vec<usize> = self.overflow.range(ov_lo..hi).copied().collect();
            for p in doomed {
                if self.overflow.remove(&p) {
                    self.len -= 1;
                }
            }
        }
    }

    fn collect_range(&self, mut cur: usize, hi: usize, out: &mut Vec<usize>) {
        if self.len == 0 || cur >= hi {
            return;
        }
        let radix_hi = hi.min(RADIX_CAP);
        if let Some(top) = self.top.as_ref() {
            while cur < radix_hi {
                let top_i = (cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) & (RADIX_TOP_LEN - 1);
                let Some(mid) = top[top_i].as_ref() else {
                    let next_top = ((cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) + 1)
                        << (RADIX_LEAF_BITS + RADIX_MID_BITS);
                    cur = next_top.min(radix_hi);
                    continue;
                };
                let mid_i = (cur >> RADIX_LEAF_BITS) & (RADIX_MID_LEN - 1);
                let Some(leaf) = mid.leaves[mid_i].as_ref() else {
                    let next_leaf = ((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS;
                    cur = next_leaf.min(radix_hi);
                    continue;
                };
                let leaf_end = (((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS).min(radix_hi);
                while cur < leaf_end {
                    let word_base = cur & !63;
                    let word_i = (cur >> 6) & (RADIX_LEAF_WORDS - 1);
                    let bit_lo = cur & 63;
                    let word_end = word_base + 64;
                    let bit_hi = leaf_end.min(word_end) - word_base;
                    let mask = if bit_hi == 64 {
                        u64::MAX << bit_lo
                    } else {
                        ((1u64 << bit_hi) - 1) & (u64::MAX << bit_lo)
                    };
                    let mut bits = leaf.words[word_i] & mask;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        out.push(word_base + tz);
                        bits &= bits - 1;
                    }
                    cur = leaf_end.min(word_end);
                }
            }
        }
        if !self.overflow.is_empty() && hi > RADIX_CAP {
            out.extend(self.overflow.range(cur.max(RADIX_CAP)..hi).copied());
        }
    }

    fn first_gap(&self, mut cur: usize, hi: usize) -> usize {
        if cur >= hi {
            return hi;
        }
        let radix_hi = hi.min(RADIX_CAP);
        if cur < radix_hi {
            let Some(top) = self.top.as_ref() else {
                return cur;
            };
            while cur < radix_hi {
                let top_i = (cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) & (RADIX_TOP_LEN - 1);
                let Some(mid) = top[top_i].as_ref() else {
                    return cur;
                };
                let mid_i = (cur >> RADIX_LEAF_BITS) & (RADIX_MID_LEN - 1);
                let Some(leaf) = mid.leaves[mid_i].as_ref() else {
                    return cur;
                };
                let leaf_end = (((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS).min(radix_hi);
                while cur < leaf_end {
                    let word_base = cur & !63;
                    let word_i = (cur >> 6) & (RADIX_LEAF_WORDS - 1);
                    let bit_lo = cur & 63;
                    let word_end = word_base + 64;
                    let limit = leaf_end.min(word_end);
                    let shifted = leaf.words[word_i] >> bit_lo;
                    let ones = shifted.trailing_ones() as usize;
                    if cur + ones < limit {
                        return cur + ones;
                    }
                    cur = limit;
                }
            }
        }
        if cur < hi {
            let mut expect = cur;
            for &blk in self.overflow.range(cur..hi) {
                if blk != expect {
                    break;
                }
                expect += 1;
            }
            return expect;
        }
        hi
    }

    fn extract_missing_runs(&self, mut cur: usize, hi: usize) -> Vec<(usize, usize)> {
        let mut missing: Vec<(usize, usize)> = Vec::new();
        if cur >= hi {
            return missing;
        }
        let push_run = |out: &mut Vec<(usize, usize)>, run_lo: usize, run_hi: usize| {
            if run_lo >= run_hi {
                return;
            }
            if let Some(last) = out.last_mut()
                && last.1 == run_lo
            {
                last.1 = run_hi;
            } else {
                out.push((run_lo, run_hi));
            }
        };
        let radix_hi = hi.min(RADIX_CAP);
        if cur < radix_hi {
            let Some(top) = self.top.as_ref() else {
                push_run(&mut missing, cur, radix_hi);
                cur = radix_hi;
                if cur < hi {
                    let mut expect = cur;
                    for &blk in self.overflow.range(cur..hi) {
                        if blk > expect {
                            push_run(&mut missing, expect, blk);
                        }
                        expect = blk + 1;
                    }
                    if expect < hi {
                        push_run(&mut missing, expect, hi);
                    }
                }
                return missing;
            };
            while cur < radix_hi {
                let top_i = (cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) & (RADIX_TOP_LEN - 1);
                let Some(mid) = top[top_i].as_ref() else {
                    let next_top = (((cur >> (RADIX_LEAF_BITS + RADIX_MID_BITS)) + 1)
                        << (RADIX_LEAF_BITS + RADIX_MID_BITS))
                        .min(radix_hi);
                    push_run(&mut missing, cur, next_top);
                    cur = next_top;
                    continue;
                };
                let mid_i = (cur >> RADIX_LEAF_BITS) & (RADIX_MID_LEN - 1);
                let Some(leaf) = mid.leaves[mid_i].as_ref() else {
                    let next_leaf =
                        (((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS).min(radix_hi);
                    push_run(&mut missing, cur, next_leaf);
                    cur = next_leaf;
                    continue;
                };
                let leaf_end = (((cur >> RADIX_LEAF_BITS) + 1) << RADIX_LEAF_BITS).min(radix_hi);
                while cur < leaf_end {
                    let word_base = cur & !63;
                    let word_i = (cur >> 6) & (RADIX_LEAF_WORDS - 1);
                    let word = leaf.words[word_i];
                    let word_end = (word_base + 64).min(leaf_end);
                    if word == u64::MAX {
                        cur = word_end;
                        continue;
                    }
                    if word == 0 {
                        push_run(&mut missing, cur, word_end);
                        cur = word_end;
                        continue;
                    }
                    let mut pos = cur;
                    while pos < word_end {
                        let bit_off = pos - word_base;
                        let rem = word_end - pos;
                        let shifted = word >> bit_off;
                        let present_run = (shifted.trailing_ones() as usize).min(rem);
                        pos += present_run;
                        if pos >= word_end {
                            break;
                        }
                        let bit_off2 = pos - word_base;
                        let rem2 = word_end - pos;
                        let shifted2 = word >> bit_off2;
                        let gap_run = (shifted2.trailing_zeros() as usize).min(rem2);
                        push_run(&mut missing, pos, pos + gap_run);
                        pos += gap_run;
                    }
                    cur = word_end;
                }
            }
        }
        if cur < hi {
            let mut expect = cur;
            for &blk in self.overflow.range(cur..hi) {
                if blk > expect {
                    push_run(&mut missing, expect, blk);
                }
                expect = blk + 1;
            }
            if expect < hi {
                push_run(&mut missing, expect, hi);
            }
        }
        missing
    }
}

struct GuardTable {
    guarded: PageBits,
    clean: PageBits,
    uncommitted: PageBits,
    known_views: PageBits,
    alias_to_owners: BTreeMap<usize, BTreeSet<usize>>,
    owner_to_aliases: BTreeMap<usize, BTreeSet<usize>>,
}

impl GuardTable {
    const fn empty() -> Self {
        Self {
            guarded: PageBits::empty(),
            clean: PageBits::empty(),
            uncommitted: PageBits::empty(),
            known_views: PageBits::empty(),
            alias_to_owners: BTreeMap::new(),
            owner_to_aliases: BTreeMap::new(),
        }
    }

    #[inline]
    fn is_tracked_view(&self, block: usize) -> bool {
        self.known_views.contains(&block)
            || self.guarded.contains(&block)
            || self.uncommitted.contains(&block)
    }
}

static GUARD_TABLE: Mutex<GuardTable> = Mutex::new(GuardTable::empty());

// Test only the calling thread. Other tests may use the same journal concurrently.
#[cfg(test)]
thread_local! {
    pub(crate) static EXPECT_NO_WATCH_LOCKS: Cell<bool> = const { Cell::new(false) };
}

fn acquire_guards() -> MutexGuard<'static, GuardTable> {
    #[cfg(test)]
    assert!(!EXPECT_NO_WATCH_LOCKS.get(), "unexpected guard lock");
    let guard = match GUARD_TABLE.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let t0 = Instant::now();
            let _stall = crate::stall::doing(crate::stall::Doing::GuardsLock, 0);
            let g = GUARD_TABLE.lock().unwrap_or_else(|p| p.into_inner());
            let waited_us = t0.elapsed().as_micros() as u64;
            LOCK_WAITS[0].fetch_add(waited_us, Ordering::Relaxed);
            if waited_us >= 100 {
                LOCK_WAITS[2].fetch_add(1, Ordering::Relaxed);
            }
            g
        }
    };
    crate::stall::took(0);
    guard
}

fn acquire_journal_read() -> RwLockReadGuard<'static, DirtyJournal> {
    let lock_guard = match JOURNAL.try_read() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(err)) => err.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let started = Instant::now();
            let _stall = crate::stall::doing(crate::stall::Doing::JournalLock, 0);
            let guard = JOURNAL.read().unwrap_or_else(|err| err.into_inner());
            let waited_us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[1].fetch_add(waited_us, Ordering::Relaxed);
            if waited_us >= 100 {
                LOCK_WAITS[3].fetch_add(1, Ordering::Relaxed);
            }
            guard
        }
    };
    crate::stall::took(1);
    lock_guard
}

fn acquire_journal_write() -> RwLockWriteGuard<'static, DirtyJournal> {
    #[cfg(test)]
    assert!(
        !EXPECT_NO_WATCH_LOCKS.get(),
        "unexpected journal write lock"
    );
    let lock_guard = match JOURNAL.try_write() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(err)) => err.into_inner(),
        Err(TryLockError::WouldBlock) => {
            let started = Instant::now();
            let _stall = crate::stall::doing(crate::stall::Doing::JournalLock, 0);
            let guard = JOURNAL.write().unwrap_or_else(|err| err.into_inner());
            let waited_us = started.elapsed().as_micros() as u64;
            LOCK_WAITS[1].fetch_add(waited_us, Ordering::Relaxed);
            if waited_us >= 100 {
                LOCK_WAITS[3].fetch_add(1, Ordering::Relaxed);
            }
            guard
        }
    };
    crate::stall::took(1);
    lock_guard
}

#[cfg(feature = "diagnostics")]
fn note_slow_watch(us: u64) {
    if us >= 1000 {
        SLOW_WATCH_STATS[0].fetch_add(1, Ordering::Relaxed);
        SLOW_WATCH_STATS[1].fetch_add(us, Ordering::Relaxed);
    }
    SLOW_WATCH_STATS[2].fetch_max(us, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    std::array::from_fn(|i| SLOW_WATCH_STATS[i].swap(0, Ordering::Relaxed))
}

/// Returns `true` while a submission-wide `ask_once` prefetch snapshot is active.
pub(crate) fn snapshot_active() -> bool {
    SUBMISSION_WIDE_ACTIVE.load(Ordering::Acquire)
}

fn query_kernel_write_watch(j: &mut DirtyJournal, lo_page: usize, hi_page: usize) -> bool {
    let _zone = pegasus_tracy::zone!("watch: GetWriteWatch batch");
    let mut entry_cap = (hi_page - lo_page) * (PAGE / HOST_PAGE_BYTES);
    if j.kernel_scratch.len() < entry_cap {
        j.kernel_scratch.resize(entry_cap, 0);
    }
    let mut gran = 0u32;
    #[cfg(feature = "diagnostics")]
    let t0 = Instant::now();

    BATCH_PROBES.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `j.kernel_scratch` holds at least `entry_cap` pointer-sized entries.
    let status = vmcalls::timed(
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_RESET,
                (lo_page * PAGE) as *const _,
                (hi_page - lo_page) * PAGE,
                j.kernel_scratch.as_mut_ptr().cast(),
                &mut entry_cap,
                &mut gran,
            )
        },
        |&rc| {
            if rc == 0 {
                VmCall::WriteWatch
            } else {
                VmCall::WatchFailed
            }
        },
    );
    let failed = status != 0;
    #[cfg(feature = "diagnostics")]
    calls::note(0, lo_page, hi_page, failed);
    if failed {
        FAILED_PROBES.fetch_add(1, Ordering::Relaxed);
        return false;
    }

    #[cfg(feature = "diagnostics")]
    {
        let us = t0.elapsed().as_micros() as u64;
        crate::copystat::add(crate::copystat::C::Watches, 1);
        crate::copystat::add(crate::copystat::C::WatchUs, us);
        note_slow_watch(us);
    }

    let stamp = j.prefetch_epoch;
    let mut prev_pg = usize::MAX;
    for &va in &j.kernel_scratch[..entry_cap] {
        let pg = va / PAGE;
        if pg != prev_pg {
            prev_pg = pg;
            j.page_epochs.insert(pg, stamp);
        }
    }
    true
}

fn query_clustered_slice(j: &mut DirtyJournal, slice: &[(usize, usize)]) {
    if slice.len() < 2 {
        return;
    }
    let lo = slice[0].0;
    let hi = slice.iter().map(|&(_, end)| end).max().unwrap_or(lo);
    if query_kernel_write_watch(j, lo, hi) {
        j.prefetched.push_raw(lo, hi);
        return;
    }
    let mid = slice.len() / 2;
    query_clustered_slice(j, &slice[..mid]);
    query_clustered_slice(j, &slice[mid..]);
}

/// Coalesces and prefetches write-watch dirty bits for `ranges` before parallel refresh.
/// Returns true if a local batch must retire its coverage after the refresh.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) -> bool {
    if ranges.is_empty() || snapshot_active() {
        return false;
    }
    let _zone = pegasus_tracy::zone!("watch: ask_ahead");
    let mut page_spans = Vec::new();
    let mut clipped = Vec::new();
    for &(lo, hi) in ranges {
        if lo < hi {
            clipped.clear();
            let was_clipped =
                crate::direct_native::clip_watch_ask_span(lo, hi, false, &mut clipped);
            if was_clipped && clipped.is_empty() {
                vmcalls::watch_call_spared();
                continue;
            }
            for &(sub_lo, sub_hi) in &clipped {
                page_spans.push((sub_lo / PAGE, sub_hi.div_ceil(PAGE)));
            }
        }
    }
    if page_spans.len() < 2 {
        return false;
    }
    let before = page_spans.len();
    {
        let guards = acquire_guards();
        page_spans.retain(|&(lo, _)| !guards.is_tracked_view(lo));
    }
    for _ in page_spans.len()..before {
        vmcalls::watch_call_spared();
    }
    if page_spans.len() < 2 {
        return false;
    }
    page_spans.sort_unstable();

    let mut journal = acquire_journal_write();
    if journal.submission_locked {
        return false;
    }
    journal.epoch += 1;
    journal.prefetch_epoch = journal.epoch;
    journal.prefetched.forget_all();

    let mut idx = 0usize;
    while idx < page_spans.len() {
        let cluster_lo = page_spans[idx].0;
        let mut cluster_hi = page_spans[idx].1;
        let mut end_idx = idx + 1;
        while end_idx < page_spans.len() {
            let (cand_lo, cand_hi) = page_spans[end_idx];
            if cand_lo > cluster_hi + COALESCE_GAP_PAGES {
                break;
            }
            let merged_hi = cluster_hi.max(cand_hi);
            if merged_hi - cluster_lo > MAX_BATCH_PAGES {
                break;
            }
            cluster_hi = merged_hi;
            end_idx += 1;
        }
        query_clustered_slice(&mut journal, &page_spans[idx..end_idx]);
        idx = end_idx;
    }

    #[cfg(feature = "diagnostics")]
    calls::covering(&journal.prefetched.spans, ranges);
    journal.prefetched.normalize();
    !journal.prefetched.is_empty()
}

/// Clears a non-submission-locked `ask_ahead` batch once refreshes finish.
pub(crate) fn ask_ahead_done() {
    if snapshot_active() {
        return;
    }
    let mut journal = acquire_journal_write();
    if !journal.submission_locked {
        journal.prefetched.forget_all();
    }
}

/// Half-open run of 64 KiB page numbers.
type PageRun = (usize, usize);

fn prefetch_remaining_uncovered(
    spans: &mut PageSpanSet,
    byte_ranges: &[(usize, usize)],
    mut skip_view: impl FnMut(usize) -> bool,
    mut query_span: impl FnMut(usize, usize) -> bool,
) -> Vec<PageRun> {
    let mut queried = Vec::new();
    let mut clipped = Vec::new();
    for &(lo_byte, hi_byte) in byte_ranges {
        if lo_byte >= hi_byte || spans.covers(lo_byte / PAGE, hi_byte.div_ceil(PAGE)) {
            continue;
        }
        clipped.clear();
        let was_clipped =
            crate::direct_native::clip_watch_ask_span(lo_byte, hi_byte, false, &mut clipped);
        if was_clipped && clipped.is_empty() {
            vmcalls::watch_call_spared();
            continue;
        }
        for &(sub_lo, sub_hi) in &clipped {
            let mut cursor = sub_lo / PAGE;
            let end = sub_hi.div_ceil(PAGE);
            while let Some((lo_pg, hi_pg)) = spans.next_gap(cursor, end) {
                cursor = hi_pg;
                if !skip_view(lo_pg) && query_span(lo_pg, hi_pg) {
                    queried.push((lo_pg, hi_pg));
                    spans.insert_merged(lo_pg, hi_pg);
                }
            }
        }
    }
    queried
}

/// Captures a single submission-wide write-watch snapshot covering all write-watched
/// `ranges` so multi-group flushes avoid repeated `GetWriteWatch` syscalls.
pub(crate) fn ask_once(byte_ranges: &[(usize, usize)]) {
    let _zone = pegasus_tracy::zone!("watch: ask_once");
    // The previous snapshot still expires when its replacement is empty.
    ask_once_end();
    if byte_ranges.is_empty() {
        return;
    }
    ask_ahead(byte_ranges);

    let mut journal = acquire_journal_write();
    if journal.prefetched.is_empty() {
        journal.epoch += 1;
        journal.prefetch_epoch = journal.epoch;
    }
    let mut prefetched = std::mem::take(&mut journal.prefetched);
    let newly_queried = prefetch_remaining_uncovered(
        &mut prefetched,
        byte_ranges,
        |lo_pg| {
            if acquire_guards().is_tracked_view(lo_pg) {
                vmcalls::watch_call_spared();
                true
            } else {
                false
            }
        },
        |lo_pg, hi_pg| query_kernel_write_watch(&mut journal, lo_pg, hi_pg),
    );
    journal.prefetched = prefetched;

    #[cfg(feature = "diagnostics")]
    if !newly_queried.is_empty() {
        calls::covering(&newly_queried, byte_ranges);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = newly_queried;

    let active = !journal.prefetched.is_empty();
    journal.submission_locked = active;
    SUBMISSION_WIDE_ACTIVE.store(active, Ordering::Release);
}

/// Ends an active submission-wide `ask_once` snapshot.
pub(crate) fn ask_once_end() {
    if !snapshot_active() {
        return;
    }
    let mut journal = acquire_journal_write();
    if journal.submission_locked {
        journal.submission_locked = false;
        SUBMISSION_WIDE_ACTIVE.store(false, Ordering::Release);
        journal.prefetched.forget_all();
    }
}

/// Marks `[at, at + len)` dirty inside the active submission-wide journal after a
/// layer-performed CPU write into title memory.
pub(crate) fn wrote(base: usize, size: usize) {
    if !snapshot_active() || size == 0 {
        return;
    }
    let mut journal = acquire_journal_write();
    if !journal.submission_locked {
        return;
    }
    journal.epoch += 1;
    let stamp = journal.epoch;
    journal.prefetch_epoch = stamp;
    let lo_pg = base / PAGE;
    let hi_pg = base.saturating_add(size).div_ceil(PAGE);
    for pg in lo_pg..hi_pg {
        journal.page_epochs.insert(pg, stamp);
    }
}

/// Reads dirty page stamps for `[from, to)` into `out` (ascending by page)
/// without issuing any syscall if an active `ask_ahead` / `ask_once` snapshot
/// already covers it.
pub(crate) fn asked_into(from: usize, to: usize, out: &mut Vec<(usize, u64)>) -> Option<u64> {
    cached_into(from, to, out, false)
}

// The submission's in-flight check needs a snapshot. A refresh can also
// consume current guarded stamps, but must recheck coverage on every call.
fn cached_into(
    from: usize,
    to: usize,
    out: &mut Vec<(usize, u64)>,
    allow_guards: bool,
) -> Option<u64> {
    out.clear();
    let lo_pg = from / PAGE;
    let hi_pg = to.div_ceil(PAGE);
    let journal = acquire_journal_read();
    let epoch = if journal.prefetched.covers(lo_pg, hi_pg) {
        if allow_guards {
            PREFETCH_HITS.fetch_add(1, Ordering::Relaxed);
        }
        journal.prefetch_epoch
    } else {
        if !allow_guards
            || lo_pg >= hi_pg
            || !crate::direct_native::watch_diet_active()
            || !WRITE_VEH_READY.load(Ordering::Acquire)
        {
            return None;
        }
        // Same lock order as guard_view_range. An alias map can clear
        // clean without opening the owner. A known view alone proves nothing.
        let table = acquire_guards();
        if table.clean.first_gap(lo_pg, hi_pg) != hi_pg
            || table.guarded.first_gap(lo_pg, hi_pg) != hi_pg
        {
            return None;
        }
        drop(table);
        CLEAN_GUARDS.fetch_add(1, Ordering::Relaxed);
        vmcalls::watch_call_spared();
        crate::native_book::note_watch_bypassed();
        journal.epoch
    };
    // Another mirror may have rearmed a page after a write. Even a clean
    // guard must return the last write stamp to every lagging mirror.
    out.extend(
        journal
            .page_epochs
            .range(lo_pg..hi_pg)
            .map(|(&pg, &ep)| (pg, ep)),
    );
    Some(epoch)
}

/// Reads dirty page stamps for `[start, end)` from the journal without issuing any syscall
/// if an active `ask_ahead` / `ask_once` snapshot already covers it.
#[allow(dead_code)]
pub(crate) fn asked(from: usize, to: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut dirty = Vec::new();
    let epoch = asked_into(from, to, &mut dirty)?;
    Some((epoch, dirty))
}

/// Queries dirty 64 KiB pages within `[from, to)` into `out` (ascending by page)
/// via prefetched journal, kernel `GetWriteWatch`, or read-only physical-view
/// page guards.
pub(crate) fn writes_into(from: usize, to: usize, out: &mut Vec<(usize, u64)>) -> Option<u64> {
    writes_into_counted(from, to, out, crate::direct_native::note_watch_query_elided)
}

fn writes_into_counted(
    from: usize,
    to: usize,
    out: &mut Vec<(usize, u64)>,
    note_elision: impl FnOnce(),
) -> Option<u64> {
    let _zone = pegasus_tracy::zone_fine!("watch: writes");
    out.clear();
    if crate::direct_native::watch_exempt(from, to) {
        vmcalls::watch_call_spared();
        note_elision();
        crate::native_book::note_watch_bypassed();
        return Some(acquire_journal_read().epoch);
    }
    let lo_pg = from / PAGE;
    let hi_pg = to.div_ceil(PAGE);

    if let Some(epoch) = cached_into(from, to, out, true) {
        note_elision();
        return Some(epoch);
    }

    let mut journal = acquire_journal_write();
    if journal.prefetched.covers(lo_pg, hi_pg) {
        PREFETCH_HITS.fetch_add(1, Ordering::Relaxed);
        note_elision();
        out.extend(
            journal
                .page_epochs
                .range(lo_pg..hi_pg)
                .map(|(&pg, &ep)| (pg, ep)),
        );
        return Some(journal.prefetch_epoch);
    }

    let mut entry_cap = (hi_pg - lo_pg) * (PAGE / HOST_PAGE_BYTES);
    if journal.kernel_scratch.len() < entry_cap {
        journal.kernel_scratch.resize(entry_cap, 0);
    }
    let mut gran = 0u32;
    #[cfg(feature = "diagnostics")]
    let t0 = Instant::now();

    let already_view = acquire_guards().is_tracked_view(lo_pg);
    if already_view {
        GUARD_RECHECKS.fetch_add(1, Ordering::Relaxed);
        vmcalls::watch_call_spared();
    } else {
        DIRECT_PROBES.fetch_add(1, Ordering::Relaxed);
    }

    // GetWriteWatch returns zero on success; a known view is never asked.
    let watch_failed = already_view || {
        let status = vmcalls::timed(
            || unsafe {
                GetWriteWatch(
                    WRITE_WATCH_RESET,
                    (lo_pg * PAGE) as *const _,
                    (hi_pg - lo_pg) * PAGE,
                    journal.kernel_scratch.as_mut_ptr().cast(),
                    &mut entry_cap,
                    &mut gran,
                )
            },
            |&rc| {
                if rc == 0 {
                    VmCall::WriteWatch
                } else {
                    VmCall::WatchFailed
                }
            },
        );
        status != 0
    };

    #[cfg(feature = "diagnostics")]
    if !already_view {
        calls::note(1, lo_pg, hi_pg, watch_failed);
        calls::covered(lo_pg, hi_pg, from, to);
    }

    let view_dirty_pages = if watch_failed {
        if !already_view {
            FAILED_PROBES.fetch_add(1, Ordering::Relaxed);
        }
        entry_cap = 0;
        #[cfg(feature = "diagnostics")]
        let guard_t0 = Instant::now();
        let pages = guard_view_range(lo_pg * PAGE, hi_pg * PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::GuardUs,
            guard_t0.elapsed().as_micros() as u64,
        );
        pages.or_else(|| {
            NO_WATCH.fetch_add(1, Ordering::Relaxed);
            None
        })?
    } else {
        Vec::new()
    };

    #[cfg(feature = "diagnostics")]
    {
        let us = t0.elapsed().as_micros() as u64;
        crate::copystat::add(crate::copystat::C::Watches, 1);
        crate::copystat::add(crate::copystat::C::WatchUs, us);
        note_slow_watch(us);
    }

    journal.epoch += 1;
    let stamp = journal.epoch;
    let mut prev_pg = usize::MAX;
    let j = &mut *journal;
    for &va in &j.kernel_scratch[..entry_cap] {
        let pg = va / PAGE;
        if pg != prev_pg {
            prev_pg = pg;
            j.page_epochs.insert(pg, stamp);
        }
    }
    for pg in view_dirty_pages {
        journal.page_epochs.insert(pg, stamp);
    }

    out.extend(
        journal
            .page_epochs
            .range(lo_pg..hi_pg)
            .map(|(&pg, &ep)| (pg, ep)),
    );
    Some(stamp)
}

/// Queries dirty 64 KiB pages within `[start, end)` via prefetched journal, kernel
/// `GetWriteWatch`, or read-only physical-view page guards.
pub(crate) fn writes(from: usize, to: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut dirty = Vec::new();
    let stamp = writes_into(from, to, &mut dirty)?;
    Some((stamp, dirty))
}

/// Returns the first block in `[lo, hi)` missing from `present`, or `hi` if full coverage.
#[cfg(test)]
#[inline]
fn first_gap_in(present: &BTreeSet<usize>, lo: usize, hi: usize) -> usize {
    if lo >= hi {
        return hi;
    }
    let mut expect = lo;
    for &blk in present.range(lo..hi) {
        if blk != expect {
            break;
        }
        expect += 1;
    }
    expect
}

/// Collects maximal contiguous runs of blocks in `[lo, hi)` absent from `present`.
/// Zero heap allocation when every block in `[lo, hi)` is already present.
#[cfg(test)]
fn extract_missing_runs(present: &BTreeSet<usize>, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut missing: Vec<(usize, usize)> = Vec::new();
    if lo >= hi {
        return missing;
    }
    let mut expect = lo;
    for &blk in present.range(lo..hi) {
        if blk > expect {
            missing.push((expect, blk));
        }
        expect = blk + 1;
    }
    if expect < hi {
        missing.push((expect, hi));
    }
    missing
}

fn guard_view_range(start: usize, end: usize) -> Option<Vec<usize>> {
    let _zone = pegasus_tracy::zone_fine!("watch: guard_view_range");
    let lo_blk = start / GUARD_BLOCK_BYTES;
    let hi_blk = end.div_ceil(GUARD_BLOCK_BYTES);

    let mut table = acquire_guards();
    let mut marked_view = table.known_views.contains(&lo_blk);
    if !marked_view && !table.guarded.contains(&lo_blk) && !table.uncommitted.contains(&lo_blk) {
        drop(table);
        if !probe_is_mapped_view(start, end) {
            return None;
        }
        ensure_write_veh();
        table = acquire_guards();
        marked_view = table.known_views.contains(&lo_blk);
    } else if !WRITE_VEH_READY.load(Ordering::Acquire) {
        // Never invoke AddVectoredExceptionHandler while holding GUARD_TABLE.
        drop(table);
        ensure_write_veh();
        table = acquire_guards();
        marked_view = table.known_views.contains(&lo_blk);
    }

    if !WRITE_VEH_READY.load(Ordering::Acquire) {
        return None;
    }
    if !marked_view {
        table.known_views.insert_range(lo_blk, hi_blk);
    }
    Some(guard_known_view_locked(&mut table, lo_blk, hi_blk))
}

fn guard_known_view_locked(table: &mut GuardTable, lo_blk: usize, hi_blk: usize) -> Vec<usize> {
    let _zone = pegasus_tracy::zone_fine!("watch: guard_known_view");
    let unclean = table.clean.extract_missing_runs(lo_blk, hi_blk);
    if unclean.is_empty() {
        return Vec::new();
    }

    let mut dirty_pages = Vec::new();
    let mut skipped_until = lo_blk;

    for (run_lo, run_hi) in unclean {
        let mut protect_batch_start: Option<usize> = None;
        for blk in run_lo..run_hi {
            let mut is_live = true;
            if table.uncommitted.contains(&blk) {
                if blk >= skipped_until {
                    skipped_until = probe_uncommitted_end(blk);
                }
                is_live = blk >= skipped_until;
                if is_live {
                    table.uncommitted.remove(&blk);
                }
            }

            if is_live {
                match crate::direct_native::classify_live_veh_block(
                    blk * GUARD_BLOCK_BYTES,
                    GUARD_BLOCK_BYTES,
                ) {
                    crate::direct_native::VehBlockAction::SkipGpuOwned => {
                        crate::direct_native::note_veh_guard_elided();
                        crate::native_book::note_watch_bypassed();
                        if let Some(batch_lo) = protect_batch_start.take() {
                            protect_block_span(table, batch_lo, blk);
                        }
                        continue;
                    }
                    crate::direct_native::VehBlockAction::SkipFinalGuardOnly => {
                        crate::direct_native::note_veh_guard_elided();
                        let pg_lo = blk * (GUARD_BLOCK_BYTES / PAGE);
                        let pg_hi = (blk + 1) * (GUARD_BLOCK_BYTES / PAGE);
                        dirty_pages.extend(pg_lo..pg_hi);
                        if let Some(batch_lo) = protect_batch_start.take() {
                            protect_block_span(table, batch_lo, blk);
                        }
                        continue;
                    }
                    crate::direct_native::VehBlockAction::GuardNormally => {}
                }
                let pg_lo = blk * (GUARD_BLOCK_BYTES / PAGE);
                let pg_hi = (blk + 1) * (GUARD_BLOCK_BYTES / PAGE);
                dirty_pages.extend(pg_lo..pg_hi);
                if table.guarded.contains(&blk) {
                    table.clean.insert(blk);
                    guard_aliases_for(table, blk, blk + 1);
                } else {
                    protect_batch_start.get_or_insert(blk);
                    continue;
                }
            }
            if let Some(batch_lo) = protect_batch_start.take() {
                protect_block_span(table, batch_lo, blk);
            }
        }
        if let Some(batch_lo) = protect_batch_start.take() {
            protect_block_span(table, batch_lo, run_hi);
        }
    }
    dirty_pages
}

fn probe_is_mapped_view(start: usize, end: usize) -> bool {
    mapped_view_in(start, end, |cursor| {
        let mut region = MEMORY_BASIC_INFORMATION::default();
        let bytes = vmcalls::timed(
            || unsafe { VirtualQuery(cursor as *const _, &mut region, size_of_val(&region)) },
            |_| VmCall::QueryCall,
        );
        (bytes != 0).then_some(region)
    })
}

fn mapped_view_in(
    mut cursor: usize,
    end: usize,
    mut query: impl FnMut(usize) -> Option<MEMORY_BASIC_INFORMATION>,
) -> bool {
    // A mapped region wins even when committed. Exhausting only reserved or
    // free regions leaves the view unresolved, which we treat as mapped.
    while let Some(region) = query(cursor) {
        match (region.Type, region.State) {
            (MEM_MAPPED, _) => return true,
            (_, MEM_COMMIT) => return false,
            _ => {
                let next = (region.BaseAddress as usize).saturating_add(region.RegionSize);
                if !(cursor < next && next < end) {
                    return true;
                }
                cursor = next;
            }
        }
    }
    false
}

#[test]
fn mapped_view_probe_preserves_query_order_and_unresolved_ends() {
    let region = |base, size, kind, state| MEMORY_BASIC_INFORMATION {
        BaseAddress: base as *mut _,
        RegionSize: size,
        Type: kind,
        State: state,
        ..Default::default()
    };
    assert!(!mapped_view_in(1, 3, |_| None));
    assert!(mapped_view_in(1, 3, |_| Some(region(
        1, 1, MEM_MAPPED, MEM_COMMIT
    ))));
    assert!(!mapped_view_in(1, 3, |_| Some(region(1, 1, 0, MEM_COMMIT))));
    for size in [0, 2, usize::MAX] {
        assert!(mapped_view_in(1, 3, |_| Some(region(
            1,
            size,
            0,
            MEM_RESERVE
        ))));
    }
    let mut calls = Vec::new();
    assert!(!mapped_view_in(1, 3, |at| {
        calls.push(at);
        (at == 1).then(|| region(1, 1, 0, MEM_FREE))
    }));
    assert_eq!(calls, [1, 2]);
}

fn probe_uncommitted_end(block: usize) -> usize {
    // SAFETY: zero-initialized Windows `MEMORY_BASIC_INFORMATION`.
    let mut region: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let bytes = vmcalls::timed(
        || unsafe {
            VirtualQuery(
                (block * GUARD_BLOCK_BYTES) as *const _,
                &mut region,
                size_of_val(&region),
            )
        },
        |_| VmCall::QueryCall,
    );
    if bytes != 0 && matches!(region.State, MEM_RESERVE | MEM_FREE) {
        (region.BaseAddress as usize).saturating_add(region.RegionSize) / GUARD_BLOCK_BYTES
    } else {
        block
    }
}

fn vprotect_blocks(lo_blk: usize, hi_blk: usize, protect: u32) -> bool {
    let mut prev = 0u32;
    // SAFETY: modifies page protection of title view blocks only.
    vmcalls::timed(
        || unsafe {
            VirtualProtect(
                (lo_blk * GUARD_BLOCK_BYTES) as *const _,
                (hi_blk - lo_blk) * GUARD_BLOCK_BYTES,
                protect,
                &mut prev,
            )
        },
        |_| VmCall::ProtectCall,
    ) != 0
}

fn protect_block_span(table: &mut GuardTable, lo_blk: usize, hi_blk: usize) {
    let _zone = pegasus_tracy::zone!("watch: protect_block_span");
    if vprotect_blocks(lo_blk, hi_blk, PAGE_READONLY) {
        table.guarded.insert_range(lo_blk, hi_blk);
        table.clean.insert_range(lo_blk, hi_blk);
    } else {
        for blk in lo_blk..hi_blk {
            if vprotect_blocks(blk, blk + 1, PAGE_READONLY) {
                table.guarded.insert(blk);
                table.clean.insert(blk);
            } else if blk < probe_uncommitted_end(blk) {
                table.uncommitted.insert(blk);
            }
        }
    }
    guard_aliases_for(table, lo_blk, hi_blk);
}

fn guard_aliases_for(table: &mut GuardTable, lo_blk: usize, hi_blk: usize) {
    for owner in lo_blk..hi_blk {
        if !table.guarded.contains(&owner) {
            continue;
        }
        let alias_addrs = crate::titleviews::aliases_of_block(owner * GUARD_BLOCK_BYTES);
        if alias_addrs.len() >= MANY_VIEWS {
            // An unprotected alias can write without faulting. Revisit
            // this owner as dirty on every query until protection succeeds.
            table.clean.remove(&owner);
            ALIASES[2].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if !alias_addrs.is_empty() && !table.owner_to_aliases.contains_key(&owner) {
            ALIASES[0].fetch_add(1, Ordering::Relaxed);
        }
        for alias_va in alias_addrs {
            let alias_blk = alias_va / GUARD_BLOCK_BYTES;
            let already_ro = table.guarded.contains(&alias_blk)
                || table.alias_to_owners.contains_key(&alias_blk);
            if !already_ro && !vprotect_blocks(alias_blk, alias_blk + 1, PAGE_READONLY) {
                table.clean.remove(&owner);
                continue;
            }
            table
                .alias_to_owners
                .entry(alias_blk)
                .or_default()
                .insert(owner);
            table
                .owner_to_aliases
                .entry(owner)
                .or_default()
                .insert(alias_blk);
        }
    }
}

fn detach_aliases_of(table: &mut GuardTable, owner: usize) -> usize {
    let mut restored_rw = 0usize;
    let Some(linked_aliases) = table.owner_to_aliases.remove(&owner) else {
        return 0;
    };
    for alias_blk in linked_aliases {
        let Some(owners) = table.alias_to_owners.get_mut(&alias_blk) else {
            continue;
        };
        owners.remove(&owner);
        if owners.is_empty() {
            table.alias_to_owners.remove(&alias_blk);
            if !table.guarded.contains(&alias_blk)
                && vprotect_blocks(alias_blk, alias_blk + 1, PAGE_READWRITE)
            {
                restored_rw += 1;
            }
        }
    }
    restored_rw
}

/// Marks guarded blocks aliased by a newly mapped read-write view at `[at, at + len)` dirty.
pub(crate) fn views_mapped(base: usize, size: usize) {
    if size == 0 {
        return;
    }
    let mut table = acquire_guards();
    if crate::direct_native::watch_diet_active() {
        // XMem reports these section views after MapViewOfFile3 and commit.
        // Fully mapped blocks cannot answer GetWriteWatch. Route them to
        // guards from the first ask, without treating registration as clean.
        let first = base.div_ceil(GUARD_BLOCK_BYTES);
        let end = base.saturating_add(size) / GUARD_BLOCK_BYTES;
        table.known_views.insert_range(first, end);
    }
    if table.clean.is_empty() {
        return;
    }
    let table_ref = &mut *table;
    // The installation cap must never suppress invalidation of prior owners.
    crate::titleviews::aliases_of_range(base, size, usize::MAX, |alias_va| {
        let blk = alias_va / GUARD_BLOCK_BYTES;
        if table_ref.guarded.contains(&blk) && table_ref.clean.remove(&blk) {
            ALIASES[1].fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// Checks whether `[at, at + len)` is entirely covered by our `PAGE_READONLY` guards:
/// - `0`: proven readable in place
/// - `1`: guard table mutex currently contended
/// - `2`: tracked view memory not currently read-only
/// - `3`: untracked address range (write-watched heap or non-view memory)
pub(crate) fn read_only_why(base: usize, size: usize) -> u8 {
    const READ_ONLY: u8 = 0;
    const CONTENDED: u8 = 1;
    const WRITABLE_VIEW: u8 = 2;
    const UNTRACKED: u8 = 3;
    if size == 0 {
        return UNTRACKED;
    }
    let lo_blk = base / GUARD_BLOCK_BYTES;
    let hi_blk = base.saturating_add(size).div_ceil(GUARD_BLOCK_BYTES);
    let table = match GUARD_TABLE.try_lock() {
        Ok(g) => g,
        Err(TryLockError::Poisoned(p)) => p.into_inner(),
        Err(TryLockError::WouldBlock) => return CONTENDED,
    };
    if table.guarded.first_gap(lo_blk, hi_blk) == hi_blk {
        return READ_ONLY;
    }
    let all_known = (lo_blk..hi_blk).all(|b| {
        table.guarded.contains(&b)
            || table.uncommitted.contains(&b)
            || table.known_views.contains(&b)
            || table.alias_to_owners.contains_key(&b)
            || table.owner_to_aliases.contains_key(&b)
    });
    if all_known { WRITABLE_VIEW } else { UNTRACKED }
}

/// Unlocks guarded blocks covering `[start, end)` (zero allocation for single-block fast path).
fn unlock_range_locked(table: &mut GuardTable, start: usize, end: usize) -> bool {
    if start >= end || (table.guarded.is_empty() && table.alias_to_owners.is_empty()) {
        return false;
    }
    let lo_blk = start / GUARD_BLOCK_BYTES;
    let hi_blk = end.div_ceil(GUARD_BLOCK_BYTES);
    if lo_blk + 1 == hi_blk && table.alias_to_owners.is_empty() {
        let removed = table.guarded.remove(&lo_blk);
        if removed {
            table.clean.remove(&lo_blk);
            vprotect_blocks(lo_blk, lo_blk + 1, PAGE_READWRITE);
        }
        return removed;
    }
    let mut to_open: Vec<usize> = Vec::new();
    let changed = collect_blocks_to_unlock(table, start, end, &mut to_open);
    commit_rw_unlocks(to_open);
    changed
}

fn collect_blocks_to_unlock(
    table: &mut GuardTable,
    start: usize,
    end: usize,
    out_blocks: &mut Vec<usize>,
) -> bool {
    if start >= end || (table.guarded.is_empty() && table.alias_to_owners.is_empty()) {
        return false;
    }
    let lo_blk = start / GUARD_BLOCK_BYTES;
    let hi_blk = end.div_ceil(GUARD_BLOCK_BYTES);
    if lo_blk + 1 == hi_blk
        && (table.alias_to_owners.is_empty() || !table.alias_to_owners.contains_key(&lo_blk))
    {
        let removed = table.guarded.remove(&lo_blk);
        if removed {
            table.clean.remove(&lo_blk);
            out_blocks.push(lo_blk);
            let _ = detach_aliases_of(table, lo_blk);
        }
        return removed;
    }

    let mut direct: Vec<usize> = Vec::new();
    table.guarded.collect_range(lo_blk, hi_blk, &mut direct);
    let via_aliases: Vec<usize> = if table.alias_to_owners.is_empty() {
        Vec::new()
    } else {
        table
            .alias_to_owners
            .range(lo_blk..hi_blk)
            .flat_map(|(_, owners)| owners.iter().copied())
            .collect()
    };

    let mut changed = false;
    for blk in direct.into_iter().chain(via_aliases) {
        if table.guarded.remove(&blk) {
            table.clean.remove(&blk);
            out_blocks.push(blk);
            changed = true;
        }
        if detach_aliases_of(table, blk) > 0 {
            changed = true;
        }
    }
    changed
}

fn commit_rw_unlocks(mut blocks: Vec<usize>) {
    let _zone = pegasus_tracy::zone!("watch: commit_rw_unlocks");
    if blocks.is_empty() {
        return;
    }
    blocks.sort_unstable();
    blocks.dedup();
    // One protect call per run of consecutive blocks; block by block if it fails.
    for run in blocks.chunk_by(|prev, next| *next == prev + 1) {
        let (first, last) = (run[0], run[run.len() - 1]);
        if !vprotect_blocks(first, last + 1, PAGE_READWRITE) {
            for &blk in run {
                vprotect_blocks(blk, blk + 1, PAGE_READWRITE);
            }
        }
    }
}

/// Batch-unlocks guarded blocks across all `(at, len)` copyback ranges in coalesced runs.
pub(crate) fn opening(spans: impl Iterator<Item = (usize, usize)>) {
    let items: Vec<(usize, usize)> = spans.collect();
    if items.is_empty() {
        return;
    }
    for &(base, size) in &items {
        crate::finals::written(base, size, true);
    }
    let mut table = acquire_guards();
    let mut to_open: Vec<usize> = Vec::new();
    for (base, size) in items {
        collect_blocks_to_unlock(&mut table, base, base.saturating_add(size), &mut to_open);
    }
    commit_rw_unlocks(to_open);
}

/// RAII token notifying texture-event consumers once a layer/kernel write into title memory completes.
pub(crate) struct Writing {
    addr: usize,
    len: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        notify_write_finished(self.addr, self.len);
    }
}

/// Prepares title memory `[at, at + len)` for a layer/kernel write and notifies consumers on drop.
#[must_use = "the write is reported to texture events when this drops"]
pub(crate) fn writing(base: usize, size: usize) -> Writing {
    prepare_write_locked(base, size);
    Writing {
        addr: base,
        len: size,
    }
}

fn prepare_write_locked(base: usize, size: usize) {
    crate::finals::written(base, size, false);
    let end = base.saturating_add(size);
    let mut table = acquire_guards();
    unlock_range_locked(&mut table, base, end);
    #[cfg(feature = "diagnostics")]
    clear_observed_blocks(base, end);
}

fn notify_write_finished(base: usize, size: usize) {
    crate::texevents::ours(base, size);
}

/// Executes `write_op` into title memory `[at, at + len)` while holding `GUARD_TABLE`
/// so no concurrent refresh can re-protect the blocks before our bytes land.
pub(crate) fn our_write<R>(base: usize, size: usize, write_op: impl FnOnce() -> R) -> R {
    crate::finals::written(base, size, true);
    crate::bufobj::layer_writes(base, size);
    crate::texevents::ours(base, size);
    let end = base.saturating_add(size);
    let result = {
        let mut table = acquire_guards();
        unlock_range_locked(&mut table, base, end);
        #[cfg(feature = "diagnostics")]
        clear_observed_blocks(base, end);
        write_op()
    };
    crate::heapfeed::layer_wrote(base, size);
    result
}

/// Opens guarded blocks before `pegasus-hle` performs an OS/storage write into `[at, at + len)`.
pub fn kernel_write_begins(base: usize, size: usize) {
    prepare_write_locked(base, size);
}

/// Signals completion of a `pegasus-hle` OS/storage write into `[at, at + len)`.
pub fn kernel_wrote(base: usize, size: usize) {
    notify_write_finished(base, size);
}

// ----- Concurrent Read vs. Physical-View Remap Interval Arbiter -----

struct ActiveRead {
    token: u64,
    lo: usize,
    hi: usize,
}

struct ActiveRemap {
    token: u64,
    lo: usize,
    hi: usize,
    running: bool,
}

struct RemapArbiter {
    next_token: u64,
    readers: Vec<ActiveRead>,
    remaps: Vec<ActiveRemap>,
    waiter_count: usize,
}

impl RemapArbiter {
    const fn empty() -> Self {
        Self {
            next_token: 0,
            readers: Vec::new(),
            remaps: Vec::new(),
            waiter_count: 0,
        }
    }

    fn register_read(&mut self, lo: usize, hi: usize) -> IntervalLease {
        self.next_token += 1;
        let token = self.next_token;
        self.readers.push(ActiveRead { token, lo, hi });
        IntervalLease {
            token,
            is_remap: false,
        }
    }
}

static ARBITER: Mutex<RemapArbiter> = Mutex::new(RemapArbiter::empty());
static ARBITER_WAKE: Condvar = Condvar::new();

fn lock_arbiter() -> MutexGuard<'static, RemapArbiter> {
    ARBITER.lock().unwrap_or_else(|p| p.into_inner())
}

#[inline]
const fn spans_overlap(a_lo: usize, a_hi: usize, b_lo: usize, b_hi: usize) -> bool {
    a_lo < b_hi && b_lo < a_hi
}

fn wait_on_arbiter(
    mut guard: MutexGuard<'static, RemapArbiter>,
    stall_kind: crate::stall::Doing,
    addr: usize,
) -> MutexGuard<'static, RemapArbiter> {
    let _stall = crate::stall::doing(stall_kind, addr as u64);
    guard.waiter_count += 1;
    let mut woken = ARBITER_WAKE.wait(guard).unwrap_or_else(|p| p.into_inner());
    woken.waiter_count -= 1;
    woken
}

struct IntervalLease {
    token: u64,
    is_remap: bool,
}

impl Drop for IntervalLease {
    fn drop(&mut self) {
        let mut arbiter = lock_arbiter();
        if self.is_remap {
            arbiter.remaps.retain(|r| r.token != self.token);
        } else if let Some(pos) = arbiter.readers.iter().position(|r| r.token == self.token) {
            arbiter.readers.swap_remove(pos);
        }
        if arbiter.waiter_count > 0 {
            ARBITER_WAKE.notify_all();
        }
    }
}

/// Reports lock contention & arbiter state for `crate::stall` diagnostics.
pub(crate) fn lock_contention() -> (bool, bool, String) {
    let guards_busy = matches!(GUARD_TABLE.try_lock(), Err(TryLockError::WouldBlock));
    let journal_busy = matches!(JOURNAL.try_write(), Err(TryLockError::WouldBlock));
    let detail = match ARBITER.try_lock() {
        Ok(a) => {
            let r_sample: Vec<(usize, usize)> =
                a.readers.iter().take(6).map(|r| (r.lo, r.hi)).collect();
            let m_sample: Vec<(usize, usize, bool)> = a
                .remaps
                .iter()
                .take(6)
                .map(|m| (m.lo, m.hi, m.running))
                .collect();
            format!(
                "reads={} ({r_sample:x?}), remaps={m_sample:x?}, waiters={}",
                a.readers.len(),
                a.waiter_count,
            )
        }
        Err(_) => "arbiter lock held".to_owned(),
    };
    (guards_busy, journal_busy, detail)
}

/// Reason a mapped xmem view ended shorter than the caller's contiguous range.
#[derive(Clone, Copy)]
pub enum ShortView {
    BySection,
    ByPlacement,
    ByPlaceholders,
    ByJoin,
}

pub fn title_memory_view_short(reason: ShortView, count: usize) {
    // Slots 8..=11 of VIEW_CALLS, in the order the variants are declared.
    VIEW_CALLS[8 + reason as usize].fetch_add(count as u64, Ordering::Relaxed);
}

pub fn title_memory_view_call(is_map: bool, pages: usize, alive: usize) {
    let base = if is_map { 0 } else { 2 };
    VIEW_CALLS[base].fetch_add(1, Ordering::Relaxed);
    VIEW_CALLS[base + 1].fetch_add(pages as u64, Ordering::Relaxed);
    VIEWS_ALIVE.store(alive as u64, Ordering::Relaxed);
}

pub fn title_memory_view_cut(remapped_pages: usize) {
    VIEW_CALLS[4].fetch_add(1, Ordering::Relaxed);
    VIEW_CALLS[5].fetch_add(remapped_pages as u64, Ordering::Relaxed);
}

thread_local! {
    static ACTIVE_REMAP_DEPTH: Cell<u32> = const { Cell::new(0) };
}

fn ensure_gap_veh() {
    unsafe extern "system" fn handle_remap_gap(ptrs: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: OS passes valid exception record. Zero heap allocs, zero logging.
        let rec = unsafe { &*(*ptrs).ExceptionRecord };
        if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || rec.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if ACTIVE_REMAP_DEPTH.with(Cell::get) != 0 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let op = rec.ExceptionInformation[0];
        let fault_va = rec.ExceptionInformation[1];
        if op > 1
            || fault_va < REMAP_BOUNDS[0].load(Ordering::Relaxed)
            || fault_va >= REMAP_BOUNDS[1].load(Ordering::Relaxed)
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }

        let mut arbiter = lock_arbiter();
        let has_active_remap =
            |a: &RemapArbiter| a.remaps.iter().any(|m| fault_va >= m.lo && fault_va < m.hi);
        let mut waited = false;
        while has_active_remap(&arbiter) {
            waited = true;
            arbiter = wait_on_arbiter(arbiter, crate::stall::Doing::Handler, fault_va);
        }
        // A completed remap already permits a retry. Probe only the race
        // where the remap finished before the handler took the lock.
        let retry = waited || page_accessible_now(fault_va, op == 1);
        drop(arbiter);
        if !retry {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        VIEW_CALLS[if waited { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
        EXCEPTION_CONTINUE_EXECUTION
    }

    static GAP_ONCE: Once = Once::new();
    GAP_ONCE.call_once(|| {
        // SAFETY: installs allocation-free remap-gap VEH.
        unsafe {
            AddVectoredExceptionHandler(1, Some(handle_remap_gap));
        }
    });
}

/// Active lease held by `pegasus-hle` while remapping `[at, at + len)`.
pub struct Remapping {
    _lease: IntervalLease,
    since: Instant,
}

impl Drop for Remapping {
    fn drop(&mut self) {
        REMAPS[2].fetch_add(self.since.elapsed().as_micros() as u64, Ordering::Relaxed);
        ACTIVE_REMAP_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Waits for overlapping in-place reads/remaps on `[at, at + len)` and blocks new ones
/// until the returned [`Remapping`] lease drops.
pub fn title_memory_remapping(base: usize, size: usize) -> Remapping {
    ensure_gap_veh();
    let end = base.saturating_add(size);
    REMAP_BOUNDS[0].fetch_min(base, Ordering::Relaxed);
    REMAP_BOUNDS[1].fetch_max(end, Ordering::Relaxed);
    ACTIVE_REMAP_DEPTH.with(|d| d.set(d.get() + 1));

    let wait_t0 = Instant::now();
    let lease = {
        let mut arbiter = lock_arbiter();
        arbiter.next_token += 1;
        let token = arbiter.next_token;
        arbiter.remaps.push(ActiveRemap {
            token,
            lo: base,
            hi: end,
            running: false,
        });
        while arbiter
            .readers
            .iter()
            .any(|r| spans_overlap(r.lo, r.hi, base, end))
            || arbiter
                .remaps
                .iter()
                .any(|m| m.running && spans_overlap(m.lo, m.hi, base, end))
        {
            arbiter = wait_on_arbiter(arbiter, crate::stall::Doing::ChangeWait, base);
        }
        if let Some(slot) = arbiter.remaps.iter_mut().find(|m| m.token == token) {
            slot.running = true;
        }
        IntervalLease {
            token,
            is_remap: true,
        }
    };
    REMAPS[0].fetch_add(1, Ordering::Relaxed);
    REMAPS[1].fetch_add(wait_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    Remapping {
        _lease: lease,
        since: Instant::now(),
    }
}

/// Active lease pinning `[at, at + len)` against concurrent xmem remaps during an in-place read.
pub struct Reading(#[allow(dead_code)] IntervalLease);

/// Blocks until no overlapping remap is pending/running, then pins `[at, at + len)` for reading.
pub fn title_memory_reading(base: usize, size: usize) -> Reading {
    let end = base.saturating_add(size);
    let mut arbiter = lock_arbiter();
    while arbiter
        .remaps
        .iter()
        .any(|m| spans_overlap(m.lo, m.hi, base, end))
    {
        arbiter = wait_on_arbiter(arbiter, crate::stall::Doing::ReadingWait, base);
    }
    Reading(arbiter.register_read(base, end))
}

/// Non-blocking variant of [`title_memory_reading`]; returns `None` if an overlapping remap is active.
pub fn title_memory_reading_now(base: usize, size: usize) -> Option<Reading> {
    let end = base.saturating_add(size);
    let mut arbiter = lock_arbiter();
    if arbiter
        .remaps
        .iter()
        .any(|m| spans_overlap(m.lo, m.hi, base, end))
    {
        return None;
    }
    Some(Reading(arbiter.register_read(base, end)))
}

/// Drops view caches and page guards after `pegasus-hle` maps or unmaps `[at, at + len)`.
pub fn title_memory_remapped(base: usize, size: usize) {
    crate::finals::remapped(base, size);
    #[cfg(feature = "diagnostics")]
    let _remap_timer = vmcalls::remapped(size);
    clear_guards_for_remap(base, size);
}

/// Drops view caches and page guards before a view is unmapped and immediately remapped in place.
pub fn title_memory_view_again(base: usize, size: usize) {
    clear_guards_for_remap(base, size);
}

fn clear_guards_for_remap(base: usize, size: usize) {
    crate::titleviews::views_gone(base, size);
    if size == 0 {
        return;
    }
    let lo_blk = base / GUARD_BLOCK_BYTES;
    let hi_blk = base.saturating_add(size).div_ceil(GUARD_BLOCK_BYTES);

    #[cfg(feature = "diagnostics")]
    if writers::watching_writers() {
        let range = lo_blk..hi_blk;
        OBSERVED_BLOCKS
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|blk, _| !range.contains(blk));
    }

    let mut table = acquire_guards();
    if lo_blk + 1 == hi_blk {
        table.uncommitted.remove(&lo_blk);
        table.known_views.remove(&lo_blk);
        if table.guarded.remove(&lo_blk) {
            table.clean.remove(&lo_blk);
            let _opened = detach_aliases_of(&mut table, lo_blk);
            #[cfg(feature = "diagnostics")]
            vmcalls::aliases_released(_opened);
        }
        for owner in table.alias_to_owners.remove(&lo_blk).unwrap_or_default() {
            let empty_after = table.owner_to_aliases.get_mut(&owner).is_some_and(|set| {
                set.remove(&lo_blk);
                set.is_empty()
            });
            if empty_after {
                table.owner_to_aliases.remove(&owner);
            }
        }
        return;
    }

    table.uncommitted.remove_range(lo_blk, hi_blk);
    table.known_views.remove_range(lo_blk, hi_blk);
    if !table.guarded.is_empty() {
        let mut doomed: Vec<usize> = Vec::new();
        table.guarded.collect_range(lo_blk, hi_blk, &mut doomed);
        table.guarded.remove_range(lo_blk, hi_blk);
        table.clean.remove_range(lo_blk, hi_blk);
        for blk in doomed {
            let _opened = detach_aliases_of(&mut table, blk);
            #[cfg(feature = "diagnostics")]
            vmcalls::aliases_released(_opened);
        }
    }
    if !table.alias_to_owners.is_empty() {
        let doomed_aliases: Vec<usize> = table
            .alias_to_owners
            .range(lo_blk..hi_blk)
            .map(|(&a, _)| a)
            .collect();
        for alias_blk in doomed_aliases {
            if let Some(owners) = table.alias_to_owners.remove(&alias_blk) {
                for owner in owners {
                    if let Some(set) = table.owner_to_aliases.get_mut(&owner) {
                        set.remove(&alias_blk);
                        if set.is_empty() {
                            table.owner_to_aliases.remove(&owner);
                        }
                    }
                }
            }
        }
    }
}

fn ensure_write_veh() {
    unsafe extern "system" fn handle_write_guard_fault(ptrs: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: OS invokes VEH with valid exception & context records.
        // Release hot path performs zero heap allocation and zero logging.
        let rec = unsafe { &*(*ptrs).ExceptionRecord };
        if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || rec.NumberParameters < 2
            || rec.ExceptionInformation[0] != 1
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let fault_va = rec.ExceptionInformation[1];
        let _stall = crate::stall::doing(crate::stall::Doing::Handler, fault_va as u64);

        let mut table = acquire_guards();
        #[cfg(feature = "diagnostics")]
        let was_observed = clear_observed_blocks(fault_va, fault_va + 1);

        #[cfg(not(feature = "diagnostics"))]
        let was_observed = false;

        let unlocked = unlock_range_locked(&mut table, fault_va, fault_va + 1);
        if !unlocked && !was_observed {
            return if page_writable_now(fault_va) {
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            };
        }

        // Both a guard hit and a diagnostic observation record the writer.
        // Only a guard hit contributes to the guard-fault histogram.
        drop(table);
        #[cfg(feature = "diagnostics")]
        {
            if unlocked {
                crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                *FAULT_HIST
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .entry(fault_va / GUARD_BLOCK_BYTES)
                    .or_insert(0) += 1;
            }
            crate::writers::fault(unsafe { (*ptrs).ContextRecord }, fault_va);
        }
        EXCEPTION_CONTINUE_EXECUTION
    }

    static WRITE_ONCE: Once = Once::new();
    WRITE_ONCE.call_once(|| {
        // SAFETY: installs first-chance VEH unlocking our guarded view blocks.
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(handle_write_guard_fault)) };
        WRITE_VEH_READY.store(!handler.is_null(), Ordering::Release);
    });
}

fn page_accessible_now(addr: usize, is_write: bool) -> bool {
    // SAFETY: zero-initialized Windows `MEMORY_BASIC_INFORMATION`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let queried = unsafe { VirtualQuery(addr as *const _, &mut info, size_of_val(&info)) };
    if queried == 0 || info.State != MEM_COMMIT {
        return false;
    }
    let writable = matches!(info.Protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE);
    let readable = matches!(info.Protect, PAGE_READONLY | PAGE_EXECUTE_READ);
    writable || (readable && !is_write)
}

fn page_writable_now(addr: usize) -> bool {
    // SAFETY: zero-initialized Windows `MEMORY_BASIC_INFORMATION`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let queried = unsafe { VirtualQuery(addr as *const _, &mut info, size_of_val(&info)) };
    queried != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(feature = "diagnostics")]
static OBSERVED_BLOCKS: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
#[cfg(feature = "diagnostics")]
static FAULT_HIST: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

/// Diagnostics helper marking non-view write-watched blocks read-only to capture writer stacks.
#[cfg(feature = "diagnostics")]
pub(crate) fn observe(from: usize, to: usize) {
    if !writers::watching_writers() || from >= to {
        return;
    }
    let table = acquire_guards();
    let mut obs = OBSERVED_BLOCKS.lock().unwrap_or_else(|p| p.into_inner());
    for blk in from / GUARD_BLOCK_BYTES..to.div_ceil(GUARD_BLOCK_BYTES) {
        if table.guarded.contains(&blk)
            || table.uncommitted.contains(&blk)
            || table.known_views.contains(&blk)
            || obs.contains_key(&blk)
        {
            continue;
        }
        let mut old_prot = 0u32;
        let ok = unsafe {
            VirtualProtect(
                (blk * GUARD_BLOCK_BYTES) as *const _,
                GUARD_BLOCK_BYTES,
                PAGE_READONLY,
                &mut old_prot,
            )
        } != 0;
        if !ok {
            continue;
        }
        if old_prot == PAGE_READWRITE {
            obs.insert(blk, old_prot);
        } else {
            unsafe {
                VirtualProtect(
                    (blk * GUARD_BLOCK_BYTES) as *const _,
                    GUARD_BLOCK_BYTES,
                    old_prot,
                    &mut old_prot,
                );
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
fn clear_observed_blocks(from: usize, to: usize) -> bool {
    if !writers::watching_writers() {
        return false;
    }
    let mut obs = OBSERVED_BLOCKS.lock().unwrap_or_else(|p| p.into_inner());
    let hits: Vec<(usize, u32)> = obs
        .range(from / GUARD_BLOCK_BYTES..to.div_ceil(GUARD_BLOCK_BYTES))
        .map(|(&b, &p)| (b, p))
        .collect();
    for &(blk, orig_prot) in &hits {
        obs.remove(&blk);
        let mut ignored = 0u32;
        unsafe {
            VirtualProtect(
                (blk * GUARD_BLOCK_BYTES) as *const _,
                GUARD_BLOCK_BYTES,
                orig_prot,
                &mut ignored,
            );
        }
    }
    !hits.is_empty()
}

#[cfg(feature = "diagnostics")]
pub(crate) mod calls {
    const PAGE: usize = super::PAGE;
    use std::{
        collections::{BTreeSet, HashMap},
        sync::Mutex,
    };

    const MAX_SPANS_PER_RANGE: usize = 4;

    /// Kernel calls since the last report, by (site, first page, end page,
    /// failed).
    type CallCounts = HashMap<(u8, usize, usize, bool), u64>;
    /// Per page range asked, the host copy spans named in it (at most
    /// `MAX_SPANS_PER_RANGE`) and whether more were left out.
    type NamedCopies = HashMap<(usize, usize), (BTreeSet<(usize, usize)>, bool)>;

    // Two locks, one per table: counting a call never waits on naming a
    // copy, and the other way round.
    static CALL_COUNTS: Mutex<Option<CallCounts>> = Mutex::new(None);
    static NAMED_COPIES: Mutex<Option<NamedCopies>> = Mutex::new(None);

    pub(super) fn note(site: u8, lo_pg: usize, hi_pg: usize, failed: bool) {
        let mut guard = CALL_COUNTS.lock().unwrap_or_else(|p| p.into_inner());
        *guard
            .get_or_insert_with(HashMap::new)
            .entry((site, lo_pg, hi_pg, failed))
            .or_insert(0) += 1;
    }

    pub(super) fn covered(lo_pg: usize, hi_pg: usize, from: usize, to: usize) {
        let mut guard = NAMED_COPIES.lock().unwrap_or_else(|p| p.into_inner());
        let (named, truncated) = guard
            .get_or_insert_with(HashMap::new)
            .entry((lo_pg, hi_pg))
            .or_default();
        let span = (from, to);
        if named.len() < MAX_SPANS_PER_RANGE || named.contains(&span) {
            named.insert(span);
        } else {
            *truncated = true;
        }
    }

    pub(super) fn covering(prefetched: &[(usize, usize)], ranges: &[(usize, usize)]) {
        for &(lo, hi) in ranges {
            if lo >= hi {
                continue;
            }
            let lo_pg = lo / PAGE;
            let hi_pg = hi.div_ceil(PAGE);
            if let Some(&(a, b)) = prefetched.iter().find(|&&(a, b)| a <= lo_pg && hi_pg <= b) {
                covered(a, b, lo, hi);
            }
        }
    }

    fn describe_copy_span(from: usize, to: usize) -> String {
        let span_str = format!("{from:#x}+{:#x}", to - from);
        let enclosing = crate::bufobj::seen::holding(from);
        match enclosing {
            Some(d) if d.base == from && d.bytes == to - from => {
                format!("{span_str} [exact {}]", d.describe())
            }
            Some(d) => format!("{span_str} [inside {}]", d.describe()),
            None => format!("{span_str} [unregistered]"),
        }
    }

    pub(crate) fn report(frame_count: f64) {
        // With no call counted there is nothing to say, and the copies
        // named stay for the report that has calls to put them under.
        let Some(by_range) = CALL_COUNTS.lock().unwrap_or_else(|p| p.into_inner()).take() else {
            return;
        };
        let covered_copies = NAMED_COPIES
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take()
            .unwrap_or_default();
        let total: u64 = by_range.values().sum();
        let mut rows: Vec<_> = by_range.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let range_count = rows.len();
        rows.truncate(16);

        use crate::hostmem::report_list;
        use std::fmt::Write as _;
        let top_text = report_list(
            rows,
            "; ",
            "",
            |out, ((site, lo_pg, hi_pg, failed), count)| {
                let va = lo_pg * PAGE;
                let bytes = (hi_pg - lo_pg) * PAGE;
                let copies_str = match covered_copies.get(&(lo_pg, hi_pg)) {
                    Some((spans, more)) if !spans.is_empty() => {
                        let mut list = report_list(spans, " | ", "", |s, &(a, b)| {
                            s.push_str(&describe_copy_span(a, b));
                            Ok(())
                        });
                        if *more {
                            list.push_str(" | +more");
                        }
                        list
                    }
                    _ => String::from("unnamed"),
                };
                write!(
                    out,
                    "{:.2}/f {va:#x}+{bytes:#x} [{}]({}{}; {copies_str})",
                    count as f64 / frame_count,
                    if site == 0 { "ask_once" } else { "direct" },
                    crate::regions::describe(crate::regions::base_of(va)),
                    if failed { ", failed" } else { "" },
                )
            },
        );

        tracing::debug!(
            "  watch calls/frame: {:.1} across {range_count} ranges | top: {}",
            total as f64 / frame_count,
            top_text,
        );
    }
}

// Unit coverage for PageSpanSet, prefetch skipping, gap scans, and guard-table unlocks.
#[cfg(test)]
mod watch_unit_tests {
    use super::*;

    #[test]
    fn d47_watch_guarded_stamps_survive_reuse_but_alias_writes_rearm() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            UnmapViewOfFile,
        };

        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                let base = self.0.Value as usize;
                clear_guards_for_remap(base, PAGE);
                acquire_journal_write().page_epochs.remove(&(base / PAGE));
                // SAFETY: each View owns one successful mapping.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }

        // SAFETY: two distinct views of one private page-file backed section.
        let (first, second) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let first = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            let second = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE);
            CloseHandle(section);
            assert!(!first.Value.is_null() && !second.Value.is_null());
            (View(first), View(second))
        };
        let base = first.0.Value as usize;
        let alias = second.0.Value as usize;
        crate::titleviews::title_view_mapped(base, PAGE, base, 0);
        let enabled = crate::direct_native::watch_diet_active();
        {
            let table = acquire_guards();
            assert_eq!(table.is_tracked_view(base / PAGE), enabled);
            assert!(!table.clean.contains(&(base / PAGE)));
        }
        let mut stamps = Vec::new();
        let mut hits = 0;
        let query = |out: &mut Vec<_>, hits: &mut usize| {
            writes_into_counted(base, base + PAGE, out, || *hits += 1).unwrap()
        };
        let initial = query(&mut stamps, &mut hits);
        assert_eq!(hits, 0);
        query(&mut stamps, &mut hits);
        assert_eq!(hits, usize::from(enabled));
        assert_eq!(stamps, [(base / PAGE, initial)]);
        assert_eq!(asked_into(base, base + PAGE, &mut stamps), None);

        // Mapping a new writable alias breaks the clean proof even before a write.
        crate::titleviews::title_view_mapped(alias, PAGE, base, 0);
        let mapped = query(&mut stamps, &mut hits);
        assert_eq!(hits, usize::from(enabled));
        assert!(mapped > initial);
        {
            let _write = writing(alias, 1);
            // SAFETY: the write scope opened the second writable view.
            unsafe { second.0.Value.cast::<u8>().write_volatile(42) };
        }
        let written = query(&mut stamps, &mut hits);
        assert!(written > mapped);
        assert_eq!(hits, usize::from(enabled));
        query(&mut stamps, &mut hits);
        assert_eq!(hits, 2 * usize::from(enabled));
        assert_eq!(stamps, [(base / PAGE, written)]);

        // A direct CPU store through the alias must also trip the real VEH.
        // SAFETY: both writable mappings remain live through this scope.
        unsafe { second.0.Value.cast::<u8>().write_volatile(99) };
        let cpu = query(&mut stamps, &mut hits);
        assert!(cpu > written);
        assert_eq!(stamps, [(base / PAGE, cpu)]);
        assert_eq!(hits, 2 * usize::from(enabled));
        clear_guards_for_remap(base, PAGE);
        assert!(!acquire_guards().is_tracked_view(base / PAGE));
        eprintln!(
            "watch totals: partial={} clean={} direct={} recheck={} failed={} unavailable={}",
            PARTIAL_COPIES.load(Ordering::Relaxed),
            CLEAN_GUARDS.load(Ordering::Relaxed),
            DIRECT_PROBES.load(Ordering::Relaxed),
            GUARD_RECHECKS.load(Ordering::Relaxed),
            FAILED_PROBES.load(Ordering::Relaxed),
            NO_WATCH.load(Ordering::Relaxed),
        );
    }

    /// Small xorshift generator so the randomized cases repeat exactly.
    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut bits = seed;
        move || {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            bits
        }
    }

    fn spans_of(raw: &[(usize, usize)]) -> PageSpanSet {
        let mut set = PageSpanSet::empty();
        for &(lo, hi) in raw {
            set.push_raw(lo, hi);
        }
        set.normalize();
        set
    }

    #[test]
    fn page_spans_merge_and_answer_coverage_like_a_bitmap() {
        let empty = spans_of(&[]);
        assert!(empty.spans.is_empty());
        assert!(!empty.covers(0, 1));
        assert!(!empty.covers(0, 0));

        // Unsorted, overlapping, nested and touching runs end up sorted and disjoint.
        let set = spans_of(&[(20, 30), (5, 10), (10, 15), (7, 12), (25, 40), (50, 55)]);
        assert_eq!(set.spans, [(5, 15), (20, 40), (50, 55)]);

        let inside = [(5, 15), (8, 12), (20, 40), (50, 55), (5, 5), (15, 15)];
        for (lo, hi) in inside {
            assert!(set.covers(lo, hi), "[{lo}, {hi}) is covered");
        }
        let outside = [
            (4, 10),
            (14, 16),
            (15, 20),
            (54, 56),
            (16, 16),
            (0, 0),
            // reversed
            (12, 8),
            (20, 19),
            // touching an end without being inside
            (4, 5),
            (15, 16),
            (4, 6),
            (19, 21),
            (39, 41),
            // across the gap between two runs
            (14, 21),
        ];
        for (lo, hi) in outside {
            assert!(!set.covers(lo, hi), "[{lo}, {hi}) is not covered");
        }

        // Ends close to usize::MAX, both by bulk normalizing and by merging one at a time.
        let top = usize::MAX;
        let near_top = [(top - 20, top - 10), (top - 10, top), (top - 15, top - 5)];
        let bulk = spans_of(&near_top);
        let mut merged = PageSpanSet::empty();
        for (lo, hi) in near_top {
            merged.insert_merged(lo, hi);
        }
        for set in [&bulk, &merged] {
            assert_eq!(set.spans, [(top - 20, top)]);
            assert!(set.covers(top - 20, top));
            assert!(set.covers(top - 1, top));
            assert!(set.covers(top, top));
            assert!(!set.covers(top - 21, top));
            assert!(!set.covers(top, top - 1));
        }

        // Random runs: bulk normalizing, one-at-a-time merging and a 128-page
        // bitmap must all agree.
        let mut random = xorshift(0x5eed_cafe_1234_5678);
        for round in 0..800 {
            let mut bitmap = [false; 128];
            let mut bulk = PageSpanSet::empty();
            let mut merged = PageSpanSet::empty();
            let run_count = random() % if round % 2 == 0 { 16 } else { 14 };
            for _ in 0..run_count {
                let lo = (random() % 120) as usize;
                let hi = (lo + 1 + (random() % 16) as usize).min(128);
                bulk.push_raw(lo, hi);
                merged.insert_merged(lo, hi);
                bitmap[lo..hi].fill(true);
            }
            bulk.normalize();
            assert_eq!(merged.spans, bulk.spans);
            for pair in bulk.spans.windows(2) {
                let [(lo, hi), (next_lo, _)] = [pair[0], pair[1]];
                assert!(
                    lo < hi && hi < next_lo,
                    "{:?} is sorted, disjoint, apart",
                    bulk.spans
                );
            }
            for _lookup in 0..64 {
                let lo = (random() % 128) as usize;
                let hi = (lo + 1 + (random() % 20) as usize).min(128);
                let want = bitmap[lo..hi].iter().all(|&set| set);
                assert_eq!(
                    bulk.covers(lo, hi),
                    want,
                    "{:?} covers [{lo}, {hi})",
                    bulk.spans
                );
            }
        }
    }

    /// Runs `prefetch_remaining_uncovered` with byte probe_ranges given in pages and
    /// returns (pages added, kernel kernel_asks, known-view hits).
    fn prefetch_pages(
        dest: &mut PageSpanSet,
        page_ranges: &[(usize, usize)],
        view_first_page: Option<usize>,
        failing_first_page: Option<usize>,
    ) -> (Vec<(usize, usize)>, usize, usize) {
        let bytes: Vec<(usize, usize)> = page_ranges
            .iter()
            .map(|&(lo, hi)| (lo * PAGE, hi * PAGE))
            .collect();
        let (mut kernel_asks, mut view_hits) = (0usize, 0usize);
        let added = prefetch_remaining_uncovered(
            dest,
            &bytes,
            |first_page| {
                let is_view = Some(first_page) == view_first_page;
                view_hits += usize::from(is_view);
                is_view
            },
            |first_page, _| {
                kernel_asks += 1;
                Some(first_page) != failing_first_page
            },
        );
        (added, kernel_asks, view_hits)
    }

    #[test]
    fn d47_prefetch_queries_only_uncovered_gaps_and_keeps_failures_uncovered() {
        let mut spans = PageSpanSet::empty();
        spans.insert_merged(12, 14);
        spans.insert_merged(16, 18);
        let mut calls = Vec::new();
        let added = prefetch_remaining_uncovered(
            &mut spans,
            &[(10 * PAGE, 20 * PAGE)],
            |_| false,
            |lo, hi| {
                calls.push((lo, hi));
                lo != 14
            },
        );
        assert_eq!(calls, [(10, 12), (14, 16), (18, 20)]);
        assert_eq!(added, [(10, 12), (18, 20)]);
        assert!(!spans.covers(14, 16));
        assert!(spans.covers(10, 14));
        assert!(spans.covers(16, 20));
    }

    #[test]
    fn prefetch_asks_only_for_pages_not_yet_covered() {
        // Touching kernel_asks merge at once, so the third range costs nothing.
        let mut spans = PageSpanSet::empty();
        let (added, kernel_asks, _) =
            prefetch_pages(&mut spans, &[(10, 20), (20, 30), (15, 25)], None, None);
        assert_eq!(spans.spans, [(10, 30)]);
        assert_eq!(kernel_asks, 2);
        assert_eq!(added, [(10, 20), (20, 30)]);

        // Overlapping kernel_asks merge at once as well.
        let mut spans = PageSpanSet::empty();
        let (added, kernel_asks, _) =
            prefetch_pages(&mut spans, &[(10, 22), (18, 30), (12, 28)], None, None);
        assert_eq!(spans.spans, [(10, 30)]);
        assert_eq!(kernel_asks, 2);
        assert_eq!(added, [(10, 22), (22, 30)]);

        // Empty, reversed, nested, out of order, already covered, a known view and
        // a failing kernel ask, on top of an existing run (100, 110).
        let mut spans = PageSpanSet::empty();
        spans.insert_merged(100, 110);
        let probe_ranges = [
            (50, 50),   // empty: ignored
            (60, 55),   // reversed: ignored
            (102, 108), // inside the existing run: no ask
            (40, 50),   // ask 1
            (42, 48),   // inside the run just added: no ask
            (10, 20),   // ask 2, before the others
            (70, 75),   // known view: skipped without an ask
            (110, 120), // ask 3, merges with (100, 110)
            (105, 115), // now covered: no ask
            (200, 210), // ask 4 fails: not added
        ];
        let (added, kernel_asks, view_hits) =
            prefetch_pages(&mut spans, &probe_ranges, Some(70), Some(200));
        assert_eq!(spans.spans, [(10, 20), (40, 50), (100, 120)]);
        assert_eq!(view_hits, 1);
        assert_eq!(kernel_asks, 4);
        assert_eq!(added, [(40, 50), (10, 20), (110, 120)]);

        // The same shape without the early kernel_asks, as a smaller case.
        let mut spans = PageSpanSet::empty();
        spans.insert_merged(100, 110);
        let probe_ranges = [
            (50, 50),
            (102, 108),
            (70, 75),
            (110, 120),
            (105, 115),
            (200, 210),
        ];
        let (added, kernel_asks, _) =
            prefetch_pages(&mut spans, &probe_ranges, Some(70), Some(200));
        assert_eq!(spans.spans, [(100, 120)]);
        assert_eq!(kernel_asks, 2);
        assert_eq!(added, [(110, 120)]);

        // A range ending at usize::MAX: rounding up to pages must not overflow.
        let mut spans = PageSpanSet::empty();
        let first_byte = usize::MAX - 2 * PAGE + 1;
        let mut kernel_asks = 0usize;
        let added = prefetch_remaining_uncovered(
            &mut spans,
            &[(first_byte, usize::MAX)],
            |_first| false,
            |_lo, _hi| {
                kernel_asks += 1;
                true
            },
        );
        let pages = (first_byte / PAGE, usize::MAX.div_ceil(PAGE));
        assert_eq!(kernel_asks, 1);
        assert_eq!(spans.spans, [pages]);
        assert_eq!(added, [pages]);
        assert!(spans.covers(pages.0, pages.1));
    }

    #[test]
    fn gap_finders_match_a_plain_scan() {
        let every_block: BTreeSet<usize> = (100..200).collect();
        assert_eq!(first_gap_in(&every_block, 100, 200), 200);
        let none = extract_missing_runs(&every_block, 100, 200);
        assert!(none.is_empty());
        // Nothing missing means nothing allocated.
        assert_eq!(none.capacity(), 0);

        // Empty and reversed probe_ranges.
        assert_eq!(first_gap_in(&every_block, 150, 150), 150);
        assert_eq!(first_gap_in(&every_block, 160, 150), 150);
        assert_eq!(extract_missing_runs(&every_block, 150, 150).capacity(), 0);
        assert_eq!(extract_missing_runs(&every_block, 160, 150).capacity(), 0);

        let mut holed = every_block.clone();
        for hole in [110, 111, 150] {
            holed.remove(&hole);
        }
        assert_eq!(first_gap_in(&holed, 100, 200), 110);
        assert_eq!(
            extract_missing_runs(&holed, 100, 200),
            [(110, 112), (150, 151)]
        );

        // Ends close to usize::MAX.
        let top = usize::MAX;
        let mut near_top: BTreeSet<usize> = (top - 4..top).collect();
        assert_eq!(first_gap_in(&near_top, top - 4, top), top);
        assert!(extract_missing_runs(&near_top, top - 4, top).is_empty());
        near_top.remove(&(top - 2));
        assert_eq!(first_gap_in(&near_top, top - 4, top), top - 2);
        assert_eq!(
            extract_missing_runs(&near_top, top - 4, top),
            [(top - 2, top - 1)]
        );
        assert_eq!(first_gap_in(&near_top, top, top), top);
        assert!(extract_missing_runs(&near_top, top, top).is_empty());

        // Random sets of any density against a block-by-block scan.
        let mut random = xorshift(0xdead_beef_9876_5432);
        for _ in 0..500 {
            let density = random() % 101;
            let present: BTreeSet<usize> =
                (0..128usize).filter(|_| random() % 100 < density).collect();
            let lo = (random() % 128) as usize;
            let hi = lo + (random() % (129 - lo) as u64) as usize;
            let absent: Vec<usize> = (lo..hi).filter(|b| !present.contains(b)).collect();
            assert_eq!(
                first_gap_in(&present, lo, hi),
                absent.first().copied().unwrap_or(hi)
            );

            let missing_runs_found = extract_missing_runs(&present, lo, hi);
            let mut unrolled = Vec::new();
            for &(run_lo, run_hi) in &missing_runs_found {
                assert!(run_lo < run_hi);
                unrolled.extend(run_lo..run_hi);
            }
            for pair in missing_runs_found.windows(2) {
                assert!(
                    pair[0].1 < pair[1].0,
                    "runs never touch: {missing_runs_found:?}"
                );
            }
            assert_eq!(unrolled, absent);
            if absent.is_empty() {
                assert_eq!(missing_runs_found.capacity(), 0);
            }
        }
    }

    /// Verifies single-block fast-path unlocking alongside alias owner detachment.
    #[test]
    fn unlocking_takes_single_blocks_and_their_alias_owners() {
        let block = GUARD_BLOCK_BYTES;
        let mut table = GuardTable::empty();
        let mut opened = Vec::new();

        // Nothing guarded: nothing to do.
        assert!(!collect_blocks_to_unlock(
            &mut table,
            4 * block,
            5 * block,
            &mut opened
        ));
        assert!(opened.is_empty());

        // A write inside one guarded block opens just that block.
        table.guarded.extend([4, 5, 6]);
        table.clean.extend([4, 5, 6]);
        assert!(collect_blocks_to_unlock(
            &mut table,
            5 * block + 128,
            5 * block + 129,
            &mut opened
        ));
        assert_eq!(opened, [5]);
        assert!(!table.guarded.contains(&5) && !table.clean.contains(&5));
        assert!(table.guarded.contains(&4) && table.guarded.contains(&6));

        // The same block again: already open.
        opened.clear();
        assert!(!collect_blocks_to_unlock(
            &mut table,
            5 * block,
            5 * block + 1,
            &mut opened
        ));
        assert!(!collect_blocks_to_unlock(
            &mut table,
            5 * block + 64,
            5 * block + 65,
            &mut opened
        ));
        assert!(opened.is_empty());

        // A write into an alias block opens the alias and the block it shows,
        // and drops the alias links.
        table.guarded.extend([10, 20]);
        table.clean.extend([10, 20]);
        table.alias_to_owners.entry(20).or_default().insert(10);
        table.owner_to_aliases.entry(10).or_default().insert(20);
        assert!(collect_blocks_to_unlock(
            &mut table,
            20 * block,
            20 * block + 1,
            &mut opened
        ));
        assert!(opened.contains(&10) && opened.contains(&20));
        assert!(!table.guarded.contains(&10) && !table.guarded.contains(&20));
        assert!(table.alias_to_owners.is_empty());
        assert!(table.owner_to_aliases.is_empty());
    }

    #[test]
    fn page_bits_matches_btreeset_across_radix_boundaries() {
        let mut bits = PageBits::empty();
        let mut ref_set = BTreeSet::new();

        // Exercise leaf (4096) and mid (4096*1024) boundaries plus synthetic >48-bit overflow.
        let ranges = [
            (0usize, 130usize),
            (RADIX_LEAF_SPAN - 5, RADIX_LEAF_SPAN + 70),
            (
                RADIX_LEAF_SPAN * RADIX_MID_LEN - 3,
                RADIX_LEAF_SPAN * RADIX_MID_LEN + 5,
            ),
            (usize::MAX - 4, usize::MAX),
        ];
        for (lo, hi) in ranges {
            bits.insert_range(lo, hi);
            ref_set.extend(lo..hi);
            assert_eq!(bits.first_gap(lo, hi), hi);
            let none = bits.extract_missing_runs(lo, hi);
            assert!(none.is_empty());
            assert_eq!(none.capacity(), 0);
        }
        bits.remove_range(60, 72);
        for p in 60..72 {
            ref_set.remove(&p);
        }
        bits.remove(&(RADIX_LEAF_SPAN + 2));
        ref_set.remove(&(RADIX_LEAF_SPAN + 2));
        bits.remove(&(usize::MAX - 2));
        ref_set.remove(&(usize::MAX - 2));

        assert_eq!(bits.first_gap(0, 130), 60);
        assert_eq!(bits.extract_missing_runs(0, 130), [(60, 72)]);
        assert_eq!(
            bits.extract_missing_runs(RADIX_LEAF_SPAN - 10, RADIX_LEAF_SPAN + 10),
            [
                (RADIX_LEAF_SPAN - 10, RADIX_LEAF_SPAN - 5),
                (RADIX_LEAF_SPAN + 2, RADIX_LEAF_SPAN + 3),
            ]
        );
        assert_eq!(
            bits.extract_missing_runs(usize::MAX - 4, usize::MAX),
            [(usize::MAX - 2, usize::MAX - 1)]
        );

        let mut collected = Vec::new();
        bits.collect_range(0, RADIX_LEAF_SPAN + 80, &mut collected);
        let expected: Vec<usize> = ref_set.range(0..RADIX_LEAF_SPAN + 80).copied().collect();
        assert_eq!(collected, expected);
    }

    #[test]
    fn writes_into_and_asked_into_reuse_buffer_and_opening_empty_skips_guard_lock() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;

        // Holding `GUARD_TABLE` on this thread proves `opening(empty)` exits before locking it.
        {
            let _held = acquire_guards();
            opening(std::iter::empty());
        }

        const PAGES: usize = 4;
        // SAFETY: reserves and commits 4 write-watched 64 KiB pages owned exclusively by this test.
        let raw = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!raw.is_null(), "VirtualAlloc(MEM_WRITE_WATCH) failed");
        let base = raw as usize;
        let end = base + PAGES * PAGE;
        let p0 = base / PAGE;

        // Touch pages 0 and 2.
        // SAFETY: `raw` is committed PAGE_READWRITE for `PAGES * PAGE` bytes.
        unsafe {
            raw.cast::<u8>().write(0xAA);
            raw.cast::<u8>().add(2 * PAGE).write(0xBB);
        }

        let mut scratch: Vec<(usize, u64)> = Vec::with_capacity(32);
        scratch.push((0xDEAD, 999));
        let initial_ptr = scratch.as_ptr();
        let initial_cap = scratch.capacity();

        // Unprefetched `asked_into` clears prior contents and returns `None`.
        assert_eq!(asked_into(base, end, &mut scratch), None);
        assert!(scratch.is_empty());
        assert_eq!(asked(base, end), None);

        // `writes_into` populates in ascending page order reusing the exact allocation.
        let stamp = writes_into(base, end, &mut scratch).expect("write-watched range");
        assert_eq!(scratch.as_ptr(), initial_ptr);
        assert_eq!(scratch.capacity(), initial_cap);
        assert_eq!(scratch, [(p0, stamp), (p0 + 2, stamp)]);

        // Touch page 1, compare `writes` wrapper against subsequent `writes_into`.
        // SAFETY: `raw` is committed PAGE_READWRITE for `PAGES * PAGE` bytes.
        unsafe { raw.cast::<u8>().add(PAGE).write(0xCC) };
        let (stamp2, via_wrapper) = writes(base, end).expect("write-watched range");
        assert!(stamp2 > stamp);
        assert_eq!(
            via_wrapper,
            [(p0, stamp), (p0 + 1, stamp2), (p0 + 2, stamp)]
        );

        let stamp3 = writes_into(base, end, &mut scratch).expect("write-watched range");
        assert!(stamp3 > stamp2);
        assert_eq!(scratch, via_wrapper);
        assert_eq!(scratch.as_ptr(), initial_ptr);
        assert_eq!(scratch.capacity(), initial_cap);

        // A local prefetch owns only its batch. Coalescing preserves the
        // dirty stamps and teardown must leave no coverage behind.
        let spans = [(base, base + PAGE), (base + PAGE, end)];
        assert!(ask_ahead(&spans));
        assert_eq!(asked(base, end).unwrap().1, via_wrapper);
        ask_ahead_done();
        assert_eq!(asked(base, end), None);

        ask_once(&[(base, end)]);
        assert!(!ask_ahead(&spans));
        assert!(!ask_ahead(&[]));
        let mut skipped = 0;
        let prefetched = writes_into_counted(base, end, &mut scratch, || skipped += 1);
        assert!(snapshot_active());
        // Empty replacement must release the previous submission snapshot.
        ask_once(&[]);
        assert!(!snapshot_active());
        assert_eq!(asked(base, end), None);
        assert!(prefetched.is_some());
        assert_eq!(scratch, via_wrapper);
        assert_eq!(skipped, 1);

        EXPECT_NO_WATCH_LOCKS.set(true);
        ask_once(&[]);
        assert!(!ask_ahead(&spans[..1]));
        EXPECT_NO_WATCH_LOCKS.set(false);

        // The first CPU write after replacement must not hit stale coverage.
        // SAFETY: the last page is still committed and writable.
        unsafe { raw.cast::<u8>().add(3 * PAGE).write(0xDD) };
        let next = writes_into(base, end, &mut scratch).unwrap();
        assert!(next > prefetched.unwrap());
        assert_eq!(scratch.last(), Some(&(p0 + 3, next)));

        // SAFETY: frees the region allocated above.
        unsafe { VirtualFree(raw, 0, MEM_RELEASE) };
    }

    #[test]
    fn prefetch_remaining_uncovered_clips_gpu_owned_and_host_shelf_while_keeping_writable_subranges()
     {
        // High synthetic VA range isolated from real mappings and sibling tests.
        const BASE: usize = 0x0000_743C_5000_0000;
        const SPAN_LEN: usize = 6 * PAGE; // 6 x 64 KiB pages
        const OWNED_LO: usize = BASE + PAGE; // page 1..2 (GPU-owned taken buffer)
        const SHELF_LO: usize = BASE + 3 * PAGE; // page 3..4 (host readback shelf)
        const P0: usize = BASE / PAGE;

        assert!(crate::regions::take(OWNED_LO, PAGE));
        let h_shelf = crate::native_book::register_texture_readback(
            SHELF_LO as u64,
            PAGE as u64,
            "test::watch_p43c_shelf",
        );
        assert!(h_shelf.is_valid());

        let mut spans = PageSpanSet::default();
        let mut queried: Vec<(usize, usize)> = Vec::new();
        let runs = prefetch_remaining_uncovered(
            &mut spans,
            &[(BASE, BASE + SPAN_LEN)],
            |_| false,
            |lo_pg, hi_pg| {
                queried.push((lo_pg, hi_pg));
                true
            },
        );

        // GPU-owned page 1 and host-shelf page 3 MUST be clipped out; genuinely writable
        // pages 0, 2, and 4..6 MUST retain full watch coverage!
        let expected = vec![(P0, P0 + 1), (P0 + 2, P0 + 3), (P0 + 4, P0 + 6)];
        assert_eq!(queried, expected);
        assert_eq!(runs, expected);
        assert!(spans.covers(P0, P0 + 1));
        assert!(spans.covers(P0 + 2, P0 + 3));
        assert!(spans.covers(P0 + 4, P0 + 6));
        assert!(!spans.covers(P0 + 1, P0 + 2));
        assert!(!spans.covers(P0 + 3, P0 + 4));

        // Cleanup global state cleanly.
        assert!(crate::native_book::global_book().retire_handle(
            h_shelf,
            crate::native_book::FenceTicket::EMPTY,
            crate::native_book::global_retire_ring(),
        ));
        assert!(crate::regions::untake(OWNED_LO));
    }

    #[test]
    #[ignore = "benchmark, run by hand in release"]
    fn benchmark_gap_finder_and_coverage_search() {
        // A 174 MiB view heap: 2,784 blocks of 64 KiB, all clean or with three dirty.
        const HEAP_BLOCKS: usize = 2_784;
        const GUARD_ROUNDS: usize = 20_000;
        let all_clean: BTreeSet<usize> = (0..HEAP_BLOCKS).collect();
        let mut three_dirty = all_clean.clone();
        for dirty in [10, 1_392, 2_780] {
            three_dirty.remove(&dirty);
        }

        // Reference: walk every block against a sorted copy of the clean set.
        let walk_count = |clean: &BTreeSet<usize>| -> usize {
            let sorted: Vec<usize> = clean.range(0..HEAP_BLOCKS).copied().collect();
            let mut next = 0;
            let mut dirty_seen = 0;
            for blk in 0..HEAP_BLOCKS {
                while next < sorted.len() && sorted[next] < blk {
                    next += 1;
                }
                dirty_seen += usize::from(sorted.get(next) != Some(&blk));
            }
            dirty_seen
        };
        let timed = |work: &mut dyn FnMut() -> usize| {
            let begun = std::time::Instant::now();
            let total: usize = (0..GUARD_ROUNDS).map(|_| work()).sum();
            (total, begun.elapsed().as_secs_f64() * 1e3)
        };
        let dirty_blocks = |clean: &BTreeSet<usize>| -> usize {
            extract_missing_runs(std::hint::black_box(clean), 0, HEAP_BLOCKS)
                .iter()
                .map(|(a, b)| b - a)
                .sum()
        };
        let (walk_clean, walk_clean_ms) =
            timed(&mut || walk_count(std::hint::black_box(&all_clean)));
        let (runs_clean, runs_clean_ms) = timed(&mut || dirty_blocks(&all_clean));
        assert_eq!((walk_clean, runs_clean), (0, 0));
        let (walk_dirty, walk_dirty_ms) =
            timed(&mut || walk_count(std::hint::black_box(&three_dirty)));
        let (runs_dirty, runs_dirty_ms) = timed(&mut || dirty_blocks(&three_dirty));
        assert_eq!(walk_dirty, runs_dirty);

        // Coverage: binary search against a linear scan over 256 runs.
        let spans = spans_of(
            &(0..256)
                .map(|i| (i * 100, i * 100 + 80))
                .collect::<Vec<_>>(),
        );
        let lookups: Vec<(usize, usize)> = (0..1024)
            .map(|i| {
                let which_run = (i * 37) % 256;
                let (lo, hi) = if i % 5 == 0 { (85, 90) } else { (10, 40) };
                (which_run * 100 + lo, which_run * 100 + hi)
            })
            .collect();
        const QUERY_ROUNDS: usize = 4_000;
        let begun = std::time::Instant::now();
        let mut linear_hits = 0usize;
        for _ in 0..QUERY_ROUNDS {
            for &(lo, hi) in &lookups {
                let hit = std::hint::black_box(&spans.spans)
                    .iter()
                    .any(|&(a, b)| a <= lo && hi <= b);
                linear_hits += usize::from(hit);
            }
        }
        let linear_ms = begun.elapsed().as_secs_f64() * 1e3;
        let begun = std::time::Instant::now();
        let mut search_hits = 0usize;
        for _ in 0..QUERY_ROUNDS {
            for &(lo, hi) in &lookups {
                search_hits += usize::from(std::hint::black_box(&spans).covers(lo, hi));
            }
        }
        let search_ms = begun.elapsed().as_secs_f64() * 1e3;
        assert_eq!(linear_hits, search_hits);

        println!(
            "clean heap: walk {walk_clean_ms:.2} ms, runs {runs_clean_ms:.2} ms; three dirty: \
             walk {walk_dirty_ms:.2} ms, runs {runs_dirty_ms:.2} ms; coverage: linear \
             {linear_ms:.2} ms, search {search_ms:.2} ms"
        );
    }
}
