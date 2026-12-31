//! The memory the GPU owns: the alias pool's reservation and the buffers
//! taken from the write-combined heap.
//!
//! The two kinds are kept in two maps by start. No range of either meets a
//! range of the other or of its own kind, so the range an address lies in is
//! the last one starting at or below it in one of the two maps. Beside the
//! maps, a sequence lock publishes per kind how many ranges there are and the
//! span from the first start to the last end. Most questions are answered
//! from that alone: with no range of a kind, or an address outside its span,
//! the kind is out; with exactly one range, the span is that range. Only an
//! address inside the span of several ranges takes the read lock.

use super::Labels;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::atomic::{self, AtomicU64, AtomicUsize};
use std::sync::{RwLock, RwLockReadGuard};

/// A buffer taken from the write-combined heap.
#[derive(Clone, Copy)]
pub(super) struct Taken {
    pub(super) end: usize,
    /// The frame it was taken in, said with whatever reads it wrongly.
    pub(super) frame: u64,
}

/// The owned ranges by start.
pub(super) struct Book {
    /// The alias pool: start to end.
    pub(super) pool: BTreeMap<usize, usize>,
    pub(super) taken: BTreeMap<usize, Taken>,
}

/// One kind's count of ranges and the span from its first start to its
/// last end (`lo` above `hi` when there are none).
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(super) struct Extent {
    pub(super) count: usize,
    pub(super) lo: usize,
    pub(super) hi: usize,
}

/// What an [`Extent`] says about a question.
#[derive(PartialEq, Eq)]
enum Verdict {
    No,
    Yes,
    /// Inside the span of several ranges: the maps must be asked.
    Look,
}

impl Extent {
    // Reading a span as one range.
    const NONE: Extent = Extent {
        count: 0,
        lo: usize::MAX,
        hi: 0,
    };

    /// `hit` is the question asked of the span as if it were one range.
    #[inline(always)]
    fn verdict(self, hit: bool) -> Verdict {
        match (self.count, hit) {
            (0, _) | (_, false) => Verdict::No,
            (1, true) => Verdict::Yes,
            _ => Verdict::Look,
        }
    }

    #[inline(always)]
    fn covers(self, at: usize, end: usize) -> bool {
        self.lo <= at && end <= self.hi
    }

    #[inline(always)]
    fn crosses(self, at: usize, end: usize) -> bool {
        self.lo < end && at < self.hi
    }
}

/// The end of a question about `[at, at + len)`: a `len` of 0 asks about
/// the byte at `at`.
#[inline(always)]
fn stretch(at: usize, len: usize) -> usize {
    at.saturating_add(len.max(1))
}

impl Book {
    pub(super) const fn new() -> Self {
        Self {
            pool: BTreeMap::new(),
            taken: BTreeMap::new(),
        }
    }

    fn spans(&self) -> [Extent; 2] {
        let pool = match (self.pool.first_key_value(), self.pool.last_key_value()) {
            (Some((&lo, _)), Some((_, &hi))) => Extent {
                count: self.pool.len(),
                lo,
                hi,
            },
            _ => Extent::NONE,
        };
        let taken = match (self.taken.first_key_value(), self.taken.last_key_value()) {
            (Some((&lo, _)), Some((_, last))) => Extent {
                count: self.taken.len(),
                lo,
                hi: last.end,
            },
            _ => Extent::NONE,
        };
        [pool, taken]
    }

    /// Whether one owned range holds all of `[at, end)`.
    pub(super) fn covers(&self, at: usize, end: usize) -> bool {
        self.pool
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &stop)| end <= stop)
            || self.taken_covers(at, end)
    }

    fn taken_covers(&self, at: usize, end: usize) -> bool {
        self.taken
            .range(..=at)
            .next_back()
            .is_some_and(|(_, buffer)| end <= buffer.end)
    }

    /// The pool's ranges sharing a byte with `[at, end)`, highest first.
    pub(super) fn pool_crossing(
        &self,
        at: usize,
        end: usize,
    ) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pool
            .range(..end)
            .rev()
            .take_while(move |(_, stop)| **stop > at)
            .map(|(&lo, &hi)| (lo, hi))
    }

    /// The taken buffers sharing a byte with `[at, end)`, highest first.
    pub(super) fn taken_crossing(
        &self,
        at: usize,
        end: usize,
    ) -> impl Iterator<Item = (usize, Taken)> + '_ {
        self.taken
            .range(..end)
            .rev()
            .take_while(move |(_, buffer)| buffer.end > at)
            .map(|(&lo, &buffer)| (lo, buffer))
    }

    pub(super) fn crosses(&self, at: usize, end: usize) -> bool {
        self.pool_crossing(at, end).next().is_some()
            || self.taken_crossing(at, end).next().is_some()
    }

    /// Takes the buffer `[start, end)` taken in `frame` unless it meets an
    /// owned range.
    pub(super) fn take(&mut self, start: usize, end: usize, frame: u64) -> bool {
        if self.crosses(start, end) {
            return false;
        }
        self.taken.insert(start, Taken { end, frame });
        true
    }
}

/// The two spans under a sequence lock of their own, a field each, in one
/// cache line: the stamp is odd while a change is published, and a reader
/// keeps what it read only if the stamp was even and stayed the same.
#[repr(C, align(64))]
struct SpanBoard {
    stamp: AtomicU64,
    pool: [AtomicUsize; 3],
    taken: [AtomicUsize; 3],
}

impl SpanBoard {
    const fn new() -> Self {
        Self {
            stamp: AtomicU64::new(0),
            pool: [const { AtomicUsize::new(0) }; 3],
            taken: [const { AtomicUsize::new(0) }; 3],
        }
    }

    /// Publishes the spans; callers hold the maps' write lock, so posts
    /// never overlap.
    fn post(&self, [pool, taken]: [Extent; 2]) {
        let odd = self.stamp.load(Relaxed).wrapping_add(1);
        self.stamp.store(odd, Relaxed);
        atomic::fence(Release);
        for (cells, span) in [(&self.pool, pool), (&self.taken, taken)] {
            cells[0].store(span.count, Relaxed);
            cells[1].store(span.lo, Relaxed);
            cells[2].store(span.hi, Relaxed);
        }
        self.stamp.store(odd.wrapping_add(1), Release);
    }

    #[inline(always)]
    fn look(&self) -> Option<[Extent; 2]> {
        let before = self.stamp.load(Acquire);
        if before & 1 == 1 {
            return None;
        }
        let read = |c: &[AtomicUsize; 3]| Extent {
            count: c[0].load(Relaxed),
            lo: c[1].load(Relaxed),
            hi: c[2].load(Relaxed),
        };
        let seen = [read(&self.pool), read(&self.taken)];
        atomic::fence(Acquire);
        (self.stamp.load(Acquire) == before).then_some(seen)
    }
}

/// Capacity of the lock-free sorted range snapshot for alias pool ranges.
const POOL_SNAP_CAP: usize = 32;
/// Capacity of the lock-free sorted range snapshot for taken WC-heap buffers.
const TAKEN_SNAP_CAP: usize = 1024;
/// Sentinel stored in [`RangeSeq::count`] when the live map exceeds `CAP`.
const OVERFLOW: usize = usize::MAX;

/// Lock-free sequence-locked sorted array of disjoint `[start, end)` ranges.
///
/// Writers are serialized under `Owned::book`'s write lock. Readers perform
/// wait-free binary search over `starts` with zero lock or RMW traffic and
/// validate the sequence stamp before trusting any answer (falling back to the
/// `RwLock<Book>` only on concurrent writes or overflow past `CAP`).
#[repr(C, align(64))]
struct RangeSeq<const CAP: usize> {
    stamp: AtomicU64,
    count: AtomicUsize,
    starts: [AtomicUsize; CAP],
    ends: [AtomicUsize; CAP],
}

impl<const CAP: usize> RangeSeq<CAP> {
    const fn new() -> Self {
        Self {
            stamp: AtomicU64::new(0),
            count: AtomicUsize::new(0),
            starts: [const { AtomicUsize::new(0) }; CAP],
            ends: [const { AtomicUsize::new(0) }; CAP],
        }
    }

    /// Publishes sorted disjoint `(start, end)` pairs under the book write lock.
    /// Skips bumping the stamp completely when the published snapshot is unchanged.
    fn publish<I>(&self, iter: I)
    where
        I: ExactSizeIterator<Item = (usize, usize)>,
    {
        let len = iter.len();
        let prev = self.count.load(Relaxed);
        if len > CAP {
            if prev == OVERFLOW {
                return;
            }
            let odd = self.stamp.load(Relaxed).wrapping_add(1);
            self.stamp.store(odd, Relaxed);
            atomic::fence(Release);
            self.count.store(OVERFLOW, Relaxed);
            self.stamp.store(odd.wrapping_add(1), Release);
            return;
        }

        // Fast no-op check when the other kind was edited: scan until the first
        // difference before opening the seqlock write window.
        let mut opened_stamp: Option<u64> = None;
        let open = |opened: &mut Option<u64>| {
            if opened.is_none() {
                let odd = self.stamp.load(Relaxed).wrapping_add(1);
                self.stamp.store(odd, Relaxed);
                atomic::fence(Release);
                *opened = Some(odd);
            }
        };

        if prev != len {
            open(&mut opened_stamp);
            self.count.store(len, Relaxed);
        }

        for (i, (lo, hi)) in iter.enumerate() {
            if opened_stamp.is_none()
                && self.starts[i].load(Relaxed) == lo
                && self.ends[i].load(Relaxed) == hi
            {
                continue;
            }
            open(&mut opened_stamp);
            if self.starts[i].load(Relaxed) != lo {
                self.starts[i].store(lo, Relaxed);
            }
            if self.ends[i].load(Relaxed) != hi {
                self.ends[i].store(hi, Relaxed);
            }
        }

        if let Some(odd) = opened_stamp {
            self.stamp.store(odd.wrapping_add(1), Release);
        }
    }

    /// First index in `0..len` with `starts[idx] > target` (bounded, panic-free
    /// even under torn relaxed reads).
    #[inline(always)]
    fn upper_bound(&self, len: usize, target: usize) -> usize {
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.starts[mid].load(Relaxed) <= target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// First index in `0..len` with `starts[idx] >= target`.
    #[inline(always)]
    fn lower_bound(&self, len: usize, target: usize) -> usize {
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.starts[mid].load(Relaxed) < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    #[inline(always)]
    fn read<R>(&self, look: impl FnOnce(usize) -> R) -> Option<R> {
        let before = self.stamp.load(Acquire);
        if before & 1 == 1 {
            return None;
        }
        let len = self.count.load(Relaxed);
        if len > CAP {
            return None;
        }
        let seen = look(len);
        atomic::fence(Acquire);
        (self.stamp.load(Relaxed) == before).then_some(seen)
    }

    /// Whether one range holds all of `[at, end)`.
    #[inline(always)]
    fn covers(&self, at: usize, end: usize) -> Option<bool> {
        self.read(|len| {
            let idx = self.upper_bound(len, at);
            if idx == 0 {
                return false;
            }
            let i = idx - 1;
            self.starts[i].load(Relaxed) <= at && end <= self.ends[i].load(Relaxed)
        })
    }

    /// Whether any range shares a byte with `[at, end)`.
    #[inline(always)]
    fn crosses(&self, at: usize, end: usize) -> Option<bool> {
        self.read(|len| {
            let idx = self.lower_bound(len, end);
            if idx == 0 {
                return false;
            }
            let i = idx - 1;
            self.starts[i].load(Relaxed) < end && self.ends[i].load(Relaxed) > at
        })
    }

    /// The single range holding `address`, if any.
    #[inline(always)]
    fn range_of(&self, address: usize) -> Option<Option<(usize, usize)>> {
        self.read(|len| {
            let idx = self.upper_bound(len, address);
            if idx == 0 {
                return None;
            }
            let i = idx - 1;
            let lo = self.starts[i].load(Relaxed);
            let hi = self.ends[i].load(Relaxed);
            (lo <= address && address < hi).then_some((lo, hi))
        })
    }

    /// Starts of ranges crossing `[at, end)`, highest first.
    fn crossing_starts_rev(&self, at: usize, end: usize) -> Option<Vec<usize>> {
        self.read(|len| {
            let mut idx = self.lower_bound(len, end);
            if idx == 0 || self.ends[idx - 1].load(Relaxed) <= at {
                return Vec::new();
            }
            let mut out = Vec::new();
            while idx > 0 {
                idx -= 1;
                let hi = self.ends[idx].load(Relaxed);
                if hi <= at {
                    break;
                }
                let lo = self.starts[idx].load(Relaxed);
                if lo < end {
                    out.push(lo);
                }
            }
            out
        })
    }

    /// Ranges crossing `[at, end)`, ascending.
    fn crossing_ranges_asc(&self, at: usize, end: usize) -> Option<Vec<(usize, usize)>> {
        self.read(|len| {
            let idx = self.lower_bound(len, end);
            if idx == 0 || self.ends[idx - 1].load(Relaxed) <= at {
                return Vec::new();
            }
            let mut first = idx;
            while first > 0 {
                if self.ends[first - 1].load(Relaxed) <= at {
                    break;
                }
                first -= 1;
            }
            let mut out = Vec::with_capacity(idx - first);
            for i in first..idx {
                let lo = self.starts[i].load(Relaxed);
                let hi = self.ends[i].load(Relaxed);
                if lo < end && hi > at {
                    out.push((lo, hi));
                }
            }
            out
        })
    }

    /// Every published range, ascending.
    fn all_ranges(&self) -> Option<Vec<(usize, usize)>> {
        self.read(|len| {
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                out.push((self.starts[i].load(Relaxed), self.ends[i].load(Relaxed)));
            }
            out
        })
    }
}

/// The owned ranges with their published spans and lock-free sorted range directories.
pub(super) struct Owned {
    book: RwLock<Book>,
    /// Pool count, low, high; taken count, low, high (single cache line L0 filter).
    spans: SpanBoard,
    /// Lock-free sorted range directory for alias pool segments.
    pool_seq: RangeSeq<POOL_SNAP_CAP>,
    /// Lock-free sorted range directory for taken write-combined heap buffers.
    taken_seq: RangeSeq<TAKEN_SNAP_CAP>,
}

impl Owned {
    pub(super) const fn new() -> Self {
        Self {
            book: RwLock::new(Book::new()),
            spans: SpanBoard::new(),
            pool_seq: RangeSeq::new(),
            taken_seq: RangeSeq::new(),
        }
    }

    pub(super) fn book(&self) -> RwLockReadGuard<'_, Book> {
        self.book.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Changes the maps through `change`, then publishes their sorted seqlock
    /// directories and summary spans.
    pub(super) fn edit<R>(&self, change: impl FnOnce(&mut Book) -> R) -> R {
        let mut book = self.book.write().unwrap_or_else(|e| e.into_inner());
        let out = change(&mut book);
        // Publish directories BEFORE summary spans so any reader observing
        // `Verdict::Look` from `spans` sees up-to-date range snapshots.
        self.pool_seq
            .publish(book.pool.iter().map(|(&lo, &hi)| (lo, hi)));
        self.taken_seq
            .publish(book.taken.iter().map(|(&lo, buf)| (lo, buf.end)));
        let [pool, taken] = book.spans();
        self.spans.post([pool, taken]);
        out
    }

    /// The published spans, pool first; `None` during a change.
    #[inline]
    #[cfg(test)]
    pub(super) fn spans(&self) -> Option<[Extent; 2]> {
        self.spans.look()
    }

    /// What `judge` makes of the published spans (pool, taken); `None`
    /// during a change.
    #[inline(always)]
    fn judged<R>(&self, judge: impl FnOnce(Extent, Extent) -> R) -> Option<R> {
        self.spans.look().map(|[pool, taken]| judge(pool, taken))
    }

    #[inline(always)]
    pub(super) fn owned(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        if let Some([pool, taken]) = self.spans.look() {
            let pool_v = pool.verdict(pool.covers(at, end));
            let taken_v = taken.verdict(taken.covers(at, end));
            if pool_v == Verdict::Yes || taken_v == Verdict::Yes {
                return true;
            }
            if pool_v == Verdict::No && taken_v == Verdict::No {
                return false;
            }
            let pool_hit = match pool_v {
                Verdict::No => Some(false),
                Verdict::Yes => Some(true),
                Verdict::Look => self.pool_seq.covers(at, end),
            };
            if pool_hit == Some(true) {
                return true;
            }
            let taken_hit = match taken_v {
                Verdict::No => Some(false),
                Verdict::Yes => Some(true),
                Verdict::Look => self.taken_seq.covers(at, end),
            };
            if let (Some(p), Some(t)) = (pool_hit, taken_hit) {
                return p || t;
            }
        }
        self.book().covers(at, end)
    }

    #[inline(always)]
    pub(super) fn touches_owned(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        if let Some([pool, taken]) = self.spans.look() {
            let pool_v = pool.verdict(pool.crosses(at, end));
            let taken_v = taken.verdict(taken.crosses(at, end));
            if pool_v == Verdict::Yes || taken_v == Verdict::Yes {
                return true;
            }
            if pool_v == Verdict::No && taken_v == Verdict::No {
                return false;
            }
            let pool_hit = match pool_v {
                Verdict::No => Some(false),
                Verdict::Yes => Some(true),
                Verdict::Look => self.pool_seq.crosses(at, end),
            };
            if pool_hit == Some(true) {
                return true;
            }
            let taken_hit = match taken_v {
                Verdict::No => Some(false),
                Verdict::Yes => Some(true),
                Verdict::Look => self.taken_seq.crosses(at, end),
            };
            if let (Some(p), Some(t)) = (pool_hit, taken_hit) {
                return p || t;
            }
        }
        self.book().crosses(at, end)
    }

    #[inline(always)]
    pub(super) fn touches_taken(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        match self.judged(|_, t| t.verdict(t.crosses(at, end))) {
            Some(Verdict::No) => false,
            Some(Verdict::Yes) => true,
            Some(Verdict::Look) => self
                .taken_seq
                .crosses(at, end)
                .unwrap_or_else(|| self.book().taken_crossing(at, end).next().is_some()),
            None => self.book().taken_crossing(at, end).next().is_some(),
        }
    }

    #[inline(always)]
    pub(super) fn in_taken(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        match self.judged(|_, t| t.verdict(t.covers(at, end))) {
            Some(Verdict::No) => false,
            Some(Verdict::Yes) => true,
            Some(Verdict::Look) => self
                .taken_seq
                .covers(at, end)
                .unwrap_or_else(|| self.book().taken_covers(at, end)),
            None => self.book().taken_covers(at, end),
        }
    }

    pub(super) fn taken_meeting(&self, at: usize, len: usize) -> Vec<usize> {
        let end = stretch(at, len);
        match self.judged(|_, t| (t, t.verdict(t.crosses(at, end)))) {
            Some((_, Verdict::No)) => Vec::new(),
            Some((t, Verdict::Yes)) => vec![t.lo],
            Some((_, Verdict::Look)) => {
                self.taken_seq
                    .crossing_starts_rev(at, end)
                    .unwrap_or_else(|| {
                        self.book()
                            .taken_crossing(at, end)
                            .map(|(lo, _)| lo)
                            .collect()
                    })
            }
            None => self
                .book()
                .taken_crossing(at, end)
                .map(|(lo, _)| lo)
                .collect(),
        }
    }

    /// The taken GPU-owned spans `[lo, hi)` sharing a byte with `[at, at + len)`, ascending.
    pub(super) fn taken_ranges_meeting(&self, at: usize, len: usize) -> Vec<(usize, usize)> {
        let end = stretch(at, len);
        match self.judged(|_, t| (t, t.verdict(t.crosses(at, end)))) {
            Some((_, Verdict::No)) => Vec::new(),
            Some((t, Verdict::Yes)) => vec![(t.lo, t.hi)],
            Some((_, Verdict::Look)) => {
                self.taken_seq
                    .crossing_ranges_asc(at, end)
                    .unwrap_or_else(|| {
                        let mut ranges: Vec<(usize, usize)> = self
                            .book()
                            .taken_crossing(at, end)
                            .map(|(lo, buf)| (lo, buf.end))
                            .collect();
                        ranges.reverse();
                        ranges
                    })
            }
            None => {
                let mut ranges: Vec<(usize, usize)> = self
                    .book()
                    .taken_crossing(at, end)
                    .map(|(lo, buf)| (lo, buf.end))
                    .collect();
                ranges.reverse();
                ranges
            }
        }
    }

    /// All GPU-owned byte spans `[lo, hi)` (both alias pool and taken WC-heap buffers)
    /// sharing a byte with `[at, at + len)`, ascending.
    pub(super) fn owned_ranges_meeting(&self, at: usize, len: usize) -> Vec<(usize, usize)> {
        let end = stretch(at, len);
        let mut out = Vec::new();
        if let Some([pool, taken]) = self.spans.look() {
            let pool_v = pool.verdict(pool.crosses(at, end));
            let taken_v = taken.verdict(taken.crosses(at, end));
            if pool_v == Verdict::No && taken_v == Verdict::No {
                return out;
            }
            let pool_ranges = match pool_v {
                Verdict::No => Some(Vec::new()),
                Verdict::Yes => Some(vec![(pool.lo, pool.hi)]),
                Verdict::Look => self.pool_seq.crossing_ranges_asc(at, end),
            };
            let taken_ranges = match taken_v {
                Verdict::No => Some(Vec::new()),
                Verdict::Yes => Some(vec![(taken.lo, taken.hi)]),
                Verdict::Look => self.taken_seq.crossing_ranges_asc(at, end),
            };
            if let (Some(mut p), Some(mut t)) = (pool_ranges, taken_ranges) {
                if p.is_empty() {
                    return t;
                }
                if t.is_empty() {
                    return p;
                }
                p.append(&mut t);
                p.sort_unstable_by_key(|&(lo, _)| lo);
                return p;
            }
        }
        let book = self.book();
        out.extend(book.pool_crossing(at, end));
        out.extend(book.taken_crossing(at, end).map(|(lo, buf)| (lo, buf.end)));
        out.sort_unstable_by_key(|&(lo, _)| lo);
        out
    }

    pub(super) fn pool_ranges(&self) -> Vec<(usize, usize)> {
        match self.judged(|p, _| (p, p.verdict(true))) {
            Some((_, Verdict::No)) => Vec::new(),
            Some((p, Verdict::Yes)) => vec![(p.lo, p.hi)],
            Some((_, Verdict::Look)) => self
                .pool_seq
                .all_ranges()
                .unwrap_or_else(|| self.book().pool.iter().map(|(&lo, &hi)| (lo, hi)).collect()),
            None => self.book().pool.iter().map(|(&lo, &hi)| (lo, hi)).collect(),
        }
    }

    #[inline]
    pub(super) fn pool_range_of(&self, address: usize) -> Option<(usize, usize)> {
        match self.judged(|p, _| (p, p.verdict(p.lo <= address && address < p.hi))) {
            Some((_, Verdict::No)) => None,
            Some((p, Verdict::Yes)) => Some((p.lo, p.hi)),
            Some((_, Verdict::Look)) => self.pool_seq.range_of(address).unwrap_or_else(|| {
                self.book()
                    .pool
                    .range(..=address)
                    .next_back()
                    .filter(|(_, stop)| address < **stop)
                    .map(|(&lo, &hi)| (lo, hi))
            }),
            None => self
                .book()
                .pool
                .range(..=address)
                .next_back()
                .filter(|(_, stop)| address < **stop)
                .map(|(&lo, &hi)| (lo, hi)),
        }
    }
}

/// The owned ranges of the process.
pub(super) static OWNED: Owned = Owned::new();

/// Placements of the alias pool the title made (each reservation of it).
pub(super) static PLACEMENTS: AtomicU64 = AtomicU64::new(0);
/// The buffers taken at present and the bytes they span.
pub(super) static TAKEN_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static TAKEN_BYTES: AtomicU64 = AtomicU64::new(0);

/// A reservation of `[base, base + len)` as it bears on the pool. The
/// pool's own reservation becomes the pool, and every range of an earlier
/// placement goes: the title releases one pool before it reserves the next
/// (a frame reset, a rebuild), which we do not see. Any other reservation
/// whose address we chose (not a part of one the title placed itself) cuts
/// the pool's ranges it lies over: those addresses were given back. Taken
/// buffers lie in the write-combined heap, which is never given back.
pub(super) fn place(origin: usize, size: usize, labels: Labels, title_placed: bool) {
    let pool = labels.is_pool();
    if title_placed && !pool {
        return;
    }
    let end = origin.saturating_add(size);
    if pool {
        PLACEMENTS.fetch_add(1, Relaxed);
        OWNED.edit(|book| {
            // Inside what is owned already: the same pool again.
            if book.covers(origin, end) {
                return;
            }
            for (lo, hi) in std::mem::take(&mut book.pool) {
                tracing::debug!(
                    origin = format_args!("{lo:#x}"),
                    size = format_args!("{:#x}", hi - lo),
                    "alias pool: an earlier placement is gone, the title placed its next pool"
                );
            }
            book.pool.insert(origin, end);
            tracing::debug!(
                origin = format_args!("{origin:#x}"),
                size = format_args!("{size:#x}"),
                "alias pool: reserved now (its memory belongs to the GPU)"
            );
        });
        return;
    }
    OWNED.edit(|book| {
        if book.pool.is_empty() {
            return;
        }
        let cut: Vec<(usize, usize)> = book.pool_crossing(origin, end).collect();
        for (lo, hi) in cut {
            tracing::debug!(
                origin = format_args!("{lo:#x}"),
                size = format_args!("{:#x}", hi - lo),
                over = format_args!("{origin:#x}+{size:#x}"),
                "alias pool: part of it is gone, another reservation was made over it"
            );
            book.pool.remove(&lo);
            if lo < origin {
                book.pool.insert(lo, origin);
            }
            if end < hi {
                book.pool.insert(end, hi);
            }
        }
    });
}

/// Takes `[start, start + len)` for the GPU unless any of it is owned
/// already or the range is empty or wraps.
pub(super) fn take(start: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let took = OWNED.edit(|book| book.take(start, end, crate::frame::frame_index()));
    if took {
        TAKEN_COUNT.fetch_add(1, Relaxed);
        TAKEN_BYTES.fetch_add(len as u64, Relaxed);
    }
    took
}

/// Gives back the buffer taken at `start`; false if none was.
pub(super) fn untake(start: usize) -> bool {
    let Some(buffer) = OWNED.edit(|book| book.taken.remove(&start)) else {
        return false;
    };
    TAKEN_COUNT.fetch_sub(1, Relaxed);
    TAKEN_BYTES.fetch_sub((buffer.end - start) as u64, Relaxed);
    true
}

/// For a log line: the taken buffers sharing a byte with `[at, at + len)`,
/// lowest first, each with its range and the frame it was taken in.
pub(super) fn taken_met(at: usize, len: usize) -> String {
    let book = OWNED.book();
    let lowest_first: Vec<(usize, Taken)> = book
        .taken
        .range(..stretch(at, len))
        .filter(|(_, b)| b.end > at)
        .map(|(&lo, &b)| (lo, b))
        .collect();
    let mut line = String::new();
    for (lo, buffer) in lowest_first {
        let gap = if line.is_empty() { "" } else { ", " };
        line += &format!(
            "{gap}{lo:#x}+{:#x} taken in frame {}",
            buffer.end - lo,
            buffer.frame
        );
    }
    line
}
