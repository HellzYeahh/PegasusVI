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

/// The owned ranges with their published spans.
pub(super) struct Owned {
    book: RwLock<Book>,
    /// Pool count, low, high; taken count, low, high.
    spans: SpanBoard,
}

impl Owned {
    pub(super) const fn new() -> Self {
        Self {
            book: RwLock::new(Book::new()),
            spans: SpanBoard::new(),
        }
    }

    pub(super) fn book(&self) -> RwLockReadGuard<'_, Book> {
        self.book.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Changes the maps through `change`, then publishes their new spans.
    pub(super) fn edit<R>(&self, change: impl FnOnce(&mut Book) -> R) -> R {
        let mut book = self.book.write().unwrap_or_else(|e| e.into_inner());
        let out = change(&mut book);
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
        let quick = self.judged(|pool, taken| {
            let (in_pool, in_taken) = (pool.covers(at, end), taken.covers(at, end));
            let single = (pool.count == 1 && in_pool) || (taken.count == 1 && in_taken);
            let ask = (pool.count > 1 && in_pool) || (taken.count > 1 && in_taken);
            if single {
                Some(true)
            } else {
                (!ask).then_some(false)
            }
        });
        if let Some(Some(known)) = quick {
            return known;
        }
        self.book().covers(at, end)
    }

    #[inline(always)]
    pub(super) fn touches_owned(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        let quick = self.judged(|pool, taken| {
            let (in_pool, in_taken) = (pool.crosses(at, end), taken.crosses(at, end));
            let single = (pool.count == 1 && in_pool) || (taken.count == 1 && in_taken);
            let ask = (pool.count > 1 && in_pool) || (taken.count > 1 && in_taken);
            if single {
                Some(true)
            } else {
                (!ask).then_some(false)
            }
        });
        if let Some(Some(known)) = quick {
            return known;
        }
        self.book().crosses(at, end)
    }

    #[inline(always)]
    pub(super) fn touches_taken(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        match self.judged(|_, t| t.verdict(t.crosses(at, end))) {
            Some(Verdict::No) => false,
            Some(Verdict::Yes) => true,
            _ => self.book().taken_crossing(at, end).next().is_some(),
        }
    }

    #[inline(always)]
    pub(super) fn in_taken(&self, at: usize, len: usize) -> bool {
        let end = stretch(at, len);
        match self.judged(|_, t| t.verdict(t.covers(at, end))) {
            Some(Verdict::No) => false,
            Some(Verdict::Yes) => true,
            _ => self.book().taken_covers(at, end),
        }
    }

    pub(super) fn taken_meeting(&self, at: usize, len: usize) -> Vec<usize> {
        let end = stretch(at, len);
        match self.judged(|_, t| (t, t.verdict(t.crosses(at, end)))) {
            Some((_, Verdict::No)) => Vec::new(),
            Some((t, Verdict::Yes)) => vec![t.lo],
            _ => self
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
            _ => {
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

    pub(super) fn pool_ranges(&self) -> Vec<(usize, usize)> {
        match self.judged(|p, _| (p, p.verdict(true))) {
            Some((_, Verdict::No)) => Vec::new(),
            Some((p, Verdict::Yes)) => vec![(p.lo, p.hi)],
            _ => self.book().pool.iter().map(|(&lo, &hi)| (lo, hi)).collect(),
        }
    }

    #[inline]
    pub(super) fn pool_range_of(&self, address: usize) -> Option<(usize, usize)> {
        match self.judged(|p, _| (p, p.verdict(p.lo <= address && address < p.hi))) {
            Some((_, Verdict::No)) => None,
            Some((p, Verdict::Yes)) => Some((p.lo, p.hi)),
            _ => self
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
