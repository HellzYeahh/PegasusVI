//! Where final ranges are kept: one ordered map per class behind a
//! read-write lock, plus each class's live span published for lock-free
//! probes.
//!
//! The two classes live in different parts of the address space (the
//! streaming arena, the write-combined heap). Most probes fall between or
//! outside both, so [`Index::may_meet`] answers them from the published
//! spans without the lock. The spans are guarded by a sequence counter: a
//! writer makes it odd before it changes the maps and even again once the
//! new spans are stored; a reader that sees it odd, or changed across its
//! loads, assumes a meeting and lets the locked path decide.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{self, AtomicU64, AtomicUsize};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::{FinalKind, FinalRange};

/// One class's live ranges summarised: how many, lowest start, highest end.
#[derive(Clone, Copy, Debug)]
pub(super) struct Extent {
    pub(super) live: usize,
    pub(super) low: usize,
    pub(super) high: usize,
}

impl Extent {
    pub(super) const NONE: Extent = Extent {
        live: 0,
        low: usize::MAX,
        high: 0,
    };

    fn meets(self, from: usize, to: usize) -> bool {
        self.live != 0 && to > self.low && from < self.high
    }
}

/// Ranges of both classes, each class by start.
pub(super) struct Lanes {
    by_class: [BTreeMap<usize, Arc<FinalRange>>; 2],
}

impl Lanes {
    fn lane(&self, class: FinalKind) -> &BTreeMap<usize, Arc<FinalRange>> {
        &self.by_class[class as usize]
    }

    /// Exact spans, from each lane's first and last range.
    pub(super) fn spans(&self) -> [Extent; 2] {
        self.by_class.each_ref().map(
            |lane| match (lane.first_key_value(), lane.last_key_value()) {
                (Some((&low, _)), Some((_, last))) => Extent {
                    live: lane.len(),
                    low,
                    high: last.hi,
                },
                _ => Extent::NONE,
            },
        )
    }

    /// Appends ranges of `lane` sharing a byte with `[from, to)` into `out`,
    /// in ascending address order, skipping allocation when the lane has no match.
    fn meeting_into(
        lane: &BTreeMap<usize, Arc<FinalRange>>,
        from: usize,
        to: usize,
        out: &mut Vec<Arc<FinalRange>>,
    ) {
        if !lane
            .range(..to)
            .next_back()
            .is_some_and(|(_, f)| f.hi > from)
        {
            return;
        }
        let start = out.len();
        // Ranges never overlap, so ends grow with starts.
        out.extend(
            lane.range(..to)
                .rev()
                .take_while(|(_, f)| f.hi > from)
                .map(|(_, f)| Arc::clone(f)),
        );
        out[start..].reverse();
    }

    /// Ranges of both classes that share a byte with `[from, to)`, lowest
    /// address first.
    pub(super) fn meeting(&self, from: usize, to: usize) -> Vec<Arc<FinalRange>> {
        let [a, b] = &self.by_class;
        let mut found = Vec::new();
        Self::meeting_into(a, from, to, &mut found);
        let from_a = found.len();
        Self::meeting_into(b, from, to, &mut found);
        if from_a != 0 && found.len() > from_a {
            found.sort_unstable_by_key(|f| f.lo);
        }
        found
    }

    pub(super) fn any_meeting(&self, from: usize, to: usize) -> bool {
        self.by_class.iter().any(|lane| {
            lane.range(..to)
                .next_back()
                .is_some_and(|(_, f)| f.hi > from)
        })
    }

    /// Raw `(lo, hi)` spans of live final ranges in both classes sharing a byte with
    /// `[from, to)`, ascending, without cloning `Arc<FinalRange>`.
    pub(super) fn meeting_spans(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        for lane in &self.by_class {
            if !lane
                .range(..to)
                .next_back()
                .is_some_and(|(_, f)| f.hi > from)
            {
                continue;
            }
            let start = found.len();
            found.extend(
                lane.range(..to)
                    .rev()
                    .take_while(|(_, f)| f.hi > from)
                    .map(|(_, f)| (f.lo, f.hi)),
            );
            found[start..].reverse();
        }
        if found.len() > 1 {
            found.sort_unstable_by_key(|&(lo, _)| lo);
        }
        found
    }

    /// Returns `true` iff live final ranges cover 100% of `[from, to)` without gaps.
    pub(super) fn covers_whole(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        // Fast single-lane check first (avoids allocating for the 99% single-range case).
        for lane in &self.by_class {
            if let Some((_, first)) = lane.range(..=from).next_back()
                && first.hi >= to
            {
                return true;
            }
        }
        let spans = self.meeting_spans(from, to);
        let mut cursor = from;
        for (lo, hi) in spans {
            if lo > cursor {
                return false;
            }
            cursor = cursor.max(hi);
            if cursor >= to {
                return true;
            }
        }
        cursor >= to
    }

    /// Whether byte `at` is in a range of `class`.
    fn holds(&self, class: FinalKind, at: usize) -> bool {
        self.lane(class)
            .range(..=at)
            .next_back()
            .is_some_and(|(_, f)| at < f.hi)
    }

    /// The range of `class` starting at `start`, if any.
    #[cfg(feature = "diagnostics")]
    pub(super) fn at(&self, class: FinalKind, start: usize) -> Option<&Arc<FinalRange>> {
        self.lane(class).get(&start)
    }

    fn take_meeting(&mut self, from: usize, to: usize) -> Vec<Arc<FinalRange>> {
        let taken = self.meeting(from, to);
        for range in &taken {
            self.by_class[range.class as usize].remove(&range.lo);
        }
        taken
    }

    /// The first range of either class starting at or after `at`.
    fn first_from(&self, at: usize) -> Option<&Arc<FinalRange>> {
        let [a, b] = &self.by_class;
        let candidates = [a.range(at..).next(), b.range(at..).next()];
        candidates
            .into_iter()
            .flatten()
            .map(|(_, f)| f)
            .min_by_key(|f| f.lo)
    }

    /// The ranges of `class` with origin `origin` that follow one another
    /// (in the order of both classes) from the first range at `origin` on.
    fn origin_run(&self, class: FinalKind, origin: usize) -> Vec<usize> {
        let mut starts = Vec::new();
        let mut cursor = origin;
        while let Some(next) = self.first_from(cursor) {
            if next.class != class || next.base != origin {
                break;
            }
            starts.push(next.lo);
            cursor = next.lo + 1;
        }
        starts
    }
}

/// The published spans and their sequence counter, on a cache line of
/// their own.
#[repr(align(64))]
struct Published {
    sequence: AtomicU64,
    /// Per class: live, low, high.
    words: [[AtomicUsize; 3]; 2],
}

impl Published {
    const fn new() -> Published {
        const fn empty() -> [AtomicUsize; 3] {
            [
                AtomicUsize::new(0),
                AtomicUsize::new(usize::MAX),
                AtomicUsize::new(0),
            ]
        }
        Published {
            sequence: AtomicU64::new(0),
            words: [empty(), empty()],
        }
    }

    /// Marks the spans as changing, before the maps change. The caller
    /// holds the write lock.
    fn open(&self) -> u64 {
        let even = self.sequence.load(Relaxed);
        debug_assert!(even.is_multiple_of(2));
        self.sequence.store(even.wrapping_add(1), Relaxed);
        atomic::fence(Release);
        even
    }

    /// Stores the new spans and makes the counter even again.
    fn close(&self, even: u64, spans: [Extent; 2]) {
        for (words, span) in self.words.iter().zip(spans) {
            words[0].store(span.live, Relaxed);
            words[1].store(span.low, Relaxed);
            words[2].store(span.high, Relaxed);
        }
        self.sequence.store(even.wrapping_add(2), Release);
    }

    /// The spans, unless a writer is at work.
    #[inline]
    fn spans(&self) -> Option<[Extent; 2]> {
        let before = self.sequence.load(Acquire);
        if before % 2 == 1 {
            return None;
        }
        // Plain loads, then one acquire fence pairing with `open`'s release
        // fence, then the counter again.
        let spans = self.words.each_ref().map(|w| Extent {
            live: w[0].load(Relaxed),
            low: w[1].load(Relaxed),
            high: w[2].load(Relaxed),
        });
        atomic::fence(Acquire);
        (self.sequence.load(Acquire) == before).then_some(spans)
    }
}

pub(super) struct Index {
    lanes: RwLock<Lanes>,
    published: Published,
}

impl Index {
    pub(super) const fn new() -> Index {
        Index {
            lanes: RwLock::new(Lanes {
                by_class: [BTreeMap::new(), BTreeMap::new()],
            }),
            published: Published::new(),
        }
    }

    pub(super) fn read(&self) -> RwLockReadGuard<'_, Lanes> {
        self.lanes
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, Lanes> {
        self.lanes
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Changes the maps with `change` between opening and closing the
    /// published spans.
    fn publish<T>(&self, lanes: &mut Lanes, change: impl FnOnce(&mut Lanes) -> T) -> T {
        let even = self.published.open();
        let out = change(lanes);
        self.published.close(even, lanes.spans());
        out
    }

    /// Whether `[from, to)` may meet a final range: false only when sure.
    #[inline]
    pub(super) fn may_meet(&self, from: usize, to: usize) -> bool {
        if to <= from {
            return false;
        }
        match self.published.spans() {
            None => true,
            Some(spans) => spans.iter().any(|s| s.meets(from, to)),
        }
    }

    /// [`Index::may_meet`] for one class.
    #[inline]
    pub(super) fn may_meet_class(&self, class: FinalKind, from: usize, to: usize) -> bool {
        if to <= from {
            return false;
        }
        self.published
            .spans()
            .is_none_or(|spans| spans[class as usize].meets(from, to))
    }

    #[inline]
    pub(super) fn in_class(&self, class: FinalKind, at: usize) -> bool {
        self.may_meet_class(class, at, at.saturating_add(1)) && self.read().holds(class, at)
    }

    /// Adds `entry`, taking out the ranges it overlaps; returns those.
    pub(super) fn insert_replacing(&self, entry: Arc<FinalRange>) -> Vec<Arc<FinalRange>> {
        let mut lanes = self.write();
        self.publish(&mut lanes, |lanes| {
            let gone = lanes.take_meeting(entry.lo, entry.hi);
            lanes.by_class[entry.class as usize].insert(entry.lo, entry);
            gone
        })
    }

    /// Takes out the ranges sharing a byte with `[from, to)`.
    pub(super) fn remove_overlapping(&self, from: usize, to: usize) -> Vec<Arc<FinalRange>> {
        let mut lanes = self.write();
        if !lanes.any_meeting(from, to) {
            return Vec::new();
        }
        self.publish(&mut lanes, |lanes| lanes.take_meeting(from, to))
    }

    /// Takes out the ranges of `class` with origin `origin`. A buffer's
    /// ranges lie in its own allocation, which starts at its origin, and
    /// the classes keep apart, so they follow one another from the first
    /// range at `origin`.
    pub(super) fn remove_origin(&self, class: FinalKind, origin: usize) -> Vec<Arc<FinalRange>> {
        let worth_looking = self
            .published
            .spans()
            .is_none_or(|s| s[class as usize].live != 0 && origin <= s[class as usize].high);
        if !worth_looking {
            return Vec::new();
        }
        let starts_there = |lanes: &Lanes| {
            lanes
                .first_from(origin)
                .is_some_and(|f| f.class == class && f.base == origin)
        };
        if !starts_there(&self.read()) {
            return Vec::new();
        }
        let mut lanes = self.write();
        if !starts_there(&lanes) {
            return Vec::new();
        }
        self.publish(&mut lanes, |lanes| {
            let run = lanes.origin_run(class, origin);
            run.iter()
                .filter_map(|start| lanes.by_class[class as usize].remove(start))
                .collect()
        })
    }

    /// The published spans (tests).
    #[cfg(test)]
    pub(super) fn published(&self) -> Option<[Extent; 2]> {
        self.published.spans()
    }

    /// Both classes' ranges in one map by start (tests).
    #[cfg(test)]
    pub(super) fn all(&self) -> BTreeMap<usize, Arc<FinalRange>> {
        let lanes = self.read();
        lanes
            .by_class
            .iter()
            .flat_map(|lane| lane.iter().map(|(&s, f)| (s, Arc::clone(f))))
            .collect()
    }
}
