//! Small lists kept on the stack, and the interval arithmetic on title
//! addresses the feed does with them.
//!
//! An announcement is cut around the card's own ranges (two to four of
//! them, frame heaps 4 and 5), so it nearly always becomes a handful of
//! pieces. Those pieces, and the copies into upload memory they turn into,
//! live in a [`Few`]: the first `N` sit inline and only a longer list
//! touches the allocator, which matters because the cutting happens under
//! the feed's lock.

/// Up to `N` values inline, then a vector for the rest. Values come back
/// in the order they were added.
pub(super) struct Few<T: Copy, const N: usize> {
    inline: [Option<T>; N],
    stored: usize,
    pub(super) overflow: Vec<T>,
}

impl<T: Copy, const N: usize> Few<T, N> {
    #[inline]
    pub(super) const fn new() -> Self {
        Few {
            inline: [None; N],
            stored: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn add(&mut self, value: T) {
        match self.inline.get_mut(self.stored) {
            Some(slot) => {
                *slot = Some(value);
                self.stored += 1;
            }
            None => self.overflow.push(value),
        }
    }

    /// The values in order, borrowed.
    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.inline.iter().flatten().chain(self.overflow.iter())
    }

    /// The values in order, taken.
    #[inline]
    pub(super) fn into_values(self) -> impl Iterator<Item = T> {
        self.inline.into_iter().flatten().chain(self.overflow)
    }
}

/// The pieces of an address interval left once some ranges are taken out.
pub(super) type Gaps = Few<(usize, usize), 4>;

/// `[from, to)` with every range of `holes` taken out, lowest first.
/// Callers pass holes sorted and pairwise apart, as [`joined`] leaves them,
/// but any list gives the same answer as it always has: the holes are
/// walked in order, each one ending at or before the cut so far is passed
/// over, and the walk stops at the first hole starting at or past `to`.
pub(super) fn outside(from: usize, to: usize, holes: &[(usize, usize)]) -> Gaps {
    let mut gaps = Gaps::new();
    if from >= to {
        return gaps;
    }
    // Wholly before the first hole or after the last one: nothing is cut.
    let untouched = match (holes.first(), holes.last()) {
        (Some(first), Some(last)) => to <= first.0 || from >= last.1,
        _ => true,
    };
    if untouched {
        gaps.add((from, to));
        return gaps;
    }
    let mut cursor = from;
    for &(hole_start, hole_end) in holes {
        if hole_end <= cursor {
            continue;
        }
        if hole_start >= to {
            break;
        }
        if hole_start > cursor {
            gaps.add((cursor, hole_start));
        }
        cursor = cursor.max(hole_end);
        if cursor >= to {
            break;
        }
    }
    if cursor < to {
        gaps.add((cursor, to));
    }
    gaps
}

/// `ranges` with the empty ones dropped, sorted, and those that overlap or
/// touch merged into one: the form [`outside`] expects.
pub(super) fn joined(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut list: Vec<(usize, usize)> = ranges.iter().filter(|r| r.0 < r.1).copied().collect();
    list.sort_unstable();
    // `dedup_by` hands over (later, kept): a later range that starts within
    // or right after the kept one widens it and goes.
    list.dedup_by(|later, kept| {
        let meets = later.0 <= kept.1;
        if meets && later.1 > kept.1 {
            kept.1 = later.1;
        }
        meets
    });
    list
}
