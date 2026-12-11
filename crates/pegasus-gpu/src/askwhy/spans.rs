//! Byte ranges as sorted, disjoint `[first, past)` pairs: the members'
//! declared bytes, the bytes of members without a size, and all of them.

/// A set of bytes kept as sorted, disjoint, non-empty ranges.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct Spans(Vec<(usize, usize)>);

impl Spans {
    /// The union of `ranges`, in any order; empty ranges add nothing.
    pub(super) fn joined(ranges: impl IntoIterator<Item = (usize, usize)>) -> Spans {
        let mut pending: Vec<(usize, usize)> =
            ranges.into_iter().filter(|(lo, hi)| lo < hi).collect();
        pending.sort_unstable();
        let mut kept: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
        for (lo, hi) in pending {
            if let Some(tail) = kept.last_mut()
                && lo <= tail.1
            {
                tail.1 = tail.1.max(hi);
                continue;
            }
            kept.push((lo, hi));
        }
        Spans(kept)
    }

    /// The bytes of `self` that `cut` does not hold.
    pub(super) fn without(&self, cut: &Spans) -> Spans {
        let mut left = Vec::new();
        for &(lo, hi) in &self.0 {
            let mut cursor = lo;
            let first = cut.0.partition_point(|r| r.1 <= lo);
            for &(c_lo, c_hi) in cut.0[first..].iter().take_while(|r| r.0 < hi) {
                if c_lo > cursor {
                    left.push((cursor, c_lo));
                }
                cursor = cursor.max(c_hi);
            }
            if cursor < hi {
                left.push((cursor, hi));
            }
        }
        Spans(left)
    }

    /// How many bytes of `[lo, hi)` the set holds (0 for an empty or
    /// reversed range).
    pub(super) fn count_in(&self, lo: usize, hi: usize) -> u64 {
        if lo >= hi {
            return 0;
        }
        let first = self.0.partition_point(|r| r.1 <= lo);
        self.0[first..]
            .iter()
            .take_while(|r| r.0 < hi)
            .map(|r| (r.1.min(hi) - r.0.max(lo)) as u64)
            .sum()
    }

    /// The ranges, in address order.
    pub(super) fn ranges(&self) -> &[(usize, usize)] {
        self.0.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::Spans;

    #[test]
    fn joins_overlapping_and_touching_ranges() {
        let s = Spans::joined([(30, 40), (0, 10), (10, 15), (5, 8), (20, 20), (38, 50)]);
        assert_eq!(s.ranges(), &[(0, 15), (30, 50)]);
    }

    #[test]
    fn subtracts_one_set_from_another() {
        let a = Spans::joined([(0, 100), (200, 300)]);
        let b = Spans::joined([(10, 20), (50, 210), (290, 400)]);
        assert_eq!(a.without(&b).ranges(), &[(0, 10), (20, 50), (210, 290)]);
        assert_eq!(a.without(&Spans::default()), a);
        assert!(Spans::default().without(&a).ranges().is_empty());
    }

    #[test]
    fn counts_bytes_inside_a_range() {
        let s = Spans::joined([(10, 20), (30, 40)]);
        assert_eq!(s.count_in(0, 100), 20);
        assert_eq!(s.count_in(15, 35), 10);
        assert_eq!(s.count_in(20, 30), 0);
        assert_eq!(s.count_in(35, 15), 0);
        assert_eq!(s.count_in(12, 12), 0);
    }
}
