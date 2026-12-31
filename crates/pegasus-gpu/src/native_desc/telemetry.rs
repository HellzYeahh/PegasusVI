//! Cumulative recording counters. Only the owning thread writes its row.
//! Readers never clear rows, so a snapshot includes even exited threads.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const SLOTS: usize = 256;
static NEXT: AtomicUsize = AtomicUsize::new(0);

// One bounded registration per thread across all counter groups. The last
// row is shared, including during TLS teardown. Never recycle a writer ID.
fn reserve(next: &AtomicUsize) -> usize {
    next.try_update(Relaxed, Relaxed, |n| (n < SLOTS).then(|| n + 1))
        .unwrap_or(SLOTS)
}

thread_local! {
    static WRITER: usize = reserve(&NEXT);
}

#[repr(align(64))]
struct Row<const N: usize>([AtomicU64; N]);

pub(crate) struct ShardedCounters<const N: usize> {
    rows: [Row<N>; SLOTS + 1],
}

impl<const N: usize> ShardedCounters<N> {
    pub(crate) const fn new() -> Self {
        Self {
            rows: [const { Row([const { AtomicU64::new(0) }; N]) }; SLOTS + 1],
        }
    }

    /// Returns the old value in this row, not the process total.
    #[inline]
    pub(crate) fn add(&self, index: usize, by: u64) -> u64 {
        let slot = WRITER.try_with(|&slot| slot).unwrap_or(SLOTS);
        self.add_at(slot, index, by)
    }

    #[inline]
    fn add_at(&self, slot: usize, index: usize, by: u64) -> u64 {
        let counter = &self.rows[slot].0[index];
        if slot == SLOTS {
            return counter.fetch_add(by, Relaxed);
        }
        let old = counter.load(Relaxed);
        counter.store(old.wrapping_add(by), Relaxed);
        old
    }

    /// As with independent relaxed counters, a racing event can straddle a report.
    pub(crate) fn snapshot(&self) -> [u64; N] {
        let mut sums = [0u64; N];
        for row in &self.rows {
            for (sum, counter) in sums.iter_mut().zip(&row.0) {
                *sum = sum.wrapping_add(counter.load(Relaxed));
            }
        }
        sums
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn d47_shards_live_and_retired_writers_keep_exact_totals() {
        let counts = ShardedCounters::<3>::new();
        let phase = Barrier::new(5);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..513 {
                        counts.add(0, 1);
                        counts.add(2, 7);
                    }
                    phase.wait();
                    phase.wait();
                    counts.add(1, 1);
                });
            }
            phase.wait();
            let active = counts.snapshot();
            phase.wait();
            assert_eq!(active, [2052, 0, 14364]);
        });
        assert_eq!(counts.snapshot(), [2052, 4, 14364]);
        assert_eq!(counts.snapshot(), [2052, 4, 14364]);
    }

    #[test]
    fn d47_shards_exhaustion_never_reuses_a_writer_and_overflow_is_shared() {
        let next = AtomicUsize::new(SLOTS - 1);
        let counts = ShardedCounters::<1>::new();
        std::thread::scope(|s| {
            s.spawn(|| {
                let last = reserve(&next);
                assert_eq!(last, SLOTS - 1);
                assert_eq!(counts.add_at(last, 0, 11), 0);
            });
        });
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let overflow = reserve(&next);
                    assert_eq!(overflow, SLOTS);
                    for _ in 0..1024 {
                        counts.add_at(overflow, 0, 3);
                    }
                });
            }
        });
        assert_eq!(next.load(Relaxed), SLOTS);
        assert_eq!(counts.snapshot(), [11 + 8 * 1024 * 3]);
    }
}
