//! Turns a batch of buffer copies into the `CopyBufferRegion` calls the copy list records.
//!
//! The caller describes copy `i` through a closure that returns, in this order: the destination
//! buffer's identity, the source buffer's identity, the destination offset, the source offset, the
//! byte count and the accounting class. When the batch already arrives in recording order with no
//! two writes overlapping, it is streamed as one run without building the run plan at all.
//! Otherwise the caller's planner splits it into runs (each run's writes are disjoint).
//!
//! With merging on, neighbouring copies that continue each other in both buffers and share the
//! accounting class are folded into one call.

/// Destination, source, destination offset, source offset, byte count, accounting class.
pub(super) type CopyFacts = (usize, usize, u64, u64, u64, usize);

/// How a batch is cut into runs.
pub(super) enum CopyRuns {
    /// The batch itself, copies `0..count`, is the single run.
    Whole(usize),
    /// Runs found by the planner, each a list of copy indices.
    Grouped(Vec<Vec<usize>>),
}

/// One copy, read once from the caller's closure.
#[derive(Clone, Copy)]
struct CopySpan {
    dest: usize,
    source: usize,
    write_at: u64,
    read_at: u64,
    bytes: u64,
    class: usize,
}

impl CopySpan {
    fn read(facts: CopyFacts) -> Self {
        let (written, source, write_at, read_at, bytes, kind) = facts;
        Self {
            dest: written,
            source,
            write_at,
            read_at,
            bytes,
            class: kind,
        }
    }

    /// The byte count of `self` and `next` as one copy, when `next` starts exactly where `self`
    /// ends in both buffers and is counted in the same class.
    fn joined_with(&self, next: &CopySpan) -> Option<u64> {
        let same_pair = self.dest == next.dest && self.source == next.source;
        if !same_pair || self.class != next.class {
            return None;
        }
        if self.write_at.checked_add(self.bytes)? != next.write_at {
            return None;
        }
        if self.read_at.checked_add(self.bytes)? != next.read_at {
            return None;
        }
        self.bytes.checked_add(next.bytes)
    }
}

/// Collects copies in order and hands each finished call to `record` as (first copy, bytes).
struct Folder<R: FnMut(usize, u64)> {
    open: Option<(usize, CopySpan)>,
    record: R,
}

impl<R: FnMut(usize, u64)> Folder<R> {
    fn new(record: R) -> Self {
        Folder { open: None, record }
    }

    fn take(&mut self, index: usize, span: CopySpan) {
        if let Some((_, held)) = self.open.as_mut()
            && let Some(joined) = held.joined_with(&span)
        {
            held.bytes = joined;
            return;
        }
        if let Some((first, held)) = self.open.replace((index, span)) {
            (self.record)(first, held.bytes);
        }
    }

    fn finish(mut self) {
        if let Some((first, held)) = self.open.take() {
            (self.record)(first, held.bytes);
        }
    }
}

/// True when copies `0..count` may be recorded as they are: none is empty or runs past the end
/// of the address range, destinations never go back, and within one destination the source never
/// goes back and no write starts before the previous one ended (also across a source change).
fn in_recording_order(count: usize, facts: &impl Fn(usize) -> CopyFacts) -> bool {
    if count == 0 {
        return false;
    }
    // Destination, source and end of the write of the copy before.
    let mut before: Option<(usize, usize, u64)> = None;
    for index in 0..count {
        let span = CopySpan::read(facts(index));
        let Some(write_end) = span.write_at.checked_add(span.bytes) else {
            return false;
        };
        if span.bytes == 0 {
            return false;
        }
        if let Some((target, source, end)) = before {
            let goes_back = match span.dest.cmp(&target) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Greater => false,
                std::cmp::Ordering::Equal => span.source < source || span.write_at < end,
            };
            if goes_back {
                return false;
            }
        }
        before = Some((span.dest, span.source, write_end));
    }
    true
}

/// Decides the runs for `count` copies. `plan` is called only when the batch is not already in
/// recording order.
pub(super) fn choose_runs(
    copy_count: usize,
    facts: impl Fn(usize) -> CopyFacts,
    plan: impl FnOnce() -> Vec<Vec<usize>>,
) -> CopyRuns {
    match in_recording_order(copy_count, &facts) {
        true => CopyRuns::Whole(copy_count),
        false => CopyRuns::Grouped(plan()),
    }
}

impl CopyRuns {
    pub(super) fn run_count(&self) -> usize {
        match self {
            CopyRuns::Whole(_) => 1,
            CopyRuns::Grouped(groups) => groups.len(),
        }
    }

    /// Records run `which` through `record` (first copy index, byte count). With `merge` on,
    /// continuing copies are folded into one call.
    pub(super) fn record_run(
        &mut self,
        which: usize,
        facts: impl Fn(usize) -> CopyFacts,
        merge: bool,
        record: impl FnMut(usize, u64),
    ) {
        match self {
            CopyRuns::Whole(count) => stream(0..*count, facts, merge, record),
            CopyRuns::Grouped(groups) => emit_group(&groups[which], facts, merge, record),
        }
    }
}

thread_local! {
    /// Reused per thread so a merged group costs no allocation once the buffer has grown.
    static SORTING: std::cell::RefCell<Vec<(usize, CopySpan)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Records one planner group. When merging, the group is first put in destination, source and
/// destination-offset order so that continuing copies become neighbours.
fn emit_group(
    group: &[usize],
    facts: impl Fn(usize) -> CopyFacts,
    merge: bool,
    record: impl FnMut(usize, u64),
) {
    if !merge || group.len() <= 2 {
        stream(group.iter().copied(), facts, merge, record);
        return;
    }
    SORTING.with_borrow_mut(|spans| {
        // Read every copy once into a flat buffer, so the sort compares plain numbers.
        spans.clear();
        spans.reserve(group.len());
        spans.extend(
            group
                .iter()
                .map(|&index| (index, CopySpan::read(facts(index)))),
        );
        let order_key =
            |entry: &(usize, CopySpan)| (entry.1.dest, entry.1.source, entry.1.write_at);
        let needs_sort = spans
            .windows(2)
            .any(|pair| order_key(&pair[1]) < order_key(&pair[0]));
        if needs_sort {
            spans.sort_unstable_by_key(order_key);
        }
        let mut folder = Folder::new(record);
        for &(index, span) in spans.iter() {
            folder.take(index, span);
        }
        folder.finish();
    });
}

/// Records copies in the order given, reading each one once.
fn stream(
    order: impl Iterator<Item = usize>,
    facts: impl Fn(usize) -> CopyFacts,
    merge: bool,
    mut record: impl FnMut(usize, u64),
) {
    if !merge {
        for index in order {
            let (_, _, _, _, bytes, _) = facts(index);
            record(index, bytes);
        }
        return;
    }
    let mut folder = Folder::new(record);
    for index in order {
        folder.take(index, CopySpan::read(facts(index)));
    }
    folder.finish();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The calls recorded per run, either through the in-order fast path (`fast`) or always
    /// through the planner.
    fn recorded(copies: &[CopyFacts], fast: bool, merge: bool) -> Vec<Vec<(usize, u64)>> {
        let planner = || {
            super::super::copy_runs_core(copies.len(), |i| (copies[i].0, copies[i].2, copies[i].4))
        };
        let mut runs = if fast {
            choose_runs(copies.len(), |i| copies[i], planner)
        } else {
            CopyRuns::Grouped(planner())
        };
        let mut out = Vec::new();
        for which in 0..runs.run_count() {
            let mut calls = Vec::new();
            runs.record_run(
                which,
                |i| copies[i],
                merge,
                |first, bytes| calls.push((first, bytes)),
            );
            out.push(calls);
        }
        out
    }

    /// A copy written as `[destination, source, write offset, read offset, bytes, class]`.
    fn row(cells: [u64; 6]) -> CopyFacts {
        let [dest, source, write_at, read_at, bytes, class] = cells;
        (
            dest as usize,
            source as usize,
            write_at,
            read_at,
            bytes,
            class as usize,
        )
    }

    #[test]
    fn in_order_only_when_writes_are_disjoint_and_ascending() {
        let mut copies: Vec<CopyFacts> = [
            [1, 1, 0, 0, 4, 0],
            [1, 1, 4, 4, 4, 0],
            [1, 1, 8, 8, 4, 1],
            [2, 1, 0, 0, 4, 0],
        ]
        .map(row)
        .to_vec();
        assert!(in_recording_order(copies.len(), &|i| copies[i]));
        // The first two continue each other; the third changes class, the fourth destination.
        let expected = vec![vec![(0, 8), (2, 4), (3, 4)]];
        assert_eq!(recorded(&copies, true, true), expected);
        assert_eq!(
            recorded(&copies, true, false),
            recorded(&copies, false, false)
        );
        // Each of these, put second, breaks the order: a write overlapping the first, a source
        // going back, a destination going back, an empty copy, an end past the address range.
        let second_copies = [
            [1, 1, 3, 4, 4, 0],
            [1, 0, 4, 4, 4, 0],
            [0, 1, 4, 4, 4, 0],
            [1, 1, 4, 4, 0, 0],
            [1, 1, u64::MAX, 4, 4, 0],
        ];
        for second in second_copies {
            copies[1] = row(second);
            assert!(!in_recording_order(copies.len(), &|i| copies[i]));
        }
        // No copies: the planner's (empty) answer is used and no copy is ever read.
        let nothing = choose_runs(0, |_| unreachable!(), Vec::new);
        assert_eq!(nothing.run_count(), 0);
    }

    #[test]
    fn fast_path_records_what_the_planner_records() {
        // A fixed linear congruential generator, so every run of the test sees the same batches.
        let mut state: u64 = 391;
        let mut draw = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        for round in 0..1200u64 {
            let shape = round % 4;
            let copies: Vec<CopyFacts> = (0..round % 97)
                .map(|n| {
                    let r = draw();
                    let write_at = match shape {
                        0 => n * 8,
                        1 => 7 * ((r >> 30) % 4),
                        2 => 0,
                        _ => (r >> 31) % 48,
                    };
                    let bytes = match shape {
                        3 => r % 20 + 1,
                        _ => 7,
                    };
                    row([(r >> 60) % 3, 2, write_at, 32 * n, bytes, n % 2])
                })
                .collect();
            for merge in [false, true] {
                assert_eq!(
                    recorded(&copies, true, merge),
                    recorded(&copies, false, merge)
                );
            }
        }
    }

    #[test]
    fn fast_path_keeps_order_and_gaps_in_the_source() {
        let mut copies: Vec<CopyFacts> = (0..512u64)
            .map(|n| row([n / 128, n / 32, 4 * n, 4 * n + n / 7, 4, (n / 9) % 2]))
            .collect();
        assert!(in_recording_order(copies.len(), &|i| copies[i]));
        for merge in [false, true] {
            assert_eq!(
                recorded(&copies, true, merge),
                recorded(&copies, false, merge)
            );
        }
        // Copy 32 starts a new source in the same destination; it still may not overlap copy 31.
        copies[32].2 = copies[31].2;
        assert!(!in_recording_order(copies.len(), &|i| copies[i]));
    }

    #[test]
    fn merged_group_is_sorted_and_folded() {
        // Out of order in the group; merging sorts by destination offset and folds 0..12.
        let copies = [
            [5, 6, 8, 8, 4, 0],
            [5, 6, 0, 0, 4, 0],
            [5, 6, 4, 4, 4, 0],
            [5, 6, 20, 20, 4, 0],
        ]
        .map(row);
        let mut runs = CopyRuns::Grouped(vec![vec![0, 1, 2, 3]]);
        let mut calls = Vec::new();
        runs.record_run(
            0,
            |i| copies[i],
            true,
            |first, bytes| calls.push((first, bytes)),
        );
        assert_eq!(calls, [(1, 12), (3, 4)]);
    }
}
