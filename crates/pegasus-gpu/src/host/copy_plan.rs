//! Planning a batch of copies for the copy queue.
//!
//! A batch comes in the order its copies were taken. Two rules decide what
//! the queue runs:
//!
//! - A copy whose every byte a later copy of the batch writes again (same
//!   destination buffer, same offsets) is not sent: the later copies carry
//!   the newer bytes.
//! - The copies that are sent go in runs. Within a run no two copies write
//!   the same byte, so the queue may run them in any order; a copy that
//!   would write a byte already written in the current run opens the next
//!   run, which the queue runs after it.
//!
//! Destination buffers never alias, so a buffer's identity and an offset
//! name a byte. The planner runs once per copy send, so it keeps its
//! working storage per thread and avoids the interval sets entirely when a
//! batch has no overlapping copies.

use windows::core::Interface;

use super::{FastMap, KEEP_BYTES, UploadCopyRef};

/// Byte ranges `[start, end)` of one buffer, stored as start -> end. Ranges
/// that overlap or touch are merged on insertion, so stored ranges are
/// disjoint with gaps between them. An empty range may be stored; it merges
/// with any range that reaches its position.
#[derive(Default)]
pub(super) struct ByteRanges(std::collections::BTreeMap<u64, u64>);

impl ByteRanges {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    /// The stored range with the greatest start at or below `at`.
    fn at_or_before(&self, at: u64) -> Option<(u64, u64)> {
        self.0
            .range(..=at)
            .next_back()
            .map(|(&start, &end)| (start, end))
    }

    /// Whether a single stored range spans all of `[from, to)`.
    pub(super) fn holds(&self, from: u64, to: u64) -> bool {
        matches!(self.at_or_before(from), Some((_, end)) if end >= to)
    }

    /// Whether a stored range has a byte inside `[from, to)`. Only the
    /// range starting last before `to` can, since stored ranges are
    /// disjoint and do not touch.
    pub(super) fn overlaps(&self, from: u64, to: u64) -> bool {
        matches!(self.0.range(..to).next_back(), Some((_, &end)) if end > from)
    }

    /// Adds `[from, to)`, absorbing every stored range it overlaps or touches.
    pub(super) fn insert(&mut self, from: u64, to: u64) {
        let mut low = from;
        let mut high = to;
        if let Some((start, end)) = self.at_or_before(from)
            && end >= from
        {
            low = start;
            high = high.max(end);
        }
        while let Some((&start, &end)) = self.0.range(low..=high).next() {
            self.0.remove(&start);
            high = high.max(end);
        }
        self.0.insert(low, high);
    }
}

/// One copy of the batch as the planner sees it.
#[derive(Clone, Copy)]
struct BatchCopy {
    buffer: usize,
    start: u64,
    /// `start + len`, held at `u64::MAX` rather than wrapping.
    end: u64,
    /// The copy's place in the batch.
    order: u32,
}

/// What the first pass decided for a copy.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fate {
    /// Later copies write all of its bytes; it is not sent.
    Superseded,
    /// Sent, and no other sent copy writes any of its bytes: it can join
    /// whatever run is current without a check.
    Alone,
    /// Sent, and another sent copy shares bytes with it: the second pass
    /// decides its run.
    Contended,
}

/// A buffer's ranges written in the current run. `epoch` says which run
/// the ranges belong to, so a new run does not have to empty every entry.
#[derive(Default)]
struct RunRanges {
    epoch: u32,
    ranges: ByteRanges,
}

/// Working storage of the planner, one per thread, kept between batches.
#[derive(Default)]
struct Workspace {
    pending: Vec<BatchCopy>,
    fate: Vec<Fate>,
    /// The ranges written by newer copies of the group being settled.
    newer: ByteRanges,
    in_run: FastMap<usize, RunRanges>,
    epoch: u32,
}

/// Moves to the next run's epoch. Zero is never an epoch, so a fresh
/// entry (epoch 0) is always stale; on wrap-around every entry is dropped.
fn next_epoch(epoch: &mut u32, in_run: &mut FastMap<usize, RunRanges>) -> u32 {
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        in_run.clear();
        *epoch = 1;
    }
    *epoch
}

/// Whether the batch is front to back on every buffer it writes: each
/// copy non-empty and at or past the end of that buffer's previous copy,
/// with no more than eight buffers. Then nothing is superseded and nothing
/// clashes, and the batch is a single run as taken. Anything else, empty
/// copies and copies reaching `u64::MAX` included, goes the full way.
fn front_to_back(pending: &[BatchCopy]) -> bool {
    const MOST: usize = 8;
    let mut frontier = [(0usize, 0u64); MOST];
    let mut seen = 0;
    for copy in pending {
        if copy.start >= copy.end || copy.end == u64::MAX {
            return false;
        }
        match frontier[..seen]
            .iter_mut()
            .find(|(buffer, _)| *buffer == copy.buffer)
        {
            Some((_, reached)) => {
                if copy.start < *reached {
                    return false;
                }
                *reached = copy.end;
            }
            None if seen < MOST => {
                frontier[seen] = (copy.buffer, copy.end);
                seen += 1;
            }
            None => return false,
        }
    }
    true
}

/// Decides the fate of one group: copies of one buffer whose ranges chain
/// into each other. Copies outside a group can neither supersede nor clash
/// with those inside. Returns how many were superseded and whether two or
/// more remain that share bytes.
fn settle(group: &mut [BatchCopy], fate: &mut [Fate], newer: &mut ByteRanges) -> (usize, bool) {
    match group {
        [_] => (0, false),
        [first, second] => {
            let (older, newest) = if first.order < second.order {
                (*first, *second)
            } else {
                (*second, *first)
            };
            if newest.start <= older.start && newest.end >= older.end {
                fate[older.order as usize] = Fate::Superseded;
                (1, false)
            } else {
                fate[older.order as usize] = Fate::Contended;
                fate[newest.order as usize] = Fate::Contended;
                (0, true)
            }
        }
        _ if group
            .iter()
            .all(|c| c.start == group[0].start && c.end == group[0].end) =>
        {
            // The same span written over and over: only the newest counts.
            // The sort that formed the group is unstable, so find it.
            let newest = group.iter().map(|c| c.order).max().unwrap_or(0);
            for copy in group.iter() {
                if copy.order != newest {
                    fate[copy.order as usize] = Fate::Superseded;
                }
            }
            (group.len() - 1, false)
        }
        _ => {
            // Newest first: a copy is superseded when what the newer copies
            // wrote already spans it.
            group.sort_unstable_by_key(|a| std::cmp::Reverse(a.order));
            newer.clear();
            let mut superseded = 0;
            for copy in group.iter() {
                if newer.holds(copy.start, copy.end) {
                    fate[copy.order as usize] = Fate::Superseded;
                    superseded += 1;
                } else {
                    newer.insert(copy.start, copy.end);
                }
            }
            let shared = group.len() - superseded > 1;
            if shared {
                for copy in group.iter() {
                    if fate[copy.order as usize] != Fate::Superseded {
                        fate[copy.order as usize] = Fate::Contended;
                    }
                }
            }
            (superseded, shared)
        }
    }
}

/// The copy queue's runs for `copies` (see the module comment): indices
/// into `copies`, in their order.
pub(super) fn copy_runs(copies: &[UploadCopyRef<'_>]) -> Vec<Vec<usize>> {
    copy_runs_core(copies.len(), |index| {
        let copy = &copies[index];
        (copy.dest.as_raw() as usize, copy.dest_at, copy.bytes)
    })
}

/// The planner over `n` copies, `copy(i)` giving the i-th copy's
/// destination buffer, offset and length.
pub(super) fn copy_runs_core(
    n: usize,
    copy: impl Fn(usize) -> (usize, u64, u64),
) -> Vec<Vec<usize>> {
    match n {
        0 => return Vec::new(),
        1 => return vec![vec![0]],
        _ => {}
    }
    thread_local! {
        static WORKSPACE: std::cell::RefCell<Workspace> = std::cell::RefCell::new(Workspace::default());
    }
    WORKSPACE.with(|cell| {
        let mut workspace = cell.borrow_mut();
        let Workspace {
            pending,
            fate,
            newer,
            in_run,
            epoch,
        } = &mut *workspace;

        pending.clear();
        pending.reserve(n);
        let mut has_empty = false;
        for order in 0..n {
            let (buffer, start, len) = copy(order);
            has_empty |= len == 0;
            pending.push(BatchCopy {
                buffer,
                start,
                end: start.saturating_add(len),
                order: order as u32,
            });
        }
        if n >= 16 && front_to_back(pending) {
            return vec![Vec::from_iter(0..n)];
        }

        // First pass: group each buffer's copies whose ranges chain, and
        // settle each group. With an empty copy in the batch, ranges that
        // only touch chain too, since an empty copy at a range's end counts
        // as inside it.
        pending.sort_unstable_by_key(|c| (c.buffer, c.start));
        fate.clear();
        fate.resize(n, Fate::Alone);
        let mut superseded = 0;
        let mut contended = false;
        let mut first = 0;
        while first < n {
            let buffer = pending[first].buffer;
            let mut reach = pending[first].end;
            let mut past = first + 1;
            while let Some(next) = pending.get(past) {
                let chains = next.start < reach || (has_empty && next.start == reach);
                if next.buffer != buffer || !chains {
                    break;
                }
                reach = reach.max(next.end);
                past += 1;
            }
            let (gone, shared) = settle(&mut pending[first..past], fate, newer);
            superseded += gone;
            contended |= shared;
            first = past;
        }

        if !contended {
            if superseded == n {
                return Vec::new();
            }
            let mut run = Vec::with_capacity(n - superseded);
            run.extend((0..n).filter(|&i| fate[i] != Fate::Superseded));
            return vec![run];
        }

        // Second pass, in batch order: a contended copy that meets what its
        // buffer has in the current run opens a new run.
        let mut current = next_epoch(epoch, in_run);
        let mut runs = Vec::<Vec<usize>>::new();
        for (index, &decided) in fate.iter().enumerate() {
            match decided {
                Fate::Superseded => continue,
                Fate::Alone => {
                    if runs.is_empty() {
                        runs.push(vec![]);
                    }
                }
                Fate::Contended => {
                    let (buffer, start, len) = copy(index);
                    let end = start + len;
                    let clash = runs.is_empty()
                        || in_run.get(&buffer).is_some_and(|written| {
                            written.epoch == current && written.ranges.overlaps(start, end)
                        });
                    if clash {
                        runs.push(vec![]);
                        current = next_epoch(epoch, in_run);
                    }
                    let written = in_run.entry(buffer).or_default();
                    if written.epoch != current {
                        written.ranges.clear();
                        written.epoch = current;
                    }
                    written.ranges.insert(start, end);
                }
            }
            if let Some(run) = runs.last_mut() {
                run.push(index);
            }
        }
        if in_run
            .capacity()
            .saturating_mul(std::mem::size_of::<(usize, RunRanges)>())
            > KEEP_BYTES
        {
            in_run.clear();
            in_run.shrink_to_fit();
        }
        runs
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(case: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
        copy_runs_core(case.len(), |i| case[i])
    }

    #[test]
    fn small_cases_give_the_pinned_runs() {
        let cases: [(&[(usize, u64, u64)], &[&[usize]]); 9] = [
            (&[], &[]),
            (&[(1, 0, 16)], &[&[0]]),
            (&[(1, 0, 20), (1, 0, 10), (1, 10, 10)], &[&[1, 2]]),
            (&[(1, 5, 10), (1, 0, 10), (1, 10, 10)], &[&[1, 2]]),
            (&[(1, 0, 10), (1, 10, 10), (1, 5, 10)], &[&[0, 1], &[2]]),
            (&[(1, 5, 0), (1, 0, 5), (1, 5, 10)], &[&[1, 2]]),
            (&[(1, 0, 5), (1, 5, 0), (1, 5, 10)], &[&[0, 2]]),
            (
                &[(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
                &[&[1, 2, 3]],
            ),
            (
                &[(4, 0, 8), (4, 8, 8), (5, 0, 8), (4, 4, 8)],
                &[&[0, 1, 2], &[3]],
            ),
        ];
        for (case, want) in cases {
            let want: Vec<Vec<usize>> = want.iter().map(|r| r.to_vec()).collect();
            assert_eq!(plan(case), want, "case {case:?}");
        }
    }

    /// Sixteen or more copies, each buffer written front to back, take the
    /// planner's shortcut: one run in input order. The same count all on
    /// one span keeps only the last.
    #[test]
    fn long_batches_give_the_pinned_runs() {
        let ascending: Vec<(usize, u64, u64)> =
            (0..20u64).map(|i| ((i % 2) as usize, i * 8, 8)).collect();
        assert_eq!(plan(&ascending), vec![(0..20).collect::<Vec<usize>>()]);
        let same: Vec<(usize, u64, u64)> = (0..20).map(|_| (3, 64, 32)).collect();
        assert_eq!(plan(&same), vec![vec![19]]);
        let mut backwards: Vec<(usize, u64, u64)> =
            (0..20u64).rev().map(|i| (7, i * 4, 6)).collect();
        backwards.push((7, 0, 100));
        assert_eq!(plan(&backwards), vec![vec![20]]);
    }

    /// A digest of the planner's answers to the same pseudo-random batches
    /// the reference fuzz test draws, taken from the planner before its
    /// rewrite.
    #[test]
    fn random_batches_give_the_pinned_digest() {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |v: u64| {
            digest ^= v;
            digest = digest.wrapping_mul(0x0100_0000_01b3);
        };
        for _ in 0..2000 {
            let n = (draw() % 40) as usize;
            let buffers = 1 + (draw() % 5) as usize;
            let span = 1 + draw() % 64;
            let mut sample = Vec::with_capacity(n);
            for _ in 0..n {
                let buffer = 1 + (draw() as usize % buffers);
                let at = draw() % span;
                let len = if draw() % 20 == 0 { 0 } else { 1 + draw() % 16 };
                sample.push((buffer, at, len));
            }
            for run in plan(&sample) {
                mix(u64::MAX);
                for i in run {
                    mix(i as u64);
                }
            }
            mix(u64::MAX - 1);
        }
        assert_eq!(digest, 0xfcd6_28fa_ae05_a9a6);
    }

    /// A plain model of the two rules, for comparison: walk the batch from
    /// the back to find superseded copies, then from the front to cut runs.
    fn model(batch: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
        use std::collections::HashMap;
        match batch.len() {
            0 => return Vec::new(),
            1 => return vec![vec![0]],
            _ => {}
        }
        let mut written_later: HashMap<usize, ByteRanges> = HashMap::new();
        let mut sent = vec![false; batch.len()];
        for index in (0..batch.len()).rev() {
            let (buffer, at, len) = batch[index];
            let later = written_later.entry(buffer).or_default();
            if !later.holds(at, at + len) {
                later.insert(at, at + len);
                sent[index] = true;
            }
        }
        let mut cut: Vec<Vec<usize>> = Vec::new();
        let mut in_run: HashMap<usize, ByteRanges> = HashMap::new();
        for index in (0..batch.len()).filter(|&i| sent[i]) {
            let (buffer, at, len) = batch[index];
            let clash = in_run
                .get(&buffer)
                .is_some_and(|r| r.overlaps(at, at + len));
            if cut.is_empty() || clash {
                in_run.clear();
                cut.push(Vec::new());
            }
            in_run.entry(buffer).or_default().insert(at, at + len);
            cut.last_mut().expect("a run was opened").push(index);
        }
        cut
    }

    fn as_pending(batch: &[(usize, u64, u64)]) -> Vec<BatchCopy> {
        let mut out = Vec::with_capacity(batch.len());
        for (order, &(buffer, start, len)) in batch.iter().enumerate() {
            out.push(BatchCopy {
                buffer,
                start,
                end: start.saturating_add(len),
                order: order as u32,
            });
        }
        out
    }

    #[test]
    fn a_span_written_again_and_again_keeps_only_its_newest_copy() {
        let mut batch: Vec<(usize, u64, u64)> = Vec::new();
        for _ in 0..32 {
            batch.push((1, 12, 7));
            batch.push((2, 12, 7));
            batch.push((1, 19, 7));
        }
        let planned = plan(&batch);
        assert_eq!(planned, vec![vec![93, 94, 95]]);
        assert_eq!(planned, model(&batch));
        // A shorter copy at the same offset, one that half overlaps and an
        // empty one each send the batch the general way.
        for extra in [(1, 12, 5), (1, 18, 3), (1, 19, 0)] {
            let mut longer = batch.clone();
            longer.push(extra);
            assert_eq!(plan(&longer), model(&longer), "with {extra:?}");
        }
    }

    #[test]
    fn front_to_back_batches_are_recognised_and_doubtful_ones_are_not() {
        // 128 copies over 8 buffers, interleaved, each buffer in order.
        let batch: Vec<(usize, u64, u64)> = (0..128u64)
            .map(|k| ((k % 8) as usize, (k / 8) * 4, 4))
            .collect();
        assert!(front_to_back(&as_pending(&batch)));
        assert_eq!(plan(&batch), model(&batch));
        // Stepping back, starting over, a ninth buffer and an empty copy.
        for extra in [(0, 63, 4), (0, 0, 4), (8, 64, 4), (0, 64, 0)] {
            let mut longer = batch.clone();
            longer.push(extra);
            assert!(!front_to_back(&as_pending(&longer)), "with {extra:?}");
            assert_eq!(plan(&longer), model(&longer), "with {extra:?}");
        }
        let at_the_top = [BatchCopy {
            buffer: 0,
            start: u64::MAX - 1,
            end: u64::MAX,
            order: 0,
        }];
        assert!(!front_to_back(&at_the_top));
    }

    #[test]
    fn the_planner_agrees_with_the_model() {
        let chosen: [&[(usize, u64, u64)]; 8] = [
            &[],
            &[(1, 0, 16)],
            &[(1, 0, 20), (1, 0, 10), (1, 10, 10)],
            &[(1, 5, 10), (1, 0, 10), (1, 10, 10)],
            &[(1, 0, 10), (1, 10, 10), (1, 5, 10)],
            &[(1, 5, 0), (1, 0, 5), (1, 5, 10)],
            &[(1, 0, 5), (1, 5, 0), (1, 5, 10)],
            &[(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
        ];
        for batch in chosen {
            assert_eq!(plan(batch), model(batch), "chosen batch {batch:?}");
        }
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut draw = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let n = (draw() % 40) as usize;
            let buffers = 1 + (draw() % 5) as usize;
            let span = 1 + draw() % 64;
            let mut batch = Vec::with_capacity(n);
            for _ in 0..n {
                let buffer = 1 + (draw() as usize % buffers);
                let at = draw() % span;
                let len = if draw() % 20 == 0 { 0 } else { 1 + draw() % 16 };
                batch.push((buffer, at, len));
            }
            assert_eq!(plan(&batch), model(&batch), "random batch {batch:?}");
        }
    }
}
