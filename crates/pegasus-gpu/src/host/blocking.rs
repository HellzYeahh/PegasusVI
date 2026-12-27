//! What keeps a submission from being prepared while flights are in the
//! air, and the range arithmetic the line keeps its writes in.
//!
//! Preparing a submission reads title memory on the CPU (title buffer
//! copies, fills of upload memory, texture memory, a host copy over the
//! same bytes) and may run steps of ours that read or write it anywhere.
//! Whatever the flights still write is not in title memory yet, so such a
//! submission waits for them unless the card can do the step in order
//! (`super::card_order`).

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{HostList, LATE_STATS, Late, Step, WHY_READ, WHY_RUN, line, planned, sending_ahead};
use crate::shadow::Shadow;

/// Whether `[from, to)` overlaps one of `ranges`, which are sorted and
/// joined. An empty range overlaps nothing.
pub(super) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if to <= from {
        return false;
    }
    // The first range ending after `from` is the only candidate.
    let first = ranges.partition_point(|&(_, end)| end <= from);
    match ranges.get(first) {
        Some(&(start, _)) => start < to,
        None => false,
    }
}

/// Whether `[from, to)` of host copy `copy` meets a write in the air that
/// belongs to a different copy or to a read-back (owner 0).
pub(super) fn touches_other(
    in_air: &[(usize, usize)],
    owners: &[(usize, usize, usize)],
    mine: usize,
    from: usize,
    to: usize,
) -> bool {
    if !touches(in_air, from, to) {
        return false;
    }
    owners
        .iter()
        .any(|&(owner, start, end)| owner != mine && start < to && from < end)
}

/// Adds `more` to `ranges` (dropping empty ones) and leaves them sorted,
/// with ranges that overlap or touch merged in place.
pub(super) fn merge_spans(
    ranges: &mut Vec<(usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|&(start, end)| start < end));
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let (start, end) = ranges[read];
        if start <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(end);
        } else {
            write += 1;
            ranges[write] = (start, end);
        }
    }
    ranges.truncate(write + 1);
}

/// As [`merge_spans`] for (owner, start, end), merging only within one
/// owner in place.
pub(super) fn merge_copy_spans(
    spans: &mut Vec<(usize, usize, usize)>,
    extra: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    spans.extend(extra.into_iter().filter(|&(_, start, end)| start < end));
    if spans.len() <= 1 {
        return;
    }
    spans.sort_unstable();
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (owner, start, end) = spans[read];
        if spans[write].0 == owner && start <= spans[write].2 {
            spans[write].2 = spans[write].2.max(end);
        } else {
            write += 1;
            spans[write] = (owner, start, end);
        }
    }
    spans.truncate(write + 1);
}

/// Whether anything of ours is in the air: a flight in the line, or a
/// settle still landing what it took.
pub(super) fn flying() -> bool {
    if !sending_ahead() {
        return false;
    }
    let held = line();
    held.settling || held.line.iter().any(|item| matches!(item, Late::Run(_)))
}

thread_local! {
    #[allow(clippy::type_complexity)]
    static BLOCKED_SCRATCH: RefCell<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// With flights in the air: why `runs` cannot be prepared before they are
/// settled, if they cannot.
pub(super) fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let _zone = pegasus_tracy::zone!("blocking::late_blocked");
    BLOCKED_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (in_air, owners) = &mut *scratch;
        {
            let held = line();
            if held.written.is_empty() {
                return None;
            }
            in_air.clear();
            in_air.extend_from_slice(&held.written);
            owners.clear();
            owners.extend_from_slice(&held.written_by_owner);
        }
        blocked_by(in_air, owners, runs, true)
    })
}

/// What the flights in the air do to a run of steps ([`blocked_by_steps`]).
pub(super) type Verdict = Option<(usize, Option<usize>)>;

/// Why the steps `list_steps` are blocked by writes `in_air` (joined) owned as
/// in `owners`: `(WHY_RUN, None)` at the first step that runs code of
/// ours, else `(WHY_READ, slot)` if any step reads what is in the air,
/// with the `LATE_STATS` slot of the first such read (15 a title buffer
/// copy, 16 a fill or a CPU read, 17 a refresh over another copy's
/// writes). A run found after a read still wins.
pub(super) fn blocked_by_steps<'a>(
    in_air: &[(usize, usize)],
    owners: &[(usize, usize, usize)],
    list_steps: impl IntoIterator<Item = &'a Step>,
) -> Verdict {
    if in_air.is_empty() {
        return None;
    }
    let met = |from: usize, len: usize| touches(in_air, from, from + len);
    let foreign = |copy: &Arc<Shadow>, at: usize, len: usize| {
        touches_other(in_air, owners, Arc::as_ptr(copy) as usize, at, at + len)
    };
    let mut first_read: Option<usize> = None;
    for step in list_steps {
        if let Step::Run(_) = step {
            return Some((WHY_RUN, None));
        }
        if first_read.is_some() {
            continue;
        }
        first_read = match *step {
            // A copy the plan does on the card in queue order is no read.
            Step::TitleCopy(into, from, len, _) => {
                let reads = !planned(step) && (met(from, len) || met(into, len));
                reads.then_some(15)
            }
            // Likewise a fill done in the list's prelude.
            Step::UploadFill(_, from, len, _) => (!planned(step) && met(from, len)).then_some(16),
            Step::HostRead(from, len, _) => met(from, len).then_some(16),
            Step::Refresh(ref copy, at, len, _) => {
                (!planned(step) && foreign(copy, at, len)).then_some(17)
            }
            // An exact refresh reads title memory as a refresh does; the
            // plan never takes it.
            Step::Exact(ref copy, at, len, _) => foreign(copy, at, len).then_some(17),
            _ => None,
        };
    }
    first_read.map(|slot| (WHY_READ, Some(slot)))
}

/// [`late_blocked`] against `in_air` and `owners`, list by list: a run in
/// any list decides; otherwise the first list's read does, and with
/// `count` its kind is counted for the frame-rate line.
pub(super) fn blocked_by(
    in_air: &[(usize, usize)],
    owners: &[(usize, usize, usize)],
    lists: &[&HostList],
    tally: bool,
) -> Option<usize> {
    if in_air.is_empty() {
        return None;
    }
    let mut read: Option<Option<usize>> = None;
    for each in lists {
        let work = each.deferred();
        let Some((why, slot)) = blocked_by_steps(in_air, owners, &work.copies) else {
            continue;
        };
        // A step that runs our code decides at once.
        if why != WHY_READ {
            return Some(why);
        }
        read.get_or_insert(slot);
    }
    let slot = read?;
    if let Some(at) = slot.filter(|_| tally) {
        LATE_STATS[at].fetch_add(1, Ordering::Relaxed);
    }
    Some(WHY_READ)
}

/// After the submission's write-watch asking, with flights in the air:
/// whether `runs` refresh a range of a host copy that flights' shaders may
/// write and the title wrote since it was last copied, where the title's
/// changed bytes cannot be merged in beside the flights' writes. A refresh
/// leaves ranges shaders are writing alone (`Shadow::update`), so those
/// bytes would otherwise reach the card a submission late.
pub(super) fn stale_under_flights(runs: &[&HostList]) -> bool {
    // Per copy with writes pending, the hull of what is refreshed: a flush
    // brings at most that much up to date. Exact refreshes leave ranges
    // shaders may be writing alone just as plain ones do.
    let mut hulls: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            let (copy, at, len) = match *step {
                Step::Refresh(ref copy, at, len, _) | Step::Exact(ref copy, at, len, _) => {
                    (copy, at, len)
                }
                _ => continue,
            };
            if !copy.writes_pending() {
                continue;
            }
            let end = at + len;
            match hulls.iter_mut().find(|hull| Arc::ptr_eq(&hull.0, copy)) {
                Some(hull) => {
                    hull.1 = hull.1.min(at);
                    hull.2 = hull.2.max(end);
                }
                None => hulls.push((Arc::clone(copy), at, end)),
            }
        }
    }
    // At most this many changed runs are sent up to copies in the card's
    // memory, each a copy of its own there.
    let mut budget = 512;
    hulls
        .iter()
        .any(|(copy, start, end)| copy.merge_under_writes(*start, *end - *start, &mut budget))
}

#[cfg(test)]
mod tests {
    use super::{merge_copy_spans, merge_spans};

    #[test]
    fn merge_spans_is_in_place_and_reuses_capacity() {
        let mut ranges = Vec::with_capacity(16);
        let ptr_before = ranges.as_ptr();
        let cap_before = ranges.capacity();

        // Degenerate and empty inputs keep allocation intact.
        merge_spans(&mut ranges, [(5, 5), (20, 10)]);
        assert!(ranges.is_empty());
        assert_eq!(ranges.as_ptr(), ptr_before);
        assert_eq!(ranges.capacity(), cap_before);

        // Single valid span.
        merge_spans(&mut ranges, [(30, 40)]);
        assert_eq!(ranges, [(30, 40)]);
        assert_eq!(ranges.as_ptr(), ptr_before);

        // Overlapping, touching, nested, disjoint, and empty spans merged in place.
        merge_spans(
            &mut ranges,
            [
                (10, 20),
                (20, 25),
                (12, 18),
                (5, 5),
                (38, 50),
                (32, 36),
                (60, 70),
            ],
        );
        assert_eq!(ranges, [(10, 25), (30, 50), (60, 70)]);
        assert_eq!(ranges.as_ptr(), ptr_before);
        assert_eq!(ranges.capacity(), cap_before);

        // Bridge two existing spans into one.
        merge_spans(&mut ranges, [(25, 30)]);
        assert_eq!(ranges, [(10, 50), (60, 70)]);
        assert_eq!(ranges.as_ptr(), ptr_before);
        assert_eq!(ranges.capacity(), cap_before);
    }

    #[test]
    fn merge_copy_spans_is_in_place_per_owner_and_reuses_capacity() {
        let mut spans = Vec::with_capacity(16);
        let ptr_before = spans.as_ptr();
        let cap_before = spans.capacity();

        merge_copy_spans(&mut spans, [(1, 10, 10), (2, 30, 20)]);
        assert!(spans.is_empty());
        assert_eq!(spans.as_ptr(), ptr_before);

        merge_copy_spans(
            &mut spans,
            [
                (2, 10, 20),
                (1, 15, 25),
                (2, 20, 30),
                (1, 0, 5),
                (2, 12, 18),
                (1, 22, 28),
                (2, 40, 40),
            ],
        );
        assert_eq!(spans, [(1, 0, 5), (1, 15, 28), (2, 10, 30)]);
        assert_eq!(spans.as_ptr(), ptr_before);
        assert_eq!(spans.capacity(), cap_before);

        // Adjacent ranges belonging to different owners must stay separate.
        merge_copy_spans(&mut spans, [(0, 5, 15), (1, 5, 15)]);
        assert_eq!(spans, [(0, 5, 15), (1, 0, 28), (2, 10, 30)]);
        assert_eq!(spans.as_ptr(), ptr_before);
        assert_eq!(spans.capacity(), cap_before);
    }
}
