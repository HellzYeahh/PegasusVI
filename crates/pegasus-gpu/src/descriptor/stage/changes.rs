//! Changes of the host copies that buffer views resolve to, and the counter
//! of slot moves that tells `crate::draw` when a list it built may be stale.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};

use super::bind::RANGED_PLACED;
use super::entries::{PLACED_TABLE, RANGED, RANGED_ENTRIES, TABLE, answers};
use super::frames;
use super::lock;
use super::report::{Tally, tally, tally_by};

/// How many recent changes the log remembers.
const LOG_LEN: usize = 4096;

/// Number of changes told so far.
static TOLD: AtomicU64 = AtomicU64::new(0);
/// The last [`LOG_LEN`] changes as (count after it, start, end), oldest first.
static LOG: Mutex<VecDeque<(u64, u64, u64)>> = Mutex::new(VecDeque::new());

/// From now on a different host copy may answer for title addresses
/// `[start, end)` (`crate::shadow`). Staged views that resolve there stop
/// answering and are made again at their next use, and the draw states'
/// memos are dropped. Called with the copy table locked, so it takes no lock
/// that a making holds while it looks up a copy.
pub(crate) fn changed(low: u64, high: u64) {
    if low >= high {
        return;
    }
    {
        let mut change_log = lock(&LOG);
        // Counted under the log lock so the log stays in count order, and
        // after the change itself: a making stamped with this count or later
        // already sees it.
        let count = TOLD.fetch_add(1, SeqCst) + 1;
        if change_log.len() == LOG_LEN {
            change_log.pop_front();
        }
        change_log.push_back((count, low, high));
    }
    crate::native_desc::on_stage_changed(low, high);
    // Everything below runs after the count, so a making that misses this
    // pass finds the change in the log instead.
    clear_entries(
        &RANGED,
        |i| TABLE.made(i),
        super::sweep::note_ended_table,
        Tally::LookedTable,
        low,
        high,
    );
    clear_entries(
        &RANGED_ENTRIES,
        |i| PLACED_TABLE.made(i),
        super::sweep::note_ended_placed,
        Tally::LookedPlaced,
        low,
        high,
    );
    // Views kept by address: flagged so the next use remakes them. Each is
    // counted once, by the change that first met it.
    if let Some(index) = lock(&RANGED_PLACED).as_ref() {
        let (looked, searched) = index.meeting(low, high, |_, hit| {
            if !hit.met.swap(true, AcqRel) {
                slot_moved();
                super::sweep::note_ended_shard(hit.key);
                tally(Tally::FlaggedByAddress);
            }
        });
        tally_by(Tally::LookedPlaced, looked);
        tally_by(Tally::ClassesSearched, searched);
    }
    frames::changed(low, high);
}

/// Clears the key of every entry in `index` whose range meets
/// `[start, end)` and still answers for the generation filed with it.
fn clear_entries(
    index: &Mutex<Option<super::ranges::RangeIndex<u32, u32>>>,
    entry: impl Fn(u32) -> Option<&'static super::entries::Entry>,
    on_ended: impl Fn(u32),
    looked_as: Tally,
    start: u64,
    end: u64,
) {
    if let Some(index) = lock(index).as_ref() {
        let (looked, searched) = index.meeting(start, end, |i, &generation| {
            if let Some(entry) = entry(i) {
                let seen_key = entry.key.load(Acquire);
                if answers(seen_key, generation)
                    && entry
                        .key
                        .compare_exchange(seen_key, 0, AcqRel, Relaxed)
                        .is_ok()
                {
                    slot_moved();
                    on_ended(i);
                    tally(Tally::KeysCleared);
                }
            }
        });
        tally_by(looked_as, looked);
        tally_by(Tally::ClassesSearched, searched);
    }
}

/// Count of events after which a slot `quick` or `take` gave for a record
/// may no longer be that record's: a key cleared or replaced, a set's owner
/// word cleared, a kept-by-address view met by a change, a view met while it
/// was made. Bumped after the store it reports. A set ending and an idle
/// kept-by-address view let go are not counted: the slot keeps showing the
/// same view to every live list that named it.
static MOVE_COUNT: AtomicU64 = AtomicU64::new(0);

pub(super) fn slot_moved() {
    MOVE_COUNT.fetch_add(1, Release);
}

/// [`MOVE_COUNT`], read before the `quick` loads it is meant to cover.
pub(crate) fn move_count() -> u64 {
    MOVE_COUNT.load(Acquire)
}

/// The number of changes told: an answer `crate::shadow::find` gave while
/// this was the count stays valid while it still is.
pub(crate) fn changes_told() -> u64 {
    TOLD.load(SeqCst)
}

/// Changes with counts in `(since, through]`, newest first, as (start, end);
/// `None` if some of them already fell out of the log.
pub(crate) fn changes_in(since: u64, through: u64) -> Option<Vec<(u64, u64)>> {
    let mut met = Vec::new();
    if since < through {
        let change_log = lock(&LOG);
        let oldest = change_log.front()?.0;
        if oldest > since + 1 {
            return None;
        }
        let newest_first = change_log.iter().rev().filter(|&&(n, ..)| n <= through);
        met.extend(
            newest_first
                .take_while(|&&(n, ..)| n > since)
                .map(|&(_, from, stop)| (from, stop)),
        );
    }
    Some(met)
}

/// Whether a change told after count `since` met `[start, end)`; also true
/// when the log no longer reaches back that far.
pub(crate) fn met_since(since: u64, (start, end): (u64, u64)) -> bool {
    let change_log = lock(&LOG);
    let log_too_short = matches!(change_log.front(), Some(&(oldest, ..)) if oldest > since + 1);
    if log_too_short {
        return true;
    }
    change_log
        .iter()
        .rev()
        .take_while(|&&(n, ..)| n > since)
        .any(|&(_, from, stop)| from < end && start < stop)
}

/// The change count a making stamps itself with before it starts.
#[inline]
pub(super) fn stamp() -> u64 {
    TOLD.load(SeqCst)
}

/// Whether a change told since `stamp` met `range` (a making's check after
/// it published its view).
pub(super) fn met_while_made(stamp: u64, range: (u64, u64)) -> bool {
    TOLD.load(SeqCst) != stamp && met_since(stamp, range)
}

#[cfg(feature = "diagnostics")]
pub(super) fn told_relaxed() -> u64 {
    TOLD.load(Relaxed)
}
