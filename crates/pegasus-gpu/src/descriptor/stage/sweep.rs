//! Letting go of kept views nobody uses any more, and ending the sets of
//! threads that stopped making per-frame views.

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};

use super::bind::{Kept, RANGED_PLACED, SHARD_NONEMPTY, SHARDS, shard_index};
use super::changes::slot_moved;
use super::entries::{Entry, EntryPages, PLACED_TABLE, RANGED, RANGED_ENTRIES, TABLE};
use super::frames::THREADS;
use super::lists::{Retired, retire, retire_all};
use super::lock;
use super::ranges::RangeIndex;
use super::report::{Tally, tally, tally_by};
use super::{IDLE_FRAMES, SWEEP_EVERY};

/// An invalidated staged view queued for O(ended) reclamation without scanning
/// every 4096-entry page or all 64 kept-by-address shards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EndedItem {
    Table(u32),
    Placed(u32),
    Shard(u64),
}

static ENDED_COUNT: AtomicUsize = AtomicUsize::new(0);
static ENDED_QUEUE: Mutex<Vec<EndedItem>> = Mutex::new(Vec::new());

#[inline]
fn push_ended(item: EndedItem) {
    lock(&ENDED_QUEUE).push(item);
    ENDED_COUNT.fetch_add(1, Release);
}

#[inline]
pub(super) fn note_ended_table(entry_no: u32) {
    push_ended(EndedItem::Table(entry_no));
}

#[inline]
pub(super) fn note_ended_placed(entry_no: u32) {
    push_ended(EndedItem::Placed(entry_no));
}

#[inline]
pub(super) fn note_ended_shard(record_key: u64) {
    push_ended(EndedItem::Shard(record_key));
}

/// Reclaims ONLY explicitly invalidated entries (`forgot`, `entries_left`,
/// `changed`) in `O(ended)` time. Takes zero locks when nothing ended.
pub(crate) fn sweep_ended() {
    if ENDED_COUNT.load(Acquire) == 0 {
        return;
    }
    let batch = {
        let mut queue = lock(&ENDED_QUEUE);
        ENDED_COUNT.store(0, Release);
        std::mem::take(&mut *queue)
    };
    if batch.is_empty() {
        return;
    }
    let mut deferred = Vec::new();
    for item in batch {
        match item {
            EndedItem::Table(idx) => {
                if let Some(entry) = TABLE.made(idx)
                    && !reclaim_cleared_entry(&TABLE, &RANGED, idx, entry, Tally::IdleTableViews)
                {
                    deferred.push(item);
                }
            }
            EndedItem::Placed(idx) => {
                if let Some(entry) = PLACED_TABLE.made(idx)
                    && !reclaim_cleared_entry(
                        &PLACED_TABLE,
                        &RANGED_ENTRIES,
                        idx,
                        entry,
                        Tally::IdlePlacedViews,
                    )
                {
                    deferred.push(item);
                }
            }
            EndedItem::Shard(key) => {
                reclaim_flagged_shard_key(key);
            }
        }
    }
    if !deferred.is_empty() {
        let mut queue = lock(&ENDED_QUEUE);
        let n = deferred.len();
        queue.extend(deferred);
        ENDED_COUNT.fetch_add(n, Release);
    }
}

/// Reclaims an entry whose key was cleared (`key == 0`). Returns `false` only
/// when `entry.kept` was momentarily contended (so caller can retry later).
fn reclaim_cleared_entry(
    table: &EntryPages,
    index: &Mutex<Option<RangeIndex<u32, u32>>>,
    entry_no: u32,
    entry: &Entry,
    counted_as: Tally,
) -> bool {
    if entry.used.load(Relaxed) == 0 || entry.key.load(Acquire) != 0 {
        return true;
    }
    let Ok(mut held) = entry.kept.try_lock() else {
        return false;
    };
    if entry.key.load(Acquire) != 0 {
        return true;
    }
    entry.used.store(0, Relaxed);
    entry.view.store(std::ptr::null_mut(), Release);
    if let Some(gone) = held.take() {
        table.dec_live(entry_no);
        tally(counted_as);
        retire(Retired::Kept(gone));
    }
    if let Some(index) = lock(index).as_mut() {
        index.remove(entry_no);
    }
    true
}

/// Reclaims a single flagged (`met == true`) entry from its kept-by-address shard
/// without scanning unrelated keys or shards.
fn reclaim_flagged_shard_key(record_key: u64) {
    let idx = shard_index(record_key);
    if !SHARD_NONEMPTY[idx].load(Acquire) {
        return;
    }
    let mut gone: Option<Arc<Kept>> = None;
    let mut unfiled: Option<Arc<Kept>> = None;
    {
        let mut shard = lock(&SHARDS[idx]);
        if let Some(map) = shard.as_mut()
            && map
                .get(&record_key)
                .is_some_and(|present| present.met.load(Acquire))
        {
            gone = map.remove(&record_key);
            if map.is_empty() {
                SHARD_NONEMPTY[idx].store(false, Release);
            }
            if gone.as_ref().is_some_and(|k| k.range.is_some())
                && let Some(index) = lock(&RANGED_PLACED).as_mut()
            {
                unfiled = index.remove(record_key);
            }
        }
    }
    if let Some(retired) = gone {
        tally(Tally::IdlePlacedViews);
        retire(Retired::Kept(retired));
    }
    drop(unfiled);
}

/// Runs `O(ended)` reclamation on every call, and at most every [`SWEEP_EVERY`]
/// frames ages out kept views unused for [`IDLE_FRAMES`] frames (skipping empty
/// 4096-entry pages in O(1)) and rolls sets of idle threads.
pub(crate) fn sweep_idle() {
    sweep_ended();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::frame_index();
    let last = LAST.load(Relaxed);
    if frame < last + SWEEP_EVERY
        || LAST
            .compare_exchange(last, frame, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let current = frame + 1;
    sweep_table(&TABLE, &RANGED, Tally::IdleTableViews, current);
    sweep_table(
        &PLACED_TABLE,
        &RANGED_ENTRIES,
        Tally::IdlePlacedViews,
        current,
    );
    for (idx, shard) in SHARDS.iter().enumerate() {
        if SHARD_NONEMPTY[idx].load(Acquire) {
            sweep_shard(idx, shard, current);
        }
    }
    // Threads idle this long: their set ends.
    let threads = lock(&THREADS).clone();
    for thread in threads {
        if let Ok(mut thread) = thread.try_lock()
            && frame >= thread.set_frame + 4 * SWEEP_EVERY
        {
            thread.roll(frame);
        }
    }
}

/// Lets go of `table`'s views that are idle or whose key was cleared, skipping
/// pages with zero live kept views in O(1).
fn sweep_table(
    table: &EntryPages,
    index: &Mutex<Option<RangeIndex<u32, u32>>>,
    counted_as: Tally,
    current: u64,
) {
    for (first, page) in table.live_pages() {
        if page.live.load(Relaxed) == 0 {
            continue;
        }
        for (offset, entry) in page.entries().iter().enumerate() {
            let last_used = entry.used.load(Relaxed);
            if last_used == 0 {
                continue;
            }
            let seen_key = entry.key.load(Acquire);
            if seen_key != 0 {
                // Still answering: keep it unless idle, and clear its key
                // first so binds stop finding it.
                let idle = last_used + IDLE_FRAMES < current;
                if !idle
                    || entry
                        .key
                        .compare_exchange(seen_key, 0, AcqRel, Relaxed)
                        .is_err()
                {
                    continue;
                }
                slot_moved();
            }
            let _ = reclaim_cleared_entry(table, index, (first + offset) as u32, entry, counted_as);
        }
    }
}

/// Lets go of the idle views of one kept-by-address shard.
fn sweep_shard(idx: usize, shard: &super::bind::Shard, current: u64) {
    // Retired, and dropped, after the locks are released.
    let mut idle: Vec<Arc<Kept>> = Vec::new();
    let mut unfiled: Vec<Arc<Kept>> = Vec::new();
    if let Some(map) = lock(shard).as_mut() {
        let keys: Vec<u64> = map
            .iter()
            .filter(|(_, gone)| gone.used.load(Relaxed) + IDLE_FRAMES < current)
            .map(|(&seen_key, _)| seen_key)
            .collect();
        idle.extend(keys.iter().filter_map(|seen_key| map.remove(seen_key)));
        if map.is_empty() {
            SHARD_NONEMPTY[idx].store(false, Release);
        }
        let ranged = idle.iter().filter(|gone| gone.range.is_some());
        if ranged.clone().next().is_some()
            && let Some(index) = lock(&RANGED_PLACED).as_mut()
        {
            unfiled.extend(ranged.filter_map(|gone| index.remove(gone.key)));
        }
        tally_by(Tally::IdlePlacedViews, idle.len() as u64);
    }
    // Out of the map and the index, they end.
    retire_all(idle.into_iter().map(Retired::Kept));
    drop(unfiled);
}

#[cfg(test)]
mod ended_sweep_tests {
    use super::*;

    #[test]
    fn sweep_ended_drains_invalidated_entries_in_o_ended_and_resets_gate() {
        // Reserve a high unused entry in TABLE and mark it cleared + used so sweep_ended
        // reclaims its `used` marker in O(ended) without scanning any other pages.
        let idx = 3 * super::super::entries::PAGE_LEN as u32 + 17;
        let entry = TABLE.entry(idx).expect("entry allocated");
        entry.key.store(0, Release);
        entry.used.store(42, Relaxed);
        note_ended_table(idx);
        assert!(ENDED_COUNT.load(Acquire) >= 1);

        sweep_ended();
        assert_eq!(entry.used.load(Relaxed), 0);
        // Empty fast-path leaves ENDED_COUNT at 0 and takes zero locks.
        sweep_ended();
        assert_eq!(ENDED_COUNT.load(Acquire), 0);
    }
}
