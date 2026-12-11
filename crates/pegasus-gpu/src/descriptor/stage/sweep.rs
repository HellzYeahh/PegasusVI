//! Letting go of kept views nobody uses any more, and ending the sets of
//! threads that stopped making per-frame views.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::{Arc, Mutex};

use super::bind::{Kept, RANGED_PLACED, SHARDS};
use super::changes::slot_moved;
use super::entries::{EntryPages, PLACED_TABLE, RANGED, RANGED_ENTRIES, TABLE};
use super::frames::THREADS;
use super::lists::{Retired, retire, retire_all};
use super::lock;
use super::ranges::RangeIndex;
use super::report::{Tally, tally, tally_by};
use super::{IDLE_FRAMES, SWEEP_EVERY};

/// At most every [`SWEEP_EVERY`] frames, called by the submitting thread
/// before a submission starts: lets go of kept views unused for
/// [`IDLE_FRAMES`] frames or no longer answering, and rolls the sets of
/// threads that stopped making per-frame views.
pub(crate) fn sweep_idle() {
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
    SHARDS.iter().for_each(|shard| sweep_shard(shard, current));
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

/// Lets go of `table`'s views that are idle or whose key was cleared.
fn sweep_table(
    table: &EntryPages,
    index: &Mutex<Option<RangeIndex<u32, u32>>>,
    counted_as: Tally,
    current: u64,
) {
    for (first, page) in table.pages() {
        for (offset, entry) in page.iter().enumerate() {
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
            // Being made right now: try again next sweep.
            let Ok(mut held) = entry.kept.try_lock() else {
                continue;
            };
            if entry.key.load(Acquire) != 0 {
                continue;
            }
            entry.used.store(0, Relaxed);
            // Key cleared, then pointer: nothing finds it now, so it ends.
            entry.view.store(std::ptr::null_mut(), Release);
            if let Some(gone) = held.take() {
                tally(counted_as);
                retire(Retired::Kept(gone));
            }
            // Under the entry lock, as a making updates the index.
            if let Some(index) = lock(index).as_mut() {
                index.remove((first + offset) as u32);
            }
        }
    }
}

/// Lets go of the idle views of one kept-by-address shard.
fn sweep_shard(shard: &super::bind::Shard, current: u64) {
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
