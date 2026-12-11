//! The host copy object behind each slot of the range, looked up at every
//! bind. The table is read under a shared lock; each recording thread also
//! keeps the last answers in a small cache of its own, dropped whenever the
//! table changes, so a bind usually takes no lock at all.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockWriteGuard};

use crate::shadow::Shadow;

/// Per slot of the range: the shadow of the buffer that covers it (an own
/// buffer's in each slot it spans), or nothing.
static BY_SLOT: RwLock<Vec<Option<Arc<Shadow>>>> = RwLock::new(Vec::new());

/// Raised under the table's write lock at every change, so a thread can tell
/// that what it cached is stale.
static VERSION: AtomicU64 = AtomicU64::new(1);

/// Entries in each thread's cache; a power of two, picked by the slot's low
/// bits.
const WAYS: usize = 16;

/// A thread's cached answers: the table version they were read at, and per
/// way the slot it answers for (`u32::MAX` for none) with its shadow.
struct Cache {
    version: u64,
    ways: [(u32, Option<Arc<Shadow>>); WAYS],
}

impl Cache {
    /// Forgets every answer and marks the cache as of `version`.
    fn renew(&mut self, version: u64) {
        for way in &mut self.ways {
            *way = (u32::MAX, None);
        }
        self.version = version;
    }
}

thread_local! {
    static CACHE: RefCell<Cache> = const {
        RefCell::new(Cache { version: 0, ways: [const { (u32::MAX, None) }; WAYS] })
    };
}

fn table_mut() -> RwLockWriteGuard<'static, Vec<Option<Arc<Shadow>>>> {
    BY_SLOT.write().unwrap_or_else(|e| e.into_inner())
}

/// The range now has `count` slots, none covered.
pub(super) fn reset(count: usize) {
    let mut table = table_mut();
    *table = vec![None; count];
    VERSION.fetch_add(1, Ordering::Release);
}

/// Slots `[first, first + count)` are now covered by `shadow` (or by nothing).
/// While the table is still locked, the staged views over those slots'
/// addresses (`[start, end)`) are told they changed, so no bind can see the
/// new table and an old staged view together.
pub(super) fn cover(first: u32, count: u32, shadow: Option<Arc<Shadow>>, start: u64, end: u64) {
    let mut table = table_mut();
    for slot in first..first + count {
        if let Some(entry) = table.get_mut(slot as usize) {
            *entry = shadow.clone();
        }
    }
    VERSION.fetch_add(1, Ordering::Release);
    crate::descriptor::stage::changed(start, end);
}

/// The shadow covering `slot`, from this thread's cache when it is current.
pub(super) fn shadow_of(slot: u32) -> Option<Arc<Shadow>> {
    let seen = VERSION.load(Ordering::Acquire);
    CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if cache.version != seen {
            cache.renew(seen);
        }
        let way = slot as usize & (WAYS - 1);
        if cache.ways[way].0 == slot {
            return cache.ways[way].1.clone();
        }
        // Read the version again under the lock: the answer belongs to that
        // version, which may be newer than the one checked above.
        let (answer, version) = {
            let table = BY_SLOT.read().unwrap_or_else(|e| e.into_inner());
            let version = VERSION.load(Ordering::Acquire);
            (table.get(slot as usize).cloned().flatten(), version)
        };
        if version != cache.version {
            cache.renew(version);
        }
        cache.ways[way] = (slot, answer.clone());
        answer
    })
}
