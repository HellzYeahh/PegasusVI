//! Pins for the readback objects' bookkeeping: naming and overlap, what a
//! read lock is counted as, what a lock's close takes for a CPU write, the
//! hash an upload leaves, and how declared ranges are joined and clipped.

use super::*;
use crate::{regions, shadow, wcheap};
use windows::core::Interface;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

pub(super) fn hold() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn count(slot: usize) -> u64 {
    TALLY.get(slot)
}

fn alive(rb: &TrackedReadback) -> bool {
    *rb.live()
}

#[test]
fn objects_are_named_by_start_and_an_overlapping_creation_lets_the_old_go() {
    let _g = hold();
    let memory = vec![0x5au8; 0x400];
    let base = memory.as_ptr() as usize;

    created(base, 0x100, false);
    let first = at(base).expect("named at its start");
    assert_eq!((first.base, first.size), (base, 0x100));
    assert!(of(base, 0x100).is_some());
    assert!(of(base, 0x80).is_none());
    assert!(at(base + 0x10).is_none());
    assert!(alive(&first));

    // A second object after the first, not touching it.
    created(base + 0x100, 0x100, true);
    assert!(at(base).is_some());
    assert!(at(base + 0x100).is_some());

    // A creation over both of them lets both go.
    // (Other tests make and release objects at their own addresses at the
    // same time, so the process-wide counts are checked as lower bounds.)
    let over = count(OBJECTS_COVERED);
    let second = at(base + 0x100).unwrap();
    created(base + 0x80, 0x100, false);
    assert!(count(OBJECTS_COVERED) >= over + 2);
    assert!(!alive(&first));
    assert!(!alive(&second));
    assert!(at(base).is_none());
    assert!(at(base + 0x100).is_none());
    let third = at(base + 0x80).expect("the newest stands");
    assert!(alive(&third));

    // A creation ending where another starts leaves it alone.
    created(base, 0x80, true);
    assert!(alive(&third));
    assert!(at(base + 0x80).is_some_and(|rb| Arc::ptr_eq(&rb, &third)));

    let released_before = count(OBJECTS_RELEASED);
    assert!(released(base + 0x80));
    assert!(!alive(&third));
    assert!(!released(base + 0x80));
    assert!(released(base));
    assert!(!released(base));
    assert!(count(OBJECTS_RELEASED) >= released_before + 2);
    drop(memory);
}

#[test]
fn read_locks_are_counted_by_what_they_find() {
    let _g = hold();
    let memory = vec![0u8; 0x40];
    let base = memory.as_ptr() as usize;
    created(base, memory.len(), true);
    let rb = at(base).unwrap();

    let w = count(LOCKS_FOR_WRITE);
    locked(&rb, false);
    assert_eq!(count(LOCKS_FOR_WRITE), w + 1);

    // Never written by the card.
    let n = count(READ_UNWRITTEN);
    locked(&rb, true);
    assert_eq!(count(READ_UNWRITTEN), n + 1);

    // A copy in the air, none landed.
    rb.trips
        .flying
        .lock()
        .unwrap()
        .push_back(crate::frame::frame_index());
    let n = count(READ_PENDING);
    locked(&rb, true);
    assert_eq!(count(READ_PENDING), n + 1);

    // A copy landed and a newer one in the air: its age is at least 1.
    rb.trips
        .landed_after
        .store(crate::frame::frame_index() + 1, Relaxed);
    let n = count(READ_OLDER);
    locked(&rb, true);
    assert_eq!(count(READ_OLDER), n + 1);

    // Everything sent has landed.
    rb.trips.flying.lock().unwrap().clear();
    let n = count(READ_FRESH);
    locked(&rb, true);
    assert_eq!(count(READ_FRESH), n + 1);

    assert!(released(base));
    drop(memory);
}

#[test]
fn a_close_finds_a_cpu_write_only_where_title_memory_changed() {
    let _g = hold();
    let mut memory = vec![7u8; 0x80];
    let base = memory.as_ptr() as usize;
    created(base, memory.len(), false);
    let rb = at(base).unwrap();
    assert_eq!(
        *rb.left.digest.lock().unwrap(),
        Some(*blake3::hash(&memory).as_bytes())
    );

    let (closes, same, cpu) = (
        count(LOCK_CLOSES),
        count(CLOSE_SAME),
        count(CLOSE_CPU_WRITE),
    );
    closing(&rb);
    assert_eq!(count(LOCK_CLOSES), closes + 1);
    assert_eq!(count(CLOSE_SAME), same + 1);
    assert_eq!(count(CLOSE_CPU_WRITE), cpu);

    memory[5] = 9;
    let (bytes, in_air, no_copy) = (
        count(CLOSE_CPU_BYTES),
        count(CLOSE_CPU_FLYING),
        count(CLOSE_CPU_NO_CARD),
    );
    closing(&rb);
    assert_eq!(count(CLOSE_CPU_WRITE), cpu + 1);
    assert_eq!(count(CLOSE_CPU_BYTES), bytes + 0x80);
    assert_eq!(count(CLOSE_CPU_FLYING), in_air);
    assert_eq!(count(CLOSE_CPU_NO_CARD), no_copy + 1);

    // With a copy in the air.
    rb.trips.flying.lock().unwrap().push_back(0);
    closing(&rb);
    assert_eq!(count(CLOSE_CPU_FLYING), in_air + 1);
    rb.trips.flying.lock().unwrap().clear();

    // An upload of the bytes as they are now: the next close finds them
    // as the layer left them; `seq` moves by two.
    let seq = rb.left.turn.load(Relaxed);
    sent_up(&rb, &memory);
    assert_eq!(rb.left.turn.load(Relaxed), seq + 2);
    assert_eq!(
        *rb.left.digest.lock().unwrap(),
        Some(*blake3::hash(&memory).as_bytes())
    );
    let same = count(CLOSE_SAME);
    closing(&rb);
    assert_eq!(count(CLOSE_SAME), same + 1);

    // While a landing is under way nothing is judged.
    rb.left.landing_begins();
    let not_judged = count(CLOSE_BUSY);
    closing(&rb);
    assert_eq!(count(CLOSE_BUSY), not_judged + 1);
    rb.left.landing_ends(None);
    // No hash left: any close is a CPU write.
    let cpu = count(CLOSE_CPU_WRITE);
    closing(&rb);
    assert_eq!(count(CLOSE_CPU_WRITE), cpu + 1);

    assert!(released(base));
    drop(memory);
}

#[test]
fn landing_nothing_does_nothing() {
    land(Vec::new());
}

const GUEST: usize = 0x4000;

/// The title's creation of `[base, base + size)` with the readback mark and
/// an unordered-access bind, taken for the card; its card copy (needs the
/// D3D12 host).
pub(super) fn taken_as_readback(base: usize, size: usize) -> Arc<Shadow> {
    const UNORDERED_BIND: u16 = 0x80;
    const READBACK_MARK: u16 = 0x10;
    wcheap::creating(UNORDERED_BIND, READBACK_MARK, true, false);
    shadow::register(1, base as u64, size as u64);
    wcheap::create_ended(true);
    shadow::find(base as u64, size as u64).expect("GPU copy of the guest object")
}

/// A coherent-heap guest buffer taken as a readback object.
fn guest_shadow(memory: &[u8]) -> Arc<Shadow> {
    let address = memory.as_ptr() as usize;
    regions::reserved(address, memory.len(), 0x2000, 0x183, 0x22004, false);
    taken_as_readback(address, memory.len())
}

#[test]
#[ignore = "requires a hardware D3D12 adapter"]
fn declared_ranges_are_joined_and_clipped_to_the_object() {
    let _g = hold();
    let host = crate::host::host().expect("D3D12 host");
    let memory = vec![0u8; GUEST];
    let base = memory.as_ptr() as usize;
    let shadow = guest_shadow(&memory);

    let mut w = WrittenRanges {
        shadow: shadow.clone(),
        spans: Vec::new(),
    };
    w.insert(100, 200);
    assert_eq!(w.spans, [(100, 200)]);
    w.insert(300, 400);
    assert_eq!(w.spans, [(100, 200), (300, 400)]);
    w.insert(10, 20);
    assert_eq!(w.spans, [(10, 20), (100, 200), (300, 400)]);
    // Touching at either end joins.
    w.insert(200, 250);
    assert_eq!(w.spans, [(10, 20), (100, 250), (300, 400)]);
    w.insert(5, 10);
    assert_eq!(w.spans, [(5, 20), (100, 250), (300, 400)]);
    // Inside one: nothing changes.
    w.insert(120, 130);
    assert_eq!(w.spans, [(5, 20), (100, 250), (300, 400)]);
    // Over several.
    w.insert(150, 350);
    assert_eq!(w.spans, [(5, 20), (100, 400)]);
    w.insert(0, 1000);
    assert_eq!(w.spans, [(0, 1000)]);
    w.insert(2000, 3000);
    assert_eq!(w.spans, [(0, 1000), (2000, 3000)]);

    // Through a list: one list's declarations, two lists merged, ranges
    // outside the object clipped or dropped.
    let a = host.new_list().unwrap();
    let b = host.new_list().unwrap();
    a.note_readback(&shadow, base + 0x10, 0x10);
    a.note_readback(&shadow, base + 0x20, 0x10);
    a.note_readback(&shadow, base.saturating_sub(0x100), 0x80);
    b.note_readback(&shadow, base + 0x18, 0x40);
    b.note_readback(&shadow, base + GUEST - 8, 0x100);
    b.note_readback(&shadow, base + GUEST + 0x10, 0x10);
    b.note_readback(&shadow, base + 0x200, 0);
    let outbound = copies(host, &[&a, &b], 1);
    assert_eq!(outbound.len(), 1);
    assert_eq!(outbound[0].spans, [(0x10, 0x58), (GUEST - 8, GUEST)]);
    assert_eq!(outbound[0].byte_count(), 0x48 + 8);
    assert!(Arc::ptr_eq(&outbound[0].card, &shadow));
    let no_list = count(TRIPS_UNRECORDED);
    not_recorded(&outbound);
    assert_eq!(count(TRIPS_UNRECORDED), no_list + 1);
    a.close();
    b.close();
    drop(outbound);
    wcheap::released(base, 2);
    drop(memory);
}

fn spare_buffers(rb: &TrackedReadback) -> usize {
    rb.staging.lock().unwrap().len()
}

#[test]
#[ignore = "requires a hardware D3D12 adapter"]
fn readback_buffers_are_reused_once_their_submission_finished_and_at_most_four_kept() {
    let _g = hold();
    let host = crate::host::host().expect("D3D12 host");
    let memory = vec![0u8; 0x100];
    let base = memory.as_ptr() as usize;
    created(base, memory.len(), true);
    let rb = at(base).unwrap();
    let f = crate::host::finished_through();
    let staging_before = count(STAGING_MADE);
    let bytes = count(STAGING_BYTES);

    let first = rb.staging_for(host, f).unwrap();
    assert_eq!(count(STAGING_MADE), staging_before + 1);
    assert_eq!(count(STAGING_BYTES), bytes + 0x100);
    // Used by a finished submission: handed out again.
    let again = rb.staging_for(host, f + 1).unwrap();
    assert_eq!(first.as_raw(), again.as_raw());
    assert_eq!(count(STAGING_MADE), staging_before + 1);
    // Now in use by one not finished: new ones, kept up to four.
    let mut new = Vec::new();
    for n in 2..=5 {
        new.push(rb.staging_for(host, f + n).unwrap());
    }
    assert_eq!(count(STAGING_MADE), staging_before + 5);
    assert_eq!(spare_buffers(&rb), 4);
    assert!(new.iter().all(|b| b.as_raw() != first.as_raw()));
    let one_more = rb.staging_for(host, f + 6).unwrap();
    assert_eq!(count(STAGING_MADE), staging_before + 6);
    assert_eq!(spare_buffers(&rb), 4);
    assert!(new.iter().all(|b| b.as_raw() != one_more.as_raw()));
    assert!(released(base));
    drop(memory);
}
