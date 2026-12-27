//! Behaviour of the staging bookkeeping that runs without a GPU, written
//! against the code before its rewrite and kept with the same expected
//! values after it.
//!
//! Several statics here are shared with every other test of the crate (the
//! change count, the placed entries), so these tests use addresses no other
//! test uses and only assert what holds whatever else runs meanwhile.

use std::collections::{BTreeSet, VecDeque};
use std::hash::Hasher;
use std::sync::atomic::Ordering::{Acquire, Release};

use super::super::{SlotRecord, View};
use super::bind::{SHARDS as SHARED, shard_of as shard};
use super::changes::met_since;
use super::codec::{Carried, bytes_words, carried_entry, carried_words, entry_words};
use super::entries::{PLACED_TABLE, named};
use super::frames::SetParts as SetInner;
use super::lists::{ListOrder, Retired};
use super::ranges::RangeIndex as Ranged;
use super::region::region;
use super::*;

fn hash_of(words: &[u64]) -> u64 {
    let mut hasher = WordHasher::default();
    for &word in words {
        hasher.write_u64(word);
    }
    hasher.finish()
}

#[test]
fn key_hasher_values_are_fixed() {
    assert_eq!(hash_of(&[0]), 0);
    assert_eq!(hash_of(&[1]), 0x9e37_79bd_8ef1_b1de);
    assert_eq!(hash_of(&[0xDEAD_BEEF_0123_4567]), 0xbb6a_755e_1eb3_28f6);
    assert_eq!(hash_of(&[1, 2, 3]), 0x1bd4_23e2_a4bd_1a0a);
    // Narrow writes hash as their widened value; bytes one by one.
    let mut a = WordHasher::default();
    a.write_u32(7);
    a.write_usize(9);
    a.write_u8(3);
    assert_eq!(a.finish(), hash_of(&[7, 9, 3]));
    let mut b = WordHasher::default();
    b.write(&[1, 2]);
    assert_eq!(b.finish(), hash_of(&[1, 2]));
}

#[test]
fn record_words_pick_a_fixed_shard() {
    let at = |key: u64| {
        let picked = shard(key) as *const _;
        SHARED.iter().position(|s| std::ptr::eq(s, picked)).unwrap()
    };
    assert_eq!(at(0), 0);
    assert_eq!(at(5 << 32 | 9), 33);
    assert_eq!(at(u64::MAX), 3);
}

const GEN: u32 = 2 << 30 | 77;
const I: u32 = 4242;

fn record(carried: [u32; 5]) -> SlotRecord {
    SlotRecord {
        view_index: I,
        generation_word: GEN,
        carried_words: carried,
    }
}

#[test]
fn carried_bytes_words_are_fixed_and_round_trip() {
    let at = 0x1_2345_6780u64;
    let words = bytes_words(&record([0; 5]), at, 0x300);
    assert_eq!(words, [0x300, 0x2345_6780, 0x1, 0xFFFF_FD00, 0x0aa0_bb07]);
    assert_eq!(fed_bytes_of(&record(words)), Some((at, 0x300)));
    // Not an entry, and not a carried slot.
    assert_eq!(carried_entry(&record(words)), None);
    // A wrong check, no check, another record: nothing.
    let mut bad = words;
    bad[4] ^= 2;
    assert_eq!(fed_bytes_of(&record(bad)), None);
    bad = words;
    bad[4] = 0;
    assert_eq!(fed_bytes_of(&record(bad)), None);
    let other = SlotRecord {
        view_index: I + 1,
        generation_word: GEN,
        carried_words: words,
    };
    assert_eq!(fed_bytes_of(&other), None);
}

#[test]
fn carried_entry_words_are_fixed_and_round_trip() {
    let words = entry_words(&record([0; 5]), 17, 9);
    assert_eq!(words, [0x11, 0x9, 0x0, 0xFFFF_FE00, 0x799d_0eef]);
    assert_eq!(carried_entry(&record(words)), Some((17, 9)));
    assert_eq!(fed_bytes_of(&record(words)), None);
    let mut bad = words;
    bad[4] ^= 4;
    assert_eq!(carried_entry(&record(bad)), None);
    // The high word must be zero, even with a matching check.
    let mut high = words;
    high[2] = 1;
    high[4] = carried_words(
        &record([0; 5]),
        &Carried {
            index: 0,
            slot: 17,
            serial: 9 | 1 << 32,
            set_place: 0xFFFF_FE00,
        },
    )[4];
    assert_eq!(carried_entry(&record(high)), None);
    // A plain set position is neither.
    let set = carried_words(
        &record([0; 5]),
        &Carried {
            index: 0,
            slot: 3,
            serial: 5,
            set_place: 0,
        },
    );
    assert_eq!(carried_entry(&record(set)), None);
    assert_eq!(fed_bytes_of(&record(set)), None);
}

#[test]
fn quick_answers_nothing_without_an_entry() {
    // Past every page of the table; a constant buffer record.
    assert!(
        quick(&SlotRecord {
            view_index: u32::MAX,
            generation_word: 1,
            carried_words: [0; 5]
        })
        .is_none()
    );
    assert!(
        quick(&SlotRecord {
            view_index: 0,
            generation_word: 1 << 30 | 1,
            carried_words: [0; 5]
        })
        .is_none()
    );
    // A placed record carrying nothing.
    assert!(
        quick(&SlotRecord {
            view_index: 0x7777,
            generation_word: 2 << 30 | 1,
            carried_words: [0; 5]
        })
        .is_none()
    );
    assert!(numbered(0).is_none() || region().is_some());
}

fn met(r: &Ranged<u32, u32>, start: u64, end: u64) -> BTreeSet<u32> {
    let mut ids = BTreeSet::new();
    r.meeting(start, end, |id, &with| {
        assert_eq!(with, id * 10);
        ids.insert(id);
    });
    ids
}

fn set(ids: &[u32]) -> BTreeSet<u32> {
    ids.iter().copied().collect()
}

#[test]
fn ranges_meet_half_open() {
    let mut r: Ranged<u32, u32> = Ranged::default();
    assert_eq!(r.insert(1, 10, 100, 200), None);
    assert_eq!(r.insert(2, 20, 200, 201), None);
    assert_eq!(r.insert(3, 30, 0x10_0000, 0x50_0000), None);
    assert_eq!(r.insert(4, 40, 500, 500), None);
    assert_eq!(met(&r, 0, 100), set(&[]));
    assert_eq!(met(&r, 0, 101), set(&[1]));
    assert_eq!(met(&r, 199, 200), set(&[1]));
    assert_eq!(met(&r, 200, 201), set(&[2]));
    assert_eq!(met(&r, 150, 250), set(&[1, 2]));
    assert_eq!(met(&r, 201, 202), set(&[]));
    assert_eq!(met(&r, 0x4F_FFFF, 0x60_0000), set(&[3]));
    assert_eq!(met(&r, 0x50_0000, 0x60_0000), set(&[]));
    assert_eq!(met(&r, 0, u64::MAX), set(&[1, 2, 3, 4]));
    // A range of nothing is filed as one byte long and met by a change that
    // starts before it and reaches past its start.
    assert_eq!(met(&r, 499, 502), set(&[4]));
    assert_eq!(met(&r, 500, 502), set(&[]));
    // Again under an id: the old one is given back and replaced.
    assert_eq!(r.insert(1, 10, 1000, 1100), Some(10));
    assert_eq!(met(&r, 150, 160), set(&[]));
    assert_eq!(met(&r, 1050, 1051), set(&[1]));
    assert_eq!(r.remove(1), Some(10));
    assert_eq!(r.remove(1), None);
    assert_eq!(met(&r, 1050, 1051), set(&[]));
    assert_eq!(r.remove(4), Some(40));
}

#[test]
fn ranges_near_the_top_of_memory() {
    let mut r: Ranged<u32, u32> = Ranged::default();
    r.insert(7, 70, 1, u64::MAX);
    r.insert(8, 80, u64::MAX - 16, u64::MAX);
    assert_eq!(met(&r, 0, 1), set(&[]));
    assert_eq!(met(&r, 5, 6), set(&[7]));
    assert_eq!(met(&r, u64::MAX - 1, u64::MAX), set(&[7, 8]));
    assert_eq!(r.remove(7), Some(70));
    assert_eq!(met(&r, 5, 6), set(&[]));
    assert_eq!(met(&r, u64::MAX - 20, u64::MAX - 15), set(&[8]));
}

#[test]
fn ranges_spread_over_many_blocks() {
    let mut r: Ranged<u32, u32> = Ranged::default();
    for id in 0..64u32 {
        let from = u64::from(id) * 0x1000;
        r.insert(id, id * 10, from, from + 0x800);
    }
    assert_eq!(met(&r, 0x2_0400, 0x2_1000), set(&[32]));
    assert_eq!(met(&r, 0x2_0800, 0x2_1000), set(&[]));
    assert_eq!(met(&r, 0x0_0000, 0x4_0000), (0..64).collect());
    for id in (0..64).step_by(2) {
        r.remove(id);
    }
    assert_eq!(met(&r, 0x0_0000, 0x4_0000), (1..64).step_by(2).collect());
}

fn order() -> ListOrder {
    ListOrder {
        serial: 0,
        live: BTreeSet::new(),
        ended: VecDeque::new(),
    }
}

#[test]
fn ended_waits_for_every_list_live_at_its_stamp() {
    let mut o = order();
    // Nothing live: given back at once.
    o.ended
        .push_back((o.serial, Retired::Set(SetInner::default())));
    assert_eq!(o.due().len(), 1);
    assert!(o.ended.is_empty());
    // Lists 1 and 2 live; something ends at stamp 2.
    o.serial = 2;
    o.live.extend([1, 2]);
    o.ended.push_back((2, Retired::Set(SetInner::default())));
    assert_eq!(o.due().len(), 0);
    o.live.remove(&1);
    // List 2 still live, and the stamp is not below it.
    assert_eq!(o.due().len(), 0);
    // A list made live after the end does not hold it back.
    o.serial = 3;
    o.live.insert(3);
    o.live.remove(&2);
    assert_eq!(o.due().len(), 1);
    // In order of stamps: the first that waits holds back the later ones.
    o.serial = 4;
    o.live.insert(4);
    o.ended.push_back((2, Retired::Set(SetInner::default())));
    o.ended.push_back((4, Retired::Set(SetInner::default())));
    o.ended.push_back((3, Retired::Set(SetInner::default())));
    let due = o.due();
    assert_eq!(due.len(), 1);
    assert_eq!(o.ended.len(), 2);
    o.live.clear();
    assert_eq!(o.due().len(), 2);
}

#[test]
fn live_lists_take_growing_serials() {
    let mut first_list = ListLife::default();
    let mut second_list = ListLife::default();
    assert_eq!(first_list.number(), 0);
    let first = first_list.start();
    assert!(first > 0);
    assert_eq!(first_list.start(), first);
    let second = second_list.start();
    assert!(second > first);
    first_list.finish();
    assert_eq!(first_list.number(), 0);
    assert!(first_list.start() > second);
    drop(second_list);
}

/// Addresses no other test tells changes of.
const CHANGE_AT: u64 = 0x5A3C_0000_0000;

#[test]
fn changes_are_logged_newest_first() {
    let before = changes_told();
    changed(CHANGE_AT + 0x10, CHANGE_AT + 0x10);
    changed(CHANGE_AT + 0x20, CHANGE_AT + 0x10);
    changed(CHANGE_AT, CHANGE_AT + 0x100);
    changed(CHANGE_AT + 0x1000, CHANGE_AT + 0x1100);
    let after = changes_told();
    assert!(after >= before + 2);
    let told = changes_in(before, after).expect("the log holds them");
    let ours: Vec<(u64, u64)> = told
        .into_iter()
        .filter(|c| c.0 >> 40 == CHANGE_AT >> 40)
        .collect();
    assert_eq!(
        ours,
        vec![
            (CHANGE_AT + 0x1000, CHANGE_AT + 0x1100),
            (CHANGE_AT, CHANGE_AT + 0x100)
        ]
    );
    assert_eq!(changes_in(after, after), Some(Vec::new()));
    assert_eq!(changes_in(after, before), Some(Vec::new()));
    assert!(met_since(before, (CHANGE_AT + 0xFF, CHANGE_AT + 0x200)));
    assert!(met_since(before, (CHANGE_AT + 0x10FF, CHANGE_AT + 0x1100)));
    assert!(!met_since(before, (CHANGE_AT + 0x100, CHANGE_AT + 0x1000)));
    assert!(!met_since(after, (CHANGE_AT, CHANGE_AT + 0x2000)) || changes_told() != after);
}

/// Places no other test names placed entries at.
const PLACE: u64 = 0x6A5E_0000_0000;

/// Serializes tests that directly mutate or assert on generation counters in
/// the process-global `PLACED_TABLE` so `placed_entry_generations_wrap_to_one`
/// cannot reclaim a freshly freed slot and wrap its generation back to `1`
/// mid-test.
static PLACED_TABLE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn placed_entries_end_at_their_place_and_come_back_later() {
    let _guard = PLACED_TABLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let key = |n: u32| u64::from(2u32 << 30 | 5) << 32 | u64::from(0xE000 + n);
    let (i, generation) = named(key(1), PLACE + 0x40).expect("an entry");
    assert!(generation >= 1);
    assert_eq!(named(key(1), PLACE + 0x40), Some((i, generation)));
    let (j, _) = named(key(2), PLACE + 0x80).expect("an entry");
    assert_ne!(i, j);
    // Leaving a range ends only the entries given out inside it.
    entries_left(PLACE + 0x41, PLACE + 0x80);
    assert_eq!(named(key(1), PLACE + 0x40), Some((i, generation)));
    entries_left(PLACE + 0x40, PLACE + 0x41);
    let e = PLACED_TABLE.made(i).unwrap();
    let moved = if generation >= super::super::GENERATIONS {
        1
    } else {
        generation + 1
    };
    assert_eq!(e.generation.load(Acquire), moved);
    assert_eq!(e.key.load(Acquire), 0);
    // The record is named anew; whatever number it gets, not the old pair.
    let again = named(key(1), PLACE + 0x40).expect("an entry");
    assert_ne!(again, (i, generation));
    entries_left(PLACE, PLACE + 0x100);
}

#[test]
fn placed_entry_generations_wrap_to_one() {
    let _guard = PLACED_TABLE_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let key = u64::from(2u32 << 30 | 6) << 32 | 0xE100;
    let (i, _) = named(key, PLACE + 0x1_0000).expect("an entry");
    let e = PLACED_TABLE.made(i).unwrap();
    e.generation.store(super::super::GENERATIONS, Release);
    entries_left(PLACE + 0x1_0000, PLACE + 0x1_0001);
    assert_eq!(e.generation.load(Acquire), 1);
}

#[test]
fn views_of_nothing_are_the_titles_null_views() {
    assert!(of_nothing(&View::Shader(0, Default::default())));
    assert!(!of_nothing(&View::Shader(8, Default::default())));
}

#[test]
fn entry_fits_single_64_byte_cache_line() {
    assert_eq!(std::mem::size_of::<super::entries::Entry>(), 64);
    assert_eq!(std::mem::align_of::<super::entries::Entry>(), 64);
}

#[test]
fn read_only_find_skips_empty_shard_and_non_making_placed_entry_without_locking() {
    use super::bind::{SHARD_NONEMPTY, SHARDS, shard_index};

    let mut life = ListLife::default();
    life.start();

    // 1. Empty shard fast-path: `find()` returns `None` without locking or allocating a WordMap.
    let gen_word = 2u32 << 30 | 91;
    let empty_idx = (0x9100u32..0x9300)
        .find(|&view_index| {
            let key = record_key(view_index, gen_word);
            let s = shard_index(key);
            !SHARD_NONEMPTY[s].load(Acquire) && SHARDS[s].lock().unwrap().is_none()
        })
        .expect("at least one untouched shard exists");
    let shard_i = shard_index(record_key(empty_idx, gen_word));
    let bare_rec = SlotRecord {
        view_index: empty_idx,
        generation_word: gen_word,
        carried_words: [0; 5],
    };
    std::thread::scope(|scope| {
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        scope.spawn(move || {
            let _hold = SHARDS[shard_i].lock().unwrap();
            locked_tx.send(()).unwrap();
            done_rx.recv().unwrap();
        });
        locked_rx.recv().unwrap();
        assert!(find(&bare_rec, &life).is_none());
        assert!(quick_resolve(&bare_rec).is_none());
        done_tx.send(()).unwrap();
    });
    assert!(
        SHARDS[shard_i].lock().unwrap().is_none(),
        "read-only find must never initialize an empty shard map"
    );
    assert!(!SHARD_NONEMPTY[shard_i].load(Acquire));

    // 2. Non-making placed entry: `find()` must never lock `entry.kept` on a miss.
    {
        let _guard = PLACED_TABLE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let key = record_key(empty_idx, gen_word);
        let (entry_no, entry_gen) = named(key, PLACE + 0x2_0000).expect("placed entry");
        let blank = SlotRecord {
            view_index: empty_idx,
            generation_word: gen_word,
            carried_words: [0; 5],
        };
        let carried_rec = SlotRecord {
            carried_words: entry_words(&blank, entry_no, entry_gen),
            ..blank
        };
        let entry_ref = PLACED_TABLE.made(entry_no).expect("placed entry page made");
        assert_eq!(entry_ref.key.load(Acquire), 0);
        std::thread::scope(|scope| {
            let (locked_tx, locked_rx) = std::sync::mpsc::channel();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            scope.spawn(move || {
                let _hold = entry_ref.kept.lock().unwrap();
                locked_tx.send(()).unwrap();
                done_rx.recv().unwrap();
            });
            locked_rx.recv().unwrap();
            assert!(find(&carried_rec, &life).is_none());
            assert!(quick_resolve(&carried_rec).is_none());
            done_tx.send(()).unwrap();
        });

        // 3. Once the placed entry ends, `find()` falls through to `take_placed(..., false)`
        //    and still skips the empty shard without initializing it.
        entries_left(PLACE + 0x2_0000, PLACE + 0x2_0001);
        assert!(find(&carried_rec, &life).is_none());
        assert!(SHARDS[shard_i].lock().unwrap().is_none());
    }

    life.finish();
}
