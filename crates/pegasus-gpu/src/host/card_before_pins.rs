//! Pins of what `Host::card_before` decides without a card: what the sends
//! ahead of a submission go behind, which pieces the send-up hashes again,
//! where each declared range's results sit, and the constants each pass is
//! given. Written against the code before its rewrite; the expected values
//! stay as they are.

use std::sync::Arc;

use super::card_before_rules::{
    air_named, air_touches, allot, compare_constants, fetch_constants, hash_constants, hash_runs,
    join_declared,
};
use super::card_order::CardCopy;
use super::fake_resource::key_copy;
use super::{FastSet, QueueReach};
use crate::shadow::{CardSpan, HeldBatch, Shadow};

fn key(c: &Arc<Shadow>) -> usize {
    Arc::as_ptr(c) as usize
}

fn span(first: u32, pieces: u32, skew: u32) -> CardSpan {
    CardSpan {
        from: 0,
        to: 0,
        first,
        pieces,
        skew,
    }
}

fn batch_holding(keys: &[usize]) -> Arc<HeldBatch> {
    Arc::new(HeldBatch {
        spans: Box::new([]),
        bytes: 0,
        held_keys: keys.iter().copied().collect(),
        active_indices: Box::new([]),
    })
}

fn sorted(keys: &FastSet<usize>) -> Vec<usize> {
    let mut all: Vec<usize> = keys.iter().copied().collect();
    all.sort_unstable();
    all
}

// ---- what the sends ahead go behind ----

#[test]
fn nothing_in_the_air_above_the_waited_value_names_no_flight() {
    assert!(air_named(&[], 0).is_none());
    let t = QueueReach::default();
    assert!(air_named(&[(3, Some(&t))], 3).is_none());
    assert!(air_named(&[(2, Some(&t)), (3, None)], 5).is_none());
}

#[test]
fn the_newest_live_flight_is_named_with_the_copies_it_uses_beside_fills() {
    let mut old = QueueReach::default();
    old.copy(50).held = true;
    let mut new = QueueReach::default();
    new.copy(100).held = true;
    new.copy(200).filled = true;
    new.copy(300).written.push((0, 8));
    new.copy(400).compared = true;
    new.copy(500).refreshed.push((4, 8));
    new.copy(600).copied_from.push((0, 4));
    let (latest, named) = air_named(&[(4, Some(&old)), (6, Some(&new))], 4).unwrap();
    assert_eq!(latest, 6);
    let named = named.unwrap();
    assert_eq!(sorted(&named.keys), vec![100, 300, 400, 500, 600]);
    assert!(named.batches.is_empty());
    assert!(!named.contains(&50));
    assert!(!named.contains(&200));
}

#[test]
fn batches_of_live_flights_are_named_once_each() {
    let shared = batch_holding(&[7, 8]);
    let own = batch_holding(&[9]);
    let mut a = QueueReach::default();
    a.batches.push(shared.clone());
    let mut b = QueueReach::default();
    b.batches.push(shared.clone());
    b.batches.push(own.clone());
    let (latest, named) = air_named(&[(1, Some(&a)), (2, Some(&b))], 0).unwrap();
    assert_eq!(latest, 2);
    let named = named.unwrap();
    assert_eq!(named.batches.len(), 2);
    assert!(Arc::ptr_eq(&named.batches[0], &shared));
    assert!(Arc::ptr_eq(&named.batches[1], &own));
    assert!(named.keys.is_empty());
    assert!(named.contains(&7) && named.contains(&8) && named.contains(&9));
    assert!(!named.contains(&10));
}

#[test]
fn one_live_flight_of_unknown_use_leaves_the_named_copies_unknown() {
    let mut known = QueueReach::default();
    known.copy(1).held = true;
    let (latest, named) = air_named(&[(5, Some(&known)), (6, None), (7, Some(&known))], 0).unwrap();
    assert_eq!(latest, 7);
    assert!(named.is_none());
    let (latest, named) = air_named(&[(5, None), (6, Some(&known))], 0).unwrap();
    assert_eq!(latest, 6);
    assert!(named.is_none());
    // An unknown flight at or under the waited value does not count.
    let (latest, named) = air_named(&[(5, None), (6, Some(&known))], 5).unwrap();
    assert_eq!(latest, 6);
    assert_eq!(sorted(&named.unwrap().keys), vec![1]);
}

#[test]
fn sends_touch_the_air_when_its_copies_are_unknown_or_named() {
    let changed = key_copy(0x1000, 0x1000);
    let other = key_copy(0x4000, 0x1000);
    let source = key_copy(0x8000, 0x1000);
    let target = key_copy(0xc000, 0x1000);
    let dirty = vec![(changed.clone(), vec![(0, 16)])];
    let copies = vec![CardCopy {
        src: Arc::clone(&source),
        from: 0,
        dst: target.clone(),
        to: 0,
        len: 16,
    }];
    // Unknown: always touched, even with nothing to send.
    assert!(air_touches(&None, &[], &[]));
    assert!(air_touches(&None, &dirty, &copies));

    let named_of = |keys: &[usize], batch: &[usize]| {
        let mut t = QueueReach::default();
        for &k in keys {
            t.copy(k).held = true;
        }
        if !batch.is_empty() {
            t.batches.push(batch_holding(batch));
        }
        air_named(&[(1, Some(&t))], 0).unwrap().1
    };
    assert!(air_touches(&named_of(&[key(&changed)], &[]), &dirty, &[]));
    assert!(!air_touches(
        &named_of(&[key(&other)], &[]),
        &dirty,
        &copies
    ));
    assert!(air_touches(&named_of(&[key(&source)], &[]), &[], &copies));
    assert!(air_touches(&named_of(&[], &[key(&target)]), &[], &copies));
    assert!(air_touches(&named_of(&[], &[key(&changed)]), &dirty, &[]));
    assert!(!air_touches(&named_of(&[key(&changed)], &[]), &[], &[]));
}

// ---- the send-up's hashing ----

#[test]
fn the_send_up_hashes_a_new_copy_whole_and_otherwise_each_changed_range() {
    let copy = key_copy(0x1_8000, 0x30000);
    let changed = [(0x100, 0x200), (0x2_0000, 0x2_8000), (0x2_f000, 0x9_0000)];
    let at = |from: u32, to: u32, first: u32, pieces: u32| CardSpan {
        from,
        to,
        first,
        pieces,
        skew: 0x8000,
    };
    assert_eq!(
        hash_runs(&copy, &changed, std::slice::from_ref(&copy)),
        vec![at(0, 0x30000, 0, 4)]
    );
    assert_eq!(
        hash_runs(&copy, &changed, &[key_copy(0x1_8000, 0x30000)]),
        vec![
            at(0x100, 0x200, 0, 1),
            at(0x2_0000, 0x2_8000, 2, 1),
            at(0x2_f000, 0x3_0000, 3, 1)
        ]
    );
    assert_eq!(hash_runs(&copy, &[], &[]), Vec::new());
    assert_eq!(
        hash_runs(&copy, &[], std::slice::from_ref(&copy)),
        vec![at(0, 0x30000, 0, 4)]
    );
}

#[test]
fn the_send_ups_pass_is_given_the_run_and_the_copys_size() {
    assert_eq!(
        hash_constants(&span(4, 2, 0x100), 0x5_0000),
        [4, 0x100, 0x5_0000, 2, 0, 0]
    );
    assert_eq!(
        hash_constants(&span(0, 1, 0), 0x1_0000_0010),
        [0, 0, 0x10, 1, 0, 0]
    );
}

// ---- the compare's results ----

#[test]
fn declared_ranges_are_sorted_and_joined_where_they_overlap_or_meet() {
    let ranges = vec![(30, 40), (0, 10), (10, 20), (35, 50), (60, 60), (5, 8)];
    assert_eq!(join_declared(&ranges), vec![(0, 20), (30, 50), (60, 60)]);
    assert_eq!(join_declared(&Vec::new()), Vec::new());
    assert_eq!(join_declared(&[(7, 9)]), vec![(7, 9)]);
    assert_eq!(
        join_declared(&[(9, 12), (1, 3), (3, 3), (4, 6)]),
        vec![(1, 3), (4, 6), (9, 12)]
    );
}

#[test]
fn results_are_allotted_in_order_while_the_area_has_room() {
    // Ten dwords of results.
    let bytes = 40;
    let mut at = 0;
    assert_eq!(allot(&mut at, true, &span(0, 4, 0), bytes), (0, true));
    assert_eq!(at, 4);
    assert_eq!(allot(&mut at, true, &span(0, 3, 0), bytes), (4, true));
    assert_eq!(at, 7);
    // Eleven would not fit: not compared, and the next range keeps the place.
    assert_eq!(allot(&mut at, true, &span(0, 4, 0), bytes), (7, false));
    assert_eq!(at, 7);
    // Exactly to the end fits.
    assert_eq!(allot(&mut at, true, &span(0, 3, 0), bytes), (7, true));
    assert_eq!(at, 10);
    // Without the hashes from before a range is never compared.
    let mut fresh = 0;
    assert_eq!(allot(&mut fresh, false, &span(0, 1, 0), bytes), (0, false));
    assert_eq!(fresh, 0);
    // A plan still in the air holds the start of the area.
    let mut behind = 9;
    assert_eq!(allot(&mut behind, true, &span(0, 1, 0), bytes), (9, true));
    assert_eq!(allot(&mut behind, true, &span(0, 1, 0), bytes), (10, false));
    assert_eq!(behind, 10);
}

#[test]
fn the_compare_stores_its_hashes_only_for_a_flight() {
    assert_eq!(
        compare_constants(&span(2, 3, 0x8000), 0x3_0000, 5, true),
        [2, 0x8000, 0x3_0000, 3, 20, 2]
    );
    assert_eq!(
        compare_constants(&span(2, 3, 0x8000), 0x3_0000, 5, false),
        [2, 0x8000, 0x3_0000, 3, 20, 1]
    );
    assert_eq!(
        compare_constants(&span(0, 1, 0), 0x1_0000_0010, 0, false),
        [0, 0, 0x10, 1, 0, 1]
    );
}

#[test]
fn the_fetch_in_flight_runs_one_group_per_piece_within_the_dispatch_limit() {
    assert_eq!(
        fetch_constants(&span(1, 0, 0x10), 0x2_0000, 3, 9, 1024),
        [1, 0x10, 0x2_0000, 0, 12, 9, 1024, 1]
    );
    assert_eq!(
        fetch_constants(&span(0, 5, 0), 0x5_0000, 0, u32::MAX, 32768),
        [0, 0, 0x5_0000, 5, 0, u32::MAX, 32768, 5]
    );
    assert_eq!(
        fetch_constants(&span(0, 70_000, 0), 0x1_0000, 2, 0, 1)[7],
        65535
    );
}
