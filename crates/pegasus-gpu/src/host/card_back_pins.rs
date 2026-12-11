//! Pins of what the card-back path decides without a card: which pieces
//! of a landed plan are fetched and where they land in the fetch buffer
//! (`Host::card_back`, `Host::relay_card_back`), which come from the slots
//! of the fetch inside flights and when a landing must go the ordinary way
//! (`Host::relay_card_inflight`), and what a landing gathers of the
//! flights' declared writes (`Host::relay_land`). Written against the code
//! before its rewrite; the expected values stay as they are.

use std::collections::HashSet;
use std::sync::Arc;

use super::card_back_rules::{add_in_air, back_pieces, gather_back, inflight_pieces, relay_pieces};
use super::card_plan::{CardPlan, CardRange};
use super::fake_resource::key_copy;
use super::{INFLIGHT_NONE, INFLIGHT_SLOT};
use crate::shadow::Shadow;

/// The title address of the test copies: 32 KiB into a 64 KiB piece.
const START: u64 = 0x1_8000;

fn key(c: &Arc<Shadow>) -> usize {
    Arc::as_ptr(c) as usize
}

/// A declared range `[from, to)` (offsets in the copy), its results at `at`.
fn range(copy: &Arc<Shadow>, from: usize, to: usize, at: u32, compared: bool) -> CardRange {
    let base = START as usize;
    CardRange {
        shadow: Arc::clone(copy),
        declared: (base + from, base + to),
        span: copy.card_span(base + from, base + to).unwrap(),
        at,
        compared,
    }
}

fn plan(ranges: Vec<CardRange>, sent_as: u64, inflight: bool, landed: u32) -> CardPlan {
    CardPlan {
        queue: 0,
        ranges,
        compare_list: None,
        _synced: Vec::new(),
        lists: Vec::new(),
        sent_as,
        fetches_itself: inflight,
        landed_mark: landed,
    }
}

// ---- the ordinary fetch ----

#[test]
fn a_waited_for_plan_fetches_flagged_pieces_and_every_piece_of_an_uncompared_range() {
    let copy = key_copy(START, 0x30000);
    let landed = plan(
        vec![
            range(&copy, 0x100, 0x2_8000, 0, true),
            range(&copy, 0x2_0000, 0x3_0000, 3, false),
        ],
        4,
        false,
        0,
    );
    let mut seen = HashSet::new();
    assert_eq!(
        back_pieces(&landed, &[1, 0, 0, 0, 0, 0], &mut seen),
        (
            vec![
                (0, 0x100, 0x8000, 0),
                (1, 0x2_0000, 0x2_8000, 0x7f00),
                (1, 0x2_8000, 0x3_0000, 0xff00)
            ],
            0x1_7f00
        )
    );
    // Fetched already since the card was last waited for: left out.
    let mut seen = HashSet::from([(key(&copy), 0x2_0000, 0x2_8000)]);
    assert_eq!(
        back_pieces(&landed, &[0, 0, 1, 0, 0, 0], &mut seen),
        (
            vec![
                (0, 0x1_8000, 0x2_8000, 0),
                (1, 0x2_8000, 0x3_0000, 0x1_0000)
            ],
            0x1_8000
        )
    );
    assert!(seen.contains(&(key(&copy), 0x1_8000, 0x2_8000)));
}

#[test]
fn a_landing_fetches_a_piece_flagged_under_any_range_under_all_once() {
    let copy = key_copy(START, 0x30000);
    let other = key_copy(START, 0x2_0000);
    let first = plan(
        vec![
            range(&copy, 0x100, 0x2_8000, 0, true),
            range(&copy, 0x2_0000, 0x3_0000, 3, false),
        ],
        4,
        false,
        0,
    );
    let quiet = plan(vec![range(&copy, 0x2_8000, 0x2_9000, 5, true)], 5, false, 0);
    let short = plan(vec![range(&other, 0, 0x2_0000, 6, true)], 6, false, 0);
    let (got, total) = relay_pieces(&[&first, &quiet, &short], &[0, 1, 0, 0, 0, 0, 0]);
    let got: Vec<(bool, usize, usize, u64)> = got
        .iter()
        .map(|(c, lo, hi, at)| (Arc::ptr_eq(c, &copy), *lo, *hi, *at))
        .collect();
    assert_eq!(
        got,
        vec![
            (true, 0x8000, 0x1_8000, 0),
            (true, 0x1_8000, 0x2_8000, 0x1_0000),
            (true, 0x2_0000, 0x2_8000, 0x2_0000),
            (true, 0x2_8000, 0x3_0000, 0x2_8000),
            // Past the end of the results: fetched.
            (false, 0x8000, 0x1_8000, 0x3_0000),
            (false, 0x1_8000, 0x2_0000, 0x4_0000),
        ]
    );
    assert_eq!(total, 0x4_8000);
    assert_eq!(relay_pieces(&[&quiet], &[0, 0, 0, 0, 0, 0]).1, 0);
}

// ---- the fetch inside flights ----

const RING: usize = 0x1000_0000;

#[test]
fn flagged_pieces_land_from_the_slot_of_their_ticket() {
    let copy = key_copy(START, 0x30000);
    let flight = plan(vec![range(&copy, 0x100, 0x2_8000, 0, true)], 7, true, 10);
    let got = inflight_pieces(
        &[&flight],
        &[0, 1, 1],
        &[INFLIGHT_NONE, 11, 12],
        4,
        RING,
        &[],
    )
    .unwrap();
    let got: Vec<(usize, usize, usize, u64)> = got
        .iter()
        .map(|(_, lo, hi, at, after)| (*lo, *hi, *at, *after))
        .collect();
    let slot = INFLIGHT_SLOT as usize;
    assert_eq!(
        got,
        vec![
            (0x8000, 0x1_8000, RING + 3 * slot, 7),
            (0x1_8000, 0x2_8000, RING, 7)
        ]
    );
}

#[test]
fn bytes_an_ordinary_fetch_brought_after_a_flight_ran_are_left_out_of_its_slot() {
    let copy = key_copy(START, 0x30000);
    let elsewhere = key_copy(START, 0x30000);
    let flight = plan(vec![range(&copy, 0x100, 0x2_8000, 0, true)], 7, true, 10);
    let brought = vec![
        (Arc::clone(&copy), 0x9000, 0xa000, 7),
        (Arc::clone(&copy), 0x1_9000, 0x1_a000, 6),
        (Arc::clone(&elsewhere), 0x1_9000, 0x1_a000, 9),
    ];
    let got = inflight_pieces(
        &[&flight],
        &[0, 1, 1],
        &[INFLIGHT_NONE, 11, 12],
        4,
        RING,
        &brought,
    )
    .unwrap();
    let got: Vec<(usize, usize, usize)> = got
        .iter()
        .map(|(_, lo, hi, at, _)| (*lo, *hi, *at))
        .collect();
    let slot = INFLIGHT_SLOT as usize;
    assert_eq!(
        got,
        vec![
            (0x8000, 0x9000, RING + 3 * slot),
            (0xa000, 0x1_8000, RING + 3 * slot + 0x2000),
            (0x1_8000, 0x2_8000, RING),
        ]
    );
}

#[test]
fn a_landing_goes_the_ordinary_way_when_any_plan_cannot_use_the_slots() {
    let copy = key_copy(START, 0x30000);
    let ok = plan(vec![range(&copy, 0x100, 0x2_8000, 0, true)], 7, true, 10);
    let flags = [0, 1, 1];
    let tickets = [INFLIGHT_NONE, 11, 12];
    // The compare's list did not fetch.
    let unfetched = plan(vec![range(&copy, 0x100, 0x2_8000, 0, true)], 7, false, 10);
    assert!(inflight_pieces(&[&ok, &unfetched], &flags, &tickets, 4, RING, &[]).is_none());
    // A range was not compared.
    let whole = plan(vec![range(&copy, 0x100, 0x2_8000, 0, false)], 7, true, 10);
    assert!(inflight_pieces(&[&whole], &flags, &tickets, 4, RING, &[]).is_none());
    // A flagged piece drew no ticket.
    assert!(inflight_pieces(&[&ok], &flags, &[0, INFLIGHT_NONE, 12], 4, RING, &[]).is_none());
    // A ticket a whole ring ahead of the landed mark had no slot.
    assert!(inflight_pieces(&[&ok], &flags, &[0, 11, 14], 4, RING, &[]).is_none());
    // Results short of the range.
    assert!(inflight_pieces(&[&ok], &[0, 1], &tickets, 4, RING, &[]).is_none());
    // A plan with no ranges is passed over, whatever its switch.
    let empty = plan(Vec::new(), 8, false, 0);
    assert_eq!(
        inflight_pieces(&[&empty], &[], &[], 4, RING, &[]).map(|p| p.len()),
        Some(0)
    );
    // An unflagged piece's ticket is not looked at.
    assert_eq!(
        inflight_pieces(
            &[&ok],
            &[0, 0, 1],
            &[INFLIGHT_NONE, INFLIGHT_NONE, 12],
            4,
            RING,
            &[]
        )
        .map(|p| p.len()),
        Some(1)
    );
}

// ---- what a landing gathers ----

#[test]
fn a_landing_gathers_each_copys_declared_ranges_once_in_first_seen_order() {
    let a = key_copy(0x1000, 0x1000);
    let b = key_copy(0x8000, 0x1000);
    let first = vec![(Arc::clone(&a), vec![(0, 4), (8, 12)])];
    let second = vec![
        (Arc::clone(&b), vec![(1, 2)]),
        (Arc::clone(&a), vec![(8, 12), (16, 20), (0, 4)]),
    ];
    let got = gather_back([first.as_slice(), second.as_slice()].into_iter());
    assert_eq!(got.len(), 2);
    assert!(Arc::ptr_eq(&got[0].0, &a) && Arc::ptr_eq(&got[1].0, &b));
    assert_eq!(got[0].1, vec![(0, 4), (8, 12), (16, 20)]);
    assert_eq!(got[1].1, vec![(1, 2)]);
    assert!(gather_back(std::iter::empty()).is_empty());
}

#[test]
fn a_flight_in_the_air_adds_its_declared_bottom_and_closed_ranges() {
    let a = key_copy(0x1000, 0x1000);
    let mut ranges = vec![(100, 101)];
    let mut copy_ranges = vec![(5, 100, 101)];
    add_in_air(
        &[(Arc::clone(&a), vec![(0, 4), (6, 7)])],
        &[(10, 12)],
        [(99, 20, 24), (98, 30, 31)].into_iter(),
        &mut ranges,
        &mut copy_ranges,
    );
    assert_eq!(
        ranges,
        vec![(100, 101), (0, 4), (6, 7), (10, 12), (20, 24), (30, 31)]
    );
    assert_eq!(
        copy_ranges,
        vec![
            (5, 100, 101),
            (key(&a), 0, 4),
            (key(&a), 6, 7),
            (0, 10, 12),
            (99, 20, 24),
            (98, 30, 31)
        ]
    );
}
