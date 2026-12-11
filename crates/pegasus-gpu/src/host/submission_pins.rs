//! Pins of the submission path's decisions that run without a card: the
//! inflight fetch's slot arithmetic, the late line's ordering rules (what a
//! submission must go behind, what blocks it, what the card may do in queue
//! order), and what a list's steps do when it is submitted. Written against
//! the code before its rewrite; the expected values stay as they are.

use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use super::fake_resource::key_copy;
use super::pix_test_support::mock_host_list;
use super::*;
use crate::askwhy::{Ask, Who};
use crate::queue::Written;

fn key(c: &Arc<crate::shadow::Shadow>) -> usize {
    Arc::as_ptr(c) as usize
}

// ---- the inflight fetch's slots and tickets ----

#[test]
fn inflight_slots_are_a_power_of_two_between_one_and_two_to_the_fifteen() {
    assert_eq!(inflight_slots(INFLIGHT_FETCH_BYTES), 1024);
    assert_eq!(inflight_slots(0), 1);
    assert_eq!(inflight_slots(1), 1);
    assert_eq!(inflight_slots(3 << 16), 2);
    assert_eq!(inflight_slots(1023 << 16), 512);
    assert_eq!(inflight_slots(u64::MAX), 1 << 15);
    assert_eq!(INFLIGHT_SLOT, 65552);
    assert_eq!(INFLIGHT_NONE, u32::MAX);
}

#[test]
fn inflight_tickets_get_a_slot_only_within_the_slots_above_the_floor() {
    assert!(inflight_gets_slot(5, 5, 4));
    assert!(inflight_gets_slot(8, 5, 4));
    assert!(!inflight_gets_slot(9, 5, 4));
    // Below the floor: wraps to a huge distance.
    assert!(!inflight_gets_slot(4, 5, 4));
    // Across the 32-bit wrap.
    assert!(inflight_gets_slot(1, u32::MAX, 4));
    assert!(!inflight_gets_slot(3, u32::MAX, 4));
}

#[test]
fn inflight_landed_mark_rises_in_wrapping_order_only() {
    assert_eq!(inflight_raise(10, 10), 11);
    assert_eq!(inflight_raise(10, 9), 10);
    assert_eq!(inflight_raise(10, 5), 10);
    assert_eq!(inflight_raise(10, 40), 41);
    assert_eq!(inflight_raise(u32::MAX, u32::MAX), 0);
    assert_eq!(inflight_raise(0xffff_fff0, 3), 4);
    assert_eq!(inflight_raise(4, 0xffff_fff0), 4);
}

#[test]
fn inflight_piece_starts_widen_down_to_sixteen_bytes() {
    let span = crate::shadow::CardSpan {
        from: 0,
        to: 0x30000,
        first: 2,
        pieces: 3,
        skew: 0x123,
    };
    assert_eq!(inflight_piece_from(&span, 0), 0x1fed0);
    assert_eq!(inflight_piece_from(&span, 1), 0x2fed0);
    let low = crate::shadow::CardSpan {
        from: 0,
        to: 16,
        first: 0,
        pieces: 1,
        skew: 5,
    };
    assert_eq!(inflight_piece_from(&low, 0), 0);
}

#[test]
fn fallback_fetch_mark_goes_only_to_the_landed_plans() {
    assert_eq!(fallback_fetched_mark(false, 7, Some(3)), 7);
    assert_eq!(fallback_fetched_mark(false, 7, None), 7);
    assert_eq!(fallback_fetched_mark(true, 7, Some(3)), 3);
    assert_eq!(fallback_fetched_mark(true, 7, Some(9)), 7);
    assert_eq!(fallback_fetched_mark(true, 7, None), 0);
}

#[test]
fn flagged_pieces_are_those_flagged_under_any_range() {
    let flags = [
        (1usize, 0u32, true),
        (1, 0, false),
        (1, 1, false),
        (2, 3, true),
        (2, 3, true),
    ];
    let got = flagged_pieces(&flags);
    assert_eq!(got.len(), 2);
    assert!(got.contains(&(1, 0)) && got.contains(&(2, 3)));
}

// ---- the line's order ----

#[test]
fn landable_stops_at_the_first_flight_the_card_has_not_run() {
    let line = [Some((0usize, 5u64)), None, Some((1, 3)), None];
    assert_eq!(landable(&line, [5, 2]), 2);
    assert_eq!(landable(&line, [5, 3]), 4);
    assert_eq!(landable(&line, [4, 9]), 0);
    assert_eq!(landable(&[None, None], [0, 0]), 2);
    assert_eq!(landable(&[], [0, 0]), 0);
}

#[test]
fn ranges_touch_only_where_they_overlap() {
    let ranges = [(10usize, 20usize), (30, 40)];
    assert!(!touches(&ranges, 0, 10));
    assert!(touches(&ranges, 19, 21));
    assert!(!touches(&ranges, 20, 30));
    assert!(touches(&ranges, 25, 35));
    assert!(!touches(&ranges, 15, 15));
    assert!(!touches(&ranges, 40, 50));
    assert!(!touches(&[], 0, 100));
    assert!(ranges_meet(&[(10, 20)], &[(0, 5), (19, 30)]));
    assert!(!ranges_meet(&[(10, 20)], &[(20, 30)]));
}

#[test]
fn writes_of_other_copies_are_told_from_a_copys_own() {
    let written = [(10usize, 20usize)];
    assert!(!touches_other(&written, &[(1, 10, 20)], 1, 12, 14));
    assert!(touches_other(&written, &[(1, 10, 20)], 2, 12, 14));
    assert!(!touches_other(&written, &[(1, 10, 20)], 2, 30, 40));
    let mixed = [(0usize, 10usize, 15usize), (1, 15, 20)];
    assert!(touches_other(&written, &mixed, 1, 10, 12));
    assert!(!touches_other(&written, &mixed, 1, 16, 18));
}

#[test]
fn joined_ranges_are_sorted_and_merged_where_they_meet() {
    let mut ranges = vec![(30usize, 40usize)];
    merge_spans(
        &mut ranges,
        [(10, 20), (20, 25), (5, 5), (38, 50), (60, 70)],
    );
    assert_eq!(ranges, [(10, 25), (30, 50), (60, 70)]);
    let mut by_copy = Vec::new();
    merge_copy_spans(
        &mut by_copy,
        [
            (2usize, 10usize, 20usize),
            (1, 15, 25),
            (2, 20, 30),
            (1, 0, 5),
            (2, 40, 40),
        ],
    );
    assert_eq!(by_copy, [(1, 0, 5), (1, 15, 25), (2, 10, 30)]);
}

#[test]
fn a_card_list_reads_and_writes_no_buffer_both_ways() {
    let (mut reads, mut writes) = (Vec::new(), Vec::new());
    assert!(take(&mut reads, &mut writes, &[1], 2));
    assert_eq!((reads.as_slice(), writes.as_slice()), (&[1][..], &[2][..]));
    // A source already written, a destination already read, or the same.
    assert!(!take(&mut reads, &mut writes, &[2], 3));
    assert!(!take(&mut reads, &mut writes, &[3], 1));
    assert!(!take(&mut reads, &mut writes, &[4], 4));
    assert_eq!((reads.as_slice(), writes.as_slice()), (&[1][..], &[2][..]));
    // A source read again is fine.
    assert!(take(&mut reads, &mut writes, &[1], 5));
    assert_eq!(
        (reads.as_slice(), writes.as_slice()),
        (&[1, 1][..], &[2, 5][..])
    );
}

fn touch(from: u64) -> QueueReach {
    QueueReach {
        from,
        ..QueueReach::default()
    }
}

fn texture(t: &mut QueueReach, at: usize, write: bool, bracket: bool) {
    t.textures.insert(at, TexUse { write, bracket });
}

/// A compare in the card's memory reads copy `key`.
fn compare_on_card(t: &mut QueueReach, key: usize) {
    t.copy(key).compared = true;
    t.compares = true;
}

fn shared(a: &QueueReach, b: &QueueReach) -> [bool; 4] {
    let s = meet(a, b);
    [s.order, s.textures, s.bytes, s.pinned]
}

#[test]
fn submissions_meet_flights_over_textures_one_writes_or_moves() {
    let (mut a, mut b) = (touch(0), touch(0));
    texture(&mut a, 1, false, false);
    texture(&mut b, 1, false, false);
    assert_eq!(shared(&a, &b), [false; 4]);
    texture(&mut b, 1, false, true);
    assert_eq!(shared(&a, &b), [true, false, false, false]);
    texture(&mut a, 1, true, false);
    assert_eq!(shared(&a, &b), [true, true, false, false]);
    assert_eq!(shared(&b, &a), [true, true, false, false]);
    // A texture only one names.
    let mut c = touch(0);
    texture(&mut c, 2, true, true);
    assert_eq!(shared(&a, &c), [false; 4]);
}

#[test]
fn submissions_meet_flights_over_ranges_one_writes() {
    let (mut a, mut b) = (touch(0), touch(0));
    a.copy(7).written = vec![(0, 10)];
    b.copy(7).refreshed = vec![(10, 20)];
    assert_eq!(shared(&a, &b), [false; 4]);
    b.copy(7).refreshed = vec![(5, 6)];
    assert_eq!(shared(&a, &b), [true, false, true, false]);
    assert_eq!(shared(&b, &a), [true, false, true, false]);
    // Writes on both sides.
    let (mut c, mut d) = (touch(0), touch(0));
    c.copy(3).written = vec![(0, 4)];
    d.copy(3).written = vec![(2, 8)];
    assert_eq!(shared(&c, &d), [true, false, true, false]);
    // Reads on both sides do not meet.
    let (mut e, mut f) = (touch(0), touch(0));
    e.copy(3).refreshed = vec![(0, 4)];
    f.copy(3).refreshed = vec![(0, 4)];
    assert_eq!(shared(&e, &f), [false; 4]);
}

#[test]
fn a_written_copy_meets_the_others_card_copies_compares_and_fills() {
    let mut a = touch(0);
    a.copy(7).written = vec![(0, 10)];
    let mut steps = touch(0);
    steps.copy(7).copied_from = vec![(9, 12)];
    assert_eq!(shared(&a, &steps), [true, false, false, false]);
    steps.copy(7).copied_from = vec![(10, 12)];
    assert_eq!(shared(&a, &steps), [false; 4]);
    let mut card = touch(0);
    compare_on_card(&mut card, 7);
    assert_eq!(shared(&a, &card), [true, false, false, false]);
    let mut fills = touch(0);
    fills.copy(7).filled = true;
    assert_eq!(shared(&fills, &a), [true, false, false, false]);
    // A fill over a copy the other compares.
    let mut compares = touch(0);
    compare_on_card(&mut compares, 9);
    let mut filler = touch(0);
    filler.copy(9).filled = true;
    assert_eq!(shared(&filler, &compares), [true, false, false, false]);
    // Two compares, whatever they read.
    let mut other = touch(0);
    compare_on_card(&mut other, 10);
    assert_eq!(shared(&compares, &other), [true, false, false, false]);
}

#[test]
fn copies_both_name_are_counted_but_give_no_order() {
    let (mut a, mut b) = (touch(0), touch(0));
    a.copy(3).held = true;
    b.copy(3).refreshed = vec![(0, 1)];
    assert_eq!(shared(&a, &b), [false, false, false, true]);
    assert_eq!(shared(&b, &a), [false, false, false, true]);
    let mut c = touch(0);
    c.copy(3).filled = true;
    assert_eq!(shared(&a, &c), [false, false, false, true]);
    let mut d = touch(0);
    d.copy(4).held = true;
    assert_eq!(shared(&a, &d), [false; 4]);
}

#[test]
fn moved_textures_the_other_side_does_not_name_are_asked_about() {
    let mut t = touch(0);
    texture(&mut t, 1, false, true);
    texture(&mut t, 2, true, true);
    texture(&mut t, 3, false, false);
    let mut newest = touch(0);
    assert_eq!(untold(&t, &newest), 1);
    texture(&mut newest, 1, false, false);
    assert_eq!(untold(&t, &newest), 0);

    let mut f = touch(10);
    texture(&mut f, 1, true, true);
    texture(&mut f, 2, false, true);
    texture(&mut f, 3, false, false);
    let mut u = touch(0);
    // Behind a mark of f's: its written textures count too.
    assert_eq!(bracketed(&u, &f, 11), 2);
    assert_eq!(bracketed(&u, &f, 10), 1);
    assert_eq!(bracketed(&u, &f, 0), 1);
    texture(&mut u, 2, false, false);
    assert_eq!(bracketed(&u, &f, 11), 1);
    assert_eq!(bracketed(&u, &f, 0), 0);
}

#[test]
fn across_finds_the_newest_shared_flight_and_the_asked_textures() {
    // Shared by a texture written: the flight's fence.
    let mut t = touch(0);
    texture(&mut t, 1, true, false);
    let mut f1 = touch(0);
    texture(&mut f1, 1, false, false);
    let f2 = touch(0);
    assert_eq!(
        across(0, &t, &[(3, Some(&f1)), (6, Some(&f2))], 0, 0),
        (3, None)
    );
    // A flight whose touch is not known counts as shared.
    assert_eq!(across(1, &t, &[(3, Some(&f1)), (6, None)], 0, 0), (6, None));

    let mut t2 = touch(0);
    texture(&mut t2, 1, false, true);
    let mut fa = touch(0);
    texture(&mut fa, 2, false, true);
    let fb = touch(0);
    // Waited past the first flight: only the newest is asked about.
    assert_eq!(
        across(0, &t2, &[(3, Some(&fa)), (6, Some(&fb))], 4, 0),
        (0, Some((6, [1, 0])))
    );
    assert_eq!(
        across(0, &t2, &[(3, Some(&fa)), (6, Some(&fb))], 0, 0),
        (0, Some((6, [1, 1])))
    );
    // The newest unknown: no untold count, the shared value its fence.
    assert_eq!(
        across(0, &t2, &[(3, Some(&fa)), (6, None)], 0, 0),
        (6, Some((3, [0, 1])))
    );
    // Waited past everything.
    assert_eq!(
        across(0, &t2, &[(3, Some(&fa)), (6, Some(&fb))], 6, 0),
        (0, None)
    );
    assert_eq!(across(0, &t2, &[], 0, 0), (0, None));
}

#[test]
fn a_touch_names_copies_it_holds_reads_writes_compares_or_fills() {
    let mut t = touch(0);
    assert!(!t.names(1));
    t.copy(1).held = true;
    t.copy(2).refreshed = vec![(0, 1)];
    t.copy(3).written = vec![(0, 1)];
    t.copy(4).copied_from = vec![(0, 1)];
    compare_on_card(&mut t, 5);
    t.copy(6).filled = true;
    for k in 1..=6 {
        assert!(t.names(k), "{k}");
    }
    assert!(!t.names(7));
}

#[test]
fn a_touch_of_lists_gathers_their_steps_by_copy() {
    let (list, _log) = mock_host_list();
    let a = key_copy(0x10_0000, 0x1_0000);
    let b = key_copy(0x20_0000, 0x1_0000);
    let ask = Ask::sizeless(Who::Fill);
    list.defer_refresh(&a, 0x10_0000, 0x10, ask);
    list.defer_exact(&a, 0x10_0008, 0x10, ask);
    list.defer_gpu_write(&b, 0x20_0000, 0x20);
    list.defer_gpu_write(&b, 0x20_0040, 0x20);
    let noted = PreludeTally {
        moves: vec![9],
        read: vec![8],
    };
    let t = QueueReach::of(&[&list], None, &noted, 5);
    assert_eq!(t.from, 5);
    assert_eq!(
        t.copies.get(&key(&a)).map(|c| &c.refreshed),
        Some(&vec![(0x10_0000, 0x10_0018)])
    );
    assert_eq!(
        t.copies.get(&key(&b)).map(|c| &c.written),
        Some(&vec![(0x20_0000, 0x20_0020), (0x20_0040, 0x20_0060)])
    );
    assert!(t.textures.get(&9).is_some_and(|u| u.bracket && !u.write));
    assert!(t.copies.get(&8).is_some_and(|c| c.filled));
    assert!(!t.compares);
    assert!(
        t.copies
            .values()
            .all(|c| !c.compared && !c.held && c.copied_from.is_empty())
    );
}

// ---- what blocks a submission while flights are in the air ----

fn verdict(
    list: &HostList,
    in_flight: &[(usize, usize)],
    in_flight_by_copy: &[(usize, usize, usize)],
) -> Option<(usize, Option<usize>)> {
    let work = list.deferred();
    blocked_by_steps(in_flight, in_flight_by_copy, &work.copies)
}

#[test]
fn reads_of_what_flights_write_block_with_their_kind() {
    let written = [(0x100usize, 0x200usize)];
    let by_copy = [(1usize, 0x100usize, 0x200usize)];
    let nothing = std::ptr::null_mut::<u8>();

    let (copy, _l) = mock_host_list();
    copy.defer_copy(
        0x300 as *mut u8,
        0x150 as *const u8,
        0x10,
        StepSource::RegionCopy,
    );
    assert_eq!(
        verdict(&copy, &written, &by_copy),
        Some((WHY_READ, Some(15)))
    );
    let (into, _l) = mock_host_list();
    into.defer_copy(
        0x180 as *mut u8,
        0x400 as *const u8,
        0x10,
        StepSource::WholeCopy,
    );
    assert_eq!(
        verdict(&into, &written, &by_copy),
        Some((WHY_READ, Some(15)))
    );
    let (apart, _l) = mock_host_list();
    apart.defer_copy(
        0x300 as *mut u8,
        0x400 as *const u8,
        0x10,
        StepSource::RegionCopy,
    );
    assert_eq!(verdict(&apart, &written, &by_copy), None);

    let (read, _l) = mock_host_list();
    read.defer_host_read(0x1f0 as *const u8, 0x20, || {});
    assert_eq!(
        verdict(&read, &written, &by_copy),
        Some((WHY_READ, Some(16)))
    );
    let (host_only, _l) = mock_host_list();
    host_only.defer_host(|| {});
    host_only.defer_write(nothing, Written::Value(1), 4);
    assert_eq!(verdict(&host_only, &written, &by_copy), None);

    // Nothing written: nothing blocks, a run neither.
    let (run, _l) = mock_host_list();
    run.defer(|| {});
    assert_eq!(verdict(&run, &[], &[]), None);
    assert_eq!(verdict(&run, &written, &by_copy), Some((WHY_RUN, None)));
}

#[test]
fn fills_of_what_flights_write_block() {
    let written = [(0x100usize, 0x200usize)];
    let by_copy = [(1usize, 0x100usize, 0x200usize)];
    let mut scratch = [0u8; 16];
    let (fill, _l) = mock_host_list();
    fill.defer_fill(
        scratch.as_mut_ptr(),
        0x1f8 as *const u8,
        0x10,
        StepSource::RootFill,
    );
    assert_eq!(
        verdict(&fill, &written, &by_copy),
        Some((WHY_READ, Some(16)))
    );
    let (apart, _l) = mock_host_list();
    apart.defer_fill(
        scratch.as_mut_ptr(),
        0x200 as *const u8,
        0x10,
        StepSource::UploadFill,
    );
    assert_eq!(verdict(&apart, &written, &by_copy), None);
}

#[test]
fn refreshes_block_only_over_other_copies_writes() {
    let mine = key_copy(0x30_0000, 0x1_0000);
    let written = [(0x30_0100usize, 0x30_0200usize)];
    let ask = Ask::sizeless(Who::Fill);
    let (list, _l) = mock_host_list();
    list.defer_refresh(&mine, 0x30_0000, 0x1000, ask);
    assert_eq!(
        verdict(&list, &written, &[(key(&mine), 0x30_0100, 0x30_0200)]),
        None
    );
    assert_eq!(
        verdict(&list, &written, &[(0, 0x30_0100, 0x30_0200)]),
        Some((WHY_READ, Some(17)))
    );
    let (exact, _l) = mock_host_list();
    exact.defer_exact(&mine, 0x30_0180, 0x10, ask);
    assert_eq!(
        verdict(&exact, &written, &[(key(&mine), 0x30_0100, 0x30_0200)]),
        None
    );
    assert_eq!(
        verdict(&exact, &written, &[(7, 0x30_0100, 0x30_0200)]),
        Some((WHY_READ, Some(17)))
    );
    // Shader writes declared block nothing.
    let (gpu, _l) = mock_host_list();
    gpu.defer_gpu_write(&mine, 0x30_0100, 0x10);
    assert_eq!(verdict(&gpu, &written, &[(7, 0x30_0100, 0x30_0200)]), None);
}

#[test]
fn the_first_read_names_the_kind_and_a_run_wins_over_reads() {
    let written = [(0x100usize, 0x200usize)];
    let by_copy = [(1usize, 0x100usize, 0x200usize)];
    let (list, _l) = mock_host_list();
    list.defer_host_read(0x100 as *const u8, 4, || {});
    list.defer_copy(
        0x300 as *mut u8,
        0x100 as *const u8,
        4,
        StepSource::RegionCopy,
    );
    assert_eq!(
        verdict(&list, &written, &by_copy),
        Some((WHY_READ, Some(16)))
    );
    list.defer(|| {});
    assert_eq!(verdict(&list, &written, &by_copy), Some((WHY_RUN, None)));

    // Over lists: a run in a later list wins over a read in an earlier one.
    let (first, _l) = mock_host_list();
    first.defer_copy(
        0x300 as *mut u8,
        0x100 as *const u8,
        4,
        StepSource::RegionCopy,
    );
    let (second, _l) = mock_host_list();
    second.defer_host_read(0x100 as *const u8, 4, || {});
    let (third, _l) = mock_host_list();
    third.defer(|| {});
    assert_eq!(
        blocked_by(&written, &by_copy, &[&first, &second], false),
        Some(WHY_READ)
    );
    assert_eq!(
        blocked_by(&written, &by_copy, &[&first, &second, &third], false),
        Some(WHY_RUN)
    );
    assert_eq!(
        blocked_by(&[], &[], &[&first, &second, &third], false),
        None
    );
    let (calm, _l) = mock_host_list();
    calm.defer_host(|| {});
    assert_eq!(blocked_by(&written, &by_copy, &[&calm], false), None);
}

/// Tests that set the line's written ranges, one at a time.
static LINE_TESTS: Mutex<()> = Mutex::new(());

/// Runs `body` with the line's written ranges set, and empties them after.
fn with_written(
    flights_write: &[(usize, usize)],
    flights_write_by_copy: &[(usize, usize, usize)],
    body: impl FnOnce(),
) {
    let _one = LINE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut l = line();
        assert!(l.line.is_empty(), "a test left flights in the line");
        l.written = flights_write.to_vec();
        l.written_by_owner = flights_write_by_copy.to_vec();
    }
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
    {
        let mut l = line();
        l.written.clear();
        l.written_by_owner.clear();
    }
    CARD_PLAN.with(|plan| plan.borrow_mut().clear());
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

fn steps_planned(list: &HostList) -> Vec<bool> {
    list.deferred().copies.iter().map(planned).collect()
}

#[test]
fn nothing_in_the_air_plans_nothing_and_clears_the_last_plan() {
    let _one = LINE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    let (list, _l) = mock_host_list();
    let mut scratch = [0u8; 16];
    list.defer_fill(
        scratch.as_mut_ptr(),
        0x150 as *const u8,
        0x10,
        StepSource::RootFill,
    );
    let at = list
        .deferred()
        .copies
        .first()
        .map(|s| s as *const Step as usize)
        .expect("a fill step");
    CARD_PLAN.with(|p| {
        p.borrow_mut()
            .insert(at, Planned::AfterLanding(0, 0x150, 0x160))
    });
    assert_eq!(steps_planned(&list), [true]);
    plan_card_side(&[&list]);
    assert_eq!(steps_planned(&list), [false]);
}

#[test]
fn a_fill_over_flights_writes_with_no_copy_waits_for_them() {
    let (list, _l) = mock_host_list();
    let mut scratch = [0u8; 32];
    list.defer_fill(
        scratch.as_mut_ptr(),
        0x150 as *const u8,
        0x10,
        StepSource::RootFill,
    );
    list.defer_fill(
        scratch.as_mut_ptr().wrapping_add(16),
        0x400 as *const u8,
        0x10,
        StepSource::RootFill,
    );
    list.defer_copy(
        0x500 as *mut u8,
        0x150 as *const u8,
        0x10,
        StepSource::RegionCopy,
    );
    with_written(&[(0x100, 0x200)], &[(1, 0x100, 0x200)], || {
        plan_card_side(&[&list]);
        // The fill over written bytes is planned (to wait for its flights
        // before its list); the other fill is not; with no card work the
        // copy is not taken to the card.
        assert_eq!(steps_planned(&list), [true, false, false]);
        CARD_PLAN.with(|plan| {
            let plan_now = plan.borrow();
            assert_eq!(plan_now.len(), 1);
            assert!(
                plan_now
                    .values()
                    .all(|v| matches!(v, Planned::AfterLanding(0, 0x150, 0x160)))
            );
        });
        // The planned fill no longer blocks; the copy still does.
        let (written, by_copy) = (
            [(0x100usize, 0x200usize)],
            [(1usize, 0x100usize, 0x200usize)],
        );
        assert_eq!(
            verdict(&list, &written, &by_copy),
            Some((WHY_READ, Some(15)))
        );
    });
}

#[test]
fn a_fill_in_a_later_list_waits_with_that_lists_number() {
    let (first, _l) = mock_host_list();
    first.defer_host(|| {});
    let (second, _l) = mock_host_list();
    let mut scratch = [0u8; 16];
    second.defer_fill(
        scratch.as_mut_ptr(),
        0x1f0 as *const u8,
        0x20,
        StepSource::UploadFill,
    );
    with_written(&[(0x100, 0x200)], &[(1, 0x100, 0x200)], || {
        plan_card_side(&[&first, &second]);
        assert_eq!(steps_planned(&second), [true]);
        CARD_PLAN.with(|plan| {
            assert!(
                plan.borrow()
                    .values()
                    .all(|v| matches!(v, Planned::AfterLanding(1, 0x1f0, 0x210)))
            );
        });
    });
}

#[test]
fn a_step_that_may_write_title_memory_plans_nothing() {
    let (list, _l) = mock_host_list();
    let mut scratch = [0u8; 16];
    list.defer_fill(
        scratch.as_mut_ptr(),
        0x150 as *const u8,
        0x10,
        StepSource::RootFill,
    );
    let (later, _l) = mock_host_list();
    later.defer(|| {});
    with_written(&[(0x100, 0x200)], &[(1, 0x100, 0x200)], || {
        plan_card_side(&[&list, &later]);
        assert_eq!(steps_planned(&list), [false]);
        assert_eq!(steps_planned(&later), [false]);
    });
}

// ---- what a list's steps do at its submission ----

#[test]
fn a_list_with_nothing_deferred_runs_nothing_and_forgets_its_card_ranges() {
    let (list, _l) = mock_host_list();
    let copy = key_copy(0x40_0000, 0x1_0000);
    list.card_declared
        .lock()
        .unwrap()
        .push((copy.clone(), 0x40_0000, 0x10));
    list.card_closed
        .lock()
        .unwrap()
        .push((copy.clone(), 0x40_0000, 0x10, copy.clone()));
    assert!(!list.run_deferred(&mut Batch::default()));
    assert!(list.card_declared.lock().unwrap().is_empty());
    assert!(list.card_closed.lock().unwrap().is_empty());
}

#[test]
fn steps_run_in_recorded_order_with_the_copies_between() {
    let (list, _l) = mock_host_list();
    let order = Arc::new(Mutex::new(Vec::new()));
    let source = Box::leak(Box::new([7u8; 8]));
    let title = Box::leak(Box::new([0u8; 8]));
    let upload = Box::leak(Box::new([0u8; 8]));
    let (title_at, upload_at) = (title.as_mut_ptr() as usize, upload.as_mut_ptr() as usize);
    let o = order.clone();
    // SAFETY (closures): the leaked buffers live for the test's process.
    list.defer(move || {
        o.lock()
            .unwrap()
            .push(("run", unsafe { *(title_at as *const u8) }))
    });
    list.defer_copy(
        title.as_mut_ptr(),
        source.as_ptr(),
        8,
        StepSource::RegionCopy,
    );
    let o = order.clone();
    list.defer_host(move || {
        o.lock()
            .unwrap()
            .push(("host", unsafe { *(title_at as *const u8) }))
    });
    list.defer_fill(upload.as_mut_ptr(), title.as_ptr(), 8, StepSource::RootFill);
    let o = order.clone();
    list.defer_host_read(title.as_ptr(), 8, move || {
        o.lock()
            .unwrap()
            .push(("read", unsafe { *(upload_at as *const u8) }))
    });
    assert!(list.run_deferred(&mut Batch::default()));
    assert_eq!(
        *order.lock().unwrap(),
        [("run", 0), ("host", 7), ("read", 7)]
    );
    assert_eq!(*title, [7; 8]);
    assert_eq!(*upload, [7; 8]);
    // The steps stay with the list until it is reset: a second submission
    // runs them again.
    assert!(list.run_deferred(&mut Batch::default()));
    assert_eq!(order.lock().unwrap().len(), 6);
}

#[test]
fn a_list_holding_only_a_write_counts_as_work() {
    let (list, _l) = mock_host_list();
    let mut word = 0u32;
    list.defer_write((&raw mut word).cast(), Written::Value(3), 4);
    assert!(list.run_deferred(&mut Batch::default()));
    // The write is done once the list has run, not at its submission.
    assert_eq!(word, 0);
}

#[test]
fn refreshes_are_gathered_per_copy_for_the_batch() {
    let (list, _l) = mock_host_list();
    let a = key_copy(0x50_0000, 0x1_0000);
    let b = key_copy(0x60_0000, 0x1_0000);
    let ask = Ask::sizeless(Who::Fill);
    list.defer_refresh(&a, 0x50_0000, 0x10, ask);
    list.defer_refresh(&a, 0x50_0100, 0x10, ask);
    list.defer_exact(&b, 0x60_0000, 0x8, ask);
    let mut batch = Batch::default();
    assert!(!batch.has(&a));
    assert!(list.run_deferred(&mut batch));
    assert!(batch.has(&a) && batch.has(&b));
    let gathered: Vec<(usize, usize, usize, Vec<(usize, usize)>)> = batch.gathered_for_test();
    assert_eq!(
        gathered,
        [
            (key(&a), 0x50_0000, 0x50_0110, vec![]),
            (key(&b), usize::MAX, 0, vec![(0x60_0000, 0x60_0008)])
        ]
    );
    // Kept out of the flush: the gathered copies are stand-ins.
    batch.forget_for_test();
}

#[test]
fn a_range_is_refreshed_once_until_a_title_copy_or_run() {
    let (list, _l) = mock_host_list();
    let a = key_copy(0x70_0000, 0x1_0000);
    let ask = Ask::sizeless(Who::Fill);
    let count = |l: &HostList| l.deferred().copies.len();
    list.defer_refresh(&a, 0x70_0000, 0x10, ask);
    list.defer_refresh(&a, 0x70_0000, 0x10, ask);
    assert_eq!(count(&list), 1);
    // An exact refresh of the same range is apart from the plain one.
    list.defer_exact(&a, 0x70_0000, 0x10, ask);
    list.defer_exact(&a, 0x70_0000, 0x10, ask);
    assert_eq!(count(&list), 2);
    let source = [0u8; 4];
    let mut into = [0u8; 4];
    list.defer_copy(
        into.as_mut_ptr(),
        source.as_ptr(),
        4,
        StepSource::RegionCopy,
    );
    list.defer_refresh(&a, 0x70_0000, 0x10, ask);
    assert_eq!(count(&list), 4);
    list.defer(|| {});
    list.defer_exact(&a, 0x70_0000, 0x10, ask);
    assert_eq!(count(&list), 6);
    // Host work does not end it.
    list.defer_host(|| {});
    list.defer_exact(&a, 0x70_0000, 0x10, ask);
    assert_eq!(count(&list), 7);
}

#[test]
fn a_cleared_list_has_no_steps_and_no_write_end() {
    let (list, _l) = mock_host_list();
    let ran = Arc::new(AtomicUsize::new(0));
    let r = ran.clone();
    list.defer(move || {
        r.fetch_add(1, Ordering::Relaxed);
    });
    list.close_at_write();
    assert!(list.closes_at_write());
    let a = key_copy(0x80_0000, 0x1_0000);
    list.defer_refresh(&a, 0x80_0000, 0x10, Ask::sizeless(Who::Fill));
    list.deferred().clear();
    assert!(!list.closes_at_write());
    assert!(!list.run_deferred(&mut Batch::default()));
    assert_eq!(ran.load(Ordering::Relaxed), 0);
    // The refresh notes went with it: the same range is asked again.
    list.defer_refresh(&a, 0x80_0000, 0x10, Ask::sizeless(Who::Fill));
    assert_eq!(list.deferred().copies.len(), 1);
}

// ---- what the line tells the recording threads ----

#[test]
fn closed_ranges_count_as_the_writes_of_the_copy_they_came_from() {
    let (into, from, other) = (
        key_copy(0x10_0000, 0x100),
        key_copy(0x20_0000, 0x100),
        key_copy(0x30_0000, 0x100),
    );
    let closed: Vec<Closed> = vec![
        (
            into.clone(),
            vec![(0x10_0000, 0x10_0010), (0x10_0040, 0x10_0050)],
            from.clone(),
        ),
        (into.clone(), vec![(0x10_0080, 0x10_0090)], other.clone()),
    ];
    let got: Vec<(usize, usize, usize)> = closed_in_line(&closed).collect();
    assert_eq!(
        got,
        [
            (key(&from), 0x10_0000, 0x10_0010),
            (key(&from), 0x10_0040, 0x10_0050),
            (key(&other), 0x10_0080, 0x10_0090),
        ]
    );
    assert_eq!(closed_in_line(&[]).count(), 0);
}

#[test]
fn recording_threads_see_what_the_flights_write_as_last_changed() {
    let _one = LINE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
    let (mine, theirs) = (key_copy(0x40_0000, 0x100), key_copy(0x50_0000, 0x100));
    in_air_changed(
        &[(10, 20), (30, 40)],
        &[
            (key(&mine), 10, 15),
            (key(&theirs), 15, 20),
            (key(&mine), 30, 40),
        ],
    );
    let seen = std::panic::catch_unwind(|| {
        assert!(flights_write(12, 13));
        assert!(flights_write(19, 31));
        assert!(!flights_write(20, 30));
        assert!(!flights_write(40, 50));
        assert!(flights_write_only(&mine, 10, 15));
        assert!(flights_write_only(&mine, 30, 35));
        assert!(!flights_write_only(&mine, 10, 16));
        assert!(flights_write_only(&theirs, 15, 20));
        // Nothing written there: no other copy's write either.
        assert!(flights_write_only(&mine, 50, 60));
    });
    in_air_changed(&[], &[]);
    assert!(!flights_write(12, 13));
    if let Err(panic) = seen {
        std::panic::resume_unwind(panic);
    }
}
