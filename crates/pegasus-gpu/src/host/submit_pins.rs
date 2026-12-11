//! Pins of the choices a submission makes without the card
//! (`submit_rules.rs`), written against the code as it was when they were
//! taken out of `Host::submit`: what rides in one `ExecuteCommandLists`
//! call and what goes in a call of its own, which runs reach the card,
//! which wait a queue gets and why. The expected values are the old
//! code's and must not change.

use std::cell::RefCell;
use std::sync::Arc;

use super::fake_resource::key_copy;
use super::submit_rules::{
    Cuts, Fate, back_span, fate, furthest, graphics_only, group_calls, mark_of, must_wait,
    note_closed, rest_from, run_calls, send_waits_for,
};
use super::*;
use crate::queues::{COMPUTE, MAIN, WAIT_FOR_TITLE, WHY_SEND, WHY_SETUP, WHY_SHARED, WHY_UNTOLD};

/// What a submission puts in its lists for one run, in the order
/// `Host::submit` pushes them.
#[derive(Clone, Copy)]
struct Run {
    /// A wait list for a setup list submitted again.
    sync: bool,
    /// The run's prelude list.
    prelude: bool,
    /// Whether its own list goes to the card.
    fate: Fate,
    /// Its list ends at a bottom-of-pipe write (counted only when sent ahead).
    closes: bool,
}

const fn run(sync: bool, prelude: bool, fate: Fate, closes: bool) -> Run {
    Run {
        sync,
        prelude,
        fate,
        closes,
    }
}

/// The calls of a submission, as the late path sends them: `front` lists
/// made ahead by the layer (coalesced), the runs, `tail` lists after them
/// (the copy-back's and the card compare's). Each call is the range of
/// lists it carries; the last is the rest's (made only if not empty), and
/// per run the group it fell in.
fn layout(
    front: usize,
    runs: &[Run],
    tail: usize,
    late: bool,
) -> (Vec<std::ops::Range<usize>>, Vec<usize>) {
    let mut cuts = Cuts::for_runs(runs.len());
    let mut placed = 0;
    for shape in runs {
        let own_list = shape.fate == Fate::Runs;
        placed += [shape.sync, shape.prelude, own_list]
            .into_iter()
            .filter(|&b| b)
            .count();
        cuts.placed(placed, late && shape.closes);
    }
    let total = front + placed + tail;
    if front > 0 {
        cuts.put_ahead(front);
    }
    cuts.within(total);
    let mut out: Vec<_> = group_calls(&cuts.ends).collect();
    out.push(rest_from(&cuts.ends)..total);
    (out, cuts.groups().to_vec())
}

#[test]
fn lists_made_ahead_ride_in_the_first_call_with_the_first_group() {
    let runs = [
        run(false, true, Fate::Runs, true),
        run(false, false, Fate::Runs, false),
        run(true, false, Fate::Runs, true),
    ];
    let (calls, groups) = layout(2, &runs, 2, true);
    assert_eq!(calls, vec![0..4, 4..7, 7..9]);
    assert_eq!(groups, vec![0, 1, 1]);
}

#[test]
fn a_group_that_ends_with_the_last_list_is_the_submission_itself() {
    let runs = [
        run(false, false, Fate::Runs, false),
        run(false, false, Fate::Runs, true),
    ];
    let (calls, groups) = layout(0, &runs, 0, true);
    assert_eq!(calls, vec![0..2]);
    assert_eq!(groups, vec![0, 0]);
    // With a list after it (the copy-back's), it is a cut.
    let (calls, _) = layout(0, &runs, 1, true);
    assert_eq!(calls, vec![0..2, 2..3]);
}

#[test]
fn a_waited_for_submission_is_never_cut() {
    let runs = [
        run(false, true, Fate::Runs, true),
        run(false, false, Fate::Runs, true),
    ];
    let (calls, groups) = layout(0, &runs, 1, false);
    assert_eq!(calls, vec![0..4]);
    assert_eq!(groups, vec![0, 0]);
}

#[test]
fn runs_that_place_nothing_still_close_a_group_and_give_empty_calls() {
    // Given back first, with nothing before it: a cut at 0, an empty call.
    let runs = [
        run(false, false, Fate::GivenBack, true),
        run(false, false, Fate::Runs, true),
        run(false, false, Fate::LeftOut, true),
        run(false, false, Fate::Runs, false),
    ];
    let (calls, groups) = layout(0, &runs, 0, true);
    assert_eq!(calls, vec![0..0, 0..1, 1..1, 1..2]);
    assert_eq!(groups, vec![0, 1, 2, 3]);
    // Lists made ahead shift the cut at 0: they go in a call of their own.
    let (calls, _) = layout(3, &runs, 0, true);
    assert_eq!(calls, vec![0..3, 3..4, 4..4, 4..5]);
}

#[test]
fn no_cut_leaves_one_call_and_marks_come_from_the_last_signal() {
    assert_eq!(group_calls(&[]).count(), 0);
    assert_eq!(rest_from(&[]), 0);
    assert_eq!(rest_from(&[2, 5]), 5);
    let marks = [11, 12];
    assert_eq!(mark_of(&marks, 0, 20), 11);
    assert_eq!(mark_of(&marks, 1, 20), 12);
    assert_eq!(mark_of(&marks, 2, 20), 20);
    assert_eq!(mark_of(&[], 0, 7), 7);
}

#[test]
fn timed_synchronous_submissions_send_each_runs_lists_on_their_own() {
    assert_eq!(run_calls(&[0, 2, 3], 5), vec![0..2, 2..3, 3..5]);
    assert_eq!(run_calls(&[0, 0], 1), vec![0..0, 0..1]);
    assert!(run_calls(&[], 4).is_empty());
}

#[test]
fn shortcuts_need_a_title_submission_on_the_graphics_queue_and_no_compute_work() {
    let asked = RefCell::new(Vec::new());
    let check = |layers_own: bool, queue: usize, compute: u64, flag: bool| {
        asked.borrow_mut().clear();
        let yes = graphics_only(
            layers_own,
            queue,
            || {
                asked.borrow_mut().push("compute");
                compute
            },
            || {
                asked.borrow_mut().push("flag");
                flag
            },
        );
        (yes, asked.borrow().clone())
    };
    assert_eq!(check(false, MAIN, 0, true), (true, vec!["compute", "flag"]));
    assert_eq!(
        check(false, MAIN, 0, false),
        (false, vec!["compute", "flag"])
    );
    assert_eq!(check(false, MAIN, 3, true), (false, vec!["compute"]));
    assert_eq!(check(true, MAIN, 0, true), (false, vec![]));
    assert_eq!(check(false, COMPUTE, 0, true), (false, vec![]));
}

#[test]
fn a_list_is_left_out_only_when_every_test_says_so_asked_in_order() {
    let asked = RefCell::new(Vec::new());
    let check = |given_back: bool, layers_own: bool, steps: bool, answers: [bool; 4]| {
        asked.borrow_mut().clear();
        let note = |what: &'static str, answer: bool| {
            asked.borrow_mut().push(what);
            answer
        };
        let f = fate(
            given_back,
            layers_own,
            steps,
            || note("flag", answers[0]),
            || note("capturing", answers[1]),
            || note("title", answers[2]),
            || note("nothing", answers[3]),
        );
        (f, asked.borrow().clone())
    };
    let all = vec!["flag", "capturing", "title", "nothing"];
    assert_eq!(
        check(true, false, false, [true, false, true, true]),
        (Fate::GivenBack, vec![])
    );
    assert_eq!(
        check(false, false, false, [true, false, true, true]),
        (Fate::LeftOut, all.clone())
    );
    assert_eq!(
        check(false, false, false, [false, false, true, true]),
        (Fate::Runs, vec!["flag"])
    );
    assert_eq!(
        check(false, false, false, [true, true, true, true]),
        (Fate::Runs, vec!["flag", "capturing"])
    );
    assert_eq!(
        check(false, true, false, [true, false, true, true]),
        (Fate::Runs, vec!["flag", "capturing"])
    );
    assert_eq!(
        check(false, false, false, [true, false, false, true]),
        (Fate::Runs, vec!["flag", "capturing", "title"])
    );
    assert_eq!(
        check(false, false, true, [true, false, true, true]),
        (Fate::Runs, vec!["flag", "capturing", "title"])
    );
    assert_eq!(
        check(false, false, false, [true, false, true, false]),
        (Fate::Runs, all)
    );
}

#[test]
fn a_queue_waits_only_above_what_it_was_told_and_what_the_fence_reached() {
    let read = std::cell::Cell::new(0);
    let reached = |at: u64| {
        let read = &read;
        move || {
            read.set(read.get() + 1);
            at
        }
    };
    assert!(!must_wait(5, 5, reached(0)));
    assert!(!must_wait(4, 5, reached(0)));
    assert_eq!(
        read.get(),
        0,
        "the fence is not read when the told value covers it"
    );
    assert!(!must_wait(6, 5, reached(6)));
    assert!(!must_wait(6, 5, reached(9)));
    assert!(must_wait(6, 5, reached(5)));
    assert_eq!(read.get(), 3);
}

#[test]
fn a_compute_submission_waits_for_the_furthest_ask_named_by_the_first_that_asked_it() {
    assert_eq!(furthest(0, None, 0, None, None), (0, WAIT_FOR_TITLE));
    assert_eq!(
        furthest(4, Some(4), 4, Some(4), Some(4)),
        (4, WAIT_FOR_TITLE)
    );
    assert_eq!(furthest(3, Some(5), 5, Some(5), Some(5)), (5, WHY_SETUP));
    assert_eq!(furthest(3, None, 5, Some(5), None), (5, WHY_SEND));
    assert_eq!(furthest(3, Some(1), 2, Some(6), Some(6)), (6, WHY_SHARED));
    assert_eq!(furthest(3, Some(1), 2, Some(6), Some(7)), (7, WHY_UNTOLD));
    assert_eq!(
        furthest(9, Some(1), 2, Some(6), Some(7)),
        (9, WAIT_FOR_TITLE)
    );
}

#[test]
fn a_send_goes_behind_the_newest_flight_above_the_told_value() {
    let writes_7 = {
        let mut t = QueueReach::default();
        t.textures.insert(
            7,
            TexUse {
                write: true,
                bracket: false,
            },
        );
        t
    };
    let quiet = QueueReach::default();
    let says = |t: &QueueReach| t.textures.contains_key(&7);
    assert_eq!(send_waits_for(&[], 0, says), None);
    assert_eq!(send_waits_for(&[(3, Some(&writes_7))], 3, says), None);
    assert_eq!(
        send_waits_for(&[(3, Some(&quiet)), (5, Some(&quiet))], 2, says),
        Some((5, false))
    );
    assert_eq!(
        send_waits_for(&[(3, Some(&writes_7)), (5, Some(&quiet))], 2, says),
        Some((5, true))
    );
    // At or below the told value a flight counts for nothing.
    assert_eq!(
        send_waits_for(&[(3, Some(&writes_7)), (5, Some(&quiet))], 3, says),
        Some((5, false))
    );
    // Not known what it touches: counted as touching.
    assert_eq!(send_waits_for(&[(4, None)], 0, says), Some((4, true)));
    // The last in the line, not the largest value.
    assert_eq!(
        send_waits_for(&[(8, Some(&quiet)), (6, Some(&quiet))], 0, says),
        Some((6, false))
    );
}

#[test]
fn read_back_spans_cover_whole_rows_and_skip_empty_ones() {
    assert_eq!(back_span(100, [16, 4, 64]), Some((100, 100 + 3 * 64 + 16)));
    assert_eq!(back_span(100, [16, 1, 64]), Some((100, 116)));
    assert_eq!(back_span(100, [0, 4, 64]), None);
    assert_eq!(back_span(100, [16, 0, 64]), None);
    assert_eq!(
        back_span(usize::MAX - 4, [16, 2, usize::MAX]),
        Some((usize::MAX - 4, usize::MAX))
    );
}

#[test]
fn closed_card_ranges_join_per_pair_once_each() {
    let (a, b, from) = (key_copy(0, 64), key_copy(64, 64), key_copy(128, 64));
    let mut noted = Vec::<Closed>::new();
    note_closed(&mut noted, &a, (0, 8), &from);
    note_closed(&mut noted, &a, (8, 16), &from);
    note_closed(&mut noted, &a, (0, 8), &from);
    note_closed(&mut noted, &b, (0, 8), &from);
    note_closed(&mut noted, &a, (0, 8), &b);
    let listed: Vec<_> = noted
        .iter()
        .map(|(c, r, f)| (Arc::as_ptr(c), r.clone(), Arc::as_ptr(f)))
        .collect();
    assert_eq!(
        listed,
        vec![
            (Arc::as_ptr(&a), vec![(0, 8), (8, 16)], Arc::as_ptr(&from)),
            (Arc::as_ptr(&b), vec![(0, 8)], Arc::as_ptr(&from)),
            (Arc::as_ptr(&a), vec![(0, 8)], Arc::as_ptr(&b)),
        ]
    );
}

/// The write watch is asked once per submission with, per host copy, the
/// smallest span holding every range the submission refreshes from it
/// (the old code: `or_insert` of the first range, then min of starts and
/// max of ends).
#[test]
fn one_asking_covers_the_union_of_each_copys_ranges() {
    let mut spans: FastMap<usize, (usize, usize)> = FastMap::default();
    super::submit_rules::widen(&mut spans, 1, 100, 140);
    super::submit_rules::widen(&mut spans, 2, 8, 16);
    super::submit_rules::widen(&mut spans, 1, 40, 60);
    super::submit_rules::widen(&mut spans, 1, 120, 300);
    super::submit_rules::widen(&mut spans, 2, 10, 12);
    let mut got: Vec<_> = spans.into_iter().collect();
    got.sort();
    assert_eq!(got, vec![(1, (40, 300)), (2, (8, 16))]);
}

/// Which ordering call a submission sent ahead makes and whether it works
/// out what its lists touch at once: the layer's own work always does and
/// never asks about the other queue; a title submission asks whether the
/// other queue has flights, and works it out only if so. A compute one
/// with none still gets its waits, with nothing in hand.
#[test]
fn a_flight_orders_against_the_other_queue_as_before() {
    use super::submit_rules::{Crossing, crossing};
    let ask = |own, graphics, flying| {
        let asked = std::cell::Cell::new(false);
        let c = crossing(own, graphics, || {
            asked.set(true);
            flying
        });
        (c, c.built_now(), asked.get())
    };
    assert_eq!(ask(true, true, false), (Crossing::Graphics, true, false));
    assert_eq!(ask(true, false, false), (Crossing::Compute, true, false));
    assert_eq!(ask(false, true, true), (Crossing::Graphics, true, true));
    assert_eq!(ask(false, true, false), (Crossing::Nothing, false, true));
    assert_eq!(ask(false, false, true), (Crossing::Compute, true, true));
    assert_eq!(
        ask(false, false, false),
        (Crossing::ComputeBlind, false, true)
    );
}

/// A submission handed to the submit thread takes one fence value per
/// group end, in order, then one for the whole, which is where the queue's
/// count stands afterwards.
#[test]
fn a_flight_handed_on_numbers_its_groups_then_itself() {
    use super::submit_rules::number_groups;
    let mut top = 41;
    assert_eq!(number_groups(&mut top, 0), (vec![], 42));
    assert_eq!(top, 42);
    assert_eq!(number_groups(&mut top, 3), (vec![43, 44, 45], 46));
    assert_eq!(top, 46);
}
