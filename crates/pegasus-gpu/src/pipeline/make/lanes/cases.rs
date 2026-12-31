//! Lane order, stale entries, and the builder tag a taken pipeline carries.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::super::boost::{
    Building, CLEAR_FOR_TESTS, Gate, RAISED_FOR_TESTS, raisable, raise_builder_in, tag_of,
};
use super::super::test_support::one_shader;
use super::*;

fn drain_names(lanes: &mut Lanes) -> Vec<String> {
    std::iter::from_fn(|| lanes.take(0))
        .map(|p| p.shaders[0].hash.clone())
        .collect()
}

#[test]
fn asked_first_then_compute_then_graphics() {
    let mut lanes = Lanes::new();
    let [g1, c1, g2, c2] = [
        one_shader("vertex", "v1", 10),
        one_shader("compute", "c1", 10),
        one_shader("vertex", "v2", 10),
        one_shader("compute", "c2", 10),
    ];
    for p in [&g1, &c1, &g2, &c2] {
        assert_eq!(lanes.push(p, QUEUED), Some(true));
    }
    assert_eq!(lanes.push(&g1, QUEUED), None);
    assert_eq!(lanes.push(&g2, ASKED), Some(false));
    assert_eq!(drain_names(&mut lanes), ["v2", "c1", "c2", "v1"]);
    assert_eq!(g1.place.load(Ordering::Relaxed), TAKEN);
}

#[test]
fn an_entry_a_title_thread_took_is_skipped() {
    let mut lanes = Lanes::new();
    let [one, two] = [one_shader("compute", "a", 2), one_shader("compute", "b", 1)];
    lanes.push(&one, QUEUED);
    lanes.push(&two, QUEUED);
    one.place.store(TAKEN, Ordering::Relaxed);
    assert_eq!(drain_names(&mut lanes), ["b"]);
}

#[test]
fn a_taken_pipeline_carries_its_thread_until_done() {
    let mut lanes = Lanes::new();
    let [g, c] = [
        one_shader("vertex", "v", 10),
        one_shader("compute", "c", 10),
    ];
    for p in [&g, &c] {
        assert_eq!(lanes.push(p, QUEUED), Some(true));
    }
    assert_eq!(g.builder.load(Ordering::Acquire), 0);
    let taken_first = lanes.take(3).unwrap();
    assert!(Arc::ptr_eq(&taken_first, &c));
    assert_eq!(c.builder.load(Ordering::Acquire), 4);
    assert_eq!(raisable(c.builder.load(Ordering::Acquire), false), Some(3));
    {
        let _building = Building::new(&c.builder, tag_of(3));
    }
    assert_eq!(c.builder.load(Ordering::Acquire), 0);
    // Cleared when the build panics too.
    let taken_second = lanes.take(0).unwrap();
    assert_eq!(taken_second.builder.load(Ordering::Acquire), tag_of(0));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _building = Building::new(&taken_second.builder, tag_of(0));
        panic!("build failed");
    }));
    assert!(outcome.is_err());
    assert_eq!(g.builder.load(Ordering::Acquire), 0);
}

/// A thread that released its pipeline unwanted can see it asked for,
/// queued and taken by another before its own guard drops: the guard keeps
/// the newcomer's tag, so a waiter lifts the thread actually building it.
#[test]
fn a_leaving_thread_clears_only_its_own_tag() {
    let mut lanes = Lanes::new();
    let p = one_shader("pixel", "released and taken again", 10);
    assert_eq!(lanes.push(&p, QUEUED), Some(true));
    let taken = lanes.take(2).unwrap();
    {
        let _building = Building::new(&taken.builder, tag_of(2));
        assert!(taken.let_go_if_unasked(false));
        taken.first_ask.store(5, Ordering::Relaxed);
        assert_eq!(lanes.push(&taken, ASKED), Some(true));
        let retaken = lanes.take(5).unwrap();
        assert!(Arc::ptr_eq(&retaken, &taken));
    }
    assert_eq!(
        taken.builder.load(Ordering::Acquire),
        tag_of(5),
        "the newcomer's tag stays"
    );
    assert_eq!(
        raisable(taken.builder.load(Ordering::Acquire), false),
        Some(5)
    );
    drop(Building::new(&taken.builder, tag_of(5)));
    assert_eq!(taken.builder.load(Ordering::Acquire), 0);
}

/// Asked for while still queued: a waiter from then on found no builder
/// to raise and may not wake before it is built. The thread that takes it
/// lifts itself, once; a later waiter then leaves it.
#[test]
fn a_thread_raises_itself_for_a_pipeline_asked_before_it_took_it() {
    let gates = [const { Gate::new() }; 4];
    let mut lanes = Lanes::new();
    let [wanted, unwanted] = [
        one_shader("pixel", "asked", 10),
        one_shader("vertex", "unwanted", 10),
    ];
    // As `ready` does: the ask is recorded, then the pipeline queued.
    wanted.first_ask.store(7, Ordering::Relaxed);
    assert_eq!(lanes.push(&unwanted, QUEUED), Some(true));
    assert_eq!(lanes.push(&wanted, ASKED), Some(true));
    assert_eq!(
        raisable(wanted.builder.load(Ordering::Acquire), false),
        None,
        "no builder yet"
    );

    let taken_first = lanes.take(2).unwrap();
    assert!(Arc::ptr_eq(&taken_first, &wanted));
    let mut lifts = 0;
    assert!(
        gates[2].raise_on_take(&taken_first, || {
            lifts += 1;
            true
        }),
        "raised on taking it"
    );
    assert_eq!(lifts, 1);
    assert_eq!(gates[2].state_for_tests(), RAISED_FOR_TESTS);
    // A waiter's next look finds it raised and leaves it.
    assert_eq!(
        raisable(taken_first.builder.load(Ordering::Acquire), false),
        Some(2)
    );
    assert!(!raise_builder_in(&taken_first, &gates, |_| panic!(
        "already raised"
    )));
    // Lowered after it, as after a waiter's raise.
    assert_eq!(gates[2].settle(Some(false)), None);
    assert_eq!(gates[2].state_for_tests(), CLEAR_FOR_TESTS);

    // One nobody asked for leaves the thread alone.
    let taken_second = lanes.take(1).unwrap();
    assert!(Arc::ptr_eq(&taken_second, &unwanted));
    assert!(!gates[1].raise_on_take(&taken_second, || panic!("not asked for")));
    assert_eq!(gates[1].state_for_tests(), CLEAR_FOR_TESTS);
}

#[test]
fn sustained_compute_does_not_starve_graphics() {
    let mut lanes = Lanes::new();
    let gfx = one_shader("vertex", "streamed", 8);
    lanes.push(&gfx, QUEUED);
    for _ in 0..8 {
        lanes.push(&one_shader("compute", "incoming", 8), QUEUED);
        if Arc::ptr_eq(&lanes.take(0).unwrap(), &gfx) {
            return;
        }
    }
    panic!("continuously supplied compute starved graphics");
}

#[test]
fn demanded_then_hot_mesh_and_graphics_ahead_of_cold_backlog() {
    let mut lanes = Lanes::new();
    let cold = one_shader("vertex", "cold", 1);
    let mesh = one_shader("mesh", "mesh", 1);
    let gfx = one_shader("vertex", "gfx", 1);
    let draw = one_shader("pixel", "draw", 1);
    let compute = one_shader("compute", "compute", 1);
    for p in [&cold, &gfx, &draw, &compute] {
        assert_eq!(lanes.push(p, QUEUED), Some(true));
    }
    assert_eq!(lanes.push(&mesh, HOT), Some(true));
    assert_eq!(lanes.push(&gfx, HOT), Some(false));
    assert_eq!(lanes.push(&draw, HOT), Some(false));
    assert_eq!(lanes.push(&draw, ASKED), Some(false));
    assert_eq!(
        drain_names(&mut lanes),
        ["draw", "mesh", "gfx", "compute", "cold"]
    );
}

#[test]
fn continuous_hot_work_leaves_slots_for_both_cold_lanes() {
    let mut lanes = Lanes::new();
    let gfx = one_shader("vertex", "streamed", 8);
    let cmp = one_shader("compute", "async", 8);
    lanes.push(&gfx, QUEUED);
    lanes.push(&cmp, QUEUED);
    for _ in 0..16 {
        lanes.push(&one_shader("mesh", "hot", 8), HOT);
        lanes.take(0).unwrap();
    }
    assert_eq!(gfx.place.load(Ordering::Relaxed), TAKEN);
    assert_eq!(cmp.place.load(Ordering::Relaxed), TAKEN);
}
