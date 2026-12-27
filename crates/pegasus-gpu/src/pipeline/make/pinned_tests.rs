//! Tests written against the module before its rewrite: the keys a pipeline
//! is stored under across runs, the frame's shared wait budget, and the one
//! pipeline per key. Their expected values must not change.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use super::super::Shader;
use super::*;

fn shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        console_code: vec![1, 2, 3],
        translated: OnceLock::new(),
        baseline: OnceLock::new(),
        masked: OnceLock::default(),
        mesh_pixel: OnceLock::new(),
        mesh_baseline: OnceLock::new(),
        mesh_masked: OnceLock::new(),
    })
}

/// Spends from the frame budget kept in `cell`, running `body` with the
/// share it was handed (not at all when nothing is left).
fn spend(cell: &Mutex<(u64, Duration)>, budget: Duration, frame: u64, body: impl FnOnce(Duration)) {
    waits::within_frame_share(cell, budget, frame, body);
}

/// The keys are written to the drawn, quad and created lists of earlier
/// runs; a change would make every list a stranger to the next start.
#[test]
fn stored_keys_are_unchanged() {
    let pairs = [
        ("vertex", "0123456789abcdef"),
        ("pixel", "fedcba9876543210"),
    ];
    assert_eq!(
        key_of(pairs.iter().copied(), None),
        "fcbbf58271757aad7df17350de53915c"
    );
    assert_eq!(
        described_key(pairs.iter().copied(), "blend 1 depth 0"),
        "40797e0342ef243a269ef85f78e3d4fb"
    );
    assert_eq!(
        described_key(std::iter::empty(), ""),
        "af1349b9f5f9a1a6a0404dea36dcc949"
    );

    let p = Arc::new(Pending::new(
        vec![
            shader("vertex", "0123456789abcdef"),
            shader("pixel", "fedcba9876543210"),
        ],
        None,
    ));
    assert_eq!(p.run_key(), "fcbbf58271757aad7df17350de53915c");
    assert_eq!(
        Pending::quad_of(&p).run_key(),
        "b830cedb848b602688cb7bfd4183d19d"
    );
    let c = Pending::from_description(vec![shader("compute", "00112233aabbccdd")], None, "");
    assert_eq!(c.run_key(), "b23c1f2b548eded7eba23611d4b02918");
}

#[test]
fn a_frame_budget_is_shared_returned_and_renewed() {
    let cell = Mutex::new((u64::MAX, Duration::ZERO));
    let budget = Duration::from_millis(500);

    // The first waiter of a frame gets the whole budget; while it holds
    // it, a second waiter of the same frame gets nothing and does not run.
    let mut outer = None;
    let mut inner_ran = false;
    spend(&cell, budget, 7, |left| {
        outer = Some(left);
        spend(&cell, budget, 7, |_| inner_ran = true);
    });
    assert_eq!(outer, Some(budget));
    assert!(!inner_ran);

    // What a waiter did not use is given back to its frame.
    let mut again = None;
    spend(&cell, budget, 7, |left| again = Some(left));
    assert!(
        again.is_some_and(|d| d > budget - Duration::from_millis(100)),
        "{again:?}"
    );

    // A new frame has a budget of its own, even while the last frame's is held.
    let mut next = None;
    spend(&cell, budget, 7, |_| {
        spend(&cell, budget, 8, |left| next = Some(left))
    });
    assert_eq!(next, Some(budget));
    let mut after = None;
    spend(&cell, budget, 8, |left| after = Some(left));
    assert!(
        after.is_some_and(|d| d > budget - Duration::from_millis(100)),
        "{after:?}"
    );

    // No budget: nothing runs.
    let mut ran = false;
    spend(
        &Mutex::new((u64::MAX, Duration::ZERO)),
        Duration::ZERO,
        1,
        |_| ran = true,
    );
    assert!(!ran);
}

#[test]
fn one_pipeline_stands_for_each_key() {
    let a = shared(Pending::new(
        vec![shader("vertex", "aaaa0000pinned01")],
        None,
    ));
    let b = shared(Pending::new(
        vec![shader("vertex", "aaaa0000pinned01")],
        None,
    ));
    let c = shared(Pending::new(
        vec![shader("vertex", "aaaa0000pinned02")],
        None,
    ));
    assert!(Arc::ptr_eq(&a, &b));
    assert!(!Arc::ptr_eq(&a, &c));
    let quad = shared(Pending::quad_of(&a));
    assert!(Arc::ptr_eq(&quad, &shared(Pending::quad_of(&b))));
    assert!(!Arc::ptr_eq(&quad, &a));
}
