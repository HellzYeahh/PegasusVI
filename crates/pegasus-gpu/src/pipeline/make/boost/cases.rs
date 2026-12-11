//! The raise protocol, including the interleavings of a raiser's raise and
//! the compile thread finishing its pipeline.

use std::sync::Mutex;
use std::sync::atomic::Ordering;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use super::super::test_support::one_shader;
use super::*;

/// Runs `job` on a scoped thread while this thread holds `gate`'s lock;
/// `None` if the job was still blocked after 5 s.
fn run_while_locked<T: Send>(gate: &Gate, job: impl FnOnce() -> T + Send) -> Option<T> {
    let held = gate.enter();
    std::thread::scope(|threads| {
        let (tx, rx) = mpsc::channel();
        threads.spawn(move || {
            let _ = tx.send(job());
        });
        let result = rx.recv_timeout(Duration::from_secs(5)).ok();
        drop(held);
        result
    })
}

fn state(gate: &Gate) -> u8 {
    gate.status.load(Ordering::SeqCst)
}

#[test]
fn raisable_only_for_a_live_builder_of_an_unbuilt_pipeline() {
    assert_eq!(
        raisable(0, false),
        None,
        "queued, or built on a title thread"
    );
    assert_eq!(raisable(1, false), Some(0));
    assert_eq!(raisable(RAISABLE as u32, false), Some(RAISABLE - 1));
    assert_eq!(raisable(3, true), None, "already built");
    assert_eq!(
        raisable(RAISABLE as u32 + 1, false),
        None,
        "no gate that far"
    );
    assert_eq!(raisable(u32::MAX, false), None);
}

#[test]
fn one_raise_and_only_the_thread_lowers_itself() {
    let gate = Gate::new();
    // Clear and at its known priority: neither call needs the lock.
    assert_eq!(
        run_while_locked(&gate, || gate.settle(Some(false))),
        Some(Some(false))
    );
    let unchanged = run_while_locked(&gate, || {
        gate.choose(Some(false), false, |_| panic!("already there"))
    });
    assert_eq!(unchanged, Some(Some(false)));

    // First raiser lifts; a later one sees RAISED without locking.
    let mut lifts = 0;
    assert!(gate.raise_once(
        || true,
        || {
            lifts += 1;
            true
        }
    ));
    assert_eq!(lifts, 1);
    let second_try = run_while_locked(&gate, || {
        gate.raise_once(|| true, || panic!("second raise"))
    });
    assert_eq!(second_try, Some(false));

    // Raised: the thread does not lower itself over it...
    assert_eq!(
        gate.choose(None, false, |_| panic!("lowered over a raise")),
        None
    );
    // ...until the pipeline is done; then forgotten, once.
    assert_eq!(gate.settle(Some(false)), None);
    assert_eq!(state(&gate), CLEAR);
    assert_eq!(gate.settle(Some(false)), Some(false));
    let mut applied = Vec::new();
    assert_eq!(
        gate.choose(None, false, |at_normal| applied.push(at_normal)),
        Some(false)
    );
    assert_eq!(applied, [false]);

    // A raise that fails (thread gone) leaves the gate clear.
    assert!(!gate.raise_once(|| true, || false));
    assert_eq!(state(&gate), CLEAR);
}

/// Each point where the thread can finish relative to a raiser's raise:
/// at most one raise, never retried, never left on a thread that does not
/// know about it.
#[test]
fn a_raise_never_repeats_or_outlives_its_pipeline() {
    let tag = tag_of(0);
    let on_it = |cell: &AtomicU32| raisable(cell.load(Ordering::SeqCst), false) == Some(0);

    // Finished before the raiser locked: nothing lifted, gate clear.
    let gate = Gate::new();
    let cell = AtomicU32::new(tag);
    drop(Building::new(&cell, tag));
    assert!(!gate.raise_once(|| on_it(&cell), || panic!("pipeline already given up")));
    assert_eq!(state(&gate), CLEAR);

    // Finished between the raiser's CHECKING store and its check: the
    // thread sees a non-clear state and blocks on the gate; the check sees
    // the tag gone, so no raise, and the state is clear again before the
    // thread gets the lock. The thread keeps its known priority.
    let gate = Gate::new();
    let cell = AtomicU32::new(tag);
    let (lifted, settled) = std::thread::scope(|threads| {
        let mut thread = None;
        let lifted = gate.raise_once(
            || {
                assert_eq!(state(&gate), CHECKING, "published before the check");
                assert!(gate.lock.try_lock().is_err(), "checked under the gate");
                drop(Building::new(&cell, tag));
                thread = Some(threads.spawn(|| gate.settle(Some(false))));
                on_it(&cell)
            },
            || panic!("pipeline already given up"),
        );
        (lifted, thread.unwrap().join().unwrap())
    });
    assert_eq!((lifted, settled), (false, Some(false)));
    assert_eq!(state(&gate), CLEAR);

    // Finished during the raise: the thread waits for the gate, clears the
    // state and forgets its priority, so it lowers itself before the next
    // pipeline. One raise.
    let gate = Gate::new();
    let cell = AtomicU32::new(tag);
    let mut lifts = 0;
    let (lifted, settled) = std::thread::scope(|threads| {
        let mut thread = None;
        let lifted = gate.raise_once(
            || on_it(&cell),
            || {
                lifts += 1;
                drop(Building::new(&cell, tag));
                thread = Some(threads.spawn(|| gate.settle(Some(false))));
                true
            },
        );
        (lifted, thread.unwrap().join().unwrap())
    });
    assert_eq!((lifted, settled, lifts), (true, None, 1));
    assert_eq!(state(&gate), CLEAR);

    // The thread lowering itself for a pipeline while a raiser lifts it
    // for the same one: in either order it ends lifted, and RAISED.
    for thread_first in [true, false] {
        let gate = Gate::new();
        let at_normal = AtomicBool::new(true);
        let apply = |n: bool| at_normal.store(n, Ordering::SeqCst);
        let lift = || {
            at_normal.store(true, Ordering::SeqCst);
            true
        };
        let known = if thread_first {
            let known = gate.choose(None, false, apply);
            assert!(gate.raise_once(|| true, lift));
            known
        } else {
            assert!(gate.raise_once(|| true, lift));
            gate.choose(None, false, apply)
        };
        assert!(
            at_normal.load(Ordering::SeqCst) && state(&gate) == RAISED,
            "thread_first={thread_first}"
        );
        // Lowered after that pipeline.
        assert_eq!(gate.settle(known), None);
        assert_eq!(gate.choose(None, false, apply), Some(false));
        assert!(!at_normal.load(Ordering::SeqCst));
    }
}

/// A raiser still checking a finished pipeline (state CHECKING) must not
/// make a live raiser skip through the lock-free early exit.
#[test]
fn a_stale_check_does_not_turn_away_a_live_waiter() {
    let gate = Gate::new();
    let lifts = AtomicU64::new(0);
    let (checking_tx, checking_rx) = mpsc::channel();
    let (in_tx, in_rx) = mpsc::channel();
    let (out_tx, out_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (stale_raised, live_raised) = std::thread::scope(|threads| {
        let (gate, lifts) = (&gate, &lifts);
        let stale = threads.spawn(move || {
            gate.raise_once(
                || {
                    checking_tx.send(()).unwrap();
                    let _ = go_rx.recv_timeout(Duration::from_secs(5));
                    false
                },
                || panic!("a stale raiser lifted"),
            )
        });
        checking_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(state(gate), CHECKING);
        let live = threads.spawn(move || {
            in_tx.send(()).unwrap();
            let lifted = gate.raise_once(
                || true, // still building
                || {
                    lifts.fetch_add(1, Ordering::SeqCst);
                    true
                },
            );
            let _ = out_tx.send(lifted);
            lifted
        });
        in_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        // The live raiser must block on the gate, not return early.
        assert_eq!(
            out_rx.recv_timeout(Duration::from_millis(30)),
            Err(RecvTimeoutError::Timeout),
            "the live raiser returned while a stale check held CHECKING"
        );
        go_tx.send(()).unwrap();
        let live_raised = out_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(live.join().unwrap(), live_raised);
        (stale.join().unwrap(), live_raised)
    });
    assert!(!stale_raised);
    assert!(
        live_raised,
        "the live raiser lifts once the stale check rolls back"
    );
    assert_eq!(lifts.load(Ordering::SeqCst), 1);
}

/// A thread building pipeline after pipeline against a raiser that lifts
/// it constantly: during each build it is either RAISED or at its known
/// priority (an unknown raise would stick for good), and once the raiser
/// stops it ends below normal.
#[test]
fn constant_raises_never_leave_the_thread_raised() {
    let gate = Gate::new();
    let cell = AtomicU32::new(0);
    let at_normal = AtomicBool::new(false);
    let halt = AtomicBool::new(false);
    let lifts = AtomicU64::new(0);
    let start = std::sync::Barrier::new(2);
    let tag = tag_of(0);
    let known = std::thread::scope(|threads| {
        let raiser = threads.spawn(|| {
            start.wait();
            while !halt.load(Ordering::SeqCst) {
                let builder_index = || raisable(cell.load(Ordering::SeqCst), false);
                if builder_index() == Some(0)
                    && gate.raise_once(
                        || builder_index() == Some(0),
                        || {
                            at_normal.store(true, Ordering::SeqCst);
                            true
                        },
                    )
                {
                    lifts.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
        start.wait();
        let mut known = None;
        let give_up_at = Instant::now() + Duration::from_secs(5);
        let mut round = 0u32;
        while round < 20_000 || (lifts.load(Ordering::Relaxed) == 0 && Instant::now() < give_up_at)
        {
            cell.store(tag, Ordering::Release);
            known = gate.choose(known, false, |n| at_normal.store(n, Ordering::SeqCst));
            {
                let _building = Building::new(&cell, tag);
                if round >= 20_000 && lifts.load(Ordering::Relaxed) == 0 {
                    std::thread::yield_now();
                }
                let _locked = gate.enter();
                assert!(
                    state(&gate) == RAISED || known == Some(at_normal.load(Ordering::SeqCst)),
                    "lifted without the thread knowing"
                );
            }
            known = gate.settle(known);
            round += 1;
        }
        halt.store(true, Ordering::SeqCst);
        raiser.join().unwrap();
        assert!(
            lifts.load(Ordering::Relaxed) > 0,
            "the raiser got at least one raise in"
        );
        known
    });
    assert_eq!(state(&gate), CLEAR, "no state outlives the last pipeline");
    gate.choose(known, false, |n| at_normal.store(n, Ordering::SeqCst));
    assert!(!at_normal.load(Ordering::SeqCst), "below normal again");
}

/// A raiser that read the builder but gets the gate only after that thread
/// finished the pipeline, or handed it to another thread, leaves it alone.
#[test]
fn a_waiter_leaves_a_thread_that_finished_or_handed_over() {
    let gates = [const { Gate::new() }; 4];
    for handed_over in [false, true] {
        let p = one_shader("pixel", "awaited", 10);
        p.builder.store(tag_of(2), Ordering::Release);
        let lifted = Mutex::new(Vec::new());
        let result = std::thread::scope(|threads| {
            let held = gates[2].enter();
            let raiser = threads.spawn(|| {
                raise_builder_in(&p, &gates, |index| {
                    lifted.lock().unwrap().push(index);
                    true
                })
            });
            // Let the raiser read the tag and block; a later reader sees the same.
            let settle = Duration::from_millis(20);
            std::thread::sleep(settle);
            if handed_over {
                // Released unasked, asked for again and taken by thread 3
                // before thread 2's guard drops.
                let _building = Building::new(&p.builder, tag_of(2));
                p.builder.store(tag_of(3), Ordering::Release);
            } else {
                let _ = p.built.set(None);
                drop(Building::new(&p.builder, tag_of(2)));
            }
            drop(held);
            raiser.join().unwrap()
        });
        let lifted = lifted.into_inner().unwrap();
        assert_eq!(
            state(&gates[2]),
            CLEAR,
            "handed_over={handed_over}: thread 2 untouched"
        );
        // A raiser that read after the hand-over lifts thread 3.
        assert!(
            lifted.iter().all(|&i| handed_over && i == 3),
            "handed_over={handed_over}: {lifted:?}"
        );
        assert_eq!(result, !lifted.is_empty());
        assert_eq!(
            p.builder.load(Ordering::Acquire),
            if handed_over { tag_of(3) } else { 0 }
        );
        gates
            .iter()
            .for_each(|g| g.status.store(CLEAR, Ordering::SeqCst));
    }
    // Built before the first read: nothing to raise.
    let p = one_shader("pixel", "built", 10);
    p.builder.store(tag_of(1), Ordering::Release);
    let _ = p.built.set(None);
    assert!(!raise_builder_in(&p, &gates, |_| panic!("already built")));
    // Beyond the gates given: never lifted.
    let far = one_shader("pixel", "beyond the gates", 10);
    far.builder.store(tag_of(9), Ordering::Release);
    assert!(!raise_builder_in(&far, &gates, |_| panic!(
        "no gate, no raise"
    )));
}
