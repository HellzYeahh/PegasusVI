//! Tests of the retirement protocol. They share its statics, so each takes
//! [`Fixture`], which runs them one at a time from a known state and puts
//! the previous state back afterwards.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::pause::{self, Stage};
use super::*;

/// Shared drop flags.
type Shared = Arc<AtomicBool>;

/// How long a test waits for something another thread does.
const PATIENCE: Duration = Duration::from_secs(2);

fn raise(flag: &AtomicBool) {
    flag.store(true, Ordering::SeqCst);
}

fn started_now() -> u64 {
    started_cell().load(Ordering::SeqCst)
}

fn finished_now() -> u64 {
    finished_cell().load(Ordering::SeqCst)
}

fn waiting() -> usize {
    retire_backlog()
}

/// Drops what waited for submissions up to `number`, without moving
/// `FINISHED`.
fn release_upto(number: u64) {
    bury(number);
}

fn submitters_now() -> u64 {
    Word::read().submitters()
}

fn gates_now() -> u64 {
    Word::read().gates()
}

fn entered_now() -> usize {
    locked(window_cell()).entered.len()
}

fn empty_queues() {
    let mut parked = locked(parked_cell());
    let mut parked_release = locked(released_cell());
    parked.clear();
    parked_release.clear();
    waiting_cell().store(0, Ordering::SeqCst);
}

/// Gives this thread, and every thread it starts with [`spawn_here`], a
/// fresh private copy of the protocol's state ([`Books`]) at these
/// submission numbers, and clears this thread's pauses. Dropped, it drops
/// whatever the copy still holds and puts this thread back on the state it
/// used before.
///
/// The copy is what keeps these tests apart from the rest of the library's
/// tests: those retire objects on the process-wide state from their own
/// threads, the texture reader's late, and used to land inside a test here
/// that had just reset the process-wide word (the gate count wrapped).
struct Fixture {
    _turn: MutexGuard<'static, ()>,
    before: Option<&'static Books>,
}

impl Fixture {
    fn at(started: u64, finished: u64) -> Fixture {
        // One protocol test at a time still: the contention test wants the
        // cores, and the timing of the paused interleavings assumes it.
        let turn = NUMBERS_IN_TEST
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pause::forget_all();
        let before = Books::enter(Some(Books::open(started, finished)));
        Fixture {
            _turn: turn,
            before,
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        pause::forget_all();
        empty_queues();
        {
            let mut window = locked(window_cell());
            window.entered.clear();
            window.settled_early.clear();
            window.held.clear();
            window.held_release.clear();
        }
        Books::enter(self.before);
    }
}

/// `std::thread::spawn`, with the new thread on the same protocol state as
/// this one.
fn spawn_here<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> std::thread::JoinHandle<T> {
    let books = Books::current();
    std::thread::spawn(move || {
        Books::enter(books);
        work()
    })
}

/// Raises its flag when dropped.
struct Flag(Arc<AtomicBool>);

impl Drop for Flag {
    fn drop(&mut self) {
        raise(&self.0);
    }
}

fn flag() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

fn raised(flag: &AtomicBool) -> bool {
    flag.load(Ordering::SeqCst)
}

/// Waits up to two seconds for `flag` to read `want` (the reaper thread may
/// do the drop).
fn becomes(flag: &AtomicBool, want: bool) -> bool {
    let until = Instant::now() + PATIENCE;
    while flag.load(Ordering::SeqCst) != want {
        if Instant::now() >= until {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

fn finish(upto: u64) {
    finished_cell().store(upto, Ordering::SeqCst);
    bury(upto);
}

fn barrier(parties: usize) -> Arc<Barrier> {
    Arc::new(Barrier::new(parties))
}

/// Retires an object either way.
type Retirer = fn(Flag);

fn by_retire(object: Flag) {
    retire(object);
}

fn by_release(object: Flag) {
    retire_for_reaper(128, object);
}

#[test]
fn a_registered_submitter_keeps_what_is_retired_until_its_submission_finishes() {
    let _fixture = Fixture::at(10, 10);

    // Nothing registered or running: dropped at once.
    assert_eq!(entered_now(), 0);
    let idle = flag();
    retire(Flag(idle.clone()));
    assert!(raised(&idle));

    // A submitter registered, not yet numbered (both counts at 10).
    let kept = flag();
    let kept_release = flag();
    let entered = enter_submit_guard();
    assert_eq!(entered_now(), 1);
    retire(Flag(kept.clone()));
    retire_for_reaper(64, Flag(kept_release.clone()));
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));

    // Its number is 11, and what was held now waits for 11.
    assert_eq!(entered.advance_started(), 11);
    assert_eq!(entered_now(), 0);
    release_upto(10);
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));
    finish(11);
    assert!(raised(&kept));
    assert!(becomes(&kept_release, true));

    // A submitter that unwinds before its number lets what it held go,
    // nothing being in flight.
    let unwound = flag();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _entered = enter_submit_guard();
        assert_eq!(entered_now(), 1);
        retire(Flag(unwound.clone()));
        panic!("unwinding before the submission number");
    }));
    assert!(result.is_err());
    assert_eq!(entered_now(), 0);
    assert!(raised(&unwound));
}

#[test]
fn a_retire_from_another_thread_while_a_submitter_waits_for_its_number_is_held() {
    let _fixture = Fixture::at(20, 20);
    let registered = barrier(2);
    let retired = barrier(2);
    let kept = flag();
    let kept_release = flag();

    let numbered = {
        let (registered, retired) = (registered.clone(), retired.clone());
        spawn_here(move || {
            let entered = enter_submit_guard();
            registered.wait();
            retired.wait();
            assert_eq!(entered.advance_started(), 21);
        })
    };
    registered.wait();
    assert_eq!(entered_now(), 1);
    retire(Flag(kept.clone()));
    retire_for_reaper(128, Flag(kept_release.clone()));
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));
    retired.wait();
    numbered.join().unwrap();

    assert_eq!(entered_now(), 0);
    assert_eq!(started_now(), 21);
    release_upto(20);
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));
    finish(21);
    assert!(raised(&kept));
    assert!(becomes(&kept_release, true));
}

#[test]
fn objects_wait_for_the_last_of_several_submitters_registered_before_them() {
    let _fixture = Fixture::at(30, 30);
    let all_registered = barrier(3);
    let go_first = barrier(2);
    let go_second = barrier(2);
    let kept = flag();
    let kept_release = flag();

    let spawn = |go: Arc<Barrier>, number: u64| {
        let all_registered = all_registered.clone();
        spawn_here(move || {
            let entered = enter_submit_guard();
            all_registered.wait();
            go.wait();
            assert_eq!(entered.advance_started(), number);
        })
    };
    let first = spawn(go_first.clone(), 32);
    let second = spawn(go_second.clone(), 33);

    all_registered.wait();
    assert_eq!(entered_now(), 2);
    retire(Flag(kept.clone()));
    retire_for_reaper(128, Flag(kept_release.clone()));
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));

    // A third submitter registers after the retire and takes 31 first.
    let late = enter_submit_guard();
    assert_eq!(entered_now(), 3);
    assert_eq!(late.advance_started(), 31);
    finish(31);
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));

    // The first takes 32 while the second still has no number.
    go_first.wait();
    first.join().unwrap();
    assert_eq!(entered_now(), 1);
    finish(32);
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));

    // The second takes 33; the objects wait for it.
    go_second.wait();
    second.join().unwrap();
    assert_eq!(entered_now(), 0);
    assert_eq!(started_now(), 33);
    release_upto(32);
    assert!(!raised(&kept));
    assert!(!raised(&kept_release));
    finish(33);
    assert!(raised(&kept));
    assert!(becomes(&kept_release, true));
}

/// A submitter paused at `stage` of its registration while another thread
/// retires: the retire must not drop inline, and the object must wait for
/// the submitter's number.
fn retire_during_registration(base: u64, stage: Stage, retire_it: Retirer) {
    let _fixture = Fixture::at(base, base);
    let paused = barrier(2);
    let retiring = barrier(2);
    let registered = barrier(2);
    let go = barrier(2);
    let dropped = flag();

    let numbered = {
        let (paused, retiring, registered, go) = (
            paused.clone(),
            retiring.clone(),
            registered.clone(),
            go.clone(),
        );
        spawn_here(move || {
            pause::at_stage(stage, move || {
                assert_eq!(submitters_now(), 1);
                if stage == Stage::BeforeWindowLock {
                    assert_eq!(entered_now(), 0);
                }
                paused.wait();
                retiring.wait();
                (0..64).for_each(|_| std::thread::yield_now());
            });
            let entered = enter_submit_guard();
            registered.wait();
            go.wait();
            assert_eq!(entered.advance_started(), base + 1);
        })
    };

    paused.wait();
    assert!(IdleGate::try_enter().is_none());
    pause::at_retire(move || {
        assert!(IdleGate::try_enter().is_none());
        retiring.wait();
    });
    retire_it(Flag(dropped.clone()));
    assert!(!raised(&dropped));
    registered.wait();
    assert_eq!(entered_now(), 1);
    assert_eq!(waiting(), 1);

    go.wait();
    numbered.join().unwrap();
    assert_eq!(entered_now(), 0);
    assert_eq!(started_now(), base + 1);
    release_upto(base);
    assert!(!raised(&dropped));
    finish(base + 1);
    assert!(becomes(&dropped, true));
    assert_eq!(waiting(), 0);
}

#[test]
fn a_retire_racing_a_registration_waits_for_that_submitter() {
    let stages = [Stage::BeforeWindowLock, Stage::WindowLocked, Stage::Listed];
    for (step, stage) in stages.into_iter().enumerate() {
        let base = 40 + 20 * step as u64;
        retire_during_registration(base, stage, by_retire);
        retire_during_registration(base + 10, stage, by_release);
    }
}

/// Holds the window's and both queues' locks on another thread until the
/// returned closure is called.
fn hold_every_lock() -> impl FnOnce() {
    let locked = barrier(2);
    let release = barrier(2);
    let locker = {
        let (locked, release) = (locked.clone(), release.clone());
        spawn_here(move || {
            let window = window_cell().lock().unwrap();
            let parked = parked_cell().lock().unwrap();
            let parked_release = released_cell().lock().unwrap();
            locked.wait();
            release.wait();
            drop((parked_release, parked, window));
        })
    };
    locked.wait();
    move || {
        release.wait();
        locker.join().unwrap();
    }
}

#[test]
fn when_idle_nothing_takes_a_lock() {
    let _fixture = Fixture::at(120, 120);
    {
        let gate = IdleGate::try_enter();
        assert!(matches!(gate, Some(_)));
        assert_eq!(gates_now(), 1);
    }
    assert_eq!(gates_now(), 0);
    assert_eq!(entered_now(), 0);

    // With every lock held elsewhere, retiring and counting still finish.
    let let_go = hold_every_lock();
    let dropped = flag();
    let dropped_release = flag();
    retire(Flag(dropped.clone()));
    retire_for_reaper(64, Flag(dropped_release.clone()));
    assert!(raised(&dropped));
    assert!(raised(&dropped_release));
    assert_eq!(gates_now(), 0);
    assert_eq!(waiting(), 0);
    {
        // A held gate does not send the count to the locks either.
        let _gate = IdleGate::try_enter().expect("idle, so the gate opens");
        assert_eq!(gates_now(), 1);
        assert_eq!(waiting(), 0);
    }
    assert_eq!(gates_now(), 0);
    let_go();

    // Something parked and nobody registered: the count is not 0, and it
    // still does not need the window's lock.
    started_cell().store(121, Ordering::SeqCst);
    let parked = flag();
    retire(Flag(parked.clone()));
    assert!(!raised(&parked));
    let window_locked = barrier(2);
    let release = barrier(2);
    let locker = {
        let (window_locked, release) = (window_locked.clone(), release.clone());
        spawn_here(move || {
            let _window = window_cell().lock().unwrap();
            window_locked.wait();
            release.wait();
        })
    };
    window_locked.wait();
    assert_eq!(waiting(), 1);
    release.wait();
    locker.join().unwrap();

    finish(121);
    assert!(raised(&parked));
    assert_eq!(waiting(), 0);
}

#[test]
fn under_contention_nothing_is_dropped_while_a_submission_may_use_it() {
    const MOST: usize = 6000;

    /// Marks its slot dead when dropped.
    struct Slot {
        index: usize,
        alive: Arc<[AtomicBool]>,
    }
    impl Drop for Slot {
        fn drop(&mut self) {
            self.alive[self.index].store(false, Ordering::SeqCst);
        }
    }

    let _fixture = Fixture::at(200, 200);
    let early = Arc::new(AtomicBool::new(false));
    // One more than can be retired: the last stays alive throughout.
    let alive: Arc<[AtomicBool]> = (0..=MOST).map(|_| AtomicBool::new(true)).collect();
    let next_slot = Arc::new(AtomicUsize::new(0));
    let start = barrier(4);
    let stop = flag();
    // The highest number finished in order, and numbers finished past it.
    let finishing = Arc::new(Mutex::new((200u64, BTreeSet::<u64>::new())));
    let mut threads = Vec::new();

    for submitter in 0..2usize {
        let (start, alive, next_slot, early, finishing) = (
            start.clone(),
            alive.clone(),
            next_slot.clone(),
            early.clone(),
            finishing.clone(),
        );
        threads.push(spawn_here(move || {
            let gone = |slots: [usize; 2]| {
                slots
                    .iter()
                    .any(|&slot| !alive[slot].load(Ordering::SeqCst))
            };
            start.wait();
            for turn in 0u32..1200 {
                // The slot being retired while this registration was paused.
                let seen_mid_registration = Arc::new(AtomicUsize::new(MOST));
                let pattern = (turn as usize + submitter) & 3;
                if matches!(pattern, 1 | 2) {
                    let stage = if pattern == 1 {
                        Stage::BeforeWindowLock
                    } else {
                        Stage::WindowLocked
                    };
                    let (next_slot, seen) = (next_slot.clone(), seen_mid_registration.clone());
                    pause::at_stage(stage, move || {
                        seen.store(next_slot.load(Ordering::SeqCst), Ordering::SeqCst);
                        std::thread::yield_now();
                    });
                }
                let entered = enter_submit_guard();
                let slots = [
                    seen_mid_registration.load(Ordering::SeqCst),
                    next_slot.load(Ordering::SeqCst),
                ];
                if gone(slots) {
                    early.store(true, Ordering::SeqCst);
                }
                if turn % 8 == 0 {
                    std::thread::yield_now();
                }
                if gone(slots) {
                    early.store(true, Ordering::SeqCst);
                }
                let number = entered.advance_started();
                if turn % 4 == 0 {
                    std::thread::yield_now();
                }
                {
                    let mut finishing = finishing.lock().unwrap();
                    // `number` is not finished yet, so neither slot may be gone.
                    assert!(finished_now() < number);
                    if gone(slots) {
                        early.store(true, Ordering::SeqCst);
                    }
                    let (in_order, past) = &mut *finishing;
                    past.insert(number);
                    while past.remove(&(*in_order + 1)) {
                        *in_order += 1;
                        finish(*in_order);
                    }
                }
                // Now and then let the retirers find everything finished.
                if turn % 16 == 0 {
                    std::thread::yield_now();
                }
            }
        }));
    }

    for retirer in 0..2usize {
        let (start, stop, alive, next_slot) = (
            start.clone(),
            stop.clone(),
            alive.clone(),
            next_slot.clone(),
        );
        threads.push(spawn_here(move || {
            start.wait();
            let mut round = 0u64;
            loop {
                let take = next_slot.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |slot| {
                    let more = !stop.load(Ordering::Relaxed) || slot < 400;
                    (slot < MOST && more).then_some(slot + 1)
                });
                let Ok(index) = take else {
                    if stop.load(Ordering::Relaxed) || next_slot.load(Ordering::Relaxed) >= MOST {
                        break;
                    }
                    std::thread::yield_now();
                    continue;
                };
                let object = Slot {
                    index,
                    alive: alive.clone(),
                };
                if (round + retirer as u64) % 2 == 0 {
                    retire(object);
                } else {
                    retire_for_reaper(32, object);
                }
                if round % 16 == 0 {
                    let _ = waiting();
                }
                round += 1;
            }
        }));
    }

    let retirers = threads.split_off(2);
    for thread in threads {
        thread.join().unwrap();
    }
    raise(&stop);
    for thread in retirers {
        thread.join().unwrap();
    }

    finish(started_cell().load(Ordering::SeqCst));
    let retired = next_slot.load(Ordering::SeqCst);
    assert!(retired >= 400);
    for slot in alive.iter().take(retired) {
        assert!(
            becomes(slot, false),
            "a retired object was still held after the last submission finished"
        );
    }
    assert!(alive[MOST].load(Ordering::SeqCst));
    assert!(
        !early.load(Ordering::SeqCst),
        "a retired object was dropped while a submission could use it"
    );
    assert_eq!(entered_now(), 0);
    assert_eq!(submitters_now(), 0);
    assert_eq!(gates_now(), 0);
    assert_eq!(waiting(), 0);
}

/// A retirer that saw nobody registered, paused before taking the gate,
/// while a submitter registers: the gate is refused and the object waits.
fn submitter_registers_after_the_idle_check(base: u64, retire_it: Retirer) {
    let _fixture = Fixture::at(base, base);
    let checked = barrier(2);
    let registered = barrier(2);
    let go = barrier(2);
    let dropped = flag();

    let retiring = {
        let (checked, registered, dropped) = (checked.clone(), registered.clone(), dropped.clone());
        spawn_here(move || {
            pause::at_idle_check(move || {
                assert_eq!(submitters_now(), 0);
                assert_eq!(gates_now(), 0);
                checked.wait();
                registered.wait();
            });
            retire_it(Flag(dropped));
        })
    };
    checked.wait();
    let numbered = {
        let (registered, go) = (registered.clone(), go.clone());
        spawn_here(move || {
            let entered = enter_submit_guard();
            assert_eq!(submitters_now(), 1);
            assert_eq!(gates_now(), 0);
            registered.wait();
            go.wait();
            assert_eq!(entered.advance_started(), base + 1);
        })
    };

    retiring.join().unwrap();
    assert!(!raised(&dropped));
    assert_eq!(gates_now(), 0);
    assert_eq!(submitters_now(), 1);
    assert_eq!(started_now(), base);
    assert_eq!(entered_now(), 1);
    assert_eq!(waiting(), 1);

    go.wait();
    numbered.join().unwrap();
    assert_eq!(started_now(), base + 1);
    assert_eq!(submitters_now(), 0);
    assert_eq!(gates_now(), 0);
    assert_eq!(entered_now(), 0);
    release_upto(base);
    assert!(!raised(&dropped));
    assert_eq!(waiting(), 1);
    finish(base + 1);
    assert!(becomes(&dropped, true));
    assert_eq!(waiting(), 0);
}

/// The same pause, but the submitter takes its number (and leaves) before
/// the retirer goes on: the gate is taken, then given back because a
/// submission is running, and the object waits for it.
fn submission_starts_after_the_idle_check(base: u64, retire_it: Retirer) {
    let _fixture = Fixture::at(base, base);
    let checked = barrier(2);
    let numbered_now = barrier(2);
    let dropped = flag();

    let retiring = {
        let (checked, numbered_now, dropped) =
            (checked.clone(), numbered_now.clone(), dropped.clone());
        spawn_here(move || {
            pause::at_idle_check(move || {
                assert_eq!(submitters_now(), 0);
                assert_eq!(gates_now(), 0);
                checked.wait();
                numbered_now.wait();
            });
            retire_it(Flag(dropped));
        })
    };
    checked.wait();
    let entered = enter_submit_guard();
    assert_eq!(entered.advance_started(), base + 1);
    assert_eq!(submitters_now(), 0);
    assert_eq!(finished_now(), base);
    numbered_now.wait();
    retiring.join().unwrap();

    assert!(!raised(&dropped));
    assert_eq!(gates_now(), 0);
    assert_eq!(submitters_now(), 0);
    assert_eq!(waiting(), 1);
    release_upto(base);
    assert!(!raised(&dropped));
    finish(base + 1);
    assert!(becomes(&dropped, true));
    assert_eq!(waiting(), 0);
}

#[test]
fn a_submitter_arriving_after_the_idle_check_is_not_missed() {
    submitter_registers_after_the_idle_check(300, by_retire);
    submitter_registers_after_the_idle_check(310, by_release);
    submission_starts_after_the_idle_check(312, by_retire);
    submission_starts_after_the_idle_check(316, by_release);
}

/// Pauses inside its drop, which runs under the idle gate.
struct SlowDrop {
    dropping: Arc<Barrier>,
    finish_drop: Arc<Barrier>,
    done: Arc<AtomicBool>,
}

impl Drop for SlowDrop {
    fn drop(&mut self) {
        assert_eq!(gates_now(), 1);
        self.dropping.wait();
        self.finish_drop.wait();
        raise(&self.done);
    }
}

fn gate_holds_back_a_submitter(base: u64, retire_it: fn(SlowDrop)) {
    let _fixture = Fixture::at(base, base);
    let dropping = barrier(2);
    let finish_drop = barrier(2);
    let saw_gate = flag();
    let drop_done = flag();
    let got_in = flag();

    let retiring = {
        let object = SlowDrop {
            dropping: dropping.clone(),
            finish_drop: finish_drop.clone(),
            done: drop_done.clone(),
        };
        spawn_here(move || retire_it(object))
    };
    dropping.wait();
    assert_eq!(gates_now(), 1);
    assert!(!raised(&drop_done));

    let numbered = {
        let (saw_gate, drop_done, got_in) = (saw_gate.clone(), drop_done.clone(), got_in.clone());
        spawn_here(move || {
            pause::at_stage(Stage::GateHeld, move || {
                saw_gate.store(true, Ordering::SeqCst)
            });
            let entered = enter_submit_guard();
            let drop_was_done = drop_done.load(Ordering::SeqCst);
            got_in.store(true, Ordering::SeqCst);
            assert!(
                drop_was_done,
                "a submitter registered before the inline drop was over"
            );
            assert_eq!(gates_now(), 0);
            assert_eq!(entered.advance_started(), base + 1);
        })
    };

    let until = Instant::now() + PATIENCE;
    while !raised(&saw_gate) && !raised(&got_in) {
        assert!(
            Instant::now() < until,
            "the submitter never reached the gate"
        );
        std::thread::yield_now();
    }
    for _ in 0..128 {
        std::thread::yield_now();
    }
    let (gate_seen, in_early, done_early) =
        (raised(&saw_gate), raised(&got_in), raised(&drop_done));
    let (submitters_mid, gates_mid) = (submitters_now(), gates_now());

    finish_drop.wait();
    retiring.join().unwrap();
    numbered.join().unwrap();
    assert!(gate_seen, "the submitter did not see the gate held");
    assert!(!in_early, "the submitter got in while the gate was held");
    assert!(!done_early);
    assert_eq!(submitters_mid, 0);
    assert_eq!(gates_mid, 1);
    assert!(raised(&drop_done));
    assert!(raised(&got_in));
    assert_eq!(started_now(), base + 1);
    assert_eq!(submitters_now(), 0);
    assert_eq!(gates_now(), 0);
    finish(base + 1);
    assert_eq!(waiting(), 0);
}

#[test]
fn a_submitter_waits_until_an_inline_drop_is_over() {
    gate_holds_back_a_submitter(320, |object| retire(object));
    gate_holds_back_a_submitter(330, |object| retire_for_reaper(128, object));
}

#[test]
fn drops_that_retire_more_objects_nest_the_gate_without_deadlock() {
    /// Checks the gate depth inside its drop.
    struct Innermost {
        depth: u64,
        dropped: Shared,
    }
    impl Drop for Innermost {
        fn drop(&mut self) {
            assert_eq!(gates_now(), self.depth);
            raise(&self.dropped);
        }
    }

    struct Middle {
        dropped: Shared,
        innermost: Arc<AtomicBool>,
    }
    impl Drop for Middle {
        fn drop(&mut self) {
            assert_eq!(gates_now(), 2);
            retire(Innermost {
                depth: 3,
                dropped: self.innermost.clone(),
            });
            assert!(raised(&self.innermost));
            assert_eq!(gates_now(), 2);
            raise(&self.dropped);
        }
    }

    struct Outer {
        dropped: Shared,
        middle: Arc<AtomicBool>,
        innermost: Arc<AtomicBool>,
        released: Arc<AtomicBool>,
    }
    impl Drop for Outer {
        fn drop(&mut self) {
            assert_eq!(gates_now(), 1);
            retire(Middle {
                dropped: self.middle.clone(),
                innermost: self.innermost.clone(),
            });
            assert!(raised(&self.middle));
            assert_eq!(gates_now(), 1);
            retire_for_reaper(
                64,
                Innermost {
                    depth: 2,
                    dropped: self.released.clone(),
                },
            );
            assert!(raised(&self.released));
            assert_eq!(gates_now(), 1);
            raise(&self.dropped);
        }
    }

    let _fixture = Fixture::at(340, 340);
    let let_go = hold_every_lock();
    let flags = [flag(), flag(), flag(), flag()];
    let [outer, middle, innermost, released] = flags.clone();
    retire(Outer {
        dropped: outer,
        middle,
        innermost,
        released,
    });
    for each in &flags {
        assert!(raised(each));
    }
    assert_eq!(gates_now(), 0);
    assert_eq!(submitters_now(), 0);
    assert_eq!(waiting(), 0);
    let_go();

    // A drop that panics under the gate still gives the gate back, so the
    // next submitter gets in.
    struct Panics;
    impl Drop for Panics {
        fn drop(&mut self) {
            assert_eq!(gates_now(), 1);
            panic!("a panic inside an inline drop");
        }
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| retire(Panics)));
    assert!(result.is_err());
    assert_eq!(gates_now(), 0);
    let entered = enter_submit_guard();
    assert_eq!(entered.advance_started(), 341);
    finish(341);
    assert_eq!(gates_now(), 0);
    assert_eq!(submitters_now(), 0);
}

#[test]
fn objects_ready_for_a_submission_that_has_finished_are_dropped_at_once() {
    let _fixture = Fixture::at(80, 80);
    let dropped = flag();
    let dropped_release = flag();
    // As if this thread was preempted until submission 80 had finished.
    let ready = Settled {
        kept: vec![Retired(Box::new(Flag(dropped.clone())))],
        released: vec![Released {
            bytes: 64,
            object: Box::new(Flag(dropped_release.clone())),
        }],
    };
    stamp_ready(80, ready);
    assert!(raised(&dropped));
    assert!(raised(&dropped_release));
    assert_eq!(waiting(), 0);
}

/// What once hung the test run, about once in 1,200 runs: a thread of
/// another test (the texture reader) dropped an object inline under the
/// process-wide gate while a test here reset the process-wide word, and
/// its later release wrapped the gate count. Now a protocol test has its
/// own state, and a thread outside it reaches the process-wide one.
#[test]
fn a_retire_from_outside_a_protocol_test_leaves_its_state_alone() {
    /// Raises `inside` in its drop, then waits (at most a while) for `go`.
    struct Lingers {
        inside: Shared,
        go: Shared,
    }
    impl Drop for Lingers {
        fn drop(&mut self) {
            raise(&self.inside);
            becomes(&self.go, true);
        }
    }

    let _fixture = Fixture::at(400, 400);
    let mine = Books::current().expect("the fixture gives this thread its own state");
    let (inside, go) = (flag(), flag());

    // A thread not started with `spawn_here` retires on the process-wide
    // state; when that is idle its drop runs inline and lingers under the
    // process-wide gate while this test uses its own gate and word.
    let outside = {
        let (inside, go) = (inside.clone(), go.clone());
        std::thread::spawn(move || {
            assert!(Books::current().is_none());
            retire(Lingers { inside, go });
        })
    };
    let until = Instant::now() + PATIENCE;
    while !raised(&inside) && !outside.is_finished() && Instant::now() < until {
        std::thread::yield_now();
    }

    assert_eq!(gates_now(), 0);
    {
        let _gate = IdleGate::try_enter().expect("this test's state is idle");
        assert_eq!(gates_now(), 1);
    }
    assert_eq!(gates_now(), 0);
    let entered = enter_submit_guard();
    assert_eq!(submitters_now(), 1);
    assert_eq!(entered.advance_started(), 401);
    assert_eq!(started_now(), 401);
    finish(401);
    assert_eq!(gates_now(), 0);
    assert_eq!(submitters_now(), 0);
    assert_eq!(waiting(), 0);
    assert!(std::ptr::eq(Books::current().unwrap(), mine));

    raise(&go);
    outside.join().unwrap();
    assert_eq!(gates_now(), 0);
    assert_eq!(started_now(), 401);
}
