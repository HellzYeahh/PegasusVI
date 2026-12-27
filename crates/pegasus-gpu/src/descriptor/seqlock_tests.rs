//! When a record read runs into a write that is still under way, it reads
//! again until the write has finished. In test builds the reader's pauses,
//! naps and word snapshots call the hooks below, which let the test hold
//! the reader at each of those points.

use std::cell::Cell;
use std::cell::RefCell;
use std::sync::mpsc::{self, Sender};
use std::time::Duration;

/// A point where the instrumented reader halted.
#[derive(Debug, PartialEq, Eq)]
enum Stop {
    /// It yielded after pausing `spins` times (`yield_no` is 1-indexed).
    Yielded { spins: u32, yield_no: u32 },
    /// It napped for `length` after pausing `spins` times and yielding `yields` times.
    Napped {
        spins: u32,
        yields: u32,
        length: Duration,
    },
    /// It took a snapshot of the record's words.
    TookWords,
}

/// Channel on which the reader announces a stop and hands over a sender
/// the test drops to let it continue.
type Announce = Sender<(Stop, Sender<()>)>;

thread_local! {
    static PAUSES: Cell<u32> = const { Cell::new(0) };
    static YIELDS: Cell<u32> = const { Cell::new(0) };
    static ANNOUNCE_YIELDS: Cell<bool> = const { Cell::new(false) };
    static ANNOUNCE: RefCell<Option<Announce>> = const { RefCell::new(None) };
}

/// Holds the instrumented reader (the only thread with an announce
/// channel) at `stop` until the test lets go of the reply.
fn hold_at(stop: Stop) {
    ANNOUNCE.with_borrow(|announce| {
        let Some(announce) = announce else { return };
        let (go, wait) = mpsc::channel();
        if announce.send((stop, go)).is_ok() {
            wait.recv().ok();
        }
    });
}

/// The reader's busy-wait step: a real pause, counted.
pub(super) fn pause() {
    std::hint::spin_loop();
    PAUSES.set(PAUSES.get().saturating_add(1));
}

/// The reader's short yield backoff step between spinning and 1 ms sleep.
pub(super) fn yield_step() {
    std::thread::yield_now();
    let yield_no = YIELDS.get().saturating_add(1);
    YIELDS.set(yield_no);
    if ANNOUNCE_YIELDS.get() {
        hold_at(Stop::Yielded {
            spins: PAUSES.get(),
            yield_no,
        });
    }
}

/// The reader's sleep: a real one, then a stop that reports the pauses
/// and yields made since the last sleep.
pub(super) fn nap(length: Duration) {
    std::thread::sleep(length);
    let spins = PAUSES.replace(0);
    let yields = YIELDS.replace(0);
    hold_at(Stop::Napped {
        spins,
        yields,
        length,
    });
}

/// The reader's snapshot of the record: the real read, then a stop.
pub(super) fn read_words<const N: usize>(at: u64) -> [u32; N] {
    let snapshot = super::read_words(at);
    hold_at(Stop::TookWords);
    snapshot
}

#[test]
fn reader_behind_a_write_retries_until_it_is_published() {
    /// Longest the test waits for the reader to reach a stop.
    const PATIENCE: Duration = Duration::from_secs(10);
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let mut cell = Slot([0; 8]);
    let rec_words = &raw mut cell.0;
    let at = rec_words as u64;
    let (first, last) = ([1u32; 8], [2u32; 8]);

    std::thread::scope(|s| {
        let (announce, stops) = mpsc::channel();
        let next_stop = || {
            stops
                .recv_timeout(PATIENCE)
                .expect("the reader reached no checkpoint")
        };
        let guard = super::writing(at);
        // SAFETY: an aligned slot that outlives the reader, which has not
        // started yet.
        unsafe { (*rec_words)[0] = first[0] };
        let reading = s.spawn(move || {
            ANNOUNCE.set(Some(announce));
            super::read_record::<8>(at)
        });

        let (stop, go) = next_stop();
        assert_eq!(
            stop,
            Stop::Napped {
                spins: super::READ_SPINS,
                yields: super::records::READ_YIELDS,
                length: Duration::from_millis(1)
            }
        );
        // SAFETY: the reader is held after its nap; complete the record.
        unsafe { rec_words.write(first) };
        drop(guard);
        drop(go);

        // Another test may write a different slot in the same stripe at the
        // same time, so skip stops until the snapshot.
        let go = loop {
            let (stop, go) = next_stop();
            if stop == Stop::TookWords {
                break go;
            }
        };
        let guard = super::writing(at);
        // SAFETY: the reader holds a snapshot of the first record and has
        // not checked it yet.
        unsafe { rec_words.write(last) };
        drop(guard);
        drop(stops);
        drop(go);
        assert_eq!(reading.join().unwrap(), last);
    });
}

#[test]
fn reader_yield_backoff_resolves_short_contention_without_1ms_sleep() {
    const PATIENCE: Duration = Duration::from_secs(10);
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let mut cell = Slot([0; 8]);
    let rec_words = &raw mut cell.0;
    let at = rec_words as u64;
    let published = [0xAA55_0001u32; 8];

    std::thread::scope(|s| {
        let (announce, stops) = mpsc::channel();
        let guard = super::writing(at);
        let reading = s.spawn(move || {
            ANNOUNCE_YIELDS.set(true);
            ANNOUNCE.set(Some(announce));
            let out = super::read_record::<8>(at);
            ANNOUNCE_YIELDS.set(false);
            out
        });

        let (stop, go) = stops.recv_timeout(PATIENCE).expect("yield stop");
        assert_eq!(
            stop,
            Stop::Yielded {
                spins: super::READ_SPINS,
                yield_no: 1,
            }
        );
        // Complete the write while the reader is in its short yield backoff.
        // SAFETY: reader is parked at the first yield stop.
        unsafe { rec_words.write(published) };
        drop(guard);
        drop(go);

        // Reader must proceed straight to `TookWords` with zero `Napped` stops.
        let (stop, go) = stops.recv_timeout(PATIENCE).expect("snapshot stop");
        assert_eq!(stop, Stop::TookWords);
        drop(stops);
        drop(go);
        assert_eq!(reading.join().unwrap(), published);
    });
}
