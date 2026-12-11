//! The gate between announcements copying title bytes into upload memory
//! and the submission that hands those copies to the card.
//!
//! Many title threads announce at once. Each reserves its upload memory
//! under the feed's lock, lets the lock go and then writes the bytes, so
//! the writes run in parallel. A submission must not send a copy whose
//! bytes are still being written, so it shuts the gate first and waits for
//! every writer inside to leave.
//!
//! A single reader-writer lock word bounced between cores and showed up in
//! profiles, so writers are counted in 32 lanes, each on its own cache
//! line; a thread always uses the same lane. Lock order: the gate, then the
//! feed's lock.

use std::cell::Cell;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// How many lanes writers are spread over.
pub(super) const LANES: usize = 32;

/// A value alone on its 64-byte cache line.
#[repr(align(64))]
pub(super) struct Line<T>(pub(super) T);

pub(super) struct Gate {
    /// Writers inside the gate, per lane.
    pub(super) lanes: [Line<AtomicU32>; LANES],
    /// Set while a submission has the gate shut.
    pub(super) closed: Line<AtomicBool>,
    /// Held for as long as the gate is shut; writers that found it shut
    /// sleep on `reopened` under it.
    door: Mutex<()>,
    reopened: Condvar,
    /// The next lane to give a thread that has none yet.
    dealt: AtomicUsize,
}

thread_local! {
    /// This thread's lane, once it has one. Shared by every gate.
    static MY_LANE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// A writer inside the gate; leaving is dropping it.
pub(super) struct Inside<'g> {
    gate: &'g Gate,
    lane: usize,
}

/// The gate shut, with no writer inside; dropping it reopens the gate.
pub(super) struct Shut<'g> {
    gate: &'g Gate,
    _door: MutexGuard<'g, ()>,
}

impl Gate {
    pub(super) const fn new() -> Gate {
        Gate {
            lanes: [const { Line(AtomicU32::new(0)) }; LANES],
            closed: Line(AtomicBool::new(false)),
            door: Mutex::new(()),
            reopened: Condvar::new(),
            dealt: AtomicUsize::new(0),
        }
    }

    /// The calling thread's lane: handed out round robin the first time a
    /// thread asks, then the same for the thread's life.
    #[inline]
    pub(super) fn lane(&self) -> usize {
        MY_LANE.with(|mine| {
            if let Some(lane) = mine.get() {
                return lane;
            }
            let lane = self.dealt.fetch_add(1, Relaxed) % LANES;
            mine.set(Some(lane));
            lane
        })
    }

    /// Enters as a writer, waiting while a submission has the gate shut.
    #[inline]
    pub(super) fn enter(&self) -> Inside<'_> {
        let lane = self.lane();
        let writers = &self.lanes[lane].0;
        loop {
            // Count ourselves in, then look at the flag. Both sequentially
            // consistent, against the shutter's store of the flag and its
            // reads of the lanes: one of the two always sees the other.
            writers.fetch_add(1, SeqCst);
            if !self.closed.0.load(SeqCst) {
                return Inside { gate: self, lane };
            }
            writers.fetch_sub(1, Release);
            self.wait_until_open();
        }
    }

    fn wait_until_open(&self) {
        let mut door = self.door.lock().unwrap_or_else(PoisonError::into_inner);
        while self.closed.0.load(Acquire) {
            door = self
                .reopened
                .wait(door)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Shuts the gate and waits until every writer inside has left.
    pub(super) fn shut(&self) -> Shut<'_> {
        let door = self.door.lock().unwrap_or_else(PoisonError::into_inner);
        self.closed.0.store(true, SeqCst);
        let mut rounds = 0u32;
        while self.lanes.iter().any(|lane| lane.0.load(SeqCst) != 0) {
            rounds += 1;
            // A writer's copy is short: spin a little before giving the
            // core away.
            if rounds < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        Shut {
            gate: self,
            _door: door,
        }
    }
}

impl Drop for Inside<'_> {
    #[inline]
    fn drop(&mut self) {
        self.gate.lanes[self.lane].0.fetch_sub(1, Release);
    }
}

impl Drop for Shut<'_> {
    #[inline]
    fn drop(&mut self) {
        // Still holding the door: the flag drops and the sleepers are woken
        // before any of them can take it.
        self.gate.closed.0.store(false, Release);
        self.gate.reopened.notify_all();
    }
}
