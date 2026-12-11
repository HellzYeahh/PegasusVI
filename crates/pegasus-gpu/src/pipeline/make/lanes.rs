//! The compile queue: three lanes under one lock, and each pipeline's
//! place in them.
//!
//! A pipeline's place (`Pending::place`) only moves forward while it is in
//! the queue: idle, queued (listed or created, nobody asked yet), asked (a
//! draw or dispatch is waiting on it) and taken (a compile thread or a
//! title thread builds it). Every change of place happens under the queue
//! lock, so the decision to release a warmed pipeline (`Pending::build`)
//! and a draw's ask can never cross. Entries are never removed from the
//! middle of a lane: a stale entry (taken by someone else, or moved to the
//! asked lane) is dropped when it reaches the front.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use super::Pending;

pub(super) const IDLE: u8 = 0;
pub(super) const QUEUED: u8 = 1;
pub(super) const ASKED: u8 = 2;
pub(super) const TAKEN: u8 = 3;

pub(super) struct Lanes {
    /// Pipelines a draw or dispatch waits on: always first.
    asked: VecDeque<Arc<Pending>>,
    /// Compute pipelines, ahead of graphics: they are the slowest to build
    /// and should start while every thread is free, not trail at the end.
    compute: VecDeque<Arc<Pending>>,
    graphics: VecDeque<Arc<Pending>>,
}

impl Lanes {
    pub(super) const fn new() -> Self {
        Lanes {
            asked: VecDeque::new(),
            compute: VecDeque::new(),
            graphics: VecDeque::new(),
        }
    }

    /// Moves `p` forward to `level` (`QUEUED` or `ASKED`). `None` if it was
    /// already there or further; otherwise whether it was idle before (new
    /// to the queue).
    pub(super) fn push(&mut self, p: &Arc<Pending>, level: u8) -> Option<bool> {
        let was = p.place.load(Ordering::Relaxed);
        if was >= level {
            return None;
        }
        p.place.store(level, Ordering::Relaxed);
        let lane = match level {
            ASKED => &mut self.asked,
            _ if p.is_compute() => &mut self.compute,
            _ => &mut self.graphics,
        };
        lane.push_back(Arc::clone(p));
        Some(was == IDLE)
    }

    /// The next pipeline for compile thread `index`, marked taken and
    /// tagged with the thread under the lock.
    pub(super) fn take(&mut self, index: usize) -> Option<Arc<Pending>> {
        let next = front_at(&mut self.asked, ASKED)
            .or_else(|| front_at(&mut self.compute, QUEUED))
            .or_else(|| front_at(&mut self.graphics, QUEUED))?;
        next.place.store(TAKEN, Ordering::Relaxed);
        next.builder
            .store(super::boost::tag_of(index), Ordering::Release);
        Some(next)
    }
}

/// Pops `lane` until an entry still at `place`; stale entries are dropped.
fn front_at(lane: &mut VecDeque<Arc<Pending>>, place: u8) -> Option<Arc<Pending>> {
    while let Some(entry) = lane.pop_front() {
        if entry.place.load(Ordering::Relaxed) == place {
            return Some(entry);
        }
    }
    None
}

static LANES: Mutex<Lanes> = Mutex::new(Lanes::new());
static WORK: Condvar = Condvar::new();

pub(super) fn lock() -> MutexGuard<'static, Lanes> {
    LANES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Put `p` in the queue at `level`, or move it to the asked lane. Without
/// compile threads, the first caller builds it on the spot.
pub(super) fn enqueue(p: &Arc<Pending>, level: u8) {
    // An ask always goes through the lock: a thread may be about to release
    // this very pipeline.
    if level != ASKED && p.place.load(Ordering::Relaxed) >= level {
        return;
    }
    if !super::workers::running() {
        if p.place.swap(TAKEN, Ordering::Relaxed) == IDLE {
            p.build();
        }
        return;
    }
    let mut lanes = lock();
    let Some(fresh) = lanes.push(p, level) else {
        return;
    };
    if fresh {
        let pending = super::TALLY.queued.fetch_add(1, Ordering::Relaxed) + 1;
        super::TALLY
            .batch_peak
            .fetch_max(pending, Ordering::Relaxed);
        super::TALLY.run_peak.fetch_max(pending, Ordering::Relaxed);
    }
    WORK.notify_one();
}

/// Blocks compile thread `index` until there is a pipeline for it.
pub(super) fn next_for(index: usize) -> Arc<Pending> {
    let mut lanes = lock();
    loop {
        if let Some(p) = lanes.take(index) {
            return p;
        }
        lanes = WORK
            .wait(lanes)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
}

/// Takes `p` for the calling title thread to build, if it is queued or
/// asked and no compile thread has it (they skip it from then on).
pub(super) fn take_here(p: &Pending) -> bool {
    let _lanes = lock();
    let place = p.place.load(Ordering::Relaxed);
    let claimable = place == QUEUED || place == ASKED;
    if claimable {
        p.place.store(TAKEN, Ordering::Relaxed);
    }
    claimable
}

/// Puts `p`, asked for and not yet taken, at the very front.
pub(super) fn to_front(p: &Arc<Pending>) {
    let mut lanes = lock();
    if p.place.load(Ordering::Relaxed) == ASKED {
        // The older entry further back is dropped once this one is taken.
        lanes.asked.push_front(Arc::clone(p));
    }
}

#[cfg(test)]
mod cases;
