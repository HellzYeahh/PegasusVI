//! Ranges of a copy that shaders of a submission in the air may be writing.
//!
//! A declared range is closed to refreshes until every submission that
//! declared it has been merged back ([`super::Flights`]). For a mirrored
//! copy in the PC's memory, the bytes it held before the shaders ran are
//! kept in one snapshot per copy, each byte taken once; they are copied in
//! a batch with the submission's other snapshots ([`super::take_snapshots`]).
//! A copy in the card's memory keeps no snapshot: the card compares there.
//!
//! Locks, outermost first: `pending`, then `flights` or `before`, then the
//! noted snapshot parts (`SNAPS`).

use std::sync::atomic::Ordering;

use super::facts::tally;
use super::pool::{give_back, pooled};
use super::spans::outside;
use super::{BACK_CLASS, MAPPED, PREPARED, SNAPS, Shadow, locked, mapped_read, race};
#[cfg(feature = "diagnostics")]
use super::{SNAP_STATS, Stopwatch};

impl Shadow {
    /// The declared ranges that meet title memory `[from, to)`, each cut to
    /// it. With `closed_too` false, ranges declared only to keep refreshes
    /// away ([`Shadow::closing`]) are left out.
    pub(super) fn declared_over(
        &self,
        from: usize,
        to: usize,
        closed_too: bool,
    ) -> Vec<(usize, usize)> {
        let declared = self.open_writes.lock().unwrap_or_else(|e| e.into_inner());
        let mut met = Vec::new();
        for &(lo, hi) in declared.ranges() {
            if lo >= to || hi <= from || (!closed_too && declared.closed(&(lo, hi))) {
                continue;
            }
            met.push((lo.max(from), hi.min(to)));
        }
        met
    }

    /// At submission: a copy made on the card for a flight (one of
    /// `crate::host`'s refreshes done there, its `Closed` ranges) will write
    /// `len` bytes at `address` of this copy from another copy's bytes.
    ///
    /// Counted for the flight and closed to refreshes as a range shaders
    /// write would be, but with no snapshot: none of it goes back to title
    /// memory, and title bytes are not merged into it either
    /// ([`Shadow::merge_under_writes`]), since the card's copy lands on top.
    /// In mapped windows such ranges used to be snapshotted, which read
    /// write-combined memory over the bus: in five runs that took the
    /// snapshots of under 1 MB a frame from 2.3 ms to 26-120 ms.
    pub(crate) fn closing(&self, at: usize, bytes: usize) {
        if !self.mirrored() {
            return;
        }
        let key = (at, at + bytes);
        let mut declared = self.open_writes.lock().unwrap_or_else(|e| e.into_inner());
        let submission = PREPARED.load(Ordering::Relaxed);
        self.flights
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .declare(key, submission);
        if !declared.contains(&key) {
            declared.push(key);
            declared.closed_only.insert(key);
        }
    }

    /// At submission, once the range's refresh is done: shaders of a list
    /// being submitted write `len` bytes at `address`.
    ///
    /// The bytes before they run are noted for the snapshot so the merge
    /// can tell what the GPU changed. The world declares overlapping views
    /// of its 174 MB heap dozens of times from different offsets, so only
    /// the parts no other live declaration covers are taken (a declared
    /// part has not been refreshed since, and its bytes are already there).
    /// The snapshot is one buffer per copy with room for all of it, at the
    /// copy's offsets, taken from a pool: fresh memory cost some 2.3 million
    /// page faults a world frame.
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if !self.mirrored() {
            return;
        }
        self.bar_mapped.then(|| tally(&MAPPED[3], 1));
        let key = (address, address + len);
        let mut declared = locked(&self.open_writes, 2);
        #[cfg(feature = "diagnostics")]
        {
            tally(&SNAP_STATS[0], 1);
            tally(&SNAP_STATS[1], declared.ranges().len() as u64);
        }
        // This submission counts once, whether or not an earlier one still
        // holds the range: the merge back runs on a thread of its own.
        {
            let mut counts = locked(&self.flights, 3);
            #[cfg(feature = "diagnostics")]
            tally(&SNAP_STATS[11], counts.counted_ranges() as u64);
            counts.declare(key, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches repeat the same declarations thousands of times. One
        // known only as closed now becomes a written range and needs its
        // bytes; a card copy needs none.
        let on_card = self.card.is_some();
        if declared.contains(&key) {
            if on_card || !declared.closed(&key) {
                return;
            }
            declared.closed_only.remove(&key);
        }
        if on_card {
            declared.push(key);
            return;
        }
        // Other written declarations that overlap this one already hold
        // their bytes; closed ones have none in the snapshot.
        let (lo, hi) = self.inside(address, len);
        let mut covered = Vec::new();
        for &other in declared.ranges() {
            let overlaps = other.0 < key.1 && other.1 > key.0;
            if overlaps && other != key && !declared.closed(&other) {
                covered.push(self.inside(other.0, other.1 - other.0));
            }
        }
        let parts = outside(lo, hi, covered);
        declared.push(key);
        let noted: usize = parts.iter().map(|&(a, b)| b - a).sum();
        tally(&BACK_CLASS[usize::from(!self.window)], noted as u64);
        self.bar_mapped.then(|| mapped_read(0, noted));
        let mut snapshot = locked(&self.before, 4);
        let buffer = {
            #[cfg(feature = "diagnostics")]
            let _making = Stopwatch::start(7);
            snapshot.get_or_insert_with(|| {
                #[cfg(feature = "diagnostics")]
                tally(&SNAP_STATS[6], 1);
                pooled(self.len as usize)
            })
        };
        // Copied with the submission's other snapshots once its refreshes
        // are done; the range is closed from here, so its bytes hold still
        // until then, and the buffer stays put until the range is released
        // ([`Shadow::copy_back_done`]).
        let (from_copy, into_snapshot) = (self.data as usize, buffer.as_mut_ptr() as usize);
        #[cfg(feature = "diagnostics")]
        tally(&SNAP_STATS[10], noted as u64);
        let mut batch = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        for (a, b) in parts {
            batch.push((from_copy + a, into_snapshot + a, b - a));
        }
    }

    /// After [`Shadow::copy_back_with`] of one submission's `ranges` (as
    /// declared, each once): that submission is done with them. A range
    /// reopens when the last submission holding it is done
    /// ([`super::Flights`]); when none is left, the snapshot goes back to the
    /// pool.
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        let mut declared = self.open_writes.lock().unwrap_or_else(|e| e.into_inner());
        let released = self
            .flights
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .done(ranges);
        // A short list is searched; a long one is hashed first.
        if released.len() > 8 {
            let gone: crate::host::FastSet<(usize, usize)> = released.into_iter().collect();
            declared.retain(|range| !gone.contains(range));
        } else if !released.is_empty() {
            declared.retain(|range| !released.contains(range));
        }
        if self.card.is_some() || !declared.is_empty() {
            return;
        }
        let Some(buffer) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        // No part of it should still wait to be copied unless something
        // declared was released early: such a part would land in memory
        // handed to another copy.
        let (low, high) = (
            buffer.as_ptr() as usize,
            buffer.as_ptr() as usize + buffer.capacity(),
        );
        let waiting = {
            let landed = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            landed
                .iter()
                .filter(|part| (low..high).contains(&part.1))
                .count()
        };
        let (id, first, released) = (self.id, self.start, ranges.len());
        let say = || {
            format!(
                "copy {id} at {first:#x}: snapshot given back with {waiting} parts noted, {released} ranges released now"
            )
        };
        (waiting != 0).then(|| race(2, say));
        give_back(buffer);
    }

    /// Diagnostics: `range` (address, end) is still declared.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, key: (usize, usize)) -> bool {
        let declared = self.open_writes.lock().unwrap_or_else(|e| e.into_inner());
        declared.contains(&key)
    }

    /// Shaders of some submission not yet merged back may be writing the
    /// copy.
    pub(crate) fn writes_pending(&self) -> bool {
        let declared = self.open_writes.lock().unwrap_or_else(|e| e.into_inner());
        !declared.is_empty()
    }
}
