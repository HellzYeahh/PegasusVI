//! Bookkeeping around ranges shaders write: which submission is being
//! prepared, the snapshots noted for it, the search for what shaders
//! changed in copies in the PC's memory, the risks to those bytes, and the
//! counts the frame-rate lines print.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

#[cfg(feature = "diagnostics")]
use super::STORED;
use super::Shadow;
use super::alive::{drain, zeroed};
use super::card::mapped_read;
use super::facts::tally;
use super::{copy_jobs, find_pieces, wide};

/// Risks to bytes shaders wrote between their submission and its landing,
/// counted since the last frame-rate line; the first few of each kind are
/// also logged ([`race`]):
///
/// 0. a landing flight let go of a declared range (opening it to refreshes
///    and freeing its snapshot to be given back or retaken) while another
///    flight still in the air had declared it too (`crate::host`'s
///    landing);
/// 1. a landing flight would have let go of one range twice, as written by
///    its shaders and as written by its card copies (it lets go once);
/// 2. a snapshot handed back while parts of it were still noted for
///    [`take_snapshots`], which would copy into memory now owned by another
///    copy and leave the range compared against nothing;
/// 3. not used;
/// 4. no snapshot was there when a landing compared or merged a declared
///    range of a copy in the PC's memory, so the shader writes in it are
///    lost;
/// 5. pieces a landing's merge skipped because title memory was missing
///    (for a card copy the CPU side took the card's bytes, title memory
///    did not);
/// 6. snapshot parts [`take_snapshots`] copied, as a scale for the others;
/// 7. 4 KiB pieces of our stores into title memory
///    (`crate::host::write_mapped`) that failed, the page being absent or
///    guarded again between its opening and the store (see
///    `crate::watch::our_write`).
pub(crate) static RACE: [AtomicU64; 8] = zeroed();

/// Why `Shadow::merge_under_writes` asked for a settle, since the last
/// frame line: the copy is not write-watched (0), the journal could not
/// tell what the title wrote (1), there was no snapshot (2), or there were
/// more changed runs than one submission takes for card copies (3).
pub(crate) static MERGE_SETTLES: [AtomicU64; 4] = zeroed();

/// Of `Shadow::merge_under_writes`, since the last frame-rate line: pages
/// compared (0), changed runs put in (1), and their bytes (2).
pub(super) static MERGED: [AtomicU64; 3] = zeroed();

/// The CPU's search for shader writes (copies not on the card), since the
/// last frame-rate line: bytes snapshotted in windows outside buffers (0)
/// and in title buffers' copies (1); bytes compared in windows (2), in
/// buffers' copies (3), and of those in copies of 1 MiB or more (4); ranges
/// compared in windows (5) and in buffers' copies (6).
pub(super) static BACK_CLASS: [AtomicU64; 7] = zeroed();

/// Diagnostics: refreshes that went around declared ranges
/// ([`Shadow::update`]) (0) and the gaps they refreshed (1), counted until
/// the frame-rate line takes them.
#[cfg(feature = "diagnostics")]
pub(super) static GAPS: [AtomicU64; 2] = zeroed();

/// Diagnostics of [`Shadow::writing`] since the last frame-rate line:
/// calls (0); declared ranges they found in the copy (1); microseconds spent
/// waiting for the lock of the open writes (2), of the flight counts (3)
/// and of the snapshot (4); 5 is not used; snapshot buffers made (6) and
/// their microseconds (7); [`take_snapshots`] calls (8) and their
/// microseconds (9); bytes noted for snapshots (10); counted flight ranges
/// the calls found (11); calls that found the snapshot's memory without
/// the snapshot's lock (12).
#[cfg(feature = "diagnostics")]
pub(super) static SNAP_STATS: [AtomicU64; 13] = zeroed();

/// The number, among those started, of the submission being prepared:
/// the flight [`Shadow::writing`] counts a declared range for ([`Flights`]).
///
/// [`Flights`]: super::Flights
pub(super) static PREPARED: AtomicU64 = AtomicU64::new(0);

/// Snapshot copies noted while a submission is prepared, as (from, to,
/// bytes); [`take_snapshots`] carries them out.
pub(super) static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// Counts a risk of kind `sort` in [`RACE`] and logs `say`'s text for the
/// first eight of that kind. Kind 6 is a scale only and is never logged.
pub(crate) fn race(sort: usize, say: impl FnOnce() -> String) {
    static LOGGED: [AtomicU64; 8] = zeroed();
    let count = RACE[sort].fetch_add(1, Ordering::Relaxed) + 1;
    let quiet = sort == 6;
    if quiet || LOGGED[sort].fetch_add(1, Ordering::Relaxed) >= 8 {
        return;
    }
    tracing::warn!(
        kind = sort,
        count,
        "shader-written bytes at risk: {}",
        say()
    );
}

/// The submission with number `number` starts being prepared (called by
/// `crate::host` with the submission lock held).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// Copies the snapshots [`Shadow::writing`] noted, once the submission's
/// refreshes are done and before its lists go to the card.
pub(crate) fn take_snapshots() {
    let _profiled = pegasus_tracy::zone!("snapshots of ranges shaders may write");
    let noted = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(PoisonError::into_inner));
    if noted.is_empty() {
        return;
    }
    tally(&RACE[6], noted.len() as u64);
    #[cfg(feature = "diagnostics")]
    let _clock = {
        tally(&SNAP_STATS[8], 1);
        Stopwatch::start(9)
    };
    wide(copy_jobs(noted));
}

/// The counts of [`GAPS`], reset.
#[cfg(feature = "diagnostics")]
pub(crate) fn gap_counts() -> [u64; 2] {
    drain(&GAPS)
}

/// The counts of [`SNAP_STATS`], reset.
#[cfg(feature = "diagnostics")]
pub(crate) fn snap_counts() -> [u64; 13] {
    drain(&SNAP_STATS)
}

/// The counts of [`MERGED`], reset.
pub(crate) fn merge_counts() -> [u64; 3] {
    drain(&MERGED)
}

/// Diagnostics: adds the microseconds it lived to slot `slot` of
/// [`SNAP_STATS`] when it is dropped.
#[cfg(feature = "diagnostics")]
pub(super) struct Stopwatch {
    slot: usize,
    since: std::time::Instant,
}

#[cfg(feature = "diagnostics")]
impl Stopwatch {
    pub(super) fn start(slot: usize) -> Stopwatch {
        Stopwatch {
            slot,
            since: std::time::Instant::now(),
        }
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Stopwatch {
    fn drop(&mut self) {
        tally(
            &SNAP_STATS[self.slot],
            self.since.elapsed().as_micros() as u64,
        );
    }
}

/// Locks `lock`, poisoned or not. When it was busy, diagnostics builds add
/// the time spent waiting to slot `slot` of [`SNAP_STATS`].
pub(super) fn locked<T>(lock: &Mutex<T>, slot: usize) -> MutexGuard<'_, T> {
    match lock.try_lock() {
        Ok(free) => return free,
        Err(TryLockError::Poisoned(spoiled)) => return spoiled.into_inner(),
        Err(TryLockError::WouldBlock) => {}
    }
    #[cfg(feature = "diagnostics")]
    let _waiting = Stopwatch::start(slot);
    #[cfg(not(feature = "diagnostics"))]
    let _: usize = slot;
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

/// For each `(copy, address, end)` of `work`, a copy in the PC's memory and
/// a declared range its shaders may have written, not merged yet: the
/// 64 KiB pieces of the range that differ from the snapshot, in the form
/// [`Shadow::copy_back_with`] takes. A copy without a snapshot counts as a
/// race and yields no pieces.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let _profiled = pegasus_tracy::zone!("what shaders wrote: find changed pieces");
    let scans = work
        .iter()
        .map(|(copy, from, to)| copy.scan_for(*from, *to))
        .collect();
    find_pieces(scans)
}

impl Shadow {
    /// What [`find_pieces`] needs to compare `[from, to)` of this copy with
    /// its snapshot: the copy's bytes, the snapshot's, the title start and
    /// the range as offsets. All zero when there is no snapshot.
    fn scan_for(&self, from: usize, to: usize) -> super::spread::Scan {
        let (lo, hi) = self.inside(from, to.saturating_sub(from));
        if self.bar_mapped {
            mapped_read(1, hi.saturating_sub(lo));
        }
        // The snapshot stays allocated until the range is done with
        // (`copy_back_done`), which comes after this search.
        let snapshot = self
            .before
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|kept| kept.as_ptr() as usize);
        let Some(at) = snapshot else {
            if lo < hi {
                let number = self.id;
                race(4, move || {
                    format!("copy {number}: compare of {from:#x}..{to:#x} found no snapshot")
                });
            }
            return (0, 0, 0, 0, 0);
        };
        (self.data as usize, at, self.start as usize, lo, hi)
    }
}

/// The frame-rate line's account of where the CPU searches for shader
/// writes, per frame. A title buffer's copy can move to the card's memory,
/// where the card searches ([`CARD_LEAST`]); windows outside buffers cannot
/// as the code stands.
///
/// [`CARD_LEAST`]: super::CARD_LEAST
pub(crate) fn back_line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let [stores, runs, spread, stored] = STORED
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
        if stores > 0.0 {
            let (stored_kb, spread_kb) = (stored / 1024.0, spread / 1024.0);
            tracing::debug!(
                "what the card changed, stored into title memory per frame: {stores:.1} stores of {runs:.1} runs, \
                 {stored_kb:.1} KB stored of {spread_kb:.1} KB from each store's first run to its last"
            );
        }
    }
    let per_frame = drain(&BACK_CLASS).map(|v| v as f64 / frames);
    if per_frame.iter().all(|&v| v == 0.0) {
        return;
    }
    let mib = |bytes: f64| bytes / 1_048_576.0;
    let [
        snap_windows,
        snap_buffers,
        cmp_windows,
        cmp_buffers,
        cmp_big,
        ranges_windows,
        ranges_buffers,
    ] = per_frame;
    let (cmp_windows, snap_windows, cmp_buffers) =
        (mib(cmp_windows), mib(snap_windows), mib(cmp_buffers));
    let (snap_buffers, cmp_big) = (mib(snap_buffers), mib(cmp_big));
    tracing::debug!(
        "shader writes looked for on the CPU per frame: {cmp_windows:.1} MB compared in {ranges_windows:.0} ranges of \
         windows outside buffers ({snap_windows:.1} MB snapshotted), {cmp_buffers:.1} MB in {ranges_buffers:.0} ranges \
         of title buffers' copies ({snap_buffers:.1} MB snapshotted), of them {cmp_big:.1} MB in copies of 1 MiB or \
         more (the card would look there)"
    );
}
