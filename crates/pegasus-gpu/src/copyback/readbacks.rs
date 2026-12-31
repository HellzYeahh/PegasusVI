//! Readback objects.
//!
//! These are the guest buffers the title makes for the GPU to fill and the
//! CPU to read a few frames later: GPU kind with the readback bit set
//! (`(mem_flags >> 3) & 2`) plus an unordered-access bind, in the coherent
//! or the write-combined heap. `gbuf_readback_create` (0x141D40F90) builds
//! rings of them. Shaders and copies write a ring slot, the title stamps
//! the slot with the frame at record time (`gbuf_readback_mark_written`, no
//! fence) and reads it two or three frames on with `gbuf_readback_try_lock`,
//! which is a `tex_lock` in read mode [V].
//!
//! `crate::wcheap::registering` hands each one to the card for its whole
//! life: there is exactly one card buffer for it, and title memory is never
//! used to refresh, query, snapshot or compare that buffer. What flows the
//! other way is driven by the lists: every byte range a list says it wrote
//! is copied into a staging buffer right after the submission ([`copies`],
//! recorded by `super::copy_list_behind`), and once the submission has finished
//! those bytes are written to the guest address as the layer's own write
//! ([`land`]). A read lock never waits; it sees whatever landed last and is
//! only counted ([`locked`]).
//!
//! One kind is also written by the CPU: the vfx triangle collection
//! (`pass_vfx_triangle_collection_create_q`, 2000 entries of 4 bytes, GPU
//! kind 3). `sub_141F79B60` fills it while holding the read lock and
//! `sub_1401DB890` releases the lock; the next GPU use reads those entries
//! [V]. So when any lock on an object is about to close, the guest bytes
//! are hashed and checked against what the layer last put there (a landing
//! or an upload); a mismatch is a CPU write and the whole object is sent up
//! before the next submission ([`closing`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{self, AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::tally::Tally;
use crate::{host::Host, host::HostList, shadow::Shadow, shadow::joined};

#[cfg(test)]
mod pins;
#[cfg(test)]
mod tests;

/// A 32-byte BLAKE3 digest of guest bytes.
type Digest = [u8; 32];

fn locked_or_poisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// ----- What the layer last left in guest memory -----

/// The digest of the guest bytes as the layer last left them, guarded by a
/// sequence count in the style of a seqlock: odd while a landing is writing
/// the guest bytes, advanced by every landing and every upload. A reader
/// hashes the guest bytes between two looks at the count and trusts the
/// comparison only if the count stayed the same and even.
struct Witness {
    turn: AtomicU64,
    digest: Mutex<Option<Digest>>,
}

/// What [`Witness::judge`] concluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
enum Verdict {
    /// A landing or upload overlapped the look, or the guest bytes could
    /// not be read.
    Unsure,
    /// The guest bytes hash to the stored digest; the turn they were seen at.
    Same(Digest, u64),
    /// The guest bytes hash to something else, or no digest was stored
    /// (`known` false), at an undisturbed turn.
    Changed { now: Digest, turn: u64, known: bool },
}

impl Witness {
    fn new() -> Witness {
        Witness {
            turn: AtomicU64::new(0),
            digest: Mutex::new(None),
        }
    }

    /// The digest at creation; the turn is not moved.
    fn seed(&self, digest: Option<Digest>) {
        *locked_or_poisoned(&self.digest) = digest;
    }

    /// A landing starts writing the guest bytes: the turn goes odd.
    fn landing_begins(&self) {
        self.turn.fetch_add(1, AcqRel);
        atomic::fence(Release);
    }

    /// A landing finished: its digest is stored and the turn goes even,
    /// both under the digest lock so a reader cannot pair bytes from before
    /// the landing with the digest from after it.
    fn landing_ends(&self, digest: Option<Digest>) {
        let mut stored = locked_or_poisoned(&self.digest);
        *stored = digest;
        self.turn.fetch_add(1, Release);
    }

    /// The guest bytes went up to the card: their digest is stored and the
    /// turn moves on by a whole step (two), under the digest lock.
    fn uploaded(&self, digest: Digest) {
        let mut stored = locked_or_poisoned(&self.digest);
        *stored = Some(digest);
        self.turn.fetch_add(2, Release);
    }

    /// Hashes the guest bytes with `look` and compares them with the stored
    /// digest, if no landing or upload ran across the look and the lookup.
    fn judge(&self, look: impl FnOnce() -> Option<Digest>) -> Verdict {
        let before = self.turn.load(Acquire);
        if before & 1 == 1 {
            return Verdict::Unsure;
        }
        let Some(seen) = look() else {
            return Verdict::Unsure;
        };
        atomic::fence(Acquire);
        let stored = locked_or_poisoned(&self.digest);
        if before != self.turn.load(Acquire) {
            return Verdict::Unsure;
        }
        match *stored {
            Some(kept) if kept == seen => Verdict::Same(seen, before),
            other => Verdict::Changed {
                now: seen,
                turn: before,
                known: other.is_some(),
            },
        }
    }
}

// ----- Copies sent and landed -----

/// The copies of one object between the card and the guest address.
struct Trips {
    /// Frame each copy still running was sent in, oldest at the front.
    flying: Mutex<VecDeque<u64>>,
    /// One more than the send frame of the newest copy that landed; zero
    /// until one lands.
    landed_after: AtomicU64,
    /// Copies sent so far (compare-only copies excluded).
    sends: AtomicU64,
}

impl Trips {
    fn new() -> Trips {
        Trips {
            flying: Mutex::default(),
            landed_after: AtomicU64::new(0),
            sends: AtomicU64::new(0),
        }
    }

    fn oldest_flying(&self) -> Option<u64> {
        locked_or_poisoned(&self.flying).front().copied()
    }

    fn any_flying(&self) -> bool {
        !locked_or_poisoned(&self.flying).is_empty()
    }
}

/// A compare that only checks the card (diagnostics): the guest digest at
/// a read lock, with the stamp's turn and the sent count at that moment.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sample {
    digest: Digest,
    turn: u64,
    sends_then: u64,
}

/// Per-object diagnostics state.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Probe {
    /// The coherent heap (else write-combined).
    in_coherent_heap: bool,
    /// The object's card buffer, once `crate::shadow` made it.
    card: Mutex<std::sync::Weak<Shadow>>,
    landed_count: AtomicU64,
    /// Read locks by [`Sighting::per_object_slot`].
    reads: [AtomicU64; FOUND_KINDS],
    /// CPU writes caught at a lock's close.
    cpu_writes_seen: AtomicU64,
    /// A compare asked for at a read with nothing flying, not yet sent.
    wanted: Mutex<Option<Sample>>,
    /// One more than the frame of the last read that asked for a compare.
    asked_in: AtomicU64,
    /// One more than the frame of the last read judged.
    judged_in: AtomicU64,
    /// A difference was already logged for this object.
    told: AtomicBool,
}

/// One readback object, from its creation to its release.
pub(crate) struct TrackedReadback {
    /// Its first guest byte and its size in bytes.
    pub(crate) base: usize,
    pub(crate) size: usize,
    /// Cleared on release. A landing holds this lock while it writes the
    /// guest bytes, so a release cannot slip in under it.
    live: Mutex<bool>,
    left: Witness,
    trips: Trips,
    /// Staging buffers in the readback heap, each with the number of the
    /// last submission that copies into it.
    staging: Mutex<Vec<(ID3D12Resource, u64)>>,
    #[cfg(feature = "diagnostics")]
    probe: Probe,
}

impl TrackedReadback {
    fn new(base: usize, size: usize, coherent: bool) -> TrackedReadback {
        #[cfg(not(feature = "diagnostics"))]
        let _ = coherent;
        TrackedReadback {
            base,
            size,
            live: Mutex::new(true),
            left: Witness::new(),
            trips: Trips::new(),
            staging: Mutex::default(),
            #[cfg(feature = "diagnostics")]
            probe: Probe {
                in_coherent_heap: coherent,
                ..Probe::default()
            },
        }
    }

    fn live(&self) -> MutexGuard<'_, bool> {
        locked_or_poisoned(&self.live)
    }

    /// `crate::shadow` made the object's card buffer `shadow`.
    pub(crate) fn copy_made(&self, card: &Arc<Shadow>) {
        #[cfg(feature = "diagnostics")]
        {
            *locked_or_poisoned(&self.probe.card) = Arc::downgrade(card);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = card;
    }

    /// A staging buffer of the object's size that no unfinished submission
    /// copies into, now marked as used by submission `submission`. Up to
    /// four are kept for reuse; past that a fresh one is handed out alone.
    fn staging_for(&self, host: &Host, submission: u64) -> Option<ID3D12Resource> {
        const KEEP_AT_MOST: usize = 4;
        let done_through = crate::host::finished_through();
        let mut pool = locked_or_poisoned(&self.staging);
        if let Some(slot) = pool.iter_mut().find(|slot| slot.1 <= done_through) {
            slot.1 = submission;
            return Some(slot.0.clone());
        }
        let fresh = host.read_back_buffer(crate::hostmem::HostPool::ReadBack, self.size as u64)?;
        let (at, bytes) = (self.base, self.size);
        crate::host::name(&fresh, || {
            format!("readback object {at:#x}+{bytes:#x}, copied back")
        });
        TALLY.bump(STAGING_MADE);
        TALLY.bump_by(STAGING_BYTES, bytes as u64);
        if pool.len() < KEEP_AT_MOST {
            pool.push((fresh.clone(), submission));
        }
        Some(fresh)
    }
}

// ----- Where the objects are filed -----

/// Live objects keyed by start address; they never overlap.
static BY_START: RwLock<BTreeMap<usize, Arc<TrackedReadback>>> = RwLock::new(BTreeMap::new());
/// Set once the first object exists, so the title's locks pay a single
/// relaxed load until then.
static EVER_MADE: AtomicBool = AtomicBool::new(false);

fn by_start() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<TrackedReadback>>> {
    BY_START.read().unwrap_or_else(|e| e.into_inner())
}

fn by_start_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<TrackedReadback>>> {
    BY_START.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Counters -----

/// Objects made, by heap (+0 write-combined, +1 coherent), and their bytes.
const OBJECTS_MADE: usize = 0;
const OBJECT_BYTES: usize = 2;
const OBJECTS_RELEASED: usize = 4;
/// Objects dropped because a newer creation covered their bytes.
const OBJECTS_COVERED: usize = 5;
const SUBMISSIONS_WRITING: usize = 6;
const TRIPS_SENT: usize = 7;
const TRIP_BYTES: usize = 8;
const TRIPS_NO_STAGING: usize = 9;
const TRIPS_UNRECORDED: usize = 10;
const STAGING_MADE: usize = 11;
const STAGING_BYTES: usize = 12;
const LANDINGS: usize = 13;
const LANDING_BYTES: usize = 14;
const WAIT_FRAMES: usize = 15;
const WAIT_MOST: usize = 16;
const LANDED_DEAD: usize = 17;
const LANDED_UNMAPPED: usize = 18;
/// Read locks by what they found (see [`Sighting`]): +0 everything landed;
/// +1..+3 an older landing while a newer copy flies, by its age (1, 2, 3+
/// frames); +4 a copy flying and nothing landed; +5 nothing ever sent.
const READ_FRESH: usize = 19;
const READ_OLDER: usize = 20;
const READ_PENDING: usize = 23;
const READ_UNWRITTEN: usize = 24;
const LOCKS_FOR_WRITE: usize = 25;
/// Lock closes: all; guest bytes as left; a CPU write (and its bytes; of
/// those with a copy flying; of those before the card buffer existed);
/// not judged (busy or unreadable).
const LOCK_CLOSES: usize = 26;
const CLOSE_SAME: usize = 27;
const CLOSE_CPU_WRITE: usize = 28;
const CLOSE_CPU_BYTES: usize = 29;
const CLOSE_CPU_FLYING: usize = 30;
const CLOSE_CPU_NO_CARD: usize = 31;
const CLOSE_BUSY: usize = 32;
/// The diagnostics check.
#[cfg(feature = "diagnostics")]
const PROBE_READS: usize = 33;
#[cfg(feature = "diagnostics")]
const PROBE_SAME: usize = 34;
#[cfg(feature = "diagnostics")]
const PROBE_CHANGED: usize = 35;
#[cfg(feature = "diagnostics")]
const PROBE_UNHASHED: usize = 36;
#[cfg(feature = "diagnostics")]
const COMPARES_SENT: usize = 37;
#[cfg(feature = "diagnostics")]
const COMPARES_SAME: usize = 38;
#[cfg(feature = "diagnostics")]
const COMPARES_DIFFERENT: usize = 39;
#[cfg(feature = "diagnostics")]
const COMPARES_SKIPPED: usize = 40;
const CELLS: usize = 41;

static TALLY: Tally<CELLS> = Tally::new();

/// Some object holds a compare that is waiting for the next submission.
#[cfg(feature = "diagnostics")]
static COMPARE_WANTED: AtomicBool = AtomicBool::new(false);

// ----- Life -----

/// The title created `[base, base + size)` as a readback object and
/// `crate::wcheap::registering` gave it to the card. An object still filed
/// over any of those bytes (its release missed) is dropped and counted.
pub(crate) fn created(base: usize, size: usize, coherent: bool) {
    let object = Arc::new(TrackedReadback::new(base, size, coherent));
    // Start from the bytes the creation left, so that a lock closed before
    // the card buffer exists (the title forces such reads) compares against
    // them instead of looking like a CPU write.
    object.left.seed(guest_digest(&object));
    let end = base + size;
    let mut filed = by_start_mut();
    let covered: Vec<usize> = filed
        .range(..end)
        .rev()
        .map_while(|(&other, existing)| (other + existing.size > base).then_some(other))
        .collect();
    for other in covered {
        if let Some(gone) = filed.remove(&other) {
            *gone.live() = false;
            TALLY.bump(OBJECTS_COVERED);
        }
    }
    filed.insert(base, object);
    EVER_MADE.store(true, Release);
    drop(filed);
    crate::native_book::register_readback(base as u64, size as u64, "copyback::readbacks::created");
    let heap = usize::from(coherent);
    TALLY.bump(OBJECTS_MADE + heap);
    TALLY.bump_by(OBJECT_BYTES + heap, size as u64);
    let heap_name = if coherent {
        "coherent"
    } else {
        "write-combined"
    };
    tracing::debug!(
        start = format_args!("{base:#x}"),
        len = size,
        heap = heap_name,
        "copyback: readback object owned by the GPU; its writers' results are copied back after them"
    );
}

/// The object whose first byte is `base`.
pub(crate) fn at(base: usize) -> Option<Arc<TrackedReadback>> {
    if !EVER_MADE.load(Acquire) {
        return None;
    }
    by_start().get(&base).cloned()
}

/// The object that is exactly `[base, base + size)`.
pub(crate) fn of(base: usize, size: usize) -> Option<Arc<TrackedReadback>> {
    at(base).filter(|object| object.size == size)
}

/// The title released the object at `base`, or its creation failed. It is
/// unfiled and marked dead, so copies still in flight will not land.
/// Returns whether there was one.
pub(crate) fn released(base: usize) -> bool {
    if !EVER_MADE.load(Acquire) {
        return false;
    }
    let mut filed = by_start_mut();
    match filed.remove(&base) {
        Some(object) => {
            *object.live() = false;
            drop(filed);
            crate::native_book::retire_by_va_current(base as u64);
            TALLY.bump(OBJECTS_RELEASED);
            true
        }
        None => false,
    }
}

// ----- Ranges the lists wrote -----

/// Address ranges one list declared written in one card buffer
/// (`HostList::note_readback`).
#[derive(Clone)]
pub(crate) struct WrittenRanges {
    pub(crate) shadow: Arc<Shadow>,
    /// Half-open, sorted, non-empty and pairwise apart: overlapping or
    /// touching ranges are merged on insert.
    pub(crate) spans: Vec<(usize, usize)>,
}

impl WrittenRanges {
    /// Adds `[new_lo, new_hi)`, merging it with every range it overlaps or
    /// touches.
    pub(crate) fn insert(&mut self, new_lo: usize, new_hi: usize) {
        join_range(&mut self.spans, new_lo, new_hi);
    }
}

/// Adds `[new_lo, new_hi)` to `ranges` (sorted, apart), merging it with
/// every range it overlaps or touches.
///
/// Both ends are found by a search over the whole list. An inverted range
/// (`new_lo > new_hi`) can make the second end fall before the first: that
/// panics, after the first range met has been overwritten when it exists, as
/// it always has; callers never pass one.
fn join_range(ranges: &mut Vec<(usize, usize)>, new_lo: usize, new_hi: usize) {
    // Everything before `lo` ends strictly left of the new range; everything
    // from `past` on begins strictly right of it.
    let lo = ranges.partition_point(|range| range.1 < new_lo);
    let past = ranges.partition_point(|range| range.0 <= new_hi);
    if lo == past {
        ranges.insert(lo, (new_lo, new_hi));
        return;
    }
    let widest_end = new_hi.max(ranges[past - 1].1);
    ranges[lo] = (new_lo.min(ranges[lo].0), widest_end);
    ranges.drain(lo + 1..past);
}

/// What one object has copied from its card buffer into a staging buffer
/// right after the work that wrote it.
pub(super) struct Outbound {
    whose: Arc<TrackedReadback>,
    /// Keeps the card buffer alive until the copy has run.
    card: Arc<Shadow>,
    landing_pad: ID3D12Resource,
    /// Offsets into the object, sorted and merged.
    spans: Vec<(usize, usize)>,
    /// Set for a compare-only copy (diagnostics).
    #[cfg(feature = "diagnostics")]
    sample: Option<Sample>,
}

impl Outbound {
    fn byte_count(&self) -> u64 {
        self.spans.iter().map(|span| (span.1 - span.0) as u64).sum()
    }

    fn compare_only(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        return self.sample.is_some();
        #[cfg(not(feature = "diagnostics"))]
        false
    }
}

/// A recorded [`Outbound`] waiting for its submission to finish.
pub(crate) struct Back {
    trip: Outbound,
    /// Frame the submission was sent in.
    send_frame: u64,
}

/// Turns address ranges into offsets inside `object`, clipped to it, and
/// drops what falls outside.
fn clip_to(object: &TrackedReadback, ranges: &mut Vec<(usize, usize)>) {
    ranges.retain_mut(|range| {
        let lo = range.0.saturating_sub(object.base);
        let hi = range.1.saturating_sub(object.base).min(object.size);
        *range = (lo, hi);
        lo < hi
    });
}

/// The copies to record behind submission `submission` of `runs`: for each
/// readback object any of the runs' lists declared written, its ranges
/// merged across lists and one staging buffer. With diagnostics, also the
/// compare-only copies asked for at reads of objects this submission does
/// not write.
pub(super) fn copies(host: &Host, runs: &[&HostList], submission: u64) -> Vec<Outbound> {
    if !EVER_MADE.load(Acquire) {
        return Vec::new();
    }
    // Object, the first card buffer seen for it, and its ranges.
    let mut per_object: Vec<(Arc<TrackedReadback>, Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    for list in runs {
        for WrittenRanges {
            shadow,
            spans: mut ranges,
        } in list.readback_writes()
        {
            let Some(object) = shadow.readback().cloned() else {
                continue;
            };
            clip_to(&object, &mut ranges);
            if ranges.is_empty() {
                continue;
            }
            if let Some(entry) = per_object
                .iter_mut()
                .find(|entry| Arc::ptr_eq(&entry.0, &object))
            {
                entry.2.append(&mut ranges);
            } else {
                per_object.push((object, shadow, ranges));
            }
        }
    }
    if !per_object.is_empty() {
        TALLY.bump(SUBMISSIONS_WRITING);
    }
    let mut outbound = Vec::with_capacity(per_object.len());
    for (object, card, ranges) in per_object {
        if !*object.live() {
            continue;
        }
        match object.staging_for(host, submission) {
            Some(landing_pad) => outbound.push(Outbound {
                whose: object,
                card,
                landing_pad,
                spans: joined(ranges),
                #[cfg(feature = "diagnostics")]
                sample: None,
            }),
            None => TALLY.bump(TRIPS_NO_STAGING),
        }
    }
    #[cfg(feature = "diagnostics")]
    if COMPARE_WANTED.swap(false, Relaxed) {
        add_compares(host, submission, &mut outbound);
    }
    outbound
}

/// Adds a whole-object compare-only copy for every object holding a
/// request, unless the submission already copies it or its card buffer is
/// gone. The request is used up either way.
#[cfg(feature = "diagnostics")]
fn add_compares(host: &Host, submission: u64, outbound: &mut Vec<Outbound>) {
    let everyone: Vec<Arc<TrackedReadback>> = by_start().values().cloned().collect();
    for object in everyone {
        let Some(sample) = locked_or_poisoned(&object.probe.wanted).take() else {
            continue;
        };
        let card = locked_or_poisoned(&object.probe.card).upgrade();
        let already = outbound
            .iter()
            .any(|trip| Arc::ptr_eq(&trip.whose, &object));
        let Some(card) = card.filter(|_| !already) else {
            TALLY.bump(COMPARES_SKIPPED);
            continue;
        };
        let Some(landing_pad) = object.staging_for(host, submission) else {
            TALLY.bump(COMPARES_SKIPPED);
            continue;
        };
        let whole = vec![(0, object.size)];
        outbound.push(Outbound {
            whose: object,
            card,
            landing_pad,
            spans: whole,
            sample: Some(sample),
        });
    }
}

/// Enhanced global barrier synchronizing prior UAV/copy writes before
/// readback staging copies; translated to compute-queue-legal stages when
/// `compute` is true.
fn readback_barrier(compute: bool) -> crate::barriers::GlobalBarrier {
    let raw = crate::barriers::GlobalBarrier::from_parts(
        [
            crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_COPY,
            crate::barriers::SYNC_COPY,
        ],
        [
            crate::barriers::ACCESS_UNORDERED_ACCESS | crate::barriers::ACCESS_COPY_DEST,
            crate::barriers::ACCESS_COPY_SOURCE,
        ],
    );
    if compute { raw.for_compute() } else { raw }
}

/// Records `outbound` on `list`, after an enhanced global barrier so the
/// shaders' and copies' writes are visible to the staging copy (falling back
/// to a legacy UAV barrier only when `ID3D12GraphicsCommandList7` is
/// unavailable).
pub(super) fn record(list: &ID3D12GraphicsCommandList, outbound: &[Outbound], compute: bool) {
    if outbound.is_empty() {
        return;
    }
    if let Ok(v7) = list.cast::<ID3D12GraphicsCommandList7>() {
        let barrier = readback_barrier(compute);
        crate::barriers::record_all_raw(&v7, &[barrier], &[], &[]);
    } else {
        let every_uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // SAFETY: `list` is open; legacy fallback when `ID3D12GraphicsCommandList7` is unavailable.
        unsafe {
            list.ResourceBarrier(&[every_uav]);
        }
    }
    // SAFETY: `list` is open. Every card and staging buffer is kept alive by
    // its `Outbound`, and every span lies inside both: the staging buffer is
    // the object's size and the card buffer is at least that.
    unsafe {
        for trip in outbound {
            for &(lo, hi) in &trip.spans {
                let (offset, bytes) = (lo as u64, (hi - lo) as u64);
                list.CopyBufferRegion(&trip.landing_pad, offset, &trip.card.buffer, offset, bytes);
            }
        }
    }
}

/// The list meant to carry `outbound` could not be recorded.
pub(super) fn not_recorded(outbound: &[Outbound]) {
    TALLY.bump_by(TRIPS_UNRECORDED, outbound.len() as u64);
}

/// `outbound` was recorded behind the submission that `last` closes, sent
/// in frame `frame`; it lands when that submission finishes ([`land`]).
pub(super) fn recorded(last: &HostList, outbound: Vec<Outbound>, frame: u64) {
    if outbound.is_empty() {
        return;
    }
    let mut waiting = Vec::with_capacity(outbound.len());
    for trip in outbound {
        if trip.compare_only() {
            #[cfg(feature = "diagnostics")]
            TALLY.bump(COMPARES_SENT);
        } else {
            TALLY.bump(TRIPS_SENT);
            TALLY.bump_by(TRIP_BYTES, trip.byte_count());
            trip.whose.trips.sends.fetch_add(1, Relaxed);
            locked_or_poisoned(&trip.whose.trips.flying).push_back(frame);
        }
        waiting.push(Back {
            trip,
            send_frame: frame,
        });
    }
    last.defer_readback_backs(waiting);
}

thread_local! {
    static DIGEST_COPY: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The digest of the object's guest bytes now, or `None` if they cannot be
/// read. Hashes through a per-thread buffer so nothing is allocated per call
/// once it has grown.
fn guest_digest(object: &TrackedReadback) -> Option<Digest> {
    DIGEST_COPY.with_borrow_mut(|bytes| {
        bytes.resize(object.size, 0);
        crate::host::read_title(object.base as *const u8, bytes)
            .then(|| *blake3::hash(bytes).as_bytes())
    })
}

/// The submission behind `arrived` finished: each copy's bytes are written
/// at the guest address, as the layer's own write.
pub(crate) fn land(arrived: Vec<Back>) {
    let _span = pegasus_tracy::zone!("copies back: readback objects land");
    let this_frame = crate::frame::frame_index();
    for Back { trip, send_frame } in arrived {
        #[cfg(feature = "diagnostics")]
        if let Some(sample) = trip.sample {
            compare_card(&trip, sample);
            continue;
        }
        let object = &trip.whose;
        locked_or_poisoned(&object.trips.flying).pop_front();
        let waited = this_frame.saturating_sub(send_frame);
        TALLY.bump_by(WAIT_FRAMES, waited);
        TALLY.keep_most(WAIT_MOST, waited);
        // Held to the end of this landing, digest included.
        let live = object.live();
        if !*live {
            TALLY.bump(LANDED_DEAD);
            continue;
        }
        let spans = &trip.spans;
        let read_range = D3D12_RANGE {
            Begin: spans[0].0,
            End: spans[spans.len() - 1].1,
        };
        let mut mapped = std::ptr::null_mut();
        // SAFETY: our staging buffer, written by a submission that has
        // finished; the range lies inside it.
        let map_failed = unsafe {
            trip.landing_pad
                .Map(0, Some(&read_range), Some(&mut mapped))
        }
        .is_err();
        if map_failed || mapped.is_null() {
            TALLY.bump(LANDED_UNMAPPED);
            warn_first_time!(
                "a readback object's read-back buffer could not be mapped: not written"
            );
            continue;
        }
        object.left.landing_begins();
        for &(lo, hi) in spans {
            let guest = object.base + lo;
            let bytes = hi - lo;
            crate::watch::our_write(guest, bytes, || {
                // SAFETY: the span lies inside the mapped range and the card
                // copied it there.
                let from = unsafe { mapped.cast::<u8>().add(lo) };
                crate::host::write_mapped(guest as *mut u8, from, bytes);
            });
        }
        // SAFETY: mapped above; the CPU wrote nothing to it.
        unsafe { trip.landing_pad.Unmap(0, Some(&D3D12_RANGE::default())) };
        // What a lock's close and the check compare the guest bytes with.
        object.left.landing_ends(guest_digest(object));
        object.trips.landed_after.store(send_frame + 1, Relaxed);
        #[cfg(feature = "diagnostics")]
        object.probe.landed_count.fetch_add(1, Relaxed);
        TALLY.bump(LANDINGS);
        TALLY.bump_by(LANDING_BYTES, trip.byte_count());
        drop(live);
    }
}

/// `bytes`, the object's guest bytes, were uploaded to its card buffer by
/// `crate::shadow`: that is now what the layer left there.
pub(crate) fn sent_up(object: &TrackedReadback, bytes: &[u8]) {
    object.left.uploaded(*blake3::hash(bytes).as_bytes());
}

// ----- Locks the title takes on an object -----

/// The state of an object's copies at a read lock.
#[derive(Clone, Copy)]
enum Sighting {
    /// Every copy sent has landed.
    Fresh,
    /// A newer copy is flying; the last landing was sent this many frames
    /// ago (1 to 3, more counted as 3).
    Older(u64),
    /// A copy is flying and nothing has landed yet.
    Pending,
    /// No copy was ever sent.
    Unwritten,
}

/// How many kinds of [`Sighting`] there are.
#[cfg(feature = "diagnostics")]
const FOUND_KINDS: usize = 4;

impl Sighting {
    fn of(landed_after: u64, oldest_flying: Option<u64>, now: u64) -> Sighting {
        match (landed_after, oldest_flying.is_some()) {
            (0, false) => Sighting::Unwritten,
            (0, true) => Sighting::Pending,
            (after, true) => Sighting::Older(now.saturating_sub(after - 1).clamp(1, 3)),
            (_, false) => Sighting::Fresh,
        }
    }

    fn cell(self) -> usize {
        match self {
            Sighting::Fresh => READ_FRESH,
            Sighting::Older(age) => READ_OLDER + age as usize - 1,
            Sighting::Pending => READ_PENDING,
            Sighting::Unwritten => READ_UNWRITTEN,
        }
    }

    /// The per-object read count it goes to (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn per_object_slot(self) -> usize {
        match self {
            Sighting::Fresh => 0,
            Sighting::Older(_) => 1,
            Sighting::Pending => 2,
            Sighting::Unwritten => 3,
        }
    }
}

/// `tex_lock` succeeded on `object`; `for_reading` is mode 1, as
/// `gbuf_readback_try_lock` sets it. A read sees the guest bytes as they
/// stand (the newest landing) and is counted by that; nothing waits.
pub(crate) fn locked(object: &TrackedReadback, for_reading: bool) {
    if !for_reading {
        TALLY.bump(LOCKS_FOR_WRITE);
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| {
            tracing::debug!(
                start = format_args!("{:#x}", object.base),
                len = object.size,
                "copyback: writable lock on a readback object; its close uploads the CPU's bytes (logged once, counted)"
            );
        });
        return;
    }
    let oldest_flying = object.trips.oldest_flying();
    let landed_after = object.trips.landed_after.load(Relaxed);
    let this_frame = crate::frame::frame_index();
    let seen = Sighting::of(landed_after, oldest_flying, this_frame);
    TALLY.bump(seen.cell());
    #[cfg(feature = "diagnostics")]
    {
        object.probe.reads[seen.per_object_slot()].fetch_add(1, Relaxed);
        probe_read(object, oldest_flying.is_none(), this_frame);
    }
}

/// `tex_unlock` is about to run on a lock of `object`. Guest bytes that
/// no longer match what the layer last left are a CPU write; the whole
/// object goes up to the card before the next submission.
pub(crate) fn closing(object: &TrackedReadback) {
    TALLY.bump(LOCK_CLOSES);
    match object.left.judge(|| guest_digest(object)) {
        Verdict::Unsure => TALLY.bump(CLOSE_BUSY),
        Verdict::Same(..) => TALLY.bump(CLOSE_SAME),
        Verdict::Changed { .. } => {
            TALLY.bump(CLOSE_CPU_WRITE);
            TALLY.bump_by(CLOSE_CPU_BYTES, object.size as u64);
            #[cfg(feature = "diagnostics")]
            object.probe.cpu_writes_seen.fetch_add(1, Relaxed);
            if object.trips.any_flying() {
                TALLY.bump(CLOSE_CPU_FLYING);
            }
            // This asks `crate::shadow` for the upload.
            if !crate::shadow::readback_written(object.base as u64) {
                TALLY.bump(CLOSE_CPU_NO_CARD);
            }
        }
    }
}

// ----- Checking guest and card bytes (diagnostics) -----

/// At a read lock, at most once a frame per object: are the guest bytes
/// what the layer last left? And, no more than every eight frames and only
/// with nothing flying, ask for a compare-only copy behind the next
/// submission to check the card's bytes against these guest bytes.
#[cfg(feature = "diagnostics")]
fn probe_read(object: &TrackedReadback, nothing_flying: bool, this_frame: u64) {
    /// How the guest bytes compared with what the layer last left.
    enum Against {
        Equal,
        Different,
        NoDigest,
    }
    const COMPARE_EVERY: u64 = 8;
    let probe = &object.probe;
    let stamp = this_frame + 1;
    if probe.judged_in.swap(stamp, Relaxed) == stamp {
        return;
    }
    TALLY.bump(PROBE_READS);
    let (seen, turn, against) = match object.left.judge(|| guest_digest(object)) {
        Verdict::Unsure => {
            TALLY.bump(PROBE_UNHASHED);
            return;
        }
        Verdict::Same(digest, turn) => (digest, turn, Against::Equal),
        Verdict::Changed {
            now: digest,
            turn,
            known: true,
        } => (digest, turn, Against::Different),
        Verdict::Changed {
            now: digest,
            turn,
            known: false,
        } => (digest, turn, Against::NoDigest),
    };
    let last_ask = probe.asked_in.load(Relaxed);
    let due = last_ask == 0 || stamp >= last_ask + COMPARE_EVERY;
    if nothing_flying && due {
        probe.asked_in.store(stamp, Relaxed);
        let sends_then = object.trips.sends.load(Relaxed);
        *locked_or_poisoned(&probe.wanted) = Some(Sample {
            digest: seen,
            turn,
            sends_then,
        });
        COMPARE_WANTED.store(true, Relaxed);
    }
    match against {
        Against::NoDigest => TALLY.bump(PROBE_UNHASHED),
        Against::Equal => TALLY.bump(PROBE_SAME),
        Against::Different => {
            TALLY.bump(PROBE_CHANGED);
            if !probe.told.swap(true, Relaxed) {
                tracing::debug!(
                    start = format_args!("{:#x}", object.base),
                    len = object.size,
                    "copyback: at a read lock, title memory of a readback object no longer matches what was last copied back (logged once per object)"
                );
            }
        }
    }
}

/// A compare-only copy has run: the card's bytes against the guest digest
/// taken at the read, if no landing, upload or copy happened since.
#[cfg(feature = "diagnostics")]
fn compare_card(trip: &Outbound, sample: Sample) {
    let object = &trip.whose;
    let untouched = *object.live()
        && object.left.turn.load(Acquire) == sample.turn
        && object.trips.sends.load(Relaxed) == sample.sends_then;
    if !untouched {
        TALLY.bump(COMPARES_SKIPPED);
        return;
    }
    let mut mapped = std::ptr::null_mut();
    let whole = D3D12_RANGE {
        Begin: 0,
        End: object.size,
    };
    // SAFETY: our staging buffer of the object's size, written by a
    // submission that has finished.
    let map_failed = unsafe { trip.landing_pad.Map(0, Some(&whole), Some(&mut mapped)) }.is_err();
    if map_failed || mapped.is_null() {
        TALLY.bump(COMPARES_SKIPPED);
        return;
    }
    // SAFETY: mapped above with `len` readable bytes.
    let card_bytes =
        unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().cast_const(), object.size) };
    let card_digest = *blake3::hash(card_bytes).as_bytes();
    // SAFETY: mapped above; the CPU wrote nothing to it.
    unsafe { trip.landing_pad.Unmap(0, Some(&D3D12_RANGE::default())) };
    if card_digest == sample.digest {
        TALLY.bump(COMPARES_SAME);
        return;
    }
    TALLY.bump(COMPARES_DIFFERENT);
    static TOLD_FOR: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let mut told_for = locked_or_poisoned(&TOLD_FOR);
    if !told_for.contains(&object.base) {
        told_for.push(object.base);
        tracing::warn!(
            start = format_args!("{:#x}", object.base),
            len = object.size,
            "readback object: at a read lock, with no copy back under way, title memory no longer matches \
             the card's bytes (reported once for each object)"
        );
    }
}

// ----- Frame report (diagnostics) -----

/// Totals per heap and size, over the objects alive now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct SizeGroup {
    alive: u64,
    copies_sent: u64,
    arrived: u64,
    reads: [u64; FOUND_KINDS],
    cpu_found: u64,
}

/// Logs this module's lines of the periodic report, `frames_since` being the
/// frames since the last one (called from `super::report`).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames_since: f64) {
    use super::tally::Line;
    let w = TALLY.window();
    let rate = |cell: usize| w.per_frame(cell, frames_since);
    let mb = |cell: usize| w.mb_per_frame(cell, frames_since);
    let total = |cell: usize| w.totals[cell];

    let mut groups: BTreeMap<(bool, usize), SizeGroup> = BTreeMap::new();
    // Objects and bytes now, by heap (0 write-combined, 1 coherent).
    let mut alive_now = [(0u64, 0u64); 2];
    for object in by_start().values() {
        let probe = &object.probe;
        let kind = (probe.in_coherent_heap, object.size);
        let group = groups.entry(kind).or_default();
        group.alive += 1;
        group.copies_sent += object.trips.sends.load(Relaxed);
        group.arrived += probe.landed_count.load(Relaxed);
        for (sum, kind) in group.reads.iter_mut().zip(&probe.reads) {
            *sum += kind.load(Relaxed);
        }
        group.cpu_found += probe.cpu_writes_seen.load(Relaxed);
        let heap = &mut alive_now[usize::from(probe.in_coherent_heap)];
        heap.0 += 1;
        heap.1 += object.size as u64;
    }
    let arrivals = w.grown[LANDINGS] + w.grown[LANDED_DEAD] + w.grown[LANDED_UNMAPPED];
    let mean_wait = if arrivals > 0 {
        w.grown[WAIT_FRAMES] as f64 / arrivals as f64
    } else {
        0.0
    };
    tracing::debug!("{}", Line::new(
        "  copies back of readback objects (the GPU's from their creation, copied back behind the ",
    )
    .say("submissions that write them; never refreshed or asked about): now ")
    .count(alive_now[1].0)
    .say(" in the coherent heap (")
    .real(alive_now[1].1 as f64 / 1e6, 3)
    .say(" MB), ")
    .count(alive_now[0].0)
    .say(" in the write-combined heap (")
    .real(alive_now[0].1 as f64 / 1e6, 3)
    .say(" MB); since the start made ")
    .count(total(OBJECTS_MADE + 1))
    .say(" / ")
    .count(total(OBJECTS_MADE))
    .say(" (")
    .real(total(OBJECT_BYTES + 1) as f64 / 1e6, 2)
    .say(" / ")
    .real(total(OBJECT_BYTES) as f64 / 1e6, 2)
    .say(" MB), released ")
    .count(total(OBJECTS_RELEASED))
    .say(", let go under a creation over them ")
    .count(total(OBJECTS_COVERED))
    .say(" (expected 0). Per frame: submissions writing one ")
    .real(rate(SUBMISSIONS_WRITING), 1)
    .say("; copies ")
    .real(rate(TRIPS_SENT), 1)
    .say(" (")
    .real(mb(TRIP_BYTES), 3)
    .say(" MB); not made: no read-back buffer ")
    .real(rate(TRIPS_NO_STAGING), 2)
    .say(", no list ")
    .real(rate(TRIPS_UNRECORDED), 2)
    .say("; read-back buffers made ")
    .real(rate(STAGING_MADE), 2)
    .say(" (")
    .real(mb(STAGING_BYTES), 3)
    .say(" MB); landed ")
    .real(rate(LANDINGS), 1)
    .say(" (")
    .real(mb(LANDING_BYTES), 3)
    .say(" MB), frames from send to landing mean ")
    .real(mean_wait, 2)
    .say(" (most since the start ")
    .count(total(WAIT_MOST))
    .say("); not written: released ")
    .real(rate(LANDED_DEAD), 2)
    .say(", not mapped ")
    .real(rate(LANDED_UNMAPPED), 2)
    .finish());

    let all_reads = rate(READ_FRESH)
        + rate(READ_OLDER)
        + rate(READ_OLDER + 1)
        + rate(READ_OLDER + 2)
        + rate(READ_PENDING)
        + rate(READ_UNWRITTEN);
    let reads_ever: u64 = (READ_FRESH..=READ_UNWRITTEN).map(total).sum();
    let flying_ever: u64 = (READ_OLDER..=READ_PENDING).map(total).sum();
    tracing::debug!("{}", Line::new("  readback objects' locks per frame: read locks ")
        .real(all_reads, 2)
        .say(": every copy sent had landed (the newest GPU write handed back) ")
        .real(rate(READ_FRESH), 2)
        .say(", a newer copy in the air (the last landed handed back, its copy sent up to 1 frame before ")
        .real(rate(READ_OLDER), 2)
        .say(", 2 ")
        .real(rate(READ_OLDER + 1), 2)
        .say(", 3 or more ")
        .real(rate(READ_OLDER + 2), 2)
        .say("), a copy in the air and none landed ")
        .real(rate(READ_PENDING), 2)
        .say(", no copy ever sent (the GPU never wrote it) ")
        .real(rate(READ_UNWRITTEN), 2)
        .say("; locks that may write ")
        .real(rate(LOCKS_FOR_WRITE), 2)
        .say(" (since the start ")
        .count(total(LOCKS_FOR_WRITE))
        .say("); at a lock's close ")
        .real(rate(LOCK_CLOSES), 2)
        .say(": title memory as the layer left it ")
        .real(rate(CLOSE_SAME), 2)
        .say(", a CPU write found and the object sent up whole ")
        .real(rate(CLOSE_CPU_WRITE), 2)
        .say(" (")
        .real(mb(CLOSE_CPU_BYTES), 3)
        .say(" MB; of them with a copy in the air ")
        .real(rate(CLOSE_CPU_FLYING), 2)
        .say(", before its card copy was made ")
        .real(rate(CLOSE_CPU_NO_CARD), 2)
        .say("), not judged ")
        .real(rate(CLOSE_BUSY), 2)
        .say("; the read waits for no copy (0 ms); since the start ")
        .count(reads_ever)
        .say(" read locks, ")
        .count(flying_ever)
        .say(" with a copy in the air, ")
        .count(total(CLOSE_CPU_WRITE))
        .say(" CPU writes found")
        .finish());

    for (&(coherent, len), group) in &groups {
        tracing::debug!(
            "{}",
            Line::new("  readback objects of ")
                .count(len as u64)
                .say(" B in the ")
                .say(if coherent {
                    "coherent"
                } else {
                    "write-combined"
                })
                .say(" heap: ")
                .count(group.alive)
                .say(" now; since their making copies sent ")
                .count(group.copies_sent)
                .say(", landed ")
                .count(group.arrived)
                .say("; read locks ")
                .count(group.reads.iter().sum())
                .say(" (every copy landed ")
                .count(group.reads[0])
                .say(", a newer copy in the air ")
                .count(group.reads[1])
                .say(", a copy in the air and none landed ")
                .count(group.reads[2])
                .say(", never written ")
                .count(group.reads[3])
                .say("); CPU writes found at a lock's close ")
                .count(group.cpu_found)
                .finish()
        );
    }

    tracing::debug!(
        "{}",
        Line::new(
            "  readback objects checked per frame, read locks judged (once a frame per object) "
        )
        .real(rate(PROBE_READS), 2)
        .say(": title memory against what the layer last left there: equal ")
        .real(rate(PROBE_SAME), 2)
        .say(", different ")
        .real(rate(PROBE_CHANGED), 2)
        .say(", not hashed ")
        .real(rate(PROBE_UNHASHED), 2)
        .say("; copies that only compare ")
        .real(rate(COMPARES_SENT), 2)
        .say(": the card's bytes equal to title memory at the read ")
        .real(rate(COMPARES_SAME), 2)
        .say(", different ")
        .real(rate(COMPARES_DIFFERENT), 2)
        .say(" (expected 0), not judged ")
        .real(rate(COMPARES_SKIPPED), 2)
        .say("; since the start ")
        .count(total(PROBE_READS))
        .say(" judged, ")
        .count(total(PROBE_CHANGED))
        .say(" different, ")
        .count(total(COMPARES_SAME) + total(COMPARES_DIFFERENT))
        .say(" compares, ")
        .count(total(COMPARES_DIFFERENT))
        .say(" the card different")
        .finish()
    );
}
