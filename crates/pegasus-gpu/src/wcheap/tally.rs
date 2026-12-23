//! Diagnostics of the heap: per-frame counts of its events, notes of final
//! ranges our own writes ended, the classification of host-copy refreshes
//! over it, and the frame lines.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use crate::finals::{self, EndReason, FinalKind, FinalRange, HostHolding};

use super::birth::{LEFT_KINDS, Left};
use super::window::{REFUSALS, Refused, windows};
use super::{LOST_RELEASES, TAKEN_READ_LOCKS, gpu_write_bind, registry};

/// A byte range, `[start, end)`.
type Span = (usize, usize);

/// Event counts, swapped to zero at each report. `T` is `AtomicU64` while
/// counting and `u64` in a drained copy.
pub(super) struct Tallies<T> {
    /// Write locks opened over the heap.
    pub(super) locks: T,
    /// Ranges made final by an unlock: count, bytes.
    pub(super) made_by_unlock: [T; 2],
    /// Unlocks that made nothing final, by [`Refused`].
    pub(super) refused: [T; REFUSALS],
    /// Ranges made final by a creation with initial data: count, bytes.
    pub(super) made_by_creation: [T; 2],
    pub(super) bare_creations: T,
    pub(super) releases: T,
    /// Refreshes of host copies over the heap.
    pub(super) refreshes: T,
    /// Their bytes by class: final and held, final and not held, inside an
    /// open window, ended by a write of ours, never had an event.
    pub(super) refresh_bytes: [T; 5],
    /// Refreshes whose bytes were all final and held; that had bytes in an
    /// open window; whose bytes all never had an event.
    pub(super) all_held: T,
    pub(super) with_open: T,
    pub(super) all_never: T,
    /// Takes that stood, by bind and initial data (unordered access
    /// without, with; copy destination without, with): count, bytes.
    pub(super) taken: [[T; 2]; 4],
    /// Candidates left to title memory, by [`Left`].
    pub(super) left: [T; LEFT_KINDS],
    /// Takes handed back because the creation failed.
    pub(super) failed: T,
    /// Candidates with no resource registered inside the creation.
    pub(super) unregistered: T,
    /// Other buffers' registrations dropped at a take; those with a copy.
    pub(super) stale_entries: [T; 2],
    /// Write locks on taken buffers opened; closed with the buffer sent
    /// (now or once its copy exists); closed with none registered.
    pub(super) taken_locks: T,
    pub(super) taken_unlocks: [T; 2],
    pub(super) taken_released: T,
    /// Bytes the refreshes asked about (in an open window, ended by us,
    /// never had an event) by what holds them, and the refreshes that asked
    /// about each holder.
    pub(super) holder_bytes: [[T; 3]; HOLDER_KINDS],
    pub(super) holder_refreshes: [T; HOLDER_KINDS],
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);

pub(super) static TALLY: Tallies<AtomicU64> = Tallies {
    locks: ZERO,
    made_by_unlock: [ZERO; 2],
    refused: [ZERO; REFUSALS],
    made_by_creation: [ZERO; 2],
    bare_creations: ZERO,
    releases: ZERO,
    refreshes: ZERO,
    refresh_bytes: [ZERO; 5],
    all_held: ZERO,
    with_open: ZERO,
    all_never: ZERO,
    taken: [const { [ZERO; 2] }; 4],
    left: [ZERO; LEFT_KINDS],
    failed: ZERO,
    unregistered: ZERO,
    stale_entries: [ZERO; 2],
    taken_locks: ZERO,
    taken_unlocks: [ZERO; 2],
    taken_released: ZERO,
    holder_bytes: [const { [ZERO; 3] }; HOLDER_KINDS],
    holder_refreshes: [ZERO; HOLDER_KINDS],
};

/// Ring members taken since the start, and their bytes.
pub(super) static RING_TAKES: [AtomicU64; 2] = [ZERO; 2];

fn drain_one(cell: &AtomicU64) -> u64 {
    cell.swap(0, Relaxed)
}

fn drain<const N: usize>(cells: &[AtomicU64; N]) -> [u64; N] {
    std::array::from_fn(|i| drain_one(&cells[i]))
}

impl Tallies<AtomicU64> {
    fn drain(&self) -> Tallies<u64> {
        Tallies {
            locks: drain_one(&self.locks),
            made_by_unlock: drain(&self.made_by_unlock),
            refused: drain(&self.refused),
            made_by_creation: drain(&self.made_by_creation),
            bare_creations: drain_one(&self.bare_creations),
            releases: drain_one(&self.releases),
            refreshes: drain_one(&self.refreshes),
            refresh_bytes: drain(&self.refresh_bytes),
            all_held: drain_one(&self.all_held),
            with_open: drain_one(&self.with_open),
            all_never: drain_one(&self.all_never),
            taken: std::array::from_fn(|class| drain(&self.taken[class])),
            left: drain(&self.left),
            failed: drain_one(&self.failed),
            unregistered: drain_one(&self.unregistered),
            stale_entries: drain(&self.stale_entries),
            taken_locks: drain_one(&self.taken_locks),
            taken_unlocks: drain(&self.taken_unlocks),
            taken_released: drain_one(&self.taken_released),
            holder_bytes: std::array::from_fn(|h| drain(&self.holder_bytes[h])),
            holder_refreshes: drain(&self.holder_refreshes),
        }
    }
}

// ----- Covering arithmetic -----

/// Bytes of `span` covered by the ranges of `map`, keyed by start and not
/// overlapping one another, with `end` giving each one's end.
pub(super) fn covered<V>(map: &BTreeMap<usize, V>, span: Span, end: impl Fn(&V) -> usize) -> usize {
    let (lo, hi) = span;
    let mut inside = 0usize;
    for (&start, value) in map.range(..hi).rev() {
        let stop = end(value);
        if stop <= lo {
            break;
        }
        inside += stop.min(hi) - start.max(lo);
    }
    inside
}

// ----- Final ranges our own writes ended -----

/// A final range of the heap that a write of ours ended; kept until an
/// event or a lock over it.
struct Note {
    end: usize,
    /// The memory of the buffer it belonged to.
    origin: usize,
}

static NOTES: Mutex<BTreeMap<usize, Note>> = Mutex::new(BTreeMap::new());

fn notes() -> MutexGuard<'static, BTreeMap<usize, Note>> {
    NOTES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A write of ours ended `f` (`crate::finals`).
pub(crate) fn ended_by_us(gone: &FinalRange) {
    let note = Note {
        end: gone.hi,
        origin: gone.base,
    };
    notes().insert(gone.lo, note);
}

/// Notes sharing a byte with `[from, to)` go: an event or a lock is there.
pub(super) fn forget_ended(from: usize, to: usize) {
    let mut notes = notes();
    let mut doomed = Vec::new();
    for (&start, note) in notes.range(..to).rev() {
        if note.end <= from {
            break;
        }
        doomed.push(start);
    }
    for start in doomed {
        notes.remove(&start);
    }
}

/// The notes of the buffer at `memory` go with its release. They start at
/// or after it and come first there.
pub(super) fn forget_ended_of(memory: usize) {
    let mut notes = notes();
    let doomed: Vec<usize> = notes
        .range(memory..)
        .map_while(|(&start, note)| (note.origin == memory).then_some(start))
        .collect();
    for start in doomed {
        notes.remove(&start);
    }
}

/// For `crate::askwhy`: per piece of `pieces` (in address order, apart,
/// in the heap), its bytes in final ranges of the heap, in an open
/// window, and in ranges a write of ours ended since their event. Each
/// table is locked once for all pieces.
pub(crate) fn states(spans: &[Span]) -> Vec<[usize; 3]> {
    let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
        return Vec::new();
    };
    let heap_finals: BTreeMap<usize, usize> = finals::meeting(first.0, last.1)
        .iter()
        .filter(|range| range.class == FinalKind::WriteCombined)
        .map(|range| (range.lo, range.hi))
        .collect();
    let windows = windows();
    let notes = notes();
    let mut rows = Vec::with_capacity(spans.len());
    for &(lo, hi) in spans {
        let in_final = covered(&heap_finals, (lo, hi), |&stop| stop);
        rows.push([
            in_final,
            windows.bytes_in(lo, hi),
            covered(&notes, (lo, hi), |n| n.end),
        ]);
    }
    rows
}

// ----- Refreshes of host copies -----

/// What the bytes a refresh asked about lie in, by the registry.
#[derive(Clone, Copy)]
#[repr(u8)]
enum HeldBy {
    /// A ring member with a GPU-write bind, left to title memory (taken
    /// ones are never refreshed).
    GpuWrittenMember,
    OtherMember,
    /// A buffer that is not a ring member.
    LooseBuffer,
    /// Nothing the creation hook saw.
    Unseen,
}

const HOLDER_KINDS: usize = 4;

/// `[from, to)` cut where the registry's buffers start and end, each part
/// with what holds it.
fn by_holder(lo: usize, hi: usize) -> Vec<(usize, usize, HeldBy)> {
    let book = registry();
    let mut parts = Vec::new();
    let mut cursor = lo;
    for (base, buf) in super::meeting(&book, lo, hi) {
        let start = base.max(lo);
        let stop = (base + buf.bytes).min(hi);
        if cursor < start {
            parts.push((cursor, start, HeldBy::Unseen));
        }
        let holder = if !buf.in_ring {
            HeldBy::LooseBuffer
        } else if gpu_write_bind(buf.bind_flags) {
            HeldBy::GpuWrittenMember
        } else {
            HeldBy::OtherMember
        };
        parts.push((start, stop, holder));
        cursor = stop;
    }
    if cursor < hi {
        parts.push((cursor, hi, HeldBy::Unseen));
    }
    parts
}

/// A refresh of a host copy over `gaps` (where no shader writes, in
/// order): its heap bytes are counted by class (final and held by the
/// copy, final and not held, in an open window, ended by a write of ours
/// since their event, never had an event).
pub(crate) fn refresh(copy: &HostHolding, holes: &[Span]) {
    let mut by_class = [0usize; 5];
    let mut asked = [[0usize; 3]; HOLDER_KINDS];
    let mut in_heap = false;
    for &(lo, hi) in holes {
        for (p, q) in crate::regions::wc_heap_parts(lo, hi) {
            in_heap = true;
            let outside = outside_finals(copy, p, q, &mut by_class);
            let held_by: Vec<(usize, usize, HeldBy)> = outside
                .into_iter()
                .flat_map(|(x, y)| by_holder(x, y))
                .collect();
            let windows = windows();
            let notes = notes();
            for (start, stop, holder) in held_by {
                let open = windows.bytes_in(start, stop);
                let ours = covered(&notes, (start, stop), |n| n.end);
                let never = (stop - start).saturating_sub(open + ours);
                for (slot, n) in [open, ours, never].into_iter().enumerate() {
                    by_class[2 + slot] += n;
                    asked[holder as usize][slot] += n;
                }
            }
        }
    }
    if in_heap {
        count_refresh(&by_class, &asked);
    }
}

/// Walks the final ranges over `[lo, hi)`: the heap's own add their bytes
/// to `by_class[0]` (held by the copy) or `by_class[1]` (not held); the
/// stretches between them, and other classes' ranges, come back.
fn outside_finals(
    copy: &HostHolding,
    lo: usize,
    hi: usize,
    by_class: &mut [usize; 5],
) -> Vec<Span> {
    let mut outside = Vec::new();
    let mut cursor = lo;
    for range in finals::meeting(lo, hi) {
        let start = range.lo.max(lo);
        let stop = range.hi.min(hi);
        if cursor < start {
            outside.push((cursor, start));
        }
        if range.class != FinalKind::WriteCombined {
            outside.push((start, stop));
        } else {
            let kept = copy.holds(&range, start, stop);
            by_class[0] += kept;
            by_class[1] += (stop - start) - kept;
        }
        cursor = stop;
    }
    if cursor < hi {
        outside.push((cursor, hi));
    }
    outside
}

fn count_refresh(by_class: &[usize; 5], asked: &[[usize; 3]; HOLDER_KINDS]) {
    let t = &TALLY;
    t.refreshes.fetch_add(1, Relaxed);
    for (cell, &n) in t.refresh_bytes.iter().zip(by_class) {
        cell.fetch_add(n as u64, Relaxed);
    }
    let all: usize = by_class.iter().sum();
    let [held, _, open, _, never] = *by_class;
    if all != 0 && held == all {
        t.all_held.fetch_add(1, Relaxed);
    }
    if open != 0 {
        t.with_open.fetch_add(1, Relaxed);
    }
    if all != 0 && never == all {
        t.all_never.fetch_add(1, Relaxed);
    }
    for (h, row) in asked.iter().enumerate() {
        for (cell, &n) in t.holder_bytes[h].iter().zip(row) {
            cell.fetch_add(n as u64, Relaxed);
        }
        if row.iter().any(|&n| n > 0) {
            t.holder_refreshes[h].fetch_add(1, Relaxed);
        }
    }
}

// ----- Lines printed each report -----

/// The heap's frame lines (`crate::finals::report`).
pub(crate) fn report(frame_count: f64) {
    use crate::finals::{TitleReader, counts as fc};
    let fin = fc::take(FinalKind::WriteCombined);
    let t = TALLY.drain();
    let rate = |n: u64| n as f64 / frame_count;
    let mbs = |n: u64| n as f64 / 1e6 / frame_count;
    let (now, now_bytes) = fc::now(FinalKind::WriteCombined);
    let open = windows().count();
    let refused = |reason: Refused| rate(t.refused[reason as usize]);
    let heap = [
        rate(t.made_by_unlock[0]),
        mbs(t.made_by_unlock[1]),
        rate(t.made_by_creation[0]),
        mbs(t.made_by_creation[1]),
        rate(t.locks),
        refused(Refused::NoWindow),
        refused(Refused::Shared),
        refused(Refused::NotAWrite),
        refused(Refused::IsTexture),
        refused(Refused::NotHeapMemory),
        rate(t.bare_creations),
        rate(t.releases),
    ];
    tracing::debug!("{}", heap_line(now, now_bytes as f64 / 1e6, open, heap));
    let ended = |why: EndReason| rate(fin[fc::ENDED + why as usize]);
    let ends = [
        ended(EndReason::Superseded),
        ended(EndReason::TitleLockOpened),
        ended(EndReason::BufferFreed),
        ended(EndReason::FreshBuffer),
        ended(EndReason::ShaderOutputBack),
        ended(EndReason::OurWrite),
        rate(fin[fc::REMAPS]),
    ];
    let copied_back_ever = fc::ever(FinalKind::WriteCombined, fc::EVER_COPIED_BACK);
    tracing::debug!("{}", ends_line(ends, copied_back_ever));
    let read_by = |reader: TitleReader| mbs(fin[fc::READ_INSIDE + reader as usize]);
    let [skips, skip_bytes, skipped_whole] = [fc::SKIPS, fc::SKIP_BYTES, fc::SKIPPED_WHOLE];
    let [uploads, upload_bytes] = [fc::UPLOADS, fc::UPLOAD_BYTES];
    let refreshes = [
        rate(t.refreshes),
        mbs(t.refresh_bytes[0]),
        mbs(t.refresh_bytes[1]),
        mbs(t.refresh_bytes[2]),
        mbs(t.refresh_bytes[3]),
        mbs(t.refresh_bytes[4]),
        rate(t.all_held),
        rate(t.with_open),
        rate(t.all_never),
        rate(fin[skips]),
        mbs(fin[skip_bytes]),
        rate(fin[skipped_whole]),
        rate(fin[skips + 1]),
        mbs(fin[skip_bytes + 1]),
        rate(fin[uploads]),
        mbs(fin[upload_bytes]),
        rate(fin[uploads + 1]),
        mbs(fin[upload_bytes + 1]),
        read_by(TitleReader::SubmitRefresh) + read_by(TitleReader::RootViewBySize),
        read_by(TitleReader::SingleCopy),
        read_by(TitleReader::PromiseCheck),
    ];
    tracing::debug!("{}", refresh_line(refreshes));
    let holders: [[f64; 4]; HOLDER_KINDS] = std::array::from_fn(|h| {
        let [open, ours, never] = t.holder_bytes[h];
        [
            rate(t.holder_refreshes[h]),
            mbs(open),
            mbs(ours),
            mbs(never),
        ]
    });
    tracing::debug!("{}", holder_line(holders));
    let checking = finals::check::on(FinalKind::WriteCombined);
    if checking {
        let checked = [rate(fin[fc::CHECKS]), mbs(fin[fc::CHECK_BYTES])];
        let ever = [
            fc::ever(FinalKind::WriteCombined, fc::EVER_CHANGED),
            fc::ever(FinalKind::WriteCombined, fc::EVER_UNREADABLE),
        ];
        tracing::debug!("{}", final_check_line(checked, ever));
    }
    report_taken(frame_count, &t);
    crate::bufobj::report(frame_count);
}

fn heap_line(now: u64, now_mb: f64, open: usize, v: [f64; 12]) -> String {
    let [unlock, unlock_mb, create, create_mb] = [v[0], v[1], v[2], v[3]];
    let [opened, no_window, still_open, not_write] = [v[4], v[5], v[6], v[7]];
    let [texture, foreign, bare, releases] = [v[8], v[9], v[10], v[11]];
    format!(
        "  write-combined heap: now {now} final ranges, {now_mb:.1} MB, {open} write locks open; \
         per frame made final: by an unlock {unlock:.1} ({unlock_mb:.2} MB), by a creation with \
         initial data {create:.1} ({create_mb:.2} MB); {opened:.1} write locks opened; unlocks \
         made nothing final: no lock seen {no_window:.1}, another lock still open \
         {still_open:.1}, not a write lock {not_write:.1}, a texture {texture:.1}, not a buffer \
         owned in the heap {foreign:.1}; {bare:.1} creations without initial data, \
         {releases:.1} releases"
    )
}

fn ends_line(v: [f64; 7], copied_back_ever: u64) -> String {
    let [event, lock, release, fresh] = [v[0], v[1], v[2], v[3]];
    let [copy_back, ours, remaps] = [v[4], v[5], v[6]];
    format!(
        "  write-combined heap per frame, final ranges ended by: an event over them {event:.1}, \
         a write lock opened {lock:.1}, the buffer's release {release:.1}, a fresh allocation \
         over them {fresh:.2} (expected 0), a copy-back of shader writes {copy_back:.2}, another \
         write of ours {ours:.2}; {remaps:.2} remaps of the runtime's over final ranges (nothing \
         ended); since the start {copied_back_ever} ranges ended by copy-backs (final ranges the \
         GPU wrote)"
    )
}

fn refresh_line(v: [f64; 21]) -> String {
    let [n, held, unheld, open, ours, never] = [v[0], v[1], v[2], v[3], v[4], v[5]];
    let [all_held, with_open, all_never] = [v[6], v[7], v[8]];
    let [passed, passed_mb, passed_whole] = [v[9], v[10], v[11]];
    let [view_passed, view_passed_mb] = [v[12], v[13]];
    let [up, up_mb, view_up, view_up_mb] = [v[14], v[15], v[16], v[17]];
    let [read_refresh, read_once, read_check] = [v[18], v[19], v[20]];
    format!(
        "  write-combined heap per frame, refreshes of host copies over it: {n:.0}, their bytes \
         (where no shader writes) by class: final and held, passed over {held:.2} MB; final, \
         copied once {unheld:.2} MB; inside an open lock {open:.2} MB; ended by a write of ours \
         since their event {ours:.2} MB; never had an event {never:.2} MB; refreshes all final \
         and held {all_held:.0}, with bytes inside an open lock {with_open:.0}, all never had an \
         event {all_never:.0}; not asked and not copied because final: buffer refreshes \
         {passed:.0} pieces {passed_mb:.2} MB ({passed_whole:.0} refreshes with nothing else to \
         do), root views by size {view_passed:.0} pieces {view_passed_mb:.2} MB; copied once: \
         buffer refreshes {up:.0} ({up_mb:.2} MB), root views by size {view_up:.0} \
         ({view_up_mb:.2} MB); read from title memory inside final ranges: buffer refreshes and \
         root views by size {read_refresh:.2} MB, once per generation {read_once:.2} MB, by the \
         check {read_check:.2} MB"
    )
}

fn holder_line(rows: [[f64; 4]; HOLDER_KINDS]) -> String {
    let part = |by: HeldBy| {
        let [refreshes, in_window, ours, never] = rows[by as usize];
        format!("{refreshes:.0} refreshes, {in_window:.2} / {ours:.2} / {never:.2} MB")
    };
    let gpu_written = part(HeldBy::GpuWrittenMember);
    let other = part(HeldBy::OtherMember);
    let loose = part(HeldBy::LooseBuffer);
    let unseen = part(HeldBy::Unseen);
    format!(
        "  write-combined heap per frame, the bytes those refreshes asked about (inside an open \
         lock / ended by a write of ours since their event / never had an event) by what they \
         lie in: ring members with a GPU-write bind left to title memory {gpu_written}; other \
         ring members {other}; buffers that are no ring member {loose}; no buffer the creation \
         hook saw {unseen}"
    )
}

fn final_check_line(checked: [f64; 2], ever: [u64; 2]) -> String {
    let ([again, mb], [changed, unreadable]) = (checked, ever);
    format!(
        "  write-combined heap checked (PEGASUS_WCHEAP_FINAL_CHECK) per frame: {again:.0} ranges \
         checksummed again ({mb:.1} MB read for checksums in all); since the start {changed} \
         ranges whose title bytes changed while final with no lock open (expected 0), \
         {unreadable} whose bytes could not be read at their first copy (not checked)"
    )
}

/// The taken buffers' lines: rates, standing totals, the check, and the
/// buffers sent up most.
fn report_taken(frame_count: f64, t: &Tallies<u64>) {
    let rate = |n: u64| n as f64 / frame_count;
    let mbs = |n: u64| n as f64 / 1e6 / frame_count;
    let all_taken: u64 = t.taken.iter().map(|class| class[0]).sum();
    let all_taken_bytes: u64 = t.taken.iter().map(|class| class[1]).sum();
    // The uploads since the start; per frame against the previous report.
    static BEFORE: Mutex<[u64; 5]> = Mutex::new([0; 5]);
    let uploads: [u64; 5] = std::array::from_fn(|i| crate::shadow::OWNED_UPLOADS[i].load(Relaxed));
    let fresh: [u64; 5] = {
        let mut before = BEFORE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let delta = std::array::from_fn(|i| uploads[i] - before[i]);
        *before = uploads;
        delta
    };
    let copies = crate::shadow::taken_copy_totals();
    let ranges = crate::regions::taken_totals();
    let classes: [[f64; 2]; 4] = std::array::from_fn(|c| [rate(t.taken[c][0]), mbs(t.taken[c][1])]);
    let per_frame = TakenFrame {
        taken: [
            all_taken as f64 / frame_count,
            all_taken_bytes as f64 / 1e6 / frame_count,
        ],
        classes,
        left: [
            rate(t.left[Left::PlainRing as usize]),
            rate(t.left[Left::ReadbackRing as usize]),
            rate(t.left[Left::AlreadyGpu as usize]),
        ],
        failed: rate(t.failed),
        unregistered: rate(t.unregistered),
        stale: [rate(t.stale_entries[0]), rate(t.stale_entries[1])],
        uploads: [
            fresh[0] as f64 / frame_count,
            fresh[1] as f64 / 1e6 / frame_count,
            fresh[2] as f64 / frame_count,
            fresh[3] as f64 / 1e6 / frame_count,
            fresh[4] as f64 / frame_count,
        ],
        locks: [
            rate(t.taken_locks),
            rate(t.taken_unlocks[0]),
            rate(t.taken_unlocks[1]),
        ],
        released: rate(t.taken_released),
    };
    let standing = TakenNow {
        live_ring_members: 0,
        read_locks: TAKEN_READ_LOCKS.load(Relaxed),
        lost_releases: LOST_RELEASES.load(Relaxed),
        ranges: (ranges[0], ranges[1] as f64 / 1e6),
        copies: (copies[0], copies[1] as f64 / 1e6),
        ring_takes: (
            RING_TAKES[0].load(Relaxed),
            RING_TAKES[1].load(Relaxed) as f64 / 1e6,
        ),
    };
    // The registry is walked only when the line is printed.
    let live = || {
        registry()
            .values()
            .filter(|b| b.gpu_owned && b.in_ring)
            .count()
    };
    tracing::debug!(
        "{}",
        taken_line(
            &per_frame,
            &TakenNow {
                live_ring_members: live(),
                ..standing
            }
        )
    );
    super::check::line(frame_count);
    let busiest = busiest_taken();
    if !busiest.is_empty() {
        tracing::debug!("{busiest}");
    }
}

/// Per-frame rates for the taken buffers' line.
struct TakenFrame {
    taken: [f64; 2],
    classes: [[f64; 2]; 4],
    left: [f64; 3],
    failed: f64,
    unregistered: f64,
    stale: [f64; 2],
    uploads: [f64; 5],
    locks: [f64; 3],
    released: f64,
}

/// Counts since the start and standing totals for the same line.
struct TakenNow {
    read_locks: u64,
    lost_releases: u64,
    ranges: (u64, f64),
    copies: (u64, f64),
    ring_takes: (u64, f64),
    live_ring_members: usize,
}

fn taken_line(f: &TakenFrame, n: &TakenNow) -> String {
    let [[taken, taken_mb], [uav, uav_mb], [uav_data, uav_data_mb]] =
        [f.taken, f.classes[0], f.classes[1]];
    let [[copy, copy_mb], [copy_data, copy_data_mb]] = [f.classes[2], f.classes[3]];
    let [ring, readback, overlap] = f.left;
    let (failed, unregistered, [over_it, with_copy]) = (f.failed, f.unregistered, f.stale);
    let [first, first_mb, at_close, at_close_mb, no_buffer] = f.uploads;
    let ([opened, closed, lost], released) = (f.locks, f.released);
    let (read_locks, lost_releases) = (n.read_locks, n.lost_releases);
    let ((ranges, ranges_mb), (copies, copies_mb)) = (n.ranges, n.copies);
    let ((ring_takes, ring_mb), live) = (n.ring_takes, n.live_ring_members);
    format!(
        "  write-combined heap, buffers the GPU writes per frame: taken {taken:.1} \
         ({taken_mb:.2} MB): unordered-access bind without initial data {uav:.1} \
         ({uav_mb:.2} MB), with {uav_data:.1} ({uav_data_mb:.2} MB), copy-destination bind \
         without {copy:.1} ({copy_mb:.2} MB), with {copy_data:.1} ({copy_data_mb:.2} MB); left \
         to title memory: ring members {ring:.1}, readback rings {readback:.1}, over a range the \
         GPU owns already {overlap:.1}; takes given back (creation failed) {failed:.1}; \
         candidates with no resource registered {unregistered:.1}; found at the take: other \
         buffers' registrations over it {over_it:.1}, with a host copy made {with_copy:.1}; \
         uploads from title memory to the copies: first (initial data, or a write before the \
         copy) {first:.1} ({first_mb:.2} MB), at a write lock's close {at_close:.1} \
         ({at_close_mb:.2} MB), with no upload buffer {no_buffer:.1}; write locks on taken \
         buffers opened {opened:.1}, closed {closed:.1}, closed with no buffer registered \
         {lost:.1}; released {released:.1}; read locks on taken buffers since the start \
         {read_locks} (expected 0); creations over a taken buffer whose release was not seen \
         since the start {lost_releases} (expected 0); now {ranges} taken ranges \
         ({ranges_mb:.1} MB), {copies} copies holding {copies_mb:.1} MB of the card's memory \
         (the first uploads, the taken ranges and the copies include the readback objects of \
         both heaps); ring members of the rings whose members are taken (the shallow-water \
         rings, the ray-tracing instance rings, ring 14AB1A5A8+0x10, the per-view record \
         writer's ring, ring 1498FB580) taken since the start {ring_takes} ({ring_mb:.2} MB), \
         now {live} live"
    )
}

/// The live taken buffers sent up whole most often at write locks' close,
/// as a line (empty when none was).
fn busiest_taken() -> String {
    struct Busy {
        at: usize,
        bytes: usize,
        flags: u16,
        sent: u64,
        made_by: String,
    }
    let mut rows: Vec<Busy> = registry()
        .iter()
        .filter(|(_, buf)| buf.gpu_owned && buf.close_uploads_sent != 0)
        .map(|(&at, buf)| Busy {
            at,
            bytes: buf.bytes,
            flags: buf.bind_flags,
            sent: buf.close_uploads_sent,
            made_by: crate::writers::chain_text(&buf.creator),
        })
        .collect();
    if rows.is_empty() {
        return String::new();
    }
    // Stable: equal counts keep address order.
    rows.sort_by_key(|row| std::cmp::Reverse(row.sent));
    let total = rows.len();
    let shown: Vec<String> = rows
        .iter()
        .take(10)
        .map(|busy| {
            let (at, bytes, flags) = (busy.at, busy.bytes, busy.flags);
            let (times, made_by) = (busy.sent, &busy.made_by);
            format!("{at:#x} {bytes} bytes bind {flags:#x}: {times}, created by {made_by}")
        })
        .collect();
    let listed = shown.join("; ");
    format!(
        "  write-combined heap, taken buffers now live sent up whole at write locks' close since \
         their creation ({total} buffers; the 10 most): {listed}"
    )
}
