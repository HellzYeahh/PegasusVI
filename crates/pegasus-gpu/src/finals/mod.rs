//! Final ranges: spans of title memory the title has promised, through one
//! of its own calls, not to write until another of its calls says so.
//!
//! Host copies of title memory (`crate::shadow::Shadow`) copy such a span
//! once per generation and afterwards skip it: no write-watch query, no
//! guard, no second copy ([`refresh_finals`]). Everything outside final ranges,
//! and every range once it ends, is handled as before.
//!
//! Two classes exist, each fed by its own front-end detours and counted on
//! its own:
//!
//! - [`FinalKind::StreamedChunk`] (`crate::streamed`): the physical chunks of a
//!   streamed resource, from placement until release.
//! - [`FinalKind::WriteCombined`] (`crate::wcheap`): a buffer of the write-combined
//!   heap, from the end of a write lock (or a creation with initial data)
//!   until the next lock, its release, or a new allocation on top of it.
//!
//! Every range gets a generation never used before. A new event over a
//! final range replaces it; the class's own end events end it.
//!
//! **Our own writes.** The title's promise covers its CPU only. This layer
//! writes title memory too: storage reads it performs, title copies it
//! carries out in title memory, shader output copied back after a
//! submission. Any final range such a write touches ends just before the
//! write ([`written`]), so the write watch and the guards see it as usual.
//!
//! Diagnostics builds count everything per class in the frame lines
//! ([`report`]). With a class's check switch they also test the promise: a
//! checksum of a range's title bytes is taken at its first copy and taken
//! again each time a copy skips it (at most once a frame per range) and
//! when a title lock opens over it; a mismatch is counted and logged once
//! per range, together with the title callers that made the range final.

mod index;
#[cfg(test)]
mod pins;
#[cfg(test)]
mod tests;

#[cfg(feature = "diagnostics")]
pub(crate) mod check;
#[cfg(feature = "diagnostics")]
pub(crate) mod counts;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use index::Index;

/// The kinds of final range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FinalKind {
    /// A physical chunk of a streamed resource (`crate::streamed`).
    StreamedChunk = 0,
    /// A write-combined heap buffer (`crate::wcheap`).
    WriteCombined = 1,
}

#[cfg(feature = "diagnostics")]
pub(crate) const CLASS_COUNT: usize = 2;

#[cfg(feature = "diagnostics")]
const EVERY_CLASS: [FinalKind; CLASS_COUNT] = [FinalKind::StreamedChunk, FinalKind::WriteCombined];

/// One final range of title addresses `[start, end)` (for a streamed chunk,
/// the address the GPU sees).
pub(crate) struct FinalRange {
    pub(crate) lo: usize,
    pub(crate) hi: usize,
    /// Unique to this range: no other range, live or gone, had it.
    pub(crate) epoch: u64,
    pub(crate) class: FinalKind,
    /// The address the class's title calls use for it: a streamed chunk's
    /// window-A address, or a write-combined buffer's allocation (which
    /// its release names).
    pub(crate) base: usize,
    /// The title event that made it final (logged by the check).
    #[cfg(feature = "diagnostics")]
    pub(crate) event: &'static str,
    /// The title's call chain at that event (logged by the check, when on).
    #[cfg(feature = "diagnostics")]
    callers: [u64; crate::writers::CHAIN_DEPTH],
    #[cfg(feature = "diagnostics")]
    audit: check::State,
}

static INDEX: Index = Index::new();
static EPOCHS: AtomicU64 = AtomicU64::new(1);

/// Whether `[from, to)` may share a byte with a final range; takes no lock.
#[inline]
pub(crate) fn touches(lo: usize, hi: usize) -> bool {
    INDEX.may_meet(lo, hi)
}

/// Whether the byte at `at` is inside a final range of `class`.
#[inline]
pub(crate) fn in_class(kind: FinalKind, addr: usize) -> bool {
    INDEX.in_class(kind, addr)
}

/// Live final-range `(lo, hi)` spans sharing a byte with `[lo, hi)`, ascending.
/// Takes zero locks when `[lo, hi)` does not meet the published extent envelope.
#[inline]
pub(crate) fn live_spans_meeting(lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if !touches(lo, hi) {
        return Vec::new();
    }
    INDEX.read().meeting_spans(lo, hi)
}

/// Returns `true` iff live final ranges cover 100% of `[lo, hi)` with zero gaps.
/// Takes zero locks when `[lo, hi)` does not meet the published extent envelope.
#[inline]
pub(crate) fn covers_whole_span(lo: usize, hi: usize) -> bool {
    if lo >= hi || !touches(lo, hi) {
        return false;
    }
    INDEX.read().covers_whole(lo, hi)
}

/// Final ranges with a byte in `[from, to)`, lowest first (diagnostics:
/// the write-combined heap sorts its refreshes by them).
#[cfg(feature = "diagnostics")]
pub(crate) fn meeting(lo: usize, hi: usize) -> Vec<Arc<FinalRange>> {
    if !touches(lo, hi) {
        return Vec::new();
    }
    INDEX.read().meeting(lo, hi)
}

/// Why ranges stopped being final.
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum EndReason {
    /// A newer title event over them (only counted).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    Superseded,
    /// Freed by `xmem_stream_free_single_chunk_q`.
    ChunkFreed,
    /// `xmem_resource_map_release_q`: a tiny chunk, or a whole map returned.
    MapReturned,
    /// Our copy of shader output back into title memory.
    ShaderOutputBack,
    /// Any other write of ours: a storage read, a title copy done in title
    /// memory.
    OurWrite,
    /// A title write lock opened over them (`tex_lock`).
    TitleLockOpened,
    /// Its buffer's memory returned to the heap (`gbuf_release_parts`).
    BufferFreed,
    /// A fresh buffer allocated over them (`gbuf_create_resource` without
    /// initial data).
    FreshBuffer,
}

#[cfg(feature = "diagnostics")]
pub(crate) const END_KINDS: usize = 8;

/// Books the ranges in `dropped` as ended for `reason` (diagnostics only;
/// a release build does nothing here).
fn note_gone(dropped: &[Arc<FinalRange>], reason: EndReason) {
    for range in dropped {
        if range.class == FinalKind::WriteCombined {
            crate::uma_reclaim::invalidate_bg_range(range.lo, range.hi.saturating_sub(range.lo));
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let by_us = matches!(reason, EndReason::ShaderOutputBack | EndReason::OurWrite);
        for range in dropped {
            counts::gone(range.class, range.hi - range.lo);
            counts::ended(range.class, reason);
            if by_us && range.class == FinalKind::WriteCombined {
                crate::wcheap::ended_by_us(range);
            }
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = reason;
}

/// Ends every final range sharing a byte with `[from, to)`, booked under
/// `why`. The write lock is taken only when there is one.
pub(crate) fn end(lo: usize, hi: usize, reason: EndReason) {
    if !touches(lo, hi) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let any_live = if let EndReason::TitleLockOpened = reason {
        // A title lock is open and its pointer not yet handed back: the
        // last moment the bytes are as the promise left them.
        let ending = INDEX.read().meeting(lo, hi);
        for range in &ending {
            check::again(range, "the next lock");
        }
        !ending.is_empty()
    } else {
        INDEX.read().any_meeting(lo, hi)
    };
    #[cfg(not(feature = "diagnostics"))]
    let any_live = INDEX.read().any_meeting(lo, hi);
    if any_live {
        note_gone(&INDEX.remove_overlapping(lo, hi), reason);
    }
}

/// Ends the final ranges of `class` with origin `origin` (a buffer's: they
/// lie inside its allocation, which begins at the origin and holds no
/// other buffer's ranges).
pub(crate) fn end_origin(kind: FinalKind, base: usize, reason: EndReason) {
    note_gone(&INDEX.remove_origin(kind, base), reason);
}

/// Makes `[lo, hi)` final for `kind` under a fresh epoch, replacing any
/// final range it overlaps; `event` names the title event (diagnostics).
/// Returns the epoch.
pub(crate) fn make(kind: FinalKind, lo: usize, hi: usize, base: usize, event: &'static str) -> u64 {
    let epoch = EPOCHS.fetch_add(1, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = event;
    let fresh = Arc::new(FinalRange {
        class: kind,
        lo,
        hi,
        base,
        epoch,
        #[cfg(feature = "diagnostics")]
        event,
        #[cfg(feature = "diagnostics")]
        callers: match check::on(kind) {
            true => crate::writers::caller_chain(),
            false => Default::default(),
        },
        #[cfg(feature = "diagnostics")]
        audit: check::State::default(),
    });
    note_gone(&INDEX.insert_replacing(fresh), EndReason::Superseded);
    #[cfg(feature = "diagnostics")]
    counts::made(kind, hi - lo);
    epoch
}

/// We are about to write title memory `[at, at + len)` (`crate::watch`'s
/// `writing`, `our_write`, `opening`; `crate::host`'s title copies);
/// `copy_back` when it is shader output going back. Final ranges there end
/// first, so the watch and the guards see the write as anywhere else. An
/// address in the streaming pager's window A is also looked up at its
/// window-B twin.
pub(crate) fn written(addr: usize, bytes: usize, shader_output: bool) {
    if bytes == 0 {
        return;
    }
    let reason = if shader_output {
        EndReason::ShaderOutputBack
    } else {
        EndReason::OurWrite
    };
    end(addr, addr.saturating_add(bytes), reason);
    if let Some(other) = crate::streamed::alias(addr) {
        end(other, other.saturating_add(bytes), reason);
    }
}

/// The runtime changed what title memory `[at, at + len)` maps to. The
/// pager unmaps a chunk only after its release, and the runtime's own
/// remaps map the same pages at the same addresses, so nothing final
/// changes; it is only counted where it meets a final range (the check
/// would catch new bytes).
pub(crate) fn remapped(addr: usize, bytes: usize) {
    #[cfg(feature = "diagnostics")]
    {
        let hi = addr.saturating_add(bytes);
        if touches(addr, hi) {
            for range in INDEX.read().meeting(addr, hi) {
                counts::add(range.class, counts::REMAPS, 1);
            }
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (addr, bytes);
}

/// Half-open address pieces `(lo, hi)`, sorted and apart.
type Pieces = Vec<(usize, usize)>;

/// One final range as a host copy has it: the epoch the bytes were taken
/// at and which pieces of the range were taken.
struct HostHas {
    epoch: u64,
    pieces: Pieces,
}

/// What a host copy holds of final ranges, by range start.
#[derive(Default)]
pub(crate) struct HostHolding {
    by_start: Mutex<BTreeMap<usize, HostHas>>,
}

impl HostHolding {
    fn lock(&self) -> MutexGuard<'_, BTreeMap<usize, HostHas>> {
        self.by_start.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records that the copy now has `[lo, hi)` of `range` at its epoch while
    /// holding `map`.
    fn note_locked(map: &mut BTreeMap<usize, HostHas>, range: &FinalRange, lo: usize, hi: usize) {
        let entry = map.entry(range.lo).or_insert_with(|| HostHas {
            epoch: range.epoch,
            pieces: Vec::new(),
        });
        // A newer epoch of the same start got in first: these bytes belong
        // to the old one and are not recorded.
        if entry.epoch == range.epoch {
            merge_piece(&mut entry.pieces, lo, hi);
        }
    }

    /// Records every `(gap_lo, gap_hi, range)` entry in one lock acquisition.
    fn note_batch(&self, entries: &[(usize, usize, &Arc<FinalRange>)]) {
        if entries.is_empty() {
            return;
        }
        let mut map = self.lock();
        for &(gap_lo, gap_hi, range) in entries {
            Self::note_locked(&mut map, range, gap_lo, gap_hi);
        }
    }

    /// Diagnostics: how many bytes of `[lo, hi)` of `range` the copy has at
    /// `range`'s epoch.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, range: &FinalRange, lo: usize, hi: usize) -> usize {
        let map = self.lock();
        match map.get(&range.lo) {
            Some(entry) if entry.epoch == range.epoch => {
                let lacking: usize = gaps(&entry.pieces, lo, hi)
                    .into_iter()
                    .map(|(gap_lo, gap_hi)| gap_hi - gap_lo)
                    .sum();
                hi - lo - lacking
            }
            _ => 0,
        }
    }
}

/// Puts `[lo, hi)` into `pieces`, joining every piece it overlaps or
/// abuts, so the list stays sorted and apart.
fn merge_piece(pieces: &mut Pieces, lo: usize, hi: usize) {
    // `head` is the first piece that reaches `lo`, `tail` one past the last
    // piece that starts by `hi`; everything between joins the new piece.
    let head = pieces.partition_point(|&(_, piece_hi)| piece_hi < lo);
    let tail = pieces.partition_point(|&(piece_lo, _)| piece_lo <= hi);
    if head == tail {
        pieces.insert(head, (lo, hi));
    } else {
        let joined_lo = lo.min(pieces[head].0);
        let joined_hi = hi.max(pieces[tail - 1].1);
        pieces.splice(head..tail, [(joined_lo, joined_hi)]);
    }
}

/// The parts of `[lo, hi)` that no piece of `pieces` covers, in order.
fn gaps(pieces: &[(usize, usize)], lo: usize, hi: usize) -> Pieces {
    let mut uncovered = Pieces::with_capacity(pieces.len() + 1);
    let mut next = lo;
    for &(piece_lo, piece_hi) in pieces {
        if piece_hi <= lo {
            continue;
        }
        if next >= hi || piece_lo >= hi {
            break;
        }
        if piece_lo > next {
            uncovered.push((next, piece_lo));
        }
        next = next.max(piece_hi);
    }
    if next < hi {
        uncovered.push((next, hi));
    }
    uncovered
}

/// The two readers that bring a host copy up to date through [`refresh_finals`].
#[derive(Clone, Copy)]
pub(crate) enum RefreshPath {
    /// Submission-time refresh of a buffer's host copy, in
    /// `crate::shadow::Shadow::update`.
    SubmitRefresh,
    /// A root view copied at the size the engine asked for, in
    /// `crate::shadow::Shadow::take_exact`.
    RootViewBySize,
}

/// Brings `[lo, hi)` of a host copy up to date as far as final ranges go.
/// Pieces of final ranges the copy does not have at their current epoch are
/// fetched with `fetch` (title memory into the copy; its return value is
/// summed) and recorded in `kept`; pieces it already has are passed over
/// with no query at all. The result lists the stretches outside final
/// ranges, lowest first, which the caller treats as it always did, and the
/// sum of `fetch`'s returns. `None`, with nothing done, when no final range
/// meets `[lo, hi)`.
pub(crate) fn refresh_finals(
    kept: &HostHolding,
    lo: usize,
    hi: usize,
    via: RefreshPath,
    mut fetch: impl FnMut(usize, usize) -> usize,
) -> Option<(Pieces, usize)> {
    if !touches(lo, hi) {
        return None;
    }
    let live = INDEX.read().meeting(lo, hi);
    if live.is_empty() {
        return None;
    }
    let mut elsewhere = Pieces::new();
    let mut wanted: Vec<(usize, usize, &Arc<FinalRange>)> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let mut passed_over: Vec<&Arc<FinalRange>> = Vec::new();
    #[cfg(feature = "diagnostics")]
    let mut passed_bytes = [0usize; CLASS_COUNT];
    // The copy's record is locked only while the plan is made, never while
    // `fetch` runs.
    {
        let mut map = kept.lock();
        // Forget what the copy had of starts inside `[lo, hi)` that are no
        // longer a live range at the recorded epoch: O(log M + K) targeted scan.
        let mut stale: Vec<usize> = Vec::new();
        for (&start, entry) in map.range(lo..hi) {
            let still_live = live
                .iter()
                .any(|range| range.lo == start && range.epoch == entry.epoch);
            if !still_live {
                stale.push(start);
            }
        }
        for start in stale {
            map.remove(&start);
        }
        let mut next = lo;
        for range in &live {
            let piece_lo = lo.max(range.lo);
            let piece_hi = hi.min(range.hi);
            if next < piece_lo {
                elsewhere.push((next, piece_lo));
            }
            let entry = map.entry(range.lo).or_insert_with(|| HostHas {
                epoch: range.epoch,
                pieces: Vec::new(),
            });
            if entry.epoch != range.epoch {
                entry.epoch = range.epoch;
                entry.pieces = Vec::new();
            }
            let open = gaps(&entry.pieces, piece_lo, piece_hi);
            #[cfg(feature = "diagnostics")]
            {
                let fetching: usize = open.iter().map(|&(gap_lo, gap_hi)| gap_hi - gap_lo).sum();
                let spared = (piece_hi - piece_lo) - fetching;
                if spared != 0 {
                    passed_bytes[range.class as usize] += spared;
                    passed_over.push(range);
                }
            }
            wanted.extend(
                open.into_iter()
                    .map(|(gap_lo, gap_hi)| (gap_lo, gap_hi, range)),
            );
            next = piece_hi;
        }
        if next < hi {
            elsewhere.push((next, hi));
        }
    }
    let mut fetched_total = 0;
    for &(gap_lo, gap_hi, _) in &wanted {
        fetched_total += fetch(gap_lo, gap_hi);
    }
    if !wanted.is_empty() {
        kept.note_batch(&wanted);
        #[cfg(feature = "diagnostics")]
        for &(gap_lo, gap_hi, range) in &wanted {
            counts::uploaded(range.class, via, gap_hi - gap_lo);
            check::taken(range);
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let nothing_asked = wanted.is_empty() && elsewhere.is_empty();
        for kind in EVERY_CLASS {
            if live.iter().any(|range| range.class == kind) {
                counts::skipped(kind, via, passed_bytes[kind as usize], nothing_asked);
            }
        }
        for range in passed_over {
            check::passed(range);
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = via;
    Some((elsewhere, fetched_total))
}

/// Diagnostics: sorts a root view bound at the engine's size over
/// `[addr, addr + bytes)` into one of three buckets: wholly inside a single
/// streamed chunk's final range, partly in such ranges, or clear of them.
#[cfg(feature = "diagnostics")]
pub(crate) fn view_bound(addr: usize, bytes: usize) {
    let hi = addr.saturating_add(bytes.max(1));
    let mut chunks = 0usize;
    let mut holds_all = false;
    if touches(addr, hi) {
        // The index lock goes before the ranges are looked at, as it always did.
        let met = INDEX.read().meeting(addr, hi);
        for range in met {
            if range.class == FinalKind::StreamedChunk {
                chunks += 1;
                holds_all = range.lo <= addr && hi <= range.hi;
            }
        }
    }
    let bucket = if chunks == 0 {
        counts::VIEWS_OUTSIDE
    } else if chunks == 1 && holds_all {
        counts::VIEWS_INSIDE
    } else {
        counts::VIEWS_PARTLY
    };
    counts::add(FinalKind::StreamedChunk, bucket, 1);
}

/// Diagnostics: who is about to read title memory, as announced by the
/// reader ([`announce_reader`]); reads inside final ranges are counted by it
/// ([`read`]) under its name.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TitleReader {
    /// Nobody said: list memory fills, descriptors, our compares and checks.
    Unannounced = 0,
    /// A buffer refreshed as before (pages never copied, marked written,
    /// not watched).
    SubmitRefresh,
    /// A root view taken at the engine's size.
    RootViewBySize,
    /// The single copy of a final range.
    SingleCopy,
    /// The check, hashing ranges.
    PromiseCheck,
}

#[cfg(feature = "diagnostics")]
pub(crate) const READER_KINDS: usize = 5;

#[cfg(feature = "diagnostics")]
thread_local! {
    static ANNOUNCED: std::cell::Cell<TitleReader> = const { std::cell::Cell::new(TitleReader::Unannounced) };
}

/// Diagnostics: the next title-memory read on this thread is `who`'s.
#[cfg(feature = "diagnostics")]
pub(crate) fn announce_reader(who: TitleReader) {
    ANNOUNCED.set(who);
}

/// Diagnostics: title memory `[lo, lo + bytes)` was read (through the
/// regions' `read_any`, which every read uses); its bytes inside final
/// ranges are counted per class under the announced reader, and the
/// announcement is used up.
#[cfg(feature = "diagnostics")]
pub(crate) fn read(lo: usize, bytes: usize) {
    let who = ANNOUNCED.replace(TitleReader::Unannounced);
    let hi = lo.saturating_add(bytes);
    if !touches(lo, hi) {
        return;
    }
    let slot = counts::READ_INSIDE + who as usize;
    for range in INDEX.read().meeting(lo, hi) {
        let overlap = hi.min(range.hi) - lo.max(range.lo);
        counts::add(range.class, slot, overlap as u64);
    }
}

/// Whether `range` is still final at its epoch (the check).
#[cfg(feature = "diagnostics")]
fn still_final(range: &FinalRange) -> bool {
    match INDEX.read().at(range.class, range.lo) {
        Some(current) => current.epoch == range.epoch,
        None => false,
    }
}

/// Each class's frame lines, beside the regions' (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frame_count: f64) {
    crate::streamed::report(frame_count);
    crate::wcheap::report(frame_count);
}
