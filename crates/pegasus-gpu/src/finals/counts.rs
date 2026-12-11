//! Per-class tallies of final ranges, read by each class's frame lines.
//!
//! Every tally lives in one flat row per class. The row's layout is fixed
//! by the constants below, which the classes' reports index directly.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use super::{CLASS_COUNT, END_KINDS, EndReason, FinalKind, READER_KINDS, RefreshPath};

/// The fields of a class's row, in row order. Each takes [`width`] slots;
/// the public slot constants below are their offsets.
#[derive(Clone, Copy)]
enum RowField {
    Born,
    BornBytes,
    EndReasons,
    Remaps,
    Skips,
    SkipBytes,
    SkippedWhole,
    Uploads,
    UploadBytes,
    ViewsInside,
    ViewsPartly,
    ViewsOutside,
    ReadInside,
    Checks,
    CheckBytes,
}

/// The refresh paths, one slot each in the per-path fields.
const PATHS: usize = 2;

/// How many slots `field` takes.
const fn width(field: RowField) -> usize {
    match field {
        RowField::EndReasons => END_KINDS,
        RowField::Skips
        | RowField::SkipBytes
        | RowField::SkippedWhole
        | RowField::Uploads
        | RowField::UploadBytes => PATHS,
        RowField::ReadInside => READER_KINDS,
        _ => 1,
    }
}

/// The first slot of `field`: the widths of every field before it.
const fn offset(field: RowField) -> usize {
    let mut first_slot = 0;
    let mut earlier = 0;
    while earlier < field as usize {
        first_slot += width(FIELD_ORDER[earlier]);
        earlier += 1;
    }
    first_slot
}

const FIELD_ORDER: [RowField; 15] = [
    RowField::Born,
    RowField::BornBytes,
    RowField::EndReasons,
    RowField::Remaps,
    RowField::Skips,
    RowField::SkipBytes,
    RowField::SkippedWhole,
    RowField::Uploads,
    RowField::UploadBytes,
    RowField::ViewsInside,
    RowField::ViewsPartly,
    RowField::ViewsOutside,
    RowField::ReadInside,
    RowField::Checks,
    RowField::CheckBytes,
];

/// Ranges that became final, and their bytes.
pub(crate) const MADE: usize = offset(RowField::Born);
pub(crate) const MADE_BYTES: usize = offset(RowField::BornBytes);
/// One slot per [`EndReason`] reason.
pub(crate) const ENDED: usize = offset(RowField::EndReasons);
pub(crate) const REMAPS: usize = offset(RowField::Remaps);
/// One slot per [`RefreshPath`] each: pieces passed over and their bytes, whole
/// refreshes passed over (nothing asked or fetched), uploads and their bytes.
pub(crate) const SKIPS: usize = offset(RowField::Skips);
pub(crate) const SKIP_BYTES: usize = offset(RowField::SkipBytes);
pub(crate) const SKIPPED_WHOLE: usize = offset(RowField::SkippedWhole);
pub(crate) const UPLOADS: usize = offset(RowField::Uploads);
pub(crate) const UPLOAD_BYTES: usize = offset(RowField::UploadBytes);
pub(crate) const VIEWS_INSIDE: usize = offset(RowField::ViewsInside);
pub(crate) const VIEWS_PARTLY: usize = offset(RowField::ViewsPartly);
pub(crate) const VIEWS_OUTSIDE: usize = offset(RowField::ViewsOutside);
/// Bytes read inside final ranges, one slot per reader.
pub(crate) const READ_INSIDE: usize = offset(RowField::ReadInside);
pub(crate) const CHECKS: usize = offset(RowField::Checks);
pub(crate) const CHECK_BYTES: usize = offset(RowField::CheckBytes);
/// Slots in a row.
pub(crate) const N: usize = CHECK_BYTES + width(RowField::CheckBytes);

/// The running totals, never reset.
#[derive(Clone, Copy)]
enum Total {
    /// Ranges ended by our copy-backs (final ranges shaders wrote).
    ShaderWrites,
    /// Checked ranges whose bytes changed.
    Changed,
    /// Ranges that could not be read to hash them.
    NoHash,
}

pub(crate) const EVER_COPIED_BACK: usize = Total::ShaderWrites as usize;
pub(crate) const EVER_CHANGED: usize = Total::Changed as usize;
pub(crate) const EVER_UNREADABLE: usize = Total::NoHash as usize;
const TOTALS: usize = 3;

struct Tallies {
    /// Reset by every report.
    frame: [AtomicU64; N],
    /// Never reset.
    totals: [AtomicU64; TOTALS],
    /// Ranges final right now, and their bytes.
    ranges: AtomicU64,
    bytes: AtomicU64,
}

impl Tallies {
    const fn new() -> Tallies {
        Tallies {
            frame: [const { AtomicU64::new(0) }; N],
            totals: [const { AtomicU64::new(0) }; TOTALS],
            ranges: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }
}

static ROWS: [Tallies; CLASS_COUNT] = [const { Tallies::new() }; CLASS_COUNT];

fn row(kind: FinalKind) -> &'static Tallies {
    &ROWS[kind as usize]
}

pub(crate) fn add(kind: FinalKind, slot: usize, amount: u64) {
    row(kind).frame[slot].fetch_add(amount, Relaxed);
}

/// The frame tallies since the previous call; each slot starts again at 0.
pub(crate) fn take(kind: FinalKind) -> [u64; N] {
    let slots = &row(kind).frame;
    std::array::from_fn(|at| slots[at].swap(0, Relaxed))
}

/// Ranges final right now, and their bytes.
pub(crate) fn now(kind: FinalKind) -> (u64, u64) {
    let tallies = row(kind);
    (tallies.ranges.load(Relaxed), tallies.bytes.load(Relaxed))
}

pub(crate) fn ever(kind: FinalKind, total: usize) -> u64 {
    row(kind).totals[total].load(Relaxed)
}

/// Adds one to a running total and returns the total after it.
pub(super) fn ever_add(kind: FinalKind, total: usize) -> u64 {
    row(kind).totals[total].fetch_add(1, Relaxed) + 1
}

pub(super) fn made(kind: FinalKind, size: usize) {
    add(kind, MADE, 1);
    add(kind, MADE_BYTES, size as u64);
    let tallies = row(kind);
    tallies.ranges.fetch_add(1, Relaxed);
    tallies.bytes.fetch_add(size as u64, Relaxed);
}

pub(super) fn gone(kind: FinalKind, size: usize) {
    let tallies = row(kind);
    tallies.ranges.fetch_sub(1, Relaxed);
    tallies.bytes.fetch_sub(size as u64, Relaxed);
}

pub(super) fn ended(kind: FinalKind, reason: EndReason) {
    add(kind, ENDED + reason as usize, 1);
    if matches!(reason, EndReason::ShaderOutputBack) {
        ever_add(kind, EVER_COPIED_BACK);
    }
}

/// A refresh along `via` passed over `spared` bytes of `kind`'s ranges;
/// `nothing_asked` when it fetched nothing and had nothing outside them.
pub(super) fn skipped(kind: FinalKind, via: RefreshPath, spared: usize, nothing_asked: bool) {
    let lane = via as usize;
    if spared != 0 {
        add(kind, SKIPS + lane, 1);
        add(kind, SKIP_BYTES + lane, spared as u64);
    }
    if nothing_asked {
        add(kind, SKIPPED_WHOLE + lane, 1);
    }
}

pub(super) fn uploaded(kind: FinalKind, via: RefreshPath, size: usize) {
    let lane = via as usize;
    add(kind, UPLOADS + lane, 1);
    add(kind, UPLOAD_BYTES + lane, size as u64);
}

#[cfg(test)]
mod layout {
    /// The row layout the frame lines index, slot by slot.
    #[test]
    fn slots_follow_one_another() {
        use super::*;
        let expected = [
            (MADE, 0),
            (MADE_BYTES, 1),
            (ENDED, 2),
            (REMAPS, 2 + END_KINDS),
            (SKIPS, 3 + END_KINDS),
            (SKIP_BYTES, 5 + END_KINDS),
            (SKIPPED_WHOLE, 7 + END_KINDS),
            (UPLOADS, 9 + END_KINDS),
            (UPLOAD_BYTES, 11 + END_KINDS),
            (VIEWS_INSIDE, 13 + END_KINDS),
            (VIEWS_PARTLY, 14 + END_KINDS),
            (VIEWS_OUTSIDE, 15 + END_KINDS),
            (READ_INSIDE, 16 + END_KINDS),
            (CHECKS, 16 + END_KINDS + READER_KINDS),
            (CHECK_BYTES, 17 + END_KINDS + READER_KINDS),
            (N, 18 + END_KINDS + READER_KINDS),
        ];
        for (at, (slot, want)) in expected.into_iter().enumerate() {
            assert_eq!(slot, want, "slot {at}");
        }
        assert_eq!((EVER_COPIED_BACK, EVER_CHANGED, EVER_UNREADABLE), (0, 1, 2));
    }
}
