//! Offset arithmetic shared by the copies: sets of byte ranges, the 64 KiB
//! pieces that shader writes are searched and merged in, and the grid of
//! windows made over title memory outside registered buffers.
//!
//! Pieces are aligned to title memory, not to the copy: piece `k` of a copy
//! that begins at title address `start` covers the copy's offsets that fall
//! on the `k`-th 64 KiB line counted from the line holding `start`. The
//! compare pass on the card and the CPU merge both cut pieces this way, so a
//! piece index means the same bytes on both sides.

/// The unit shader writes are searched for and merged back in.
pub(super) const PIECE: usize = 64 << 10;

/// Sorts `ranges` and fuses every pair that overlaps or touches.
pub(crate) fn joined(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    spans.sort_unstable();
    let mut fused: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (lo, hi) in spans {
        if let Some(tail) = fused.last_mut().filter(|tail| lo <= tail.1) {
            if hi > tail.1 {
                tail.1 = hi;
            }
        } else {
            fused.push((lo, hi));
        }
    }
    fused
}

/// The parts of `[lo, hi)` that no range of `holes` covers, ascending.
/// The holes are sorted by start and walked in order; one ending at or
/// before the cut so far is passed over, so an inverted hole (`end < start`)
/// cuts nothing once the walk is past its end. The list grows only when a
/// gap is found, as it always has.
pub(crate) fn outside(lo: usize, hi: usize, mut holes: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    holes.sort_unstable();
    let mut uncovered = Vec::new();
    // Everything below `cursor` is either emitted or covered by a hole.
    let mut cursor = lo;
    for (hole_lo, hole_hi) in holes {
        if hole_hi <= cursor {
            continue;
        }
        if hole_lo >= hi {
            break;
        }
        if hole_lo > cursor {
            uncovered.push((cursor, hole_lo));
        }
        cursor = cursor.max(hole_hi);
    }
    if cursor < hi {
        uncovered.push((cursor, hi));
    }
    uncovered
}

/// The 64 KiB line index of title address `address`.
fn line_of(address: usize) -> usize {
    address / PIECE
}

/// The pieces of a copy of memory from title address `start` that hold its
/// offsets `[from, to)` (`from < to`); piece 0 is the one holding offset 0.
pub(super) fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let base = line_of(start);
    let first = line_of(start + from) - base;
    let last = line_of(start + to - 1) - base;
    first..last + 1
}

/// The copy offsets piece `piece` covers, for a copy of `len` bytes from
/// title address `start`.
pub(super) fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let line_start = (line_of(start) + piece) * PIECE;
    let lo = line_start.saturating_sub(start);
    let hi = (line_start + PIECE - start).min(len);
    (lo, hi)
}

/// A declared range of a copy in the card's memory as the card's compare
/// pass takes it: the copy offsets, the first piece and how many pieces
/// cover them, and how far into its first line the copy begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// The [`CardSpan`] of offsets `[from, to)` (`from < to`) of a copy that
/// begins at title address `start`.
pub(super) fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let covering = pieces_of(start, from, to);
    CardSpan {
        skew: (start % PIECE) as u32,
        first: covering.start as u32,
        pieces: covering.len() as u32,
        from: from as u32,
        to: to as u32,
    }
}

/// The part of `span` inside its `i`-th piece, for a copy of `len` bytes
/// from `start`: what is fetched and merged when the compare marked that
/// piece as changed.
pub(super) fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (piece_lo, piece_hi) = piece_at(start, len, (span.first + i) as usize);
    (
        piece_lo.max(span.from as usize),
        piece_hi.min(span.to as usize),
    )
}

/// Bytes of per-piece hashes the card keeps for a copy of `size` bytes:
/// 16 per piece, plus one spare piece for a copy that straddles a line and
/// one for the rounding of the division.
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    16 * (2 + size / PIECE as u64)
}

/// The window `(start, bytes)` on a grid of `grid` bytes (a power of two)
/// that holds the ask `[address, end)`.
pub(super) fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let floor = address - address % grid;
    (floor, end.next_multiple_of(grid) - floor)
}

/// The bytes of title memory `windows` (start, bytes; sorted by start)
/// cover, each byte counted once however many windows hold it.
#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let mut total = 0;
    let mut high_water = 0;
    for (lo, size) in windows {
        let hi = lo + size;
        if hi <= high_water {
            continue;
        }
        total += hi - lo.max(high_water);
        high_water = hi;
    }
    total
}
