//! What the feed counts for the frame line, and the line itself.

use std::sync::atomic::{AtomicU64, Ordering};

use super::feed::{QueuedCopy, feed};
use super::{ALL_EVENTS, EVENTS, FeedEvent};

/// Counts kept under the feed's lock, so the many announcing threads do
/// not fight over shared counter lines: plain integers, wrapping.
#[derive(Clone, Copy)]
pub(super) struct Tally {
    /// Per [`FeedEvent`]: copies queued, and their bytes.
    pub(super) copies: [[u64; 2]; EVENTS],
    /// Announcements cut for the card's own ranges, and the bytes cut.
    pub(super) refused: [u64; 2],
    /// Announcements before the card buffer was made, and their bytes.
    pub(super) dropped: [u64; 2],
    /// Microseconds announcements held the feed's lock.
    pub(super) held_us: u64,
}

impl Tally {
    pub(super) const fn zero() -> Tally {
        Tally {
            copies: [[0; 2]; EVENTS],
            refused: [0; 2],
            dropped: [0; 2],
            held_us: 0,
        }
    }

    #[inline]
    pub(super) fn copied(&mut self, event: FeedEvent, bytes: usize) {
        let row = &mut self.copies[super::slot(event)];
        row[0] = row[0].wrapping_add(1);
        row[1] = row[1].wrapping_add(bytes as u64);
    }

    #[inline]
    pub(super) fn bump(pair: &mut [u64; 2], times: u64, bytes: u64) {
        pair[0] = pair[0].wrapping_add(times);
        pair[1] = pair[1].wrapping_add(bytes);
    }
}

/// Reads of title memory that faulted and went to the kernel. Atomic: the
/// reads happen with the feed's lock let go.
pub(super) static FAULTS: AtomicU64 = AtomicU64::new(0);

pub(super) fn faulted(times: u64) {
    FAULTS.fetch_add(times, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas and buffers of
/// their own, then the bytes of each kind.
static UPLOADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The note `crate::staging` makes when it makes an upload buffer.
pub(super) fn uploads_made(arena: bool, bytes: u64) {
    let kind = if arena { 0 } else { 1 };
    UPLOADS[kind].fetch_add(1, Ordering::Relaxed);
    UPLOADS[2 + kind].fetch_add(bytes, Ordering::Relaxed);
}

/// The frame line, when the heap is fed: per frame, copies and megabytes
/// by announcement, refused and dropped ranges, lock time and faults; then
/// the placement line and, on the direct BAR path, what it wrote.
pub(crate) fn line(frames: f64) {
    let faults = FAULTS.swap(0, Ordering::Relaxed);
    if !super::card_buffer_made() {
        return;
    }
    // The tally is only worth the lock when the line will be printed.
    let tally = if tracing::enabled!(tracing::Level::DEBUG) {
        std::mem::replace(&mut feed().tally, Tally::zero())
    } else {
        Tally::zero()
    };
    let per_frame = |v: u64| v as f64 / frames;
    let mb_per_frame = |v: u64| v as f64 / 1e6 / frames;
    let ev = ALL_EVENTS.map(|e| {
        let [copies, bytes] = tally.copies[super::slot(e)];
        (per_frame(copies), mb_per_frame(bytes))
    });
    tracing::debug!(
        "fed heap uploads per frame, count (MB), by trigger: cache write-back {:.1} ({:.2}); frame-heap \
         flip {:.1} ({:.2}); transient release {:.1} ({:.2}); transient kick {:.1} ({:.2}); retired transient \
         pages held at enqueue {:.1} ({:.2}); material constants {:.1} ({:.2}); record pool {:.1} ({:.2}); \
         view instance lists {:.1} ({:.2}); layer writes {:.1} ({:.2}). Ranges rejected as card-only {:.2} \
         ({:.3} MB); dropped before the card buffer existed {:.2} ({:.3} MB). Feed lock held by announcements \
         for {:.0} us; faulting title memory reads {:.2}",
        ev[0].0,
        ev[0].1,
        ev[1].0,
        ev[1].1,
        ev[2].0,
        ev[2].1,
        ev[3].0,
        ev[3].1,
        ev[4].0,
        ev[4].1,
        ev[5].0,
        ev[5].1,
        ev[6].0,
        ev[6].1,
        ev[7].0,
        ev[7].1,
        ev[8].0,
        ev[8].1,
        per_frame(tally.refused[0]),
        mb_per_frame(tally.refused[1]),
        per_frame(tally.dropped[0]),
        mb_per_frame(tally.dropped[1]),
        per_frame(tally.held_us),
        per_frame(faults),
    );
    spread_line(frames);
    let bar = crate::bar_memory::direct_feed();
    if bar.is_active() {
        let (writes, bytes) = bar.take_stats();
        if writes > 0 {
            tracing::info!(
                "fed heap through ReBAR, per frame: {:.1} CPU writes ({:.2} MB) straight into video \
                 memory, no copy-queue work",
                writes as f64 / frames,
                bytes as f64 / 1e6 / frames,
            );
        }
    }
}

/// A gap of at most this many bytes is near.
const NEAR_GAP: u64 = 64;
/// A gap past near and at most this many bytes is close.
const CLOSE_GAP: u64 = 4096;

/// Slots of [`SPREAD`], which totals over the sends since the last line
/// where their copies land in the card buffer ([`spread`]):
mod spot {
    /// sends, and their copies;
    pub(super) const SENDS: usize = 0;
    pub(super) const COPIES: usize = 1;
    /// copies starting before the furthest byte the earlier ones reach;
    pub(super) const BEHIND: usize = 2;
    /// copies starting right at it, and of those, the ones whose upload
    /// piece also starts where the reaching copy's piece ends;
    pub(super) const TOUCHING: usize = 3;
    pub(super) const BOTH_TOUCH: usize = 4;
    /// copies starting a near gap past it, and the gap bytes;
    pub(super) const NEAR: usize = 5;
    pub(super) const NEAR_BYTES: usize = 6;
    /// a close gap past it, and the gap bytes;
    pub(super) const CLOSE: usize = 7;
    pub(super) const CLOSE_BYTES: usize = 8;
    /// further still.
    pub(super) const FAR: usize = 9;
    pub(super) const ALL: usize = 10;
}

pub(super) static SPREAD: [AtomicU64; spot::ALL] = [const { AtomicU64::new(0) }; spot::ALL];

/// Whether `next`'s upload bytes begin right where `prev`'s end, in the
/// same upload buffer.
fn uploads_touch(prev: &QueuedCopy, next: &QueuedCopy) -> bool {
    let same_buffer = match (prev.arena, next.arena) {
        (Some(p), Some(n)) => p == n,
        (None, None) => prev.own_buffer == next.own_buffer,
        _ => false,
    };
    same_buffer && next.offset == prev.offset + prev.bytes
}

/// Counts how one send's copies lie in the card buffer ([`SPREAD`]): how
/// many could become fewer, larger copies. Copies that touch could be one
/// if their upload pieces touch too; a gap could only be bridged by also
/// writing the gap.
pub(super) fn spread(copies: &[QueuedCopy]) {
    let mut by_place: Vec<&QueuedCopy> = copies.iter().collect();
    by_place.sort_unstable_by_key(|copy| copy.title_at);
    let mut seen = [0u64; spot::ALL];
    seen[spot::SENDS] = 1;
    seen[spot::COPIES] = by_place.len() as u64;
    // Of the copies so far, the one whose end lies furthest on.
    let mut furthest: Option<&QueuedCopy> = None;
    for copy in by_place {
        let Some(reach) = furthest else {
            furthest = Some(copy);
            continue;
        };
        let edge = reach.title_at + reach.bytes;
        if copy.title_at < edge {
            seen[spot::BEHIND] += 1;
        } else if copy.title_at == edge {
            seen[spot::TOUCHING] += 1;
            seen[spot::BOTH_TOUCH] += u64::from(uploads_touch(reach, copy));
        } else {
            let gap = copy.title_at - edge;
            if gap <= NEAR_GAP {
                seen[spot::NEAR] += 1;
                seen[spot::NEAR_BYTES] += gap;
            } else if gap <= CLOSE_GAP {
                seen[spot::CLOSE] += 1;
                seen[spot::CLOSE_BYTES] += gap;
            } else {
                seen[spot::FAR] += 1;
            }
        }
        if copy.title_at + copy.bytes > edge {
            furthest = Some(copy);
        }
    }
    for (total, n) in SPREAD.iter().zip(seen) {
        total.fetch_add(n, Ordering::Relaxed);
    }
}

/// The placement line, after [`line`], when sends were counted.
fn spread_line(frames: f64) {
    let s = SPREAD
        .each_ref()
        .map(|total| total.swap(0, Ordering::Relaxed) as f64 / frames);
    if s[spot::SENDS] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (PEGASUS_CARD_TIMES), per frame: {:.1} sends of \
         {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it \
         reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching \
         too), {:.1} within {NEAR_GAP} bytes          behind it ({:.0} bytes between), {:.1} within \
         {CLOSE_GAP} ({:.1} KB between), {:.1} further; the first of          each send and those further make \
         {:.1} blocks",
        s[spot::SENDS],
        s[spot::COPIES],
        s[spot::BEHIND],
        s[spot::TOUCHING],
        s[spot::BOTH_TOUCH],
        s[spot::NEAR],
        s[spot::NEAR_BYTES],
        s[spot::CLOSE],
        s[spot::CLOSE_BYTES] / 1e3,
        s[spot::FAR],
        s[spot::SENDS] + s[spot::FAR],
    );
}
