//! What the copy queue was given, counted between two frame lines, and the
//! copies themselves as callers hand them to [`super::Host::copy_send`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// What a copy on the copy queue carries; it only sorts the counts. The
/// classes are numbered from 0 in this order.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum SendKind {
    /// Bytes of the fed graphics heap (`crate::heapfeed`).
    HeapFeed,
    /// Bytes of a buffer object (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object,
    /// Bytes of a taken buffer (`crate::wcheap`, `crate::shadow::owned_sends`).
    TakenBuffer,
    /// Bytes of pieces (`crate::pieces`, [`super::Host::pieces_send`]).
    Pieces,
}

impl SendKind {
    /// Every class, in the order of their counters.
    const EVERY: [SendKind; COPY_CLASSES] = [
        SendKind::HeapFeed,
        SendKind::Object,
        SendKind::TakenBuffer,
        SendKind::Pieces,
    ];

    /// The places of this class's (copies, bytes) in [`COPY_COUNTS`].
    fn counters(self) -> [usize; 2] {
        let first = 2 * self as usize;
        [first, first + 1]
    }
}

/// How many kinds of [`SendKind`] there are.
pub(super) const COPY_CLASSES: usize = 4;

/// Since the last frame line: two counters per [`SendKind`] (copies sent,
/// their bytes), then the copy queue's lists ([`COPY_LIST_COUNT`], each one
/// `ExecuteCommandLists` call) and its fence signals ([`COPY_SIGNAL_COUNT`]).
pub(super) static COPY_COUNTS: [AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];

/// The list counter's place in [`COPY_COUNTS`].
pub(super) const COPY_LIST_COUNT: usize = COPY_COUNTS.len() - 2;

/// The signal counter's place in [`COPY_COUNTS`].
pub(super) const COPY_SIGNAL_COUNT: usize = COPY_COUNTS.len() - 1;

/// Set when copies went to the copy queue and its fence has not yet been
/// signalled behind them; the next host submission whose queue must wait
/// for them signals it ([`super::Host::behind_copies`]).
pub(super) static COPIES_UNSIGNALLED: AtomicBool = AtomicBool::new(false);

/// Monotonic count of copy-queue list batches booked since startup, paired with
/// [`COPY_SIGNALLED_SEQ`] and [`COPY_SIGNAL_LOCK`] so cross-thread callers
/// (`Host::native_book_submitted_ticket` + submission threads) serialize
/// `copy_queue.Signal` without ever losing a signal or racing `take_copy_wait`.
pub(super) static COPY_WORK_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_SIGNALLED_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_SIGNAL_LOCK: Mutex<()> = Mutex::new(());

/// Since the last frame line: host submissions put behind copies their queue
/// was not yet behind ([`super::Host::behind_copies`]), and how many of
/// those found the copy queue not yet there, so that a wait was queued.
pub(super) static COPY_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy for the copy queue: `bytes` bytes from byte `offset` of the upload
/// buffer `source` to byte `dest_at` of the buffer `dest` in the card's memory.
pub(crate) struct UploadCopy {
    pub(crate) class: SendKind,
    pub(crate) source: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) dest: ID3D12Resource,
    pub(crate) dest_at: u64,
    pub(crate) bytes: u64,
}

/// [`UploadCopy`] with borrowed buffers, so that a caller with many copies
/// does not take a COM reference for each.
pub(crate) struct UploadCopyRef<'a> {
    pub(crate) class: SendKind,
    pub(crate) source: &'a ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) dest: &'a ID3D12Resource,
    pub(crate) dest_at: u64,
    pub(crate) bytes: u64,
}

/// The copy queue's line in the report, per frame over `over_frames` frames:
/// copies and megabytes by [`SendKind`], lists, fence signals, and the
/// host submissions put behind it with those it had not reached. Takes
/// (and so clears) every counter, and says nothing when all were zero.
pub(crate) fn copy_line(over_frames: f64) {
    let counts = COPY_COUNTS
        .each_ref()
        .map(|counter| counter.swap(0, Ordering::Relaxed));
    let [behind, unreached] = COPY_WAITS
        .each_ref()
        .map(|counter| counter.swap(0, Ordering::Relaxed));
    if counts.iter().chain([&behind, &unreached]).all(|&n| n == 0) {
        return;
    }
    let each = |n: u64| n as f64 / over_frames;
    let [heap, objects, taken, pieces] = SendKind::EVERY.map(|class| {
        let [copies, bytes] = class.counters().map(|i| counts[i]);
        format!("{:.1} ({:.2})", each(copies), each(bytes) / 1e6)
    });
    let lists = each(counts[COPY_LIST_COUNT]);
    let signals = each(counts[COPY_SIGNAL_COUNT]);
    tracing::debug!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {heap}, of buffer objects {objects}, \
         of taken buffers {taken}, of pieces {pieces}; {lists:.1} lists, {signals:.1} fence signals; host \
         submissions put behind it {:.1}, of them {:.1} it had not reached",
        each(behind),
        each(unreached),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_class_owns_two_counters_ahead_of_the_list_and_signal_ones() {
        let places: Vec<usize> = SendKind::EVERY.iter().flat_map(|c| c.counters()).collect();
        assert_eq!(places, (0..2 * COPY_CLASSES).collect::<Vec<_>>());
        assert_eq!(COPY_LIST_COUNT, 2 * COPY_CLASSES);
        assert_eq!(COPY_SIGNAL_COUNT, 2 * COPY_CLASSES + 1);
    }
}
