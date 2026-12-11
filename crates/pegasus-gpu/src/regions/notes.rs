//! What still goes through title memory where the GPU owns it: refused or
//! fallen-back work, windows over taken buffers, and reads of bytes the GPU
//! no longer keeps there. Counted in every build.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::{panic::Location, sync::Mutex};

/// Kinds of work that went through title memory the GPU owns: left undone,
/// or done there because nothing else can be. [`REFUSALS`] says each in
/// words; `PartOverTaken` is a window outside buffers made partly over a taken
/// buffer, `WindowBefore` one that lay over a buffer as it was taken, and
/// `CopyPart` a title copy with a side partly in memory the GPU owns.
#[derive(Clone, Copy)]
pub(crate) enum FellBack {
    RectLists,
    Readbacks,
    PipeWrites,
    Constants,
    Copy,
    Window,
    PartOverTaken,
    WindowAtTake,
    CopyStraddles,
}

/// Each [`FellBack`] kind in words, in the enum's order.
pub(super) const REFUSALS: [&str; 9] = [
    "rectangle lists with vertices there were not drawn",
    "read backs into it were not made (a pitch or offset the host cannot copy to)",
    "bottom-of-pipe writes into it went to title memory only",
    "constants in it were read from title memory (the list had no room on the card)",
    "title copies over it were not made (no host copy)",
    "windows of title memory outside buffers were made in it",
    "windows of title memory were made partly over a taken buffer (mirrored, so their bytes there are title memory's)",
    "windows of title memory lay over a buffer already when it was taken (mirrored as before)",
    "title copies partly over it were made in title memory (a side neither wholly the GPU's nor wholly not)",
];

/// How many of each [`FellBack`] kind since the start.
pub(super) static REFUSALS_SEEN: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Reads of a kind that are said one by one before only those that double
/// the count are.
const SAID_SINGLY: u64 = 16;

fn worth_saying(nth: u64) -> bool {
    nth <= SAID_SINGLY || nth.is_power_of_two()
}

pub(super) fn refused(what: FellBack, addr: usize, size: usize) {
    if REFUSALS_SEEN[what as usize].fetch_add(1, Relaxed) > 0 {
        return;
    }
    tracing::warn!(
        addr = format_args!("{addr:#x}"),
        size,
        "memory the GPU owns: {said} (said once; diagnostics builds count these per reservation)",
        said = REFUSALS[what as usize],
    );
}

pub(super) fn window_over_taken(
    addr: usize,
    size: usize,
    origin: usize,
    span: usize,
    by: &'static Location<'static>,
) {
    let count = REFUSALS_SEEN[FellBack::PartOverTaken as usize].fetch_add(1, Relaxed) + 1;
    tracing::debug!(
        addr = format_args!("{addr:#x}"),
        size,
        over = format_args!("{origin:#x}+{span:#x}"),
        by = %by,
        count,
        "memory the GPU owns: a window of title memory outside buffers covers part of a buffer the GPU owns \
         (no harm unless an ask through the window reads that part)"
    );
}

/// Stale reads: reads by the layer of title memory inside taken buffers.
pub(super) struct Stale {
    pub(super) reads: AtomicU64,
    pub(super) bytes: AtomicU64,
    /// The same since the last frame line took them.
    pub(super) frame_reads: AtomicU64,
    pub(super) frame_bytes: AtomicU64,
}

pub(super) static STALE: Stale = Stale {
    reads: AtomicU64::new(0),
    bytes: AtomicU64::new(0),
    frame_reads: AtomicU64::new(0),
    frame_bytes: AtomicU64::new(0),
};

/// Stale reads per place in the layer they were made from.
struct Reader {
    from: &'static Location<'static>,
    seen: u64,
    bytes: u64,
}

static READERS: Mutex<Vec<Reader>> = Mutex::new(Vec::new());

pub(super) fn stale_read(addr: usize, size: usize, from: &'static Location<'static>) {
    let bytes = size as u64;
    for (counter, add) in [
        (&STALE.reads, 1),
        (&STALE.bytes, bytes),
        (&STALE.frame_reads, 1),
        (&STALE.frame_bytes, bytes),
    ] {
        counter.fetch_add(add, Relaxed);
    }
    let count = {
        let mut readers = READERS.lock().unwrap_or_else(|e| e.into_inner());
        let index = match readers.iter().position(|r| std::ptr::eq(r.from, from)) {
            Some(index) => index,
            None => {
                readers.push(Reader {
                    from,
                    seen: 0,
                    bytes: 0,
                });
                readers.len() - 1
            }
        };
        let reader = &mut readers[index];
        reader.seen += 1;
        reader.bytes += bytes;
        reader.seen
    };
    if worth_saying(count) {
        tracing::error!(
            addr = format_args!("{addr:#x}"),
            size,
            by = %from,
            count,
            frame = crate::frame::frame_index(),
            buffers = %super::owned::taken_met(addr, size),
            "title memory was read inside a buffer the GPU owns: those bytes are not the ones the GPU holds \
             (each reader's first 16 are said, then every one that doubles its count)"
        );
    }
}

/// Every reader of stale bytes since the start with its reads and bytes,
/// the most bytes first.
pub(super) fn stale_readers() -> Vec<(String, u64, u64)> {
    let readers = READERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut list: Vec<(String, u64, u64)> = readers
        .iter()
        .map(|r| (r.from.to_string(), r.seen, r.bytes))
        .collect();
    list.sort_by_key(|r| std::cmp::Reverse(r.2));
    list
}
