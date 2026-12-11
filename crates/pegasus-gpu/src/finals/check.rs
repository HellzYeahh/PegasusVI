//! The check of the title's promise, per class
//! (`PEGASUS_STREAMED_FINAL_CHECK=1`, `PEGASUS_WCHEAP_FINAL_CHECK=1`): do a
//! final range's title bytes stay what its first copy saw?

use std::cell::RefCell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Mutex, OnceLock};

use super::{CLASS_COUNT, FinalKind, FinalRange, TitleReader, counts};

/// Each class's environment switch and the line logged when it is on,
/// indexed by `FinalKind as usize`.
const SWITCHES: [(&str, &str); CLASS_COUNT] = [
    (
        "PEGASUS_STREAMED_FINAL_CHECK",
        "checking streamed chunks (PEGASUS_STREAMED_FINAL_CHECK=1): every final range's title bytes are \
         hashed at its first copy and again, at most once a frame, whenever a copy skips it",
    ),
    (
        "PEGASUS_WCHEAP_FINAL_CHECK",
        "checking the write-combined heap (PEGASUS_WCHEAP_FINAL_CHECK=1): every final range's title bytes \
         are hashed at its first copy and again, at most once a frame, whenever a copy skips it; no title \
         lock is open on a final range, so a change means a write outside every lock seen",
    ),
];

/// Whether `kind` is checked; its switch is read once and remembered.
pub(crate) fn on(kind: FinalKind) -> bool {
    static DECIDED: [OnceLock<bool>; CLASS_COUNT] = [const { OnceLock::new() }; CLASS_COUNT];
    let slot = kind as usize;
    *DECIDED[slot].get_or_init(|| {
        let (switch, notice) = SWITCHES[slot];
        let chosen = pegasus_core::env::var_os(switch).is_some_and(|value| value == "1");
        if chosen {
            tracing::debug!("{notice}");
        }
        chosen
    })
}

/// One range's checksum and the check's bookkeeping for it.
#[derive(Default)]
pub(crate) struct State {
    /// From the first copy: unset yet, or set to `None` when the bytes
    /// could not be read.
    first: Mutex<Option<Option<u64>>>,
    /// One more than the frame of the last re-hash.
    last_frame: AtomicU64,
    /// Its mismatch has been logged.
    reported: AtomicBool,
}

/// A hash of title memory `[start, end)`, read the way a copy reads it;
/// `None` when a page of it is unreadable.
fn digest(kind: FinalKind, lo: usize, hi: usize) -> Option<u64> {
    thread_local! {
        static HASH_INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    let len = hi - lo;
    HASH_INPUT.with_borrow_mut(|input| {
        input.clear();
        input.resize(len, 0);
        super::announce_reader(TitleReader::PromiseCheck);
        if !crate::host::read_into(lo as *const u8, input) {
            return None;
        }
        counts::add(kind, counts::CHECK_BYTES, len as u64);
        let mut head = [0u8; 8];
        head.copy_from_slice(&blake3::hash(input).as_bytes()[..8]);
        Some(u64::from_le_bytes(head))
    })
}

/// A copy took bytes of `range` from title memory: its first hash is taken
/// now unless it has one.
pub(super) fn taken(range: &FinalRange) {
    if !on(range.class) {
        return;
    }
    let mut baseline = range
        .audit
        .first
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if baseline.is_none() {
        let hash = digest(range.class, range.lo, range.hi);
        if hash.is_none() {
            counts::ever_add(range.class, counts::EVER_UNREADABLE);
        }
        *baseline = Some(hash);
    }
}

/// A copy skipped bytes of `range`: at most once a frame, its bytes are
/// hashed again and compared with the first hash.
pub(super) fn passed(range: &FinalRange) {
    if !on(range.class) {
        return;
    }
    let stamp = crate::frame::frame_index() + 1;
    if range.audit.last_frame.swap(stamp, Relaxed) != stamp {
        again(range, "a copy passing over it");
    }
}

/// Hashes `range`'s title bytes again and compares with the first hash;
/// `prompt` says what led to it.
pub(super) fn again(range: &FinalRange, prompt: &'static str) {
    if !on(range.class) {
        return;
    }
    let first = *range
        .audit
        .first
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(Some(first)) = first else { return };
    counts::add(range.class, counts::CHECKS, 1);
    let Some(hash) = digest(range.class, range.lo, range.hi) else {
        return;
    };
    if hash == first {
        return;
    }
    // If the range ended while it was read (a lock opened, a release, a
    // placement), the new bytes may be the next legitimate write and say
    // nothing about this range. Our own writes end a range before they
    // happen (`super::written`), so a still-final range that changed was
    // written by someone else.
    if !super::still_final(range) || range.audit.reported.swap(true, Relaxed) {
        return;
    }
    let so_far = counts::ever_add(range.class, counts::EVER_CHANGED);
    let size = range.hi - range.lo;
    match range.class {
        FinalKind::StreamedChunk => tracing::warn!(
            address = format_args!("{:#x}", range.lo),
            title_address = format_args!("{:#x}", range.base),
            size,
            generation = range.epoch,
            ranges_so_far = so_far,
            "streamed chunks: title bytes of a final range changed after placement \
             (PEGASUS_STREAMED_FINAL_CHECK; logged once per range)"
        ),
        FinalKind::WriteCombined => tracing::warn!(
            address = format_args!("{:#x}", range.lo),
            buffer = format_args!("{:#x}", range.base),
            size,
            generation = range.epoch,
            made_final_by = range.event,
            its_callers = crate::writers::chain_text(&range.callers),
            found_at = prompt,
            ranges_so_far = so_far,
            "write-combined heap: title bytes of a final range changed while no title lock was open on it \
             (PEGASUS_WCHEAP_FINAL_CHECK; logged once per range)"
        ),
    }
}
