//! Byte-level comparison and the merge of what shaders wrote back into
//! title memory.
//!
//! The merge has one hard rule: title memory receives only the bytes the
//! card changed and the title does not already hold. Bytes between those
//! runs are never written back, not even with the value just read, because
//! a title thread may store to them between our read and our write and
//! nothing serialises the two (writes to write-watched memory do not fault).

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

/// Width of the block compared at once while searching for a difference;
/// a fixed-size slice compare becomes a pair of vector compares.
const BLOCK: usize = 32;

/// Index of the first unequal byte of `a` and `b`; only their shared
/// prefix is compared.
pub(super) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let shared = a.len().min(b.len());
    let (a, b) = (&a[..shared], &b[..shared]);
    let whole = shared - shared % BLOCK;
    let block = (0..whole)
        .step_by(BLOCK)
        .find(|&at| a[at..at + BLOCK] != b[at..at + BLOCK]);
    let scan_from = block.unwrap_or(whole);
    let scan_to = block.map_or(shared, |at| at + BLOCK);
    (scan_from..scan_to).find(|&i| a[i] != b[i])
}

/// Index of the last unequal byte of `a` and `b`; only their shared
/// prefix is compared.
pub(super) fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let shared = a.len().min(b.len());
    let (a, b) = (&a[..shared], &b[..shared]);
    let whole = shared - shared % BLOCK;
    let tail = (whole..shared).rev().find(|&i| a[i] != b[i]);
    if tail.is_some() {
        return tail;
    }
    let at = (0..whole)
        .step_by(BLOCK)
        .rev()
        .find(|&at| a[at..at + BLOCK] != b[at..at + BLOCK])?;
    (at..at + BLOCK).rev().find(|&i| a[i] != b[i])
}

/// The maximal runs `(offset, bytes)` over the shared length of `now` and
/// `was` in which every byte differs, ascending.
pub(super) fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let shared = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut at = 0;
    loop {
        // Skip equal bytes in 32-byte SIMD chunks, then 8-byte words, then bytes.
        while at + BLOCK <= shared && now[at..at + BLOCK] == was[at..at + BLOCK] {
            at += BLOCK;
        }
        while at + 8 <= shared && now[at..at + 8] == was[at..at + 8] {
            at += 8;
        }
        while at < shared && now[at] == was[at] {
            at += 1;
        }
        if at == shared {
            return runs;
        }
        let begin = at;
        while at < shared && now[at] != was[at] {
            at += 1;
        }
        runs.push((begin, at - begin));
    }
}

/// Folds what the card changed in one stretch into `title`.
///
/// `now` is the stretch as the card holds it now, `was` the reference the
/// card started from (a snapshot, or the CPU side of a card copy), `title`
/// what title memory held when just read. For each run where the card
/// changed bytes and the title does not already hold them, `title` takes
/// the card's bytes and the run, shifted by `at`, is appended to `runs`.
/// Nothing else of `title` changes, so a byte the title wrote and the card
/// did not keeps the title's value. Nothing is stored into the card side
/// here; callers own that.
pub(super) fn merge_piece(
    now: &[u8],
    was: &[u8],
    title: &mut [u8],
    at: usize,
    runs: &mut Vec<(usize, usize)>,
) {
    for (offset, n) in changed_runs(now, was) {
        let span = offset..offset + n;
        if title[span.clone()] == now[span.clone()] {
            continue;
        }
        title[span.clone()].copy_from_slice(&now[span]);
        runs.push((offset + at, n));
    }
}

/// The CPU-side merge of one 64 KiB piece that differs from its snapshot.
///
/// `host` is the copy's piece and `old` its snapshot. Only the stretch from
/// the first to the last differing byte is read from title memory: `read`
/// fills `title` (resized to that stretch) given the stretch's offset in
/// the piece, and returns false if title memory is not there. The card's
/// changes are merged into `title` ([`merge_piece`]) and the copy then takes
/// the merged bytes, so a title write seen by the read is not lost from the
/// copy. Returns the stretch's offset when some run must be stored into
/// title memory, with `runs` (offsets within the stretch) filled.
pub(super) fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<usize> /* the stretch's offset */ {
    let lo = first_difference(host, old)?;
    let hi = last_difference(host, old).map_or(lo + 1, |last| last + 1);
    title.clear();
    title.resize(hi - lo, 0);
    if !read(lo, title.as_mut_slice()) {
        return None;
    }
    runs.clear();
    let stretch = &mut host[lo..hi];
    merge_piece(stretch, &old[lo..hi], title, 0, runs);
    stretch.copy_from_slice(title);
    if runs.is_empty() { None } else { Some(lo) }
}

/// Diagnostics since the last frame-rate line, of [`store_runs`]: calls,
/// runs, bytes from each call's first run to its last, bytes stored.
#[cfg(feature = "diagnostics")]
pub(super) static STORED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Writes the runs of a merge into title memory: each `(offset, bytes)` of
/// `runs` (ascending) is taken from `bytes` and written at title address
/// `start + offset`.
///
/// All runs are written inside one [`crate::watch::our_write`] over their
/// cover (first run's first byte to last run's last), so the notices of our
/// write and the opening of guarded blocks happen once. The bytes between
/// runs are not written, so only pages holding runs are marked written by
/// the kernel. Returns the bytes stored.
pub(super) fn store_runs(start: usize, bytes: &[u8], runs: &[(usize, usize)]) -> usize {
    let Some(&(lo, _)) = runs.first() else {
        return 0;
    };
    let hi = runs.last().map_or(lo, |&(at, n)| at + n);
    crate::watch::our_write(start + lo, hi - lo, || {
        for &(offset, n) in runs {
            let src = bytes[offset..offset + n].as_ptr();
            crate::host::write_mapped((start + offset) as *mut u8, src, n);
        }
    });
    let written = runs.iter().fold(0, |sum, run| sum + run.1);
    #[cfg(feature = "diagnostics")]
    {
        let tallies = [1, runs.len(), hi - lo, written];
        for (slot, add) in STORED.iter().zip(tallies) {
            slot.fetch_add(add as u64, Ordering::Relaxed);
        }
    }
    written
}
