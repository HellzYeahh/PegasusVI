//! After a submission that was waited for has run: what its shaders may
//! have written to host copies goes back into title memory, and the
//! texels its read-backs fetched go to the title's buffers.
//!
//! A submission sent ahead does neither here; its flight's landing does
//! (`relay`, `line`).

use std::collections::hash_map::Entry;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{COPY_BACK, Declared, FastMap, HostList, Step};
use crate::shadow::Shadow;

/// A byte range of title addresses, end excluded.
type Span = (usize, usize);

/// Adds `span` under `key` in `book`: a new entry (made by `new_owner`,
/// its place noted in `slots`) the first time `key` is seen, else to that
/// entry's spans unless an equal span is already there. Entries keep the
/// order their keys were first seen in.
pub(super) fn push_declared_range<T, F>(
    book: &mut Vec<(T, Vec<Span>)>,
    slots: &mut FastMap<usize, usize>,
    key: usize,
    new_owner: F,
    span: Span,
) where
    F: FnOnce() -> T,
{
    match slots.entry(key) {
        Entry::Occupied(slot) => {
            let known = &mut book[*slot.get()].1;
            if known.iter().all(|&seen| seen != span) {
                known.push(span);
            }
        }
        Entry::Vacant(slot) => {
            slot.insert(book.len());
            let first = Vec::from([span]);
            book.push((new_owner(), first));
        }
    }
}

/// What the shaders of `runs` may write, by host copy, as the lists
/// declared it: their `Step::GpuWrite`s, then the ranges their card copies
/// write ([`super::copies_on_card`]). Each list's locks are taken one at a time
/// and let go before the next (a submission may name a list twice).
pub(super) fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut by_copy: Vec<Declared> = Vec::new();
    let mut slots: FastMap<usize, usize> = FastMap::default();
    let mut declare = |copy: &Arc<Shadow>, start: usize, bytes: usize| {
        let span = (start, start + bytes);
        let owner = || Arc::clone(copy);
        let key = Arc::as_ptr(copy) as usize;
        push_declared_range(&mut by_copy, &mut slots, key, owner, span);
    };
    for list in runs {
        {
            let recorded = list.deferred();
            for step in recorded.copies.iter() {
                if let Step::GpuWrite(copy, start, bytes) = step {
                    declare(copy, *start, *bytes);
                }
            }
        }
        let card = list
            .card_declared
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (copy, start, bytes) in card.iter() {
            declare(copy, *start, *bytes);
        }
    }
    by_copy
}

/// Once `list` has run: what its read-backs brought into buffers of ours
/// goes to the title (`HostList::defer_read_back`): texture read-backs
/// through `crate::copyback`, readback-heap ones through its `readbacks`,
/// and row copies straight into title memory here.
///
/// A submission that is waited for calls this itself; a flight's landing
/// calls it for each of its lists.
pub(super) fn read_backs(list: &HostList) {
    // Take texture and readback queues under a single lock acquisition,
    // running diagnostics and recording whether any row backs exist.
    let (texture_reads, heap_reads, has_row_backs) = {
        let mut recorded = list.deferred();
        #[cfg(feature = "diagnostics")]
        recorded.heap_constants.compare_after_finish();
        (
            std::mem::take(&mut recorded.texture_backs),
            std::mem::take(&mut recorded.readback_backs),
            !recorded.backs.is_empty(),
        )
    };
    if !texture_reads.is_empty() {
        crate::copyback::ran(texture_reads);
    }
    if !heap_reads.is_empty() {
        crate::copyback::readbacks::land(heap_reads);
    }
    if has_row_backs {
        let recorded = list.deferred();
        for (buffer, title, [row_bytes, row_count, title_pitch]) in recorded.backs.iter() {
            copy_rows(
                buffer,
                *title as *mut u8,
                *row_bytes,
                *row_count,
                *title_pitch,
            );
        }
    }
}

/// Copies `rows` rows of `bytes` each from the mapped read-back `buffer`
/// (rows 256-byte aligned, as the card wrote them) to `title`, rows
/// `pitch` apart. Nothing if the buffer cannot be mapped.
fn copy_rows(buffer: &ID3D12Resource, title: *mut u8, bytes: usize, rows: usize, pitch: usize) {
    let stride = bytes.next_multiple_of(256);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: a read-back buffer of ours that the list wrote and that has
    // run; the title's destination holds every row (checked when the copy
    // was recorded).
    unsafe {
        if buffer.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        let source = mapped.cast::<u8>().cast_const();
        for nth in 0..rows {
            std::ptr::copy_nonoverlapping(source.add(nth * stride), title.add(nth * pitch), bytes);
        }
        buffer.Unmap(0, None);
    }
}

/// Once the card has run what declared `back`: the bytes its shaders
/// changed in those ranges go into title memory, and every range is then
/// given up.
///
/// Ranges of a copy are sorted and those that overlap or touch joined, so
/// each byte is compared once: the world declares dozens of nearly equal
/// views of its 174 MB heap, and comparing each whole cost gigabytes a
/// frame. Ranges with a gap between them stay apart, since the gap was not
/// given to shaders (no snapshot holds it). All spans are scanned for
/// changed pieces first (on several threads), then merged in order.
pub(super) fn hand_back(back: &[Declared]) {
    let _zone = pegasus_tracy::zone!("write back what shaders changed");
    let mut spans: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    let mut sorted: Vec<(usize, usize)> = Vec::new();
    for (copy, ranges) in back {
        if copy.carded() {
            // Written back already (`Host::card_back`).
            continue;
        }
        sorted.clear();
        sorted.extend_from_slice(ranges);
        sorted.sort_unstable();
        // The span being grown; pushed once a range starts past its end.
        let mut open: Option<(usize, usize)> = None;
        for &(start, end) in &sorted {
            open = match open {
                Some((from, to)) if start <= to => Some((from, to.max(end))),
                Some((from, to)) => {
                    spans.push((Arc::clone(copy), from, to));
                    Some((start, end))
                }
                None => Some((start, end)),
            };
        }
        if let Some((from, to)) = open {
            spans.push((Arc::clone(copy), from, to));
        }
    }
    #[cfg(feature = "diagnostics")]
    let scan_from = std::time::Instant::now();
    let changed = crate::shadow::find_all(&spans);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::BackScanUs,
        scan_from.elapsed().as_micros() as u64,
    );
    for ((copy, start, end), pieces) in spans.iter().zip(changed) {
        let merged = copy.copy_back_with(*start, end - start, pieces);
        COPY_BACK[1].fetch_add(merged as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*start, end - start, merged);
    }
    // Every declared range is done with, written back here or before.
    for (copy, ranges) in back {
        copy.copy_back_done(ranges);
    }
}
