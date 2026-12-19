//! What a copy can tell about itself without changing anything: where a
//! title address falls in it, how much of it is left past an address, and
//! which sort of copy it is.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS;

use super::{NOT_WATCHED, Shadow};
use crate::copyback::readbacks::TrackedReadback;

/// Host buffers in the card's memory are made in whole 64 KiB lines.
pub(super) const LINE: u64 = 1 << 16;

/// The read-only views callers ask of a copy, one rule each over its
/// fields. Every rule reads the copy through `$copy`.
macro_rules! views {
    ($($(#[$meta:meta])* $name:ident($copy:ident) -> $answer:ty => $rule:expr;)*) => {
        impl Shadow {
            $(
                $(#[$meta])*
                pub(crate) fn $name(&self) -> $answer {
                    let $copy = self;
                    $rule
                }
            )*
        }
    };
}

views! {
    /// The title's memory under this copy did not answer the write watch,
    /// so each refresh takes all of the range it is asked for.
    unwatched(c) -> bool => c.watched.load(Ordering::Relaxed) == NOT_WATCHED;

    /// Asking this copy for a list only has to keep it alive in that list
    /// (`HostList::hold_copy`): nothing is refreshed and, outside
    /// diagnostics builds, nothing else is noted, so a whole heap batch can
    /// be held with one clone.
    #[inline]
    is_pure_held(c) -> bool => !cfg!(feature = "diagnostics") && c.gpu_only && c.buffer_object.is_none();

    /// The copy covers no buffer, only a window of loose title memory.
    #[cfg(feature = "diagnostics")]
    window(c) -> bool => c.window;

    /// The host buffer is the layer's to keep and the list only holds it:
    /// card memory the GPU owns, a pieces buffer, a buffer object's upload
    /// target and the fed heap alike.
    only_held(c) -> bool => c.gpu_only;

    /// This is a buffer of pieces (`crate::pieces`).
    pieces_buffer(c) -> bool => c.pieces_slots;

    /// The bytes belong to the GPU: the card buffer is their only home. A
    /// buffer object's copy and the fed heap look the same from outside but
    /// title memory still holds their truth, so they say no.
    owned(c) -> bool => c.gpu_only && c.buffer_object.is_none() && !c.heap_fed;

    /// This is the title's graphics heap kept in the card's memory
    /// (`crate::heapfeed`).
    fed(c) -> bool => c.heap_fed;

    /// Shader writes to this copy stay in its card buffer: there is nothing
    /// to declare, compare or send back. True of the fed heap.
    writes_stay(c) -> bool => c.heap_fed;

    /// The copy belongs to a buffer object of `crate::bufobj`.
    uploaded(c) -> bool => c.buffer_object.is_some();

    /// The copy can show its bytes through buffers placed further along
    /// its own heap ([`Shadow::on_element`]).
    has_grids(c) -> bool => c.grid.is_some();

    /// Whether `buffer` is a placed resource inside the shared alias pool heap
    /// (`crate::poolheap`), where distinct `ID3D12Resource`s may alias the same memory.
    #[inline]
    pool_placed(c) -> bool => c.pool_placed;

    /// Another distinct `ID3D12Resource` can alias this copy's underlying heap
    /// memory (either another placed buffer in `crate::poolheap` or an offset
    /// grid buffer from [`Shadow::on_element`]). Scoped single-resource barriers
    /// cannot synchronize accesses made through aliased resources.
    may_alias(c) -> bool => c.pool_placed || c.grid.is_some();

    /// Shaders see this copy in the card's memory while the CPU fills a
    /// twin in the PC's memory.
    carded(c) -> bool => c.card.is_some();

    /// The readback of `crate::copyback` this copy serves, if any.
    readback(c) -> Option<&Arc<TrackedReadback>> => c.copyback.as_ref();

    /// Diagnostics: the buffer object behind the copy, if any.
    #[cfg(feature = "diagnostics")]
    object(c) -> Option<&Arc<crate::bufobj::BufferObject>> => c.buffer_object.as_ref();

    /// The write-only CPU pointer into a fed heap placed in `GPU_UPLOAD`
    /// memory, if it is there. Nothing reads through it.
    #[inline]
    bar_write_ptr(c) -> Option<*mut u8> => c.bar_pointer;

    /// A number given to this copy alone (see the field).
    #[allow(dead_code)]
    id(c) -> u64 => c.id;

    /// The copy's first title address and its byte count.
    span(c) -> (u64, u64) => (c.start, c.len);

    /// Diagnostics: a short word for where shaders find the copy: a pieces
    /// buffer, a buffer object's, the fed heap, card memory the GPU owns, a
    /// card side with a PC twin, card memory the CPU maps, and in the PC's
    /// memory a window ("pcw") or a buffer's copy ("pcb").
    #[cfg(feature = "diagnostics")]
    placement(c) -> &'static str => {
        let tests = [
            (c.pieces_slots, "pieces"),
            (c.buffer_object.is_some(), "uploaded"),
            (c.heap_fed, "fed"),
            (c.gpu_only, "owned"),
            (c.card.is_some(), "card"),
            (c.bar_mapped, "mapped"),
            (c.window, "pcw"),
        ];
        tests.into_iter().find_map(|(holds, word)| holds.then_some(word)).unwrap_or("pcb")
    };
}

impl Shadow {
    /// The copy mirrors title memory, which stays the truth: refreshes,
    /// declarations and merges apply. Card-only copies say no.
    pub(super) fn mirrored(&self) -> bool {
        !self.gpu_only
    }

    /// The title addresses the copy covers, as `[first, past the last)`.
    pub(super) fn ends(&self) -> (usize, usize) {
        let first = self.start as usize;
        (first, first + self.len as usize)
    }

    /// `[lo, hi)` of title memory cut down to the copy, or `None` when
    /// nothing of it is left.
    pub(super) fn clip(&self, lo: usize, hi: usize) -> Option<(usize, usize)> {
        let (first, past) = self.ends();
        let cut = (lo.max(first), hi.min(past));
        (cut.0 < cut.1).then_some(cut)
    }

    /// `bytes` from title address `at`, cut to the copy and given as
    /// offsets into it. Never inverted: past the end both are the copy's
    /// length, before the start both are 0.
    pub(super) fn inside(&self, at: usize, bytes: usize) -> (usize, usize) {
        let (first, past) = self.ends();
        let lo = at.clamp(first, past);
        let hi = (at + bytes).clamp(lo, past);
        (lo - first, hi - first)
    }

    /// The offset of title address `title_va` from the copy's first byte.
    pub(crate) fn offset(&self, title_va: u64) -> u64 {
        title_va - self.start
    }

    /// Where the host GPU sees title address `title_va`.
    pub(crate) fn gpu(&self, title_va: u64) -> u64 {
        self.offset(title_va) + self.gpu
    }

    /// The offset of `title_va` when the copy holds it.
    pub(crate) fn offset_in(&self, title_va: u64) -> Option<u64> {
        let into = title_va.checked_sub(self.start)?;
        (into < self.len).then_some(into)
    }

    /// Title bytes the copy still covers from `title_va` on.
    pub(crate) fn left(&self, title_va: u64) -> u64 {
        (self.len + self.start).saturating_sub(title_va)
    }

    /// Host bytes from `title_va` to the end of the host buffer. A buffer
    /// made in whole lines (the card-only copies) reaches past the title's
    /// last byte, which leaves room for views the host aligns to 256.
    pub(crate) fn room(&self, title_va: u64) -> u64 {
        let host_bytes = match self.gpu_only {
            true => self.len.next_multiple_of(LINE),
            false => self.len,
        };
        (host_bytes + self.start).saturating_sub(title_va)
    }

    /// The width and creation flags of the host buffer, which bound and
    /// type every view made on it. Read from the buffer once and remembered.
    pub(crate) fn host_shape(&self) -> (u64, D3D12_RESOURCE_FLAGS) {
        let ask_buffer = || {
            // SAFETY: the copy keeps its buffer alive.
            let described = unsafe { self.buffer.GetDesc() };
            (described.Width, described.Flags)
        };
        *self.host_shape.get_or_init(ask_buffer)
    }

    /// Claims frame `frame`'s one whole refresh of an unwatched copy for the
    /// heap pass of `crate::draw::State::heap_buffers`: yes when no claim for
    /// this frame or a later one was made yet.
    #[inline]
    pub(crate) fn claim_whole_refresh(&self, frame: u64) -> bool {
        let newer = |claimed: u64| (claimed == u64::MAX || claimed < frame).then_some(frame);
        self.last_whole_frame
            .try_update(Ordering::Relaxed, Ordering::Relaxed, newer)
            .is_ok()
    }
}

/// Adds `by` to a counter.
pub(super) fn tally(slot: &AtomicU64, by: u64) {
    slot.fetch_add(by, Ordering::Relaxed);
}
