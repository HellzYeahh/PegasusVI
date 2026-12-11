//! The reserved buffers' counts, per [`Purpose`], for the ray-tracing and geometry reports.

use super::{CLASSES, Purpose};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One class's counts. Alive now: reserved buffers, their bytes, bytes of chunks with memory,
/// chunks mapped. Since the start: buffers made whole in place of reserved ones, spans refused
/// for want of heap memory. Since the last report: chunks mapped and unmapped.
pub(super) struct ClassCounts {
    pub(super) buffers: AtomicU64,
    pub(super) reserved: AtomicU64,
    pub(super) held: AtomicU64,
    pub(super) mapped: AtomicU64,
    pub(super) whole: AtomicU64,
    pub(super) refused: AtomicU64,
    pub(super) maps: AtomicU64,
    pub(super) unmaps: AtomicU64,
}

static BY_CLASS: [ClassCounts; CLASSES] = [const {
    ClassCounts {
        buffers: AtomicU64::new(0),
        reserved: AtomicU64::new(0),
        held: AtomicU64::new(0),
        mapped: AtomicU64::new(0),
        whole: AtomicU64::new(0),
        refused: AtomicU64::new(0),
        maps: AtomicU64::new(0),
        unmaps: AtomicU64::new(0),
    }
}; CLASSES];

pub(super) fn of(class: Purpose) -> &'static ClassCounts {
    &BY_CLASS[class as usize]
}

impl ClassCounts {
    pub(super) fn made_whole(&self) {
        self.whole.fetch_add(1, Relaxed);
    }

    pub(super) fn span_refused(&self) {
        self.refused.fetch_add(1, Relaxed);
    }

    pub(super) fn buffer_made(&self, width: u64) {
        self.buffers.fetch_add(1, Relaxed);
        self.reserved.fetch_add(width, Relaxed);
    }

    pub(super) fn buffer_gone(&self, width: u64) {
        self.reserved.fetch_sub(width, Relaxed);
        self.buffers.fetch_sub(1, Relaxed);
    }

    pub(super) fn memory_taken(&self, bytes: u64) {
        self.held.fetch_add(bytes, Relaxed);
    }

    pub(super) fn memory_returned(&self, bytes: u64) {
        self.held.fetch_sub(bytes, Relaxed);
    }

    pub(super) fn chunk_mapped(&self) {
        self.mapped.fetch_add(1, Relaxed);
        self.maps.fetch_add(1, Relaxed);
    }

    /// A mapped chunk of `bytes` was mapped to NULL and its piece is on its way back.
    pub(super) fn chunk_unmapped(&self, bytes: u64) {
        self.mapped.fetch_sub(1, Relaxed);
        self.unmaps.fetch_add(1, Relaxed);
        self.held.fetch_sub(bytes, Relaxed);
    }
}

/// One class's figures as the reports show them.
#[cfg(feature = "diagnostics")]
pub(crate) struct SparseFigures {
    /// The tiled resources tier of the device, 0 when it has none or was not asked yet.
    pub(crate) tiled_tier: i32,
    /// Alive now: reserved buffers, their width in bytes, the bytes of their chunks that have
    /// memory (taken or mapped), and the chunks mapped.
    pub(crate) live_buffers: u64,
    pub(crate) reserved_bytes: u64,
    pub(crate) held_bytes: u64,
    pub(crate) mapped_chunks: u64,
    /// Counted from the start: whole buffers made where reserved ones were asked for, and
    /// spans refused because no heap memory could be had.
    pub(crate) whole_buffers: u64,
    pub(crate) refused_spans: u64,
    /// Counted since the previous report: chunk mappings and unmappings.
    pub(crate) chunk_maps: u64,
    pub(crate) chunk_unmaps: u64,
}

/// [`SparseFigures`] of `class`; the report takes the maps and unmaps since the last one.
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(kind: Purpose) -> SparseFigures {
    let now = of(kind);
    SparseFigures {
        tiled_tier: super::tier::known().max(0),
        live_buffers: now.buffers.load(Relaxed),
        reserved_bytes: now.reserved.load(Relaxed),
        held_bytes: now.held.load(Relaxed),
        mapped_chunks: now.mapped.load(Relaxed),
        whole_buffers: now.whole.load(Relaxed),
        refused_spans: now.refused.load(Relaxed),
        chunk_maps: now.maps.swap(0, Relaxed),
        chunk_unmaps: now.unmaps.swap(0, Relaxed),
    }
}
