//! Reserved buffers whose card memory follows their use. Three kinds of buffer need an address
//! range that never moves but are only ever used in part: ray tracing's structure memory and
//! its pool of positions (`crate::rt`), and the buffers that hold streamed geometry's pieces
//! (`crate::pieces`).
//!
//! # Shape
//!
//! A [`Reserved`] is a D3D12 reserved buffer (`CreateReservedResource`): its whole size is
//! address range, and card memory is mapped under it one chunk at a time, a chunk being a whole
//! number of 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges are counted
//! in tiles, not bytes; a reserved resource may take its tiles from several heaps). A chunk's
//! memory is a piece of a card heap from `crate::heaps` ([`crate::heaps::TileRun`]), counted in
//! the memory account (`crate::hostmem`, the pool of the buffer's [`Purpose`]) for as long as the
//! chunk holds it. Buffers are row-major whether reserved or not, so a byte sits at the same
//! offset as in a whole buffer.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below that
//! they cannot be used at all, not even for buffers. There, or when creation fails,
//! [`Reserved::make`] returns nothing and the caller makes a whole buffer instead (`tier`).
//!
//! # Chunks and spans
//!
//! A fresh reserved resource maps nothing, and on tier 1 reading or writing an unmapped tile is
//! undefined, so nothing may touch a chunk without memory. Whatever uses bytes of a buffer
//! holds a [`ChunkHold`] of them ([`Reserved::span`]): each chunk in it counts one more user, and a
//! chunk without memory takes its piece of a heap right then, so that a shortage is known while
//! the work can still be refused. Dropping the span counts the users down. A chunk is either
//! without memory, taken (it has its piece, its mapping not yet sent), or mapped. A taken chunk
//! whose last user goes gives its piece back at once, since no queue maps it yet. A mapped
//! chunk left without users for [`IDLE_US`] is unmapped, so a structure freed and another built
//! in its place a frame later costs no queue work.
//!
//! # Acceleration structures
//!
//! The ray-tracing specification forbids a tile mapped into an acceleration structure buffer
//! and another buffer at once, so a piece belongs to one buffer at a time: it returns to the
//! heaps only after its mapping to NULL has run (`send`), and a buffer that ends maps its
//! chunks to NULL before its pieces go. Mapping a tile into or out of such a buffer invalidates
//! its contents, so a chunk is mapped before the first build into it and unmapped only when no
//! user, and so no structure, lies in it.
//!
//! # Queue work
//!
//! [`send`] runs from `Host::submit` beside the layer's other sends, ahead of the submission's
//! lists and under the submission lock. Every taken chunk is mapped on the graphics queue, and
//! that send is marked so that every compute submission from then on goes behind it. Every
//! chunk to unmap is mapped to NULL there too, behind every compute flight in the air, and its
//! piece returns once the submission has finished (`crate::host::retire`). All of a buffer's
//! mappings go to that one queue, so they run in the order they were decided. A span taken
//! while a list is recorded has its chunks mapped at the start of the next submission, ahead of
//! its lists; the list itself is submitted then or later, behind the mapping in the graphics
//! queue's order or by the compute queue's wait for the sends.
//!
//! The pieces' buffers ([`Purpose::Geometry`]) are also written from the copy queue (a piece's
//! bytes going up, `Host::pieces_send`), which nothing above orders against the graphics
//! queue. So every send that maps a chunk of theirs is followed by a signal of their own fence
//! on the graphics queue (`Host::tiles_mapped_on_graphics`), and the copy queue waits for it before
//! that submission's copies and every later one (`Host::copies_wait_for_tiles`). Unmapping needs
//! no such wait: a chunk is unmapped only when no piece holds it, and a piece that takes it
//! later maps it anew behind the unmapping on the same queue. A copy queued for a piece that
//! was released since may run with its chunk unmapped; that is harmless because these buffers
//! are reserved only from tier 2, where writes to NULL tiles are dropped and reads return zero
//! (a read rounded up past a piece's end may reach a chunk without memory).
//!
//! # Lock order
//!
//! The registry's lock is taken under any of `crate::rt`'s locks (dropping a span with the
//! record of a structure, with a range of the positions' pool, with what a top level holds or
//! with what a heap slot shows) and under `crate::pieces`' state (a piece's span taken or
//! dropped), never before them. Under it only the heaps' lock is taken (a chunk's piece taken or returned), and
//! under that one the list of made objects (`crate::made`, for a new heap). The submission lock
//! is held around [`send`] and never taken under the registry's; nothing is retired under it.

mod counts;
mod queue;
mod registry;
mod tier;

use crate::hostmem::HostPool as MemoryPool;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES,
    D3D12_TILED_RESOURCES_TIER_1, D3D12_TILED_RESOURCES_TIER_2, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

#[cfg(feature = "diagnostics")]
pub(crate) use counts::counts;
pub(crate) use queue::send;

/// One D3D12 tile, in bytes.
const TILE: u64 = 0x1_0000;
const _: () = assert!(TILE == D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64);

/// How long a mapped chunk stays mapped with no user before it is unmapped, in microseconds.
const IDLE_US: u64 = 2 * 1_000_000;

/// What a buffer is for: its counts, its memory pool and the tier it needs.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Purpose {
    /// Ray tracing's pool of vertex positions.
    Positions,
    /// The title's acceleration structure memory.
    Structures,
    /// The buffers that hold streamed geometry's pieces.
    Geometry,
}

/// The number of classes.
const CLASSES: usize = Purpose::Geometry as usize + 1;

impl Purpose {
    /// The memory account pool its chunks' memory is counted in.
    fn pool(self) -> MemoryPool {
        if self == Purpose::Geometry {
            MemoryPool::Geometry
        } else {
            MemoryPool::RayTracing
        }
    }

    /// The lowest tiled resources tier a buffer of this class is reserved at: tier 1 where
    /// nothing ever touches an unmapped chunk, tier 2 for the pieces' buffers, where a late
    /// write or a rounded-up read may (see "Queue work" above).
    fn least_tier(self) -> i32 {
        let needed = if self == Purpose::Geometry {
            D3D12_TILED_RESOURCES_TIER_2
        } else {
            D3D12_TILED_RESOURCES_TIER_1
        };
        needed.0
    }
}

/// A reserved buffer, mapped where it is used. Its memory goes when the last holder lets it
/// go: its owner and every [`ChunkHold`] of it.
pub(crate) struct Reserved {
    id: u64,
    buffer: ID3D12Resource,
    width: u64,
    /// The bytes of one chunk: whole tiles.
    chunk_bytes: u64,
    kind: Purpose,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl core::marker::Send for Reserved {}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl core::marker::Sync for Reserved {}

/// Chunks `first` to `last` of a [`Reserved`] in use: mapped from the next submission on, and
/// kept mapped while the span is held.
pub(crate) struct ChunkHold {
    owner: Arc<Reserved>,
    first_chunk: u32,
    last_chunk: u32,
}

/// Counts a whole buffer of `kind` made where a reserved one was asked for.
pub(crate) fn whole(kind: Purpose) {
    counts::of(kind).made_whole();
}

/// `size` bytes (at least one) rounded up to whole chunks of `chunk` bytes; `None` for a
/// chunk of 0 or a width past the top of u64.
fn chunk_width(size: u64, per_chunk: u64) -> Option<u64> {
    if per_chunk == 0 {
        return None;
    }
    let short = size.max(1) % per_chunk;
    if short == 0 {
        Some(size.max(1))
    } else {
        size.max(1).checked_add(per_chunk - short)
    }
}

/// The chunks, first and last, that `len` bytes at `at` touch in a buffer of `width` bytes:
/// clipped to the buffer, a use of no bytes still holding the byte at `at`, and a length past
/// the top of u64 reaching the buffer's end rather than wrapping. `None` from the buffer's end
/// on.
fn chunk_range(width: u64, per_chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if per_chunk == 0 || at >= width {
        return None;
    }
    let past = width.min(at.saturating_add(len.max(1)));
    let first = at / per_chunk;
    let last = (past - 1) / per_chunk;
    Some((first as u32, last as u32))
}

impl Reserved {
    /// A reserved buffer of `size` bytes (in chunks of `chunk_bytes`, whole tiles), starting in
    /// `state`, with unordered access and nothing mapped. `None` below the tiled resources tier
    /// its kind needs, or when creation fails (logged the first time), and the caller then
    /// makes a whole buffer.
    pub(crate) fn make(
        size: u64,
        chunk_bytes: u64,
        state: D3D12_RESOURCE_STATES,
        kind: Purpose,
    ) -> Option<Arc<Reserved>> {
        let host = crate::host::host()?;
        let tier_too_low = tier::of(&host.device) < kind.least_tier();
        if tier_too_low || chunk_bytes == 0 || !chunk_bytes.is_multiple_of(TILE) {
            return None;
        }
        let width = chunk_width(size, chunk_bytes)?;
        if width / chunk_bytes > u64::from(u32::MAX) {
            return None;
        }
        let description = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let mut created: Option<ID3D12Resource> = None;
        // SAFETY: the creation of a plain buffer from a complete description.
        let outcome = unsafe {
            host.device
                .CreateReservedResource(&description, state, None, &mut created)
        };
        let buffer = match (outcome.as_ref(), created) {
            (Ok(()), Some(buffer)) => buffer,
            _ => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    tracing::warn!(
                        error = ?outcome.err(),
                        size,
                        "a reserved buffer could not be created, so a whole one is made \
                         instead; this is logged only the first time"
                    );
                });
                return None;
            }
        };
        let id = registry::lock().register(buffer.clone(), chunk_bytes, width, kind);
        counts::of(kind).buffer_made(width);
        Some(Arc::new(Reserved {
            id,
            buffer,
            width,
            chunk_bytes,
            kind,
        }))
    }

    /// The buffer (its width the size asked for, rounded to chunks).
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// A span of the `bytes` bytes at `offset` (from the buffer's start): every chunk they touch
    /// counts one more user, and one with no memory takes a piece of a heap now. `None`
    /// (counted, said once) where a piece cannot be had, and then nothing is taken; `None` too
    /// for bytes past the end (which no user asks for: their ranges lie in the buffer).
    pub(crate) fn span(self: &Arc<Self>, offset: u64, bytes: u64) -> Option<ChunkHold> {
        let (first, last) = chunk_range(self.width, self.chunk_bytes, offset, bytes)?;
        let host = crate::host::host()?;
        let pieces = registry::Pieces {
            device: &host.device,
            bytes: self.chunk_bytes,
            pool: self.kind.pool(),
            kind: self.kind,
        };
        registry::lock().hold(self.id, first, last, &pieces)?;
        Some(ChunkHold {
            owner: Arc::clone(self),
            first_chunk: first,
            last_chunk: last,
        })
    }
}

impl core::ops::Drop for Reserved {
    /// Its chunks that were never mapped give their pieces back now; the mapped ones are
    /// mapped to NULL at the next [`send`], and the buffer goes then. (No span of it is left:
    /// each one holds it.)
    fn drop(&mut self) {
        let gone = registry::lock().end(self.id);
        // A submission running now may have used it.
        if let Some(buffer) = gone {
            crate::host::retire(buffer);
        }
    }
}

impl ChunkHold {
    /// The chunks it holds: the buffer's id, then the first chunk and the last.
    pub(crate) fn held_chunks(&self) -> (u64, u32, u32) {
        (self.owner.id, self.first_chunk, self.last_chunk)
    }
}

impl core::ops::Drop for ChunkHold {
    fn drop(&mut self) {
        let (id, first, last) = self.held_chunks();
        registry::lock().let_go(id, first, last);
    }
}

#[cfg(test)]
mod card_pins;
#[cfg(test)]
mod chunk_pins;
