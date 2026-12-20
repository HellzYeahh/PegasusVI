//! Demand-mapped D3D12 reserved (tiled) buffers whose VRAM backing tracks active
//! byte ranges in whole 64 KiB tile chunks.
//!
//! Used by subsystems requiring a stable virtual address space with sparse
//! residency: ray-tracing acceleration structure memory and triangle position
//! pools (`crate::rt`), and streamed geometry piece stores (`crate::pieces`).
//!
//! Hardware requirements:
//! - `Positions` / `Structures` require Tiled Resources Tier 1 (all accessed
//!   chunks are backed before first GPU build/use).
//! - `Geometry` requires Tiled Resources Tier 2 so late writes or rounded reads
//!   touching a freshly unmapped NULL tile degrade safely.
//!
//! Lock hierarchy: always acquire `registry::lock()` inside `crate::rt` or
//! `crate::pieces` locks (never before them); under `registry::lock()`, only
//! `crate::heaps` and `crate::made` locks may be taken. `send()` runs under the
//! host submission lock before command lists execute.

mod counts;
mod queue;
mod registry;
mod tier;

use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES,
    D3D12_TILED_RESOURCES_TIER_1, D3D12_TILED_RESOURCES_TIER_2, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::hostmem::HostPool;

#[cfg(feature = "diagnostics")]
pub(crate) use counts::counts;
pub(crate) use queue::send;

/// D3D12 standard tiled-resource granularity (`64 KiB`).
const TILE: u64 = 65_536;
const _: () = assert!(TILE == D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64);

/// Grace period (`2 s`) before an unused mapped chunk is unmapped to NULL.
const IDLE_US: u64 = 2_000_000;

/// Subsystem class of a reserved buffer, selecting its memory pool and required
/// D3D12 tiled resources tier.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Purpose {
    Positions = 0,
    Structures = 1,
    Geometry = 2,
}

const CLASSES: usize = 3;

impl Purpose {
    #[inline]
    fn pool(self) -> HostPool {
        match self {
            Self::Geometry => HostPool::Geometry,
            Self::Positions | Self::Structures => HostPool::RayTracing,
        }
    }

    #[inline]
    fn minimum_tier(self) -> i32 {
        match self {
            Self::Geometry => D3D12_TILED_RESOURCES_TIER_2.0,
            Self::Positions | Self::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
        }
    }
}

/// Demand-backed D3D12 reserved buffer. Unmaps remaining chunks and retires the
/// underlying resource when the final `Arc<Reserved>` drops.
pub(crate) struct Reserved {
    id: u64,
    buffer: ID3D12Resource,
    width: u64,
    chunk_bytes: u64,
    kind: Purpose,
}

// SAFETY: `ID3D12Resource` COM handles are thread-safe.
unsafe impl Send for Reserved {}
// SAFETY: `ID3D12Resource` COM handles are thread-safe.
unsafe impl Sync for Reserved {}

/// Lease keeping chunks `[first_chunk..=last_chunk]` of a [`Reserved`] buffer
/// backed and mapped while held.
pub(crate) struct ChunkHold {
    owner: Arc<Reserved>,
    first_chunk: u32,
    last_chunk: u32,
}

/// Records fallback creation of a fully committed buffer where a reserved buffer
/// was requested.
pub(crate) fn whole(kind: Purpose) {
    counts::of(kind).made_whole();
}

/// Rounds `requested` (clamped to at least 1 byte) up to a multiple of `chunk_size`.
fn chunk_width(requested: u64, chunk_size: u64) -> Option<u64> {
    if chunk_size == 0 {
        return None;
    }
    let clamped = requested.max(1);
    let rem = clamped % chunk_size;
    if rem == 0 {
        Some(clamped)
    } else {
        clamped.checked_add(chunk_size - rem)
    }
}

/// Computes the inclusive `[first, last]` chunk indices covering `[offset, offset + len)`
/// clamped to `total_width`. Zero-length queries still hold the chunk containing `offset`.
fn chunk_range(total_width: u64, chunk_size: u64, offset: u64, len: u64) -> Option<(u32, u32)> {
    if chunk_size == 0 || offset >= total_width {
        return None;
    }
    let span = len.max(1);
    let end_exclusive = offset.saturating_add(span).min(total_width);
    let first = (offset / chunk_size) as u32;
    let last = ((end_exclusive - 1) / chunk_size) as u32;
    Some((first, last))
}

fn reserved_buffer_desc(byte_width: u64) -> D3D12_RESOURCE_DESC {
    let mut desc = D3D12_RESOURCE_DESC::default();
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = byte_width;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = DXGI_SAMPLE_DESC {
        Count: 1,
        Quality: 0,
    };
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    desc
}

type ResState = D3D12_RESOURCE_STATES;

impl Reserved {
    /// Creates a reserved UAV buffer sized to `sz` bytes (rounded up to `chunk`,
    /// a non-zero multiple of 64 KiB) in state `st`. Returns `None` if the host
    /// adapter lacks the required tiled-resources tier or creation fails.
    pub(crate) fn make(sz: u64, chunk: u64, st: ResState, kind: Purpose) -> Option<Arc<Self>> {
        let host = crate::host::host()?;
        if tier::of(&host.device) < kind.minimum_tier() || chunk == 0 || !chunk.is_multiple_of(TILE)
        {
            return None;
        }
        let width = chunk_width(sz, chunk)?;
        if width / chunk > u64::from(u32::MAX) {
            return None;
        }

        let desc = reserved_buffer_desc(width);
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: Valid D3D12 buffer description passed to `CreateReservedResource`.
        let status = unsafe {
            host.device
                .CreateReservedResource(&desc, st, None, &mut resource)
        };
        let buffer = match (status, resource) {
            (Ok(()), Some(res)) => res,
            (err_res, _) => {
                static LOGGED_ONCE: std::sync::Once = std::sync::Once::new();
                LOGGED_ONCE.call_once(|| {
                    tracing::warn!(
                        error = ?err_res.err(),
                        size = sz,
                        "sparse: CreateReservedResource failed; falling back to committed buffer"
                    );
                });
                return None;
            }
        };

        let id = registry::lock().register(buffer.clone(), chunk, width, kind);
        counts::of(kind).buffer_made(width);
        Some(Arc::new(Self {
            id,
            buffer,
            width,
            chunk_bytes: chunk,
            kind,
        }))
    }

    /// Returns the underlying host `ID3D12Resource`.
    #[inline]
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// Acquires backing tile runs for every chunk intersecting `[offset, offset + bytes)`.
    pub(crate) fn span(self: &Arc<Self>, offset: u64, bytes: u64) -> Option<ChunkHold> {
        let (first_chunk, last_chunk) = chunk_range(self.width, self.chunk_bytes, offset, bytes)?;
        let host = crate::host::host()?;
        let alloc_ctx = registry::Pieces {
            device: &host.device,
            bytes: self.chunk_bytes,
            pool: self.kind.pool(),
            kind: self.kind,
        };
        registry::lock().hold(self.id, first_chunk, last_chunk, &alloc_ctx)?;
        Some(ChunkHold {
            owner: Arc::clone(self),
            first_chunk,
            last_chunk,
        })
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        if let Some(retired) = registry::lock().end(self.id) {
            crate::host::retire(retired);
        }
    }
}

impl ChunkHold {
    /// Returns `(buffer_id, first_chunk, last_chunk)` held by this lease.
    #[inline]
    pub(crate) fn held_chunks(&self) -> (u64, u32, u32) {
        (self.owner.id, self.first_chunk, self.last_chunk)
    }
}

impl Drop for ChunkHold {
    fn drop(&mut self) {
        let (id, first, last) = self.held_chunks();
        registry::lock().let_go(id, first, last);
    }
}

#[cfg(test)]
mod card_pins;
#[cfg(test)]
mod chunk_pins;
