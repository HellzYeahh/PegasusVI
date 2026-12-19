//! The queue work: once per submission, the chunks taken since the last are mapped and the
//! chunks idle long enough, or of ended buffers, are mapped to NULL.

use super::registry::{self, WORK_WAITING};
use super::{IDLE_US, Purpose, TILE, counts};
use std::sync::atomic::Ordering;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_TILE_MAPPING_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NONE, D3D12_TILE_RANGE_FLAG_NULL,
    D3D12_TILE_RANGE_FLAGS, D3D12_TILE_REGION_SIZE, D3D12_TILED_RESOURCE_COORDINATE,
    ID3D12CommandQueue, ID3D12Heap, ID3D12Resource,
};
use windows::core::Interface;

/// One range to map: `tiles` tiles of `resource` from tile `tile`, to the tiles of a heap from
/// the given tile on, or to NULL when there is no heap.
pub(super) struct Op {
    pub(super) resource: ID3D12Resource,
    pub(super) tile: u32,
    pub(super) tiles: u32,
    pub(super) place: Option<(ID3D12Heap, u32)>,
}

/// Keep classification with the ranges, including NULL ranges. A single
/// piece in either list makes the entire batch visible to the copy queue.
struct Changes<T> {
    ops: Vec<T>,
    geometry: bool,
}

impl<T> Changes<T> {
    fn new() -> Self {
        Self {
            ops: Vec::new(),
            geometry: false,
        }
    }

    fn push(&mut self, kind: Purpose, op: T) {
        self.geometry |= kind == Purpose::Geometry;
        self.ops.push(op);
    }

    fn batch(&self, maps: &Self) -> Option<bool> {
        (!self.ops.is_empty() || !maps.ops.is_empty()).then_some(self.geometry || maps.geometry)
    }
}

/// What one send gathers under the registry's lock and does after it.
struct Work {
    maps: Changes<Op>,
    unmaps: Changes<Op>,
    /// Pieces whose chunks are being mapped to NULL, and buffers that ended.
    pieces_back: Vec<crate::heaps::TileRun>,
    buffers_gone: Vec<ID3D12Resource>,
}

/// The range of chunk `index` of a buffer with chunks of `chunk_bytes`, to NULL.
fn to_null(resource: &ID3D12Resource, chunk_bytes: u64, index: u32) -> Op {
    let per_chunk = (chunk_bytes / TILE) as u32;
    Op {
        tile: per_chunk * index,
        tiles: per_chunk,
        resource: resource.clone(),
        place: None,
    }
}

/// Collects the work under the registry's lock: the chunks taken, mapped now; the chunks idle
/// since `now - IDLE_US` or before, and every chunk of an ended buffer, mapped to NULL.
fn gather(now: u64) -> Work {
    let mut gathered = Work {
        maps: Changes::new(),
        unmaps: Changes::new(),
        pieces_back: Vec::new(),
        buffers_gone: Vec::new(),
    };
    let mut registry = registry::lock();
    let registry = &mut *registry;
    for (id, index) in std::mem::take(&mut registry.unsent) {
        let Some(buffer) = registry.buffers.get_mut(&id) else {
            continue;
        };
        let Some(chunk) = buffer.chunks.get_mut(&index) else {
            continue;
        };
        if chunk.sent {
            continue;
        }
        chunk.sent = true;
        let per_chunk = (buffer.chunk_bytes / TILE) as u32;
        let heap_tile = (chunk.piece.heap_offset() / TILE) as u32;
        gathered.maps.push(
            buffer.kind,
            Op {
                tile: per_chunk * index,
                tiles: per_chunk,
                resource: buffer.d3d.clone(),
                place: Some((chunk.piece.backing_heap().clone(), heap_tile)),
            },
        );
        counts::of(buffer.kind).chunk_mapped();
    }
    let idle_us = if crate::resident::is_active() {
        crate::resident::sparse_idle_us()
    } else {
        IDLE_US
    };
    while let Some(&(since, id, index)) = registry.went_idle.front() {
        if since + idle_us > now {
            break;
        }
        registry.went_idle.pop_front();
        let Some(buffer) = registry.buffers.get_mut(&id) else {
            continue;
        };
        if buffer.ended {
            continue;
        }
        let still_idle = buffer
            .chunks
            .get(&index)
            .is_some_and(|chunk| chunk.sent && chunk.users == 0 && chunk.idle_since == Some(since));
        if !still_idle {
            continue;
        }
        let Some(chunk) = buffer.chunks.remove(&index) else {
            continue;
        };
        gathered
            .unmaps
            .push(buffer.kind, to_null(&buffer.d3d, buffer.chunk_bytes, index));
        gathered.pieces_back.push(chunk.piece);
        counts::of(buffer.kind).chunk_unmapped(buffer.chunk_bytes);
    }
    for id in std::mem::take(&mut registry.ended) {
        let Some(buffer) = registry.buffers.remove(&id) else {
            continue;
        };
        let class = counts::of(buffer.kind);
        for (index, chunk) in buffer.chunks {
            gathered
                .unmaps
                .push(buffer.kind, to_null(&buffer.d3d, buffer.chunk_bytes, index));
            gathered.pieces_back.push(chunk.piece);
            class.chunk_unmapped(buffer.chunk_bytes);
        }
        class.buffer_gone(buffer.width);
        gathered.buffers_gone.push(buffer.d3d);
    }
    let more =
        !registry.unsent.is_empty() || !registry.went_idle.is_empty() || !registry.ended.is_empty();
    WORK_WAITING.store(more, Ordering::Release);
    gathered
}

/// The reserved buffers' queue work, ahead of the lists of the submission being prepared
/// (`Host::submit`, which holds the submission lock): the taken chunks mapped; the chunks idle for
/// [`IDLE_US`] and every mapped chunk of an ended buffer mapped to NULL, its piece going back
/// once this submission has finished (and an ended buffer with it).
pub(crate) fn send(on: &crate::host::Host) {
    if !WORK_WAITING.load(Ordering::Acquire) {
        return;
    }
    let now = crate::host::now_us();
    let mut work = gather(now);
    if let Some(geometry) = work.unmaps.batch(&work.maps) {
        on.tiles_send(geometry, |queue| {
            update(queue, &mut work.unmaps.ops);
            update(queue, &mut work.maps.ops);
        });
    }
    // The buffers go before their pieces, so no buffer left maps a piece that went back.
    if !work.pieces_back.is_empty() || !work.buffers_gone.is_empty() {
        crate::host::retire((work.buffers_gone, work.pieces_back));
    }
}

/// Sends `ops` to `queue` as one `UpdateTileMappings` per buffer and heap (per buffer for the
/// ranges to NULL), the groups in the order of the objects' addresses, each group's ranges in
/// the order given.
pub(super) fn update(queue: &ID3D12CommandQueue, ops: &mut [Op]) {
    let group_of = |op: &Op| {
        let heap = op
            .place
            .as_ref()
            .map_or(0, |(heap, _)| heap.as_raw() as usize);
        (op.resource.as_raw() as usize, heap)
    };
    ops.sort_by_key(group_of);
    for group in ops.chunk_by(|one, next| group_of(one) == group_of(next)) {
        let mut starts = Vec::with_capacity(group.len());
        let mut regions = Vec::with_capacity(group.len());
        let mut range_flags = Vec::with_capacity(group.len());
        let mut heap_starts = Vec::with_capacity(group.len());
        let mut range_tiles = Vec::with_capacity(group.len());
        for op in group {
            starts.push(D3D12_TILED_RESOURCE_COORDINATE {
                X: op.tile,
                Y: 0,
                Z: 0,
                Subresource: 0,
            });
            regions.push(D3D12_TILE_REGION_SIZE {
                NumTiles: op.tiles,
                UseBox: false.into(),
                ..Default::default()
            });
            let (flag, heap_start): (D3D12_TILE_RANGE_FLAGS, u32) = match &op.place {
                Some((_, start)) => (D3D12_TILE_RANGE_FLAG_NONE, *start),
                None => (D3D12_TILE_RANGE_FLAG_NULL, 0),
            };
            range_flags.push(flag);
            heap_starts.push(heap_start);
            range_tiles.push(op.tiles);
        }
        let ranges = group.len() as u32;
        let target = &group[0].resource;
        let heap = group[0].place.as_ref().map(|(heap, _)| heap);
        // SAFETY: our queue, a live reserved buffer and heap; every array holds `ranges`
        // entries; the regions lie in the buffer and the heap ranges in the heap (pieces of it).
        unsafe {
            queue.UpdateTileMappings(
                target,
                ranges,
                Some(starts.as_ptr()),
                Some(regions.as_ptr()),
                heap,
                ranges,
                Some(range_flags.as_ptr()),
                Some(heap_starts.as_ptr()),
                Some(range_tiles.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Changes, Purpose::*};

    #[test]
    fn geometry_orders_both_map_and_null_even_in_mixed_batches() {
        let mut maps = Changes::new();
        let mut nulls = Changes::new();
        assert_eq!(nulls.batch(&maps), None);
        maps.push(Positions, 0);
        nulls.push(Structures, 1);
        assert_eq!(nulls.batch(&maps), Some(false));

        let mut pieces = Changes::new();
        pieces.push(Geometry, 2);
        let empty = Changes::new();
        assert_eq!(empty.batch(&pieces), Some(true));
        assert_eq!(pieces.batch(&empty), Some(true));
        pieces.push(Structures, 3);
        assert_eq!(nulls.batch(&pieces), Some(true));
        assert_eq!(pieces.batch(&maps), Some(true));
    }
}
