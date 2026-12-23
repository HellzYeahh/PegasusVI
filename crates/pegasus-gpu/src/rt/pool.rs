//! The positions' pool: one large buffer holding, for each host bottom level, a copy of its
//! triangles' positions, and for each host top level an array of one dword per instance.
//!
//! A copy is laid out as: dword 0 the geometry count G; dwords 1..=G the first triangle of each
//! geometry; dword G + 1 the triangle total; then from byte 4 (G + 2) 36 bytes a triangle, its
//! three vertices as float3 in index order, already through the geometry's Transform3x4. An
//! instance array holds, for each instance in the top level's order, the pool offset of the copy
//! of the bottom level the instance names, or [`NONE`].
//!
//! A [`Slice`] returns its bytes when its last holder drops it (the structure record, every top
//! level built while it lived, every list that wrote or bound it, until that list is reset). In
//! a reserved pool the range also holds the mapping of its bytes ([`ChunkHold`]), and every reader of
//! a range is written by a pass of ours first, so freshly mapped memory is never read.
//!
//! Lock order: the pool's lock is taken inside the structure map's lock where both are held,
//! never the other way round; the reserved buffers' lock (`crate::sparse`) only after it.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN;

use super::tallies::Positions;
use crate::sparse::{ChunkHold, Reserved};

/// The instance array's entry for an instance whose bottom level has no copy.
pub(super) const NONE: u32 = u32::MAX;

/// Free runs of a linear space, keyed by where each starts and holding where it ends (no two
/// touching), taken first fit so that what is in use stays low. Removing and merging runs is
/// logarithmic: this runs under the pool's and the slabs' locks on the build path. The pool and
/// every slab of prebuilt structures use one.
#[derive(Default)]
pub(super) struct FreeList(pub(super) BTreeMap<u64, u64>);

impl FreeList {
    /// A space of `len` bytes, all of it free.
    pub(super) fn new(len: u64) -> FreeList {
        let mut ends = BTreeMap::new();
        ends.insert(0, len);
        FreeList(ends)
    }

    /// The start of the lowest free run of at least `len` bytes, now in use.
    pub(super) fn take(&mut self, len: u64) -> Option<u64> {
        let (start, end) = self
            .0
            .iter()
            .map(|(&s, &e)| (s, e))
            .find(|&(s, e)| e - s >= len)?;
        self.0.remove(&start);
        if end - start > len {
            self.0.insert(start + len, end);
        }
        Some(start)
    }

    /// `len` bytes at `start` are free again, merged with a free run on either side.
    pub(super) fn give(&mut self, start: u64, len: u64) {
        let end = start + len;
        let merged_start = match self.0.range(..start).next_back() {
            Some((&before, &before_end)) if before_end == start => before,
            _ => start,
        };
        let merged_end = self.0.remove(&end).unwrap_or(end);
        self.0.insert(merged_start, merged_end);
    }
}

/// A range of the pool: a bottom level's copy of positions, or a top level's instance array.
pub(super) struct Slice {
    pub(super) at: u64,
    pub(super) len: u64,
    /// The triangles of a copy; 0 for an array.
    pub(super) triangles: u64,
    pub(super) array: bool,
    /// The mapping of its bytes in a reserved pool; `None` in a pool made whole.
    pub(super) span: Option<ChunkHold>,
}

impl Drop for Slice {
    fn drop(&mut self) {
        if let Some(pool) = pool_book().as_mut() {
            pool.give(self);
        }
    }
}

/// The pool's free space and what the report says of its use.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
#[derive(Default)]
pub(super) struct Pool {
    pub(super) size: u64,
    /// The pool buffer when it is a reserved one.
    pub(super) sparse: Option<Arc<Reserved>>,
    pub(super) free: FreeList,
    pub(super) used: u64,
    /// The highest `used` reached.
    pub(super) most: u64,
    pub(super) copies: u64,
    pub(super) copy_bytes: u64,
    pub(super) triangles: u64,
    pub(super) arrays: u64,
    pub(super) array_bytes: u64,
}

impl Pool {
    pub(super) fn new(bytes: u64, reservation: Option<Arc<Reserved>>) -> Pool {
        let mut book = Pool::default();
        (book.free, book.size, book.sparse) = (FreeList::new(bytes), bytes, reservation);
        book
    }

    /// Adds (`sign` 1) or removes (`sign` -1) one range's share of the bookkeeping.
    fn book(&mut self, len: u64, triangles: u64, array: bool, sign: i8) {
        let apply = |value: &mut u64, by: u64| {
            if sign > 0 {
                *value += by;
            } else {
                *value -= by;
            }
        };
        apply(&mut self.used, len);
        if array {
            apply(&mut self.arrays, 1);
            apply(&mut self.array_bytes, len);
        } else {
            apply(&mut self.copies, 1);
            apply(&mut self.copy_bytes, len);
            apply(&mut self.triangles, triangles);
        }
        if self.used > self.most {
            self.most = self.used;
        }
    }

    /// The lowest free range of `len` bytes (a multiple of 16), without a mapping yet.
    pub(super) fn take(&mut self, len: u64, triangle_count: u64, is_array: bool) -> Option<Slice> {
        let start = self.free.take(len)?;
        self.book(len, triangle_count, is_array, 1);
        let slice = Slice {
            at: start,
            len,
            triangles: triangle_count,
            array: is_array,
            // Mapped by `allocate`, outside the pool's lock.
            span: Option::None,
        };
        Some(slice)
    }

    /// The bytes of `range` are free again.
    pub(super) fn give(&mut self, range: &Slice) {
        self.free.give(range.at, range.len);
        self.book(range.len, range.triangles, range.array, -1);
    }
}

static POOL_BOOK: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's bookkeeping; `None` until the host side is made.
pub(super) fn pool_book() -> MutexGuard<'static, Option<Pool>> {
    POOL_BOOK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range of at least `len` bytes (rounded up to 16, at least 16), mapped in a reserved pool.
/// `None` when the pool is full or no heap memory can be had for the mapping (counted).
pub(super) fn allocate(len: u64, triangles: u64, array: bool) -> Option<Arc<Slice>> {
    let rounded = len.max(16).next_multiple_of(16);
    let (taken, reserved) = {
        let mut guard = pool_book();
        let pool = guard.as_mut()?;
        (pool.take(rounded, triangles, array), pool.sparse.clone())
    };
    // Mapping happens with the pool's lock let go; a range that cannot be mapped is dropped
    // here and gives its bytes back through its `Drop`.
    let mapped = taken.and_then(|mut range| {
        if let Some(buffer) = reserved {
            range.span = Some(buffer.span(range.at, range.len)?);
        }
        Some(Arc::new(range))
    });
    if mapped.is_none() {
        if array {
            Positions::ArraysRefused
        } else {
            Positions::CopiesRefused
        }
        .note();
    }
    mapped
}

/// The triangles D3D12 builds for a geometry (its primitive indices run below this).
pub(super) fn triangles_of(geometry: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: the host builds triangle geometries only.
    let t = unsafe { &geometry.Anonymous.Triangles };
    let has_vertices = t.VertexCount != 0 && t.VertexBuffer.StartAddress != 0;
    match (has_vertices, t.IndexFormat == DXGI_FORMAT_UNKNOWN) {
        (false, _) => 0,
        (true, true) => t.VertexCount / 3,
        (true, false) => t.IndexCount / 3,
    }
}

/// The bytes of a copy of `geometries`' positions, and their triangles.
pub(super) fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let header_dwords = geometries.len() as u64 + 2;
    let triangles = geometries
        .iter()
        .fold(0u64, |sum, g| sum + u64::from(triangles_of(g)));
    (4 * header_dwords + 36 * triangles, triangles)
}
