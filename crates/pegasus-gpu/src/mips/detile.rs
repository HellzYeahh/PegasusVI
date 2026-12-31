//! Turning the console-tiled bytes of a read into linear upload memory for
//! a host texture, and the layout arithmetic that goes with it.

use std::collections::BTreeSet;
use std::sync::Arc;

use pegasus_formats::texture::{Dimension, Layout};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};

use super::DrainStep;
use super::report::{Tally, tally};
use crate::texevents::{self, LevelShape, RegistryTexture};

/// Offsets of subresources in upload memory are rounded up to this
/// (Direct3D 12's texture data placement alignment).
pub(super) const ALIGN: u64 = 512;

/// One piece of a texture: (title level, slice).
pub(crate) type Piece = (u32, u32);

/// The result of detiling one read.
pub(super) struct Detiled {
    pub(super) upload: Option<DrainStep>,
    /// Start of the upload buffer's mapping (footprint offsets count from
    /// it); null when nothing was uploaded or when the upload buffer is an
    /// unmapped GPU-detiled `DEFAULT` resource.
    pub(super) base: *const u8,
    pub(super) pieces: Vec<Piece>,
    /// Some level of the read was cut by its edges, or none fit at all.
    pub(super) misplaced: bool,
    /// Plain images of level 0 by slice, when the CPU reads the texture.
    pub(super) level0: Vec<(u32, Vec<u8>)>,
    /// Content hashes by piece, when asked for.
    pub(super) hashes: Vec<(Piece, u64)>,
}

impl Detiled {
    fn nothing(misplaced: bool) -> Detiled {
        Detiled {
            misplaced,
            pieces: vec![],
            hashes: vec![],
            level0: vec![],
            base: std::ptr::null::<u8>(),
            upload: Option::None,
        }
    }
}

/// Where detiled levels go.
pub(super) struct Target<'a> {
    pub(super) shape: &'a LevelShape,
    pub(super) hosted: &'a Arc<RegistryTexture>,
    /// Title levels to take from the read, `[from, to)`.
    pub(super) levels: (u32, u32),
}

/// What was read.
pub(super) struct Read<'a> {
    /// Offset of `bytes` in the range's image.
    pub(super) offset: u64,
    pub(super) bytes: &'a [u8],
    /// The layout the image is in, and the title level that is its level
    /// 0, when that is not the texture's own layout (a shifted range).
    pub(super) image: Option<&'a (Layout, u32)>,
}

/// What else the caller wants back, and which tally gets the bytes.
pub(super) struct Wants {
    pub(super) level0: bool,
    pub(super) hashes: bool,
    pub(super) bytes_to: Tally,
}

/// A content hash of one detiled piece: only the meaningful bytes of each
/// row, never the row padding.
///
/// # Safety
/// `mapped` must hold the whole footprint.
pub(crate) unsafe fn content_hash(
    mapped: *const u8,
    fp: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows_per_slice: u32,
    row_len: u64,
) -> u64 {
    let mut digest = blake3::Hasher::default();
    let stride = fp.Footprint.RowPitch as usize;
    let total_rows = rows_per_slice as usize * fp.Footprint.Depth as usize;
    for line in 0..total_rows {
        // SAFETY: inside the footprint, by the caller's promise.
        let row = unsafe {
            std::slice::from_raw_parts(
                mapped.add(fp.Offset as usize + line * stride),
                row_len as usize,
            )
        };
        digest.update(row);
    }
    let mut low = [0u8; 8];
    low.copy_from_slice(&digest.finalize().as_bytes()[..8]);
    u64::from_le_bytes(low)
}

/// The console layout of description `desc` as the title shifts it for a
/// range starting at level `by` (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6): width and height divided by 2^by, `by` fewer levels.
pub(super) fn layout_from(desc: &[u32; 14], by: u32) -> Option<Layout> {
    let mut words = *desc;
    let wide = (u64::from(words[5]) << 32 | u64::from(words[4])) >> (by & 63);
    words[4] = wide as u32;
    words[5] = (wide >> 32) as u32;
    words[6] >>= by & 31;
    let count = ((words[7] >> 16) as u16).wrapping_sub(by as u16);
    words[7] = u32::from(count) << 16 | (words[7] & 0xFFFF);
    crate::resource::placed_layout(&words)
}

/// Byte span `[start, end)` of `level` of `slice` in an image laid out as
/// `layout`.
pub(super) fn span_of(layout: &Layout, level: u32, slice: u32) -> (u64, u64) {
    let mip = &layout.mips[level as usize];
    let start = layout.slice_size * u64::from(slice) + mip.offset;
    let len = if mip.tail.is_some() {
        layout.alignment
    } else {
        u64::from(layout.desc.element_bytes) * u64::from(mip.rows) * u64::from(mip.pitch)
    };
    (start, start + len)
}

/// Slices a host description has as array layers (a volume has one).
pub(crate) fn layers(desc: &D3D12_RESOURCE_DESC) -> u32 {
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => 1,
        _ => u32::from(desc.DepthOrArraySize).max(1),
    }
}

/// Slices of a console layout that are separate pieces (a volume is one).
pub(super) fn layout_layers(layout: &Layout) -> u32 {
    match layout.desc.dimension {
        Dimension::Tex3d => 1,
        _ => layout.slices,
    }
}

/// The host subresource holding title level `title_level` of `slice`, if
/// `hosted` (built for `shape`) holds it.
pub(super) fn host_sub(
    shape: &LevelShape,
    hosted: &RegistryTexture,
    title_level: u32,
    slice: u32,
) -> Option<u32> {
    let (top, first_held) = shape.top_and_first_read();
    if title_level < top.max(first_held) {
        return None;
    }
    let desc = hosted.host_description();
    let levels = u32::from(desc.MipLevels).max(1);
    let below_top = title_level - top;
    if below_top >= levels || slice >= layers(desc) {
        return None;
    }
    Some(below_top + levels * slice)
}

/// Copyable footprint of subresource `sub`: (footprint, rows, unpadded row
/// bytes, total bytes).
pub(crate) fn copyable(
    desc: &D3D12_RESOURCE_DESC,
    sub: u32,
) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let (mut print, mut row_count, mut row_len, mut size) = (
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(),
        0u32,
        0u64,
        0u64,
    );
    // SAFETY: every out-pointer is for exactly one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            desc,
            sub,
            1,
            0,
            Some(&mut print),
            Some(&mut row_count),
            Some(&mut row_len),
            Some(&mut size),
        );
    }
    (size != 0 && size != u64::MAX).then_some((print, row_count, row_len, size))
}

/// A one-slice copy of `layout` sized to a buffer of `len` bytes that holds
/// the image from offset `at`: the levels of `slice` listed in `wanted` sit
/// at their offset inside the buffer, every other level at 0 (never read).
/// Detiling a level from it reads exactly the bytes the full layout would.
pub(super) fn rebased(
    layout: &Layout,
    slice: u32,
    at: u64,
    len: u64,
    wanted: &[Piece],
    first: u32,
) -> Layout {
    let mut out = layout.clone();
    out.slices = 1;
    out.size = len;
    out.slice_size = len;
    for (index, mip) in out.mips.iter_mut().enumerate() {
        let level = index as u32;
        mip.offset = match wanted.contains(&(level + first, slice)) {
            true => span_of(layout, level, slice).0 - at,
            false => 0,
        };
    }
    out
}

/// One piece's place in the upload memory.
struct Slot {
    title_level: u32,
    slice: u32,
    sub: u32,
    fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    row_count: u32,
    row_len: u64,
}

/// One array layer or a complete volume. A volume has one subresource per
/// mip, with all its depth planes at consecutive slice pitches.
pub(super) fn tight_level0(layout: &Layout, bytes: &[u8], layer: u32) -> Option<Vec<u8>> {
    let top = layout.mips.first()?;
    let row = (top.width as usize).checked_mul(layout.desc.element_bytes as usize)?;
    let plane = row.checked_mul(top.height as usize)?;
    let mut plain = vec![0u8; plane.checked_mul(top.depth as usize)?];
    layout
        .detile(bytes, 0, layer, &mut plain, row, plane)
        .ok()?;
    Some(plain)
}

/// Detiles the levels of `to.levels` that lie whole in `read` into upload
/// memory, as one upload into `to.hosted`.
///
/// A read covering the whole image is detiled with the layout as is, of any
/// kind (a volume is always read whole). A partial read is cut along level
/// boundaries, which needs slices that follow each other with all their
/// levels inside: not a volume, not thick, not multisampled.
pub(super) fn detile_read(to: Target<'_>, read: Read<'_>, wants: Wants) -> Detiled {
    let _zone = pegasus_tracy::zone!("mips: detiling a read");
    let (layout, first) = match read.image {
        Some((layout, first)) => (layout, *first),
        None => (to.shape.layout(), 0),
    };
    let len = read.bytes.len() as u64;
    let end = read.offset + len;
    let entire = read.offset == 0 && len >= layout.size;
    let volume = layout.desc.dimension == Dimension::Tex3d;
    if !entire && (volume || layout.thick || layout.desc.samples != 1) {
        return Detiled::nothing(true);
    }
    let mut misplaced = false;
    let mut wanted: Vec<Piece> = Vec::new();
    let top = to.levels.1.min(layout.desc.mips + first);
    for level in to.levels.0.max(first)..top {
        for slice in 0..layout_layers(layout) {
            if entire {
                wanted.push((level, slice));
                continue;
            }
            let (start, stop) = span_of(layout, level - first, slice);
            let inside = start >= read.offset && stop <= end;
            let touches = start < end && stop > read.offset;
            if inside {
                wanted.push((level, slice));
            } else if touches {
                misplaced = true;
            }
        }
    }
    if wanted.is_empty() {
        return Detiled::nothing(true);
    }
    let mut out = Detiled::nothing(misplaced);
    let mut slots: Vec<Slot> = Vec::with_capacity(wanted.len());
    let mut size = 0u64;
    for &(level, slice) in &wanted {
        let found = host_sub(to.shape, to.hosted, level, slice)
            .and_then(|sub| copyable(to.hosted.host_description(), sub).map(|c| (sub, c)));
        let Some((sub, (mut fp, rows, row_len, bytes))) = found else {
            out.misplaced = true;
            continue;
        };
        size = size.next_multiple_of(ALIGN);
        fp.Offset = size;
        size += bytes;
        slots.push(Slot {
            title_level: level,
            slice,
            sub,
            fp,
            row_count: rows,
            row_len,
        });
    }
    if slots.is_empty() {
        return out;
    }

    // Cross-vendor GPU compute detile path (`Pass 39A`): runs for supported 2D
    // non-XOR surfaces when CPU readback (`level0`) and diagnostic hashing
    // (`hashes`) are not required and the batch exceeds the sub-threshold floor.
    if !wants.level0
        && !wants.hashes
        && super::gpu_detile::is_enabled()
        && size >= super::gpu_detile::MIN_GPU_DETILE_BYTES
        && super::gpu_detile::classify_2d_swizzle(layout).is_some()
        && let Some(jobs) = slots
            .iter()
            .map(|s| {
                super::gpu_detile::plan_subresource_job(
                    layout,
                    s.title_level - first,
                    s.slice,
                    read.offset,
                    len,
                    s.fp.Offset,
                    s.fp.Footprint.RowPitch,
                    s.row_count,
                )
            })
            .collect::<Option<Vec<_>>>()
        && let Some(dst_linear) = super::gpu_detile::detile_batch_on_gpu(read.bytes, &jobs, size)
    {
        let mut copies = Vec::with_capacity(slots.len());
        for s in &slots {
            out.pieces.push((s.title_level, s.slice));
            let moved = u64::from(s.fp.Footprint.Depth)
                * u64::from(s.row_count)
                * u64::from(s.fp.Footprint.RowPitch);
            tally(wants.bytes_to, moved);
            copies.push((s.sub, s.fp));
        }
        out.base = std::ptr::null();
        out.upload = Some(DrainStep::Upload {
            into: to.hosted.clone(),
            buffer: dst_linear,
            footprints: copies,
        });
        return out;
    }

    let Some((buffer, offset, mapped)) = texevents::upload_memory(size) else {
        tally(Tally::NoUploadMemory, 1);
        return out;
    };
    let mut copies = Vec::with_capacity(slots.len());
    let touched: BTreeSet<u32> = slots.iter().map(|s| s.slice).collect();
    for slice in touched {
        let group: Vec<&Slot> = slots.iter().filter(|s| s.slice == slice).collect();
        // A whole read keeps the title's slice; a partial one is one slice
        // of a layout rebased onto the buffer.
        let (view, layer) = match entire {
            true => (layout.clone(), slice),
            false => (rebased(layout, slice, read.offset, len, &wanted, first), 0),
        };
        let parts: Vec<crate::texture::TexturePart> = group
            .iter()
            .map(|s| crate::texture::TexturePart {
                mip: s.title_level - first,
                slice: layer,
                footprint: s.fp,
                rows: s.row_count,
            })
            .collect();
        if !crate::texture::detile_into(&view, read.bytes, mapped, &parts) {
            tally(Tally::SlicesNotDetiled, 1);
            continue;
        }
        for s in &group {
            out.pieces.push((s.title_level, s.slice));
            if wants.hashes {
                // SAFETY: the detiling just wrote this footprint into the
                // mapped upload memory.
                let hash = unsafe { content_hash(mapped, &s.fp, s.row_count, s.row_len) };
                out.hashes.push(((s.title_level, s.slice), hash));
            }
            let moved = u64::from(s.fp.Footprint.Depth)
                * u64::from(s.row_count)
                * u64::from(s.fp.Footprint.RowPitch);
            tally(wants.bytes_to, moved);
            let mut fp = s.fp;
            fp.Offset += offset;
            copies.push((s.sub, fp));
        }
        // A CPU reader wants level 0 as a tight image.
        if wants.level0
            && group.iter().any(|s| s.title_level == 0)
            && let Some(plain) = tight_level0(&view, read.bytes, layer)
        {
            out.level0.push((slice, plain));
        }
    }
    if let [_, ..] = copies[..] {
        out.base = mapped.wrapping_sub(offset as usize).cast_const();
        out.upload = Some(DrainStep::Upload {
            into: to.hosted.clone(),
            buffer,
            footprints: copies,
        });
    }
    out
}
