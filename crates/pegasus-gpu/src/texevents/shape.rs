//! Which title levels a registry texture holds, where their bytes lie in
//! title memory, and how they are laid out in upload memory for the copy.
//!
//! A shape depends only on the title's resource description, the first
//! level a view shows and whether the texture belongs to a mip handle, so
//! shapes are built once per such triple and shared.

use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

use pegasus_formats::texture::{Dimension, Layout};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS8, D3D12_FEATURE_DATA_D3D12_OPTIONS8,
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};

/// Upload pieces for separate subresource ranges start on this boundary
/// (the D3D12 texture data placement alignment).
pub(super) const PLACEMENT: u64 = 512;

/// A byte piece of title memory: offset from the texture's start, length.
pub(super) type Piece = (u64, u64);

/// The title levels a host texture holds and how they travel from title
/// memory to it.
pub(crate) struct LevelShape {
    /// Console layout of plane 0 of the full title description.
    console: Layout,
    /// The title level the host texture's level 0 stands for.
    top: u32,
    /// The first title level whose bytes are uploaded (the view's first
    /// level, or 0 where the layout does not keep the levels from it at
    /// the start of the memory).
    first_read: u32,
    /// Levels of the host texture.
    host_levels: u32,
    /// Bytes from the texture's address the detiler is handed.
    read_span: usize,
    /// The pieces of those bytes actually read from title memory.
    pieces: Vec<Piece>,
    /// Bytes the shown levels cover at the address (an entry's range).
    shown_bytes: u64,
    /// The title description the host texture is made from (the title's,
    /// cut to start at `top`).
    host_title: [u32; 14],
    /// Worked out at the first need, from the host texture's description.
    plan: OnceLock<Option<CopyPlan>>,
}

/// How uploaded subresources sit in upload memory, offsets from the start
/// of the texture's upload piece.
pub(super) struct CopyPlan {
    pub(super) parts: Vec<crate::texture::TexturePart>,
    pub(super) subresources: Vec<u32>,
    pub(super) total: u64,
}

impl CopyPlan {
    /// The copies of every subresource, for an upload piece that starts
    /// `offset` bytes into its upload buffer.
    pub(super) fn copies_at(&self, offset: u64) -> Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
        self.subresources
            .iter()
            .zip(&self.parts)
            .map(|(&subresource, part)| {
                let mut placed = part.footprint;
                placed.Offset += offset;
                (subresource, placed)
            })
            .collect()
    }
}

impl LevelShape {
    /// Plane 0's console layout, every level of the description.
    pub(crate) fn layout(&self) -> &Layout {
        &self.console
    }

    /// (The title level that is host level 0, the first title level held.)
    pub(crate) fn top_and_first_read(&self) -> (u32, u32) {
        (self.top, self.first_read)
    }

    pub(super) fn host_levels(&self) -> u32 {
        self.host_levels
    }

    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn first_read(&self) -> u32 {
        self.first_read
    }

    pub(super) fn read_span(&self) -> usize {
        self.read_span
    }

    pub(super) fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    pub(super) fn shown_bytes(&self) -> u64 {
        self.shown_bytes
    }

    pub(super) fn host_title(&self) -> &[u32; 14] {
        &self.host_title
    }

    /// The copy plan, worked out now from `host` (the host texture's
    /// description) if no one has asked before.
    pub(super) fn plan(&self, host: &D3D12_RESOURCE_DESC) -> Option<&CopyPlan> {
        self.plan
            .get_or_init(|| copy_plan(host, self.first_read - self.top, self.top))
            .as_ref()
    }

    /// The copy plan if one was worked out.
    pub(super) fn planned(&self) -> Option<&CopyPlan> {
        self.plan.get()?.as_ref()
    }

    /// Whether the shown levels, for a texture starting at `start`, touch
    /// the bytes `[from, to)`.
    pub(super) fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        let touches = |at: u64, len: u64| at < to && at + len > from;
        match self.pieces.as_slice() {
            [_, _, ..] => self
                .pieces
                .iter()
                .any(|&(at, len)| touches(start + at, len)),
            _ => touches(start, self.shown_bytes.max(1)),
        }
    }
}

/// The subresource ranges uploaded for a texture of `mips` levels and
/// `slices` slices (`volume`: a 3D texture, one slice of subresources)
/// from host level `first` on: one range for one slice or from level 0;
/// else, per slice, its levels from `first`.
pub(super) fn copy_ranges(mips: u32, slices: u32, volume: bool, first: u32) -> Vec<Range<u32>> {
    let mips = mips.max(1);
    let slices = if volume { 1 } else { slices.max(1) };
    let count = mips * slices;
    if slices == 1 || first == 0 {
        #[allow(clippy::single_range_in_vec_init)]
        return vec![first.min(count - 1)..count];
    }
    let from = first.min(mips - 1);
    (0..slices)
        .map(|slice| slice * mips + from..(slice + 1) * mips)
        .collect()
}

/// The upload layout of the subresources [`copy_ranges`] picks for a host
/// texture of description `host`, whose level 0 is title level `top`:
/// ranges follow each other, each starting on [`PLACEMENT`].
fn copy_plan(host: &D3D12_RESOURCE_DESC, first: u32, top: u32) -> Option<CopyPlan> {
    let gpu = crate::host::host()?;
    let mips = u32::from(host.MipLevels).max(1);
    let volume = host.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let mut laid = CopyPlan {
        parts: Vec::new(),
        subresources: Vec::new(),
        total: 0,
    };
    for range in copy_ranges(mips, u32::from(host.DepthOrArraySize), volume, first) {
        let at = laid.total.next_multiple_of(PLACEMENT);
        let n = range.len();
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
        let mut row_counts = vec![0u32; n];
        let mut range_bytes = 0u64;
        // SAFETY: both output arrays hold one element per subresource asked.
        unsafe {
            gpu.device.GetCopyableFootprints(
                host,
                range.start,
                n as u32,
                0,
                Some(footprints.as_mut_ptr()),
                Some(row_counts.as_mut_ptr()),
                None,
                Some(&mut range_bytes),
            );
        }
        for ((subresource, mut placed), rows) in range.zip(footprints).zip(row_counts) {
            placed.Offset += at;
            let (level, slice) = if volume {
                (subresource, 0)
            } else {
                (subresource % mips, subresource / mips)
            };
            laid.parts.push(crate::texture::TexturePart {
                mip: top + level,
                slice,
                footprint: placed,
                rows,
            });
            laid.subresources.push(subresource);
        }
        laid.total = at + range_bytes;
    }
    Some(laid)
}

/// The upload layout of a texture object's host copy (`host`), whose
/// level 0 is the title's, from host level `first` on.
pub(super) fn copy_plan_for(host: &D3D12_RESOURCE_DESC, first: u32) -> Option<CopyPlan> {
    copy_plan(host, first, 0)
}

/// The pieces of memory laid out as `layout` that hold its levels from
/// `first` on. One slice: a prefix of the memory (`Layout::bytes_from`).
/// Several slices: the same prefix of each slice (the title's level commit,
/// `tex_mip_commit_levels_q` 0x1443C4850, reads and maps them so). `None`
/// where the layout's slices are not the title's (3D, thick blocks,
/// multisampled) and `first` asks for part of them.
pub(super) fn level_pieces(console: &Layout, first: u32) -> Option<Vec<Piece>> {
    let desc = &console.desc;
    if first == 0 || first >= desc.mips {
        return Some(vec![(0, console.size)]);
    }
    if console.slices == 1 {
        return Some(vec![(0, console.bytes_from(first))]);
    }
    if console.thick || desc.samples != 1 || desc.dimension == Dimension::Tex3d {
        return None;
    }
    // Within a slice the smaller levels lie first: the levels from `first`
    // end where the furthest of them ends.
    let level_end = |level: &pegasus_formats::texture::Mip| match level.tail {
        Some(_) => console.alignment,
        None => {
            level.offset
                + u64::from(level.pitch) * u64::from(level.rows) * u64::from(desc.element_bytes)
        }
    };
    let furthest = console.mips[first as usize..].iter().map(level_end).max();
    let prefix = furthest.map_or(console.slice_size, |end| end.min(console.slice_size));
    let per_slice =
        (0..u64::from(console.slices)).map(|slice| (slice * console.slice_size, prefix));
    Some(per_slice.collect())
}

/// Pieces of several textures at one address as one sorted list, pieces
/// that touch or overlap joined.
pub(super) fn join_pieces(mut pieces: Vec<Piece>) -> Vec<Piece> {
    pieces.sort_unstable();
    let mut merged: Vec<Piece> = Vec::with_capacity(pieces.len());
    for (at, len) in pieces {
        if let Some((start, run)) = merged.last_mut()
            && at <= *start + *run
        {
            *run = (*run).max(at + len - *start);
            continue;
        }
        merged.push((at, len));
    }
    merged
}

/// A hash of the `pieces` of `bytes` (one piece from 0 hashed as a slice).
pub(super) fn hash_pieces(bytes: &[u8], pieces: &[Piece]) -> blake3::Hash {
    let span = |&(at, len): &Piece| &bytes[at as usize..(at + len) as usize];
    match pieces {
        [single @ (0, _)] => blake3::hash(span(single)),
        _ => {
            let mut digest = blake3::Hasher::default();
            pieces.iter().for_each(|p| {
                digest.update(span(p));
            });
            digest.finalize()
        }
    }
}

/// Whether the device takes block-compressed textures whose top level is
/// not a whole number of blocks (D3D12 options 8). Asked once.
fn device_takes_partial_blocks() -> bool {
    static ANSWER: OnceLock<bool> = OnceLock::new();
    *ANSWER.get_or_init(|| {
        let Some(gpu) = crate::host::host() else { return false };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS8::default();
        // SAFETY: the query writes one structure of the size passed.
        let queried = unsafe {
            gpu.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS8,
                std::ptr::from_mut(&mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
        };
        let takes = queried.is_ok() && options.UnalignedBlockTexturesSupported.as_bool();
        tracing::debug!(
            unaligned_blocks = takes,
            "texture events: host textures cut below a block-compressed level that is not whole blocks {}",
            if takes { "start at that level" } else { "keep the title's level 0" }
        );
        takes
    })
}

/// Whether title level `level` of `layout`'s description is not a whole
/// number of compression blocks wide or high.
fn partial_blocks_at(console: &Layout, level: u32) -> bool {
    let edge = console.desc.block.max(1);
    let side = |n: u32| !(n >> level).max(1).is_multiple_of(edge);
    edge > 1 && (side(console.desc.width) || side(console.desc.height))
}

/// Cache key: description, first level shown, whether a mip handle's.
type ShapeKey = ([u32; 14], u32, bool);

/// Built shapes (`None`: the layout library does not know the description).
static BUILT: Mutex<BTreeMap<ShapeKey, Option<Arc<LevelShape>>>> = Mutex::new(BTreeMap::new());

/// The shared shape for description `key` shown from level `first`
/// (`handle`: a mip handle's texture).
pub(super) fn shape(key: &[u32; 14], first: u32, handle: bool) -> Option<Arc<LevelShape>> {
    let wanted: ShapeKey = (*key, first, handle);
    let cached = BUILT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&wanted)
        .cloned();
    if let Some(known) = cached {
        return known;
    }
    // Built with the cache unlocked: the layout and the device probe may
    // take a while, and nothing here needs them serialised.
    let built = build(key, first, handle).map(Arc::new);
    BUILT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(wanted)
        .or_insert(built)
        .clone()
}

/// For `crate::mips`: the shape of a handle's texture of title description
/// `desc` that holds every level from `first_level` down.
pub(crate) fn handle_shape(desc: &[u32; 14], first_level: u32) -> Option<Arc<LevelShape>> {
    shape(desc, first_level, true)
}

/// A placed texture keeps the shown levels only where the layout puts them
/// at the start of its memory (else it holds every level); a handle's
/// texture always holds exactly the shown ones, of every slice, since its
/// bytes come from the handle's own reads and copies.
fn build(desc: &[u32; 14], first: u32, handle: bool) -> Option<LevelShape> {
    let console = crate::resource::placed_layout(desc)?;
    let level_count = console.desc.mips;
    if level_count == 0 || console.desc.swizzle.xor() {
        return None;
    }
    let part_shown = (1..level_count).contains(&first);
    let first_read = match part_shown && (handle || console.bytes_from(first) < console.size) {
        true => first,
        false => 0,
    };
    // A host texture may only start at a level of partial blocks where the
    // device allows it; else it starts at the title's level 0 and the view
    // is moved instead.
    let start_level = if first_read > 0
        && partial_blocks_at(&console, first_read)
        && !device_takes_partial_blocks()
    {
        0
    } else {
        first_read
    };
    let span = console.bytes_from(first_read);
    let built = LevelShape {
        top: start_level,
        first_read,
        host_levels: level_count - start_level,
        read_span: span as usize,
        pieces: vec![(0, span)],
        shown_bytes: crate::resource::placed_bytes_from(desc, first).unwrap_or(span),
        host_title: crate::resource::placed_desc_from(desc, start_level, level_count),
        plan: OnceLock::new(),
        console,
    };
    Some(built)
}
