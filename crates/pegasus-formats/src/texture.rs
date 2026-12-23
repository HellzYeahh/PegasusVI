//! Console GPU (AMD RDNA2 / GFX10.3) tiled texture addressing, surface geometry
//! calculation, and CPU detile/tile transfer kernels.
//!
//! All coordinates operate in *elements*: single texels for uncompressed formats,
//! or 4×4 blocks for block-compressed (BCn) formats. Within each logical slice
//! (or single mip chain for thick 3D volumes), levels are packed smallest-first
//! with the shared mip-tail tile at offset `0` and mip `0` last.
//!
//! Surface geometry, macro-tile extents, mip-tail placement, and 256-byte RB+
//! micro-tile bit equations follow AMD's GFX10 address library (AddrLib, Mesa
//! `src/amd/addrlib`: `gfx10addrlib.cpp`, `addrlib2.cpp`, and
//! `gfx10SwizzlePattern.h`). AMD AddrLib MIT license notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use std::sync::LazyLock;

/// GFX10.3 hardware swizzle mode identifier (matching AMD AddrLib `ADDR_SW_*` numbering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

#[derive(Clone, Copy, PartialEq, Eq)]
enum SwizzleClass {
    Linear,
    Standard,
    Display,
    RenderRotated,
    DepthZ,
}

#[derive(Clone, Copy)]
struct SwizzleSpec {
    tile_log2: u32,
    class: SwizzleClass,
    has_xor: bool,
}

impl Swizzle {
    pub const LINEAR: Self = Self(0);
    pub const SW_256B_S: Self = Self(1);
    pub const SW_256B_D: Self = Self(2);
    pub const SW_4KB_S: Self = Self(5);
    pub const SW_4KB_D: Self = Self(6);
    pub const SW_64KB_S: Self = Self(9);
    pub const SW_64KB_D: Self = Self(10);
    pub const SW_64KB_S_T: Self = Self(17);
    pub const SW_64KB_D_T: Self = Self(18);
    pub const SW_4KB_S_X: Self = Self(21);
    pub const SW_4KB_D_X: Self = Self(22);
    pub const SW_4KB_R_X: Self = Self(23);
    pub const SW_64KB_Z_X: Self = Self(24);
    pub const SW_64KB_S_X: Self = Self(25);
    pub const SW_64KB_D_X: Self = Self(26);
    pub const SW_64KB_R_X: Self = Self(27);

    const fn classify(self) -> Option<SwizzleSpec> {
        use SwizzleClass::{DepthZ, Display, Linear, RenderRotated, Standard};
        let (tile_log2, class, has_xor) = match self.0 {
            0 => (0, Linear, false),
            1 => (8, Standard, false),
            2 => (8, Display, false),
            5 => (12, Standard, false),
            6 => (12, Display, false),
            9 => (16, Standard, false),
            10 => (16, Display, false),
            17 => (16, Standard, true),
            18 => (16, Display, true),
            21 => (12, Standard, true),
            22 => (12, Display, true),
            23 => (12, RenderRotated, true),
            24 => (16, DepthZ, true),
            25 => (16, Standard, true),
            26 => (16, Display, true),
            27 => (16, RenderRotated, true),
            _ => return None,
        };
        Some(SwizzleSpec {
            tile_log2,
            class,
            has_xor,
        })
    }

    /// Returns `log2` of the tile byte size (`0` for linear), or `None` if unsupported on GFX10.
    pub fn block_log2(self) -> Option<u32> {
        self.classify().map(|spec| spec.tile_log2)
    }

    fn is_standard(self) -> bool {
        self.classify()
            .is_some_and(|spec| spec.class == SwizzleClass::Standard)
    }

    fn is_display(self) -> bool {
        self.classify()
            .is_some_and(|spec| spec.class == SwizzleClass::Display)
    }

    fn is_depth_z(self) -> bool {
        self.classify()
            .is_some_and(|spec| spec.class == SwizzleClass::DepthZ)
    }

    /// Returns `true` for pipe/bank-XOR modes (`_T` and `_X`) whose addresses depend on GPU pipe config.
    pub fn xor(self) -> bool {
        self.classify().map_or(self.0 >= 16, |spec| spec.has_xor)
    }
}

/// Texture resource dimensionality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dimension {
    Tex3d,
    Tex2d,
    Tex1d,
}

/// Failure modes for surface layout construction and tiled/linear transfers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// Caller-supplied tiled or linear buffer is smaller than the required footprint.
    TooSmall,
    /// Valid hardware layout without CPU addressing (e.g. pipe/bank XOR or MSAA).
    Unsupported,
    /// Invalid geometry, out-of-range coordinates, or incompatible swizzle mode.
    Invalid,
}

/// Geometry and tiling specification for a single texture data plane.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Desc {
    /// GFX10.3 hardware swizzle mode.
    pub swizzle: Swizzle,
    /// Resource dimensionality (`1D`, `2D`, or `3D`).
    pub dimension: Dimension,
    /// Bytes per element (`1`, `2`, `4`, `8`, or `16`).
    pub element_bytes: u32,
    /// Texels per element edge (`1` for uncompressed, `4` for BCn).
    pub block: u32,
    /// MSAA sample count (`1`, `2`, `4`, or `8`).
    pub samples: u32,
    /// Number of mip levels in the chain (`1..=16`).
    pub mips: u32,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth in texels for 3D volumes, or array slice count for 1D/2D arrays.
    pub depth: u32,
}

impl core::fmt::Debug for Desc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Desc")
            .field("dimension", &self.dimension)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("depth", &self.depth)
            .field("mips", &self.mips)
            .field("element_bytes", &self.element_bytes)
            .field("block", &self.block)
            .field("samples", &self.samples)
            .field("swizzle", &self.swizzle)
            .finish()
    }
}

/// Placement of a mip level inside a shared macro-tile mip tail.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Tail {
    /// Element X origin inside the shared tail tile.
    pub x: u32,
    /// Element Y origin inside the shared tail tile.
    pub y: u32,
    /// Element Z origin inside the shared tail tile.
    pub z: u32,
    /// Byte offset inside the tail tile for element `(0, 0, 0)`.
    pub offset: u32,
}

impl core::fmt::Debug for Tail {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Tail")
            .field("offset", &self.offset)
            .field("x", &self.x)
            .field("y", &self.y)
            .field("z", &self.z)
            .finish()
    }
}

/// Geometry and byte placement of a single mip level inside one logical slice.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Mip {
    /// Byte offset of the first tile within the slice (`0` for tail mips).
    pub offset: u64,
    /// Tail origin when this mip resides inside the shared mip-tail block.
    pub tail: Option<Tail>,
    /// Tile-aligned element pitch along X.
    pub pitch: u32,
    /// Tile-aligned element count along Y.
    pub rows: u32,
    /// Tile-aligned depth extent (`1` for 1D/2D).
    pub depth_pitch: u32,
    /// Unpadded element width.
    pub width: u32,
    /// Unpadded element height.
    pub height: u32,
    /// Depth slices in this mip (`1` for 1D/2D).
    pub depth: u32,
}

impl core::fmt::Debug for Mip {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Mip")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("depth", &self.depth)
            .field("pitch", &self.pitch)
            .field("rows", &self.rows)
            .field("depth_pitch", &self.depth_pitch)
            .field("offset", &self.offset)
            .field("tail", &self.tail)
            .finish()
    }
}

/// Complete GFX10.3 memory layout for one texture plane.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Layout {
    /// Required base-address alignment in bytes.
    pub alignment: u64,
    /// Total byte footprint across all slices.
    pub size: u64,
    /// Byte footprint of one complete logical slice.
    pub slice_size: u64,
    /// Number of independent mip-chain slices (`1` for thick 3D volumes).
    pub slices: u32,
    /// First mip index packed into the mip tail (`mips.len()` if none).
    pub first_tail_mip: u32,
    /// True when 3D macro-tiles span multiple Z slices (`S`/`D` 3D modes).
    pub thick: bool,
    /// Macro-tile dimensions in elements (`[pitch_align, 1, 1]` for linear).
    pub block: [u32; 3],
    /// Base-2 logarithm of each `block` extent for shift/mask tile indexing.
    block_shifts: [u8; 3],
    pub desc: Desc,
    /// Per-mip placement table indexed `0..desc.mips`.
    pub mips: Vec<Mip>,
    /// Precomputed intra-tile lookup tables for CPU-addressable swizzle modes.
    lookup: Option<TileLookupRef>,
}

/// Multi-row cache-line strip plan inside a single GFX10.3 macro-tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheStripPlan {
    /// Four consecutive rows of 16 bytes pack into one 64-byte cache line.
    Quad16,
    /// Two consecutive rows of 32 bytes pack into one 64-byte cache line.
    Pair32,
    /// Two consecutive rows of 16 bytes pack into one 32-byte half-line.
    Pair16,
    /// No multi-row coalescing; copy one row at a time in `span_bytes` runs.
    PerRow,
}

/// Static intra-tile byte offset tables and strip geometry for one
/// `(pattern_kind, element_log2, block_log2)` tuple.
struct TileLookup {
    /// Per-axis intra-block byte masks for X, Y, and Z element coordinates.
    coord_off: [Box<[u32]>; 3],
    /// Contiguous X-axis run length in bytes (`4`, `8`, `16`, or `32`).
    span_bytes: usize,
    /// Number of elements covered by one contiguous X-axis run.
    span_elems: usize,
    /// Column run indices inside a macro-tile (`coord_off[0][col * span_elems] / span_bytes`).
    x_span_idx: Box<[u16]>,
    /// Column strip indices inside a macro-tile (`coord_off[0][col * span_elems] / strip_bytes`).
    x_strip_idx: Box<[u16]>,
    strip_plan: CacheStripPlan,
}

#[derive(Clone, Copy)]
struct TileLookupRef(&'static TileLookup);

impl PartialEq for TileLookupRef {
    fn eq(&self, rhs: &Self) -> bool {
        std::ptr::eq(self.0, rhs.0)
    }
}

impl Eq for TileLookupRef {}

impl std::fmt::Debug for TileLookupRef {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("TileLookup")
            .field("span_bytes", &self.0.span_bytes)
            .field("strip_plan", &self.0.strip_plan)
            .finish()
    }
}

impl TileLookup {
    fn generate(kind: usize, elem_log2: u32, block_log2: u32) -> Self {
        let coord_off = compute_axis_bit_lanes(kind, elem_log2, block_log2)
            .map(|bit_map| build_axis_offset_lut(&bit_map));
        let elem_sz = 1usize << elem_log2;
        let tile_w = coord_off[0].len();
        let tile_h = coord_off[1].len();

        // Discover the widest power-of-two X span that stays contiguous and aligned
        // across every column, row, and depth coordinate in the block.
        let mut span_elems = 1usize;
        while (span_elems << 1) <= tile_w
            && coord_off[0][span_elems] as usize == span_elems * elem_sz
        {
            span_elems <<= 1;
        }
        let mut span_bytes = span_elems * elem_sz;
        let uniform_spans = matches!(span_bytes, 4 | 8 | 16 | 32)
            && tile_w % span_elems == 0
            && (0..tile_w / span_elems).all(|col| {
                let origin = coord_off[0][col * span_elems];
                (origin as usize).is_multiple_of(span_bytes)
                    && (0..span_elems).all(|step| {
                        coord_off[0][col * span_elems + step] == origin + (step * elem_sz) as u32
                    })
            })
            && coord_off[1]
                .iter()
                .all(|&off| (off as usize).is_multiple_of(span_bytes))
            && coord_off[2]
                .iter()
                .all(|&off| (off as usize).is_multiple_of(span_bytes));

        if !uniform_spans {
            span_elems = 1;
            span_bytes = elem_sz;
        }

        let num_cols = tile_w / span_elems;
        let x_span_idx: Box<[u16]> = (0..num_cols)
            .map(|col| (coord_off[0][col * span_elems] as usize / span_bytes) as u16)
            .collect();

        let can_coalesce = |row_group: usize, strip_sz: usize| -> bool {
            if !uniform_spans
                || span_bytes * row_group != strip_sz
                || tile_h < row_group
                || tile_h % row_group != 0
            {
                return false;
            }
            let cols_aligned = (0..num_cols)
                .all(|col| (coord_off[0][col * span_elems] as usize).is_multiple_of(strip_sz));
            if !cols_aligned {
                return false;
            }
            (0..tile_h).step_by(row_group).all(|row_base| {
                let origin = coord_off[1][row_base];
                (origin as usize).is_multiple_of(strip_sz)
                    && (1..row_group)
                        .all(|dr| coord_off[1][row_base + dr] == origin + (dr * span_bytes) as u32)
            })
        };

        let (strip_plan, strip_stride) = if span_bytes == 16 && can_coalesce(4, 64) {
            (CacheStripPlan::Quad16, 64usize)
        } else if span_bytes == 32 && can_coalesce(2, 64) {
            (CacheStripPlan::Pair32, 64usize)
        } else if span_bytes == 16 && can_coalesce(2, 32) {
            (CacheStripPlan::Pair16, 32usize)
        } else {
            (CacheStripPlan::PerRow, 0usize)
        };

        let x_strip_idx: Box<[u16]> = if strip_stride != 0 {
            (0..num_cols)
                .map(|col| (coord_off[0][col * span_elems] as usize / strip_stride) as u16)
                .collect()
        } else {
            Vec::new().into_boxed_slice()
        };

        Self {
            coord_off,
            span_bytes,
            span_elems,
            x_span_idx,
            x_strip_idx,
            strip_plan,
        }
    }
}

/// Static lookup table covering all 3 swizzle families, 5 BPE sizes, and 3 tile sizes (256B/4KB/64KB).
static TILE_LOOKUPS: LazyLock<[[[TileLookup; 3]; 5]; 3]> = LazyLock::new(|| {
    std::array::from_fn(|family| {
        std::array::from_fn(|bpe_log2| {
            std::array::from_fn(|size_slot| {
                TileLookup::generate(family, bpe_log2 as u32, 8 + 4 * size_slot as u32)
            })
        })
    })
});

fn resolve_tile_lookup(family: usize, bpe_log2: u32, block_log2: u32) -> TileLookupRef {
    let size_slot = ((block_log2 - 8) >> 2) as usize;
    TileLookupRef(&TILE_LOOKUPS[family][bpe_log2 as usize][size_slot])
}

/// Source of one byte-address bit inside a 256-byte GFX10.3 RB+ micro-tile.
#[derive(Clone, Copy)]
enum LaneBit {
    /// Sub-element byte offset bit (`0..bpe_log2`).
    IntraElem,
    /// Coordinate bit `bit` along axis `axis` (`0 = X`, `1 = Y`, `2 = Z`).
    Coord { axis: u8, bit: u8 },
}

const EL: LaneBit = LaneBit::IntraElem;
const fn cx(bit: u8) -> LaneBit {
    LaneBit::Coord { axis: 0, bit }
}
const fn cy(bit: u8) -> LaneBit {
    LaneBit::Coord { axis: 1, bit }
}
const fn cz(bit: u8) -> LaneBit {
    LaneBit::Coord { axis: 2, bit }
}

/// GFX10.3 RB+ 256-byte micro-tile bit assignments indexed by `[family][bpe_log2][addr_bit]`:
/// - `family 0`: `GFX10_SW_256_S_RBPLUS` (thin Standard)
/// - `family 1`: `GFX10_SW_256_D_RBPLUS` (thin Display)
/// - `family 2`: `GFX10_SW_4K_S3_RBPLUS` (thick 3D Standard/Display)
const MICRO_LANE_MAP: [[[LaneBit; 8]; 5]; 3] = [
    // Family 0: thin Standard (S)
    [
        [cx(0), cx(1), cx(2), cx(3), cy(0), cy(1), cy(2), cy(3)],
        [EL, cx(0), cx(1), cx(2), cy(0), cy(1), cy(2), cx(3)],
        [EL, EL, cx(0), cx(1), cy(0), cy(1), cy(2), cx(2)],
        [EL, EL, EL, cx(0), cy(0), cy(1), cx(1), cx(2)],
        [EL, EL, EL, EL, cy(0), cy(1), cx(0), cx(1)],
    ],
    // Family 1: thin Display (D)
    [
        [cx(0), cx(1), cx(2), cy(1), cy(0), cy(2), cx(3), cy(3)],
        [EL, cx(0), cx(1), cx(2), cy(0), cy(1), cy(2), cx(3)],
        [EL, EL, cx(0), cx(1), cy(0), cy(1), cx(2), cy(2)],
        [EL, EL, EL, cx(0), cy(0), cx(1), cx(2), cy(1)],
        [EL, EL, EL, EL, cx(0), cy(0), cx(1), cy(1)],
    ],
    // Family 2: thick 3D (S3/D3)
    [
        [cx(0), cx(1), cz(0), cy(0), cz(1), cy(1), cx(2), cz(2)],
        [EL, cx(0), cz(0), cy(0), cz(1), cy(1), cx(1), cz(2)],
        [EL, EL, cx(0), cy(0), cz(0), cy(1), cx(1), cz(1)],
        [EL, EL, EL, cx(0), cz(0), cy(0), cx(1), cz(1)],
        [EL, EL, EL, EL, cz(0), cy(0), cx(0), cz(1)],
    ],
];

/// Computes the target address-bit index for each `(x, y, z)` coordinate bit
/// inside a tile of size `1 << tile_log2`.
fn compute_axis_bit_lanes(family: usize, bpe_log2: u32, tile_log2: u32) -> [Vec<u32>; 3] {
    let mut per_axis: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let micro_bits = &MICRO_LANE_MAP[family][bpe_log2 as usize];

    for (addr_bit, &lane) in micro_bits.iter().enumerate() {
        if let LaneBit::Coord { axis, bit } = lane {
            let slot = &mut per_axis[usize::from(axis)];
            let coord_bit = usize::from(bit);
            if slot.len() <= coord_bit {
                slot.resize(coord_bit + 1, 0);
            }
            slot[coord_bit] = addr_bit as u32;
        }
    }

    let macro_cycle: &[usize] = if family == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (step, addr_bit) in (8..tile_log2).enumerate() {
        let axis = macro_cycle[step % macro_cycle.len()];
        per_axis[axis].push(addr_bit);
    }
    per_axis
}

/// Expands a list of target address-bit positions into a `2^N` intra-tile byte offset LUT.
fn build_axis_offset_lut(bit_lanes: &[u32]) -> Box<[u32]> {
    let count = 1u32 << bit_lanes.len();
    let mut table = Vec::with_capacity(count as usize);
    for coord in 0..count {
        let mut mask = 0u32;
        for (src_bit, &dst_bit) in bit_lanes.iter().enumerate() {
            if ((coord >> src_bit) & 1) != 0 {
                mask |= 1u32 << dst_bit;
            }
        }
        table.push(mask);
    }
    table.into_boxed_slice()
}

/// Maximum mip chain length supported by GFX10 image descriptors.
const MAX_MIP_LEVELS: u32 = 16;

/// Maximum texel extent along any dimension accepted by GFX10 descriptors (16384).
const MAX_TEXEL_EXTENT: u32 = 16_384;

/// 256-byte micro-tile extents `[x, y]` for thin 2D layouts, indexed by `bpe_log2`.
const MICRO_256B_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];

/// 256-byte micro-tile extents `[x, y, z]` for thick 3D layouts, indexed by `bpe_log2`.
const MICRO_256B_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];

/// 1 KiB thick-3D seed extents `[x, y, z]` scaled up for 4 KiB / 64 KiB tiles.
const SEED_1KB_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

/// Logical element extent of mip `level` (floor-halving texels, ceil-dividing by BC block side).
fn mip_element_extent(texels: u32, level: u32, block_side: u32) -> u32 {
    (texels >> level).max(1).div_ceil(block_side)
}

/// Placement element extent of mip `level` matching AddrLib's ceil-halving of mip 0 elements.
fn mip_placement_extent(texels: u32, level: u32, block_side: u32) -> u32 {
    texels.max(1).div_ceil(block_side).div_ceil(1u32 << level)
}

fn validate_plane_desc(desc: &Desc) -> Result<u32, Error> {
    let tile_log2 = desc.swizzle.block_log2().ok_or(Error::Invalid)?;
    let in_bounds = (1..=MAX_TEXEL_EXTENT).contains(&desc.width)
        && (1..=MAX_TEXEL_EXTENT).contains(&desc.height)
        && (1..=MAX_TEXEL_EXTENT).contains(&desc.depth)
        && (1..=MAX_MIP_LEVELS).contains(&desc.mips);
    let format_ok = desc.element_bytes.is_power_of_two()
        && desc.element_bytes <= 16
        && matches!(desc.block, 1 | 4);
    let sample_ok = desc.samples.is_power_of_two()
        && desc.samples <= 8
        && (desc.samples == 1 || (desc.dimension == Dimension::Tex2d && desc.mips == 1));
    let dim_ok = match desc.dimension {
        Dimension::Tex1d => desc.height == 1,
        Dimension::Tex2d => true,
        Dimension::Tex3d => matches!(desc.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27),
    };
    if !(in_bounds && format_ok && sample_ok && dim_ok) {
        return Err(Error::Invalid);
    }
    Ok(tile_log2)
}

fn compute_macro_tile_extent(
    desc: &Desc,
    bpe_log2: u32,
    tile_log2: u32,
    is_thick: bool,
) -> [u32; 3] {
    if is_thick {
        let delta = tile_log2 - 10;
        let base_shift = delta / 3;
        let rem = delta % 3;
        let seed = SEED_1KB_3D[bpe_log2 as usize];
        return [
            seed[0] << base_shift,
            seed[1] << (base_shift + rem / 2),
            seed[2] << (base_shift + u32::from(rem != 0)),
        ];
    }
    let samples_log2 = desc.samples.trailing_zeros();
    let elems_log2 = tile_log2 - bpe_log2 - samples_log2;
    let prefer_wider = (samples_log2 & 1) == 0 || (tile_log2 & 1) != 0;
    let width_log2 = (elems_log2 + u32::from(prefer_wider)) / 2;
    [1u32 << width_log2, 1u32 << (elems_log2 - width_log2), 1]
}

struct TailRules {
    /// Nominal mip-tail tile extent before depth-stencil HTILE adjustment.
    nominal_max: [u32; 3],
    /// Effective threshold against which mip placement dimensions are compared.
    entry_gate: [u32; 3],
    /// Maximum number of trailing mips that can share the tail tile.
    max_mips: u32,
}

fn compute_tail_rules(
    desc: &Desc,
    tile_extent: [u32; 3],
    bpe_log2: u32,
    tile_log2: u32,
    is_thick: bool,
) -> TailRules {
    let mut nominal_max = tile_extent;
    if is_thick {
        match tile_log2 % 3 {
            0 => nominal_max[1] >>= 1,
            1 => nominal_max[0] >>= 1,
            _ => nominal_max[2] >>= 1,
        }
    } else {
        nominal_max[0] >>= 1;
    }

    let effective_log2 = if is_thick {
        tile_log2 - (tile_log2 - 8) / 3
    } else {
        tile_log2
    };
    let max_mips = match effective_log2 {
        8 => 0,
        9..=11 => 1 + (1u32 << (effective_log2 - 9)),
        _ => effective_log2 - 4,
    };

    // Depth-stencil HTILE tail rule: 8-bit and 16-bit Z surfaces enter the tail with 32-bit thresholds.
    let mut entry_gate = nominal_max;
    if desc.swizzle.is_depth_z() && bpe_log2 <= 1 {
        let micro_cur = MICRO_256B_2D[bpe_log2 as usize];
        let micro_32b = MICRO_256B_2D[2];
        entry_gate[0] /= micro_cur[0] / micro_32b[0];
        entry_gate[1] /= micro_cur[1] / micro_32b[1];
    }

    TailRules {
        nominal_max,
        entry_gate,
        max_mips,
    }
}

fn compute_tail_origin(
    slot_from_end: u32,
    tile_log2: u32,
    bpe_log2: u32,
    is_thick: bool,
    micro_xy: [u32; 2],
    lookup: Option<TileLookupRef>,
) -> Tail {
    let linear_tail_off: u32 = if slot_from_end > 6 {
        16u32 << slot_from_end
    } else {
        slot_from_end << 8
    };

    let extract_even_odd = |start_bit: u32| -> u32 {
        let mut acc = 0u32;
        for b in 0..6u32 {
            acc |= ((linear_tail_off >> (start_bit + 2 * b)) & 1) << b;
        }
        acc
    };

    let mut tile_x = extract_even_odd(9);
    let mut tile_y = extract_even_odd(8);
    if (tile_log2 & 1) != 0 {
        std::mem::swap(&mut tile_x, &mut tile_y);
        if (bpe_log2 & 1) != 0 {
            tile_y = (tile_y << 1) | (tile_x & 1);
            tile_x >>= 1;
        }
    }

    let origin_x = tile_x * micro_xy[0];
    let origin_y = tile_y * micro_xy[1];
    let origin_z = 0u32;

    let resolved_offset = if is_thick {
        if let Some(tbl) = lookup {
            let axes = &tbl.0.coord_off;
            axes[0][origin_x as usize] | axes[1][origin_y as usize] | axes[2][origin_z as usize]
        } else {
            let mut interleaved = 0u32;
            for bit in 0..6u32 {
                interleaved |= ((tile_y >> bit) & 1) << (8 + 3 * bit);
                interleaved |= ((tile_x >> bit) & 1) << (9 + 3 * bit);
            }
            interleaved
        }
    } else {
        linear_tail_off
    };

    Tail {
        offset: resolved_offset,
        x: origin_x,
        y: origin_y,
        z: origin_z,
    }
}

fn build_linear_layout(desc: Desc) -> Layout {
    let elem_bytes = u64::from(desc.element_bytes);
    let row_align = 256 / desc.element_bytes;
    let is_3d = desc.dimension == Dimension::Tex3d;

    let mut mips = Vec::with_capacity(desc.mips as usize);
    let mut cursor = 0u64;
    for level in (0..desc.mips).rev() {
        let rows = mip_placement_extent(desc.height, level, desc.block);
        let pitch = mip_placement_extent(desc.width, level, desc.block).next_multiple_of(row_align);
        mips.push(Mip {
            width: mip_element_extent(desc.width, level, desc.block),
            height: mip_element_extent(desc.height, level, desc.block),
            depth: if is_3d {
                mip_element_extent(desc.depth, level, 1)
            } else {
                1
            },
            pitch,
            rows,
            depth_pitch: if is_3d { desc.depth } else { 1 },
            offset: cursor,
            tail: None,
        });
        cursor += u64::from(pitch) * u64::from(rows) * elem_bytes;
    }
    mips.reverse();

    Layout {
        desc,
        block: [row_align, 1, 1],
        block_shifts: [row_align.trailing_zeros() as u8, 0, 0],
        thick: false,
        slices: desc.depth,
        slice_size: cursor,
        size: cursor * u64::from(desc.depth),
        alignment: 256,
        first_tail_mip: desc.mips,
        mips,
        lookup: None,
    }
}

fn build_tiled_layout(desc: Desc, tile_log2: u32) -> Layout {
    let bpe_log2 = desc.element_bytes.trailing_zeros();
    let elem_bytes = u64::from(desc.element_bytes);
    let tile_bytes = 1u64 << tile_log2;
    let is_3d = desc.dimension == Dimension::Tex3d;
    let is_thick = is_3d && (desc.swizzle.is_standard() || desc.swizzle.is_display());

    let tile_extent = compute_macro_tile_extent(&desc, bpe_log2, tile_log2, is_thick);
    let aligned_depth = desc.depth.next_multiple_of(tile_extent[2]);

    let lookup = (!desc.swizzle.xor() && desc.samples == 1).then(|| {
        let family = if is_thick {
            2
        } else {
            usize::from(desc.swizzle.is_display())
        };
        resolve_tile_lookup(family, bpe_log2, tile_log2)
    });

    let mut mips = Vec::with_capacity(desc.mips as usize);
    let mut first_tail_mip = desc.mips;
    let mut slice_size = 0u64;

    if desc.mips == 1 {
        let w0 = mip_element_extent(desc.width, 0, desc.block);
        let h0 = mip_element_extent(desc.height, 0, desc.block);
        let d0 = if is_3d {
            mip_element_extent(desc.depth, 0, 1)
        } else {
            1
        };
        let pitch = w0.next_multiple_of(tile_extent[0]);
        let rows = h0.next_multiple_of(tile_extent[1]);
        mips.push(Mip {
            width: w0,
            height: h0,
            depth: d0,
            pitch,
            rows,
            depth_pitch: if is_3d { aligned_depth } else { 1 },
            offset: 0,
            tail: None,
        });
        let depth_factor = if is_thick {
            u64::from(aligned_depth)
        } else {
            1u64
        };
        slice_size = u64::from(pitch)
            * u64::from(rows)
            * depth_factor
            * elem_bytes
            * u64::from(desc.samples);
    } else {
        let rules = compute_tail_rules(&desc, tile_extent, bpe_log2, tile_log2, is_thick);
        let mut level_footprints = [0u64; MAX_MIP_LEVELS as usize];

        for level in 0..desc.mips {
            let pw = mip_placement_extent(desc.width, level, desc.block);
            let ph = mip_placement_extent(desc.height, level, desc.block);
            let pd = if is_thick {
                mip_placement_extent(desc.depth, level, 1)
            } else {
                1
            };

            let fits_xy = pw <= rules.entry_gate[0] && ph <= rules.entry_gate[1];
            let fits_z = !is_thick || pd <= rules.entry_gate[2];
            if fits_xy && fits_z && (desc.mips - level) <= rules.max_mips {
                first_tail_mip = level;
                let tail_bytes = if is_thick {
                    tile_bytes
                } else {
                    tile_bytes >> tile_extent[2].trailing_zeros()
                };
                slice_size += tail_bytes;
                break;
            }

            let pitch = pw.next_multiple_of(tile_extent[0]);
            let rows = ph.next_multiple_of(tile_extent[1]);
            let padded_d = pd.next_multiple_of(tile_extent[2]);
            let plane_bytes = u64::from(pitch) * u64::from(rows) * elem_bytes;
            let bytes = if is_thick {
                plane_bytes * u64::from(padded_d)
            } else {
                plane_bytes
            };
            slice_size += bytes;
            level_footprints[level as usize] = bytes;

            mips.push(Mip {
                width: mip_element_extent(desc.width, level, desc.block),
                height: mip_element_extent(desc.height, level, desc.block),
                depth: if is_3d {
                    mip_element_extent(desc.depth, level, 1)
                } else {
                    1
                },
                pitch,
                rows,
                depth_pitch: if is_3d { padded_d } else { 1 },
                offset: 0,
                tail: None,
            });
        }

        // Standard mips sit smallest-first immediately after the optional mip-tail tile.
        let mut running_offset = if first_tail_mip < desc.mips {
            tile_bytes
        } else {
            0
        };
        for idx in (0..first_tail_mip as usize).rev() {
            mips[idx].offset = running_offset;
            running_offset += level_footprints[idx];
        }

        let micro_xy = if is_thick {
            let m = MICRO_256B_3D[bpe_log2 as usize];
            [m[0], m[1]]
        } else {
            MICRO_256B_2D[bpe_log2 as usize]
        };
        let mut tail_pitch = rules.nominal_max[0];
        let mut tail_rows = rules.nominal_max[1];

        for level in first_tail_mip..desc.mips {
            let slot_from_end = rules.max_mips - 1 - (level - first_tail_mip);
            let tail = compute_tail_origin(
                slot_from_end,
                tile_log2,
                bpe_log2,
                is_thick,
                micro_xy,
                lookup,
            );
            let depth_pitch = if is_thick {
                mip_placement_extent(desc.depth, level, 1)
                    .next_multiple_of(MICRO_256B_3D[bpe_log2 as usize][2])
            } else {
                1
            };
            mips.push(Mip {
                width: mip_element_extent(desc.width, level, desc.block),
                height: mip_element_extent(desc.height, level, desc.block),
                depth: if is_3d {
                    mip_element_extent(desc.depth, level, 1)
                } else {
                    1
                },
                pitch: tail_pitch,
                rows: tail_rows,
                depth_pitch,
                offset: 0,
                tail: Some(tail),
            });
            tail_pitch = (tail_pitch >> 1).max(micro_xy[0]);
            tail_rows = (tail_rows >> 1).max(micro_xy[1]);
        }
    }

    // Thick 3D textures lay out each mip's depth slabs sequentially inside a
    // single logical chain, so logical slice count is 1.
    let logical_slices = if is_thick {
        1
    } else {
        aligned_depth / tile_extent[2]
    };
    let shifts = tile_extent.map(|extent| extent.trailing_zeros() as u8);

    Layout {
        desc,
        block: tile_extent,
        block_shifts: shifts,
        thick: is_thick,
        slices: logical_slices,
        slice_size,
        size: slice_size * u64::from(logical_slices),
        alignment: tile_bytes,
        first_tail_mip,
        mips,
        lookup,
    }
}

impl Layout {
    /// Computes the GFX10.3 layout for one texture plane described by `desc`.
    pub fn new(desc: &Desc) -> Result<Self, Error> {
        let tile_log2 = validate_plane_desc(desc)?;
        if tile_log2 == 0 {
            Ok(build_linear_layout(*desc))
        } else {
            Ok(build_tiled_layout(*desc, tile_log2))
        }
    }

    /// Returns whether CPU addressing (`offset`, `detile`, `tile`) is supported:
    /// linear layouts and single-sampled non-XOR (`_S`/`_D`) swizzle modes.
    /// Pipe/bank XOR (`_X`/`_T`) and MSAA targets are rendered natively on the host GPU.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || self.lookup.is_some()
    }

    /// Splits a Z coordinate into `(slab_or_array_slice, local_z_in_tile)`.
    fn split_z(&self, z: u32) -> (u32, u32) {
        if !self.thick {
            return (z, 0);
        }
        let z_shift = self.block_shifts[2];
        (z >> z_shift, z & ((1u32 << z_shift) - 1))
    }

    /// Returns the byte offset of element `(x, y)` in mip `mip` and slice/depth `z`.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let level = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let z_limit = if self.desc.dimension == Dimension::Tex3d {
            level.depth
        } else {
            self.slices
        };
        if x >= level.width || y >= level.height || z >= z_limit {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }

        let (slab_or_slice, local_z) = self.split_z(z);
        let base_off = self.slice_base_offset(level, slab_or_slice);
        if self.desc.swizzle == Swizzle::LINEAR {
            let elem_idx = u64::from(y) * u64::from(level.pitch) + u64::from(x);
            return Ok(base_off + elem_idx * u64::from(self.desc.element_bytes));
        }

        let yz_part = self.tiled_row_offset(level, y, local_z);
        let x_part = self.tiled_col_offset(level, x);
        Ok(base_off + yz_part + x_part)
    }

    #[inline]
    fn slice_base_offset(&self, m: &Mip, slab_or_slice: u32) -> u64 {
        if self.thick {
            let plane_elems = u64::from(m.pitch) * u64::from(m.rows);
            let slab_bytes =
                plane_elems * u64::from(self.block[2]) * u64::from(self.desc.element_bytes);
            m.offset + u64::from(slab_or_slice) * slab_bytes
        } else {
            u64::from(slab_or_slice) * self.slice_size + m.offset
        }
    }

    fn tiled_row_offset(&self, m: &Mip, y: u32, local_z: u32) -> u64 {
        let coord_off = &self.lookup.expect("addressable tiled layout").0.coord_off;
        let [x_shift, y_shift, _] = self.block_shifts;
        let tile_shift = self.alignment.trailing_zeros();
        let gy = y + m.tail.map_or(0, |t| t.y);
        let gz = local_z + m.tail.map_or(0, |t| t.z);
        let macro_rows_before = u64::from(gy >> y_shift) * u64::from(m.pitch >> x_shift);
        let y_local = (gy & ((1u32 << y_shift) - 1)) as usize;
        (macro_rows_before << tile_shift)
            + u64::from(coord_off[1][y_local] | coord_off[2][gz as usize])
    }

    fn tiled_col_offset(&self, m: &Mip, x: u32) -> u64 {
        let coord_off = &self.lookup.expect("addressable tiled layout").0.coord_off;
        let x_shift = self.block_shifts[0];
        let tile_shift = self.alignment.trailing_zeros();
        let gx = x + m.tail.map_or(0, |t| t.x);
        let tile_col = u64::from(gx >> x_shift) << tile_shift;
        let x_local = (gx & ((1u32 << x_shift) - 1)) as usize;
        tile_col + u64::from(coord_off[0][x_local])
    }

    /// Returns the number of depth slices belonging to subresource `mip` (`1` for 1D/2D).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |level| level.depth)
    }

    /// Returns the byte extent from offset `0` required to hold mip `first` and all
    /// smaller mips in a single-slice streamed texture (or the full [`Self::size`]
    /// for multi-slice / 3D / MSAA layouts).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let single_slice_flat = first > 0
            && first < self.desc.mips
            && self.slices == 1
            && !self.thick
            && self.desc.dimension != Dimension::Tex3d
            && self.desc.samples == 1;
        if !single_slice_flat {
            return self.size;
        }
        let elem_bytes = u64::from(self.desc.element_bytes);
        let mut required = 0u64;
        for level in &self.mips[first as usize..] {
            let end = if level.tail.is_some() {
                self.alignment
            } else {
                level.offset + u64::from(level.pitch) * u64::from(level.rows) * elem_bytes
            };
            if end > required {
                required = end;
            }
        }
        if required == 0 {
            self.size
        } else {
            required.min(self.size)
        }
    }

    /// Copies one subresource from console tiled memory into linear rows.
    pub fn detile(
        &self,
        tiled_src: &[u8],
        level_idx: u32,
        array_slice: u32,
        linear_dst: &mut [u8],
        row_stride: usize,
        slice_stride: usize,
    ) -> Result<(), Error> {
        self.transfer_subresource::<true>(
            tiled_src,
            linear_dst,
            level_idx,
            array_slice,
            row_stride,
            slice_stride,
        )
    }

    /// Copies one subresource from linear rows into console tiled memory.
    pub fn tile(
        &self,
        tiled_dst: &mut [u8],
        level_idx: u32,
        array_slice: u32,
        linear_src: &[u8],
        row_stride: usize,
        slice_stride: usize,
    ) -> Result<(), Error> {
        self.transfer_subresource::<false>(
            linear_src,
            tiled_dst,
            level_idx,
            array_slice,
            row_stride,
            slice_stride,
        )
    }

    fn validate_transfer_args(
        &self,
        level_idx: u32,
        array_slice: u32,
        tiled_len: usize,
        linear_len: usize,
        row_stride: usize,
        slice_stride: usize,
    ) -> Result<(&Mip, u32, usize, usize), Error> {
        let level = self.mips.get(level_idx as usize).ok_or(Error::Invalid)?;
        let base_slice = match self.desc.dimension {
            Dimension::Tex3d if array_slice != 0 => return Err(Error::Invalid),
            Dimension::Tex3d => 0,
            _ => array_slice,
        };
        if base_slice >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }

        let elem_bytes = self.desc.element_bytes as usize;
        let active_row_bytes = level.width as usize * elem_bytes;
        let depth_span = (level.depth as usize - 1)
            .checked_mul(slice_stride)
            .ok_or(Error::TooSmall)?;
        let row_span = (level.height as usize - 1)
            .checked_mul(row_stride)
            .ok_or(Error::TooSmall)?;
        let min_linear = depth_span
            .checked_add(row_span)
            .and_then(|off| off.checked_add(active_row_bytes))
            .ok_or(Error::TooSmall)?;

        if tiled_len < self.bytes_from(level_idx) as usize
            || linear_len < min_linear
            || row_stride < active_row_bytes
        {
            return Err(Error::TooSmall);
        }
        Ok((level, base_slice, elem_bytes, active_row_bytes))
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer_subresource<const TO_LINEAR: bool>(
        &self,
        input_buf: &[u8],
        output_buf: &mut [u8],
        level_idx: u32,
        array_slice: u32,
        row_stride: usize,
        slice_stride: usize,
    ) -> Result<(), Error> {
        let (tiled_len, linear_len) = if TO_LINEAR {
            (input_buf.len(), output_buf.len())
        } else {
            (output_buf.len(), input_buf.len())
        };
        let (level, first, elem_bytes, row_bytes) = self.validate_transfer_args(
            level_idx,
            array_slice,
            tiled_len,
            linear_len,
            row_stride,
            slice_stride,
        )?;
        let depth = level.depth;

        if self.desc.swizzle == Swizzle::LINEAR {
            let pitch_bytes = u64::from(level.pitch) * elem_bytes as u64;
            for z in 0..depth {
                let (slice_idx, _) = self.split_z(first + z);
                let slice_origin = u64::from(slice_idx) * self.slice_size + level.offset;
                for y in 0..level.height {
                    let linear_row = z as usize * slice_stride + y as usize * row_stride;
                    let tiled_off = (slice_origin + u64::from(y) * pitch_bytes) as usize;
                    copy_byte_span::<TO_LINEAR>(
                        input_buf, output_buf, tiled_off, linear_row, row_bytes,
                    );
                }
            }
            return Ok(());
        }

        let lookup = self.lookup.ok_or(Error::Unsupported)?.0;
        let tile_bits = self.alignment.trailing_zeros();
        let tile_size = self.alignment as usize;

        if let Some(tail_info) = level.tail {
            self.walk_mip_tail::<TO_LINEAR>(
                input_buf,
                output_buf,
                level,
                tail_info,
                lookup,
                first,
                depth,
                elem_bytes,
                row_stride,
                slice_stride,
            );
            return Ok(());
        }

        // Walk macro-tile by macro-tile so each 4 KiB / 64 KiB tile stays resident
        // in L1/L2 cache and adjacent rows sharing a cache line transfer together.
        let tile_w_elems = self.block[0] as usize;
        let tile_h_elems = self.block[1] as usize;
        let tiles_across = (level.pitch >> self.block_shifts[0]) as usize;
        let num_tile_rows = (level.height as usize).div_ceil(tile_h_elems);
        let num_tile_cols = (level.width as usize).div_ceil(tile_w_elems);

        for z in 0..depth {
            let (slab_idx, inner_z) = self.split_z(first + z);
            let slice_off = self.slice_base_offset(level, slab_idx) as usize;
            let z_mask = lookup.coord_off[2][inner_z as usize] as usize;
            let z_linear_base = z as usize * slice_stride;

            for ty_idx in 0..num_tile_rows {
                let row_origin = ty_idx * tile_h_elems;
                let clamped_h = (level.height as usize - row_origin).min(tile_h_elems);
                let tile_strip_off = slice_off + ((ty_idx * tiles_across) << tile_bits);

                for tx_idx in 0..num_tile_cols {
                    let col_origin = tx_idx * tile_w_elems;
                    let clamped_w = (level.width as usize - col_origin).min(tile_w_elems);
                    let job = MacroTileJob {
                        tile_offset: tile_strip_off + (tx_idx << tile_bits),
                        tile_bytes: tile_size,
                        linear_origin: z_linear_base
                            + row_origin * row_stride
                            + col_origin * elem_bytes,
                        linear_stride: row_stride,
                        elem_size: elem_bytes,
                        z_mask,
                        lookup,
                    };
                    transfer_macro_tile::<TO_LINEAR>(
                        input_buf, output_buf, &job, clamped_w, clamped_h, tile_bits,
                    );
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_mip_tail<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        m: &Mip,
        tail_info: Tail,
        lookup: &TileLookup,
        first_slice: u32,
        depth: u32,
        elem_size: usize,
        row_pitch: usize,
        depth_pitch: usize,
    ) {
        thread_local! {
            static TAIL_SPANS: std::cell::RefCell<Vec<(usize, usize, usize)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let origin_x = tail_info.x as usize;
        let origin_y = tail_info.y as usize;
        let origin_z = tail_info.z as usize;
        let elem_w = m.width as usize;

        TAIL_SPANS.with(|cell| {
            let mut spans = cell.borrow_mut();
            spans.clear();
            let mut col = 0usize;
            while col < elem_w {
                let start_off = lookup.coord_off[0][origin_x + col] as usize;
                let mut run_len = 1usize;
                while col + run_len < elem_w
                    && lookup.coord_off[0][origin_x + col + run_len] as usize
                        == start_off + run_len * elem_size
                {
                    run_len += 1;
                }
                spans.push((start_off, col * elem_size, run_len * elem_size));
                col += run_len;
            }

            let split_idx = spans.len().saturating_sub(1);
            let (prefix, tail_span) = spans.split_at(split_idx);
            let uniform_chunk = prefix.first().map(|s| s.2).filter(|&sz| {
                prefix
                    .iter()
                    .all(|&(off, _, len)| len == sz && off % sz == 0)
            });

            for z in 0..depth {
                let (slab_idx, inner_z) = self.split_z(first_slice + z);
                let slice_off = self.slice_base_offset(m, slab_idx) as usize;
                let z_mask = lookup.coord_off[2][origin_z + inner_z as usize] as usize;
                let z_linear_base = z as usize * depth_pitch;
                for row_i in 0..m.height as usize {
                    let tile_row_off =
                        slice_off + ((lookup.coord_off[1][origin_y + row_i] as usize) | z_mask);
                    let lin_row_off = z_linear_base + row_i * row_pitch;
                    match uniform_chunk {
                        Some(8) if tile_row_off.is_multiple_of(8) => {
                            transfer_span_list::<8, DETILE>(
                                src,
                                dst,
                                prefix,
                                tile_row_off,
                                lin_row_off,
                            )
                        }
                        Some(16) if tile_row_off.is_multiple_of(16) => {
                            transfer_span_list::<16, DETILE>(
                                src,
                                dst,
                                prefix,
                                tile_row_off,
                                lin_row_off,
                            )
                        }
                        Some(32) if tile_row_off.is_multiple_of(32) => {
                            transfer_span_list::<32, DETILE>(
                                src,
                                dst,
                                prefix,
                                tile_row_off,
                                lin_row_off,
                            )
                        }
                        Some(64) if tile_row_off.is_multiple_of(64) => {
                            transfer_span_list::<64, DETILE>(
                                src,
                                dst,
                                prefix,
                                tile_row_off,
                                lin_row_off,
                            )
                        }
                        Some(128) if tile_row_off.is_multiple_of(128) => {
                            transfer_span_list::<128, DETILE>(
                                src,
                                dst,
                                prefix,
                                tile_row_off,
                                lin_row_off,
                            )
                        }
                        _ => transfer_span_list::<0, DETILE>(
                            src,
                            dst,
                            prefix,
                            tile_row_off,
                            lin_row_off,
                        ),
                    }
                    transfer_span_list::<0, DETILE>(src, dst, tail_span, tile_row_off, lin_row_off);
                }
            }
        });
    }
}

struct MacroTileJob<'a> {
    tile_offset: usize,
    tile_bytes: usize,
    linear_origin: usize,
    linear_stride: usize,
    elem_size: usize,
    z_mask: usize,
    lookup: &'a TileLookup,
}

#[inline]
fn copy_byte_span<const TO_LINEAR: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled_pos: usize,
    linear_pos: usize,
    byte_len: usize,
) {
    if TO_LINEAR {
        dst[linear_pos..linear_pos + byte_len]
            .copy_from_slice(&src[tiled_pos..tiled_pos + byte_len]);
    } else {
        dst[tiled_pos..tiled_pos + byte_len]
            .copy_from_slice(&src[linear_pos..linear_pos + byte_len]);
    }
}

/// Transfers a list of intra-row byte runs between tiled and linear storage,
/// using fixed-size chunk copies when all runs share an aligned width `CHUNK`.
fn transfer_span_list<const CHUNK: usize, const TO_LINEAR: bool>(
    src: &[u8],
    dst: &mut [u8],
    spans: &[(usize, usize, usize)],
    tile_row_base: usize,
    linear_row_base: usize,
) {
    if CHUNK == 0 {
        for &(tile_delta, lin_delta, width) in spans {
            copy_byte_span::<TO_LINEAR>(
                src,
                dst,
                tile_row_base + tile_delta,
                linear_row_base + lin_delta,
                width,
            );
        }
        return;
    }

    let total_bytes = spans.len() * CHUNK;
    if TO_LINEAR {
        let tiled_cells = src.as_chunks::<CHUNK>().0;
        let dst_cells = dst[linear_row_base..linear_row_base + total_bytes]
            .as_chunks_mut::<CHUNK>()
            .0;
        for (cell_out, &(tile_delta, _, _)) in dst_cells.iter_mut().zip(spans) {
            *cell_out = tiled_cells[(tile_row_base + tile_delta) / CHUNK];
        }
    } else {
        let tiled_cells = dst.as_chunks_mut::<CHUNK>().0;
        let src_cells = src[linear_row_base..linear_row_base + total_bytes]
            .as_chunks::<CHUNK>()
            .0;
        for (cell_in, &(tile_delta, _, _)) in src_cells.iter().zip(spans) {
            tiled_cells[(tile_row_base + tile_delta) / CHUNK] = *cell_in;
        }
    }
}

fn transfer_macro_tile<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    job: &MacroTileJob<'_>,
    clamped_w: usize,
    clamped_h: usize,
    tile_bits: u32,
) {
    let lkp = job.lookup;
    let whole_spans = clamped_w / lkp.span_elems;
    let edge_col_start = whole_spans * lkp.span_elems;
    let mut row_cursor = 0usize;

    if whole_spans > 0 {
        let strips = &lkp.x_strip_idx[..whole_spans.min(lkp.x_strip_idx.len())];
        let strip_aligned = !strips.is_empty()
            && match lkp.strip_plan {
                CacheStripPlan::Quad16 | CacheStripPlan::Pair32 => job.z_mask.is_multiple_of(64),
                CacheStripPlan::Pair16 => job.z_mask.is_multiple_of(32),
                CacheStripPlan::PerRow => false,
            };
        if strip_aligned {
            row_cursor = match tile_bits {
                16 => exec_coalesced_strips::<1024, 2048, DETILE>(src, dst, job, clamped_h, strips),
                12 => exec_coalesced_strips::<64, 128, DETILE>(src, dst, job, clamped_h, strips),
                8 => exec_coalesced_strips::<4, 8, DETILE>(src, dst, job, clamped_h, strips),
                _ => 0,
            };
        }

        let span_cols = &lkp.x_span_idx[..whole_spans];
        let span_row_bytes = whole_spans * lkp.span_bytes;
        while row_cursor < clamped_h {
            let yz_off = (lkp.coord_off[1][row_cursor] as usize) | job.z_mask;
            let row_lin = job.linear_origin + row_cursor * job.linear_stride;
            match lkp.span_bytes {
                32 => exec_row_spans::<32, DETILE>(
                    src,
                    dst,
                    job,
                    span_cols,
                    yz_off >> 5,
                    row_lin,
                    span_row_bytes,
                ),
                16 => exec_row_spans::<16, DETILE>(
                    src,
                    dst,
                    job,
                    span_cols,
                    yz_off >> 4,
                    row_lin,
                    span_row_bytes,
                ),
                8 => exec_row_spans::<8, DETILE>(
                    src,
                    dst,
                    job,
                    span_cols,
                    yz_off >> 3,
                    row_lin,
                    span_row_bytes,
                ),
                4 => exec_row_spans::<4, DETILE>(
                    src,
                    dst,
                    job,
                    span_cols,
                    yz_off >> 2,
                    row_lin,
                    span_row_bytes,
                ),
                bad => unreachable!("unexpected span width {bad} in tile lookup"),
            }
            row_cursor += 1;
        }
    }

    // Rightmost partial-span elements when texture width is not a multiple of `span_elems`.
    if edge_col_start < clamped_w {
        for local_y in 0..clamped_h {
            let yz_off = (lkp.coord_off[1][local_y] as usize) | job.z_mask;
            let row_lin = job.linear_origin + local_y * job.linear_stride;
            for local_x in edge_col_start..clamped_w {
                let tiled_pos = job.tile_offset + ((lkp.coord_off[0][local_x] as usize) | yz_off);
                let linear_pos = row_lin + local_x * job.elem_size;
                copy_byte_span::<DETILE>(src, dst, tiled_pos, linear_pos, job.elem_size);
            }
        }
    }
}

fn exec_coalesced_strips<const LINES64: usize, const HALF32: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    job: &MacroTileJob<'_>,
    clamped_h: usize,
    strips: &[u16],
) -> usize {
    let lkp = job.lookup;
    let tile_slice_end = job.tile_offset + job.tile_bytes;
    let mut y_idx = 0usize;

    match lkp.strip_plan {
        CacheStripPlan::Quad16 => {
            let limit = clamped_h & !3;
            if DETILE {
                let lines = src[job.tile_offset..tile_slice_end].as_chunks::<64>().0;
                while y_idx < limit {
                    let line_base = ((lkp.coord_off[1][y_idx] as usize) | job.z_mask) >> 6;
                    unpack_quad16_strip::<LINES64>(
                        lines,
                        strips,
                        line_base,
                        &mut dst[job.linear_origin + y_idx * job.linear_stride..],
                        job.linear_stride,
                    );
                    y_idx += 4;
                }
            } else {
                let lines = dst[job.tile_offset..tile_slice_end].as_chunks_mut::<64>().0;
                while y_idx < limit {
                    let line_base = ((lkp.coord_off[1][y_idx] as usize) | job.z_mask) >> 6;
                    pack_quad16_strip::<LINES64>(
                        lines,
                        strips,
                        line_base,
                        &src[job.linear_origin + y_idx * job.linear_stride..],
                        job.linear_stride,
                    );
                    y_idx += 4;
                }
            }
        }
        CacheStripPlan::Pair32 => {
            let limit = clamped_h & !1;
            if DETILE {
                let lines = src[job.tile_offset..tile_slice_end].as_chunks::<64>().0;
                while y_idx < limit {
                    let line_base = ((lkp.coord_off[1][y_idx] as usize) | job.z_mask) >> 6;
                    unpack_pair_strip::<64, 32, LINES64>(
                        lines,
                        strips,
                        line_base,
                        &mut dst[job.linear_origin + y_idx * job.linear_stride..],
                        job.linear_stride,
                    );
                    y_idx += 2;
                }
            } else {
                let lines = dst[job.tile_offset..tile_slice_end].as_chunks_mut::<64>().0;
                while y_idx < limit {
                    let line_base = ((lkp.coord_off[1][y_idx] as usize) | job.z_mask) >> 6;
                    pack_pair_strip::<64, 32, LINES64>(
                        lines,
                        strips,
                        line_base,
                        &src[job.linear_origin + y_idx * job.linear_stride..],
                        job.linear_stride,
                    );
                    y_idx += 2;
                }
            }
        }
        CacheStripPlan::Pair16 => {
            let limit = clamped_h & !1;
            if DETILE {
                let halves = src[job.tile_offset..tile_slice_end].as_chunks::<32>().0;
                while y_idx < limit {
                    let half_base = ((lkp.coord_off[1][y_idx] as usize) | job.z_mask) >> 5;
                    unpack_pair_strip::<32, 16, HALF32>(
                        halves,
                        strips,
                        half_base,
                        &mut dst[job.linear_origin + y_idx * job.linear_stride..],
                        job.linear_stride,
                    );
                    y_idx += 2;
                }
            } else {
                let halves = dst[job.tile_offset..tile_slice_end].as_chunks_mut::<32>().0;
                while y_idx < limit {
                    let half_base = ((lkp.coord_off[1][y_idx] as usize) | job.z_mask) >> 5;
                    pack_pair_strip::<32, 16, HALF32>(
                        halves,
                        strips,
                        half_base,
                        &src[job.linear_origin + y_idx * job.linear_stride..],
                        job.linear_stride,
                    );
                    y_idx += 2;
                }
            }
        }
        CacheStripPlan::PerRow => {}
    }
    y_idx
}

#[inline]
fn unpack_quad16_strip<const TOTAL_LINES: usize>(
    lines: &[[u8; 64]],
    x_strips: &[u16],
    y_line_base: usize,
    dst_rows: &mut [u8],
    stride: usize,
) {
    let idx_mask = TOTAL_LINES - 1;
    let cols = x_strips.len();
    let row_bytes = cols << 4;
    let (r0, rem) = dst_rows.split_at_mut(stride);
    let (r1, rem) = rem.split_at_mut(stride);
    let (r2, r3) = rem.split_at_mut(stride);
    let out0 = r0[..row_bytes].as_chunks_mut::<16>().0;
    let out1 = r1[..row_bytes].as_chunks_mut::<16>().0;
    let out2 = r2[..row_bytes].as_chunks_mut::<16>().0;
    let out3 = r3[..row_bytes].as_chunks_mut::<16>().0;
    assert_eq!(lines.len(), TOTAL_LINES);
    assert!(out0.len() == cols && out1.len() == cols && out2.len() == cols && out3.len() == cols);
    for col in 0..cols {
        let line_idx = y_line_base | usize::from(x_strips[col]);
        debug_assert!(line_idx < TOTAL_LINES);
        let q = lines[line_idx & idx_mask].as_chunks::<16>().0;
        out0[col] = q[0];
        out1[col] = q[1];
        out2[col] = q[2];
        out3[col] = q[3];
    }
}

#[inline]
fn pack_quad16_strip<const TOTAL_LINES: usize>(
    lines: &mut [[u8; 64]],
    x_strips: &[u16],
    y_line_base: usize,
    src_rows: &[u8],
    stride: usize,
) {
    let idx_mask = TOTAL_LINES - 1;
    let cols = x_strips.len();
    let row_bytes = cols << 4;
    let in0 = src_rows[..row_bytes].as_chunks::<16>().0;
    let in1 = src_rows[stride..][..row_bytes].as_chunks::<16>().0;
    let in2 = src_rows[stride * 2..][..row_bytes].as_chunks::<16>().0;
    let in3 = src_rows[stride * 3..][..row_bytes].as_chunks::<16>().0;
    assert_eq!(lines.len(), TOTAL_LINES);
    assert!(in0.len() == cols && in1.len() == cols && in2.len() == cols && in3.len() == cols);
    for col in 0..cols {
        let line_idx = y_line_base | usize::from(x_strips[col]);
        debug_assert!(line_idx < TOTAL_LINES);
        let q = lines[line_idx & idx_mask].as_chunks_mut::<16>().0;
        q[0] = in0[col];
        q[1] = in1[col];
        q[2] = in2[col];
        q[3] = in3[col];
    }
}

#[inline]
fn unpack_pair_strip<const LINE_BYTES: usize, const RUN_BYTES: usize, const TOTAL_UNITS: usize>(
    units: &[[u8; LINE_BYTES]],
    x_strips: &[u16],
    y_unit_base: usize,
    dst_rows: &mut [u8],
    stride: usize,
) {
    let idx_mask = TOTAL_UNITS - 1;
    let cols = x_strips.len();
    let row_bytes = cols * RUN_BYTES;
    let (r0, r1) = dst_rows.split_at_mut(stride);
    let out0 = r0[..row_bytes].as_chunks_mut::<RUN_BYTES>().0;
    let out1 = r1[..row_bytes].as_chunks_mut::<RUN_BYTES>().0;
    assert!(units.len() == TOTAL_UNITS && out0.len() == cols && out1.len() == cols);
    for col in 0..cols {
        let unit_idx = y_unit_base | usize::from(x_strips[col]);
        debug_assert!(unit_idx < TOTAL_UNITS);
        let halves = units[unit_idx & idx_mask].as_chunks::<RUN_BYTES>().0;
        out0[col] = halves[0];
        out1[col] = halves[1];
    }
}

#[inline]
fn pack_pair_strip<const LINE_BYTES: usize, const RUN_BYTES: usize, const TOTAL_UNITS: usize>(
    units: &mut [[u8; LINE_BYTES]],
    x_strips: &[u16],
    y_unit_base: usize,
    src_rows: &[u8],
    stride: usize,
) {
    let idx_mask = TOTAL_UNITS - 1;
    let cols = x_strips.len();
    let row_bytes = cols * RUN_BYTES;
    let in0 = src_rows[..row_bytes].as_chunks::<RUN_BYTES>().0;
    let in1 = src_rows[stride..][..row_bytes].as_chunks::<RUN_BYTES>().0;
    assert!(units.len() == TOTAL_UNITS && in0.len() == cols && in1.len() == cols);
    for col in 0..cols {
        let unit_idx = y_unit_base | usize::from(x_strips[col]);
        debug_assert!(unit_idx < TOTAL_UNITS);
        let halves = units[unit_idx & idx_mask].as_chunks_mut::<RUN_BYTES>().0;
        halves[0] = in0[col];
        halves[1] = in1[col];
    }
}

#[inline]
fn exec_row_spans<const SPAN: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    job: &MacroTileJob<'_>,
    span_cols: &[u16],
    yz_span: usize,
    row_lin: usize,
    span_row_bytes: usize,
) {
    let tile_slice_end = job.tile_offset + job.tile_bytes;
    if DETILE {
        let tile_spans = src[job.tile_offset..tile_slice_end].as_chunks::<SPAN>().0;
        let idx_mask = tile_spans.len() - 1;
        let lin_spans = dst[row_lin..][..span_row_bytes].as_chunks_mut::<SPAN>().0;
        for (dst_slot, &x_idx) in lin_spans.iter_mut().zip(span_cols) {
            let slot_idx = yz_span | usize::from(x_idx);
            debug_assert!(slot_idx < tile_spans.len());
            *dst_slot = tile_spans[slot_idx & idx_mask];
        }
    } else {
        let tile_spans = dst[job.tile_offset..tile_slice_end]
            .as_chunks_mut::<SPAN>()
            .0;
        let idx_mask = tile_spans.len() - 1;
        let lin_spans = src[row_lin..][..span_row_bytes].as_chunks::<SPAN>().0;
        for (src_slot, &x_idx) in lin_spans.iter().zip(span_cols) {
            let slot_idx = yz_span | usize::from(x_idx);
            debug_assert!(slot_idx < tile_spans.len());
            tile_spans[slot_idx & idx_mask] = *src_slot;
        }
    }
}

/// Element sizing and planar layout traits for a DXGI format code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Format {
    /// Texels per element edge (`1` for uncompressed, `4` for BCn).
    pub block: u32,
    /// Bytes stored per element on the primary plane.
    pub bytes: u32,
    /// True when the format carries an independent 1-byte stencil plane.
    pub stencil: bool,
}

impl Format {
    const fn scalar(bytes: u32) -> Self {
        Self {
            block: 1,
            bytes,
            stencil: false,
        }
    }

    const fn depth_stencil(bytes: u32) -> Self {
        Self {
            block: 1,
            bytes,
            stencil: true,
        }
    }

    const fn compressed(bytes: u32) -> Self {
        Self {
            block: 4,
            bytes,
            stencil: false,
        }
    }
}

/// Resolves element bytes, BC block side, and stencil presence for a DXGI format ID.
///
/// Returns `None` for 96-bit, 1-bit, packed 4:2:2, and video formats not modeled here.
pub fn format(dxgi: u32) -> Option<Format> {
    Some(match dxgi {
        1..=4 => Format::scalar(16),
        9..=18 => Format::scalar(8),
        19..=22 | 44..=47 => Format::depth_stencil(4),
        23..=43 | 67 | 87..=93 | 116 | 117 => Format::scalar(4),
        48..=59 | 85 | 86 | 115 => Format::scalar(2),
        118..=120 => Format::depth_stencil(2),
        60..=65 => Format::scalar(1),
        70..=72 | 79..=81 => Format::compressed(8),
        73..=78 | 82..=84 | 94..=99 => Format::compressed(16),
        _ => return None,
    })
}

/// D3D12-style multi-plane texture description paired with a GFX10.3 swizzle mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TextureDesc {
    /// Numeric `DXGI_FORMAT` discriminant.
    pub format: u32,
    /// GFX10.3 hardware swizzle mode.
    pub swizzle: Swizzle,
    /// Texture dimensionality (`1D`, `2D`, or `3D`).
    pub dimension: Dimension,
    /// MSAA sample count (`0` is normalized to `1`).
    pub samples: u32,
    /// Mip count, or `0` to compute the full chain down to `1x1(x1)`.
    pub mips: u32,
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// Depth for 3D volumes, or array size for 1D/2D arrays.
    pub depth_or_array: u32,
}

/// One placed data plane (color/depth, or secondary stencil) inside a [`Texture`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Plane {
    /// True for the secondary 8-bit stencil plane of depth-stencil formats.
    pub stencil: bool,
    /// Byte offset of this plane from the start of the texture allocation.
    pub offset: u64,
    /// Per-plane tiled or linear layout.
    pub layout: Layout,
}

/// Multi-plane console texture layout (primary color/depth plus optional stencil plane).
///
/// Compression metadata planes (HTILE/CMASK/FMASK/DCC) are intentionally omitted
/// because host GPUs manage their own render-target and depth-stencil compression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Texture {
    pub alignment: u64,
    pub size: u64,
    pub planes: Vec<Plane>,
}

fn full_mip_count(desc: &TextureDesc) -> u32 {
    let major = desc
        .width
        .max(desc.height)
        .max(if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        });
    32 - major.max(1).leading_zeros()
}

impl Texture {
    /// Builds the planar console layout for `desc`.
    pub fn new(desc: &TextureDesc) -> Result<Self, Error> {
        let fmt = format(desc.format).ok_or(Error::Invalid)?;
        let resolved_mips = if desc.mips == 0 {
            full_mip_count(desc)
        } else {
            desc.mips
        };
        let make_plane_desc = |element_bytes: u32| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips: resolved_mips,
            element_bytes,
            block: fmt.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };

        let primary = Layout::new(&make_plane_desc(fmt.bytes))?;
        let mut planes = Vec::with_capacity(if fmt.stencil { 2 } else { 1 });
        planes.push(Plane {
            offset: 0,
            stencil: false,
            layout: primary,
        });

        if fmt.stencil {
            let stencil_layout = Layout::new(&make_plane_desc(1))?;
            let aligned_offset = planes[0]
                .layout
                .size
                .next_multiple_of(stencil_layout.alignment);
            planes.push(Plane {
                offset: aligned_offset,
                stencil: true,
                layout: stencil_layout,
            });
        }

        let tail_plane = planes
            .last()
            .expect("texture always contains primary plane");
        let total_size = tail_plane.offset + tail_plane.layout.size;
        let max_align = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);

        Ok(Self {
            planes,
            size: total_size,
            alignment: max_align,
        })
    }
}

#[cfg(test)]
mod texture_tests {
    use super::{
        CacheStripPlan, Desc, Dimension, Error, Layout, Mip, Swizzle, TILE_LOOKUPS, Texture,
        TextureDesc, compute_axis_bit_lanes,
    };

    /// Builds a single-sampled plane description from texel `[w, h, d]` and element side.
    fn mk_desc(
        kind: Dimension,
        extent: [u32; 3],
        mips: u32,
        bpe: u32,
        side: u32,
        mode: Swizzle,
    ) -> Desc {
        let [width, height, depth] = extent;
        Desc {
            dimension: kind,
            width,
            height,
            depth,
            mips,
            element_bytes: bpe,
            block: side,
            samples: 1,
            swizzle: mode,
        }
    }

    /// `TextureDesc::mips` value that asks for every mip down to 1x1x1.
    const WHOLE_CHAIN: u32 = 0;

    /// An RGBA8 (DXGI 28) volume in the thick 64 KiB `S` mode with its whole
    /// mip chain.
    fn rgba8_thick_volume(extent: [u32; 3]) -> TextureDesc {
        let [width, height, depth_or_array] = extent;
        TextureDesc {
            dimension: Dimension::Tex3d,
            width,
            height,
            depth_or_array,
            mips: WHOLE_CHAIN,
            format: 28,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        }
    }

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn range(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }

        fn choose<T: Copy>(&mut self, slice: &[T]) -> T {
            slice[self.range(slice.len())]
        }

        fn fill_bytes(&mut self, dst: &mut [u8]) {
            for chunk in dst.chunks_mut(8) {
                let raw = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&raw[..chunk.len()]);
            }
        }
    }

    fn mip_chain_len(extents: &[u32]) -> u32 {
        32 - extents.iter().copied().max().unwrap_or(1).leading_zeros()
    }

    struct OracleTransferArgs<'a> {
        geom: &'a Layout,
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    }

    /// Reference element-by-element transfer built directly on top of `Layout::offset`
    /// (independent of the coalesced macro-tile and mip-tail fast paths).
    fn scalar_oracle<const DETILE: bool>(
        args: OracleTransferArgs<'_>,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<(), Error> {
        let geom = args.geom;
        let level = geom.mips.get(args.mip as usize).ok_or(Error::Invalid)?;
        let z_count = level.depth;
        let slice_start = match geom.desc.dimension {
            Dimension::Tex3d if args.slice != 0 => return Err(Error::Invalid),
            Dimension::Tex3d => 0,
            _ => args.slice,
        };
        if slice_start >= geom.slices {
            return Err(Error::Invalid);
        }
        if !geom.addressable() {
            return Err(Error::Unsupported);
        }
        let bpe = geom.desc.element_bytes as usize;
        let row_bytes = level.width as usize * bpe;
        let linear_min = (z_count as usize - 1)
            .checked_mul(args.depth_pitch)
            .zip((level.height as usize - 1).checked_mul(args.row_pitch))
            .and_then(|(a, b)| a.checked_add(b))
            .and_then(|a| a.checked_add(row_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_cap, linear_cap) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        if tiled_cap < geom.bytes_from(args.mip) as usize
            || linear_cap < linear_min
            || args.row_pitch < row_bytes
        {
            return Err(Error::TooSmall);
        }
        for z in 0..z_count {
            let z_coord = if geom.desc.dimension == Dimension::Tex3d {
                z
            } else {
                slice_start
            };
            for y in 0..level.height {
                for x in 0..level.width {
                    let tiled_pos = geom.offset(args.mip, x, y, z_coord)? as usize;
                    let lin_pos = z as usize * args.depth_pitch
                        + y as usize * args.row_pitch
                        + x as usize * bpe;
                    if DETILE {
                        dst[lin_pos..lin_pos + bpe]
                            .copy_from_slice(&src[tiled_pos..tiled_pos + bpe]);
                    } else {
                        dst[tiled_pos..tiled_pos + bpe]
                            .copy_from_slice(&src[lin_pos..lin_pos + bpe]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Verifies thick 3D mip chain offsets, tail entry, and full roundtrip.
    #[test]
    fn thick_3d_chain_offsets_and_roundtrip() {
        let tex_spec = rgba8_thick_volume([128, 128, 64]);
        let tex = Texture::new(&tex_spec).unwrap();
        let geom = &tex.planes[0].layout;
        assert!(geom.thick);
        assert_eq!(geom.block, [32, 32, 16]);
        assert_eq!(geom.first_tail_mip, 3);
        assert_eq!(geom.mips[2].offset, 64 * 1024);
        assert_eq!(geom.mips[1].offset, 128 * 1024);
        assert_eq!(geom.mips[0].offset, 640 * 1024);
        assert_eq!(geom.size, 4736 * 1024);

        let mut spans: Vec<(u64, u64)> = Vec::new();
        let mut swizzled = vec![0u8; geom.size as usize];
        for level_idx in 0..geom.mips.len() as u32 {
            let info = &geom.mips[level_idx as usize];
            if let Some(tail_info) = info.tail {
                assert_eq!(
                    u64::from(tail_info.offset),
                    geom.offset(level_idx, 0, 0, 0).unwrap()
                );
            } else {
                let end = info.offset
                    + u64::from(info.pitch)
                        * u64::from(info.rows)
                        * u64::from(info.depth_pitch)
                        * 4;
                spans.push((info.offset, end));
            }
            let pitch = info.width as usize * 4;
            let slice_stride = info.height as usize * pitch;
            let payload: Vec<u8> = (0..(info.depth as usize * slice_stride))
                .map(|idx| ((idx as u32 + level_idx * 19) & 0xFF) as u8)
                .collect();
            geom.tile(&mut swizzled, level_idx, 0, &payload, pitch, slice_stride)
                .unwrap();
            let mut decoded = vec![0u8; payload.len()];
            geom.detile(&swizzled, level_idx, 0, &mut decoded, pitch, slice_stride)
                .unwrap();
            assert_eq!(decoded, payload, "3D mip {level_idx} mismatch");
        }
        spans.sort_unstable_by_key(|pair| pair.0);
        for adj in spans.windows(2) {
            assert!(
                adj[0].1 <= adj[1].0,
                "mip overlap: {:?} vs {:?}",
                adj[0],
                adj[1]
            );
        }
        assert!(spans.iter().all(|&(lo, _)| lo >= geom.alignment));
    }

    /// Confirms thick 3D volumes do not enter the mip tail while depth exceeds the gate.
    #[test]
    fn thick_3d_depth_gates_tail_entry() {
        let tex_spec = rgba8_thick_volume([16, 16, 64]);
        let tex = Texture::new(&tex_spec).unwrap();
        let geom = &tex.planes[0].layout;
        assert_eq!(geom.first_tail_mip, 2);
        assert!(geom.mips[0].tail.is_none());
        assert!(geom.mips[1].tail.is_none());
        assert!(geom.mips[2].tail.is_some());
    }

    /// Checks `block_shifts` invariants and representative 2D/3D roundtrips.
    #[test]
    fn block_shifts_and_basic_roundtrips_match() {
        let cases: [(Dimension, Swizzle, u32, [u32; 3]); 4] = [
            (Dimension::Tex2d, Swizzle::LINEAR, 4, [37, 19, 1]),
            (Dimension::Tex2d, Swizzle::SW_64KB_S, 4, [128, 64, 1]),
            (Dimension::Tex2d, Swizzle::SW_64KB_D, 16, [64, 32, 1]),
            (Dimension::Tex3d, Swizzle::SW_64KB_S, 4, [32, 16, 12]),
        ];
        for (dim, swz, bpe, [w, h, d]) in cases {
            let geom = Layout::new(&mk_desc(dim, [w, h, d], 2, bpe, 1, swz)).unwrap();
            for axis in 0..3 {
                assert_eq!(1u32 << geom.block_shifts[axis], geom.block[axis]);
            }
            let pitch = w as usize * bpe as usize;
            let slice_stride = pitch * h as usize;
            let src_lin: Vec<u8> = (0..slice_stride * d as usize)
                .map(|idx| ((idx * 29 + 11) & 0xFF) as u8)
                .collect();
            let mut tiled_buf = vec![0u8; geom.size as usize];
            geom.tile(&mut tiled_buf, 0, 0, &src_lin, pitch, slice_stride)
                .unwrap();
            let mut out_lin = vec![0u8; src_lin.len()];
            geom.detile(&tiled_buf, 0, 0, &mut out_lin, pitch, slice_stride)
                .unwrap();
            assert_eq!(out_lin, src_lin);
        }
    }

    fn verify_surface_against_oracle(spec: Desc, pad_bytes: usize) {
        let geom = Layout::new(&spec).expect("valid test surface");
        assert!(geom.addressable());
        let mut rng = SplitMix64(0x2026_1210_0001_55AA);
        let mut swizzled = vec![0u8; geom.size as usize];
        rng.fill_bytes(&mut swizzled);
        let bpe = spec.element_bytes as usize;
        let slice_cnt = if spec.dimension == Dimension::Tex3d {
            1
        } else {
            geom.slices
        };

        for mip in 0..spec.mips {
            let info = &geom.mips[mip as usize];
            let row_bytes = info.width as usize * bpe;
            let pitch = (row_bytes + pad_bytes).next_multiple_of(256);
            let slice_stride = pitch * info.height as usize;
            let lin_bytes = slice_stride * info.depth as usize;
            let mut fast_lin = vec![0xCCu8; lin_bytes];
            let mut ref_lin = vec![0xCCu8; lin_bytes];

            for slice in 0..slice_cnt {
                fast_lin.fill(0xCC);
                ref_lin.fill(0xCC);
                geom.detile(&swizzled, mip, slice, &mut fast_lin, pitch, slice_stride)
                    .unwrap();
                scalar_oracle::<true>(
                    OracleTransferArgs {
                        geom: &geom,
                        mip,
                        slice,
                        row_pitch: pitch,
                        depth_pitch: slice_stride,
                    },
                    &swizzled,
                    &mut ref_lin,
                )
                .unwrap();
                assert_eq!(
                    fast_lin, ref_lin,
                    "detile mismatch for {spec:?} mip={mip} slice={slice}"
                );

                let mut fast_tiled = vec![0x3Bu8; geom.size as usize];
                let mut ref_tiled = vec![0x3Bu8; geom.size as usize];
                geom.tile(&mut fast_tiled, mip, slice, &fast_lin, pitch, slice_stride)
                    .unwrap();
                scalar_oracle::<false>(
                    OracleTransferArgs {
                        geom: &geom,
                        mip,
                        slice,
                        row_pitch: pitch,
                        depth_pitch: slice_stride,
                    },
                    &fast_lin,
                    &mut ref_tiled,
                )
                .unwrap();
                assert_eq!(
                    fast_tiled, ref_tiled,
                    "tile mismatch for {spec:?} mip={mip} slice={slice}"
                );

                let min_src = geom.bytes_from(mip) as usize;
                if min_src < swizzled.len() {
                    let mut partial_out = vec![0xCCu8; lin_bytes];
                    geom.detile(
                        &swizzled[..min_src],
                        mip,
                        slice,
                        &mut partial_out,
                        pitch,
                        slice_stride,
                    )
                    .unwrap();
                    assert_eq!(
                        partial_out, ref_lin,
                        "truncated bytes_from mismatch mip={mip}"
                    );
                }
            }
        }
    }

    /// Confirms cache-line strip coalescing plans selected for every GFX10.3 family/BPE.
    #[test]
    fn coalesced_strip_plans_match_gfx10_patterns() {
        for slot in 0..3 {
            for bpe_log2 in 0..5 {
                assert_eq!(
                    TILE_LOOKUPS[0][bpe_log2][slot].strip_plan,
                    CacheStripPlan::Quad16
                );
            }
            assert_eq!(TILE_LOOKUPS[1][0][slot].strip_plan, CacheStripPlan::PerRow);
            assert_eq!(TILE_LOOKUPS[1][1][slot].strip_plan, CacheStripPlan::Quad16);
            assert_eq!(TILE_LOOKUPS[1][2][slot].strip_plan, CacheStripPlan::Quad16);
            assert_eq!(TILE_LOOKUPS[1][3][slot].strip_plan, CacheStripPlan::Pair16);
            assert_eq!(TILE_LOOKUPS[1][4][slot].strip_plan, CacheStripPlan::Pair32);
        }
        for (family, by_bpe) in TILE_LOOKUPS.iter().enumerate() {
            for by_slot in by_bpe {
                for (slot, tbl) in by_slot.iter().enumerate() {
                    if family == 2 && slot == 0 {
                        continue;
                    }
                    assert!(matches!(tbl.span_bytes, 4 | 8 | 16 | 32));
                    if family == 2 {
                        assert_eq!(tbl.strip_plan, CacheStripPlan::PerRow);
                    }
                }
            }
        }
    }

    /// Exercises 1D/2D/3D swizzle modes, BPE widths, and padded row pitches against the scalar oracle.
    #[test]
    fn exhaustive_2d_3d_1d_transfers_match_scalar_oracle() {
        // LINEAR and the six non-XOR thin modes.
        let modes_2d = [0, 1, 2, 5, 6, 9, 10].map(Swizzle);
        let shapes_2d = [
            [1u32, 1, 1, 1],
            [3, 5, 1, 1],
            [13, 7, 1, 4],
            [65, 67, 1, 7],
            [128, 128, 2, 8],
            [260, 132, 1, 5],
        ];
        for swz in modes_2d {
            for bpe in [1u32, 2, 4, 8, 16] {
                let block_side = if bpe >= 8 { 4u32 } else { 1u32 };
                for [w, h, d, mips] in shapes_2d {
                    let texels = [w * block_side, h * block_side, d];
                    let spec = mk_desc(Dimension::Tex2d, texels, mips, bpe, block_side, swz);
                    verify_surface_against_oracle(spec, 0);
                }
            }
        }
        // Rows padded well past the next 256-byte step.
        let wide_padding = 512;
        for swz in [9, 10, 5, 6].map(Swizzle) {
            for bpe in [1u32, 2, 4, 8, 16] {
                let spec = mk_desc(Dimension::Tex2d, [197, 131, 1], 4, bpe, 1, swz);
                verify_surface_against_oracle(spec, wide_padding);
            }
        }
        for swz in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for bpe in [1u32, 2, 4, 8, 16] {
                let spec = mk_desc(Dimension::Tex3d, [35, 19, 19], 4, bpe, 1, swz);
                verify_surface_against_oracle(spec, 0);
            }
        }
        for swz in [0, 1, 5, 9].map(Swizzle) {
            for bpe in [1u32, 4, 16] {
                let spec = mk_desc(Dimension::Tex1d, [137, 1, 3], 3, bpe, 1, swz);
                verify_surface_against_oracle(spec, 0);
            }
        }
    }

    /// Confirms unaligned host slices and non-multiple-of-4 row pitches transfer safely.
    #[test]
    fn unaligned_buffers_and_tight_row_pitches_work() {
        let odd_surface = mk_desc(Dimension::Tex2d, [133, 71, 1], 1, 4, 1, Swizzle::SW_64KB_S);
        let geom = Layout::new(&odd_surface).unwrap();
        let info = &geom.mips[0];
        let tight_pitch = info.width as usize * 4 + 3;
        let slice_stride = tight_pitch * info.height as usize;

        let mut rng = SplitMix64(0xFACE_B00C_9988_7766);
        let mut raw_tiled = vec![0u8; geom.size as usize + 5];
        rng.fill_bytes(&mut raw_tiled);
        let unaligned_tiled = &raw_tiled[1..1 + geom.size as usize];
        let mut raw_lin = vec![0xE1u8; slice_stride + 5];
        let unaligned_lin = &mut raw_lin[1..1 + slice_stride];
        let mut raw_retiled = vec![0x29u8; geom.size as usize + 5];
        let unaligned_retiled = &mut raw_retiled[1..1 + geom.size as usize];

        geom.detile(
            unaligned_tiled,
            0,
            0,
            unaligned_lin,
            tight_pitch,
            slice_stride,
        )
        .unwrap();
        geom.tile(
            unaligned_retiled,
            0,
            0,
            unaligned_lin,
            tight_pitch,
            slice_stride,
        )
        .unwrap();

        let mut oracle_lin = vec![0xE1u8; slice_stride];
        scalar_oracle::<true>(
            OracleTransferArgs {
                geom: &geom,
                mip: 0,
                slice: 0,
                row_pitch: tight_pitch,
                depth_pitch: slice_stride,
            },
            unaligned_tiled,
            &mut oracle_lin,
        )
        .unwrap();
        assert_eq!(unaligned_lin, oracle_lin.as_slice());

        let mut oracle_tiled = vec![0x29u8; geom.size as usize];
        scalar_oracle::<false>(
            OracleTransferArgs {
                geom: &geom,
                mip: 0,
                slice: 0,
                row_pitch: tight_pitch,
                depth_pitch: slice_stride,
            },
            unaligned_lin,
            &mut oracle_tiled,
        )
        .unwrap();
        assert_eq!(unaligned_retiled, oracle_tiled.as_slice());
    }

    /// Independent address calculator derived strictly from GFX10 bit lanes
    /// without consulting `TILE_LOOKUPS`, `Layout::offset`, or coalesced paths.
    struct IndependentAddress {
        bit_deposit: Option<[Vec<u64>; 3]>,
        element_bytes: u64,
        block: [u64; 3],
        thick: bool,
        slice_bytes: u64,
        block_bytes: u64,
        mip_base: u64,
        pitch: u64,
        rows: u64,
        tail_origin: [u64; 3],
    }

    fn deposit_coordinate_bits(targets: &[u32]) -> Vec<u64> {
        let mut table = Vec::with_capacity(1 << targets.len());
        for coordinate in 0u64..(1 << targets.len()) {
            let mut address = 0u64;
            for (source_bit, &target_bit) in targets.iter().enumerate() {
                address |= ((coordinate >> source_bit) & 1) << target_bit;
            }
            table.push(address);
        }
        table
    }

    impl IndependentAddress {
        fn for_mip(geom: &Layout, level: &Mip) -> Self {
            let swizzle = geom.desc.swizzle;
            let bit_deposit = (swizzle != Swizzle::LINEAR).then(|| {
                let family = match (geom.thick, swizzle.is_display()) {
                    (true, _) => 2,
                    (false, true) => 1,
                    (false, false) => 0,
                };
                let log2_bytes = geom.desc.element_bytes.trailing_zeros();
                let log2_block = swizzle.block_log2().expect("tiled mode has a block size");
                let per_axis = compute_axis_bit_lanes(family, log2_bytes, log2_block)
                    .map(|targets| deposit_coordinate_bits(&targets));
                for (axis, deposits) in per_axis.iter().enumerate() {
                    assert_eq!(
                        deposits.len() as u32,
                        geom.block[axis],
                        "block extent on axis {axis}"
                    );
                }
                per_axis
            });
            let tail_origin = level
                .tail
                .map_or([0; 3], |t| [t.x, t.y, t.z].map(u64::from));
            IndependentAddress {
                bit_deposit,
                element_bytes: u64::from(geom.desc.element_bytes),
                block: geom.block.map(u64::from),
                thick: geom.thick,
                slice_bytes: geom.slice_size,
                block_bytes: geom.alignment,
                mip_base: level.offset,
                pitch: u64::from(level.pitch),
                rows: u64::from(level.rows),
                tail_origin,
            }
        }

        fn locate(&self, x: u32, y: u32, z: u32) -> usize {
            let (x, y, z) = (u64::from(x), u64::from(y), u64::from(z));
            let Some(deposit) = &self.bit_deposit else {
                let start = z * self.slice_bytes + self.mip_base;
                return (start + (y * self.pitch + x) * self.element_bytes) as usize;
            };
            let (start, depth_in_block) = if self.thick {
                let slab_bytes = self.pitch * self.rows * self.block[2] * self.element_bytes;
                (
                    self.mip_base + (z / self.block[2]) * slab_bytes,
                    z % self.block[2],
                )
            } else {
                (z * self.slice_bytes + self.mip_base, 0)
            };
            let [bx, by, bz] = self.block;
            let gx = x + self.tail_origin[0];
            let gy = y + self.tail_origin[1];
            let gz = depth_in_block + self.tail_origin[2];
            let blocks_before = (gy / by) * (self.pitch / bx) + gx / bx;
            let inside = deposit[0][(gx % bx) as usize]
                | deposit[1][(gy % by) as usize]
                | deposit[2][(gz % bz) as usize];
            (start + blocks_before * self.block_bytes + inside) as usize
        }
    }

    fn independent_copy<const TO_LINEAR: bool>(
        args: OracleTransferArgs<'_>,
        from: &[u8],
        to: &mut [u8],
    ) -> Result<(), Error> {
        let geom = args.geom;
        let Some(level) = geom.mips.get(args.mip as usize) else {
            return Err(Error::Invalid);
        };
        let volume = geom.desc.dimension == Dimension::Tex3d;
        let slice_ok = if volume {
            args.slice == 0
        } else {
            args.slice < geom.slices
        };
        if !slice_ok {
            return Err(Error::Invalid);
        }
        let mode = geom.desc.swizzle;
        if mode != Swizzle::LINEAR && (mode.xor() || geom.desc.samples != 1) {
            return Err(Error::Unsupported);
        }
        let unit = geom.desc.element_bytes as usize;
        let line = level.width as usize * unit;
        let linear_extent = (level.depth as usize - 1)
            .checked_mul(args.depth_pitch)
            .and_then(|deep| {
                (level.height as usize - 1)
                    .checked_mul(args.row_pitch)
                    .and_then(|tall| deep.checked_add(tall))
            })
            .and_then(|span| span.checked_add(line));
        let (tiled_have, linear_have) = if TO_LINEAR {
            (from.len(), to.len())
        } else {
            (to.len(), from.len())
        };
        let fits = linear_extent.is_some_and(|extent| linear_have >= extent)
            && tiled_have >= geom.bytes_from(args.mip) as usize
            && args.row_pitch >= line;
        if !fits {
            return Err(Error::TooSmall);
        }
        let place = IndependentAddress::for_mip(geom, level);
        for layer in 0..level.depth {
            let z = if volume { layer } else { args.slice };
            for y in 0..level.height {
                for x in 0..level.width {
                    let tiled_at = place.locate(x, y, z);
                    let linear_at = layer as usize * args.depth_pitch
                        + y as usize * args.row_pitch
                        + x as usize * unit;
                    let (read_at, write_at) = if TO_LINEAR {
                        (tiled_at, linear_at)
                    } else {
                        (linear_at, tiled_at)
                    };
                    to[write_at..write_at + unit].copy_from_slice(&from[read_at..read_at + unit]);
                }
            }
        }
        Ok(())
    }

    fn cross_check_layout(geom: &Layout, rng: &mut SplitMix64) {
        let spec = geom.desc;
        let unit = spec.element_bytes as usize;
        let addressable_slices = if spec.dimension == Dimension::Tex3d {
            1
        } else {
            geom.slices
        };
        let mut whole_tiled = vec![0u8; geom.size as usize];
        rng.fill_bytes(&mut whole_tiled);

        for mip in 0..=spec.mips {
            let (mw, mh, md) = match geom.mips.get(mip as usize) {
                Some(level) => (level.width, level.height, level.depth),
                None => (1, 1, 1),
            };
            let line = mw as usize * unit;
            let tiled_floor = geom.bytes_from(mip) as usize;
            for may_fail in [false, true] {
                let pitch = line + rng.choose(&[0, 3, 256]);
                let slice_stride = pitch * mh as usize + rng.choose(&[0, 7]);
                let exact_linear =
                    (md as usize - 1) * slice_stride + (mh as usize - 1) * pitch + line;
                let (lin_len, tiled_len, slice) = if may_fail {
                    (
                        exact_linear - rng.choose(&[0, 1]),
                        rng.choose(&[
                            tiled_floor.saturating_sub(1),
                            tiled_floor,
                            geom.size as usize,
                        ]),
                        rng.range(addressable_slices as usize + 1) as u32,
                    )
                } else {
                    (
                        exact_linear,
                        rng.choose(&[tiled_floor, geom.size as usize]),
                        rng.range(addressable_slices as usize) as u32,
                    )
                };
                let context = format!(
                    "{spec:?} mip={mip} slice={slice} pitch={pitch} stride={slice_stride} \
                     linear={lin_len} tiled={tiled_len}"
                );
                let tiled_view = &whole_tiled[..tiled_len];

                let mut want_lin = vec![0x99u8; lin_len];
                let mut got_lin = want_lin.clone();
                let want = independent_copy::<true>(
                    OracleTransferArgs {
                        geom,
                        mip,
                        slice,
                        row_pitch: pitch,
                        depth_pitch: slice_stride,
                    },
                    tiled_view,
                    &mut want_lin,
                );
                let got = geom.detile(tiled_view, mip, slice, &mut got_lin, pitch, slice_stride);
                assert_eq!(got, want, "detile status: {context}");
                assert!(got_lin == want_lin, "detile bytes: {context}");

                let mut fresh_lin = vec![0u8; lin_len];
                rng.fill_bytes(&mut fresh_lin);
                let mut want_tiled = tiled_view.to_vec();
                let mut got_tiled = want_tiled.clone();
                let want = independent_copy::<false>(
                    OracleTransferArgs {
                        geom,
                        mip,
                        slice,
                        row_pitch: pitch,
                        depth_pitch: slice_stride,
                    },
                    &fresh_lin,
                    &mut want_tiled,
                );
                let got = geom.tile(&mut got_tiled, mip, slice, &fresh_lin, pitch, slice_stride);
                assert_eq!(got, want, "tile status: {context}");
                assert!(got_tiled == want_tiled, "tile bytes: {context}");
            }
        }
    }

    /// Verifies BC6H cubemaps and FP16 3D volumes match independent addressing bit-for-bit.
    #[test]
    fn hdr_blocks_and_fp16_volume_slices_match_independent_addressing() {
        let mut rng = SplitMix64(0x6bc6_000a_0036_0060);
        for (format, extent, bytes, block) in [
            (96, [128, 128, 6], 16, 4),
            (95, [128, 128, 6], 16, 4),
            (10, [32, 64, 32], 8, 1),
            (10, [32, 32, 32], 8, 1),
            (54, [256, 32, 8], 2, 1),
        ] {
            let cube = block == 4;
            let desc = TextureDesc {
                dimension: if cube {
                    Dimension::Tex2d
                } else {
                    Dimension::Tex3d
                },
                format,
                mips: 1,
                ..rgba8_thick_volume(extent)
            };
            let texture = Texture::new(&desc).unwrap();
            let layout = &texture.planes[0].layout;
            assert_eq!(
                (layout.desc.element_bytes, layout.desc.block),
                (bytes, block)
            );
            let pitch = (extent[0] / block * bytes).next_multiple_of(256) as usize;
            let stride = pitch * (extent[1] / block) as usize;
            let mut tiled = vec![0; layout.size as usize];
            rng.fill_bytes(&mut tiled);
            for face in 0..if cube { 6 } else { 1 } {
                let mut expected = vec![0x55; stride * if cube { 1 } else { extent[2] as usize }];
                let mut result = expected.clone();
                independent_copy::<true>(
                    OracleTransferArgs {
                        geom: layout,
                        mip: 0,
                        slice: face,
                        row_pitch: pitch,
                        depth_pitch: stride,
                    },
                    &tiled,
                    &mut expected,
                )
                .unwrap();
                layout
                    .detile(&tiled, 0, face, &mut result, pitch, stride)
                    .unwrap();
                assert!(
                    result == expected,
                    "format {format}, extent {extent:?}, face {face}"
                );
            }
        }
    }

    /// Exhaustive 2D and 3D fixed geometry grid compared against independent addressing.
    #[test]
    fn fixed_layout_grid_matches_independent_addressing() {
        let flat_widths = [1u32, 2, 15, 16, 17, 255, 256, 257, 1024, 4];
        let flat_heights = [1u32, 3, 17, 16, 4, 257, 256, 129, 4, 1024];
        let volumes = [[1u32, 1, 1], [8, 8, 8], [33, 17, 9], [64, 32, 33]];
        let modes: Vec<Swizzle> = (0..=10)
            .map(Swizzle)
            .filter(|mode| mode.block_log2().is_some() && !mode.xor())
            .collect();
        assert_eq!(modes.len(), 7);

        let mut grid: Vec<Desc> = Vec::new();
        for &swz in &modes {
            for bpe in [1u32, 2, 4, 8, 16] {
                for side in [1u32, 4] {
                    for (&w, &h) in flat_widths.iter().zip(&flat_heights) {
                        let texels = [w, h, 1];
                        for mips in [1, mip_chain_len(&texels[..2])] {
                            grid.push(mk_desc(Dimension::Tex2d, texels, mips, bpe, side, swz));
                        }
                    }
                    for texels in volumes {
                        for mips in [1, mip_chain_len(&texels)] {
                            grid.push(mk_desc(Dimension::Tex3d, texels, mips, bpe, side, swz));
                        }
                    }
                }
            }
        }

        let mut rng = SplitMix64(0x0B5E_55ED_7E57_6A1D);
        let mut layouts_checked = 0usize;
        for spec in grid {
            if let Ok(geom) = Layout::new(&spec) {
                cross_check_layout(&geom, &mut rng);
                layouts_checked += 1;
            }
        }
        let flat_total = 7 * 5 * 2 * 10 * 2;
        let volume_total = 3 * 5 * 2 * 4 * 2;
        assert_eq!(layouts_checked, flat_total + volume_total);
    }

    /// Fuzzes 500 randomized 1D/2D/3D descriptions (including invalid/MSAA/XOR cases).
    #[test]
    fn randomized_descriptions_match_independent_addressing() {
        let mut rng = SplitMix64(0x5090_7800_ABCD_EF12);
        let mut valid_tested = 0usize;

        for _ in 0..500 {
            let dim = rng.choose(&[Dimension::Tex1d, Dimension::Tex2d, Dimension::Tex3d]);
            let w = 1 + rng.range(300) as u32;
            let h = if dim == Dimension::Tex1d {
                1
            } else {
                1 + rng.range(300) as u32
            };
            let d = if dim == Dimension::Tex3d {
                1 + rng.range(40) as u32
            } else {
                1 + rng.range(4) as u32
            };
            let max_mips = if dim == Dimension::Tex3d {
                mip_chain_len(&[w, h, d])
            } else {
                mip_chain_len(&[w, h])
            };
            let mips = 1 + rng.range(max_mips as usize) as u32;
            let samples = if rng.range(16) == 0 {
                rng.choose(&[2, 4])
            } else {
                1
            };
            let mut spec = mk_desc(
                dim,
                [w, h, d],
                mips,
                rng.choose(&[1, 2, 4, 8, 16]),
                rng.choose(&[1, 4]),
                Swizzle(rng.range(30) as u32),
            );
            spec.samples = samples;
            let Ok(geom) = Layout::new(&spec) else {
                continue;
            };
            valid_tested += 1;
            cross_check_layout(&geom, &mut rng);
        }
        assert!(
            valid_tested > 100,
            "expected more than 100 valid random textures, got {valid_tested}"
        );
    }

    /// Validates depth-stencil dual-plane placement and HTILE Z-order tail thresholds.
    #[test]
    fn depth_stencil_dual_plane_and_z_order_tail_rules() {
        let ds_desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: 256,
            height: 256,
            depth_or_array: 1,
            mips: 0,
            format: 45, // D24_UNORM_S8_UINT
            samples: 1,
            swizzle: Swizzle::SW_64KB_Z_X,
        };
        let tex = Texture::new(&ds_desc).expect("D24S8 Z_X layout");
        assert_eq!(tex.planes.len(), 2);
        assert!(!tex.planes[0].stencil);
        assert!(tex.planes[1].stencil);
        assert_eq!(tex.planes[0].offset, 0);
        assert_eq!(tex.planes[1].offset % tex.planes[1].layout.alignment, 0);
        assert!(!tex.planes[0].layout.addressable());
        assert_eq!(tex.planes[1].layout.desc.element_bytes, 1);
        assert_eq!(tex.size, tex.planes[1].offset + tex.planes[1].layout.size);
    }
}
