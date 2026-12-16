//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). AMD addrlib MIT license notice:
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

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32, // depth coordinate inside the shared tail tile
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// Base-2 logarithm of each `block` extent for shift/mask tile indexing.
    block_shifts: [u8; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Precomputed intra-tile lookup tables for addressable swizzle modes.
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
        let coord_off =
            pattern(kind, elem_log2, block_log2).map(|bit_map| spread(&bit_map).into_boxed_slice());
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
                (origin as usize) % span_bytes == 0
                    && (0..span_elems).all(|step| {
                        coord_off[0][col * span_elems + step] == origin + (step * elem_sz) as u32
                    })
            })
            && coord_off[1]
                .iter()
                .all(|&off| (off as usize) % span_bytes == 0)
            && coord_off[2]
                .iter()
                .all(|&off| (off as usize) % span_bytes == 0);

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
            let cols_aligned =
                (0..num_cols).all(|col| (coord_off[0][col * span_elems] as usize) % strip_sz == 0);
            if !cols_aligned {
                return false;
            }
            (0..tile_h).step_by(row_group).all(|row_base| {
                let origin = coord_off[1][row_base];
                (origin as usize) % strip_sz == 0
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

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

const MAX_MIPS: u32 = 16;

/// The largest width, height and depth (or array size) accepted, in texels.
/// GFX10's image descriptors hold at most 16384 texels per side, so no
/// texture the GPU can use is refused. The bound also keeps every size
/// computed below within `u64` (and its `u32` steps), which unchecked
/// values from a title would otherwise overflow.
const MAX_EXTENT: u32 = 1 << 14;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let valid = (1..=MAX_EXTENT).contains(&d.width)
            && (1..=MAX_EXTENT).contains(&d.height)
            && (1..=MAX_EXTENT).contains(&d.depth)
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1 || (d.dimension == Dimension::Tex2d && d.mips == 1))
            && (d.dimension != Dimension::Tex1d || d.height == 1)
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        if block_log2 == 0 {
            Ok(Self::linear(d))
        } else {
            Ok(Self::build_tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            block_shifts: [align.trailing_zeros() as u8, 0, 0],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            lookup: None,
        }
    }

    fn build_tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick =
            d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [
                b[0] << amp,
                b[1] << (amp + rest / 2),
                b[2] << (amp + u32::from(rest != 0)),
            ]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        // Mip depths placed by a thick layout (thin ones store depth as
        // slices).
        let mip_depth = |i: u32| if thick { padded_dim(d.depth, i, 1) } else { 1 };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| {
            (
                padded_dim(d.width, i, d.block),
                padded_dim(d.height, i, d.block),
            )
        };
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let lookup = addressable.then(|| {
            let family = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            resolve_tile_lookup(family, element_log2, block_log2)
        });
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            let aligned_w = width(0).next_multiple_of(block[0]);
            let aligned_h = height(0).next_multiple_of(block[1]);
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: aligned_w,
                rows: aligned_h,
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            let depth_factor = if thick { u64::from(slices) } else { 1u64 };
            slice_size = u64::from(aligned_w)
                * u64::from(aligned_h)
                * depth_factor
                * bpe
                * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut mip_byte_sizes = [0u64; MAX_MIPS as usize];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                let fits_tail_xy = w <= fixed[0] && h <= fixed[1];
                let fits_tail_z = !thick || mip_depth(i) <= fixed[2];
                if fits_tail_xy && fits_tail_z && (d.mips - i) <= max_in_tail {
                    first_tail_mip = i;
                    let tail_contribution = if thick {
                        block_bytes
                    } else {
                        block_bytes >> block[2].trailing_zeros()
                    };
                    slice_size += tail_contribution;
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let depth = mip_depth(i).next_multiple_of(block[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                let level_bytes = if thick { one * u64::from(depth) } else { one };
                slice_size += level_bytes;
                mip_byte_sizes[i as usize] = level_bytes;
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if three_d { depth } else { 1 },
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += mip_byte_sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                let origin_x = x * micro[0];
                let origin_y = y * micro[1];
                let origin_z = 0u32;
                let resolved_tail_off = if thick {
                    if let Some(tbl) = lookup {
                        let c = &tbl.0.coord_off;
                        c[0][origin_x as usize] | c[1][origin_y as usize] | c[2][origin_z as usize]
                    } else {
                        (0..6u32)
                            .map(|bit| {
                                (((y >> bit) & 1) << (8 + 3 * bit))
                                    | (((x >> bit) & 1) << (9 + 3 * bit))
                            })
                            .sum()
                    }
                } else {
                    offset as u32
                };
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    offset: 0,
                    tail: Some(Tail {
                        offset: resolved_tail_off,
                        x: origin_x,
                        y: origin_y,
                        z: origin_z,
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick 3D textures lay out each mip's depth slabs sequentially inside a
        // single logical chain, so logical slice count is 1.
        let logical_slices = if thick { 1 } else { slices / block[2] };
        let shifts = block.map(|extent| extent.trailing_zeros() as u8);
        Layout {
            desc: d,
            block,
            block_shifts: shifts,
            thick,
            slices: logical_slices,
            slice_size,
            size: slice_size * u64::from(logical_slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            lookup,
        }
    }

    /// Returns whether CPU addressing (`offset`, `detile`, `tile`) is supported:
    /// linear layouts and single-sampled non-XOR (`_S`/`_D`) swizzle modes.
    /// Pipe/bank XOR (`_X`/`_T`) and MSAA targets are rendered natively on the host GPU.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || self.lookup.is_some()
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            let z_shift = self.block_shifts[2];
            (z >> z_shift, z & ((1u32 << z_shift) - 1))
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slab_or_slice, local_z) = self.split(z);
        let base_off = self.slice_base_offset(m, slab_or_slice);
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base_off + row * u64::from(self.desc.element_bytes));
        }
        let row_part = self.row(m, y, local_z);
        let col_part = self.column(m, x);
        Ok(base_off + row_part + col_part)
    }

    #[inline]
    fn slice_base_offset(&self, m: &Mip, slab_or_slice: u32) -> u64 {
        if self.thick {
            // A slab is `block[2]` slices of pitch x rows elements.
            let plane = u64::from(m.pitch) * u64::from(m.rows);
            let slab_bytes = plane * u64::from(self.block[2]) * u64::from(self.desc.element_bytes);
            m.offset + u64::from(slab_or_slice) * slab_bytes
        } else {
            u64::from(slab_or_slice) * self.slice_size + m.offset
        }
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let coord_off = &self.lookup.expect("addressable tiled layout").0.coord_off;
        let [x_shift, y_shift, _] = self.block_shifts;
        let log2 = self.alignment.trailing_zeros();
        let shifted_y = y + m.tail.map_or(0, |t| t.y);
        let shifted_z = z + m.tail.map_or(0, |t| t.z);
        let tile_y_blocks = u64::from(shifted_y >> y_shift) * u64::from(m.pitch >> x_shift);
        let y_local = (shifted_y & ((1u32 << y_shift) - 1)) as usize;
        (tile_y_blocks << log2)
            + u64::from(coord_off[1][y_local] | coord_off[2][shifted_z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let coord_off = &self.lookup.expect("addressable tiled layout").0.coord_off;
        let x_shift = self.block_shifts[0];
        let shifted_x = x + m.tail.map_or(0, |t| t.x);
        let tile_x = u64::from(shifted_x >> x_shift) << self.alignment.trailing_zeros();
        let x_local = (shifted_x & ((1u32 << x_shift) - 1)) as usize;
        tile_x + u64::from(coord_off[0][x_local])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => {
                    let plane = u64::from(m.pitch) * u64::from(m.rows);
                    m.offset + plane * u64::from(self.desc.element_bytes)
                }
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .zip((m.height as usize - 1).checked_mul(row_pitch))
            .and_then(|(depth_offset, row_offset)| depth_offset.checked_add(row_offset))
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        if tiled_len < self.bytes_from(mip) as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            for z in 0..depth {
                let (s, _) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in 0..m.height {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_off = (base + u64::from(y) * u64::from(m.pitch) * n as u64) as usize;
                    copy_run::<DETILE>(src, dst, tiled_off, linear_row, bytes);
                }
            }
            return Ok(());
        }

        let lookup = self.lookup.ok_or(Error::Unsupported)?.0;
        let tile_bits = self.alignment.trailing_zeros();
        let tile_size = self.alignment as usize;

        if let Some(tail_info) = m.tail {
            self.walk_mip_tail::<DETILE>(
                src,
                dst,
                m,
                tail_info,
                lookup,
                first,
                depth,
                n,
                row_pitch,
                depth_pitch,
            );
            return Ok(());
        }

        // Walk macro-tile by macro-tile so each 4 KiB / 64 KiB tile stays resident
        // in L1/L2 cache and adjacent rows sharing a cache line transfer together.
        let tile_w_elems = self.block[0] as usize;
        let tile_h_elems = self.block[1] as usize;
        let tiles_across = (m.pitch >> self.block_shifts[0]) as usize;
        let num_tile_rows = (m.height as usize).div_ceil(tile_h_elems);
        let num_tile_cols = (m.width as usize).div_ceil(tile_w_elems);

        for z in 0..depth {
            let (slab_idx, inner_z) = self.split(first + z);
            let slice_off = self.slice_base_offset(m, slab_idx) as usize;
            let z_mask = lookup.coord_off[2][inner_z as usize] as usize;
            let z_linear_base = z as usize * depth_pitch;

            for ty_idx in 0..num_tile_rows {
                let row_origin = ty_idx * tile_h_elems;
                let clamped_h = (m.height as usize - row_origin).min(tile_h_elems);
                let tile_strip_off = slice_off + ((ty_idx * tiles_across) << tile_bits);

                for tx_idx in 0..num_tile_cols {
                    let col_origin = tx_idx * tile_w_elems;
                    let clamped_w = (m.width as usize - col_origin).min(tile_w_elems);
                    let job = MacroTileJob {
                        tile_offset: tile_strip_off + (tx_idx << tile_bits),
                        tile_bytes: tile_size,
                        linear_origin: z_linear_base + row_origin * row_pitch + col_origin * n,
                        linear_stride: row_pitch,
                        elem_size: n,
                        z_mask,
                        lookup,
                    };
                    transfer_macro_tile::<DETILE>(src, dst, &job, clamped_w, clamped_h, tile_bits);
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
                let (slab_idx, inner_z) = self.split(first_slice + z);
                let slice_off = self.slice_base_offset(m, slab_idx) as usize;
                let z_mask = lookup.coord_off[2][origin_z + inner_z as usize] as usize;
                let z_linear_base = z as usize * depth_pitch;
                for row_i in 0..m.height as usize {
                    let tile_row_off =
                        slice_off + ((lookup.coord_off[1][origin_y + row_i] as usize) | z_mask);
                    let lin_row_off = z_linear_base + row_i * row_pitch;
                    match uniform_chunk {
                        Some(8) if tile_row_off % 8 == 0 => {
                            copy_runs::<8, DETILE>(src, dst, prefix, tile_row_off, lin_row_off)
                        }
                        Some(16) if tile_row_off % 16 == 0 => {
                            copy_runs::<16, DETILE>(src, dst, prefix, tile_row_off, lin_row_off)
                        }
                        Some(32) if tile_row_off % 32 == 0 => {
                            copy_runs::<32, DETILE>(src, dst, prefix, tile_row_off, lin_row_off)
                        }
                        Some(64) if tile_row_off % 64 == 0 => {
                            copy_runs::<64, DETILE>(src, dst, prefix, tile_row_off, lin_row_off)
                        }
                        Some(128) if tile_row_off % 128 == 0 => {
                            copy_runs::<128, DETILE>(src, dst, prefix, tile_row_off, lin_row_off)
                        }
                        _ => copy_runs::<0, DETILE>(src, dst, prefix, tile_row_off, lin_row_off),
                    }
                    copy_runs::<0, DETILE>(src, dst, tail_span, tile_row_off, lin_row_off);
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

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

/// A row of equal runs is contiguous in linear memory. Treat it as a
/// slice of arrays so only the tiled chunk needs a bounds check per copy.
/// Use the byte ranges for irregular runs and the last run of each row.
fn copy_runs<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(usize, usize, usize)],
    tiled_row: usize,
    linear_row: usize,
) {
    if N == 0 {
        for &(tiled, linear, len) in runs {
            copy_run::<DETILE>(src, dst, tiled_row + tiled, linear_row + linear, len);
        }
    } else if DETILE {
        let tiled = src.as_chunks::<N>().0;
        let linear = dst[linear_row..][..runs.len() * N].as_chunks_mut::<N>().0;
        for (out, &(offset, ..)) in linear.iter_mut().zip(runs) {
            *out = tiled[(tiled_row + offset) / N];
        }
    } else {
        let tiled = dst.as_chunks_mut::<N>().0;
        let linear = src[linear_row..][..runs.len() * N].as_chunks::<N>().0;
        for (input, &(offset, ..)) in linear.iter().zip(runs) {
            tiled[(tiled_row + offset) / N] = *input;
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
                CacheStripPlan::Quad16 | CacheStripPlan::Pair32 => job.z_mask % 64 == 0,
                CacheStripPlan::Pair16 => job.z_mask % 32 == 0,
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
                copy_run::<DETILE>(src, dst, tiled_pos, linear_pos, job.elem_size);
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
            if DETILE == true {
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
            if DETILE == true {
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
            if DETILE == true {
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
    if DETILE == true {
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

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => {
                32 - desc
                    .width
                    .max(desc.height)
                    .max(depth3d)
                    .max(1)
                    .leading_zeros()
            }
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let primary_layout = Layout::new(&plane(f.bytes))?;
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: primary_layout,
        }];
        if f.stencil {
            let stencil_layout = Layout::new(&plane(1))?;
            // The stencil plane starts at the first aligned offset after depth.
            let depth_size = planes[0].layout.size;
            let offset = depth_size.next_multiple_of(stencil_layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout: stencil_layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A single-sampled plane: `extent` in texels (width, height, depth or
    /// array size), `side` texels per element side.
    fn mk_desc(
        kind: Dimension,
        extent: [u32; 3],
        mips: u32,
        bpe: u32,
        side: u32,
        mode: Swizzle,
    ) -> super::Desc {
        let [width, height, depth] = extent;
        super::Desc {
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

    /// Reference element-by-element transfer built directly on top of `Layout::offset`
    /// (independent of the coalesced macro-tile and mip-tail fast paths).
    fn scalar_oracle<const DETILE: bool>(
        geom: &Layout,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let level = geom.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let z_count = level.depth;
        let slice_start = if geom.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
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
            .checked_mul(depth_pitch)
            .zip((level.height as usize - 1).checked_mul(row_pitch))
            .and_then(|(a, b)| a.checked_add(b))
            .and_then(|a| a.checked_add(row_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_cap, linear_cap) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        if tiled_cap < geom.bytes_from(mip) as usize
            || linear_cap < linear_min
            || row_pitch < row_bytes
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
                    let tiled_pos = geom.offset(mip, x, y, z_coord)? as usize;
                    let lin_pos =
                        z as usize * depth_pitch + y as usize * row_pitch + x as usize * bpe;
                    if DETILE == true {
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
                    &geom,
                    &swizzled,
                    &mut ref_lin,
                    mip,
                    slice,
                    pitch,
                    slice_stride,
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
                    &geom,
                    &fast_lin,
                    &mut ref_tiled,
                    mip,
                    slice,
                    pitch,
                    slice_stride,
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
            &geom,
            unaligned_tiled,
            &mut oracle_lin,
            0,
            0,
            tight_pitch,
            slice_stride,
        )
        .unwrap();
        assert_eq!(unaligned_lin, oracle_lin.as_slice());

        let mut oracle_tiled = vec![0x29u8; geom.size as usize];
        scalar_oracle::<false>(
            &geom,
            unaligned_lin,
            &mut oracle_tiled,
            0,
            0,
            tight_pitch,
            slice_stride,
        )
        .unwrap();
        assert_eq!(unaligned_retiled, oracle_tiled.as_slice());
    }

    /// Where each element of one mip sits in tiled memory, worked out from
    /// the GFX10 address-bit assignment alone. It never reads the layout's
    /// lookup tables (`TILE_LOOKUPS`, `Layout::offset`, `row`, `column`): a
    /// block holds `alignment` bytes, blocks run along the padded pitch, and
    /// inside a block each coordinate bit lands on the address bit that
    /// `pattern` names for it. A wrong table entry therefore shows up as a
    /// byte difference against the copies under test.
    struct IndependentAddress {
        /// Byte offsets inside a block per coordinate, for x, y and z; `None`
        /// for linear layouts.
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

    /// Scatters the bits of every coordinate `0..2^n` onto the address bits
    /// listed in `targets` (bit `i` of the coordinate goes to `targets[i]`).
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
                let family = match (geom.thick, swizzle.display()) {
                    (true, _) => 2,
                    (false, true) => 1,
                    (false, false) => 0,
                };
                let log2_bytes = geom.desc.element_bytes.trailing_zeros();
                let log2_block = swizzle.block_log2().expect("tiled mode has a block size");
                let per_axis = pattern(family, log2_bytes, log2_block)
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

        /// Byte position of element (`x`, `y`) in array slice or depth slice `z`.
        fn locate(&self, x: u32, y: u32, z: u32) -> usize {
            let (x, y, z) = (u64::from(x), u64::from(y), u64::from(z));
            let Some(deposit) = &self.bit_deposit else {
                let start = z * self.slice_bytes + self.mip_base;
                return (start + (y * self.pitch + x) * self.element_bytes) as usize;
            };
            // Thick layouts stack depth slabs of `block[2]` slices inside the
            // mip; thin ones repeat the whole chain per array slice.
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

    /// Reference copy for `detile` (`TO_LINEAR`) and `tile`, element by
    /// element through [`IndependentAddress`], with the same argument checks
    /// and error kinds the public API documents.
    fn independent_copy<const TO_LINEAR: bool>(
        geom: &Layout,
        from: &[u8],
        to: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let Some(level) = geom.mips.get(mip as usize) else {
            return Err(Error::Invalid);
        };
        let volume = geom.desc.dimension == Dimension::Tex3d;
        let slice_ok = if volume {
            slice == 0
        } else {
            slice < geom.slices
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
            .checked_mul(depth_pitch)
            .and_then(|deep| {
                (level.height as usize - 1)
                    .checked_mul(row_pitch)
                    .and_then(|tall| deep.checked_add(tall))
            })
            .and_then(|span| span.checked_add(line));
        let (tiled_have, linear_have) = if TO_LINEAR {
            (from.len(), to.len())
        } else {
            (to.len(), from.len())
        };
        let fits = linear_extent.is_some_and(|extent| linear_have >= extent)
            && tiled_have >= geom.bytes_from(mip) as usize
            && row_pitch >= line;
        if !fits {
            return Err(Error::TooSmall);
        }
        let place = IndependentAddress::for_mip(geom, level);
        for layer in 0..level.depth {
            let z = if volume { layer } else { slice };
            for y in 0..level.height {
                for x in 0..level.width {
                    let tiled_at = place.locate(x, y, z);
                    let linear_at =
                        layer as usize * depth_pitch + y as usize * row_pitch + x as usize * unit;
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

    /// Compares `detile` and `tile` with [`independent_copy`] on every mip of
    /// `geom` and one past the last, twice each: once with buffers that fit
    /// and a slice that exists, once with buffers that may be a byte short and
    /// a slice that may be one past the end. Results and whole buffers must
    /// agree, so bytes outside the subresource and in row padding stay put.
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
            // One past the last mip has no level: any extent works, the
            // copies must refuse it.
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
                    geom,
                    tiled_view,
                    &mut want_lin,
                    mip,
                    slice,
                    pitch,
                    slice_stride,
                );
                let got = geom.detile(tiled_view, mip, slice, &mut got_lin, pitch, slice_stride);
                assert_eq!(got, want, "detile status: {context}");
                assert!(got_lin == want_lin, "detile bytes: {context}");

                let mut fresh_lin = vec![0u8; lin_len];
                rng.fill_bytes(&mut fresh_lin);
                let mut want_tiled = tiled_view.to_vec();
                let mut got_tiled = want_tiled.clone();
                let want = independent_copy::<false>(
                    geom,
                    &fresh_lin,
                    &mut want_tiled,
                    mip,
                    slice,
                    pitch,
                    slice_stride,
                );
                let got = geom.tile(&mut got_tiled, mip, slice, &fresh_lin, pitch, slice_stride);
                assert_eq!(got, want, "tile status: {context}");
                assert!(got_tiled == want_tiled, "tile bytes: {context}");
            }
        }
    }

    #[test]
    fn hdr_blocks_and_fp16_volume_slices_match_independent_addressing() {
        // The signed and unsigned BC6H views share a physical block layout. No
        // conversion of the endpoint bits or FP16 payload belongs in this copy.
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
                independent_copy::<true>(layout, &tiled, &mut expected, 0, face, pitch, stride)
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

    #[test]
    fn fixed_layout_grid_matches_independent_addressing() {
        // Widths and heights: single elements, odd sizes around one 16x16
        // block, sizes around 256 that straddle block edges, and long thin
        // strips in both directions.
        let flat_widths = [1u32, 2, 15, 16, 17, 255, 256, 257, 1024, 4];
        let flat_heights = [1u32, 3, 17, 16, 4, 257, 256, 129, 4, 1024];
        let volumes = [[1u32, 1, 1], [8, 8, 8], [33, 17, 9], [64, 32, 33]];
        // LINEAR plus every thin mode that is neither XOR nor reserved.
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
        // Every 2D entry is valid: 7 modes x 5 element sizes x 2 block sides x
        // 10 shapes x 2 chain lengths. 3D takes only LINEAR, 4KB_S and 64KB_S:
        // 3 modes x 5 x 2 x 4 shapes x 2.
        let flat_total = 7 * 5 * 2 * 10 * 2;
        let volume_total = 3 * 5 * 2 * 4 * 2;
        assert_eq!(layouts_checked, flat_total + volume_total);
    }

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
}
