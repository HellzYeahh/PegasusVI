//! Clean-room retail console `RDS5` + `ETPF` v`0x027A` streaming texture
//! archive reader and GFX10.3-to-PC detiler.
//!
//! # Container & Directory Layout
//! - **Outer `RDS5` compressed chunk container:**
//!   - `0x00`: magic `"RDS5"`, `0x04`: `table_count: u32`, `0x08`: `q8: u64`
//!     (`uncompressed_size = q8 & ((1 << 40) - 1)`).
//!   - `0x10`: `table_count` little-endian `u64` entries (`table_count - 1` chunks + sentinel):
//!     `disk_off = (e & 0x03FF_FFFF) << 8`, `comp_mode = (e >> 26) & 0xF`,
//!     `uncomp_off = ((e >> 30) & 0x3F_FFFF) << 12`, `end_pad = e >> 52`.
//!   - Chunk modes: `0` = raw uncompressed, `8` = RFC 1950 Zlib (`zlib-rs`),
//!     `1..=7` = console BCPack (`pegasus_formats::bcpack::decode`).
//! - **Inner `ETPF` v`0x027A` texture directory:**
//!   - Starts at logical offset `0`: `"ETPF"`, `version = 0x027A`, `tex_count (N)`,
//!     `extra_blob_size`, followed by `N × 16 B` packed descriptors `(d0, d1)` and
//!     `N × 8 B` 64-bit `entry_hash` (`MurmurHash3_x64_128` low 64 bits).
//!   - Swizzle selection: `is_tiled = (pflag == 0) && (((d1 >> 51) & 3) == 0)` selects
//!     `Swizzle::SW_64KB_D` (`0x10A`), while `!is_tiled` selects `Swizzle::SW_4KB_S` (`0x105`).
//!   - Block-compressed (BCn) formats round `width` and `height` up to multiples of `4`.
//!   - Cubemaps (`!is_tiled && defer`, `tex_type == 2`) store non-overlapping mip tiers sized
//!     via `ETPF_SIZE_TABLE`; the full 6-face `Layout(SW_4KB_S)` sits at the final tier offset.
//!   - Multi-slice `is_tiled` 2D arrays store streamed mip bands level-major across slices at
//!     `base_off + slice_count * band_start + slice_idx * band_len`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pegasus_formats::bcpack::{self, Tables};
use pegasus_formats::texture::{self, Desc, Dimension, Layout, Swizzle};

use crate::error::{HyperionError, Result};
use crate::format::{PcMipLayout, compute_pc_mip_layout, decompress_zlib_exact};

/// Magic tag at offset `0` of an outer retail `.ttpf` `RDS5` container.
pub const RDS5_MAGIC: [u8; 4] = *b"RDS5";
/// Magic tag at logical offset `0` of the inner `ETPF` directory stream.
pub const ETPF_MAGIC: [u8; 4] = *b"ETPF";
/// Expected `ETPF` directory version (`0x027A`).
pub const ETPF_VERSION: u32 = 0x027A;
/// Default bounded decoded-chunk LRU cache budget per open `.ttpf` archive (`64 MiB`).
pub const DEFAULT_CHUNK_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// 32-entry byte-size lookup table used by deferred cubemap mip tiers.
const ETPF_SIZE_TABLE: [u32; 32] = [
    0x0000_0000,
    0x0000_1000,
    0x0000_2000,
    0x0000_3000,
    0x0000_4000,
    0x0000_5000,
    0x0000_6000,
    0x0000_7000,
    0x0000_8000,
    0x0000_B000,
    0x0000_C000,
    0x0001_0000,
    0x0001_8000,
    0x0002_0000,
    0x0003_0000,
    0x0004_0000,
    0x0008_0000,
    0x0010_0000,
    0x0020_0000,
    0x0040_0000,
    0x0001_6000,
    0x0001_2000,
    0x0005_0000,
    0x0006_0000,
    0x0009_0000,
    0x000C_0000,
    0x0011_0000,
    0x0018_0000,
    0x0021_0000,
    0x0000_0000,
    0x0000_0000,
    0x0000_0000,
];

/// Metadata for one compressed chunk inside an `RDS5` container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rds5Chunk {
    pub disk_offset: u64,
    pub compressed_size: u32,
    pub uncomp_offset: u64,
    pub uncomp_size: u32,
    pub comp_mode: u8,
}

/// Verified byte-mapping strategy from the logical `RDS5` stream into an Xbox GFX10.3 `Layout`.
#[derive(Debug, Clone)]
pub enum EtpfStorageLayout {
    /// Complete texture image (all mips & slices) resides contiguously at
    /// `[logical_offset .. logical_offset + layout.size)`.
    Contiguous { logical_offset: u64 },
    /// Multi-slice `SW_64KB_D` 2D array stored level-major per mip band:
    /// band `(band_start, band_len)` holds `slice_count` consecutive slices at
    /// `base_offset + slice_count * band_start + slice_idx * band_len`.
    TiledArrayBands {
        base_offset: u64,
        slice_count: u32,
        bands: Vec<(u64, u64)>,
    },
}

/// Parsed and layout-verified retail `ETPF` texture entry ready for streaming detile.
#[derive(Debug, Clone)]
pub struct EtpfTexture {
    pub entry_hash: u64,
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth_or_array: u32,
    pub tex_type: u8,
    pub rmips: u8,
    pub smips: u8,
    pub total_mips: u8,
    pub is_tiled: bool,
    pub defer: bool,
    pub layout: Layout,
    pub storage: EtpfStorageLayout,
}

impl EtpfTexture {
    /// Logical byte ranges in the `RDS5` stream touched when extracting this texture.
    pub fn logical_spans(&self) -> Vec<(u64, u64)> {
        match &self.storage {
            EtpfStorageLayout::Contiguous { logical_offset } => {
                vec![(*logical_offset, *logical_offset + self.layout.size)]
            }
            EtpfStorageLayout::TiledArrayBands {
                base_offset,
                slice_count,
                bands,
            } => bands
                .iter()
                .map(|&(band_start, band_len)| {
                    let start = *base_offset + u64::from(*slice_count) * band_start;
                    let len = u64::from(*slice_count) * band_len;
                    (start, start + len)
                })
                .collect(),
        }
    }

    /// Number of array slices stored as separate `.pgtx` subresource slices (`1` for 3D volumes).
    #[must_use]
    pub fn array_slices(&self) -> u32 {
        match self.layout.desc.dimension {
            Dimension::Tex3d => 1,
            _ => self.layout.slices,
        }
    }
}

/// One detiled PC linear mip surface extracted from an [`EtpfTexture`].
#[derive(Debug, Clone)]
pub struct DetiledEtpfMip {
    pub entry_hash: u64,
    pub mip_level: u16,
    pub array_slice: u16,
    pub pc_layout: PcMipLayout,
    pub bytes: Vec<u8>,
}

/// Immutable parsed header + `RDS5` chunk table + verified `ETPF` texture directory of a `.ttpf` file.
#[derive(Debug)]
pub struct TtpfArchive {
    path: PathBuf,
    file: File,
    chunks: Vec<Rds5Chunk>,
    uncompressed_size: u64,
    textures: Vec<EtpfTexture>,
    total_etpf_entries: usize,
    skipped_unsupported: usize,
}

impl TtpfArchive {
    /// Opens a retail `.ttpf` archive, parses its `RDS5` chunk table and `ETPF` v`0x027A`
    /// descriptor directory, and validates every texture's layout against `pegasus_formats::texture::Layout`.
    pub fn open(path: impl AsRef<Path>, bcpack_tables: &Arc<Tables>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|source| HyperionError::Io {
            path: path.clone(),
            source,
        })?;
        let file_len = file
            .metadata()
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?
            .len();

        if file_len < 16 {
            return Err(HyperionError::InvalidTtpf {
                path,
                reason: "file smaller than 16-byte RDS5 header".into(),
            });
        }

        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        if hdr[0..4] != RDS5_MAGIC {
            return Err(HyperionError::InvalidTtpf {
                path,
                reason: "missing RDS5 magic".into(),
            });
        }
        let table_count = u32::from_le_bytes(hdr[4..8].try_into().expect("4 bytes")) as usize;
        let q8 = u64::from_le_bytes(hdr[8..16].try_into().expect("8 bytes"));
        let uncompressed_size = q8 & ((1u64 << 40) - 1);

        if table_count < 2 {
            return Err(HyperionError::InvalidTtpf {
                path,
                reason: format!("invalid RDS5 table_count {table_count}"),
            });
        }
        let table_bytes_len =
            table_count
                .checked_mul(8)
                .ok_or_else(|| HyperionError::InvalidTtpf {
                    path: path.clone(),
                    reason: "RDS5 chunk table length overflow".into(),
                })?;
        if 16u64.saturating_add(table_bytes_len as u64) > file_len {
            return Err(HyperionError::InvalidTtpf {
                path,
                reason: "RDS5 chunk table extends past EOF".into(),
            });
        }

        let mut raw_table = vec![0u8; table_bytes_len];
        file.read_exact(&mut raw_table)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        let mut raw_entries = Vec::with_capacity(table_count);
        for chunk in raw_table.chunks_exact(8) {
            raw_entries.push(u64::from_le_bytes(chunk.try_into().expect("8 bytes")));
        }

        let chunk_count = table_count - 1;
        let mut chunks = Vec::with_capacity(chunk_count);
        for i in 0..chunk_count {
            let e0 = raw_entries[i];
            let e1 = raw_entries[i + 1];
            let disk_off = (e0 & 0x03FF_FFFF) << 8;
            let comp_mode = ((e0 >> 26) & 0xF) as u8;
            let uncomp_off = ((e0 >> 30) & 0x3F_FFFF) << 12;
            let end_pad = e0 >> 52;
            let next_disk_off = (e1 & 0x03FF_FFFF) << 8;
            let next_uncomp_off = ((e1 >> 30) & 0x3F_FFFF) << 12;

            let comp_end =
                next_disk_off
                    .checked_sub(end_pad)
                    .ok_or_else(|| HyperionError::InvalidTtpf {
                        path: path.clone(),
                        reason: format!("RDS5 chunk {i} end_pad underflow"),
                    })?;
            if comp_end < disk_off || comp_end > file_len || next_uncomp_off < uncomp_off {
                return Err(HyperionError::InvalidTtpf {
                    path: path.clone(),
                    reason: format!(
                        "RDS5 chunk {i} invalid span disk=[{disk_off}..{comp_end}] uncomp=[{uncomp_off}..{next_uncomp_off}]"
                    ),
                });
            }
            let compressed_size =
                u32::try_from(comp_end - disk_off).map_err(|_| HyperionError::InvalidTtpf {
                    path: path.clone(),
                    reason: format!("RDS5 chunk {i} compressed size overflow"),
                })?;
            let uncomp_size = u32::try_from(next_uncomp_off - uncomp_off).map_err(|_| {
                HyperionError::InvalidTtpf {
                    path: path.clone(),
                    reason: format!("RDS5 chunk {i} uncompressed size overflow"),
                }
            })?;
            chunks.push(Rds5Chunk {
                disk_offset: disk_off,
                compressed_size,
                uncomp_offset: uncomp_off,
                uncomp_size,
                comp_mode,
            });
        }

        // Read ETPF header and directory via bounded RDS5 reader (handles mode 0 or compressed).
        let mut probe_reader = Rds5ChunkReader::new(
            &file,
            &path,
            &chunks,
            uncompressed_size,
            Arc::clone(bcpack_tables),
            16 * 1024 * 1024,
        );

        let mut etpf_hdr = [0u8; 16];
        probe_reader.read_exact_at(0, &mut etpf_hdr)?;
        if etpf_hdr[0..4] != ETPF_MAGIC {
            return Err(HyperionError::InvalidTtpf {
                path,
                reason: "missing inner ETPF magic at logical offset 0".into(),
            });
        }
        let version = u32::from_le_bytes(etpf_hdr[4..8].try_into().expect("4 bytes"));
        if version != ETPF_VERSION {
            return Err(HyperionError::InvalidTtpf {
                path,
                reason: format!("unsupported ETPF version {version:#06x} (expected 0x027A)"),
            });
        }
        let tex_count = u32::from_le_bytes(etpf_hdr[8..12].try_into().expect("4 bytes")) as usize;

        let dir_bytes_len =
            tex_count
                .checked_mul(24)
                .ok_or_else(|| HyperionError::InvalidTtpf {
                    path: path.clone(),
                    reason: "ETPF directory size overflow".into(),
                })?;
        let mut dir_bytes = vec![0u8; dir_bytes_len];
        probe_reader.read_exact_at(16, &mut dir_bytes)?;

        let descs_len = tex_count * 16;
        let desc_slice = &dir_bytes[..descs_len];
        let hash_slice = &dir_bytes[descs_len..];

        let mut textures = Vec::with_capacity(tex_count);
        let mut skipped_unsupported = 0usize;

        for i in 0..tex_count {
            let d0 = u64::from_le_bytes(desc_slice[i * 16..i * 16 + 8].try_into().expect("8B"));
            let d1 =
                u64::from_le_bytes(desc_slice[i * 16 + 8..i * 16 + 16].try_into().expect("8B"));
            let entry_hash =
                u64::from_le_bytes(hash_slice[i * 8..i * 8 + 8].try_into().expect("8B"));

            match parse_and_verify_etpf_texture(d0, d1, entry_hash, uncompressed_size) {
                Some(tex) => textures.push(tex),
                None => skipped_unsupported += 1,
            }
        }

        // Rewind file cursor cleanly (reads use pread `seek_read` afterwards).
        let _ = file.seek(SeekFrom::Start(0));

        Ok(Self {
            path,
            file,
            chunks,
            uncompressed_size,
            textures,
            total_etpf_entries: tex_count,
            skipped_unsupported,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn chunks(&self) -> &[Rds5Chunk] {
        &self.chunks
    }

    #[must_use]
    pub fn uncompressed_size(&self) -> u64 {
        self.uncompressed_size
    }

    #[must_use]
    pub fn textures(&self) -> &[EtpfTexture] {
        &self.textures
    }

    #[must_use]
    pub fn total_etpf_entries(&self) -> usize {
        self.total_etpf_entries
    }

    #[must_use]
    pub fn skipped_unsupported(&self) -> usize {
        self.skipped_unsupported
    }

    /// Creates a bounded LRU chunk reader borrowing this archive's file descriptor and chunk table.
    #[must_use]
    pub fn chunk_reader(
        &self,
        bcpack_tables: Arc<Tables>,
        max_cache_bytes: usize,
    ) -> Rds5ChunkReader<'_> {
        Rds5ChunkReader::new(
            &self.file,
            &self.path,
            &self.chunks,
            self.uncompressed_size,
            bcpack_tables,
            max_cache_bytes,
        )
    }

    /// Finds the chunk index range covering logical span `[start, end)`.
    pub fn chunk_range_for_span(&self, start: u64, end: u64) -> Result<std::ops::Range<usize>> {
        chunk_range_for_span(&self.chunks, &self.path, self.uncompressed_size, start, end)
    }

    /// Decodes a single `RDS5` chunk directly via lock-free Win32 pread (`FileExt::seek_read`).
    /// Safe to call concurrently from multiple worker threads on the same [`TtpfArchive`].
    pub fn decode_chunk(&self, chunk_idx: usize, bcpack_tables: &Tables) -> Result<Vec<u8>> {
        decode_chunk_pread(
            &self.file,
            &self.path,
            &self.chunks[chunk_idx],
            bcpack_tables,
        )
    }
}

/// Parses one `ETPF` v`0x027A` `(d0, d1, entry_hash)` descriptor and validates its exact
/// `RDS5` logical layout against `pegasus_formats::texture::Layout`.
///
/// Returns `None` for any unverified or non-addressable edge-case texture so the caller
/// increments `skipped_unsupported` and falls back to stock streaming with zero corruption risk.
pub fn parse_and_verify_etpf_texture(
    d0: u64,
    d1: u64,
    entry_hash: u64,
    rds5_uncompressed_size: u64,
) -> Option<EtpfTexture> {
    if entry_hash == 0 {
        return None;
    }
    let raw_width = ((d0 & 0x3FFF) + 1) as u32;
    let raw_height = (((d0 >> 14) & 0x3FFF) + 1) as u32;
    let rmips = ((d0 >> 28) & 0xF) as u32;
    let smips = ((d0 >> 32) & 0x7) as u32;
    let total_mips = rmips + smips;
    let dxgi_format = ((d0 >> 35) & 0x7F) as u32;
    let depth_or_array = (((d0 >> 42) & 0x7FF) + 1) as u32;
    let tex_type = ((d0 >> 53) & 0x3) as u8;
    let pflag = ((d0 >> 56) & 0x7) as u8;
    let defer = ((d0 >> 59) & 1) != 0;
    let start_page_4k = d1 & 0x1F_FFFF;
    let base_off = start_page_4k << 12;

    if total_mips == 0 || total_mips > 15 || !matches!(tex_type, 1..=3) {
        return None;
    }
    if tex_type == 2 && depth_or_array != 6 {
        return None;
    }

    let fmt = texture::format(dxgi_format)?;
    // Block-compressed (BCn) formats round dimensions up to multiples of the block edge (4).
    let width = if fmt.block > 1 {
        raw_width.next_multiple_of(fmt.block)
    } else {
        raw_width
    };
    let height = if fmt.block > 1 {
        raw_height.next_multiple_of(fmt.block)
    } else {
        raw_height
    };

    // Tiled surfaces (`pflag == 0` and tile mode 0) use `SW_64KB_D`; others use `SW_4KB_S`.
    let is_tiled = pflag == 0 && ((d1 >> 51) & 3) == 0;
    let swizzle = if is_tiled {
        Swizzle::SW_64KB_D
    } else {
        Swizzle::SW_4KB_S
    };
    let dimension = if tex_type == 3 {
        Dimension::Tex3d
    } else {
        Dimension::Tex2d
    };

    let layout = Layout::new(&Desc {
        swizzle,
        dimension,
        element_bytes: fmt.bytes,
        block: fmt.block,
        samples: 1,
        mips: total_mips,
        width,
        height,
        depth: depth_or_array,
    })
    .ok()?;
    if !layout.addressable() || layout.size == 0 {
        return None;
    }

    let level_entry_count = smips + u32::from(rmips > 0);

    // Extra table indices `d1[41..51]` must be 0 (verified across all 357,115 retail textures).
    if ((d1 >> 41) & 0x3FF) != 0 {
        return None;
    }

    let storage = if !is_tiled && !defer {
        // Case 1: Non-tiled 2D or 3D (`SW_4KB_S`).
        // Single-slice 2D and 3D volumes store the entire `Layout(SW_4KB_S)` contiguously at `base_off`.
        if tex_type != 3 && depth_or_array > 1 {
            return None;
        }
        if base_off.checked_add(layout.size)? > rds5_uncompressed_size {
            return None;
        }
        EtpfStorageLayout::Contiguous {
            logical_offset: base_off,
        }
    } else if !is_tiled && defer {
        // Case 2: Cubemaps (`tex_type == 2`, `depth_or_array == 6`, `SW_4KB_S`).
        // Non-overlapping tiers sized via `ETPF_SIZE_TABLE`; full-res 6-face image is the last tier.
        if tex_type != 2 || level_entry_count == 0 || level_entry_count > 4 {
            return None;
        }
        let mut prefix_bytes = 0u64;
        let mut last_tier_bytes = 0u64;
        for r10 in 0..level_entry_count {
            let idx = ((d1 >> (21 + 5 * r10)) & 0x1F) as usize;
            let sz = u64::from(ETPF_SIZE_TABLE[idx]);
            if sz == 0 {
                return None;
            }
            if r10 + 1 < level_entry_count {
                prefix_bytes = prefix_bytes.checked_add(sz)?;
            } else {
                last_tier_bytes = sz;
            }
        }
        if last_tier_bytes < layout.size {
            return None;
        }
        let full_offset = base_off.checked_add(prefix_bytes)?;
        if full_offset.checked_add(layout.size)? > rds5_uncompressed_size {
            return None;
        }
        EtpfStorageLayout::Contiguous {
            logical_offset: full_offset,
        }
    } else {
        // Case 3: `is_tiled` (`SW_64KB_D`) — single-slice 2D or multi-slice 2D array.
        if tex_type == 2 {
            return None;
        }
        let slice_count = if tex_type == 3 { 1 } else { depth_or_array };
        if slice_count == 1 {
            if base_off.checked_add(layout.size)? > rds5_uncompressed_size {
                return None;
            }
            EtpfStorageLayout::Contiguous {
                logical_offset: base_off,
            }
        } else {
            // Multi-slice 2D array: verify every streamed mip sits outside the shared tail and
            // starts/ends on 4 KiB page boundaries for level-major band indexing.
            if smips > layout.first_tail_mip
                || layout.slice_size == 0
                || layout.slices != slice_count
            {
                return None;
            }
            let mut bands = Vec::with_capacity(smips as usize + 1);
            let resident_end = if smips > 0 {
                layout.mips[(smips - 1) as usize].offset
            } else {
                layout.slice_size
            };
            if resident_end == 0 || !resident_end.is_multiple_of(4096) {
                return None;
            }
            bands.push((0u64, resident_end));
            for k in (0..smips).rev() {
                let start = layout.mips[k as usize].offset;
                let end = if k == 0 {
                    layout.slice_size
                } else {
                    layout.mips[(k - 1) as usize].offset
                };
                if end <= start || !start.is_multiple_of(4096) || !end.is_multiple_of(4096) {
                    return None;
                }
                bands.push((start, end - start));
            }
            let total_band_bytes: u64 = bands.iter().map(|&(_, len)| len).sum();
            if total_band_bytes != layout.slice_size {
                return None;
            }
            let total_span = u64::from(slice_count).checked_mul(layout.slice_size)?;
            if base_off.checked_add(total_span)? > rds5_uncompressed_size {
                return None;
            }
            EtpfStorageLayout::TiledArrayBands {
                base_offset: base_off,
                slice_count,
                bands,
            }
        }
    };

    Some(EtpfTexture {
        entry_hash,
        dxgi_format,
        width,
        height,
        depth_or_array,
        tex_type,
        rmips: rmips as u8,
        smips: smips as u8,
        total_mips: total_mips as u8,
        is_tiled,
        defer,
        layout,
        storage,
    })
}

/// Extracts and detiles EVERY mip level and array slice of `tex` into ready-to-DMA PC
/// linear buffers (256-byte row pitch when `align_row_pitch_256 == true`).
pub fn extract_texture_mips_from_chunks(
    tex: &EtpfTexture,
    chunks: &[Rds5Chunk],
    decoded_chunks: &HashMap<usize, Arc<Vec<u8>>>,
    path: &Path,
    uncompressed_size: u64,
    align_row_pitch_256: bool,
) -> Result<Vec<DetiledEtpfMip>> {
    let mut xbox_image = vec![0u8; tex.layout.size as usize];
    match &tex.storage {
        EtpfStorageLayout::Contiguous { logical_offset } => {
            copy_from_decoded_chunks(
                chunks,
                decoded_chunks,
                path,
                uncompressed_size,
                *logical_offset,
                &mut xbox_image,
            )?;
        }
        EtpfStorageLayout::TiledArrayBands {
            base_offset,
            slice_count,
            bands,
        } => {
            let slice_stride = tex.layout.slice_size as usize;
            for &(band_start, band_len) in bands {
                let rds5_band_base = *base_offset + u64::from(*slice_count) * band_start;
                for s in 0..*slice_count {
                    let src_off = rds5_band_base + u64::from(s) * band_len;
                    let dst_off = (s as usize) * slice_stride + (band_start as usize);
                    copy_from_decoded_chunks(
                        chunks,
                        decoded_chunks,
                        path,
                        uncompressed_size,
                        src_off,
                        &mut xbox_image[dst_off..dst_off + band_len as usize],
                    )?;
                }
            }
        }
    }

    detile_etpf_image(tex, &xbox_image, align_row_pitch_256)
}

/// Detiles an assembled Xbox GFX10.3 image buffer for `tex` into per-`(mip, slice)` PC linear buffers.
pub fn detile_etpf_image(
    tex: &EtpfTexture,
    xbox_image: &[u8],
    align_row_pitch_256: bool,
) -> Result<Vec<DetiledEtpfMip>> {
    let slices = tex.array_slices();
    let mip_count = u32::from(tex.total_mips);
    let mut out = Vec::with_capacity((mip_count * slices) as usize);

    for level in 0..mip_count {
        let mip_w = (tex.width >> level).max(1);
        let mip_h = (tex.height >> level).max(1);
        let mip_d = if tex.layout.desc.dimension == Dimension::Tex3d {
            ((tex.depth_or_array >> level).max(1)) as u16
        } else {
            1u16
        };
        let pc_layout =
            compute_pc_mip_layout(tex.dxgi_format, mip_w, mip_h, mip_d, align_row_pitch_256)?;
        for slice in 0..slices {
            let mut dst = vec![0u8; pc_layout.total_bytes as usize];
            tex.layout
                .detile(
                    xbox_image,
                    level,
                    slice,
                    &mut dst,
                    pc_layout.row_pitch as usize,
                    pc_layout.slice_pitch as usize,
                )
                .map_err(|err| HyperionError::Detile {
                    message: format!(
                        "ETPF hash={:#018x} mip={level} slice={slice} detile failed ({err:?})",
                        tex.entry_hash
                    ),
                })?;
            out.push(DetiledEtpfMip {
                entry_hash: tex.entry_hash,
                mip_level: level as u16,
                array_slice: slice as u16,
                pc_layout,
                bytes: dst,
            });
        }
    }
    Ok(out)
}

/// Bounded LRU chunk reader for sequential/random reads over an `RDS5` logical stream.
pub struct Rds5ChunkReader<'a> {
    file: &'a File,
    path: &'a Path,
    chunks: &'a [Rds5Chunk],
    uncompressed_size: u64,
    bcpack_tables: Arc<Tables>,
    max_cache_bytes: usize,
    cache_bytes: usize,
    tick: u64,
    cache: HashMap<usize, (u64, Arc<Vec<u8>>)>,
}

impl<'a> Rds5ChunkReader<'a> {
    /// Creates a bounded-RAM `RDS5` reader capping decoded chunks at `max_cache_bytes`.
    #[must_use]
    pub fn new(
        file: &'a File,
        path: &'a Path,
        chunks: &'a [Rds5Chunk],
        uncompressed_size: u64,
        bcpack_tables: Arc<Tables>,
        max_cache_bytes: usize,
    ) -> Self {
        Self {
            file,
            path,
            chunks,
            uncompressed_size,
            bcpack_tables,
            max_cache_bytes: max_cache_bytes.max(1024 * 1024),
            cache_bytes: 0,
            tick: 0,
            cache: HashMap::new(),
        }
    }

    /// Reads an exact logical byte slice `[offset .. offset + dst.len())` from the `RDS5` stream.
    pub fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end =
            offset
                .checked_add(dst.len() as u64)
                .ok_or_else(|| HyperionError::InvalidTtpf {
                    path: self.path.to_path_buf(),
                    reason: "logical read range overflow".into(),
                })?;
        let range =
            chunk_range_for_span(self.chunks, self.path, self.uncompressed_size, offset, end)?;

        let mut dst_pos = 0usize;
        let mut cursor = offset;
        for chunk_idx in range {
            let chunk = self.chunks[chunk_idx];
            let data = self.get_or_decode_chunk(chunk_idx)?;
            let chunk_start = chunk.uncomp_offset;
            let chunk_end = chunk_start + u64::from(chunk.uncomp_size);
            let copy_start = cursor.max(chunk_start);
            let copy_end = end.min(chunk_end);
            if copy_end > copy_start {
                let len = (copy_end - copy_start) as usize;
                let src_off = (copy_start - chunk_start) as usize;
                dst[dst_pos..dst_pos + len].copy_from_slice(&data[src_off..src_off + len]);
                dst_pos += len;
                cursor = copy_end;
            }
        }
        if dst_pos != dst.len() {
            return Err(HyperionError::InvalidTtpf {
                path: self.path.to_path_buf(),
                reason: format!(
                    "short RDS5 logical read at {offset:#x}: filled {dst_pos} / {} B",
                    dst.len()
                ),
            });
        }
        Ok(())
    }

    fn get_or_decode_chunk(&mut self, chunk_idx: usize) -> Result<Arc<Vec<u8>>> {
        self.tick = self.tick.wrapping_add(1);
        if let Some((last_used, buf)) = self.cache.get_mut(&chunk_idx) {
            *last_used = self.tick;
            return Ok(Arc::clone(buf));
        }

        let decoded = Arc::new(decode_chunk_pread(
            self.file,
            self.path,
            &self.chunks[chunk_idx],
            &self.bcpack_tables,
        )?);
        let len = decoded.len();

        while self.cache_bytes + len > self.max_cache_bytes && !self.cache.is_empty() {
            let oldest_key = self
                .cache
                .iter()
                .min_by_key(|(_, (t, _))| *t)
                .map(|(&k, _)| k);
            if let Some(k) = oldest_key
                && let Some((_, old)) = self.cache.remove(&k)
            {
                self.cache_bytes = self.cache_bytes.saturating_sub(old.len());
            } else {
                break;
            }
        }

        self.cache_bytes += len;
        self.cache
            .insert(chunk_idx, (self.tick, Arc::clone(&decoded)));
        Ok(decoded)
    }

    /// Current cached bytes held in memory.
    #[must_use]
    pub fn cached_bytes(&self) -> usize {
        self.cache_bytes
    }
}

fn chunk_range_for_span(
    chunks: &[Rds5Chunk],
    path: &Path,
    uncompressed_size: u64,
    start: u64,
    end: u64,
) -> Result<std::ops::Range<usize>> {
    if end > uncompressed_size || end < start {
        return Err(HyperionError::InvalidTtpf {
            path: path.to_path_buf(),
            reason: format!(
                "logical span [{start:#x}..{end:#x}) exceeds uncompressed_size {uncompressed_size:#x}"
            ),
        });
    }
    if start == end {
        return Ok(0..0);
    }
    let first = chunks.partition_point(|c| c.uncomp_offset + u64::from(c.uncomp_size) <= start);
    let last_exclusive = chunks.partition_point(|c| c.uncomp_offset < end);
    if first >= last_exclusive || last_exclusive > chunks.len() {
        return Err(HyperionError::InvalidTtpf {
            path: path.to_path_buf(),
            reason: format!("no RDS5 chunks cover logical span [{start:#x}..{end:#x})"),
        });
    }
    Ok(first..last_exclusive)
}

fn copy_from_decoded_chunks(
    chunks: &[Rds5Chunk],
    decoded_chunks: &HashMap<usize, Arc<Vec<u8>>>,
    path: &Path,
    uncompressed_size: u64,
    offset: u64,
    dst: &mut [u8],
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let end = offset
        .checked_add(dst.len() as u64)
        .ok_or_else(|| HyperionError::InvalidTtpf {
            path: path.to_path_buf(),
            reason: "logical read range overflow".into(),
        })?;
    let range = chunk_range_for_span(chunks, path, uncompressed_size, offset, end)?;
    let mut dst_pos = 0usize;
    let mut cursor = offset;
    for chunk_idx in range {
        let chunk = chunks[chunk_idx];
        let data = decoded_chunks
            .get(&chunk_idx)
            .ok_or_else(|| HyperionError::InvalidTtpf {
                path: path.to_path_buf(),
                reason: format!("pre-decoded RDS5 chunk {chunk_idx} missing from batch cache"),
            })?;
        let chunk_start = chunk.uncomp_offset;
        let chunk_end = chunk_start + u64::from(chunk.uncomp_size);
        let copy_start = cursor.max(chunk_start);
        let copy_end = end.min(chunk_end);
        if copy_end > copy_start {
            let len = (copy_end - copy_start) as usize;
            let src_off = (copy_start - chunk_start) as usize;
            dst[dst_pos..dst_pos + len].copy_from_slice(&data[src_off..src_off + len]);
            dst_pos += len;
            cursor = copy_end;
        }
    }
    if dst_pos != dst.len() {
        return Err(HyperionError::InvalidTtpf {
            path: path.to_path_buf(),
            reason: format!(
                "short RDS5 batch copy at {offset:#x}: filled {dst_pos} / {} B",
                dst.len()
            ),
        });
    }
    Ok(())
}

fn pread_exact(file: &File, path: &Path, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
    while !dst.is_empty() {
        let n = file
            .seek_read(dst, offset)
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if n == 0 {
            return Err(HyperionError::InvalidTtpf {
                path: path.to_path_buf(),
                reason: format!("unexpected EOF reading RDS5 chunk at disk offset {offset:#x}"),
            });
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

fn decode_chunk_pread(
    file: &File,
    path: &Path,
    chunk: &Rds5Chunk,
    bcpack_tables: &Tables,
) -> Result<Vec<u8>> {
    let comp_len = chunk.compressed_size as usize;
    let uncomp_len = chunk.uncomp_size as usize;
    let mut comp_buf = vec![0u8; comp_len];
    pread_exact(file, path, chunk.disk_offset, &mut comp_buf)?;

    match chunk.comp_mode {
        0 => {
            if comp_len == uncomp_len {
                Ok(comp_buf)
            } else if comp_len < uncomp_len {
                comp_buf.resize(uncomp_len, 0);
                Ok(comp_buf)
            } else {
                comp_buf.truncate(uncomp_len);
                Ok(comp_buf)
            }
        }
        8 => decompress_zlib_exact(&comp_buf, uncomp_len),
        bc_fmt @ 1..=7 => {
            let mut out = vec![0u8; uncomp_len];
            bcpack::decode(bc_fmt, &comp_buf, &mut out, bcpack_tables).map_err(|err| {
                HyperionError::BcPackDecode {
                    bc_format: bc_fmt,
                    message: err.to_string(),
                }
            })?;
            Ok(out)
        }
        other => Err(HyperionError::InvalidTtpf {
            path: path.to_path_buf(),
            reason: format!("unsupported RDS5 chunk compression mode {other}"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::format::compress_zlib;

    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const DXGI_FORMAT_BC1_UNORM: u32 = 71;
    const DXGI_FORMAT_BC7_UNORM: u32 = 98;

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "pegasus-ttpf-test-{tag}-{}-{id}.ttpf",
                std::process::id()
            ));
            Self(p)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn align_up(v: usize, a: usize) -> usize {
        (v + a - 1) & !(a - 1)
    }

    fn build_rds5_from_chunks(chunks: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let table_count = chunks.len() + 1;
        let header_and_table = align_up(16 + table_count * 8, 256);
        let mut disk_blobs: Vec<(u8, Vec<u8>, usize, usize)> = Vec::with_capacity(chunks.len());
        let mut total_uncomp = 0usize;

        for (mode, plain) in chunks {
            assert_eq!(plain.len() % 4096, 0);
            let encoded = match *mode {
                0 => plain.clone(),
                8 => compress_zlib(plain).expect("zlib compress"),
                _ => panic!("synthetic test uses mode 0 or 8"),
            };
            let padded_len = align_up(encoded.len(), 256);
            let end_pad = padded_len - encoded.len();
            disk_blobs.push((*mode, encoded, plain.len(), end_pad));
            total_uncomp += plain.len();
        }

        let mut out = vec![0u8; header_and_table];
        out[0..4].copy_from_slice(&RDS5_MAGIC);
        out[4..8].copy_from_slice(&(table_count as u32).to_le_bytes());
        out[8..16].copy_from_slice(&(total_uncomp as u64).to_le_bytes());

        let mut disk_cursor = header_and_table;
        let mut uncomp_cursor = 0usize;
        for (i, (mode, encoded, plain_len, end_pad)) in disk_blobs.iter().enumerate() {
            let entry = ((disk_cursor as u64) >> 8)
                | (u64::from(*mode) << 26)
                | (((uncomp_cursor as u64) >> 12) << 30)
                | ((*end_pad as u64) << 52);
            out[16 + i * 8..16 + (i + 1) * 8].copy_from_slice(&entry.to_le_bytes());

            out.resize(disk_cursor, 0);
            out.extend_from_slice(encoded);
            out.resize(disk_cursor + encoded.len() + end_pad, 0);
            disk_cursor += encoded.len() + end_pad;
            uncomp_cursor += plain_len;
        }
        let sentinel = ((disk_cursor as u64) >> 8) | (((uncomp_cursor as u64) >> 12) << 30);
        out[16 + chunks.len() * 8..16 + (chunks.len() + 1) * 8]
            .copy_from_slice(&sentinel.to_le_bytes());
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_etpf_desc(
        width: u32,
        height: u32,
        rmips: u32,
        smips: u32,
        dxgi_format: u32,
        depth_or_array: u32,
        tex_type: u8,
        pflag: u8,
        defer: bool,
        start_page_4k: u64,
        tier_indices: [u8; 4],
        non_tiled_flag: u64,
    ) -> (u64, u64) {
        let d0 = u64::from(width - 1)
            | (u64::from(height - 1) << 14)
            | (u64::from(rmips) << 28)
            | (u64::from(smips) << 32)
            | (u64::from(dxgi_format) << 35)
            | (u64::from(depth_or_array - 1) << 42)
            | (u64::from(tex_type) << 53)
            | (u64::from(pflag) << 56)
            | (u64::from(defer) << 59);
        let d1 = (start_page_4k & 0x1F_FFFF)
            | (u64::from(tier_indices[0] & 0x1F) << 21)
            | (u64::from(tier_indices[1] & 0x1F) << 26)
            | (u64::from(tier_indices[2] & 0x1F) << 31)
            | (u64::from(tier_indices[3] & 0x1F) << 36)
            | ((non_tiled_flag & 3) << 51);
        (d0, d1)
    }

    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i.wrapping_mul(29) ^ (i >> 4)) as u8))
            .collect()
    }

    #[test]
    fn synthetic_ttpf_2d_tiled_array_cube_3d_zlib_roundtrip() {
        // 1. 2D SW_4KB_S (BC7 64x64, 3 mips, non-tiled)
        let l_2d_4k = Layout::new(&Desc {
            swizzle: Swizzle::SW_4KB_S,
            dimension: Dimension::Tex2d,
            element_bytes: 16,
            block: 4,
            samples: 1,
            mips: 3,
            width: 64,
            height: 64,
            depth: 1,
        })
        .unwrap();
        let mut img_2d_4k = vec![0u8; l_2d_4k.size as usize];
        let mut expected_2d_4k = Vec::new();
        for mip in 0..3u32 {
            let w = 64 >> mip;
            let h = 64 >> mip;
            let pc = compute_pc_mip_layout(DXGI_FORMAT_BC7_UNORM, w, h, 1, false).unwrap();
            let plain = pattern(pc.total_bytes as usize, 0x10 + mip as u8);
            l_2d_4k
                .tile(
                    &mut img_2d_4k,
                    mip,
                    0,
                    &plain,
                    pc.unpadded_row_bytes as usize,
                    pc.slice_pitch as usize,
                )
                .unwrap();
            expected_2d_4k.push((w, h, plain));
        }

        // 2. 2D Array SW_64KB_D (BC7 512x512x2, rm=8, sm=2 -> 10 mips, level-major bands!)
        let l_arr = Layout::new(&Desc {
            swizzle: Swizzle::SW_64KB_D,
            dimension: Dimension::Tex2d,
            element_bytes: 16,
            block: 4,
            samples: 1,
            mips: 10,
            width: 512,
            height: 512,
            depth: 2,
        })
        .unwrap();
        let mut img_arr_slice_major = vec![0u8; l_arr.size as usize];
        let mut expected_arr_mip0 = Vec::new();
        for s in 0..2u32 {
            let pc = compute_pc_mip_layout(DXGI_FORMAT_BC7_UNORM, 512, 512, 1, false).unwrap();
            let plain = pattern(pc.total_bytes as usize, 0x40 + s as u8);
            l_arr
                .tile(
                    &mut img_arr_slice_major,
                    0,
                    s,
                    &plain,
                    pc.unpadded_row_bytes as usize,
                    pc.slice_pitch as usize,
                )
                .unwrap();
            expected_arr_mip0.push(plain);
        }
        // Repack into retail RDS5 level-major band layout for sm=2!
        let resident_end = l_arr.mips[1].offset as usize;
        let mip1_start = l_arr.mips[1].offset as usize;
        let mip0_start = l_arr.mips[0].offset as usize;
        let slice_sz = l_arr.slice_size as usize;
        let mut img_arr_rds5 = vec![0u8; l_arr.size as usize];
        for (band_start, band_end) in [
            (0usize, resident_end),
            (mip1_start, mip0_start),
            (mip0_start, slice_sz),
        ] {
            let band_len = band_end - band_start;
            for s in 0..2usize {
                let dst = 2 * band_start + s * band_len;
                let src = s * slice_sz + band_start;
                img_arr_rds5[dst..dst + band_len]
                    .copy_from_slice(&img_arr_slice_major[src..src + band_len]);
            }
        }

        // 3. Cubemap (!is_tiled && defer, BC1 32x32x6, 2 tiers: prefix 0x1000 + full tier 0x10000)
        let l_cube = Layout::new(&Desc {
            swizzle: Swizzle::SW_4KB_S,
            dimension: Dimension::Tex2d,
            element_bytes: 8,
            block: 4,
            samples: 1,
            mips: 4,
            width: 32,
            height: 32,
            depth: 6,
        })
        .unwrap();
        assert!(l_cube.size <= 0x10000);
        let mut img_cube = vec![0u8; 0x1000 + 0x10000];
        let mut expected_cube_faces = Vec::new();
        for face in 0..6u32 {
            let pc = compute_pc_mip_layout(DXGI_FORMAT_BC1_UNORM, 32, 32, 1, false).unwrap();
            let plain = pattern(pc.total_bytes as usize, 0x80 + face as u8);
            l_cube
                .tile(
                    &mut img_cube[0x1000..0x1000 + l_cube.size as usize],
                    0,
                    face,
                    &plain,
                    pc.unpadded_row_bytes as usize,
                    pc.slice_pitch as usize,
                )
                .unwrap();
            expected_cube_faces.push(plain);
        }

        // 4. 3D Volume (!is_tiled && !defer, RGBA8 16x16x8, 2 mips)
        let l_vol = Layout::new(&Desc {
            swizzle: Swizzle::SW_4KB_S,
            dimension: Dimension::Tex3d,
            element_bytes: 4,
            block: 1,
            samples: 1,
            mips: 2,
            width: 16,
            height: 16,
            depth: 8,
        })
        .unwrap();
        let mut img_vol = vec![0u8; l_vol.size as usize];
        let pc_vol0 = compute_pc_mip_layout(DXGI_FORMAT_R8G8B8A8_UNORM, 16, 16, 8, false).unwrap();
        let plain_vol0 = pattern(pc_vol0.total_bytes as usize, 0xC1);
        l_vol
            .tile(
                &mut img_vol,
                0,
                0,
                &plain_vol0,
                pc_vol0.unpadded_row_bytes as usize,
                pc_vol0.slice_pitch as usize,
            )
            .unwrap();

        // Lay out logical stream: page 0 = ETPF dir (4 KiB), followed by the 4 images (4 KiB aligned).
        let off_2d = 4096usize;
        let off_arr = align_up(off_2d + img_2d_4k.len(), 4096);
        let off_cube = align_up(off_arr + img_arr_rds5.len(), 4096);
        let off_vol = align_up(off_cube + img_cube.len(), 4096);
        let total_logical = align_up(off_vol + img_vol.len(), 4096);

        let descs = [
            pack_etpf_desc(
                64,
                64,
                3,
                0,
                DXGI_FORMAT_BC7_UNORM,
                1,
                1,
                1,
                false,
                (off_2d >> 12) as u64,
                [0; 4],
                1,
            ),
            pack_etpf_desc(
                512,
                512,
                8,
                2,
                DXGI_FORMAT_BC7_UNORM,
                2,
                1,
                0,
                false,
                (off_arr >> 12) as u64,
                [0; 4],
                0,
            ),
            // tier indices: [1 => 0x1000, 11 => 0x10000]
            pack_etpf_desc(
                32,
                32,
                3,
                1,
                DXGI_FORMAT_BC1_UNORM,
                6,
                2,
                0,
                true,
                (off_cube >> 12) as u64,
                [1, 11, 0, 0],
                1,
            ),
            pack_etpf_desc(
                16,
                16,
                2,
                0,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                8,
                3,
                1,
                false,
                (off_vol >> 12) as u64,
                [0; 4],
                1,
            ),
        ];
        let hashes = [0x1111u64, 0x2222u64, 0x3333u64, 0x4444u64];

        let mut logical = vec![0u8; total_logical];
        logical[0..4].copy_from_slice(&ETPF_MAGIC);
        logical[4..8].copy_from_slice(&ETPF_VERSION.to_le_bytes());
        logical[8..12].copy_from_slice(&(descs.len() as u32).to_le_bytes());
        logical[12..16].copy_from_slice(&0u32.to_le_bytes());
        for (i, &(d0, d1)) in descs.iter().enumerate() {
            logical[16 + i * 16..16 + i * 16 + 8].copy_from_slice(&d0.to_le_bytes());
            logical[16 + i * 16 + 8..16 + i * 16 + 16].copy_from_slice(&d1.to_le_bytes());
            let h_off = 16 + descs.len() * 16 + i * 8;
            logical[h_off..h_off + 8].copy_from_slice(&hashes[i].to_le_bytes());
        }
        logical[off_2d..off_2d + img_2d_4k.len()].copy_from_slice(&img_2d_4k);
        logical[off_arr..off_arr + img_arr_rds5.len()].copy_from_slice(&img_arr_rds5);
        logical[off_cube..off_cube + img_cube.len()].copy_from_slice(&img_cube);
        logical[off_vol..off_vol + img_vol.len()].copy_from_slice(&img_vol);

        // Split logical stream into mode-0 header chunk (4 KiB) + Zlib mode-8 data chunk!
        let rds5 = build_rds5_from_chunks(&[
            (0u8, logical[0..4096].to_vec()),
            (8u8, logical[4096..].to_vec()),
        ]);

        let tmp = TempFile::new("all-types");
        let mut f = File::create(&tmp.0).unwrap();
        f.write_all(&rds5).unwrap();
        drop(f);

        let tables = Arc::new(Tables::builtin().unwrap());
        let archive = TtpfArchive::open(&tmp.0, &tables).expect("open synthetic ttpf");
        assert_eq!(archive.textures().len(), 4);
        assert_eq!(archive.skipped_unsupported(), 0);

        // Decode all chunks and verify every texture's detiled PC rows match byte-for-byte.
        let mut decoded_chunks = HashMap::new();
        for idx in 0..archive.chunks().len() {
            decoded_chunks.insert(idx, Arc::new(archive.decode_chunk(idx, &tables).unwrap()));
        }

        // 1. 2D BC7 SW_4KB_S
        let mips_2d = extract_texture_mips_from_chunks(
            &archive.textures()[0],
            archive.chunks(),
            &decoded_chunks,
            archive.path(),
            archive.uncompressed_size(),
            true,
        )
        .unwrap();
        assert_eq!(mips_2d.len(), 3);
        for (mip_idx, (w, h, expected)) in expected_2d_4k.iter().enumerate() {
            let m = &mips_2d[mip_idx];
            assert_eq!(m.pc_layout.width, *w);
            assert_eq!(m.pc_layout.height, *h);
            let row_w = m.pc_layout.unpadded_row_bytes as usize;
            let pitch = m.pc_layout.row_pitch as usize;
            for r in 0..m.pc_layout.row_count as usize {
                assert_eq!(
                    &m.bytes[r * pitch..r * pitch + row_w],
                    &expected[r * row_w..(r + 1) * row_w]
                );
            }
        }

        // 2. 2D Array BC7 SW_64KB_D (level-major RDS5 bands!)
        let mips_arr = extract_texture_mips_from_chunks(
            &archive.textures()[1],
            archive.chunks(),
            &decoded_chunks,
            archive.path(),
            archive.uncompressed_size(),
            true,
        )
        .unwrap();
        assert_eq!(mips_arr.len(), 20);
        for s in 0..2usize {
            let m = mips_arr
                .iter()
                .find(|x| x.mip_level == 0 && x.array_slice == s as u16)
                .unwrap();
            assert_eq!(m.bytes, expected_arr_mip0[s]);
        }

        // 3. Cubemap BC1 SW_4KB_S (6 faces from last non-overlapping tier!)
        let mips_cube = extract_texture_mips_from_chunks(
            &archive.textures()[2],
            archive.chunks(),
            &decoded_chunks,
            archive.path(),
            archive.uncompressed_size(),
            true,
        )
        .unwrap();
        assert_eq!(mips_cube.len(), 24);
        for face in 0..6usize {
            let m = mips_cube
                .iter()
                .find(|x| x.mip_level == 0 && x.array_slice == face as u16)
                .unwrap();
            let row_w = m.pc_layout.unpadded_row_bytes as usize;
            let pitch = m.pc_layout.row_pitch as usize;
            for r in 0..m.pc_layout.row_count as usize {
                assert_eq!(
                    &m.bytes[r * pitch..r * pitch + row_w],
                    &expected_cube_faces[face][r * row_w..(r + 1) * row_w]
                );
            }
        }

        // 4. 3D Volume RGBA8 SW_4KB_S
        let mips_vol = extract_texture_mips_from_chunks(
            &archive.textures()[3],
            archive.chunks(),
            &decoded_chunks,
            archive.path(),
            archive.uncompressed_size(),
            true,
        )
        .unwrap();
        assert_eq!(mips_vol.len(), 2);
        let m0 = &mips_vol[0];
        assert_eq!(m0.pc_layout.depth, 8);
        let row_w = m0.pc_layout.unpadded_row_bytes as usize;
        let pitch = m0.pc_layout.row_pitch as usize;
        for row in 0..(m0.pc_layout.row_count as usize * 8) {
            assert_eq!(
                &m0.bytes[row * pitch..row * pitch + row_w],
                &plain_vol0[row * row_w..(row + 1) * row_w]
            );
        }
    }
}
