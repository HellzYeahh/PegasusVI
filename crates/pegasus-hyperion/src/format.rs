//! Clean-room `.pgtx` (`PGTX0001`) 64-byte-aligned GPU texture pack binary format.
//!
//! Layout on disk (all integers little-endian, every section and payload 64-byte aligned):
//! 1. [`PgtxHeader`] — exact 128 bytes (`0x00..0x80`), carrying magic `PGTX0001`,
//!    source archive BLAKE3 digest, section offsets, and a BLAKE3 checksum covering
//!    header metadata + the sorted entry table + the O(1) open-addressing hash table.
//! 2. Entry table — `entry_count` sorted [`PgtxEntry`] records (64 bytes each), ordered
//!    canonically by `(archive_id, entry_hash, mip_level, array_slice)`.
//! 3. O(1) hash table — `bucket_count` `u32` slot indices (power-of-two, load factor
//!    `<= 0.5`, `u32::MAX` sentinel for empty slots), padded to a 64-byte boundary.
//! 4. Payload region — contiguous ready-to-DMA PC texture mip payloads, each beginning
//!    on a 64-byte boundary for direct NVMe/DirectStorage submission.

use pegasus_formats::texture;

use crate::error::{HyperionError, Result};

/// 8-byte ASCII magic identifying a PegasusVI Hyperion `.pgtx` v1 archive.
pub const PGTX_MAGIC: [u8; 8] = *b"PGTX0001";

/// Binary format version encoded in [`PgtxHeader::version`].
pub const PGTX_VERSION: u32 = 1;

/// Alignment in bytes for every table section and every mip payload (DirectStorage / cache-line friendly).
pub const PGTX_ALIGN: u64 = 64;

/// Direct3D 12 texture row pitch placement alignment (`D3D12_TEXTURE_DATA_PITCH_ALIGNMENT`).
pub const D3D12_ROW_PITCH_ALIGN: u32 = 256;

/// Empty bucket sentinel inside the O(1) open-addressing hash table.
pub const EMPTY_BUCKET: u32 = u32::MAX;

/// Header flag: all section and mip payload offsets are 64-byte aligned.
pub const FLAG_DIRECTSTORAGE_ALIGNED_64B: u32 = 1 << 0;
/// Header flag: at least one entry uses RFC 1950 `Zlib` payload compression.
pub const FLAG_HAS_ZLIB_ENTRIES: u32 = 1 << 1;
/// Header flag: at least one entry uses GPU `GDeflate` payload compression.
pub const FLAG_HAS_GDEFLATE_ENTRIES: u32 = 1 << 2;
/// Header flag: uncompressed/decoded mip rows are aligned to D3D12 256-byte row pitch.
pub const FLAG_PC_ROW_PITCH_256B: u32 = 1 << 3;
/// Header flag: at least one entry uses DirectStorage 1.4.0 `Zstd` payload compression.
pub const FLAG_HAS_ZSTD_ENTRIES: u32 = 1 << 4;

/// Compression codec stored in each [`PgtxEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PgtxCodec {
    /// Raw ready-to-DMA PC row-major bytes (zero decompression cost).
    Uncompressed = 0,
    /// RFC 1950 zlib stream decoded via SIMD `zlib-rs`.
    Zlib = 1,
    /// DirectStorage GPU-decompressible GDeflate stream (`DSTORAGE_COMPRESSION_FORMAT_GDEFLATE`).
    GDeflate = 2,
    /// DirectStorage 1.4.0 GPU-decompressible Zstd stream (`DSTORAGE_COMPRESSION_FORMAT_ZSTD`).
    Zstd = 3,
}

impl PgtxCodec {
    /// Decodes a raw byte codec discriminant from a binary entry.
    pub fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Uncompressed),
            1 => Ok(Self::Zlib),
            2 => Ok(Self::GDeflate),
            3 => Ok(Self::Zstd),
            other => Err(HyperionError::UnsupportedCodec { tag: other }),
        }
    }

    /// Canonical lowercase CLI/JSON identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uncompressed => "uncompressed",
            Self::Zlib => "zlib",
            Self::GDeflate => "gdeflate",
            Self::Zstd => "zstd",
        }
    }

    /// Parses a CLI/JSON codec name case-insensitively.
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "uncompressed" | "raw" | "none" => Some(Self::Uncompressed),
            "zlib" | "deflate" => Some(Self::Zlib),
            "gdeflate" => Some(Self::GDeflate),
            "zstd" | "zstandard" => Some(Self::Zstd),
            _ => None,
        }
    }
}

/// Compression speed/ratio preset matching Microsoft DirectStorage `DSTORAGE_COMPRESSION`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum CompressionLevel {
    /// Fastest compression, lower ratio (`DSTORAGE_COMPRESSION_FASTEST = -1`).
    Fastest = -1,
    /// Balanced speed and ratio (`DSTORAGE_COMPRESSION_DEFAULT = 0`).
    #[default]
    Default = 0,
    /// Slowest compression, highest ratio (`DSTORAGE_COMPRESSION_BEST_RATIO = 1`).
    BestRatio = 1,
}

impl CompressionLevel {
    /// Canonical lowercase CLI/JSON identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fastest => "fastest",
            Self::Default => "default",
            Self::BestRatio => "best",
        }
    }

    /// Parses a CLI/JSON level name case-insensitively.
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fastest" | "fast" => Some(Self::Fastest),
            "default" | "normal" | "balanced" => Some(Self::Default),
            "best" | "best_ratio" | "best-ratio" | "max" => Some(Self::BestRatio),
            _ => None,
        }
    }

    /// Maps this preset to an RFC 1950 `zlib-rs` deflate compression level.
    #[must_use]
    pub const fn zlib_level(self) -> i32 {
        match self {
            Self::Fastest => 1,
            Self::Default => 6,
            Self::BestRatio => 9,
        }
    }
}

/// PC pixel/block storage layout encoded in each [`PgtxEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PgtxLayoutKind {
    /// D3D12-ready linear row-major BCn/texel rows aligned to `256` bytes per row.
    PcLinearRowMajor = 0,
    /// Tightly packed linear row-major BCn/texel rows with zero row padding.
    PcLinearTight = 1,
}

impl PgtxLayoutKind {
    /// Decodes a raw byte layout discriminant from a binary entry.
    pub fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::PcLinearRowMajor),
            1 => Ok(Self::PcLinearTight),
            other => Err(HyperionError::UnsupportedLayoutKind { tag: other }),
        }
    }
}

/// Unique lookup key identifying one texture mip/slice inside a `.pgtx` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PgtxKey {
    pub archive_id: u64,
    pub entry_hash: u64,
    pub mip_level: u16,
    pub array_slice: u16,
}

impl PgtxKey {
    /// Creates a key for mip `mip_level` of array slice `0`.
    #[must_use]
    pub const fn new(archive_id: u64, entry_hash: u64, mip_level: u16) -> Self {
        Self {
            archive_id,
            entry_hash,
            mip_level,
            array_slice: 0,
        }
    }

    /// Creates a key for mip `mip_level` of explicit `array_slice`.
    #[must_use]
    pub const fn with_slice(
        archive_id: u64,
        entry_hash: u64,
        mip_level: u16,
        array_slice: u16,
    ) -> Self {
        Self {
            archive_id,
            entry_hash,
            mip_level,
            array_slice,
        }
    }

    /// Deterministic SplitMix64 hash over `(archive_id, entry_hash, mip_level, array_slice)`.
    #[must_use]
    pub const fn hash64(self) -> u64 {
        let packed_sub = (self.mip_level as u64) | ((self.array_slice as u64) << 16);
        let mut x = self.archive_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ self.entry_hash.rotate_left(29)
            ^ packed_sub.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
}

/// Derives a stable 64-bit archive ID from a normalized archive name (case-insensitive path separators).
#[must_use]
pub fn archive_id_from_name(name: &str) -> u64 {
    let mut normalized = String::with_capacity(name.len());
    for ch in name.chars() {
        let c = if ch == '\\' {
            '/'
        } else {
            ch.to_ascii_lowercase()
        };
        normalized.push(c);
    }
    let digest = blake3::hash(normalized.as_bytes());
    let mut low = [0u8; 8];
    low.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(low)
}

/// Fixed 128-byte `.pgtx` binary file header (2× 64-byte cache lines).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PgtxHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub archive_id: u64,
    pub entry_count: u32,
    pub bucket_count: u32,
    pub entries_offset: u64,
    pub hash_table_offset: u64,
    pub payload_offset: u64,
    pub total_file_size: u64,
    pub source_blake3: [u8; 32],
    pub header_blake3: [u8; 32],
}

/// Byte size of serialized [`PgtxHeader`].
pub const PGTX_HEADER_SIZE: usize = 128;
/// Number of header prefix bytes hashed by [`PgtxHeader::header_blake3`].
pub const PGTX_HEADER_HASHED_PREFIX: usize = 96;

const _: () = assert!(size_of::<PgtxHeader>() == PGTX_HEADER_SIZE);

impl PgtxHeader {
    /// Serializes this header into an exact 128-byte little-endian array.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGTX_HEADER_SIZE] {
        let mut out = [0u8; PGTX_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.archive_id.to_le_bytes());
        out[24..28].copy_from_slice(&self.entry_count.to_le_bytes());
        out[28..32].copy_from_slice(&self.bucket_count.to_le_bytes());
        out[32..40].copy_from_slice(&self.entries_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.hash_table_offset.to_le_bytes());
        out[48..56].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[56..64].copy_from_slice(&self.total_file_size.to_le_bytes());
        out[64..96].copy_from_slice(&self.source_blake3);
        out[96..128].copy_from_slice(&self.header_blake3);
        out
    }

    /// Parses a 128-byte little-endian slice into a [`PgtxHeader`].
    #[must_use]
    pub fn from_bytes(raw: &[u8; PGTX_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        let mut source_blake3 = [0u8; 32];
        source_blake3.copy_from_slice(&raw[64..96]);
        let mut header_blake3 = [0u8; 32];
        header_blake3.copy_from_slice(&raw[96..128]);
        Self {
            magic,
            version: u32::from_le_bytes(raw[8..12].try_into().expect("4 bytes")),
            flags: u32::from_le_bytes(raw[12..16].try_into().expect("4 bytes")),
            archive_id: u64::from_le_bytes(raw[16..24].try_into().expect("8 bytes")),
            entry_count: u32::from_le_bytes(raw[24..28].try_into().expect("4 bytes")),
            bucket_count: u32::from_le_bytes(raw[28..32].try_into().expect("4 bytes")),
            entries_offset: u64::from_le_bytes(raw[32..40].try_into().expect("8 bytes")),
            hash_table_offset: u64::from_le_bytes(raw[40..48].try_into().expect("8 bytes")),
            payload_offset: u64::from_le_bytes(raw[48..56].try_into().expect("8 bytes")),
            total_file_size: u64::from_le_bytes(raw[56..64].try_into().expect("8 bytes")),
            source_blake3,
            header_blake3,
        }
    }

    /// Computes the canonical BLAKE3 integrity digest over the 96-byte header prefix,
    /// serialized entry table bytes, and serialized O(1) hash table bytes.
    #[must_use]
    pub fn compute_index_digest(&self, entries_bytes: &[u8], hash_table_bytes: &[u8]) -> [u8; 32] {
        let raw = self.to_bytes();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&raw[..PGTX_HEADER_HASHED_PREFIX]);
        hasher.update(entries_bytes);
        hasher.update(hash_table_bytes);
        *hasher.finalize().as_bytes()
    }
}

/// Fixed 64-byte per-mip metadata record inside a `.pgtx` archive (exact 1 cache line).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PgtxEntry {
    pub archive_id: u64,
    pub entry_hash: u64,
    /// Absolute byte offset of payload within the `.pgtx` file (64-byte aligned).
    pub payload_offset: u64,
    /// Stored byte length in the `.pgtx` file.
    pub compressed_size: u32,
    /// Uncompressed PC layout byte length.
    pub uncompressed_size: u32,
    /// Numeric `DXGI_FORMAT` discriminant.
    pub dxgi_format: u32,
    /// Mip width in texels.
    pub width: u32,
    /// Mip height in texels.
    pub height: u32,
    /// PC linear row pitch in bytes.
    pub row_pitch: u32,
    /// PC linear slice pitch in bytes (`row_pitch * row_count`).
    pub slice_pitch: u32,
    /// Number of element rows (block rows for BCn, pixel rows for uncompressed).
    pub row_count: u32,
    /// Mip level index (`0` = largest mip).
    pub mip_level: u16,
    /// Array slice index (`0` for non-array 2D/3D).
    pub array_slice: u16,
    /// Depth slices for 3D textures (`1` for 1D/2D).
    pub depth: u16,
    /// Compression codec discriminant ([`PgtxCodec`]).
    pub codec: u8,
    /// Linear layout discriminant ([`PgtxLayoutKind`]).
    pub layout_kind: u8,
}

/// Byte size of serialized [`PgtxEntry`].
pub const PGTX_ENTRY_SIZE: usize = 64;

const _: () = assert!(size_of::<PgtxEntry>() == PGTX_ENTRY_SIZE);

impl PgtxEntry {
    /// Returns this entry's lookup key.
    #[must_use]
    pub const fn key(&self) -> PgtxKey {
        PgtxKey {
            archive_id: self.archive_id,
            entry_hash: self.entry_hash,
            mip_level: self.mip_level,
            array_slice: self.array_slice,
        }
    }

    /// Parses the stored codec discriminant.
    pub fn codec_kind(&self) -> Result<PgtxCodec> {
        PgtxCodec::from_u8(self.codec)
    }

    /// Parses the stored layout discriminant.
    pub fn layout_kind_enum(&self) -> Result<PgtxLayoutKind> {
        PgtxLayoutKind::from_u8(self.layout_kind)
    }

    /// Serializes this entry into an exact 64-byte little-endian array.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGTX_ENTRY_SIZE] {
        let mut out = [0u8; PGTX_ENTRY_SIZE];
        out[0..8].copy_from_slice(&self.archive_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.entry_hash.to_le_bytes());
        out[16..24].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.compressed_size.to_le_bytes());
        out[28..32].copy_from_slice(&self.uncompressed_size.to_le_bytes());
        out[32..36].copy_from_slice(&self.dxgi_format.to_le_bytes());
        out[36..40].copy_from_slice(&self.width.to_le_bytes());
        out[40..44].copy_from_slice(&self.height.to_le_bytes());
        out[44..48].copy_from_slice(&self.row_pitch.to_le_bytes());
        out[48..52].copy_from_slice(&self.slice_pitch.to_le_bytes());
        out[52..56].copy_from_slice(&self.row_count.to_le_bytes());
        out[56..58].copy_from_slice(&self.mip_level.to_le_bytes());
        out[58..60].copy_from_slice(&self.array_slice.to_le_bytes());
        out[60..62].copy_from_slice(&self.depth.to_le_bytes());
        out[62] = self.codec;
        out[63] = self.layout_kind;
        out
    }

    /// Parses a 64-byte little-endian slice into a [`PgtxEntry`].
    #[must_use]
    pub fn from_bytes(raw: &[u8; PGTX_ENTRY_SIZE]) -> Self {
        Self {
            archive_id: u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")),
            entry_hash: u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes")),
            payload_offset: u64::from_le_bytes(raw[16..24].try_into().expect("8 bytes")),
            compressed_size: u32::from_le_bytes(raw[24..28].try_into().expect("4 bytes")),
            uncompressed_size: u32::from_le_bytes(raw[28..32].try_into().expect("4 bytes")),
            dxgi_format: u32::from_le_bytes(raw[32..36].try_into().expect("4 bytes")),
            width: u32::from_le_bytes(raw[36..40].try_into().expect("4 bytes")),
            height: u32::from_le_bytes(raw[40..44].try_into().expect("4 bytes")),
            row_pitch: u32::from_le_bytes(raw[44..48].try_into().expect("4 bytes")),
            slice_pitch: u32::from_le_bytes(raw[48..52].try_into().expect("4 bytes")),
            row_count: u32::from_le_bytes(raw[52..56].try_into().expect("4 bytes")),
            mip_level: u16::from_le_bytes(raw[56..58].try_into().expect("2 bytes")),
            array_slice: u16::from_le_bytes(raw[58..60].try_into().expect("2 bytes")),
            depth: u16::from_le_bytes(raw[60..62].try_into().expect("2 bytes")),
            codec: raw[62],
            layout_kind: raw[63],
        }
    }
}

/// Computed PC linear row-major footprint for a single texture mip level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcMipLayout {
    pub dxgi_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u16,
    pub block_edge: u32,
    pub element_bytes: u32,
    pub unpadded_row_bytes: u32,
    pub row_pitch: u32,
    pub row_count: u32,
    pub slice_pitch: u32,
    pub total_bytes: u32,
    pub layout_kind: PgtxLayoutKind,
}

/// Computes the exact PC linear memory geometry for one mip level of `dxgi_format`.
pub fn compute_pc_mip_layout(
    dxgi_format: u32,
    width: u32,
    height: u32,
    depth: u16,
    align_row_pitch_256: bool,
) -> Result<PcMipLayout> {
    if width == 0 || height == 0 || depth == 0 {
        return Err(HyperionError::InvalidTextureInput {
            reason: format!("zero dimension: {width}x{height}x{depth}"),
        });
    }
    let fmt =
        texture::format(dxgi_format).ok_or(HyperionError::UnsupportedDxgiFormat { dxgi_format })?;
    let elem_w = width.div_ceil(fmt.block);
    let elem_h = height.div_ceil(fmt.block);
    let unpadded_row_bytes =
        elem_w
            .checked_mul(fmt.bytes)
            .ok_or_else(|| HyperionError::InvalidTextureInput {
                reason: "row byte length overflow".into(),
            })?;
    let row_pitch = if align_row_pitch_256 {
        unpadded_row_bytes
            .checked_next_multiple_of(D3D12_ROW_PITCH_ALIGN)
            .ok_or_else(|| HyperionError::InvalidTextureInput {
                reason: "aligned row pitch overflow".into(),
            })?
    } else {
        unpadded_row_bytes
    };
    let slice_pitch =
        row_pitch
            .checked_mul(elem_h)
            .ok_or_else(|| HyperionError::InvalidTextureInput {
                reason: "slice pitch overflow".into(),
            })?;
    let total_bytes = slice_pitch.checked_mul(u32::from(depth)).ok_or_else(|| {
        HyperionError::InvalidTextureInput {
            reason: "total mip size overflow".into(),
        }
    })?;
    Ok(PcMipLayout {
        dxgi_format,
        width,
        height,
        depth,
        block_edge: fmt.block,
        element_bytes: fmt.bytes,
        unpadded_row_bytes,
        row_pitch,
        row_count: elem_h,
        slice_pitch,
        total_bytes,
        layout_kind: if align_row_pitch_256 {
            PgtxLayoutKind::PcLinearRowMajor
        } else {
            PgtxLayoutKind::PcLinearTight
        },
    })
}

/// Rounds `value` up to the next multiple of [`PGTX_ALIGN`] (`64` bytes).
#[must_use]
pub const fn align_up_64(value: u64) -> u64 {
    let rem = value % PGTX_ALIGN;
    if rem == 0 {
        value
    } else {
        value + (PGTX_ALIGN - rem)
    }
}

/// Builds an O(1) open-addressing hash table (`load <= 0.5`) indexing `entries`.
///
/// Rejects duplicate keys with [`HyperionError::DuplicateEntryKey`].
pub fn build_hash_table(entries: &[PgtxEntry]) -> Result<Vec<u32>> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    let min_buckets = entries
        .len()
        .checked_mul(2)
        .ok_or(HyperionError::CorruptLayout {
            path: std::path::PathBuf::new(),
            reason: "entry count overflow",
        })?
        .next_power_of_two()
        .max(8);
    let mask = min_buckets - 1;
    let mut table = vec![EMPTY_BUCKET; min_buckets];

    for (idx, entry) in entries.iter().enumerate() {
        let key = entry.key();
        let mut slot = (key.hash64() as usize) & mask;
        loop {
            let existing = table[slot];
            if existing == EMPTY_BUCKET {
                table[slot] = idx as u32;
                break;
            }
            if entries[existing as usize].key() == key {
                return Err(HyperionError::DuplicateEntryKey {
                    archive_id: key.archive_id,
                    entry_hash: key.entry_hash,
                    mip_level: key.mip_level,
                    array_slice: key.array_slice,
                });
            }
            slot = (slot + 1) & mask;
        }
    }
    Ok(table)
}

/// Performs an O(1) open-addressing hash probe for `key`.
#[must_use]
pub fn lookup_hash_table<'a>(
    entries: &'a [PgtxEntry],
    buckets: &[u32],
    key: PgtxKey,
) -> Option<&'a PgtxEntry> {
    if entries.is_empty() || buckets.is_empty() || !buckets.len().is_power_of_two() {
        return None;
    }
    let mask = buckets.len() - 1;
    let mut slot = (key.hash64() as usize) & mask;
    for _ in 0..buckets.len() {
        let entry_idx = buckets[slot];
        if entry_idx == EMPTY_BUCKET {
            return None;
        }
        let entry = entries.get(entry_idx as usize)?;
        if entry.key() == key {
            return Some(entry);
        }
        slot = (slot + 1) & mask;
    }
    None
}

/// Repacks linear texture rows from `src_row_pitch` to `dst_row_pitch`, zero-padding any row tail.
pub fn repack_linear_rows(
    src: &[u8],
    src_row_pitch: usize,
    dst_row_pitch: usize,
    unpadded_row_bytes: usize,
    row_count: usize,
    depth: usize,
) -> Result<Vec<u8>> {
    if src_row_pitch < unpadded_row_bytes || dst_row_pitch < unpadded_row_bytes {
        return Err(HyperionError::InvalidTextureInput {
            reason: format!(
                "row pitch smaller than active row ({unpadded_row_bytes} B): src={src_row_pitch}, dst={dst_row_pitch}"
            ),
        });
    }
    let total_rows =
        row_count
            .checked_mul(depth)
            .ok_or_else(|| HyperionError::InvalidTextureInput {
                reason: "row_count * depth overflow".into(),
            })?;
    let required_src = if total_rows == 0 {
        0
    } else {
        (total_rows - 1)
            .checked_mul(src_row_pitch)
            .and_then(|v| v.checked_add(unpadded_row_bytes))
            .ok_or_else(|| HyperionError::InvalidTextureInput {
                reason: "source byte span overflow".into(),
            })?
    };
    if src.len() < required_src {
        return Err(HyperionError::InvalidTextureInput {
            reason: format!(
                "linear source buffer too small: need at least {required_src} B, got {} B",
                src.len()
            ),
        });
    }
    let total_dst = total_rows.checked_mul(dst_row_pitch).ok_or_else(|| {
        HyperionError::InvalidTextureInput {
            reason: "destination byte span overflow".into(),
        }
    })?;
    let mut dst = vec![0u8; total_dst];
    if src_row_pitch == dst_row_pitch && src.len() >= total_dst {
        dst.copy_from_slice(&src[..total_dst]);
        return Ok(dst);
    }
    for row in 0..total_rows {
        let src_off = row * src_row_pitch;
        let dst_off = row * dst_row_pitch;
        dst[dst_off..dst_off + unpadded_row_bytes]
            .copy_from_slice(&src[src_off..src_off + unpadded_row_bytes]);
    }
    Ok(dst)
}

/// Compresses `plain` into an RFC 1950 zlib stream using SIMD-accelerated `zlib-rs`
/// at the default compression level.
pub fn compress_zlib(plain: &[u8]) -> Result<Vec<u8>> {
    compress_zlib_level(plain, CompressionLevel::Default)
}

/// Compresses `plain` into an RFC 1950 zlib stream at the requested [`CompressionLevel`].
pub fn compress_zlib_level(plain: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
    let bound = zlib_rs::compress_bound(plain.len()).max(64);
    let mut buf = vec![0u8; bound];
    let (compressed, rc) = zlib_rs::compress_slice(
        &mut buf,
        plain,
        zlib_rs::DeflateConfig::new(level.zlib_level()),
    );
    if rc != zlib_rs::ReturnCode::Ok {
        return Err(HyperionError::Zlib {
            reason: "compress_slice failed",
        });
    }
    let len = compressed.len();
    buf.truncate(len);
    Ok(buf)
}

/// Single-shot whole-buffer RFC 1950 zlib inflate into an exact `expected_len` output
/// slice via `zlib_rs::decompress_slice` (eliminates streaming `Inflate` state overhead).
pub fn decompress_zlib_into(compressed: &[u8], out: &mut [u8]) -> Result<()> {
    let expected_len = out.len();
    let (decoded, rc) =
        zlib_rs::decompress_slice(out, compressed, zlib_rs::InflateConfig { window_bits: 15 });
    if rc != zlib_rs::ReturnCode::Ok {
        return Err(HyperionError::Zlib {
            reason: match rc {
                zlib_rs::ReturnCode::BufError => "truncated zlib stream or output buffer exhausted",
                zlib_rs::ReturnCode::DataError => "corrupt zlib stream",
                _ => "zlib single-shot decompress_slice failed",
            },
        });
    }
    if decoded.len() != expected_len {
        return Err(HyperionError::Zlib {
            reason: "decompressed length mismatch",
        });
    }
    Ok(())
}

/// Inflates an RFC 1950 zlib stream into an exact `expected_len` output buffer
/// using single-shot `zlib_rs::decompress_slice`.
pub fn decompress_zlib_exact(compressed: &[u8], expected_len: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; expected_len];
    decompress_zlib_into(compressed, &mut out)?;
    Ok(out)
}

/// Inflates one RFC 1950 zlib stream from the start of `compressed` (which may be
/// followed by additional concatenated streams), returning `(decompressed_bytes, bytes_consumed)`.
pub fn decompress_zlib_stream_one(
    compressed: &[u8],
    max_output_len: usize,
) -> Result<(Vec<u8>, usize)> {
    let mut inflater = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::with_capacity(max_output_len.min(64 << 10));
    let mut scratch = [0u8; 16 << 10];
    let mut src_cursor = 0usize;

    loop {
        let before_out = inflater.total_out() as usize;
        let remain_cap = max_output_len.saturating_sub(out.len());
        let target_len = if remain_cap == 0 {
            1
        } else {
            remain_cap.min(scratch.len())
        };
        let status = inflater
            .decompress(
                &compressed[src_cursor..],
                &mut scratch[..target_len],
                zlib_rs::InflateFlush::NoFlush,
            )
            .map_err(|_| HyperionError::Zlib {
                reason: "corrupt zlib stream",
            })?;
        let next_in = inflater.total_in() as usize;
        let next_out = inflater.total_out() as usize;
        let produced = next_out.saturating_sub(before_out);
        if out.len().saturating_add(produced) > max_output_len {
            return Err(HyperionError::Zlib {
                reason: "decompressed stream exceeded expected length",
            });
        }
        out.extend_from_slice(&scratch[..produced]);
        match status {
            zlib_rs::Status::StreamEnd => return Ok((out, next_in)),
            zlib_rs::Status::Ok => {
                if next_in == src_cursor && produced == 0 {
                    return Err(HyperionError::Zlib {
                        reason: "truncated zlib stream or output buffer exhausted",
                    });
                }
                src_cursor = next_in;
            }
            zlib_rs::Status::BufError => {
                return Err(HyperionError::Zlib {
                    reason: "zlib buffer error",
                });
            }
        }
    }
}

/// Inflates ONLY the first `dst.len()` bytes of an RFC 1950 zlib stream (used to
/// extract compact BVH4 header words without decompressing megabytes of console BVH bodies).
pub fn decompress_zlib_prefix(compressed: &[u8], dst: &mut [u8]) -> Result<usize> {
    if dst.is_empty() {
        return Ok(0);
    }
    let mut inflater = zlib_rs::Inflate::new(true, 15);
    let mut src_cursor = 0usize;
    let mut dst_cursor = 0usize;
    while dst_cursor < dst.len() {
        let status = inflater
            .decompress(
                &compressed[src_cursor..],
                &mut dst[dst_cursor..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .map_err(|_| HyperionError::Zlib {
                reason: "corrupt zlib prefix stream",
            })?;
        let next_in = inflater.total_in() as usize;
        let next_out = inflater.total_out() as usize;
        if next_out > dst.len() {
            return Err(HyperionError::Zlib {
                reason: "zlib prefix overrun",
            });
        }
        dst_cursor = next_out;
        match status {
            zlib_rs::Status::StreamEnd => return Ok(dst_cursor),
            zlib_rs::Status::Ok => {
                if dst_cursor == dst.len() {
                    return Ok(dst_cursor);
                }
                if next_in == src_cursor {
                    return Err(HyperionError::Zlib {
                        reason: "truncated zlib prefix stream",
                    });
                }
                src_cursor = next_in;
            }
            zlib_rs::Status::BufError => {
                if dst_cursor == dst.len() {
                    return Ok(dst_cursor);
                }
                return Err(HyperionError::Zlib {
                    reason: "zlib prefix buffer error",
                });
            }
        }
    }
    Ok(dst_cursor)
}
