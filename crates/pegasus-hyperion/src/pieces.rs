//! Clean-room `.pgpc` (`PGPC0001`) 64-byte-aligned DirectStorage geometry piece
//! archive format, verified O(1) multi-pack store, streaming baker, and BLAKE3 verifier.
//!
//! # Zero-Bake Default Invariant
//! When `cache/hyperion/pieces/` is absent or contains zero `.pgpc` packs,
//! [`PiecePackStore::open_optional`] returns an empty store in `0 ms` with zero
//! heap allocations so stock geometry streaming runs untouched.
//!
//! # Binary Layout (all little-endian, 64-byte aligned sections & payloads)
//! 1. [`PgpcHeader`] — exact `128` bytes (`0x00..0x80`, 2× 64 B cache lines):
//!    magic `PGPC0001`, version `1`, feature/codec flags, entry count, section
//!    offsets, total file size, 32-byte `source_digest`, and 32-byte `header_blake3`
//!    covering bytes `0..96` of the header concatenated with the full entry table.
//! 2. Entry table — `entry_count` sorted [`PgpcEntry`] records (`64` bytes each),
//!    ordered canonically by `(content_hash, raw_size, bind_flags)`.
//! 3. Payload region — starts at `align_up_64(index_offset + entry_count * 64)`.
//!    Every piece payload starts on a 64-byte boundary (`payload_offset % 64 == 0`)
//!    for zero-copy NVMe-to-VRAM `DSTORAGE_REQUEST_DESTINATION_BUFFER` submission.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ds_codec::{DsCodecInstance, DsCodecModule};
use crate::error::{HyperionError, Result};
use crate::format::{CompressionLevel, PgtxCodec, align_up_64, archive_id_from_name};
use crate::lz4_hc4::{Lz4Hc4Level, compress_hc4_level, decompress_block};
use crate::manifest::replace_file_atomic;
use crate::rpf9::{
    DecodedRpf9Resource, RETAIL_EXE_FILENAME, RPF9_HEADER_SIZE, RetailPeKeyStore, Rpf9Archive,
    Rpf9Header, discover_rpf9_archives,
};

/// 8-byte ASCII magic identifying a PegasusVI Hyperion `.pgpc` v1 geometry piece pack.
pub const PGPC_MAGIC: [u8; 8] = *b"PGPC0001";

/// Binary format version encoded in [`PgpcHeader::version`].
pub const PGPC_VERSION: u32 = 1;

/// Alignment in bytes for header, payload region, and every piece payload (DirectStorage DMA).
pub const PGPC_ALIGN: u64 = 64;

/// Exact serialized byte size of [`PgpcHeader`] (`128` bytes = 2× 64 B alignment).
pub const PGPC_HEADER_SIZE: usize = 128;

/// Number of header prefix bytes hashed by [`PgpcHeader::header_blake3`].
pub const PGPC_HEADER_HASHED_PREFIX: usize = 96;

/// Exact serialized byte size of [`PgpcEntry`] (`64` bytes = 1 cache line).
pub const PGPC_ENTRY_SIZE: usize = 64;

/// Header flag: every section and piece payload offset is 64-byte aligned.
pub const FLAG_DS_ALIGNED_64B: u32 = 1 << 0;
/// Header flag: pack contains at least one `Zstd`-compressed piece payload.
pub const FLAG_HAS_ZSTD: u32 = 1 << 1;
/// Header flag: pack contains at least one `GDeflate`-compressed piece payload.
pub const FLAG_HAS_GDEFLATE: u32 = 1 << 2;
/// Header flag: pack contains at least one `Raw` uncompressed piece payload.
pub const FLAG_HAS_RAW: u32 = 1 << 3;

/// Default raw static geometry corpus baseline (`~8.4 GiB`) used when estimating
/// opt-in disk footprint in the Launcher before any runtime geometry corpus is captured.
pub const DEFAULT_GEOMETRY_CORPUS_RAW_BYTES: u64 = 9_019_431_321; // ~8.40 GiB

/// Default estimated static piece entry count corresponding to [`DEFAULT_GEOMETRY_CORPUS_RAW_BYTES`].
pub const DEFAULT_GEOMETRY_CORPUS_ENTRY_COUNT: u64 = 24_576;

static PGPC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Compression codec stored per [`PgpcEntry`] in a `.pgpc` geometry pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum PgpcCodec {
    /// Raw uncompressed static geometry bytes (zero decode cost, universal compatibility).
    #[default]
    Raw = 0,
    /// DirectStorage `1.4.0` Zstd compressed geometry stream.
    Zstd = 1,
    /// DirectStorage GDeflate GPU-decompressible geometry stream.
    GDeflate = 2,
}

impl PgpcCodec {
    /// Decodes a raw byte discriminant from a binary [`PgpcEntry`].
    pub fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Zstd),
            2 => Ok(Self::GDeflate),
            other => Err(HyperionError::UnsupportedCodec { tag: other }),
        }
    }

    /// Canonical lowercase CLI/JSON identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Zstd => "zstd",
            Self::GDeflate => "gdeflate",
        }
    }

    /// Parses a CLI/JSON codec name case-insensitively.
    pub fn parse_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "raw" | "uncompressed" | "none" => Some(Self::Raw),
            "zstd" | "zstandard" => Some(Self::Zstd),
            "gdeflate" => Some(Self::GDeflate),
            _ => None,
        }
    }

    /// Converts to the corresponding [`PgtxCodec`] for `DsCodecModule::create_codec`.
    #[must_use]
    pub const fn as_ds_codec(self) -> Option<PgtxCodec> {
        match self {
            Self::Raw => None,
            Self::Zstd => Some(PgtxCodec::Zstd),
            Self::GDeflate => Some(PgtxCodec::GDeflate),
        }
    }

    /// Maps a texture-pack [`PgtxCodec`] preference to the best matching [`PgpcCodec`].
    #[must_use]
    pub const fn from_pgtx_preference(codec: PgtxCodec) -> Self {
        match codec {
            PgtxCodec::Zstd => Self::Zstd,
            PgtxCodec::GDeflate => Self::GDeflate,
            PgtxCodec::Uncompressed | PgtxCodec::Zlib => Self::Raw,
        }
    }

    /// Header flag bit corresponding to this codec.
    #[must_use]
    pub const fn header_flag(self) -> u32 {
        match self {
            Self::Raw => FLAG_HAS_RAW,
            Self::Zstd => FLAG_HAS_ZSTD,
            Self::GDeflate => FLAG_HAS_GDEFLATE,
        }
    }

    /// Conservative compressed-to-raw output percentage for geometry buffers.
    #[must_use]
    pub const fn estimated_ratio_pct(self) -> u64 {
        match self {
            Self::Raw => 102,     // Raw bytes + 64 B alignment & 64 B index overhead
            Self::GDeflate => 62, // Typical vertex/index/meshlet GDeflate compression
            Self::Zstd => 54,     // Typical vertex/index/meshlet Zstd compression
        }
    }
}

/// Deterministic lookup identity matching `pegasus_gpu::pieces::sample_piece_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PgpcKey {
    pub content_hash: u64,
    pub raw_size: u32,
    pub bind_flags: u16,
}

impl PgpcKey {
    /// Constructs an explicit key from `(content_hash, raw_size, bind_flags)`.
    #[must_use]
    pub const fn new(content_hash: u64, raw_size: u32, bind_flags: u16) -> Self {
        Self {
            content_hash,
            raw_size,
            bind_flags,
        }
    }

    /// Computes the deterministic key for an in-memory geometry slice `data` and `bind_flags`.
    pub fn from_bytes(data: &[u8], bind_flags: u16) -> Result<Self> {
        let raw_size = u32::try_from(data.len()).map_err(|_| HyperionError::InvalidPieceInput {
            reason: format!("piece length {} exceeds u32::MAX", data.len()),
        })?;
        Ok(Self {
            content_hash: compute_piece_content_hash(data, bind_flags),
            raw_size,
            bind_flags,
        })
    }
}

/// Computes the exact sampled 64-bit BLAKE3 content hash matching
/// `pegasus_gpu::pieces::sample_piece_hash`:
/// hashes `(len as u64, bind_flags)` plus up to 256 bytes each from head (`0`),
/// middle (`(len / 2).saturating_sub(128)` when `len > 512`), and tail (`len - 256`),
/// each prefixed with its 64-bit little-endian byte offset.
#[must_use]
pub fn compute_piece_content_hash(data: &[u8], bind_flags: u16) -> u64 {
    let bytes = data.len();
    let mut hasher = blake3::Hasher::new();
    hasher.update(&(bytes as u64).to_le_bytes());
    hasher.update(&bind_flags.to_le_bytes());
    if bytes > 0 {
        let mut sample_at = |offset: usize, len: usize| {
            let take = len.min(256).min(bytes.saturating_sub(offset));
            if take == 0 {
                return;
            }
            hasher.update(&(offset as u64).to_le_bytes());
            hasher.update(&data[offset..offset + take]);
        };
        if bytes <= 256 {
            sample_at(0, bytes);
        } else {
            sample_at(0, 256);
            if bytes > 512 {
                sample_at((bytes / 2).saturating_sub(128), 256);
            }
            sample_at(bytes - 256, 256);
        }
    }
    let out = hasher.finalize();
    let b = out.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// Fixed 128-byte `.pgpc` binary file header (`64 B`-aligned, 2 cache lines).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PgpcHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub entry_count: u32,
    pub reserved: u32,
    pub index_offset: u64,
    pub payload_offset: u64,
    pub total_file_size: u64,
    pub reserved_tail: [u8; 16],
    pub source_digest: [u8; 32],
    pub header_blake3: [u8; 32],
}

const _: () = {
    assert!(size_of::<PgpcHeader>() == PGPC_HEADER_SIZE);
    assert!(PGPC_HEADER_SIZE.is_multiple_of(PGPC_ALIGN as usize));
    assert!(std::mem::offset_of!(PgpcHeader, magic) == 0);
    assert!(std::mem::offset_of!(PgpcHeader, version) == 8);
    assert!(std::mem::offset_of!(PgpcHeader, flags) == 12);
    assert!(std::mem::offset_of!(PgpcHeader, entry_count) == 16);
    assert!(std::mem::offset_of!(PgpcHeader, reserved) == 20);
    assert!(std::mem::offset_of!(PgpcHeader, index_offset) == 24);
    assert!(std::mem::offset_of!(PgpcHeader, payload_offset) == 32);
    assert!(std::mem::offset_of!(PgpcHeader, total_file_size) == 40);
    assert!(std::mem::offset_of!(PgpcHeader, reserved_tail) == 48);
    assert!(std::mem::offset_of!(PgpcHeader, source_digest) == 64);
    assert!(std::mem::offset_of!(PgpcHeader, header_blake3) == 96);
};

impl PgpcHeader {
    /// Serializes this header into an exact 128-byte little-endian array.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGPC_HEADER_SIZE] {
        let mut out = [0u8; PGPC_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.entry_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.reserved.to_le_bytes());
        out[24..32].copy_from_slice(&self.index_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.total_file_size.to_le_bytes());
        out[48..64].copy_from_slice(&self.reserved_tail);
        out[64..96].copy_from_slice(&self.source_digest);
        out[96..128].copy_from_slice(&self.header_blake3);
        out
    }

    /// Parses a 128-byte little-endian slice into a [`PgpcHeader`].
    #[must_use]
    pub fn from_bytes(raw: &[u8; PGPC_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        let mut reserved_tail = [0u8; 16];
        reserved_tail.copy_from_slice(&raw[48..64]);
        let mut source_digest = [0u8; 32];
        source_digest.copy_from_slice(&raw[64..96]);
        let mut header_blake3 = [0u8; 32];
        header_blake3.copy_from_slice(&raw[96..128]);
        Self {
            magic,
            version: u32::from_le_bytes(raw[8..12].try_into().expect("4 bytes")),
            flags: u32::from_le_bytes(raw[12..16].try_into().expect("4 bytes")),
            entry_count: u32::from_le_bytes(raw[16..20].try_into().expect("4 bytes")),
            reserved: u32::from_le_bytes(raw[20..24].try_into().expect("4 bytes")),
            index_offset: u64::from_le_bytes(raw[24..32].try_into().expect("8 bytes")),
            payload_offset: u64::from_le_bytes(raw[32..40].try_into().expect("8 bytes")),
            total_file_size: u64::from_le_bytes(raw[40..48].try_into().expect("8 bytes")),
            reserved_tail,
            source_digest,
            header_blake3,
        }
    }

    /// Computes the canonical BLAKE3 digest over the 96-byte header prefix and
    /// serialized entry index table bytes.
    #[must_use]
    pub fn compute_index_digest(&self, entries_bytes: &[u8]) -> [u8; 32] {
        let raw = self.to_bytes();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&raw[..PGPC_HEADER_HASHED_PREFIX]);
        hasher.update(entries_bytes);
        *hasher.finalize().as_bytes()
    }
}

/// Fixed 64-byte per-piece metadata record inside a `.pgpc` archive (1 cache line).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PgpcEntry {
    /// Deterministic sampled content hash matching `pieces::sample_piece_hash`.
    pub content_hash: u64,
    /// Absolute byte offset of payload inside the `.pgpc` file (64-byte aligned).
    pub payload_offset: u64,
    /// Uncompressed static geometry buffer byte size.
    pub raw_size: u32,
    /// Stored byte length in the `.pgpc` file.
    pub stored_size: u32,
    /// Title `rage_gpu_buffer` bind flags.
    pub bind_flags: u16,
    /// Compression codec discriminant ([`PgpcCodec`]).
    pub codec: u8,
    /// Entry-level flags (reserved, `0`).
    pub flags: u8,
    /// Reserved padding (`0`).
    pub reserved: u32,
    /// Full cryptographic BLAKE3-256 digest of the uncompressed piece bytes.
    pub blake3_32: [u8; 32],
}

const _: () = {
    assert!(size_of::<PgpcEntry>() == PGPC_ENTRY_SIZE);
    assert!(std::mem::offset_of!(PgpcEntry, content_hash) == 0);
    assert!(std::mem::offset_of!(PgpcEntry, payload_offset) == 8);
    assert!(std::mem::offset_of!(PgpcEntry, raw_size) == 16);
    assert!(std::mem::offset_of!(PgpcEntry, stored_size) == 20);
    assert!(std::mem::offset_of!(PgpcEntry, bind_flags) == 24);
    assert!(std::mem::offset_of!(PgpcEntry, codec) == 26);
    assert!(std::mem::offset_of!(PgpcEntry, flags) == 27);
    assert!(std::mem::offset_of!(PgpcEntry, reserved) == 28);
    assert!(std::mem::offset_of!(PgpcEntry, blake3_32) == 32);
};

impl PgpcEntry {
    /// Returns this entry's [`PgpcKey`].
    #[must_use]
    pub const fn key(&self) -> PgpcKey {
        PgpcKey {
            content_hash: self.content_hash,
            raw_size: self.raw_size,
            bind_flags: self.bind_flags,
        }
    }

    /// Parses the stored codec discriminant.
    pub fn codec_kind(&self) -> Result<PgpcCodec> {
        PgpcCodec::from_u8(self.codec)
    }

    /// Serializes this entry into an exact 64-byte little-endian array.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGPC_ENTRY_SIZE] {
        let mut out = [0u8; PGPC_ENTRY_SIZE];
        out[0..8].copy_from_slice(&self.content_hash.to_le_bytes());
        out[8..16].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[16..20].copy_from_slice(&self.raw_size.to_le_bytes());
        out[20..24].copy_from_slice(&self.stored_size.to_le_bytes());
        out[24..26].copy_from_slice(&self.bind_flags.to_le_bytes());
        out[26] = self.codec;
        out[27] = self.flags;
        out[28..32].copy_from_slice(&self.reserved.to_le_bytes());
        out[32..64].copy_from_slice(&self.blake3_32);
        out
    }

    /// Parses a 64-byte little-endian slice into a [`PgpcEntry`].
    #[must_use]
    pub fn from_bytes(raw: &[u8; PGPC_ENTRY_SIZE]) -> Self {
        let mut blake3_32 = [0u8; 32];
        blake3_32.copy_from_slice(&raw[32..64]);
        Self {
            content_hash: u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")),
            payload_offset: u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes")),
            raw_size: u32::from_le_bytes(raw[16..20].try_into().expect("4 bytes")),
            stored_size: u32::from_le_bytes(raw[20..24].try_into().expect("4 bytes")),
            bind_flags: u16::from_le_bytes(raw[24..26].try_into().expect("2 bytes")),
            codec: raw[26],
            flags: raw[27],
            reserved: u32::from_le_bytes(raw[28..32].try_into().expect("4 bytes")),
            blake3_32,
        }
    }
}

/// One static geometry piece input fed into [`bake_piece_pack`].
#[derive(Debug, Clone)]
pub struct PieceBakeInput {
    pub content_hash: u64,
    pub bind_flags: u16,
    pub data: Vec<u8>,
}

impl PieceBakeInput {
    /// Constructs a piece input and computes its canonical [`compute_piece_content_hash`].
    #[must_use]
    pub fn new(bind_flags: u16, data: Vec<u8>) -> Self {
        let content_hash = compute_piece_content_hash(&data, bind_flags);
        Self {
            content_hash,
            bind_flags,
            data,
        }
    }

    /// Constructs a piece input with an explicit `content_hash` (e.g. for collision tests).
    #[must_use]
    pub fn with_explicit_hash(content_hash: u64, bind_flags: u16, data: Vec<u8>) -> Self {
        Self {
            content_hash,
            bind_flags,
            data,
        }
    }
}

/// Exact/estimated disk footprint report for `.pgpc` geometry pack baking (used by CLI & Launcher).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PieceBakeEstimate {
    pub codec: PgpcCodec,
    pub entry_count: u64,
    pub raw_bytes: u64,
    pub estimated_pack_bytes: u64,
    pub existing_pack_count: usize,
    pub existing_pack_bytes: u64,
    pub additional_bytes_needed: u64,
    pub is_exact_input_estimate: bool,
}

/// Fast metadata summary of staged geometry capture files (`.bin` / `.pgpc`) inside a
/// captures directory (`<pieces_dir>/captures`) without reading or decompressing payloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PieceCaptureStagingSummary {
    pub file_count: usize,
    pub total_bytes: u64,
}

/// Scans `captures_dir` non-recursively for regular staged `.bin` and `.pgpc` geometry capture files.
/// Returns zeroes immediately when `captures_dir` does not exist or is unreadable.
#[must_use]
pub fn scan_staged_capture_dir(captures_dir: &Path) -> PieceCaptureStagingSummary {
    visit_captures(captures_dir, |_| {})
}

fn visit_captures(captures_dir: &Path, mut visit: impl FnMut(&Path)) -> PieceCaptureStagingSummary {
    let Ok(dir_meta) = fs::symlink_metadata(captures_dir) else {
        return PieceCaptureStagingSummary::default();
    };
    if dir_meta.file_type().is_symlink() || !dir_meta.is_dir() {
        return PieceCaptureStagingSummary::default();
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (dir_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return PieceCaptureStagingSummary::default();
        }
    }

    let Ok(entries) = fs::read_dir(captures_dir) else {
        return PieceCaptureStagingSummary::default();
    };
    let mut summary = PieceCaptureStagingSummary::default();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
            if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                continue;
            }
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        if matches!(ext.as_deref(), Some("bin" | "pgpc")) && meta.len() > 0 {
            visit(&path);
            summary.file_count = summary.file_count.saturating_add(1);
            summary.total_bytes = summary.total_bytes.saturating_add(meta.len());
        }
    }
    summary
}

impl PieceBakeEstimate {
    /// Computes an exact worst-case / expected pack byte footprint from concrete `inputs`.
    #[must_use]
    pub fn from_inputs(inputs: &[PieceBakeInput], codec: PgpcCodec) -> Self {
        let mut raw_bytes = 0u64;
        let mut payload_est = 0u64;
        let ratio = codec.estimated_ratio_pct();
        for item in inputs {
            let len = item.data.len() as u64;
            raw_bytes = raw_bytes.saturating_add(len);
            let item_stored = if codec == PgpcCodec::Raw {
                len
            } else {
                (u128::from(len) * u128::from(ratio)).div_ceil(100) as u64
            };
            payload_est = payload_est.saturating_add(align_up_64(item_stored));
        }
        let header_and_index =
            align_up_64(PGPC_HEADER_SIZE as u64 + (inputs.len() as u64) * (PGPC_ENTRY_SIZE as u64));
        let estimated_pack_bytes = align_up_64(header_and_index.saturating_add(payload_est));
        Self {
            codec,
            entry_count: inputs.len() as u64,
            raw_bytes,
            estimated_pack_bytes,
            existing_pack_count: 0,
            existing_pack_bytes: 0,
            additional_bytes_needed: estimated_pack_bytes,
            is_exact_input_estimate: true,
        }
    }

    /// Estimates output pack bytes for a known `(raw_bytes, entry_count)` corpus.
    #[must_use]
    pub fn from_corpus(raw_bytes: u64, entry_count: u64, codec: PgpcCodec) -> Self {
        let header_and_index = align_up_64(
            PGPC_HEADER_SIZE as u64 + entry_count.saturating_mul(PGPC_ENTRY_SIZE as u64),
        );
        let payload_est = if codec == PgpcCodec::Raw {
            raw_bytes.saturating_add(entry_count.saturating_mul(PGPC_ALIGN / 2))
        } else {
            let pct = codec.estimated_ratio_pct();
            ((u128::from(raw_bytes) * u128::from(pct)).div_ceil(100)) as u64
        };
        let estimated_pack_bytes = align_up_64(header_and_index.saturating_add(payload_est));
        Self {
            codec,
            entry_count,
            raw_bytes,
            estimated_pack_bytes,
            existing_pack_count: 0,
            existing_pack_bytes: 0,
            additional_bytes_needed: estimated_pack_bytes,
            is_exact_input_estimate: false,
        }
    }

    /// Returns a conservative Launcher disk estimate for optional `.pgpc` geometry acceleration,
    /// accounting for any already-baked packs inside `existing_dir`.
    #[must_use]
    pub fn for_launcher(codec: PgpcCodec, existing_dir: Option<&Path>) -> Self {
        let mut est = Self::from_corpus(
            DEFAULT_GEOMETRY_CORPUS_RAW_BYTES,
            DEFAULT_GEOMETRY_CORPUS_ENTRY_COUNT,
            codec,
        );
        if let Some(dir) = existing_dir
            && let Ok(store) = PiecePackStore::open_optional(dir)
        {
            est.existing_pack_count = store.pack_count();
            est.existing_pack_bytes = store.total_bytes();
            est.additional_bytes_needed = est
                .estimated_pack_bytes
                .saturating_sub(est.existing_pack_bytes);
        }
        est
    }

    /// Computes a Launcher disk estimate backed by REAL staged geometry capture inputs inside
    /// `captures_dir` (`<pieces_dir>/captures`) and already-baked packs inside `existing_dir`.
    ///
    /// When no capture files are staged yet (`staged.file_count == 0`), reports `0 B` additional
    /// required bytes so Zero-Bake users are never falsely blocked by a fictional disk check.
    #[must_use]
    pub fn for_launcher_staged(
        codec: PgpcCodec,
        existing_dir: Option<&Path>,
        captures_dir: Option<&Path>,
    ) -> Self {
        let store = existing_dir
            .and_then(|dir| PiecePackStore::open_optional(dir).ok())
            .unwrap_or_else(PiecePackStore::empty);
        let (staged, covered) = captures_dir
            .map(|dir| store.capture_coverage(dir))
            .unwrap_or_default();
        store.staged_estimate(codec, staged, covered)
    }
}

impl PiecePackStore {
    /// Count captures represented by the installed index. Payload verification
    /// remains a separate, explicit job.
    #[must_use]
    pub fn capture_coverage(&self, dir: &Path) -> (PieceCaptureStagingSummary, usize) {
        let mut covered = 0;
        let staged = visit_captures(dir, |path| {
            if self.is_empty() {
                return;
            }
            let matches = |key, digest| {
                self.lookup_key(key)
                    .is_some_and(|(_, entry)| entry.blake3_32 == digest)
            };
            let found = if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pgpc"))
            {
                PgpcPack::open(path).is_ok_and(|pack| {
                    !pack.entries().is_empty()
                        && pack
                            .entries()
                            .iter()
                            .all(|entry| matches(entry.key(), entry.blake3_32))
                })
            } else {
                let bind = parse_bind_flags_from_filename(path).unwrap_or(0);
                fs::read(path).is_ok_and(|data| {
                    PgpcKey::from_bytes(&data, bind)
                        .is_ok_and(|key| matches(key, *blake3::hash(&data).as_bytes()))
                })
            };
            covered += usize::from(found);
        });
        (staged, covered)
    }

    /// An atomic replacement needs room for the staged output while old packs
    /// are still present. Unrelated installed bytes cannot offset that cost.
    #[must_use]
    pub fn staged_estimate(
        &self,
        codec: PgpcCodec,
        staged: PieceCaptureStagingSummary,
        covered: usize,
    ) -> PieceBakeEstimate {
        let existing_pack_count = self.pack_count();
        let existing_pack_bytes = self.total_bytes();
        let existing_entries = self.total_entries();
        if staged.file_count == 0 {
            return PieceBakeEstimate {
                codec,
                entry_count: existing_entries,
                raw_bytes: existing_pack_bytes,
                estimated_pack_bytes: existing_pack_bytes,
                existing_pack_count,
                existing_pack_bytes,
                additional_bytes_needed: 0,
                is_exact_input_estimate: true,
            };
        }

        let mut est =
            PieceBakeEstimate::from_corpus(staged.total_bytes, staged.file_count as u64, codec);
        est.existing_pack_count = existing_pack_count;
        est.existing_pack_bytes = existing_pack_bytes;
        if covered == staged.file_count && self.corrupt_files().is_empty() {
            est.additional_bytes_needed = 0;
        }
        est.is_exact_input_estimate = true;
        est
    }
}

/// Summary returned by [`bake_piece_pack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PieceBakeReport {
    pub path: PathBuf,
    pub requested_codec: PgpcCodec,
    pub effective_codec: PgpcCodec,
    pub entry_count: u32,
    pub deduplicated_count: usize,
    pub raw_bytes: u64,
    pub file_bytes: u64,
}

/// Summary returned by [`verify_piece_pack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PieceVerifyReport {
    pub path: PathBuf,
    pub entry_count: u32,
    pub verified_entries: u32,
    pub skipped_gpu_only_entries: u32,
    pub file_bytes: u64,
    pub flags: u32,
}

/// A failed payload check must outlive subsequent index-only coverage scans.
pub const PIECES_VERIFICATION_FAILED: &str = ".pgpc-verification-failed";

/// Aggregate verification summary returned by [`verify_pieces_directory`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PiecesDirectoryVerifyReport {
    pub packs_total: usize,
    pub valid_packs: usize,
    pub corrupt_packs: usize,
    pub total_entries: u64,
    pub verified_entries: u64,
    pub total_bytes: u64,
    pub errors: Vec<String>,
}

impl PiecesDirectoryVerifyReport {
    /// A missing decoder leaves a pack unverified. An empty directory is healthy.
    #[must_use]
    pub const fn is_healthy(&self) -> bool {
        self.corrupt_packs == 0
            && self.valid_packs == self.packs_total
            && self.verified_entries == self.total_entries
            && self.errors.is_empty()
    }
}

/// Verified, immutable handle to one baked `.pgpc` geometry piece pack archive.
#[derive(Debug)]
pub struct PgpcPack {
    path: PathBuf,
    header: PgpcHeader,
    entries: Vec<PgpcEntry>,
    index_by_hash_size: HashMap<(u64, u32), usize>,
}

impl PgpcPack {
    /// Opens `path`, parses its header + index table, and strictly validates:
    /// - `PGPC0001` magic and version `1`,
    /// - exact file length against `header.total_file_size`,
    /// - 64-byte alignment of header, payload region, and every entry payload,
    /// - BLAKE3 header+index integrity digest,
    /// - valid codec tags, bounds, and absence of conflicting duplicate `(content_hash, raw_size)`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|source| HyperionError::Io {
            path: path.clone(),
            source,
        })?;
        let actual_size = file
            .metadata()
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?
            .len();

        if actual_size < PGPC_HEADER_SIZE as u64 {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: PGPC_HEADER_SIZE as u64,
                actual: actual_size,
            });
        }

        let mut hdr_buf = [0u8; PGPC_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        let header = PgpcHeader::from_bytes(&hdr_buf);

        if header.magic != PGPC_MAGIC {
            return Err(HyperionError::InvalidMagic { path });
        }
        if header.version != PGPC_VERSION {
            return Err(HyperionError::UnsupportedVersion {
                path,
                version: header.version,
            });
        }
        if header.total_file_size != actual_size {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: header.total_file_size,
                actual: actual_size,
            });
        }

        let entries_byte_len = u64::from(header.entry_count)
            .checked_mul(PGPC_ENTRY_SIZE as u64)
            .ok_or_else(|| HyperionError::CorruptLayout {
                path: path.clone(),
                reason: "pgpc entry table byte size overflow",
            })?;
        let expected_index_off = PGPC_HEADER_SIZE as u64;
        let expected_payload_off = align_up_64(expected_index_off + entries_byte_len);
        if header.index_offset != expected_index_off
            || header.payload_offset != expected_payload_off
            || !header.payload_offset.is_multiple_of(PGPC_ALIGN)
            || header.payload_offset > actual_size
        {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "pgpc section offsets misaligned or out of bounds",
            });
        }

        let mut entries_raw = vec![0u8; entries_byte_len as usize];
        file.seek(SeekFrom::Start(header.index_offset))
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        file.read_exact(&mut entries_raw)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;

        let expected_digest = header.compute_index_digest(&entries_raw);
        if expected_digest != header.header_blake3 {
            return Err(HyperionError::HeaderChecksumMismatch { path });
        }

        const KNOWN_HEADER_FLAGS: u32 =
            FLAG_DS_ALIGNED_64B | FLAG_HAS_RAW | FLAG_HAS_ZSTD | FLAG_HAS_GDEFLATE;
        if (header.flags & FLAG_DS_ALIGNED_64B) == 0 {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "pgpc header missing required FLAG_DS_ALIGNED_64B flag",
            });
        }
        if (header.flags & !KNOWN_HEADER_FLAGS) != 0 {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "pgpc header contains unknown flag bits",
            });
        }

        let mut entries = Vec::with_capacity(header.entry_count as usize);
        let mut index_by_hash_size = HashMap::with_capacity(header.entry_count as usize);
        let mut actual_codec_flags = 0u32;

        for (idx, chunk) in entries_raw.chunks_exact(PGPC_ENTRY_SIZE).enumerate() {
            let entry = PgpcEntry::from_bytes(chunk.try_into().expect("64-byte entry"));
            let codec = entry.codec_kind()?;
            actual_codec_flags |= match codec {
                PgpcCodec::Raw => FLAG_HAS_RAW,
                PgpcCodec::Zstd => FLAG_HAS_ZSTD,
                PgpcCodec::GDeflate => FLAG_HAS_GDEFLATE,
            };
            if entry.payload_offset < header.payload_offset
                || !entry.payload_offset.is_multiple_of(PGPC_ALIGN)
            {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "pgpc entry payload offset misaligned or before payload region",
                });
            }
            if codec == PgpcCodec::Raw && entry.stored_size != entry.raw_size {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "pgpc raw entry stored_size differs from raw_size",
                });
            }
            let end = entry
                .payload_offset
                .checked_add(u64::from(entry.stored_size))
                .ok_or_else(|| HyperionError::CorruptLayout {
                    path: path.clone(),
                    reason: "pgpc entry payload end overflow",
                })?;
            if end > actual_size {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "pgpc entry payload extends beyond end of archive",
                });
            }
            let lookup_key = (entry.content_hash, entry.raw_size);
            if let Some(&prev_idx) = index_by_hash_size.get(&lookup_key) {
                let prev: &PgpcEntry = &entries[prev_idx];
                if prev.blake3_32 != entry.blake3_32 || prev.bind_flags != entry.bind_flags {
                    return Err(HyperionError::DuplicatePieceHash {
                        content_hash: entry.content_hash,
                        raw_size: entry.raw_size,
                    });
                }
            } else {
                index_by_hash_size.insert(lookup_key, idx);
            }
            entries.push(entry);
        }

        const CODEC_FLAG_MASK: u32 = FLAG_HAS_RAW | FLAG_HAS_ZSTD | FLAG_HAS_GDEFLATE;
        if (header.flags & CODEC_FLAG_MASK) != actual_codec_flags {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "pgpc header codec flags mismatch actual entry codecs",
            });
        }

        Ok(Self {
            path,
            header,
            entries,
            index_by_hash_size,
        })
    }

    /// Filesystem path of this `.pgpc` archive.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Verified archive header.
    #[must_use]
    pub const fn header(&self) -> &PgpcHeader {
        &self.header
    }

    /// All entry records stored in this archive.
    #[must_use]
    pub fn entries(&self) -> &[PgpcEntry] {
        &self.entries
    }

    /// Number of geometry piece entries in this archive.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// O(1) lookup by `(content_hash, raw_size)`.
    #[must_use]
    pub fn lookup(&self, content_hash: u64, raw_size: u32) -> Option<&PgpcEntry> {
        let &idx = self.index_by_hash_size.get(&(content_hash, raw_size))?;
        self.entries.get(idx)
    }

    /// O(1) lookup by full [`PgpcKey`] (also verifies `bind_flags`).
    #[must_use]
    pub fn lookup_key(&self, key: PgpcKey) -> Option<&PgpcEntry> {
        let entry = self.lookup(key.content_hash, key.raw_size)?;
        (entry.bind_flags == key.bind_flags).then_some(entry)
    }

    /// Reads the raw stored payload bytes for `entry` at its 64-byte-aligned offset.
    pub fn read_entry_raw(&self, entry: &PgpcEntry) -> Result<Vec<u8>> {
        let mut file = File::open(&self.path).map_err(|source| HyperionError::Io {
            path: self.path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(entry.payload_offset))
            .map_err(|source| HyperionError::Io {
                path: self.path.clone(),
                source,
            })?;
        let mut buf = vec![0u8; entry.stored_size as usize];
        file.read_exact(&mut buf)
            .map_err(|source| HyperionError::Io {
                path: self.path.clone(),
                source,
            })?;
        Ok(buf)
    }

    /// Reads, decodes, and verifies full BLAKE3-256 (`entry.blake3_32`) of `entry`.
    pub fn read_entry_decoded(
        &self,
        entry: &PgpcEntry,
        ds_codec: Option<&Arc<DsCodecModule>>,
    ) -> Result<Vec<u8>> {
        let raw = self.read_entry_raw(entry)?;
        let decoded = decode_piece_payload(&raw, entry, ds_codec, None)?;
        verify_entry_blake3(&self.path, entry, &decoded)?;
        Ok(decoded)
    }

    /// Reads, decodes using an explicit [`DsCodecInstance`] (e.g. thread-private or mock COM codec),
    /// and verifies full BLAKE3-256 (`entry.blake3_32`).
    pub fn read_entry_decoded_with_instance(
        &self,
        entry: &PgpcEntry,
        codec_inst: Option<&mut DsCodecInstance>,
    ) -> Result<Vec<u8>> {
        let raw = self.read_entry_raw(entry)?;
        let decoded = decode_piece_payload(&raw, entry, None, codec_inst)?;
        verify_entry_blake3(&self.path, entry, &decoded)?;
        Ok(decoded)
    }
}

fn verify_entry_blake3(path: &Path, entry: &PgpcEntry, decoded: &[u8]) -> Result<()> {
    if decoded.len() != entry.raw_size as usize {
        return Err(HyperionError::CorruptLayout {
            path: path.to_path_buf(),
            reason: "pgpc decoded length differs from raw_size",
        });
    }
    let actual = *blake3::hash(decoded).as_bytes();
    if actual != entry.blake3_32 {
        return Err(HyperionError::PieceChecksumMismatch {
            path: path.to_path_buf(),
            content_hash: entry.content_hash,
            raw_size: entry.raw_size,
        });
    }
    Ok(())
}

fn decode_piece_payload(
    stored: &[u8],
    entry: &PgpcEntry,
    ds_module: Option<&Arc<DsCodecModule>>,
    codec_inst: Option<&mut DsCodecInstance>,
) -> Result<Vec<u8>> {
    match entry.codec_kind()? {
        PgpcCodec::Raw => Ok(stored.to_vec()),
        PgpcCodec::Zstd | PgpcCodec::GDeflate => {
            if let Some(inst) = codec_inst {
                return inst.decompress_exact(stored, entry.raw_size as usize);
            }
            let ds_fmt = entry
                .codec_kind()?
                .as_ds_codec()
                .expect("Zstd/GDeflate maps to DS codec");
            let loaded_module;
            let module = match ds_module {
                Some(m) => m,
                None => match DsCodecModule::load() {
                    Ok(m) => {
                        loaded_module = m;
                        &loaded_module
                    }
                    Err(_) => {
                        return Err(match entry.codec_kind()? {
                            PgpcCodec::GDeflate => HyperionError::GpuOnlyGDeflatePayload,
                            PgpcCodec::Zstd => HyperionError::GpuOnlyZstdPayload,
                            PgpcCodec::Raw => unreachable!(),
                        });
                    }
                },
            };
            let mut inst = module.create_codec(ds_fmt, 1)?;
            inst.decompress_exact(stored, entry.raw_size as usize)
        }
    }
}

/// Optional zero-overhead multi-pack `.pgpc` geometry store mounted at runtime.
///
/// When `cache/hyperion/pieces/` does not exist or contains zero `.pgpc` files,
/// [`Self::open_optional`] returns an empty store in `0 ms` with zero allocations.
#[derive(Debug, Default)]
pub struct PiecePackStore {
    packs: Vec<PgpcPack>,
    corrupt_files: Vec<PathBuf>,
    lookup_map: HashMap<(u64, u32), (usize, usize)>,
    conflicting_keys: HashSet<(u64, u32)>,
    /// Full cryptographic `(PgpcKey, blake3_32)` index retaining every verified entry
    /// across all mounted packs even when two distinct genuine meshes collide on the
    /// 768-byte sampled `(content_hash, raw_size)` key.
    by_digest: HashMap<(PgpcKey, [u8; 32]), (usize, usize)>,
}

impl PiecePackStore {
    /// Returns an empty no-op store (zero allocations, zero disk I/O).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            packs: Vec::new(),
            corrupt_files: Vec::new(),
            lookup_map: HashMap::new(),
            conflicting_keys: HashSet::new(),
            by_digest: HashMap::new(),
        }
    }

    /// Opens all valid `*.pgpc` files in `dir`, returning an empty store in `0 ms`
    /// with zero allocations if `dir` does not exist or contains zero `.pgpc` files.
    ///
    /// Builds an O(1) `(content_hash, raw_size) -> (pack_idx, entry_idx)` lookup map.
    /// Duplicate entries with identical `blake3_32` keep the first pack; duplicate
    /// entries with differing `blake3_32` (hash collision) are rejected cleanly and
    /// removed from the lookup map so corrupt/wrong geometry is never served.
    pub fn open_optional(dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            return Ok(Self::empty());
        }
        let read_dir = match fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Self::empty()),
            Err(source) => {
                return Err(HyperionError::Io {
                    path: dir.to_path_buf(),
                    source,
                });
            }
        };

        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in read_dir.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("pgpc"))
            {
                paths.push(p);
            }
        }
        if paths.is_empty() {
            return Ok(Self::empty());
        }
        paths.sort();

        let mut packs = Vec::with_capacity(paths.len());
        let mut corrupt_files = Vec::new();
        for path in paths {
            match PgpcPack::open(&path) {
                Ok(pack) => packs.push(pack),
                Err(err) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "hyperion_pieces: skipping invalid .pgpc pack"
                    );
                    corrupt_files.push(path);
                }
            }
        }

        let mut lookup_map: HashMap<(u64, u32), (usize, usize)> = HashMap::new();
        let mut conflicting_keys: HashSet<(u64, u32)> = HashSet::new();
        let mut by_digest: HashMap<(PgpcKey, [u8; 32]), (usize, usize)> = HashMap::new();

        for (pack_idx, pack) in packs.iter().enumerate() {
            for (entry_idx, entry) in pack.entries().iter().enumerate() {
                by_digest
                    .entry((entry.key(), entry.blake3_32))
                    .or_insert((pack_idx, entry_idx));
                let k = (entry.content_hash, entry.raw_size);
                if conflicting_keys.contains(&k) {
                    continue;
                }
                if let Some(&(prev_pack_idx, prev_entry_idx)) = lookup_map.get(&k) {
                    let prev = &packs[prev_pack_idx].entries[prev_entry_idx];
                    if prev.blake3_32 != entry.blake3_32 || prev.bind_flags != entry.bind_flags {
                        lookup_map.remove(&k);
                        conflicting_keys.insert(k);
                        tracing::warn!(
                            content_hash = format_args!("{:#018x}", entry.content_hash),
                            raw_size = entry.raw_size,
                            "hyperion_pieces: rejected conflicting duplicate piece hash across packs"
                        );
                    }
                } else {
                    lookup_map.insert(k, (pack_idx, entry_idx));
                }
            }
        }

        Ok(Self {
            packs,
            corrupt_files,
            lookup_map,
            conflicting_keys,
            by_digest,
        })
    }

    /// Returns `true` when zero valid `.pgpc` packs are mounted (Zero-Bake default).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packs.is_empty()
    }

    /// Number of valid mounted `.pgpc` packs.
    #[must_use]
    pub fn pack_count(&self) -> usize {
        self.packs.len()
    }

    /// Total unique indexable geometry entries across all mounted packs.
    #[must_use]
    pub fn total_entries(&self) -> u64 {
        self.lookup_map.len() as u64
    }

    /// Total on-disk bytes of all mounted valid `.pgpc` packs.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.packs.iter().map(|p| p.header().total_file_size).sum()
    }

    /// All mounted valid `.pgpc` packs.
    #[must_use]
    pub fn packs(&self) -> &[PgpcPack] {
        &self.packs
    }

    /// Paths of `.pgpc` files rejected during [`Self::open_optional`].
    #[must_use]
    pub fn corrupt_files(&self) -> &[PathBuf] {
        &self.corrupt_files
    }

    /// Number of `(content_hash, raw_size)` keys disqualified due to cross-pack BLAKE3 conflicts.
    #[must_use]
    pub fn conflicting_key_count(&self) -> usize {
        self.conflicting_keys.len()
    }

    /// O(1) lookup by `(content_hash, raw_size)`.
    #[must_use]
    pub fn lookup(&self, content_hash: u64, raw_size: u32) -> Option<(&PgpcPack, &PgpcEntry)> {
        if self.lookup_map.is_empty() {
            return None;
        }
        let &(pack_idx, entry_idx) = self.lookup_map.get(&(content_hash, raw_size))?;
        let pack = self.packs.get(pack_idx)?;
        let entry = pack.entries.get(entry_idx)?;
        Some((pack, entry))
    }

    /// O(1) lookup by full [`PgpcKey`], verifying exact `raw_size` and `bind_flags`.
    #[must_use]
    pub fn lookup_key(&self, key: PgpcKey) -> Option<(&PgpcPack, &PgpcEntry)> {
        let (pack, entry) = self.lookup(key.content_hash, key.raw_size)?;
        (entry.bind_flags == key.bind_flags).then_some((pack, entry))
    }

    /// O(1) exact cryptographic lookup by `(PgpcKey, blake3_32)`, resolving genuine entries
    /// unambiguously even when two distinct meshes share a 768-byte sampled `(content_hash, raw_size)`.
    #[must_use]
    pub fn lookup_verified(
        &self,
        key: PgpcKey,
        blake3_32: &[u8; 32],
    ) -> Option<(&PgpcPack, &PgpcEntry)> {
        let &(pack_idx, entry_idx) = self.by_digest.get(&(key, *blake3_32))?;
        let pack = self.packs.get(pack_idx)?;
        let entry = pack.entries.get(entry_idx)?;
        Some((pack, entry))
    }

    /// Returns `true` when `(content_hash, raw_size)` had a cross-pack sampled-key collision.
    #[must_use]
    pub fn is_conflicting_key(&self, content_hash: u64, raw_size: u32) -> bool {
        self.conflicting_keys.contains(&(content_hash, raw_size))
    }
}

/// Resolves an active [`DsCodecInstance`] for `requested_codec`, optionally falling back
/// (`GDeflate -> Zstd -> Raw`, `Zstd -> Raw`) when `allow_fallback` is `true` and `dstorage.dll`
/// is unavailable.
fn resolve_bake_codec(
    requested_codec: PgpcCodec,
    ds_codec: Option<&Arc<DsCodecModule>>,
    allow_fallback: bool,
) -> Result<(PgpcCodec, Option<DsCodecInstance>)> {
    if requested_codec == PgpcCodec::Raw {
        return Ok((PgpcCodec::Raw, None));
    }

    let owned_module = if ds_codec.is_none() {
        DsCodecModule::load().ok()
    } else {
        None
    };
    let module = ds_codec.or(owned_module.as_ref());

    if let Some(m) = module {
        if let Some(ds_fmt) = requested_codec.as_ds_codec()
            && let Ok(inst) = m.create_codec(ds_fmt, 1)
        {
            return Ok((requested_codec, Some(inst)));
        }
        if allow_fallback
            && requested_codec == PgpcCodec::GDeflate
            && let Ok(inst) = m.create_codec(PgtxCodec::Zstd, 1)
        {
            return Ok((PgpcCodec::Zstd, Some(inst)));
        }
    }

    if allow_fallback {
        Ok((PgpcCodec::Raw, None))
    } else {
        Err(HyperionError::DsCodec {
            message: format!(
                "requested .pgpc codec '{}' requires DirectStorage 1.4.0 dstorage.dll",
                requested_codec.as_str()
            ),
        })
    }
}

/// Bakes `inputs` into a verified, 64-byte-aligned `.pgpc` pack at `out_path` via
/// atomic temp-file-then-rename write.
///
/// Uses `ds_codec` when available for `Zstd` / `GDeflate`, cleanly falling back to
/// `Zstd` or `Raw` if DirectStorage codecs are unavailable on the host machine.
pub fn bake_piece_pack(
    inputs: &[PieceBakeInput],
    out_path: &Path,
    requested_codec: PgpcCodec,
    level: CompressionLevel,
    source_digest: [u8; 32],
    ds_codec: Option<&Arc<DsCodecModule>>,
) -> Result<PieceBakeReport> {
    let (effective_codec, mut codec_inst) = resolve_bake_codec(requested_codec, ds_codec, true)?;
    bake_piece_pack_internal(
        inputs,
        out_path,
        requested_codec,
        effective_codec,
        level,
        source_digest,
        codec_inst.as_mut(),
    )
}

/// Like [`bake_piece_pack`], but requires the exact `codec` (no silent fallback) and
/// accepts an explicit [`DsCodecInstance`] (useful for strict codec pipelines and tests).
pub fn bake_piece_pack_with_instance(
    inputs: &[PieceBakeInput],
    out_path: &Path,
    codec: PgpcCodec,
    level: CompressionLevel,
    source_digest: [u8; 32],
    codec_inst: Option<&mut DsCodecInstance>,
) -> Result<PieceBakeReport> {
    if codec != PgpcCodec::Raw && codec_inst.is_none() {
        return Err(HyperionError::DsCodec {
            message: format!(
                "codec '{}' requires an active DsCodecInstance",
                codec.as_str()
            ),
        });
    }
    bake_piece_pack_internal(
        inputs,
        out_path,
        codec,
        codec,
        level,
        source_digest,
        codec_inst,
    )
}

fn bake_piece_pack_internal(
    inputs: &[PieceBakeInput],
    out_path: &Path,
    requested_codec: PgpcCodec,
    effective_codec: PgpcCodec,
    level: CompressionLevel,
    source_digest: [u8; 32],
    mut codec_inst: Option<&mut DsCodecInstance>,
) -> Result<PieceBakeReport> {
    struct PreparedPiece {
        content_hash: u64,
        raw_size: u32,
        bind_flags: u16,
        blake3_32: [u8; 32],
        codec: PgpcCodec,
        payload: Vec<u8>,
    }

    let mut seen: HashMap<(u64, u32), ([u8; 32], u16)> = HashMap::with_capacity(inputs.len());
    let mut prepared: Vec<PreparedPiece> = Vec::with_capacity(inputs.len());
    let mut deduplicated_count = 0usize;
    let mut raw_bytes = 0u64;

    for item in inputs {
        let raw_size =
            u32::try_from(item.data.len()).map_err(|_| HyperionError::InvalidPieceInput {
                reason: format!("piece size {} exceeds u32::MAX", item.data.len()),
            })?;
        let digest = *blake3::hash(&item.data).as_bytes();
        let key = (item.content_hash, raw_size);
        if let Some(&(prev_digest, prev_bind)) = seen.get(&key) {
            if prev_digest == digest && prev_bind == item.bind_flags {
                deduplicated_count += 1;
                continue;
            }
            return Err(HyperionError::DuplicatePieceHash {
                content_hash: item.content_hash,
                raw_size,
            });
        }
        seen.insert(key, (digest, item.bind_flags));
        raw_bytes = raw_bytes.saturating_add(u64::from(raw_size));

        let (entry_codec, payload) = match effective_codec {
            PgpcCodec::Raw => (PgpcCodec::Raw, item.data.clone()),
            PgpcCodec::Zstd | PgpcCodec::GDeflate => {
                if item.data.is_empty() {
                    (PgpcCodec::Raw, Vec::new())
                } else {
                    let inst = codec_inst
                        .as_deref_mut()
                        .ok_or_else(|| HyperionError::DsCodec {
                            message: "missing DirectStorage codec instance".into(),
                        })?;
                    let compressed = inst.compress(&item.data, level)?;
                    (effective_codec, compressed)
                }
            }
        };

        let _ = u32::try_from(payload.len()).map_err(|_| HyperionError::InvalidPieceInput {
            reason: format!("encoded payload length {} exceeds u32::MAX", payload.len()),
        })?;

        prepared.push(PreparedPiece {
            content_hash: item.content_hash,
            raw_size,
            bind_flags: item.bind_flags,
            blake3_32: digest,
            codec: entry_codec,
            payload,
        });
    }

    // Canonical deterministic ordering by (content_hash, raw_size, bind_flags).
    prepared.sort_by_key(|p| (p.content_hash, p.raw_size, p.bind_flags));

    let entry_count =
        u32::try_from(prepared.len()).map_err(|_| HyperionError::InvalidPieceInput {
            reason: "piece entry count exceeds u32::MAX".into(),
        })?;
    let index_offset = PGPC_HEADER_SIZE as u64;
    let index_bytes_len = u64::from(entry_count) * (PGPC_ENTRY_SIZE as u64);
    let payload_offset = align_up_64(index_offset + index_bytes_len);

    let mut flags = FLAG_DS_ALIGNED_64B;
    let mut cursor = payload_offset;
    let mut entries = Vec::with_capacity(prepared.len());
    for item in &prepared {
        let aligned_off = align_up_64(cursor);
        let stored_size = item.payload.len() as u32;
        flags |= item.codec.header_flag();
        entries.push(PgpcEntry {
            content_hash: item.content_hash,
            payload_offset: aligned_off,
            raw_size: item.raw_size,
            stored_size,
            bind_flags: item.bind_flags,
            codec: item.codec as u8,
            flags: 0,
            reserved: 0,
            blake3_32: item.blake3_32,
        });
        cursor = align_up_64(aligned_off + u64::from(stored_size));
    }
    let total_file_size = align_up_64(cursor);

    let mut entries_raw = Vec::with_capacity(index_bytes_len as usize);
    for e in &entries {
        entries_raw.extend_from_slice(&e.to_bytes());
    }

    let mut header = PgpcHeader {
        magic: PGPC_MAGIC,
        version: PGPC_VERSION,
        flags,
        entry_count,
        reserved: 0,
        index_offset,
        payload_offset,
        total_file_size,
        reserved_tail: [0u8; 16],
        source_digest,
        header_blake3: [0u8; 32],
    };
    header.header_blake3 = header.compute_index_digest(&entries_raw);

    // Atomic sibling temp-file write + sync_all + rename.
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let seq = PGPC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pieces.pgpc");
    let tmp_path = parent.join(format!(".{leaf}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        let zeros = [0u8; PGPC_ALIGN as usize];
        let mut written = 0u64;

        writer.write_all(&header.to_bytes())?;
        written += PGPC_HEADER_SIZE as u64;
        writer.write_all(&entries_raw)?;
        written += entries_raw.len() as u64;

        if written < payload_offset {
            let pad = (payload_offset - written) as usize;
            writer.write_all(&zeros[..pad])?;
            written += pad as u64;
        }

        for (entry, item) in entries.iter().zip(prepared.iter()) {
            debug_assert!(entry.payload_offset >= written);
            if entry.payload_offset > written {
                let pad = (entry.payload_offset - written) as usize;
                writer.write_all(&zeros[..pad])?;
                written += pad as u64;
            }
            writer.write_all(&item.payload)?;
            written += item.payload.len() as u64;
        }

        if written < total_file_size {
            let pad = (total_file_size - written) as usize;
            writer.write_all(&zeros[..pad])?;
        }
        writer.flush()?;
        writer.into_inner()?.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(HyperionError::Io {
            path: tmp_path,
            source,
        });
    }

    replace_file_atomic(&tmp_path, out_path)?;

    Ok(PieceBakeReport {
        path: out_path.to_path_buf(),
        requested_codec,
        effective_codec,
        entry_count,
        deduplicated_count,
        raw_bytes,
        file_bytes: total_file_size,
    })
}

/// Strictly verifies a `.pgpc` pack on disk: header magic, version, 64 B alignment,
/// header+index BLAKE3 checksum, and per-entry full BLAKE3-256 payload integrity.
pub fn verify_piece_pack(
    path: &Path,
    ds_codec: Option<&Arc<DsCodecModule>>,
) -> Result<PieceVerifyReport> {
    let report = inspect_piece_pack(path, ds_codec)?;
    if report.skipped_gpu_only_entries != 0 {
        return Err(HyperionError::DsCodec {
            message: format!(
                "missing codec for {} geometry entries",
                report.skipped_gpu_only_entries
            ),
        });
    }
    Ok(report)
}

// Directory verification also needs the incomplete counts so the CLI can
// distinguish missing decoders from corrupt payloads.
fn inspect_piece_pack(
    path: &Path,
    ds_codec: Option<&Arc<DsCodecModule>>,
) -> Result<PieceVerifyReport> {
    let pack = PgpcPack::open(path)?;
    let mut verified_entries = 0u32;
    let mut skipped_gpu_only_entries = 0u32;
    let mut codec_cache: HashMap<PgpcCodec, Option<DsCodecInstance>> = HashMap::new();

    for entry in pack.entries() {
        let codec = entry.codec_kind()?;
        if codec == PgpcCodec::Raw {
            let _ = pack.read_entry_decoded(entry, None)?;
            verified_entries += 1;
            continue;
        }
        let decoder = codec_cache.entry(codec).or_insert_with(|| {
            let ds_fmt = codec.as_ds_codec().expect("Zstd/GDeflate");
            ds_codec
                .and_then(|m| m.create_codec(ds_fmt, 1).ok())
                .or_else(|| {
                    DsCodecModule::load()
                        .ok()
                        .and_then(|m| m.create_codec(ds_fmt, 1).ok())
                })
        });
        if let Some(inst) = decoder {
            let _ = pack.read_entry_decoded_with_instance(entry, Some(inst))?;
            verified_entries += 1;
        } else {
            // Confirm raw stored bytes are readable when dstorage.dll isn't installed locally.
            let _ = pack.read_entry_raw(entry)?;
            skipped_gpu_only_entries += 1;
        }
    }

    Ok(PieceVerifyReport {
        path: path.to_path_buf(),
        entry_count: pack.header().entry_count,
        verified_entries,
        skipped_gpu_only_entries,
        file_bytes: pack.header().total_file_size,
        flags: pack.header().flags,
    })
}

/// Strictly verifies a `.pgpc` pack using an explicit [`DsCodecInstance`] for compressed entries.
pub fn verify_piece_pack_with_instance(
    path: &Path,
    mut codec_inst: Option<&mut DsCodecInstance>,
) -> Result<PieceVerifyReport> {
    let pack = PgpcPack::open(path)?;
    let mut verified_entries = 0u32;
    for entry in pack.entries() {
        let _ = pack.read_entry_decoded_with_instance(entry, codec_inst.as_deref_mut())?;
        verified_entries += 1;
    }
    Ok(PieceVerifyReport {
        path: path.to_path_buf(),
        entry_count: pack.header().entry_count,
        verified_entries,
        skipped_gpu_only_entries: 0,
        file_bytes: pack.header().total_file_size,
        flags: pack.header().flags,
    })
}

/// Verifies every `*.pgpc` file in `pieces_dir` (empty/missing dir reports `packs_total=0, healthy=true`).
pub fn verify_pieces_directory(
    pieces_dir: &Path,
    ds_codec: Option<&Arc<DsCodecModule>>,
) -> PiecesDirectoryVerifyReport {
    let mut report = PiecesDirectoryVerifyReport::default();
    let rd = match fs::read_dir(pieces_dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return report,
        Err(err) => {
            report.errors.push(err.to_string());
            return report;
        }
    };
    let mut paths: Vec<PathBuf> = rd
        .filter_map(|entry| entry.map_err(|e| report.errors.push(e.to_string())).ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("pgpc"))
        })
        .collect();
    paths.sort();
    report.packs_total = paths.len();

    for path in paths {
        match inspect_piece_pack(&path, ds_codec) {
            Ok(rep) => {
                if rep.skipped_gpu_only_entries == 0 {
                    report.valid_packs += 1;
                } else {
                    report.errors.push(format!(
                        "{}: missing codec for {} entries",
                        path.display(),
                        rep.skipped_gpu_only_entries
                    ));
                }
                report.total_entries += u64::from(rep.entry_count);
                report.verified_entries += u64::from(rep.verified_entries);
                report.total_bytes += rep.file_bytes;
            }
            Err(err) => {
                report.corrupt_packs += 1;
                report.errors.push(format!("{}: {err}", path.display()));
            }
        }
    }

    // Also verify any companion offline RPF9 `.pglz` (LZ4 HC4 CPU chunk) and `.pgbf`
    // (3-word BVH header facts) packs present in `pieces_dir`.
    if let Ok(rd_comp) = fs::read_dir(pieces_dir) {
        let mut comp_paths: Vec<PathBuf> = rd_comp
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        e.eq_ignore_ascii_case("pglz") || e.eq_ignore_ascii_case("pgbf")
                    })
            })
            .collect();
        comp_paths.sort();
        for path in comp_paths {
            report.packs_total += 1;
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let res = if ext == "pglz" {
                verify_cpu_chunk_pack(&path).map(|r| (r.entry_count, r.file_bytes))
            } else {
                verify_bvh_facts_pack(&path).map(|r| (r.entry_count, r.file_bytes))
            };
            match res {
                Ok((entries, bytes)) => {
                    report.valid_packs += 1;
                    report.total_entries = report.total_entries.saturating_add(u64::from(entries));
                    report.verified_entries =
                        report.verified_entries.saturating_add(u64::from(entries));
                    report.total_bytes = report.total_bytes.saturating_add(bytes);
                }
                Err(err) => {
                    report.corrupt_packs += 1;
                    report.errors.push(format!("{}: {err}", path.display()));
                }
            }
        }
    }
    report
}

/// Loads captured/raw `.bin` or existing `.pgpc` piece inputs from `source_dir` so CLI
/// `bake-pieces` can re-encode or pack captured static geometry into `.pgpc`.
///
/// File naming convention for raw captured pieces: `piece_<hash_hex>_bind<bind_hex>.bin`
/// (falls back to `bind_flags = 0` and computed content hash for plain `*.bin` files).
pub fn load_piece_inputs_from_dir(
    source_dir: &Path,
    ds_codec: Option<&Arc<DsCodecModule>>,
) -> Result<Vec<PieceBakeInput>> {
    if !source_dir.is_dir() {
        return Ok(Vec::new());
    }
    let read_dir = fs::read_dir(source_dir).map_err(|source| HyperionError::Io {
        path: source_dir.to_path_buf(),
        source,
    })?;
    let mut paths: Vec<PathBuf> = read_dir
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();

    let mut out = Vec::new();
    for path in paths {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("pgpc") {
            let pack = PgpcPack::open(&path)?;
            for entry in pack.entries() {
                let decoded = pack.read_entry_decoded(entry, ds_codec)?;
                out.push(PieceBakeInput::with_explicit_hash(
                    entry.content_hash,
                    entry.bind_flags,
                    decoded,
                ));
            }
        } else if ext.eq_ignore_ascii_case("bin") {
            let data = fs::read(&path).map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
            let bind_flags = parse_bind_flags_from_filename(&path).unwrap_or(0);
            out.push(PieceBakeInput::new(bind_flags, data));
        }
    }
    Ok(out)
}

fn parse_bind_flags_from_filename(path: &Path) -> Option<u16> {
    let stem = path.file_stem()?.to_str()?;
    let (_, tail) = stem.rsplit_once("_bind")?;
    u16::from_str_radix(tail.trim_start_matches("0x"), 16).ok()
}

// ============================================================================
// Phase 4B Companion Packs: Clean-Room LZ4 HC4 CPU Chunks (`.pglz`) &
// Compact 3-Word Console BVH Header Facts (`.pgbf`) + Offline RPF9 Baker
// ============================================================================

/// 8-byte ASCII magic identifying a PegasusVI `.pglz` Class-A LZ4 HC4 CPU chunk pack.
pub const PGLZ_MAGIC: [u8; 8] = *b"PGLZ0001";
/// Binary format version for `.pglz` packs.
pub const PGLZ_VERSION: u32 = 1;
/// Fixed serialized header size (`128` bytes) for `.pglz` packs.
pub const PGLZ_HEADER_SIZE: usize = 128;
/// Fixed serialized entry size (`72` bytes) for `.pglz` packs.
pub const PGLZ_ENTRY_SIZE: usize = 72;

/// 8-byte ASCII magic identifying a PegasusVI `.pgbf` 3-word BVH header facts pack.
pub const PGBF_MAGIC: [u8; 8] = *b"PGBF0001";
/// Binary format version for `.pgbf` packs.
pub const PGBF_VERSION: u32 = 1;
/// Fixed serialized header size (`128` bytes) for `.pgbf` packs.
pub const PGBF_HEADER_SIZE: usize = 128;
/// Fixed serialized entry size (`40` bytes) for `.pgbf` facts records.
pub const PGBF_ENTRY_SIZE: usize = 40;

/// Codec stored per Class-A CPU chunk inside a `.pglz` pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PglzCodec {
    /// Stored uncompressed when LZ4 HC4 did not shrink the chunk.
    Raw = 0,
    /// Compressed with clean-room pure-Rust LZ4 HC4 block format (`0.13-0.17 ms/MB` decode).
    Lz4Hc4 = 1,
}

impl PglzCodec {
    pub fn from_u8(tag: u8) -> Result<Self> {
        match tag {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Lz4Hc4),
            other => Err(HyperionError::UnsupportedCodec { tag: other }),
        }
    }
}

/// Lookup identity for one baked Class-A CPU chunk inside a `.pglz` pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PglzKey {
    pub archive_id: u64,
    pub entry_hash: u64,
    pub chunk_index: u32,
}

/// Input fed into [`bake_cpu_chunk_pack`].
#[derive(Debug, Clone)]
pub struct CpuChunkBakeInput {
    pub archive_id: u64,
    pub entry_hash: u64,
    pub chunk_index: u32,
    pub data: Vec<u8>,
}

/// Fixed 128-byte `.pglz` pack header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PglzHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub entry_count: u32,
    pub reserved: u32,
    pub index_offset: u64,
    pub payload_offset: u64,
    pub total_file_size: u64,
    pub total_raw_bytes: u64,
    pub reserved_u64: u64,
    pub source_digest: [u8; 32],
    pub header_blake3: [u8; 32],
}

impl PglzHeader {
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGLZ_HEADER_SIZE] {
        let mut out = [0u8; PGLZ_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.entry_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.reserved.to_le_bytes());
        out[24..32].copy_from_slice(&self.index_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.total_file_size.to_le_bytes());
        out[48..56].copy_from_slice(&self.total_raw_bytes.to_le_bytes());
        out[56..64].copy_from_slice(&self.reserved_u64.to_le_bytes());
        out[64..96].copy_from_slice(&self.source_digest);
        out[96..128].copy_from_slice(&self.header_blake3);
        out
    }

    #[must_use]
    pub fn from_bytes(raw: &[u8; PGLZ_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        let mut source_digest = [0u8; 32];
        source_digest.copy_from_slice(&raw[64..96]);
        let mut header_blake3 = [0u8; 32];
        header_blake3.copy_from_slice(&raw[96..128]);
        Self {
            magic,
            version: u32::from_le_bytes(raw[8..12].try_into().expect("4 B")),
            flags: u32::from_le_bytes(raw[12..16].try_into().expect("4 B")),
            entry_count: u32::from_le_bytes(raw[16..20].try_into().expect("4 B")),
            reserved: u32::from_le_bytes(raw[20..24].try_into().expect("4 B")),
            index_offset: u64::from_le_bytes(raw[24..32].try_into().expect("8 B")),
            payload_offset: u64::from_le_bytes(raw[32..40].try_into().expect("8 B")),
            total_file_size: u64::from_le_bytes(raw[40..48].try_into().expect("8 B")),
            total_raw_bytes: u64::from_le_bytes(raw[48..56].try_into().expect("8 B")),
            reserved_u64: u64::from_le_bytes(raw[56..64].try_into().expect("8 B")),
            source_digest,
            header_blake3,
        }
    }

    #[must_use]
    pub fn compute_index_digest(&self, entries_bytes: &[u8]) -> [u8; 32] {
        let raw = self.to_bytes();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&raw[..96]);
        hasher.update(entries_bytes);
        *hasher.finalize().as_bytes()
    }
}

/// Fixed 72-byte per-chunk metadata record inside a `.pglz` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PglzEntry {
    pub archive_id: u64,
    pub entry_hash: u64,
    pub payload_offset: u64,
    pub raw_size: u32,
    pub stored_size: u32,
    pub chunk_index: u32,
    pub codec: u8,
    pub flags: u8,
    pub reserved: u16,
    pub blake3_32: [u8; 32],
}

impl PglzEntry {
    #[must_use]
    pub const fn key(&self) -> PglzKey {
        PglzKey {
            archive_id: self.archive_id,
            entry_hash: self.entry_hash,
            chunk_index: self.chunk_index,
        }
    }

    pub fn codec_kind(&self) -> Result<PglzCodec> {
        PglzCodec::from_u8(self.codec)
    }

    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGLZ_ENTRY_SIZE] {
        let mut out = [0u8; PGLZ_ENTRY_SIZE];
        out[0..8].copy_from_slice(&self.archive_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.entry_hash.to_le_bytes());
        out[16..24].copy_from_slice(&self.payload_offset.to_le_bytes());
        out[24..28].copy_from_slice(&self.raw_size.to_le_bytes());
        out[28..32].copy_from_slice(&self.stored_size.to_le_bytes());
        out[32..36].copy_from_slice(&self.chunk_index.to_le_bytes());
        out[36] = self.codec;
        out[37] = self.flags;
        out[38..40].copy_from_slice(&self.reserved.to_le_bytes());
        out[40..72].copy_from_slice(&self.blake3_32);
        out
    }

    #[must_use]
    pub fn from_bytes(raw: &[u8; PGLZ_ENTRY_SIZE]) -> Self {
        let mut blake3_32 = [0u8; 32];
        blake3_32.copy_from_slice(&raw[40..72]);
        Self {
            archive_id: u64::from_le_bytes(raw[0..8].try_into().expect("8 B")),
            entry_hash: u64::from_le_bytes(raw[8..16].try_into().expect("8 B")),
            payload_offset: u64::from_le_bytes(raw[16..24].try_into().expect("8 B")),
            raw_size: u32::from_le_bytes(raw[24..28].try_into().expect("4 B")),
            stored_size: u32::from_le_bytes(raw[28..32].try_into().expect("4 B")),
            chunk_index: u32::from_le_bytes(raw[32..36].try_into().expect("4 B")),
            codec: raw[36],
            flags: raw[37],
            reserved: u16::from_le_bytes([raw[38], raw[39]]),
            blake3_32,
        }
    }
}

/// Summary returned by [`bake_cpu_chunk_pack`] and [`verify_cpu_chunk_pack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuChunkPackReport {
    pub path: PathBuf,
    pub entry_count: u32,
    pub raw_bytes: u64,
    pub file_bytes: u64,
}

/// Verified handle to one baked `.pglz` Class-A LZ4 HC4 CPU chunk pack.
#[derive(Debug)]
pub struct PglzPack {
    path: PathBuf,
    header: PglzHeader,
    entries: Vec<PglzEntry>,
    index: HashMap<PglzKey, usize>,
}

impl PglzPack {
    /// Opens and strictly validates a `.pglz` archive header, layout, and BLAKE3 index digest.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|source| HyperionError::Io {
            path: path.clone(),
            source,
        })?;
        let actual_size = file
            .metadata()
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?
            .len();
        if actual_size < PGLZ_HEADER_SIZE as u64 {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: PGLZ_HEADER_SIZE as u64,
                actual: actual_size,
            });
        }
        let mut hdr_buf = [0u8; PGLZ_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        let header = PglzHeader::from_bytes(&hdr_buf);
        if header.magic != PGLZ_MAGIC {
            return Err(HyperionError::InvalidMagic { path });
        }
        if header.version != PGLZ_VERSION {
            return Err(HyperionError::UnsupportedVersion {
                path,
                version: header.version,
            });
        }
        if header.total_file_size != actual_size {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: header.total_file_size,
                actual: actual_size,
            });
        }
        let index_bytes = u64::from(header.entry_count)
            .checked_mul(PGLZ_ENTRY_SIZE as u64)
            .ok_or_else(|| HyperionError::CorruptLayout {
                path: path.clone(),
                reason: "pglz entry table size overflow",
            })?;
        let expected_idx_off = PGLZ_HEADER_SIZE as u64;
        let expected_pay_off = align_up_64(expected_idx_off + index_bytes);
        if header.index_offset != expected_idx_off
            || header.payload_offset != expected_pay_off
            || header.payload_offset > actual_size
        {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "pglz section offsets invalid",
            });
        }
        let mut entries_raw = vec![0u8; index_bytes as usize];
        file.seek(SeekFrom::Start(header.index_offset))
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        file.read_exact(&mut entries_raw)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        if header.compute_index_digest(&entries_raw) != header.header_blake3 {
            return Err(HyperionError::HeaderChecksumMismatch { path });
        }

        let mut entries = Vec::with_capacity(header.entry_count as usize);
        let mut index = HashMap::with_capacity(header.entry_count as usize);
        for (idx, chunk) in entries_raw.chunks_exact(PGLZ_ENTRY_SIZE).enumerate() {
            let entry = PglzEntry::from_bytes(chunk.try_into().expect("72 B"));
            let _ = entry.codec_kind()?;
            let end = entry
                .payload_offset
                .checked_add(u64::from(entry.stored_size))
                .ok_or_else(|| HyperionError::CorruptLayout {
                    path: path.clone(),
                    reason: "pglz payload end overflow",
                })?;
            if entry.payload_offset < header.payload_offset || end > actual_size {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "pglz entry payload out of bounds",
                });
            }
            index.insert(entry.key(), idx);
            entries.push(entry);
        }

        Ok(Self {
            path,
            header,
            entries,
            index,
        })
    }

    #[must_use]
    pub const fn header(&self) -> &PglzHeader {
        &self.header
    }

    #[must_use]
    pub fn entries(&self) -> &[PglzEntry] {
        &self.entries
    }

    #[must_use]
    pub fn lookup(&self, key: PglzKey) -> Option<&PglzEntry> {
        let &idx = self.index.get(&key)?;
        self.entries.get(idx)
    }

    /// Reads, decodes via clean-room LZ4 HC4, and BLAKE3-verifies `entry`.
    pub fn read_entry_decoded(&self, entry: &PglzEntry) -> Result<Vec<u8>> {
        let mut file = File::open(&self.path).map_err(|source| HyperionError::Io {
            path: self.path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(entry.payload_offset))
            .map_err(|source| HyperionError::Io {
                path: self.path.clone(),
                source,
            })?;
        let mut stored = vec![0u8; entry.stored_size as usize];
        file.read_exact(&mut stored)
            .map_err(|source| HyperionError::Io {
                path: self.path.clone(),
                source,
            })?;
        let decoded = match entry.codec_kind()? {
            PglzCodec::Raw => stored,
            PglzCodec::Lz4Hc4 => decompress_block(&stored, entry.raw_size as usize)?,
        };
        if decoded.len() != entry.raw_size as usize {
            return Err(HyperionError::CorruptLayout {
                path: self.path.clone(),
                reason: "pglz decoded size mismatch",
            });
        }
        if *blake3::hash(&decoded).as_bytes() != entry.blake3_32 {
            return Err(HyperionError::PieceChecksumMismatch {
                path: self.path.clone(),
                content_hash: entry.entry_hash,
                raw_size: entry.raw_size,
            });
        }
        Ok(decoded)
    }
}

/// Bakes Class-A CPU chunks into a verified `.pglz` pack compressed with clean-room LZ4 HC4.
pub fn bake_cpu_chunk_pack(
    inputs: &[CpuChunkBakeInput],
    out_path: &Path,
    level: Lz4Hc4Level,
    source_digest: [u8; 32],
) -> Result<CpuChunkPackReport> {
    struct Prepared {
        key: PglzKey,
        raw_size: u32,
        codec: PglzCodec,
        payload: Vec<u8>,
        blake3_32: [u8; 32],
    }

    let mut seen = HashSet::with_capacity(inputs.len());
    let mut prepared = Vec::with_capacity(inputs.len());
    let mut total_raw_bytes = 0u64;

    for item in inputs {
        let key = PglzKey {
            archive_id: item.archive_id,
            entry_hash: item.entry_hash,
            chunk_index: item.chunk_index,
        };
        if !seen.insert(key) {
            continue;
        }
        let raw_size =
            u32::try_from(item.data.len()).map_err(|_| HyperionError::InvalidPieceInput {
                reason: format!("CPU chunk length {} exceeds u32::MAX", item.data.len()),
            })?;
        let digest = *blake3::hash(&item.data).as_bytes();
        total_raw_bytes = total_raw_bytes.saturating_add(u64::from(raw_size));

        let compressed = compress_hc4_level(&item.data, level);
        let (codec, payload) = if !item.data.is_empty() && compressed.len() < item.data.len() {
            (PglzCodec::Lz4Hc4, compressed)
        } else {
            (PglzCodec::Raw, item.data.clone())
        };
        prepared.push(Prepared {
            key,
            raw_size,
            codec,
            payload,
            blake3_32: digest,
        });
    }

    prepared.sort_by_key(|p| p.key);
    let entry_count =
        u32::try_from(prepared.len()).map_err(|_| HyperionError::InvalidPieceInput {
            reason: "pglz entry count exceeds u32::MAX".into(),
        })?;
    let index_offset = PGLZ_HEADER_SIZE as u64;
    let index_bytes_len = u64::from(entry_count) * (PGLZ_ENTRY_SIZE as u64);
    let payload_offset = align_up_64(index_offset + index_bytes_len);

    let mut cursor = payload_offset;
    let mut entries = Vec::with_capacity(prepared.len());
    for item in &prepared {
        let off = align_up_64(cursor);
        let stored_size = item.payload.len() as u32;
        entries.push(PglzEntry {
            archive_id: item.key.archive_id,
            entry_hash: item.key.entry_hash,
            payload_offset: off,
            raw_size: item.raw_size,
            stored_size,
            chunk_index: item.key.chunk_index,
            codec: item.codec as u8,
            flags: 0,
            reserved: 0,
            blake3_32: item.blake3_32,
        });
        cursor = align_up_64(off + u64::from(stored_size));
    }
    let total_file_size = align_up_64(cursor);

    let mut entries_raw = Vec::with_capacity(index_bytes_len as usize);
    for e in &entries {
        entries_raw.extend_from_slice(&e.to_bytes());
    }

    let mut header = PglzHeader {
        magic: PGLZ_MAGIC,
        version: PGLZ_VERSION,
        flags: FLAG_DS_ALIGNED_64B,
        entry_count,
        reserved: 0,
        index_offset,
        payload_offset,
        total_file_size,
        total_raw_bytes,
        reserved_u64: 0,
        source_digest,
        header_blake3: [0u8; 32],
    };
    header.header_blake3 = header.compute_index_digest(&entries_raw);

    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let seq = PGPC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cpu.pglz");
    let tmp_path = parent.join(format!(".{leaf}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        let zeros = [0u8; PGPC_ALIGN as usize];
        let mut written = 0u64;
        writer.write_all(&header.to_bytes())?;
        written += PGLZ_HEADER_SIZE as u64;
        writer.write_all(&entries_raw)?;
        written += entries_raw.len() as u64;
        if written < payload_offset {
            let pad = (payload_offset - written) as usize;
            writer.write_all(&zeros[..pad])?;
            written += pad as u64;
        }
        for (entry, item) in entries.iter().zip(prepared.iter()) {
            if entry.payload_offset > written {
                let pad = (entry.payload_offset - written) as usize;
                writer.write_all(&zeros[..pad])?;
                written += pad as u64;
            }
            writer.write_all(&item.payload)?;
            written += item.payload.len() as u64;
        }
        if written < total_file_size {
            let pad = (total_file_size - written) as usize;
            writer.write_all(&zeros[..pad])?;
        }
        writer.flush()?;
        writer.into_inner()?.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(HyperionError::Io {
            path: tmp_path,
            source,
        });
    }
    replace_file_atomic(&tmp_path, out_path)?;

    Ok(CpuChunkPackReport {
        path: out_path.to_path_buf(),
        entry_count,
        raw_bytes: total_raw_bytes,
        file_bytes: total_file_size,
    })
}

/// Strictly verifies a `.pglz` Class-A CPU chunk pack (header + every LZ4 HC4 entry BLAKE3).
pub fn verify_cpu_chunk_pack(path: &Path) -> Result<CpuChunkPackReport> {
    let pack = PglzPack::open(path)?;
    for entry in pack.entries() {
        let _ = pack.read_entry_decoded(entry)?;
    }
    Ok(CpuChunkPackReport {
        path: path.to_path_buf(),
        entry_count: pack.header().entry_count,
        raw_bytes: pack.header().total_raw_bytes,
        file_bytes: pack.header().total_file_size,
    })
}

/// Compact 40-byte record storing 3 console BVH4 header words (`packed-bvh-facts`),
/// skipping megabytes/gigabytes of unusable console BVH bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PgbfEntry {
    pub archive_id: u64,
    pub entry_hash: u64,
    pub resource_version: u32,
    pub skipped_bvh_bytes: u32,
    pub header_words: [u32; 3],
    pub reserved: u32,
}

impl PgbfEntry {
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGBF_ENTRY_SIZE] {
        let mut out = [0u8; PGBF_ENTRY_SIZE];
        out[0..8].copy_from_slice(&self.archive_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.entry_hash.to_le_bytes());
        out[16..20].copy_from_slice(&self.resource_version.to_le_bytes());
        out[20..24].copy_from_slice(&self.skipped_bvh_bytes.to_le_bytes());
        out[24..28].copy_from_slice(&self.header_words[0].to_le_bytes());
        out[28..32].copy_from_slice(&self.header_words[1].to_le_bytes());
        out[32..36].copy_from_slice(&self.header_words[2].to_le_bytes());
        out[36..40].copy_from_slice(&self.reserved.to_le_bytes());
        out
    }

    #[must_use]
    pub fn from_bytes(raw: &[u8; PGBF_ENTRY_SIZE]) -> Self {
        Self {
            archive_id: u64::from_le_bytes(raw[0..8].try_into().expect("8 B")),
            entry_hash: u64::from_le_bytes(raw[8..16].try_into().expect("8 B")),
            resource_version: u32::from_le_bytes(raw[16..20].try_into().expect("4 B")),
            skipped_bvh_bytes: u32::from_le_bytes(raw[20..24].try_into().expect("4 B")),
            header_words: [
                u32::from_le_bytes(raw[24..28].try_into().expect("4 B")),
                u32::from_le_bytes(raw[28..32].try_into().expect("4 B")),
                u32::from_le_bytes(raw[32..36].try_into().expect("4 B")),
            ],
            reserved: u32::from_le_bytes(raw[36..40].try_into().expect("4 B")),
        }
    }
}

/// Fixed 128-byte `.pgbf` BVH header facts pack header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PgbfHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub entry_count: u32,
    pub reserved: u32,
    pub total_file_size: u64,
    pub total_skipped_bvh_bytes: u64,
    pub reserved_tail: [u8; 24],
    pub source_digest: [u8; 32],
    pub header_blake3: [u8; 32],
}

impl PgbfHeader {
    #[must_use]
    pub fn to_bytes(&self) -> [u8; PGBF_HEADER_SIZE] {
        let mut out = [0u8; PGBF_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.magic);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.entry_count.to_le_bytes());
        out[20..24].copy_from_slice(&self.reserved.to_le_bytes());
        out[24..32].copy_from_slice(&self.total_file_size.to_le_bytes());
        out[32..40].copy_from_slice(&self.total_skipped_bvh_bytes.to_le_bytes());
        out[40..64].copy_from_slice(&self.reserved_tail);
        out[64..96].copy_from_slice(&self.source_digest);
        out[96..128].copy_from_slice(&self.header_blake3);
        out
    }

    #[must_use]
    pub fn from_bytes(raw: &[u8; PGBF_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        let mut reserved_tail = [0u8; 24];
        reserved_tail.copy_from_slice(&raw[40..64]);
        let mut source_digest = [0u8; 32];
        source_digest.copy_from_slice(&raw[64..96]);
        let mut header_blake3 = [0u8; 32];
        header_blake3.copy_from_slice(&raw[96..128]);
        Self {
            magic,
            version: u32::from_le_bytes(raw[8..12].try_into().expect("4 B")),
            flags: u32::from_le_bytes(raw[12..16].try_into().expect("4 B")),
            entry_count: u32::from_le_bytes(raw[16..20].try_into().expect("4 B")),
            reserved: u32::from_le_bytes(raw[20..24].try_into().expect("4 B")),
            total_file_size: u64::from_le_bytes(raw[24..32].try_into().expect("8 B")),
            total_skipped_bvh_bytes: u64::from_le_bytes(raw[32..40].try_into().expect("8 B")),
            reserved_tail,
            source_digest,
            header_blake3,
        }
    }

    #[must_use]
    pub fn compute_digest(&self, entries_bytes: &[u8]) -> [u8; 32] {
        let raw = self.to_bytes();
        let mut hasher = blake3::Hasher::new();
        hasher.update(&raw[..96]);
        hasher.update(entries_bytes);
        *hasher.finalize().as_bytes()
    }
}

/// Summary returned by [`bake_bvh_facts_pack`] and [`verify_bvh_facts_pack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BvhFactsPackReport {
    pub path: PathBuf,
    pub entry_count: u32,
    pub skipped_bvh_bytes: u64,
    pub file_bytes: u64,
}

/// Verified handle to one compact `.pgbf` 3-word BVH header facts table.
#[derive(Debug)]
pub struct PgbfPack {
    header: PgbfHeader,
    entries: Vec<PgbfEntry>,
    index: HashMap<(u64, u64), usize>,
}

impl PgbfPack {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let bytes = fs::read(&path).map_err(|source| HyperionError::Io {
            path: path.clone(),
            source,
        })?;
        if bytes.len() < PGBF_HEADER_SIZE {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: PGBF_HEADER_SIZE as u64,
                actual: bytes.len() as u64,
            });
        }
        let header = PgbfHeader::from_bytes(bytes[..PGBF_HEADER_SIZE].try_into().expect("128 B"));
        if header.magic != PGBF_MAGIC {
            return Err(HyperionError::InvalidMagic { path });
        }
        if header.version != PGBF_VERSION {
            return Err(HyperionError::UnsupportedVersion {
                path,
                version: header.version,
            });
        }
        let expected_size =
            PGBF_HEADER_SIZE as u64 + u64::from(header.entry_count) * (PGBF_ENTRY_SIZE as u64);
        if header.total_file_size != expected_size || bytes.len() as u64 != expected_size {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: expected_size,
                actual: bytes.len() as u64,
            });
        }
        let entries_raw = &bytes[PGBF_HEADER_SIZE..];
        if header.compute_digest(entries_raw) != header.header_blake3 {
            return Err(HyperionError::HeaderChecksumMismatch { path });
        }
        let mut entries = Vec::with_capacity(header.entry_count as usize);
        let mut index = HashMap::with_capacity(header.entry_count as usize);
        for (idx, chunk) in entries_raw.chunks_exact(PGBF_ENTRY_SIZE).enumerate() {
            let entry = PgbfEntry::from_bytes(chunk.try_into().expect("40 B"));
            index.insert((entry.archive_id, entry.entry_hash), idx);
            entries.push(entry);
        }
        Ok(Self {
            header,
            entries,
            index,
        })
    }

    #[must_use]
    pub const fn header(&self) -> &PgbfHeader {
        &self.header
    }

    #[must_use]
    pub fn entries(&self) -> &[PgbfEntry] {
        &self.entries
    }

    #[must_use]
    pub fn lookup(&self, archive_id: u64, entry_hash: u64) -> Option<&PgbfEntry> {
        let &idx = self.index.get(&(archive_id, entry_hash))?;
        self.entries.get(idx)
    }
}

/// Writes a compact BLAKE3-verified `.pgbf` 3-word BVH header facts pack atomically.
pub fn bake_bvh_facts_pack(
    entries: &[PgbfEntry],
    out_path: &Path,
    source_digest: [u8; 32],
) -> Result<BvhFactsPackReport> {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| (e.archive_id, e.entry_hash));
    sorted.dedup_by_key(|e| (e.archive_id, e.entry_hash));

    let entry_count =
        u32::try_from(sorted.len()).map_err(|_| HyperionError::InvalidPieceInput {
            reason: "pgbf entry count exceeds u32::MAX".into(),
        })?;
    let total_skipped: u64 = sorted.iter().map(|e| u64::from(e.skipped_bvh_bytes)).sum();
    let mut entries_raw = Vec::with_capacity(sorted.len() * PGBF_ENTRY_SIZE);
    for e in &sorted {
        entries_raw.extend_from_slice(&e.to_bytes());
    }
    let total_file_size = (PGBF_HEADER_SIZE + entries_raw.len()) as u64;
    let mut header = PgbfHeader {
        magic: PGBF_MAGIC,
        version: PGBF_VERSION,
        flags: 0,
        entry_count,
        reserved: 0,
        total_file_size,
        total_skipped_bvh_bytes: total_skipped,
        reserved_tail: [0u8; 24],
        source_digest,
        header_blake3: [0u8; 32],
    };
    header.header_blake3 = header.compute_digest(&entries_raw);

    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let seq = PGPC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let leaf = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("bvh.pgbf");
    let tmp_path = parent.join(format!(".{leaf}.tmp.{}.{seq}", std::process::id()));

    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&header.to_bytes())?;
        f.write_all(&entries_raw)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(HyperionError::Io {
            path: tmp_path,
            source,
        });
    }
    replace_file_atomic(&tmp_path, out_path)?;

    Ok(BvhFactsPackReport {
        path: out_path.to_path_buf(),
        entry_count,
        skipped_bvh_bytes: total_skipped,
        file_bytes: total_file_size,
    })
}

/// Strictly verifies a `.pgbf` BVH header facts pack.
pub fn verify_bvh_facts_pack(path: &Path) -> Result<BvhFactsPackReport> {
    let pack = PgbfPack::open(path)?;
    Ok(BvhFactsPackReport {
        path: path.to_path_buf(),
        entry_count: pack.header().entry_count,
        skipped_bvh_bytes: pack.header().total_skipped_bvh_bytes,
        file_bytes: pack.header().total_file_size,
    })
}

/// Minimum GPU geometry piece size eligible for runtime DirectStorage `.pgpc` streaming
/// (matches `pegasus_gpu::pieces::static_piece`).
pub const PGPC_MIN_SERVABLE_BYTES: usize = 8_192;

/// Maximum GPU geometry piece size eligible for runtime DirectStorage `.pgpc` streaming
/// (matches `pegasus_gpu::hyperion_pieces::MAX_PREFETCH_BYTES`).
pub const PGPC_MAX_SERVABLE_BYTES: usize = 4 << 20;

/// Default per-shard uncompressed raw byte cap (`256 MiB`) keeping offline RPF9 baking
/// strictly bounded in host RAM even across 100+ GiB retail archive sets.
pub const DEFAULT_OFFLINE_SHARD_RAW_BYTES: u64 = 256 << 20;

/// Configuration for 100% offline RPF9 geometry, Class-A LZ4 HC4 CPU chunk, and
/// 3-word BVH header facts baking.
#[derive(Debug, Clone)]
pub struct Rpf9OfflineBakeConfig {
    pub game_dir: PathBuf,
    pub pieces_dir: PathBuf,
    pub gpu_codec: PgpcCodec,
    pub compression_level: CompressionLevel,
    pub lz4_level: Lz4Hc4Level,
    pub archive_filter: Option<String>,
    pub max_archives: Option<usize>,
    pub pack_prefix: String,
    /// Maximum raw uncompressed bytes buffered in RAM per `.pgpc` or `.pglz` shard before flushing.
    pub max_shard_raw_bytes: u64,
}

impl Rpf9OfflineBakeConfig {
    #[must_use]
    pub fn new(game_dir: PathBuf, pieces_dir: PathBuf) -> Self {
        Self {
            game_dir,
            pieces_dir,
            gpu_codec: PgpcCodec::GDeflate,
            compression_level: CompressionLevel::Default,
            lz4_level: Lz4Hc4Level::Default,
            archive_filter: None,
            max_archives: None,
            pack_prefix: "rpf9_offline".to_owned(),
            max_shard_raw_bytes: DEFAULT_OFFLINE_SHARD_RAW_BYTES,
        }
    }
}

/// Summary report returned by [`bake_rpf9_offline`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rpf9OfflineBakeReport {
    pub archives_scanned: usize,
    pub resources_decoded: usize,
    pub gpu_chunks_baked: u32,
    pub gpu_chunks_skipped_size: usize,
    pub gpu_collisions_filtered: usize,
    pub gpu_raw_bytes: u64,
    pub gpu_pack_bytes: u64,
    pub gpu_effective_codec: PgpcCodec,
    pub gpu_pack_path: Option<PathBuf>,
    pub gpu_pack_paths: Vec<PathBuf>,
    pub cpu_chunks_baked: u32,
    pub cpu_raw_bytes: u64,
    pub cpu_pack_bytes: u64,
    pub cpu_pack_path: Option<PathBuf>,
    pub cpu_pack_paths: Vec<PathBuf>,
    pub bvh_facts_extracted: u32,
    pub bvh_bytes_skipped: u64,
    pub bvh_pack_bytes: u64,
    pub bvh_pack_path: Option<PathBuf>,
}

/// Walks retail or synthetic `.rpf` archives strictly read-only in bounded-memory shards and bakes:
/// 1. Runtime-servable (`8 KiB..=4 MiB`) Class-B GPU geometry chunks -> DirectStorage-compatible
///    sharded `.pgpc` packs (`GDeflate` with `Zstd`/`Raw` fallback), pre-filtering 768 B sampled-key
///    collisions before writing!
/// 2. Class-A CPU zlib chunks -> clean-room LZ4 HC4 sharded `.pglz` packs!
/// 3. Console BVH4 chunks -> compact 3-word `.pgbf` facts pack, skipping gigabytes of console BVH bodies!
///
/// Fails closed via [`RetailPeKeyStore::load_from_retail_exe`] if any `.rpf` is encrypted and
/// `game_scarlett_master.exe` is missing or fails BLAKE3 verification (zero hardcoded keys!).
pub fn bake_rpf9_offline(
    config: &Rpf9OfflineBakeConfig,
    ds_codec: Option<&Arc<DsCodecModule>>,
) -> Result<Rpf9OfflineBakeReport> {
    let corpus = discover_rpf9_archives(&config.game_dir);
    let mut archives: Vec<PathBuf> = corpus
        .archive_paths
        .into_iter()
        .filter(|p| {
            let Some(ref flt) = config.archive_filter else {
                return true;
            };
            p.to_string_lossy()
                .to_ascii_lowercase()
                .contains(&flt.to_ascii_lowercase())
        })
        .collect();
    if let Some(limit) = config.max_archives {
        archives.truncate(limit);
    }

    // Check strictly read-only whether any target `.rpf` requires retail PE decryption keys.
    let mut needs_keys = false;
    for path in &archives {
        if let Ok(mut f) = File::open(path) {
            let mut hdr = [0u8; RPF9_HEADER_SIZE];
            if f.read_exact(&mut hdr).is_ok()
                && let Ok(parsed) = Rpf9Header::from_bytes(&hdr, path)
                && parsed.encryption_mode != 0
            {
                needs_keys = true;
                break;
            }
        }
    }

    let pe_keys = if needs_keys {
        let exe_path = config.game_dir.join(RETAIL_EXE_FILENAME);
        Some(RetailPeKeyStore::load_from_retail_exe(&exe_path)?)
    } else {
        None
    };

    let shard_cap = config.max_shard_raw_bytes.max(16 << 10);

    // Compact cross-shard metadata only (never buffers raw chunk payloads across shards!).
    let mut gpu_seen: HashMap<(u64, u32), Option<[u8; 32]>> = HashMap::new();
    let mut pending_gpu: Vec<Option<PieceBakeInput>> = Vec::new();
    let mut pending_gpu_idx: HashMap<(u64, u32), usize> = HashMap::new();
    let mut pending_gpu_raw_bytes = 0u64;
    let mut gpu_shard_seq = 0u32;

    let mut pending_cpu: Vec<CpuChunkBakeInput> = Vec::new();
    let mut pending_cpu_raw_bytes = 0u64;
    let mut cpu_shard_seq = 0u32;

    let mut bvh_facts: Vec<PgbfEntry> = Vec::new();
    let mut digest_hasher = blake3::Hasher::new();

    let mut report = Rpf9OfflineBakeReport {
        archives_scanned: archives.len(),
        resources_decoded: 0,
        gpu_chunks_baked: 0,
        gpu_chunks_skipped_size: 0,
        gpu_collisions_filtered: 0,
        gpu_raw_bytes: 0,
        gpu_pack_bytes: 0,
        gpu_effective_codec: config.gpu_codec,
        gpu_pack_path: None,
        gpu_pack_paths: Vec::new(),
        cpu_chunks_baked: 0,
        cpu_raw_bytes: 0,
        cpu_pack_bytes: 0,
        cpu_pack_path: None,
        cpu_pack_paths: Vec::new(),
        bvh_facts_extracted: 0,
        bvh_bytes_skipped: 0,
        bvh_pack_bytes: 0,
        bvh_pack_path: None,
    };

    let flush_gpu_shard = |pending: &mut Vec<Option<PieceBakeInput>>,
                           pending_idx: &mut HashMap<(u64, u32), usize>,
                           pending_bytes: &mut u64,
                           shard_seq: &mut u32,
                           report: &mut Rpf9OfflineBakeReport|
     -> Result<()> {
        let batch: Vec<PieceBakeInput> = std::mem::take(pending).into_iter().flatten().collect();
        pending_idx.clear();
        *pending_bytes = 0;
        if batch.is_empty() {
            return Ok(());
        }
        let seq = *shard_seq;
        *shard_seq = shard_seq.saturating_add(1);
        let shard_digest =
            *blake3::hash(format!("{}-gpu-{seq}", config.pack_prefix).as_bytes()).as_bytes();
        let gpu_path = config
            .pieces_dir
            .join(format!("{}_geometry_{seq:04}.pgpc", config.pack_prefix));
        let rep = bake_piece_pack(
            &batch,
            &gpu_path,
            config.gpu_codec,
            config.compression_level,
            shard_digest,
            ds_codec,
        )?;
        report.gpu_chunks_baked = report.gpu_chunks_baked.saturating_add(rep.entry_count);
        report.gpu_raw_bytes = report.gpu_raw_bytes.saturating_add(rep.raw_bytes);
        report.gpu_pack_bytes = report.gpu_pack_bytes.saturating_add(rep.file_bytes);
        report.gpu_effective_codec = rep.effective_codec;
        if report.gpu_pack_path.is_none() {
            report.gpu_pack_path = Some(rep.path.clone());
        }
        report.gpu_pack_paths.push(rep.path);
        Ok(())
    };

    let flush_cpu_shard = |pending: &mut Vec<CpuChunkBakeInput>,
                           pending_bytes: &mut u64,
                           shard_seq: &mut u32,
                           report: &mut Rpf9OfflineBakeReport|
     -> Result<()> {
        let batch = std::mem::take(pending);
        *pending_bytes = 0;
        if batch.is_empty() {
            return Ok(());
        }
        let seq = *shard_seq;
        *shard_seq = shard_seq.saturating_add(1);
        let shard_digest =
            *blake3::hash(format!("{}-cpu-{seq}", config.pack_prefix).as_bytes()).as_bytes();
        let cpu_path = config
            .pieces_dir
            .join(format!("{}_cpu_{seq:04}.pglz", config.pack_prefix));
        let rep = bake_cpu_chunk_pack(&batch, &cpu_path, config.lz4_level, shard_digest)?;
        report.cpu_chunks_baked = report.cpu_chunks_baked.saturating_add(rep.entry_count);
        report.cpu_raw_bytes = report.cpu_raw_bytes.saturating_add(rep.raw_bytes);
        report.cpu_pack_bytes = report.cpu_pack_bytes.saturating_add(rep.file_bytes);
        if report.cpu_pack_path.is_none() {
            report.cpu_pack_path = Some(rep.path.clone());
        }
        report.cpu_pack_paths.push(rep.path);
        Ok(())
    };

    for arch_path in &archives {
        let arch_name = arch_path
            .strip_prefix(&config.game_dir)
            .unwrap_or(arch_path)
            .to_string_lossy()
            .replace('\\', "/");
        let archive_id = archive_id_from_name(&arch_name);
        digest_hasher.update(arch_name.as_bytes());

        let archive = Rpf9Archive::open(arch_path, pe_keys.as_ref())?;
        let resources = archive.walk_resources(pe_keys.as_ref())?;
        if resources.is_empty() {
            continue;
        }
        let mut rf = File::open(arch_path).map_err(|source| HyperionError::Io {
            path: arch_path.clone(),
            source,
        })?;

        for res in &resources {
            let Ok(decoded) = Rpf9Archive::decode_resource_entry(&mut rf, arch_path, res) else {
                continue;
            };
            report.resources_decoded += 1;
            match decoded {
                DecodedRpf9Resource::Bvh {
                    entry_hash,
                    cpu_header,
                    facts,
                } => {
                    bvh_facts.push(PgbfEntry {
                        archive_id,
                        entry_hash: facts.entry_hash,
                        resource_version: facts.resource_version,
                        skipped_bvh_bytes: facts.skipped_bvh_bytes,
                        header_words: facts.header_words,
                        reserved: 0,
                    });
                    if !cpu_header.is_empty() {
                        pending_cpu_raw_bytes =
                            pending_cpu_raw_bytes.saturating_add(cpu_header.len() as u64);
                        pending_cpu.push(CpuChunkBakeInput {
                            archive_id,
                            entry_hash,
                            chunk_index: 0,
                            data: cpu_header,
                        });
                        if pending_cpu_raw_bytes >= shard_cap {
                            flush_cpu_shard(
                                &mut pending_cpu,
                                &mut pending_cpu_raw_bytes,
                                &mut cpu_shard_seq,
                                &mut report,
                            )?;
                        }
                    }
                }
                DecodedRpf9Resource::Standard {
                    entry_hash,
                    resource_version: _,
                    cpu_chunks,
                    gpu_chunks,
                } => {
                    for (idx, chunk) in cpu_chunks.into_iter().enumerate() {
                        if !chunk.is_empty() {
                            pending_cpu_raw_bytes =
                                pending_cpu_raw_bytes.saturating_add(chunk.len() as u64);
                            pending_cpu.push(CpuChunkBakeInput {
                                archive_id,
                                entry_hash,
                                chunk_index: idx as u32,
                                data: chunk,
                            });
                            if pending_cpu_raw_bytes >= shard_cap {
                                flush_cpu_shard(
                                    &mut pending_cpu,
                                    &mut pending_cpu_raw_bytes,
                                    &mut cpu_shard_seq,
                                    &mut report,
                                )?;
                            }
                        }
                    }
                    for chunk in gpu_chunks {
                        if !(PGPC_MIN_SERVABLE_BYTES..=PGPC_MAX_SERVABLE_BYTES)
                            .contains(&chunk.len())
                        {
                            report.gpu_chunks_skipped_size += 1;
                            continue;
                        }
                        // Bind flag `0x01` matches read-only vertex/geometry buffer placement.
                        let bind_flags = 0x01u16;
                        let input = PieceBakeInput::new(bind_flags, chunk);
                        let raw_size = input.data.len() as u32;
                        let key = (input.content_hash, raw_size);
                        let b3 = *blake3::hash(&input.data).as_bytes();
                        match gpu_seen.get(&key) {
                            Some(None) => {
                                report.gpu_collisions_filtered += 1;
                            }
                            Some(Some(prev_b3)) if *prev_b3 == b3 => {}
                            Some(Some(_)) => {
                                // Pre-filter colliding sampled keys cleanly; clear in-flight copy if still buffered.
                                if let Some(slot) = pending_gpu_idx.remove(&key)
                                    && let Some(old) = pending_gpu[slot].take()
                                {
                                    pending_gpu_raw_bytes =
                                        pending_gpu_raw_bytes.saturating_sub(old.data.len() as u64);
                                }
                                gpu_seen.insert(key, None);
                                report.gpu_collisions_filtered += 1;
                            }
                            None => {
                                let len = input.data.len() as u64;
                                if pending_gpu_raw_bytes > 0
                                    && pending_gpu_raw_bytes.saturating_add(len) > shard_cap
                                {
                                    flush_gpu_shard(
                                        &mut pending_gpu,
                                        &mut pending_gpu_idx,
                                        &mut pending_gpu_raw_bytes,
                                        &mut gpu_shard_seq,
                                        &mut report,
                                    )?;
                                }
                                let idx = pending_gpu.len();
                                pending_gpu.push(Some(input));
                                pending_gpu_idx.insert(key, idx);
                                pending_gpu_raw_bytes = pending_gpu_raw_bytes.saturating_add(len);
                                gpu_seen.insert(key, Some(b3));
                            }
                        }
                    }
                }
            }
        }
    }

    // Flush final partial GPU & CPU shards and write compact `.pgbf` facts pack.
    flush_gpu_shard(
        &mut pending_gpu,
        &mut pending_gpu_idx,
        &mut pending_gpu_raw_bytes,
        &mut gpu_shard_seq,
        &mut report,
    )?;
    flush_cpu_shard(
        &mut pending_cpu,
        &mut pending_cpu_raw_bytes,
        &mut cpu_shard_seq,
        &mut report,
    )?;

    let source_digest = *digest_hasher.finalize().as_bytes();
    if !bvh_facts.is_empty() {
        let bvh_path = config
            .pieces_dir
            .join(format!("{}_bvh.pgbf", config.pack_prefix));
        let rep = bake_bvh_facts_pack(&bvh_facts, &bvh_path, source_digest)?;
        report.bvh_facts_extracted = rep.entry_count;
        report.bvh_bytes_skipped = rep.skipped_bvh_bytes;
        report.bvh_pack_bytes = rep.file_bytes;
        report.bvh_pack_path = Some(rep.path);
    }

    Ok(report)
}

#[cfg(test)]
mod pgpc_tests {
    use std::ffi::c_void;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::ptr;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::time::Instant;

    use crate::ds_codec::abi::{
        Guid, HRESULT, IDStorageCompressionCodecRaw, IDStorageCompressionCodecVtbl, S_OK,
    };

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("pegasus-pgpc-{tag}-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn geom_pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add(((i / 12).wrapping_mul(29) ^ (i & 0xF)) as u8))
            .collect()
    }

    // Minimal deterministic mock DirectStorage codec verifying Zstd/GDeflate wire paths
    // even on hosts without dstorage.dll installed.
    #[repr(C)]
    struct MockDsCodec {
        raw: IDStorageCompressionCodecRaw,
        refs: AtomicU32,
        xor_mask: u8,
    }

    unsafe extern "system" fn mock_qi(
        _: *mut IDStorageCompressionCodecRaw,
        _: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if !ppv.is_null() {
            unsafe { *ppv = ptr::null_mut() };
        }
        -0x7FFF_BFFE
    }
    unsafe extern "system" fn mock_add_ref(this: *mut IDStorageCompressionCodecRaw) -> u32 {
        unsafe {
            (*this.cast::<MockDsCodec>())
                .refs
                .fetch_add(1, Ordering::AcqRel)
                + 1
        }
    }
    unsafe extern "system" fn mock_release(this: *mut IDStorageCompressionCodecRaw) -> u32 {
        unsafe {
            (*this.cast::<MockDsCodec>())
                .refs
                .fetch_sub(1, Ordering::AcqRel)
                - 1
        }
    }
    unsafe extern "system" fn mock_bound(_: *mut IDStorageCompressionCodecRaw, n: usize) -> usize {
        n + 8
    }
    unsafe extern "system" fn mock_compress(
        this: *mut IDStorageCompressionCodecRaw,
        src: *const c_void,
        src_len: usize,
        _level: i32,
        dst: *mut c_void,
        dst_cap: usize,
        out_len: *mut usize,
    ) -> HRESULT {
        let mask = unsafe { (*this.cast::<MockDsCodec>()).xor_mask };
        let needed = src_len + 4;
        if dst_cap < needed {
            return -0x7FF8_FF86;
        }
        let s = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), src_len) };
        let d = unsafe { std::slice::from_raw_parts_mut(dst.cast::<u8>(), needed) };
        d[0..4].copy_from_slice(&0x5047_5043u32.to_le_bytes());
        for (o, &b) in d[4..].iter_mut().zip(s.iter()) {
            *o = b ^ mask;
        }
        unsafe { *out_len = needed };
        S_OK
    }
    unsafe extern "system" fn mock_decompress(
        this: *mut IDStorageCompressionCodecRaw,
        src: *const c_void,
        src_len: usize,
        dst: *mut c_void,
        dst_cap: usize,
        out_len: *mut usize,
    ) -> HRESULT {
        if src_len < 4 {
            return -0x7FF8_FFA9;
        }
        let mask = unsafe { (*this.cast::<MockDsCodec>()).xor_mask };
        let s = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), src_len) };
        if s[0..4] != 0x5047_5043u32.to_le_bytes() {
            return -0x7FF8_FFA9;
        }
        let plain = src_len - 4;
        if dst_cap < plain {
            return -0x7FF8_FF86;
        }
        let d = unsafe { std::slice::from_raw_parts_mut(dst.cast::<u8>(), plain) };
        for (o, &b) in d.iter_mut().zip(s[4..].iter()) {
            *o = b ^ mask;
        }
        unsafe { *out_len = plain };
        S_OK
    }

    static MOCK_VTBL: IDStorageCompressionCodecVtbl = IDStorageCompressionCodecVtbl {
        query_interface: mock_qi,
        add_ref: mock_add_ref,
        release: mock_release,
        compress_buffer: mock_compress,
        decompress_buffer: mock_decompress,
        compress_buffer_bound: mock_bound,
    };

    #[test]
    fn skipped_codec_entries_are_not_healthy() {
        let report = PiecesDirectoryVerifyReport {
            packs_total: 1,
            valid_packs: 1,
            total_entries: 3,
            verified_entries: 2,
            ..Default::default()
        };
        assert!(!report.is_healthy());
        assert!(PiecesDirectoryVerifyReport::default().is_healthy());
    }

    #[test]
    fn raw_zstd_and_gdeflate_roundtrip_alignment_and_o1_lookup() {
        let dir = TempDir::new("roundtrip");
        let mesh_a = geom_pattern(32_768, 0x11);
        let mesh_b = geom_pattern(193, 0x42); // non-64B size tests alignment padding!
        let mesh_c = geom_pattern(65_537, 0x9A);

        let inputs = vec![
            PieceBakeInput::new(0x01, mesh_a.clone()),
            PieceBakeInput::new(0x02, mesh_b.clone()),
            PieceBakeInput::new(0x08, mesh_c.clone()),
            // Exact duplicate must deduplicate cleanly without error.
            PieceBakeInput::new(0x01, mesh_a.clone()),
        ];

        // 1. Raw roundtrip + 64B payload alignment + O(1) lookup.
        let raw_path = dir.0.join("pieces_raw.pgpc");
        let rep = bake_piece_pack(
            &inputs,
            &raw_path,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x5A; 32],
            None,
        )
        .expect("bake raw pgpc");
        assert_eq!(rep.entry_count, 3);
        assert_eq!(rep.deduplicated_count, 1);
        assert_eq!(rep.effective_codec, PgpcCodec::Raw);
        assert!(rep.file_bytes.is_multiple_of(PGPC_ALIGN));

        let pack = PgpcPack::open(&raw_path).expect("open raw pgpc");
        assert_eq!(pack.header().magic, PGPC_MAGIC);
        assert_eq!(pack.header().version, PGPC_VERSION);
        assert_eq!(
            pack.header().flags & FLAG_DS_ALIGNED_64B,
            FLAG_DS_ALIGNED_64B
        );
        assert_eq!(pack.header().flags & FLAG_HAS_RAW, FLAG_HAS_RAW);
        assert_eq!(pack.entry_count(), 3);
        for entry in pack.entries() {
            assert!(
                entry.payload_offset.is_multiple_of(PGPC_ALIGN),
                "payload offset {} must be 64B aligned",
                entry.payload_offset
            );
            assert_eq!(entry.codec_kind().unwrap(), PgpcCodec::Raw);
        }

        let k_a = PgpcKey::from_bytes(&mesh_a, 0x01).unwrap();
        let k_b = PgpcKey::from_bytes(&mesh_b, 0x02).unwrap();
        let k_c = PgpcKey::from_bytes(&mesh_c, 0x08).unwrap();
        assert_eq!(
            pack.read_entry_decoded(pack.lookup_key(k_a).unwrap(), None)
                .unwrap(),
            mesh_a
        );
        assert_eq!(
            pack.read_entry_decoded(pack.lookup_key(k_b).unwrap(), None)
                .unwrap(),
            mesh_b
        );
        assert_eq!(
            pack.read_entry_decoded(pack.lookup_key(k_c).unwrap(), None)
                .unwrap(),
            mesh_c
        );
        // Wrong bind_flags rejected by lookup_key.
        assert!(
            pack.lookup_key(PgpcKey::new(k_a.content_hash, k_a.raw_size, 0x99))
                .is_none()
        );
        let ver = verify_piece_pack(&raw_path, None).expect("verify raw pgpc");
        assert_eq!(ver.verified_entries, 3);
        assert_eq!(ver.skipped_gpu_only_entries, 0);

        // 2. Zstd + GDeflate wire roundtrip via mock DirectStorage COM codec (always runs).
        for (codec, mask, flag) in [
            (PgpcCodec::Zstd, 0xA5u8, FLAG_HAS_ZSTD),
            (PgpcCodec::GDeflate, 0x3Cu8, FLAG_HAS_GDEFLATE),
        ] {
            let mut mock = Box::new(MockDsCodec {
                raw: IDStorageCompressionCodecRaw { vtbl: &MOCK_VTBL },
                refs: AtomicU32::new(1),
                xor_mask: mask,
            });
            let mut inst = unsafe { DsCodecInstance::from_raw(ptr::addr_of_mut!(mock.raw), None) };
            let out_path = dir.0.join(format!("pieces_mock_{}.pgpc", codec.as_str()));
            let rep_c = bake_piece_pack_with_instance(
                &inputs,
                &out_path,
                codec,
                CompressionLevel::Default,
                [0x77; 32],
                Some(&mut inst),
            )
            .expect("bake mock compressed pgpc");
            assert_eq!(rep_c.effective_codec, codec);
            assert!(rep_c.file_bytes.is_multiple_of(PGPC_ALIGN));

            let loaded = PgpcPack::open(&out_path).expect("open compressed pgpc");
            assert_eq!(loaded.header().flags & flag, flag);
            for e in loaded.entries() {
                assert!(e.payload_offset.is_multiple_of(PGPC_ALIGN));
                assert_eq!(e.codec_kind().unwrap(), codec);
            }
            let e_a = loaded.lookup_key(k_a).unwrap();
            let restored_a = loaded
                .read_entry_decoded_with_instance(e_a, Some(&mut inst))
                .expect("decode compressed entry");
            assert_eq!(restored_a, mesh_a);
            let ver_c = verify_piece_pack_with_instance(&out_path, Some(&mut inst))
                .expect("verify compressed pack");
            assert_eq!(ver_c.verified_entries, 3);
            // A real decoder cannot validate our mock wire format. Without a
            // decoder the public strict verifier must still refuse success.
            assert!(verify_piece_pack(&out_path, None).is_err());
            let report = verify_pieces_directory(&dir.0, None);
            assert!(!report.is_healthy());
            assert_eq!(report.valid_packs, 1); // only the raw pack
            drop(inst);
            assert_eq!(mock.refs.load(Ordering::Acquire), 0);
        }

        // 3. Live DirectStorage 1.4.0 Zstd + GDeflate roundtrip whenever dstorage.dll exposes that codec!
        if let Ok(module) = DsCodecModule::load() {
            for codec in [PgpcCodec::Zstd, PgpcCodec::GDeflate] {
                let ds_fmt = codec.as_ds_codec().expect("Zstd/GDeflate");
                if module.create_codec(ds_fmt, 1).is_err() {
                    continue;
                }
                let p = dir.0.join(format!("pieces_live_{}.pgpc", codec.as_str()));
                let rep_l = bake_piece_pack(
                    &inputs,
                    &p,
                    codec,
                    CompressionLevel::Default,
                    [0xCC; 32],
                    Some(&module),
                )
                .expect("bake live DS pgpc");
                assert_eq!(rep_l.effective_codec, codec);
                let pack_l = PgpcPack::open(&p).expect("open live DS pgpc");
                let restored = pack_l
                    .read_entry_decoded(pack_l.lookup_key(k_c).unwrap(), Some(&module))
                    .expect("decode live DS pgpc");
                assert_eq!(restored, mesh_c);
                let ver_l = verify_piece_pack(&p, Some(&module)).expect("verify live DS pgpc");
                assert_eq!(ver_l.verified_entries, 3);
            }
        }
    }

    #[test]
    fn bit_flip_corruption_in_header_index_and_payload_is_rejected() {
        let dir = TempDir::new("corrupt");
        let path = dir.0.join("valid.pgpc");
        let mesh = geom_pattern(4096, 0x33);
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh)],
            &path,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x12; 32],
            None,
        )
        .unwrap();

        // 1. Corrupt magic.
        let bad_magic = dir.0.join("bad_magic.pgpc");
        fs::copy(&path, &bad_magic).unwrap();
        {
            let mut f = OpenOptions::new().write(true).open(&bad_magic).unwrap();
            f.write_all(b"NOPE0001").unwrap();
        }
        assert!(matches!(
            PgpcPack::open(&bad_magic),
            Err(HyperionError::InvalidMagic { .. })
        ));

        // 2. Flip 1 bit in index table -> header BLAKE3 catches it.
        let bad_index = dir.0.join("bad_index.pgpc");
        fs::copy(&path, &bad_index).unwrap();
        {
            let mut raw = fs::read(&bad_index).unwrap();
            raw[PGPC_HEADER_SIZE + 20] ^= 0x01;
            fs::write(&bad_index, raw).unwrap();
        }
        assert!(matches!(
            PgpcPack::open(&bad_index),
            Err(HyperionError::HeaderChecksumMismatch { .. })
        ));

        // 3. Flip 1 bit in payload -> full BLAKE3 payload check catches it!
        let bad_payload = dir.0.join("bad_payload.pgpc");
        fs::copy(&path, &bad_payload).unwrap();
        let pack_orig = PgpcPack::open(&path).unwrap();
        let pay_off = pack_orig.entries()[0].payload_offset as usize;
        {
            let mut raw = fs::read(&bad_payload).unwrap();
            raw[pay_off + 123] ^= 0x80;
            fs::write(&bad_payload, raw).unwrap();
        }
        let opened_bad =
            PgpcPack::open(&bad_payload).expect("header still valid before payload read");
        assert!(matches!(
            opened_bad.read_entry_decoded(&opened_bad.entries()[0], None),
            Err(HyperionError::PieceChecksumMismatch { .. })
        ));
        assert!(matches!(
            verify_piece_pack(&bad_payload, None),
            Err(HyperionError::PieceChecksumMismatch { .. })
        ));
    }

    #[test]
    fn duplicate_conflicting_hashes_rejected_in_baker_and_cross_pack_store() {
        let dir = TempDir::new("collisions");

        // 1. Inside a single pack: same (content_hash, raw_size) with DIFFERENT bytes -> error!
        let conflicting = vec![
            PieceBakeInput::with_explicit_hash(0xDEAD_BEEF, 0x01, vec![0xAA; 1024]),
            PieceBakeInput::with_explicit_hash(0xDEAD_BEEF, 0x01, vec![0xBB; 1024]),
        ];
        let err = bake_piece_pack(
            &conflicting,
            &dir.0.join("conflict.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0; 32],
            None,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            HyperionError::DuplicatePieceHash {
                content_hash: 0xDEAD_BEEF,
                raw_size: 1024
            }
        ));
        assert!(!dir.0.join("conflict.pgpc").exists());

        // 2. Across two packs in PiecePackStore: conflicting hash disqualified, unique keys stay O(1)!
        let unique_mesh = geom_pattern(2048, 0x55);
        let unique_key = PgpcKey::from_bytes(&unique_mesh, 0x01).unwrap();
        bake_piece_pack(
            &[
                PieceBakeInput::with_explicit_hash(0xCAFE_0001, 0x01, vec![0x11; 512]),
                PieceBakeInput::new(0x01, unique_mesh.clone()),
            ],
            &dir.0.join("pack_a.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [1; 32],
            None,
        )
        .unwrap();
        bake_piece_pack(
            &[PieceBakeInput::with_explicit_hash(
                0xCAFE_0001,
                0x01,
                vec![0x22; 512],
            )],
            &dir.0.join("pack_b.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [2; 32],
            None,
        )
        .unwrap();

        let store = PiecePackStore::open_optional(&dir.0).expect("open store");
        assert_eq!(store.pack_count(), 2);
        assert_eq!(store.conflicting_key_count(), 1);
        assert_eq!(store.total_entries(), 1);
        assert!(store.lookup(0xCAFE_0001, 512).is_none());
        let (p, e) = store.lookup_key(unique_key).expect("unique key hits O(1)");
        assert_eq!(p.read_entry_decoded(e, None).unwrap(), unique_mesh);
    }

    #[test]
    fn open_optional_zero_bake_empty_and_missing_dirs_are_instant_and_atomic_overwrite_works() {
        let dir = TempDir::new("zero-bake");
        let missing = dir.0.join("does_not_exist");

        let t0 = Instant::now();
        let s_missing = PiecePackStore::open_optional(&missing).unwrap();
        assert!(s_missing.is_empty());
        assert_eq!(s_missing.pack_count(), 0);
        assert_eq!(s_missing.total_entries(), 0);
        assert!(s_missing.lookup(0x1234, 64).is_none());
        assert!(t0.elapsed().as_millis() < 50);

        let empty_dir = dir.0.join("empty_pieces");
        fs::create_dir_all(&empty_dir).unwrap();
        let s_empty = PiecePackStore::open_optional(&empty_dir).unwrap();
        assert!(s_empty.is_empty());
        assert_eq!(s_empty.pack_count(), 0);

        // Atomic write leaves zero leftover `.tmp.*` files and safely overwrites existing pack.
        let target = empty_dir.join("world.pgpc");
        let v1 = vec![PieceBakeInput::new(0x01, geom_pattern(1024, 1))];
        let v2 = vec![
            PieceBakeInput::new(0x01, geom_pattern(1024, 2)),
            PieceBakeInput::new(0x02, geom_pattern(2048, 3)),
        ];
        bake_piece_pack(
            &v1,
            &target,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [1; 32],
            None,
        )
        .unwrap();
        bake_piece_pack(
            &v2,
            &target,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [2; 32],
            None,
        )
        .unwrap();

        let files: Vec<_> = fs::read_dir(&empty_dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec!["world.pgpc".to_owned()]);
        let reopened = PgpcPack::open(&target).unwrap();
        assert_eq!(reopened.entry_count(), 2);
    }

    #[test]
    fn staged_coverage_distinguishes_absent_matched_and_new_captures() {
        let dir = TempDir::new("staged");
        let cap = dir.0.join("captures");
        let pack = dir.0.join("mesh.pgpc");
        let input = PieceBakeInput::new(1, vec![3; 8192]);
        bake_piece_pack(
            &[input],
            &pack,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0; 32],
            None,
        )
        .unwrap();
        let estimate =
            || PieceBakeEstimate::for_launcher_staged(PgpcCodec::Raw, Some(&dir.0), Some(&cap));
        assert_eq!(estimate().additional_bytes_needed, 0);
        fs::create_dir(&cap).unwrap();
        fs::write(cap.join("new_bind01.bin"), [3; 512]).unwrap();
        assert!(estimate().additional_bytes_needed > 0);
        fs::write(cap.join("new_bind01.bin"), [3; 8192]).unwrap();
        fs::copy(&pack, cap.join("duplicate.pgpc")).unwrap();
        assert_eq!(estimate().additional_bytes_needed, 0);
        fs::write(cap.join("bad.pgpc"), b"bad index").unwrap();
        assert!(estimate().additional_bytes_needed > 0);
    }

    #[test]
    fn piece_bake_estimate_computes_accurate_exact_and_launcher_footprints() {
        let dir = TempDir::new("estimate");
        let inputs = vec![
            PieceBakeInput::new(0x01, geom_pattern(65_536, 0x10)),
            PieceBakeInput::new(0x02, geom_pattern(131_072, 0x20)),
        ];
        let est_raw = PieceBakeEstimate::from_inputs(&inputs, PgpcCodec::Raw);
        let est_gd = PieceBakeEstimate::from_inputs(&inputs, PgpcCodec::GDeflate);
        let est_zstd = PieceBakeEstimate::from_inputs(&inputs, PgpcCodec::Zstd);

        assert!(est_raw.is_exact_input_estimate);
        assert_eq!(est_raw.entry_count, 2);
        assert_eq!(est_raw.raw_bytes, 65_536 + 131_072);
        assert!(est_zstd.estimated_pack_bytes < est_gd.estimated_pack_bytes);
        assert!(est_gd.estimated_pack_bytes < est_raw.estimated_pack_bytes);

        // Actual Raw file bytes must match `from_inputs(..., Raw)` exactly!
        let out = dir.0.join("exact.pgpc");
        let rep = bake_piece_pack(
            &inputs,
            &out,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0xAB; 32],
            None,
        )
        .unwrap();
        assert_eq!(rep.file_bytes, est_raw.estimated_pack_bytes);

        // Launcher estimate accounts for existing `.pgpc` pack bytes cleanly.
        let launcher_absent = PieceBakeEstimate::for_launcher(PgpcCodec::Zstd, None);
        let launcher_with_pack = PieceBakeEstimate::for_launcher(PgpcCodec::Zstd, Some(&dir.0));
        assert_eq!(launcher_absent.existing_pack_count, 0);
        assert_eq!(launcher_with_pack.existing_pack_count, 1);
        assert_eq!(launcher_with_pack.existing_pack_bytes, rep.file_bytes);
        assert_eq!(
            launcher_with_pack.additional_bytes_needed,
            launcher_absent
                .estimated_pack_bytes
                .saturating_sub(rep.file_bytes)
        );

        // Staged Launcher estimate reports 0 B additional when no captures are staged, and real
        // bytes once captures exist in `<pieces_dir>/captures`.
        let cap_dir = dir.0.join("captures");
        let staged_empty =
            PieceBakeEstimate::for_launcher_staged(PgpcCodec::Zstd, Some(&dir.0), Some(&cap_dir));
        assert_eq!(staged_empty.additional_bytes_needed, 0);
        assert_eq!(staged_empty.existing_pack_count, 1);

        fs::create_dir_all(&cap_dir).unwrap();
        fs::write(cap_dir.join("mesh_01_bind01.bin"), vec![0x5A; 1 << 20]).unwrap();
        let staged_present =
            PieceBakeEstimate::for_launcher_staged(PgpcCodec::Zstd, None, Some(&cap_dir));
        assert!(staged_present.additional_bytes_needed > 0);
        assert_eq!(staged_present.raw_bytes, 1 << 20);
        assert!(staged_present.is_exact_input_estimate);
    }

    #[test]
    fn pgpc_open_rejects_forged_header_flags_even_with_valid_header_blake3() {
        let dir = TempDir::new("forged-flags");
        let pack_path = dir.0.join("valid_raw.pgpc");
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, geom_pattern(4096, 0x33))],
            &pack_path,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x55; 32],
            None,
        )
        .unwrap();
        let base_bytes = fs::read(&pack_path).unwrap();
        let orig_hdr = PgpcHeader::from_bytes(base_bytes[..PGPC_HEADER_SIZE].try_into().unwrap());
        let entries_end = (orig_hdr.index_offset
            + u64::from(orig_hdr.entry_count) * PGPC_ENTRY_SIZE as u64)
            as usize;
        let entries_slice = &base_bytes[orig_hdr.index_offset as usize..entries_end];

        for (tag, bad_flags) in [
            ("missing_align_64b", FLAG_HAS_RAW),
            (
                "unknown_flag_bit",
                FLAG_DS_ALIGNED_64B | FLAG_HAS_RAW | 0x8000,
            ),
            (
                "wrong_codec_gdeflate",
                FLAG_DS_ALIGNED_64B | FLAG_HAS_GDEFLATE,
            ),
            (
                "extra_codec_zstd",
                FLAG_DS_ALIGNED_64B | FLAG_HAS_RAW | FLAG_HAS_ZSTD,
            ),
        ] {
            let mut mutated = base_bytes.clone();
            let mut hdr = orig_hdr;
            hdr.flags = bad_flags;
            hdr.header_blake3 = hdr.compute_index_digest(entries_slice);
            mutated[..PGPC_HEADER_SIZE].copy_from_slice(&hdr.to_bytes());
            let bad_path = dir.0.join(format!("{tag}.pgpc"));
            fs::write(&bad_path, &mutated).unwrap();
            let err = PgpcPack::open(&bad_path).unwrap_err();
            assert!(
                matches!(err, HyperionError::CorruptLayout { .. }),
                "expected CorruptLayout for {tag}, got {err:?}"
            );
        }
    }

    #[test]
    fn offline_rpf9_bake_produces_verified_pgpc_lz4_pglz_and_bvh_facts_packs() {
        use crate::rpf9::{SyntheticRpf9Resource, write_synthetic_rpf9};

        let dir = TempDir::new("offline-rpf9");
        let game_dir = dir.0.join("game");
        let pieces_dir = dir.0.join("pieces");
        fs::create_dir_all(&game_dir).unwrap();

        let cpu_chunk = geom_pattern(32_768, 0x22);
        let gpu_chunk_a = geom_pattern(16_384, 0x44);
        // Two colliding 768 B sampled-window GPU chunks must be pre-filtered offline!
        let coll_a = geom_pattern(8192, 0x88);
        let mut coll_b = coll_a.clone();
        coll_b[2048] ^= 0xFF;
        assert_eq!(
            compute_piece_content_hash(&coll_a, 0x01),
            compute_piece_content_hash(&coll_b, 0x01)
        );

        let bvh_cpu = vec![0x00u8; 0xD0];
        let mut bvh_gpu = vec![0xCCu8; 32_768];
        bvh_gpu[0x100..0x104].copy_from_slice(&0x8102_0006u32.to_le_bytes());
        bvh_gpu[0x10C..0x110].copy_from_slice(&0x0000_124Au32.to_le_bytes());
        bvh_gpu[0x134..0x138].copy_from_slice(&0x0000_1C80u32.to_le_bytes());

        write_synthetic_rpf9(
            &game_dir.join("world_city.rpf"),
            &[
                SyntheticRpf9Resource {
                    entry_hash: 0xAA01,
                    resource_version: 0x02,
                    cpu_chunks: vec![cpu_chunk.clone()],
                    gpu_chunks: vec![gpu_chunk_a.clone()],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0xAA02,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(4096, 0x55)],
                    gpu_chunks: vec![coll_a],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0xAA03,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(4096, 0x66)],
                    gpu_chunks: vec![coll_b],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0xBB01,
                    resource_version: 0x11,
                    cpu_chunks: vec![bvh_cpu.clone()],
                    gpu_chunks: vec![bvh_gpu],
                },
            ],
        )
        .unwrap();

        let mut cfg = Rpf9OfflineBakeConfig::new(game_dir, pieces_dir.clone());
        cfg.gpu_codec = PgpcCodec::Raw; // deterministic zero-DLL verification
        let report = bake_rpf9_offline(&cfg, None).expect("offline rpf9 bake");
        assert_eq!(report.archives_scanned, 1);
        assert_eq!(report.resources_decoded, 4);
        assert_eq!(report.gpu_chunks_baked, 1);
        assert_eq!(report.gpu_collisions_filtered, 1);
        assert_eq!(report.cpu_chunks_baked, 4);
        assert_eq!(report.bvh_facts_extracted, 1);
        assert_eq!(report.bvh_bytes_skipped, 32_768);
        assert!(report.bvh_pack_bytes < 512, "BVH facts pack must stay tiny");

        // Verify .pgpc backward compatibility and exact payload.
        let store = PiecePackStore::open_optional(&pieces_dir).unwrap();
        assert_eq!(store.pack_count(), 1);
        assert_eq!(store.total_entries(), 1);
        let key_a = PgpcKey::from_bytes(&gpu_chunk_a, 0x01).unwrap();
        let (p, e) = store
            .lookup_key(key_a)
            .expect("offline baked GPU piece hit");
        assert_eq!(p.read_entry_decoded(e, None).unwrap(), gpu_chunk_a);

        // Verify .pglz LZ4 HC4 CPU chunk pack compresses & round-trips bit-exact.
        let pglz = PglzPack::open(report.cpu_pack_path.as_ref().unwrap()).unwrap();
        let arch_id = archive_id_from_name("world_city.rpf");
        let ce = pglz
            .lookup(PglzKey {
                archive_id: arch_id,
                entry_hash: 0xAA01,
                chunk_index: 0,
            })
            .expect("CPU chunk entry");
        assert_eq!(ce.codec_kind().unwrap(), PglzCodec::Lz4Hc4);
        assert!(ce.stored_size < ce.raw_size);
        assert_eq!(pglz.read_entry_decoded(ce).unwrap(), cpu_chunk);

        // Verify .pgbf 3-word BVH header facts pack.
        let pgbf = PgbfPack::open(report.bvh_pack_path.as_ref().unwrap()).unwrap();
        let be = pgbf.lookup(arch_id, 0xBB01).expect("BVH facts entry");
        assert_eq!(be.header_words, [0x8102_0006, 0x0000_124A, 0x0000_1C80]);
        assert_eq!(be.skipped_bvh_bytes, 32_768);

        // Directory verification must pass healthy AND track companion pack counts consistently!
        let v_ok = verify_pieces_directory(&pieces_dir, None);
        assert!(v_ok.is_healthy(), "expected healthy dir: {:?}", v_ok.errors);
        assert_eq!(v_ok.packs_total, 3);
        assert_eq!(v_ok.valid_packs, 3);
        assert_eq!(v_ok.corrupt_packs, 0);
        assert_eq!(v_ok.valid_packs + v_ok.corrupt_packs, v_ok.packs_total);

        let mut bad_pgbf = fs::read(report.bvh_pack_path.as_ref().unwrap()).unwrap();
        bad_pgbf[PGBF_HEADER_SIZE + 10] ^= 0xFF;
        fs::write(report.bvh_pack_path.as_ref().unwrap(), bad_pgbf).unwrap();
        let v_bad = verify_pieces_directory(&pieces_dir, None);
        assert!(!v_bad.is_healthy());
        assert_eq!(v_bad.packs_total, 3);
        assert_eq!(v_bad.valid_packs, 2);
        assert_eq!(v_bad.corrupt_packs, 1);
    }

    #[test]
    fn offline_rpf9_bake_flushes_bounded_shards_and_filters_unservable_gpu_sizes() {
        use crate::rpf9::{SyntheticRpf9Resource, write_synthetic_rpf9};

        let dir = TempDir::new("bounded-shards");
        let game_dir = dir.0.join("game");
        let pieces_dir = dir.0.join("pieces");
        fs::create_dir_all(&game_dir).unwrap();

        let small_gpu = geom_pattern(4_096, 0x10); // < 8 KiB -> skipped!
        let huge_gpu = vec![0x22u8; PGPC_MAX_SERVABLE_BYTES + 16]; // > 4 MiB -> skipped!
        let valid_a = geom_pattern(16_384, 0x31);
        let valid_b = geom_pattern(16_384, 0x52);
        let valid_c = geom_pattern(16_384, 0x73);

        write_synthetic_rpf9(
            &game_dir.join("sharded_world.rpf"),
            &[
                SyntheticRpf9Resource {
                    entry_hash: 0x01,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(16_384, 0xA1)],
                    gpu_chunks: vec![small_gpu],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x02,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(16_384, 0xA2)],
                    gpu_chunks: vec![valid_a.clone()],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x03,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(16_384, 0xA3)],
                    gpu_chunks: vec![valid_b.clone()],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x04,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(16_384, 0xA4)],
                    gpu_chunks: vec![valid_c.clone()],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x05,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_pattern(16_384, 0xA5)],
                    gpu_chunks: vec![huge_gpu],
                },
            ],
        )
        .unwrap();

        let mut cfg = Rpf9OfflineBakeConfig::new(game_dir, pieces_dir.clone());
        cfg.gpu_codec = PgpcCodec::Raw;
        cfg.max_shard_raw_bytes = 24 * 1024; // forces multiple bounded shards!
        let report = bake_rpf9_offline(&cfg, None).expect("bounded sharded bake");

        assert_eq!(report.gpu_chunks_baked, 3);
        assert_eq!(report.gpu_chunks_skipped_size, 2);
        assert!(
            report.gpu_pack_paths.len() >= 2,
            "expected multi-shard GPU packs"
        );
        assert!(
            report.cpu_pack_paths.len() >= 2,
            "expected multi-shard CPU packs"
        );

        // PiecePackStore mounts all numbered GPU shards seamlessly.
        let store = PiecePackStore::open_optional(&pieces_dir).unwrap();
        assert_eq!(store.pack_count(), report.gpu_pack_paths.len());
        assert_eq!(store.total_entries(), 3);
        for mesh in [&valid_a, &valid_b, &valid_c] {
            let k = PgpcKey::from_bytes(mesh, 0x01).unwrap();
            let (p, e) = store.lookup_key(k).expect("piece found across shards");
            assert_eq!(p.read_entry_decoded(e, None).unwrap(), *mesh);
        }

        // Companion-only verification reports accurate `packs_total == valid_packs`.
        let comp_only = TempDir::new("companion-only-verify");
        fs::copy(&report.cpu_pack_paths[0], comp_only.0.join("cpu_only.pglz")).unwrap();
        let vr = verify_pieces_directory(&comp_only.0, None);
        assert!(vr.is_healthy());
        assert_eq!(vr.packs_total, 1);
        assert_eq!(vr.valid_packs, 1);
        assert_eq!(vr.corrupt_packs, 0);
        assert!(vr.verified_entries > 0);
    }

    #[test]
    fn piece_pack_store_lookup_verified_resolves_cross_pack_sampled_key_collisions() {
        let dir = TempDir::new("lookup-verified");
        let mesh_x = geom_pattern(8192, 0x11);
        let mut mesh_y = mesh_x.clone();
        mesh_y[3072] ^= 0xFF;
        let key = PgpcKey::from_bytes(&mesh_x, 0x01).unwrap();
        assert_eq!(key, PgpcKey::from_bytes(&mesh_y, 0x01).unwrap());

        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh_x.clone())],
            &dir.0.join("pack_x.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [1; 32],
            None,
        )
        .unwrap();
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh_y.clone())],
            &dir.0.join("pack_y.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [2; 32],
            None,
        )
        .unwrap();

        let store = PiecePackStore::open_optional(&dir.0).unwrap();
        assert!(store.is_conflicting_key(key.content_hash, key.raw_size));
        assert!(store.lookup_key(key).is_none());

        let b3_x = *blake3::hash(&mesh_x).as_bytes();
        let b3_y = *blake3::hash(&mesh_y).as_bytes();
        let (px, ex) = store.lookup_verified(key, &b3_x).expect("resolve mesh_x");
        let (py, ey) = store.lookup_verified(key, &b3_y).expect("resolve mesh_y");
        assert_eq!(px.read_entry_decoded(ex, None).unwrap(), mesh_x);
        assert_eq!(py.read_entry_decoded(ey, None).unwrap(), mesh_y);
        assert!(store.lookup_verified(key, &[0xFF; 32]).is_none());
    }
}
