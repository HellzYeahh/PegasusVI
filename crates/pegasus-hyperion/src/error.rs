//! Error types for the PegasusVI Hyperion `.pgtx` archive format and baker.

use std::path::PathBuf;

use thiserror::Error;

/// Failure modes produced while reading, validating, or baking `.pgtx` packs.
#[derive(Debug, Error)]
pub enum HyperionError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid .pgtx magic in {path} (expected PGTX0001)")]
    InvalidMagic { path: PathBuf },

    #[error("unsupported .pgtx version {version} in {path}")]
    UnsupportedVersion { path: PathBuf, version: u32 },

    #[error("corrupt .pgtx header or index checksum in {path}")]
    HeaderChecksumMismatch { path: PathBuf },

    #[error(
        "truncated or size-mismatched .pgtx archive {path}: expected {expected} B, got {actual} B"
    )]
    SizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },

    #[error("invalid .pgtx structural layout in {path}: {reason}")]
    CorruptLayout { path: PathBuf, reason: &'static str },

    #[error("unsupported DXGI format {dxgi_format}")]
    UnsupportedDxgiFormat { dxgi_format: u32 },

    #[error("unsupported compression codec tag {tag}")]
    UnsupportedCodec { tag: u8 },

    #[error("unsupported layout kind tag {tag}")]
    UnsupportedLayoutKind { tag: u8 },

    #[error(
        "cannot CPU-decode GPU-only GDeflate payload; submit via DirectStorage or read raw bytes"
    )]
    GpuOnlyGDeflatePayload,

    #[error(
        "cannot CPU-decode GPU-only Zstd payload without DirectStorage codec; submit via DirectStorage or decode via DsCodec"
    )]
    GpuOnlyZstdPayload,

    #[error("DirectStorage compression codec error: {message}")]
    DsCodec { message: String },

    #[error("invalid retail .ttpf archive {path}: {reason}")]
    InvalidTtpf { path: PathBuf, reason: String },

    #[error("zlib compression/decompression failed: {reason}")]
    Zlib { reason: &'static str },

    #[error("LZ4 HC4 block decompression failed: {reason}")]
    Lz4 { reason: &'static str },

    #[error("retail PE verification failed for {path}: {reason}")]
    InvalidRetailPe { path: PathBuf, reason: String },

    #[error("invalid retail .rpf archive {path}: {reason}")]
    InvalidRpf9 { path: PathBuf, reason: String },

    #[error("Xbox BCPack decode failed for BC{bc_format}: {message}")]
    BcPackDecode { bc_format: u8, message: String },

    #[error("Xbox GFX10.3 texture detile failed: {message}")]
    Detile { message: String },

    #[error("invalid texture geometry or source buffer size: {reason}")]
    InvalidTextureInput { reason: String },

    #[error(
        "duplicate texture key ({archive_id:#018x}, {entry_hash:#018x}, mip={mip_level}, slice={array_slice})"
    )]
    DuplicateEntryKey {
        archive_id: u64,
        entry_hash: u64,
        mip_level: u16,
        array_slice: u16,
    },

    #[error(
        "conflicting duplicate piece hash ({content_hash:#018x}, raw_size={raw_size} B) with differing BLAKE3 payload"
    )]
    DuplicatePieceHash { content_hash: u64, raw_size: u32 },

    #[error(
        "piece payload BLAKE3 checksum mismatch in {path} for hash {content_hash:#018x} ({raw_size} B)"
    )]
    PieceChecksumMismatch {
        path: PathBuf,
        content_hash: u64,
        raw_size: u32,
    },

    #[error("invalid geometry piece input: {reason}")]
    InvalidPieceInput { reason: String },

    #[error("invalid Hyperion manifest JSON: {reason}")]
    InvalidManifest { reason: String },

    #[error("invalid synthetic source bundle {path}: {reason}")]
    InvalidSourceBundle { path: PathBuf, reason: &'static str },

    #[error("bake cancelled by caller")]
    Cancelled,
}

/// Crate result alias for Hyperion operations.
pub type Result<T> = std::result::Result<T, HyperionError>;
