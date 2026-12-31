//! Clean-room `PGSP01` memory-mapped dual-heap offline shader pack.
//!
//! Replaces tens of thousands of loose `PSH4` cache files with a single
//! 64-byte-aligned memory-mapped packfile carrying `1..=4` side-by-side
//! hardware ABI sections (`NV_W32_1M`, `AMD_W64_2M`, `AMD_W32_2M`,
//! `PORTABLE_W32_1M`), each keyed by the exact 32-byte
//! [`crate::shader_cache::translator_hash`].
//!
//! # Wire Format (Little-Endian, 64-Byte Aligned)
//! - **Header (128 B):** magic `b"PGSP01\0\0"`, version `1`, `section_count`,
//!   `title_blake3`, optional `dict_offset`/`dict_len`, codec `flags`, reserved.
//! - **Section Directory (`section_count * 128 B`):** `profile_id`,
//!   `view_heap_limit`, `view_title_limit`, `abi_flags`, `translator_hash`,
//!   `entry_count`, `hash_buckets`, 64B-aligned `toc_offset` & `payload_offset`,
//!   `payload_bytes`, and `section_blake3` over TOC + payload.
//! - **Per-Section Sorted TOC (`entry_count * 64 B`):** 1 cache line per entry,
//!   strictly sorted by `(source_blake3, variant)` for `O(log N)` binary search,
//!   storing 96-bit `rule_hash` verification, stage tag, codec/feature flags,
//!   relative payload offset, compressed length, and exact `PSH4` unpacked length.
//! - **Per-Section Compressed Payloads:** SIMD-accelerated `zlib-rs` raw DEFLATE
//!   (auto-storing incompressible blobs uncompressed) decompressing straight into
//!   `PSH4` wire bytes consumed by [`crate::shader_cache::decode_wire_bytes`].
//! - **Footer (32 B):** full-file `BLAKE3` digest covering `[0..EOF - 32]`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use pegasus_shader::{Container, FourCC, HwStage};

use crate::descriptor::host::{PORTABLE_VIEWS, UNCAPPED_VIEWS, title_end};

/// Eight-byte file signature identifying a `PGSP01` shader pack.
pub const PGSP_MAGIC: [u8; 8] = *b"PGSP01\0\0";
/// Current wire format version (`2` = Compiler 6.0 / `PSH6` schema bump rejecting v3.7.0 v1 packs).
pub const PGSP_VERSION: u32 = 2;
/// Alignment in bytes for headers, section directories, TOCs, and payloads.
pub const PGSP_ALIGN: usize = 64;
/// Fixed header size in bytes (two cache lines).
pub const HEADER_BYTES: usize = 128;
/// Fixed section directory entry size in bytes (two cache lines).
pub const SECTION_DESC_BYTES: usize = 128;
/// Fixed TOC entry size in bytes (one cache line).
pub const TOC_ENTRY_BYTES: usize = 64;
/// Fixed trailing BLAKE3 checksum footer size in bytes.
pub const FOOTER_BYTES: usize = 32;
/// Maximum simultaneous ABI sections per packfile.
pub const MAX_SECTIONS: usize = 4;

/// Pack-level flag: payload blobs use `zlib-rs` RFC 1951 raw DEFLATE framing.
pub const PACK_FLAG_DEFLATE_RAW: u32 = 1 << 0;
/// Pack-level flag reserved for optional Zstd framing in future revisions.
pub const PACK_FLAG_ZSTD_FRAMED: u32 = 1 << 1;

/// Per-entry `codec_flags` bit 0: payload is raw DEFLATE compressed (0 = stored raw).
pub const ENTRY_FLAG_DEFLATE_RAW: u16 = 1 << 0;
/// Per-entry `codec_flags` bit 1: shader uses `bvh_auto` inline ray tracing.
pub const ENTRY_FLAG_HAS_BVH_AUTO: u16 = 1 << 1;
/// Per-entry `codec_flags` bit 2: shader received wave64->2xwave32 LDS sync fix.
pub const ENTRY_FLAG_HAS_LDS_FIX: u16 = 1 << 2;
/// Per-entry `codec_flags` bit 3: translation depends on diagnostics switch state.
pub const ENTRY_FLAG_DIAG_SENSITIVE: u16 = 1 << 3;

/// Per-section `abi_flags` bits describing the host translation profile.
pub const ABI_FLAG_WAVE32: u32 = 1 << 0;
pub const ABI_FLAG_HOST_FLOAT_RELAXED: u32 = 1 << 1;
pub const ABI_FLAG_DIAGNOSTICS: u32 = 1 << 2;
pub const ABI_FLAG_NATIVE_16BIT: u32 = 1 << 3;

/// Default multi-section packfile filename stored inside the shader cache directory.
pub const DEFAULT_PACK_FILENAME: &str = "shaders.pgsp";

/// Upper safety bound on a single decompressed `PSH4` blob (32 MiB).
const MAX_UNPACKED_BLOB_BYTES: usize = 32 << 20;
/// Maximum entries accepted in a single section (guards against corrupt headers).
const MAX_SECTION_ENTRIES: usize = 262_144;
/// Raw DEFLATE compression level balancing fast offline prepare and high DXIL ratio.
const DEFLATE_LEVEL: i32 = 3;

/// Supported dual-heap hardware ABI profiles stored side-by-side inside `PGSP01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum AbiProfile {
    /// NVIDIA RTX 20/30/40/50 (`1,000,000`-slot heap, Wave32, relaxed host float).
    NvW32_1M = 1,
    /// AMD RDNA 2/3/3.5/4 Windows & Linux/RADV (`2,097,152`-slot heap, Wave64).
    AmdW64_2M = 2,
    /// AMD RDNA 3/4 opt-in Wave32 (`2,097,152`-slot heap, Wave32).
    AmdW32_2M = 3,
    /// Intel Arc / generic Tier 1-2 DX12 adapters (`1,000,000`-slot heap, Wave32).
    PortableW32_1M = 4,
}

impl AbiProfile {
    /// All four supported hardware profiles in deterministic order.
    pub const ALL: [Self; 4] = [
        Self::NvW32_1M,
        Self::AmdW64_2M,
        Self::AmdW32_2M,
        Self::PortableW32_1M,
    ];

    /// Parses a wire `profile_id` back into an [`AbiProfile`].
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::NvW32_1M),
            2 => Some(Self::AmdW64_2M),
            3 => Some(Self::AmdW32_2M),
            4 => Some(Self::PortableW32_1M),
            _ => None,
        }
    }

    /// Human-readable canonical ABI tag.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::NvW32_1M => "NV_W32_1M",
            Self::AmdW64_2M => "AMD_W64_2M",
            Self::AmdW32_2M => "AMD_W32_2M",
            Self::PortableW32_1M => "PORTABLE_W32_1M",
        }
    }

    /// Descriptor heap size in slots for this hardware profile.
    pub const fn view_heap_size(self) -> u32 {
        match self {
            Self::NvW32_1M | Self::PortableW32_1M => PORTABLE_VIEWS,
            Self::AmdW64_2M | Self::AmdW32_2M => UNCAPPED_VIEWS,
        }
    }

    /// Clamp limit passed to `pegasus_shader::emit::set_view_heap_limit`.
    pub const fn view_heap_clamp(self) -> u32 {
        self.view_heap_size() - 1
    }

    /// Title view region limit (`title_end(view_heap_size)`).
    pub fn view_title_limit(self) -> u32 {
        title_end(self.view_heap_size())
    }

    /// Whether this profile compiles shaders for Wave32 execution.
    pub const fn wave32(self) -> bool {
        !matches!(self, Self::AmdW64_2M)
    }

    /// Detects the active runtime [`AbiProfile`] from current translator globals.
    pub fn detect_active() -> Self {
        let heap_limit = pegasus_shader::emit::view_heap_limit();
        let wave32 = pegasus_shader::emit::host_uses_wave32();
        let host_float = pegasus_shader::emit::host_float_bits();
        Self::classify(heap_limit, wave32, host_float)
    }

    /// Pure classifier mapping translator ABI parameters to an [`AbiProfile`].
    pub const fn classify(view_heap_limit: u32, wave32: bool, host_float_bits: u32) -> Self {
        if view_heap_limit >= UNCAPPED_VIEWS - 1 {
            if wave32 {
                Self::AmdW32_2M
            } else {
                Self::AmdW64_2M
            }
        } else if host_float_bits != 0 {
            Self::NvW32_1M
        } else {
            Self::PortableW32_1M
        }
    }
}

/// Translated shader ABI variant stored per source container digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ShaderVariant {
    /// Compiler 3.0/4.0 `space2` promoted ABI (`shader.dxil`).
    Promoted = 0,
    /// Baseline `space0`/`space1` ABI (`shader-baseline.dxil`).
    Baseline = 1,
    /// Quad-sample-masked pixel shader variant (`shader-quad-mask.dxil`).
    QuadMasked = 2,
    /// Mesh-paired NVIDIA `USER_ZERO` promoted pixel shader (`shader-mesh-ps.dxil`).
    MeshPixel = 3,
    /// Mesh-paired NVIDIA `USER_ZERO` baseline pixel shader (`shader-mesh-ps-baseline.dxil`).
    MeshPixelBaseline = 4,
    /// Mesh-paired NVIDIA `USER_ZERO` quad-masked pixel shader (`shader-mesh-ps-quad.dxil`).
    MeshPixelQuad = 5,
}

impl ShaderVariant {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Promoted),
            1 => Some(Self::Baseline),
            2 => Some(Self::QuadMasked),
            3 => Some(Self::MeshPixel),
            4 => Some(Self::MeshPixelBaseline),
            5 => Some(Self::MeshPixelQuad),
            _ => None,
        }
    }

    pub fn from_namespace(namespace: &str) -> Option<Self> {
        match namespace {
            "shader.dxil" => Some(Self::Promoted),
            "shader-baseline.dxil" => Some(Self::Baseline),
            "shader-quad-mask.dxil" => Some(Self::QuadMasked),
            "shader-mesh-ps.dxil" => Some(Self::MeshPixel),
            "shader-mesh-ps-baseline.dxil" => Some(Self::MeshPixelBaseline),
            "shader-mesh-ps-quad.dxil" => Some(Self::MeshPixelQuad),
            _ => None,
        }
    }
}

/// Identifying metadata for one ABI section inside a `PGSP01` packfile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionKey {
    pub profile: AbiProfile,
    pub view_heap_limit: u32,
    pub view_title_limit: u32,
    pub abi_flags: u32,
    pub translator_hash: [u8; 32],
}

impl SectionKey {
    /// Captures the active runtime translator configuration as a [`SectionKey`].
    pub fn active() -> Self {
        let profile = AbiProfile::detect_active();
        let wave32 = pegasus_shader::emit::host_uses_wave32();
        let host_float = pegasus_shader::emit::host_float_bits();
        let mut abi_flags = 0u32;
        if wave32 {
            abi_flags |= ABI_FLAG_WAVE32;
        }
        if host_float != 0 {
            abi_flags |= ABI_FLAG_HOST_FLOAT_RELAXED;
        }
        if cfg!(feature = "diagnostics") {
            abi_flags |= ABI_FLAG_DIAGNOSTICS;
        }
        if pegasus_shader::emit::host_native_16bit() {
            abi_flags |= ABI_FLAG_NATIVE_16BIT;
        }
        Self {
            profile,
            view_heap_limit: pegasus_shader::emit::view_heap_limit(),
            view_title_limit: pegasus_shader::emit::view_title_limit(),
            abi_flags,
            translator_hash: crate::shader_cache::translator_hash(),
        }
    }
}

/// Single `PSH4` wire entry staged for writing into a `PGSP01` section.
#[derive(Debug, Clone)]
pub struct PackEntryInput {
    pub source_blake3: [u8; 32],
    pub variant: ShaderVariant,
    pub hw_stage: u8,
    pub rule_hash: [u8; 32],
    pub diag_sensitive: bool,
    pub has_bvh_auto: bool,
    pub has_lds_fix: bool,
    pub psh4_wire: Vec<u8>,
}

/// Summary metrics returned after writing a `PGSP01` packfile.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PgspWriteStats {
    pub sections: usize,
    pub entries: usize,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub file_bytes: u64,
}

/// Parsed section header metadata exposed by [`PgspPack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionInfo {
    pub key: SectionKey,
    pub entry_count: u32,
    pub hash_buckets: u32,
    pub toc_offset: u64,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub section_blake3: [u8; 32],
}

/// Decoded 64-byte TOC entry matching the on-disk layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TocEntry {
    source_blake3: [u8; 32],
    variant: u8,
    hw_stage: u8,
    codec_flags: u16,
    rule_hash_lo32: u32,
    blob_rel_off: u64,
    compressed_len: u32,
    unpacked_len: u32,
    rule_hash_hi64: u64,
}

impl TocEntry {
    fn encode(&self, out: &mut Vec<u8>) {
        let start = out.len();
        out.extend_from_slice(&self.source_blake3);
        out.push(self.variant);
        out.push(self.hw_stage);
        out.extend_from_slice(&self.codec_flags.to_le_bytes());
        out.extend_from_slice(&self.rule_hash_lo32.to_le_bytes());
        out.extend_from_slice(&self.blob_rel_off.to_le_bytes());
        out.extend_from_slice(&self.compressed_len.to_le_bytes());
        out.extend_from_slice(&self.unpacked_len.to_le_bytes());
        out.extend_from_slice(&self.rule_hash_hi64.to_le_bytes());
        debug_assert_eq!(out.len() - start, TOC_ENTRY_BYTES);
    }

    fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() != TOC_ENTRY_BYTES {
            return None;
        }
        let source_blake3: [u8; 32] = raw[0..32].try_into().ok()?;
        let variant = raw[32];
        let hw_stage = raw[33];
        let codec_flags = u16::from_le_bytes(raw[34..36].try_into().ok()?);
        let rule_hash_lo32 = u32::from_le_bytes(raw[36..40].try_into().ok()?);
        let blob_rel_off = u64::from_le_bytes(raw[40..48].try_into().ok()?);
        let compressed_len = u32::from_le_bytes(raw[48..52].try_into().ok()?);
        let unpacked_len = u32::from_le_bytes(raw[52..56].try_into().ok()?);
        let rule_hash_hi64 = u64::from_le_bytes(raw[56..64].try_into().ok()?);
        Some(Self {
            source_blake3,
            variant,
            hw_stage,
            codec_flags,
            rule_hash_lo32,
            blob_rel_off,
            compressed_len,
            unpacked_len,
            rule_hash_hi64,
        })
    }

    #[inline]
    fn key(&self) -> ([u8; 32], u8) {
        (self.source_blake3, self.variant)
    }

    #[inline]
    fn matches_rule(&self, rule_hash: &[u8; 32], diag_sensitive: bool) -> bool {
        let (lo, hi) = split_rule_hash(rule_hash);
        let entry_diag = (self.codec_flags & ENTRY_FLAG_DIAG_SENSITIVE) != 0;
        self.rule_hash_lo32 == lo && self.rule_hash_hi64 == hi && entry_diag == diag_sensitive
    }
}

#[inline]
fn split_rule_hash(rule_hash: &[u8; 32]) -> (u32, u64) {
    let lo = u32::from_le_bytes([rule_hash[0], rule_hash[1], rule_hash[2], rule_hash[3]]);
    let hi = u64::from_le_bytes([
        rule_hash[4],
        rule_hash[5],
        rule_hash[6],
        rule_hash[7],
        rule_hash[8],
        rule_hash[9],
        rule_hash[10],
        rule_hash[11],
    ]);
    (lo, hi)
}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let target = align_up(buf.len(), align);
    if target > buf.len() {
        buf.resize(target, 0);
    }
}

/// Compresses `raw` using `zlib-rs` raw DEFLATE; falls back to stored raw bytes
/// whenever compression does not strictly reduce payload size.
fn compress_blob(raw: &[u8]) -> (Vec<u8>, bool) {
    if raw.len() < 32 {
        return (raw.to_vec(), false);
    }
    let mut deflater = zlib_rs::Deflate::new(DEFLATE_LEVEL, false, 15);
    let mut out = vec![0u8; raw.len() + 64];
    let status = deflater.compress(raw, &mut out, zlib_rs::DeflateFlush::Finish);
    if let Ok(zlib_rs::Status::StreamEnd) = status {
        let produced = deflater.total_out() as usize;
        if produced < raw.len() {
            out.truncate(produced);
            return (out, true);
        }
    }
    (raw.to_vec(), false)
}

/// Decompresses an RFC 1951 raw DEFLATE stream into `dst`, requiring an exact
/// `expected_len` match and clean `StreamEnd`.
fn decompress_raw_into(compressed: &[u8], expected_len: usize, dst: &mut Vec<u8>) -> bool {
    if expected_len > MAX_UNPACKED_BLOB_BYTES {
        return false;
    }
    dst.clear();
    dst.resize(expected_len, 0);
    if expected_len == 0 {
        return compressed.is_empty();
    }
    let mut inflater = zlib_rs::Inflate::new(false, 15);
    let mut src_cursor = 0usize;
    let mut dst_cursor = 0usize;
    loop {
        if dst_cursor == expected_len {
            let mut probe = [0u8; 1];
            let Ok(status) = inflater.decompress(
                &compressed[src_cursor..],
                &mut probe,
                zlib_rs::InflateFlush::NoFlush,
            ) else {
                return false;
            };
            return status == zlib_rs::Status::StreamEnd
                && (inflater.total_out() as usize) == expected_len;
        }
        let Ok(status) = inflater.decompress(
            &compressed[src_cursor..],
            &mut dst[dst_cursor..],
            zlib_rs::InflateFlush::NoFlush,
        ) else {
            return false;
        };
        let consumed = inflater.total_in() as usize;
        let produced = inflater.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => return produced == expected_len,
            zlib_rs::Status::Ok => {
                if consumed == src_cursor && produced == dst_cursor {
                    return false;
                }
                src_cursor = consumed;
                dst_cursor = produced;
            }
            zlib_rs::Status::BufError => return false,
        }
    }
}

struct StagedSection {
    key: SectionKey,
    /// Deduplicated, deterministically sorted by `(source_blake3, variant as u8)`.
    entries: BTreeMap<([u8; 32], u8), PackEntryInput>,
}

/// Multi-section dual-heap `PGSP01` packfile builder.
pub struct PgspBuilder {
    title_blake3: [u8; 32],
    sections: Vec<StagedSection>,
}

impl PgspBuilder {
    /// Starts a new `PGSP01` packfile bound to `title_blake3`.
    pub fn new(title_blake3: [u8; 32]) -> Self {
        Self {
            title_blake3,
            sections: Vec::new(),
        }
    }

    /// Adds or selects an ABI section matching `key.profile` + `key.translator_hash`.
    /// Returns the section index, or `None` if `MAX_SECTIONS` would be exceeded.
    pub fn add_section(&mut self, key: SectionKey) -> Option<usize> {
        if let Some(idx) = self.sections.iter().position(|s| {
            s.key.profile == key.profile && s.key.translator_hash == key.translator_hash
        }) {
            return Some(idx);
        }
        if self.sections.len() >= MAX_SECTIONS {
            return None;
        }
        self.sections.push(StagedSection {
            key,
            entries: BTreeMap::new(),
        });
        Some(self.sections.len() - 1)
    }

    /// Inserts or replaces an entry in `section_idx`.
    pub fn push_entry(&mut self, section_idx: usize, entry: PackEntryInput) {
        if let Some(sec) = self.sections.get_mut(section_idx) {
            sec.entries
                .insert((entry.source_blake3, entry.variant as u8), entry);
        }
    }

    /// Preserves sibling ABI sections from an existing [`PgspPack`] whose
    /// `profile` differs from `exclude_profile` so incremental single-machine
    /// prepares can maintain a combined dual-heap (`1M` + `2M`) packfile.
    pub fn import_other_sections_from(&mut self, existing: &PgspPack, exclude_profile: AbiProfile) {
        for (sec_idx, info) in existing.sections().iter().enumerate() {
            if info.key.profile == exclude_profile {
                continue;
            }
            let Some(dst_idx) = self.add_section(info.key) else {
                break;
            };
            existing.for_each_entry(sec_idx, |entry| {
                self.push_entry(dst_idx, entry);
            });
        }
    }

    /// Serializes all staged sections into an aligned `PGSP01` byte image.
    pub fn finish_to_vec(&self) -> io::Result<(Vec<u8>, PgspWriteStats)> {
        if self.sections.is_empty() || self.sections.len() > MAX_SECTIONS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "PGSP01 requires 1..=4 ABI sections",
            ));
        }

        let dir_bytes = self.sections.len() * SECTION_DESC_BYTES;
        let mut out = Vec::with_capacity(HEADER_BYTES + dir_bytes + 4096);
        out.resize(HEADER_BYTES + dir_bytes, 0);

        let mut dir_records = Vec::with_capacity(self.sections.len());
        let mut stats = PgspWriteStats {
            sections: self.sections.len(),
            ..PgspWriteStats::default()
        };

        for sec in &self.sections {
            pad_to_align(&mut out, PGSP_ALIGN);
            let toc_offset = out.len() as u64;
            let entry_count = sec.entries.len();
            if entry_count > MAX_SECTION_ENTRIES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "PGSP01 section entry limit exceeded",
                ));
            }
            let toc_bytes = entry_count * TOC_ENTRY_BYTES;
            let payload_offset_usize = align_up(out.len() + toc_bytes, PGSP_ALIGN);
            let payload_offset = payload_offset_usize as u64;

            let mut toc_buf = Vec::with_capacity(toc_bytes);
            let mut payload_buf = Vec::new();

            for entry in sec.entries.values() {
                let raw_len = u32::try_from(entry.psh4_wire.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "PSH4 blob exceeds 4 GiB")
                })?;
                let (packed, is_deflated) = compress_blob(&entry.psh4_wire);
                let comp_len = u32::try_from(packed.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "compressed blob exceeds 4 GiB")
                })?;

                let blob_rel_off = payload_buf.len() as u64;
                payload_buf.extend_from_slice(&packed);

                let mut codec_flags = 0u16;
                if is_deflated {
                    codec_flags |= ENTRY_FLAG_DEFLATE_RAW;
                }
                if entry.has_bvh_auto {
                    codec_flags |= ENTRY_FLAG_HAS_BVH_AUTO;
                }
                if entry.has_lds_fix {
                    codec_flags |= ENTRY_FLAG_HAS_LDS_FIX;
                }
                if entry.diag_sensitive {
                    codec_flags |= ENTRY_FLAG_DIAG_SENSITIVE;
                }

                let (rule_hash_lo32, rule_hash_hi64) = split_rule_hash(&entry.rule_hash);
                let rec = TocEntry {
                    source_blake3: entry.source_blake3,
                    variant: entry.variant as u8,
                    hw_stage: entry.hw_stage,
                    codec_flags,
                    rule_hash_lo32,
                    blob_rel_off,
                    compressed_len: comp_len,
                    unpacked_len: raw_len,
                    rule_hash_hi64,
                };
                rec.encode(&mut toc_buf);

                stats.entries += 1;
                stats.raw_bytes += u64::from(raw_len);
                stats.compressed_bytes += u64::from(comp_len);
            }

            let mut sec_hasher = blake3::Hasher::new();
            sec_hasher.update(&toc_buf);
            sec_hasher.update(&payload_buf);
            let section_blake3 = *sec_hasher.finalize().as_bytes();

            out.extend_from_slice(&toc_buf);
            pad_to_align(&mut out, PGSP_ALIGN);
            debug_assert_eq!(out.len() as u64, payload_offset);
            let payload_bytes = payload_buf.len() as u64;
            out.extend_from_slice(&payload_buf);

            let hash_buckets = entry_count.saturating_mul(2).next_power_of_two() as u32;
            dir_records.push(SectionInfo {
                key: sec.key,
                entry_count: entry_count as u32,
                hash_buckets,
                toc_offset,
                payload_offset,
                payload_bytes,
                section_blake3,
            });
        }

        // Write 128-byte header at offset 0.
        out[0..8].copy_from_slice(&PGSP_MAGIC);
        out[8..12].copy_from_slice(&PGSP_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&(dir_records.len() as u32).to_le_bytes());
        out[16..48].copy_from_slice(&self.title_blake3);
        // dict_offset (48..56) = 0, dict_len (56..60) = 0
        out[60..64].copy_from_slice(&PACK_FLAG_DEFLATE_RAW.to_le_bytes());

        // Write section directory at offset 128.
        for (i, rec) in dir_records.iter().enumerate() {
            let base = HEADER_BYTES + i * SECTION_DESC_BYTES;
            out[base..base + 4].copy_from_slice(&(rec.key.profile as u32).to_le_bytes());
            out[base + 4..base + 8].copy_from_slice(&rec.key.view_heap_limit.to_le_bytes());
            out[base + 8..base + 12].copy_from_slice(&rec.key.view_title_limit.to_le_bytes());
            out[base + 12..base + 16].copy_from_slice(&rec.key.abi_flags.to_le_bytes());
            out[base + 16..base + 48].copy_from_slice(&rec.key.translator_hash);
            out[base + 48..base + 52].copy_from_slice(&rec.entry_count.to_le_bytes());
            out[base + 52..base + 56].copy_from_slice(&rec.hash_buckets.to_le_bytes());
            out[base + 56..base + 64].copy_from_slice(&rec.toc_offset.to_le_bytes());
            out[base + 64..base + 72].copy_from_slice(&rec.payload_offset.to_le_bytes());
            out[base + 72..base + 80].copy_from_slice(&rec.payload_bytes.to_le_bytes());
            out[base + 80..base + 112].copy_from_slice(&rec.section_blake3);
        }

        // Append 32-byte full-file BLAKE3 footer.
        let file_blake3 = *blake3::hash(&out).as_bytes();
        out.extend_from_slice(&file_blake3);
        stats.file_bytes = out.len() as u64;

        Ok((out, stats))
    }

    /// Writes the packfile atomically via a temporary sibling file and rename.
    pub fn write_atomic(&self, dest: &Path) -> io::Result<PgspWriteStats> {
        let (bytes, stats) = self.finish_to_vec()?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = temp_sibling_path(dest);
        {
            let mut file = File::create(&tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        // On Windows, `fs::rename` fails if destination exists; replace cleanly.
        if dest.exists() {
            let _ = fs::remove_file(dest);
        }
        if let Err(err) = fs::rename(&tmp, dest) {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(stats)
    }
}

fn temp_sibling_path(dest: &Path) -> PathBuf {
    let mut name = dest
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "shaders.pgsp".into());
    name.push(format!(".tmp.{}", std::process::id()));
    dest.with_file_name(name)
}

// -----------------------------------------------------------------------------
// Memory-Mapped Backing (Win32 `CreateFileMappingW` + `MapViewOfFile` RAII)
// -----------------------------------------------------------------------------

#[cfg(windows)]
struct MmapView {
    ptr: *const u8,
    len: usize,
    mapping: windows_sys::Win32::Foundation::HANDLE,
    _file: File,
}

#[cfg(windows)]
// SAFETY: Read-only immutable OS file mapping (`PAGE_READONLY` / `FILE_MAP_READ`)
// valid for the lifetime of `MmapView`; safe to share across threads.
unsafe impl Send for MmapView {}
#[cfg(windows)]
unsafe impl Sync for MmapView {}

#[cfg(windows)]
impl MmapView {
    fn open(path: &Path) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY,
        };

        let file = File::open(path)?;
        let len_u64 = file.metadata()?.len();
        let len = usize::try_from(len_u64)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "PGSP01 too large for VA"))?;
        if len < HEADER_BYTES + FOOTER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PGSP01 file shorter than minimum header + footer",
            ));
        }

        // SAFETY: `file` is a valid live handle; read-only mapping of full file extent.
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle() as _,
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `mapping` is non-null and read-only; maps full file length.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        if view.Value.is_null() {
            let err = io::Error::last_os_error();
            // SAFETY: closes valid non-null mapping handle on map failure.
            unsafe { CloseHandle(mapping) };
            return Err(err);
        }
        Ok(Self {
            ptr: view.Value.cast::<u8>(),
            len,
            mapping,
            _file: file,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr..ptr+len` is mapped read-only for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(windows)]
impl Drop for MmapView {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        // SAFETY: `self.ptr` and `self.mapping` were created by `MapViewOfFile`/`CreateFileMappingW`.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.ptr.cast_mut().cast(),
            });
            CloseHandle(self.mapping);
        }
    }
}

enum PgspBacking {
    #[cfg(windows)]
    Mmap(MmapView),
    Owned(Vec<u8>),
}

impl PgspBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(windows)]
            Self::Mmap(view) => view.as_slice(),
            Self::Owned(buf) => buf.as_slice(),
        }
    }
}

thread_local! {
    /// Reusable per-thread scratch buffer for zero-alloc `PGSP01` blob inflation.
    static INFLATE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Validated, read-only, memory-mapped `PGSP01` shader pack reader.
pub struct PgspPack {
    backing: PgspBacking,
    title_blake3: [u8; 32],
    flags: u32,
    sections: Vec<SectionInfo>,
}

impl PgspPack {
    /// Memory-maps and validates a `PGSP01` packfile from disk.
    pub fn open(path: &Path) -> io::Result<Self> {
        #[cfg(windows)]
        let backing = PgspBacking::Mmap(MmapView::open(path)?);
        #[cfg(not(windows))]
        let backing = PgspBacking::Owned(fs::read(path)?);
        Self::parse(backing)
    }

    /// Parses and validates a `PGSP01` packfile from an owned in-memory buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::parse(PgspBacking::Owned(bytes))
    }

    fn parse(backing: PgspBacking) -> io::Result<Self> {
        let data = backing.as_slice();
        let invalid = |msg: &'static str| io::Error::new(io::ErrorKind::InvalidData, msg);

        if data.len() < HEADER_BYTES + FOOTER_BYTES {
            return Err(invalid("PGSP01 truncated below header + footer"));
        }
        if data[0..8] != PGSP_MAGIC {
            return Err(invalid("PGSP01 magic mismatch"));
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if version != PGSP_VERSION {
            return Err(invalid("unsupported PGSP01 version"));
        }
        let section_count = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if section_count == 0 || section_count > MAX_SECTIONS {
            return Err(invalid("invalid PGSP01 section_count"));
        }
        let title_blake3: [u8; 32] = data[16..48].try_into().unwrap();
        let flags = u32::from_le_bytes(data[60..64].try_into().unwrap());

        // Verify full-file BLAKE3 footer before trusting offsets or entries.
        let body_end = data.len() - FOOTER_BYTES;
        let expected_footer: [u8; 32] = data[body_end..].try_into().unwrap();
        let actual_footer = *blake3::hash(&data[..body_end]).as_bytes();
        if actual_footer != expected_footer {
            return Err(invalid("PGSP01 footer BLAKE3 mismatch"));
        }

        let dir_end = HEADER_BYTES + section_count * SECTION_DESC_BYTES;
        if dir_end > body_end {
            return Err(invalid("PGSP01 section directory exceeds file"));
        }

        let mut sections = Vec::with_capacity(section_count);
        for i in 0..section_count {
            let base = HEADER_BYTES + i * SECTION_DESC_BYTES;
            let raw = &data[base..base + SECTION_DESC_BYTES];
            let profile_raw = u32::from_le_bytes(raw[0..4].try_into().unwrap());
            let profile =
                AbiProfile::from_u32(profile_raw).ok_or_else(|| invalid("unknown AbiProfile"))?;
            let view_heap_limit = u32::from_le_bytes(raw[4..8].try_into().unwrap());
            let view_title_limit = u32::from_le_bytes(raw[8..12].try_into().unwrap());
            let abi_flags = u32::from_le_bytes(raw[12..16].try_into().unwrap());
            let translator_hash: [u8; 32] = raw[16..48].try_into().unwrap();
            let entry_count = u32::from_le_bytes(raw[48..52].try_into().unwrap());
            let hash_buckets = u32::from_le_bytes(raw[52..56].try_into().unwrap());
            let toc_offset = u64::from_le_bytes(raw[56..64].try_into().unwrap());
            let payload_offset = u64::from_le_bytes(raw[64..72].try_into().unwrap());
            let payload_bytes = u64::from_le_bytes(raw[72..80].try_into().unwrap());
            let section_blake3: [u8; 32] = raw[80..112].try_into().unwrap();

            if (entry_count as usize) > MAX_SECTION_ENTRIES {
                return Err(invalid("PGSP01 entry_count exceeds bound"));
            }
            if toc_offset % (PGSP_ALIGN as u64) != 0 || payload_offset % (PGSP_ALIGN as u64) != 0 {
                return Err(invalid("PGSP01 section offsets not 64B aligned"));
            }
            let toc_start = usize::try_from(toc_offset).map_err(|_| invalid("toc overflow"))?;
            let toc_len = (entry_count as usize)
                .checked_mul(TOC_ENTRY_BYTES)
                .ok_or_else(|| invalid("toc size overflow"))?;
            let toc_end = toc_start
                .checked_add(toc_len)
                .ok_or_else(|| invalid("toc end overflow"))?;

            let pay_start =
                usize::try_from(payload_offset).map_err(|_| invalid("payload overflow"))?;
            let pay_len =
                usize::try_from(payload_bytes).map_err(|_| invalid("payload_bytes overflow"))?;
            let pay_end = pay_start
                .checked_add(pay_len)
                .ok_or_else(|| invalid("payload end overflow"))?;

            if toc_start < dir_end || toc_end > pay_start || pay_end > body_end {
                return Err(invalid("PGSP01 section slice out of file bounds"));
            }

            // Validate sorted TOC invariant & payload sub-ranges so lookup never panics.
            let mut prev_key: Option<([u8; 32], u8)> = None;
            for idx in 0..(entry_count as usize) {
                let off = toc_start + idx * TOC_ENTRY_BYTES;
                let entry = TocEntry::decode(&data[off..off + TOC_ENTRY_BYTES])
                    .ok_or_else(|| invalid("malformed TOC entry"))?;
                if ShaderVariant::from_u8(entry.variant).is_none() {
                    return Err(invalid("invalid TOC shader variant"));
                }
                let key = entry.key();
                if let Some(prev) = prev_key
                    && key <= prev
                {
                    return Err(invalid("PGSP01 TOC not strictly sorted"));
                }
                prev_key = Some(key);
                let rel_end = entry
                    .blob_rel_off
                    .checked_add(u64::from(entry.compressed_len))
                    .ok_or_else(|| invalid("blob range overflow"))?;
                if rel_end > payload_bytes
                    || (entry.unpacked_len as usize) > MAX_UNPACKED_BLOB_BYTES
                {
                    return Err(invalid("PGSP01 blob out of section payload bounds"));
                }
            }

            sections.push(SectionInfo {
                key: SectionKey {
                    profile,
                    view_heap_limit,
                    view_title_limit,
                    abi_flags,
                    translator_hash,
                },
                entry_count,
                hash_buckets,
                toc_offset,
                payload_offset,
                payload_bytes,
                section_blake3,
            });
        }

        Ok(Self {
            backing,
            title_blake3,
            flags,
            sections,
        })
    }

    #[inline]
    pub fn title_blake3(&self) -> [u8; 32] {
        self.title_blake3
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        self.flags
    }

    #[inline]
    pub fn sections(&self) -> &[SectionInfo] {
        &self.sections
    }

    #[inline]
    pub fn file_bytes(&self) -> usize {
        self.backing.as_slice().len()
    }

    /// Recomputes and checks the per-section BLAKE3 digest over TOC + payload.
    pub fn verify_section_checksum(&self, section_idx: usize) -> bool {
        let Some(sec) = self.sections.get(section_idx) else {
            return false;
        };
        let data = self.backing.as_slice();
        let toc_start = sec.toc_offset as usize;
        let toc_end = toc_start + (sec.entry_count as usize) * TOC_ENTRY_BYTES;
        let pay_start = sec.payload_offset as usize;
        let pay_end = pay_start + sec.payload_bytes as usize;
        let mut h = blake3::Hasher::new();
        h.update(&data[toc_start..toc_end]);
        h.update(&data[pay_start..pay_end]);
        *h.finalize().as_bytes() == sec.section_blake3
    }

    /// Locates the section matching `translator_hash` (and optional [`AbiProfile`]).
    /// Returns `None` if the translator hash or profile does not match, guaranteeing
    /// strict dual-heap ABI isolation and automatic compiler invalidation.
    pub fn find_section(
        &self,
        translator_hash: &[u8; 32],
        profile: Option<AbiProfile>,
    ) -> Option<usize> {
        self.sections.iter().position(|sec| {
            sec.key.translator_hash == *translator_hash
                && profile.is_none_or(|p| sec.key.profile == p)
        })
    }

    fn read_toc_entry(&self, sec: &SectionInfo, idx: usize) -> Option<TocEntry> {
        let data = self.backing.as_slice();
        let off = sec.toc_offset as usize + idx * TOC_ENTRY_BYTES;
        TocEntry::decode(data.get(off..off + TOC_ENTRY_BYTES)?)
    }

    fn binary_search_entry(
        &self,
        sec: &SectionInfo,
        source_blake3: &[u8; 32],
        variant: ShaderVariant,
    ) -> Option<TocEntry> {
        let target = (*source_blake3, variant as u8);
        let mut lo = 0usize;
        let mut hi = sec.entry_count as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry = self.read_toc_entry(sec, mid)?;
            match entry.key().cmp(&target) {
                std::cmp::Ordering::Equal => return Some(entry),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    fn extract_entry_into(&self, sec: &SectionInfo, entry: &TocEntry, dst: &mut Vec<u8>) -> bool {
        let data = self.backing.as_slice();
        let start = sec.payload_offset as usize + entry.blob_rel_off as usize;
        let end = start + entry.compressed_len as usize;
        let Some(slice) = data.get(start..end) else {
            return false;
        };
        if (entry.codec_flags & ENTRY_FLAG_DEFLATE_RAW) != 0 {
            decompress_raw_into(slice, entry.unpacked_len as usize, dst)
        } else if slice.len() == entry.unpacked_len as usize {
            dst.clear();
            dst.extend_from_slice(slice);
            true
        } else {
            false
        }
    }

    /// Looks up `(source_blake3, variant)` in `section_idx`, verifying both
    /// 96-bit `rule_hash` and `diag_sensitive`, decompressing into a thread-local
    /// scratch buffer, and invoking `consume` with the exact `PSH4` wire slice.
    pub fn lookup_with<R>(
        &self,
        section_idx: usize,
        source_blake3: &[u8; 32],
        variant: ShaderVariant,
        rule_hash: &[u8; 32],
        diag_sensitive: bool,
        consume: impl FnOnce(&[u8]) -> Option<R>,
    ) -> Option<R> {
        let sec = self.sections.get(section_idx)?;
        let entry = self.binary_search_entry(sec, source_blake3, variant)?;
        if !entry.matches_rule(rule_hash, diag_sensitive) {
            return None;
        }
        INFLATE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if !self.extract_entry_into(sec, &entry, &mut scratch) {
                return None;
            }
            consume(&scratch)
        })
    }

    /// Looks up and returns an owned copy of the unpacked `PSH4` wire bytes.
    pub fn lookup_psh4(
        &self,
        section_idx: usize,
        source_blake3: &[u8; 32],
        variant: ShaderVariant,
        rule_hash: &[u8; 32],
        diag_sensitive: bool,
    ) -> Option<Vec<u8>> {
        self.lookup_with(
            section_idx,
            source_blake3,
            variant,
            rule_hash,
            diag_sensitive,
            |wire| Some(wire.to_vec()),
        )
    }

    fn for_each_entry(&self, section_idx: usize, mut f: impl FnMut(PackEntryInput)) {
        let Some(sec) = self.sections.get(section_idx) else {
            return;
        };
        let mut scratch = Vec::new();
        for idx in 0..(sec.entry_count as usize) {
            let Some(entry) = self.read_toc_entry(sec, idx) else {
                continue;
            };
            let Some(variant) = ShaderVariant::from_u8(entry.variant) else {
                continue;
            };
            if !self.extract_entry_into(sec, &entry, &mut scratch) {
                continue;
            }
            let mut rule_hash = [0u8; 32];
            rule_hash[0..4].copy_from_slice(&entry.rule_hash_lo32.to_le_bytes());
            rule_hash[4..12].copy_from_slice(&entry.rule_hash_hi64.to_le_bytes());
            f(PackEntryInput {
                source_blake3: entry.source_blake3,
                variant,
                hw_stage: entry.hw_stage,
                rule_hash,
                diag_sensitive: (entry.codec_flags & ENTRY_FLAG_DIAG_SENSITIVE) != 0,
                has_bvh_auto: (entry.codec_flags & ENTRY_FLAG_HAS_BVH_AUTO) != 0,
                has_lds_fix: (entry.codec_flags & ENTRY_FLAG_HAS_LDS_FIX) != 0,
                psh4_wire: scratch.clone(),
            });
        }
    }
}

// -----------------------------------------------------------------------------
// Offline Shader Discovery Census (SGD5 + Retail Executable)
// -----------------------------------------------------------------------------

/// Per-stage census of unique DXBC containers discovered during offline prepare.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DiscoveryCensus {
    pub compute: usize,
    pub mesh: usize,
    pub pixel: usize,
    pub vertex: usize,
    pub geometry: usize,
    pub other: usize,
    pub recipe_matched: usize,
    pub unlisted_translatable: usize,
    pub unlisted_unsupported: usize,
}

impl DiscoveryCensus {
    /// Total deduplicated shader containers discovered across all stages.
    #[inline]
    pub const fn total_unique(&self) -> usize {
        self.compute + self.mesh + self.pixel + self.vertex + self.geometry + self.other
    }

    /// Classifies a single deduplicated DXBC container by its primary hardware stage.
    pub fn record_container(&mut self, bytes: &[u8]) -> Option<HwStage> {
        let stage = classify_dxbc_stage(bytes);
        match stage {
            Some(HwStage::Cs) => self.compute += 1,
            Some(HwStage::Ms) => self.mesh += 1,
            Some(HwStage::Ps) => self.pixel += 1,
            Some(HwStage::Vs) => self.vertex += 1,
            Some(HwStage::Gs) => self.geometry += 1,
            _ => self.other += 1,
        }
        stage
    }
}

/// Extracts the primary [`HwStage`] from a raw console DXBC container.
///
/// Prefers native RDNA2 program headers (`XDAT`), falling back to the standard
/// DXIL `ShaderKind` header word when inspecting synthetic or minimal DXBC containers.
pub fn classify_dxbc_stage(bytes: &[u8]) -> Option<HwStage> {
    let container = Container::parse(bytes).ok()?;
    if let Ok(programs) = pegasus_shader::native_programs_from_container(&container) {
        for p in &programs {
            if matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            ) {
                return Some(p.stage);
            }
        }
        if let Some(first) = programs.first() {
            return Some(first.stage);
        }
    }
    let dxil = container.part(FourCC::DXIL)?;
    // Fallback: DXIL part program version word (`(kind << 16) | (major << 4) | minor`).
    let ver = u32::from_le_bytes(dxil.data.get(0..4)?.try_into().ok()?);
    match ver >> 16 {
        0 => Some(HwStage::Ps),
        1 => Some(HwStage::Vs),
        2 => Some(HwStage::Gs),
        3 => Some(HwStage::Hs),
        4 => Some(HwStage::Ls),
        5 => Some(HwStage::Cs),
        13 => Some(HwStage::Ms),
        _ => None,
    }
}

/// Decodes a 64-character hex BLAKE3 digest into its 32 raw bytes.
pub fn parse_blake3_hex(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Builds a [`PackEntryInput`] directly from raw console container bytes and a
/// translated `PSH4` wire blob.
pub fn make_pack_entry(
    console_bytes: &[u8],
    variant: ShaderVariant,
    hw_stage: HwStage,
    has_bvh_auto: bool,
    has_lds_fix: bool,
    psh4_wire: Vec<u8>,
) -> PackEntryInput {
    PackEntryInput {
        source_blake3: *blake3::hash(console_bytes).as_bytes(),
        variant,
        hw_stage: hw_stage_wire_byte(hw_stage),
        rule_hash: pegasus_shader::emit::rules_for(console_bytes),
        diag_sensitive: pegasus_shader::emit::differs_by_diagnostics(console_bytes),
        has_bvh_auto,
        has_lds_fix,
        psh4_wire,
    }
}

#[inline]
pub const fn hw_stage_wire_byte(stage: HwStage) -> u8 {
    match stage {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Ms => 6,
        HwStage::Cs => 7,
    }
}

/// Resolves the canonical `PGSP01` packfile path inside a shader cache directory.
pub fn default_pack_path(shader_cache_dir: &Path) -> PathBuf {
    shader_cache_dir.join(DEFAULT_PACK_FILENAME)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pegasus_shader::RootType;
    use pegasus_shader::emit::{
        HostShader, PromotedBinding, PromotedKind, StaticSampler, UserData,
    };

    fn sample_section_key(profile: AbiProfile, seed: u8) -> SectionKey {
        SectionKey {
            profile,
            view_heap_limit: profile.view_heap_clamp(),
            view_title_limit: profile.view_title_limit(),
            abi_flags: if profile.wave32() { ABI_FLAG_WAVE32 } else { 0 },
            translator_hash: [seed; 32],
        }
    }

    fn sample_host_shader(stage: HwStage, tag: u8) -> HostShader {
        // Repetitive DXIL-like payload to exercise raw DEFLATE compression.
        let mut dxil = Vec::with_capacity(1024);
        for i in 0..256u32 {
            dxil.extend_from_slice(&((i & 0xF) | (u32::from(tag) << 8)).to_le_bytes());
        }
        HostShader {
            stage,
            dxil,
            user_data: vec![UserData {
                index: 0,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[1, 2, 3, 4]],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 1, 1],
                mip_lod_bias: 0.0,
                max_anisotropy: 8,
                comparison: 0,
                border: 0,
                min_lod: 0.0,
                max_lod: 16.0,
            }],
            root_cbvs: vec![0],
            root_srvs: vec![2],
            root_uavs: vec![],
            root_indexed_views: vec![],
            half_views: vec![],
            half_accesses: 0,
            lds_meetings: [2, 1],
            constant_reads: vec![],
            slot_views: vec![],
            promoted: vec![PromotedBinding {
                table_slot: 1,
                table_dword: 0,
                kind: PromotedKind::Cbv,
                register: 0,
                dxil_shape: 13,
                comp_ty: 256,
                cbv_bytes: 256,
            }],
            writes_resource_heap: false,
            uses_heap_rtas: false,
        }
    }

    fn make_synthetic_dxbc(shader_kind: u16, unique_tag: u32) -> Vec<u8> {
        let mut data = vec![0u8; 72];
        data[0..4].copy_from_slice(b"DXBC");
        data[4..8].copy_from_slice(&unique_tag.to_le_bytes());
        let set = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        set(&mut data, 20, 1); // version
        set(&mut data, 24, 72); // total size
        set(&mut data, 28, 1); // part count
        set(&mut data, 32, 36); // part[0] offset
        data[36..40].copy_from_slice(b"DXIL");
        set(&mut data, 40, 28); // DXIL part size
        // ProgramVersion word: (shader_kind << 16) | 0x66 (SM 6.6)
        set(&mut data, 44, (u32::from(shader_kind) << 16) | 0x66);
        set(&mut data, 48, 7); // size in dwords
        data[52..56].copy_from_slice(b"DXIL");
        set(&mut data, 60, 16); // bitcode offset
        set(&mut data, 64, 4); // bitcode size
        data
    }

    #[test]
    fn pgsp01_roundtrip_pack_unpack_and_64b_alignment() {
        let title_hash = parse_blake3_hex(crate::pipeline::prepare::BUILD_BLAKE3).unwrap();
        let mut builder = PgspBuilder::new(title_hash);
        let key_nv = sample_section_key(AbiProfile::NvW32_1M, 0xA1);
        let sec = builder.add_section(key_nv).unwrap();

        let sh_cs = sample_host_shader(HwStage::Cs, 1);
        let sh_ps = sample_host_shader(HwStage::Ps, 2);
        let wire_cs = crate::shader_cache::encode_wire_bytes(&sh_cs);
        let wire_ps = crate::shader_cache::encode_wire_bytes(&sh_ps);

        let src_a = *blake3::hash(b"shader-a").as_bytes();
        let src_b = *blake3::hash(b"shader-b").as_bytes();
        let rule_a = *blake3::hash(b"rule-a").as_bytes();
        let rule_b = *blake3::hash(b"rule-b").as_bytes();

        // Push intentionally out-of-order to verify deterministic TOC sorting.
        builder.push_entry(
            sec,
            PackEntryInput {
                source_blake3: src_b,
                variant: ShaderVariant::QuadMasked,
                hw_stage: hw_stage_wire_byte(HwStage::Ps),
                rule_hash: rule_b,
                diag_sensitive: true,
                has_bvh_auto: false,
                has_lds_fix: false,
                psh4_wire: wire_ps.clone(),
            },
        );
        builder.push_entry(
            sec,
            PackEntryInput {
                source_blake3: src_a,
                variant: ShaderVariant::Promoted,
                hw_stage: hw_stage_wire_byte(HwStage::Cs),
                rule_hash: rule_a,
                diag_sensitive: false,
                has_bvh_auto: true,
                has_lds_fix: true,
                psh4_wire: wire_cs.clone(),
            },
        );

        let (bytes, stats) = builder.finish_to_vec().unwrap();
        assert_eq!(stats.sections, 1);
        assert_eq!(stats.entries, 2);
        assert!(
            stats.compressed_bytes < stats.raw_bytes,
            "repetitive DXIL blobs must compress via raw DEFLATE"
        );

        let pack = PgspPack::from_bytes(bytes).unwrap();
        assert_eq!(pack.title_blake3(), title_hash);
        assert_eq!(pack.sections().len(), 1);
        let sec_info = pack.sections()[0];
        assert_eq!(sec_info.toc_offset % (PGSP_ALIGN as u64), 0);
        assert_eq!(sec_info.payload_offset % (PGSP_ALIGN as u64), 0);
        assert!(pack.verify_section_checksum(0));

        let idx = pack
            .find_section(&key_nv.translator_hash, Some(AbiProfile::NvW32_1M))
            .unwrap();
        let got_cs = pack
            .lookup_psh4(idx, &src_a, ShaderVariant::Promoted, &rule_a, false)
            .unwrap();
        assert_eq!(got_cs, wire_cs);
        let decoded_cs = crate::shader_cache::decode_wire_bytes(&got_cs).unwrap();
        assert_eq!(decoded_cs.stage, HwStage::Cs);
        assert_eq!(decoded_cs.dxil, sh_cs.dxil);

        let got_ps = pack
            .lookup_psh4(idx, &src_b, ShaderVariant::QuadMasked, &rule_b, true)
            .unwrap();
        assert_eq!(got_ps, wire_ps);

        // Rule hash mismatch or diag_sensitive mismatch must fail closed.
        assert!(
            pack.lookup_psh4(idx, &src_a, ShaderVariant::Promoted, &rule_b, false)
                .is_none()
        );
        assert!(
            pack.lookup_psh4(idx, &src_a, ShaderVariant::Promoted, &rule_a, true)
                .is_none()
        );
        assert!(
            pack.lookup_psh4(idx, &src_a, ShaderVariant::Baseline, &rule_a, false)
                .is_none()
        );
    }

    #[test]
    fn pgsp01_isolates_all_four_dual_heap_abi_sections_and_invalidates_translator_hash() {
        let title_hash = [0x55u8; 32];
        let mut builder = PgspBuilder::new(title_hash);
        let src = *blake3::hash(b"shared-console-dxbc").as_bytes();
        let rule = [0u8; 32];

        for (i, profile) in AbiProfile::ALL.into_iter().enumerate() {
            let key = sample_section_key(profile, 0x10 + i as u8);
            let s = builder.add_section(key).unwrap();
            let sh = sample_host_shader(HwStage::Ms, 0x20 + i as u8);
            builder.push_entry(
                s,
                PackEntryInput {
                    source_blake3: src,
                    variant: ShaderVariant::Promoted,
                    hw_stage: hw_stage_wire_byte(HwStage::Ms),
                    rule_hash: rule,
                    diag_sensitive: false,
                    has_bvh_auto: false,
                    has_lds_fix: false,
                    psh4_wire: crate::shader_cache::encode_wire_bytes(&sh),
                },
            );
        }

        let (bytes, stats) = builder.finish_to_vec().unwrap();
        assert_eq!(stats.sections, 4);
        assert_eq!(stats.entries, 4);

        let pack = PgspPack::from_bytes(bytes).unwrap();
        for (i, profile) in AbiProfile::ALL.into_iter().enumerate() {
            let hash = [0x10 + i as u8; 32];
            let sec_idx = pack.find_section(&hash, Some(profile)).unwrap();
            assert!(pack.verify_section_checksum(sec_idx));
            let wire = pack
                .lookup_psh4(sec_idx, &src, ShaderVariant::Promoted, &rule, false)
                .unwrap();
            let decoded = crate::shader_cache::decode_wire_bytes(&wire).unwrap();
            // Tag byte lives at dxil[1]; confirm strict ABI isolation (no cross-heap leak!).
            assert_eq!(decoded.dxil[1], 0x20 + i as u8);

            // Wrong profile with another profile's hash must NEVER match.
            let wrong_profile = AbiProfile::ALL[(i + 1) % 4];
            assert!(pack.find_section(&hash, Some(wrong_profile)).is_none());
        }

        // Stale/changed translator_hash must invalidate cleanly.
        let stale_hash = [0xFFu8; 32];
        assert!(pack.find_section(&stale_hash, None).is_none());
        assert!(
            pack.find_section(&stale_hash, Some(AbiProfile::NvW32_1M))
                .is_none()
        );
    }

    #[test]
    fn pgsp01_atomic_disk_write_mmap_open_and_corruption_rejection() {
        let dir = std::env::temp_dir().join(format!("pgsp01-mmap-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let pack_path = default_pack_path(&dir);

        let mut builder = PgspBuilder::new([0x33; 32]);
        let key_1m = sample_section_key(AbiProfile::NvW32_1M, 0x77);
        let s1 = builder.add_section(key_1m).unwrap();
        let src = *blake3::hash(b"disk-shader").as_bytes();
        let wire_1m = crate::shader_cache::encode_wire_bytes(&sample_host_shader(HwStage::Vs, 7));
        builder.push_entry(
            s1,
            PackEntryInput {
                source_blake3: src,
                variant: ShaderVariant::Baseline,
                hw_stage: hw_stage_wire_byte(HwStage::Vs),
                rule_hash: [0u8; 32],
                diag_sensitive: false,
                has_bvh_auto: false,
                has_lds_fix: false,
                psh4_wire: wire_1m.clone(),
            },
        );
        builder.write_atomic(&pack_path).unwrap();

        // Open via OS mmap and verify exact lookup + preservation when adding 2M section.
        let pack1 = PgspPack::open(&pack_path).unwrap();
        let idx = pack1
            .find_section(&key_1m.translator_hash, Some(AbiProfile::NvW32_1M))
            .unwrap();
        assert_eq!(
            pack1
                .lookup_psh4(idx, &src, ShaderVariant::Baseline, &[0u8; 32], false)
                .unwrap(),
            wire_1m
        );

        let mut builder2 = PgspBuilder::new([0x33; 32]);
        let key_2m = sample_section_key(AbiProfile::AmdW64_2M, 0x88);
        let s2 = builder2.add_section(key_2m).unwrap();
        let wire_2m = crate::shader_cache::encode_wire_bytes(&sample_host_shader(HwStage::Vs, 8));
        builder2.push_entry(
            s2,
            PackEntryInput {
                source_blake3: src,
                variant: ShaderVariant::Baseline,
                hw_stage: hw_stage_wire_byte(HwStage::Vs),
                rule_hash: [0u8; 32],
                diag_sensitive: false,
                has_bvh_auto: false,
                has_lds_fix: false,
                psh4_wire: wire_2m.clone(),
            },
        );
        builder2.import_other_sections_from(&pack1, AbiProfile::AmdW64_2M);
        drop(pack1); // Release read-only mmap before replacing file on Windows.
        builder2.write_atomic(&pack_path).unwrap();

        let merged = PgspPack::open(&pack_path).unwrap();
        assert_eq!(merged.sections().len(), 2);
        let i1 = merged
            .find_section(&key_1m.translator_hash, Some(AbiProfile::NvW32_1M))
            .unwrap();
        let i2 = merged
            .find_section(&key_2m.translator_hash, Some(AbiProfile::AmdW64_2M))
            .unwrap();
        assert_eq!(
            merged
                .lookup_psh4(i1, &src, ShaderVariant::Baseline, &[0u8; 32], false)
                .unwrap(),
            wire_1m
        );
        assert_eq!(
            merged
                .lookup_psh4(i2, &src, ShaderVariant::Baseline, &[0u8; 32], false)
                .unwrap(),
            wire_2m
        );
        drop(merged);

        // Bit-flip corruption must fail closed on open.
        let mut raw = fs::read(&pack_path).unwrap();
        raw[HEADER_BYTES + 4] ^= 0x01;
        assert!(PgspPack::from_bytes(raw).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn discovery_census_classifies_all_five_stages_including_gs_and_profile_classifier() {
        let mut census = DiscoveryCensus::default();
        assert_eq!(
            census.record_container(&make_synthetic_dxbc(0, 1)),
            Some(HwStage::Ps)
        );
        assert_eq!(
            census.record_container(&make_synthetic_dxbc(1, 2)),
            Some(HwStage::Vs)
        );
        assert_eq!(
            census.record_container(&make_synthetic_dxbc(2, 3)),
            Some(HwStage::Gs)
        );
        assert_eq!(
            census.record_container(&make_synthetic_dxbc(5, 4)),
            Some(HwStage::Cs)
        );
        assert_eq!(
            census.record_container(&make_synthetic_dxbc(13, 5)),
            Some(HwStage::Ms)
        );
        assert_eq!(
            census,
            DiscoveryCensus {
                compute: 1,
                mesh: 1,
                pixel: 1,
                vertex: 1,
                geometry: 1,
                other: 0,
                recipe_matched: 0,
                unlisted_translatable: 0,
                unlisted_unsupported: 0,
            }
        );
        assert_eq!(census.total_unique(), 5);

        assert_eq!(
            AbiProfile::classify(PORTABLE_VIEWS - 1, true, 0x3F7),
            AbiProfile::NvW32_1M
        );
        assert_eq!(
            AbiProfile::classify(PORTABLE_VIEWS - 1, true, 0),
            AbiProfile::PortableW32_1M
        );
        assert_eq!(
            AbiProfile::classify(UNCAPPED_VIEWS - 1, false, 0),
            AbiProfile::AmdW64_2M
        );
        assert_eq!(
            AbiProfile::classify(UNCAPPED_VIEWS - 1, true, 0),
            AbiProfile::AmdW32_2M
        );
    }

    #[test]
    fn pgsp_schema_v2_rejects_stale_v370_v1_pack_bytes_even_with_valid_footer() {
        assert_eq!(PGSP_VERSION, 2);
        let mut builder = PgspBuilder::new([0x42; 32]);
        let key = sample_section_key(AbiProfile::NvW32_1M, 0x99);
        let sec = builder.add_section(key).unwrap();
        builder.push_entry(
            sec,
            PackEntryInput {
                source_blake3: *blake3::hash(b"stale-v370-shader").as_bytes(),
                variant: ShaderVariant::Promoted,
                hw_stage: hw_stage_wire_byte(HwStage::Ps),
                rule_hash: [0u8; 32],
                diag_sensitive: false,
                has_bvh_auto: false,
                has_lds_fix: false,
                psh4_wire: crate::shader_cache::encode_wire_bytes(&sample_host_shader(
                    HwStage::Ps,
                    9,
                )),
            },
        );
        let (mut bytes, _) = builder.finish_to_vec().unwrap();
        // Downgrade wire version header field (`bytes[8..12]`) to stale v3.7.0 version `1`
        // and recompute the trailing BLAKE3 footer so ONLY the schema version differs.
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        let body_len = bytes.len() - FOOTER_BYTES;
        let recomputed_footer = *blake3::hash(&bytes[..body_len]).as_bytes();
        bytes[body_len..].copy_from_slice(&recomputed_footer);

        let err = PgspPack::from_bytes(bytes)
            .err()
            .expect("stale v3.7.0 PGSP_VERSION=1 packfile must be rejected cleanly");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }
}
