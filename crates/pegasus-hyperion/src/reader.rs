//! Verified `.pgtx` archive reader and optional zero-overhead multi-pack runtime store.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::error::{HyperionError, Result};
use crate::format::{
    EMPTY_BUCKET, PGTX_ALIGN, PGTX_ENTRY_SIZE, PGTX_HEADER_SIZE, PGTX_MAGIC, PGTX_VERSION,
    PgtxCodec, PgtxEntry, PgtxHeader, PgtxKey, align_up_64, decompress_zlib_exact,
    lookup_hash_table,
};

/// Verified, immutable handle to one baked `.pgtx` texture pack archive.
#[derive(Debug)]
pub struct PgtxPack {
    path: PathBuf,
    header: PgtxHeader,
    entries: Vec<PgtxEntry>,
    buckets: Vec<u32>,
}

impl PgtxPack {
    /// Opens `path`, parses its header + index tables, and strictly validates:
    /// - `PGTX0001` magic and version `1`,
    /// - exact file length against `header.total_file_size`,
    /// - 64-byte alignment of tables and every mip payload,
    /// - BLAKE3 header+index integrity digest,
    /// - valid codec/layout tags and payload bounds for every entry.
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

        if actual_size < PGTX_HEADER_SIZE as u64 {
            return Err(HyperionError::SizeMismatch {
                path,
                expected: PGTX_HEADER_SIZE as u64,
                actual: actual_size,
            });
        }

        let mut hdr_buf = [0u8; PGTX_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        let header = PgtxHeader::from_bytes(&hdr_buf);

        if header.magic != PGTX_MAGIC {
            return Err(HyperionError::InvalidMagic { path });
        }
        if header.version != PGTX_VERSION {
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

        // Validate table geometry and 64-byte alignment before allocating.
        let entries_byte_len = u64::from(header.entry_count)
            .checked_mul(PGTX_ENTRY_SIZE as u64)
            .ok_or_else(|| HyperionError::CorruptLayout {
                path: path.clone(),
                reason: "entry table byte size overflow",
            })?;
        let buckets_byte_len = u64::from(header.bucket_count)
            .checked_mul(size_of::<u32>() as u64)
            .ok_or_else(|| HyperionError::CorruptLayout {
                path: path.clone(),
                reason: "hash table byte size overflow",
            })?;

        let valid_buckets = if header.entry_count == 0 {
            header.bucket_count == 0
        } else {
            header.bucket_count.is_power_of_two()
                && header.bucket_count >= header.entry_count.saturating_mul(2)
        };
        if !valid_buckets {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "invalid hash table bucket count",
            });
        }

        let expected_entries_off = PGTX_HEADER_SIZE as u64;
        let expected_hash_off = align_up_64(expected_entries_off + entries_byte_len);
        let expected_payload_off = align_up_64(expected_hash_off + buckets_byte_len);
        if header.entries_offset != expected_entries_off
            || header.hash_table_offset != expected_hash_off
            || header.payload_offset != expected_payload_off
            || header.payload_offset > actual_size
        {
            return Err(HyperionError::CorruptLayout {
                path,
                reason: "section offsets misaligned or out of bounds",
            });
        }

        let mut entries_raw = vec![0u8; entries_byte_len as usize];
        file.seek(SeekFrom::Start(header.entries_offset))
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        file.read_exact(&mut entries_raw)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;

        let mut buckets_raw = vec![0u8; buckets_byte_len as usize];
        file.seek(SeekFrom::Start(header.hash_table_offset))
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;
        file.read_exact(&mut buckets_raw)
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?;

        let expected_digest = header.compute_index_digest(&entries_raw, &buckets_raw);
        if expected_digest != header.header_blake3 {
            return Err(HyperionError::HeaderChecksumMismatch { path });
        }

        let mut entries = Vec::with_capacity(header.entry_count as usize);
        for chunk in entries_raw.chunks_exact(PGTX_ENTRY_SIZE) {
            let entry = PgtxEntry::from_bytes(chunk.try_into().expect("64-byte entry"));
            // Validate codec, layout, alignment, and payload bounds.
            let _ = entry.codec_kind()?;
            let _ = entry.layout_kind_enum()?;
            if entry.payload_offset < header.payload_offset
                || !entry.payload_offset.is_multiple_of(PGTX_ALIGN)
            {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "entry payload offset misaligned or before payload region",
                });
            }
            let end = entry
                .payload_offset
                .checked_add(u64::from(entry.compressed_size))
                .ok_or_else(|| HyperionError::CorruptLayout {
                    path: path.clone(),
                    reason: "entry payload end overflow",
                })?;
            if end > actual_size {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "entry payload extends beyond end of archive",
                });
            }
            entries.push(entry);
        }

        let mut buckets = Vec::with_capacity(header.bucket_count as usize);
        for chunk in buckets_raw.chunks_exact(4) {
            let slot = u32::from_le_bytes(chunk.try_into().expect("4-byte bucket"));
            if slot != EMPTY_BUCKET && slot >= header.entry_count {
                return Err(HyperionError::CorruptLayout {
                    path,
                    reason: "hash bucket references out-of-range entry index",
                });
            }
            buckets.push(slot);
        }

        Ok(Self {
            path,
            header,
            entries,
            buckets,
        })
    }

    /// Filesystem path of this `.pgtx` archive.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Parsed and verified archive header.
    #[must_use]
    pub const fn header(&self) -> &PgtxHeader {
        &self.header
    }

    /// All entry records sorted by [`PgtxKey`].
    #[must_use]
    pub fn entries(&self) -> &[PgtxEntry] {
        &self.entries
    }

    /// Number of texture mip entries contained in this pack.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this pack was baked from `expected_source_blake3`.
    #[must_use]
    pub fn matches_source_digest(&self, expected_source_blake3: &[u8; 32]) -> bool {
        &self.header.source_blake3 == expected_source_blake3
    }

    /// O(1) hash-table lookup for `(archive_id, entry_hash, mip_level, array_slice)`.
    #[must_use]
    pub fn lookup(&self, key: PgtxKey) -> Option<&PgtxEntry> {
        lookup_hash_table(&self.entries, &self.buckets, key)
    }

    /// Reads the raw stored payload bytes for `entry` at its 64-byte-aligned offset.
    pub fn read_entry_raw(&self, entry: &PgtxEntry) -> Result<Vec<u8>> {
        let mut file = File::open(&self.path).map_err(|source| HyperionError::Io {
            path: self.path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(entry.payload_offset))
            .map_err(|source| HyperionError::Io {
                path: self.path.clone(),
                source,
            })?;
        let mut buf = vec![0u8; entry.compressed_size as usize];
        file.read_exact(&mut buf)
            .map_err(|source| HyperionError::Io {
                path: self.path.clone(),
                source,
            })?;
        Ok(buf)
    }

    /// Reads and decodes `entry` into PC linear layout bytes (`Uncompressed` passthrough or `Zlib` inflate).
    ///
    /// Returns [`HyperionError::GpuOnlyGDeflatePayload`] if the entry uses `PgtxCodec::GDeflate`
    /// (which should be DMA-submitted via DirectStorage with [`Self::read_entry_raw`] or file offset).
    pub fn read_entry_decoded(&self, entry: &PgtxEntry) -> Result<Vec<u8>> {
        let raw = self.read_entry_raw(entry)?;
        match entry.codec_kind()? {
            PgtxCodec::Uncompressed => {
                if raw.len() != entry.uncompressed_size as usize {
                    return Err(HyperionError::CorruptLayout {
                        path: self.path.clone(),
                        reason: "uncompressed payload length differs from uncompressed_size",
                    });
                }
                Ok(raw)
            }
            PgtxCodec::Zlib => decompress_zlib_exact(&raw, entry.uncompressed_size as usize),
            PgtxCodec::GDeflate => Err(HyperionError::GpuOnlyGDeflatePayload),
        }
    }
}

/// Optional multi-pack directory store used at runtime.
///
/// When `packs/` is absent or contains zero valid `.pgtx` packs, [`PackStore::open_optional`]
/// returns an empty store with zero open handles and an O(1) empty fast path so zero-bake
/// instant play executes with zero overhead.
#[derive(Debug, Default)]
pub struct PackStore {
    packs: Vec<PgtxPack>,
    corrupt_files: Vec<PathBuf>,
}

impl PackStore {
    /// Returns an empty no-op store (zero allocations, zero disk I/O).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            packs: Vec::new(),
            corrupt_files: Vec::new(),
        }
    }

    /// Scans `packs_dir` for `*.pgtx` archives and opens every valid pack.
    ///
    /// Missing directories return [`Self::empty`] without error so stock streaming runs unchanged.
    /// Corrupt `.pgtx` files are skipped safely, logged, and recorded in [`Self::corrupt_files`].
    #[must_use]
    pub fn open_optional(packs_dir: &Path) -> Self {
        if !packs_dir.is_dir() {
            return Self::empty();
        }
        let Ok(read_dir) = std::fs::read_dir(packs_dir) else {
            return Self::empty();
        };
        let mut paths: Vec<PathBuf> = read_dir
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("pgtx"))
            })
            .collect();
        paths.sort();

        let mut packs = Vec::new();
        let mut corrupt_files = Vec::new();
        for path in paths {
            match PgtxPack::open(&path) {
                Ok(pack) => packs.push(pack),
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "hyperion: skipping corrupt .pgtx pack");
                    corrupt_files.push(path);
                }
            }
        }
        Self {
            packs,
            corrupt_files,
        }
    }

    /// Returns `true` when no valid `.pgtx` packs are loaded (zero-bake instant play mode).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.packs.is_empty()
    }

    /// Number of valid mounted `.pgtx` packs.
    #[must_use]
    pub fn pack_count(&self) -> usize {
        self.packs.len()
    }

    /// Total mip entries indexed across all mounted packs.
    #[must_use]
    pub fn total_entries(&self) -> u64 {
        self.packs.iter().map(|p| p.entry_count() as u64).sum()
    }

    /// Mounted valid packs.
    #[must_use]
    pub fn packs(&self) -> &[PgtxPack] {
        &self.packs
    }

    /// Paths of `.pgtx` files rejected during [`Self::open_optional`].
    #[must_use]
    pub fn corrupt_files(&self) -> &[PathBuf] {
        &self.corrupt_files
    }

    /// Looks up `key` across all mounted packs whose `archive_id` matches (O(1) per matching pack).
    #[must_use]
    pub fn lookup(&self, key: PgtxKey) -> Option<(&PgtxPack, &PgtxEntry)> {
        if self.packs.is_empty() {
            return None;
        }
        for pack in &self.packs {
            if pack.header.archive_id == key.archive_id
                && let Some(entry) = pack.lookup(key)
            {
                return Some((pack, entry));
            }
        }
        None
    }
}
