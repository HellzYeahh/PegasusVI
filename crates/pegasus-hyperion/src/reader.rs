//! Verified `.pgtx` archive reader and optional zero-overhead multi-pack runtime store.

use std::collections::{HashMap, HashSet};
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
    /// Returns [`HyperionError::GpuOnlyGDeflatePayload`] for `GDeflate` or
    /// [`HyperionError::GpuOnlyZstdPayload`] for `Zstd` (which should be submitted via
    /// DirectStorage or decoded with [`crate::ds_codec::DsCodecInstance`]).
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
            PgtxCodec::Zstd => Err(HyperionError::GpuOnlyZstdPayload),
        }
    }
}

#[derive(Debug, Clone)]
enum PackIndexSlot {
    Single(u16),
    Multi(Vec<u16>),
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
    hash_to_packs: HashMap<u64, PackIndexSlot>,
    /// `entry_hash` values present in multiple packs with identical geometry/format
    /// for at least one `(mip, slice)` but differing pixel payloads (cannot be served
    /// safely without an explicit `archive_id`).
    ambiguous_hashes: HashSet<u64>,
}

impl PackStore {
    /// Returns an empty no-op store (zero allocations, zero disk I/O).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            packs: Vec::new(),
            corrupt_files: Vec::new(),
            hash_to_packs: HashMap::new(),
            ambiguous_hashes: HashSet::new(),
        }
    }

    /// Scans `packs_dir` for `*.pgtx` archives and opens every valid pack.
    ///
    /// Missing directories return [`Self::empty`] without error so stock streaming runs unchanged.
    /// Corrupt `.pgtx` files are skipped safely, logged, and recorded in [`Self::corrupt_files`].
    #[must_use]
    pub fn open_optional(packs_dir: &Path) -> Self {
        Self::open_optional_filtered(packs_dir, &HashSet::new())
    }

    /// Like [`Self::open_optional`], but skips any pack whose `archive_id` appears in
    /// `skip_archive_ids` (used so modded `.ttpf` VFS overlays always override baked packs).
    #[must_use]
    pub fn open_optional_filtered(packs_dir: &Path, skip_archive_ids: &HashSet<u64>) -> Self {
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
                Ok(pack) => {
                    if skip_archive_ids.contains(&pack.header.archive_id) {
                        tracing::info!(
                            path = %path.display(),
                            archive_id = format_args!("{:#018x}", pack.header.archive_id),
                            "hyperion: skipping baked .pgtx pack shadowed by active VFS mod"
                        );
                        continue;
                    }
                    packs.push(pack);
                }
                Err(err) => {
                    tracing::warn!(path = %path.display(), error = %err, "hyperion: skipping corrupt .pgtx pack");
                    corrupt_files.push(path);
                }
            }
        }

        // Build O(1) cross-pack entry_hash -> pack index map (deduplicated per pack).
        let mut hash_to_packs: HashMap<u64, PackIndexSlot> = HashMap::new();
        for (pack_idx, pack) in packs.iter().enumerate() {
            let Ok(idx_u16) = u16::try_from(pack_idx) else {
                break;
            };
            let mut last_hash: Option<u64> = None;
            for entry in &pack.entries {
                if last_hash == Some(entry.entry_hash) {
                    continue;
                }
                last_hash = Some(entry.entry_hash);
                match hash_to_packs.get_mut(&entry.entry_hash) {
                    None => {
                        hash_to_packs.insert(entry.entry_hash, PackIndexSlot::Single(idx_u16));
                    }
                    Some(slot) => match slot {
                        PackIndexSlot::Single(existing) => {
                            if *existing != idx_u16 {
                                let prev = *existing;
                                *slot = PackIndexSlot::Multi(vec![prev, idx_u16]);
                            }
                        }
                        PackIndexSlot::Multi(list) => {
                            if !list.contains(&idx_u16) {
                                list.push(idx_u16);
                            }
                        }
                    },
                }
            }
        }

        // Detect the tiny set of cross-pack `entry_hash` collisions whose geometry matches
        // across packs but whose payloads differ, so hash-only lookups never serve the wrong pack.
        let mut ambiguous_hashes: HashSet<u64> = HashSet::new();
        for (&entry_hash, slot) in &hash_to_packs {
            let PackIndexSlot::Multi(indices) = slot else {
                continue;
            };
            if is_multi_pack_hash_ambiguous(&packs, indices, entry_hash) {
                ambiguous_hashes.insert(entry_hash);
            }
        }
        if !ambiguous_hashes.is_empty() {
            tracing::debug!(
                ambiguous_hashes = ambiguous_hashes.len(),
                "hyperion: flagged cross-pack entry_hash collisions with differing payloads for stock fallback"
            );
        }

        Self {
            packs,
            corrupt_files,
            hash_to_packs,
            ambiguous_hashes,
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

    /// Number of cross-pack colliding `entry_hash` values guarded against ambiguous hash-only lookup.
    #[must_use]
    pub fn ambiguous_hash_count(&self) -> usize {
        self.ambiguous_hashes.len()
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

    /// O(1) cross-pack lookup by global 64-bit `entry_hash` (`rt.texinfo_name_hash`),
    /// `mip_level`, and `array_slice` without requiring an `archive_id`.
    ///
    /// Returns `None` if `entry_hash` collides across multiple packs with differing payloads.
    #[must_use]
    pub fn lookup_by_hash(
        &self,
        entry_hash: u64,
        mip_level: u16,
        array_slice: u16,
    ) -> Option<(&PgtxPack, &PgtxEntry)> {
        if self.packs.is_empty() || entry_hash == 0 {
            return None;
        }
        match self.hash_to_packs.get(&entry_hash)? {
            PackIndexSlot::Single(pack_idx) => {
                let pack = self.packs.get(usize::from(*pack_idx))?;
                let key =
                    PgtxKey::with_slice(pack.header.archive_id, entry_hash, mip_level, array_slice);
                pack.lookup(key).map(|entry| (pack, entry))
            }
            PackIndexSlot::Multi(indices) => {
                if self.ambiguous_hashes.contains(&entry_hash) {
                    return None;
                }
                for &pack_idx in indices {
                    if let Some(pack) = self.packs.get(usize::from(pack_idx)) {
                        let key = PgtxKey::with_slice(
                            pack.header.archive_id,
                            entry_hash,
                            mip_level,
                            array_slice,
                        );
                        if let Some(entry) = pack.lookup(key) {
                            return Some((pack, entry));
                        }
                    }
                }
                None
            }
        }
    }

    /// Geometry-aware cross-pack lookup by `entry_hash`, `mip_level`, and `array_slice`.
    ///
    /// For single-pack hashes (99.98%+ of all textures), runs the same O(1) fast path as
    /// [`Self::lookup_by_hash`]. For multi-pack hashes, filters candidate packs by exact
    /// `(dxgi_format, aligned_width, aligned_height, depth)` so collisions with distinct
    /// formats/dimensions resolve to their exact pack, while refusing ambiguous collisions
    /// where multiple packs share identical geometry but differing pixel payloads.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_by_hash_matching(
        &self,
        entry_hash: u64,
        mip_level: u16,
        array_slice: u16,
        dxgi_format: u32,
        aligned_width: u32,
        aligned_height: u32,
        depth: u16,
        block: u32,
    ) -> Option<(&PgtxPack, &PgtxEntry)> {
        if self.packs.is_empty() || entry_hash == 0 {
            return None;
        }
        match self.hash_to_packs.get(&entry_hash)? {
            PackIndexSlot::Single(pack_idx) => {
                let pack = self.packs.get(usize::from(*pack_idx))?;
                let key =
                    PgtxKey::with_slice(pack.header.archive_id, entry_hash, mip_level, array_slice);
                pack.lookup(key).map(|entry| (pack, entry))
            }
            PackIndexSlot::Multi(indices) => {
                let mut matched: Option<(&PgtxPack, &PgtxEntry)> = None;
                let mut match_count = 0usize;
                for &pack_idx in indices {
                    let Some(pack) = self.packs.get(usize::from(pack_idx)) else {
                        continue;
                    };
                    let key = PgtxKey::with_slice(
                        pack.header.archive_id,
                        entry_hash,
                        mip_level,
                        array_slice,
                    );
                    let Some(entry) = pack.lookup(key) else {
                        continue;
                    };
                    if entry.dxgi_format == dxgi_format
                        && entry.width.next_multiple_of(block) == aligned_width
                        && entry.height.next_multiple_of(block) == aligned_height
                        && entry.depth == depth
                    {
                        if matched.is_none() {
                            matched = Some((pack, entry));
                        }
                        match_count += 1;
                    }
                }
                if match_count == 1 {
                    return matched;
                }
                if match_count > 1 && !self.ambiguous_hashes.contains(&entry_hash) {
                    return matched;
                }
                None
            }
        }
    }
}

/// Checks whether `entry_hash` has two or more packs in `indices` that share the exact same
/// `(mip_level, array_slice, dxgi_format, width, height, depth)` but have differing payloads.
fn is_multi_pack_hash_ambiguous(packs: &[PgtxPack], indices: &[u16], entry_hash: u64) -> bool {
    type GeomKey = (u16, u16, u32, u32, u32, u16);
    let mut first_seen: HashMap<GeomKey, (&PgtxPack, &PgtxEntry)> = HashMap::new();
    for &pack_idx in indices {
        let Some(pack) = packs.get(usize::from(pack_idx)) else {
            continue;
        };
        let start = pack.entries.partition_point(|e| e.entry_hash < entry_hash);
        for entry in &pack.entries[start..] {
            if entry.entry_hash != entry_hash {
                break;
            }
            let geom: GeomKey = (
                entry.mip_level,
                entry.array_slice,
                entry.dxgi_format,
                entry.width,
                entry.height,
                entry.depth,
            );
            if let Some(&(prev_pack, prev_entry)) = first_seen.get(&geom) {
                if prev_entry.codec != entry.codec
                    || prev_entry.compressed_size != entry.compressed_size
                    || prev_entry.uncompressed_size != entry.uncompressed_size
                {
                    return true;
                }
                let raw_a = prev_pack.read_entry_raw(prev_entry);
                let raw_b = pack.read_entry_raw(entry);
                match (raw_a, raw_b) {
                    (Ok(a), Ok(b)) if a == b => {}
                    _ => return true,
                }
            } else {
                first_seen.insert(geom, (pack, entry));
            }
        }
    }
    false
}

#[cfg(test)]
mod multi_pack_collision_tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::{
        BakeControl, BakeTextureInput, PackStore, PgtxCodec, PgtxKey, SourceEncoding,
        archive_id_from_name, bake_archive_from_inputs,
    };

    #[test]
    fn pack_store_disambiguates_geometry_and_guards_payload_collisions() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "pegasus-hyperion-collision-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();

        let aid_a = archive_id_from_name("pack_a.ttpf");
        let aid_b = archive_id_from_name("pack_b.ttpf");
        let ctrl = BakeControl::new();

        let same_pixels = vec![0x5Au8; 16 * 16 * 4];
        let diff_a = vec![0x11u8; 16 * 16 * 4];
        let diff_b = vec![0xEEu8; 16 * 16 * 4];
        let small_b = vec![0x33u8; 8 * 8 * 4];

        bake_archive_from_inputs(
            aid_a,
            [0xA1; 32],
            &[
                // 1. Identical hash, geometry, and pixels across both packs.
                BakeTextureInput {
                    entry_hash: 0x1001,
                    mip_level: 0,
                    array_slice: 0,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    src_row_pitch: 64,
                    encoding: SourceEncoding::LinearRaw,
                    raw_bytes: same_pixels.clone(),
                },
                // 2. Colliding hash with distinct geometry (16x16 in A vs 8x8 in B).
                BakeTextureInput {
                    entry_hash: 0x2002,
                    mip_level: 0,
                    array_slice: 0,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    src_row_pitch: 64,
                    encoding: SourceEncoding::LinearRaw,
                    raw_bytes: diff_a.clone(),
                },
                // 3. Colliding hash with identical geometry but DIFFERENT pixels!
                BakeTextureInput {
                    entry_hash: 0x3003,
                    mip_level: 0,
                    array_slice: 0,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    src_row_pitch: 64,
                    encoding: SourceEncoding::LinearRaw,
                    raw_bytes: diff_a,
                },
            ],
            &dir.join("a_pack.pgtx"),
            PgtxCodec::Uncompressed,
            true,
            1,
            &ctrl,
        )
        .unwrap();

        bake_archive_from_inputs(
            aid_b,
            [0xB2; 32],
            &[
                BakeTextureInput {
                    entry_hash: 0x1001,
                    mip_level: 0,
                    array_slice: 0,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    src_row_pitch: 64,
                    encoding: SourceEncoding::LinearRaw,
                    raw_bytes: same_pixels,
                },
                BakeTextureInput {
                    entry_hash: 0x2002,
                    mip_level: 0,
                    array_slice: 0,
                    dxgi_format: 28,
                    width: 8,
                    height: 8,
                    depth: 1,
                    src_row_pitch: 32,
                    encoding: SourceEncoding::LinearRaw,
                    raw_bytes: small_b,
                },
                BakeTextureInput {
                    entry_hash: 0x3003,
                    mip_level: 0,
                    array_slice: 0,
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    src_row_pitch: 64,
                    encoding: SourceEncoding::LinearRaw,
                    raw_bytes: diff_b,
                },
            ],
            &dir.join("b_pack.pgtx"),
            PgtxCodec::Uncompressed,
            true,
            1,
            &ctrl,
        )
        .unwrap();

        let store = PackStore::open_optional(&dir);
        assert_eq!(store.pack_count(), 2);
        assert_eq!(store.ambiguous_hash_count(), 1);

        // Identical duplicate across packs still hits cleanly.
        assert!(store.lookup_by_hash(0x1001, 0, 0).is_some());
        assert!(
            store
                .lookup_by_hash_matching(0x1001, 0, 0, 28, 16, 16, 1, 1)
                .is_some()
        );

        // Distinct-geometry collision resolves to the exact matching pack for BOTH 16x16 and 8x8.
        let (p_big, _) = store
            .lookup_by_hash_matching(0x2002, 0, 0, 28, 16, 16, 1, 1)
            .expect("16x16 pack A");
        assert_eq!(p_big.header().archive_id, aid_a);
        let (p_small, _) = store
            .lookup_by_hash_matching(0x2002, 0, 0, 28, 8, 8, 1, 1)
            .expect("8x8 pack B");
        assert_eq!(p_small.header().archive_id, aid_b);

        // Same-geometry payload collision is refused on hash-only lookup, but exact archive_id works.
        assert!(store.lookup_by_hash(0x3003, 0, 0).is_none());
        assert!(
            store
                .lookup_by_hash_matching(0x3003, 0, 0, 28, 16, 16, 1, 1)
                .is_none()
        );
        let (p_exact_a, e_a) = store.lookup(PgtxKey::new(aid_a, 0x3003, 0)).unwrap();
        let (p_exact_b, e_b) = store.lookup(PgtxKey::new(aid_b, 0x3003, 0)).unwrap();
        assert_ne!(
            p_exact_a.read_entry_decoded(e_a).unwrap(),
            p_exact_b.read_entry_decoded(e_b).unwrap()
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
