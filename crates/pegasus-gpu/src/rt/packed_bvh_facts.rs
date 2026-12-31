//! Phase 4A `packed-bvh-facts`: serve RAGE's 3 CPU dehydrated-BVH header-word
//! reads from compact offline BVH facts tables when available, eliminating the
//! need to keep or stream gigabytes of unusable console-prebuilt BVH bytes.
//!
//! # Supported Binary Pack Formats
//! 1. **Phase 4B `.pgbf` (`PGBF0001`, primary offline format):**
//!    - 128-byte header (`magic = b"PGBF0001"`, `version = 1`, `entry_count`,
//!      `total_file_size`, `total_skipped_bvh_bytes`, `source_digest`, and
//!      32-byte `header_blake3` over `&header[..96]` + all entry bytes).
//!    - `entry_count` × 40-byte `PgbfEntry` records:
//!      `archive_id: u64`, `entry_hash: u64`, `resource_version: u32`,
//!      `skipped_bvh_bytes: u32`, `header_words: [u32; 3]`, `reserved: u32`.
//! 2. **Compact `PGBV` v1 (`PGBV`, lightweight direct key table):**
//!    - 16-byte header (`magic = b"PGBV"`, `version = 1`, `count`, FNV-1a sum)
//!      followed by `count` × 20-byte `(key: u64, [u32; 3])` records.
//!
//! # Zero-Bake Compatibility
//! When no offline facts table is loaded (default zero-bake play), every lookup
//! returns `None` in 1 acquire byte load and zero locks, and `rt/build.rs` reads
//! live title memory as before. Opt-out toggle: `PEGASUS_PACKED_BVH_FACTS=0`.
//! Optional explicit file/directory mount: `PEGASUS_PACKED_BVH_FACTS_FILE` or
//! `PEGASUS_PACKED_BVH_FACTS_DIR` (scans `.pgbf` and `.pgbv` packs).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{OnceLock, RwLock};

const PGBV_MAGIC: [u8; 4] = *b"PGBV";
const PGBV_VERSION: u32 = 1;
const PGBV_HEADER_BYTES: usize = 16;
const PGBV_RECORD_BYTES: usize = 20;

const PGBF_MAGIC: [u8; 8] = *b"PGBF0001";
const PGBF_VERSION: u32 = 1;
const PGBF_HEADER_BYTES: usize = 128;
const PGBF_ENTRY_BYTES: usize = 40;

const MAX_ENTRIES: usize = 4_000_000;

/// Diagnostic opt-out parser for `PEGASUS_PACKED_BVH_FACTS` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether compact offline BVH facts lookup is active.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_PACKED_BVH_FACTS").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "rt/packed_bvh_facts: compact offline 3-word BVH header facts policy"
        );
        on
    })
}

/// The exact 3 CPU header words RAGE reads from a console dehydrated BVH.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhHeaderFacts {
    /// Header dword 0 (flags / metadata).
    pub word0: u32,
    /// Header dword 3 (leaf count).
    pub leaf_count: u32,
    /// Header dword 13 (arrays byte offset).
    pub arrays_offset: u32,
}

impl BvhHeaderFacts {
    #[inline]
    pub const fn from_words(words: [u32; 3]) -> Self {
        Self {
            word0: words[0],
            leaf_count: words[1],
            arrays_offset: words[2],
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub const fn as_three_words(self) -> [u32; 3] {
        [self.word0, self.leaf_count, self.arrays_offset]
    }

    /// Expands the 3 CPU words into the canonical 14-dword dehydrated header
    /// layout consumed by `rt/build.rs` and `rt/vault.rs`.
    #[inline]
    pub const fn to_dehydrated_header14(self) -> [u32; 14] {
        let mut hdr = [0u32; 14];
        hdr[0] = self.word0;
        hdr[3] = self.leaf_count;
        hdr[13] = self.arrays_offset;
        hdr
    }
}

/// One parsed Phase 4B `.pgbf` (`PGBF0001`) BVH header-facts record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PgbfFactRecord {
    pub archive_id: u64,
    pub entry_hash: u64,
    pub resource_version: u32,
    pub skipped_bvh_bytes: u32,
    pub facts: BvhHeaderFacts,
}

/// Deterministic composite key mixing `(archive_id, entry_hash)` for `.pgbf` lookups.
#[inline]
pub const fn pgbf_entry_key(archive_id: u64, entry_hash: u64) -> u64 {
    let mut x = archive_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ entry_hash.rotate_left(17);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    if x == 0 { 1 } else { x }
}

#[inline]
fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Serializes `(key, [word0, leaf_count, arrays_offset])` pairs into the
/// compact `PGBV` v1 binary table format (sorted ascending by key).
#[allow(dead_code)]
pub fn serialize_facts(entries: &[(u64, [u32; 3])]) -> Vec<u8> {
    let mut sorted: Vec<(u64, [u32; 3])> = entries.to_vec();
    sorted.sort_unstable_by_key(|&(k, _)| k);
    sorted.dedup_by_key(|e| e.0);

    let payload_len = sorted.len() * PGBV_RECORD_BYTES;
    let mut out = Vec::with_capacity(PGBV_HEADER_BYTES + payload_len);
    out.extend_from_slice(&PGBV_MAGIC);
    out.extend_from_slice(&PGBV_VERSION.to_le_bytes());
    out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // checksum placeholder

    for &(key, words) in &sorted {
        out.extend_from_slice(&key.to_le_bytes());
        out.extend_from_slice(&words[0].to_le_bytes());
        out.extend_from_slice(&words[1].to_le_bytes());
        out.extend_from_slice(&words[2].to_le_bytes());
    }
    let checksum = fnv1a_32(&out[PGBV_HEADER_BYTES..]);
    out[12..16].copy_from_slice(&checksum.to_le_bytes());
    out
}

/// Deserializes and strictly validates a Phase 4B `.pgbf` (`PGBF0001`) pack
/// (128-byte header + BLAKE3 digest + 40-byte entries).
pub fn deserialize_pgbf_facts(raw: &[u8]) -> Result<Vec<PgbfFactRecord>, &'static str> {
    if raw.len() < PGBF_HEADER_BYTES {
        return Err("pgbf pack shorter than 128-byte header");
    }
    if raw[0..8] != PGBF_MAGIC {
        return Err("pgbf invalid magic");
    }
    let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    if version != PGBF_VERSION {
        return Err("pgbf unsupported version");
    }
    let entry_count = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
    if entry_count > MAX_ENTRIES {
        return Err("pgbf entry count exceeds safety limit");
    }
    let total_file_size = u64::from_le_bytes([
        raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
    ]);
    let expected_len = PGBF_HEADER_BYTES
        .checked_add(
            entry_count
                .checked_mul(PGBF_ENTRY_BYTES)
                .ok_or("pgbf entry table length overflow")?,
        )
        .ok_or("pgbf total length overflow")?;
    if raw.len() != expected_len || total_file_size != raw.len() as u64 {
        return Err("pgbf file size mismatch");
    }
    let mut stored_blake3 = [0u8; 32];
    stored_blake3.copy_from_slice(&raw[96..128]);
    let entries_raw = &raw[PGBF_HEADER_BYTES..];
    let mut hasher = blake3::Hasher::new();
    hasher.update(&raw[..96]);
    hasher.update(entries_raw);
    if *hasher.finalize().as_bytes() != stored_blake3 {
        return Err("pgbf header blake3 mismatch");
    }
    let mut out = Vec::with_capacity(entry_count);
    for chunk in entries_raw.chunks_exact(PGBF_ENTRY_BYTES) {
        let archive_id = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let entry_hash = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        let resource_version = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
        let skipped_bvh_bytes = u32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
        let w0 = u32::from_le_bytes([chunk[24], chunk[25], chunk[26], chunk[27]]);
        let w1 = u32::from_le_bytes([chunk[28], chunk[29], chunk[30], chunk[31]]);
        let w2 = u32::from_le_bytes([chunk[32], chunk[33], chunk[34], chunk[35]]);
        out.push(PgbfFactRecord {
            archive_id,
            entry_hash,
            resource_version,
            skipped_bvh_bytes,
            facts: BvhHeaderFacts::from_words([w0, w1, w2]),
        });
    }
    Ok(out)
}

/// Deserializes and validates a `PGBV` v1 compact BVH facts table.
fn deserialize_pgbv_facts(raw: &[u8]) -> Result<Vec<(u64, BvhHeaderFacts)>, &'static str> {
    if raw.len() < PGBV_HEADER_BYTES {
        return Err("packed BVH facts buffer shorter than header");
    }
    if raw[0..4] != PGBV_MAGIC {
        return Err("packed BVH facts invalid magic");
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != PGBV_VERSION {
        return Err("packed BVH facts unsupported version");
    }
    let count = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    if count > MAX_ENTRIES {
        return Err("packed BVH facts entry count exceeds safety limit");
    }
    let expected_len = PGBV_HEADER_BYTES
        .checked_add(
            count
                .checked_mul(PGBV_RECORD_BYTES)
                .ok_or("packed BVH facts length overflow")?,
        )
        .ok_or("packed BVH facts length overflow")?;
    if raw.len() != expected_len {
        return Err("packed BVH facts truncated or trailing bytes");
    }
    let stored_sum = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let actual_sum = fnv1a_32(&raw[PGBV_HEADER_BYTES..]);
    if stored_sum != actual_sum {
        return Err("packed BVH facts checksum mismatch");
    }
    let mut out = Vec::with_capacity(count);
    for chunk in raw[PGBV_HEADER_BYTES..].chunks_exact(PGBV_RECORD_BYTES) {
        let key = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let w0 = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let w1 = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let w2 = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
        out.push((key, BvhHeaderFacts::from_words([w0, w1, w2])));
    }
    Ok(out)
}

/// Auto-detects and deserializes either a Phase 4B `.pgbf` (`PGBF0001`) pack or
/// a compact `PGBV` v1 facts table into `(key, BvhHeaderFacts)` pairs.
///
/// For `.pgbf` packs, each entry is indexed by `pgbf_entry_key(archive_id, entry_hash)`
/// (and unambiguous `entry_hash` keys are also preserved by [`PackedBvhFactsRegistry::insert_pgbf`]).
#[allow(dead_code)]
pub fn deserialize_facts(raw: &[u8]) -> Result<Vec<(u64, BvhHeaderFacts)>, &'static str> {
    if raw.len() >= PGBF_MAGIC.len() && raw[0..8] == PGBF_MAGIC {
        let records = deserialize_pgbf_facts(raw)?;
        Ok(records
            .into_iter()
            .map(|r| (pgbf_entry_key(r.archive_id, r.entry_hash), r.facts))
            .collect())
    } else {
        deserialize_pgbv_facts(raw)
    }
}

/// In-memory lookup registry mapping offline content keys, `(archive_id, entry_hash)`
/// `.pgbf` pairs, and live dehydrated addresses to compact 3-word BVH header facts.
#[derive(Default)]
pub(crate) struct PackedBvhFactsRegistry {
    by_key: HashMap<u64, BvhHeaderFacts>,
    by_archive_entry: HashMap<(u64, u64), BvhHeaderFacts>,
    by_dehydrated_addr: HashMap<u64, u64>,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl PackedBvhFactsRegistry {
    pub(crate) fn insert_entries(
        &mut self,
        entries: impl IntoIterator<Item = (u64, BvhHeaderFacts)>,
    ) -> usize {
        let mut added = 0usize;
        for (key, facts) in entries {
            if key != 0 {
                self.by_key.insert(key, facts);
                added += 1;
            }
        }
        added
    }

    /// Inserts Phase 4B `.pgbf` records under both `(archive_id, entry_hash)` and
    /// `pgbf_entry_key(archive_id, entry_hash)` (plus `entry_hash` when unambiguous).
    pub(crate) fn insert_pgbf(
        &mut self,
        records: impl IntoIterator<Item = PgbfFactRecord>,
    ) -> usize {
        let mut added = 0usize;
        for rec in records {
            let composite = pgbf_entry_key(rec.archive_id, rec.entry_hash);
            self.by_archive_entry
                .insert((rec.archive_id, rec.entry_hash), rec.facts);
            self.by_key.insert(composite, rec.facts);
            if rec.entry_hash != 0 {
                self.by_key.entry(rec.entry_hash).or_insert(rec.facts);
            }
            added += 1;
        }
        added
    }

    #[allow(dead_code)]
    pub(crate) fn bind_address(&mut self, dehydrated_addr: u64, key: u64) {
        if dehydrated_addr != 0 && key != 0 {
            self.by_dehydrated_addr.insert(dehydrated_addr, key);
        }
    }

    pub(crate) fn unbind_range(&mut self, start: u64, end: u64) -> usize {
        if start >= end || self.by_dehydrated_addr.is_empty() {
            return 0;
        }
        let before = self.by_dehydrated_addr.len();
        self.by_dehydrated_addr
            .retain(|&addr, _| addr < start || addr >= end);
        before - self.by_dehydrated_addr.len()
    }

    #[cfg(test)]
    pub(crate) fn lookup_key(&mut self, key: u64) -> Option<BvhHeaderFacts> {
        if key == 0 {
            return None;
        }
        match self.by_key.get(&key).copied() {
            Some(f) => {
                self.hits += 1;
                Some(f)
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn lookup_archive_entry(
        &mut self,
        archive_id: u64,
        entry_hash: u64,
    ) -> Option<BvhHeaderFacts> {
        match self
            .by_archive_entry
            .get(&(archive_id, entry_hash))
            .copied()
        {
            Some(f) => {
                self.hits += 1;
                Some(f)
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn lookup_dehydrated(
        &mut self,
        dehydrated_addr: u64,
        header_addr: u64,
    ) -> Option<BvhHeaderFacts> {
        let key = self
            .by_dehydrated_addr
            .get(&dehydrated_addr)
            .or_else(|| self.by_dehydrated_addr.get(&header_addr))
            .copied()
            .or_else(|| {
                self.by_key
                    .contains_key(&dehydrated_addr)
                    .then_some(dehydrated_addr)
            })?;
        self.lookup_key(key)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.by_key.len()
    }
}

/// Fast-reject state: `0` = uninitialized, `1` = initialized empty, `2` = active.
/// Keeps zero-bake gameplay overhead to 1 acquire byte load and zero locks while
/// still initializing `PEGASUS_PACKED_BVH_FACTS_FILE` / `PEGASUS_PACKED_BVH_FACTS_DIR`
/// automatically on first lookup.
static FACTS_STATE: AtomicU8 = AtomicU8::new(0);
static GLOBAL_FACTS: OnceLock<RwLock<PackedBvhFactsRegistry>> = OnceLock::new();

fn load_bytes_into(reg: &mut PackedBvhFactsRegistry, raw: &[u8]) -> Result<usize, &'static str> {
    if raw.len() >= PGBF_MAGIC.len() && raw[0..8] == PGBF_MAGIC {
        let records = deserialize_pgbf_facts(raw)?;
        Ok(reg.insert_pgbf(records))
    } else {
        let entries = deserialize_pgbv_facts(raw)?;
        Ok(reg.insert_entries(entries))
    }
}

fn load_path_into(reg: &mut PackedBvhFactsRegistry, path: &Path) -> Result<usize, &'static str> {
    let bytes = std::fs::read(path).map_err(|_| "failed to read facts file")?;
    load_bytes_into(reg, &bytes)
}

fn global_facts() -> &'static RwLock<PackedBvhFactsRegistry> {
    GLOBAL_FACTS.get_or_init(|| {
        let mut reg = PackedBvhFactsRegistry::default();
        if let Ok(path) = pegasus_core::env::var("PEGASUS_PACKED_BVH_FACTS_FILE") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                match load_path_into(&mut reg, Path::new(trimmed)) {
                    Ok(added) => {
                        tracing::info!(
                            path = trimmed,
                            entries = added,
                            "rt/packed_bvh_facts: loaded compact offline BVH facts table"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = trimmed,
                            reason = err,
                            "rt/packed_bvh_facts: ignoring invalid offline facts table (falling back to live title memory)"
                        );
                    }
                }
            }
        }
        if let Ok(dir) = pegasus_core::env::var("PEGASUS_PACKED_BVH_FACTS_DIR") {
            let trimmed = dir.trim();
            if !trimmed.is_empty()
                && let Ok(rd) = std::fs::read_dir(trimmed)
            {
                let mut total = 0usize;
                for entry in rd.flatten() {
                    let p = entry.path();
                    let ext_ok = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| {
                            e.eq_ignore_ascii_case("pgbf") || e.eq_ignore_ascii_case("pgbv")
                        });
                    if ext_ok && let Ok(added) = load_path_into(&mut reg, &p) {
                        total += added;
                    }
                }
                if total > 0 {
                    tracing::info!(
                        dir = trimmed,
                        entries = total,
                        "rt/packed_bvh_facts: mounted offline .pgbf/.pgbv directory"
                    );
                }
            }
        }
        let mode = if reg.len() == 0 { 1 } else { 2 };
        let _ = FACTS_STATE.compare_exchange(0, mode, Ordering::Release, Ordering::Relaxed);
        RwLock::new(reg)
    })
}

#[inline]
fn facts_active() -> bool {
    match FACTS_STATE.load(Ordering::Acquire) {
        2 => true,
        1 => false,
        _ => {
            let _ = global_facts();
            FACTS_STATE.load(Ordering::Acquire) == 2
        }
    }
}

/// Registers `(key, [word0, leaf_count, arrays_offset])` facts into the global table.
#[allow(dead_code)]
pub fn register_facts(entries: &[(u64, [u32; 3])]) -> usize {
    if entries.is_empty() {
        return 0;
    }
    let mut reg = global_facts().write().unwrap_or_else(|e| e.into_inner());
    let added = reg.insert_entries(
        entries
            .iter()
            .map(|&(k, w)| (k, BvhHeaderFacts::from_words(w))),
    );
    if reg.len() > 0 {
        FACTS_STATE.store(2, Ordering::Release);
    }
    added
}

/// Loads either a Phase 4B `.pgbf` (`PGBF0001`) or `PGBV` v1 byte blob into
/// the global BVH facts table.
#[allow(dead_code)]
pub fn load_facts_bytes(raw: &[u8]) -> Result<usize, &'static str> {
    let mut reg = global_facts().write().unwrap_or_else(|e| e.into_inner());
    let added = load_bytes_into(&mut reg, raw)?;
    if reg.len() > 0 {
        FACTS_STATE.store(2, Ordering::Release);
    }
    Ok(added)
}

/// Loads a `.pgbf` or `.pgbv` file from disk into the global BVH facts table.
#[allow(dead_code)]
pub fn load_facts_file(path: &Path) -> Result<usize, &'static str> {
    let bytes = std::fs::read(path).map_err(|_| "failed to read facts file")?;
    load_facts_bytes(&bytes)
}

/// Associates a live dehydrated BVH address with an offline fact key.
#[allow(dead_code)]
pub fn bind_dehydrated_address(dehydrated_addr: u64, key: u64) {
    if dehydrated_addr == 0 || key == 0 {
        return;
    }
    let mut reg = global_facts().write().unwrap_or_else(|e| e.into_inner());
    reg.bind_address(dehydrated_addr, key);
}

/// Removes dehydrated address bindings inside `[start, end)` when streaming chunks free.
pub(super) fn unbind_dehydrated_range(start: u64, end: u64) {
    if GLOBAL_FACTS.get().is_none() || start >= end {
        return;
    }
    let mut reg = global_facts().write().unwrap_or_else(|e| e.into_inner());
    reg.unbind_range(start, end);
}

/// Serves RAGE's 3 CPU header words by content key when offline facts are loaded.
#[allow(dead_code)]
pub fn lookup_header_words(key: u64) -> Option<[u32; 3]> {
    if !is_enabled() || !facts_active() || key == 0 {
        return None;
    }
    let reg = global_facts().read().unwrap_or_else(|e| e.into_inner());
    reg.by_key.get(&key).map(|f| f.as_three_words())
}

/// Serves RAGE's 3 CPU header words by Phase 4B `.pgbf` `(archive_id, entry_hash)` pair.
#[allow(dead_code)]
pub fn lookup_pgbf_header_words(archive_id: u64, entry_hash: u64) -> Option<[u32; 3]> {
    if !is_enabled() || !facts_active() {
        return None;
    }
    let reg = global_facts().read().unwrap_or_else(|e| e.into_inner());
    reg.by_archive_entry
        .get(&(archive_id, entry_hash))
        .map(|f| f.as_three_words())
}

/// Serves compact offline BVH facts for `(dehydrated_addr, header_addr)` during
/// `rt/build.rs::dehydrated_header_and_span`, avoiding reads of stripped Xbox BVH bytes.
pub(super) fn lookup_for_dehydrated(
    dehydrated_addr: u64,
    header_addr: u64,
) -> Option<BvhHeaderFacts> {
    if !is_enabled() || !facts_active() {
        return None;
    }
    let reg = global_facts().read().unwrap_or_else(|e| e.into_inner());
    let key = reg
        .by_dehydrated_addr
        .get(&dehydrated_addr)
        .or_else(|| reg.by_dehydrated_addr.get(&header_addr))
        .copied()
        .or_else(|| {
            reg.by_key
                .contains_key(&dehydrated_addr)
                .then_some(dehydrated_addr)
        })?;
    reg.by_key.get(&key).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_pgbf(records: &[(u64, u64, u32, u32, [u32; 3])]) -> Vec<u8> {
        let mut entries_raw = Vec::with_capacity(records.len() * PGBF_ENTRY_BYTES);
        let mut total_skipped = 0u64;
        for &(archive_id, entry_hash, res_ver, skipped, words) in records {
            total_skipped += u64::from(skipped);
            entries_raw.extend_from_slice(&archive_id.to_le_bytes());
            entries_raw.extend_from_slice(&entry_hash.to_le_bytes());
            entries_raw.extend_from_slice(&res_ver.to_le_bytes());
            entries_raw.extend_from_slice(&skipped.to_le_bytes());
            entries_raw.extend_from_slice(&words[0].to_le_bytes());
            entries_raw.extend_from_slice(&words[1].to_le_bytes());
            entries_raw.extend_from_slice(&words[2].to_le_bytes());
            entries_raw.extend_from_slice(&0u32.to_le_bytes());
        }
        let total_file_size = (PGBF_HEADER_BYTES + entries_raw.len()) as u64;
        let mut header = [0u8; PGBF_HEADER_BYTES];
        header[0..8].copy_from_slice(&PGBF_MAGIC);
        header[8..12].copy_from_slice(&PGBF_VERSION.to_le_bytes());
        header[16..20].copy_from_slice(&(records.len() as u32).to_le_bytes());
        header[24..32].copy_from_slice(&total_file_size.to_le_bytes());
        header[32..40].copy_from_slice(&total_skipped.to_le_bytes());
        let mut hasher = blake3::Hasher::new();
        hasher.update(&header[..96]);
        hasher.update(&entries_raw);
        header[96..128].copy_from_slice(hasher.finalize().as_bytes());
        let mut out = Vec::with_capacity(total_file_size as usize);
        out.extend_from_slice(&header);
        out.extend_from_slice(&entries_raw);
        out
    }

    #[test]
    fn packed_bvh_facts_serialize_round_trip_and_reject_corruption() {
        let input = [
            (0x2000u64, [0x11, 4096, 0x100]),
            (0x1000u64, [0x22, 8192, 0x200]),
            (0x2000u64, [0x11, 4096, 0x100]), // duplicate deduplicated
        ];
        let bytes = serialize_facts(&input);
        assert_eq!(bytes.len(), PGBV_HEADER_BYTES + 2 * PGBV_RECORD_BYTES);
        let parsed = deserialize_facts(&bytes).expect("valid PGBV table");
        assert_eq!(parsed.len(), 2);
        assert_eq!(
            parsed[0],
            (0x1000, BvhHeaderFacts::from_words([0x22, 8192, 0x200]))
        );
        assert_eq!(
            parsed[1],
            (0x2000, BvhHeaderFacts::from_words([0x11, 4096, 0x100]))
        );

        // Corrupt checksum / magic / version / truncation all fail cleanly.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(deserialize_facts(&bad_magic).is_err());

        let mut bad_ver = bytes.clone();
        bad_ver[4] = 9;
        assert!(deserialize_facts(&bad_ver).is_err());

        let mut bad_sum = bytes.clone();
        bad_sum[PGBV_HEADER_BYTES + 10] ^= 0xFF;
        assert!(deserialize_facts(&bad_sum).is_err());

        assert!(deserialize_facts(&bytes[..bytes.len() - 1]).is_err());
        assert!(deserialize_facts(&bytes[..4]).is_err());
    }

    #[test]
    fn packed_bvh_facts_parses_phase4b_pgbf0001_pack_and_verifies_blake3() {
        let pack = build_test_pgbf(&[
            (0x101, 0xDEAD_BEEF_0001, 4, 1_048_576, [0x1234, 9001, 0x380]),
            (0x202, 0xDEAD_BEEF_0002, 4, 2_097_152, [0x5678, 4500, 0x180]),
        ]);
        let records = deserialize_pgbf_facts(&pack).expect("valid PGBF0001 pack");
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].archive_id, 0x101);
        assert_eq!(records[0].entry_hash, 0xDEAD_BEEF_0001);
        assert_eq!(records[0].skipped_bvh_bytes, 1_048_576);
        assert_eq!(records[0].facts.as_three_words(), [0x1234, 9001, 0x380]);

        // Auto-detect via `deserialize_facts` succeeds cleanly too.
        let auto = deserialize_facts(&pack).expect("auto-detect PGBF0001");
        assert_eq!(auto.len(), 2);
        assert_eq!(auto[0].0, pgbf_entry_key(0x101, 0xDEAD_BEEF_0001));

        // Registry indexes both `(archive_id, entry_hash)` and composite key.
        let mut reg = PackedBvhFactsRegistry::default();
        assert_eq!(reg.insert_pgbf(records), 2);
        assert_eq!(
            reg.lookup_archive_entry(0x202, 0xDEAD_BEEF_0002)
                .map(BvhHeaderFacts::as_three_words),
            Some([0x5678, 4500, 0x180])
        );
        reg.bind_address(0x9000_2000, pgbf_entry_key(0x101, 0xDEAD_BEEF_0001));
        assert_eq!(
            reg.lookup_dehydrated(0x9000_2000, 0)
                .map(BvhHeaderFacts::as_three_words),
            Some([0x1234, 9001, 0x380])
        );

        // Tampering with payload breaks BLAKE3 verification cleanly.
        let mut tampered = pack.clone();
        tampered[PGBF_HEADER_BYTES + 24] ^= 0x01;
        assert!(deserialize_pgbf_facts(&tampered).is_err());
        assert!(deserialize_facts(&tampered).is_err());

        // Truncated pack rejected cleanly.
        assert!(deserialize_pgbf_facts(&pack[..pack.len() - 4]).is_err());
    }

    #[test]
    fn packed_bvh_facts_registry_serves_3_cpu_words_and_cleans_up_on_range_release() {
        let mut reg = PackedBvhFactsRegistry::default();
        let facts = BvhHeaderFacts::from_words([0xCAFE, 12_345, 0x400]);
        assert_eq!(reg.insert_entries([(0xAAAA_BBBB, facts)]), 1);
        reg.bind_address(0x7000_1000, 0xAAAA_BBBB);

        let got = reg
            .lookup_dehydrated(0x7000_1000, 0)
            .expect("bound dehydrated address hits");
        assert_eq!(got.as_three_words(), [0xCAFE, 12_345, 0x400]);
        let hdr14 = got.to_dehydrated_header14();
        assert_eq!(hdr14[0], 0xCAFE);
        assert_eq!(hdr14[3], 12_345);
        assert_eq!(hdr14[13], 0x400);

        // Unbound address misses cleanly.
        assert_eq!(reg.lookup_dehydrated(0x7000_9000, 0x7000_9000), None);

        // Streaming range unbind removes address bindings in [lo, hi) only.
        reg.bind_address(0x7000_5000, 0xAAAA_BBBB);
        assert_eq!(reg.unbind_range(0x7000_0000, 0x7000_4000), 1);
        assert_eq!(reg.lookup_dehydrated(0x7000_1000, 0), None);
        assert_eq!(reg.lookup_dehydrated(0x7000_5000, 0), Some(facts));
    }

    #[test]
    fn packed_bvh_facts_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("false")));
    }
}
