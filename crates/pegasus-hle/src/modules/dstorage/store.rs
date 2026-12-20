//! Persistent disk cache for BCPack-decompressed DirectStorage payloads.
//!
//! Only file-backed BCPack requests (with or without a preceding zlib stage)
//! are cached; plain copies, zlib-only requests, and memory-backed sources are
//! bypassed. Failed decodes are never persisted.
//!
//! On disk inside the cache subdirectory, two append-only binary files are
//! maintained:
//! - `data.bin`: a 64-byte CRC-protected header followed by variable-length
//!   self-verifying payload frames (`PGDS` magic, length, payload CRC-32,
//!   frame header CRC-32, 256-bit BLAKE3 cache key, and decoded bytes).
//! - `index.bin`: a 64-byte CRC-protected header followed by fixed 52-byte
//!   catalog records (`cache_key`, `data_offset`, `payload_len`,
//!   `payload_crc`, and `record_crc`), written strictly after the data frame.
//!
//! Both file headers embed the format version, file role, and a BLAKE3
//! fingerprint of the BCPack decoder source, built-in tables, and BC7 mode.
//! A header mismatch resets both files cleanly so incompatible or legacy cache
//! files are reclaimed automatically. Torn tails from abrupt termination are
//! detected and truncated on mount.

use std::cell::OnceCell;
use std::collections::{HashMap, VecDeque};
use std::fs as host_fs;
use std::io::{self, ErrorKind};
use std::os::windows::fs::{FileExt as _, MetadataExt as _, OpenOptionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use super::{OPT_BCPACK_MASK, OPT_SRC_MEMORY, OPT_ZLIB, RawRequest};

const CACHE_FILE_MAGIC: &[u8; 16] = b"PEGASUS_DSBC_01\0";
const CACHE_FORMAT_VERSION: u32 = 2;
const FILE_ROLE_DATA: u32 = 1;
const FILE_ROLE_INDEX: u32 = 2;
const FILE_HEADER_LEN: usize = 64;

const FRAME_MAGIC: [u8; 4] = *b"PGDS";
const FRAME_HEADER_LEN: usize = 48;
const INDEX_RECORD_LEN: usize = 52;

const MAX_PENDING_BYTES: u64 = 256 << 20;
const DEFAULT_CAP_GIB: u64 = 256;

const WIN_SHARE_READ: u32 = 1;
const WIN_SHARE_WRITE: u32 = 2;

const STATE_IDLE: u8 = 0;
const STATE_MOUNTING: u8 = 1;
const STATE_ACTIVE: u8 = 2;
const STATE_DISABLED: u8 = 3;

/// Returns whether cache-hit verification (`PEGASUS_DSTORAGE_CACHE_CHECK=1`)
/// is active in `diagnostics` builds.
pub(super) fn verify_mode() -> bool {
    if !cfg!(feature = "diagnostics") {
        return false;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        pegasus_core::env::var_os("PEGASUS_DSTORAGE_CACHE_CHECK").is_some_and(|val| val == "1")
    })
}

/// Identity of an opened title file used to key cached BCPack decodes.
#[derive(Clone)]
pub(super) struct SourceFileTag {
    lower_path: Arc<str>,
    file_size: u64,
    last_write_time: u64,
}

impl SourceFileTag {
    /// Captures the lowercase path, byte size, and Windows modification
    /// timestamp for an open file handle.
    pub(super) fn from_open_file(path: &str, file: &host_fs::File) -> Option<Self> {
        let metadata = file.metadata().ok()?;
        Some(Self {
            lower_path: Arc::from(path.to_lowercase()),
            file_size: metadata.file_size(),
            last_write_time: metadata.last_write_time(),
        })
    }

    #[cfg(test)]
    fn synthetic(path: &str, file_size: u64, last_write_time: u64) -> Self {
        Self {
            lower_path: Arc::from(path.to_lowercase()),
            file_size,
            last_write_time,
        }
    }
}

/// 256-bit BLAKE3 digest uniquely identifying a file-backed BCPack request.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct CacheKey([u8; 32]);

impl CacheKey {
    fn compute(file: &SourceFileTag, req: &RawRequest) -> Self {
        let decode_bits = (req.options & (OPT_ZLIB | OPT_BCPACK_MASK)) as u32;
        let inter_size = if (req.options & OPT_ZLIB) != 0 {
            req.intermediate_size
        } else {
            0
        };
        let path_bytes = file.lower_path.as_bytes();

        let mut state = blake3::Hasher::new();
        state.update(&(path_bytes.len() as u64).to_le_bytes());
        state.update(path_bytes);
        state.update(&file.file_size.to_le_bytes());
        state.update(&file.last_write_time.to_le_bytes());
        state.update(&req.offset.to_le_bytes());
        state.update(&req.source_size.to_le_bytes());
        state.update(&inter_size.to_le_bytes());
        state.update(&req.destination_size.to_le_bytes());
        state.update(&decode_bits.to_le_bytes());
        Self(*state.finalize().as_bytes())
    }

    /// 128-bit prefix used as the compact in-memory catalog key.
    #[inline]
    fn short_tag(&self) -> [u8; 16] {
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&self.0[..16]);
        tag
    }
}

/// Location and verification metadata of a payload frame inside `data.bin`.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct SlotLoc {
    data_offset: u64,
    payload_len: u32,
    payload_crc: u32,
}

impl SlotLoc {
    #[inline]
    fn frame_len(self) -> u64 {
        (FRAME_HEADER_LEN as u64) + u64::from(self.payload_len)
    }
}

/// Computes the 256-bit fingerprint of the cache format and active BCPack decoder.
fn decoder_fingerprint() -> [u8; 32] {
    let mut state = blake3::Hasher::new();
    state.update(&CACHE_FORMAT_VERSION.to_le_bytes());
    for artifact in pegasus_formats::bcpack::IDENTITY {
        state.update(&(artifact.len() as u64).to_le_bytes());
        state.update(artifact);
    }
    state.update(&[u8::from(pegasus_formats::bcpack::old_bc7_reading())]);
    *state.finalize().as_bytes()
}

fn encode_file_header(role: u32, fingerprint: &[u8; 32]) -> [u8; FILE_HEADER_LEN] {
    let mut hdr = [0u8; FILE_HEADER_LEN];
    hdr[0..16].copy_from_slice(CACHE_FILE_MAGIC);
    hdr[16..20].copy_from_slice(&CACHE_FORMAT_VERSION.to_le_bytes());
    hdr[20..24].copy_from_slice(&role.to_le_bytes());
    hdr[24..56].copy_from_slice(fingerprint);
    let crc = zlib_rs::crc32::crc32(0, &hdr[0..56]);
    hdr[56..60].copy_from_slice(&crc.to_le_bytes());
    // Bytes 60..64 remain zero-reserved.
    hdr
}

fn encode_frame_header(
    key: &CacheKey,
    payload_len: u32,
    payload_crc: u32,
) -> [u8; FRAME_HEADER_LEN] {
    let mut hdr = [0u8; FRAME_HEADER_LEN];
    hdr[0..4].copy_from_slice(&FRAME_MAGIC);
    hdr[4..8].copy_from_slice(&payload_len.to_le_bytes());
    hdr[8..12].copy_from_slice(&payload_crc.to_le_bytes());
    hdr[16..48].copy_from_slice(&key.0);

    let mut crc = zlib_rs::crc32::crc32(0, &hdr[0..12]);
    crc = zlib_rs::crc32::crc32(crc, &hdr[16..48]);
    hdr[12..16].copy_from_slice(&crc.to_le_bytes());
    hdr
}

fn encode_index_record(key: &CacheKey, slot: SlotLoc) -> [u8; INDEX_RECORD_LEN] {
    let mut rec = [0u8; INDEX_RECORD_LEN];
    rec[0..32].copy_from_slice(&key.0);
    rec[32..40].copy_from_slice(&slot.data_offset.to_le_bytes());
    rec[40..44].copy_from_slice(&slot.payload_len.to_le_bytes());
    rec[44..48].copy_from_slice(&slot.payload_crc.to_le_bytes());
    let crc = zlib_rs::crc32::crc32(0, &rec[0..48]);
    rec[48..52].copy_from_slice(&crc.to_le_bytes());
    rec
}

fn decode_index_record(raw: &[u8]) -> Option<(CacheKey, SlotLoc)> {
    if raw.len() != INDEX_RECORD_LEN {
        return None;
    }
    let stored_crc = u32::from_le_bytes(raw[48..52].try_into().ok()?);
    if zlib_rs::crc32::crc32(0, &raw[0..48]) != stored_crc {
        return None;
    }
    let mut key_bytes = [0u8; 32];
    key_bytes.copy_from_slice(&raw[0..32]);
    let data_offset = u64::from_le_bytes(raw[32..40].try_into().ok()?);
    let payload_len = u32::from_le_bytes(raw[40..44].try_into().ok()?);
    let payload_crc = u32::from_le_bytes(raw[44..48].try_into().ok()?);
    Some((
        CacheKey(key_bytes),
        SlotLoc {
            data_offset,
            payload_len,
            payload_crc,
        },
    ))
}

fn read_exact_at(file: &host_fs::File, mut dst: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !dst.is_empty() {
        let got = file.seek_read(dst, offset)?;
        if got == 0 {
            return Err(io::Error::new(
                ErrorKind::UnexpectedEof,
                "truncated directstorage cache read",
            ));
        }
        dst = &mut dst[got..];
        offset += got as u64;
    }
    Ok(())
}

fn write_exact_at(file: &host_fs::File, mut src: &[u8], mut offset: u64) -> io::Result<()> {
    while !src.is_empty() {
        let put = file.seek_write(src, offset)?;
        if put == 0 {
            return Err(io::Error::new(
                ErrorKind::WriteZero,
                "zero-byte directstorage cache write",
            ));
        }
        src = &src[put..];
        offset += put as u64;
    }
    Ok(())
}

/// Summary reported after opening or resetting a persistent cache directory.
struct MountSummary {
    reset: bool,
    reclaimed_bytes: u64,
    corrupt_records: u64,
    torn_index_bytes: u64,
    unindexed_data_bytes: u64,
}

/// Writer-owned append handles for `data.bin` and `index.bin`.
struct DiskJournal {
    data_file: host_fs::File,
    index_file: host_fs::File,
    data_cursor: u64,
    index_cursor: u64,
    cap_bytes: u64,
}

impl DiskJournal {
    fn mount(
        dir: &Path,
        cap_bytes: u64,
        fingerprint: [u8; 32],
    ) -> io::Result<(Self, HashMap<[u8; 16], SlotLoc>, MountSummary)> {
        let open_rw = |filename: &str| {
            let mut opts = host_fs::OpenOptions::new();
            // Exclusive write ownership across processes while allowing in-process readers.
            opts.read(true)
                .write(true)
                .create(true)
                .share_mode(WIN_SHARE_READ)
                .open(dir.join(filename))
        };

        let data_file = open_rw("data.bin")?;
        let index_file = open_rw("index.bin")?;

        let expect_data_hdr = encode_file_header(FILE_ROLE_DATA, &fingerprint);
        let expect_index_hdr = encode_file_header(FILE_ROLE_INDEX, &fingerprint);

        let header_matches = |file: &host_fs::File, expected: &[u8; FILE_HEADER_LEN]| -> bool {
            let mut actual = [0u8; FILE_HEADER_LEN];
            read_exact_at(file, &mut actual, 0).is_ok() && actual == *expected
        };

        if !header_matches(&data_file, &expect_data_hdr)
            || !header_matches(&index_file, &expect_index_hdr)
        {
            let prev_bytes = data_file.metadata()?.len();
            data_file.set_len(0)?;
            index_file.set_len(0)?;
            write_exact_at(&data_file, &expect_data_hdr, 0)?;
            write_exact_at(&index_file, &expect_index_hdr, 0)?;

            let header_len = FILE_HEADER_LEN as u64;
            return Ok((
                Self {
                    data_file,
                    index_file,
                    data_cursor: header_len,
                    index_cursor: header_len,
                    cap_bytes,
                },
                HashMap::new(),
                MountSummary {
                    reset: true,
                    reclaimed_bytes: prev_bytes,
                    corrupt_records: 0,
                    torn_index_bytes: 0,
                    unindexed_data_bytes: 0,
                },
            ));
        }

        let header_len = FILE_HEADER_LEN as u64;
        let data_len = data_file.metadata()?.len();
        let index_len = index_file.metadata()?.len();
        let usable_index_bytes = index_len.saturating_sub(header_len);
        let record_count = (usable_index_bytes as usize) / INDEX_RECORD_LEN;

        let mut raw_index = vec![0u8; record_count * INDEX_RECORD_LEN];
        read_exact_at(&index_file, &mut raw_index, header_len)?;

        let mut catalog = HashMap::with_capacity(record_count);
        let mut valid_data_end = header_len;
        let mut corrupt_records = 0u64;

        for chunk in raw_index.chunks_exact(INDEX_RECORD_LEN) {
            let Some((key, slot)) = decode_index_record(chunk) else {
                corrupt_records += 1;
                continue;
            };
            let Some(frame_end) = slot.data_offset.checked_add(slot.frame_len()) else {
                corrupt_records += 1;
                continue;
            };
            if slot.data_offset < header_len || frame_end > data_len {
                corrupt_records += 1;
                continue;
            }
            // Newer append overrides any earlier entry for the same key.
            catalog.insert(key.short_tag(), slot);
            valid_data_end = valid_data_end.max(frame_end);
        }

        let valid_index_end = header_len + (record_count * INDEX_RECORD_LEN) as u64;
        let torn_index_bytes = index_len.saturating_sub(valid_index_end);
        let unindexed_data_bytes = data_len.saturating_sub(valid_data_end);

        if torn_index_bytes > 0 {
            index_file.set_len(valid_index_end)?;
        }
        if unindexed_data_bytes > 0 {
            data_file.set_len(valid_data_end)?;
        }

        Ok((
            Self {
                data_file,
                index_file,
                data_cursor: valid_data_end,
                index_cursor: valid_index_end,
                cap_bytes,
            },
            catalog,
            MountSummary {
                reset: false,
                reclaimed_bytes: 0,
                corrupt_records,
                torn_index_bytes,
                unindexed_data_bytes,
            },
        ))
    }

    /// Appends one data frame followed by its catalog record. Returns `Ok(None)`
    /// if appending would exceed `cap_bytes`.
    fn append_entry(&mut self, key: &CacheKey, payload: &[u8]) -> io::Result<Option<SlotLoc>> {
        let Ok(payload_len) = u32::try_from(payload.len()) else {
            return Ok(None);
        };
        let frame_len = (FRAME_HEADER_LEN as u64) + u64::from(payload_len);
        if self.data_cursor.saturating_add(frame_len) > self.cap_bytes {
            return Ok(None);
        }

        let payload_crc = zlib_rs::crc32::crc32(0, payload);
        let slot = SlotLoc {
            data_offset: self.data_cursor,
            payload_len,
            payload_crc,
        };
        let frame_hdr = encode_frame_header(key, payload_len, payload_crc);
        let index_rec = encode_index_record(key, slot);

        write_exact_at(&self.data_file, &frame_hdr, slot.data_offset)?;
        write_exact_at(
            &self.data_file,
            payload,
            slot.data_offset + (FRAME_HEADER_LEN as u64),
        )?;
        write_exact_at(&self.index_file, &index_rec, self.index_cursor)?;

        self.data_cursor += frame_len;
        self.index_cursor += INDEX_RECORD_LEN as u64;
        Ok(Some(slot))
    }
}

/// Verified decoded bytes read back from `data.bin`.
pub(super) struct CachedPayload {
    raw_frame: Vec<u8>,
}

impl CachedPayload {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        &self.raw_frame[FRAME_HEADER_LEN..]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadFailure {
    NoHandle,
    Corrupt,
}

fn read_and_verify_frame(
    reader: &host_fs::File,
    expected_key: &CacheKey,
    slot: SlotLoc,
) -> Result<CachedPayload, ReadFailure> {
    let total_len = usize::try_from(slot.frame_len()).map_err(|_| ReadFailure::Corrupt)?;
    let mut raw_frame = vec![0u8; total_len];
    if read_exact_at(reader, &mut raw_frame, slot.data_offset).is_err() {
        return Err(ReadFailure::Corrupt);
    }

    if raw_frame[0..4] != FRAME_MAGIC {
        return Err(ReadFailure::Corrupt);
    }
    let stored_len = u32::from_le_bytes(raw_frame[4..8].try_into().unwrap_or([0; 4]));
    let stored_crc = u32::from_le_bytes(raw_frame[8..12].try_into().unwrap_or([0; 4]));
    let stored_hdr_crc = u32::from_le_bytes(raw_frame[12..16].try_into().unwrap_or([0; 4]));

    if stored_len != slot.payload_len || stored_crc != slot.payload_crc {
        return Err(ReadFailure::Corrupt);
    }
    if raw_frame[16..48] != expected_key.0 {
        return Err(ReadFailure::Corrupt);
    }

    let mut hdr_crc = zlib_rs::crc32::crc32(0, &raw_frame[0..12]);
    hdr_crc = zlib_rs::crc32::crc32(hdr_crc, &raw_frame[16..48]);
    if hdr_crc != stored_hdr_crc {
        return Err(ReadFailure::Corrupt);
    }

    let payload = &raw_frame[FRAME_HEADER_LEN..];
    if zlib_rs::crc32::crc32(0, payload) != slot.payload_crc {
        return Err(ReadFailure::Corrupt);
    }

    Ok(CachedPayload { raw_frame })
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct CacheCounters {
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    corrupt: AtomicU64,
    skipped_memory: AtomicU64,
    skipped_unready: AtomicU64,
    skipped_untracked: AtomicU64,
    stored: AtomicU64,
    stored_bytes: AtomicU64,
    duplicates: AtomicU64,
    queue_dropped: AtomicU64,
    cap_skipped: AtomicU64,
    checked_hits: AtomicU64,
    mismatches: AtomicU64,
    live_entries: AtomicU64,
    disk_bytes: AtomicU64,
}

impl CacheCounters {
    const fn new() -> Self {
        Self {
            hits: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            corrupt: AtomicU64::new(0),
            skipped_memory: AtomicU64::new(0),
            skipped_unready: AtomicU64::new(0),
            skipped_untracked: AtomicU64::new(0),
            stored: AtomicU64::new(0),
            stored_bytes: AtomicU64::new(0),
            duplicates: AtomicU64::new(0),
            queue_dropped: AtomicU64::new(0),
            cap_skipped: AtomicU64::new(0),
            checked_hits: AtomicU64::new(0),
            mismatches: AtomicU64::new(0),
            live_entries: AtomicU64::new(0),
            disk_bytes: AtomicU64::new(0),
        }
    }
}

struct PendingWrite {
    digest: CacheKey,
    ticket: WriteTicket,
}

const CATALOG_SHARDS: usize = 64;

/// 64-way sharded in-memory catalog eliminating reader/writer lock contention
/// across concurrent DirectStorage streaming workers and the cache writer thread.
struct ShardedCatalog {
    shards: [RwLock<HashMap<[u8; 16], SlotLoc>>; CATALOG_SHARDS],
    total: AtomicU64,
}

impl ShardedCatalog {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
            total: AtomicU64::new(0),
        }
    }

    #[inline]
    fn shard_idx(tag: &[u8; 16]) -> usize {
        (tag[0] as usize) & (CATALOG_SHARDS - 1)
    }

    #[inline]
    fn get(&self, tag: &[u8; 16]) -> Option<SlotLoc> {
        self.shards[Self::shard_idx(tag)]
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(tag)
            .copied()
    }

    #[inline]
    fn contains_key(&self, tag: &[u8; 16]) -> bool {
        self.shards[Self::shard_idx(tag)]
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(tag)
    }

    fn insert(&self, tag: [u8; 16], slot: SlotLoc) -> u64 {
        let prev = self.shards[Self::shard_idx(&tag)]
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(tag, slot);
        if prev.is_none() {
            self.total.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            self.total.load(Ordering::Relaxed)
        }
    }

    fn remove_if_eq(&self, tag: &[u8; 16], expected: &SlotLoc) {
        let mut shard = self.shards[Self::shard_idx(tag)]
            .write()
            .unwrap_or_else(|p| p.into_inner());
        if shard.get(tag) == Some(expected) {
            shard.remove(tag);
            self.total.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn populate_from(&self, entries: HashMap<[u8; 16], SlotLoc>) -> u64 {
        let count = entries.len() as u64;
        let mut buckets: [Vec<([u8; 16], SlotLoc)>; CATALOG_SHARDS] =
            std::array::from_fn(|_| Vec::new());
        for (tag, slot) in entries {
            buckets[Self::shard_idx(&tag)].push((tag, slot));
        }
        for (idx, items) in buckets.into_iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let mut shard = self.shards[idx].write().unwrap_or_else(|p| p.into_inner());
            shard.reserve(items.len());
            for (tag, slot) in items {
                shard.insert(tag, slot);
            }
        }
        self.total.store(count, Ordering::Relaxed);
        count
    }
}

struct CacheRuntime {
    data_path: PathBuf,
    cap_bytes: u64,
    catalog: ShardedCatalog,
    pending: Mutex<VecDeque<PendingWrite>>,
    wake_writer: Condvar,
    writes_enabled: AtomicBool,
    cap_reached: AtomicBool,
    approx_disk_bytes: AtomicU64,
    pending_bytes: AtomicU64,
}

static LIFECYCLE: AtomicU8 = AtomicU8::new(STATE_IDLE);
static COUNTERS: CacheCounters = CacheCounters::new();
static RUNTIME: OnceLock<CacheRuntime> = OnceLock::new();

/// RAII token holding cloned decoded bytes reserved against the pending
/// writer queue budget. Releases its byte reservation automatically on drop.
pub(super) struct WriteTicket {
    payload: Vec<u8>,
    budget: &'static AtomicU64,
}

impl Drop for WriteTicket {
    fn drop(&mut self) {
        self.budget
            .fetch_sub(self.payload.len() as u64, Ordering::Relaxed);
    }
}

fn resolve_cap_bytes() -> u64 {
    let gib = pegasus_core::env::var("PEGASUS_DSTORAGE_CACHE_GB")
        .ok()
        .and_then(|val| val.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GIB);
    gib.saturating_mul(1u64 << 30)
}

/// Mounts the persistent DirectStorage decode cache in `dir` on a dedicated
/// background thread. Safe to call at most once; subsequent calls are no-ops.
pub(super) fn open(dir: PathBuf) {
    let cap_bytes = resolve_cap_bytes();
    let runtime = CacheRuntime {
        data_path: dir.join("data.bin"),
        cap_bytes,
        catalog: ShardedCatalog::new(),
        pending: Mutex::new(VecDeque::new()),
        wake_writer: Condvar::new(),
        writes_enabled: AtomicBool::new(true),
        cap_reached: AtomicBool::new(false),
        approx_disk_bytes: AtomicU64::new(FILE_HEADER_LEN as u64),
        pending_bytes: AtomicU64::new(0),
    };
    if RUNTIME.set(runtime).is_err() {
        return;
    }

    LIFECYCLE.store(STATE_MOUNTING, Ordering::Release);
    let spawned = std::thread::Builder::new()
        .name(String::from("pegasus-ds-cache"))
        .spawn(move || writer_thread_main(&dir));
    if spawned.is_err() {
        LIFECYCLE.store(STATE_DISABLED, Ordering::Release);
    }
}

fn writer_thread_main(dir: &Path) {
    // Keep background cache serialization below render/audio workers on <=16T CPUs.
    if std::thread::available_parallelism().is_ok_and(|n| n.get() <= 16) {
        // SAFETY: lowers priority of the current background cache thread only.
        unsafe {
            windows_sys::Win32::System::Threading::SetThreadPriority(
                windows_sys::Win32::System::Threading::GetCurrentThread(),
                windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
            );
        }
    }
    let Some(rt) = RUNTIME.get() else {
        return;
    };
    let fingerprint = decoder_fingerprint();
    let (mut journal, catalog, summary) = match DiskJournal::mount(dir, rt.cap_bytes, fingerprint) {
        Ok(mounted) => mounted,
        Err(err) => {
            LIFECYCLE.store(STATE_DISABLED, Ordering::Release);
            tracing::warn!(
                cache_dir = %dir.display(),
                error = %err,
                "pegasus dstorage cache unavailable; continuing without disk cache"
            );
            return;
        }
    };

    let entry_count = rt.catalog.populate_from(catalog);
    let disk_bytes = journal.data_cursor;
    rt.approx_disk_bytes.store(disk_bytes, Ordering::Relaxed);
    if disk_bytes >= rt.cap_bytes {
        rt.cap_reached.store(true, Ordering::Relaxed);
    }
    COUNTERS.live_entries.store(entry_count, Ordering::Relaxed);
    COUNTERS.disk_bytes.store(disk_bytes, Ordering::Relaxed);

    if summary.reset {
        tracing::info!(
            cache_dir = %dir.display(),
            reclaimed_mb = summary.reclaimed_bytes >> 20,
            cap_gb = rt.cap_bytes >> 30,
            "pegasus dstorage cache initialized fresh (format/decoder updated or empty)"
        );
    } else {
        tracing::info!(
            cache_dir = %dir.display(),
            entries = entry_count,
            size_mb = disk_bytes >> 20,
            cap_gb = rt.cap_bytes >> 30,
            corrupt_records = summary.corrupt_records,
            torn_index_bytes = summary.torn_index_bytes,
            unindexed_data_bytes = summary.unindexed_data_bytes,
            "pegasus dstorage cache mounted"
        );
    }

    LIFECYCLE.store(STATE_ACTIVE, Ordering::Release);

    loop {
        let item = {
            let mut q = rt
                .pending
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            loop {
                if let Some(next) = q.pop_front() {
                    break next;
                }
                q = rt
                    .wake_writer
                    .wait(q)
                    .unwrap_or_else(|poison| poison.into_inner());
            }
        };

        let tag = item.digest.short_tag();
        if rt.catalog.contains_key(&tag) {
            COUNTERS.duplicates.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        match journal.append_entry(&item.digest, &item.ticket.payload) {
            Ok(Some(slot)) => {
                let total_entries = rt.catalog.insert(tag, slot);
                rt.approx_disk_bytes
                    .store(journal.data_cursor, Ordering::Relaxed);
                COUNTERS.stored.fetch_add(1, Ordering::Relaxed);
                COUNTERS
                    .stored_bytes
                    .fetch_add(u64::from(slot.payload_len), Ordering::Relaxed);
                COUNTERS
                    .live_entries
                    .store(total_entries, Ordering::Relaxed);
                COUNTERS
                    .disk_bytes
                    .store(journal.data_cursor, Ordering::Relaxed);
            }
            Ok(None) => {
                if !rt.cap_reached.swap(true, Ordering::Relaxed) {
                    tracing::debug!(
                        cap_gb = rt.cap_bytes >> 30,
                        "pegasus dstorage cache reached capacity cap (PEGASUS_DSTORAGE_CACHE_GB)"
                    );
                }
                COUNTERS.cap_skipped.fetch_add(1, Ordering::Relaxed);
            }
            Err(err) => {
                rt.writes_enabled.store(false, Ordering::Relaxed);
                tracing::warn!(
                    error = %err,
                    "pegasus dstorage cache write failed; disabling further writes for this session"
                );
                let mut q = rt
                    .pending
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner());
                q.clear();
            }
        }
    }
}

/// Active cache lookup handle for an eligible file-backed BCPack request.
pub(super) struct CacheLookup<'a> {
    digest: CacheKey,
    file: &'a SourceFileTag,
}

/// Checks whether `req` is eligible for cache lookup or insertion.
pub(super) fn probe<'a>(
    req: &RawRequest,
    file: Option<&'a SourceFileTag>,
) -> Option<CacheLookup<'a>> {
    if (req.options & OPT_BCPACK_MASK) == 0 {
        return None;
    }
    match LIFECYCLE.load(Ordering::Acquire) {
        STATE_MOUNTING | STATE_ACTIVE => {}
        _ => return None,
    }
    if (req.options & OPT_SRC_MEMORY) != 0 {
        COUNTERS.skipped_memory.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some(fp) = file else {
        COUNTERS.skipped_untracked.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    Some(CacheLookup {
        digest: CacheKey::compute(fp, req),
        file: fp,
    })
}

impl CacheRuntime {
    fn open_shared_reader(&self) -> Option<host_fs::File> {
        let mut opts = host_fs::OpenOptions::new();
        opts.read(true)
            .share_mode(WIN_SHARE_READ | WIN_SHARE_WRITE)
            .open(&self.data_path)
            .ok()
    }

    fn allows_write(&self, frame_len: u64) -> Result<(), bool> {
        if !self.writes_enabled.load(Ordering::Relaxed)
            || LIFECYCLE.load(Ordering::Acquire) == STATE_DISABLED
        {
            return Err(false);
        }
        let within_cap = !self.cap_reached.load(Ordering::Relaxed)
            && self
                .approx_disk_bytes
                .load(Ordering::Relaxed)
                .saturating_add(frame_len)
                <= self.cap_bytes;
        if !within_cap {
            return Err(true);
        }
        Ok(())
    }

    #[cfg(feature = "diagnostics")]
    fn status_label(&self) -> &'static str {
        if self.cap_reached.load(Ordering::Relaxed) {
            "active (full)"
        } else if !self.writes_enabled.load(Ordering::Relaxed) {
            "active (read-only)"
        } else {
            "active"
        }
    }
}

impl CacheLookup<'_> {
    /// Attempts to read and verify a cached decoded payload from disk.
    pub(super) fn fetch(&self) -> Option<CachedPayload> {
        if LIFECYCLE.load(Ordering::Acquire) != STATE_ACTIVE {
            COUNTERS.skipped_unready.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let rt = RUNTIME.get()?;
        let tag = self.digest.short_tag();
        let Some(slot) = rt.catalog.get(&tag) else {
            COUNTERS.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };

        match self.read_via_thread_handle(rt, slot) {
            Ok(payload) => {
                COUNTERS.hits.fetch_add(1, Ordering::Relaxed);
                COUNTERS
                    .hit_bytes
                    .fetch_add(u64::from(slot.payload_len), Ordering::Relaxed);
                Some(payload)
            }
            Err(ReadFailure::NoHandle) => {
                COUNTERS.skipped_unready.fetch_add(1, Ordering::Relaxed);
                None
            }
            Err(ReadFailure::Corrupt) => {
                COUNTERS.corrupt.fetch_add(1, Ordering::Relaxed);
                rt.catalog.remove_if_eq(&tag, &slot);
                None
            }
        }
    }

    fn read_via_thread_handle(
        &self,
        rt: &CacheRuntime,
        slot: SlotLoc,
    ) -> Result<CachedPayload, ReadFailure> {
        thread_local! {
            static PER_WORKER_READER: OnceCell<Option<host_fs::File>> = const { OnceCell::new() };
        }
        PER_WORKER_READER.with(|cell| {
            let file = cell
                .get_or_init(|| rt.open_shared_reader())
                .as_ref()
                .ok_or(ReadFailure::NoHandle)?;
            read_and_verify_frame(file, &self.digest, slot)
        })
    }

    /// Clones decoded `payload` for asynchronous persistence if the writer
    /// queue has sufficient remaining byte budget.
    pub(super) fn reserve_write(&self, payload: &[u8]) -> Option<WriteTicket> {
        let rt = RUNTIME.get()?;
        let len = payload.len() as u64;
        let frame_len = (FRAME_HEADER_LEN as u64).saturating_add(len);
        if let Err(hit_cap) = rt.allows_write(frame_len) {
            if hit_cap {
                COUNTERS.cap_skipped.fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        let reserved = rt
            .pending_bytes
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                let next = cur.checked_add(len)?;
                (next <= MAX_PENDING_BYTES).then_some(next)
            });
        if reserved.is_err() {
            COUNTERS.queue_dropped.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(WriteTicket {
            payload: payload.to_vec(),
            budget: &rt.pending_bytes,
        })
    }

    /// Submits a previously reserved [`WriteTicket`] to the writer thread.
    pub(super) fn enqueue_write(self, ticket: WriteTicket) {
        let Some(rt) = RUNTIME.get() else {
            return;
        };
        {
            let mut q = rt
                .pending
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            q.push_back(PendingWrite {
                digest: self.digest,
                ticket,
            });
        }
        rt.wake_writer.notify_one();
    }

    /// Compares a cached payload against a fresh decode when cache checking is enabled.
    pub(super) fn verify_against_decode(
        &self,
        req: &RawRequest,
        cached: &[u8],
        fresh: Option<&[u8]>,
    ) {
        COUNTERS.checked_hits.fetch_add(1, Ordering::Relaxed);
        if fresh == Some(cached) {
            return;
        }
        let count = COUNTERS.mismatches.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 8 || count.is_power_of_two() {
            let first_diff = fresh.map(|d| d.iter().zip(cached).position(|(a, b)| a != b));
            tracing::warn!(
                mismatch_count = count,
                path = &*self.file.lower_path,
                offset = req.offset,
                source_size = req.source_size,
                destination_size = req.destination_size,
                options = format_args!("{:#x}", req.options),
                cached_len = cached.len(),
                fresh_len = ?fresh.map(<[u8]>::len),
                first_diff = ?first_diff,
                "pegasus dstorage cache verification mismatch"
            );
        }
    }
}

/// Emits the cache's diagnostic summary line alongside DirectStorage telemetry.
#[cfg(feature = "diagnostics")]
pub(super) fn emit_report() {
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed);
    let to_mb = |bytes: u64| (bytes as f64) / 1_000_000.0;

    let status = match LIFECYCLE.load(Ordering::Acquire) {
        STATE_IDLE => "idle",
        STATE_MOUNTING => "mounting",
        STATE_ACTIVE => RUNTIME.get().map_or("active", CacheRuntime::status_label),
        _ => "disabled",
    };

    let hit_mb = to_mb(take(&COUNTERS.hit_bytes));
    let stored_mb = to_mb(take(&COUNTERS.stored_bytes));
    let disk_gb = (COUNTERS.disk_bytes.load(Ordering::Relaxed) as f64) / 1_000_000_000.0;
    tracing::debug!(
        "pegasus dstorage cache [{status}]: hits={} ({hit_mb:.1} MB) misses={} corrupt={} | skipped mem={} unready={} untracked={} | stored={} ({stored_mb:.1} MB) dup={} q_drop={} cap_skip={} | disk={} entries ({disk_gb:.2} GB) | checked={} diff={}",
        take(&COUNTERS.hits),
        take(&COUNTERS.misses),
        take(&COUNTERS.corrupt),
        take(&COUNTERS.skipped_memory),
        take(&COUNTERS.skipped_unready),
        take(&COUNTERS.skipped_untracked),
        take(&COUNTERS.stored),
        take(&COUNTERS.duplicates),
        take(&COUNTERS.queue_dropped),
        take(&COUNTERS.cap_skipped),
        COUNTERS.live_entries.load(Ordering::Relaxed),
        take(&COUNTERS.checked_hits),
        take(&COUNTERS.mismatches),
    );
}

// Unit tests covering key hashing, journal recovery, cap enforcement, and RAII budgets.
#[cfg(test)]
mod disk_cache_tests {
    use super::{
        CacheKey, DiskJournal, FILE_HEADER_LEN, FRAME_HEADER_LEN, OPT_ZLIB, RawRequest,
        ReadFailure, SourceFileTag, WIN_SHARE_READ, WIN_SHARE_WRITE, WriteTicket, host_fs,
        read_and_verify_frame, write_exact_at,
    };
    use std::os::windows::fs::OpenOptionsExt as _;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_cache_dir(label: &str) -> PathBuf {
        let stamp_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let folder_name = format!("pegasus_ds_cache_{label}_{}_{stamp_ns}", std::process::id());
        let dir = std::env::temp_dir().join(folder_name);
        host_fs::create_dir_all(&dir).expect("create temp cache dir");
        dir
    }

    fn sample_req(options: u64, offset: u64, src: u32, inter: u32, dst: u32) -> RawRequest {
        let dst_ptr = std::ptr::null_mut();
        let src_ptr = std::ptr::null();
        RawRequest {
            options,
            destination: dst_ptr,
            page_offset: 0,
            destination_size: dst,
            source: src_ptr,
            offset,
            source_size: src,
            intermediate_size: inter,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    #[test]
    fn cache_key_tracks_all_decoding_inputs_and_ignores_unrelated_fields() {
        let fp_a = SourceFileTag::synthetic("G:\\Data\\TexA.rpf", 10_000, 123_456);
        let fp_case = SourceFileTag::synthetic("g:\\data\\texa.rpf", 10_000, 123_456);
        let fp_mtime = SourceFileTag::synthetic("G:\\Data\\TexA.rpf", 10_000, 999_999);

        let base = sample_req(OPT_ZLIB | (7 << 1), 4096, 512, 1024, 4096);
        let key_base = CacheKey::compute(&fp_a, &base);
        assert_eq!(key_base, CacheKey::compute(&fp_case, &base));
        assert_ne!(key_base, CacheKey::compute(&fp_mtime, &base));

        // Different tag does not alter the decoded output key.
        let diff_tag = RawRequest {
            tag: 0xDEAD,
            ..base
        };
        assert_eq!(key_base, CacheKey::compute(&fp_a, &diff_tag));

        // Different offset, intermediate size (when zlib on), or BC format changes key.
        assert_ne!(
            key_base,
            CacheKey::compute(
                &fp_a,
                &RawRequest {
                    offset: 8192,
                    ..base
                }
            )
        );
        assert_ne!(
            key_base,
            CacheKey::compute(
                &fp_a,
                &RawRequest {
                    intermediate_size: 2048,
                    ..base
                }
            )
        );
        assert_ne!(
            key_base,
            CacheKey::compute(
                &fp_a,
                &RawRequest {
                    options: OPT_ZLIB | (3 << 1),
                    ..base
                }
            )
        );

        // When zlib is off, intermediate_size is ignored.
        let bc_only_1 = sample_req(7 << 1, 4096, 512, 111, 4096);
        let bc_only_2 = sample_req(7 << 1, 4096, 512, 222, 4096);
        assert_eq!(
            CacheKey::compute(&fp_a, &bc_only_1),
            CacheKey::compute(&fp_a, &bc_only_2)
        );
    }

    #[test]
    fn disk_journal_roundtrips_recovers_torn_tails_and_detects_corruption() {
        let dir = temp_cache_dir("roundtrip");
        let fp_hash = [0x5Au8; 32];
        let file_fp = SourceFileTag::synthetic("G:\\tex.rpf", 65536, 42);
        let req1 = sample_req(7 << 1, 0, 128, 0, 256);
        let req2 = sample_req(7 << 1, 128, 128, 0, 512);
        let key1 = CacheKey::compute(&file_fp, &req1);
        let key2 = CacheKey::compute(&file_fp, &req2);
        let payload1: Vec<u8> = (0u8..=255).collect();
        let payload2: Vec<u8> = (0..512).map(|i| ((i * 13) & 0xFF) as u8).collect();

        // Mount fresh, append two entries, and verify frame reads.
        let (slot1, slot2) = {
            let (mut journal, catalog, summary) =
                DiskJournal::mount(&dir, 64 << 20, fp_hash).expect("initial mount");
            assert!(summary.reset);
            assert!(catalog.is_empty());

            let s1 = journal
                .append_entry(&key1, &payload1)
                .expect("append 1")
                .expect("fits cap");
            let s2 = journal
                .append_entry(&key2, &payload2)
                .expect("append 2")
                .expect("fits cap");

            let mut reader_opts = host_fs::OpenOptions::new();
            let reader = reader_opts
                .read(true)
                .share_mode(WIN_SHARE_READ | WIN_SHARE_WRITE)
                .open(dir.join("data.bin"))
                .expect("open reader");
            assert_eq!(
                read_and_verify_frame(&reader, &key1, s1)
                    .expect("read 1")
                    .as_slice(),
                &payload1[..]
            );
            assert_eq!(
                read_and_verify_frame(&reader, &key2, s2)
                    .expect("read 2")
                    .as_slice(),
                &payload2[..]
            );
            // Wrong key against valid slot must fail verification.
            assert_eq!(
                read_and_verify_frame(&reader, &key2, s1).err(),
                Some(ReadFailure::Corrupt)
            );
            (s1, s2)
        };

        // Append torn trailing bytes to both files to simulate mid-write crash.
        {
            let mut rw_opts = host_fs::OpenOptions::new();
            rw_opts.read(true).write(true);
            let data_f = rw_opts.open(dir.join("data.bin")).expect("reopen data");
            let data_len = data_f.metadata().unwrap().len();
            write_exact_at(&data_f, &[0xCC; 37], data_len).unwrap();

            let idx_f = rw_opts.open(dir.join("index.bin")).expect("reopen index");
            let idx_len = idx_f.metadata().unwrap().len();
            write_exact_at(&idx_f, &[0xDD; 19], idx_len).unwrap();
        }

        // Remount should recover both valid entries and trim both torn tails.
        {
            let (_journal, catalog, summary) =
                DiskJournal::mount(&dir, 64 << 20, fp_hash).expect("remount");
            assert!(!summary.reset);
            assert_eq!(summary.corrupt_records, 0);
            assert_eq!(summary.torn_index_bytes, 19);
            assert_eq!(summary.unindexed_data_bytes, 37);
            assert_eq!(catalog.get(&key1.short_tag()), Some(&slot1));
            assert_eq!(catalog.get(&key2.short_tag()), Some(&slot2));
        }

        // Flip a byte inside payload1 on disk and confirm CRC catches it.
        {
            let mut rw_opts = host_fs::OpenOptions::new();
            let data_f = rw_opts
                .read(true)
                .write(true)
                .open(dir.join("data.bin"))
                .expect("corrupt data");
            let corrupt_pos = slot1.data_offset + (FRAME_HEADER_LEN as u64) + 10;
            write_exact_at(&data_f, &[payload1[10] ^ 0xFF], corrupt_pos).unwrap();
            assert_eq!(
                read_and_verify_frame(&data_f, &key1, slot1).err(),
                Some(ReadFailure::Corrupt)
            );
        }

        // Remounting with a different decoder fingerprint resets cleanly.
        {
            let (_journal, catalog, summary) =
                DiskJournal::mount(&dir, 64 << 20, [0xA5u8; 32]).expect("fingerprint bump");
            assert!(summary.reset);
            assert!(summary.reclaimed_bytes > FILE_HEADER_LEN as u64);
            assert!(catalog.is_empty());
        }

        let _ = host_fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_journal_enforces_capacity_cap() {
        let dir = temp_cache_dir("cap");
        let fp_hash = [0x11u8; 32];
        let file_fp = SourceFileTag::synthetic("G:\\cap.rpf", 1024, 1);
        let k1 = CacheKey::compute(&file_fp, &sample_req(7 << 1, 0, 16, 0, 64));
        let k2 = CacheKey::compute(&file_fp, &sample_req(7 << 1, 16, 16, 0, 64));

        // Exact cap for header (64) + one frame (48 + 64 = 112) = 176 bytes.
        let cap = (FILE_HEADER_LEN + FRAME_HEADER_LEN + 64) as u64;
        let (mut journal, _, _) = DiskJournal::mount(&dir, cap, fp_hash).expect("mount");
        assert!(journal.append_entry(&k1, &[1u8; 64]).unwrap().is_some());
        assert!(journal.append_entry(&k2, &[2u8; 64]).unwrap().is_none());

        drop(journal);
        let _ = host_fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_ticket_releases_pending_budget_on_drop() {
        static TEST_BUDGET: AtomicU64 = AtomicU64::new(0);
        TEST_BUDGET.store(0, Ordering::Relaxed);
        {
            TEST_BUDGET.fetch_add(128, Ordering::Relaxed);
            let _ticket = WriteTicket {
                payload: vec![0u8; 128],
                budget: &TEST_BUDGET,
            };
            assert_eq!(TEST_BUDGET.load(Ordering::Relaxed), 128);
        }
        assert_eq!(TEST_BUDGET.load(Ordering::Relaxed), 0);
    }
}
