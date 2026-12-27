//! Offline `XGameSave` provider backed by atomic versioned host directories.
//!
//! Layout under `<saves>/<XUID:016X>/<config_or_default>/`:
//! - Each container lives in `<percent_encoded_prefix(<=100)>~<fnv1a64:016x>/`.
//! - Each committed snapshot lives in `v<N>/` containing a length-prefixed UTF-8
//!   `manifest` (`container_name`, `display_name`, `blob_0`, ...) and numbered
//!   blob files `0`, `1`, ...
//! - Updates stage into `v<N>.new/`, hard-linking unchanged blobs and syncing
//!   new files, then publish via a single directory rename with bounded Windows
//!   lock retries.
//! - Asynchronous submissions execute in strict FIFO order on a dedicated I/O
//!   worker thread (`pegasus-save-io`) flushed automatically before reads,
//!   enumerations, deletes, quota queries, and process exit.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CString, c_char, c_void};
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;
use std::sync::{
    Arc, Condvar, LazyLock, Mutex, MutexGuard,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};
use std::time::{Duration, UNIX_EPOCH};

use super::xasync::{self, AsyncBlock, E_INVALIDARG};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, VtableBuilder, put, text,
};
use super::{storage, xuser};
use crate::runtime;

pub const PROVIDER: Guid = Guid::from_groups(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    0xb197,
    [0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);

/// Retail 2026 interface GUID sharing slots `0x18..=0xe8` with `PROVIDER`.
pub const IID_2026: Guid = Guid::from_groups(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    0x8e35,
    [0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

const fn hresult_gamesave(code: u16) -> HRESULT {
    (0x8083_0000_u32 | (code as u32)) as i32
}

// Documented `XGameSave` HRESULT codes.
pub const INVALID_CONTAINER_NAME: HRESULT = hresult_gamesave(0x0001);
pub const NO_ACCESS: HRESULT = hresult_gamesave(0x0002);
pub const OUT_OF_LOCAL_STORAGE: HRESULT = hresult_gamesave(0x0003);
pub const UPDATE_TOO_BIG: HRESULT = hresult_gamesave(0x0005);
pub const QUOTA_EXCEEDED: HRESULT = hresult_gamesave(0x0006);
pub const BUFFER_TOO_SMALL: HRESULT = hresult_gamesave(0x0007);
pub const BLOB_NOT_FOUND: HRESULT = hresult_gamesave(0x0008);

const USER_QUOTA_BYTES: u64 = 256 * 1024 * 1024;
const MAX_SINGLE_UPDATE_BYTES: usize = 16 * 1024 * 1024;
const MANIFEST_FILENAME: &str = "manifest";
const READABLE_PREFIX_LIMIT: usize = 100;
const BLOB_DESCRIPTOR_SIZE: usize = 24;

const FNV1A_64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0100_0000_01b3;

const FS_RETRY_LIMIT: usize = 8;
const FS_RETRY_BASE_MS: u64 = 5;
const FS_RETRY_CAP_MS: u64 = 80;
const WIN_ERR_ACCESS_DENIED: i32 = 5;
const WIN_ERR_SHARING_VIOLATION: i32 = 32;
const WIN_ERR_LOCK_VIOLATION: i32 = 33;

const MAX_QUEUED_COMMITS: usize = 16;

/// Serializes on-disk container mutations and reads across threads.
static SAVE_STORE_LOCK: Mutex<()> = Mutex::new(());

fn lock_store() -> MutexGuard<'static, ()> {
    SAVE_STORE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

// === Name Encoding, Hashing, and Manifest Wire Codec ===

fn encode_safe_component(raw: &str) -> String {
    const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(char::from(HEX_UPPER[usize::from(byte >> 4)]));
            out.push(char::from(HEX_UPPER[usize::from(byte & 0x0F)]));
        }
    }
    out
}

fn decode_legacy_component(encoded: &str) -> Option<String> {
    if encoded.contains('.') {
        return None;
    }
    let raw_bytes = encoded.as_bytes();
    let mut decoded = Vec::with_capacity(raw_bytes.len());
    let mut idx = 0usize;
    while idx < raw_bytes.len() {
        if raw_bytes[idx] == b'%' {
            let hi = *raw_bytes.get(idx + 1)?;
            let lo = *raw_bytes.get(idx + 2)?;
            let hex_pair = [hi, lo];
            let hex_str = std::str::from_utf8(&hex_pair).ok()?;
            let value = u8::from_str_radix(hex_str, 16).ok()?;
            decoded.push(value);
            idx += 3;
        } else {
            decoded.push(raw_bytes[idx]);
            idx += 1;
        }
    }
    String::from_utf8(decoded).ok()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut state = FNV1A_64_OFFSET;
    for &byte in bytes {
        state ^= u64::from(byte);
        state = state.wrapping_mul(FNV1A_64_PRIME);
    }
    state
}

/// Computes the exact on-disk folder key (`<encoded_prefix(<=100)>~<fnv1a64:016x>`)
/// compatible with retail saves and the launcher's save migration utility.
fn container_slot_path(provider_root: &Path, container_name: &str) -> PathBuf {
    let digest = fnv1a_64(container_name.as_bytes());
    let mut folder_name = encode_safe_component(container_name);
    // Truncates strictly on encoded ASCII byte offset, preserving exact v83 keys.
    folder_name.truncate(READABLE_PREFIX_LIMIT);
    let _ = write!(folder_name, "~{digest:016x}");
    provider_root.join(folder_name)
}

/// Validates Xbox container naming rules:
/// - 1..=256 bytes, must not end in `/` or `.`, must not contain `..`.
/// - Directory segments before last `/` allow `[A-Za-z0-9_/]`.
/// - Final leaf segment allows `[A-Za-z0-9_.-]`.
fn is_valid_container_name(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 256
        || name.ends_with('/')
        || name.ends_with('.')
        || name.contains("..")
    {
        return false;
    }
    let (prefix, leaf) = match name.rsplit_once('/') {
        Some((dir_part, leaf_part)) => (dir_part, leaf_part),
        None => ("", name),
    };
    let valid_prefix = prefix
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/');
    let valid_leaf = leaf
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'));
    valid_prefix && valid_leaf
}

fn serialize_manifest(container_name: &str, display_name: &str, blob_names: &[&str]) -> Vec<u8> {
    let payload_len = 8
        + container_name.len()
        + display_name.len()
        + blob_names.iter().map(|b| 4 + b.len()).sum::<usize>();
    let mut buf = Vec::with_capacity(payload_len);

    let mut push_lp_str = |s: &str| {
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    push_lp_str(container_name);
    push_lp_str(display_name);
    for &blob in blob_names {
        push_lp_str(blob);
    }
    buf
}

fn deserialize_manifest(raw: &[u8]) -> Option<(String, String, Vec<String>)> {
    let mut cursor = raw;
    let take_str = |slice_ref: &mut &[u8]| -> Option<String> {
        if slice_ref.len() < 4 {
            return None;
        }
        let (len_bytes, rest) = slice_ref.split_at(4);
        let byte_len = u32::from_le_bytes(len_bytes.try_into().ok()?) as usize;
        if rest.len() < byte_len {
            return None;
        }
        let (str_bytes, tail) = rest.split_at(byte_len);
        *slice_ref = tail;
        Some(std::str::from_utf8(str_bytes).ok()?.to_owned())
    };

    let container_name = take_str(&mut cursor)?;
    let display_name = take_str(&mut cursor)?;
    let mut blobs = Vec::new();
    while !cursor.is_empty() {
        blobs.push(take_str(&mut cursor)?);
    }
    Some((container_name, display_name, blobs))
}

fn parse_canonical_revision(folder_label: &str) -> Option<u64> {
    let digits = folder_label.strip_prefix('v')?;
    let raw = digits.as_bytes();
    if raw.is_empty() || raw[0] == b'0' || !raw.iter().all(u8::is_ascii_digit) {
        return None;
    }
    digits.parse::<u64>().ok()
}

// === Transient Filesystem Lock Retry ===

fn is_transient_lock_error(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied
        || matches!(
            err.raw_os_error(),
            Some(WIN_ERR_ACCESS_DENIED | WIN_ERR_SHARING_VIOLATION | WIN_ERR_LOCK_VIOLATION)
        )
}

fn backoff_for_attempt(attempt_zero_based: usize) -> Duration {
    let shift = attempt_zero_based.min(4) as u32;
    let ms = (FS_RETRY_BASE_MS << shift).min(FS_RETRY_CAP_MS);
    Duration::from_millis(ms)
}

fn retry_fs_op_with_sleeper<F, S>(
    op_name: &'static str,
    target_path: &Path,
    mut op: F,
    mut sleep_fn: S,
) -> io::Result<()>
where
    F: FnMut() -> io::Result<()>,
    S: FnMut(Duration),
{
    let mut retries_used = 0usize;
    loop {
        match op() {
            Ok(()) => return Ok(()),
            Err(err) if is_transient_lock_error(&err) && retries_used < FS_RETRY_LIMIT => {
                let wait = backoff_for_attempt(retries_used);
                retries_used += 1;
                tracing::warn!(
                    op = op_name,
                    path = %target_path.display(),
                    attempt = retries_used,
                    max_retries = FS_RETRY_LIMIT,
                    backoff_ms = wait.as_millis() as u64,
                    os_error = err.raw_os_error(),
                    error = %err,
                    "xgamesave transient filesystem lock; retrying"
                );
                sleep_fn(wait);
            }
            Err(err) => {
                if retries_used > 0 {
                    tracing::warn!(
                        op = op_name,
                        path = %target_path.display(),
                        attempts = retries_used + 1,
                        os_error = err.raw_os_error(),
                        error = %err,
                        "xgamesave filesystem operation failed after retries"
                    );
                }
                return Err(err);
            }
        }
    }
}

fn retry_fs_op<F>(op_name: &'static str, target_path: &Path, op: F) -> io::Result<()>
where
    F: FnMut() -> io::Result<()>,
{
    retry_fs_op_with_sleeper(op_name, target_path, op, std::thread::sleep)
}

// === Revision Store, Atomic Commits, and Legacy Migration ===

struct CommittedRevision {
    rev_dir: PathBuf,
    /// Highest canonical revision index observed in the container folder,
    /// including corrupt newer folders so new commits always advance past them.
    highest_seen: u64,
    name: String,
    display: String,
    blobs: Vec<String>,
}

impl CommittedRevision {
    fn blob_path(&self, index: usize) -> PathBuf {
        self.rev_dir.join(index.to_string())
    }

    fn blob_len(&self, index: usize) -> u64 {
        fs::metadata(self.blob_path(index)).map_or(0, |meta| meta.len())
    }

    fn total_bytes(&self) -> u64 {
        (0..self.blobs.len()).map(|i| self.blob_len(i)).sum()
    }
}

enum BlobOrigin<'a> {
    Inline(&'a [u8]),
    ExistingFile(PathBuf),
}

fn verify_revision_dir(
    container_dir: &Path,
    rev_dir: PathBuf,
    highest_seen: u64,
) -> io::Result<Option<CommittedRevision>> {
    let manifest_bytes = match fs::read(rev_dir.join(MANIFEST_FILENAME)) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some((slot_name, display_name, blob_names)) = deserialize_manifest(&manifest_bytes) else {
        return Ok(None);
    };

    let expected_slot = container_slot_path(Path::new(""), &slot_name);
    let slot_matches = match (container_dir.file_name(), expected_slot.file_name()) {
        (Some(actual), Some(expected)) => actual.eq_ignore_ascii_case(expected),
        _ => false,
    };
    if !slot_matches {
        return Ok(None);
    }

    for idx in 0..blob_names.len() {
        match fs::metadata(rev_dir.join(idx.to_string())) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return Ok(None),
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        }
    }

    Ok(Some(CommittedRevision {
        rev_dir,
        highest_seen,
        name: slot_name,
        display: display_name,
        blobs: blob_names,
    }))
}

fn resolve_latest_revision(container_dir: &Path) -> io::Result<Option<CommittedRevision>> {
    let mut candidate_revs = Vec::new();
    let mut highest_seen = 0u64;

    for entry_res in fs::read_dir(container_dir)? {
        let entry = entry_res?;
        let fname = entry.file_name();
        let label = fname.to_string_lossy();
        if let Some(rev_num) = parse_canonical_revision(&label) {
            highest_seen = highest_seen.max(rev_num);
            if entry.file_type()?.is_dir() {
                candidate_revs.push(rev_num);
            }
        } else if label
            .strip_suffix(".new")
            .and_then(parse_canonical_revision)
            .is_some()
        {
            let _ = fs::remove_dir_all(entry.path());
        }
    }

    candidate_revs.sort_unstable_by(|a, b| b.cmp(a));
    for (pos, &rev_num) in candidate_revs.iter().enumerate() {
        let rev_path = container_dir.join(format!("v{rev_num}"));
        if let Some(intact) = verify_revision_dir(container_dir, rev_path, highest_seen)? {
            for &older in &candidate_revs[pos + 1..] {
                let _ = fs::remove_dir_all(container_dir.join(format!("v{older}")));
            }
            return Ok(Some(intact));
        }
    }

    if highest_seen == 0 {
        Ok(None)
    } else {
        Err(io::Error::other(
            "save container contains no intact committed revision",
        ))
    }
}

fn probe_slot(container_dir: &Path) -> io::Result<Option<CommittedRevision>> {
    match resolve_latest_revision(container_dir) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        other => other,
    }
}

fn probe_named_slot(
    container_dir: &Path,
    expected_name: &str,
) -> io::Result<Option<CommittedRevision>> {
    Ok(probe_slot(container_dir)?.filter(|rev| rev.name == expected_name))
}

fn write_synced_file(path: PathBuf, data: &[u8]) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(data)?;
    file.sync_all()
}

fn commit_revision(
    container_dir: &Path,
    rev_number: u64,
    container_name: &str,
    display_name: &str,
    entries: &[(&str, BlobOrigin<'_>)],
) -> io::Result<()> {
    let staging_dir = container_dir.join(format!("v{rev_number}.new"));
    if staging_dir.exists() {
        retry_fs_op(
            "remove_dir_all",
            &staging_dir,
            || match fs::remove_dir_all(&staging_dir) {
                Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
                res => res,
            },
        )?;
    }
    fs::create_dir_all(&staging_dir)?;

    for (idx, (_, origin)) in entries.iter().enumerate() {
        let dst = staging_dir.join(idx.to_string());
        match origin {
            BlobOrigin::Inline(payload) => write_synced_file(dst, payload)?,
            BlobOrigin::ExistingFile(src) => {
                fs::hard_link(src, &dst).or_else(|_| fs::copy(src, &dst).map(|_| ()))?;
            }
        }
    }

    let names: Vec<&str> = entries.iter().map(|&(name, _)| name).collect();
    let manifest_wire = serialize_manifest(container_name, display_name, &names);
    write_synced_file(staging_dir.join(MANIFEST_FILENAME), &manifest_wire)?;

    let published_dir = container_dir.join(format!("v{rev_number}"));
    retry_fs_op("rename", &published_dir, || {
        fs::rename(&staging_dir, &published_dir)
    })
}

fn import_legacy_container(legacy_dir: &Path, target_dir: &Path, name: &str) -> io::Result<()> {
    let display = fs::read_to_string(legacy_dir.join(".display")).unwrap_or_default();
    let mut discovered: Vec<(String, Vec<u8>)> = Vec::new();
    for entry in fs::read_dir(legacy_dir)?.flatten() {
        let Some(blob_key) = entry.file_name().to_str().and_then(decode_legacy_component) else {
            continue;
        };
        if let Ok(content) = fs::read(entry.path()) {
            discovered.push((blob_key, content));
        }
    }
    // Sort by `(key, bytes)` so distinct legacy filenames decoding to the same key keep stable order.
    discovered.sort_unstable();
    let staged: Vec<(&str, BlobOrigin<'_>)> = discovered
        .iter()
        .map(|(k, v)| (k.as_str(), BlobOrigin::Inline(v.as_slice())))
        .collect();
    commit_revision(target_dir, 1, name, &display, &staged)
}

fn migrate_legacy_dir(root: &Path, name: &str, legacy_dir: &Path) -> Option<PathBuf> {
    let target_dir = container_slot_path(root, name);
    if probe_named_slot(&target_dir, name).ok()?.is_none() {
        import_legacy_container(legacy_dir, &target_dir, name).ok()?;
    }
    fs::remove_dir_all(legacy_dir).ok()?;
    tracing::debug!(
        container = name,
        "xgamesave migrated legacy container to versioned directory"
    );
    Some(target_dir)
}

/// Lists all intact committed containers under `root`, cleaning `.gone` tombstones
/// and upgrading legacy directories on the fly. Caller must hold `SAVE_STORE_LOCK`.
fn scan_containers(root: &Path) -> Vec<CommittedRevision> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let raw_name = entry.file_name();
        let folder = raw_name.to_string_lossy();
        if folder.ends_with(".gone") {
            let _ = fs::remove_dir_all(path);
            continue;
        }
        if folder.contains('~') {
            if let Ok(Some(rev)) = resolve_latest_revision(&path) {
                found.push(rev);
            }
            continue;
        }
        if let Some(decoded_name) = decode_legacy_component(&folder)
            && let Some(migrated_dir) = migrate_legacy_dir(root, &decoded_name, &path)
            && let Ok(Some(rev)) = probe_named_slot(&migrated_dir, &decoded_name)
        {
            found.push(rev);
        }
    }
    found
}

fn measure_provider_usage(root: &Path) -> u64 {
    scan_containers(root)
        .into_iter()
        .map(|rev| rev.total_bytes())
        .sum()
}

fn map_io_error(path: &Path, err: &io::Error) -> HRESULT {
    tracing::warn!(path = %path.display(), error = %err, "xgamesave I/O failure");
    if err.kind() == io::ErrorKind::StorageFull {
        OUT_OF_LOCAL_STORAGE
    } else {
        NO_ACCESS
    }
}

fn verify_space_budget(
    written_bytes: u64,
    replaced_bytes: u64,
    total_used: u64,
    host_free: u64,
) -> Option<HRESULT> {
    let quota_budget = USER_QUOTA_BYTES
        .saturating_sub(total_used)
        .saturating_add(replaced_bytes);
    if written_bytes > quota_budget {
        Some(QUOTA_EXCEEDED)
    } else if written_bytes > host_free {
        Some(OUT_OF_LOCAL_STORAGE)
    } else {
        None
    }
}

// === Handle Ownership & Domain Types ===

struct SaveProvider {
    root: PathBuf,
}

struct SaveContainer {
    name: String,
    slot_dir: PathBuf,
}

#[derive(Clone)]
struct PendingUpdate {
    name: String,
    slot_dir: PathBuf,
    display_override: Option<String>,
    /// Shared immutable blob slices (`Arc<[u8]>`) so `submit_update_async` snapshots
    /// up to 16 MiB payloads onto the async I/O worker in O(1) without deep copies.
    ops: Vec<(String, Option<Arc<[u8]>>)>,
}

fn borrow_handle<'a, T>(ptr_raw: *const T) -> Option<&'a T> {
    // SAFETY: Non-null handles originate from `deliver_boxed` and live until closed.
    unsafe { ptr_raw.as_ref() }
}

fn free_handle<T>(ptr_raw: *mut T) {
    if !ptr_raw.is_null() {
        // SAFETY: Reclaims handle allocated by `Box::into_raw` in `deliver_boxed`.
        drop(unsafe { Box::from_raw(ptr_raw) });
    }
}

/// Transfers ownership of a newly allocated handle to the caller or XAsync block.
///
/// If `deliver` returns a failing `HRESULT` (`< 0`), the boxed handle is freed
/// immediately so rejected handoffs never leak.
fn deliver_boxed<T>(value: T, deliver: impl FnOnce(*mut T) -> HRESULT) -> HRESULT {
    let raw = Box::into_raw(Box::new(value));
    let status = deliver(raw);
    if status < 0 {
        free_handle(raw);
    }
    status
}

impl SaveProvider {
    fn open(saves_root: &Path, service_config: Option<&str>) -> Result<Self, HRESULT> {
        let mut root = saves_root.join(format!("{:016X}", xuser::XUID));
        match service_config {
            Some(cfg) if !cfg.is_empty() => root.push(encode_safe_component(cfg)),
            _ => root.push("default"),
        }
        fs::create_dir_all(&root).map_err(|_| NO_ACCESS)?;
        let _guard = lock_store();
        let _ = scan_containers(&root);
        Ok(Self { root })
    }

    fn remaining_quota(&self) -> u64 {
        let _guard = lock_store();
        let quota_left = USER_QUOTA_BYTES.saturating_sub(measure_provider_usage(&self.root));
        quota_left.min(storage::disk_free(&self.root))
    }

    fn container_handle(&self, name: &str) -> SaveContainer {
        SaveContainer {
            name: name.to_owned(),
            slot_dir: container_slot_path(&self.root, name),
        }
    }
}

impl PendingUpdate {
    fn apply_commit(&self) -> HRESULT {
        let _guard = lock_store();
        let prior = match probe_slot(&self.slot_dir) {
            Ok(Some(rev)) if rev.name != self.name => return NO_ACCESS,
            Ok(rev) => rev,
            Err(err) => return map_io_error(&self.slot_dir, &err),
        };

        // Collapse ordered mutations per blob key while keeping deletions visible
        // so deleted prior blobs contribute to replacement quota credit.
        let mut collapsed: BTreeMap<&str, Option<&[u8]>> = BTreeMap::new();
        for (blob_name, payload) in &self.ops {
            collapsed.insert(blob_name.as_str(), payload.as_deref());
        }

        let prior_len = prior.as_ref().map_or(0, |r| r.blobs.len());
        let mut next_blobs: Vec<(&str, BlobOrigin<'_>)> =
            Vec::with_capacity(collapsed.len().max(prior_len));
        let mut total_written = 0usize;

        for (&blob_name, &maybe_bytes) in &collapsed {
            if let Some(bytes) = maybe_bytes {
                total_written += bytes.len();
                if total_written > MAX_SINGLE_UPDATE_BYTES {
                    return UPDATE_TOO_BIG;
                }
                next_blobs.push((blob_name, BlobOrigin::Inline(bytes)));
            }
        }

        let mut replaced_bytes = 0u64;
        if let Some(ref existing_rev) = prior {
            for (idx, blob_name) in existing_rev.blobs.iter().enumerate() {
                if collapsed.contains_key(blob_name.as_str()) {
                    replaced_bytes = replaced_bytes.saturating_add(existing_rev.blob_len(idx));
                } else {
                    next_blobs.push((
                        blob_name.as_str(),
                        BlobOrigin::ExistingFile(existing_rev.blob_path(idx)),
                    ));
                }
            }
            next_blobs.sort_by_key(|&(name, _)| name);
        }

        let provider_root = self.slot_dir.parent().unwrap_or(&self.slot_dir);
        let used = measure_provider_usage(provider_root);
        let host_free = storage::disk_free(provider_root);
        if let Some(hr) = verify_space_budget(total_written as u64, replaced_bytes, used, host_free)
        {
            return hr;
        }

        let display_text = self
            .display_override
            .as_deref()
            .or_else(|| prior.as_ref().map(|r| r.display.as_str()))
            .unwrap_or("");
        let next_rev_id = match prior.as_ref() {
            Some(rev) => match rev.highest_seen.checked_add(1) {
                Some(n) => n,
                None => return NO_ACCESS,
            },
            None => 1,
        };

        if let Err(err) = commit_revision(
            &self.slot_dir,
            next_rev_id,
            &self.name,
            display_text,
            &next_blobs,
        ) {
            return map_io_error(&self.slot_dir, &err);
        }

        if let Some(ref old_rev) = prior {
            let _ = fs::remove_dir_all(&old_rev.rev_dir);
        }
        S_OK
    }
}

fn remove_container(provider_root: &Path, name: &str) -> HRESULT {
    let _guard = lock_store();
    let slot_dir = container_slot_path(provider_root, name);
    match probe_named_slot(&slot_dir, name) {
        Ok(Some(_)) => {}
        Ok(None) => return S_OK,
        Err(err) => return map_io_error(&slot_dir, &err),
    }

    let tombstone = slot_dir.with_extension("gone");
    let _ = fs::remove_dir_all(&tombstone);
    if let Err(err) = retry_fs_op("rename", &slot_dir, || fs::rename(&slot_dir, &tombstone)) {
        return map_io_error(&slot_dir, &err);
    }
    let _ = fs::remove_dir_all(&tombstone);
    S_OK
}

fn load_container_blobs(
    container: &SaveContainer,
    requested_names: Option<Vec<String>>,
) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
    let _guard = lock_store();
    let rev = probe_named_slot(&container.slot_dir, &container.name)
        .map_err(|err| map_io_error(&container.slot_dir, &err))?
        .ok_or(BLOB_NOT_FOUND)?;

    let fetch = |index: usize, name: String| -> Result<(String, Vec<u8>), HRESULT> {
        let bytes = fs::read(rev.blob_path(index))
            .map_err(|err| map_io_error(&container.slot_dir, &err))?;
        Ok((name, bytes))
    };

    if requested_names.is_none() && rev.blobs.windows(2).all(|pair| pair[0] < pair[1]) {
        return rev
            .blobs
            .iter()
            .enumerate()
            .map(|(idx, name)| fetch(idx, name.clone()))
            .collect();
    }

    let mut first_occurrence: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, name) in rev.blobs.iter().enumerate() {
        first_occurrence.entry(name.as_str()).or_insert(idx);
    }

    let targets = requested_names.unwrap_or_else(|| rev.blobs.clone());
    targets
        .into_iter()
        .map(|name| {
            let &idx = first_occurrence.get(name.as_str()).ok_or(BLOB_NOT_FOUND)?;
            fetch(idx, name)
        })
        .collect()
}

// === Dedicated FIFO Async Commit Executor ===

struct CommitTicket {
    status: Mutex<Option<HRESULT>>,
    ready: Condvar,
}

impl CommitTicket {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            status: Mutex::new(None),
            ready: Condvar::new(),
        })
    }

    fn complete(&self, hr: HRESULT) {
        let mut slot = self.status.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(hr);
        self.ready.notify_all();
    }

    #[cfg(test)]
    fn wait(&self) -> HRESULT {
        let mut slot = self.status.lock().unwrap_or_else(|e| e.into_inner());
        while slot.is_none() {
            slot = self.ready.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
        slot.unwrap_or(NO_ACCESS)
    }
}

struct QueuedCommit {
    update: PendingUpdate,
    ticket: Arc<CommitTicket>,
    async_completion: Option<xasync::ExternalAsyncCompletion>,
}

struct ExecutorQueue {
    fifo: VecDeque<QueuedCommit>,
    active_workers: usize,
}

static SAVE_IO_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static SAVE_IO_COMPLETED: AtomicU64 = AtomicU64::new(0);
static SAVE_IO_FLUSHES: AtomicU64 = AtomicU64::new(0);
static SAVE_IO_PEAK_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// Returns `(submitted, completed, flushes, peak_queue_depth)` telemetry for `async_gamesave`.
#[allow(dead_code)]
pub fn async_save_stats() -> (u64, u64, u64, usize) {
    (
        SAVE_IO_SUBMITTED.load(Ordering::Relaxed),
        SAVE_IO_COMPLETED.load(Ordering::Relaxed),
        SAVE_IO_FLUSHES.load(Ordering::Relaxed),
        SAVE_IO_PEAK_DEPTH.load(Ordering::Relaxed),
    )
}

struct SaveCommitExecutor {
    queue: Mutex<ExecutorQueue>,
    has_work: Condvar,
    has_capacity: Condvar,
    drained: Condvar,
}

impl SaveCommitExecutor {
    fn global() -> &'static Arc<Self> {
        static EXECUTOR: LazyLock<Arc<SaveCommitExecutor>> = LazyLock::new(|| {
            let exec = Arc::new(SaveCommitExecutor {
                queue: Mutex::new(ExecutorQueue {
                    fifo: VecDeque::new(),
                    active_workers: 0,
                }),
                has_work: Condvar::new(),
                has_capacity: Condvar::new(),
                drained: Condvar::new(),
            });
            let worker_ref = Arc::clone(&exec);
            let _ = std::thread::Builder::new()
                .name(String::from("pegasus-save-io"))
                .spawn(move || worker_ref.worker_loop());
            exec
        });
        &EXECUTOR
    }

    fn worker_loop(&self) {
        loop {
            let next_job = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                while q.fifo.is_empty() {
                    q = self.has_work.wait(q).unwrap_or_else(|e| e.into_inner());
                }
                let popped = q.fifo.pop_front();
                if popped.is_some() {
                    q.active_workers += 1;
                    self.has_capacity.notify_one();
                }
                popped
            };

            let Some(job) = next_job else {
                continue;
            };
            let hr = job.update.apply_commit();
            job.ticket.complete(hr);
            if let Some(completion) = job.async_completion {
                let outcome = if hr >= 0 { Ok(Vec::new()) } else { Err(hr) };
                completion.complete(outcome);
            }
            SAVE_IO_COMPLETED.fetch_add(1, Ordering::Relaxed);

            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.active_workers = q.active_workers.saturating_sub(1);
            if q.fifo.is_empty() && q.active_workers == 0 {
                self.drained.notify_all();
            }
        }
    }

    fn submit_with_completion(
        &self,
        update: PendingUpdate,
        async_completion: Option<xasync::ExternalAsyncCompletion>,
    ) -> Arc<CommitTicket> {
        let ticket = CommitTicket::new();
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        while q.fifo.len() >= MAX_QUEUED_COMMITS {
            q = self.has_capacity.wait(q).unwrap_or_else(|e| e.into_inner());
        }
        q.fifo.push_back(QueuedCommit {
            update,
            ticket: Arc::clone(&ticket),
            async_completion,
        });
        SAVE_IO_SUBMITTED.fetch_add(1, Ordering::Relaxed);
        SAVE_IO_PEAK_DEPTH.fetch_max(q.fifo.len(), Ordering::Relaxed);
        self.has_work.notify_one();
        ticket
    }

    #[cfg(test)]
    fn submit(&self, update: PendingUpdate) -> Arc<CommitTicket> {
        self.submit_with_completion(update, None)
    }

    fn wait_until_empty(&self) {
        SAVE_IO_FLUSHES.fetch_add(1, Ordering::Relaxed);
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        while !q.fifo.is_empty() || q.active_workers > 0 {
            q = self.drained.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Blocks until all queued background `XGameSave` commits finish flushing to disk.
pub fn flush_pending_commits() {
    SaveCommitExecutor::global().wait_until_empty();
}

// === Blob Read Wire Layout & Relocation ===

fn pack_blob_response(blobs: &[(String, Vec<u8>)], base_addr: usize) -> Vec<u8> {
    let header_bytes = blobs.len() * BLOB_DESCRIPTOR_SIZE;
    let body_bytes: usize = blobs.iter().map(|(n, d)| n.len() + 1 + d.len()).sum();
    let mut wire = Vec::with_capacity(header_bytes + body_bytes);

    let mut cursor = base_addr + header_bytes;
    for (name, data) in blobs {
        let name_addr = cursor;
        cursor += name.len() + 1;
        let data_addr = cursor;
        cursor += data.len();

        wire.extend_from_slice(&name_addr.to_le_bytes());
        wire.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wire.extend_from_slice(&[0u8; 4]); // 8-byte alignment pad
        wire.extend_from_slice(&data_addr.to_le_bytes());
    }
    for (name, data) in blobs {
        wire.extend_from_slice(name.as_bytes());
        wire.push(0);
        wire.extend_from_slice(data);
    }
    wire
}

/// Relocates relative `name`/`data` offsets stored by `pack_blob_response(_, 0)`
/// in-place on an arbitrarily aligned caller buffer, returning the blob count.
fn relocate_blob_response(buf: &mut [u8]) -> u32 {
    let base_addr = buf.as_ptr() as usize;
    let header_bytes = usize::from_le_bytes(buf[..8].try_into().expect("non-empty blob table"));
    for entry in buf[..header_bytes].chunks_exact_mut(BLOB_DESCRIPTOR_SIZE) {
        for ptr_offset in [0usize, 16usize] {
            let rel = usize::from_le_bytes(entry[ptr_offset..ptr_offset + 8].try_into().unwrap());
            let abs = base_addr.wrapping_add(rel);
            entry[ptr_offset..ptr_offset + 8].copy_from_slice(&abs.to_le_bytes());
        }
    }
    (header_bytes / BLOB_DESCRIPTOR_SIZE) as u32
}

fn read_name_list(raw_names: *const *const c_char, count: u32) -> Option<Vec<String>> {
    if raw_names.is_null() {
        return None;
    }
    // SAFETY: Caller supplies `count` C-string pointers.
    let ptrs = unsafe { slice::from_raw_parts(raw_names, count as usize) };
    Some(ptrs.iter().map(|&p| text(p).unwrap_or_default()).collect())
}

// === C-ABI Descriptors & Enumeration ===

type This = *const Object;
type ContainerEnumFn = extern "system" fn(*const ContainerInfo, *mut c_void) -> bool;
type BlobEnumFn = extern "system" fn(*const BlobInfo, *mut c_void) -> bool;

#[repr(C)]
pub struct ContainerInfo {
    pub container_name: *const c_char,
    pub display_label: *const c_char,
    pub num_blobs: u32,
    pub size_bytes: u64,
    pub modified_time: i64,
    pub requires_sync: bool,
}
const _: () = assert!(size_of::<ContainerInfo>() == 48);

#[repr(C)]
pub struct BlobInfo {
    pub blob_name: *const c_char,
    pub byte_size: u32,
}
const _: () = assert!(size_of::<BlobInfo>() == 16);

struct EnumeratedContainer {
    name_cstr: CString,
    display_cstr: CString,
    blob_count: u32,
    total_size: u64,
    modified_epoch_secs: i64,
}

fn make_sanitized_cstring(input: String) -> CString {
    let mut raw = input.into_bytes();
    raw.retain(|&b| b != 0);
    CString::new(raw).unwrap_or_default()
}

impl EnumeratedContainer {
    fn from_revision(rev: CommittedRevision) -> Self {
        let modified_epoch_secs = fs::metadata(rev.rev_dir.join(MANIFEST_FILENAME))
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|ts| ts.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |dur| dur.as_secs() as i64);
        Self {
            total_size: rev.total_bytes(),
            blob_count: rev.blobs.len() as u32,
            modified_epoch_secs,
            name_cstr: make_sanitized_cstring(rev.name),
            display_cstr: make_sanitized_cstring(rev.display),
        }
    }

    fn as_abi(&self) -> ContainerInfo {
        ContainerInfo {
            container_name: self.name_cstr.as_ptr(),
            display_label: self.display_cstr.as_ptr(),
            num_blobs: self.blob_count,
            size_bytes: self.total_size,
            modified_time: self.modified_epoch_secs,
            requires_sync: false,
        }
    }
}

/// Snapshots matching containers under `SAVE_STORE_LOCK`, then releases the lock
/// before invoking the caller callback (which may re-enter `XGameSave`).
fn emit_container_snapshots(
    provider_root: &Path,
    predicate: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerEnumFn,
) {
    let records: Vec<EnumeratedContainer> = {
        let _guard = lock_store();
        let mut matched: Vec<CommittedRevision> = scan_containers(provider_root)
            .into_iter()
            .filter(|rev| predicate(&rev.name))
            .collect();
        matched.sort_by(|a, b| (&a.name, &a.rev_dir).cmp(&(&b.name, &b.rev_dir)));
        matched
            .into_iter()
            .map(EnumeratedContainer::from_revision)
            .collect()
    };

    for record in &records {
        let abi = record.as_abi();
        if !callback(&abi, context) {
            break;
        }
    }
}

// === XAsync Identity Markers & COM Vtable Thunks ===

#[repr(u8)]
enum SaveAsyncTag {
    Initialize,
    RemainingQuota,
    DeleteContainer,
    ReadBlobs,
    SubmitUpdate,
}

static TAG_INIT: SaveAsyncTag = SaveAsyncTag::Initialize;
static TAG_QUOTA: SaveAsyncTag = SaveAsyncTag::RemainingQuota;
static TAG_DELETE: SaveAsyncTag = SaveAsyncTag::DeleteContainer;
static TAG_READ: SaveAsyncTag = SaveAsyncTag::ReadBlobs;
static TAG_SUBMIT: SaveAsyncTag = SaveAsyncTag::SubmitUpdate;

impl SaveAsyncTag {
    fn ptr(&'static self) -> *const c_void {
        ptr::from_ref(self).cast()
    }
}

fn validate_provider_and_name(
    provider: *const SaveProvider,
    raw_name: *const c_char,
    action: impl FnOnce(&SaveProvider, &str) -> HRESULT,
) -> HRESULT {
    let (Some(prov), Some(name)) = (borrow_handle(provider), text(raw_name)) else {
        return E_INVALIDARG;
    };
    if !is_valid_container_name(&name) {
        return INVALID_CONTAINER_NAME;
    }
    action(prov, &name)
}

extern "system" fn initialize_provider_async(
    _: This,
    _user: *const c_void,
    config_id: *const c_char,
    _sync_on_demand: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    let saves_dir = runtime::title().saves();
    if saves_dir.parent().is_none_or(|p| p.as_os_str().is_empty()) {
        return xasync::finished(block, TAG_INIT.ptr(), NO_ACCESS);
    }
    match SaveProvider::open(&saves_dir, text(config_id).as_deref()) {
        Ok(prov) => deliver_boxed(prov, |handle| {
            xasync::finished_with(block, TAG_INIT.ptr(), Ok(xasync::bytes(handle)))
        }),
        Err(hr) => xasync::finished(block, TAG_INIT.ptr(), hr),
    }
}

extern "system" fn initialize_provider_result(
    _: This,
    block: *mut AsyncBlock,
    out_provider: *mut *mut SaveProvider,
) -> HRESULT {
    xasync::result(block, TAG_INIT.ptr(), out_provider)
}

extern "system" fn close_provider(_: This, provider: *mut SaveProvider) {
    free_handle(provider);
}

extern "system" fn get_remaining_quota_async(
    _: This,
    provider: *const SaveProvider,
    block: *mut AsyncBlock,
) -> HRESULT {
    flush_pending_commits();
    let outcome = borrow_handle(provider)
        .ok_or(E_INVALIDARG)
        .map(|prov| xasync::bytes(prov.remaining_quota() as i64));
    xasync::finished_with(block, TAG_QUOTA.ptr(), outcome)
}

extern "system" fn get_remaining_quota_result(
    _: This,
    block: *mut AsyncBlock,
    out_remaining: *mut i64,
) -> HRESULT {
    xasync::result(block, TAG_QUOTA.ptr(), out_remaining)
}

extern "system" fn delete_container_async(
    _: This,
    provider: *const SaveProvider,
    name: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    flush_pending_commits();
    let status = validate_provider_and_name(provider, name, |prov, key| {
        remove_container(&prov.root, key)
    });
    xasync::finished(block, TAG_DELETE.ptr(), status)
}

extern "system" fn delete_container_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::XAsyncGetResult(block, TAG_DELETE.ptr(), 0, ptr::null_mut(), ptr::null_mut())
}

extern "system" fn get_container_info(
    _: This,
    provider: *const SaveProvider,
    name: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerEnumFn>,
) -> HRESULT {
    flush_pending_commits();
    let Some(cb) = callback else {
        return E_INVALIDARG;
    };
    validate_provider_and_name(provider, name, |prov, target| {
        emit_container_snapshots(&prov.root, |candidate| candidate == target, context, cb);
        S_OK
    })
}

extern "system" fn enumerate_containers(
    _: This,
    provider: *const SaveProvider,
    context: *mut c_void,
    callback: Option<ContainerEnumFn>,
) -> HRESULT {
    flush_pending_commits();
    let (Some(prov), Some(cb)) = (borrow_handle(provider), callback) else {
        return E_INVALIDARG;
    };
    emit_container_snapshots(&prov.root, |_| true, context, cb);
    S_OK
}

extern "system" fn create_container(
    _: This,
    provider: *const SaveProvider,
    name: *const c_char,
    out_container: *mut *mut SaveContainer,
) -> HRESULT {
    validate_provider_and_name(provider, name, |prov, key| {
        deliver_boxed(prov.container_handle(key), |handle| {
            put(out_container, handle)
        })
    })
}

extern "system" fn close_container(_: This, container: *mut SaveContainer) {
    free_handle(container);
}

extern "system" fn enumerate_blobs_by_prefix(
    _: This,
    container: *const SaveContainer,
    prefix_raw: *const c_char,
    context: *mut c_void,
    callback: Option<BlobEnumFn>,
) -> HRESULT {
    flush_pending_commits();
    let (Some(slot), Some(cb)) = (borrow_handle(container), callback) else {
        return E_INVALIDARG;
    };
    let prefix = text(prefix_raw).unwrap_or_default();
    let snapshot: Vec<(String, u64)> = {
        let _guard = lock_store();
        let Ok(Some(rev)) = probe_named_slot(&slot.slot_dir, &slot.name) else {
            return S_OK;
        };
        rev.blobs
            .iter()
            .enumerate()
            .filter(|(_, blob_name)| blob_name.starts_with(&prefix))
            .map(|(idx, blob_name)| (blob_name.clone(), rev.blob_len(idx)))
            .collect()
    };

    for (name, len) in snapshot {
        let c_name = make_sanitized_cstring(name);
        let entry = BlobInfo {
            blob_name: c_name.as_ptr(),
            byte_size: len as u32,
        };
        if !cb(&entry, context) {
            break;
        }
    }
    S_OK
}

extern "system" fn read_blobs_sync(
    _: This,
    container: *const SaveContainer,
    blob_names: *const *const c_char,
    in_out_count: *mut u32,
    buffer_size: usize,
    out_buffer: *mut u8,
) -> HRESULT {
    flush_pending_commits();
    let Some(slot) = borrow_handle(container) else {
        return E_INVALIDARG;
    };
    // SAFETY: Optional count pointer holds caller's input blob name count.
    let requested_count = unsafe { in_out_count.as_ref() }.copied().unwrap_or(0);
    let loaded = match load_container_blobs(slot, read_name_list(blob_names, requested_count)) {
        Ok(blobs) => blobs,
        Err(hr) => return hr,
    };
    let packed = pack_blob_response(&loaded, out_buffer as usize);
    if out_buffer.is_null() || buffer_size < packed.len() {
        return BUFFER_TOO_SMALL;
    }
    // SAFETY: Caller verified `buffer_size >= packed.len()` and non-null `out_buffer`.
    unsafe { ptr::copy_nonoverlapping(packed.as_ptr(), out_buffer, packed.len()) };
    put(in_out_count, loaded.len() as u32)
}

extern "system" fn read_blobs_async(
    _: This,
    container: *const SaveContainer,
    blob_names: *const *const c_char,
    count: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    flush_pending_commits();
    let outcome = match borrow_handle(container) {
        Some(slot) => load_container_blobs(slot, read_name_list(blob_names, count))
            .map(|blobs| pack_blob_response(&blobs, 0)),
        None => Err(E_INVALIDARG),
    };
    xasync::finished_with(block, TAG_READ.ptr(), outcome)
}

extern "system" fn read_blobs_result(
    _: This,
    block: *mut AsyncBlock,
    buffer_size: usize,
    out_buffer: *mut u8,
    out_count: *mut u32,
) -> HRESULT {
    let mut copied_bytes = 0usize;
    let hr = xasync::XAsyncGetResult(
        block,
        TAG_READ.ptr(),
        buffer_size,
        out_buffer.cast(),
        &mut copied_bytes,
    );
    if hr == xasync::E_NOT_SUFFICIENT_BUFFER {
        return BUFFER_TOO_SMALL;
    }
    if hr < 0 {
        return hr;
    }
    if copied_bytes == 0 {
        return put(out_count, 0);
    }
    // SAFETY: `XAsyncGetResult` succeeded and wrote `copied_bytes` into `out_buffer`.
    let slice_mut = unsafe { slice::from_raw_parts_mut(out_buffer, copied_bytes) };
    let blob_count = relocate_blob_response(slice_mut);
    put(out_count, blob_count)
}

extern "system" fn create_update(
    _: This,
    container: *const SaveContainer,
    display_name: *const c_char,
    out_update: *mut *mut PendingUpdate,
) -> HRESULT {
    let Some(slot) = borrow_handle(container) else {
        return E_INVALIDARG;
    };
    let pending = PendingUpdate {
        name: slot.name.clone(),
        slot_dir: slot.slot_dir.clone(),
        display_override: text(display_name),
        ops: Vec::new(),
    };
    deliver_boxed(pending, |handle| put(out_update, handle))
}

extern "system" fn close_update(_: This, update: *mut PendingUpdate) {
    free_handle(update);
}

fn append_update_op(
    update_ptr: *mut PendingUpdate,
    blob_name: *const c_char,
    write_payload: Option<(*const u8, usize)>,
) -> HRESULT {
    // SAFETY: Caller has exclusive access to `PendingUpdate` while mutating it.
    let Some(update) = (unsafe { update_ptr.as_mut() }) else {
        return E_INVALIDARG;
    };
    let Some(key) = text(blob_name).filter(|s| !s.is_empty()) else {
        return E_INVALIDARG;
    };

    let staged_value = match write_payload {
        None => None,
        Some((_, 0)) => Some(Arc::<[u8]>::from([])),
        Some((data, _)) if data.is_null() => return E_INVALIDARG,
        Some((_, len)) if len > MAX_SINGLE_UPDATE_BYTES => return UPDATE_TOO_BIG,
        Some((data, len)) => {
            // SAFETY: Non-null `data` provides `len` readable bytes for this call.
            Some(Arc::<[u8]>::from(unsafe {
                slice::from_raw_parts(data, len)
            }))
        }
    };
    update.ops.push((key, staged_value));
    S_OK
}

extern "system" fn submit_blob_write(
    _: This,
    update: *mut PendingUpdate,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> HRESULT {
    append_update_op(update, name, Some((data, size)))
}

extern "system" fn submit_blob_delete(
    _: This,
    update: *mut PendingUpdate,
    name: *const c_char,
) -> HRESULT {
    append_update_op(update, name, None)
}

extern "system" fn submit_update_async(
    _: This,
    update: *const PendingUpdate,
    block: *mut AsyncBlock,
) -> HRESULT {
    let Some(cloned) = borrow_handle(update).cloned() else {
        return xasync::finished(block, TAG_SUBMIT.ptr(), E_INVALIDARG);
    };
    let completion = match xasync::begin_external(block, TAG_SUBMIT.ptr()) {
        Ok(handle) => handle,
        Err(hr) => return hr,
    };
    let _ticket = SaveCommitExecutor::global().submit_with_completion(cloned, Some(completion));
    S_OK
}

extern "system" fn submit_update_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    xasync::XAsyncGetResult(block, TAG_SUBMIT.ptr(), 0, ptr::null_mut(), ptr::null_mut())
}

static VTABLE: Methods<30> = VtableBuilder::<30>::with_iunknown()
    .bind(0x20, initialize_provider_async as *const ())
    .bind(0x28, initialize_provider_result as *const ())
    .bind(0x30, close_provider as *const ())
    .bind(0x40, get_remaining_quota_async as *const ())
    .bind(0x48, get_remaining_quota_result as *const ())
    .bind(0x58, delete_container_async as *const ())
    .bind(0x60, delete_container_result as *const ())
    .bind(0x68, get_container_info as *const ())
    .bind(0x70, enumerate_containers as *const ())
    .bind(0x80, create_container as *const ())
    .bind(0x88, close_container as *const ())
    .bind(0x98, enumerate_blobs_by_prefix as *const ())
    .bind(0xa0, read_blobs_sync as *const ())
    .bind(0xa8, read_blobs_async as *const ())
    .bind(0xb0, read_blobs_result as *const ())
    .bind(0xb8, create_update as *const ())
    .bind(0xc0, close_update as *const ())
    .bind(0xc8, submit_blob_write as *const ())
    .bind(0xd0, submit_blob_delete as *const ())
    .bind(0xe0, submit_update_async as *const ())
    .bind(0xe8, submit_update_result as *const ())
    .finish();

pub static OBJECT: Object = Object::new("game save", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("{prefix}-{}-{stamp}", std::process::id()))
    }

    // Wire manifest matching the retail v83 binary encoding (UTF-8 display name + 2 blobs).
    const RETAIL_MANIFEST_FIXTURE: &[u8] =
        b"\x0a\0\0\0Slot/A.bin\x03\0\0\0D\xc3\xa9\x01\0\0\0A\x01\0\0\0b";

    #[test]
    fn slot_folder_keys_legacy_escapes_and_name_rules_match_v83() {
        let key = |s: &str| container_slot_path(Path::new(""), s);
        assert_eq!(
            key("Slot/A.bin"),
            Path::new("Slot%2FA%2Ebin~55cb6469d8d20d26")
        );
        assert_eq!(
            key("slot/A.bin"),
            Path::new("slot%2FA%2Ebin~a0a0fafac3d7ce86")
        );
        let long_prefix = "a".repeat(99);
        assert_eq!(
            key(&format!("{long_prefix}./_é~")),
            PathBuf::from(format!("{long_prefix}%~9df9b87b435667a8"))
        );

        assert_eq!(
            decode_legacy_component("%c3%A9%2E%25").as_deref(),
            Some("é.%")
        );
        for invalid in [".display", "a%", "%0", "%ff", "%XZ"] {
            assert_eq!(decode_legacy_component(invalid), None);
        }

        assert!(is_valid_container_name("a//b_2/.c-1"));
        assert!(is_valid_container_name(&"x".repeat(256)));
        assert!(!is_valid_container_name(&"x".repeat(257)));
        for bad in ["", "a/", "a./b", "a-b/c", "a..b", "x.", "é"] {
            assert!(!is_valid_container_name(bad));
        }
    }

    #[test]
    fn manifest_codec_round_trips_and_rejects_corrupt_inputs() {
        assert_eq!(
            serialize_manifest("Slot/A.bin", "Dé", &["A", "b"]),
            RETAIL_MANIFEST_FIXTURE
        );
        let parsed = deserialize_manifest(RETAIL_MANIFEST_FIXTURE).unwrap();
        assert_eq!(
            parsed,
            (
                String::from("Slot/A.bin"),
                String::from("Dé"),
                vec![String::from("A"), String::from("b")]
            )
        );
        for truncated in [
            &RETAIL_MANIFEST_FIXTURE[..14],
            &RETAIL_MANIFEST_FIXTURE[..15],
            &RETAIL_MANIFEST_FIXTURE[..30],
            b"\xff\xff\xff\xff",
            b"\x01\0\0\0\xff\0\0\0\0",
        ] {
            assert!(deserialize_manifest(truncated).is_none());
        }
    }

    #[test]
    fn corrupt_newer_revisions_fall_back_and_advance_past_highest_seen() {
        let scratch = unique_temp_dir("pegasus-save-recover");
        let slot_dir = container_slot_path(&scratch, "slot_alpha");

        commit_revision(
            &slot_dir,
            1,
            "slot_alpha",
            "Alpha",
            &[("state", BlobOrigin::Inline(b"intact_v1"))],
        )
        .unwrap();

        fs::create_dir(slot_dir.join("v2")).unwrap();
        fs::write(slot_dir.join("v2/manifest"), b"bad").unwrap();

        fs::create_dir(slot_dir.join("v3")).unwrap();
        fs::write(
            slot_dir.join("v3/manifest"),
            serialize_manifest("slot_alpha", "Alpha", &["missing_blob"]),
        )
        .unwrap();

        commit_revision(
            &slot_dir,
            4,
            "slot_other",
            "Other",
            &[("state", BlobOrigin::Inline(b"wrong_owner"))],
        )
        .unwrap();

        // Non-canonical leading-zero revision directory must be ignored.
        fs::create_dir(slot_dir.join("v09")).unwrap();

        let container = SaveContainer {
            name: String::from("slot_alpha"),
            slot_dir: slot_dir.clone(),
        };
        let loaded = load_container_blobs(&container, None).expect("falls back to v1");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].1, b"intact_v1");

        let update = PendingUpdate {
            name: String::from("slot_alpha"),
            slot_dir: slot_dir.clone(),
            display_override: None,
            ops: vec![(String::from("state"), Some(Arc::from(&b"intact_v5"[..])))],
        };
        assert_eq!(update.apply_commit(), S_OK);
        assert!(slot_dir.join("v5/manifest").is_file());
        assert_eq!(
            load_container_blobs(&container, None).unwrap()[0].1,
            b"intact_v5"
        );
        assert!(slot_dir.join("v09").is_dir());

        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn transient_lock_retry_uses_capped_exponential_backoff() {
        let path = Path::new("v1");
        let mut attempts = 0usize;
        let mut delays = Vec::new();
        let transient = [
            io::Error::new(io::ErrorKind::PermissionDenied, "scanner"),
            io::Error::from_raw_os_error(WIN_ERR_SHARING_VIOLATION),
            io::Error::from_raw_os_error(WIN_ERR_LOCK_VIOLATION),
            io::Error::from_raw_os_error(WIN_ERR_ACCESS_DENIED),
        ];

        let ok = retry_fs_op_with_sleeper(
            "rename",
            path,
            || {
                let idx = attempts;
                attempts += 1;
                if let Some(err) = transient.get(idx) {
                    Err(match err.raw_os_error() {
                        Some(code) => io::Error::from_raw_os_error(code),
                        None => io::Error::new(err.kind(), "transient"),
                    })
                } else {
                    Ok(())
                }
            },
            |d| delays.push(d.as_millis() as u64),
        );
        assert!(ok.is_ok());
        assert_eq!(attempts, 5);
        assert_eq!(delays, vec![5, 10, 20, 40]);

        let mut capped_attempts = 0usize;
        let mut capped_delays = Vec::new();
        let err = retry_fs_op_with_sleeper(
            "remove_dir_all",
            path,
            || {
                capped_attempts += 1;
                Err(io::Error::from_raw_os_error(WIN_ERR_SHARING_VIOLATION))
            },
            |d| capped_delays.push(d.as_millis() as u64),
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(WIN_ERR_SHARING_VIOLATION));
        assert_eq!(capped_attempts, FS_RETRY_LIMIT + 1);
        assert_eq!(capped_delays, vec![5, 10, 20, 40, 80, 80, 80, 80]);

        // Non-transient error must fail immediately without backoff.
        let mut non_transient_attempts = 0usize;
        let mut non_transient_delays = Vec::new();
        let fatal = retry_fs_op_with_sleeper(
            "rename",
            path,
            || {
                non_transient_attempts += 1;
                Err(io::Error::new(io::ErrorKind::StorageFull, "disk full"))
            },
            |d| non_transient_delays.push(d),
        )
        .unwrap_err();
        assert_eq!(fatal.kind(), io::ErrorKind::StorageFull);
        assert_eq!(non_transient_attempts, 1);
        assert!(non_transient_delays.is_empty());
    }

    #[test]
    fn fifo_commit_executor_orders_updates_and_flushes_cleanly() {
        let scratch = unique_temp_dir("pegasus-save-fifo");
        let slot_dir = container_slot_path(&scratch, "slot_fifo");
        let exec = SaveCommitExecutor::global();

        let mut tickets = Vec::new();
        for rev in 1u32..=10 {
            let update = PendingUpdate {
                name: String::from("slot_fifo"),
                slot_dir: slot_dir.clone(),
                display_override: Some(format!("Rev {rev}")),
                ops: vec![(
                    String::from("state"),
                    Some(Arc::<[u8]>::from(format!("save-rev-{rev}").into_bytes())),
                )],
            };
            tickets.push(exec.submit(update));
        }

        flush_pending_commits();
        for ticket in tickets {
            assert_eq!(ticket.wait(), S_OK);
        }

        let reader = SaveContainer {
            name: String::from("slot_fifo"),
            slot_dir: slot_dir.clone(),
        };
        let blobs = load_container_blobs(&reader, None).unwrap();
        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs[0].1, b"save-rev-10");
        assert!(slot_dir.join("v10/manifest").is_file());

        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn submit_update_async_completes_on_save_worker_in_order_and_flushes_cleanly() {
        let scratch = unique_temp_dir("pegasus-save-async-xasync");
        fs::create_dir_all(&scratch).unwrap();
        let prov = SaveProvider::open(&scratch, Some("async_cfg")).unwrap();
        let mut container = null_mut();
        assert_eq!(
            create_container(null(), &prov, c"hero_slot".as_ptr(), &mut container),
            S_OK
        );

        let mut q = null();
        assert_eq!(xasync::XTaskQueueCreate(0, 0, &mut q), S_OK);

        let mut blocks: Vec<Box<AsyncBlock>> = Vec::new();
        for rev in 1u8..=6 {
            let mut update = null_mut();
            assert_eq!(
                create_update(null(), container, c"Hero".as_ptr(), &mut update),
                S_OK
            );
            let payload = [rev; 256];
            assert_eq!(
                submit_blob_write(
                    null(),
                    update,
                    c"progress".as_ptr(),
                    payload.as_ptr(),
                    payload.len()
                ),
                S_OK
            );
            let mut blk = Box::new(AsyncBlock {
                queue: q,
                context: null_mut(),
                callback: None,
                internal: [0; 4],
            });
            assert_eq!(submit_update_async(null(), update, &mut *blk), S_OK);
            // Closing update immediately after submit must remain 100% safe (Arc<[u8]> snapshot).
            close_update(null(), update);
            blocks.push(blk);
        }

        for blk in &mut blocks {
            assert_eq!(xasync::XAsyncGetStatus(&mut **blk, true), S_OK);
            assert_eq!(submit_update_result(null(), &mut **blk), S_OK);
        }
        flush_pending_commits();

        let slot = borrow_handle(container).unwrap();
        let blobs = load_container_blobs(slot, None).unwrap();
        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs[0].0, "progress");
        assert_eq!(blobs[0].1, vec![6u8; 256]);
        let (submitted, completed, flushes, _) = async_save_stats();
        assert!(submitted >= 6 && completed >= 6 && flushes >= 1);

        close_container(null(), container);
        xasync::XTaskQueueCloseHandle(q);
        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn failed_handle_delivery_frees_allocation_without_leak() {
        let guard = Arc::new(());
        assert_eq!(
            deliver_boxed(Arc::clone(&guard), |h| put(null_mut(), h)),
            E_INVALIDARG
        );
        assert_eq!(Arc::strong_count(&guard), 1);

        assert_eq!(
            deliver_boxed(Arc::clone(&guard), |h| {
                xasync::finished_with(null_mut(), TAG_INIT.ptr(), Ok(xasync::bytes(h)))
            }),
            E_INVALIDARG
        );
        assert_eq!(Arc::strong_count(&guard), 1);

        let mut out_ptr = null_mut();
        assert_eq!(
            deliver_boxed(Arc::clone(&guard), |h| put(&mut out_ptr, h)),
            S_OK
        );
        assert_eq!(Arc::strong_count(&guard), 2);
        free_handle(out_ptr);
        assert_eq!(Arc::strong_count(&guard), 1);
    }

    #[test]
    fn pending_update_validates_inputs_and_preserves_operation_order() {
        let provider = SaveProvider {
            root: PathBuf::new(),
        };
        let key = c"slot".as_ptr();
        assert_eq!(
            create_container(null(), &provider, c"a..b".as_ptr(), null_mut()),
            INVALID_CONTAINER_NAME
        );
        assert_eq!(
            create_container(null(), &provider, key, null_mut()),
            E_INVALIDARG
        );

        let mut container = null_mut();
        assert_eq!(
            create_container(null(), &provider, key, &mut container),
            S_OK
        );
        let mut update = null_mut();
        assert_eq!(create_update(null(), container, null(), &mut update), S_OK);
        close_container(null(), container);

        let mut byte = [7u8];
        assert_eq!(
            submit_blob_write(null(), update, key, null(), MAX_SINGLE_UPDATE_BYTES + 1),
            E_INVALIDARG
        );
        assert_eq!(
            submit_blob_write(
                null(),
                update,
                key,
                byte.as_ptr(),
                MAX_SINGLE_UPDATE_BYTES + 1
            ),
            UPDATE_TOO_BIG
        );
        assert_eq!(
            submit_blob_delete(null(), update, c"".as_ptr()),
            E_INVALIDARG
        );
        assert_eq!(
            submit_blob_write(null(), update, key, byte.as_ptr(), 1),
            S_OK
        );
        byte.fill(0);
        assert_eq!(byte[0], 0);
        assert_eq!(submit_blob_delete(null(), update, key), S_OK);
        assert_eq!(submit_blob_write(null(), update, key, null(), 0), S_OK);

        assert_eq!(
            borrow_handle(update).unwrap().ops,
            vec![
                (String::from("slot"), Some(Arc::<[u8]>::from([7]))),
                (String::from("slot"), None),
                (String::from("slot"), Some(Arc::<[u8]>::from([]))),
            ]
        );
        close_update(null(), update);
    }

    #[test]
    fn legacy_migration_enumeration_and_unaligned_blob_reads_match_contract() {
        extern "system" fn collect_one(info: *const ContainerInfo, ctx: *mut c_void) -> bool {
            // SAFETY: Callback receives live `ContainerInfo` and caller-owned output vector.
            unsafe {
                let rec = &*info;
                let out = &mut *ctx.cast::<Vec<(String, String, u32, u64, bool)>>();
                out.push((
                    text(rec.container_name).unwrap_or_default(),
                    text(rec.display_label).unwrap_or_default(),
                    rec.num_blobs,
                    rec.size_bytes,
                    rec.requires_sync,
                ));
            }
            false
        }

        let root = unique_temp_dir("pegasus-save-compat");
        fs::create_dir(&root).unwrap();
        let prov_a = SaveProvider::open(&root, None).unwrap();
        assert_eq!(
            prov_a.root,
            SaveProvider::open(&root, Some("")).unwrap().root
        );

        for name in ["Second", "First"] {
            let legacy = prov_a.root.join(name);
            fs::create_dir(&legacy).unwrap();
            fs::write(legacy.join(".display"), b"A\0B").unwrap();
            fs::write(legacy.join("x"), [4, 5]).unwrap();
            fs::write(legacy.join("%78"), [2]).unwrap();
        }
        let prov = SaveProvider::open(&root, None).unwrap();
        let first_slot = prov.container_handle("First");
        assert_eq!(fs::read(first_slot.slot_dir.join("v1/0")).unwrap(), [2]);
        assert_eq!(fs::read(first_slot.slot_dir.join("v1/1")).unwrap(), [4, 5]);

        let mut rows: Vec<(String, String, u32, u64, bool)> = Vec::new();
        let ctx = ptr::from_mut(&mut rows).cast();
        assert_eq!(
            enumerate_containers(null(), &prov, ctx, Some(collect_one)),
            S_OK
        );
        assert_eq!(
            get_container_info(null(), &prov, c"Second".as_ptr(), ctx, Some(collect_one)),
            S_OK
        );
        assert_eq!(
            rows,
            vec![
                (String::from("First"), String::from("AB"), 2, 3, false),
                (String::from("Second"), String::from("AB"), 2, 3, false),
            ]
        );

        // Verify exact sync + async unaligned blob buffer layout & relocation.
        let slot = prov.container_handle("Slot/A.bin");
        let v1_dir = slot.slot_dir.join("v1");
        fs::create_dir_all(&v1_dir).unwrap();
        fs::write(v1_dir.join(MANIFEST_FILENAME), RETAIL_MANIFEST_FIXTURE).unwrap();
        fs::write(v1_dir.join("0"), [0u8, 255]).unwrap();
        fs::write(v1_dir.join("1"), []).unwrap();

        let mut raw_buf = [0xa5u8; 56];
        let unaligned_ptr = raw_buf[1..].as_mut_ptr();
        let mut expected = [0u8; 54];
        for (field, rel) in [(0usize, 48usize), (16, 50), (24, 52), (40, 54)] {
            expected[field..field + 8]
                .copy_from_slice(&(unaligned_ptr as usize + rel).to_le_bytes());
        }
        expected[8] = 2;
        expected[48..].copy_from_slice(b"A\0\0\xffb\0");

        let mut count = 99u32;
        assert_eq!(
            read_blobs_sync(null(), &slot, null(), &mut count, 53, unaligned_ptr),
            BUFFER_TOO_SMALL
        );
        assert_eq!(count, 99);
        assert_eq!(raw_buf, [0xa5; 56]);
        assert_eq!(
            read_blobs_sync(null(), &slot, null(), &mut count, 54, unaligned_ptr),
            S_OK
        );
        assert_eq!(count, 2);
        assert_eq!(&raw_buf[1..55], &expected);

        raw_buf.fill(0xa5);
        count = 99;
        let mut block = AsyncBlock {
            queue: null(),
            context: null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(read_blobs_async(null(), &slot, null(), 0, &mut block), S_OK);
        assert_eq!(
            read_blobs_result(null(), &mut block, 53, unaligned_ptr, &mut count),
            BUFFER_TOO_SMALL
        );
        assert_eq!(count, 99);
        assert_eq!(
            read_blobs_result(null(), &mut block, 54, unaligned_ptr, &mut count),
            S_OK
        );
        assert_eq!(count, 2);
        assert_eq!(&raw_buf[1..55], &expected);
        assert_eq!([raw_buf[0], raw_buf[55]], [0xa5, 0xa5]);

        // Interrupted staging must leave v1 intact and clean v2.new on next read.
        let broken_stage = [
            ("A", BlobOrigin::Inline(b"partial")),
            ("b", BlobOrigin::ExistingFile(v1_dir.join("absent"))),
        ];
        assert!(commit_revision(&slot.slot_dir, 2, &slot.name, "", &broken_stage).is_err());
        assert!(slot.slot_dir.join("v2.new/0").is_file());
        assert_eq!(load_container_blobs(&slot, None).unwrap()[0].1, [0, 255]);
        assert!(!slot.slot_dir.join("v2.new").exists());

        // Ordered mutations + delete + corrupt sole revision preservation.
        let edit = PendingUpdate {
            name: slot.name.clone(),
            slot_dir: slot.slot_dir.clone(),
            display_override: None,
            ops: vec![
                (String::from("b"), Some(Arc::<[u8]>::from([8]))),
                (String::from("0"), Some(Arc::<[u8]>::from([1]))),
                (String::from("b"), None),
                (String::from("0"), Some(Arc::<[u8]>::from([9]))),
            ],
        };
        assert_eq!(edit.apply_commit(), S_OK);
        assert_eq!(
            load_container_blobs(&slot, None).unwrap(),
            vec![
                (String::from("0"), vec![9]),
                (String::from("A"), vec![0, 255]),
            ]
        );
        assert_eq!(
            load_container_blobs(&slot, Some(vec![String::from("b")])),
            Err(BLOB_NOT_FOUND)
        );
        assert_eq!(
            fs::read(slot.slot_dir.join("v2/manifest")).unwrap(),
            serialize_manifest(&slot.name, "Dé", &["0", "A"])
        );

        let sole_manifest = slot.slot_dir.join("v2/manifest");
        fs::write(&sole_manifest, b"bad").unwrap();
        assert_eq!(edit.apply_commit(), NO_ACCESS);
        assert_eq!(remove_container(&prov.root, &slot.name), NO_ACCESS);
        assert_eq!(fs::read(&sole_manifest).unwrap(), b"bad");

        fs::remove_dir_all(&root).unwrap();
    }
}
