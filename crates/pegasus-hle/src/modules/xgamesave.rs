//! XGameSave: the user's game saves, kept on the host under the title's
//! data directory, next to persistent local storage (`runtime::Title::
//! saves`), never in the cache. A provider is a folder per user and
//! service configuration, a container a folder in it.
//!
//! An update is all or nothing, as documented: each one writes a complete
//! new version of the container (`v<N>.new/`, unchanged blobs hard-linked
//! from the previous version), flushed to disk, and one directory rename
//! commits it (`v<N>`); the highest committed version is the container.
//! A crash leaves the old version or the new one, never a mix; leftovers
//! are removed on sight. Deleting a container renames it away first.
//!
//! Names are exact: a version's `manifest` holds the container's name, its
//! display name and the blob names (blob `i` is the file `i`), so case,
//! characters the host forbids, reserved device names and length never
//! reach a file name. A container's folder is its name made safe (and
//! shortened) plus a hash of the exact name, so names differing only in
//! case get different folders. Offline there is no cloud copy, so nothing
//! ever needs a sync.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_void};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

use super::xasync::{self, AsyncBlock, E_INVALIDARG};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};
use super::{storage, xuser};
use crate::runtime;

pub const PROVIDER: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
/// As the title (2026) asks for it; every slot it calls takes
/// the public API's arguments in the same order as under the provider's
/// own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

pub static OBJECT: Object = Object::new("game save", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

// The public API's error codes.
pub const INVALID_CONTAINER_NAME: HRESULT = 0x8083_0001_u32 as i32;
pub const NO_ACCESS: HRESULT = 0x8083_0002_u32 as i32;
pub const OUT_OF_LOCAL_STORAGE: HRESULT = 0x8083_0003_u32 as i32;
pub const UPDATE_TOO_BIG: HRESULT = 0x8083_0005_u32 as i32;
pub const QUOTA_EXCEEDED: HRESULT = 0x8083_0006_u32 as i32;
pub const BUFFER_TOO_SMALL: HRESULT = 0x8083_0007_u32 as i32;
pub const BLOB_NOT_FOUND: HRESULT = 0x8083_0008_u32 as i32;

/// Per user and title, as documented.
const QUOTA: u64 = 256 << 20;
/// What one update may write in all, as documented.
const MAX_UPDATE: usize = 16 << 20;
const MANIFEST: &str = "manifest";
/// Readable part of a container's folder name, at most.
const READABLE: usize = 100;

/// Every save operation, so none sees another's half-made version.
static SAVES: Mutex<()> = Mutex::new(());

fn saves_lock() -> std::sync::MutexGuard<'static, ()> {
    SAVES.lock().unwrap_or_else(|e| e.into_inner())
}

/// `name` as a file name: letters, digits, `-` and `_` stay, every other
/// byte becomes `%XX`. The result never contains a dot.
fn file_name(name: &str) -> String {
    name.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The name behind a file name from [`file_name`]; `None` for other files.
fn decode(file: &str) -> Option<String> {
    if file.contains('.') {
        return None;
    }
    let mut out = Vec::new();
    let mut bytes = file.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hex = [bytes.next()?, bytes.next()?];
            out.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

/// The container's folder: its name made safe, cut short, then `~` and a
/// hash of the exact name (64-bit FNV-1a, stable across builds).
fn container_dir(root: &Path, name: &str) -> PathBuf {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut readable = file_name(name);
    readable.truncate(READABLE); // ASCII only
    root.join(format!("{readable}~{hash:016x}"))
}

/// Documented: the path part (up to the last `/`) letters, digits, `_` and
/// `/`; the file part letters, digits, `_`, `.` and `-`, not empty, not
/// ending in `.`, no `..`; 256 characters at most.
fn valid_container(name: &str) -> bool {
    let (path, file) = name.rsplit_once('/').unwrap_or(("", name));
    name.len() <= 256
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with('.')
        && !file.contains("..")
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// A committed version of a container.
struct Version {
    dir: PathBuf,
    /// Highest observed revision index (including unreadable/incomplete newer slots so
    /// subsequent commits always advance strictly past any corrupted revision folder).
    highest: u64,
    name: String,
    display: String,
    /// Blob names; blob `i` is the file `i`.
    blobs: Vec<String>,
}

impl Version {
    fn blob(&self, i: usize) -> PathBuf {
        self.dir.join(i.to_string())
    }

    fn sizes(&self) -> Vec<(String, u64)> {
        let size = |i| std::fs::metadata(self.blob(i)).map_or(0, |m| m.len());
        let blobs = self.blobs.iter().enumerate();
        blobs.map(|(i, n)| (n.clone(), size(i))).collect()
    }
}

/// The manifest: length-prefixed strings (u32 LE): container name, display
/// name, then each blob name.
fn manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in [name, display].into_iter().chain(blobs.iter().copied()) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn parse_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

/// Parses a canonical committed save revision directory name (`v1`, `v2`, ...),
/// rejecting leading zeroes (`v09`) or non-decimal suffixes.
fn parse_revision_dir(dirname: &str) -> Option<u64> {
    let raw = dirname.strip_prefix('v')?;
    let bytes = raw.as_bytes();
    if bytes.is_empty() || bytes[0] == b'0' || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    raw.parse::<u64>().ok()
}

/// Validates a candidate committed revision directory `rev_dir` against the expected
/// container directory name and confirms every manifest blob file exists on disk.
fn load_verified_revision(
    container_root: &Path,
    rev_dir: PathBuf,
    highest_seen: u64,
) -> std::io::Result<Option<Version>> {
    let raw_manifest = match std::fs::read(rev_dir.join(MANIFEST)) {
        Ok(buf) => buf,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let Some(mut fields) = parse_manifest(&raw_manifest) else {
        return Ok(None);
    };
    let blob_names = fields.split_off(2);
    let mut header = fields.into_iter();
    let (Some(slot_name), Some(display_name)) = (header.next(), header.next()) else {
        return Ok(None);
    };
    let expected_dir = container_dir(Path::new(""), &slot_name);
    let matches_slot = match (container_root.file_name(), expected_dir.file_name()) {
        (Some(actual), Some(want)) => actual.eq_ignore_ascii_case(want),
        _ => false,
    };
    if !matches_slot {
        return Ok(None);
    }
    for idx in 0..blob_names.len() {
        let blob_path = rev_dir.join(idx.to_string());
        match std::fs::metadata(&blob_path) {
            Ok(meta) if meta.is_file() => {}
            Ok(_) => return Ok(None),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err),
        }
    }
    Ok(Some(Version {
        dir: rev_dir,
        highest: highest_seen,
        name: slot_name,
        display: display_name,
        blobs: blob_names,
    }))
}

/// Resolves the newest intact committed save revision inside `dir`.
///
/// Unfinished `vN.new` staging directories are cleaned up immediately. Committed
/// revisions are probed newest-first; incomplete or mismatched newer directories
/// reserve their revision numbers (`highest`) without discarding the last intact
/// revision. Older revisions are only pruned once a newer valid revision is confirmed.
fn current(dir: &Path) -> std::io::Result<Option<Version>> {
    let mut revisions: Vec<u64> = Vec::new();
    let mut highest_seen: u64 = 0;

    for entry_res in std::fs::read_dir(dir)? {
        let entry = entry_res?;
        let fname = entry.file_name();
        let label = fname.to_string_lossy();
        if let Some(rev) = parse_revision_dir(&label) {
            if rev > highest_seen {
                highest_seen = rev;
            }
            let ftype = entry.file_type()?;
            if ftype.is_dir() {
                revisions.push(rev);
            }
        } else if label
            .strip_suffix(".new")
            .and_then(parse_revision_dir)
            .is_some()
        {
            let stale_dir = entry.path();
            let _ = std::fs::remove_dir_all(stale_dir);
        }
    }

    revisions.sort_unstable_by(|lhs, rhs| rhs.cmp(lhs));
    for (idx, &rev) in revisions.iter().enumerate() {
        let rev_dir = dir.join(format!("v{rev}"));
        if let Some(verified) = load_verified_revision(dir, rev_dir, highest_seen)? {
            for &superseded in &revisions[idx + 1..] {
                let _ = std::fs::remove_dir_all(dir.join(format!("v{superseded}")));
            }
            return Ok(Some(verified));
        }
    }

    if highest_seen == 0 {
        Ok(None)
    } else {
        Err(std::io::Error::other(
            "save container contains no intact committed revision",
        ))
    }
}

/// The version of container `name` in `dir`; none for a missing container
/// or another name that hashes alike.
fn current_named(dir: &Path, name: &str) -> std::io::Result<Option<Version>> {
    match current(dir) {
        Ok(v) => Ok(v.filter(|v| v.name == name)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// A blob of a new version: new data, or the previous version's file.
enum Source<'a> {
    Data(&'a [u8]),
    Kept(PathBuf),
}

/// Bounded retry budget for transient Windows sharing/access-denied errors
/// (e.g. AV real-time scanners or Search Indexer holding a brief handle on a
/// newly written save directory).
const COMMIT_FS_MAX_RETRIES: usize = 8;
const COMMIT_FS_BASE_BACKOFF_MS: u64 = 5;
const COMMIT_FS_MAX_BACKOFF_MS: u64 = 80;
const WIN_ERROR_ACCESS_DENIED: i32 = 5;
const WIN_ERROR_SHARING_VIOLATION: i32 = 32;
const WIN_ERROR_LOCK_VIOLATION: i32 = 33;

/// Returns `true` when `err` indicates a transient Windows file/directory lock
/// or access-denied contention that may clear after a brief backoff.
fn is_transient_fs_lock(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(
            err.raw_os_error(),
            Some(WIN_ERROR_ACCESS_DENIED | WIN_ERROR_SHARING_VIOLATION | WIN_ERROR_LOCK_VIOLATION)
        )
}

/// Short capped exponential backoff: `5, 10, 20, 40, 80, 80, 80, 80` ms.
fn commit_retry_backoff(retry_index: usize) -> Duration {
    let shift = retry_index.min(4) as u32;
    let ms = (COMMIT_FS_BASE_BACKOFF_MS << shift).min(COMMIT_FS_MAX_BACKOFF_MS);
    Duration::from_millis(ms)
}

/// Runs a filesystem operation with bounded backoff retries on transient
/// Windows sharing/access-denied errors, naming `op` (`remove_dir_all` /
/// `rename`) in warning diagnostics.
fn retry_transient_fs_with_sleep<F, S>(
    op: &'static str,
    path: &Path,
    mut action: F,
    mut sleep: S,
) -> std::io::Result<()>
where
    F: FnMut() -> std::io::Result<()>,
    S: FnMut(Duration),
{
    let mut attempt = 0usize;
    loop {
        match action() {
            Ok(()) => return Ok(()),
            Err(err) if is_transient_fs_lock(&err) && attempt < COMMIT_FS_MAX_RETRIES => {
                let delay = commit_retry_backoff(attempt);
                attempt += 1;
                tracing::warn!(
                    op,
                    path = %path.display(),
                    attempt,
                    max_retries = COMMIT_FS_MAX_RETRIES,
                    backoff_ms = delay.as_millis() as u64,
                    os_error = err.raw_os_error(),
                    error = %err,
                    "xgamesave transient filesystem lock during {op}; retrying"
                );
                sleep(delay);
            }
            Err(err) => {
                if attempt > 0 {
                    tracing::warn!(
                        op,
                        path = %path.display(),
                        attempts = attempt + 1,
                        os_error = err.raw_os_error(),
                        error = %err,
                        "xgamesave {op} still failed after retries"
                    );
                }
                return Err(err);
            }
        }
    }
}

fn retry_transient_fs<F>(op: &'static str, path: &Path, action: F) -> std::io::Result<()>
where
    F: FnMut() -> std::io::Result<()>,
{
    retry_transient_fs_with_sleep(op, path, action, std::thread::sleep)
}

/// Writes version `number` of the container in `dir` and commits it.
fn commit(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, Source<'_>)],
) -> std::io::Result<()> {
    let staged = dir.join(format!("v{number}.new"));
    if staged.exists() {
        retry_transient_fs(
            "remove_dir_all",
            &staged,
            || match std::fs::remove_dir_all(&staged) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                other => other,
            },
        )?;
    }
    std::fs::create_dir_all(&staged)?;
    let write = |path: PathBuf, data: &[u8]| -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(data)?;
        file.sync_all()
    };
    for (i, (_, source)) in blobs.iter().enumerate() {
        let path = staged.join(i.to_string());
        match source {
            Source::Data(data) => write(path, data)?,
            // Files are never changed in place, so sharing one is safe.
            Source::Kept(from) => {
                std::fs::hard_link(from, &path).or_else(|_| std::fs::copy(from, &path).map(drop))?
            }
        }
    }
    let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
    write(staged.join(MANIFEST), &manifest(name, display, &names))?;
    let target = dir.join(format!("v{number}"));
    retry_transient_fs("rename", &target, || std::fs::rename(&staged, &target))?;
    Ok(())
}

/// The containers under a provider's root, by exact name; containers in
/// the old one-file-per-blob layout are converted first.
fn containers(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        let file = entry.file_name().to_string_lossy().into_owned();
        if !path.is_dir() {
            continue;
        }
        if file.ends_with(".gone") {
            let _ = std::fs::remove_dir_all(&path);
        } else if file.contains('~') {
            if let Ok(Some(v)) = current(&path) {
                out.push((v.name, path));
            }
        } else if let Some(name) = decode(&file)
            && let Some(dir) = migrate(root, &name, &path)
        {
            out.push((name, dir));
        }
    }
    out.sort();
    out
}

/// Moves a container of the old layout (blob files named by encoded name,
/// a `.display` file) into a committed version, then removes it.
fn migrate(root: &Path, name: &str, old: &Path) -> Option<PathBuf> {
    let dir = container_dir(root, name);
    let done = current_named(&dir, name).ok()?.is_some(); // a crash after the commit
    if !done {
        let display = std::fs::read_to_string(old.join(".display")).unwrap_or_default();
        let mut blobs: Vec<(String, Vec<u8>)> = std::fs::read_dir(old)
            .ok()?
            .flatten()
            .filter_map(|e| {
                let blob = decode(e.file_name().to_str()?)?;
                Some((blob, std::fs::read(e.path()).ok()?))
            })
            .collect();
        blobs.sort();
        let sources: Vec<_> = blobs
            .iter()
            .map(|(n, d)| (n.as_str(), Source::Data(d)))
            .collect();
        commit(&dir, 1, name, &display, &sources).ok()?;
    }
    std::fs::remove_dir_all(old).ok()?;
    tracing::debug!(
        container = name,
        "xgamesave migrated legacy container to versioned directory"
    );
    Some(dir)
}

fn used_bytes(root: &Path) -> u64 {
    containers(root)
        .iter()
        .filter_map(|(name, dir)| current_named(dir, name).ok().flatten())
        .map(|v| v.sizes().iter().map(|(_, size)| size).sum::<u64>())
        .sum()
}

struct Provider {
    root: PathBuf,
}
struct Container {
    name: String,
    dir: PathBuf,
}
#[derive(Clone)]
struct Update {
    name: String,
    dir: PathBuf,
    display: Option<String>,
    /// Blob writes (`Some`) and deletions (`None`), in order.
    changes: Vec<(String, Option<Vec<u8>>)>,
}

/// Maximum queued background save-commit updates before backpressure stalls the caller.
const MAX_PENDING_COMMITS: usize = 16;

struct CommitReceipt {
    done: Mutex<Option<HRESULT>>,
    cv: Condvar,
}

impl CommitReceipt {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            done: Mutex::new(None),
            cv: Condvar::new(),
        })
    }

    fn finish(&self, hr: HRESULT) {
        let mut guard = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(hr);
        self.cv.notify_all();
    }

    fn wait(&self) -> HRESULT {
        let mut guard = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.unwrap_or(NO_ACCESS)
    }
}

struct CommitJob {
    update: Update,
    receipt: Arc<CommitReceipt>,
}

struct CommitQueueState {
    pending: VecDeque<CommitJob>,
    in_flight: usize,
}

struct AsyncCommitWorker {
    state: Mutex<CommitQueueState>,
    work_cv: Condvar,
    space_cv: Condvar,
    drain_cv: Condvar,
}

impl AsyncCommitWorker {
    fn start() -> &'static Arc<Self> {
        static WORKER: LazyLock<Arc<AsyncCommitWorker>> = LazyLock::new(|| {
            let shared = Arc::new(AsyncCommitWorker {
                state: Mutex::new(CommitQueueState {
                    pending: VecDeque::new(),
                    in_flight: 0,
                }),
                work_cv: Condvar::new(),
                space_cv: Condvar::new(),
                drain_cv: Condvar::new(),
            });
            let bg = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name("pegasus-save-io".into())
                .spawn(move || bg.run_loop());
            shared
        });
        &WORKER
    }

    fn run_loop(&self) {
        loop {
            let job = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                while st.pending.is_empty() {
                    st = self.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
                let next = st.pending.pop_front();
                if next.is_some() {
                    st.in_flight += 1;
                    self.space_cv.notify_one();
                }
                next
            };
            let Some(job) = job else { continue };
            let hr = job.update.submit();
            job.receipt.finish(hr);
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.in_flight = st.in_flight.saturating_sub(1);
            if st.pending.is_empty() && st.in_flight == 0 {
                self.drain_cv.notify_all();
            }
        }
    }

    fn enqueue(&self, update: Update) -> Arc<CommitReceipt> {
        let receipt = CommitReceipt::new();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.pending.len() >= MAX_PENDING_COMMITS {
            st = self.space_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.pending.push_back(CommitJob {
            update,
            receipt: Arc::clone(&receipt),
        });
        self.work_cv.notify_one();
        receipt
    }

    fn flush(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !st.pending.is_empty() || st.in_flight > 0 {
            st = self.drain_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Blocks until all queued asynchronous `XGameSave` commits have flushed to disk.
///
/// Called automatically before reads/enumerates/deletes and on clean process shutdown
/// so saves are never observed stale, lost, or partially written.
pub fn flush_pending_commits() {
    AsyncCommitWorker::start().flush();
}

/// A handle we gave out.
fn get<'a, T>(handle: *const T) -> Option<&'a T> {
    // SAFETY: handles are boxes we created and the title has not closed.
    unsafe { handle.as_ref() }
}
fn give<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}
fn take<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: as in `get`; closing ends the handle.
        drop(unsafe { Box::from_raw(handle) });
    }
}

impl Provider {
    /// The provider for the only user and `config` (the service
    /// configuration id), under `saves`. An empty id names no
    /// configuration, like none: as a folder name it would be the user's
    /// folder itself, where the other configurations' folders are.
    fn open(saves: &Path, config: Option<&str>) -> Result<Provider, HRESULT> {
        let config = config.filter(|c| !c.is_empty()).unwrap_or("default");
        let root = saves
            .join(format!("{:016X}", xuser::XUID))
            .join(file_name(config));
        std::fs::create_dir_all(&root).map_err(|_| NO_ACCESS)?;
        let _saves = saves_lock();
        containers(&root); // converts old containers now
        Ok(Provider { root })
    }

    fn remaining(&self) -> u64 {
        let _saves = saves_lock();
        remaining(&self.root)
    }

    fn container(&self, name: &str) -> Container {
        Container {
            name: name.to_owned(),
            dir: container_dir(&self.root, name),
        }
    }
}

/// Quota left under a provider's root, or less if the host disk is fuller.
fn remaining(root: &Path) -> u64 {
    QUOTA
        .saturating_sub(used_bytes(root))
        .min(storage::disk_free(root))
}

/// Why an update writing `written` bytes, `replaced` of them over blobs it
/// replaces, does not fit: past the per-user quota (`used` bytes kept), or
/// past the host disk's `free` bytes, which is not the user's quota (the
/// new version is written before the old one goes, so nothing it replaces
/// counts there).
fn no_room(written: u64, replaced: u64, used: u64, free: u64) -> Option<HRESULT> {
    if written > QUOTA.saturating_sub(used) + replaced {
        Some(QUOTA_EXCEEDED)
    } else if written > free {
        Some(OUT_OF_LOCAL_STORAGE)
    } else {
        None
    }
}

fn io_error(dir: &Path, e: &std::io::Error) -> HRESULT {
    tracing::warn!(path = %dir.display(), error = %e, "xgamesave I/O failure");
    if e.kind() == std::io::ErrorKind::StorageFull {
        OUT_OF_LOCAL_STORAGE
    } else {
        NO_ACCESS
    }
}

impl Update {
    /// Applies the update as one new version of the container.
    fn submit(&self) -> HRESULT {
        let _saves = saves_lock();
        let current = match current(&self.dir) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return io_error(&self.dir, &e),
        };
        if current.as_ref().is_some_and(|v| v.name != self.name) {
            // Another container's name hashes alike: never mix the two.
            return NO_ACCESS;
        }
        // The blobs after the update: name → new data or the kept file.
        let mut blobs: Vec<(&str, Source<'_>)> = current
            .iter()
            .flat_map(|v| {
                let kept = v.blobs.iter().enumerate();
                kept.map(|(i, n)| (n.as_str(), Source::Kept(v.blob(i))))
            })
            .collect();
        for (name, data) in &self.changes {
            blobs.retain(|(n, _)| n != name);
            if let Some(data) = data {
                blobs.push((name, Source::Data(data)));
            }
        }
        blobs.sort_by(|a, b| a.0.cmp(b.0));
        let written: usize = blobs
            .iter()
            .map(|(_, s)| match s {
                Source::Data(d) => d.len(),
                Source::Kept(_) => 0,
            })
            .sum();
        if written > MAX_UPDATE {
            return UPDATE_TOO_BIG;
        }
        let replaced: u64 = current.as_ref().map_or(0, |v| {
            let sizes = v.sizes();
            let changed = sizes
                .iter()
                .filter(|(n, _)| self.changes.iter().any(|(c, _)| c == n));
            changed.map(|(_, size)| size).sum()
        });
        let root = self.dir.parent().unwrap_or(&self.dir);
        let free = storage::disk_free(root);
        if let Some(hr) = no_room(written as u64, replaced, used_bytes(root), free) {
            return hr;
        }
        let display = self.display.as_deref();
        let display = display.or(current.as_ref().map(|v| v.display.as_str()));
        let next_rev = match current.as_ref() {
            Some(ver) => match ver.highest.checked_add(1) {
                Some(rev) => rev,
                None => return NO_ACCESS,
            },
            None => 1,
        };
        if let Err(e) = commit(
            &self.dir,
            next_rev,
            &self.name,
            display.unwrap_or(""),
            &blobs,
        ) {
            return io_error(&self.dir, &e);
        }
        // The old version is garbage now; a crash here leaves it for later.
        if let Some(old) = &current {
            let _ = std::fs::remove_dir_all(&old.dir);
        }
        S_OK
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    #[test]
    fn corrupted_newer_revisions_preserve_last_intact_save() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_micros();
        let scratch = std::env::temp_dir().join(format!(
            "pegasus-xgamesave-recovery-{}-{stamp}",
            std::process::id()
        ));
        let slot_dir = container_dir(&scratch, "slot_alpha");

        // Revision 1: intact baseline save.
        commit(
            &slot_dir,
            1,
            "slot_alpha",
            "Alpha",
            &[("state", Source::Data(b"intact_v1"))],
        )
        .expect("commit v1");

        // Revision 2: truncated manifest.
        std::fs::create_dir(slot_dir.join("v2")).unwrap();
        std::fs::write(slot_dir.join("v2/manifest"), b"bad").unwrap();

        // Revision 3: manifest references missing blob 0.
        std::fs::create_dir(slot_dir.join("v3")).unwrap();
        std::fs::write(
            slot_dir.join("v3/manifest"),
            manifest("slot_alpha", "Alpha", &["absent_blob"]),
        )
        .unwrap();

        // Revision 4: valid manifest, but belongs to a different slot hash.
        commit(
            &slot_dir,
            4,
            "slot_other",
            "Other",
            &[("state", Source::Data(b"wrong_owner"))],
        )
        .expect("commit mismatched v4");

        // Non-canonical leading-zero folder must be ignored (not pruned or counted).
        std::fs::create_dir(slot_dir.join("v09")).unwrap();

        let reader = Container {
            dir: slot_dir.clone(),
            name: String::from("slot_alpha"),
        };
        let loaded = read(&reader, None).expect("fallback to v1");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].1, b"intact_v1");

        let writer = Update {
            dir: slot_dir.clone(),
            name: String::from("slot_alpha"),
            display: None,
            changes: vec![(String::from("state"), Some(b"intact_v5".to_vec()))],
        };
        assert_eq!(writer.submit(), S_OK);
        assert!(slot_dir.join("v5/manifest").is_file());
        assert_eq!(read(&reader, None).unwrap()[0].1, b"intact_v5");
        assert!(slot_dir.join("v09").is_dir());

        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn transient_fs_retry_recovers_from_sharing_and_permission_errors() {
        let path = Path::new("v1");
        let mut attempts = 0usize;
        let mut delays = Vec::new();
        let transient_errors = [
            std::io::Error::new(std::io::ErrorKind::PermissionDenied, "av scan"),
            std::io::Error::from_raw_os_error(WIN_ERROR_SHARING_VIOLATION),
            std::io::Error::from_raw_os_error(WIN_ERROR_LOCK_VIOLATION),
            std::io::Error::from_raw_os_error(WIN_ERROR_ACCESS_DENIED),
        ];

        let res = retry_transient_fs_with_sleep(
            "rename",
            path,
            || {
                let idx = attempts;
                attempts += 1;
                if let Some(err) = transient_errors.get(idx) {
                    Err(match err.raw_os_error() {
                        Some(code) => std::io::Error::from_raw_os_error(code),
                        None => std::io::Error::new(err.kind(), "transient"),
                    })
                } else {
                    Ok(())
                }
            },
            |d| delays.push(d.as_millis() as u64),
        );

        assert!(res.is_ok());
        assert_eq!(attempts, 5);
        assert_eq!(delays, vec![5, 10, 20, 40]);
    }

    #[test]
    fn transient_fs_retry_stops_at_cap_and_skips_non_transient_errors() {
        let path = Path::new("v2.new");
        let mut attempts = 0usize;
        let mut delays = Vec::new();
        let err = retry_transient_fs_with_sleep(
            "remove_dir_all",
            path,
            || {
                attempts += 1;
                Err(std::io::Error::from_raw_os_error(
                    WIN_ERROR_SHARING_VIOLATION,
                ))
            },
            |d| delays.push(d.as_millis() as u64),
        )
        .expect_err("persistent sharing violation must return error after retry cap");

        assert_eq!(err.raw_os_error(), Some(WIN_ERROR_SHARING_VIOLATION));
        assert_eq!(attempts, COMMIT_FS_MAX_RETRIES + 1);
        assert_eq!(delays, vec![5, 10, 20, 40, 80, 80, 80, 80]);

        // Non-transient errors must fail immediately without sleeping.
        let mut fast_attempts = 0usize;
        let mut fast_delays = Vec::new();
        let non_transient = retry_transient_fs_with_sleep(
            "rename",
            path,
            || {
                fast_attempts += 1;
                Err(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "disk full",
                ))
            },
            |d| fast_delays.push(d),
        )
        .expect_err("storage full must not be retried");

        assert_eq!(non_transient.kind(), std::io::ErrorKind::StorageFull);
        assert_eq!(fast_attempts, 1);
        assert!(fast_delays.is_empty());
    }

    #[test]
    fn async_commit_worker_preserves_fifo_order_and_flush_barrier() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_micros();
        let scratch = std::env::temp_dir().join(format!(
            "pegasus-xgamesave-async-{}-{stamp}",
            std::process::id()
        ));
        let slot_dir = container_dir(&scratch, "slot_fifo");
        let worker = AsyncCommitWorker::start();

        let mut receipts = Vec::new();
        for rev in 1u32..=10 {
            let payload = format!("save-rev-{rev}").into_bytes();
            let update = Update {
                name: String::from("slot_fifo"),
                dir: slot_dir.clone(),
                display: Some(format!("Rev {rev}")),
                changes: vec![(String::from("state"), Some(payload))],
            };
            receipts.push(worker.enqueue(update));
        }

        // Strict flush barrier guarantees all 10 queued revisions hit disk in exact FIFO order.
        flush_pending_commits();
        for r in receipts {
            assert_eq!(r.wait(), S_OK);
        }

        let reader = Container {
            dir: slot_dir.clone(),
            name: String::from("slot_fifo"),
        };
        let loaded = read(&reader, None).expect("final FIFO save revision readable");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].1, b"save-rev-10");
        assert!(slot_dir.join("v10/manifest").is_file());

        let _ = std::fs::remove_dir_all(&scratch);
    }
}

/// Deletes a container: renamed away (one step), then removed.
fn delete(root: &Path, name: &str) -> HRESULT {
    let _saves = saves_lock();
    let dir = container_dir(root, name);
    match current_named(&dir, name) {
        Ok(Some(_)) => {}
        Ok(None) => return S_OK,
        Err(e) => return io_error(&dir, &e),
    }
    let gone = dir.with_extension("gone");
    let _ = std::fs::remove_dir_all(&gone);
    if let Err(e) = retry_transient_fs("rename", &dir, || std::fs::rename(&dir, &gone)) {
        return io_error(&dir, &e);
    }
    let _ = std::fs::remove_dir_all(&gone);
    S_OK
}

/// Reads the named blobs (all of them for `None`) of a container.
fn read(c: &Container, names: Option<Vec<String>>) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
    let _saves = saves_lock();
    let version = current_named(&c.dir, &c.name)
        .map_err(|e| io_error(&c.dir, &e))?
        .ok_or(BLOB_NOT_FOUND)?;
    let names = names.unwrap_or_else(|| version.blobs.clone());
    names
        .into_iter()
        .map(|name| {
            let i = version
                .blobs
                .iter()
                .position(|b| *b == name)
                .ok_or(BLOB_NOT_FOUND)?;
            let data = std::fs::read(version.blob(i)).map_err(|e| io_error(&c.dir, &e))?;
            Ok((name, data))
        })
        .collect()
}

/// One blob as the public API lays it out: name, size, data.
const BLOB: usize = 24;

/// Blobs laid out as the title reads them: the blob array, then each name
/// (NUL-terminated) and its data, with pointers `base` plus offset.
fn layout(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let mut out = vec![0u8; blobs.len() * BLOB];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let entry = &mut out[i * BLOB..(i + 1) * BLOB];
        entry[..8].copy_from_slice(&name_at.to_le_bytes());
        entry[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        entry[16..].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

/// The names a title passes (`count` strings, or all blobs if null).
fn names(names: *const *const c_char, count: u32) -> Option<Vec<String>> {
    if names.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` strings.
    let names = unsafe { std::slice::from_raw_parts(names, count as usize) };
    Some(names.iter().map(|&n| text(n).unwrap_or_default()).collect())
}

type This = *const Object;
type ContainerCallback = extern "system" fn(*const ContainerInfo, *mut c_void) -> bool;
type BlobCallback = extern "system" fn(*const BlobInfo, *mut c_void) -> bool;

#[repr(C)]
pub struct ContainerInfo {
    pub name: *const c_char,
    pub display_name: *const c_char,
    pub blob_count: u32,
    pub total_size: u64,
    pub last_modified: i64,
    pub needs_sync: bool,
}

#[repr(C)]
pub struct BlobInfo {
    pub name: *const c_char,
    pub size: u32,
}

/// Calls `callback` with the information of each container that passes
/// `keep` until it returns false; never under our lock (it may call us).
fn report(
    root: &Path,
    keep: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerCallback,
) {
    let infos: Vec<(CString, CString, u32, u64, i64)> = {
        let _saves = saves_lock();
        containers(root)
            .into_iter()
            .filter(|(name, _)| keep(name))
            .filter_map(|(name, dir)| current_named(&dir, &name).ok().flatten())
            .map(|v| {
                let modified = std::fs::metadata(v.dir.join(MANIFEST))
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_secs() as i64);
                let size = v.sizes().iter().map(|(_, s)| s).sum();
                let count = v.blobs.len() as u32;
                (cstring(&v.name), cstring(&v.display), count, size, modified)
            })
            .collect()
    };
    for (name, display, blob_count, total_size, last_modified) in &infos {
        let info = ContainerInfo {
            name: name.as_ptr(),
            display_name: display.as_ptr(),
            blob_count: *blob_count,
            total_size: *total_size,
            last_modified: *last_modified,
            needs_sync: false,
        };
        if !callback(&info, context) {
            break;
        }
    }
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

static INIT: u8 = 0;
static QUOTA_CALL: u8 = 0;
static DELETE: u8 = 0;
static READ: u8 = 0;
static SUBMIT: u8 = 0;

extern "system" fn initialize_async(
    _: This,
    _user: *const c_void,
    config: *const c_char,
    _sync_on_demand: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    let saves = runtime::title().saves();
    let result = if saves.parent().is_none_or(|p| p.as_os_str().is_empty()) {
        Err(NO_ACCESS)
    } else {
        Provider::open(&saves, text(config).as_deref()).map(|p| xasync::bytes(give(p)))
    };
    xasync::finished_with(block, (&raw const INIT).cast(), result)
}
extern "system" fn initialize_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *mut Provider,
) -> HRESULT {
    xasync::result(block, (&raw const INIT).cast(), out)
}
extern "system" fn close_provider(_: This, provider: *mut Provider) {
    take(provider);
}

extern "system" fn quota_async(
    _: This,
    provider: *const Provider,
    block: *mut AsyncBlock,
) -> HRESULT {
    flush_pending_commits();
    let result = get(provider)
        .ok_or(E_INVALIDARG)
        .map(|p| xasync::bytes(p.remaining() as i64));
    xasync::finished_with(block, (&raw const QUOTA_CALL).cast(), result)
}
extern "system" fn quota_result(_: This, block: *mut AsyncBlock, out: *mut i64) -> HRESULT {
    xasync::result(block, (&raw const QUOTA_CALL).cast(), out)
}

extern "system" fn delete_async(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    flush_pending_commits();
    let hr = match (get(provider), text(name)) {
        (Some(p), Some(name)) if valid_container(&name) => delete(&p.root, &name),
        (Some(_), Some(_)) => INVALID_CONTAINER_NAME,
        _ => E_INVALIDARG,
    };
    xasync::finished(block, (&raw const DELETE).cast(), hr)
}
extern "system" fn delete_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const DELETE).cast(), 0, none, none.cast())
}

/// Reports the container if it exists; a missing one is no error, the
/// callback just does not run.
extern "system" fn container_info(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    flush_pending_commits();
    let (Some(p), Some(name), Some(callback)) = (get(provider), text(name), callback) else {
        return E_INVALIDARG;
    };
    if !valid_container(&name) {
        return INVALID_CONTAINER_NAME;
    }
    report(&p.root, |n| n == name, context, callback);
    S_OK
}

extern "system" fn enumerate_containers(
    _: This,
    provider: *const Provider,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    flush_pending_commits();
    let (Some(p), Some(callback)) = (get(provider), callback) else {
        return E_INVALIDARG;
    };
    report(&p.root, |_| true, context, callback);
    S_OK
}

/// The container exists once an update to it is submitted.
extern "system" fn create_container(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    out: *mut *mut Container,
) -> HRESULT {
    let (Some(p), Some(name)) = (get(provider), text(name)) else {
        return E_INVALIDARG;
    };
    if !valid_container(&name) {
        return INVALID_CONTAINER_NAME;
    }
    put(out, give(p.container(&name)))
}
extern "system" fn close_container(_: This, container: *mut Container) {
    take(container);
}

extern "system" fn enumerate_blobs(
    _: This,
    container: *const Container,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    flush_pending_commits();
    let (Some(c), Some(callback)) = (get(container), callback) else {
        return E_INVALIDARG;
    };
    let prefix = text(prefix).unwrap_or_default();
    let blobs = {
        let _saves = saves_lock();
        let version = current_named(&c.dir, &c.name).ok().flatten();
        version.map(|v| v.sizes()).unwrap_or_default()
    };
    for (name, size) in blobs.into_iter().filter(|(n, _)| n.starts_with(&prefix)) {
        let name = cstring(&name);
        let info = BlobInfo {
            name: name.as_ptr(),
            size: size as u32,
        };
        if !callback(&info, context) {
            break;
        }
    }
    S_OK
}

extern "system" fn read_blobs(
    _: This,
    container: *const Container,
    blob_names: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut u8,
) -> HRESULT {
    flush_pending_commits();
    let Some(c) = get(container) else {
        return E_INVALIDARG;
    };
    // SAFETY: the title passes its count.
    let wanted = unsafe { count.as_ref() }.copied().unwrap_or(0);
    let blobs = match read(c, names(blob_names, wanted)) {
        Ok(blobs) => blobs,
        Err(hr) => return hr,
    };
    let bytes = layout(&blobs, out as usize);
    if out.is_null() || size < bytes.len() {
        return BUFFER_TOO_SMALL;
    }
    // SAFETY: the buffer holds `size` bytes, checked above.
    unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    put(count, blobs.len() as u32)
}

/// Read at once; the result holds the layout with pointers relative to the
/// title's buffer, fixed up when the title takes it.
extern "system" fn read_async(
    _: This,
    container: *const Container,
    blob_names: *const *const c_char,
    count: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    flush_pending_commits();
    let result = match get(container) {
        Some(c) => read(c, names(blob_names, count)).map(|blobs| layout(&blobs, 0)),
        None => Err(E_INVALIDARG),
    };
    xasync::finished_with(block, (&raw const READ).cast(), result)
}
extern "system" fn read_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    out: *mut u8,
    count: *mut u32,
) -> HRESULT {
    let mut used = 0;
    let hr = xasync::XAsyncGetResult(block, (&raw const READ).cast(), size, out.cast(), &mut used);
    // The documented error for a small buffer; the result stays for a
    // retry with a larger one.
    if hr == xasync::E_NOT_SUFFICIENT_BUFFER {
        return BUFFER_TOO_SMALL;
    }
    if hr < 0 {
        return hr;
    }
    // The first name follows the blob array, so its offset gives the count.
    let blobs = if used == 0 {
        0
    } else {
        // SAFETY: the result holds at least one blob entry.
        unsafe { out.cast::<usize>().read_unaligned() / BLOB }
    };
    for i in 0..blobs {
        for field in [0, 16] {
            // SAFETY: within the blob array just written.
            unsafe {
                let p = out.add(i * BLOB + field).cast::<usize>();
                p.write_unaligned(p.read_unaligned() + out as usize);
            }
        }
    }
    put(count, blobs as u32)
}

extern "system" fn create_update(
    _: This,
    container: *const Container,
    display: *const c_char,
    out: *mut *mut Update,
) -> HRESULT {
    let Some(c) = get(container) else {
        return E_INVALIDARG;
    };
    put(
        out,
        give(Update {
            name: c.name.clone(),
            dir: c.dir.clone(),
            display: text(display),
            changes: Vec::new(),
        }),
    )
}
extern "system" fn close_update(_: This, update: *mut Update) {
    take(update);
}

extern "system" fn write_blob(
    _: This,
    update: *mut Update,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> HRESULT {
    // SAFETY: a handle we gave out; the title does not use it concurrently.
    let (Some(update), Some(name)) = (unsafe { update.as_mut() }, text(name)) else {
        return E_INVALIDARG;
    };
    if name.is_empty() || (data.is_null() && size > 0) {
        return E_INVALIDARG;
    }
    if size > MAX_UPDATE {
        return UPDATE_TOO_BIG;
    }
    let data = if size == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `size` bytes.
        unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
    };
    update.changes.push((name, Some(data)));
    S_OK
}

extern "system" fn delete_blob(_: This, update: *mut Update, name: *const c_char) -> HRESULT {
    // SAFETY: as in `write_blob`.
    match (unsafe { update.as_mut() }, text(name)) {
        (Some(update), Some(name)) if !name.is_empty() => {
            update.changes.push((name, None));
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

extern "system" fn submit_async(_: This, update: *const Update, block: *mut AsyncBlock) -> HRESULT {
    let Some(snapshot) = get(update).cloned() else {
        return xasync::finished(block, (&raw const SUBMIT).cast(), E_INVALIDARG);
    };
    let receipt = AsyncCommitWorker::start().enqueue(snapshot);
    xasync::pending_with(block, (&raw const SUBMIT).cast(), move || {
        let hr = receipt.wait();
        if hr >= 0 { Ok(Vec::new()) } else { Err(hr) }
    })
}
extern "system" fn submit_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const SUBMIT).cast(), 0, none, none.cast())
}

static VTABLE: Methods<30> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),         // 0x18 initialize (blocking)
    initialize_async as *const (),     // 0x20
    initialize_result as *const (),    // 0x28
    close_provider as *const (),       // 0x30
    missing::<7> as *const (),         // 0x38 remaining quota (blocking)
    quota_async as *const (),          // 0x40
    quota_result as *const (),         // 0x48
    missing::<10> as *const (),        // 0x50 delete (blocking)
    delete_async as *const (),         // 0x58
    delete_result as *const (),        // 0x60
    container_info as *const (),       // 0x68
    enumerate_containers as *const (), // 0x70
    missing::<15> as *const (),        // 0x78 by name prefix
    create_container as *const (),     // 0x80
    close_container as *const (),      // 0x88
    missing::<18> as *const (),        // 0x90 all blob info
    enumerate_blobs as *const (),      // 0x98 by name prefix
    read_blobs as *const (),           // 0xa0
    read_async as *const (),           // 0xa8
    read_result as *const (),          // 0xb0
    create_update as *const (),        // 0xb8
    close_update as *const (),         // 0xc0
    write_blob as *const (),           // 0xc8
    delete_blob as *const (),          // 0xd0
    missing::<27> as *const (),        // 0xd8 submit (blocking)
    submit_async as *const (),         // 0xe0
    submit_result as *const (),        // 0xe8
]);
