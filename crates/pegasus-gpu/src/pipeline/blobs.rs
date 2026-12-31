//! Per-pipeline on-disk D3D12 cached PSO blob storage (`blobs/<xx>/<30-hex>`).
//!
//! Each compiled `ID3D12PipelineState` exports its driver binary via `GetCachedBlob()`
//! and persists it independently with an atomic temp-file rename and a 32-byte integrity
//! header (`VICBLOB1` magic + 64-bit payload length + 128-bit BLAKE3 digest).
//!
//! Storing one file per pipeline avoids multi-gigabyte monolithic `ID3D12PipelineLibrary`
//! rewrites, survives abrupt termination without losing already-compiled PSOs, and isolates
//! Wine/vkd3d-proton hosts by build/interface-key/driver-UUID so driver updates never clash.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap},
    fmt::Write as _,
    io::Write as _,
};

use windows::Win32::Foundation::E_ABORT;
use windows::Win32::Graphics::Direct3D12::ID3D12PipelineState;

const BLOB_HEADER_MAGIC: [u8; 8] = *b"VICBLOB1";
const BLOB_HEADER_BYTES: usize = 32;
const VKD3D_APP_CACHE_OPTION: &str = "pipeline_library_app_cache";
const CATALOG_FLUSH_INTERVAL_MS: u64 = 20_000;
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

static CACHE_ROOT: OnceLock<PathBuf> = OnceLock::new();
static ACTIVE_SUBDIR: OnceLock<PathBuf> = OnceLock::new();

/// Total host PSOs compiled without a usable cached blob since startup.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
/// Total host PSOs created directly from a validated cached blob since startup.
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
/// Total unasked warmup PSOs skipped because a cached blob already existed on disk.
pub(crate) static WARM_PASSED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum PsoCategory {
    Compute = 0,
    Graphics = 1,
    Mesh = 2,
}

impl PsoCategory {
    const ALL: [(Self, &'static str); 3] = [
        (Self::Compute, "compute"),
        (Self::Graphics, "graphics"),
        (Self::Mesh, "mesh"),
    ];

    fn from_label(label: &str) -> Self {
        match label {
            "compute" => Self::Compute,
            "graphics" => Self::Graphics,
            _ => Self::Mesh,
        }
    }

    fn slot(self) -> usize {
        usize::from(self as u8)
    }
}

/// Lock-free latency accumulator storing `(samples, total_us, max_us)`.
struct LatencyStats {
    samples: AtomicU64,
    total_us: AtomicU64,
    peak_us: AtomicU64,
}

impl LatencyStats {
    const fn zero() -> Self {
        Self {
            samples: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            peak_us: AtomicU64::new(0),
        }
    }

    fn observe(&self, elapsed: Duration) {
        let micros = elapsed.as_micros() as u64;
        self.samples.fetch_add(1, Ordering::Relaxed);
        self.total_us.fetch_add(micros, Ordering::Relaxed);
        self.peak_us.fetch_max(micros, Ordering::Relaxed);
    }

    fn samples_taken(&self) -> u64 {
        self.samples.load(Ordering::Relaxed)
    }

    fn summary(&self) -> String {
        let total_ms = self.total_us.load(Ordering::Relaxed) as f64 / 1_000.0;
        let max_ms = self.peak_us.load(Ordering::Relaxed) as f64 / 1_000.0;
        format!(
            "{} ({total_ms:.1} ms total, {max_ms:.1} ms max)",
            self.samples_taken()
        )
    }
}

struct StoreMetrics {
    cache_miss: AtomicU64,
    corrupt_entries: AtomicU64,
    rejected_blobs: AtomicU64,
    disk_written: AtomicU64,
    disk_written_bytes: AtomicU64,
    disk_write_errors: AtomicU64,
    get_blob_errors: AtomicU64,
    pending_writes: AtomicU64,
    peak_pending_writes: AtomicU64,
    write_latency: LatencyStats,
    extract_latency: LatencyStats,
    read_latency: LatencyStats,
    hit_latency: [LatencyStats; 3],
    miss_latency: [LatencyStats; 3],
    loaded_bytes: [AtomicU64; 3],
    compiled_bytes: [AtomicU64; 3],
}

static METRICS: StoreMetrics = StoreMetrics {
    cache_miss: AtomicU64::new(0),
    corrupt_entries: AtomicU64::new(0),
    rejected_blobs: AtomicU64::new(0),
    disk_written: AtomicU64::new(0),
    disk_written_bytes: AtomicU64::new(0),
    disk_write_errors: AtomicU64::new(0),
    get_blob_errors: AtomicU64::new(0),
    pending_writes: AtomicU64::new(0),
    peak_pending_writes: AtomicU64::new(0),
    write_latency: LatencyStats::zero(),
    extract_latency: LatencyStats::zero(),
    read_latency: LatencyStats::zero(),
    hit_latency: [const { LatencyStats::zero() }; 3],
    miss_latency: [const { LatencyStats::zero() }; 3],
    loaded_bytes: [const { AtomicU64::new(0) }; 3],
    compiled_bytes: [const { AtomicU64::new(0) }; 3],
};

static REJECTED_HRESULTS: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());
static INFLIGHT_WRITE_MAP: Mutex<Option<HashMap<String, Arc<[u8]>>>> = Mutex::new(None);
static ACTIVE_COMPILES: Mutex<Vec<InflightCompile>> = Mutex::new(Vec::new());

struct InflightCompile {
    tid: u32,
    started_us: u64,
    action: &'static str,
    description: String,
}

thread_local! {
    static THREAD_PIPELINE_LABEL: RefCell<String> = const { RefCell::new(String::new()) };
    static WARM_SKIP_STATE: Cell<(bool, bool)> = const { Cell::new((false, false)) };
    static CACHED_ONLY_STATE: Cell<(bool, bool)> = const { Cell::new((false, false)) };
    static LAST_REQUESTED_KEY: RefCell<Option<String>> = const { RefCell::new(None) };
    static LAST_PSO_BLOB_BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Lock-free per-category PSO blob telemetry snapshot for the Extended F2 HUD.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BlobHudMetrics {
    pub(crate) gfx_ready: u64,
    pub(crate) cmp_ready: u64,
    pub(crate) misses: u64,
    pub(crate) recompiled: u64,
    pub(crate) gfx_blob_bytes: u64,
    pub(crate) cmp_blob_bytes: u64,
}

/// Returns lock-free per-category PSO counts and cached/compiled driver blob bytes.
#[inline]
pub(crate) fn hud_metrics() -> BlobHudMetrics {
    let cmp_slot = PsoCategory::Compute.slot();
    let gfx_slot = PsoCategory::Graphics.slot();
    let mesh_slot = PsoCategory::Mesh.slot();
    let gfx_ready = METRICS.hit_latency[gfx_slot].samples_taken()
        + METRICS.miss_latency[gfx_slot].samples_taken()
        + METRICS.hit_latency[mesh_slot].samples_taken()
        + METRICS.miss_latency[mesh_slot].samples_taken();
    let cmp_ready = METRICS.hit_latency[cmp_slot].samples_taken()
        + METRICS.miss_latency[cmp_slot].samples_taken();
    let gfx_blob_bytes = METRICS.loaded_bytes[gfx_slot]
        .load(Ordering::Relaxed)
        .saturating_add(METRICS.loaded_bytes[mesh_slot].load(Ordering::Relaxed))
        .saturating_add(METRICS.compiled_bytes[gfx_slot].load(Ordering::Relaxed))
        .saturating_add(METRICS.compiled_bytes[mesh_slot].load(Ordering::Relaxed));
    let cmp_blob_bytes = METRICS.loaded_bytes[cmp_slot]
        .load(Ordering::Relaxed)
        .saturating_add(METRICS.compiled_bytes[cmp_slot].load(Ordering::Relaxed));
    BlobHudMetrics {
        gfx_ready,
        cmp_ready,
        misses: METRICS.cache_miss.load(Ordering::Relaxed),
        recompiled: METRICS
            .corrupt_entries
            .load(Ordering::Relaxed)
            .saturating_add(METRICS.rejected_blobs.load(Ordering::Relaxed)),
        gfx_blob_bytes,
        cmp_blob_bytes,
    }
}

/// Takes and clears the most recent PSO driver blob byte size observed on this thread.
#[inline]
pub(crate) fn take_last_blob_bytes() -> u64 {
    LAST_PSO_BLOB_BYTES.replace(0)
}

/// Configures the directory root holding cached PSO blobs and pipeline creation catalogs.
pub fn use_pipeline_cache(root_dir: PathBuf) {
    let _ = CACHE_ROOT.set(root_dir);
}

/// Returns the configured pipeline cache directory, if any.
#[inline]
pub(crate) fn cache_root() -> Option<&'static PathBuf> {
    CACHE_ROOT.get()
}

/// Resolves the active blob storage folder (`blobs`, `blobs-pix`, or `blobs-<vkd3d_id>`).
#[inline]
pub(crate) fn blob_folder() -> Option<&'static Path> {
    let root = CACHE_ROOT.get()?;
    let resolved = ACTIVE_SUBDIR.get_or_init(|| {
        let under_pix = crate::pix::capturing();
        if under_pix {
            root.join("blobs-pix")
        } else if let Some(vkd3d_id) = probe_vkd3d_host_id() {
            root.join(format!("blobs-{vkd3d_id}"))
        } else {
            root.join("blobs")
        }
    });
    Some(resolved.as_path())
}

fn probe_vkd3d_host_id() -> Option<&'static str> {
    static HOST_TAG: OnceLock<Option<String>> = OnceLock::new();
    HOST_TAG
        .get_or_init(|| {
            let wine = crate::host::on_wine();
            if !wine {
                return None;
            }
            let Some(probe_pso) = crate::indirect::clamp_pipeline() else {
                tracing::warn!(
                    "vkd3d-proton host probe unavailable; falling back to shared blobs/ folder"
                );
                return None;
            };
            // SAFETY: live probe PSO; header bytes copied before releasing the COM blob.
            let hdr_bytes = unsafe { probe_pso.GetCachedBlob() }
                .ok()
                .and_then(|com_blob| {
                    // SAFETY: COM buffer stays alive for this block.
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            com_blob.GetBufferPointer().cast::<u8>(),
                            com_blob.GetBufferSize(),
                        )
                    };
                    // Skip checksum bytes [12..16]; keep version/vendor/device [0..12] and build/key/uuid [16..48].
                    (slice.len() >= 48).then(|| {
                        let mut combined = Vec::with_capacity(44);
                        combined.extend_from_slice(&slice[..12]);
                        combined.extend_from_slice(&slice[16..48]);
                        combined
                    })
                });
            let Some(hdr_bytes) = hdr_bytes else {
                tracing::warn!(
                    "vkd3d-proton probe PSO returned no cached blob; using shared blobs/ folder"
                );
                return None;
            };
            let mut fnv_acc = 0xcbf2_9ce4_8422_2325u64;
            for &byte in &hdr_bytes {
                fnv_acc = (fnv_acc ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
            let read_u64 = |off: usize| -> u64 {
                u64::from_le_bytes(hdr_bytes[off..off + 8].try_into().unwrap_or_default())
            };
            let tag = format!("{fnv_acc:016x}");
            let uuid_hex: String = hdr_bytes[28..44]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            tracing::info!(
                folder = %format!("blobs-{tag}"),
                build = format_args!("{:x}", read_u64(12)),
                iface_key = format_args!("{:x}", read_u64(20)),
                driver_uuid = %uuid_hex,
                "isolated vkd3d-proton blob cache folder"
            );
            Some(tag)
        })
        .as_deref()
}

/// Persists pending title pipeline creation catalogs and the warm manifest.
#[inline]
pub(crate) fn write_catalogs() {
    let catalog = super::created::save();
    match catalog {
        Some(Ok((added, total))) if added > 0 => {
            tracing::debug!(added, total, "updated title pipeline catalog on disk");
        }
        Some(Err(err)) => {
            tracing::warn!(reason = %err, "failed saving title pipeline catalog");
        }
        _ => {}
    }
    let manifest = super::manifest::write_out();
    match manifest {
        Some(Ok(count)) => {
            tracing::debug!(count, "persisted pipeline warm manifest");
        }
        Some(Err(err)) => {
            tracing::warn!(reason = %err, "failed persisting pipeline warm manifest");
        }
        None => {}
    }
}

/// Ensures `VKD3D_CONFIG` includes `pipeline_library_app_cache` on Wine so `GetCachedBlob()`
/// captures SPIR-V and driver cache data when disk caching is active.
#[inline]
pub(crate) fn set_up_host_cache() {
    if CACHE_ROOT.get().is_none() || !crate::host::on_wine() {
        return;
    }
    let current = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if current
        .split([',', ';'])
        .any(|tok| tok.trim() == VKD3D_APP_CACHE_OPTION)
    {
        return;
    }
    let updated = if current.trim().is_empty() {
        VKD3D_APP_CACHE_OPTION.to_owned()
    } else {
        format!("{current},{VKD3D_APP_CACHE_OPTION}")
    };
    // SAFETY: Windows stdlib synchronizes SetEnvironmentVariableW internally.
    unsafe { std::env::set_var("VKD3D_CONFIG", &updated) };
    tracing::info!(
        vkd3d_config = %updated,
        "enabled vkd3d-proton app-managed pipeline blob caching"
    );
}

/// Sets the human-readable shader label attached to active compile tracking on this thread.
pub(crate) fn label(text: String) {
    THREAD_PIPELINE_LABEL.with(|cell| *cell.borrow_mut() = text);
}

pub(crate) fn current_thread_label() -> String {
    THREAD_PIPELINE_LABEL.with(|cell| cell.borrow().clone())
}

struct CompileTracker {
    tid: u32,
    started_us: u64,
    _tracy_zone: pegasus_tracy::Zone,
}

impl CompileTracker {
    fn enter(action: &'static str, blob_key: &str) -> Self {
        let tid = crate::host::thread_id();
        let started_us = crate::host::now_us();
        let lbl = current_thread_label();
        let zone = pegasus_tracy::Zone::at(if action == "load" {
            pegasus_tracy::location!("pso_blob::load")
        } else {
            pegasus_tracy::location!("pso_blob::create")
        });
        zone.text(format_args!("{lbl}"));

        ACTIVE_COMPILES
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(InflightCompile {
                tid,
                started_us,
                action,
                description: format!("{blob_key} {lbl}"),
            });

        Self {
            tid,
            started_us,
            _tracy_zone: zone,
        }
    }
}

impl Drop for CompileTracker {
    fn drop(&mut self) {
        ACTIVE_COMPILES
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|entry| entry.tid != self.tid || entry.started_us != self.started_us);
    }
}

/// Formats active pipeline compile calls for inclusion in device-removal diagnostics.
#[inline]
pub(crate) fn in_flight_summary() -> String {
    let now_us = crate::host::now_us();
    let active = ACTIVE_COMPILES.lock().unwrap_or_else(|p| p.into_inner());
    if active.is_empty() {
        return "pipelines: idle".to_owned();
    }
    let mut msg = String::from("pipelines: ");
    for (idx, item) in active.iter().enumerate() {
        if idx > 0 {
            msg.push_str(", ");
        }
        let elapsed_ms = now_us.saturating_sub(item.started_us) as f64 / 1_000.0;
        let _ = write!(
            msg,
            "{} {} ({elapsed_ms:.1} ms, tid={})",
            item.action, item.description, item.tid
        );
    }
    msg
}

/// Computes the 32-hex-char content-addressed blob key for a host pipeline description.
pub(crate) fn name(
    kind_tag: &str,
    root_bytes: &[u8],
    stage_dxil: &[&[u8]],
    state_text: &str,
) -> String {
    let mut digest = blake3::Hasher::default();
    let mut feed = |chunk: &[u8]| {
        digest.update(&(chunk.len() as u64).to_le_bytes());
        digest.update(chunk);
    };
    feed(kind_tag.as_bytes());
    feed(root_bytes);
    for &code in stage_dxil {
        feed(code);
    }
    feed(state_text.as_bytes());
    digest.finalize().to_hex()[..32].to_owned()
}

fn blob_disk_path(root: &Path, blob_key: &str) -> PathBuf {
    let prefix_len = blob_key.len().min(2);
    root.join(&blob_key[..prefix_len])
        .join(&blob_key[prefix_len..])
}

fn encode_blob_header(payload: &[u8]) -> [u8; BLOB_HEADER_BYTES] {
    let mut hdr = [0u8; BLOB_HEADER_BYTES];
    hdr[..8].copy_from_slice(&BLOB_HEADER_MAGIC);
    hdr[8..16].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    hdr[16..32].copy_from_slice(&blake3::hash(payload).as_bytes()[..16]);
    hdr
}

fn unpack_verified_blob(raw_file: &[u8]) -> Option<&[u8]> {
    if raw_file.len() < BLOB_HEADER_BYTES || raw_file[..8] != BLOB_HEADER_MAGIC {
        return None;
    }
    let declared_len = u64::from_le_bytes(raw_file[8..16].try_into().ok()?);
    let payload = &raw_file[BLOB_HEADER_BYTES..];
    if declared_len != payload.len() as u64 {
        return None;
    }
    let computed = blake3::hash(payload);
    (raw_file[16..32] == computed.as_bytes()[..16]).then_some(payload)
}

/// Takes the last blob key probed on the calling thread (`super::manifest` registration).
#[inline]
pub(crate) fn take_probed_key() -> Option<String> {
    LAST_REQUESTED_KEY.with(|slot| slot.borrow_mut().take())
}

/// Records `blob_key` as the most recently probed blob key on this thread when an
/// in-process shared COM PSO cache hit bypassed [`pipeline`].
#[inline]
pub(crate) fn note_shared_pso_hit(blob_key: &str) {
    LAST_REQUESTED_KEY.with(|slot| *slot.borrow_mut() = Some(blob_key.to_owned()));
}

/// Runs `op` in optional warmup-skip mode: when `blob_only_warmup` is true, non-compute
/// PSOs that already have a blob queued or on disk abort cleanly without invoking D3D12.
pub(crate) fn unless_on_disk<T>(blob_only_warmup: bool, op: impl FnOnce() -> T) -> (T, bool) {
    WARM_SKIP_STATE.set((blob_only_warmup, false));
    let output = op();
    let (_, was_skipped) = WARM_SKIP_STATE.replace((false, false));
    (output, was_skipped)
}

/// Runs `op` in cached-blob-only mode for background predictive warming: when `cached_only`
/// is true and no verified `VICBLOB1` blob exists on disk, aborts cleanly in `< 0.05 ms`
/// instead of burning `800–3,250 ms` of CPU time on a speculative cold DXIL->SASS compile.
pub(crate) fn only_if_cached<T>(cached_only: bool, op: impl FnOnce() -> T) -> (T, bool) {
    CACHED_ONLY_STATE.set((cached_only, false));
    let output = op();
    let (_, was_skipped) = CACHED_ONLY_STATE.replace((false, false));
    (output, was_skipped)
}

/// Returns whether the last [`pipeline`] invocation on this thread was skipped during warmup.
#[inline]
pub(crate) fn warm_skipped() -> bool {
    WARM_SKIP_STATE.get().1
}

/// Returns whether a cached blob for `blob_key` is queued in memory or exists on disk.
pub(crate) fn on_disk(blob_key: &str) -> bool {
    let in_queue = INFLIGHT_WRITE_MAP
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .is_some_and(|map| map.contains_key(blob_key));
    if in_queue {
        return true;
    }
    blob_folder().is_some_and(|base| {
        std::fs::metadata(blob_disk_path(base, blob_key))
            .is_ok_and(|meta| meta.len() > BLOB_HEADER_BYTES as u64)
    })
}

enum CacheLookup {
    Hit(Arc<[u8]>),
    Miss,
    Corrupt,
}

fn load_cached_blob(blob_key: &str) -> CacheLookup {
    if let Some(pending) = INFLIGHT_WRITE_MAP
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_ref()
        .and_then(|map| map.get(blob_key))
        .cloned()
    {
        return CacheLookup::Hit(pending);
    }
    let Some(base_dir) = blob_folder() else {
        return CacheLookup::Miss;
    };
    read_from_disk(base_dir, blob_key)
}

fn read_from_disk(base_dir: &Path, blob_key: &str) -> CacheLookup {
    let _tracy = pegasus_tracy::zone!("pso_blob::read");
    let start = Instant::now();
    let result = match std::fs::read(blob_disk_path(base_dir, blob_key)) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => CacheLookup::Miss,
        Err(_) => CacheLookup::Corrupt,
        Ok(raw) => match unpack_verified_blob(&raw) {
            Some(payload) => CacheLookup::Hit(Arc::from(payload)),
            None => CacheLookup::Corrupt,
        },
    };
    METRICS.read_latency.observe(start.elapsed());
    result
}

/// Prepare checks the same bytes a first title creation will read, bypassing
/// the in-flight map and ignoring both the manifest and the creation lists.
pub(super) fn persisted(base_dir: &Path, key: &str) -> bool {
    matches!(read_from_disk(base_dir, key), CacheLookup::Hit(bytes) if !bytes.is_empty())
}

pub(super) fn persistence_failed() -> bool {
    METRICS.get_blob_errors.load(Ordering::Relaxed) != 0
        || METRICS.disk_write_errors.load(Ordering::Relaxed) != 0
}

// Keep the title identity across retries and rectangle/stream fallbacks.
// The driver's blob key alone cannot join an API call to a waiting draw.
thread_local! {
    static RUN_KEY: Cell<[u8; 32]> = const { Cell::new([0; 32]) };
}

pub(super) fn with_run_key<T>(key: &str, f: impl FnOnce() -> T) -> T {
    struct Restore([u8; 32]);
    impl Drop for Restore {
        fn drop(&mut self) {
            RUN_KEY.set(self.0);
        }
    }
    let _restore = Restore(RUN_KEY.replace(key.as_bytes().try_into().unwrap_or_default()));
    f()
}

fn observe_create(stats: &LatencyStats, success: bool, elapsed: Duration) -> bool {
    // The HUD counts successful driver objects, never a failed blob probe.
    if success {
        stats.observe(elapsed);
    }
    elapsed >= Duration::from_millis(16)
}

fn timed_create<T>(
    blob_key: &str,
    kind: &str,
    with_blob: bool,
    create: impl FnOnce() -> windows::core::Result<T>,
) -> (windows::core::Result<T>, Duration) {
    let slot = PsoCategory::from_label(kind).slot();
    let (stats, action, name) = if with_blob {
        (&METRICS.hit_latency[slot], "load", "blobs::pipeline_load")
    } else {
        (
            &METRICS.miss_latency[slot],
            "make",
            "blobs::pipeline_compile",
        )
    };
    let frame = crate::frame::frame_index();
    let presented = crate::queue::presented();
    let (result, elapsed) = {
        let _guard = CompileTracker::enter(action, blob_key);
        let _span = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::PsoCompile,
            name,
            slot as u64,
        );
        let start = Instant::now();
        let result = create();
        (result, start.elapsed())
    };
    let success = result.is_ok();
    let slow = observe_create(stats, success, elapsed);
    let key = RUN_KEY.get();
    let pipeline = std::str::from_utf8(&key)
        .unwrap_or_default()
        .trim_matches('\0');
    let driver_us = elapsed.as_micros() as u64;
    if slow {
        tracing::info!(
            pipeline,
            blob_key,
            kind,
            with_blob,
            success,
            frame,
            presented,
            driver_us,
            "pipeline: slow driver creation"
        );
    } else {
        tracing::trace!(
            pipeline,
            blob_key,
            kind,
            with_blob,
            success,
            frame,
            presented,
            driver_us,
            "pipeline: driver creation"
        );
    }
    (result, elapsed)
}

fn trail_pipeline(start: Instant, miss: Option<&str>) {
    crate::host::trail(|| {
        let label = current_thread_label();
        let ms = start.elapsed().as_secs_f64() * 1_000.0;
        match miss {
            None => format!("pso_blob hit {label} in {ms:.1} ms"),
            Some(reason) => format!("pso_blob compiled {label} in {ms:.1} ms ({reason})"),
        }
    });
}

/// Creates a host `ID3D12PipelineState` via `create_fn`, attempting a cached blob hit first
/// and enqueueing newly compiled blobs for asynchronous disk persistence.
pub(crate) fn pipeline(
    blob_key: &str,
    kind_tag: &str,
    create_fn: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    LAST_REQUESTED_KEY.with(|slot| *slot.borrow_mut() = Some(blob_key.to_owned()));
    LAST_PSO_BLOB_BYTES.set(0);

    if WARM_SKIP_STATE.get().0 && kind_tag != "compute" && on_disk(blob_key) {
        WARM_SKIP_STATE.set((true, true));
        return Err(windows::core::Error::from(E_ABORT));
    }

    let category = PsoCategory::from_label(kind_tag);
    let total_start = Instant::now();
    use std::borrow::Cow;
    let (miss_reason, overwrite_disk) = match load_cached_blob(blob_key) {
        CacheLookup::Hit(cached_bytes) => {
            let (attempt, _) =
                timed_create(blob_key, kind_tag, true, || create_fn(Some(&cached_bytes)));
            match attempt {
                Ok(pso) => {
                    let blob_len = cached_bytes.len() as u64;
                    METRICS.loaded_bytes[category.slot()].fetch_add(blob_len, Ordering::Relaxed);
                    LAST_PSO_BLOB_BYTES.set(blob_len);
                    LOADED.fetch_add(1, Ordering::Relaxed);
                    trail_pipeline(total_start, None);
                    return Ok(pso);
                }
                Err(err) => {
                    METRICS.rejected_blobs.fetch_add(1, Ordering::Relaxed);
                    let is_first = {
                        let mut codes = REJECTED_HRESULTS.lock().unwrap_or_else(|p| p.into_inner());
                        let first = codes.is_empty();
                        *codes.entry(err.code().0).or_default() += 1;
                        first
                    };
                    if is_first {
                        tracing::debug!(
                            hresult = %err,
                            "host driver rejected cached PSO blob (driver/adapter change or corruption); recompiling and replacing entry"
                        );
                    }
                    (Cow::Owned(format!("blob rejected ({err})")), true)
                }
            }
        }
        CacheLookup::Miss => {
            if CACHED_ONLY_STATE.get().0 {
                CACHED_ONLY_STATE.set((true, true));
                return Err(windows::core::Error::from(E_ABORT));
            }
            METRICS.cache_miss.fetch_add(1, Ordering::Relaxed);
            (Cow::Borrowed("cache miss"), false)
        }
        CacheLookup::Corrupt => {
            if CACHED_ONLY_STATE.get().0 {
                CACHED_ONLY_STATE.set((true, true));
                return Err(windows::core::Error::from(E_ABORT));
            }
            METRICS.corrupt_entries.fetch_add(1, Ordering::Relaxed);
            (Cow::Borrowed("corrupt blob"), true)
        }
    };

    let (pso, compile_elapsed) = timed_create(blob_key, kind_tag, false, || create_fn(None));
    let pso = pso?;
    MADE.fetch_add(1, Ordering::Relaxed);
    if pegasus_core::inquisitor::is_enabled() {
        let lbl = current_thread_label();
        let compile_ms = compile_elapsed.as_secs_f32() * 1000.0;
        crate::inquisitor_bridge::record_pso_miss_runtime(
            blob_key,
            &lbl,
            kind_tag,
            &miss_reason,
            compile_ms,
            false,
        );
    }

    trail_pipeline(total_start, Some(&miss_reason));

    if CACHE_ROOT.get().is_none() {
        return Ok(pso);
    }

    let extract_start = Instant::now();
    let extract_zone = pegasus_tracy::zone!("pso_blob::get_cached_blob");
    let seh_on = super::seh_guard::is_guard_enabled_for(
        crate::host::host_if_made().is_some_and(|h| h.is_nvidia()),
    );
    let extracted = super::seh_guard::invoke_driver_op_guarded("GetCachedBlob", seh_on, || {
        // SAFETY: freshly created valid ID3D12PipelineState; bytes copied prior to COM blob release.
        let com_blob = unsafe { pso.GetCachedBlob() }?;
        // SAFETY: valid buffer pointer/size owned by `com_blob`.
        let slice = unsafe {
            std::slice::from_raw_parts(
                com_blob.GetBufferPointer().cast::<u8>(),
                com_blob.GetBufferSize(),
            )
        };
        Ok(Arc::<[u8]>::from(slice))
    });
    drop(extract_zone);
    METRICS.extract_latency.observe(extract_start.elapsed());

    match extracted {
        Ok(bytes) if !bytes.is_empty() => {
            let blob_len = bytes.len() as u64;
            METRICS.compiled_bytes[category.slot()].fetch_add(blob_len, Ordering::Relaxed);
            LAST_PSO_BLOB_BYTES.set(blob_len);
            enqueue_blob_write(blob_key, bytes, overwrite_disk);
        }
        Ok(_) => {
            METRICS.get_blob_errors.fetch_add(1, Ordering::Relaxed);
        }
        Err(err) => {
            if METRICS.get_blob_errors.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    reason = %err,
                    "GetCachedBlob returned error; compiled pipeline will not persist across restarts"
                );
            }
        }
    }

    Ok(pso)
}

enum WriterJob {
    PersistBlob {
        blob_key: String,
        payload: Arc<[u8]>,
        overwrite: bool,
    },
    FlushCatalogs,
}

fn enqueue_blob_write(blob_key: &str, payload: Arc<[u8]>, overwrite: bool) {
    {
        let mut inflight = INFLIGHT_WRITE_MAP.lock().unwrap_or_else(|p| p.into_inner());
        inflight
            .get_or_insert_with(HashMap::new)
            .insert(blob_key.to_owned(), Arc::clone(&payload));
    }
    let depth = METRICS.pending_writes.fetch_add(1, Ordering::Relaxed) + 1;
    METRICS
        .peak_pending_writes
        .fetch_max(depth, Ordering::Relaxed);

    let dispatched = dispatch_writer_job(WriterJob::PersistBlob {
        blob_key: blob_key.to_owned(),
        payload,
        overwrite,
    });
    if !dispatched {
        METRICS.disk_write_errors.fetch_add(1, Ordering::Relaxed);
        complete_queued_write(blob_key);
    }
}

fn complete_queued_write(blob_key: &str) {
    if let Some(map) = INFLIGHT_WRITE_MAP
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .as_mut()
    {
        map.remove(blob_key);
    }
    METRICS.pending_writes.fetch_sub(1, Ordering::Relaxed);
}

fn dispatch_writer_job(job: WriterJob) -> bool {
    static WRITER_TX: OnceLock<Option<Mutex<Sender<WriterJob>>>> = OnceLock::new();
    let tx_opt = WRITER_TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<WriterJob>();
        let handle = std::thread::Builder::new()
            .name("pegasus-pso-writer".to_owned())
            .spawn(move || {
                // SAFETY: lowers priority of our dedicated background writer thread.
                unsafe {
                    use windows::Win32::System::Threading as threading;
                    let this_thread = threading::GetCurrentThread();
                    let _ = threading::SetThreadPriority(
                        this_thread,
                        threading::THREAD_PRIORITY_BELOW_NORMAL,
                    );
                }
                for item in rx {
                    match item {
                        WriterJob::PersistBlob {
                            blob_key,
                            payload,
                            overwrite,
                        } => {
                            write_blob_atomic(&blob_key, &payload, overwrite);
                            complete_queued_write(&blob_key);
                        }
                        WriterJob::FlushCatalogs => {
                            write_catalogs();
                            log_store_summary("periodic flush");
                        }
                    }
                }
            });
        match handle {
            Ok(_) => Some(Mutex::new(tx)),
            Err(err) => {
                tracing::warn!(
                    reason = %err,
                    "failed spawning PSO blob writer thread; compiled pipelines will not be saved"
                );
                None
            }
        }
    });
    tx_opt.as_ref().is_some_and(|guard| {
        guard
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .send(job)
            .is_ok()
    })
}

fn write_blob_atomic(blob_key: &str, payload: &[u8], overwrite: bool) {
    let Some(base_dir) = blob_folder() else {
        return;
    };
    let _tracy = pegasus_tracy::zone!("pso_blob::write");
    let final_path = blob_disk_path(base_dir, blob_key);
    if !overwrite && final_path.is_file() {
        return;
    }

    let start = Instant::now();
    let io_res = publish(&final_path, payload);

    METRICS.write_latency.observe(start.elapsed());
    match io_res {
        Ok(()) => {
            METRICS.disk_written.fetch_add(1, Ordering::Relaxed);
            METRICS.disk_written_bytes.fetch_add(
                (BLOB_HEADER_BYTES + payload.len()) as u64,
                Ordering::Relaxed,
            );
        }
        Err(err) => {
            if METRICS.disk_write_errors.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    reason = %err,
                    target = %final_path.display(),
                    "failed writing cached PSO blob to disk"
                );
            }
        }
    }
}

fn publish(final_path: &Path, payload: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Never truncate an existing file, even if a killed writer left a
    // staging file or another process is warming the same descriptor.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let staged_path = loop {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let candidate = final_path.with_extension(format!("{}-{serial}.tmp", std::process::id()));
        let mut out = match std::fs::File::create_new(&candidate) {
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            other => other?,
        };
        let result = out
            .write_all(&encode_blob_header(payload))
            .and_then(|_| out.write_all(payload));
        drop(out);
        if let Err(err) = result {
            let _ = std::fs::remove_file(&candidate);
            return Err(err);
        }
        break candidate;
    };
    std::fs::rename(&staged_path, final_path).inspect_err(|_| {
        let _ = std::fs::remove_file(&staged_path);
    })
}

/// Periodically schedules catalog and warm-manifest flushes on the background blob writer.
#[inline]
pub(crate) fn schedule_catalog_flush() {
    static LAST_FLUSH_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_WRITTEN_COUNT: AtomicU64 = AtomicU64::new(0);

    let now_ms = crate::host::now_ms();
    if now_ms < LAST_FLUSH_MS.load(Ordering::Relaxed) + CATALOG_FLUSH_INTERVAL_MS {
        return;
    }
    let written_now = METRICS.disk_written.load(Ordering::Relaxed);
    if !super::created::catalogs_pending()
        && LAST_WRITTEN_COUNT.load(Ordering::Relaxed) == written_now
    {
        return;
    }
    LAST_FLUSH_MS.store(now_ms, Ordering::Relaxed);
    LAST_WRITTEN_COUNT.store(written_now, Ordering::Relaxed);
    let _ = dispatch_writer_job(WriterJob::FlushCatalogs);
}

/// Number of PSO blobs currently queued for background persistence.
#[inline]
pub(crate) fn unwritten() -> u64 {
    METRICS.pending_writes.load(Ordering::Relaxed)
}

/// High-water mark of simultaneously queued PSO blob writes since startup.
#[inline]
pub(crate) fn writes_peak() -> u64 {
    METRICS.peak_pending_writes.load(Ordering::Relaxed)
}

/// Waits briefly at shutdown for pending blob writes to settle, then logs final statistics.
#[inline]
pub(crate) fn settle_writes() {
    const POLL: Duration = Duration::from_millis(10);
    let start = Instant::now();
    while unwritten() != 0 {
        if start.elapsed() >= SHUTDOWN_DRAIN_TIMEOUT {
            break;
        }
        std::thread::sleep(POLL);
    }
    log_store_summary("shutdown");
}

fn log_store_summary(phase: &str) {
    let rejected_summary = {
        let codes = REJECTED_HRESULTS.lock().unwrap_or_else(|p| p.into_inner());
        let total_rej: u64 = codes.values().sum();
        if codes.is_empty() {
            "0".to_owned()
        } else {
            let details: Vec<String> = codes
                .iter()
                .map(|(&hr, &cnt)| format!("{cnt}x{:#x}", hr as u32))
                .collect();
            format!("{total_rej} [{}]", details.join(", "))
        }
    };

    let format_per_kind = |table: &[LatencyStats; 3]| -> String {
        let parts: Vec<String> = PsoCategory::ALL
            .iter()
            .map(|&(cat, lbl)| format!("{lbl}: {}", table[cat.slot()].summary()))
            .collect();
        parts.join(" | ")
    };

    let loaded_mb_parts: Vec<String> = PsoCategory::ALL
        .iter()
        .map(|&(cat, lbl)| {
            let mb = METRICS.loaded_bytes[cat.slot()].load(Ordering::Relaxed) as f64 / 1_000_000.0;
            format!("{lbl}:{mb:.0}MB")
        })
        .collect();

    let total_hits: u64 = METRICS
        .hit_latency
        .iter()
        .map(LatencyStats::samples_taken)
        .sum();
    let total_misses: u64 = METRICS
        .miss_latency
        .iter()
        .map(LatencyStats::samples_taken)
        .sum();

    tracing::debug!(
        phase,
        hits = total_hits,
        misses = total_misses,
        absent = METRICS.cache_miss.load(Ordering::Relaxed),
        corrupt = METRICS.corrupt_entries.load(Ordering::Relaxed),
        rejected = %rejected_summary,
        written = METRICS.disk_written.load(Ordering::Relaxed),
        written_mb = format_args!("{:.1}", METRICS.disk_written_bytes.load(Ordering::Relaxed) as f64 / 1_000_000.0),
        write_errors = METRICS.disk_write_errors.load(Ordering::Relaxed),
        extract_errors = METRICS.get_blob_errors.load(Ordering::Relaxed),
        queue_depth = METRICS.pending_writes.load(Ordering::Relaxed),
        queue_peak = METRICS.peak_pending_writes.load(Ordering::Relaxed),
        io_write = %METRICS.write_latency.summary(),
        api_get_blob = %METRICS.extract_latency.summary(),
        io_read = %METRICS.read_latency.summary(),
        create_hit = %format_per_kind(&METRICS.hit_latency),
        create_miss = %format_per_kind(&METRICS.miss_latency),
        loaded_mb = %loaded_mb_parts.join(" "),
        "pipeline blob cache telemetry"
    );
}

#[cfg(feature = "diagnostics")]
#[inline]
pub(crate) fn diagnostics_summary() {
    log_store_summary("diagnostics");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_successes_are_visible_for_both_paths_without_reclassifying_rejections() {
        let hit = LatencyStats::zero();
        let miss = LatencyStats::zero();
        assert!(observe_create(&hit, true, Duration::from_millis(420)));
        assert!(observe_create(&miss, true, Duration::from_millis(52)));
        assert!(observe_create(&hit, false, Duration::from_millis(500)));
        assert!(!observe_create(&hit, true, Duration::from_micros(45)));
        assert_eq!(hit.samples_taken(), 2);
        assert_eq!(hit.peak_us.load(Ordering::Relaxed), 420_000);
        assert_eq!(miss.samples_taken(), 1);
        assert_eq!(miss.peak_us.load(Ordering::Relaxed), 52_000);
    }

    #[test]
    fn prepare_first_launch_reads_without_catalogs_and_rejects_failed_or_evicted_blobs() {
        let root = std::env::temp_dir().join(format!("prepare-blob-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let folder = root.join("blobs");
        let key = name("compute", b"layout", &[b"code"], "");
        let path = blob_disk_path(&folder, &key);
        // A file where the cache directory belongs causes a deterministic IO failure.
        std::fs::write(&folder, b"preserve").unwrap();
        assert!(publish(&path, b"payload").is_err());
        assert!(!persisted(&folder, &key));
        assert_eq!(std::fs::read(&folder).unwrap(), b"preserve");
        std::fs::remove_file(&folder).unwrap();
        publish(&path, b"payload").unwrap();
        let stale = path.with_extension("tmp");
        std::fs::write(&stale, b"torn").unwrap();
        assert!(persisted(&folder, &key));
        // The live lookup computes its key from the descriptor alone.
        let first_use = name("compute", b"layout", &[b"code"], "");
        assert!(
            matches!(read_from_disk(&folder, &first_use), CacheLookup::Hit(bytes) if &*bytes == b"payload")
        );
        assert!(!root.join("created-pipelines.bin").exists());
        assert!(!root.join("created-shaders.bin").exists());
        std::fs::write(&path, b"damaged").unwrap();
        assert!(!persisted(&folder, &key));
        publish(&path, b"restored").unwrap();
        assert!(persisted(&folder, &key));
        std::fs::remove_file(&path).unwrap();
        assert!(!persisted(&folder, &key));
        std::fs::remove_file(stale).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
        std::fs::remove_dir(folder).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn blob_header_verifies_payload_and_rejects_corruption() {
        let payload = b"compiled-driver-pso-payload-bytes";
        let hdr = encode_blob_header(payload);
        let mut full = Vec::with_capacity(hdr.len() + payload.len());
        full.extend_from_slice(&hdr);
        full.extend_from_slice(payload);

        assert_eq!(unpack_verified_blob(&full), Some(payload.as_slice()));

        let mut bad_magic = full.clone();
        bad_magic[0] ^= 0x55;
        assert!(unpack_verified_blob(&bad_magic).is_none());

        let mut bad_payload = full.clone();
        *bad_payload.last_mut().unwrap() ^= 0x01;
        assert!(unpack_verified_blob(&bad_payload).is_none());

        assert!(unpack_verified_blob(&full[..full.len() - 1]).is_none());
        assert!(unpack_verified_blob(&full[..BLOB_HEADER_BYTES - 1]).is_none());
    }

    #[test]
    fn blob_header_bytes_are_these() {
        let header = encode_blob_header(b"payload");
        assert_eq!(
            format!("{header:02x?}"),
            [
                "[56, 49, 43, 42, 4c, 4f, 42, 31, 07, 00, 00, 00, 00, 00, 00, 00, ",
                "ec, 90, 91, 5f, a2, 6a, b0, 12, a8, 9a, 88, ec, c8, b4, 7e, 4d]",
            ]
            .concat()
        );
    }

    #[test]
    fn blob_name_is_deterministic_32_hex_and_length_delimited() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        let b = name("graphics", b"root", &[b"vs", b"ps"], "state");
        let c = name("graphics", b"root", &[b"v", b"sps"], "state");
        assert_eq!(a.len(), 32);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.bytes().all(|ch| matches!(ch, b'0'..=b'9' | b'a'..=b'f')));
    }
}
