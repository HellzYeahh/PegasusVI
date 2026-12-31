//! Wave 2 Stage `43D`: Optional Hyperion `pieces` DirectStorage `1.4.0` Geometry
//! Acceleration (`HyperionPiecesEngine`) — Strictly Opt-In, Zero-Bake Default Preserved.
//!
//! # Zero-Bake Default Invariant
//! When `<cache_dir>/hyperion/pieces/` is absent or contains zero `.pgpc` packs
//! (or when `PEGASUS_HYPERION_PIECES=0`), [`is_active`] stays `false` (`AtomicBool`
//! single-instruction fast-reject = `0 ns` overhead on `pieces::make`), `backend`
//! reports `"none"`, `packs == 0`, zero COM/DirectStorage objects are created, and
//! stock geometry streaming executes untouched.
//!
//! # Architecture
//! - **DirectStorage `1.4.0` Buffer DMA (`PiecesBackendKind::DirectStorageGpu`):**
//!   Reuses the shared `dstorage.dll` singleton factory (via `hyperion_dstorage`)
//!   to open dedicated file-to-`DSTORAGE_REQUEST_DESTINATION_BUFFER` queues (`Raw`
//!   and `GDeflate` on primary queue; `Zstd` on `IDStorageFactory1::CreateQueue1`)
//!   with monotonic `ID3D12Fence` completion tracking.
//! - **Cross-Vendor CPU Fallback (`PiecesBackendKind::CpuFallback`):**
//!   When `dstorage.dll` is absent (AMD Windows/Proton, Intel Arc, non-ReBAR GPUs,
//!   or `PEGASUS_HYPERION_FORCE_FALLBACK=1`) or on any DirectStorage failure,
//!   transparently decodes 64B-aligned `.pgpc` entries via Win32 overlapped I/O
//!   with full BLAKE3-256 verification and uploads cleanly via D3D12 `UPLOAD`
//!   buffer `CopyBufferRegion`.
//! - **Opt-In Geometry Capture (`PEGASUS_HYPERION_PIECES_RECORD_DIR`):**
//!   When configured, records unique static `Kind::Placed` geometry pieces cleanly
//!   into verified `.pgpc` packs on disk so CLI/tests/users can build packs from
//!   live runtime geometry.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use pegasus_hyperion::{
    CompressionLevel, DsCodecInstance, DsCodecModule, FLAG_HAS_GDEFLATE, FLAG_HAS_RAW,
    FLAG_HAS_ZSTD, PGPC_ALIGN, PgpcCodec, PgpcEntry, PgpcKey, PgpcPack, PieceBakeInput,
    PiecePackStore, bake_piece_pack,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;
#[cfg(test)]
use windows_sys::Win32::Foundation::CloseHandle;
#[cfg(test)]
use windows_sys::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use crate::hyperion_dstorage::{
    DirectStorageRuntime, DirectStorageSubmittedBatch, OverlappedFileHandle, abi,
    build_buffer_request, dstorage_compression_for_pgpc_codec,
};

/// Active backend mode for [`HyperionPiecesEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiecesBackendKind {
    /// Zero-bake default (`packs == 0` or `PEGASUS_HYPERION_PIECES=0`): `0 ns` fast-reject.
    None,
    /// Native Windows PC DirectStorage `1.4.0` buffer DMA (`DSTORAGE_REQUEST_DESTINATION_BUFFER`).
    DirectStorageGpu,
    /// Cross-vendor CPU decompression + D3D12 upload fallback (AMD/Intel/Proton/non-ReBAR/no DLL).
    CpuFallback,
}

impl PiecesBackendKind {
    /// Canonical lowercase telemetry identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DirectStorageGpu => "directstorage_gpu",
            Self::CpuFallback => "cpu_fallback",
        }
    }
}

/// Pure parser for `PEGASUS_HYPERION_PIECES` (default ON when packs exist;
/// `0`/`off`/`false`/`no` disables cleanly).
#[inline]
#[must_use]
pub fn parse_hyperion_pieces_env(raw: Option<&str>) -> bool {
    let Some(word) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(word == "0"
        || word.eq_ignore_ascii_case("off")
        || word.eq_ignore_ascii_case("false")
        || word.eq_ignore_ascii_case("no"))
}

/// Returns `true` when `PEGASUS_HYPERION_PIECES` is not disabled via env var.
#[inline]
#[must_use]
pub fn env_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_HYPERION_PIECES").ok();
        parse_hyperion_pieces_env(raw.as_deref())
    })
}

/// Returns `true` when strict full-BLAKE3 verification against title source memory is enabled
/// (`PEGASUS_HYPERION_VERIFY=1` or `PEGASUS_SEAM_STRICT=1`).
#[inline]
#[must_use]
pub fn verify_mode() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    let explicit = *VERIFY.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_HYPERION_VERIFY")
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
    });
    explicit || crate::native_book::strict_mode()
}

/// Outcome returned by [`HyperionPiecesEngine::enqueue_piece_dma`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceDmaOutcome {
    /// Entry was not present in any mounted `.pgpc` pack (caller falls back to normal upload).
    Miss,
    /// DirectStorage `1.4.0` buffer DMA succeeded and completed through monotonic `fence_value`.
    DirectStorageHit { fence_value: u64, bytes: u32 },
    /// Cross-vendor CPU decompression + D3D12 upload fallback succeeded.
    CpuFallbackHit { bytes: u32 },
}

/// Queued static geometry piece transfer passed from `pieces::make` -> `pieces::take` -> `Host::route_pieces`.
pub(crate) struct PieceDmaTransfer {
    pub(crate) ready: Option<PrefetchTicket>,
    pub(crate) dest: ID3D12Resource,
    pub(crate) dest_offset: u64,
    pub(crate) raw_size: u32,
    #[allow(dead_code)]
    pub(crate) is_reserved: bool,
    pub(crate) is_shared: bool,
    /// Reserved before publishing a host piece, consumed once if needed.
    pub(crate) fallback: Option<PieceFallback>,
    pub(crate) address: u64,
    pub(crate) making: u64,
    pub(crate) seq: u64,
}

// SAFETY: `ID3D12Resource` COM references are free-threaded in D3D12.
unsafe impl Send for PieceDmaTransfer {}

// One bounded worker. A request never owns title memory, an upload mapping,
// or a destination. A dropped ticket abandons the work without a late write.
const MAX_PREFETCH_BYTES: u32 = 4 << 20;
const PREFETCH_BATCH: usize = 8;
// The channel bounds queued requests. Also bound completed buffers waiting
// for a later submission, including the committed-buffer alignment cost.
const PREFETCH_BUDGET: u64 = 32 << 20;
const MAX_TICKETS: usize = 16_384;
const DEMAND_SLOTS: usize = 64;
const WARM_SLOTS: usize = MAX_TICKETS - DEMAND_SLOTS;
const DEMAND_BYTES: u64 = 8 << 20;
const LARGE_PREFETCH_BUDGET: u64 = 288 << 20;

fn prefetch_budget(large: bool, pressure: crate::resident::Pressure) -> u64 {
    if pressure != crate::resident::Pressure::Normal {
        0
    } else if large {
        LARGE_PREFETCH_BUDGET
    } else {
        PREFETCH_BUDGET
    }
}

fn current_budget() -> u64 {
    prefetch_budget(crate::resident::is_eligible(), crate::resident::pressure())
}

fn retained_budget() -> u64 {
    if crate::resident::host_memory_pressure() == crate::resident::Pressure::EmergencyEvict {
        return 0;
    }
    prefetch_budget(
        crate::resident::is_eligible(),
        crate::resident::vram_pressure(),
    )
}

fn staging_cost(key: PgpcKey) -> u64 {
    u64::from(key.raw_size).next_multiple_of(65536)
}

static STAGED_BYTES: AtomicU64 = AtomicU64::new(0);
// Distinguish submitted disk reads, checked output and actual host consumption.
static DS_READS: AtomicU64 = AtomicU64::new(0);
static DS_VERIFIED: AtomicU64 = AtomicU64::new(0);
static DS_READY: AtomicU64 = AtomicU64::new(0);
static FOREGROUND_COLD: AtomicU64 = AtomicU64::new(0);
static FOREGROUND_PENDING: AtomicU64 = AtomicU64::new(0);
static FOREGROUND_BYPASS: AtomicU64 = AtomicU64::new(0);
static WARM_REQUESTS: AtomicU64 = AtomicU64::new(0);
static QUARANTINE_SKIPS: AtomicU64 = AtomicU64::new(0);

struct StagingCharge(u64);

impl StagingCharge {
    fn reserve(primary: u64, zstd: u64, budget: u64) -> Option<Arc<Self>> {
        let bytes = primary.next_multiple_of(65536) + zstd.next_multiple_of(65536);
        STAGED_BYTES
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                (held + bytes <= budget).then_some(held + bytes)
            })
            .ok()?;
        Some(Arc::new(Self(bytes)))
    }
}

impl Drop for StagingCharge {
    fn drop(&mut self) {
        STAGED_BYTES.fetch_sub(self.0, Ordering::Relaxed);
    }
}

pub(crate) struct VerifiedSource {
    buffer: ID3D12Resource,
    offset: u64,
    _charge: Arc<StagingCharge>,
}
type PrefetchTicket = Arc<OnceLock<VerifiedSource>>;

struct PrefetchRequest {
    key: PgpcKey,
    ready: std::sync::Weak<OnceLock<VerifiedSource>>,
}

fn request_prefetch(
    tx: &mpsc::SyncSender<PrefetchRequest>,
    key: PgpcKey,
) -> Option<PrefetchTicket> {
    if key.raw_size == 0 || key.raw_size > MAX_PREFETCH_BYTES {
        return None;
    }
    let ticket = Arc::new(OnceLock::new());
    tx.try_send(PrefetchRequest {
        key,
        ready: Arc::downgrade(&ticket),
    })
    .ok()?;
    Some(ticket)
}

pub(crate) fn prepare_source(
    ticket: Option<PrefetchTicket>,
    reserve: impl FnOnce() -> Option<PieceFallback>,
) -> Option<(Option<PrefetchTicket>, Option<PieceFallback>)> {
    // Once published the source is immutable. Our strong ticket survives
    // worker eviction and owns its GPU allocation through submission.
    if ticket.as_ref().is_some_and(|t| t.get().is_some()) {
        return Some((ticket, None));
    }
    Some((ticket, Some(reserve()?)))
}

impl PieceDmaTransfer {
    /// OnceLock::get never waits for publication. Late, rejected or unsupported
    /// requests immediately use the already verified creation snapshot.
    pub(crate) fn source(&mut self) -> (ID3D12Resource, u64) {
        self.source_for(GLOBAL_PIECES.get().and_then(Option::as_deref))
    }

    fn source_for(&mut self, engine: Option<&HyperionPiecesEngine>) -> (ID3D12Resource, u64) {
        // Keep the ticket on the item for dma_routed to retire with this submission.
        if let Some(ready) = self.ready.as_ref()
            && let Some(source) = ready.get()
        {
            if let Some(engine) = engine {
                engine
                    .counters
                    .dstorage_hits
                    .fetch_add(1, Ordering::Relaxed);
                engine
                    .counters
                    .bytes_streamed
                    .fetch_add(u64::from(self.raw_size), Ordering::Relaxed);
            }
            return (source.buffer.clone(), source.offset);
        }
        self.ready = None;
        self.fallback.take().expect("host DMA reservation").stage()
    }
}

/// Allocates a dedicated single-batch DirectStorage-only `DEFAULT`-heap GPU buffer in
/// `D3D12_RESOURCE_STATE_COMMON` with `D3D12_RESOURCE_FLAG_NONE` (never shared across queues
/// and never aliased with `ALLOW_UNORDERED_ACCESS` piece stores).
fn create_ds_staging_buffer(
    device: &ID3D12Device,
    byte_size: u64,
) -> anyhow::Result<ID3D12Resource> {
    let aligned_size = byte_size.max(PGPC_ALIGN).next_multiple_of(PGPC_ALIGN);
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: aligned_size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut buf: Option<ID3D12Resource> = None;
    // SAFETY: Live `ID3D12Device` creating a dedicated `DEFAULT` staging buffer in `COMMON`.
    unsafe {
        device.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buf,
        )?;
    }
    buf.ok_or_else(|| anyhow::anyhow!("CreateCommittedResource(DEFAULT DS staging) returned None"))
}

/// Runtime telemetry snapshot for [`HyperionPiecesEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HyperionPiecesStatus {
    pub backend: PiecesBackendKind,
    pub pack_count: usize,
    pub total_entries: u64,
    pub total_pack_bytes: u64,
    pub dstorage_dll_loaded: bool,
    pub ds_zstd_queue: bool,
    pub requests_submitted: u64,
    pub dstorage_hits: u64,
    pub fallback_hits: u64,
    pub misses: u64,
    pub bytes_streamed: u64,
    pub errors: u64,
    pub verify_ok: u64,
    pub strict_mismatches: u64,
}

#[derive(Default)]
struct PiecesDmaCounters {
    requests_submitted: AtomicU64,
    dstorage_hits: AtomicU64,
    fallback_hits: AtomicU64,
    misses: AtomicU64,
    bytes_streamed: AtomicU64,
    errors: AtomicU64,
    verify_ok: AtomicU64,
    strict_mismatches: AtomicU64,
}

/// Lightweight dedicated D3D12 upload context used by [`HyperionPiecesEngine::enqueue_piece_dma`]
/// when executing the standalone cross-vendor CPU decompression/upload fallback.
struct CpuUploadContext {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    fence_seq: u64,
    pending: Option<Vec<ID3D12Resource>>,
}

// SAFETY: D3D12 interfaces are free-threaded; exclusive use of the allocator/list/fence_seq
// is serialized by the engine mutex for that context.
unsafe impl Send for CpuUploadContext {}

fn fence_complete(fence: &ID3D12Fence, target: u64) -> bool {
    // SAFETY: a null event requests a synchronous D3D12 fence wait. Check
    // completion explicitly, including the device-removed sentinel.
    unsafe {
        if fence.GetCompletedValue() < target {
            let _ =
                fence.SetEventOnCompletion(target, windows::Win32::Foundation::HANDLE::default());
        }
        let done = fence.GetCompletedValue();
        done != u64::MAX && done >= target
    }
}

type PayloadRange = (usize, usize, [u8; 32]);

fn verified_batch(errors: u64, readback: &[u8], ranges: &[PayloadRange]) -> bool {
    errors == 0
        && !ranges.is_empty()
        && ranges.iter().all(|&(offset, len, expected)| {
            len > 0
                && offset
                    .checked_add(len)
                    .and_then(|end| readback.get(offset..end))
                    .is_some_and(|data| blake3::hash(data).as_bytes() == &expected)
        })
}

impl CpuUploadContext {
    fn create(device: &ID3D12Device) -> anyhow::Result<Self> {
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        // SAFETY: Valid `ID3D12Device` creating a dedicated upload queue, allocator, list, and fence.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qdesc)?;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Self {
                queue,
                allocator,
                list,
                fence,
                fence_seq: 0,
                pending: None,
            })
        }
    }

    fn upload_bytes_to_buffer(
        &mut self,
        device: &ID3D12Device,
        data: &[u8],
        dest_resource: &ID3D12Resource,
        dest_offset: u64,
    ) -> anyhow::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let upload_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let upload_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: data.len() as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut upload_buf: Option<ID3D12Resource> = None;
        // SAFETY: Valid D3D12 UPLOAD committed buffer creation.
        unsafe {
            device.CreateCommittedResource(
                &upload_props,
                D3D12_HEAP_FLAG_NONE,
                &upload_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut upload_buf,
            )?;
        }
        let upload_buf = upload_buf
            .ok_or_else(|| anyhow::anyhow!("CreateCommittedResource(UPLOAD) returned None"))?;

        // Map UPLOAD staging buffer and copy decoded geometry payload.
        let mut mapped: *mut std::ffi::c_void = ptr::null_mut();
        // SAFETY: UPLOAD heap resource supports CPU mapping; copy strictly `data.len()` bytes.
        unsafe {
            upload_buf.Map(0, None, Some(&mut mapped))?;
            if mapped.is_null() {
                upload_buf.Unmap(0, None);
                anyhow::bail!("ID3D12Resource::Map returned null pointer");
            }
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
            upload_buf.Unmap(0, None);
        }

        self.copy_and_wait(
            &[(&upload_buf, 0, data.len() as u64)],
            dest_resource,
            dest_offset,
        )
    }

    fn copy_and_wait(
        &mut self,
        sources: &[(&ID3D12Resource, u64, u64)],
        dest: &ID3D12Resource,
        mut dest_offset: u64,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(self.pending.is_none(), "geometry copy queue is quarantined");
        // SAFETY: exclusive allocator and list. All source buffers are in
        // COMMON or GENERIC_READ and remain live until completion.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for &(src, offset, bytes) in sources {
                self.list
                    .CopyBufferRegion(dest, dest_offset, src, offset, bytes);
                dest_offset += bytes;
            }
            self.list.Close()?;
            let list: ID3D12CommandList = self.list.cast()?;
            self.fence_seq += 1;
            self.queue.ExecuteCommandLists(&[Some(list)]);
            if self.queue.Signal(&self.fence, self.fence_seq).is_err()
                || !fence_complete(&self.fence, self.fence_seq)
            {
                let mut held = vec![dest.clone()];
                held.extend(sources.iter().map(|(src, _, _)| (*src).clone()));
                self.pending = Some(held);
                anyhow::bail!("geometry copy completion unconfirmed");
            }
        }
        Ok(())
    }

    fn verify_staging(
        &mut self,
        device: &ID3D12Device,
        sources: &[(&ID3D12Resource, u64, u64)],
        ranges: &[PayloadRange],
        errors: impl FnOnce() -> u64,
    ) -> anyhow::Result<()> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_TYPE_READBACK, D3D12_RANGE, D3D12_RESOURCE_STATE_COPY_DEST,
        };
        let bytes: u64 = sources.iter().map(|s| s.2).sum();
        let len = usize::try_from(bytes)?;
        anyhow::ensure!(len > 0 && len <= isize::MAX as usize, "bad readback extent");
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        // SAFETY: both staging resources are ordinary buffers with identical
        // layout. Copy only their buffer description, never their heap type.
        let desc = D3D12_RESOURCE_DESC {
            Width: bytes,
            ..unsafe { sources[0].0.GetDesc() }
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: valid readback heap and buffer descriptor.
        unsafe {
            device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )?;
        }
        let readback = readback.ok_or_else(|| anyhow::anyhow!("missing geometry readback"))?;
        self.copy_and_wait(sources, &readback, 0)?;
        let status = errors();
        let mut ptr = ptr::null_mut();
        // SAFETY: GPU copy completed. The mapped range is exactly the combined
        // length, and all CPU reads finish before Unmap.
        let valid = unsafe {
            readback.Map(0, None, Some(&mut ptr))?;
            let valid = !ptr.is_null()
                && verified_batch(
                    status,
                    std::slice::from_raw_parts(ptr.cast::<u8>(), len),
                    ranges,
                );
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
            valid
        };
        anyhow::ensure!(valid, "geometry batch failed status or BLAKE3 verification");
        Ok(())
    }
}

/// Optional DirectStorage `1.4.0` + cross-vendor CPU fallback geometry pieces streaming engine.
pub struct HyperionPiecesEngine {
    backend: PiecesBackendKind,
    store: PiecePackStore,
    dstorage: Option<DirectStorageRuntime>,
    ds_codec: Option<Arc<DsCodecModule>>,
    /// Cached per-codec `IDStorageCompressionCodec` instances for CPU fallback decompression.
    codec_cache: Mutex<HashMap<PgpcCodec, DsCodecInstance>>,
    /// Latched when `IDStorageStatusArray` / `RetrieveErrorRecord` reports an async DS failure,
    /// cleanly demoting subsequent batches to CPU upload fallback without silent corruption.
    ds_demoted: AtomicBool,
    unconfirmed: Mutex<Vec<ID3D12Resource>>,
    overlapped_files: Mutex<HashMap<PathBuf, Arc<OverlappedFileHandle>>>,
    device: Option<ID3D12Device>,
    // Leave a failed verification queue, allocator and all unconfirmed
    // resources intact. Demotion uses an independent upload context.
    verification_ctx: Mutex<Option<CpuUploadContext>>,
    cpu_upload_ctx: Mutex<Option<CpuUploadContext>>,
    counters: PiecesDmaCounters,
    // Per mounted store. Never associate a ticket with an arena pointer or a previous mount.
    warm: TicketCache,
    // Immutable index, one flag per mounted key. A mismatch never takes a lock.
    quarantined: HashMap<PgpcKey, AtomicBool>,
    // Per-(PgpcKey, blake3_32) quarantine for corrupt on-disk entries (fast-gated by atomic flag).
    has_corrupt_digests: AtomicBool,
    corrupt_digests: Mutex<HashSet<(PgpcKey, [u8; 32])>>,
}

// SAFETY: `ID3D12Device`, `DirectStorageRuntime`, `DsCodecModule`, `DsCodecInstance`, and
// `OverlappedFileHandle` are free-threaded or strictly mutex-serialized.
unsafe impl Send for HyperionPiecesEngine {}
unsafe impl Sync for HyperionPiecesEngine {}

impl HyperionPiecesEngine {
    /// Returns a zero-overhead disabled engine (`backend = "none"`, `packs = 0`).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            backend: PiecesBackendKind::None,
            store: PiecePackStore::empty(),
            dstorage: None,
            ds_codec: None,
            codec_cache: Mutex::new(HashMap::new()),
            ds_demoted: AtomicBool::new(false),
            unconfirmed: Mutex::new(Vec::new()),
            overlapped_files: Mutex::new(HashMap::new()),
            device: None,
            verification_ctx: Mutex::new(None),
            cpu_upload_ctx: Mutex::new(None),
            counters: PiecesDmaCounters::default(),
            warm: Mutex::default(),
            quarantined: HashMap::new(),
            has_corrupt_digests: AtomicBool::new(false),
            corrupt_digests: Mutex::new(HashSet::new()),
        }
    }

    /// Initializes the engine optionally from `pieces_dir` and `device`, honoring
    /// `PEGASUS_HYPERION_PIECES` and `PEGASUS_HYPERION_FORCE_FALLBACK`.
    #[must_use]
    pub fn init_optional(pieces_dir: Option<&Path>, device: Option<&ID3D12Device>) -> Self {
        let force_fallback = pegasus_core::env::var("PEGASUS_HYPERION_FORCE_FALLBACK")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));
        Self::init_optional_with_options(pieces_dir, device, env_enabled(), force_fallback)
    }

    /// Deterministic constructor taking explicit `enabled` and `force_fallback` flags
    /// (preferred by unit tests so process environment never needs mutation).
    #[must_use]
    pub fn init_optional_with_options(
        pieces_dir: Option<&Path>,
        device: Option<&ID3D12Device>,
        enabled: bool,
        force_fallback: bool,
    ) -> Self {
        Self::init_optional_with_codec_control(pieces_dir, device, enabled, force_fallback, true)
    }

    /// Internal constructor allowing unit tests to deterministically simulate an environment
    /// with `dstorage.dll` and `DsCodecModule` completely absent (`allow_ds_codec = false`).
    #[must_use]
    pub(crate) fn init_optional_with_codec_control(
        pieces_dir: Option<&Path>,
        device: Option<&ID3D12Device>,
        enabled: bool,
        force_fallback: bool,
        allow_ds_codec: bool,
    ) -> Self {
        if !enabled {
            return Self::disabled();
        }
        let Some(dir) = pieces_dir else {
            return Self::disabled();
        };
        let store = match PiecePackStore::open_optional(dir) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    dir = %dir.display(),
                    error = %err,
                    "hyperion_pieces: failed scanning pieces directory; staying in zero-bake mode"
                );
                return Self::disabled();
            }
        };
        if store.is_empty() {
            return Self::disabled();
        }

        let dstorage = if !force_fallback && let Some(dev) = device {
            match DirectStorageRuntime::try_create_named(
                dev,
                1024,
                abi::DSTORAGE_STAGING_BUFFER_SIZE_32MB,
                c"PegasusVI-Hyperion-Pieces",
                c"PegasusVI-Hyperion-Pieces-Zstd",
            ) {
                Ok(rt) => Some(rt),
                Err(err) => {
                    tracing::info!(
                        error = %err,
                        packs = store.pack_count(),
                        "hyperion_pieces: dstorage.dll unavailable; checking cross-vendor CPU fallback"
                    );
                    None
                }
            }
        } else {
            None
        };

        let needs_ds_codec = store
            .packs()
            .iter()
            .any(|p| (p.header().flags & (FLAG_HAS_GDEFLATE | FLAG_HAS_ZSTD)) != 0);
        let ds_codec = if allow_ds_codec && needs_ds_codec {
            DsCodecModule::load().ok()
        } else {
            None
        };

        // If neither GPU DirectStorage nor `dstorage.dll` CPU codec is available, ignore
        // Zstd/GDeflate-only packs at mount time instead of wasting overlapped disk reads
        // and staging allocations on unservable compressed entries!
        if dstorage.is_none() && ds_codec.is_none() {
            let has_any_raw = store
                .packs()
                .iter()
                .any(|p| (p.header().flags & FLAG_HAS_RAW) != 0);
            if !has_any_raw {
                tracing::info!(
                    packs = store.pack_count(),
                    "hyperion_pieces: mounted .pgpc packs use Zstd/GDeflate and dstorage.dll is absent; staying in zero-bake mode"
                );
                return Self::disabled();
            }
        }

        let backend = if dstorage.is_some() {
            PiecesBackendKind::DirectStorageGpu
        } else {
            PiecesBackendKind::CpuFallback
        };

        let quarantined = store
            .packs()
            .iter()
            .flat_map(|p| p.entries())
            .map(|e| {
                (
                    PgpcKey::new(e.content_hash, e.raw_size, e.bind_flags),
                    AtomicBool::new(false),
                )
            })
            .collect();

        Self {
            backend,
            store,
            dstorage,
            ds_codec,
            codec_cache: Mutex::new(HashMap::new()),
            ds_demoted: AtomicBool::new(false),
            unconfirmed: Mutex::new(Vec::new()),
            overlapped_files: Mutex::new(HashMap::new()),
            device: device.cloned(),
            verification_ctx: Mutex::new(None),
            cpu_upload_ctx: Mutex::new(None),
            counters: PiecesDmaCounters::default(),
            warm: Mutex::default(),
            quarantined,
            has_corrupt_digests: AtomicBool::new(false),
            corrupt_digests: Mutex::new(HashSet::new()),
        }
    }

    /// Returns `true` when at least one valid `.pgpc` pack is mounted and enabled.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !matches!(self.backend, PiecesBackendKind::None)
    }

    /// Active backend kind (`None`, `DirectStorageGpu`, or `CpuFallback`).
    #[must_use]
    pub const fn backend(&self) -> PiecesBackendKind {
        self.backend
    }

    /// Number of valid `.pgpc` packs mounted.
    #[must_use]
    pub fn pack_count(&self) -> usize {
        self.store.pack_count()
    }

    /// Total unique indexable geometry piece entries.
    #[must_use]
    pub fn total_entries(&self) -> u64 {
        self.store.total_entries()
    }

    /// Underlying verified `.pgpc` pack store.
    #[must_use]
    pub const fn store(&self) -> &PiecePackStore {
        &self.store
    }

    /// Current runtime status and telemetry counters.
    #[must_use]
    pub fn status(&self) -> HyperionPiecesStatus {
        HyperionPiecesStatus {
            backend: self.backend,
            pack_count: self.store.pack_count(),
            total_entries: self.store.total_entries(),
            total_pack_bytes: self.store.total_bytes(),
            dstorage_dll_loaded: self.dstorage.is_some(),
            ds_zstd_queue: self
                .dstorage
                .as_ref()
                .is_some_and(DirectStorageRuntime::has_zstd_queue),
            requests_submitted: self.counters.requests_submitted.load(Ordering::Relaxed),
            dstorage_hits: self.counters.dstorage_hits.load(Ordering::Relaxed),
            fallback_hits: self.counters.fallback_hits.load(Ordering::Relaxed),
            misses: self.counters.misses.load(Ordering::Relaxed),
            bytes_streamed: self.counters.bytes_streamed.load(Ordering::Relaxed),
            errors: self.counters.errors.load(Ordering::Relaxed),
            verify_ok: self.counters.verify_ok.load(Ordering::Relaxed),
            strict_mismatches: self.counters.strict_mismatches.load(Ordering::Relaxed),
        }
    }

    /// Returns `true` when this engine can currently decode or GPU-DMA entries encoded with `codec`.
    #[must_use]
    pub fn can_serve_codec(&self, codec: PgpcCodec) -> bool {
        match codec {
            PgpcCodec::Raw => true,
            PgpcCodec::Zstd | PgpcCodec::GDeflate => {
                (!self.ds_demoted.load(Ordering::Acquire)
                    && self
                        .dstorage
                        .as_ref()
                        .is_some_and(|rt| rt.supports_pgpc_codec(codec)))
                    || self.ds_codec.is_some()
            }
        }
    }

    /// Polls any completed async `IDStorageStatusArray` slots and returns observed failure count.
    pub fn poll_dstorage_errors(&self) -> u64 {
        let Some(rt) = self.dstorage.as_ref() else {
            return 0;
        };
        let errs = rt.poll_completed_status_errors();
        if errs > 0 {
            self.counters.errors.fetch_add(errs, Ordering::Relaxed);
            self.ds_demoted.store(true, Ordering::Release);
            tracing::warn!(
                errors = errs,
                "hyperion_pieces: DirectStorage async error detected; demoting batch engine to CPU fallback"
            );
        }
        errs
    }

    /// O(1) lookup for a servable static geometry piece matching `key` (`content_hash`,
    /// `raw_size`, `bind_flags`). Skips entries whose codec has neither GPU DS nor CPU codec.
    #[must_use]
    pub fn lookup(&self, key: PgpcKey) -> Option<(&PgpcPack, &PgpcEntry)> {
        if !self.is_active() {
            return None;
        }
        let (pack, entry) = self.store.lookup_key(key)?;
        if self.counters.strict_mismatches.load(Ordering::Acquire) != 0
            && self
                .quarantined
                .get(&key)
                .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            QUARANTINE_SKIPS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let codec = entry.codec_kind().ok()?;
        self.can_serve_codec(codec).then_some((pack, entry))
    }

    /// Looks up `key` AND unconditionally verifies the full cryptographic 32-byte BLAKE3 digest
    /// against `source_bytes` (eliminating 768-byte sampled-hash collisions even when
    /// `PEGASUS_HYPERION_VERIFY` is unset).
    #[must_use]
    pub fn match_piece_verified(&self, key: PgpcKey, source_bytes: &[u8]) -> bool {
        let Some((_, entry)) = self.lookup(key) else {
            self.counters.misses.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        self.verify_source_matches(entry, source_bytes)
    }

    /// Verifies that live title `source_bytes` match `entry`'s `raw_size` and full 32-byte
    /// cryptographic BLAKE3 digest.
    pub fn verify_source_matches(&self, entry: &PgpcEntry, source_bytes: &[u8]) -> bool {
        if source_bytes.len() != entry.raw_size as usize {
            self.counters
                .strict_mismatches
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let actual = *blake3::hash(source_bytes).as_bytes();
        if actual == entry.blake3_32 {
            self.counters.verify_ok.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            // Only actual digest failures poison the sampled key, for this mount only.
            // Use atomic swap so concurrent threads racing on the same colliding key count once,
            // and evict any warm GPU staging ticket immediately to reclaim VRAM.
            let key = PgpcKey::new(entry.content_hash, entry.raw_size, entry.bind_flags);
            let newly_quarantined = self
                .quarantined
                .get(&key)
                .is_none_or(|flag| !flag.swap(true, Ordering::AcqRel));
            if let Ok(mut warm) = self.warm.try_lock() {
                warm.remove(&key);
            }
            if newly_quarantined {
                self.counters
                    .strict_mismatches
                    .fetch_add(1, Ordering::Release);
                tracing::warn!(
                    content_hash = format_args!("{:#018x}", entry.content_hash),
                    raw_size = entry.raw_size,
                    "hyperion_pieces: full BLAKE3 mismatch against title memory; quarantined sampled key and falling back to stock upload"
                );
            }
            false
        }
    }

    /// Exact full-BLAKE3 content-key lookup resolving genuine cached entries even when
    /// another unrelated buffer collided on the 768-byte sampled `(content_hash, raw_size)`
    /// key across packs, while rejecting any entry whose on-disk payload was quarantined corrupt.
    #[must_use]
    pub fn match_piece_by_digest(
        &self,
        key: PgpcKey,
        source_bytes: &[u8],
    ) -> Option<(&PgpcPack, &PgpcEntry)> {
        if !self.is_active() || source_bytes.len() != key.raw_size as usize {
            return None;
        }
        let actual_b3 = *blake3::hash(source_bytes).as_bytes();
        if self.has_corrupt_digests.load(Ordering::Acquire)
            && self
                .corrupt_digests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&(key, actual_b3))
        {
            QUARANTINE_SKIPS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let (pack, entry) = self.store.lookup_verified(key, &actual_b3)?;
        let codec = entry.codec_kind().ok()?;
        if !self.can_serve_codec(codec) {
            return None;
        }
        self.counters.verify_ok.fetch_add(1, Ordering::Relaxed);
        Some((pack, entry))
    }

    fn open_overlapped(&self, path: &Path) -> anyhow::Result<Arc<OverlappedFileHandle>> {
        let mut guard = self
            .overlapped_files
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(path) {
            return Ok(Arc::clone(existing));
        }
        let opened = Arc::new(OverlappedFileHandle::open(path)?);
        guard.insert(path.to_path_buf(), Arc::clone(&opened));
        Ok(opened)
    }

    /// Reads, decompresses (using a cached `DsCodecInstance` per codec), and BLAKE3-verifies
    /// the `.pgpc` entry matching `key` on CPU. Checks codec availability BEFORE any disk I/O.
    pub fn decode_piece_to_vec(&self, key: PgpcKey) -> anyhow::Result<Option<Vec<u8>>> {
        let Some((pack, entry)) = self.lookup(key) else {
            self.counters.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        };
        let codec = match entry.codec_kind() {
            Ok(c) => c,
            Err(e) => {
                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                anyhow::bail!("invalid .pgpc codec: {e}");
            }
        };
        // Check CPU codec availability BEFORE opening or reading any disk bytes!
        if codec != PgpcCodec::Raw && self.ds_codec.is_none() {
            self.counters.errors.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!(
                ".pgpc {} entry requires dstorage.dll codec for CPU fallback decode",
                codec.as_str()
            );
        }

        let handle = match self.open_overlapped(pack.path()) {
            Ok(h) => h,
            Err(e) => {
                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let mut stored = vec![0u8; entry.stored_size as usize];
        if let Err(e) = handle.read_exact_at(entry.payload_offset, &mut stored) {
            self.counters.errors.fetch_add(1, Ordering::Relaxed);
            return Err(e.into());
        }

        let decoded = match codec {
            PgpcCodec::Raw => {
                if stored.len() != entry.raw_size as usize {
                    self.counters.errors.fetch_add(1, Ordering::Relaxed);
                    anyhow::bail!("raw .pgpc entry length mismatch");
                }
                stored
            }
            PgpcCodec::Zstd | PgpcCodec::GDeflate => {
                let module = self.ds_codec.as_ref().expect("checked before disk I/O");
                let ds_fmt = codec.as_ds_codec().expect("Zstd/GDeflate");
                let mut cache = self.codec_cache.lock().unwrap_or_else(|e| e.into_inner());
                let inst = match cache.entry(codec) {
                    std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
                    std::collections::hash_map::Entry::Vacant(v) => {
                        match module.create_codec(ds_fmt, 1) {
                            Ok(created) => v.insert(created),
                            Err(e) => {
                                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                                anyhow::bail!("create_codec({}) failed: {e}", codec.as_str());
                            }
                        }
                    }
                };
                match inst.decompress_exact(&stored, entry.raw_size as usize) {
                    Ok(buf) => buf,
                    Err(e) => {
                        self.counters.errors.fetch_add(1, Ordering::Relaxed);
                        anyhow::bail!("{} decompress failed: {e}", codec.as_str());
                    }
                }
            }
        };

        let actual_b3 = *blake3::hash(&decoded).as_bytes();
        if actual_b3 != entry.blake3_32 {
            // Quarantine corrupt on-disk entries immediately on BOTH sampled-key and digest indexes
            // so future draws and `match_piece_by_digest` skip bad bytes cleanly.
            self.corrupt_digests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert((key, entry.blake3_32));
            self.has_corrupt_digests.store(true, Ordering::Release);
            if let Some(flag) = self.quarantined.get(&key)
                && !flag.swap(true, Ordering::AcqRel)
            {
                self.counters
                    .strict_mismatches
                    .fetch_add(1, Ordering::Release);
            }
            if let Ok(mut warm) = self.warm.try_lock() {
                warm.remove(&key);
            }
            self.counters.errors.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!(
                ".pgpc payload BLAKE3 checksum mismatch for hash {:#018x} ({} B)",
                entry.content_hash,
                entry.raw_size
            );
        }

        Ok(Some(decoded))
    }

    /// Streams a static geometry piece matching `key` directly into `(dest_resource, dest_offset)`
    /// via DirectStorage `1.4.0` `DSTORAGE_REQUEST_DESTINATION_BUFFER` (with monotonic `ID3D12Fence`
    /// completion), automatically falling back to cross-vendor CPU decompression + D3D12 upload
    /// if DirectStorage is absent or fails.
    pub fn enqueue_piece_dma(
        &self,
        key: PgpcKey,
        dest_resource: &ID3D12Resource,
        dest_offset: u64,
        bytes: u32,
    ) -> anyhow::Result<PieceDmaOutcome> {
        if !self.is_active() || bytes == 0 || key.raw_size != bytes {
            return Ok(PieceDmaOutcome::Miss);
        }
        let Some((pack, entry)) = self.lookup(key) else {
            self.counters.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(PieceDmaOutcome::Miss);
        };
        let codec = entry
            .codec_kind()
            .map_err(|e| anyhow::anyhow!("invalid .pgpc codec: {e}"))?;

        let mut unconfirmed_write = false;
        // Path A: DirectStorage 1.4.0 NVMe-to-VRAM DSTORAGE_REQUEST_DESTINATION_BUFFER DMA.
        if let Some(rt) = self.dstorage.as_ref()
            && !self.ds_demoted.load(Ordering::Acquire)
            && let Some(device) = self.device.as_ref()
            && rt.supports_pgpc_codec(codec)
            && entry.raw_size <= rt.staging_buffer_bytes()
        {
            let checked = (|| -> anyhow::Result<_> {
                let staging = create_ds_staging_buffer(device, u64::from(bytes))?;
                let result = rt.submit_buffer_dma_and_wait(
                    pack.path(),
                    entry.payload_offset,
                    entry.stored_size,
                    entry.raw_size,
                    codec,
                    &staging,
                    0,
                    entry.content_hash,
                );
                let marks = rt.fence_watermarks();
                let (done, submitted) = if codec == PgpcCodec::Zstd {
                    (marks.zstd_completed, marks.zstd_submitted)
                } else {
                    (marks.primary_completed, marks.primary_submitted)
                };
                if done == u64::MAX || done < submitted {
                    self.unconfirmed
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(staging);
                    anyhow::bail!("DirectStorage fence completion unconfirmed");
                }
                let fence = result?;
                let sources = [(&staging, 0, u64::from(bytes))];
                self.check_staging(device, &sources, &[(0, bytes as usize, entry.blake3_32)])?;
                // The final write uses the verification queue, too. If that
                // write is unconfirmed, never race it with another destination write.
                let mut guard = self
                    .verification_ctx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let ctx = guard.as_mut().expect("verified above");
                let result = ctx.copy_and_wait(&sources, dest_resource, dest_offset);
                unconfirmed_write = ctx.pending.is_some();
                result?;
                Ok(fence)
            })();
            match checked {
                Ok(fence_value) => {
                    self.counters
                        .requests_submitted
                        .fetch_add(1, Ordering::Relaxed);
                    self.counters.dstorage_hits.fetch_add(1, Ordering::Relaxed);
                    self.counters
                        .bytes_streamed
                        .fetch_add(u64::from(bytes), Ordering::Relaxed);
                    return Ok(PieceDmaOutcome::DirectStorageHit { fence_value, bytes });
                }
                Err(err) => {
                    self.ds_demoted.store(true, Ordering::Release);
                    self.counters.errors.fetch_add(1, Ordering::Relaxed);
                    if unconfirmed_write {
                        return Err(err);
                    }
                    tracing::warn!(
                        error = %err,
                        hash = format_args!("{:#018x}", entry.content_hash),
                        bytes,
                        "hyperion_pieces: DirectStorage buffer DMA failed; falling back to CPU upload"
                    );
                }
            }
        }

        // Path B: Cross-vendor CPU decompression + BLAKE3 verification + D3D12 UPLOAD copy.
        let Some(decoded) = self.decode_piece_to_vec(key)? else {
            return Ok(PieceDmaOutcome::Miss);
        };
        let device = self
            .device
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no D3D12 device attached for CPU fallback upload"))?;
        let mut ctx_guard = self
            .cpu_upload_ctx
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if ctx_guard.is_none() {
            *ctx_guard = Some(CpuUploadContext::create(device)?);
        }
        let ctx = ctx_guard.as_mut().expect("initialized above");
        ctx.upload_bytes_to_buffer(device, &decoded, dest_resource, dest_offset)?;
        self.counters
            .requests_submitted
            .fetch_add(1, Ordering::Relaxed);
        self.counters.fallback_hits.fetch_add(1, Ordering::Relaxed);
        self.counters
            .bytes_streamed
            .fetch_add(u64::from(bytes), Ordering::Relaxed);
        Ok(PieceDmaOutcome::CpuFallbackHit { bytes })
    }

    fn check_staging(
        &self,
        device: &ID3D12Device,
        sources: &[(&ID3D12Resource, u64, u64)],
        ranges: &[PayloadRange],
    ) -> anyhow::Result<()> {
        let mut guard = self
            .verification_ctx
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(CpuUploadContext::create(device)?);
        }
        guard
            .as_mut()
            .expect("initialized above")
            .verify_staging(device, sources, ranges, || {
                self.poll_dstorage_errors() | u64::from(self.ds_demoted.load(Ordering::Acquire))
            })
    }

    fn run_prefetch(&self, rx: mpsc::Receiver<PrefetchRequest>) {
        let Some(device) = self.device.as_ref() else {
            return;
        };
        // Shards are mounted in filename order. Entries inside each shard are hash-sorted.
        let mut keys = warm_pieces(self).fuse().peekable();
        let mut fifo = VecDeque::new();
        loop {
            let mut batch = Vec::with_capacity(PREFETCH_BATCH);
            let mut speculative = false;
            match rx.try_recv() {
                Ok(first) => batch.push(first),
                Err(mpsc::TryRecvError::Disconnected) => break,
                Err(mpsc::TryRecvError::Empty) => {
                    let ahead = current_budget()
                        .min(retained_budget())
                        .saturating_sub(DEMAND_BYTES)
                        .saturating_sub(STAGED_BYTES.load(Ordering::Relaxed));
                    if ahead != 0 && fifo.len() < WARM_SLOTS {
                        batch = warm_batch(&self.warm, &mut keys, ahead);
                        speculative = !batch.is_empty();
                        WARM_REQUESTS.fetch_add(batch.len() as u64, Ordering::Relaxed);
                    }
                    if batch.is_empty() {
                        match rx.recv_timeout(std::time::Duration::from_millis(250)) {
                            Ok(first) => batch.push(first),
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                }
            }
            // Pressure may have cleared or increased during recv_timeout. Recheck
            // both limits before eviction or dispatch, including idle timeouts.
            let keep = retained_budget();
            let budget = current_budget().min(keep);
            if !speculative {
                batch.extend(rx.try_iter().take(PREFETCH_BATCH - batch.len()));
                batch.retain(|r| r.ready.strong_count() != 0);
                let demand = budget != 0 && !batch.is_empty();
                let need = if demand {
                    batch.iter().map(|r| staging_cost(r.key)).sum::<u64>()
                } else {
                    0
                };
                // Only demand and pressure may evict. Submitted copies keep their
                // own pins, so evicting a ticket may not immediately free bytes.
                while STAGED_BYTES.load(Ordering::Relaxed) + need > keep
                    || (demand && fifo.len() >= WARM_SLOTS)
                {
                    let Some(key) = fifo.pop_front() else { break };
                    let old = self
                        .warm
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&key);
                    drop(old);
                }
            }
            if budget != 0 && !batch.is_empty() {
                self.prefetch_batch(device, &batch, if speculative { DEMAND_BYTES } else { 0 });
            }
            for req in &batch {
                let mut cache = self.warm.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ticket) = cache.get(&req.key)
                    && req.ready.ptr_eq(&Arc::downgrade(ticket))
                {
                    if ticket.get().is_some() {
                        fifo.push_back(req.key);
                    } else {
                        cache.remove(&req.key);
                    }
                }
            }
            if self.ds_demoted.load(Ordering::Acquire) {
                let old = std::mem::take(&mut *self.warm.lock().unwrap_or_else(|e| e.into_inner()));
                drop(old);
                break;
            }
        }
    }

    /// Worker only. At most 32 MiB including alignment per batch. Neither queue
    /// publishes a source until both queues and all payloads have passed.
    fn prefetch_batch(&self, device: &ID3D12Device, items: &[PrefetchRequest], reserve: u64) {
        let Some(rt) = self.dstorage.as_ref() else {
            return;
        };
        if self.ds_demoted.load(Ordering::Acquire) || self.poll_dstorage_errors() > 0 {
            return;
        }

        struct PlannedItem {
            idx: usize,
            file: *mut abi::IDStorageFile,
            payload_offset: u64,
            stored_size: u32,
            raw_size: u32,
            comp_fmt: u8,
            digest: [u8; 32],
            content_hash: u64,
            staging_offset: u64,
        }

        let mut primary_plan: Vec<PlannedItem> = Vec::new();
        let mut zstd_plan: Vec<PlannedItem> = Vec::new();
        let mut primary_total = 0u64;
        let mut zstd_total = 0u64;

        for (idx, item) in items.iter().enumerate() {
            let Some((pack, entry)) = self.lookup(item.key) else {
                self.counters.misses.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let Ok(codec) = entry.codec_kind() else {
                continue;
            };
            if !rt.supports_pgpc_codec(codec)
                || entry.raw_size != item.key.raw_size
                || entry.raw_size == 0
                || entry.raw_size > rt.staging_buffer_bytes()
            {
                continue;
            }
            let Ok(file) = rt.open_pack_file(pack.path()) else {
                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let comp_fmt = dstorage_compression_for_pgpc_codec(codec);
            if codec == PgpcCodec::Zstd {
                let staging_offset = zstd_total;
                let Some(next) = zstd_total
                    .checked_add(u64::from(entry.raw_size))
                    .map(|v| v.next_multiple_of(PGPC_ALIGN))
                else {
                    continue;
                };
                zstd_total = next;
                zstd_plan.push(PlannedItem {
                    idx,
                    file,
                    payload_offset: entry.payload_offset,
                    stored_size: entry.stored_size,
                    raw_size: entry.raw_size,
                    comp_fmt,
                    digest: entry.blake3_32,
                    content_hash: entry.content_hash,
                    staging_offset,
                });
            } else {
                let staging_offset = primary_total;
                let Some(next) = primary_total
                    .checked_add(u64::from(entry.raw_size))
                    .map(|v| v.next_multiple_of(PGPC_ALIGN))
                else {
                    continue;
                };
                primary_total = next;
                primary_plan.push(PlannedItem {
                    idx,
                    file,
                    payload_offset: entry.payload_offset,
                    stored_size: entry.stored_size,
                    raw_size: entry.raw_size,
                    comp_fmt,
                    digest: entry.blake3_32,
                    content_hash: entry.content_hash,
                    staging_offset,
                });
            }
        }

        let ds_count = primary_plan.len() + zstd_plan.len();
        if ds_count == 0 {
            return;
        }

        // Pre-validate BOTH queues and allocate dedicated staging buffers BEFORE any Submit()!
        if !rt.can_submit_batch(!primary_plan.is_empty(), !zstd_plan.is_empty()) {
            return;
        }

        // Recheck headroom here in case pressure changed while opening the files.
        let limit = current_budget().saturating_sub(reserve);
        let Some(charge) = StagingCharge::reserve(primary_total, zstd_total, limit) else {
            return;
        };
        let primary_staging = if !primary_plan.is_empty() {
            match create_ds_staging_buffer(device, primary_total) {
                Ok(buf) => Some(buf),
                Err(err) => {
                    self.counters.errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        error = %err,
                        bytes = primary_total,
                        "hyperion_pieces: failed allocating primary DirectStorage staging buffer; routing batch to CPU fallback"
                    );
                    return;
                }
            }
        } else {
            None
        };

        let zstd_staging = if !zstd_plan.is_empty() {
            match create_ds_staging_buffer(device, zstd_total) {
                Ok(buf) => Some(buf),
                Err(err) => {
                    self.counters.errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        error = %err,
                        bytes = zstd_total,
                        "hyperion_pieces: failed allocating Zstd DirectStorage staging buffer; routing batch to CPU fallback"
                    );
                    return;
                }
            }
        } else {
            None
        };

        let primary_reqs: Vec<abi::DStorageRequest> = if let Some(ref staging) = primary_staging {
            let raw_buf = staging.as_raw();
            primary_plan
                .iter()
                .map(|p| {
                    build_buffer_request(
                        p.file,
                        p.payload_offset,
                        p.stored_size,
                        p.raw_size,
                        p.comp_fmt,
                        raw_buf,
                        p.staging_offset,
                        p.content_hash,
                        ptr::null(),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

        let zstd_reqs: Vec<abi::DStorageRequest> = if let Some(ref staging) = zstd_staging {
            let raw_buf = staging.as_raw();
            zstd_plan
                .iter()
                .map(|p| {
                    build_buffer_request(
                        p.file,
                        p.payload_offset,
                        p.stored_size,
                        p.raw_size,
                        p.comp_fmt,
                        raw_buf,
                        p.staging_offset,
                        p.content_hash,
                        ptr::null(),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

        // SAFETY: Both resources are held until completion or quarantined if
        // unconfirmed. Only verified ranges are published into live tickets.
        match unsafe { rt.submit_buffer_batch_async(&primary_reqs, &zstd_reqs) } {
            Ok(DirectStorageSubmittedBatch { primary, zstd }) => {
                DS_READS.fetch_add(ds_count as u64, Ordering::Relaxed);
                // A queue wait alone orders the copy but cannot tell the host
                // which requests failed. Do not publish any copies or hits until
                // this batch's fences, error records and actual output agree.
                let mut sources = Vec::with_capacity(2);
                let mut ranges = Vec::with_capacity(ds_count);
                let mut base = 0usize;
                for (plan, buffer, total) in [
                    (&primary_plan, &primary_staging, primary_total),
                    (&zstd_plan, &zstd_staging, zstd_total),
                ] {
                    if let Some(buffer) = buffer {
                        sources.push((buffer, 0, total));
                        ranges.extend(plan.iter().map(|p| {
                            (
                                base + p.staging_offset as usize,
                                p.raw_size as usize,
                                p.digest,
                            )
                        }));
                        base += total as usize;
                    }
                }
                let complete = [primary.as_ref(), zstd.as_ref()]
                    .into_iter()
                    .flatten()
                    .all(|(fence, mark)| fence_complete(fence, *mark));
                let checked = if complete {
                    self.check_staging(device, &sources, &ranges)
                } else {
                    let mut held = self.unconfirmed.lock().unwrap_or_else(|e| e.into_inner());
                    held.extend(sources.iter().map(|(src, _, _)| (*src).clone()));
                    Err(anyhow::anyhow!(
                        "DirectStorage fence completion unconfirmed"
                    ))
                };
                if let Err(err) = checked {
                    self.ds_demoted.store(true, Ordering::Release);
                    self.counters.errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(%err, ds_count, "geometry batch rejected before routing");
                    return;
                }
                self.counters
                    .requests_submitted
                    .fetch_add(ds_count as u64, Ordering::Relaxed);
                DS_VERIFIED.fetch_add(ds_count as u64, Ordering::Relaxed);
                for (plan, staging) in
                    [(&primary_plan, primary_staging), (&zstd_plan, zstd_staging)]
                {
                    let Some(staging) = staging else { continue };
                    for p in plan {
                        if let Some(ready) = items[p.idx].ready.upgrade()
                            && ready
                                .set(VerifiedSource {
                                    buffer: staging.clone(),
                                    offset: p.staging_offset,
                                    _charge: charge.clone(),
                                })
                                .is_ok()
                        {
                            DS_READY.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            Err(err) => {
                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    error = %err,
                    count = ds_count,
                    "hyperion_pieces: DirectStorage batch submit failed; routing batch to CPU fallback"
                );
            }
        }
    }

    /// Notes one CPU-fallback upload completed via `Host::route_pieces`.
    #[inline]
    pub(crate) fn note_host_fallback_hit(&self, bytes: u32) {
        self.counters
            .requests_submitted
            .fetch_add(1, Ordering::Relaxed);
        self.counters.fallback_hits.fetch_add(1, Ordering::Relaxed);
        self.counters
            .bytes_streamed
            .fetch_add(u64::from(bytes), Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Opt-In Static Geometry Piece Capture Recorder (`PEGASUS_HYPERION_PIECES_RECORD_DIR`)
// ---------------------------------------------------------------------------

const RECORDER_MAX_SHARD_ENTRIES: usize = 512;
const RECORDER_MAX_SHARD_BYTES: usize = 8 << 20;
const RECORDER_CHANNEL_BOUND: usize = 2;
const SESSION_LIMIT: u64 = 256 << 20;
const INSTALLED_LIMIT: u64 = 4 << 30;
const DISK_RESERVE: u64 = 8 << 30;
const MAX_SESSION_KEYS: usize = 32768;

fn learning_enabled(dir: &Path, enabled: bool) -> bool {
    enabled && dir.join("learn.enabled").is_file()
}

fn can_install(free: u64, installed: u64, bytes: u64) -> bool {
    bytes <= free.saturating_sub(DISK_RESERVE)
        && bytes <= INSTALLED_LIMIT.saturating_sub(installed)
        && bytes > 0
}

fn check_output_dir(dir: &Path) -> anyhow::Result<()> {
    use std::os::windows::fs::MetadataExt;
    for ancestor in dir.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        match std::fs::symlink_metadata(ancestor) {
            Ok(m) => anyhow::ensure!(
                m.is_dir() && m.file_attributes() & 0x400 == 0,
                "invalid geometry cache directory"
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn check_space(dir: &Path, bytes: u64) -> anyhow::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<_> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0u64;
    // SAFETY: live NUL-terminated path and writable output. Other outputs are optional.
    let ok = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut free,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    anyhow::ensure!(ok != 0, "cannot measure geometry cache volume");
    let mut installed = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry
            .path()
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("pgpc"))
        {
            installed = installed.saturating_add(entry.metadata()?.len());
        }
    }
    anyhow::ensure!(
        can_install(free, installed, bytes),
        "geometry cache budget exhausted"
    );
    Ok(())
}

// The general baker replaces its destination. Give it a fresh private directory,
// then publish only a fully decoded, verified file with no replacement allowed.
fn install_shard(
    path: &Path,
    batch: &[PieceBakeInput],
    codec: PgpcCodec,
    digest: [u8; 32],
) -> anyhow::Result<pegasus_hyperion::PieceBakeReport> {
    use std::fs;
    use std::os::windows::ffi::OsStrExt;
    let dir = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("no cache directory"))?;
    check_output_dir(dir)?;
    fs::create_dir_all(dir)?;
    let raw: u64 = batch.iter().map(|i| i.data.len() as u64).sum();
    check_space(dir, raw * 2 + (1 << 20))?;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let stage = dir.join(format!(
        ".learning-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&stage)?;
    let tmp = stage.join("pending");
    let result = (|| -> anyhow::Result<_> {
        let mut report =
            bake_piece_pack(batch, &tmp, codec, CompressionLevel::Default, digest, None)?;
        let verified = pegasus_hyperion::verify_piece_pack(&tmp, None)?;
        anyhow::ensure!(
            verified.verified_entries as usize == batch.len()
                && verified.file_bytes == report.file_bytes,
            "incomplete geometry shard"
        );
        check_output_dir(dir)?;
        check_space(dir, report.file_bytes)?;
        let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
        let (src, dst) = (wide(&tmp), wide(path));
        // SAFETY: both paths remain NUL terminated and live through this call.
        // MoveFileW on the same volume fails if another session won this name.
        if unsafe { windows_sys::Win32::Storage::FileSystem::MoveFileW(src.as_ptr(), dst.as_ptr()) }
            == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        report.path = path.to_owned();
        Ok(report)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    let _ = fs::remove_dir(&stage);
    result
}

enum CaptureWorkerMsg {
    WriteShard {
        path: PathBuf,
        codec: PgpcCodec,
        shard_index: u32,
        batch: Vec<PieceBakeInput>,
        reply: Option<mpsc::Sender<anyhow::Result<Option<PathBuf>>>>,
    },
    FlushBarrier(mpsc::Sender<anyhow::Result<Option<PathBuf>>>),
    Shutdown,
}

/// Scans `out_dir` for existing `captured_pieces_NNNN.pgpc` shards and returns the next unused
/// monotonic shard index (`max_existing + 1`, or `0` if none exist) so sessions never overwrite
/// prior captures.
fn next_capture_shard_index(out_dir: &Path) -> u32 {
    let Ok(entries) = std::fs::read_dir(out_dir) else {
        return 0;
    };
    let mut max_idx: Option<u32> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if let Some(stem) = s
            .strip_prefix("captured_pieces_")
            .and_then(|rest| rest.strip_suffix(".pgpc"))
            && let Ok(num) = stem.parse::<u32>()
        {
            max_idx = Some(max_idx.map_or(num, |cur| cur.max(num)));
        }
    }
    max_idx.map_or(0, |m| m.saturating_add(1))
}

/// Opt-in deduplicating geometry piece capture recorder that disqualifies colliding
/// `(content_hash, raw_size)` keys and offloads `.pgpc` shard baking/writing onto a dedicated
/// bounded background worker thread so `pieces::make` never stalls on disk I/O.
pub struct PieceCaptureRecorder {
    out_dir: PathBuf,
    codec: PgpcCodec,
    shard_index: u32,
    /// `Some((blake3_32, bind_flags))` for unique seen keys; `None` once disqualified by a collision.
    seen: HashMap<(u64, u32), Option<([u8; 32], u16)>>,
    pending: Vec<PieceBakeInput>,
    pending_bytes: usize,
    session_bytes: u64,
    previous: PiecePackStore,
    total_recorded: u64,
    disqualified_collisions: u64,
    dropped_batches: u64,
    flushed_packs: Arc<AtomicU32>,
    tx: Option<mpsc::SyncSender<CaptureWorkerMsg>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl PieceCaptureRecorder {
    /// Creates a recorder targeting `out_dir` using `codec`, scanning existing shards so
    /// `shard_index` starts at `max_existing + 1`, and spawning a bounded background writer thread.
    #[must_use]
    pub fn new(out_dir: PathBuf, codec: PgpcCodec) -> Self {
        let shard_index = next_capture_shard_index(&out_dir);
        let previous =
            PiecePackStore::open_optional(&out_dir).unwrap_or_else(|_| PiecePackStore::empty());
        let flushed_packs = Arc::new(AtomicU32::new(0));
        let flushed_bg = Arc::clone(&flushed_packs);
        let (tx, rx) = mpsc::sync_channel::<CaptureWorkerMsg>(RECORDER_CHANNEL_BOUND);

        let worker = std::thread::Builder::new()
            .name("hyperion-pieces-capture".into())
            .spawn(move || {
                let mut last_path: Option<PathBuf> = None;
                while let Ok(msg) = rx.recv() {
                    match msg {
                        CaptureWorkerMsg::WriteShard {
                            path,
                            codec,
                            shard_index,
                            batch,
                            reply,
                        } => {
                            let digest =
                                *blake3::hash(format!("capture-shard-{shard_index}").as_bytes())
                                    .as_bytes();
                            let res = install_shard(&path, &batch, codec, digest)
                                .map(|report| {
                                    flushed_bg.fetch_add(1, Ordering::Release);
                                    last_path = Some(report.path.clone());
                                    tracing::info!(
                                        path = %report.path.display(),
                                        entries = report.entry_count,
                                        bytes = report.file_bytes,
                                        codec = report.effective_codec.as_str(),
                                        "hyperion_pieces: flushed captured geometry pack"
                                    );
                                    Some(report.path)
                                })
                                .map_err(|err| {
                                    tracing::warn!(
                                        path = %path.display(),
                                        error = %err,
                                        "hyperion_pieces: failed writing captured geometry shard"
                                    );
                                    anyhow::anyhow!(err)
                                });
                            if let Some(reply_tx) = reply {
                                let _ = reply_tx.send(res);
                            }
                        }
                        CaptureWorkerMsg::FlushBarrier(reply_tx) => {
                            let _ = reply_tx.send(Ok(last_path.clone()));
                        }
                        CaptureWorkerMsg::Shutdown => break,
                    }
                }
            })
            .ok();

        Self {
            out_dir,
            codec,
            shard_index,
            seen: HashMap::new(),
            pending: Vec::new(),
            pending_bytes: 0,
            session_bytes: 0,
            previous,
            total_recorded: 0,
            disqualified_collisions: 0,
            dropped_batches: 0,
            flushed_packs,
            tx: worker.is_some().then_some(tx),
            worker,
        }
    }

    /// Records a unique static geometry slice `(content_hash, bind_flags, bytes)`:
    /// - Identical `(blake3_32, bind_flags)` duplicates are skipped.
    /// - Conflicting payloads sharing `(content_hash, raw_size)` permanently disqualify the key
    ///   (matching `PiecePackStore`'s collision guard) and purge any pending entry for that key.
    /// - When pending shard limits are reached, dispatches non-blockingly to the background writer.
    pub fn record(&mut self, content_hash: u64, bind_flags: u16, bytes: &[u8]) {
        let Ok(raw_size) = u32::try_from(bytes.len()) else {
            return;
        };
        if raw_size == 0
            || raw_size > MAX_PREFETCH_BYTES
            || self.seen.len() >= MAX_SESSION_KEYS
            || self.session_bytes.saturating_add(u64::from(raw_size)) > SESSION_LIMIT
            || pegasus_hyperion::compute_piece_content_hash(bytes, bind_flags) != content_hash
        {
            return;
        }
        let b3 = *blake3::hash(bytes).as_bytes();
        let key = (content_hash, raw_size);
        if self.previous.is_conflicting_key(content_hash, raw_size) {
            self.seen.insert(key, None);
            return;
        }
        if let Some((_, prev_entry)) = self.previous.lookup(content_hash, raw_size) {
            if prev_entry.blake3_32 == b3 && prev_entry.bind_flags == bind_flags {
                return;
            }
            // Cross-session sampled-key collision against an existing shard!
            if !matches!(self.seen.get(&key), Some(None)) {
                self.seen.insert(key, None);
                self.disqualified_collisions = self.disqualified_collisions.saturating_add(1);
                tracing::warn!(
                    content_hash = format_args!("{content_hash:#018x}"),
                    raw_size,
                    "hyperion_pieces: disqualified cross-session colliding capture key against prior pack"
                );
            }
            return;
        }
        match self.seen.get(&key) {
            Some(None) => return, // Already disqualified by a prior hash collision.
            Some(Some((prev_b3, prev_bind))) if *prev_b3 == b3 && *prev_bind == bind_flags => {
                return;
            }
            Some(Some(_)) => {
                // Collision detected! Permanently disqualify key and remove any pending copy.
                self.seen.insert(key, None);
                self.disqualified_collisions = self.disqualified_collisions.saturating_add(1);
                let mut removed_bytes = 0usize;
                self.pending.retain(|item| {
                    let matches_key =
                        item.content_hash == content_hash && item.data.len() == bytes.len();
                    if matches_key {
                        removed_bytes = removed_bytes.saturating_add(item.data.len());
                    }
                    !matches_key
                });
                self.pending_bytes = self.pending_bytes.saturating_sub(removed_bytes);
                tracing::warn!(
                    content_hash = format_args!("{content_hash:#018x}"),
                    raw_size,
                    "hyperion_pieces: disqualified colliding capture key"
                );
                return;
            }
            None => {
                self.seen.insert(key, Some((b3, bind_flags)));
            }
        }

        if self.pending_bytes + bytes.len() > RECORDER_MAX_SHARD_BYTES {
            self.enqueue_pending_async();
        }
        self.session_bytes += u64::from(raw_size);
        self.pending_bytes = self.pending_bytes.saturating_add(bytes.len());
        self.pending.push(PieceBakeInput::with_explicit_hash(
            content_hash,
            bind_flags,
            bytes.to_vec(),
        ));
        self.total_recorded = self.total_recorded.saturating_add(1);

        if self.pending.len() >= RECORDER_MAX_SHARD_ENTRIES
            || self.pending_bytes >= RECORDER_MAX_SHARD_BYTES
        {
            self.enqueue_pending_async();
        }
    }

    fn enqueue_pending_async(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let batch = std::mem::take(&mut self.pending);
        self.pending_bytes = 0;
        let idx = self.shard_index;
        self.shard_index = self.shard_index.saturating_add(1);
        let path = self.out_dir.join(format!("captured_pieces_{idx:04}.pgpc"));
        if let Some(ref tx) = self.tx {
            match tx.try_send(CaptureWorkerMsg::WriteShard {
                path: path.clone(),
                codec: self.codec,
                shard_index: idx,
                batch,
                reply: None,
            }) {
                Ok(()) => {}
                Err(mpsc::TrySendError::Full(_)) => {
                    self.dropped_batches = self.dropped_batches.saturating_add(1);
                    tracing::warn!(
                        path = %path.display(),
                        dropped_batches = self.dropped_batches,
                        "hyperion_pieces: capture worker queue full; dropping shard to avoid stalling pieces::make"
                    );
                }
                Err(mpsc::TrySendError::Disconnected(_)) => {
                    self.dropped_batches = self.dropped_batches.saturating_add(1);
                    tracing::warn!(
                        path = %path.display(),
                        "hyperion_pieces: capture worker disconnected; dropping shard"
                    );
                }
            }
        } else {
            self.dropped_batches = self.dropped_batches.saturating_add(1);
        }
    }

    /// Flushes all pending recorded pieces and drains any previously enqueued background shards
    /// cleanly to disk before returning.
    pub fn flush(&mut self) -> anyhow::Result<Option<PathBuf>> {
        if !self.pending.is_empty() {
            let batch = std::mem::take(&mut self.pending);
            self.pending_bytes = 0;
            let idx = self.shard_index;
            self.shard_index = self.shard_index.saturating_add(1);
            let path = self.out_dir.join(format!("captured_pieces_{idx:04}.pgpc"));
            if let Some(ref tx) = self.tx {
                let (reply_tx, reply_rx) = mpsc::channel();
                tx.send(CaptureWorkerMsg::WriteShard {
                    path,
                    codec: self.codec,
                    shard_index: idx,
                    batch,
                    reply: Some(reply_tx),
                })
                .map_err(|_| anyhow::anyhow!("capture worker channel closed"))?;
                return reply_rx
                    .recv()
                    .map_err(|_| anyhow::anyhow!("capture worker exited before flushing"))?;
            }
            anyhow::bail!("capture writer unavailable");
        }

        if let Some(ref tx) = self.tx {
            let (reply_tx, reply_rx) = mpsc::channel();
            if tx.send(CaptureWorkerMsg::FlushBarrier(reply_tx)).is_ok() {
                return reply_rx
                    .recv()
                    .map_err(|_| anyhow::anyhow!("capture worker exited during flush barrier"))?;
            }
        }
        Ok(None)
    }

    #[must_use]
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    #[must_use]
    pub const fn disqualified_collisions(&self) -> u64 {
        self.disqualified_collisions
    }

    #[must_use]
    pub const fn next_shard_index(&self) -> u32 {
        self.shard_index
    }

    #[must_use]
    pub fn total_flushed_packs(&self) -> u32 {
        self.flushed_packs.load(Ordering::Acquire)
    }
}

impl Drop for PieceCaptureRecorder {
    fn drop(&mut self) {
        if let Err(err) = self.flush() {
            tracing::warn!(
                error = %err,
                "hyperion_pieces: capture recorder flush on Drop failed"
            );
        }
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(CaptureWorkerMsg::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Process-Wide Global Runtime & Fast-Reject Hooks
// ---------------------------------------------------------------------------

/// Single-instruction lock-free fast-reject flag: `false` when `packs == 0` (Zero-Bake default!).
static PIECES_ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORDER_ACTIVE: AtomicBool = AtomicBool::new(false);

static PREFETCH: OnceLock<mpsc::SyncSender<PrefetchRequest>> = OnceLock::new();
static GLOBAL_PIECES: OnceLock<Option<Arc<HyperionPiecesEngine>>> = OnceLock::new();
static GLOBAL_RECORDER: OnceLock<CaptureSession> = OnceLock::new();

/// Single relaxed atomic check indicating whether `.pgpc` packs are mounted and active.
/// `false` in Zero-Bake default mode (`0 ns` overhead on `pieces::make`).
#[inline]
#[must_use]
pub fn is_active() -> bool {
    PIECES_ACTIVE.load(Ordering::Relaxed)
}

/// Single relaxed atomic check indicating whether opt-in geometry capture recording is active.
#[inline]
#[must_use]
pub fn recording_enabled() -> bool {
    RECORDER_ACTIVE.load(Ordering::Relaxed)
}

/// Initializes the process-wide Hyperion pieces engine right after host D3D12 device creation.
///
/// Zero-Bake default: when `<cache_dir>/hyperion/pieces/` is absent or contains `0` `.pgpc`
/// packs, returns immediately in `0 ms` with `backend="none"`, `packs=0`, and `PIECES_ACTIVE=false`.
pub fn init_global(device: &ID3D12Device) {
    let _ = GLOBAL_PIECES.get_or_init(|| {
        if !env_enabled() {
            tracing::info!(
                backend = "none",
                packs = 0,
                "hyperion_pieces: disabled via PEGASUS_HYPERION_PIECES=0"
            );
            return None;
        }

        let pieces_dir = if let Some(custom) =
            pegasus_core::env::var_os("PEGASUS_HYPERION_PIECES_DIR")
            && !custom.is_empty()
        {
            Some(PathBuf::from(custom))
        } else {
            pegasus_core::Config::load()
                .ok()
                .map(|cfg| cfg.cache_dir.join("hyperion").join("pieces"))
        };

        let record_dir = pegasus_core::env::var_os("PEGASUS_HYPERION_PIECES_RECORD_DIR")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                pieces_dir
                    .clone()
                    .filter(|d| learning_enabled(d, env_enabled()))
            });
        if let Some(out) = record_dir {
            let codec = pegasus_core::env::var("PEGASUS_HYPERION_PIECES_RECORD_CODEC")
                .ok()
                .and_then(|s| PgpcCodec::parse_name(&s))
                .unwrap_or(PgpcCodec::Raw);
            match CaptureSession::start(out.clone(), codec) {
                Ok(session) => {
                    let _ = GLOBAL_RECORDER.set(session);
                    RECORDER_ACTIVE.store(true, Ordering::Release);
                    tracing::info!(dir = %out.display(), codec = codec.as_str(),
                        "hyperion_pieces: static geometry learning enabled");
                }
                Err(error) => tracing::warn!(%error, "hyperion_pieces: learning unavailable"),
            }
        }

        let Some(dir) = pieces_dir.as_ref() else {
            tracing::debug!(
                backend = "none",
                packs = 0,
                "hyperion_pieces: zero-bake default (no pieces directory configured)"
            );
            return None;
        };
        if !dir.is_dir() {
            tracing::debug!(
                backend = "none",
                packs = 0,
                "hyperion_pieces: zero-bake default (0 .pgpc packs)"
            );
            return None;
        }

        let engine = Arc::new(HyperionPiecesEngine::init_optional(Some(dir), Some(device)));
        if !engine.is_active() {
            tracing::debug!(
                backend = "none",
                packs = 0,
                "hyperion_pieces: zero-bake default (0 valid .pgpc packs)"
            );
            return None;
        }

        tracing::info!(
            backend = engine.backend().as_str(),
            packs = engine.pack_count(),
            entries = engine.total_entries(),
            ds_zstd_queue = engine.status().ds_zstd_queue,
            "hyperion_pieces: optional DirectStorage geometry engine ready"
        );
        if engine.backend() == PiecesBackendKind::DirectStorageGpu {
            let (tx, rx) = mpsc::sync_channel(DEMAND_SLOTS);
            let worker = Arc::clone(&engine);
            match std::thread::Builder::new()
                .name("pgpc-verify".into())
                .spawn(move || worker.run_prefetch(rx))
            {
                Ok(_) => {
                    let _ = PREFETCH.set(tx);
                }
                Err(error) => {
                    tracing::warn!(%error, "geometry verifier unavailable, using snapshots")
                }
            }
        }
        PIECES_ACTIVE.store(true, Ordering::Release);
        Some(engine)
    });
}

/// Returns current status of the global Hyperion pieces engine, or a `None`-backend zero snapshot.
#[must_use]
pub fn global_status() -> HyperionPiecesStatus {
    if let Some(Some(engine)) = GLOBAL_PIECES.get() {
        engine.status()
    } else {
        HyperionPiecesStatus {
            backend: PiecesBackendKind::None,
            pack_count: 0,
            total_entries: 0,
            total_pack_bytes: 0,
            dstorage_dll_loaded: false,
            ds_zstd_queue: false,
            requests_submitted: 0,
            dstorage_hits: 0,
            fallback_hits: 0,
            misses: 0,
            bytes_streamed: 0,
            errors: 0,
            verify_ok: 0,
            strict_mismatches: 0,
        }
    }
}

/// The snapshot owns the exact bytes verified at creation. The arena can be
/// rewritten or released before the host drains the queue.
pub(crate) struct PieceFallback {
    bytes: Vec<u8>,
    upload: ID3D12Resource,
    offset: u64,
    mapped: *mut u8,
}

impl PieceFallback {
    /// # Safety
    /// The upload must own an exclusive writable mapping at mapped for bytes.len()
    /// bytes until this reservation is staged or dropped.
    pub(crate) unsafe fn new(
        bytes: Vec<u8>,
        upload: ID3D12Resource,
        offset: u64,
        mapped: *mut u8,
    ) -> Self {
        Self {
            bytes,
            upload,
            offset,
            mapped,
        }
    }

    pub(crate) fn stage(self) -> (ID3D12Resource, u64) {
        // SAFETY: the host reserves a unique persistent mapping as large as the
        // snapshot before enqueue. Only the consuming submission writes it.
        unsafe { ptr::copy_nonoverlapping(self.bytes.as_ptr(), self.mapped, self.bytes.len()) };
        crate::bar_memory::flush_wc();
        if let Some(Some(engine)) = GLOBAL_PIECES.get() {
            engine.note_host_fallback_hit(self.bytes.len() as u32);
        }
        (self.upload, self.offset)
    }
}

/// Streams `source_memory[..len]` through a 32 KiB stack buffer into BLAKE3 with zero
/// heap allocations, eliminating multi-megabyte `vec![0; len]` alloc + zero-fill churn
/// whenever the DirectStorage GPU DMA ticket is already resident.
fn verify_source_streaming(
    engine: &HyperionPiecesEngine,
    entry: &PgpcEntry,
    source_memory: usize,
    len: usize,
) -> bool {
    if len != entry.raw_size as usize {
        engine
            .counters
            .strict_mismatches
            .fetch_add(1, Ordering::Relaxed);
        return false;
    }
    const CHUNK: usize = 32 * 1024;
    let mut buf = [0u8; CHUNK];
    let mut hasher = blake3::Hasher::new();
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(CHUNK);
        if !crate::safecopy::copy_known((source_memory + off) as *const u8, buf.as_mut_ptr(), take)
        {
            return false;
        }
        hasher.update(&buf[..take]);
        off += take;
    }
    let actual = *hasher.finalize().as_bytes();
    if actual == entry.blake3_32 {
        engine.counters.verify_ok.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        let key = PgpcKey::new(entry.content_hash, entry.raw_size, entry.bind_flags);
        let newly_quarantined = engine
            .quarantined
            .get(&key)
            .is_none_or(|flag| !flag.swap(true, Ordering::AcqRel));
        if let Ok(mut warm) = engine.warm.try_lock() {
            warm.remove(&key);
        }
        if newly_quarantined {
            engine
                .counters
                .strict_mismatches
                .fetch_add(1, Ordering::Release);
            tracing::warn!(
                content_hash = format_args!("{:#018x}", entry.content_hash),
                raw_size = entry.raw_size,
                "hyperion_pieces: full BLAKE3 mismatch against title memory; quarantined sampled key and falling back to stock upload"
            );
        }
        false
    }
}

/// Copies `len` bytes from `source_memory` into a freshly allocated `Vec<u8>` in one pass
/// without an upfront zero-fill pass.
fn copy_snapshot_uninit(source_memory: usize, len: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(len);
    if !crate::safecopy::copy_known(source_memory as *const u8, bytes.as_mut_ptr(), len) {
        return None;
    }
    // SAFETY: `safecopy::copy_known` returned `true`, initializing all `len` bytes.
    unsafe { bytes.set_len(len) };
    Some(bytes)
}

/// Verifies title geometry memory against a mounted `.pgpc` pack entry and prepares its
/// DirectStorage or host-upload transfer source.
///
/// When a DirectStorage GPU DMA ticket for `key` is already resident in `warm`, verifies
/// the full 32-byte BLAKE3 digest via zero-allocation stack streaming (`0` heap allocs,
/// `0` zero-fill bandwidth, `100%` collision safety). Only allocates a snapshot when a
/// fallback upload reservation is actually required.
pub(crate) fn match_and_prepare_global_piece(
    key: PgpcKey,
    source_memory: usize,
    reserve: impl FnOnce(Vec<u8>) -> Option<PieceFallback>,
) -> Option<(Option<PrefetchTicket>, Option<PieceFallback>)> {
    if !is_active() || key.raw_size == 0 || source_memory < 0x10000 {
        return None;
    }
    let engine = GLOBAL_PIECES.get()?.as_ref()?;
    let len = key.raw_size as usize;
    if let Some((_, entry)) = engine.lookup(key) {
        // Fast path: check if an already-resident GPU DMA ticket exists without queueing new I/O.
        let ready_ticket = engine
            .warm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .filter(|t| t.get().is_some())
            .cloned();
        if let Some(ticket) = ready_ticket {
            return verify_source_streaming(engine, entry, source_memory, len)
                .then_some((Some(ticket), None));
        }
        let bytes = copy_snapshot_uninit(source_memory, len)?;
        if !engine.verify_source_matches(entry, &bytes) {
            return None;
        }
        let ticket = prefetch_global(key);
        return prepare_source(ticket, || reserve(bytes));
    }
    // Cross-pack sampled-key collision path: verify exact full BLAKE3 via `match_piece_by_digest`
    // while `prefetch_global` bypasses un-unique keys so verified snapshot uploads stay 100% exact!
    if engine
        .store()
        .is_conflicting_key(key.content_hash, key.raw_size)
    {
        let bytes = copy_snapshot_uninit(source_memory, len)?;
        if engine.match_piece_by_digest(key, &bytes).is_some() {
            let ticket = prefetch_global(key);
            return prepare_source(ticket, || reserve(bytes));
        }
    }
    engine.counters.misses.fetch_add(1, Ordering::Relaxed);
    None
}

const CAPTURE_IN_FLIGHT: u64 = 16 << 20;
static CAPTURE_BYTES: AtomicU64 = AtomicU64::new(0);
static CAPTURE_DROPPED: AtomicU64 = AtomicU64::new(0);
static CAPTURE_ACCEPTED: AtomicU64 = AtomicU64::new(0);
static CAPTURE_INSTALLED: AtomicU64 = AtomicU64::new(0);

/// Owned at creation, used for the original upload and never re-read from the
/// arena. The charge covers all placement threads and the pending worker queue.
pub(crate) struct CaptureSnapshot {
    key: PgpcKey,
    pub(crate) bytes: Vec<u8>,
}

impl Drop for CaptureSnapshot {
    fn drop(&mut self) {
        CAPTURE_BYTES.fetch_sub(self.bytes.len() as u64, Ordering::Relaxed);
    }
}

fn should_skip_capture_for_engine(engine: Option<&HyperionPiecesEngine>, key: PgpcKey) -> bool {
    // Check `engine.lookup(key)` (not raw `store.lookup`), so quarantined or colliding keys
    // are NOT suppressed and can flow cleanly into `PieceCaptureRecorder::record` for disqualification!
    engine.is_some_and(|e| e.lookup(key).is_some())
}

pub(crate) fn capture_snapshot(key: PgpcKey, memory: usize) -> Option<CaptureSnapshot> {
    if key.raw_size == 0
        || key.raw_size > MAX_PREFETCH_BYTES
        || memory < 0x10000
        || memory.checked_add(key.raw_size as usize).is_none()
        || should_skip_capture_for_engine(GLOBAL_PIECES.get().and_then(Option::as_deref), key)
    {
        return None;
    }
    let size = u64::from(key.raw_size);
    if CAPTURE_BYTES
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
            (held + size <= CAPTURE_IN_FLIGHT).then_some(held + size)
        })
        .is_err()
    {
        CAPTURE_DROPPED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let mut sample = CaptureSnapshot {
        key,
        bytes: vec![0; size as usize],
    };
    crate::safecopy::copy_known(
        memory as *const u8,
        sample.bytes.as_mut_ptr(),
        size as usize,
    )
    .then_some(sample)
}

struct CaptureSession {
    input: Mutex<Option<mpsc::SyncSender<CaptureSnapshot>>>,
    done: Mutex<mpsc::Receiver<anyhow::Result<Option<PathBuf>>>>,
    completion: OnceLock<Result<Option<PathBuf>, String>>,
}

impl CaptureSession {
    fn start(dir: PathBuf, codec: PgpcCodec) -> anyhow::Result<Self> {
        check_output_dir(&dir)?;
        std::fs::create_dir_all(&dir)?;
        check_space(&dir, 1 << 20)?;
        let (tx, rx) = mpsc::sync_channel::<CaptureSnapshot>(128);
        let (finish, done) = mpsc::channel();
        std::thread::Builder::new()
            .name("pgpc-learn".into())
            .spawn(move || {
                let mut writer = PieceCaptureRecorder::new(dir, codec);
                for sample in rx {
                    if !sample.bytes.iter().all(|b| *b == sample.bytes[0]) {
                        writer.record(
                            sample.key.content_hash,
                            sample.key.bind_flags,
                            &sample.bytes,
                        );
                    }
                    CAPTURE_ACCEPTED.store(writer.total_recorded(), Ordering::Relaxed);
                    if writer.session_bytes >= SESSION_LIMIT
                        || writer.seen.len() >= MAX_SESSION_KEYS
                    {
                        RECORDER_ACTIVE.store(false, Ordering::Release);
                        break;
                    }
                }
                let result = writer.flush();
                CAPTURE_INSTALLED.store(writer.total_flushed_packs().into(), Ordering::Relaxed);
                CAPTURE_DROPPED.fetch_add(writer.dropped_batches, Ordering::Relaxed);
                let _ = finish.send(result);
            })?;
        Ok(Self {
            input: Mutex::new(Some(tx)),
            done: Mutex::new(done),
            completion: OnceLock::new(),
        })
    }

    fn submit(&self, sample: CaptureSnapshot) {
        let sent = self
            .input
            .try_lock()
            .ok()
            .is_some_and(|input| input.as_ref().is_some_and(|tx| tx.try_send(sample).is_ok()));
        if !sent {
            CAPTURE_DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn close(&self) -> anyhow::Result<Option<PathBuf>> {
        // Closing intake only signals the writer. Every shutdown path must
        // wait for the same terminal outcome before it can exit the process.
        self.completion
            .get_or_init(|| {
                drop(self.input.lock().unwrap_or_else(|e| e.into_inner()).take());
                self.done
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .map_err(|e| format!("geometry flush: {e}"))?
                    .map_err(|e| format!("{e:#}"))
            })
            .clone()
            .map_err(anyhow::Error::msg)
    }
}

pub(crate) fn submit_placed_piece(sample: CaptureSnapshot) {
    if let Some(session) = GLOBAL_RECORDER.get() {
        session.submit(sample);
    }
}

/// Close intake before draining. No placement waits for compression, I/O, or exit.
pub fn flush_recorded_pieces() -> anyhow::Result<Option<PathBuf>> {
    RECORDER_ACTIVE.store(false, Ordering::Release);
    let result = GLOBAL_RECORDER
        .get()
        .map_or(Ok(None), CaptureSession::close);
    if let Err(error) = &result {
        tracing::warn!(%error, "hyperion_pieces: capture flush failed");
    }
    if GLOBAL_RECORDER.get().is_some() || is_active() {
        report_totals();
    }
    result
}

fn report_totals() {
    let st = global_status();
    tracing::info!(
        backend = st.backend.as_str(),
        packs = st.pack_count,
        entries = st.total_entries,
        accepted = CAPTURE_ACCEPTED.load(Ordering::Relaxed),
        installed = CAPTURE_INSTALLED.load(Ordering::Relaxed),
        dropped = CAPTURE_DROPPED.load(Ordering::Relaxed),
        ds_reads = DS_READS.load(Ordering::Relaxed),
        ds_verified = DS_VERIFIED.load(Ordering::Relaxed),
        ds_ready = DS_READY.load(Ordering::Relaxed),
        warm_requests = WARM_REQUESTS.load(Ordering::Relaxed),
        foreground_cold = FOREGROUND_COLD.load(Ordering::Relaxed),
        foreground_pending = FOREGROUND_PENDING.load(Ordering::Relaxed),
        foreground_bypass = FOREGROUND_BYPASS.load(Ordering::Relaxed),
        quarantine_skips = QUARANTINE_SKIPS.load(Ordering::Relaxed),
        staged_bytes = STAGED_BYTES.load(Ordering::Relaxed),
        ds_hits = st.dstorage_hits,
        fb_hits = st.fallback_hits,
        misses = st.misses,
        matched = st.verify_ok,
        mismatches = st.strict_mismatches,
        bytes_streamed = st.bytes_streamed,
        errors = st.errors,
        "hyperion_pieces: geometry session totals"
    );
}

type TicketCache = Mutex<HashMap<PgpcKey, PrefetchTicket>>;

fn warm_pieces(engine: &HyperionPiecesEngine) -> impl Iterator<Item = PgpcKey> + '_ {
    engine
        .store()
        .packs()
        .iter()
        .flat_map(|p| p.entries())
        .filter_map(|entry| {
            let key = PgpcKey::new(entry.content_hash, entry.raw_size, entry.bind_flags);
            (key.raw_size != 0
                && key.raw_size <= MAX_PREFETCH_BYTES
                && engine.lookup(key).is_some())
            .then_some(key)
        })
}

// The worker itself produces its idle batches. It cannot fill or wait on the
// bounded demand channel. Install a strong ticket before starting the read.
fn warm_batch(
    cache: &TicketCache,
    keys: &mut std::iter::Peekable<impl Iterator<Item = PgpcKey>>,
    mut remaining: u64,
) -> Vec<PrefetchRequest> {
    let mut batch = Vec::with_capacity(PREFETCH_BATCH);
    while let Some(&key) = keys.peek() {
        // Per-entry rounding bounds both queues even when their codecs differ.
        let cost = staging_cost(key);
        let mut warm = cache.lock().unwrap_or_else(|e| e.into_inner());
        if warm.len() >= WARM_SLOTS || cost > remaining {
            break;
        }
        keys.next();
        if let std::collections::hash_map::Entry::Vacant(slot) = warm.entry(key) {
            remaining -= cost;
            let ticket = slot.insert(Arc::new(OnceLock::new()));
            batch.push(PrefetchRequest {
                key,
                ready: Arc::downgrade(ticket),
            });
            if batch.len() == PREFETCH_BATCH {
                break;
            }
        }
    }
    batch
}

fn prefetch_with_warm(
    cache: &TicketCache,
    tx: &mpsc::SyncSender<PrefetchRequest>,
    key: PgpcKey,
    allow_read: bool,
) -> Option<PrefetchTicket> {
    let mut warm = cache.try_lock().ok()?;
    if let Some(ticket) = warm.get(&key) {
        if ticket.get().is_none() {
            FOREGROUND_PENDING.fetch_add(1, Ordering::Relaxed);
        }
        return Some(ticket.clone());
    }
    FOREGROUND_COLD.fetch_add(1, Ordering::Relaxed);
    if !allow_read || warm.len() >= MAX_TICKETS {
        return None;
    }
    let ticket = request_prefetch(tx, key)?;
    warm.insert(key, ticket.clone());
    Some(ticket)
}

pub(crate) fn prefetch_global(key: PgpcKey) -> Option<PrefetchTicket> {
    let engine = GLOBAL_PIECES.get()?.as_ref()?;
    let tx = PREFETCH.get()?;
    if engine.lookup(key).is_none() {
        FOREGROUND_BYPASS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if retained_budget() != 0
        && !engine.ds_demoted.load(Ordering::Acquire)
        && let Some(ticket) = prefetch_with_warm(&engine.warm, tx, key, current_budget() != 0)
    {
        return Some(ticket);
    }
    FOREGROUND_BYPASS.fetch_add(1, Ordering::Relaxed);
    None
}

// ---------------------------------------------------------------------------
// Periodic Structured Telemetry (`INFO pegasus_gpu::hyperion_pieces:`)
// ---------------------------------------------------------------------------

static PREV_DS_HITS: AtomicU64 = AtomicU64::new(0);
static PREV_FB_HITS: AtomicU64 = AtomicU64::new(0);
static PREV_MISSES: AtomicU64 = AtomicU64::new(0);
static PREV_BYTES: AtomicU64 = AtomicU64::new(0);

/// Emits one periodic structured `INFO pegasus_gpu::hyperion_pieces:` telemetry line
/// every 5-second frame-meter window ONLY when `.pgpc` packs are active (Zero-Bake stays silent!).
pub(crate) fn report_line(frames: f64) {
    if !is_active() {
        return;
    }
    let Some(Some(engine)) = GLOBAL_PIECES.get() else {
        return;
    };
    let st = engine.status();
    if st.pack_count == 0 {
        return;
    }
    let denom = frames.max(1.0);
    let ds_delta = st
        .dstorage_hits
        .saturating_sub(PREV_DS_HITS.swap(st.dstorage_hits, Ordering::Relaxed));
    let fb_delta = st
        .fallback_hits
        .saturating_sub(PREV_FB_HITS.swap(st.fallback_hits, Ordering::Relaxed));
    let miss_delta = st
        .misses
        .saturating_sub(PREV_MISSES.swap(st.misses, Ordering::Relaxed));
    let bytes_delta = st
        .bytes_streamed
        .saturating_sub(PREV_BYTES.swap(st.bytes_streamed, Ordering::Relaxed));

    let mb_total = st.bytes_streamed as f64 / (1024.0 * 1024.0);
    let mb_win = bytes_delta as f64 / (1024.0 * 1024.0);
    let hits_pf = (ds_delta + fb_delta) as f64 / denom;

    tracing::info!(
        target: "pegasus_gpu::hyperion_pieces",
        backend = st.backend.as_str(),
        packs = st.pack_count,
        entries = st.total_entries,
        ds_reads = DS_READS.load(Ordering::Relaxed),
        ds_verified = DS_VERIFIED.load(Ordering::Relaxed),
        ds_ready = DS_READY.load(Ordering::Relaxed),
        warm_requests = WARM_REQUESTS.load(Ordering::Relaxed),
        foreground_cold = FOREGROUND_COLD.load(Ordering::Relaxed),
        foreground_pending = FOREGROUND_PENDING.load(Ordering::Relaxed),
        foreground_bypass = FOREGROUND_BYPASS.load(Ordering::Relaxed),
        quarantine_skips = QUARANTINE_SKIPS.load(Ordering::Relaxed),
        staged_bytes = STAGED_BYTES.load(Ordering::Relaxed),
        hits_pf = format_args!("{hits_pf:.2}/f"),
        ds_hits = st.dstorage_hits,
        fb_hits = st.fallback_hits,
        misses = st.misses,
        miss_win = miss_delta,
        mb_win = format_args!("{mb_win:.2}"),
        mb_total = format_args!("{mb_total:.1}"),
        errors = st.errors,
        strict_mismatches = st.strict_mismatches,
        "hyperion_pieces: backend={} packs={} entries={} ds_hits={} fb_hits={} misses={} streamed={mb_total:.1} MiB errors={} mismatches={}",
        st.backend.as_str(),
        st.pack_count,
        st.total_entries,
        st.dstorage_hits,
        st.fallback_hits,
        st.misses,
        st.errors,
        st.strict_mismatches,
    );
}

#[cfg(test)]
mod hyperion_pieces_tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pegasus_hyperion::{
        CompressionLevel, PgpcCodec, PgpcKey, PieceBakeInput, bake_piece_pack,
        compute_piece_content_hash,
    };

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "pegasus-gpu-hpieces-{tag}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_mesh_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add(((i / 16).wrapping_mul(31) ^ (i & 0xF)) as u8))
            .collect()
    }

    #[test]
    fn fallback_writes_verified_snapshot_after_arena_reuse() {
        let mut original = vec![1, 2, 3, 4];
        let mut target = [0u8; 4];
        let upload = crate::host::fake_resource::stand_in(0x4000);
        // SAFETY: target lives through staging and covers the entire snapshot.
        let fallback =
            unsafe { PieceFallback::new(original.clone(), upload, 16, target.as_mut_ptr()) };
        original.fill(0);
        let (tx, rx) = mpsc::sync_channel(1);
        let mut item = PieceDmaTransfer {
            ready: request_prefetch(&tx, PgpcKey::new(1, 4, 1)),
            dest: crate::host::fake_resource::stand_in(0x5000),
            dest_offset: 0,
            raw_size: 4,
            is_reserved: false,
            is_shared: true,
            fallback: Some(fallback),
            address: 1,
            making: 1,
            seq: 1,
        };
        let (_, offset) = item.source();
        assert!(rx.recv().unwrap().ready.upgrade().is_none());
        assert_eq!(offset, 16);
        assert_eq!(target, [1, 2, 3, 4]);
    }

    #[test]
    fn verified_ticket_survives_eviction_without_reserving_cpu_upload() {
        let key = PgpcKey::new(12, 8192, 1);
        let (tx, rx) = mpsc::sync_channel(1);
        let cache = TicketCache::default();
        let pending = prefetch_with_warm(&cache, &tx, key, true).unwrap();
        assert!(prepare_source(Some(pending), || None).is_none());
        let request = rx.try_recv().unwrap();
        let verified = request.ready.upgrade().unwrap();
        assert!(
            verified
                .set(VerifiedSource {
                    buffer: crate::host::fake_resource::stand_in(0x6000),
                    offset: 256,
                    _charge: Arc::new(StagingCharge(0)),
                })
                .is_ok()
        );
        drop(verified);
        let other = PgpcKey::new(13, 8192, 1);
        assert!(prefetch_with_warm(&cache, &tx, other, false).is_none());
        let ticket = prefetch_with_warm(&cache, &tx, key, false).expect("reuse without new I/O");
        cache.lock().unwrap().clear();
        let (source, fallback) = prepare_source(Some(ticket), || None).expect("GPU only");
        assert!(fallback.is_none());
        assert_eq!(source.unwrap().get().unwrap().offset, 256);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn speculative_batch_preserves_demand_bytes_and_resumes_at_first_unread_key() {
        let cache = TicketCache::default();
        let mut keys = (1..=8).map(|i| PgpcKey::new(i, 4 << 20, 1)).peekable();
        let batch = warm_batch(&cache, &mut keys, 5 << 20);
        assert_eq!(batch.len(), 1);
        assert!(warm_batch(&cache, &mut keys, 65535).is_empty());
        assert_eq!(
            warm_batch(&cache, &mut keys, 4 << 20)[0].key.content_hash,
            2
        );
    }

    #[test]
    fn full_cache_rejects_uncached_demand_without_queueing() {
        let (tx, rx) = mpsc::sync_channel(1);
        let cache = TicketCache::default();
        for i in 0..MAX_TICKETS {
            cache
                .lock()
                .unwrap()
                .insert(PgpcKey::new(i as u64, 8192, 1), Arc::default());
        }
        let key = PgpcKey::new(u64::MAX, 8192, 1);
        assert!(prefetch_with_warm(&cache, &tx, key, true).is_none());
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn prefetch_is_ready_only_bounded_and_abandons_late_work() {
        let (tx, rx) = mpsc::sync_channel(1);
        let key = PgpcKey::new(7, 1024, 1);
        let ticket = request_prefetch(&tx, key).unwrap();
        assert!(ticket.get().is_none());
        assert!(request_prefetch(&tx, key).is_none());
        let request = rx.recv().unwrap();
        drop(ticket);
        assert!(request.ready.upgrade().is_none());
        assert!(request_prefetch(&tx, PgpcKey::new(8, u32::MAX, 1)).is_none());
        assert!(rx.try_recv().is_err());
        use crate::resident::Pressure;
        assert_eq!(prefetch_budget(false, Pressure::Normal), 32 << 20);
        assert!(prefetch_budget(true, Pressure::Normal) >= 256 << 20);
        assert_eq!(prefetch_budget(true, Pressure::SoftCapped), 0);
        assert_eq!(prefetch_budget(false, Pressure::EmergencyEvict), 0);
        let charge = StagingCharge::reserve(PREFETCH_BUDGET - 65536, 1, PREFETCH_BUDGET).unwrap();
        assert!(StagingCharge::reserve(1, 0, PREFETCH_BUDGET).is_none());
        drop(charge);
        assert!(StagingCharge::reserve(1, 0, PREFETCH_BUDGET).is_some());
    }

    #[test]
    fn same_batch_error_or_corrupt_readback_rejects_the_entire_batch() {
        let expected = *blake3::hash(b"mesh").as_bytes();
        let ranges = [(0, 4, expected), (8, 4, expected)];
        assert!(verified_batch(0, b"mesh....mesh", &ranges));
        assert!(!verified_batch(1, b"mesh....mesh", &ranges));
        assert!(!verified_batch(0, b"mesh....mesH", &ranges));
        assert!(!verified_batch(0, b"mesh....mes", &ranges));
    }

    #[test]
    fn zero_bake_fast_reject_and_kill_switch_env_parser() {
        // 1. Env parser defaults ON, rejects 0/off/false/no cleanly.
        assert!(parse_hyperion_pieces_env(None));
        assert!(parse_hyperion_pieces_env(Some("")));
        assert!(parse_hyperion_pieces_env(Some("1")));
        assert!(parse_hyperion_pieces_env(Some("on")));
        assert!(parse_hyperion_pieces_env(Some("true")));
        for off in ["0", "off", "OFF", "false", "False", "no", " NO "] {
            assert!(!parse_hyperion_pieces_env(Some(off)), "failed for {off:?}");
        }

        // 2. Zero-Bake default: missing/empty dir => backend="none", packs=0, !is_active().
        let dir = TempDir::new("zero-bake");
        let missing = dir.0.join("missing");
        let eng_missing =
            HyperionPiecesEngine::init_optional_with_options(Some(&missing), None, true, false);
        assert!(!eng_missing.is_active());
        assert_eq!(eng_missing.backend(), PiecesBackendKind::None);
        assert_eq!(eng_missing.backend().as_str(), "none");
        assert_eq!(eng_missing.pack_count(), 0);
        assert!(eng_missing.lookup(PgpcKey::new(1, 64, 0)).is_none());

        let eng_empty =
            HyperionPiecesEngine::init_optional_with_options(Some(&dir.0), None, true, false);
        assert!(!eng_empty.is_active());
        assert_eq!(eng_empty.backend(), PiecesBackendKind::None);

        // 3. Kill-switch (`enabled=false`) disables even when valid `.pgpc` packs exist on disk!
        let mesh = make_mesh_bytes(4096, 0x22);
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh)],
            &dir.0.join("geom.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x11; 32],
            None,
        )
        .unwrap();
        let eng_killed =
            HyperionPiecesEngine::init_optional_with_options(Some(&dir.0), None, false, false);
        assert!(!eng_killed.is_active());
        assert_eq!(eng_killed.backend(), PiecesBackendKind::None);
        assert_eq!(eng_killed.pack_count(), 0);
    }

    #[test]
    fn learning_marker_and_budgets_fail_closed() {
        let dir = TempDir::new("marker");
        assert!(!learning_enabled(&dir.0, true));
        fs::write(dir.0.join("learn.enabled"), b"ignored").unwrap();
        assert!(learning_enabled(&dir.0, true));
        assert!(!learning_enabled(&dir.0, false));
        assert!(!can_install(0, 0, 8192));
        assert!(!can_install(u64::MAX, u64::MAX, 8192));
        assert!(!can_install(u64::MAX, 0, u64::MAX));
        assert!(can_install(20 << 30, 0, 8192));
        let mut writer = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        writer.session_bytes = SESSION_LIMIT - 1;
        let mesh = make_mesh_bytes(8192, 12);
        writer.record(compute_piece_content_hash(&mesh, 1), 1, &mesh);
        assert!(writer.flush().unwrap().is_none());
    }

    #[test]
    fn learning_close_shares_an_unfinished_flush_with_concurrent_callers() {
        let (input, drain) = mpsc::sync_channel(1);
        let (finish, done) = mpsc::channel();
        let session = CaptureSession {
            input: Mutex::new(Some(input)),
            done: Mutex::new(done),
            completion: OnceLock::new(),
        };
        let expected = Some(PathBuf::from("verified.pgpc"));
        std::thread::scope(|scope| {
            let first = scope.spawn(|| session.close().unwrap());
            // The worker observes intake closing but has not completed its write.
            assert!(matches!(
                drain.recv_timeout(std::time::Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Disconnected)
            ));
            let (started, waiting) = mpsc::channel();
            let shared = &session;
            let second = scope.spawn(move || {
                started.send(()).unwrap();
                shared.close().unwrap()
            });
            waiting.recv().unwrap();
            finish.send(Ok(expected.clone())).unwrap();
            assert_eq!(first.join().unwrap(), expected);
            assert_eq!(second.join().unwrap(), expected);
        });
        assert_eq!(session.close().unwrap(), expected);
    }

    #[test]
    fn learning_reuses_unfinished_warm_ticket_without_a_second_request() {
        let (tx, rx) = mpsc::sync_channel(2);
        let key = PgpcKey::new(9, 8192, 1);
        let warm = Mutex::new(HashMap::from([(key, request_prefetch(&tx, key).unwrap())]));
        let pending = rx.recv().unwrap();
        let guard = warm.lock().unwrap();
        assert!(prefetch_with_warm(&warm, &tx, key, true).is_none());
        drop(guard);
        let ticket = prefetch_with_warm(&warm, &tx, key, true).unwrap();
        assert!(ticket.get().is_none());
        assert!(pending.ready.ptr_eq(&Arc::downgrade(&ticket)));
        assert!(rx.try_recv().is_err());
        drop(ticket); // first submission fell back before verification finished
        let retry = prefetch_with_warm(&warm, &tx, key, true).unwrap();
        assert!(pending.ready.ptr_eq(&Arc::downgrade(&retry)));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn learning_prefetches_beyond_first_channel_of_small_pieces() {
        let dir = TempDir::new("lookahead");
        let mut recorder = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        for seed in 0..96 {
            let bytes = make_mesh_bytes(8192, seed);
            recorder.record(compute_piece_content_hash(&bytes, 1), 1, &bytes);
        }
        recorder.flush().unwrap().unwrap();
        drop(recorder);
        let engine =
            HyperionPiecesEngine::init_optional_with_options(Some(&dir.0), None, true, true);
        assert_eq!(engine.total_entries(), 96);
        let mut keys = warm_pieces(&engine).peekable();
        let mut requested = 0;
        loop {
            let batch = warm_batch(&engine.warm, &mut keys, PREFETCH_BUDGET);
            if batch.is_empty() {
                break;
            }
            assert!(batch.len() <= PREFETCH_BATCH);
            requested += batch.len();
        }
        assert_eq!(requested, 96);
        assert!(
            warm_batch(
                &engine.warm,
                &mut warm_pieces(&engine).peekable(),
                PREFETCH_BUDGET
            )
            .is_empty()
        );
    }

    #[test]
    fn learning_skips_previous_session_and_misidentified_content() {
        let dir = TempDir::new("learn");
        let mesh = make_mesh_bytes(16384, 36);
        let hash = compute_piece_content_hash(&mesh, 1);
        let mut first = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        first.record(hash, 1, &mesh);
        let path = first.flush().unwrap().unwrap();
        drop(first);
        assert_eq!(
            pegasus_hyperion::verify_piece_pack(&path, None)
                .unwrap()
                .verified_entries,
            1
        );
        let mut second = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        second.record(hash, 1, &mesh);
        second.record(hash ^ 1, 1, &mesh);
        assert_eq!(second.total_recorded(), 0);
        assert!(second.flush().unwrap().is_none());
        assert_eq!(
            PiecePackStore::open_optional(&dir.0).unwrap().pack_count(),
            1
        );
    }

    #[test]
    fn learning_never_replaces_a_concurrent_install() {
        let dir = TempDir::new("no-clobber");
        let mut writer = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        let mesh = make_mesh_bytes(8192, 17);
        writer.record(compute_piece_content_hash(&mesh, 2), 2, &mesh);
        let path = dir.0.join("captured_pieces_0000.pgpc");
        fs::write(&path, b"other session").unwrap();
        let result = writer.flush();
        assert_eq!(fs::metadata(&path).unwrap().len(), 13);
        assert_eq!(fs::read(path).unwrap(), b"other session");
        assert!(result.is_err());
    }

    #[test]
    fn cpu_fallback_decode_strict_verification_and_capture_recorder_roundtrip() {
        let dir = TempDir::new("fallback-strict");
        let mesh_a = make_mesh_bytes(16_384, 0x41);
        let mesh_b = make_mesh_bytes(1_536, 0x7B);

        // Verify exact content-hash parity between `pegasus_hyperion::compute_piece_content_hash`
        // and `pegasus_gpu::pieces::sample_piece_hash`.
        let h_hyperion = compute_piece_content_hash(&mesh_a, 0x01);
        let h_pieces =
            crate::pieces::sample_piece_hash_for_test(mesh_a.as_ptr() as usize, mesh_a.len(), 0x01)
                .expect("readable mesh buffer");
        assert_eq!(
            h_hyperion, h_pieces,
            "content hash algorithms must match bit-for-bit"
        );

        // Record pieces via opt-in `PieceCaptureRecorder` and flush via background worker.
        let mut recorder = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        recorder.record(h_hyperion, 0x01, &mesh_a);
        recorder.record(h_hyperion, 0x01, &mesh_a); // identical duplicate deduplicated
        recorder.record(compute_piece_content_hash(&mesh_b, 0x02), 0x02, &mesh_b);
        assert_eq!(recorder.total_recorded(), 2);
        let shard_path = recorder.flush().unwrap().expect("flushed shard");
        assert!(shard_path.is_file());
        assert_eq!(recorder.total_flushed_packs(), 1);
        assert_eq!(
            shard_path.file_name().unwrap().to_str().unwrap(),
            "captured_pieces_0000.pgpc"
        );

        // Second session recorder scans existing shards and starts at `0001` (never overwrites!).
        let mut recorder2 = PieceCaptureRecorder::new(dir.0.clone(), PgpcCodec::Raw);
        assert_eq!(recorder2.next_shard_index(), 1);
        // Colliding `(content_hash, raw_size)` with different interior bytes disqualifies key!
        let mut colliding_a = make_mesh_bytes(8192, 0x11);
        let mut colliding_b = colliding_a.clone();
        colliding_b[2048] ^= 0xFF; // identical head/mid/tail 768 B windows!
        let ch_coll = compute_piece_content_hash(&colliding_a, 0x05);
        assert_eq!(ch_coll, compute_piece_content_hash(&colliding_b, 0x05));
        recorder2.record(ch_coll, 0x05, &colliding_a);
        recorder2.record(ch_coll, 0x05, &colliding_b);
        assert_eq!(recorder2.disqualified_collisions(), 1);
        // Subsequent sightings of the disqualified key are ignored; nothing remains pending!
        colliding_a[2049] ^= 0x01;
        recorder2.record(ch_coll, 0x05, &colliding_a);
        assert!(recorder2.flush().unwrap().is_none());
        drop(recorder2);

        // Open engine in CPU fallback mode (`device = None`).
        let engine =
            HyperionPiecesEngine::init_optional_with_options(Some(&dir.0), None, true, true);
        assert!(engine.is_active());
        assert_eq!(engine.backend(), PiecesBackendKind::CpuFallback);
        assert_eq!(engine.pack_count(), 1);
        assert_eq!(engine.total_entries(), 2);

        let key_a = PgpcKey::from_bytes(&mesh_a, 0x01).unwrap();
        let key_b = PgpcKey::from_bytes(&mesh_b, 0x02).unwrap();
        assert_eq!(engine.decode_piece_to_vec(key_a).unwrap().unwrap(), mesh_a);
        assert_eq!(engine.decode_piece_to_vec(key_b).unwrap().unwrap(), mesh_b);
        assert!(
            engine
                .decode_piece_to_vec(PgpcKey::new(0x9999, 64, 0))
                .unwrap()
                .is_none()
        );

        // Unconditional full-BLAKE3 verification accepts exact bytes and rejects a 768 B
        // sampled-window collision (1-bit interior flip) even with default env!
        assert!(engine.match_piece_verified(key_a, &mesh_a));
        let mut tampered = mesh_a.clone();
        tampered[4096] ^= 0x01; // flip 1 bit outside sampled head/mid/tail windows!
        assert_eq!(
            compute_piece_content_hash(&tampered, 0x01),
            key_a.content_hash,
            "sampled 768 B windows intentionally collide"
        );
        assert!(!engine.match_piece_verified(key_a, &tampered));
        assert_eq!(engine.status().verify_ok, 1);
        assert_eq!(engine.status().strict_mismatches, 1);
        // Once ambiguous, neither incarnation may reuse the sampled key this session.
        assert!(!engine.match_piece_verified(key_a, &mesh_a));
        assert!(!engine.match_piece_verified(key_a, &tampered));
        assert_eq!(engine.status().strict_mismatches, 1);
        assert!(engine.match_piece_verified(key_b, &mesh_b));

        // Independent collisions racing on a fresh mount must both stick.
        let fresh =
            HyperionPiecesEngine::init_optional_with_options(Some(&dir.0), None, true, true);
        let mut other = mesh_b.clone();
        other[384] ^= 1;
        assert_eq!(PgpcKey::from_bytes(&other, 0x02).unwrap(), key_b);
        std::thread::scope(|s| {
            s.spawn(|| assert!(!fresh.match_piece_verified(key_a, &tampered)));
            s.spawn(|| assert!(!fresh.match_piece_verified(key_b, &other)));
        });
        assert_eq!(fresh.status().strict_mismatches, 2);
        assert!(fresh.lookup(key_a).is_none() && fresh.lookup(key_b).is_none());
    }

    #[test]
    fn cpu_fallback_without_dstorage_ignores_compressed_only_packs_without_wasted_io() {
        let Ok(ds_mod) = DsCodecModule::load() else {
            eprintln!(
                "skipping compressed-only no-DLL fallback test: DsCodecModule unavailable to bake fixture"
            );
            return;
        };
        let Some(comp_codec) = [PgpcCodec::Zstd, PgpcCodec::GDeflate]
            .into_iter()
            .find(|c| ds_mod.create_codec(c.as_ds_codec().unwrap(), 1).is_ok())
        else {
            eprintln!(
                "skipping compressed-only no-DLL fallback test: loaded dstorage.dll exposes neither Zstd nor GDeflate"
            );
            return;
        };
        let dir = TempDir::new("no-dll-comp");
        let mesh = make_mesh_bytes(8192, 0x51);
        let rep = bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh.clone())],
            &dir.0.join("comp_only.pgpc"),
            comp_codec,
            CompressionLevel::Default,
            [0x77; 32],
            Some(&ds_mod),
        )
        .unwrap();
        assert_eq!(rep.effective_codec, comp_codec);

        // With `dstorage = None` AND `allow_ds_codec = false`, compressed-only packs stay `None`!
        let eng_no_codec = HyperionPiecesEngine::init_optional_with_codec_control(
            Some(&dir.0),
            None,
            true,
            true,
            false,
        );
        assert!(!eng_no_codec.is_active());
        assert_eq!(eng_no_codec.backend(), PiecesBackendKind::None);
        assert_eq!(eng_no_codec.pack_count(), 0);

        // Add a Raw pack alongside the compressed pack: engine mounts `CpuFallback`, serves Raw,
        // and rejects compressed entries cleanly at `lookup()` time (zero disk I/O)!
        let raw_mesh = make_mesh_bytes(4096, 0x33);
        let raw_key = PgpcKey::from_bytes(&raw_mesh, 0x02).unwrap();
        let comp_key = PgpcKey::from_bytes(&mesh, 0x01).unwrap();
        bake_piece_pack(
            &[PieceBakeInput::new(0x02, raw_mesh.clone())],
            &dir.0.join("raw_pack.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x88; 32],
            None,
        )
        .unwrap();
        let eng_mixed = HyperionPiecesEngine::init_optional_with_codec_control(
            Some(&dir.0),
            None,
            true,
            true,
            false,
        );
        assert!(eng_mixed.is_active());
        assert_eq!(eng_mixed.backend(), PiecesBackendKind::CpuFallback);
        assert!(eng_mixed.lookup(comp_key).is_none());
        assert_eq!(
            eng_mixed.decode_piece_to_vec(raw_key).unwrap().unwrap(),
            raw_mesh
        );
    }

    /// Live D3D12 hardware verification test (gracefully skips if no D3D12 device exists):
    /// bakes real `.pgpc` packs (`Raw` + live DirectStorage 1.4.0 `Zstd`/`GDeflate` when
    /// `dstorage.dll` is present), streams them into a real D3D12 `DEFAULT` buffer at a
    /// non-zero `256`-byte offset via [`HyperionPiecesEngine::enqueue_piece_dma`] (testing
    /// BOTH `DirectStorageGpu` and `CpuFallback`), copies back via `READBACK`, and verifies
    /// 100% bit-exact GPU readback parity!
    #[test]
    fn live_d3d12_pgpc_buffer_dma_and_readback_parity() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12CreateDevice,
        };
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};

        let device: ID3D12Device = unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
                eprintln!("skipping live D3D12 .pgpc test: CreateDXGIFactory1 unavailable");
                return;
            };
            let Ok(adapter) = factory.EnumAdapters1(0) else {
                eprintln!("skipping live D3D12 .pgpc test: no DXGI adapter");
                return;
            };
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev).is_err() {
                eprintln!("skipping live D3D12 .pgpc test: D3D12CreateDevice unavailable");
                return;
            }
            let Some(dev) = dev else {
                return;
            };
            if let Ok(desc) = adapter.GetDesc1() {
                let name = String::from_utf16_lossy(
                    &desc.Description[..desc
                        .Description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(desc.Description.len())],
                );
                eprintln!("live D3D12 .pgpc test adapter: {name}");
            }
            dev
        };

        // Exercise the real two-buffer readback gate even without a DS DLL.
        // Inject a same-batch status error, then corrupt the second GPU payload.
        let mut ctx = CpuUploadContext::create(&device).unwrap();
        let first = create_ds_staging_buffer(&device, 64).unwrap();
        let second = create_ds_staging_buffer(&device, 64).unwrap();
        ctx.upload_bytes_to_buffer(&device, b"mesh", &first, 0)
            .unwrap();
        ctx.upload_bytes_to_buffer(&device, b"data", &second, 0)
            .unwrap();
        let sources = [(&first, 0, 64), (&second, 0, 64)];
        let ranges = [
            (0, 4, *blake3::hash(b"mesh").as_bytes()),
            (64, 4, *blake3::hash(b"data").as_bytes()),
        ];
        ctx.verify_staging(&device, &sources, &ranges, || 0)
            .unwrap();
        assert!(
            ctx.verify_staging(&device, &sources, &ranges, || 1)
                .is_err()
        );
        ctx.upload_bytes_to_buffer(&device, b"Data", &second, 0)
            .unwrap();
        assert!(
            ctx.verify_staging(&device, &sources, &ranges, || 0)
                .is_err()
        );

        let dir = TempDir::new("live-d3d12");
        let mesh_raw = make_mesh_bytes(65_536, 0x3A);
        let mesh_small = make_mesh_bytes(8192, 0xC7);
        let key_raw = PgpcKey::from_bytes(&mesh_raw, 0x01).unwrap();
        let key_small = PgpcKey::from_bytes(&mesh_small, 0x02).unwrap();

        // Take the same owned upload snapshot as pieces::make, then overwrite
        // the input before placement. Only that snapshot may reach the pack.
        let session = CaptureSession::start(dir.0.clone(), PgpcCodec::Raw).unwrap();
        let mut arena = mesh_raw.clone();
        let snapshot = capture_snapshot(key_raw, arena.as_ptr() as usize).unwrap();
        arena.fill(0);
        session.submit(snapshot);
        session.submit(capture_snapshot(key_small, mesh_small.as_ptr() as usize).unwrap());
        let installed = session.close().unwrap().unwrap();
        assert_eq!(
            pegasus_hyperion::verify_piece_pack(&installed, None)
                .unwrap()
                .verified_entries,
            2
        );
        assert_eq!(session.close().unwrap(), Some(installed));

        // Helper: create DEFAULT buffer, copy back region via READBACK, assert bit-exact parity.
        let verify_readback = |engine: &HyperionPiecesEngine,
                               key: PgpcKey,
                               expected: &[u8],
                               dest_offset: u64|
         -> PieceDmaOutcome {
            let total_buf_bytes = dest_offset + expected.len() as u64 + 512;
            let default_props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let default_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total_buf_bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut default_buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &default_props,
                        D3D12_HEAP_FLAG_NONE,
                        &default_desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut default_buf,
                    )
                    .expect("CreateCommittedResource(DEFAULT)");
            }
            let default_buf = default_buf.unwrap();

            let outcome = engine
                .enqueue_piece_dma(key, &default_buf, dest_offset, expected.len() as u32)
                .expect("enqueue_piece_dma");

            // Read back `[dest_offset .. dest_offset + expected.len()]` on a fresh DIRECT queue.
            let rb_props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rb_desc = D3D12_RESOURCE_DESC {
                Width: expected.len() as u64,
                ..default_desc
            };
            let mut rb_buf: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &rb_props,
                        D3D12_HEAP_FLAG_NONE,
                        &rb_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut rb_buf,
                    )
                    .expect("CreateCommittedResource(READBACK)");
            }
            let rb_buf = rb_buf.unwrap();

            let readback_bytes: Vec<u8> = unsafe {
                let qdesc = D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                };
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qdesc).unwrap();
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .unwrap();
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .unwrap();
                list.CopyBufferRegion(&rb_buf, 0, &default_buf, dest_offset, expected.len() as u64);
                list.Close().unwrap();
                let cmd: ID3D12CommandList = list.cast().unwrap();
                queue.ExecuteCommandLists(&[Some(cmd)]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                queue.Signal(&fence, 1).unwrap();
                if fence.GetCompletedValue() < 1 {
                    let ev = CreateEventW(ptr::null(), 0, 0, ptr::null());
                    fence
                        .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE(ev))
                        .unwrap();
                    WaitForSingleObject(ev, INFINITE);
                    CloseHandle(ev);
                }
                device.GetDeviceRemovedReason().expect("device healthy");
                let mut p: *mut std::ffi::c_void = ptr::null_mut();
                rb_buf.Map(0, None, Some(&mut p)).unwrap();
                let out = std::slice::from_raw_parts(p.cast::<u8>(), expected.len()).to_vec();
                rb_buf.Unmap(0, None);
                out
            };

            assert_eq!(
                readback_bytes.len(),
                expected.len(),
                "GPU readback byte length mismatch"
            );
            assert_eq!(
                blake3::hash(&readback_bytes),
                blake3::hash(expected),
                "GPU readback BLAKE3 mismatch"
            );
            assert_eq!(readback_bytes, expected, "GPU readback bit-exact mismatch");
            outcome
        };

        // 1. Test cross-vendor CPU fallback path explicitly (`force_fallback = true`).
        let eng_fb = HyperionPiecesEngine::init_optional_with_options(
            Some(&dir.0),
            Some(&device),
            true,
            true,
        );
        assert_eq!(eng_fb.backend(), PiecesBackendKind::CpuFallback);
        // Simulate a verification list submitted without a confirmed signal.
        // The next standalone fallback must use a fresh allocator and queue.
        ctx.pending = Some(vec![first.clone(), second.clone()]);
        let stuck = ctx.queue.as_raw();
        *eng_fb.verification_ctx.lock().unwrap() = Some(ctx);
        let out_fb = verify_readback(&eng_fb, key_raw, &mesh_raw, 256);
        assert_eq!(
            out_fb,
            PieceDmaOutcome::CpuFallbackHit {
                bytes: mesh_raw.len() as u32
            }
        );
        assert_eq!(
            eng_fb
                .verification_ctx
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .pending
                .as_ref()
                .unwrap()
                .len(),
            2
        );
        assert_ne!(
            eng_fb
                .cpu_upload_ctx
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .queue
                .as_raw(),
            stuck
        );
        eprintln!("unconfirmed verification retained, independent CPU fallback readback PASS");
        let out_fb_small = verify_readback(&eng_fb, key_small, &mesh_small, 512);
        assert_eq!(
            out_fb_small,
            PieceDmaOutcome::CpuFallbackHit {
                bytes: mesh_small.len() as u32
            }
        );

        // Cross the original 64-request ceiling using a second shard.
        let extras: Vec<_> = (0..96)
            .map(|seed| PieceBakeInput::new(1, make_mesh_bytes(8192, seed)))
            .collect();
        bake_piece_pack(
            &extras,
            &dir.0.join("more.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x66; 32],
            None,
        )
        .unwrap();

        // 2. Test live DirectStorage 1.4.0 GPU buffer DMA path (when dstorage.dll is present)!
        let eng_ds = HyperionPiecesEngine::init_optional_with_options(
            Some(&dir.0),
            Some(&device),
            true,
            false,
        );
        eprintln!(
            "live D3D12 .pgpc engine backend={} ds_loaded={} ds_zstd_queue={}",
            eng_ds.backend().as_str(),
            eng_ds.status().dstorage_dll_loaded,
            eng_ds.status().ds_zstd_queue
        );
        let out_ds = verify_readback(&eng_ds, key_raw, &mesh_raw, 256);
        if eng_ds.backend() == PiecesBackendKind::DirectStorageGpu {
            assert!(
                matches!(out_ds, PieceDmaOutcome::DirectStorageHit { fence_value, bytes } if fence_value >= 1 && bytes == mesh_raw.len() as u32),
                "expected DirectStorageHit, got {out_ds:?}"
            );

            assert!(eng_ds.match_piece_verified(key_raw, &mesh_raw));
            let before = eng_ds.status().dstorage_hits;
            let reads_before = DS_READS.load(Ordering::Relaxed);
            // Only the test waits for warmup. Runtime submissions only poll.
            std::thread::scope(|s| {
                let (tx, rx) = mpsc::sync_channel(64);
                s.spawn(|| eng_ds.run_prefetch(rx));
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while std::time::Instant::now() < deadline {
                    if eng_ds
                        .warm
                        .lock()
                        .unwrap()
                        .values()
                        .filter(|t| t.get().is_some())
                        .count()
                        == 98
                    {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                drop(tx);
            });
            assert_eq!(
                eng_ds
                    .warm
                    .lock()
                    .unwrap()
                    .values()
                    .filter(|t| t.get().is_some())
                    .count(),
                98
            );
            assert_eq!(eng_ds.status().dstorage_hits, before);
            let mut item = PieceDmaTransfer {
                ready: eng_ds.warm.lock().unwrap().get(&key_raw).cloned(),
                dest: create_ds_staging_buffer(&device, mesh_raw.len() as u64).unwrap(),
                dest_offset: 0,
                raw_size: key_raw.raw_size,
                is_reserved: false,
                is_shared: false,
                fallback: None,
                address: 0,
                making: 1,
                seq: 1,
            };
            let held = Arc::downgrade(item.ready.as_ref().unwrap());
            let (buffer, offset) = item.source_for(Some(&eng_ds));
            assert_eq!(held.strong_count(), 2, "cache plus submitted copy");
            let digest = *blake3::hash(&mesh_raw).as_bytes();
            eng_ds
                .check_staging(
                    &device,
                    &[(&buffer, offset, mesh_raw.len() as u64)],
                    &[(0, mesh_raw.len(), digest)],
                )
                .unwrap();
            assert_eq!(eng_ds.status().dstorage_hits, before + 1);
            let (tx, rx) = mpsc::sync_channel(1);
            let reuse = prefetch_with_warm(&eng_ds.warm, &tx, key_raw, false);
            (item.ready, item.fallback) = prepare_source(reuse, || None).unwrap();
            let (again, at) = item.source_for(Some(&eng_ds));
            assert_eq!(again.as_raw(), buffer.as_raw());
            assert_eq!(at, offset);
            assert_eq!(eng_ds.status().dstorage_hits, before + 2);
            assert!(rx.try_recv().is_err());
            assert_eq!(DS_READS.load(Ordering::Relaxed) - reads_before, 98);
            eprintln!(
                "learned geometry ds_reads={} ds_verified={} ds_ready={} ds_hits={} fb_hits={}",
                DS_READS.load(Ordering::Relaxed),
                DS_VERIFIED.load(Ordering::Relaxed),
                DS_READY.load(Ordering::Relaxed),
                eng_ds.status().dstorage_hits,
                eng_ds.status().fallback_hits
            );

            let mut conflict = mesh_raw.clone();
            conflict[4096] ^= 1;
            assert!(!eng_ds.match_piece_verified(key_raw, &conflict));
            assert!(matches!(
                eng_ds
                    .enqueue_piece_dma(key_raw, &item.dest, 0, key_raw.raw_size)
                    .unwrap(),
                PieceDmaOutcome::Miss
            ));

            // Also test live Zstd + GDeflate GPU buffer decompression on RTX 5090 if DS codec loads!
            if let Ok(ds_mod) = DsCodecModule::load() {
                for codec in [PgpcCodec::GDeflate, PgpcCodec::Zstd] {
                    if ds_mod
                        .create_codec(codec.as_ds_codec().unwrap(), 1)
                        .is_err()
                    {
                        continue;
                    }
                    let sub_dir = TempDir::new(&format!("live-ds-{}", codec.as_str()));
                    let mesh_comp = make_mesh_bytes(131_072, 0x91);
                    let key_comp = PgpcKey::from_bytes(&mesh_comp, 0x04).unwrap();
                    let rep = bake_piece_pack(
                        &[PieceBakeInput::new(0x04, mesh_comp.clone())],
                        &sub_dir.0.join(format!("mesh_{}.pgpc", codec.as_str())),
                        codec,
                        CompressionLevel::Default,
                        [0x55; 32],
                        Some(&ds_mod),
                    )
                    .expect("bake compressed .pgpc");
                    assert_eq!(rep.effective_codec, codec);
                    let eng_c = HyperionPiecesEngine::init_optional_with_options(
                        Some(&sub_dir.0),
                        Some(&device),
                        true,
                        false,
                    );
                    let outcome_c = verify_readback(&eng_c, key_comp, &mesh_comp, 1024);
                    eprintln!(
                        "live D3D12 .pgpc codec={} outcome={outcome_c:?}",
                        codec.as_str()
                    );
                    assert!(
                        matches!(outcome_c, PieceDmaOutcome::DirectStorageHit { .. }),
                        "expected live DirectStorage 1.4.0 GPU DMA hit for {}, got {outcome_c:?}",
                        codec.as_str()
                    );
                }

                // 3. Test live background verification with BOTH `Raw` (primary queue) and
                //    `Zstd` (Zstd queue) simultaneously using dedicated per-queue DS `DEFAULT`
                //    staging buffers + verified `CopyBufferRegion` into an
                //    `ALLOW_UNORDERED_ACCESS` store + `IDStorageStatusArray` error polling +
                //    bit-exact `READBACK`!
                if eng_ds.status().ds_zstd_queue
                    && ds_mod
                        .create_codec(PgpcCodec::Zstd.as_ds_codec().unwrap(), 1)
                        .is_ok()
                {
                    let batch_dir = TempDir::new("live-ds-batch");
                    let mesh_p = make_mesh_bytes(32_768, 0x1D);
                    let mesh_z = make_mesh_bytes(49_152, 0x6E);
                    let key_p = PgpcKey::from_bytes(&mesh_p, 0x01).unwrap();
                    let key_z = PgpcKey::from_bytes(&mesh_z, 0x02).unwrap();
                    bake_piece_pack(
                        &[PieceBakeInput::new(0x01, mesh_p.clone())],
                        &batch_dir.0.join("batch_raw.pgpc"),
                        PgpcCodec::Raw,
                        CompressionLevel::Default,
                        [0x11; 32],
                        None,
                    )
                    .unwrap();
                    bake_piece_pack(
                        &[PieceBakeInput::new(0x02, mesh_z.clone())],
                        &batch_dir.0.join("batch_zstd.pgpc"),
                        PgpcCodec::Zstd,
                        CompressionLevel::Default,
                        [0x22; 32],
                        Some(&ds_mod),
                    )
                    .unwrap();
                    let eng_batch = HyperionPiecesEngine::init_optional_with_options(
                        Some(&batch_dir.0),
                        Some(&device),
                        true,
                        false,
                    );
                    assert_eq!(eng_batch.backend(), PiecesBackendKind::DirectStorageGpu);

                    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                    let store_props = D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    };
                    let store_desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * 1024,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    };
                    let mut uav_store: Option<ID3D12Resource> = None;
                    unsafe {
                        device
                            .CreateCommittedResource(
                                &store_props,
                                D3D12_HEAP_FLAG_NONE,
                                &store_desc,
                                D3D12_RESOURCE_STATE_COMMON,
                                None,
                                &mut uav_store,
                            )
                            .expect("CreateCommittedResource(UAV Store)");
                    }
                    let uav_store = uav_store.unwrap();

                    let (tx, rx) = mpsc::sync_channel(2);
                    let mut transfers = [
                        PieceDmaTransfer {
                            ready: request_prefetch(&tx, key_p),
                            dest: uav_store.clone(),
                            dest_offset: 256,
                            raw_size: mesh_p.len() as u32,
                            is_reserved: false,
                            is_shared: true,
                            fallback: None,
                            address: 0x1000,
                            making: 1,
                            seq: 1,
                        },
                        PieceDmaTransfer {
                            ready: request_prefetch(&tx, key_z),
                            dest: uav_store.clone(),
                            dest_offset: 65_536,
                            raw_size: mesh_z.len() as u32,
                            is_reserved: false,
                            is_shared: true,
                            fallback: None,
                            address: 0x2000,
                            making: 2,
                            seq: 2,
                        },
                    ];
                    drop(tx);
                    // The test joins to exercise the ready branch deterministically.
                    // Production submission only polls the completed tickets once.
                    std::thread::scope(|s| {
                        s.spawn(|| eng_batch.run_prefetch(rx)).join().unwrap();
                    });
                    let staged = transfers.each_mut().map(PieceDmaTransfer::source);
                    assert_ne!(staged[0].0.as_raw(), staged[1].0.as_raw());
                    assert_eq!(eng_batch.status().requests_submitted, 2);
                    eprintln!(
                        "verified worker Raw+Zstd, two distinct ready buffers, zero fallback"
                    );
                    let rb_props = D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    };
                    let rb_desc = D3D12_RESOURCE_DESC {
                        Width: 256 * 1024,
                        Flags: D3D12_RESOURCE_FLAG_NONE,
                        ..store_desc
                    };
                    let mut rb_buf: Option<ID3D12Resource> = None;
                    unsafe {
                        device
                            .CreateCommittedResource(
                                &rb_props,
                                D3D12_HEAP_FLAG_NONE,
                                &rb_desc,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                None,
                                &mut rb_buf,
                            )
                            .expect("CreateCommittedResource(READBACK)");
                    }
                    let rb_buf = rb_buf.unwrap();

                    let read_all: Vec<u8> = unsafe {
                        let qdesc = D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                            ..Default::default()
                        };
                        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qdesc).unwrap();
                        let alloc: ID3D12CommandAllocator = device
                            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                            .unwrap();
                        let list: ID3D12GraphicsCommandList = device
                            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                            .unwrap();
                        for (item, (source, offset)) in transfers.iter().zip(&staged) {
                            list.CopyBufferRegion(
                                &item.dest,
                                item.dest_offset,
                                source,
                                *offset,
                                u64::from(item.raw_size),
                            );
                        }
                        let to_src = crate::host::transition(
                            &uav_store,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                        );
                        list.ResourceBarrier(&[to_src]);
                        list.CopyBufferRegion(&rb_buf, 0, &uav_store, 0, 256 * 1024);
                        list.Close().unwrap();
                        let cmd: ID3D12CommandList = list.cast().unwrap();
                        queue.ExecuteCommandLists(&[Some(cmd)]);
                        let fence: ID3D12Fence =
                            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                        queue.Signal(&fence, 1).unwrap();
                        if fence.GetCompletedValue() < 1 {
                            let ev = CreateEventW(ptr::null(), 0, 0, ptr::null());
                            fence
                                .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE(ev))
                                .unwrap();
                            WaitForSingleObject(ev, INFINITE);
                            CloseHandle(ev);
                        }
                        device.GetDeviceRemovedReason().expect("device healthy");
                        let mut p: *mut std::ffi::c_void = ptr::null_mut();
                        rb_buf.Map(0, None, Some(&mut p)).unwrap();
                        let out = std::slice::from_raw_parts(p.cast::<u8>(), 256 * 1024).to_vec();
                        rb_buf.Unmap(0, None);
                        out
                    };

                    assert_eq!(&read_all[256..256 + mesh_p.len()], mesh_p.as_slice());
                    assert_eq!(&read_all[65_536..65_536 + mesh_z.len()], mesh_z.as_slice());
                    assert_eq!(eng_batch.poll_dstorage_errors(), 0);
                    assert_eq!(eng_batch.status().errors, 0);
                    eprintln!(
                        "live D3D12 .pgpc dedicated-staging dual-queue (Raw+Zstd) UAV Store readback PASS (0 errors)!"
                    );

                    // The index still matches. A changed Raw byte must also withhold
                    // the otherwise valid Zstd result from this same worker batch.
                    let damaged_dir = TempDir::new("live-ds-damaged");
                    let raw_path = damaged_dir.0.join("raw.pgpc");
                    let payload = eng_batch.lookup(key_p).unwrap().1.payload_offset as usize;
                    let mut bad = std::fs::read(batch_dir.0.join("batch_raw.pgpc")).unwrap();
                    bad[payload + 7] ^= 1;
                    std::fs::write(&raw_path, bad).unwrap();
                    std::fs::copy(
                        batch_dir.0.join("batch_zstd.pgpc"),
                        damaged_dir.0.join("zstd.pgpc"),
                    )
                    .unwrap();
                    let damaged = HyperionPiecesEngine::init_optional_with_options(
                        Some(&damaged_dir.0),
                        Some(&device),
                        true,
                        false,
                    );
                    assert_eq!(damaged.backend(), PiecesBackendKind::DirectStorageGpu);
                    assert!(damaged.lookup(key_p).is_some() && damaged.lookup(key_z).is_some());
                    let (tx, rx) = mpsc::sync_channel(2);
                    let raw = request_prefetch(&tx, key_p).unwrap();
                    let zstd = request_prefetch(&tx, key_z).unwrap();
                    drop(tx);
                    std::thread::scope(|s| {
                        s.spawn(|| damaged.run_prefetch(rx)).join().unwrap();
                    });
                    assert!(damaged.ds_demoted.load(Ordering::Acquire));
                    assert!(damaged.status().errors > 0);
                    assert!(raw.get().is_none() && zstd.get().is_none());
                    eprintln!(
                        "damaged Raw payload withheld BOTH Raw and Zstd tickets, fallback required"
                    );
                }
            }
        } else {
            assert_eq!(
                out_ds,
                PieceDmaOutcome::CpuFallbackHit {
                    bytes: mesh_raw.len() as u32
                }
            );
        }
    }

    #[test]
    fn hardened_content_key_matching_quarantines_corrupt_entries_and_resolves_genuine_collisions() {
        let dir = TempDir::new("hardened-matching");
        let mesh_x = make_mesh_bytes(8192, 0x21);
        let mut mesh_y = mesh_x.clone();
        mesh_y[3072] ^= 0xFF; // Identical 768 B head/mid/tail windows, distinct interior!
        let shared_key = PgpcKey::from_bytes(&mesh_x, 0x01).unwrap();
        assert_eq!(shared_key, PgpcKey::from_bytes(&mesh_y, 0x01).unwrap());

        // 1. Two packs holding distinct genuine meshes under the same 768 B sampled key:
        //    `match_piece_by_digest` resolves BOTH genuine hits with 0 strict mismatches!
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh_x.clone())],
            &dir.0.join("pack_x.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x11; 32],
            None,
        )
        .unwrap();
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh_y.clone())],
            &dir.0.join("pack_y.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x22; 32],
            None,
        )
        .unwrap();

        let eng = HyperionPiecesEngine::init_optional_with_options(Some(&dir.0), None, true, true);
        assert!(eng.lookup(shared_key).is_none());
        let (px, ex) = eng
            .match_piece_by_digest(shared_key, &mesh_x)
            .expect("genuine mesh_x resolved");
        let (py, ey) = eng
            .match_piece_by_digest(shared_key, &mesh_y)
            .expect("genuine mesh_y resolved");
        assert_eq!(px.read_entry_decoded(ex, None).unwrap(), mesh_x);
        assert_eq!(py.read_entry_decoded(ey, None).unwrap(), mesh_y);
        assert_eq!(eng.status().strict_mismatches, 0);
        assert_eq!(eng.status().verify_ok, 2);

        // 2. Cross-session collision guard in `PieceCaptureRecorder`: colliding interior bytes
        //    against an existing pack disqualifies the key cleanly instead of silently ignoring!
        let rec_dir = TempDir::new("cross-session-collision");
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh_x.clone())],
            &rec_dir.0.join("captured_pieces_0000.pgpc"),
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x33; 32],
            None,
        )
        .unwrap();
        let mut rec = PieceCaptureRecorder::new(rec_dir.0.clone(), PgpcCodec::Raw);
        rec.record(shared_key.content_hash, 0x01, &mesh_x); // exact prior duplicate -> ignored cleanly
        assert_eq!(rec.disqualified_collisions(), 0);
        rec.record(shared_key.content_hash, 0x01, &mesh_y); // cross-session collision -> disqualified!
        assert_eq!(rec.disqualified_collisions(), 1);
        assert_eq!(rec.total_recorded(), 0);

        // 3. Corrupt on-disk `.pgpc` payload quarantines the bad key cleanly on BOTH
        //    `lookup` AND `match_piece_by_digest`!
        let corrupt_dir = TempDir::new("corrupt-quarantine");
        let pack_path = corrupt_dir.0.join("corrupt_payload.pgpc");
        let mesh_good = make_mesh_bytes(8192, 0x67);
        let key_good = PgpcKey::from_bytes(&mesh_good, 0x01).unwrap();
        bake_piece_pack(
            &[PieceBakeInput::new(0x01, mesh_good.clone())],
            &pack_path,
            PgpcCodec::Raw,
            CompressionLevel::Default,
            [0x44; 32],
            None,
        )
        .unwrap();
        let pay_off = pegasus_hyperion::PgpcPack::open(&pack_path)
            .unwrap()
            .entries()[0]
            .payload_offset as usize;
        let mut raw = fs::read(&pack_path).unwrap();
        raw[pay_off + 128] ^= 0x80;
        fs::write(&pack_path, raw).unwrap();

        let eng_bad = HyperionPiecesEngine::init_optional_with_options(
            Some(&corrupt_dir.0),
            None,
            true,
            true,
        );
        assert!(eng_bad.lookup(key_good).is_some());
        assert!(should_skip_capture_for_engine(Some(&eng_bad), key_good));
        assert!(eng_bad.decode_piece_to_vec(key_good).is_err());
        assert!(
            eng_bad.lookup(key_good).is_none(),
            "corrupt on-disk entry must be quarantined after BLAKE3 failure"
        );
        assert!(
            eng_bad
                .match_piece_by_digest(key_good, &mesh_good)
                .is_none(),
            "corrupt on-disk entry must ALSO be rejected by match_piece_by_digest"
        );
        assert!(
            !should_skip_capture_for_engine(Some(&eng_bad), key_good),
            "quarantined key must NOT be suppressed from capture_snapshot"
        );
    }
}
