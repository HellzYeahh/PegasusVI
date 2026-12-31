//! Xbox Series X DirectStorage HLE (`XCRDAPI.dll`).
//!
//! Exposes `DStorageGetFactory` and the COM interfaces the title invokes:
//! `IDStorageFactoryX`, `IDStorageFileX`, `IDStorageStatusArrayX`, and
//! `IDStorageQueueX`.
//!
//! All queues share a single priority-aware worker pool that mirrors console
//! hardware semantics:
//! - Queued commands are held per queue until the title calls `Submit` (or the
//!   queue fills up completely, preventing self-deadlock).
//! - Workers pull ready reads across queues via weighted fair queueing across
//!   three priority tiers (~10x relative bandwidth per tier) under a bounded
//!   staging memory budget, with bounded head-of-line bypass (`HOL_BYPASS_CAP`)
//!   so smaller requests do not stall behind a large front request while still
//!   preventing starvation of large or high-priority requests.
//! - Completion ordering is strictly preserved per queue: a status array entry
//!   is signaled only once every preceding read on that queue has completed,
//!   recording either `S_OK` or the first error in submission order.
//! - File-backed BCPack requests consult and populate the persistent decoded
//!   disk cache ([`disk_cache`]), in-flight address destinations are indexed
//!   for streaming pager safety ([`destinations`]), and `diagnostics` builds
//!   collect phase and latency metrics ([`telemetry`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::fs::File;
use std::io::Error as IoError;
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::path::PathBuf;
use std::sync::atomic::{self, AtomicBool, AtomicI32, AtomicU32, AtomicU64};
use std::sync::{Condvar, Mutex, MutexGuard, Once, OnceLock};

use pegasus_formats::bcpack::{self, Tables};
use pegasus_gpu::mips::{self as gpu_mips, ReadTarget};

mod destinations; // O(log n) in-flight address interval tree for pager reuse safety
#[path = "dstorage/store.rs"]
mod disk_cache;
#[path = "dstorage/stats.rs"]
mod telemetry;

use telemetry::{Outcome, Stage, SubmitMark};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

// === ABI constants & wire structs ===

/// `IDStorageFactoryX` interface identifier requested by Xbox Series titles.
const FACTORY_IID: Guid = {
    let tail = [0xA0, 0xA3, 0xF7, 0x86, 0x2E, 0xA2, 0x43, 0xAE];
    Guid::new(0x6295_9D11, 0xD45F, 0x4884, tail)
};

const E_NOINTERFACE: HRESULT = -0x7FFF_BFFE; // 0x8000_4002
const E_OUTOFMEMORY: HRESULT = -0x7FF8_FFF2; // 0x8007_000E
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`.
const HRESULT_HANDLE_EOF: HRESULT = -0x7FF8_FFDA; // 0x8007_0026
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`.
const HRESULT_INVALID_DATA: HRESULT = -0x7FF8_FFF3; // 0x8007_000D

/// Request option bit 0: inflate an RFC 1950 zlib stream.
pub(super) const OPT_ZLIB: u64 = 1;
/// Request option bits 1..=4: BCPack block format index (0 = none).
pub(super) const OPT_BCPACK_MASK: u64 = 0xF << 1;
/// Request option bit 21: destination is an array of 64 KiB physical page numbers.
/// Unsupported when the streaming pager runs in address-mapped mode.
pub(super) const OPT_DEST_PAGES: u64 = 1 << 21;
/// Request option bit 22: source pointer addresses memory rather than an `IDStorageFileX`.
pub(super) const OPT_SRC_MEMORY: u64 = 1 << 22;

const OPT_SUPPORTED_MASK: u64 = OPT_ZLIB | OPT_BCPACK_MASK | OPT_SRC_MEMORY;

type ComOut = *mut *mut c_void;

/// `DSTORAGE_QUEUE_DESC` C-ABI descriptor passed by title code to factory slot `0x50`.
#[repr(C)]
struct QueueDesc {
    src_kind: u64,
    max_entries: u16,
    prio: i8,
    label_ptr: *const c_char,
    flags_extra: u64,
}

const _: () = assert!(size_of::<QueueDesc>() == 0x20);

/// `DSTORAGE_REQUEST` binary layout passed by the title (exact `0x48` bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RawRequest {
    pub(super) options: u64,
    pub(super) destination: *mut c_void,
    pub(super) page_offset: u64,
    pub(super) destination_size: u32,
    pub(super) source: *const c_void,
    pub(super) offset: u64,
    pub(super) source_size: u32,
    pub(super) intermediate_size: u32,
    pub(super) tag: u64,
    pub(super) name: *const c_char,
}

const _: () = assert!(size_of::<RawRequest>() == 0x48);

impl RawRequest {
    #[inline]
    fn address_range(&self) -> Option<(usize, usize)> {
        ((self.options & OPT_DEST_PAGES) == 0)
            .then_some((self.destination as usize, self.destination_size as usize))
    }

    #[inline]
    fn bc_format(&self) -> u8 {
        ((self.options & OPT_BCPACK_MASK) >> 1) as u8
    }

    #[inline]
    fn is_memory_source(&self) -> bool {
        (self.options & OPT_SRC_MEMORY) != 0
    }

    #[inline]
    fn uses_zlib(&self) -> bool {
        (self.options & OPT_ZLIB) != 0
    }

    #[inline]
    fn is_compressed(&self) -> bool {
        self.uses_zlib() || self.bc_format() != 0
    }

    /// Bytes of staging buffer capacity occupied while this request executes:
    /// file sources stage `source_size`, and two-stage zlib+BCPack requests
    /// additionally hold the `intermediate_size` inflated stream.
    #[inline]
    fn staging_footprint(&self) -> u64 {
        let file_stage = if self.is_memory_source() {
            0
        } else {
            u64::from(self.source_size)
        };
        let inter_stage = if self.uses_zlib() && self.bc_format() != 0 {
            u64::from(self.intermediate_size)
        } else {
            0
        };
        file_stage + inter_stage
    }

    /// Fair-queueing cost basis in bytes (never zero).
    #[inline]
    fn fair_bytes(&self) -> u64 {
        u64::from(self.destination_size.max(self.source_size)).max(1)
    }
}

// === Reference-counted COM wrapper & helpers ===

/// Heap-allocated COM object with `Object` vtable header at offset 0.
#[repr(C)]
struct ComObject<T> {
    vtable_obj: Object,
    ref_count: AtomicU32,
    inner: T,
}

impl<T> ComObject<T> {
    fn alloc<const N: usize>(
        area_name: &'static str,
        vtable: &'static Methods<N>,
        inner: T,
    ) -> *mut c_void {
        Box::into_raw(Box::new(Self {
            vtable_obj: Object::new(area_name, vtable),
            ref_count: AtomicU32::new(1),
            inner,
        }))
        .cast()
    }
}

extern "system" fn com_add_ref<T>(this: *const ComObject<T>) -> u32 {
    // SAFETY: valid COM instance created via `ComObject::alloc` while referenced.
    unsafe { &*this }
        .ref_count
        .fetch_add(1, atomic::Ordering::Relaxed)
        + 1
}

extern "system" fn com_release<T>(this: *mut ComObject<T>) -> u32 {
    // SAFETY: valid COM instance created via `ComObject::alloc`.
    let prev_refs = unsafe { &*this }
        .ref_count
        .fetch_sub(1, atomic::Ordering::AcqRel);
    if prev_refs == 1 {
        // SAFETY: last reference dropped; reclaim box allocated in `ComObject::alloc`.
        drop(unsafe { Box::from_raw(this) });
        return 0;
    }
    prev_refs - 1
}

fn format_guid(iid: *const Guid) -> String {
    // SAFETY: title passes a valid GUID pointer or null.
    unsafe { iid.as_ref() }.map_or_else(|| String::from("null"), Guid::to_string)
}

fn decode_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: title supplies a NUL-terminated C string when non-null.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn decode_wide_path(path: *const u16) -> String {
    // SAFETY: caller verified `path` is non-null and NUL-terminated.
    unsafe {
        let mut len = 0usize;
        while *path.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    }
}

fn win32_error_to_hr(err: &IoError) -> HRESULT {
    match err.raw_os_error() {
        Some(code) => (0x8007_0000u32 | (code as u32 & 0xFFFF)) as HRESULT,
        None => E_INVALIDARG,
    }
}

// === Public entry points & module export ===

static FACTORY_SINGLETON: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: ComOut) -> HRESULT {
    // SAFETY: title passes a GUID pointer (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&requested) if requested == FACTORY_IID => put(
            out,
            std::ptr::from_ref(&FACTORY_SINGLETON).cast_mut().cast(),
        ),
        other => {
            tracing::warn!(
                iid = ?other.map(Guid::to_string),
                "DStorageGetFactory: unsupported interface"
            );
            E_NOINTERFACE
        }
    }
}

/// Configures the persistent directory used to cache decoded BCPack payloads.
pub fn use_cache(dir: PathBuf) {
    disk_cache::open(dir);
}

/// Reports whether any enqueued or running address-destination DirectStorage
/// read overlaps `[base_addr, base_addr + byte_len)`. Used by the streaming
/// pager allocator before reusing a released memory block.
pub fn destination_in_flight(base_addr: usize, byte_len: usize) -> bool {
    let Some(pool) = worker_pool() else {
        return false;
    };
    pool.lock_sched().dest_index.meets(base_addr, byte_len)
}

#[cfg(feature = "diagnostics")]
pub(super) fn queue_depth_snapshot() -> (usize, usize) {
    worker_pool().map_or((0, 0), |pool| pool.lock_sched().queue_depths())
}

pub(crate) fn module() -> HleModule {
    const XCRD_DLLS: &[&str] = &["xcrdapi.dll"];
    let exports = vec![hle_export!(DStorageGetFactory)];
    HleModule {
        name: "dstorage",
        dlls: XCRD_DLLS,
        exports,
    }
}

// === IDStorageFactoryX ===

type FactoryPtr = *const Object;

/// Opens a console path read-only via virtual-drive HLE (`G:\`, `T:\`, plus Pass 14A TTDB shadow).
#[inline]
fn open_console_file_ro(wide_path: *const u16) -> (*mut c_void, bool) {
    const ACCESS_READ: u32 = 0x8000_0000;
    const SHARE_READ: u32 = 1;
    const DISPOSITION_OPEN_EXISTING: u32 = 3;
    let no_sec = std::ptr::null();
    let no_tpl = std::ptr::null_mut();
    super::files::open_file_w(
        wide_path,
        ACCESS_READ,
        SHARE_READ,
        no_sec,
        DISPOSITION_OPEN_EXISTING,
        0,
        no_tpl,
    )
}

extern "system" fn factory_open_file(
    _: FactoryPtr,
    path: *const u16,
    iid: *const Guid,
    out: ComOut,
) -> HRESULT {
    if path.is_null() || out.is_null() {
        return E_INVALIDARG;
    }

    let (raw_handle, overridden) = open_console_file_ro(path);
    let path_str = decode_wide_path(path);
    if raw_handle as isize == -1 {
        let err = IoError::last_os_error();
        tracing::warn!(path = %path_str, error = %err, "dstorage: failed to open file");
        return win32_error_to_hr(&err);
    }

    tracing::debug!(path = %path_str, iid = %format_guid(iid), "dstorage: opened file");
    // SAFETY: `CreateFileW` returned a fresh handle owned exclusively by this object.
    let file = unsafe { File::from_raw_handle(raw_handle) };
    let file_tag = if overridden {
        None
    } else {
        disk_cache::SourceFileTag::from_open_file(&path_str, &file)
    };
    let obj = ComObject::alloc("dstorage file", &FILE_VTABLE, OpenFile { file, file_tag });
    put(out, obj)
}

extern "system" fn factory_create_status_array(
    _: FactoryPtr,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: ComOut,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(
        capacity,
        name = %decode_cstr(name),
        iid = %format_guid(iid),
        "dstorage: create status array"
    );
    let slots = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let obj = ComObject::alloc(
        "dstorage status array",
        &STATUS_VTABLE,
        StatusArrayState { slots },
    );
    put(out, obj)
}

// Configures the DirectStorage staging buffer budget (overridden by PEGASUS_DSTORAGE_STAGING_MB).
extern "system" fn factory_set_staging_buffer_size(_: FactoryPtr, requested: u32) -> HRESULT {
    let effective = staging_env_override().unwrap_or_else(|| u64::from(requested));
    tracing::debug!(requested, effective, "dstorage: set staging buffer size");
    if let Some(pool) = worker_pool() {
        pool.lock_sched().staging_limit = effective;
    }
    S_OK
}

extern "system" fn factory_create_queue(
    _: FactoryPtr,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: ComOut,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: title supplies `QueueDesc` pointer (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let label = decode_cstr(desc.label_ptr);
    tracing::debug!(
        source_type = desc.src_kind,
        capacity = desc.max_entries,
        priority = desc.prio,
        name = %label,
        extra_flags = desc.flags_extra,
        iid = %format_guid(iid),
        "dstorage: create queue"
    );

    let Some(pool) = worker_pool() else {
        return E_OUTOFMEMORY;
    };
    let queue_id = pool
        .lock_sched()
        .register_queue(desc.prio, desc.max_entries);
    let queue_obj = ComObject::alloc("dstorage queue", &QUEUE_VTABLE, QueueObject { queue_id });
    put(out, queue_obj)
}

#[inline]
const fn unimpl_slot<const SLOT: usize>() -> *const () {
    missing::<SLOT> as *const ()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    unimpl_slot::<0>(),
    add_ref as *const (),
    add_ref as *const (),
    unimpl_slot::<3>(),                           // 0x18 legacy CreateQueue
    factory_open_file as *const (),               // 0x20 OpenFile
    factory_create_status_array as *const (),     // 0x28 CreateStatusArray
    unimpl_slot::<6>(),                           // 0x30 SetCpuAffinity
    unimpl_slot::<7>(),                           // 0x38 SetDebugFlags
    factory_set_staging_buffer_size as *const (), // 0x40 SetStagingBufferSize
    unimpl_slot::<9>(),                           // 0x48 reserved
    factory_create_queue as *const (),            // 0x50 CreateQueue
    unimpl_slot::<11>(),
    unimpl_slot::<12>(),
    unimpl_slot::<13>(),
    unimpl_slot::<14>(),
    unimpl_slot::<15>(),
]);

// === IDStorageFileX ===

struct OpenFile {
    file: File,
    file_tag: Option<disk_cache::SourceFileTag>,
}

static FILE_VTABLE: Methods<8> = Methods([
    unimpl_slot::<0>(),
    com_add_ref::<OpenFile> as *const (),
    com_release::<OpenFile> as *const (),
    unimpl_slot::<3>(),
    unimpl_slot::<4>(),
    unimpl_slot::<5>(),
    unimpl_slot::<6>(),
    unimpl_slot::<7>(),
]);

// === IDStorageStatusArrayX ===

struct StatusArrayState {
    slots: Box<[AtomicI32]>,
}

type StatusArrayPtr = *mut ComObject<StatusArrayState>;

extern "system" fn status_get_hresult(this: StatusArrayPtr, index: u32) -> HRESULT {
    // SAFETY: valid `StatusArrayState` COM object held by the title.
    let slots = &unsafe { &*this }.inner.slots;
    slots
        .get(index as usize)
        .map_or(E_INVALIDARG, |slot| slot.load(atomic::Ordering::Acquire))
}

extern "system" fn status_is_complete(this: StatusArrayPtr, index: u32) -> bool {
    status_get_hresult(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    com_add_ref::<StatusArrayState> as *const (),
    com_release::<StatusArrayState> as *const (),
    status_is_complete as *const (), // 0x18
    status_get_hresult as *const (), // 0x20
]);

// === IDStorageQueueX ===

struct QueueObject {
    queue_id: u64,
}

impl Drop for QueueObject {
    fn drop(&mut self) {
        shutdown_queue(self.queue_id);
    }
}

type QueuePtr = *const ComObject<QueueObject>;

extern "system" fn queue_enqueue_request(this: QueuePtr, req_ptr: *const RawRequest) {
    // SAFETY: title supplies `RawRequest` pointer (null tolerated).
    let Some(&request) = (unsafe { req_ptr.as_ref() }) else {
        return;
    };
    let target = request
        .address_range()
        .map(|(addr, len)| gpu_mips::destination(addr, len));
    enqueue_command(this, PendingCommand::Read { request, target });
}

extern "system" fn queue_enqueue_status(this: QueuePtr, array: StatusArrayPtr, index: u32) {
    // SAFETY: title passes a status array created by our factory (null tolerated).
    let Some(slots) = (unsafe { array.as_ref() }).map(|obj| &obj.inner.slots) else {
        return;
    };
    let Some(slot) = slots.get(index as usize) else {
        tracing::warn!(index, "dstorage: enqueue_status index out of bounds");
        return;
    };
    slot.store(E_PENDING, atomic::Ordering::Release);
    com_add_ref(array);
    enqueue_command(
        this,
        PendingCommand::Status(StatusMarker {
            array_ptr: array,
            index,
            submitted_at: SubmitMark::capture(),
        }),
    );
}

extern "system" fn queue_submit(this: QueuePtr) {
    let _zone = pegasus_tracy::zone!("dstorage: queue submit");
    let _inq = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::DStorageIo,
        "dstorage::queue_submit",
        this as u64,
    );
    // SAFETY: valid queue object held by the title.
    let queue_id = unsafe { &*this }.inner.queue_id;
    let Some(pool) = worker_pool() else {
        return;
    };
    let mut sched = pool.lock_sched();
    let count = sched
        .queues
        .get(&queue_id)
        .map_or(0, |q| q.staged_cmds.len());
    tracing::trace!(queue_id, commands = count, "dstorage: submit");
    sched.submit_queue(queue_id);
    pool.work_ready.notify_all();
}

extern "system" fn queue_close(this: QueuePtr) {
    // SAFETY: valid queue object held by the title.
    shutdown_queue(unsafe { &*this }.inner.queue_id);
}

static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    com_add_ref::<QueueObject> as *const (),
    com_release::<QueueObject> as *const (),
    queue_enqueue_request as *const (), // 0x18
    queue_enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),          // 0x28 (EnqueueSignal)
    queue_submit as *const (),          // 0x30
    missing::<7> as *const (),          // 0x38 (CancelRequestsWithTag)
    queue_close as *const (),           // 0x40
    missing::<9> as *const (),          // 0x48 (GetErrorEvent)
    missing::<10> as *const (),         // 0x50 (RetrieveErrorRecord)
    missing::<11> as *const (),         // 0x58 (Query)
]);

// === Priority WFQ scheduler & staging fairness ===

/// Relative virtual-time multipliers for Low, Normal, and High/Realtime tiers.
const TIER_WEIGHTS: [u64; 3] = [100, 10, 1];
/// Default console DirectStorage staging budget (32 MiB).
const DEFAULT_STAGING_BYTES: u64 = 32 << 20;
/// Cap on smaller requests allowed to bypass a staging-blocked front winner
/// before pausing bypasses to let in-flight staging drain.
const HOL_BYPASS_CAP: usize = 4;

/// Maximum combined OS read span when coalescing contiguous/nearby sequential
/// uncompressed requests from the same `IDStorageFileX` handle (`256 KiB`).
const COALESCE_MAX_BYTES: u64 = 256 << 10;
/// Maximum tolerated byte gap between sequential file reads (`4 KiB`, one NVMe LBA/page).
const COALESCE_MAX_GAP_BYTES: u64 = 4 << 10;
/// Maximum number of uncompressed requests merged into one coalesced OS read.
const COALESCE_MAX_ITEMS: usize = 32;
/// Tighter caps for compressed (BCPack/zlib) coalesced items so heavy CPU decodes
/// fan out across workers instead of serializing 32 decodes on a single thread.
const COALESCE_MAX_COMPRESSED_BYTES: u64 = 64 << 10;
const COALESCE_MAX_COMPRESSED_ITEMS: usize = 4;

/// Environment switch (`PEGASUS_DSTORAGE_COALESCE=0|off|false|no` disables coalescing).
const DSTORAGE_COALESCE_ENV: &str = "PEGASUS_DSTORAGE_COALESCE";

static COALESCED_BATCHES: AtomicU64 = AtomicU64::new(0);
static COALESCED_REQUESTS: AtomicU64 = AtomicU64::new(0);
static COALESCED_SYSCALLS_SAVED: AtomicU64 = AtomicU64::new(0);
static COALESCED_BYTES: AtomicU64 = AtomicU64::new(0);

fn parse_coalesce_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[inline]
fn coalesce_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var(DSTORAGE_COALESCE_ENV).ok();
        parse_coalesce_env(raw.as_deref())
    })
}

/// Snapshot of contiguous NVMe read coalescing counters:
/// `(batches, requests_merged, os_reads_saved, coalesced_bytes)`.
#[cfg(any(test, feature = "diagnostics"))]
pub(super) fn coalesce_telemetry() -> (u64, u64, u64, u64) {
    (
        COALESCED_BATCHES.load(atomic::Ordering::Relaxed),
        COALESCED_REQUESTS.load(atomic::Ordering::Relaxed),
        COALESCED_SYSCALLS_SAVED.load(atomic::Ordering::Relaxed),
        COALESCED_BYTES.load(atomic::Ordering::Relaxed),
    )
}

#[inline]
fn is_coalescable_file_request(req: &RawRequest) -> bool {
    !req.is_memory_source()
        && !req.source.is_null()
        && !req.destination.is_null()
        && (req.options & OPT_DEST_PAGES) == 0
        && (req.options & !OPT_SUPPORTED_MASK) == 0
        && req.source_size > 0
        && u64::from(req.source_size) < COALESCE_MAX_BYTES
}

/// Checks whether `next` can merge into the contiguous NVMe read window `[win_start, win_end)`
/// for `lead_source`, returning the expanded `win_end` if eligible.
#[inline]
fn can_coalesce_into_window(
    lead_source: *const c_void,
    win_start: u64,
    win_end: u64,
    next: &RawRequest,
) -> Option<u64> {
    if next.source != lead_source || !is_coalescable_file_request(next) {
        return None;
    }
    let next_start = next.offset;
    let next_end = next_start.checked_add(u64::from(next.source_size))?;
    if next_start < win_start || next_start > win_end.saturating_add(COALESCE_MAX_GAP_BYTES) {
        return None;
    }
    let merged_end = win_end.max(next_end);
    (merged_end.saturating_sub(win_start) <= COALESCE_MAX_BYTES).then_some(merged_end)
}

fn priority_to_tier(priority: i8) -> usize {
    if priority < 0 {
        0
    } else if priority == 0 {
        1
    } else {
        2
    }
}

/// Lexicographic ordering key for weighted fair queueing selection.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FairKey {
    tier_clock: u64,
    tier: usize,
    queue_clock: u64,
    seq: u64,
}

#[derive(Clone, Copy)]
struct FrontCandidate {
    key: FairKey,
    queue_id: u64,
    seq: u64,
    staging_need: u64,
}

/// Tracks a minimum-virtual-time front read waiting on staging capacity so
/// bounded HoL bypassing cannot starve large or high-priority reads.
#[derive(Clone, Copy, PartialEq, Eq)]
struct StalledFront {
    queue_id: u64,
    seq_no: u64,
    bypass_runs: usize,
}

/// Held reference to a status array slot waiting for prior reads to complete.
struct StatusMarker {
    array_ptr: StatusArrayPtr,
    index: u32,
    submitted_at: SubmitMark,
}

impl Drop for StatusMarker {
    fn drop(&mut self) {
        com_release(self.array_ptr);
    }
}

impl StatusMarker {
    fn signal(&self, hr: HRESULT) {
        // SAFETY: `StatusMarker` owns a COM reference and `index` was bounds-checked on enqueue.
        let slot = &unsafe { &*self.array_ptr }.inner.slots[self.index as usize];
        slot.store(hr, atomic::Ordering::Release);
        telemetry::record_status_signal(self.submitted_at);
    }
}

enum PendingCommand {
    Read {
        request: RawRequest,
        target: Option<ReadTarget>,
    },
    Status(StatusMarker),
}

struct QueuedRead {
    seq: u64,
    request: RawRequest,
    submitted_at: SubmitMark,
    target: Option<ReadTarget>,
}

struct WorkItem {
    queue_id: u64,
    seq: u64,
    request: RawRequest,
    target: Option<ReadTarget>,
    staging_bytes: u64,
    submitted_at: SubmitMark,
}

struct CoalescedBatch {
    window_start: u64,
    window_end: u64,
    items: Vec<WorkItem>,
}

enum DispatchedWork {
    Single(WorkItem),
    Coalesced(CoalescedBatch),
}

// SAFETY: `RawRequest` pointers target title memory and COM file objects kept
// valid until completion; `StatusMarker` ref-counts its array atomically.
unsafe impl Send for QueueState {}
unsafe impl Send for WorkItem {}
unsafe impl Send for CoalescedBatch {}

struct QueueState {
    tier: usize,
    capacity: usize,
    queue_vclock: u64,
    staged_cmds: Vec<PendingCommand>,
    ready_reads: VecDeque<QueuedRead>,
    pending_statuses: VecDeque<(u64, StatusMarker)>,
    active_reads: BTreeMap<u64, Option<(usize, usize)>>,
    failed_reads: BTreeMap<u64, HRESULT>,
    is_closed: bool,
}

impl QueueState {
    fn new(priority: i8, capacity: u16) -> Self {
        Self {
            tier: priority_to_tier(priority),
            capacity: usize::from(capacity),
            queue_vclock: 0,
            staged_cmds: Vec::new(),
            ready_reads: VecDeque::new(),
            pending_statuses: VecDeque::new(),
            active_reads: BTreeMap::new(),
            failed_reads: BTreeMap::new(),
            is_closed: false,
        }
    }

    #[inline]
    fn occupied_slots(&self) -> usize {
        self.staged_cmds.len()
            + self.ready_reads.len()
            + self.pending_statuses.len()
            + self.active_reads.len()
    }

    #[inline]
    fn has_enqueue_room(&self) -> bool {
        // Retain one sentinel slot free per console ring-buffer semantics.
        self.occupied_slots() + 1 < self.capacity.max(2)
    }

    /// Signals every status marker whose preceding reads on this queue have finished.
    fn drain_ready_statuses(&mut self) {
        while let Some(&(status_seq, _)) = self.pending_statuses.front() {
            let earliest_waiting = self.ready_reads.front().map(|r| r.seq);
            let earliest_active = self.active_reads.keys().next().copied();
            let blocked_by_earlier = earliest_waiting.is_some_and(|s| s < status_seq)
                || earliest_active.is_some_and(|s| s < status_seq);
            if blocked_by_earlier {
                break;
            }

            let Some((_, marker)) = self.pending_statuses.pop_front() else {
                break;
            };
            let remaining_errors = self.failed_reads.split_off(&status_seq);
            let earlier_errors = std::mem::replace(&mut self.failed_reads, remaining_errors);
            let first_error = earlier_errors.into_values().next().unwrap_or(S_OK);
            marker.signal(first_error);
        }
    }
}

struct IoScheduler {
    queues: HashMap<u64, QueueState>,
    dest_index: destinations::Destinations,
    next_queue_id: u64,
    next_seq: u64,
    staging_used: u64,
    staging_limit: u64,
    staging_starved: bool,
    stalled_front: Option<StalledFront>,
    tier_vclock: [u64; 3],
    global_vclock: u64,
    tier_queue_vclock: [u64; 3],
}

impl IoScheduler {
    fn new(staging_limit: u64) -> Self {
        Self {
            queues: HashMap::new(),
            dest_index: destinations::Destinations::default(),
            next_queue_id: 0,
            next_seq: 0,
            staging_used: 0,
            staging_limit,
            staging_starved: false,
            stalled_front: None,
            tier_vclock: [0; 3],
            global_vclock: 0,
            tier_queue_vclock: [0; 3],
        }
    }

    fn register_queue(&mut self, priority: i8, capacity: u16) -> u64 {
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        self.queues.insert(id, QueueState::new(priority, capacity));
        id
    }

    #[cfg(feature = "diagnostics")]
    fn queue_depths(&self) -> (usize, usize) {
        self.queues
            .values()
            .fold((0usize, 0usize), |(wait, run), q| {
                (wait + q.ready_reads.len(), run + q.active_reads.len())
            })
    }

    /// Moves all staged commands for `queue_id` into the executable ready queue.
    fn submit_queue(&mut self, queue_id: u64) {
        let Some(tier) = self.queues.get(&queue_id).map(|q| q.tier) else {
            return;
        };

        // Prevent idle tiers from banking historical virtual-time credit.
        let tier_was_idle = !self
            .queues
            .values()
            .any(|q| q.tier == tier && !q.ready_reads.is_empty());
        if tier_was_idle {
            self.tier_vclock[tier] = self.tier_vclock[tier].max(self.global_vclock);
        }

        let Some(queue) = self.queues.get_mut(&queue_id) else {
            return;
        };
        if queue.ready_reads.is_empty() {
            queue.queue_vclock = queue.queue_vclock.max(self.tier_queue_vclock[tier]);
        }

        let mark = SubmitMark::capture();
        let batch = std::mem::take(&mut queue.staged_cmds);
        for cmd in batch {
            let seq = self.next_seq;
            self.next_seq += 1;
            match cmd {
                PendingCommand::Read { request, target } => {
                    queue.ready_reads.push_back(QueuedRead {
                        seq,
                        request,
                        submitted_at: mark,
                        target,
                    });
                }
                PendingCommand::Status(mut marker) => {
                    marker.submitted_at = mark;
                    queue.pending_statuses.push_back((seq, marker));
                }
            }
        }
        queue.drain_ready_statuses();

        let total_waiting: usize = self.queues.values().map(|q| q.ready_reads.len()).sum();
        telemetry::record_queue_backlog(total_waiting);
    }

    #[inline]
    fn staging_fits(&self, bytes: u64) -> bool {
        self.staging_used == 0 || self.staging_used.saturating_add(bytes) <= self.staging_limit
    }

    fn prune_stale_stall(&mut self) {
        if let Some(stalled) = self.stalled_front {
            let still_head = self
                .queues
                .get(&stalled.queue_id)
                .and_then(|q| q.ready_reads.front())
                .is_some_and(|head| head.seq == stalled.seq_no);
            if !still_head {
                self.stalled_front = None;
            }
        }
    }

    fn candidate_for(&self, queue_id: u64, queue: &QueueState) -> Option<FrontCandidate> {
        let front = queue.ready_reads.front()?;
        Some(FrontCandidate {
            key: FairKey {
                tier_clock: self.tier_vclock[queue.tier],
                tier: queue.tier,
                queue_clock: queue.queue_vclock,
                seq: front.seq,
            },
            queue_id,
            seq: front.seq,
            staging_need: front.request.staging_footprint(),
        })
    }

    /// Selects and starts the next runnable read according to WFQ priority and
    /// bounded head-of-line staging bypass rules, returning `(item, was_hol_bypass)`.
    fn dispatch_next_inner(&mut self) -> Option<(WorkItem, bool)> {
        self.prune_stale_stall();

        let winner = self
            .queues
            .iter()
            .filter_map(|(&qid, q)| self.candidate_for(qid, q))
            .min_by_key(|cand| cand.key)?;

        let (chosen_qid, was_bypass) = if self.staging_fits(winner.staging_need) {
            if self.stalled_front.is_some_and(|s| s.seq_no == winner.seq) {
                self.stalled_front = None;
            }
            (winner.queue_id, false)
        } else {
            let prior_bypasses = self.stalled_front.map_or(0, |s| s.bypass_runs);
            if self.stalled_front.is_none_or(|s| s.seq_no != winner.seq) {
                self.stalled_front = Some(StalledFront {
                    queue_id: winner.queue_id,
                    seq_no: winner.seq,
                    bypass_runs: prior_bypasses,
                });
            }
            if prior_bypasses >= HOL_BYPASS_CAP {
                self.staging_starved = true;
                telemetry::record_staging_stall();
                return None;
            }

            let bypass = self
                .queues
                .iter()
                .filter_map(|(&qid, q)| self.candidate_for(qid, q))
                .filter(|cand| self.staging_fits(cand.staging_need))
                .min_by_key(|cand| cand.key);

            let Some(chosen) = bypass else {
                self.staging_starved = true;
                telemetry::record_staging_stall();
                return None;
            };
            if let Some(stalled) = &mut self.stalled_front {
                stalled.bypass_runs += 1;
            }
            (chosen.queue_id, true)
        };

        let item = self.pop_front_from_queue(chosen_qid)?;
        Some((item, was_bypass))
    }

    fn pop_front_from_queue(&mut self, queue_id: u64) -> Option<WorkItem> {
        let queue = self.queues.get_mut(&queue_id)?;
        let tier = queue.tier;
        let read = queue.ready_reads.pop_front()?;
        let staging_bytes = read.request.staging_footprint();
        let fair_bytes = read.request.fair_bytes();

        queue
            .active_reads
            .insert(read.seq, read.request.address_range());
        self.staging_used += staging_bytes;
        self.global_vclock = self.tier_vclock[tier];
        self.tier_vclock[tier] += fair_bytes * TIER_WEIGHTS[tier];
        self.tier_queue_vclock[tier] = queue.queue_vclock;
        queue.queue_vclock += fair_bytes;

        Some(WorkItem {
            queue_id,
            seq: read.seq,
            request: read.request,
            target: read.target,
            staging_bytes,
            submitted_at: read.submitted_at,
        })
    }

    /// Selects and starts a single runnable read (preserving WFQ + HoL bypass rules).
    #[cfg(test)]
    fn dispatch_next(&mut self) -> Option<WorkItem> {
        self.dispatch_next_inner().map(|(item, _)| item)
    }

    /// Selects the next WFQ-winning read and opportunistically coalesces adjacent/nearby
    /// sequential reads from the same file handle in the same queue up to `256 KiB`
    /// while strictly respecting staging limits, status barriers, and HoL bypass caps.
    fn dispatch_next_batch(&mut self, allow_coalesce: bool) -> Option<DispatchedWork> {
        let (lead, was_bypass) = self.dispatch_next_inner()?;
        if !allow_coalesce || was_bypass || !is_coalescable_file_request(&lead.request) {
            return Some(DispatchedWork::Single(lead));
        }

        let qid = lead.queue_id;
        let lead_source = lead.request.source;
        let win_start = lead.request.offset;
        let Some(mut win_end) = win_start.checked_add(u64::from(lead.request.source_size)) else {
            return Some(DispatchedWork::Single(lead));
        };

        let lead_compressed = lead.request.is_compressed();
        let max_items = if lead_compressed {
            COALESCE_MAX_COMPRESSED_ITEMS
        } else {
            COALESCE_MAX_ITEMS
        };
        let max_window_bytes = if lead_compressed {
            COALESCE_MAX_COMPRESSED_BYTES
        } else {
            COALESCE_MAX_BYTES
        };
        let mut compressed_items = usize::from(lead_compressed);
        let mut compressed_src_bytes = if lead_compressed {
            u64::from(lead.request.source_size)
        } else {
            0
        };
        if win_end.saturating_sub(win_start) > max_window_bytes {
            return Some(DispatchedWork::Single(lead));
        }

        let mut lead = Some(lead);
        let mut merged: Option<Vec<WorkItem>> = None;
        loop {
            let current_len = merged.as_ref().map_or(1, Vec::len);
            if current_len >= max_items {
                break;
            }
            let next_ok = {
                let Some(queue) = self.queues.get(&qid) else {
                    break;
                };
                let Some(next) = queue.ready_reads.front() else {
                    break;
                };
                // Never absorb across a pending status marker so completion notifications
                // for earlier subsets are never delayed behind trailing reads.
                if queue
                    .pending_statuses
                    .front()
                    .is_some_and(|&(st_seq, _)| st_seq < next.seq)
                {
                    break;
                }
                if next.request.is_compressed()
                    && (compressed_items >= COALESCE_MAX_COMPRESSED_ITEMS
                        || compressed_src_bytes.saturating_add(u64::from(next.request.source_size))
                            > COALESCE_MAX_COMPRESSED_BYTES)
                {
                    break;
                }
                let next_staging = next.request.staging_footprint();
                if !self.staging_fits(next_staging) {
                    break;
                }
                can_coalesce_into_window(lead_source, win_start, win_end, &next.request)
                    .filter(|&new_end| new_end.saturating_sub(win_start) <= max_window_bytes)
            };

            let Some(new_end) = next_ok else {
                break;
            };
            let Some(extra) = self.pop_front_from_queue(qid) else {
                break;
            };
            if extra.request.is_compressed() {
                compressed_items += 1;
                compressed_src_bytes =
                    compressed_src_bytes.saturating_add(u64::from(extra.request.source_size));
            }
            win_end = new_end;
            match merged.as_mut() {
                Some(vec) => vec.push(extra),
                None => {
                    let mut vec = Vec::with_capacity(4);
                    if let Some(first_item) = lead.take() {
                        vec.push(first_item);
                    }
                    vec.push(extra);
                    merged = Some(vec);
                }
            }
        }

        let Some(items) = merged else {
            return lead.map(DispatchedWork::Single);
        };

        let count = items.len() as u64;
        COALESCED_BATCHES.fetch_add(1, atomic::Ordering::Relaxed);
        COALESCED_REQUESTS.fetch_add(count, atomic::Ordering::Relaxed);
        COALESCED_SYSCALLS_SAVED.fetch_add(count.saturating_sub(1), atomic::Ordering::Relaxed);
        COALESCED_BYTES.fetch_add(win_end.saturating_sub(win_start), atomic::Ordering::Relaxed);

        Some(DispatchedWork::Coalesced(CoalescedBatch {
            window_start: win_start,
            window_end: win_end,
            items,
        }))
    }

    /// Releases staging capacity held by `item` early (e.g., before synchronous
    /// mip detiling/upload scheduling). Returns `true` if workers were waiting.
    fn release_staging_early(&mut self, item: &mut WorkItem) -> bool {
        self.staging_used -= std::mem::take(&mut item.staging_bytes);
        std::mem::take(&mut self.staging_starved)
    }

    /// Records completion of `item`, updates destination tracking, flushes any
    /// unblocked status entries, and returns whether workers were staging-starved.
    fn complete_work(&mut self, item: &WorkItem, result: Result<(), HRESULT>) -> bool {
        self.staging_used -= item.staging_bytes;
        if let Some(queue) = self.queues.get_mut(&item.queue_id) {
            if let Some(range) = queue.active_reads.remove(&item.seq) {
                self.dest_index.remove(range);
            }
            if let Err(hr) = result {
                queue.failed_reads.insert(item.seq, hr);
            }
            queue.drain_ready_statuses();
        }
        std::mem::take(&mut self.staging_starved)
    }
}

// === Worker pool, hardware sizing & queue operations ===

struct WorkerPool {
    sched: Mutex<IoScheduler>,
    work_ready: Condvar,
    work_done: Condvar,
}

impl WorkerPool {
    fn lock_sched(&self) -> MutexGuard<'_, IoScheduler> {
        self.sched
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

fn staging_env_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_DSTORAGE_STAGING_MB")
            .ok()
            .and_then(|val| parse_staging_mb(&val))
    })
}

fn parse_staging_mb(raw: &str) -> Option<u64> {
    let mb: u64 = raw.trim().parse().ok()?;
    Some(mb.clamp(16, 512) << 20)
}

fn installed_ram_gib() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        const STRUCT_BYTES: u32 = size_of::<MEMORYSTATUSEX>() as u32;
        let mut info = MEMORYSTATUSEX {
            dwLength: STRUCT_BYTES,
            ..MEMORYSTATUSEX::default()
        };
        // SAFETY: `dwLength` equals `size_of::<MEMORYSTATUSEX>()` per Win32 API contract.
        let ok = unsafe { GlobalMemoryStatusEx(&mut info) } != 0;
        ok.then(|| {
            pegasus_core::sim::clamp_physical_ram(info.ullTotalPhys, info.ullAvailPhys).0 >> 30
        })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Hardware-portable worker ceiling scaled by installed physical RAM so
/// 16 GiB systems avoid over-committing decompression scratch buffers while
/// high-memory machines saturate multi-core decode bandwidth.
fn ram_tiered_worker_limit(ram_gib: Option<u64>) -> usize {
    const RAM_TIERS: [(u64, usize); 4] = [(16, 4), (24, 6), (32, 12), (64, 16)];
    let Some(installed_gb) = ram_gib else {
        return 8;
    };
    RAM_TIERS
        .iter()
        .find_map(|&(max_gb, cap)| (installed_gb <= max_gb).then_some(cap))
        .unwrap_or(24)
}

fn resolve_worker_count(ram_gib: Option<u64>, logical_cpus: usize) -> usize {
    logical_cpus.max(1).min(ram_tiered_worker_limit(ram_gib))
}

/// Topology-aware DirectStorage worker concurrency:
/// - Asymmetric CPUs with a dedicated background domain (dual-CCD X3D CCD1 or
///   Intel hybrid E-cores) saturate that complement domain without touching
///   RAGE's V-Cache / P-cores.
/// - Uniform CPUs with `<= 8` physical cores (e.g. 8C/16T `7800X3D`) cap
///   background streaming workers to half the physical cores (`2..=4`) so
///   cold BCPack streaming bursts leave headroom for RAGE render, sim, and submit.
/// - Uniform CPUs with `> 8` physical cores retain the full RAM-tiered ceiling.
fn resolve_effective_worker_count(
    ram_gib: Option<u64>,
    logical_cpus: usize,
    fast_domain_phys_cores: usize,
    bg_domain_mask: Option<usize>,
) -> usize {
    let base = resolve_worker_count(ram_gib, logical_cpus);
    if let Some(bg_mask) = bg_domain_mask {
        let bg_threads = (bg_mask.count_ones() as usize).max(2);
        return base.min(bg_threads).max(1);
    }
    if fast_domain_phys_cores > 0 && fast_domain_phys_cores <= 8 {
        let uniform_cap = (fast_domain_phys_cores / 2).clamp(2, 4);
        return base.min(uniform_cap).max(1);
    }
    base
}

fn worker_pool() -> Option<&'static WorkerPool> {
    static POOL: OnceLock<WorkerPool> = OnceLock::new();
    static LAUNCHED: Once = Once::new();

    let pool = POOL.get_or_init(|| {
        let initial_staging = staging_env_override().unwrap_or(DEFAULT_STAGING_BYTES);
        WorkerPool {
            sched: Mutex::new(IoScheduler::new(initial_staging)),
            work_ready: Condvar::new(),
            work_done: Condvar::new(),
        }
    });

    LAUNCHED.call_once(|| {
        let hw_threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let fast_phys = super::placement::active_domain_physical_cores();
        let bg_mask = super::placement::background_domain_mask();
        let auto_count =
            resolve_effective_worker_count(installed_ram_gib(), hw_threads, fast_phys, bg_mask);
        let count = pegasus_core::env::var("PEGASUS_DSTORAGE_WORKERS")
            .ok()
            .and_then(|val| val.trim().parse::<usize>().ok())
            .map(|workers| workers.clamp(1, 64))
            .unwrap_or(auto_count);

        let mut spawned = 0usize;
        for idx in 0..count {
            let res = std::thread::Builder::new()
                .name(format!("pegasus-ds-{idx}"))
                .spawn(move || worker_main(pool));
            if res.is_ok() {
                spawned += 1;
            }
        }
        tracing::info!(
            workers = spawned,
            auto_count,
            fast_phys,
            bg_pinned = bg_mask.is_some(),
            "dstorage: worker pool ready"
        );

        #[cfg(feature = "diagnostics")]
        pegasus_gpu::on_report(telemetry::emit_report);
    });

    Some(pool)
}

fn cancel_mip_destination(cmd: PendingCommand) {
    if let PendingCommand::Read {
        target: Some(dest), ..
    } = cmd
    {
        gpu_mips::landed(dest, false);
    }
}

fn enqueue_command(this: QueuePtr, cmd: PendingCommand) {
    // SAFETY: valid queue object held by the title.
    let queue_id = unsafe { &*this }.inner.queue_id;
    let Some(pool) = worker_pool() else {
        cancel_mip_destination(cmd);
        return;
    };

    let mut sched = pool.lock_sched();
    loop {
        let Some(queue) = sched.queues.get(&queue_id).filter(|q| !q.is_closed) else {
            drop(sched);
            cancel_mip_destination(cmd);
            return;
        };
        if queue.has_enqueue_room() {
            break;
        }
        // Auto-submit only when the queue is full of unsubmitted commands to avoid
        // deadlocking the calling thread; normal title batches fit comfortably.
        if !queue.staged_cmds.is_empty() {
            sched.submit_queue(queue_id);
            pool.work_ready.notify_all();
            continue;
        }
        let _wait_stall = pegasus_gpu::stall_prof::scope(
            pegasus_gpu::stall_prof::StallBucket::DstorageEnqueueWait,
        );
        sched = pool
            .work_done
            .wait(sched)
            .unwrap_or_else(|poison| poison.into_inner());
    }

    let IoScheduler {
        queues, dest_index, ..
    } = &mut *sched;
    let Some(queue) = queues.get_mut(&queue_id) else {
        drop(sched);
        cancel_mip_destination(cmd);
        return;
    };
    if let PendingCommand::Read { request, .. } = &cmd {
        dest_index.add(request.address_range());
    }
    queue.staged_cmds.push(cmd);
}

fn shutdown_queue(queue_id: u64) {
    let Some(pool) = worker_pool() else {
        return;
    };

    let mut aborted_mips = Vec::new();
    let mut sched = pool.lock_sched();
    {
        let IoScheduler {
            queues, dest_index, ..
        } = &mut *sched;
        let Some(queue) = queues.get_mut(&queue_id) else {
            return;
        };
        queue.is_closed = true;

        for cmd in queue.staged_cmds.drain(..) {
            if let PendingCommand::Read { request, target } = cmd {
                dest_index.remove(request.address_range());
                if let Some(d) = target {
                    aborted_mips.push(d);
                }
            }
        }
        for read in queue.ready_reads.drain(..) {
            dest_index.remove(read.request.address_range());
            if let Some(d) = read.target {
                aborted_mips.push(d);
            }
        }
        // Drops every `StatusMarker`, releasing held COM references.
        queue.pending_statuses.clear();
    }

    // Wait for reads already executing on workers before returning, because they
    // still hold destination pointers into title memory.
    while sched
        .queues
        .get(&queue_id)
        .is_some_and(|q| !q.active_reads.is_empty())
    {
        let _wait_stall = pegasus_gpu::stall_prof::scope(
            pegasus_gpu::stall_prof::StallBucket::DstorageEnqueueWait,
        );
        sched = pool
            .work_done
            .wait(sched)
            .unwrap_or_else(|poison| poison.into_inner());
    }
    sched.queues.remove(&queue_id);
    pool.work_done.notify_all();
    drop(sched);

    // Notify GPU mip tracker outside the scheduler lock to avoid lock inversion.
    for dest in aborted_mips {
        gpu_mips::landed(dest, false);
    }
}

/// DirectStorage workers stream textures, foliage, and LOD meshes on demand, so they run
/// cooperatively at `THREAD_PRIORITY_NORMAL` (same tier as `sim` and `rage-render-main`,
/// strictly below `+1` `pegasus-submit` / `rage-subrender` and `+2` `pegasus-frame-pacer` /
/// XMA audio `TIME_CRITICAL`) so cold streaming bursts never preempt frame submission.
/// Non-critical disk-cache persistence stays `BELOW_NORMAL` in `dstorage/store.rs`.
#[cfg(windows)]
const fn dstorage_worker_priority_for(_prio_fix_enabled: bool) -> i32 {
    windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL
}

#[cfg(windows)]
fn dstorage_worker_priority() -> i32 {
    dstorage_worker_priority_for(super::placement::cpu_prio_fix_enabled())
}

fn worker_main(pool: &'static WorkerPool) {
    // Pin background decompression onto CCD1 / E-cores on asymmetric CPUs
    // (`7950X3D`, `14900K`) so streaming never evicts RAGE's V-Cache / P-cores.
    super::placement::pin_background_thread();

    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading as win_threading;
        // SAFETY: pseudo-handle is always valid for the current worker thread.
        unsafe {
            win_threading::SetThreadPriority(
                win_threading::GetCurrentThread(),
                dstorage_worker_priority(),
            );
        }
    }

    let allow_coalesce = coalesce_enabled();
    let mut sched = pool.lock_sched();
    loop {
        let Some(work) = sched.dispatch_next_batch(allow_coalesce) else {
            sched = pool
                .work_ready
                .wait(sched)
                .unwrap_or_else(|poison| poison.into_inner());
            continue;
        };
        drop(sched);

        match work {
            DispatchedWork::Single(mut item) => {
                pegasus_gpu::inquisitor_bridge::ensure_thread_registered(
                    pegasus_core::inquisitor::ThreadRole::IoWorker,
                );
                telemetry::record_dispatch(item.submitted_at);
                let result = {
                    let _inq = pegasus_core::inquisitor::span(
                        pegasus_core::inquisitor::SpanKind::DStorageIo,
                        "dstorage::execute_request",
                        u64::from(item.request.destination_size),
                    );
                    execute_request(&item.request, item.target.as_ref())
                };
                sched = finish_executed_item(pool, &mut item, result);
            }
            DispatchedWork::Coalesced(mut batch) => {
                pegasus_gpu::inquisitor_bridge::ensure_thread_registered(
                    pegasus_core::inquisitor::ThreadRole::IoWorker,
                );
                for item in &batch.items {
                    telemetry::record_dispatch(item.submitted_at);
                }
                let results = {
                    let _inq = pegasus_core::inquisitor::span(
                        pegasus_core::inquisitor::SpanKind::DStorageIo,
                        "dstorage::execute_coalesced_batch",
                        batch.items.len() as u64,
                    );
                    execute_coalesced_batch(&batch)
                };
                // Pass 1: release all `Buffer` staging footprints under a SINGLE `pool.lock_sched()`
                // before GPU mip landing (eliminating per-item mutex churn on coalesced batches).
                let has_buffer_staging = batch.items.iter().any(|it| {
                    matches!(it.target, Some(ReadTarget::Buffer(_))) && it.staging_bytes > 0
                });
                if has_buffer_staging {
                    let mut freed_any = false;
                    {
                        let mut guard = pool.lock_sched();
                        for item in &mut batch.items {
                            if matches!(item.target, Some(ReadTarget::Buffer(_)))
                                && item.staging_bytes > 0
                            {
                                freed_any |= guard.release_staging_early(item);
                            }
                        }
                    }
                    if freed_any {
                        pool.work_ready.notify_all();
                    }
                }
                // Pass 2 (unlocked): land GPU mip destinations and record telemetry.
                for (item, result) in batch.items.iter_mut().zip(results.iter()) {
                    if let Some(dest) = item.target.take() {
                        gpu_mips::landed(dest, result.is_ok());
                    }
                    let outcome = result.unwrap_or(Outcome::Errored);
                    telemetry::record_completion(&item.request, outcome);
                }
                // Pass 3: commit all completions under ONE `pool.lock_sched()` reused as `sched`.
                sched = pool.lock_sched();
                let mut wake_workers = false;
                for (item, result) in batch.items.iter_mut().zip(results) {
                    wake_workers |= sched.complete_work(item, result.map(|_| ()));
                }
                if wake_workers {
                    pool.work_ready.notify_all();
                }
                pool.work_done.notify_all();
            }
        }
    }
}

fn finish_executed_item<'a>(
    pool: &'a WorkerPool,
    item: &mut WorkItem,
    result: Result<Outcome, HRESULT>,
) -> MutexGuard<'a, IoScheduler> {
    // Free source staging capacity prior to synchronous mip detile/upload
    // queuing so waiting reads can enter staging without stalling on GPU work.
    if matches!(item.target, Some(ReadTarget::Buffer(_))) && item.staging_bytes > 0 {
        let mut guard = pool.lock_sched();
        if guard.release_staging_early(item) {
            pool.work_ready.notify_all();
        }
    }

    // Complete transient mip-buffer landing strictly BEFORE writing any
    // subsequent status entry so title texture views see queued uploads.
    if let Some(dest) = item.target.take() {
        gpu_mips::landed(dest, result.is_ok());
    }

    let outcome = result.unwrap_or(Outcome::Errored);
    telemetry::record_completion(&item.request, outcome);

    let mut sched = pool.lock_sched();
    let wake_workers = sched.complete_work(item, result.map(|_| ()));
    if wake_workers {
        pool.work_ready.notify_all();
    }
    pool.work_done.notify_all();
    sched
}

// === Request execution, decompression & destination transfer ===

fn report_request_error(req: &RawRequest, hr: HRESULT, detail: &str) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", req.options),
        offset = req.offset,
        source_size = req.source_size,
        destination_size = req.destination_size,
        intermediate_size = req.intermediate_size,
        tag = req.tag,
        name = %decode_cstr(req.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request error: {detail}"
    );
    hr
}

fn reject_page_destination(req: &RawRequest) -> HRESULT {
    static LOGGED_ONCE: Once = Once::new();
    LOGGED_ONCE.call_once(|| {
        tracing::error!(
            options = format_args!("{:#x}", req.options),
            destination_size = req.destination_size,
            name = %decode_cstr(req.name),
            "dstorage: physical-page destinations are unsupported; failing request"
        );
    });
    E_NOTIMPL
}

thread_local! {
    /// Dedicated thread-local bounce buffer (`<= 256 KiB`) for coalesced NVMe reads,
    /// kept separate from `WORKER_SCRATCH` so two-stage zlib+BCPack decoding never
    /// double-borrows `WORKER_SCRATCH`.
    static COALESCE_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Reads `[window_start, window_start + total_len)` from `file` in a single contiguous
/// OS read loop, returning `Ok(bytes_read)` (stopping cleanly at EOF without poisoning
/// earlier requests whose ranges lie inside the file) or `Err(hr)` on hard I/O error.
fn read_file_window_partial(
    file: &File,
    window_start: u64,
    dst: &mut [u8],
) -> Result<usize, HRESULT> {
    let mut copied = 0usize;
    while copied < dst.len() {
        match file.seek_read(&mut dst[copied..], window_start + copied as u64) {
            Ok(0) => break,
            Ok(n) => copied += n,
            Err(err) => return Err(win32_error_to_hr(&err)),
        }
    }
    Ok(copied)
}

/// Executes a coalesced batch of sequential requests sharing one file handle via a single
/// contiguous OS read up to `256 KiB`, preserving exact per-request slices, offsets,
/// disk-cache hits, decompression pipelines, and isolated per-request error semantics.
fn execute_coalesced_batch(batch: &CoalescedBatch) -> Vec<Result<Outcome, HRESULT>> {
    let total_len = (batch.window_end.saturating_sub(batch.window_start)) as usize;
    let _stall =
        pegasus_gpu::stall_prof::scope(pegasus_gpu::stall_prof::StallBucket::DstorageCoalesce);
    let _zone = pegasus_tracy::zone!(
        "dstorage: coalesced batch",
        "{} reqs / {} B",
        batch.items.len(),
        total_len
    );
    let Some(first) = batch.items.first() else {
        return Vec::new();
    };
    if first.request.is_memory_source() || first.request.source.is_null() {
        return batch
            .items
            .iter()
            .map(|item| execute_request(&item.request, item.target.as_ref()))
            .collect();
    }

    // Pre-probe the persistent disk cache for compressed requests BEFORE touching the
    // source archive so 100% cache-hit batches pay zero OS archive `seek_read` I/O, and
    // partial-hit batches narrow their OS read window strictly to the cache misses.
    let mut pre_results: Vec<Option<Result<Outcome, HRESULT>>> = vec![None; batch.items.len()];
    let mut need_start = u64::MAX;
    let mut need_end = 0u64;
    let verify_cache = disk_cache::verify_mode();
    for (idx, item) in batch.items.iter().enumerate() {
        let req = &item.request;
        if !verify_cache && (req.bc_format() != 0 || req.uses_zlib()) {
            let cache_lookup = disk_cache::probe(req, open_file_tag(req));
            let cached = cache_lookup
                .as_ref()
                .and_then(|lookup| telemetry::measure_stage(Stage::CacheIo, || lookup.fetch()));
            if let Some(payload) = cached {
                let dst_len = req.destination_size as usize;
                let cached_bytes = payload.as_slice();
                let copy_len = cached_bytes.len().min(dst_len);
                let res = telemetry::measure_stage(Stage::DestWrite, || {
                    write_destination(req, item.target.as_ref(), dst_len, |out| {
                        out[..copy_len].copy_from_slice(&cached_bytes[..copy_len]);
                        Ok(copy_len)
                    })
                })
                .map(|()| Outcome::CacheHit);
                pre_results[idx] = Some(res);
                continue;
            }
        }
        need_start = need_start.min(req.offset);
        need_end = need_end.max(req.offset.saturating_add(u64::from(req.source_size)));
    }
    if need_start >= need_end {
        return pre_results
            .into_iter()
            .map(|r| r.unwrap_or(Ok(Outcome::CacheHit)))
            .collect();
    }
    let read_len = (need_end - need_start) as usize;

    // SAFETY: all coalesced items share a live `ComObject<OpenFile>` held open until completion.
    let file_handle = &unsafe { &*first.request.source.cast::<ComObject<OpenFile>>() }
        .inner
        .file;

    COALESCE_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < read_len {
            buf.resize(read_len, 0);
        }
        let read_res = telemetry::measure_stage(Stage::SourceRead, || {
            read_file_window_partial(file_handle, need_start, &mut buf[..read_len])
        });

        let Ok(bytes_read) = read_res else {
            // Fall back to per-request execution on hard OS I/O error so each item
            // attributes its own exact error without tainting neighbors.
            return batch
                .items
                .iter()
                .zip(pre_results)
                .map(|(item, pre)| {
                    pre.unwrap_or_else(|| execute_request(&item.request, item.target.as_ref()))
                })
                .collect();
        };

        let window = &buf[..bytes_read];
        batch
            .items
            .iter()
            .zip(pre_results)
            .map(|(item, pre)| {
                if let Some(done) = pre {
                    return done;
                }
                let req = &item.request;
                let rel_start = (req.offset.saturating_sub(need_start)) as usize;
                let rel_end = rel_start.saturating_add(req.source_size as usize);
                if rel_end > bytes_read {
                    return Err(report_request_error(
                        req,
                        HRESULT_HANDLE_EOF,
                        "coalesced file read reached EOF",
                    ));
                }
                execute_request_with_prefetched(
                    req,
                    item.target.as_ref(),
                    &window[rel_start..rel_end],
                )
            })
            .collect()
    })
}

/// Completes a single request whose source file slice has already been fetched into
/// `prefetched`, preserving exact cache lookup, two-stage decompression, and destination
/// page-guard write behavior.
fn execute_request_with_prefetched(
    req: &RawRequest,
    dest: Option<&ReadTarget>,
    prefetched: &[u8],
) -> Result<Outcome, HRESULT> {
    let bc_fmt = req.bc_format();
    let dst_len = req.destination_size as usize;

    // Path 1: Uncompressed direct transfer from prefetched slice.
    if bc_fmt == 0 && !req.uses_zlib() {
        if req.source_size > req.destination_size {
            return Err(report_request_error(
                req,
                E_INVALIDARG,
                "source_size exceeds destination_size",
            ));
        }
        if !matches!(dest, Some(ReadTarget::TitleMemory | ReadTarget::Buffer(_))) {
            return Err(report_request_error(
                req,
                E_INVALIDARG,
                "invalid destination for direct copy",
            ));
        }
        let copy_len = prefetched.len();
        return telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, copy_len, |out| {
                out.copy_from_slice(prefetched);
                Ok(copy_len)
            })
        })
        .map(|()| Outcome::DirectCopy)
        .map_err(|hr| report_request_error(req, hr, "direct destination write failed"));
    }

    // Path 2: Compressed transfer (zlib, BCPack, or zlib -> BCPack).
    let tables = if bc_fmt != 0 {
        Some(builtin_bcpack_tables()?)
    } else {
        None
    };

    let cache_lookup = disk_cache::probe(req, open_file_tag(req));
    let cached = cache_lookup
        .as_ref()
        .and_then(|lookup| telemetry::measure_stage(Stage::CacheIo, || lookup.fetch()));

    if let (Some(lookup), Some(payload)) = (&cache_lookup, cached) {
        let cached_bytes = payload.as_slice();
        if disk_cache::verify_mode() {
            let mut verify_buf = vec![0u8; dst_len];
            let fresh_len = with_prefetched_decode_input(req, bc_fmt, prefetched, |src| {
                run_final_codec(req, bc_fmt, tables, src, &mut verify_buf)
            })
            .ok();
            lookup.verify_against_decode(req, cached_bytes, fresh_len.map(|n| &verify_buf[..n]));
        }

        let copy_len = cached_bytes.len().min(dst_len);
        telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, dst_len, |out| {
                out[..copy_len].copy_from_slice(&cached_bytes[..copy_len]);
                Ok(copy_len)
            })
        })?;
        return Ok(Outcome::CacheHit);
    }

    let mut write_ticket = None;
    with_prefetched_decode_input(req, bc_fmt, prefetched, |decode_input| {
        telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, dst_len, |out| {
                let produced = run_final_codec(req, bc_fmt, tables, decode_input, out)?;
                if let Some(lookup) = &cache_lookup {
                    write_ticket = telemetry::measure_stage(Stage::CacheIo, || {
                        lookup.reserve_write(&out[..produced])
                    });
                }
                Ok(produced)
            })
        })
    })?;

    if let (Some(lookup), Some(ticket)) = (cache_lookup, write_ticket) {
        lookup.enqueue_write(ticket);
    }
    Ok(Outcome::Decompressed)
}

fn with_prefetched_decode_input<R>(
    req: &RawRequest,
    bc_fmt: u8,
    prefetched: &[u8],
    consume: impl FnOnce(&[u8]) -> Result<R, HRESULT>,
) -> Result<R, HRESULT> {
    let two_stage = bc_fmt != 0 && req.uses_zlib();
    if !two_stage {
        return consume(prefetched);
    }
    with_worker_scratch(|scratch| {
        let inter_cap = req.intermediate_size as usize;
        let inter = scratch.ensure_inter(inter_cap);
        let written = inflate_zlib(prefetched, inter)
            .map_err(|hr| report_request_error(req, hr, "stage-1 zlib inflate"))?;
        consume(&inter[..written])
    })
}

fn execute_request(req: &RawRequest, dest: Option<&ReadTarget>) -> Result<Outcome, HRESULT> {
    let _zone = pegasus_tracy::zone!("dstorage: execute", "{} B", req.destination_size);

    if (req.options & OPT_DEST_PAGES) != 0 {
        return Err(reject_page_destination(req));
    }

    if (req.options & !OPT_SUPPORTED_MASK) != 0 {
        return Err(report_request_error(
            req,
            E_NOTIMPL,
            "unsupported request option bits",
        ));
    }

    if req.source.is_null() || req.destination.is_null() {
        return Err(report_request_error(
            req,
            E_INVALIDARG,
            "null source or destination pointer",
        ));
    }

    let bc_fmt = req.bc_format();
    let dst_len = req.destination_size as usize;

    // Path 1: Uncompressed direct transfer.
    if bc_fmt == 0 && !req.uses_zlib() {
        return execute_direct_copy(req, dest);
    }

    // Path 2: Compressed transfer (zlib, BCPack, or zlib -> BCPack).
    let tables = if bc_fmt != 0 {
        Some(builtin_bcpack_tables()?)
    } else {
        None
    };

    let cache_lookup = disk_cache::probe(req, open_file_tag(req));
    let cached = cache_lookup
        .as_ref()
        .and_then(|lookup| telemetry::measure_stage(Stage::CacheIo, || lookup.fetch()));

    if let (Some(lookup), Some(payload)) = (&cache_lookup, cached) {
        let cached_bytes = payload.as_slice();
        if disk_cache::verify_mode() {
            let mut verify_buf = vec![0u8; dst_len];
            let fresh_len = with_decode_input(req, bc_fmt, |src| {
                run_final_codec(req, bc_fmt, tables, src, &mut verify_buf)
            })
            .ok();
            lookup.verify_against_decode(req, cached_bytes, fresh_len.map(|n| &verify_buf[..n]));
        }

        let copy_len = cached_bytes.len().min(dst_len);
        telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, dst_len, |out| {
                out[..copy_len].copy_from_slice(&cached_bytes[..copy_len]);
                Ok(copy_len)
            })
        })?;
        return Ok(Outcome::CacheHit);
    }

    let mut write_ticket = None;
    with_decode_input(req, bc_fmt, |decode_input| {
        telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, dst_len, |out| {
                let produced = run_final_codec(req, bc_fmt, tables, decode_input, out)?;
                if let Some(lookup) = &cache_lookup {
                    write_ticket = telemetry::measure_stage(Stage::CacheIo, || {
                        lookup.reserve_write(&out[..produced])
                    });
                }
                Ok(produced)
            })
        })
    })?;

    if let (Some(lookup), Some(ticket)) = (cache_lookup, write_ticket) {
        lookup.enqueue_write(ticket);
    }

    tracing::trace!(
        options = format_args!("{:#x}", req.options),
        offset = req.offset,
        dst_len,
        "dstorage: compressed request complete"
    );
    Ok(Outcome::Decompressed)
}

/// Per-worker reusable staging buffers (source read + two-stage zlib inflate),
/// eliminating per-chunk heap allocation and zeroing churn across `data\ttdb`
/// streaming bursts while bounding steady-state retention to 8 MiB per buffer.
const WORKER_SCRATCH_RETAIN_CAP: usize = 8 << 20;

#[derive(Default)]
struct WorkerScratch {
    source_buf: Vec<u8>,
    inter_buf: Vec<u8>,
}

impl WorkerScratch {
    fn ensure_source(&mut self, len: usize) -> &mut [u8] {
        if self.source_buf.len() < len {
            self.source_buf.resize(len, 0);
        }
        &mut self.source_buf[..len]
    }

    fn ensure_inter(&mut self, len: usize) -> &mut [u8] {
        if self.inter_buf.len() < len {
            self.inter_buf.resize(len, 0);
        }
        &mut self.inter_buf[..len]
    }

    fn trim_oversized(&mut self) {
        if self.source_buf.capacity() > WORKER_SCRATCH_RETAIN_CAP {
            self.source_buf.clear();
            self.source_buf.shrink_to(WORKER_SCRATCH_RETAIN_CAP);
        }
        if self.inter_buf.capacity() > WORKER_SCRATCH_RETAIN_CAP {
            self.inter_buf.clear();
            self.inter_buf.shrink_to(WORKER_SCRATCH_RETAIN_CAP);
        }
    }
}

thread_local! {
    static WORKER_SCRATCH: RefCell<WorkerScratch> = const {
        RefCell::new(WorkerScratch {
            source_buf: Vec::new(),
            inter_buf: Vec::new(),
        })
    };
}

fn with_worker_scratch<R>(work: impl FnOnce(&mut WorkerScratch) -> R) -> R {
    WORKER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let out = work(&mut scratch);
        scratch.trim_oversized();
        out
    })
}

fn execute_direct_copy(req: &RawRequest, dest: Option<&ReadTarget>) -> Result<Outcome, HRESULT> {
    if req.source_size > req.destination_size {
        return Err(report_request_error(
            req,
            E_INVALIDARG,
            "source_size exceeds destination_size",
        ));
    }
    if !matches!(dest, Some(ReadTarget::TitleMemory | ReadTarget::Buffer(_))) {
        return Err(report_request_error(
            req,
            E_INVALIDARG,
            "invalid destination for direct copy",
        ));
    }

    let copy_len = req.source_size as usize;
    if req.is_memory_source() {
        return telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, copy_len, |out| {
                read_source_into(req, out)?;
                Ok(copy_len)
            })
        })
        .map(|()| Outcome::DirectCopy)
        .map_err(|hr| report_request_error(req, hr, "direct destination write failed"));
    }

    // Stage file reads into the worker's reusable bounce buffer before touching
    // title memory: kernel `ReadFile` fails with ERROR_INVALID_USER_BUFFER on
    // guarded GPU pages, whereas a user-mode copy faults cleanly through the handler.
    with_worker_scratch(|scratch| {
        let staged = scratch.ensure_source(copy_len);
        read_source_into(req, staged)
            .map_err(|hr| report_request_error(req, hr, "direct file read failed"))?;

        telemetry::measure_stage(Stage::DestWrite, || {
            write_destination(req, dest, copy_len, |out| {
                out.copy_from_slice(staged);
                Ok(copy_len)
            })
        })
        .map(|()| Outcome::DirectCopy)
        .map_err(|hr| report_request_error(req, hr, "direct destination write failed"))
    })
}

fn open_file_tag(req: &RawRequest) -> Option<&disk_cache::SourceFileTag> {
    if req.is_memory_source() {
        return None;
    }
    // SAFETY: non-memory request source is a live `ComObject<OpenFile>` kept
    // alive by the title until completion.
    unsafe { &*req.source.cast::<ComObject<OpenFile>>() }
        .inner
        .file_tag
        .as_ref()
}

/// Loads the compressed source into thread-local worker scratch (zero-copy for
/// memory sources), optionally executes the first-stage zlib inflate into the
/// worker's reusable intermediate buffer, and invokes `consume` with the bytes
/// ready for the terminal codec.
fn with_decode_input<R>(
    req: &RawRequest,
    bc_fmt: u8,
    consume: impl FnOnce(&[u8]) -> Result<R, HRESULT>,
) -> Result<R, HRESULT> {
    let src_len = req.source_size as usize;
    let two_stage = bc_fmt != 0 && req.uses_zlib();

    if req.is_memory_source() {
        // SAFETY: title guarantees source memory stays valid through completion.
        let mem_src = unsafe { std::slice::from_raw_parts(req.source.cast::<u8>(), src_len) };
        if !two_stage {
            return consume(mem_src);
        }
        return with_worker_scratch(|scratch| {
            let inter_cap = req.intermediate_size as usize;
            let inter = scratch.ensure_inter(inter_cap);
            let written = inflate_zlib(mem_src, inter)
                .map_err(|hr| report_request_error(req, hr, "stage-1 zlib inflate"))?;
            consume(&inter[..written])
        });
    }

    with_worker_scratch(|scratch| {
        {
            let _zone = pegasus_tracy::zone!("dstorage: fetch source");
            let raw_dst = scratch.ensure_source(src_len);
            read_source_into(req, raw_dst)
                .map_err(|hr| report_request_error(req, hr, "reading compressed source"))?;
        }
        if two_stage {
            let inter_cap = req.intermediate_size as usize;
            if scratch.inter_buf.len() < inter_cap {
                scratch.inter_buf.resize(inter_cap, 0);
            }
            let written = inflate_zlib(
                &scratch.source_buf[..src_len],
                &mut scratch.inter_buf[..inter_cap],
            )
            .map_err(|hr| report_request_error(req, hr, "stage-1 zlib inflate"))?;
            consume(&scratch.inter_buf[..written])
        } else {
            consume(&scratch.source_buf[..src_len])
        }
    })
}

/// Executes the terminal decompression stage directly into `dst`.
fn run_final_codec(
    req: &RawRequest,
    bc_fmt: u8,
    tables: Option<&Tables>,
    src: &[u8],
    dst: &mut [u8],
) -> Result<usize, HRESULT> {
    if let Some(tbl) = tables {
        telemetry::measure_stage(Stage::BcpackDecode, || {
            bcpack::decode(bc_fmt, src, dst, tbl)
        })
        .map(|()| dst.len())
        .map_err(|err| report_request_error(req, HRESULT_INVALID_DATA, &err.to_string()))
    } else {
        inflate_zlib(src, dst).map_err(|hr| report_request_error(req, hr, "zlib inflate"))
    }
}

fn read_source_into(req: &RawRequest, dst: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = pegasus_tracy::zone!("dstorage: source io");
    telemetry::measure_stage(Stage::SourceRead, || read_source_raw(req, dst))
}

fn read_source_raw(req: &RawRequest, dst: &mut [u8]) -> Result<(), HRESULT> {
    if req.is_memory_source() {
        // SAFETY: title guarantees source memory spans `dst.len()` bytes until completion.
        let src = unsafe { std::slice::from_raw_parts(req.source.cast::<u8>(), dst.len()) };
        dst.copy_from_slice(src);
        return Ok(());
    }
    // SAFETY: file source points to a valid `ComObject<OpenFile>` held open by the title.
    let opened = unsafe { &*req.source.cast::<ComObject<OpenFile>>() };
    let file_handle = &opened.inner.file;

    let mut copied = 0usize;
    while copied < dst.len() {
        match file_handle.seek_read(&mut dst[copied..], req.offset + copied as u64) {
            Ok(0) => return Err(HRESULT_HANDLE_EOF),
            Ok(n) => copied += n,
            Err(err) => return Err(win32_error_to_hr(&err)),
        }
    }
    Ok(())
}

/// Inflates an RFC 1950 zlib stream into `dst`, returning bytes produced.
fn inflate_zlib(src: &[u8], dst: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = pegasus_tracy::zone!("dstorage: zlib inflate");
    telemetry::measure_stage(Stage::ZlibInflate, || inflate_zlib_impl(src, dst))
}

fn inflate_zlib_impl(src: &[u8], dst: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static ZLIB_STATE: RefCell<zlib_rs::Inflate> =
            RefCell::new(zlib_rs::Inflate::new(true, 15));
    }

    ZLIB_STATE.with_borrow_mut(|inflater| {
        inflater.reset(true);

        // `zlib_rs::Inflate::decompress` cannot distinguish a valid empty stream
        // from output exhaustion when given a 0-byte slice, so substitute a
        // 1-byte stack scratch buffer and verify `written <= dst_cap`.
        let dst_cap = dst.len();
        let mut zero_scratch = [0u8; 1];
        let target = if dst_cap == 0 {
            &mut zero_scratch[..]
        } else {
            dst
        };

        let mut src_cursor = 0usize;
        let mut dst_cursor = 0usize;
        let outcome = loop {
            match inflater.decompress(
                &src[src_cursor..],
                &mut target[dst_cursor..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = inflater.total_in() as usize;
                    let next_out = inflater.total_out() as usize;
                    if next_in == src_cursor && next_out == dst_cursor {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    src_cursor = next_in;
                    dst_cursor = next_out;
                }
                other => break other,
            }
        };

        let written = inflater.total_out() as usize;
        match outcome {
            Ok(zlib_rs::Status::StreamEnd) if written <= dst_cap => Ok(written),
            other => {
                tracing::debug!(status = ?other, written, dst_cap, "dstorage: zlib inflate failed");
                Err(HRESULT_INVALID_DATA)
            }
        }
    })
}

fn builtin_bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);

    match TABLES.get_or_init(|| {
        Tables::builtin().map_err(|err| format!("built-in BCPack tables failed to load: {err}"))
    }) {
        Ok(tbl) => Ok(tbl),
        Err(reason) => {
            if !WARNED.swap(true, atomic::Ordering::Relaxed) {
                tracing::warn!("dstorage: BCPack decoding unavailable: {reason}");
            } else {
                tracing::trace!("dstorage: BCPack decode skipped (tables unavailable)");
            }
            Err(E_NOTIMPL)
        }
    }
}

/// Executes `writer` against the destination slice (`len` bytes), coordinating
/// GPU page guards for title-memory targets while writing directly into
/// transient mip-streaming buffers.
fn write_destination(
    req: &RawRequest,
    dest: Option<&ReadTarget>,
    len: usize,
    writer: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = pegasus_tracy::zone!("dstorage: write destination");
    match dest {
        Some(ReadTarget::Buffer(_hold)) => {
            // SAFETY: the held mip buffer covers `destination_size >= len` bytes
            // for the entire lifetime of this request.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(req.destination.cast::<u8>(), len) };
            writer(slice).map(|_| ())
        }
        Some(ReadTarget::TitleMemory) => {
            let addr = req.destination as usize;
            pegasus_gpu::kernel_write_begins(addr, len);
            // SAFETY: title owns `[addr, addr + destination_size)` until status completes.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(req.destination.cast::<u8>(), len) };
            let write_res = writer(slice);
            // Always notify the GPU layer after the user-mode write finishes
            // (even on partial failure) so dirty pages are never missed.
            pegasus_gpu::kernel_wrote(addr, len);
            write_res.map(|_| ())
        }
        Some(ReadTarget::Declined) | None => Err(E_INVALIDARG),
    }
}
// DirectStorage unit tests covering factory ABI, WFQ scheduler, mip landing, and zlib decode.
#[cfg(all(test, target_pointer_width = "64"))]
mod unit_tests {
    use super::super::xgameruntime::Guid;
    #[cfg(windows)]
    use super::dstorage_worker_priority;
    use super::{
        ComObject, DEFAULT_STAGING_BYTES, DStorageGetFactory, E_INVALIDARG, E_NOINTERFACE,
        E_PENDING, FACTORY_IID, HOL_BYPASS_CAP, HRESULT_HANDLE_EOF, HRESULT_INVALID_DATA,
        IoScheduler, OPT_SRC_MEMORY, OPT_ZLIB, PendingCommand, QueueDesc, QueueObject, RawRequest,
        ReadTarget, S_OK, StatusArrayPtr, StatusArrayState, StatusMarker, SubmitMark,
        WORKER_SCRATCH, WORKER_SCRATCH_RETAIN_CAP, atomic, com_add_ref, com_release,
        destination_in_flight, factory_create_queue, factory_create_status_array, gpu_mips,
        inflate_zlib_impl, parse_staging_mb, queue_close, queue_enqueue_request,
        resolve_effective_worker_count, resolve_worker_count, status_get_hresult,
        status_is_complete, with_worker_scratch, worker_pool,
    };
    use std::ptr;

    #[test]
    fn factory_entry_validates_iid_and_output_pointer() {
        let mut factory_ptr = ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY_IID, &mut factory_ptr), S_OK);
        assert!(!factory_ptr.is_null());

        let bogus = Guid::new(1, 2, 3, [4; 8]);
        let mut bad = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&bogus, &mut bad), E_NOINTERFACE);
        assert_eq!(
            DStorageGetFactory(std::ptr::null(), &mut bad),
            E_NOINTERFACE
        );
        assert_eq!(
            DStorageGetFactory(&FACTORY_IID, std::ptr::null_mut()),
            E_INVALIDARG
        );
    }

    #[test]
    fn staging_footprint_accounts_for_file_and_two_stage_buffers() {
        let src = 8 << 20;
        let inter = 24 << 20;
        let dst = 64 << 20;

        assert_eq!(
            zero_request(0, src, inter, dst).staging_footprint() * 4,
            DEFAULT_STAGING_BYTES
        );
        assert_eq!(
            zero_request(OPT_SRC_MEMORY, src, inter, dst).staging_footprint(),
            0
        );
        assert_eq!(
            zero_request(OPT_ZLIB, src, inter, dst).staging_footprint(),
            u64::from(src)
        );
        assert_eq!(
            zero_request(OPT_ZLIB | (1 << 1), src, inter, dst).staging_footprint(),
            DEFAULT_STAGING_BYTES
        );
        assert_eq!(
            zero_request(OPT_SRC_MEMORY | OPT_ZLIB | (1 << 1), src, inter, dst).staging_footprint(),
            u64::from(inter)
        );
    }

    #[test]
    fn worker_count_scales_by_ram_tier_and_cpu_count() {
        let cases = [
            (Some(15), 16, 4),
            (Some(16), 16, 4),
            (Some(17), 16, 6),
            (Some(23), 16, 6),
            (Some(24), 16, 6),
            (Some(25), 16, 12),
            (Some(31), 24, 12),
            (Some(32), 16, 12),
            (Some(33), 32, 16),
            (Some(63), 32, 16),
            (Some(64), 32, 16),
            (Some(65), 32, 24),
            (Some(128), 32, 24),
            (None, 12, 8),
            (Some(32), 4, 4),
            (Some(16), 0, 1),
        ];
        for (ram, cpus, expected) in cases {
            assert_eq!(resolve_worker_count(ram, cpus), expected);
        }
        assert_eq!(parse_staging_mb("8"), Some(16 << 20));
        assert_eq!(parse_staging_mb("64"), Some(64 << 20));
        assert_eq!(parse_staging_mb("2048"), Some(512 << 20));
        assert_eq!(parse_staging_mb("bad"), None);
    }

    #[test]
    fn effective_worker_count_avoids_8c_oversubscription_and_uses_bg_domain() {
        // Uniform 8C/16T (7800X3D, 32 GiB): capped at 4 so RAGE render/sim/submit keep 4 cores free.
        assert_eq!(resolve_effective_worker_count(Some(32), 16, 8, None), 4);
        // Uniform 6C/12T (16 GiB): capped at 3 (half of 6 cores).
        assert_eq!(resolve_effective_worker_count(Some(16), 12, 6, None), 3);
        // Uniform 4C/8T (16 GiB): floor of 2 workers.
        assert_eq!(resolve_effective_worker_count(Some(16), 8, 4, None), 2);
        // Uniform 12C/24T (32 GiB): retains full 12.
        assert_eq!(resolve_effective_worker_count(Some(32), 24, 12, None), 12);
        // Dual-CCD 7950X3D (32 GiB, CCD1 bg_mask = 16 logical threads): full 12 on CCD1.
        assert_eq!(
            resolve_effective_worker_count(Some(32), 32, 8, Some(0xFFFF_0000)),
            12
        );
        // Intel 14900K (64 GiB, 8 E-cores in bg_mask): capped to 8 dedicated E-cores.
        assert_eq!(
            resolve_effective_worker_count(Some(64), 24, 8, Some(0x00FF_0000)),
            8
        );
    }

    #[test]
    fn worker_scratch_reuses_buffers_and_trims_oversized_bursts() {
        let initial_cap = with_worker_scratch(|scratch| {
            let s = scratch.ensure_source(64 * 1024);
            s.fill(0x5A);
            let i = scratch.ensure_inter(32 * 1024);
            i.fill(0xA5);
            (scratch.source_buf.capacity(), scratch.inter_buf.capacity())
        });
        assert!(initial_cap.0 >= 64 * 1024);
        assert!(initial_cap.1 >= 32 * 1024);

        // Smaller subsequent chunk reuses exact same allocations without reallocating.
        let reused_cap = with_worker_scratch(|scratch| {
            let _ = scratch.ensure_source(16 * 1024);
            let _ = scratch.ensure_inter(8 * 1024);
            (scratch.source_buf.capacity(), scratch.inter_buf.capacity())
        });
        assert_eq!(reused_cap, initial_cap);

        // Oversized burst (> 8 MiB) trims cleanly back to retention cap after request.
        with_worker_scratch(|scratch| {
            let _ = scratch.ensure_source(WORKER_SCRATCH_RETAIN_CAP + (2 << 20));
        });
        let trimmed_cap = WORKER_SCRATCH.with(|c| c.borrow().source_buf.capacity());
        assert!(trimmed_cap <= WORKER_SCRATCH_RETAIN_CAP);
    }

    #[test]
    fn scheduler_allows_oversized_when_idle_and_bypasses_hol_with_early_release() {
        let mut sched = IoScheduler::new(16 << 20);
        let hi = sched.register_queue(1, 8);
        let norm = sched.register_queue(0, 8);

        // Oversized single read runs when staging_used == 0 and releases early cleanly.
        enqueue_sched_read(&mut sched, hi, 20 << 20);
        let mut oversized = sched.dispatch_next().expect("oversized starts when idle");
        assert_eq!(oversized.queue_id, hi);
        assert_eq!(sched.staging_used, 20 << 20);
        let _ = sched.release_staging_early(&mut oversized);
        assert_eq!(sched.staging_used, 0);
        assert_eq!(oversized.staging_bytes, 0);
        sched.complete_work(&oversized, Ok(()));
        assert_eq!(sched.staging_used, 0);

        // Hold 10 MiB, enqueue blocked 12 MiB on hi and fitting 4 MiB on norm.
        enqueue_sched_read(&mut sched, norm, 10 << 20);
        let hold = sched.dispatch_next().expect("10 MiB hold");
        assert_eq!(sched.staging_used, 10 << 20);
        enqueue_sched_read(&mut sched, hi, 12 << 20);
        enqueue_sched_read(&mut sched, norm, 4 << 20);

        let small = sched.dispatch_next().expect("4 MiB bypasses HoL");
        assert_eq!(small.queue_id, norm);
        assert_eq!(sched.staging_used, 14 << 20);
        assert!(!sched.staging_starved);

        assert!(sched.dispatch_next().is_none());
        assert!(sched.staging_starved);

        sched.complete_work(&hold, Ok(()));
        sched.complete_work(&small, Ok(()));
        assert_eq!(sched.staging_used, 0);
        let unblocked = sched.dispatch_next().expect("12 MiB runs after drain");
        assert_eq!(unblocked.queue_id, hi);
        sched.complete_work(&unblocked, Ok(()));
    }

    #[test]
    fn scheduler_caps_hol_bypasses_to_prevent_starvation() {
        // Case A: continuous small-read stream cannot starve a blocked 12 MiB winner.
        let mut sched = IoScheduler::new(16 << 20);
        let hi = sched.register_queue(1, 32);
        let norm = sched.register_queue(0, 64);

        enqueue_sched_read(&mut sched, norm, 10 << 20);
        let hold = sched.dispatch_next().expect("hold");
        assert_eq!(sched.staging_used, 10 << 20);
        enqueue_sched_read(&mut sched, hi, 12 << 20);
        for _ in 0..8 {
            enqueue_sched_read(&mut sched, norm, 2 << 20);
        }

        let mut bypass_count = 0usize;
        for _ in 0..(HOL_BYPASS_CAP + 4) {
            if let Some(job) = sched.dispatch_next() {
                assert_eq!(job.queue_id, norm);
                bypass_count += 1;
                sched.complete_work(&job, Ok(()));
                enqueue_sched_read(&mut sched, norm, 2 << 20);
            } else {
                assert!(sched.staging_starved);
                break;
            }
        }
        assert_eq!(bypass_count, HOL_BYPASS_CAP);

        sched.complete_work(&hold, Ok(()));
        assert_eq!(sched.staging_used, 0);
        let big = sched.dispatch_next().expect("blocked winner drains next");
        assert_eq!(big.queue_id, hi);
        assert_eq!(big.staging_bytes, 12 << 20);
        sched.complete_work(&big, Ok(()));

        // Case B: staggered bypasses keeping partial staging occupied still hit cap.
        let mut sched = IoScheduler::new(16 << 20);
        let hi = sched.register_queue(1, 32);
        let norm = sched.register_queue(0, 64);

        enqueue_sched_read(&mut sched, norm, 8 << 20);
        let hold = sched.dispatch_next().expect("8 MiB hold");
        enqueue_sched_read(&mut sched, hi, 12 << 20);
        enqueue_sched_read(&mut sched, norm, 6 << 20);
        enqueue_sched_read(&mut sched, norm, 6 << 20);

        let mut active = sched.dispatch_next().expect("first 6 MiB bypass");
        assert_eq!(active.queue_id, norm);
        sched.complete_work(&hold, Ok(()));
        assert_eq!(sched.staging_used, 6 << 20);
        let mut staggered_bypasses = 1usize;
        for _ in 0..HOL_BYPASS_CAP {
            enqueue_sched_read(&mut sched, norm, 6 << 20);
            if let Some(next) = sched.dispatch_next() {
                assert_eq!(next.queue_id, norm);
                staggered_bypasses += 1;
                sched.complete_work(&active, Ok(()));
                active = next;
            } else {
                assert!(sched.staging_starved);
                break;
            }
        }
        assert_eq!(staggered_bypasses, HOL_BYPASS_CAP);
        assert!(sched.dispatch_next().is_none());
        assert!(sched.staging_starved);
        sched.complete_work(&active, Ok(()));
        assert_eq!(sched.staging_used, 0);
        let big = sched
            .dispatch_next()
            .expect("12 MiB runs once staging clears");
        assert_eq!(big.queue_id, hi);
        sched.complete_work(&big, Ok(()));

        // Case C: oversized (> staging limit) winner runs once in-flight reaches 0.
        let mut sched = IoScheduler::new(16 << 20);
        let hi = sched.register_queue(1, 32);
        let norm = sched.register_queue(0, 64);
        enqueue_sched_read(&mut sched, norm, 10 << 20);
        let hold = sched.dispatch_next().expect("hold");
        enqueue_sched_read(&mut sched, hi, 20 << 20);
        for _ in 0..8 {
            enqueue_sched_read(&mut sched, norm, 2 << 20);
        }
        for _ in 0..HOL_BYPASS_CAP {
            let job = sched.dispatch_next().expect("bypass within cap");
            assert_eq!(job.queue_id, norm);
            sched.complete_work(&job, Ok(()));
            enqueue_sched_read(&mut sched, norm, 2 << 20);
        }
        assert!(sched.dispatch_next().is_none());
        assert!(sched.staging_starved);
        sched.complete_work(&hold, Ok(()));
        assert_eq!(sched.staging_used, 0);
        let huge = sched
            .dispatch_next()
            .expect("oversized runs at staged == 0");
        assert_eq!(huge.queue_id, hi);
        assert_eq!(sched.staging_used, 20 << 20);
        sched.complete_work(&huge, Ok(()));
        let resumed = sched.dispatch_next().expect("small stream resumes");
        assert_eq!(resumed.queue_id, norm);
        sched.complete_work(&resumed, Ok(()));
    }

    #[test]
    fn status_entries_complete_strictly_in_order_with_first_error() {
        let status_arr = alloc_test_status(2);
        let mut sched = IoScheduler::new(16 << 20);
        let qid = sched.register_queue(0, 16);

        let q = sched.queues.get_mut(&qid).unwrap();
        q.staged_cmds.push(PendingCommand::Read {
            request: zero_request(OPT_SRC_MEMORY, 16, 0, 16),
            target: None,
        });
        q.staged_cmds.push(PendingCommand::Read {
            request: zero_request(OPT_SRC_MEMORY, 16, 0, 16),
            target: None,
        });
        // SAFETY: `status_arr` has capacity 2.
        unsafe { &*status_arr }.inner.slots[0].store(E_PENDING, atomic::Ordering::Release);
        com_add_ref(status_arr);
        q.staged_cmds.push(PendingCommand::Status(StatusMarker {
            array_ptr: status_arr,
            index: 0,
            submitted_at: SubmitMark::capture(),
        }));
        q.staged_cmds.push(PendingCommand::Read {
            request: zero_request(OPT_SRC_MEMORY, 16, 0, 16),
            target: None,
        });
        // SAFETY: `status_arr` has capacity 2.
        unsafe { &*status_arr }.inner.slots[1].store(E_PENDING, atomic::Ordering::Release);
        com_add_ref(status_arr);
        q.staged_cmds.push(PendingCommand::Status(StatusMarker {
            array_ptr: status_arr,
            index: 1,
            submitted_at: SubmitMark::capture(),
        }));

        sched.submit_queue(qid);
        let j0 = sched.dispatch_next().unwrap();
        let j1 = sched.dispatch_next().unwrap();
        let j2 = sched.dispatch_next().unwrap();

        assert!(!status_is_complete(status_arr, 0));
        assert!(!status_is_complete(status_arr, 1));

        // Finish out of order: j2 succeeds, j1 fails with INVALID_DATA, then j0 fails with EOF.
        sched.complete_work(&j2, Ok(()));
        assert!(!status_is_complete(status_arr, 0));
        assert!(!status_is_complete(status_arr, 1));

        sched.complete_work(&j1, Err(HRESULT_INVALID_DATA));
        assert!(!status_is_complete(status_arr, 0));

        sched.complete_work(&j0, Err(HRESULT_HANDLE_EOF));
        // Status 0 must report j0's error (first in submission order), and status 1 S_OK.
        assert!(status_is_complete(status_arr, 0));
        assert_eq!(status_get_hresult(status_arr, 0), HRESULT_HANDLE_EOF);
        assert!(status_is_complete(status_arr, 1));
        assert_eq!(status_get_hresult(status_arr, 1), S_OK);
        assert_eq!(status_get_hresult(status_arr, 99), E_INVALIDARG);

        com_release(status_arr);
    }

    #[test]
    fn closing_one_queue_keeps_overlapping_running_destination_protected() {
        let qa = alloc_test_queue();
        let qb = alloc_test_queue();
        let mut target = [0u8; 96];
        let src = [7u8; 32];
        let base_addr = target.as_ptr() as usize;

        let mut req_a = zero_request(OPT_SRC_MEMORY, 32, 0, 32);
        req_a.destination = target.as_mut_ptr().cast();
        req_a.source = src.as_ptr().cast();
        let req_b_tail = RawRequest {
            destination: target[64..].as_mut_ptr().cast(),
            ..req_a
        };

        queue_enqueue_request(qa, &req_a);
        queue_enqueue_request(qb, &req_a);
        queue_enqueue_request(qb, &req_b_tail);
        assert!(destination_in_flight(base_addr + 64, 32));

        let pool = worker_pool().unwrap();
        let item = {
            let mut sched = pool.lock_sched();
            // SAFETY: `qa` is alive until `com_release(qa)`.
            let qid = unsafe { (*qa).inner.queue_id };
            sched.submit_queue(qid);
            assert!(sched.dest_index.meets(base_addr, 32));
            let dispatched = sched.dispatch_next().expect("submitted read dispatches");
            assert_eq!(dispatched.queue_id, qid);
            dispatched
        };

        queue_close(qb);
        assert!(!destination_in_flight(base_addr + 64, 32));
        assert!(destination_in_flight(base_addr + 31, 1));

        pool.lock_sched().complete_work(&item, Err(E_INVALIDARG));
        assert!(!destination_in_flight(base_addr, 32));

        com_release(qa);
        com_release(qb);
    }

    #[test]
    fn closing_or_enqueueing_closed_queue_lands_mip_buffers_failed() {
        // 1. Unsubmitted mip read dropped on queue close.
        let q1 = alloc_test_queue();
        let (h1, p1) = create_mip_buffer(64);
        let r1 = mip_read_request(p1, OPT_SRC_MEMORY, 64, 64);
        queue_enqueue_request(q1, &r1);
        queue_close(q1);
        assert!(!gpu_mips::reads_pending(h1));
        assert_target_is_title_memory(p1 as usize, 64);
        gpu_mips::release(h1);
        com_release(q1);

        // 2. Submitted-but-unstarted mip read dropped on queue close.
        let q2 = alloc_test_queue();
        let (h2, p2) = create_mip_buffer(64);
        let pool = worker_pool().unwrap();
        let blocking_size = {
            let mut sched = pool.lock_sched();
            sched.staging_used += 1;
            u32::try_from(sched.staging_limit.max(1)).unwrap_or(u32::MAX)
        };
        let r2 = mip_read_request(p2, 0, blocking_size, 64);
        queue_enqueue_request(q2, &r2);
        {
            let mut sched = pool.lock_sched();
            // SAFETY: `q2` is valid until `com_release(q2)`.
            let qid = unsafe { (*q2).inner.queue_id };
            sched.submit_queue(qid);
            assert_eq!(sched.queues[&qid].ready_reads.len(), 1);
        }
        queue_close(q2);
        {
            let mut sched = pool.lock_sched();
            sched.staging_used -= 1;
            pool.work_ready.notify_all();
        }
        assert!(!gpu_mips::reads_pending(h2));
        assert_target_is_title_memory(p2 as usize, 64);
        gpu_mips::release(h2);
        com_release(q2);

        // 3. Enqueue onto an already-closed queue lands mip destination failed immediately.
        let q3 = alloc_test_queue();
        queue_close(q3);
        let (h3, p3) = create_mip_buffer(64);
        let r3 = mip_read_request(p3, OPT_SRC_MEMORY, 64, 64);
        queue_enqueue_request(q3, &r3);
        assert!(!gpu_mips::reads_pending(h3));
        assert_target_is_title_memory(p3 as usize, 64);
        gpu_mips::release(h3);
        com_release(q3);
    }

    #[test]
    fn zlib_inflate_handles_normal_empty_and_invalid_streams() {
        let plain = b"PegasusVI DirectStorage clean-room zlib verification payload 0123456789";
        let mut comp_buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (compressed, rc) =
            zlib_rs::compress_slice(&mut comp_buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);

        // Exact and larger output buffers succeed.
        let mut out = vec![0u8; plain.len() + 16];
        let written = inflate_zlib_impl(compressed, &mut out).expect("valid inflate");
        assert_eq!(written, plain.len());
        assert_eq!(&out[..written], plain);

        // Undersized output buffer fails cleanly with HRESULT_INVALID_DATA.
        let mut tiny = vec![0u8; 4];
        assert_eq!(
            inflate_zlib_impl(compressed, &mut tiny),
            Err(HRESULT_INVALID_DATA)
        );

        // Valid empty stream into 0-byte destination succeeds.
        let mut empty_comp_buf = vec![0u8; zlib_rs::compress_bound(0)];
        let (empty_comp, rc2) =
            zlib_rs::compress_slice(&mut empty_comp_buf, &[], zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc2, zlib_rs::ReturnCode::Ok);
        let mut zero_dst = [0u8; 0];
        assert_eq!(inflate_zlib_impl(empty_comp, &mut zero_dst), Ok(0));

        // Non-empty stream into 0-byte destination fails.
        assert_eq!(
            inflate_zlib_impl(compressed, &mut zero_dst),
            Err(HRESULT_INVALID_DATA)
        );

        // Corrupt bytes fail with HRESULT_INVALID_DATA.
        assert_eq!(
            inflate_zlib_impl(&[0xDE, 0xAD, 0xBE, 0xEF], &mut out),
            Err(HRESULT_INVALID_DATA)
        );
    }

    #[cfg(windows)]
    #[test]
    fn dstorage_workers_stay_cooperative_below_render_submit_pacer_and_audio() {
        use windows_sys::Win32::System::Threading::{
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL,
            THREAD_PRIORITY_TIME_CRITICAL,
        };
        assert_eq!(
            super::dstorage_worker_priority_for(true),
            THREAD_PRIORITY_NORMAL
        );
        assert_eq!(
            super::dstorage_worker_priority_for(false),
            THREAD_PRIORITY_NORMAL
        );
        assert!(dstorage_worker_priority() < THREAD_PRIORITY_ABOVE_NORMAL);
        assert!(dstorage_worker_priority() < THREAD_PRIORITY_HIGHEST);
        assert!(dstorage_worker_priority() < THREAD_PRIORITY_TIME_CRITICAL);
    }

    #[test]
    fn compressed_coalescing_caps_at_4_items_and_64kib_to_preserve_parallel_decode() {
        use super::{COALESCE_MAX_COMPRESSED_BYTES, COALESCE_MAX_COMPRESSED_ITEMS, DispatchedWork};

        let mut dummy_dst = vec![0u8; 64 << 10];
        let fake_file = 0x1000usize as *const std::ffi::c_void;
        let mk_comp = |off: u64, sz: u32, dst: *mut u8| RawRequest {
            options: OPT_ZLIB | (1 << 1),
            destination: dst.cast(),
            page_offset: 0,
            destination_size: 64 << 10,
            source: fake_file,
            offset: off,
            source_size: sz,
            intermediate_size: 32 << 10,
            tag: 0,
            name: ptr::null(),
        };

        // Case A: 8 contiguous 8 KiB compressed items -> capped at 4 items per batch!
        let mut sched = IoScheduler::new(16 << 20);
        let qid = sched.register_queue(0, 32);
        {
            let q = sched.queues.get_mut(&qid).unwrap();
            for i in 0..8u64 {
                q.staged_cmds.push(PendingCommand::Read {
                    request: mk_comp(i * (8 << 10), 8 << 10, dummy_dst.as_mut_ptr()),
                    target: Some(ReadTarget::TitleMemory),
                });
            }
        }
        sched.submit_queue(qid);

        let DispatchedWork::Coalesced(b1) = sched.dispatch_next_batch(true).expect("batch 1")
        else {
            panic!("expected coalesced batch 1");
        };
        assert_eq!(b1.items.len(), COALESCE_MAX_COMPRESSED_ITEMS);
        assert!(b1.window_end - b1.window_start <= COALESCE_MAX_COMPRESSED_BYTES);
        let DispatchedWork::Coalesced(b2) = sched.dispatch_next_batch(true).expect("batch 2")
        else {
            panic!("expected coalesced batch 2");
        };
        assert_eq!(b2.items.len(), COALESCE_MAX_COMPRESSED_ITEMS);
        for item in b1.items.iter().chain(b2.items.iter()) {
            sched.complete_work(item, Ok(()));
        }

        // Case B: 4 contiguous 32 KiB compressed items -> capped at 64 KiB (2 items)!
        let qid2 = sched.register_queue(0, 32);
        {
            let q = sched.queues.get_mut(&qid2).unwrap();
            for i in 0..4u64 {
                q.staged_cmds.push(PendingCommand::Read {
                    request: mk_comp(i * (32 << 10), 32 << 10, dummy_dst.as_mut_ptr()),
                    target: Some(ReadTarget::TitleMemory),
                });
            }
        }
        sched.submit_queue(qid2);
        let DispatchedWork::Coalesced(b3) = sched.dispatch_next_batch(true).expect("batch 3")
        else {
            panic!("expected 2-item 64 KiB compressed batch");
        };
        assert_eq!(b3.items.len(), 2);
        assert_eq!(
            b3.window_end - b3.window_start,
            COALESCE_MAX_COMPRESSED_BYTES
        );
        for item in &b3.items {
            sched.complete_work(item, Ok(()));
        }
    }

    #[test]
    fn contiguous_coalescing_merges_adjacent_and_small_gap_reads_up_to_256kib_with_exact_slices() {
        use super::{
            COALESCE_MAX_BYTES, COALESCE_MAX_GAP_BYTES, DispatchedWork, FILE_VTABLE, OpenFile,
            Outcome, can_coalesce_into_window, execute_coalesced_batch, parse_coalesce_env,
        };
        use std::io::Write;

        assert!(parse_coalesce_env(None));
        assert!(parse_coalesce_env(Some("1")));
        assert!(!parse_coalesce_env(Some("0")));
        assert!(!parse_coalesce_env(Some("off")));

        // Build a real 320 KiB temporary file with deterministic byte patterns per offset.
        let tmp_path = std::env::temp_dir().join(format!(
            "pegasus_dstorage_coalesce_test_{}.bin",
            std::process::id()
        ));
        let mut payload = vec![0u8; 320 << 10];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 8)) & 0xFF) as u8;
        }
        // Embed a real zlib-compressed block at offset 128 KiB (length <= 1 KiB).
        let plain_msg = b"PegasusVI DirectStorage 256 KiB contiguous NVMe coalesced zlib payload!";
        let mut comp_buf = vec![0u8; zlib_rs::compress_bound(plain_msg.len())];
        let (comp_slice, rc) =
            zlib_rs::compress_slice(&mut comp_buf, plain_msg, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        let zlib_off = 128usize << 10;
        payload[zlib_off..zlib_off + comp_slice.len()].copy_from_slice(comp_slice);

        {
            let mut f = std::fs::File::create(&tmp_path).expect("create temp test file");
            f.write_all(&payload).expect("write test payload");
            f.sync_all().expect("sync test file");
        }
        let ro_file_a = std::fs::File::open(&tmp_path).expect("open file A");
        let ro_file_b = std::fs::File::open(&tmp_path).expect("open file B");

        let file_a_ptr = ComObject::alloc(
            "test file a",
            &FILE_VTABLE,
            OpenFile {
                file: ro_file_a,
                file_tag: None,
            },
        );
        let file_b_ptr = ComObject::alloc(
            "test file b",
            &FILE_VTABLE,
            OpenFile {
                file: ro_file_b,
                file_tag: None,
            },
        );

        let mut dst0 = vec![0u8; 64 << 10];
        let mut dst1 = vec![0u8; 60 << 10];
        let mut dst2 = vec![0u8; plain_msg.len()];
        let mut dst3 = vec![0u8; 64 << 10];
        let mut dst_other_file = vec![0u8; 16 << 10];
        let mut dst_over_cap = vec![0u8; 128 << 10];

        let make_file_req = |src: *const std::ffi::c_void,
                             dst: &mut [u8],
                             offset: u64,
                             src_size: u32,
                             opts: u64| RawRequest {
            options: opts,
            destination: dst.as_mut_ptr().cast(),
            page_offset: 0,
            destination_size: dst.len() as u32,
            source: src,
            offset,
            source_size: src_size,
            intermediate_size: 0,
            tag: 0,
            name: ptr::null(),
        };

        // Window math checks: adjacent, 4 KiB gap allowed, >4 KiB gap rejected, >256 KiB cap rejected.
        let r_adj = make_file_req(file_a_ptr, &mut dst1, 64 << 10, 60 << 10, 0);
        assert_eq!(
            can_coalesce_into_window(file_a_ptr, 0, 64 << 10, &r_adj),
            Some(124 << 10)
        );
        let r_gap_ok = make_file_req(
            file_a_ptr,
            &mut dst2,
            (124 << 10) + COALESCE_MAX_GAP_BYTES,
            comp_slice.len() as u32,
            OPT_ZLIB,
        );
        assert_eq!(
            can_coalesce_into_window(file_a_ptr, 0, 124 << 10, &r_gap_ok),
            Some((128 << 10) + comp_slice.len() as u64)
        );
        let r_gap_too_big = make_file_req(
            file_a_ptr,
            &mut dst3,
            (124 << 10) + COALESCE_MAX_GAP_BYTES + 1,
            4096,
            0,
        );
        assert_eq!(
            can_coalesce_into_window(file_a_ptr, 0, 124 << 10, &r_gap_too_big),
            None
        );

        let mut sched = IoScheduler::new(16 << 20);
        let qid = sched.register_queue(0, 32);
        {
            let q = sched.queues.get_mut(&qid).unwrap();
            // 1) [0 .. 64 KiB) direct on file A
            q.staged_cmds.push(PendingCommand::Read {
                request: make_file_req(file_a_ptr, &mut dst0, 0, 64 << 10, 0),
                target: Some(ReadTarget::TitleMemory),
            });
            // 2) [64 KiB .. 124 KiB) adjacent direct on file A
            q.staged_cmds.push(PendingCommand::Read {
                request: make_file_req(file_a_ptr, &mut dst1, 64 << 10, 60 << 10, 0),
                target: Some(ReadTarget::TitleMemory),
            });
            // 3) [128 KiB .. 128 KiB + comp_len) after exact 4 KiB gap, zlib-compressed on file A
            q.staged_cmds.push(PendingCommand::Read {
                request: make_file_req(
                    file_a_ptr,
                    &mut dst2,
                    128 << 10,
                    comp_slice.len() as u32,
                    OPT_ZLIB,
                ),
                target: Some(ReadTarget::TitleMemory),
            });
            // 4) [128 KiB + 2 KiB .. 194 KiB) within 256 KiB total span on file A
            q.staged_cmds.push(PendingCommand::Read {
                request: make_file_req(file_a_ptr, &mut dst3, (128 << 10) + 2048, 64 << 10, 0),
                target: Some(ReadTarget::TitleMemory),
            });
            // 5) [194 KiB .. 322 KiB) pushes total span > 256 KiB -> MUST split into next dispatch!
            q.staged_cmds.push(PendingCommand::Read {
                request: make_file_req(
                    file_a_ptr,
                    &mut dst_over_cap,
                    (194 << 10) + 2048,
                    128 << 10,
                    0,
                ),
                target: Some(ReadTarget::TitleMemory),
            });
            // 6) Distinct file handle B -> MUST NOT merge with file A!
            q.staged_cmds.push(PendingCommand::Read {
                request: make_file_req(file_b_ptr, &mut dst_other_file, 0, 16 << 10, 0),
                target: Some(ReadTarget::TitleMemory),
            });
        }
        sched.submit_queue(qid);

        let first_work = sched
            .dispatch_next_batch(true)
            .expect("first coalesced batch");
        let DispatchedWork::Coalesced(batch) = first_work else {
            panic!("expected coalesced batch for 4 contiguous file A requests");
        };
        assert_eq!(batch.items.len(), 4);
        assert_eq!(batch.window_start, 0);
        assert!(batch.window_end - batch.window_start <= COALESCE_MAX_BYTES);

        let outcomes = execute_coalesced_batch(&batch);
        assert_eq!(
            outcomes,
            vec![
                Ok(Outcome::DirectCopy),
                Ok(Outcome::DirectCopy),
                Ok(Outcome::Decompressed),
                Ok(Outcome::DirectCopy),
            ]
        );
        assert_eq!(dst0, payload[0..64 << 10]);
        assert_eq!(dst1, payload[64 << 10..124 << 10]);
        assert_eq!(dst2, plain_msg);
        assert_eq!(dst3, payload[(128 << 10) + 2048..(192 << 10) + 2048]);
        for item in &batch.items {
            sched.complete_work(item, Ok(()));
        }

        // Next dispatch receives the >256 KiB spillover read (single, since file B follows).
        let second_work = sched.dispatch_next_batch(true).expect("spillover read");
        assert!(matches!(second_work, DispatchedWork::Single(_)));
        if let DispatchedWork::Single(item) = second_work {
            assert_eq!(item.request.source, file_a_ptr);
            sched.complete_work(&item, Ok(()));
        }
        // Final dispatch receives file B cleanly.
        let third_work = sched.dispatch_next_batch(true).expect("file B read");
        assert!(matches!(third_work, DispatchedWork::Single(_)));
        if let DispatchedWork::Single(item) = third_work {
            assert_eq!(item.request.source, file_b_ptr);
            sched.complete_work(&item, Ok(()));
        }
        assert_eq!(sched.staging_used, 0);
        let (batches, reqs, saved, bytes) = super::coalesce_telemetry();
        assert!(batches >= 1 && reqs >= 4 && saved >= 3 && bytes > 0);

        com_release(file_a_ptr.cast::<ComObject<OpenFile>>());
        com_release(file_b_ptr.cast::<ComObject<OpenFile>>());
        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn coalesced_batch_isolates_partial_eof_and_respects_status_and_staging_barriers() {
        use super::{DispatchedWork, FILE_VTABLE, OpenFile, Outcome, execute_coalesced_batch};
        use std::io::Write;

        let tmp_path = std::env::temp_dir().join(format!(
            "pegasus_dstorage_eof_test_{}.bin",
            std::process::id()
        ));
        let small_data = vec![0xABu8; 4096];
        {
            let mut f = std::fs::File::create(&tmp_path).expect("create temp eof file");
            f.write_all(&small_data).expect("write");
            f.sync_all().expect("sync");
        }
        let ro_file = std::fs::File::open(&tmp_path).expect("open");
        let file_ptr = ComObject::alloc(
            "test eof file",
            &FILE_VTABLE,
            OpenFile {
                file: ro_file,
                file_tag: None,
            },
        );

        let mut ok_dst = vec![0u8; 4096];
        let mut eof_dst = vec![0u8; 4096];
        let mut after_status_dst = vec![0u8; 2048];
        let status_arr = alloc_test_status(1);

        let mut sched = IoScheduler::new(16 << 20);
        let qid = sched.register_queue(0, 16);
        {
            let q = sched.queues.get_mut(&qid).unwrap();
            let mk = |dst: &mut [u8], off: u64| RawRequest {
                options: 0,
                destination: dst.as_mut_ptr().cast(),
                page_offset: 0,
                destination_size: dst.len() as u32,
                source: file_ptr,
                offset: off,
                source_size: dst.len() as u32,
                intermediate_size: 0,
                tag: 0,
                name: ptr::null(),
            };
            // Valid [0..4096) followed by out-of-bounds [4096..8192), then a Status barrier,
            // then another adjacent read [8192..10240) that MUST NOT cross the status barrier.
            q.staged_cmds.push(PendingCommand::Read {
                request: mk(&mut ok_dst, 0),
                target: Some(ReadTarget::TitleMemory),
            });
            q.staged_cmds.push(PendingCommand::Read {
                request: mk(&mut eof_dst, 4096),
                target: Some(ReadTarget::TitleMemory),
            });
            // SAFETY: `status_arr` has capacity 1.
            unsafe { &*status_arr }.inner.slots[0].store(E_PENDING, atomic::Ordering::Release);
            com_add_ref(status_arr);
            q.staged_cmds.push(PendingCommand::Status(StatusMarker {
                array_ptr: status_arr,
                index: 0,
                submitted_at: SubmitMark::capture(),
            }));
            q.staged_cmds.push(PendingCommand::Read {
                request: mk(&mut after_status_dst, 8192),
                target: Some(ReadTarget::TitleMemory),
            });
        }
        sched.submit_queue(qid);

        let work = sched
            .dispatch_next_batch(true)
            .expect("coalesced eof batch");
        let DispatchedWork::Coalesced(batch) = work else {
            panic!("expected 2-item coalesced batch stopped at status barrier");
        };
        assert_eq!(batch.items.len(), 2, "must stop before status barrier");

        let results = execute_coalesced_batch(&batch);
        assert_eq!(results[0], Ok(Outcome::DirectCopy));
        assert_eq!(results[1], Err(HRESULT_HANDLE_EOF));
        assert_eq!(ok_dst, small_data);

        for (item, res) in batch.items.iter().zip(results) {
            sched.complete_work(item, res.map(|_| ()));
        }
        assert!(status_is_complete(status_arr, 0));
        assert_eq!(status_get_hresult(status_arr, 0), HRESULT_HANDLE_EOF);

        // Trailing read after status barrier dispatches cleanly.
        let tail = sched.dispatch_next_batch(true).expect("post-status read");
        assert!(matches!(tail, DispatchedWork::Single(_)));
        if let DispatchedWork::Single(item) = tail {
            sched.complete_work(&item, Ok(()));
        }

        com_release(status_arr);
        com_release(file_ptr.cast::<ComObject<OpenFile>>());
        let _ = std::fs::remove_file(&tmp_path);
    }

    fn zero_request(options: u64, src_size: u32, inter_size: u32, dst_size: u32) -> RawRequest {
        RawRequest {
            options,
            destination: ptr::null_mut(),
            page_offset: 0,
            destination_size: dst_size,
            source: ptr::null(),
            offset: 0,
            source_size: src_size,
            intermediate_size: inter_size,
            tag: 0,
            name: ptr::null(),
        }
    }

    fn mip_read_request(dst: *mut u8, options: u64, src_size: u32, dst_size: u32) -> RawRequest {
        let mut req = zero_request(options, src_size, 0, dst_size);
        req.destination = dst.cast();
        req
    }

    fn alloc_test_queue() -> *mut ComObject<QueueObject> {
        let desc = QueueDesc {
            src_kind: 0,
            max_entries: 8,
            prio: 0,
            label_ptr: ptr::null(),
            flags_extra: 1,
        };
        let mut out_queue = ptr::null_mut();
        assert_eq!(
            factory_create_queue(ptr::null(), &desc, ptr::null(), &mut out_queue),
            S_OK
        );
        out_queue.cast()
    }

    fn alloc_test_status(capacity: u32) -> StatusArrayPtr {
        let mut out_arr = ptr::null_mut();
        let hr = factory_create_status_array(
            ptr::null(),
            capacity,
            ptr::null(),
            ptr::null(),
            &mut out_arr,
        );
        assert_eq!(hr, S_OK);
        out_arr.cast::<ComObject<StatusArrayState>>()
    }

    fn enqueue_sched_read(sched: &mut IoScheduler, qid: u64, src_size: u32) {
        sched
            .queues
            .get_mut(&qid)
            .expect("queue exists")
            .staged_cmds
            .push(PendingCommand::Read {
                request: zero_request(0, src_size, 0, src_size),
                target: None,
            });
        sched.submit_queue(qid);
    }

    fn create_mip_buffer(len: u64) -> (u64, *mut u8) {
        let range = gpu_mips::RangeAsk {
            kind: gpu_mips::RangeKind::Whole,
            texinfo_label: 0x2000,
            class_key: 0u64,
            console_desc: [0u32; 14],
            first_level: 0,
            size: len,
            cpu_reads_level0: true,
            starts_at_first: false,
            content_name: None,
            name_hash: 0,
        };
        let mip_handle = gpu_mips::hand_out(&range);
        let mip_ptr = gpu_mips::read_into(mip_handle, 0, len);
        gpu_mips::issued(mip_handle);
        assert!(gpu_mips::reads_pending(mip_handle));
        let queried = gpu_mips::destination(mip_ptr as usize, len as usize);
        assert!(matches!(queried, ReadTarget::Buffer(_)));
        (mip_handle, mip_ptr)
    }

    fn assert_target_is_title_memory(addr: usize, len: usize) {
        let target = gpu_mips::destination(addr, len);
        assert!(matches!(target, ReadTarget::TitleMemory));
    }
} // mod unit_tests
