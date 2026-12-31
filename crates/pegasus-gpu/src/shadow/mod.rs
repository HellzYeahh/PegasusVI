//! Host VRAM and system-memory mirror buffers for console title buffers.
//!
//! Title buffers reside in unified console RAM that the host GPU cannot read
//! directly. On first GPU reference, each buffer receives a persistent host
//! [`Shadow`] mirror whose 64 KiB pages are refreshed incrementally from title
//! memory using write-watch tracking (`crate::watch`) or read-only page guards,
//! or exact byte-span copies when `crate::rootsize` supplies an engine length.
//!
//! GPU writes declared by command submissions are tracked per flight
//! ([`Flights`]), snapshotted before execution, and merged back into title RAM
//! asynchronously by the relay thread without racing CPU writes to neighboring
//! bytes. Allocation calls execute outside the global table and upload locks to
//! avoid stalling frame recording threads.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAGS, ID3D12Heap, ID3D12Resource};

use crate::host::host;
#[cfg(test)]
use crate::watch::PAGE;

// --- Submodules ---
mod alive;
mod asks;
mod bytes;
mod card;
pub(crate) mod clwb;
mod declare;
mod facts;
mod flights;
mod idle;
mod lookup;
mod make;
mod merge;
mod pool;
mod refresh;
mod spans;
mod spread;
mod table;
mod uploads;
mod writes;

// --- Internal & Crate-Visible Re-Exports ---
pub(crate) use alive::{LIVE, SMALL, owned_copy_counts};
use alive::{OWNED_LIVE, TAKEN_LIVE, UPLOADED_LIVE};
#[cfg(feature = "diagnostics")]
pub(crate) use alive::{object_copy_totals, owned_in, taken_copy_totals};

#[cfg(feature = "diagnostics")]
use bytes::STORED;
#[cfg(test)]
use bytes::{back_piece, changed_runs, first_difference, last_difference, merge_piece};

use card::{CARD_BYTES, CARD_LEAST, CARDED, card_for, mapped_read, window_mapped_for};
#[cfg(test)]
use card::{CARD_MOST, WINDOW_MAPPED_MOST};
pub(crate) use card::{CARD_STATS, MAPPED, MAPPED_READ, card_dirty, card_stats, relay_fetched};

use flights::{Flights, Pending};

#[cfg(test)]
use idle::windows_held;
pub(crate) use idle::{let_go_idle, log_memory_line};
#[cfg(feature = "diagnostics")]
pub(crate) use idle::{memory, window_use_counts, windows};

use lookup::LOOSE;
pub(crate) use lookup::{Found, find, found, in_null_page, near, null_page};
#[cfg(test)]
use lookup::{NULL_REFUSED, WINDOW};
#[cfg(feature = "diagnostics")]
pub(crate) use lookup::{kept_report, window_cover};

use pool::POOL;
#[cfg(test)]
use pool::{SNAPSHOT_POOL_KEPT, give_back, pooled};

#[cfg(any(test, feature = "diagnostics"))]
use spans::cover;
use spans::window_of;
pub(crate) use spans::{CardSpan, card_hash_bytes, joined, outside};
#[cfg(test)]
use spans::{card_piece_of, card_span_of, piece_at, pieces_of};

#[cfg(test)]
use spread::WIDE_JOB;
#[cfg(feature = "diagnostics")]
pub(crate) use spread::spread_counts;
use spread::{copy_jobs, find_pieces, wide};
pub(crate) use spread::{mark_landing_thread, wide_run};

#[cfg(any(test, feature = "diagnostics"))]
use table::buffers;
pub(crate) use table::{
    BarrierResolution, BarrierTargetId, RegisteredAs, ResolvedBuffers, bump_barrier_epoch,
    let_go_object, let_go_taken, link_native_buffer, meets_registered, object_written,
    readback_written, register, register_object, resolve_barrier_buffers, resolve_barrier_res_ids,
    taken_written, unregister, view_extent,
};
#[cfg(feature = "diagnostics")]
pub(crate) use table::{extent, padded_report};
#[cfg(test)]
use table::{holding, holding_span, insert};

#[cfg(feature = "diagnostics")]
pub(crate) use uploads::OWNED_UPLOADS;
pub(crate) use uploads::{QueuedUpload, owned_sends, owned_uploads_pending, trim_uploads};

use writes::{BACK_CLASS, MERGED, PREPARED, SNAPS, locked};
#[cfg(feature = "diagnostics")]
use writes::{GAPS, SNAP_STATS, Stopwatch};
pub(crate) use writes::{
    MERGE_SETTLES, RACE, back_line, find_all, merge_counts, preparing, race, take_snapshots,
};
#[cfg(feature = "diagnostics")]
pub(crate) use writes::{gap_counts, snap_counts};

/// Sentinel state in `Shadow::watched` indicating write-watch is unsupported for
/// this memory region (`0` = unprobed, `1` = active, `2` = unavailable).
const NOT_WATCHED: u8 = 2;

/// Host-side mirror of a console title buffer or address window.
pub(crate) struct Shadow {
    /// Monotonic copy identifier (immune to pointer reuse after drop).
    id: u64,
    /// Title virtual address span `[start, start + len)`.
    start: u64,
    len: u64,
    /// Host GPU virtual address of `buffer`.
    gpu: u64,
    pub(crate) buffer: ID3D12Resource,
    /// Lazily queried `(width, flags)` of `buffer`.
    host_shape: OnceLock<(u64, D3D12_RESOURCE_FLAGS)>,
    /// Mapped CPU mirror pointer (null for GPU-owned or lazy card copies).
    data: *mut u8,
    /// Write-only BAR CPU pointer for `GPU_UPLOAD` fed heaps; kept separate from
    /// `data` so read/diff paths never perform uncached PCIe BAR loads.
    bar_pointer: Option<*mut u8>,

    // --- Synchronization & Dirty-Tracking State ---
    /// Write-watch status (`0` unknown, `1` watched, `NOT_WATCHED` unavailable).
    watched: AtomicU8,
    /// Per-64 KiB page last-refreshed watch epoch.
    copied: Mutex<Vec<u64>>,
    /// Byte ranges declared written by in-flight submissions.
    open_writes: Mutex<Pending>,
    /// Pre-submission CPU byte snapshot for active `open_writes` ranges.
    before: Mutex<Option<Vec<u8>>>,
    /// Per-range in-flight submission refcounts (always locked under `open_writes`).
    flights: Mutex<Flights>,

    // --- Lifetime, Residency & Usage Telemetry ---
    /// Last frame where an unwatched copy was whole-refreshed (`u64::MAX` = never).
    last_whole_frame: AtomicU64,
    asked_frame: AtomicU64,
    used: AtomicU64,
    unsized_asks: AtomicU64,
    asked: [AtomicU64; 2],

    // --- Classification Flags ---
    window: bool,
    bar_mapped: bool,
    gpu_only: bool,
    pool_placed: bool,
    wc_taken: bool,
    pieces_slots: bool,
    heap_fed: bool,

    // --- Optional Backing & Auxiliary Controllers ---
    card: Option<Card>,
    grid: Option<Grid>,
    buffer_object: Option<Arc<crate::bufobj::BufferObject>>,
    copyback: Option<Arc<crate::copyback::readbacks::TrackedReadback>>,
    finals: crate::finals::HostHolding,
    slab_place: Option<crate::ownedslab::Placed>,
    /// Pass 29C-1 exact-dirty-range `CLWB` ledger (present on mirrored title buffers).
    clwb: Option<Arc<clwb::ClwbShadowState>>,
}

// SAFETY: Host D3D12 objects are free-threaded; mutable host mirror writes are
// serialized across submission / relay synchronization points.
unsafe impl Send for Shadow {}
// SAFETY: Synchronized via internal atomics, mutexes, and submission ordering.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// Returns the CPU-accessible mirror pointer for refreshes/merges,
    /// demand-allocating the L0 shared staging mirror for lazy `Card` copies.
    #[inline]
    pub(super) fn cpu_data_ptr(&self) -> Option<*mut u8> {
        if !self.data.is_null() {
            return Some(self.data);
        }
        self.card
            .as_ref()
            .and_then(|side| side.ensure_cpu_side(self.start, self.len))
            .map(|(_, ptr)| ptr)
    }

    /// Returns `true` when this mirrored shadow is actively covered by the
    /// Pass 29C-1 `ClwbDirtyLedger` and may skip `crate::watch` (`GetWriteWatch`
    /// / `PAGE_READONLY` VEH guards).
    #[inline]
    pub(crate) fn clwb_covered(&self) -> bool {
        crate::perf_flags::opt_clwb_ledger() && self.clwb.as_ref().is_some_and(|c| c.is_active())
    }
}

/// Shared immutable snapshot of descriptor-heap picked buffer spans (`crate::draw::Picks`),
/// avoiding per-command-list and per-submission clones of thousands of `Arc<Shadow>` handles.
pub(crate) struct HeldBatch {
    pub(crate) spans: Box<[(Arc<Shadow>, u64, u64)]>,
    pub(crate) bytes: u64,
    /// Pointer keys (`Arc::as_ptr(s) as usize`) for every pure-held copy in `spans`.
    pub(crate) held_keys: crate::host::FastSet<usize>,
    /// Indices into `spans` requiring active per-span `Shadow::refresh` processing.
    pub(crate) active_indices: Box<[u32]>,
}

/// Backing host `ID3D12Heap` for a fed graphics heap plus lazily placed
/// 64 KiB-aligned sub-buffers for alternate element-grid views.
struct Grid {
    span: u64,
    host_heap: ID3D12Heap,
    placed_by_line: Mutex<Vec<(u64, ID3D12Resource)>>,
}

/// Auxiliary VRAM-mirror state for large buffers backed in device-local memory.
struct Card {
    size: u64,
    /// Lazily allocated L0 `SHARED` staging buffer + raw mapped pointer (`usize`).
    cpu_side: OnceLock<(ID3D12Resource, usize)>,
    /// Pre-submission VRAM snapshot allocated when GPU writes are first declared.
    before: Mutex<Option<ID3D12Resource>>,
    /// CPU-modified byte ranges awaiting copy to VRAM.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Ranges uploaded with their send generation (`locked` strictly under `dirty`).
    noted: Mutex<Vec<(usize, usize, u64)>>,
    /// Lock-free hint that `dirty` is non-empty (maintained under `dirty` lock).
    has_dirty: AtomicBool,
    /// Lock-free hint that `noted` is non-empty (maintained under `dirty` + `noted` lock).
    has_notes: AtomicBool,
    /// Highest `settled` watermark already applied when pruning `noted`.
    last_pruned_settled: AtomicU64,
}

impl Card {
    /// Creates a VRAM card state whose L0 `SHARED` staging mirror is allocated
    /// strictly on first CPU touch.
    pub(super) fn new_lazy(size: u64) -> Self {
        Self {
            size,
            cpu_side: OnceLock::new(),
            before: Mutex::new(None),
            dirty: Mutex::new(Vec::new()),
            noted: Mutex::new(Vec::new()),
            has_dirty: AtomicBool::new(false),
            has_notes: AtomicBool::new(false),
            last_pruned_settled: AtomicU64::new(0),
        }
    }

    /// Returns or demand-allocates the L0 `SHARED` staging mirror and CPU pointer.
    pub(super) fn ensure_cpu_side(
        &self,
        start: u64,
        len: u64,
    ) -> Option<(&ID3D12Resource, *mut u8)> {
        if let Some((res, raw_ptr)) = self.cpu_side.get() {
            return Some((res, *raw_ptr as *mut u8));
        }
        let (shared_res, ptr) =
            host()?.shared_buffer(crate::hostmem::HostPool::Copies, self.size)?;
        crate::host::name(&shared_res, || {
            format!("title buffer {start:#x}+{len:#x} cpu_side (on-demand)")
        });
        let _ = self.cpu_side.set((shared_res, ptr as usize));
        self.cpu_side
            .get()
            .map(|(res, addr)| (res, *addr as *mut u8))
    }

    /// Returns the L0 `SHARED` staging resource if already materialized.
    #[inline]
    pub(super) fn existing_cpu_side(&self) -> Option<&ID3D12Resource> {
        self.cpu_side.get().map(|(res, _)| res)
    }
}

#[cfg(test)]
mod copy_pins;
#[cfg(test)]
mod count_pins;
#[cfg(test)]
pub(crate) mod outside_cases;
#[cfg(test)]
mod pins;

#[cfg(test)]
mod unit_tests {
    use super::{POOL, SNAPSHOT_POOL_KEPT, WINDOW, give_back, pooled, window_of, windows_held};

    fn lock_snapshot_pool() -> std::sync::MutexGuard<'static, Vec<Vec<u8>>> {
        POOL.lock().unwrap_or_else(|err| err.into_inner())
    }

    #[test]
    fn snapshot_pool_enforces_capacity_ceiling() {
        const CHUNK: usize = 30 << 20;
        let _serial = super::pins::serial();
        let saved = std::mem::take(&mut *lock_snapshot_pool());

        give_back(Vec::with_capacity(SNAPSHOT_POOL_KEPT + 4096));
        assert!(lock_snapshot_pool().is_empty());

        for _ in 0..3 {
            give_back(Vec::with_capacity(CHUNK));
        }
        let (retained_count, retained_bytes) = {
            let guard = lock_snapshot_pool();
            (guard.len(), guard.iter().map(Vec::capacity).sum::<usize>())
        };
        assert!(retained_bytes <= SNAPSHOT_POOL_KEPT);
        assert_eq!(retained_count, 2);

        let reused = pooled(20 << 20);
        assert!(reused.capacity() >= 20 << 20);
        assert_eq!(lock_snapshot_pool().len(), 1);

        drop((reused, saved));
        lock_snapshot_pool().clear();
    }

    #[test]
    fn held_windows_deduplicate_by_copy_key() {
        let samples: [(usize, u64, usize, u32); 5] = [
            (0x1000, 4 << 20, 1, 1),
            (0x2000, 4 << 20, 2, 1),
            (0x3000, 8 << 20, 1, 2),
            (0x4000, 4 << 20, 3, 5),
            (0x1000, 4 << 20, 1, 1),
        ];
        assert_eq!(
            windows_held(samples.into_iter()),
            [4, 20 << 20, 2, 8 << 20, 2, 12 << 20]
        );
        let empty: [(usize, u64, usize, u32); 0] = [];
        assert_eq!(windows_held(empty.into_iter()), [0; 6]);
    }

    #[test]
    fn window_key_aligns_and_expands_across_boundary() {
        let base = 0x4000_0000;
        let single = window_of(base + 0x1000, base + 0x1001, WINDOW);
        assert_eq!(single, (base, WINDOW));
        let exact_end = window_of(base + 0x3f_ff00, base + 0x40_0000, WINDOW);
        assert_eq!(exact_end, single);
        let crossed = window_of(base + 0x3f_ff00, base + 0x40_0001, WINDOW);
        assert_eq!(crossed, (base, 2 * WINDOW));
    }
}
