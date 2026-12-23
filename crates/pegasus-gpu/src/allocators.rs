//! Command allocators kept per recording thread for the frame being presented.
//!
//! Each recording thread retains a small cache of active command allocators per
//! queue kind (`DIRECT`, `COPY`, `COMPUTE`) for the current presented frame.
//! Multiple sequential command lists on the same thread share one allocator as
//! soon as the prior list closes (`AllocatorLease::list_closed`). Allocators are reset and
//! returned to the global free depot only once the thread rolls over to a new
//! frame (or exits) AND every in-flight command list referencing the allocator
//! has dropped its [`AllocatorLease`] after GPU fence completion.

use std::{
    cell::RefCell,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use windows::{
    Win32::Graphics::Direct3D12::{
        D3D12_COMMAND_LIST_FLAG_NONE, D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COPY,
        D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12CommandAllocator, ID3D12Device, ID3D12Device4,
    },
    core::Interface,
};

use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList as GraphicsList;

/// Queue kinds, in the order of the per-kind arrays below.
#[derive(Clone, Copy)]
enum QueueKind {
    Direct,
    Copy,
    Compute,
}

/// Allocator queue kind indices.
pub(crate) const DIRECT: usize = QueueKind::Direct as usize;
pub(crate) const COPY: usize = QueueKind::Copy as usize;
pub(crate) const COMPUTE: usize = QueueKind::Compute as usize;

const KIND_COUNT: usize = 3;

fn queue_list_type(kind_idx: usize) -> D3D12_COMMAND_LIST_TYPE {
    match kind_idx {
        DIRECT => D3D12_COMMAND_LIST_TYPE_DIRECT,
        COPY => D3D12_COMMAND_LIST_TYPE_COPY,
        COMPUTE => crate::queues::compute_type(),
        _ => D3D12_COMMAND_LIST_TYPE_DIRECT,
    }
}

struct AllocatorMetrics {
    frames_active: AtomicU64,
    resets: AtomicU64,
    opened_lists: AtomicU64,
    empty_skips: AtomicU64,
    live_allocators: AtomicU64,
    #[cfg(feature = "diagnostics")]
    untouched_skips: AtomicU64,
}

impl AllocatorMetrics {
    const fn zero() -> Self {
        Self {
            frames_active: AtomicU64::new(0),
            resets: AtomicU64::new(0),
            opened_lists: AtomicU64::new(0),
            empty_skips: AtomicU64::new(0),
            live_allocators: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            untouched_skips: AtomicU64::new(0),
        }
    }
}

static METRICS: AllocatorMetrics = AllocatorMetrics::zero();

/// Pure lifecycle state machine shared by each pooled allocator slot.
#[derive(Default)]
struct SlotLifecycle {
    active_leases: u32,
    currently_recording: bool,
    pinned_to_thread: bool,
    last_used_frame: u64,
}

impl SlotLifecycle {
    fn try_acquire(&mut self, frame_index: u64) -> Option<bool> {
        if self.currently_recording {
            return None;
        }
        self.currently_recording = true;
        self.active_leases += 1;
        let first_in_frame = self.last_used_frame != frame_index;
        self.last_used_frame = frame_index;
        Some(first_in_frame)
    }

    fn mark_closed(&mut self) {
        self.currently_recording = false;
    }

    /// Releases one lease and returns `true` if the allocator is now completely
    /// unreferenced by both threads and in-flight command lists and ready for `Reset`.
    fn release_lease(&mut self, was_recording: bool) -> bool {
        if was_recording {
            self.currently_recording = false;
        }
        self.active_leases -= 1;
        self.active_leases == 0 && !self.pinned_to_thread
    }

    /// Unpins this allocator from its thread cache; returns `true` when ready for `Reset`.
    fn unpin_from_thread(&mut self) -> bool {
        self.pinned_to_thread = false;
        self.active_leases == 0
    }
}

struct AllocatorSlot {
    com_alloc: ID3D12CommandAllocator,
    kind_idx: usize,
    lifecycle: Mutex<SlotLifecycle>,
}

// SAFETY: D3D12 command allocators are thread-safe as long as concurrent recording
// and Reset calls are externally serialized; `SlotLifecycle` enforces exclusivity.
unsafe impl Send for AllocatorSlot {}
unsafe impl Sync for AllocatorSlot {}

impl Drop for AllocatorSlot {
    fn drop(&mut self) {
        METRICS.live_allocators.fetch_sub(1, Ordering::Relaxed);
    }
}

impl AllocatorSlot {
    fn lock_lifecycle(&self) -> std::sync::MutexGuard<'_, SlotLifecycle> {
        self.lifecycle
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

/// Global depot of reset, idle command allocators partitioned by queue kind.
static IDLE_DEPOT: Mutex<[Vec<Arc<AllocatorSlot>>; KIND_COUNT]> =
    Mutex::new([Vec::new(), Vec::new(), Vec::new()]);

fn recycle_slot(slot: Arc<AllocatorSlot>) {
    // SAFETY: zero active leases and unpinned from any thread cache, so no list
    // is recording on `com_alloc` and all GPU work referencing it has retired.
    if let Err(err) = unsafe { slot.com_alloc.Reset() } {
        crate::host::end_on_gpu_failure(format_args!("command allocator reset failed ({err})"));
    }
    METRICS.resets.fetch_add(1, Ordering::Relaxed);
    let bucket = slot.kind_idx;
    IDLE_DEPOT.lock().unwrap_or_else(|p| p.into_inner())[bucket].push(slot);
}

/// Active lease keeping an [`ID3D12CommandAllocator`] alive and un-reset until
/// the command list is re-opened, dropped, or retired after GPU completion.
pub(crate) struct AllocatorLease {
    slot: Arc<AllocatorSlot>,
    recording_open: AtomicBool,
}

impl AllocatorLease {
    /// Raw `ID3D12CommandAllocator` COM pointer backing this lease (non-zero while valid).
    #[inline]
    pub(crate) fn allocator_raw(&self) -> usize {
        self.slot.com_alloc.as_raw() as usize
    }

    /// Signals that the command list has been closed so another list on the same
    /// thread may immediately record into the shared allocator.
    pub(crate) fn list_closed(&self) {
        if self.recording_open.swap(false, Ordering::Relaxed) {
            self.slot.lock_lifecycle().mark_closed();
        }
    }
}

impl Drop for AllocatorLease {
    fn drop(&mut self) {
        let still_recording = *self.recording_open.get_mut();
        let ready_to_reset = self.slot.lock_lifecycle().release_lease(still_recording);
        if ready_to_reset {
            recycle_slot(Arc::clone(&self.slot));
        }
    }
}

struct ThreadFrameCache {
    cached_frame: u64,
    buckets: [Vec<Arc<AllocatorSlot>>; KIND_COUNT],
}

impl ThreadFrameCache {
    const fn empty() -> Self {
        Self {
            cached_frame: 0,
            buckets: [Vec::new(), Vec::new(), Vec::new()],
        }
    }

    fn release_all(&mut self) {
        for bucket in &mut self.buckets {
            drain_keep_cap(bucket, |slot| {
                let ready = slot.lock_lifecycle().unpin_from_thread();
                if ready {
                    recycle_slot(slot);
                }
            });
        }
    }
}

impl Drop for ThreadFrameCache {
    fn drop(&mut self) {
        self.release_all();
    }
}

fn drain_keep_cap<T>(vec: &mut Vec<T>, mut sink: impl FnMut(T)) {
    for elem in vec.drain(..) {
        sink(elem);
    }
}

thread_local! {
    static THREAD_CACHE: RefCell<ThreadFrameCache> = const { RefCell::new(ThreadFrameCache::empty()) };
}

fn checkout_idle_or_create(
    kind_idx: usize,
    pin_to_thread: bool,
) -> windows::core::Result<Arc<AllocatorSlot>> {
    let popped = IDLE_DEPOT.lock().unwrap_or_else(|p| p.into_inner())[kind_idx].pop();
    let slot = match popped {
        Some(existing) => existing,
        None => {
            let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
            let tag = match kind_idx {
                COPY => "copy command allocator",
                COMPUTE => "compute command allocator",
                _ => "direct command allocator",
            };
            crate::made::at(tag, 0);
            // SAFETY: valid device and queue list type.
            let com_alloc: ID3D12CommandAllocator = unsafe {
                host.device
                    .CreateCommandAllocator(queue_list_type(kind_idx))
            }?;
            METRICS.live_allocators.fetch_add(1, Ordering::Relaxed);
            Arc::new(AllocatorSlot {
                com_alloc,
                kind_idx,
                lifecycle: Mutex::new(SlotLifecycle::default()),
            })
        }
    };
    slot.lock_lifecycle().pinned_to_thread = pin_to_thread;
    Ok(slot)
}

fn try_claim_slot(slot: &AllocatorSlot, frame_index: u64) -> bool {
    match slot.lock_lifecycle().try_acquire(frame_index) {
        Some(first_in_frame) => {
            if first_in_frame {
                METRICS.frames_active.fetch_add(1, Ordering::Relaxed);
            }
            true
        }
        None => false,
    }
}

fn acquire_and_run<T>(
    kind_idx: usize,
    op: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(AllocatorLease, T)> {
    let frame_idx = crate::queue::presented();
    let chosen_slot = THREAD_CACHE
        .try_with(|cell| -> windows::core::Result<Arc<AllocatorSlot>> {
            let mut cache = cell.borrow_mut();
            if cache.cached_frame != frame_idx {
                cache.release_all();
                cache.cached_frame = frame_idx;
            }
            if let Some(reusable) = cache.buckets[kind_idx]
                .iter()
                .find(|s| try_claim_slot(s, frame_idx))
            {
                return Ok(Arc::clone(reusable));
            }
            let fresh = checkout_idle_or_create(kind_idx, true)?;
            // Just checked out, so nobody records on it: the claim holds.
            let _ = try_claim_slot(&fresh, frame_idx);
            cache.buckets[kind_idx].push(Arc::clone(&fresh));
            Ok(fresh)
        })
        .unwrap_or_else(|_torn_down| {
            // The thread's cache is gone (thread exit): use an unpinned allocator of its own.
            let standalone = checkout_idle_or_create(kind_idx, false)?;
            let _ = try_claim_slot(&standalone, frame_idx);
            Ok(standalone)
        })?;

    let lease = AllocatorLease {
        slot: chosen_slot,
        recording_open: AtomicBool::new(true),
    };
    METRICS.opened_lists.fetch_add(1, Ordering::Relaxed);
    let result = op(&lease.slot.com_alloc)?;
    Ok((lease, result))
}

/// Resets an existing closed `list` onto a pooled allocator of `kind_idx` and returns its [`AllocatorLease`].
pub(crate) fn open(kind_idx: usize, list: &GraphicsList) -> windows::core::Result<AllocatorLease> {
    // SAFETY: `list` is closed and the acquired allocator is exclusively claimed for recording.
    acquire_and_run(kind_idx, |alloc| unsafe { list.Reset(alloc, None) }).map(|(lease, ())| lease)
}

/// Resets an existing closed `list` onto a dedicated unpinned allocator of `kind_idx` that is
/// never shared through [`THREAD_CACHE`]. Used for presenter and layer-owned command lists so
/// releasing the list's lease synchronously calls `ID3D12CommandAllocator::Reset` and drops any
/// swap-chain back-buffer COM references before `ResizeBuffers` or `CreateSwapChainForHwnd`.
pub(crate) fn open_dedicated(
    kind_idx: usize,
    list: &GraphicsList,
) -> windows::core::Result<AllocatorLease> {
    let frame_idx = crate::queue::presented();
    let slot = checkout_idle_or_create(kind_idx, false)?;
    let _ = try_claim_slot(&slot, frame_idx);
    let lease = AllocatorLease {
        slot,
        recording_open: AtomicBool::new(true),
    };
    METRICS.opened_lists.fetch_add(1, Ordering::Relaxed);
    // SAFETY: `list` is closed and `lease.slot` is exclusively owned by this single lease.
    unsafe { list.Reset(&lease.slot.com_alloc, None) }?;
    Ok(lease)
}

/// Unpins and immediately resets all idle command allocators cached on the calling thread.
/// Called before `ResizeBuffers` and swap-chain retirement/recreation so no pooled allocator
/// keeps stale back-buffer COM references alive across a live Frame Generation toggle.
pub(crate) fn flush_current_thread() {
    let _ = THREAD_CACHE.try_with(|cell| cell.borrow_mut().release_all());
}

/// Creates a new open graphics command list of `kind_idx` backed by a pooled allocator.
pub(crate) fn create(
    kind_idx: usize,
    device: &ID3D12Device,
) -> windows::core::Result<(AllocatorLease, GraphicsList)> {
    // SAFETY: valid device and exclusively claimed command allocator.
    acquire_and_run(kind_idx, |alloc| unsafe {
        device.CreateCommandList(0, queue_list_type(kind_idx), alloc, None)
    })
}

/// Creates a new closed command list via `ID3D12Device4::CreateCommandList1` without an allocator.
pub(crate) fn closed_list(
    kind_idx: usize,
    device: &ID3D12Device,
) -> windows::core::Result<GraphicsList> {
    let dev4: ID3D12Device4 = device.cast()?;
    // SAFETY: valid device4 COM pointer and command list type.
    unsafe { dev4.CreateCommandList1(0, queue_list_type(kind_idx), D3D12_COMMAND_LIST_FLAG_NONE) }
}

/// Records a host list skipped at submission because no commands were recorded since last submit.
pub(crate) fn count_empty_skip() {
    METRICS.empty_skips.fetch_add(1, Ordering::Relaxed);
}

/// Records an untouched host list skipped without GPU submission (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn count_untouched_skip() {
    METRICS.untouched_skips.fetch_add(1, Ordering::Relaxed);
}

/// Emits a periodic per-frame summary of command allocator utilization and recycling.
pub(crate) fn log(frame_count: f64) {
    let active = METRICS.frames_active.swap(0, Ordering::Relaxed);
    let resets = METRICS.resets.swap(0, Ordering::Relaxed);
    let lists = METRICS.opened_lists.swap(0, Ordering::Relaxed);
    let empty_skip = METRICS.empty_skips.swap(0, Ordering::Relaxed);
    let alive = METRICS.live_allocators.load(Ordering::Relaxed);
    let idle_free: usize = IDLE_DEPOT
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .map(Vec::len)
        .sum();

    #[cfg(feature = "diagnostics")]
    let untouched_suffix = format!(
        ", untouched_skips {:.1}/f",
        METRICS.untouched_skips.swap(0, Ordering::Relaxed) as f64 / frame_count,
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched_suffix = "";

    tracing::debug!(
        "allocators/frame: active {:.1}, lists {:.1} ({:.1}/alloc), resets {:.1} | live {alive}, idle {idle_free} | empty_skips {:.1}{untouched_suffix}",
        active as f64 / frame_count,
        lists as f64 / frame_count,
        lists as f64 / active.max(1) as f64,
        resets as f64 / frame_count,
        empty_skip as f64 / frame_count,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_keep_cap_preserves_backing_storage() {
        let mut storage = Vec::with_capacity(12);
        storage.extend([10u32, 20, 30, 40]);
        let ptr_before = storage.as_ptr();
        let cap_before = storage.capacity();
        let mut out = Vec::new();

        drain_keep_cap(&mut storage, |v| out.push(v));

        assert_eq!(out, [10, 20, 30, 40]);
        assert!(storage.is_empty());
        assert_eq!(storage.as_ptr(), ptr_before);
        assert_eq!(storage.capacity(), cap_before);
    }

    #[test]
    fn slot_lifecycle_enforces_exclusive_recording_and_deferred_reset() {
        let mut state = SlotLifecycle {
            pinned_to_thread: true,
            ..Default::default()
        };

        // First list acquires in frame 1.
        assert_eq!(state.try_acquire(1), Some(true));
        // Concurrent second list is rejected while first is still recording.
        assert_eq!(state.try_acquire(1), None);

        // Once first closes, second list in same frame reuses the allocator.
        state.mark_closed();
        assert_eq!(state.try_acquire(1), Some(false));
        assert_eq!(state.active_leases, 2);

        // Frame rolls over: thread unpins, but leases are still in flight -> no reset yet.
        assert!(!state.unpin_from_thread());
        // First lease retires (was already closed).
        assert!(!state.release_lease(false));
        // Second lease retires (was still recording) -> now ready to reset!
        assert!(state.release_lease(true));
        assert!(!state.currently_recording);
        assert_eq!(state.active_leases, 0);
    }

    #[test]
    fn unpinned_dedicated_slot_resets_immediately_on_lease_drop() {
        let mut state = SlotLifecycle {
            pinned_to_thread: false,
            ..Default::default()
        };
        assert_eq!(state.try_acquire(1), Some(true));
        state.mark_closed();
        assert!(state.release_lease(false));
        assert_eq!(state.active_leases, 0);
    }
}
