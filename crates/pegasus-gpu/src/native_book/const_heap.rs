//! Single permanently-mapped cached per-frame constant heap (`CachedConstHeap`).
//!
//! Allocates one persistent D3D12 buffer in cached system memory:
//! - Primary path: `D3D12_HEAP_TYPE_CUSTOM` with `CPUPageProperty = WRITE_BACK`,
//!   `MemoryPoolPreference = L0`, `InitialResourceState = COMMON` (full CPU
//!   L1/L2/L3 cached write speed with zero write-combining stalls, legal for
//!   implicit promotion on BOTH `DIRECT` and `COMPUTE` queues).
//! - Automatic safe fallback: `D3D12_HEAP_TYPE_UPLOAD` (`GENERIC_READ`) if
//!   `CreateCommittedResource` fails on any exotic driver or Wine/vkd3d adapter.
//!
//! Sub-allocations (`alloc_const_slice`) are 100% lock-free (`AtomicU64` CAS bump on a
//! monotonic logical cursor with contiguous physical wrap) and return `'static` GPU VAs
//! directly — zero COM `AddRef`/`Release` per draw and zero `list.scratch_view` mutex/chunk
//! churn.
//!
//! Ring reclamation is doubly protected:
//! 1. Every sealed frame epoch registers a 6-queue [`FenceTicket`] in
//!    [`MultiQueueRetireRing`] so GPU reads are never overwritten.
//! 2. Recording `HostList`s hold lightweight per-epoch pins until
//!    `HostList::forget_recording()` (post-GPU-completion reset), preventing a
//!    concurrent `Present()` seal from releasing slices still being recorded for
//!    Frame `N+1`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use pegasus_shader::emit::PromoteScope;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::purpose::VRAM_BLOCK_THRESHOLD_BYTES;
use super::retire::{FenceTicket, MultiQueueRetireRing};

/// Default heap size on `>= 10 GiB` VRAM adapters (`16 MiB`).
pub const DEFAULT_CONST_HEAP_HIGH_VRAM_BYTES: usize = 16 << 20;

/// Default heap size on `< 10 GiB` VRAM adapters and `AnvilSim 8 GB` (`8 MiB`).
pub const DEFAULT_CONST_HEAP_LOW_VRAM_BYTES: usize = 8 << 20;

/// Clamp bounds for explicit `PEGASUS_CONST_HEAP_MB` overrides (`1 MiB..=256 MiB`).
const MIN_CONST_HEAP_MB: usize = 1;
const MAX_CONST_HEAP_MB: usize = 256;

/// Maximum supported slice alignment (`256 B` D3D12 CBV alignment).
pub const MAX_CONST_SLICE_ALIGN: usize = 256;

/// Number of epoch pin slots (`256` simultaneous live epochs; power of two).
const EPOCH_PIN_SLOTS: usize = 256;
const EPOCH_PIN_MASK: usize = EPOCH_PIN_SLOTS - 1;

/// Physical D3D12 heap backend selected for [`CachedConstHeap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstHeapBackend {
    /// `D3D12_HEAP_TYPE_CUSTOM` (`WRITE_BACK` + `L0`, `D3D12_RESOURCE_STATE_COMMON`).
    WriteBackL0,
    /// Fallback `D3D12_HEAP_TYPE_UPLOAD` (`D3D12_RESOURCE_STATE_GENERIC_READ`).
    UploadFallback,
    /// CPU-only synthetic backing used exclusively in offline unit/stress tests.
    #[cfg(test)]
    SyntheticCpu,
}

impl ConstHeapBackend {
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::WriteBackL0 => "write_back_l0",
            Self::UploadFallback => "upload_fallback",
            #[cfg(test)]
            Self::SyntheticCpu => "synthetic_cpu",
        }
    }

    /// Required D3D12 initial resource state for this backend:
    /// - `WriteBackL0`: `D3D12_RESOURCE_STATE_COMMON` (implicitly promotes cleanly on
    ///   both `DIRECT` and `COMPUTE` queues; `GENERIC_READ` includes `PIXEL_SHADER_RESOURCE`
    ///   which is illegal on `COMPUTE` queues).
    /// - `UploadFallback`: `D3D12_RESOURCE_STATE_GENERIC_READ` (mandated by D3D12 for `UPLOAD` heaps).
    #[inline]
    #[must_use]
    pub const fn initial_resource_state(self) -> D3D12_RESOURCE_STATES {
        match self {
            Self::WriteBackL0 => D3D12_RESOURCE_STATE_COMMON,
            Self::UploadFallback => D3D12_RESOURCE_STATE_GENERIC_READ,
            #[cfg(test)]
            Self::SyntheticCpu => D3D12_RESOURCE_STATE_COMMON,
        }
    }
}

/// Allocated constant-heap sub-slice returning a `'static`-lifetime GPU VA and
/// permanently-mapped CPU write pointer.
#[derive(Debug, Clone, Copy)]
pub struct ConstSlice {
    pub gpu_va: u64,
    pub cpu_ptr: *mut u8,
    pub size: usize,
}

/// Telemetry snapshot for [`CachedConstHeap`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConstHeapStats {
    pub capacity_bytes: usize,
    pub in_flight_bytes: u64,
    pub hits: u64,
    pub staged_bytes: u64,
    pub overflow_fallbacks: u64,
    pub overflow_bytes: u64,
    pub last_spill: ConstSpill,
    pub epochs_sealed: u64,
    pub epochs_released: u64,
    pub strict_violations: u64,
    pub backend: &'static str,
}

impl ConstHeapStats {
    pub(super) fn spill_sample(&self, spill_delta: u64) -> Option<ConstSpill> {
        // Epoch zero is the unavailable sentinel, including a contended stats read.
        (spill_delta != 0 && self.last_spill.epoch != 0).then_some(self.last_spill)
    }
}

/// Base tier before all-stage promotion, honoring `PEGASUS_CONST_HEAP_MB`.
#[must_use]
pub fn select_const_heap_bytes(effective_vram_bytes: u64, env_override: Option<&str>) -> usize {
    heap_sizes(
        effective_vram_bytes,
        env_override,
        PromoteScope::ComputeOnly,
    )
    .0
}

/// Initial capacity and optional smaller retry, chosen once at device setup.
pub(super) fn heap_sizes(
    vram: u64,
    env_override: Option<&str>,
    scope: PromoteScope,
) -> (usize, Option<usize>) {
    if let Some(mb) = env_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&mb| mb > 0)
    {
        return (mb.clamp(MIN_CONST_HEAP_MB, MAX_CONST_HEAP_MB) << 20, None);
    }
    let base = if vram < VRAM_BLOCK_THRESHOLD_BYTES {
        DEFAULT_CONST_HEAP_LOW_VRAM_BYTES
    } else {
        DEFAULT_CONST_HEAP_HIGH_VRAM_BYTES
    };
    // Three coexisting epochs at ~6.15 MiB each exceed 16 MiB. Allow 8 MiB
    // more for all stages, keeping low-memory devices at 16 MiB.
    if scope == PromoteScope::All {
        (base + (8 << 20), Some(base))
    } else {
        (base, None)
    }
}

/// First observable capacity miss of the most recent overflowing epoch.
/// A zero oldest_epoch means all occupied bytes belonged to the open epoch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConstSpill {
    pub epoch: u64,
    pub occupied_bytes: u64,
    pub open_bytes: u64,
    pub alignment_bytes: u64,
    pub wrap_bytes: u64,
    pub oldest_epoch: u64,
    pub oldest_pins: u32,
    pub fence_pending: bool,
}

struct SealedEpoch {
    epoch: u64,
    end_cursor: u64,
    fence_done: bool,
}

struct EpochState {
    last_sealed_head: u64,
    in_flight: VecDeque<SealedEpoch>,
    highest_released_epoch: u64,
    last_spill: ConstSpill,
}

enum HeapStorage {
    D3D12 {
        resource: ID3D12Resource,
    },
    #[cfg(test)]
    Synthetic {
        _backing: Box<[u8]>,
    },
}

// SAFETY: `ID3D12Resource` is free-threaded in D3D12; mapping stays alive for the
// lifetime of `ConstHeapCore` and is unmapped once in `Drop`.
unsafe impl Send for HeapStorage {}
// SAFETY: Shared references never mutate COM state; sub-slice disjointness is enforced by atomics.
unsafe impl Sync for HeapStorage {}

impl Drop for HeapStorage {
    fn drop(&mut self) {
        match self {
            Self::D3D12 { resource } => {
                // SAFETY: Permanently mapped in `create_on_device`; unmapped once on final drop.
                unsafe {
                    resource.Unmap(0, None);
                }
            }
            #[cfg(test)]
            Self::Synthetic { .. } => {}
        }
    }
}

struct ConstHeapCore {
    _storage: HeapStorage,
    backend: ConstHeapBackend,
    initial_state: D3D12_RESOURCE_STATES,
    base_gpu_va: u64,
    base_cpu_ptr: *mut u8,
    capacity: usize,
    strict: bool,
    /// Monotonic logical allocation cursor (bytes). Physical offset = `cursor % capacity`.
    head: AtomicU64,
    /// Monotonic logical fence-retired cursor (bytes). All bytes `< tail` are free for reuse.
    tail: AtomicU64,
    /// Current open recording epoch (incremented on every `seal_epoch`).
    current_epoch: AtomicU64,
    /// Per-epoch active `HostList` pin counts so concurrent worker recording never races `seal_epoch`.
    epoch_pins: [AtomicU32; EPOCH_PIN_SLOTS],
    /// Sealing and FIFO tail advancement. Only misses may try a nonblocking sample.
    epochs: Mutex<EpochState>,
    hits: AtomicU64,
    staged_bytes: AtomicU64,
    overflow_fallbacks: AtomicU64,
    overflow_bytes: AtomicU64,
    sampled_epoch: AtomicU64,
    epochs_sealed: AtomicU64,
    epochs_released: AtomicU64,
    strict_violations: AtomicU64,
}

// SAFETY: Disjoint sub-slices within `[base_cpu_ptr .. base_cpu_ptr + capacity)` are handed out
// exclusively via atomic CAS on `head` bounded by fence-gated `tail`.
unsafe impl Send for ConstHeapCore {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for ConstHeapCore {}

impl ConstHeapCore {
    /// Count all rejected requests. A busy sealer or unpin skips the snapshot,
    /// leaving the next miss free to sample. Never wait or run retire callbacks here.
    #[cold]
    fn note_overflow(&self, cur: u64, tail: u64, aligned: u64, start: u64, bytes: u64) {
        self.overflow_fallbacks.fetch_add(1, Ordering::Relaxed);
        self.overflow_bytes.fetch_add(bytes, Ordering::Relaxed);
        let epoch = self.current_epoch.load(Ordering::Acquire);
        if self.sampled_epoch.load(Ordering::Relaxed) == epoch {
            return;
        }
        let Ok(mut st) = self.epochs.try_lock() else {
            return;
        };
        if st.last_spill.epoch == epoch
            || self.current_epoch.load(Ordering::Relaxed) != epoch
            || self.tail.load(Ordering::Acquire) != tail
            || st.last_sealed_head > cur
        {
            return;
        }
        let front = st.in_flight.front();
        st.last_spill = ConstSpill {
            epoch,
            occupied_bytes: cur.saturating_sub(tail),
            open_bytes: cur - st.last_sealed_head,
            // Space this request would have needed in addition to its padded payload.
            alignment_bytes: aligned - cur,
            wrap_bytes: start - aligned,
            oldest_epoch: front.map_or(0, |f| f.epoch),
            oldest_pins: front.map_or(0, |f| {
                self.epoch_pins[f.epoch as usize & EPOCH_PIN_MASK].load(Ordering::Acquire)
            }),
            fence_pending: front.is_some_and(|f| !f.fence_done),
        };
        self.sampled_epoch.store(epoch, Ordering::Relaxed);
    }

    fn report_strict_violation(&self, seam: &'static str, detail: String) {
        let count = self.strict_violations.fetch_add(1, Ordering::Relaxed) + 1;
        if self.strict {
            tracing::error!(
                seam,
                violation_count = count,
                "{seam}: PEGASUS_SEAM_STRICT violation: {detail}"
            );
            panic!("{seam}: PEGASUS_SEAM_STRICT violation: {detail}");
        } else if count <= 8 || count.is_power_of_two() {
            tracing::warn!(
                seam,
                violation_count = count,
                "{seam}: invariant degraded safely (PEGASUS_SEAM_STRICT=0): {detail}"
            );
        }
    }

    /// Advances `tail` across every contiguous front epoch whose GPU fence has
    /// completed AND whose active `HostList` pin count has drained to zero.
    fn try_advance_tail_locked(&self, st: &mut EpochState) -> u64 {
        let mut advanced = 0u64;
        while let Some(front) = st.in_flight.front() {
            if !front.fence_done {
                break;
            }
            let pin_slot = (front.epoch as usize) & EPOCH_PIN_MASK;
            if self.epoch_pins[pin_slot].load(Ordering::Acquire) != 0 {
                break;
            }
            let popped = st.in_flight.pop_front().unwrap();
            self.tail.fetch_max(popped.end_cursor, Ordering::Release);
            st.highest_released_epoch = st.highest_released_epoch.max(popped.epoch);
            self.epochs_released.fetch_add(1, Ordering::Relaxed);
            advanced += 1;
        }
        advanced
    }

    /// Marks `epoch` fence-complete and advances `tail` if eligible.
    /// Double-releasing an already-released or unknown epoch triggers a strict diagnostic.
    fn on_epoch_fence_complete(&self, epoch: u64, end_cursor: u64) {
        let mut st = self.epochs.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = st.in_flight.iter_mut().find(|e| e.epoch == epoch) else {
            let highest = st.highest_released_epoch;
            drop(st);
            self.report_strict_violation(
                "const_heap::release_epoch",
                format!(
                    "double-release or unknown epoch {epoch} (end_cursor={end_cursor}, highest_released={highest})"
                ),
            );
            return;
        };
        if entry.fence_done {
            drop(st);
            self.report_strict_violation(
                "const_heap::release_epoch",
                format!("epoch {epoch} fence completed twice (end_cursor={end_cursor})"),
            );
            return;
        }
        entry.fence_done = true;
        self.try_advance_tail_locked(&mut st);
    }
}

/// Permanently-mapped cached per-frame constant ring heap.
#[derive(Clone)]
pub struct CachedConstHeap {
    core: Arc<ConstHeapCore>,
}

impl CachedConstHeap {
    /// Creates a live D3D12 [`CachedConstHeap`] of `capacity_bytes` (rounded up to 64 KiB).
    ///
    /// Attempts `D3D12_HEAP_TYPE_CUSTOM` (`WRITE_BACK` + `L0`, `D3D12_RESOURCE_STATE_COMMON`)
    /// first, falling back transparently to `D3D12_HEAP_TYPE_UPLOAD` (`GENERIC_READ`) if the
    /// adapter/driver rejects the custom cached L0 heap.
    pub fn create_on_device(
        device: &ID3D12Device,
        capacity_bytes: usize,
        strict: bool,
    ) -> windows::core::Result<Self> {
        let capacity = capacity_bytes.max(64 << 10).next_multiple_of(64 << 10);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: capacity as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };

        let custom_wb_l0 = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 0,
            VisibleNodeMask: 0,
        };

        let mut out_res: Option<ID3D12Resource> = None;
        let wb_initial_state = ConstHeapBackend::WriteBackL0.initial_resource_state();
        // SAFETY: Valid D3D12 buffer creation on live `device` in `COMMON` state so both
        // `DIRECT` and `COMPUTE` queues promote/decay cleanly with zero `PIXEL_SHADER_RESOURCE` errors.
        let wb_res = unsafe {
            device.CreateCommittedResource(
                &custom_wb_l0,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                wb_initial_state,
                None,
                &mut out_res,
            )
        };

        let upload_initial_state = ConstHeapBackend::UploadFallback.initial_resource_state();
        let (resource, backend) = match (wb_res, out_res) {
            (Ok(()), Some(res)) => (res, ConstHeapBackend::WriteBackL0),
            (Err(wb_err), _) => {
                tracing::warn!(
                    error = %wb_err,
                    capacity_mb = capacity >> 20,
                    "native_book::const_heap: WRITE_BACK+L0 custom heap unavailable; falling back to D3D12_HEAP_TYPE_UPLOAD"
                );
                let upload_heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                };
                let mut fb_res: Option<ID3D12Resource> = None;
                // SAFETY: Standard D3D12 UPLOAD buffer fallback creation (`GENERIC_READ`).
                unsafe {
                    device.CreateCommittedResource(
                        &upload_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        upload_initial_state,
                        None,
                        &mut fb_res,
                    )?;
                }
                let res = fb_res.ok_or_else(windows::core::Error::empty)?;
                (res, ConstHeapBackend::UploadFallback)
            }
            (Ok(()), None) => {
                tracing::warn!(
                    capacity_mb = capacity >> 20,
                    "native_book::const_heap: WRITE_BACK+L0 returned null resource; falling back to D3D12_HEAP_TYPE_UPLOAD"
                );
                let upload_heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_UPLOAD,
                    ..Default::default()
                };
                let mut fb_res: Option<ID3D12Resource> = None;
                // SAFETY: Standard D3D12 UPLOAD buffer fallback creation (`GENERIC_READ`).
                unsafe {
                    device.CreateCommittedResource(
                        &upload_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        upload_initial_state,
                        None,
                        &mut fb_res,
                    )?;
                }
                let res = fb_res.ok_or_else(windows::core::Error::empty)?;
                (res, ConstHeapBackend::UploadFallback)
            }
        };
        let initial_state = backend.initial_resource_state();

        let mut mapped_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let write_only_read_range = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: Permanently maps the buffer for CPU writes; unmapped once in `HeapStorage::drop`.
        unsafe {
            resource.Map(0, Some(&write_only_read_range), Some(&mut mapped_ptr))?;
        }
        if mapped_ptr.is_null() {
            return Err(windows::core::Error::empty());
        }
        // SAFETY: Live committed D3D12 buffer resource.
        let base_gpu_va = unsafe { resource.GetGPUVirtualAddress() };
        if base_gpu_va == 0 || !base_gpu_va.is_multiple_of(256) {
            // SAFETY: Roll back mapping if driver returned invalid GPU VA.
            unsafe { resource.Unmap(0, None) };
            return Err(windows::core::Error::empty());
        }

        // Account committed system memory in `hostmem` when live host is active.
        let used_props = match backend {
            ConstHeapBackend::WriteBackL0 => custom_wb_l0,
            ConstHeapBackend::UploadFallback => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            },
            #[cfg(test)]
            ConstHeapBackend::SyntheticCpu => custom_wb_l0,
        };
        crate::hostmem::committed(crate::hostmem::HostPool::Bind, &used_props, &resource);
        crate::host::name(&resource, || {
            format!(
                "native_book const_heap ({}, {} MiB)",
                backend.label(),
                capacity >> 20
            )
        });

        tracing::info!(
            backend = backend.label(),
            capacity_mb = capacity >> 20,
            gpu_va = format_args!("{base_gpu_va:#x}"),
            "native_book::const_heap: initialized permanently-mapped constant ring"
        );

        Ok(Self {
            core: Arc::new(ConstHeapCore {
                _storage: HeapStorage::D3D12 { resource },
                backend,
                initial_state,
                base_gpu_va,
                base_cpu_ptr: mapped_ptr.cast::<u8>(),
                capacity,
                strict,
                head: AtomicU64::new(0),
                tail: AtomicU64::new(0),
                current_epoch: AtomicU64::new(1),
                epoch_pins: [const { AtomicU32::new(0) }; EPOCH_PIN_SLOTS],
                epochs: Mutex::new(EpochState {
                    last_sealed_head: 0,
                    in_flight: VecDeque::new(),
                    highest_released_epoch: 0,
                    last_spill: ConstSpill::default(),
                }),
                hits: AtomicU64::new(0),
                staged_bytes: AtomicU64::new(0),
                overflow_fallbacks: AtomicU64::new(0),
                overflow_bytes: AtomicU64::new(0),
                sampled_epoch: AtomicU64::new(0),
                epochs_sealed: AtomicU64::new(0),
                epochs_released: AtomicU64::new(0),
                strict_violations: AtomicU64::new(0),
            }),
        })
    }

    /// Creates a CPU-backed synthetic constant ring for offline unit and concurrency tests.
    #[cfg(test)]
    #[must_use]
    pub fn new_synthetic(capacity_bytes: usize, base_gpu_va: u64, strict: bool) -> Self {
        let capacity = capacity_bytes.max(4096).next_multiple_of(4096);
        let mut backing = vec![0u8; capacity].into_boxed_slice();
        let base_cpu_ptr = backing.as_mut_ptr();
        Self {
            core: Arc::new(ConstHeapCore {
                _storage: HeapStorage::Synthetic { _backing: backing },
                backend: ConstHeapBackend::SyntheticCpu,
                initial_state: ConstHeapBackend::SyntheticCpu.initial_resource_state(),
                base_gpu_va,
                base_cpu_ptr,
                capacity,
                strict,
                head: AtomicU64::new(0),
                tail: AtomicU64::new(0),
                current_epoch: AtomicU64::new(1),
                epoch_pins: [const { AtomicU32::new(0) }; EPOCH_PIN_SLOTS],
                epochs: Mutex::new(EpochState {
                    last_sealed_head: 0,
                    in_flight: VecDeque::new(),
                    highest_released_epoch: 0,
                    last_spill: ConstSpill::default(),
                }),
                hits: AtomicU64::new(0),
                staged_bytes: AtomicU64::new(0),
                overflow_fallbacks: AtomicU64::new(0),
                overflow_bytes: AtomicU64::new(0),
                sampled_epoch: AtomicU64::new(0),
                epochs_sealed: AtomicU64::new(0),
                epochs_released: AtomicU64::new(0),
                strict_violations: AtomicU64::new(0),
            }),
        }
    }

    /// Returns the active physical D3D12 heap backend.
    #[inline]
    #[must_use]
    pub fn backend(&self) -> ConstHeapBackend {
        self.core.backend
    }

    /// Returns the D3D12 initial resource state used when creating this heap.
    #[inline]
    #[must_use]
    pub fn initial_state(&self) -> D3D12_RESOURCE_STATES {
        self.core.initial_state
    }

    /// Returns the total byte capacity of the ring buffer.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.core.capacity
    }

    /// Returns the current open recording epoch ID.
    #[inline]
    #[must_use]
    pub fn current_epoch(&self) -> u64 {
        self.core.current_epoch.load(Ordering::Acquire)
    }

    /// Pins `epoch` against premature ring reclamation until [`Self::unpin_epoch`]
    /// is called when the recording `HostList` finishes and resets.
    #[inline]
    pub fn pin_epoch(&self, epoch: u64) {
        let slot = (epoch as usize) & EPOCH_PIN_MASK;
        // `SeqCst` completes the formal Dekker pair with `seal_epoch`'s `SeqCst`
        // epoch rollover and `epoch_pins` inspection.
        self.core.epoch_pins[slot].fetch_add(1, Ordering::SeqCst);
    }

    /// Releases a previously acquired `HostList` pin on `epoch` and advances the
    /// ring tail if `epoch`'s GPU fence has already completed.
    pub fn unpin_epoch(&self, epoch: u64) {
        let slot = (epoch as usize) & EPOCH_PIN_MASK;
        let prev = self.core.epoch_pins[slot].fetch_sub(1, Ordering::AcqRel);
        if prev == 0 {
            // Undo underflow and report strict violation.
            self.core.epoch_pins[slot].fetch_add(1, Ordering::Release);
            self.core.report_strict_violation(
                "const_heap::unpin_epoch",
                format!("double-unpin on epoch {epoch}"),
            );
            return;
        }
        if prev == 1 {
            // Check if a fence-completed epoch was waiting on this final list pin.
            let mut st = self.core.epochs.lock().unwrap_or_else(|e| e.into_inner());
            self.core.try_advance_tail_locked(&mut st);
        }
    }

    /// CAS bump allocation without incrementing staging hit counters
    /// (used by synchronous copy helpers so failed `read_title` calls never inflate `hits`).
    #[inline]
    fn alloc_const_slice_raw(
        &self,
        bytes: usize,
        align: usize,
        mut list: Option<&crate::host::HostList>,
    ) -> Option<ConstSlice> {
        let cap = self.core.capacity;
        if bytes == 0 || bytes > cap || align > MAX_CONST_SLICE_ALIGN {
            return None;
        }
        let eff_align_usize = align.max(16).checked_next_power_of_two()?;
        if eff_align_usize > MAX_CONST_SLICE_ALIGN || eff_align_usize > cap {
            return None;
        }
        let eff_align = eff_align_usize as u64;
        let cap_u64 = cap as u64;
        let bytes_u64 = bytes as u64;
        let mut tail = self.core.tail.load(Ordering::Acquire);

        loop {
            let cur = self.core.head.load(Ordering::Relaxed);
            let aligned_start = (cur.wrapping_add(eff_align - 1)) & !(eff_align - 1);
            let phys_start = aligned_start % cap_u64;
            let start = if phys_start + bytes_u64 <= cap_u64 {
                aligned_start
            } else {
                // Contiguous wrap to physical offset 0 of next ring lap.
                // `cap_u64` is a multiple of 4096/65536 so physical 0 always satisfies alignment.
                aligned_start - phys_start + cap_u64
            };
            let end = start.checked_add(bytes_u64)?;

            if end.saturating_sub(tail) > cap_u64 {
                // Refresh `tail` once before declaring overflow.
                let fresh_tail = self.core.tail.load(Ordering::Acquire);
                if fresh_tail != tail {
                    tail = fresh_tail;
                    continue;
                }
                self.core
                    .note_overflow(cur, tail, aligned_start, start, bytes_u64);
                return None;
            }

            // Only pin after the existing capacity check, always before publishing
            // any bytes. CAS retries keep that pin across a concurrent seal. Never
            // unwind a shared recording pin if a racing allocation wins the space.
            if let Some(list) = list.take() {
                self.pin_open_epoch_for_list(list);
            }
            if self
                .core
                .head
                .compare_exchange_weak(cur, end, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                let phys_offset = (start % cap_u64) as usize;
                // SAFETY: `phys_offset + bytes <= capacity` verified above, and atomic CAS
                // guarantees exclusive ownership of `[phys_offset .. phys_offset + bytes)` until
                // `tail` advances past `end` after all referencing GPU fences complete.
                let cpu_ptr = unsafe { self.core.base_cpu_ptr.add(phys_offset) };
                let gpu_va = self.core.base_gpu_va + phys_offset as u64;
                return Some(ConstSlice {
                    gpu_va,
                    cpu_ptr,
                    size: bytes,
                });
            }
        }
    }

    #[inline]
    fn record_staged(&self, bytes: u64) {
        self.core.hits.fetch_add(1, Ordering::Relaxed);
        self.core.staged_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Lock-free atomic bump allocation of `bytes` aligned to `align` (`256 B` for CBVs,
    /// `16 B` for Raw SRVs; alignments `> 256` or `> capacity` are rejected).
    ///
    /// Returns `None` immediately (zero stall, zero error) if the ring is momentarily
    /// full behind in-flight GPU fences so callers seamlessly fall back to `list.scratch_view`.
    #[inline]
    #[must_use]
    pub fn alloc_const_slice(&self, bytes: usize, align: usize) -> Option<ConstSlice> {
        let slice = self.alloc_const_slice_raw(bytes, align, None)?;
        self.record_staged(bytes as u64);
        Some(slice)
    }

    /// Seals all slices allocated up to this point into a closed epoch retired via
    /// `retire_ring` once every queue in `ticket` completes (and any recording `HostList`
    /// pins on that epoch have been released).
    ///
    /// Truly empty seals (`head == last_sealed_head` and zero active pins on the open
    /// epoch) do NOT increment `current_epoch`, and an epoch-ID wrap-distance guard
    /// ensures `(epoch as usize) & 255` can NEVER alias an older live epoch pin.
    ///
    /// Returns `Some(sealed_epoch_id)` when a non-empty epoch was sealed, or `None` if
    /// no new bytes were allocated since the previous seal.
    pub fn seal_epoch(
        &self,
        ticket: FenceTicket,
        retire_ring: &MultiQueueRetireRing,
    ) -> Option<u64> {
        self.seal_epoch_with(ticket, retire_ring, |open| {
            open.fetch_add(1, Ordering::SeqCst)
        })
    }

    fn seal_epoch_with(
        &self,
        ticket: FenceTicket,
        retire_ring: &MultiQueueRetireRing,
        publish_next: impl FnOnce(&AtomicU64) -> u64,
    ) -> Option<u64> {
        let mut st = self.core.epochs.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.core.current_epoch.load(Ordering::SeqCst);
        if st.in_flight.len() >= EPOCH_PIN_SLOTS - 1
            || st
                .in_flight
                .front()
                .is_some_and(|f| cur.saturating_sub(f.epoch) >= (EPOCH_PIN_SLOTS - 1) as u64)
        {
            // Refuse to wrap modular pin slots while an older pinned/in-flight epoch remains live.
            return None;
        }
        let pin_slot = (cur as usize) & EPOCH_PIN_MASK;
        // Freeze N's end before publishing N+1. A worker can validate its new
        // pin and bump head as soon as the epoch changes. Any late N bumps
        // beyond this cut belong to a later fence, protected by N's FIFO pin.
        let end_cursor = self.core.head.load(Ordering::SeqCst);
        let pinned_pre = self.core.epoch_pins[pin_slot].load(Ordering::SeqCst) > 0;
        if end_cursor <= st.last_sealed_head && !pinned_pre {
            // Truly empty idle seal: keep `current_epoch` unchanged so idle frames never burn IDs.
            return None;
        }

        let epoch = publish_next(&self.core.current_epoch);
        debug_assert_eq!(epoch, cur);
        if end_cursor <= st.last_sealed_head {
            // Recheck after publication, paired with the worker's pin/verify.
            if self.core.epoch_pins[pin_slot].load(Ordering::SeqCst) > 0 {
                // Keep a FIFO barrier in `in_flight` until all workers that pinned `epoch`
                // finish allocating and release their `HostList` pins.
                st.in_flight.push_back(SealedEpoch {
                    epoch,
                    end_cursor,
                    fence_done: true,
                });
            }
            return None;
        }
        st.last_sealed_head = end_cursor;
        st.in_flight.push_back(SealedEpoch {
            epoch,
            end_cursor,
            fence_done: false,
        });
        drop(st);

        self.core.epochs_sealed.fetch_add(1, Ordering::Relaxed);
        let core = Arc::clone(&self.core);
        retire_ring.retire_const_slab(
            epoch,
            end_cursor,
            ticket,
            Some(Box::new(move |ep, end| {
                core.on_epoch_fence_complete(ep, end);
            })),
        );
        Some(epoch)
    }

    /// Explicitly releases a sealed epoch (primarily for strict double-release testing).
    #[cfg(test)]
    pub(crate) fn force_release_epoch(&self, epoch: u64, end_cursor: u64) {
        self.core.on_epoch_fence_complete(epoch, end_cursor);
    }

    /// Captures a telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> ConstHeapStats {
        let head = self.core.head.load(Ordering::Relaxed);
        let tail = self.core.tail.load(Ordering::Relaxed);
        ConstHeapStats {
            capacity_bytes: self.core.capacity,
            in_flight_bytes: head.saturating_sub(tail),
            hits: self.core.hits.load(Ordering::Relaxed),
            staged_bytes: self.core.staged_bytes.load(Ordering::Relaxed),
            overflow_fallbacks: self.core.overflow_fallbacks.load(Ordering::Relaxed),
            overflow_bytes: self.core.overflow_bytes.load(Ordering::Relaxed),
            last_spill: self
                .core
                .epochs
                .try_lock()
                .map_or_else(|_| ConstSpill::default(), |st| st.last_spill),
            epochs_sealed: self.core.epochs_sealed.load(Ordering::Relaxed),
            epochs_released: self.core.epochs_released.load(Ordering::Relaxed),
            strict_violations: self.core.strict_violations.load(Ordering::Relaxed),
            backend: self.core.backend.label(),
        }
    }

    /// Pins an open epoch onto `list` using the `SeqCst` Dekker verification loop so
    /// subsequent slices allocated for `list` cannot be reclaimed before `list` resets.
    #[inline]
    fn pin_open_epoch_for_list(&self, list: &crate::host::HostList) {
        loop {
            let epoch = self.current_epoch();
            list.ensure_const_epoch_pinned(self, epoch);
            if self.core.current_epoch.load(Ordering::SeqCst) == epoch {
                break;
            }
        }
    }

    /// Pins the open recording epoch onto `list` and allocates a `bytes`-sized
    /// `align`-aligned slice for submission-time `list.defer_fill` staging.
    pub(crate) fn alloc_for_list(
        &self,
        list: &crate::host::HostList,
        bytes: usize,
        align: usize,
    ) -> Option<ConstSlice> {
        let slice = self.alloc_const_slice_raw(bytes, align, Some(list))?;
        self.record_staged(bytes as u64);
        Some(slice)
    }

    /// Synchronous copy helper parameterized over the byte reader (for deterministic
    /// testing of failed-read counter behavior). Increments `hits` / `staged_bytes` ONLY
    /// after `reader` succeeds.
    fn stage_copy_zero_padded_with(
        &self,
        size: u32,
        padded: u32,
        align: usize,
        list: Option<&crate::host::HostList>,
        reader: impl FnOnce(&mut [u8]) -> bool,
    ) -> Option<(u64, u32)> {
        if size == 0 || padded < size {
            return None;
        }
        let slice = self.alloc_const_slice_raw(padded as usize, align, list)?;
        // SAFETY: `slice.cpu_ptr` exclusively owns `padded` bytes inside the permanently
        // mapped constant heap until fence-gated retirement.
        let dest = unsafe { std::slice::from_raw_parts_mut(slice.cpu_ptr, size as usize) };
        if !reader(dest) {
            return None;
        }
        if padded > size {
            // SAFETY: `[size..padded)` lies strictly inside `slice.size == padded`.
            unsafe {
                std::ptr::write_bytes(
                    slice.cpu_ptr.add(size as usize),
                    0,
                    (padded - size) as usize,
                );
            }
        }
        self.record_staged(u64::from(padded));
        Some((slice.gpu_va, padded))
    }

    /// Copies `size` live title bytes from `address` into a freshly allocated
    /// `padded`-byte `align`-aligned slice, zero-padding `[size..padded)` on cached DDR5.
    ///
    /// Returns `Some((gpu_va, padded))` on success, or `None` if the ring is full or
    /// `read_title` cannot read `address` (without inflating `hits` / `staged_bytes`).
    pub(crate) fn stage_copy_zero_padded(
        &self,
        address: u64,
        size: u32,
        padded: u32,
        align: usize,
    ) -> Option<(u64, u32)> {
        if address == 0 {
            return None;
        }
        self.stage_copy_zero_padded_with(size, padded, align, None, |dest| {
            crate::host::read_title(address as *const u8, dest)
        })
    }

    /// Same as [`Self::stage_copy_zero_padded`], additionally pinning the active recording
    /// epoch onto `list` (used ONLY for synchronous `heapfeed` `ImmediateCpuScratch` paths).
    pub(crate) fn stage_copy_zero_padded_for_list(
        &self,
        list: &crate::host::HostList,
        address: u64,
        size: u32,
        padded: u32,
        align: usize,
    ) -> Option<(u64, u32)> {
        if address == 0 {
            return None;
        }
        self.stage_copy_zero_padded_with(size, padded, align, Some(list), |dest| {
            crate::host::read_title(address as *const u8, dest)
        })
    }
}

/// Global entry point staging `size` bytes from `address` zero-padded to `padded`
/// bytes on `align` into the process-wide [`CachedConstHeap`].
#[inline]
pub fn stage_copy_zero_padded(
    address: u64,
    size: u32,
    padded: u32,
    align: usize,
) -> Option<(u64, u32)> {
    if !super::enabled() {
        return None;
    }
    let heap = super::global_const_heap()?;
    heap.stage_copy_zero_padded(address, size, padded, align)
}

/// Global `HostList`-pinned synchronous snapshot entry point used ONLY by `heapfeed`
/// `ImmediateCpuScratch` sites in `draw/tables/constants.rs`.
#[inline]
pub(crate) fn stage_copy_zero_padded_for_list(
    list: &crate::host::HostList,
    address: u64,
    size: u32,
    padded: u32,
    align: usize,
) -> Option<(u64, u32)> {
    if !super::enabled() {
        return None;
    }
    let heap = super::global_const_heap()?;
    heap.stage_copy_zero_padded_for_list(list, address, size, padded, align)
}

/// Global `HostList`-pinned slice allocator for deferred `list.defer_fill` staging on
/// non-`heapfeed` CPU-authored constant sites in `draw/tables/constants.rs`.
#[inline]
pub(crate) fn alloc_for_list(
    list: &crate::host::HostList,
    bytes: usize,
    align: usize,
) -> Option<ConstSlice> {
    if !super::enabled() {
        return None;
    }
    let heap = super::global_const_heap()?;
    heap.alloc_for_list(list, bytes, align)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_book::retire::QueueKind;
    use std::sync::Barrier;

    const GIB: u64 = 1 << 30;
    const MIB: usize = 1 << 20;

    #[test]
    fn size_selector_honors_vram_tiers_and_env_override() {
        assert_eq!(select_const_heap_bytes(8 * GIB, None), 8 * MIB);
        assert_eq!(select_const_heap_bytes(10 * GIB - 1, None), 8 * MIB);
        assert_eq!(select_const_heap_bytes(10 * GIB, None), 16 * MIB);
        assert_eq!(select_const_heap_bytes(32 * GIB, None), 16 * MIB);

        assert_eq!(select_const_heap_bytes(32 * GIB, Some("24")), 24 * MIB);
        assert_eq!(select_const_heap_bytes(8 * GIB, Some("4")), 4 * MIB);
        assert_eq!(select_const_heap_bytes(8 * GIB, Some("999")), 256 * MIB);
        // Zero/garbage falls back to VRAM tier.
        assert_eq!(select_const_heap_bytes(32 * GIB, Some("0")), 16 * MIB);
        assert_eq!(select_const_heap_bytes(8 * GIB, Some("bogus")), 8 * MIB);
    }

    #[test]
    fn d47_ring_growth_is_limited_to_automatic_all_stage_promotion() {
        use PromoteScope::{All, ComputeOnly, DirectIron, Off};

        let high = (24 * MIB, Some(16 * MIB));
        let low = (16 * MIB, Some(8 * MIB));
        assert_eq!(heap_sizes(10 * GIB, None, All), high);
        assert_eq!(heap_sizes(10 * GIB - 1, None, All), low);
        assert_eq!(heap_sizes(8 * GIB, Some("0"), All), low);
        assert_eq!(heap_sizes(32 * GIB, Some("bad"), All), high);
        assert_eq!(heap_sizes(8 * GIB, Some(" 3 "), All), (3 * MIB, None));
        assert_eq!(heap_sizes(32 * GIB, Some("999"), All), (256 * MIB, None));
        for scope in [ComputeOnly, DirectIron, Off] {
            assert_eq!(heap_sizes(8 * GIB, None, scope), (8 * MIB, None));
            assert_eq!(heap_sizes(10 * GIB, None, scope), (16 * MIB, None));
        }
    }

    #[test]
    fn d47_three_heavy_epochs_fit_while_the_oldest_remains_pinned() {
        let (capacity, _) = heap_sizes(10 * GIB, None, PromoteScope::All);
        let heap = CachedConstHeap::new_synthetic(capacity, 0x1000_0000, true);
        let ring = MultiQueueRetireRing::new();
        heap.pin_epoch(1);
        for epoch in 1..=3 {
            // 6.5 MiB per epoch includes headroom over the observed 6.15 MiB.
            for _ in 0..104 {
                assert!(heap.alloc_const_slice(64 << 10, 256).is_some());
            }
            assert_eq!(heap.seal_epoch(FenceTicket::EMPTY, &ring), Some(epoch));
        }
        assert_eq!(heap.stats().overflow_fallbacks, 0);
        assert_eq!(heap.stats().in_flight_bytes, 39 << 19);
        heap.unpin_epoch(1);
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }

    #[test]
    fn d47_full_ring_spills_do_not_pin_an_empty_epoch() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1000_0000, true);
        let ring = MultiQueueRetireRing::new();
        heap.alloc_const_slice(4096, 256).unwrap();
        heap.seal_epoch(FenceTicket::single(QueueKind::Copy, 7), &ring);
        let (list, _journal) = crate::host::pix_test_support::mock_host_list();
        let source = [7u8; 16];
        assert!(heap.alloc_for_list(&list, 256, 256).is_none());
        assert!(
            heap.stage_copy_zero_padded_for_list(&list, source.as_ptr() as u64, 16, 16, 16)
                .is_none()
        );
        assert_eq!(heap.stats().overflow_fallbacks, 2);
        let epoch = heap.current_epoch();
        heap.seal_epoch(FenceTicket::EMPTY, &ring);
        assert_eq!(
            heap.current_epoch(),
            epoch,
            "pure spills pinned an empty epoch"
        );
        ring.advance_completed(QueueKind::Copy, 7);
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }

    #[test]
    fn d47_busy_sealer_does_not_block_spills_or_lose_counts() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1000_0000, true);
        heap.alloc_const_slice(4096, 256).unwrap();
        let guard = heap.core.epochs.lock().unwrap();
        assert!(heap.alloc_const_slice(16, 16).is_none());
        let busy = heap.stats();
        assert_eq!((busy.overflow_fallbacks, busy.overflow_bytes), (1, 16));
        assert_eq!(busy.spill_sample(1), None);
        drop(guard);
        assert_eq!(heap.stats().spill_sample(1), None);
        assert!(heap.alloc_const_slice(256, 256).is_none());
        let stats = heap.stats();
        assert_eq!((stats.overflow_fallbacks, stats.overflow_bytes), (2, 272));
        assert_eq!(stats.spill_sample(0), None);
        assert_eq!(stats.spill_sample(1).unwrap().epoch, 1);
        assert_eq!(stats.last_spill.oldest_epoch, 0);
        assert_eq!(stats.last_spill.open_bytes, 4096);
    }

    #[test]
    fn d47_spill_samples_distinguish_fences_pins_and_contiguous_wrap() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1000_0000, true);
        let ring = MultiQueueRetireRing::new();
        heap.pin_epoch(1);
        heap.alloc_const_slice(2048, 256).unwrap();
        heap.seal_epoch(FenceTicket::single(QueueKind::Direct, 3), &ring);
        heap.alloc_const_slice(1552, 16).unwrap();
        assert!(heap.alloc_const_slice(512, 256).is_none());
        let first = heap.stats().last_spill;
        assert_eq!(first.epoch, 2);
        assert_eq!((first.occupied_bytes, first.open_bytes), (3600, 1552));
        assert_eq!((first.alignment_bytes, first.wrap_bytes), (240, 256));
        assert_eq!((first.oldest_epoch, first.oldest_pins), (1, 1));
        assert!(first.fence_pending);
        ring.advance_completed(QueueKind::Direct, 3);
        assert!(heap.alloc_const_slice(1024, 16).is_none());
        assert_eq!(heap.stats().last_spill, first);
        heap.seal_epoch(FenceTicket::EMPTY, &ring);
        assert!(heap.alloc_const_slice(512, 256).is_none());
        let stats = heap.stats();
        assert_eq!((stats.overflow_fallbacks, stats.overflow_bytes), (3, 2048));
        assert_eq!(stats.last_spill.epoch, 3);
        assert!(!stats.last_spill.fence_pending);
        assert_eq!(stats.last_spill.oldest_pins, 1);
        heap.unpin_epoch(1);
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }

    #[test]
    fn alignment_ring_wrap_fence_gating_and_overflow_fallback() {
        let cap = 4096usize;
        let base_va = 0x0001_0000_0000u64;
        let heap = CachedConstHeap::new_synthetic(cap, base_va, true);
        let ring = MultiQueueRetireRing::new();

        // 256 B CBV alignment and 16 B Raw SRV alignment.
        let s1 = heap.alloc_const_slice(256, 256).unwrap();
        assert_eq!(s1.gpu_va, base_va);
        assert_eq!(s1.gpu_va % 256, 0);

        let s2 = heap.alloc_const_slice(32, 16).unwrap();
        assert_eq!(s2.gpu_va, base_va + 256);
        assert_eq!(s2.gpu_va % 16, 0);

        let s3 = heap.alloc_const_slice(256, 256).unwrap();
        assert_eq!(s3.gpu_va, base_va + 512);
        assert_eq!(s3.gpu_va % 256, 0);

        // Seal epoch 1 behind Direct=1, Compute=1.
        let ep1 = heap
            .seal_epoch(FenceTicket::new([1, 1, 0, 0, 0, 0]), &ring)
            .unwrap();
        assert_eq!(ep1, 1);

        // Fill remaining space up to 4096 B: 3328 bytes left (`512+256 = 768`, `4096-768 = 3328`).
        let s4 = heap.alloc_const_slice(3328, 256).unwrap();
        assert_eq!(s4.gpu_va, base_va + 768);

        // Ring is now 100% full behind unfinished epoch 1 -> MUST return `None` (zero stall).
        assert!(heap.alloc_const_slice(16, 16).is_none());
        assert_eq!(heap.stats().overflow_fallbacks, 1);

        // Advancing only Direct is NOT enough -> still full.
        ring.advance_completed(QueueKind::Direct, 1);
        assert!(heap.alloc_const_slice(16, 16).is_none());

        // Completing Compute retires epoch 1 (`768` bytes freed) -> wrap succeeds at physical 0!
        ring.advance_completed(QueueKind::Compute, 1);
        let wrapped = heap.alloc_const_slice(512, 256).unwrap();
        assert_eq!(wrapped.gpu_va, base_va);
        // Remaining 256 B free before hitting live `s4` at `[768..4096)`!
        let wrapped2 = heap.alloc_const_slice(256, 256).unwrap();
        assert_eq!(wrapped2.gpu_va, base_va + 512);
        // Next alloc would collide with live `s4` at offset 768 -> MUST return `None`!
        assert!(heap.alloc_const_slice(16, 16).is_none());
    }

    #[test]
    fn epoch_pin_protects_concurrent_recording_across_present_seal() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1000_0000, true);
        let ring = MultiQueueRetireRing::new();

        // Worker pins epoch 1 and allocates 2048 B.
        let ep = heap.current_epoch();
        heap.pin_epoch(ep);
        assert!(heap.alloc_const_slice(2048, 256).is_some());

        // Present seals epoch 1 with an already-satisfied ticket!
        let sealed = heap.seal_epoch(FenceTicket::EMPTY, &ring).unwrap();
        assert_eq!(sealed, ep);

        // Because the worker's `HostList` pin is STILL held, tail MUST NOT advance yet!
        assert_eq!(heap.stats().in_flight_bytes, 2048);
        assert!(heap.alloc_const_slice(2048, 256).is_some());
        assert!(heap.alloc_const_slice(256, 256).is_none());

        // Once the worker's list finishes and unpins, tail advances immediately!
        heap.unpin_epoch(ep);
        assert_eq!(heap.stats().in_flight_bytes, 2048);
        assert!(heap.alloc_const_slice(2048, 256).is_some());
    }

    #[test]
    fn epoch_cut_excludes_first_allocation_after_publication() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1000_0000, true);
        let ring = MultiQueueRetireRing::new();
        heap.alloc_const_slice(2048, 256).unwrap();
        // Force a successful pin/check/bump between publication and the
        // sealer's next instruction, without relying on thread scheduling.
        let sealed = heap.seal_epoch_with(FenceTicket::EMPTY, &ring, |open| {
            let old = open.fetch_add(1, Ordering::SeqCst);
            heap.pin_epoch(old + 1);
            assert_eq!(open.load(Ordering::SeqCst), old + 1);
            heap.alloc_const_slice(2048, 256).unwrap();
            old
        });
        assert_eq!(sealed, Some(1));
        assert_eq!(heap.stats().in_flight_bytes, 2048);
        heap.alloc_const_slice(2048, 256).unwrap();
        assert!(heap.alloc_const_slice(16, 16).is_none());
        assert_eq!(heap.seal_epoch(FenceTicket::EMPTY, &ring), Some(2));
        assert_eq!(heap.stats().in_flight_bytes, 4096);
        heap.unpin_epoch(2);
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }

    #[test]
    fn epoch_cut_keeps_late_old_pin_across_following_fence() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1000_0000, true);
        let ring = MultiQueueRetireRing::new();
        heap.alloc_const_slice(2048, 256).unwrap();
        let sealed = heap.seal_epoch_with(FenceTicket::EMPTY, &ring, |open| {
            // A worker validates N after the cursor snapshot and bumps after rollover.
            heap.pin_epoch(1);
            assert_eq!(open.load(Ordering::SeqCst), 1);
            open.fetch_add(1, Ordering::SeqCst)
        });
        assert_eq!(sealed, Some(1));
        heap.alloc_const_slice(2048, 256).unwrap();
        assert_eq!(heap.seal_epoch(FenceTicket::EMPTY, &ring), Some(2));
        assert!(heap.alloc_const_slice(16, 16).is_none());
        heap.unpin_epoch(1);
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }

    #[test]
    fn fifo_barrier_protects_worker_pinned_before_empty_seal() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1800_0000, true);
        let ring = MultiQueueRetireRing::new();

        // Worker pins epoch 1 BEFORE bumping `head`.
        let ep1 = heap.current_epoch();
        heap.pin_epoch(ep1);

        // Concurrent `Present()` seals empty epoch 1 (pushes FIFO barrier).
        assert_eq!(heap.seal_epoch(FenceTicket::EMPTY, &ring), None);

        // Worker now bumps `head` by 2048 B (lands in epoch 2).
        assert!(heap.alloc_const_slice(2048, 256).is_some());

        // Another `Present()` seals epoch 2 with an immediately satisfied fence!
        let ep2 = heap.seal_epoch(FenceTicket::EMPTY, &ring).unwrap();
        assert_eq!(ep2, ep1 + 1);

        // Because epoch 1's FIFO pin barrier sits at the front of `in_flight`,
        // epoch 2 MUST NOT advance `tail` until the worker unpins epoch 1!
        assert_eq!(heap.stats().in_flight_bytes, 2048);
        assert!(heap.alloc_const_slice(2048, 256).is_some());
        assert!(heap.alloc_const_slice(256, 256).is_none());

        // Worker's list finishes on GPU and unpins epoch 1 -> both barrier and epoch 2 drain!
        heap.unpin_epoch(ep1);
        assert_eq!(heap.stats().in_flight_bytes, 2048);
        assert!(heap.alloc_const_slice(2048, 256).is_some());
    }

    #[test]
    fn empty_seals_never_advance_epoch_and_distance_guard_prevents_pin_aliasing() {
        let heap = CachedConstHeap::new_synthetic(64 * 1024, 0x1A00_0000, true);
        let ring = MultiQueueRetireRing::new();

        // Pin front epoch 1 and allocate a small slice, then seal it behind an already-done fence.
        let front_ep = heap.current_epoch();
        assert_eq!(front_ep, 1);
        heap.pin_epoch(front_ep);
        assert!(heap.alloc_const_slice(256, 256).is_some());
        assert_eq!(heap.seal_epoch(FenceTicket::EMPTY, &ring), Some(1));
        assert_eq!(heap.current_epoch(), 2);

        // Spin 300 truly empty seals while front epoch 1 stays pinned!
        // `current_epoch` MUST stay at 2 and never wrap onto slot `1 & 255`.
        for _ in 0..300 {
            assert_eq!(heap.seal_epoch(FenceTicket::EMPTY, &ring), None);
        }
        assert_eq!(
            heap.current_epoch(),
            2,
            "empty seals must not increment current_epoch"
        );

        // Now seal 254 additional non-empty epochs (`2..=255`) while epoch 1 remains pinned:
        // distance reaches `256 - 1 == 255 == EPOCH_PIN_SLOTS - 1`, so the next seal MUST
        // refuse to advance `current_epoch` onto `257` (which would alias slot `1 & 255`)!
        for expected_ep in 2..=(EPOCH_PIN_SLOTS as u64 - 1) {
            assert!(heap.alloc_const_slice(16, 16).is_some());
            assert_eq!(
                heap.seal_epoch(FenceTicket::EMPTY, &ring),
                Some(expected_ep)
            );
        }
        assert_eq!(heap.current_epoch(), EPOCH_PIN_SLOTS as u64);
        assert!(heap.alloc_const_slice(16, 16).is_some());
        assert_eq!(
            heap.seal_epoch(FenceTicket::EMPTY, &ring),
            None,
            "distance guard must prevent epoch wrap aliasing live pinned front epoch"
        );
        assert_eq!(heap.current_epoch(), EPOCH_PIN_SLOTS as u64);

        // Unpinning front epoch 1 drains all 255 completed epochs and unblocks sealing cleanly.
        heap.unpin_epoch(front_ep);
        assert!(heap.seal_epoch(FenceTicket::EMPTY, &ring).is_some());
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }

    #[test]
    fn alloc_rejects_excessive_alignment_and_failed_read_never_inflates_hits() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x1C00_0000, true);
        // Alignments > 256 (including values that would overflow `next_power_of_two`) must return None.
        assert!(heap.alloc_const_slice(256, 257).is_none());
        assert!(heap.alloc_const_slice(256, 512).is_none());
        assert!(heap.alloc_const_slice(256, 4096).is_none());
        assert!(heap.alloc_const_slice(256, usize::MAX).is_none());
        assert_eq!(heap.stats().hits, 0);
        assert_eq!(heap.stats().staged_bytes, 0);

        // Failed reader in synchronous `stage_copy_zero_padded_with` MUST NOT increment `hits`/`staged_bytes`.
        let failed = heap.stage_copy_zero_padded_with(64, 256, 256, None, |_| false);
        assert!(failed.is_none());
        assert_eq!(heap.stats().hits, 0);
        assert_eq!(heap.stats().staged_bytes, 0);

        // Successful reader increments `hits` by 1 and `staged_bytes` by `padded`, and zero-pads tail.
        let (va, padded) = heap
            .stage_copy_zero_padded_with(16, 256, 256, None, |dst| {
                dst.fill(0xA5);
                true
            })
            .expect("valid read should succeed");
        assert_eq!(padded, 256);
        assert_eq!(va % 256, 0);
        assert_eq!(heap.stats().hits, 1);
        assert_eq!(heap.stats().staged_bytes, 256);

        // Verify backend initial resource states: WriteBackL0 -> COMMON, UploadFallback -> GENERIC_READ.
        assert_eq!(
            ConstHeapBackend::WriteBackL0.initial_resource_state(),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(
            ConstHeapBackend::UploadFallback.initial_resource_state(),
            D3D12_RESOURCE_STATE_GENERIC_READ
        );
    }

    #[test]
    fn strict_mode_catches_const_heap_double_release() {
        let heap = CachedConstHeap::new_synthetic(4096, 0x2000_0000, true);
        let ring = MultiQueueRetireRing::new();

        assert!(heap.alloc_const_slice(256, 256).is_some());
        let ep = heap
            .seal_epoch(FenceTicket::single(QueueKind::Direct, 1), &ring)
            .unwrap();
        ring.advance_completed(QueueKind::Direct, 1);
        assert_eq!(heap.stats().epochs_released, 1);

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            heap.force_release_epoch(ep, 256);
        }));
        assert!(res.is_err());
        assert_eq!(heap.stats().strict_violations, 1);
    }

    #[test]
    fn multithreaded_eight_threads_ten_thousand_allocs_zero_overlaps() {
        const THREADS: usize = 8;
        const ALLOCS_PER_THREAD: usize = 10_000;
        const SLICE_BYTES: usize = 256;
        // Enough room so all 80,000 slices live simultaneously in one lap (20 MiB) to verify
        // every single interval is pairwise disjoint with zero overlaps!
        const CAP_BYTES: usize = THREADS * ALLOCS_PER_THREAD * SLICE_BYTES;

        let base_va = 0x0002_0000_0000u64;
        let heap = CachedConstHeap::new_synthetic(CAP_BYTES, base_va, true);
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);

        for tid in 0..THREADS {
            let heap = heap.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut claimed = Vec::with_capacity(ALLOCS_PER_THREAD);
                barrier.wait();
                for seq in 0..ALLOCS_PER_THREAD {
                    let (sz, align) = if (seq & 1) == 0 {
                        (256usize, 256usize)
                    } else {
                        (64usize, 16usize)
                    };
                    let slice = heap
                        .alloc_const_slice(sz, align)
                        .expect("sufficient capacity for 80,000 allocs");
                    assert_eq!(slice.gpu_va % (align as u64), 0);
                    // Stamp unique payload to prove no two threads alias memory.
                    let stamp = ((tid as u64) << 32) | (seq as u64);
                    // SAFETY: Exclusive slice ownership guaranteed by atomic bump.
                    unsafe {
                        slice.cpu_ptr.cast::<u64>().write(stamp);
                    }
                    claimed.push((
                        slice.gpu_va,
                        slice.gpu_va + slice.size as u64,
                        slice.cpu_ptr as usize,
                        stamp,
                    ));
                }
                claimed
            }));
        }

        let mut all = Vec::with_capacity(THREADS * ALLOCS_PER_THREAD);
        for h in handles {
            all.extend(h.join().unwrap());
        }
        assert_eq!(all.len(), THREADS * ALLOCS_PER_THREAD);

        // Verify all 80,000 intervals are strictly pairwise disjoint AND uncorrupted.
        all.sort_unstable_by_key(|&(start, _, _, _)| start);
        for w in all.windows(2) {
            assert!(
                w[0].1 <= w[1].0,
                "overlapping const slices detected: [{:#x}..{:#x}) vs [{:#x}..{:#x})",
                w[0].0,
                w[0].1,
                w[1].0,
                w[1].1
            );
        }
        for &(_, _, ptr_usize, expected_stamp) in &all {
            // SAFETY: Backing synthetic buffer lives in `heap` across verification.
            let observed = unsafe { (ptr_usize as *const u64).read() };
            assert_eq!(
                observed, expected_stamp,
                "concurrent const slice memory clobbered"
            );
        }
    }

    #[test]
    fn live_d3d12_write_back_l0_const_heap_maps_writes_reads_and_aligns_256b() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

        // Create an isolated D3D12 device directly so we never mutate `Host::CELL`.
        let mut dev: Option<ID3D12Device> = None;
        // SAFETY: Standard D3D12 device creation probe on default hardware adapter.
        let created = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) };
        let Some(device) = created.ok().and(dev) else {
            eprintln!("live_d3d12_write_back_l0_const_heap: no D3D12 device available; skipping");
            return;
        };

        let heap = CachedConstHeap::create_on_device(&device, 1 << 20, true)
            .expect("CachedConstHeap::create_on_device must succeed on live D3D12 device");
        assert_eq!(
            heap.backend(),
            ConstHeapBackend::WriteBackL0,
            "expected D3D12_HEAP_TYPE_CUSTOM (WRITE_BACK + L0) on live RTX GPU"
        );
        assert_eq!(
            heap.initial_state(),
            D3D12_RESOURCE_STATE_COMMON,
            "WRITE_BACK + L0 custom heap must start in D3D12_RESOURCE_STATE_COMMON for Direct+Compute safety"
        );
        assert_eq!(heap.capacity(), 1 << 20);

        // Verify 256B-aligned CBV allocation, cached CPU write, and byte-exact readback.
        let cbv = heap
            .alloc_const_slice(512, 256)
            .expect("256B CBV slice allocation");
        assert_ne!(cbv.gpu_va, 0);
        assert_eq!(cbv.gpu_va % 256, 0);

        let pattern: Vec<u8> = (0..512).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        // SAFETY: `cbv` owns 512 bytes inside the permanently mapped `WRITE_BACK + L0` buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), cbv.cpu_ptr, pattern.len());
            let readback = std::slice::from_raw_parts(cbv.cpu_ptr, pattern.len());
            assert_eq!(readback, pattern.as_slice());
        }

        // Verify 16B-aligned Raw SRV allocation followed by another 256B-aligned CBV allocation.
        let srv = heap
            .alloc_const_slice(48, 16)
            .expect("16B Raw SRV slice allocation");
        assert_eq!(srv.gpu_va % 16, 0);
        assert_eq!(srv.gpu_va, cbv.gpu_va + 512);

        let cbv2 = heap
            .alloc_const_slice(256, 256)
            .expect("second 256B CBV slice allocation");
        assert_eq!(cbv2.gpu_va % 256, 0);
        assert_eq!(cbv2.gpu_va, cbv.gpu_va + 768);

        // Verify ring seal + multi-queue retirement frees the slice cleanly.
        let ring = MultiQueueRetireRing::new();
        let ticket = FenceTicket::new([1, 0, 0, 0, 0, 0]);
        assert!(heap.seal_epoch(ticket, &ring).is_some());
        assert_eq!(ring.advance_completed(QueueKind::Direct, 1), 1);
        assert_eq!(heap.stats().in_flight_bytes, 0);
    }
}
