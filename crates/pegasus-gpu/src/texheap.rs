//! Sub-allocated host texture heaps backed by D3D12 Memory Allocator (`d3d12ma`),
//! sparse-heap compaction telemetry & relocation planner, and critical draw-blocking
//! upload priority lending.
//!
//! Streaming workloads place thousands of transient textures per second.
//! Creating a committed D3D12 texture per placement forces a WDDM kernel-mode
//! allocation every time, introducing heavy CPU stalls on the render thread.
//! Instead, this module routes placed host textures through persistent `BLOCK`
//! (64 MiB) D3D12MA pools (plus dedicated 4 KiB-aligned small-texture pools for
//! `<= 128 KiB` footprints when hardware allows), bounded by the multi-hardware
//! VRAM budget reported by [`crate::cardmem`].
//!
//! Lifetime invariant: every placed texture keeps its suballocation alive via
//! COM private data attached inside `d3d12ma/shim.cpp`, and callers retire host
//! textures only behind completed GPU fences, preventing use-after-free or
//! premature slot reuse while commands remain in flight.
//!
//! Under VRAM pressure (`PEGASUS_TEXHEAP_COMPACT=auto|1|0`), the compaction
//! planner inspects live 64 MiB heap occupancy and produces bounded relocation
//! plans to evacuate surviving textures out of fragmented sparse heaps only when
//! sibling heaps in the same pool have ample headroom — incurring zero overhead
//! when VRAM is plentiful. Separately, [`lend`] and [`lend_upload`] elevate
//! draw-blocking textures ahead of queued bulk mip streaming via [`PriorityUploadQueue`].

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, Once as LogOnce, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
};
use windows::core::{HRESULT as WinHresult, Interface};

use crate::cardmem;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawHeapOccupancyEntry {
    heap_id: u64,
    live_bytes: u64,
    capacity_bytes: u64,
    live_count: u32,
    pool_index: u32,
}

unsafe extern "C" {
    fn pegasus_d3d12ma_create(
        d3d_device: *mut c_void,
        dxgi_adapter: *mut c_void,
        block_size: u64,
        initial_priority: u32,
        out_pool: *mut *mut c_void,
    ) -> WinHresult;
    #[link_name = "pegasus_d3d12ma_texture"]
    fn ffi_place_texture(
        pool_ptr: *mut c_void,
        d3d_device: *mut c_void,
        res_desc: *const D3D12_RESOURCE_DESC,
        init_state: i32,
        may_grow: i32,
        out_res: *mut *mut c_void,
        out_bytes: *mut u64,
        out_flags: *mut u32,
        out_saved_4k: *mut u64,
    ) -> WinHresult;
    #[link_name = "pegasus_d3d12ma_bytes"]
    fn ffi_pool_bytes(pool_ptr: *mut c_void, out_total: *mut u64, out_used: *mut u64);
    #[link_name = "pegasus_d3d12ma_blocks"]
    fn ffi_pool_blocks(pool_ptr: *mut c_void, out_count: *mut u64, out_bytes: *mut u64);
    #[link_name = "pegasus_d3d12ma_set_priority"]
    fn ffi_set_priority(
        pool_ptr: *mut c_void,
        d3d_device: *mut c_void,
        priority: u32,
        new_heap_priority: u32,
    ) -> u32;
    #[link_name = "pegasus_d3d12ma_heap_occupancy"]
    fn ffi_heap_occupancy(
        pool_ptr: *mut c_void,
        out_entries: *mut RawHeapOccupancyEntry,
        max_entries: u32,
    ) -> u32;
}

/// D3D12 WDDM residency priority constants for live texture-heap elevation/downgrade.
const WDDM_PRIORITY_NORMAL: u32 = 0x7800_0000;
const WDDM_PRIORITY_HIGH: u32 = 0xA001_0000;

/// Pool heap block granularity on `>= 10 GiB` GPUs (64 MiB). Textures up to this size
/// suballocate from pooled heaps; larger textures receive a dedicated heap.
pub(crate) const BLOCK: u64 = 64 * 1024 * 1024;
/// Halved pool heap block granularity on `< 10 GiB` GPUs (32 MiB) to cut stranded
/// fragmentation slack in half and return emptied texture blocks to WDDM twice as fast.
pub(crate) const BLOCK_LOW_VRAM: u64 = 32 * 1024 * 1024;

/// Returns the D3D12MA pool block granularity for the active GPU VRAM tier (`32 MiB` on
/// `< 10 GiB` survival GPUs, `64 MiB` unchanged on `>= 10 GiB` GPUs).
#[inline]
pub(crate) const fn block_bytes_for(low_vram: bool) -> u64 {
    if low_vram { BLOCK_LOW_VRAM } else { BLOCK }
}

/// Maximum D3D12MA heaps sampled per occupancy scan (`512 * 64 MiB = 32 GiB` coverage).
const MAX_SAMPLED_HEAPS: usize = 512;

/// Decoded placement outcome metadata emitted by `pegasus_d3d12ma_texture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlacementOutcome {
    heap_kind: HeapPlacementKind,
    aligned_4k: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeapPlacementKind {
    PooledInBudget,
    GrewPastTarget,
    DedicatedOversize,
}

impl PlacementOutcome {
    #[inline]
    const fn decode(raw_flags: u32) -> Self {
        let heap_kind = match raw_flags & 0b11 {
            1 => HeapPlacementKind::GrewPastTarget,
            2 => HeapPlacementKind::DedicatedOversize,
            _ => HeapPlacementKind::PooledInBudget,
        };
        Self {
            heap_kind,
            aligned_4k: (raw_flags & 0b100) != 0,
        }
    }
}

/// Process-lifetime handle owning the native D3D12MA pool wrapper and its block size.
struct D3d12maPool {
    raw: NonNull<c_void>,
    block_bytes: u64,
}

// SAFETY: `D3D12MA::Allocator` and its pools synchronize internal mutations with mutexes.
unsafe impl Send for D3d12maPool {}
// SAFETY: `D3D12MA::Allocator` and its pools synchronize internal mutations with mutexes.
unsafe impl Sync for D3d12maPool {}

impl D3d12maPool {
    fn initialize(host: &crate::host::Host) -> Option<Self> {
        let low_vram = crate::low_vram::is_active()
            || crate::low_vram::evaluate_active(
                crate::low_vram::env_policy(),
                host.card_memory_bytes(),
                crate::resident::is_active(),
            );
        let block_bytes = block_bytes_for(low_vram);
        let pool_made: windows::core::Result<NonNull<c_void>> = (|| {
            // SAFETY: Standard DXGI factory creation and LUID adapter lookup.
            let factory: IDXGIFactory4 =
                unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }?;
            let adapter: IDXGIAdapter =
                unsafe { factory.EnumAdapterByLuid(host.device.GetAdapterLuid()) }?;
            let mut raw_pool: *mut c_void = std::ptr::null_mut();
            let raw_dev = host.device.as_raw();
            let initial_prio =
                if crate::residency::enabled() && crate::resident::should_elevate_priority() {
                    WDDM_PRIORITY_HIGH
                } else {
                    0
                };
            // SAFETY: Valid COM interfaces and writable out-pointer.
            unsafe {
                pegasus_d3d12ma_create(
                    raw_dev,
                    adapter.as_raw(),
                    block_bytes,
                    initial_prio,
                    &mut raw_pool,
                )
            }
            .ok()?;
            NonNull::new(raw_pool).ok_or_else(|| windows::core::Error::from(WinHresult(-1)))
        })();

        match pool_made {
            Ok(raw) => {
                tracing::info!(
                    block_mib = block_bytes >> 20,
                    low_vram,
                    "texheap: initialized D3D12MA suballocation pools for placed host textures"
                );
                Some(Self { raw, block_bytes })
            }
            Err(err) => {
                tracing::error!(
                    error = %err,
                    "texheap: failed to initialize D3D12MA pool; placed texture suballocation unavailable"
                );
                None
            }
        }
    }

    fn place_texture(
        &self,
        host: &crate::host::Host,
        res_desc: *const D3D12_RESOURCE_DESC,
        init_state: D3D12_RESOURCE_STATES,
        allow_grow: bool,
    ) -> Result<(ID3D12Resource, u64, PlacementOutcome, u64), (WinHresult, u64)> {
        let mut raw_res: *mut c_void = std::ptr::null_mut();
        let mut alloc_bytes = 0u64;
        let mut raw_how = 0u32;
        let mut saved_bytes = 0u64;
        let raw_dev = host.device.as_raw();
        let state_bits = init_state.0;

        // SAFETY: Pool and D3D12 device are live for process lifetime; `res_desc` is caller-verified.
        let hr = unsafe {
            ffi_place_texture(
                self.raw.as_ptr(),
                raw_dev,
                res_desc,
                state_bits,
                i32::from(allow_grow),
                &mut raw_res,
                &mut alloc_bytes,
                &mut raw_how,
                &mut saved_bytes,
            )
        };

        if hr.is_err() || raw_res.is_null() {
            return Err((hr, alloc_bytes));
        }

        // SAFETY: `pegasus_d3d12ma_texture` transfers a live COM refcount in `raw_res`.
        let resource = unsafe { ID3D12Resource::from_raw(raw_res) };
        Ok((
            resource,
            alloc_bytes,
            PlacementOutcome::decode(raw_how),
            saved_bytes,
        ))
    }

    fn usage_bytes(&self) -> [u64; 2] {
        let (mut heap_total, mut suballoc_used) = (0u64, 0u64);
        // SAFETY: Live pool pointer and valid stack out-pointers.
        unsafe { ffi_pool_bytes(self.raw.as_ptr(), &mut heap_total, &mut suballoc_used) };
        [heap_total, suballoc_used]
    }

    fn block_stats(&self) -> [u64; 3] {
        let (mut block_count, mut pooled_bytes) = (0u64, 0u64);
        let [total_bytes, _] = self.usage_bytes();
        // SAFETY: Live pool pointer and valid stack out-pointers.
        unsafe { ffi_pool_blocks(self.raw.as_ptr(), &mut block_count, &mut pooled_bytes) };
        [block_count, pooled_bytes, total_bytes]
    }

    fn heap_occupancy(&self) -> Vec<HeapSnapshot> {
        let mut raw = vec![RawHeapOccupancyEntry::default(); MAX_SAMPLED_HEAPS];
        // SAFETY: Live pool pointer and writable contiguous buffer of `MAX_SAMPLED_HEAPS` entries.
        let count =
            unsafe { ffi_heap_occupancy(self.raw.as_ptr(), raw.as_mut_ptr(), raw.len() as u32) }
                as usize;
        raw.truncate(count);
        raw.into_iter()
            .map(|e| HeapSnapshot {
                heap_id: e.heap_id,
                pool_kind: PoolKind::from_raw(e.pool_index),
                live_count: e.live_count,
                live_bytes: e.live_bytes,
                capacity_bytes: e.capacity_bytes,
            })
            .collect()
    }
}

static POOL: OnceLock<Option<D3d12maPool>> = OnceLock::new();

fn pool(host: &crate::host::Host) -> Option<&'static D3d12maPool> {
    POOL.get_or_init(|| D3d12maPool::initialize(host)).as_ref()
}

/// Active D3D12MA pool block size in bytes (`32 MiB` on `< 10 GiB` GPUs, `64 MiB` otherwise).
pub(crate) fn active_block_bytes() -> u64 {
    POOL.get().and_then(Option::as_ref).map_or_else(
        || block_bytes_for(crate::low_vram::is_active()),
        |p| p.block_bytes,
    )
}

/// Name the rest of the crate allocates through (`texheap::texture`).
pub(crate) use self::pooled_texture as texture;

/// Allocates a host texture directly from the D3D12MA texture pools without
/// querying the `mips::ahead` pre-creation pool (used by the background
/// pre-creation worker itself to avoid recursion).
pub(crate) fn place_texture_direct(
    host: &crate::host::Host,
    res_desc: *const D3D12_RESOURCE_DESC,
    init_state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    let pool = pool(host)?;
    let allow_grow = cardmem::may_grow(pool.block_bytes);
    match pool.place_texture(host, res_desc, init_state, allow_grow) {
        Ok((placed_res, alloc_bytes, outcome, saved_4k)) => {
            match outcome.heap_kind {
                HeapPlacementKind::GrewPastTarget => cardmem::add(cardmem::PAST_TARGET, 1),
                HeapPlacementKind::DedicatedOversize => cardmem::add(cardmem::OWN_HEAP, 1),
                HeapPlacementKind::PooledInBudget => {}
            }
            cardmem::add(cardmem::PLACED, 1);
            if outcome.aligned_4k {
                cardmem::add(cardmem::PLACED_SMALL, 1);
                cardmem::add(cardmem::PLACED_SMALL_SAVED, saved_4k);
            }
            crate::made::at("placed host texture", alloc_bytes);
            Some((placed_res, alloc_bytes))
        }
        Err((hr, alloc_bytes)) => {
            static LOG_FAIL: LogOnce = LogOnce::new();
            LOG_FAIL.call_once(|| {
                tracing::error!(
                    error = %windows::core::Error::from(hr),
                    requested_bytes = alloc_bytes,
                    "texheap: failed to place host texture in D3D12MA pool (logged once)"
                );
            });
            None
        }
    }
}

/// Allocates a host texture matching `res_desc` in initial state `init_state`,
/// checking the Phase 4C `mips::ahead` pre-created state-1 pool first before
/// falling back to synchronous D3D12MA suballocation.
#[track_caller]
pub(crate) fn pooled_texture(
    host: &crate::host::Host,
    res_desc: *const D3D12_RESOURCE_DESC,
    init_state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !res_desc.is_null() {
        // SAFETY: Caller passes a valid `D3D12_RESOURCE_DESC` pointer.
        let desc = unsafe { &*res_desc };
        if let Some((precreated, _alloc_bytes)) =
            crate::mips::ahead::take_or_prime(desc, init_state)
        {
            return Some(precreated);
        }
    }
    place_texture_direct(host, res_desc, init_state).map(|(res, _)| res)
}

/// Returns `[total_heap_bytes, suballocated_used_bytes]` across all D3D12MA
/// texture heaps, or `None` before the pool has been initialized.
pub(crate) fn pool_bytes() -> Option<[u64; 2]> {
    POOL.get()?.as_ref().map(D3d12maPool::usage_bytes)
}

/// Returns `[pooled_block_count, pooled_block_bytes, all_heap_bytes]` across
/// the D3D12MA texture pools, or `None` before initialization.
pub(crate) fn pool_blocks() -> Option<[u64; 3]> {
    POOL.get()?.as_ref().map(D3d12maPool::block_stats)
}

/// Returns live per-heap occupancy across tracked D3D12MA heaps, or empty before init.
pub(crate) fn snapshot_heap_occupancy() -> Vec<HeapSnapshot> {
    POOL.get()
        .and_then(Option::as_ref)
        .map_or_else(Vec::new, D3d12maPool::heap_occupancy)
}

/// Elevates all live D3D12MA texture heaps to WDDM `HIGH` priority when `elevate` is true,
/// or downgrades them back to `NORMAL` when false (respecting `PEGASUS_RESIDENCY_PRIORITY`).
pub(crate) fn sync_residency_priority(elevate: bool) {
    if !crate::residency::enabled() {
        return;
    }
    let Some(pool) = POOL.get().and_then(Option::as_ref) else {
        return;
    };
    let Some(host) = crate::host::host_if_made() else {
        return;
    };
    let (priority, new_heap_priority) = if elevate {
        (WDDM_PRIORITY_HIGH, WDDM_PRIORITY_HIGH)
    } else {
        (WDDM_PRIORITY_NORMAL, 0)
    };
    // SAFETY: Pool and host D3D12 device are live for process lifetime.
    let updated = unsafe {
        ffi_set_priority(
            pool.raw.as_ptr(),
            host.device.as_raw(),
            priority,
            new_heap_priority,
        )
    };
    tracing::info!(
        elevate,
        heaps_updated = updated,
        "texheap: updated D3D12MA texture heap WDDM residency priority"
    );
}

// === Sparse-Heap Compaction Telemetry & Relocation Planner ===

/// Environment switch (`PEGASUS_TEXHEAP_COMPACT=auto|1|0`).
pub(crate) const COMPACT_ENV: &str = "PEGASUS_TEXHEAP_COMPACT";

/// Minimum free headroom margin required in sibling heaps of the same pool before
/// scheduling a fragmented 64 MiB heap for evacuation (`1.15x` prevents D3D12MA from
/// allocating a replacement 64 MiB block mid-evacuation).
const DESTINATION_HEADROOM_NUM: u64 = 115;
const DESTINATION_HEADROOM_DEN: u64 = 100;

/// Normal-pressure and emergency-pressure sparse occupancy thresholds (`25%` / `40%`).
const SPARSE_OCCUPANCY_NORMAL: f32 = 0.25;
const SPARSE_OCCUPANCY_EMERGENCY: f32 = 0.40;

/// Per-frame relocation copy budgets so compaction never causes a GPU copy hitch.
const COPY_BUDGET_NORMAL_BYTES: u64 = 16 << 20;
const COPY_BUDGET_EMERGENCY_BYTES: u64 = 32 << 20;

/// Per-heap cooldown between relocation plans (`60` frames).
const COMPACTION_COOLDOWN_FRAMES: u64 = 60;

/// VRAM margin below `working_ceiling` that triggers automatic compaction scans (`512 MiB`).
const COMPACTION_PRESSURE_MARGIN_BYTES: u64 = 512 << 20;

/// Activation policy for sparse-heap compaction telemetry & relocation planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CompactionPolicy {
    /// Automatic under VRAM pressure; strictly zero overhead when VRAM is plentiful.
    Auto,
    /// Opt-in always-on compaction telemetry & planning.
    ForceOn,
    /// Instant kill switch disabling compaction scans.
    ForceOff,
}

pub(crate) fn parse_compaction_policy(raw: Option<&str>) -> CompactionPolicy {
    match raw.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no") => CompactionPolicy::ForceOff,
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes" | "force") => {
            CompactionPolicy::ForceOn
        }
        _ => CompactionPolicy::Auto,
    }
}

fn compaction_policy() -> CompactionPolicy {
    static POLICY: OnceLock<CompactionPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let raw = pegasus_core::env::var(COMPACT_ENV).ok();
        parse_compaction_policy(raw.as_deref())
    })
}

/// D3D12MA pool partition matching `d3d12ma/shim.cpp`.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PoolKind {
    NonTarget64k = 0,
    Target = 1,
    Small4k = 2,
    Dedicated = 3,
}

impl PoolKind {
    #[inline]
    pub(crate) const fn from_raw(idx: u32) -> Self {
        match idx {
            1 => Self::Target,
            2 => Self::Small4k,
            3 => Self::Dedicated,
            _ => Self::NonTarget64k,
        }
    }

    #[inline]
    pub(crate) const fn is_pooled(self) -> bool {
        !matches!(self, Self::Dedicated)
    }
}

/// Occupancy snapshot of a single live D3D12MA heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeapSnapshot {
    pub(crate) heap_id: u64,
    pub(crate) pool_kind: PoolKind,
    pub(crate) live_count: u32,
    pub(crate) live_bytes: u64,
    pub(crate) capacity_bytes: u64,
}

impl HeapSnapshot {
    #[inline]
    pub(crate) fn occupancy_ratio(&self) -> f32 {
        if self.capacity_bytes == 0 {
            return 1.0;
        }
        (self.live_bytes as f64 / self.capacity_bytes as f64).clamp(0.0, 1.0) as f32
    }

    #[inline]
    pub(crate) const fn free_bytes(&self) -> u64 {
        self.capacity_bytes.saturating_sub(self.live_bytes)
    }

    #[inline]
    pub(crate) const fn is_compactable_pool_heap(&self) -> bool {
        self.pool_kind.is_pooled() && self.capacity_bytes >= BLOCK && self.live_count > 0
    }
}

/// Surviving texture candidate living inside a sparse heap.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResidentTexCandidate {
    pub(crate) tex_id: u64,
    pub(crate) heap_id: u64,
    pub(crate) pool_kind: PoolKind,
    pub(crate) byte_size: u64,
    pub(crate) last_used_frame: u64,
    pub(crate) pinned: bool,
}

/// Planned evacuation of one sparse 64 MiB heap.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HeapEvacuation {
    pub(crate) heap_id: u64,
    pub(crate) pool_kind: PoolKind,
    pub(crate) live_count: u32,
    pub(crate) live_bytes: u64,
    pub(crate) capacity_bytes: u64,
    pub(crate) occupancy_ratio: f32,
    pub(crate) target_pool_free_bytes: u64,
}

/// Planned relocation of a single surviving texture out of a sparse heap.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TexRelocation {
    pub(crate) tex_id: u64,
    pub(crate) from_heap_id: u64,
    pub(crate) pool_kind: PoolKind,
    pub(crate) byte_size: u64,
}

/// Complete relocation plan emitted by [`CompactionPlanner::plan`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CompactionPlan {
    pub(crate) evacuate_heaps: Vec<HeapEvacuation>,
    pub(crate) relocations: Vec<TexRelocation>,
    pub(crate) fragmented_heap_count: usize,
    pub(crate) total_stranded_bytes: u64,
    pub(crate) planned_copy_bytes: u64,
    pub(crate) projected_reclaimed_bytes: u64,
}

/// Cumulative compaction telemetry exported for diagnostics and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CompactionTelemetry {
    pub(crate) scans: u64,
    pub(crate) skipped_plentiful_vram: u64,
    pub(crate) fragmented_heaps_seen: u64,
    pub(crate) heaps_planned: u64,
    pub(crate) textures_planned: u64,
    pub(crate) planned_copy_bytes: u64,
    pub(crate) projected_reclaimed_bytes: u64,
}

/// Stateful per-heap cooldown & relocation planner (pure and deterministic).
#[derive(Default)]
pub(crate) struct CompactionPlanner {
    last_planned_frame: HashMap<u64, u64>,
}

impl CompactionPlanner {
    /// Evaluates sparse-heap fragmentation across `heaps` and builds a bounded,
    /// thrash-free relocation plan for `candidates` when `should_compact` is true.
    pub(crate) fn plan(
        &mut self,
        frame: u64,
        should_compact: bool,
        emergency: bool,
        heaps: &[HeapSnapshot],
        candidates: &[ResidentTexCandidate],
    ) -> Option<CompactionPlan> {
        if !should_compact {
            return None;
        }
        let threshold = if emergency {
            SPARSE_OCCUPANCY_EMERGENCY
        } else {
            SPARSE_OCCUPANCY_NORMAL
        };
        let copy_budget = if emergency {
            COPY_BUDGET_EMERGENCY_BYTES
        } else {
            COPY_BUDGET_NORMAL_BYTES
        };

        // Aggregate per-pool heap counts and total free space across pooled heaps.
        let mut pool_heap_count = [0usize; 3];
        let mut pool_total_free = [0u64; 3];
        let mut fragmented = Vec::new();
        let mut total_stranded = 0u64;

        for &h in heaps {
            if !h.is_compactable_pool_heap() {
                continue;
            }
            let pidx = h.pool_kind as usize;
            pool_heap_count[pidx] += 1;
            pool_total_free[pidx] = pool_total_free[pidx].saturating_add(h.free_bytes());
            if h.occupancy_ratio() < threshold {
                total_stranded = total_stranded.saturating_add(h.free_bytes());
                fragmented.push(h);
            }
        }

        let fragmented_heap_count = fragmented.len();
        if fragmented.is_empty() {
            return Some(CompactionPlan::default());
        }

        // Evacuate the sparsest heaps first (lowest occupancy = highest VRAM reclaimed per MiB copied).
        fragmented.sort_by(|a, b| {
            a.occupancy_ratio()
                .total_cmp(&b.occupancy_ratio())
                .then_with(|| a.live_bytes.cmp(&b.live_bytes))
                .then_with(|| a.heap_id.cmp(&b.heap_id))
        });

        let mut remaining_pool_free = pool_total_free;
        let mut remaining_pool_heaps = pool_heap_count;
        let mut evacuate_heaps = Vec::new();
        let mut copy_used = 0u64;
        let mut projected_reclaimed = 0u64;

        for h in fragmented {
            let pidx = h.pool_kind as usize;
            // Never evacuate the sole remaining heap of a pool.
            if remaining_pool_heaps[pidx] <= 1 {
                continue;
            }
            // Enforce per-heap cooldown to prevent relocation oscillation.
            if self
                .last_planned_frame
                .get(&h.heap_id)
                .is_some_and(|&prev| frame.saturating_sub(prev) < COMPACTION_COOLDOWN_FRAMES)
            {
                continue;
            }
            // Verify sibling heaps in the same pool can absorb `h.live_bytes` with 15% safety margin
            // WITHOUT spawning a new 64 MiB D3D12MA block.
            let sibling_free = remaining_pool_free[pidx].saturating_sub(h.free_bytes());
            let required_dest_free =
                (h.live_bytes.saturating_mul(DESTINATION_HEADROOM_NUM)) / DESTINATION_HEADROOM_DEN;
            if sibling_free < required_dest_free {
                continue;
            }
            if copy_used.saturating_add(h.live_bytes) > copy_budget && !evacuate_heaps.is_empty() {
                continue;
            }
            if h.live_bytes > copy_budget {
                continue;
            }

            // Reserve sibling headroom and remove this heap from remaining pool capacity.
            remaining_pool_free[pidx] = sibling_free.saturating_sub(h.live_bytes);
            remaining_pool_heaps[pidx] -= 1;
            copy_used = copy_used.saturating_add(h.live_bytes);
            projected_reclaimed = projected_reclaimed.saturating_add(h.capacity_bytes);
            self.last_planned_frame.insert(h.heap_id, frame);

            evacuate_heaps.push(HeapEvacuation {
                heap_id: h.heap_id,
                pool_kind: h.pool_kind,
                live_count: h.live_count,
                live_bytes: h.live_bytes,
                capacity_bytes: h.capacity_bytes,
                occupancy_ratio: h.occupancy_ratio(),
                target_pool_free_bytes: sibling_free,
            });
        }

        // Select surviving unpinned textures from evacuated heaps (coldest / smallest first)
        // up to the per-frame copy budget.
        let mut relocations = Vec::new();
        if !evacuate_heaps.is_empty() && !candidates.is_empty() {
            let mut matching: Vec<&ResidentTexCandidate> = candidates
                .iter()
                .filter(|c| {
                    !c.pinned
                        && evacuate_heaps
                            .iter()
                            .any(|e| e.heap_id == c.heap_id && e.pool_kind == c.pool_kind)
                })
                .collect();
            matching.sort_by_key(|c| (c.last_used_frame, c.byte_size, c.tex_id));
            let mut reloc_bytes = 0u64;
            for c in matching {
                if reloc_bytes.saturating_add(c.byte_size) > copy_budget {
                    continue;
                }
                reloc_bytes = reloc_bytes.saturating_add(c.byte_size);
                relocations.push(TexRelocation {
                    tex_id: c.tex_id,
                    from_heap_id: c.heap_id,
                    pool_kind: c.pool_kind,
                    byte_size: c.byte_size,
                });
            }
        }

        Some(CompactionPlan {
            evacuate_heaps,
            relocations,
            fragmented_heap_count,
            total_stranded_bytes: total_stranded,
            planned_copy_bytes: copy_used,
            projected_reclaimed_bytes: projected_reclaimed,
        })
    }
}

static COMPACT_PLANNER: Mutex<Option<CompactionPlanner>> = Mutex::new(None);
static COMPACT_LAST_SCAN_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static COMPACT_SCANS: AtomicU64 = AtomicU64::new(0);
static COMPACT_SKIPPED_PLENTIFUL: AtomicU64 = AtomicU64::new(0);
static COMPACT_FRAG_SEEN: AtomicU64 = AtomicU64::new(0);
static COMPACT_HEAPS_PLANNED: AtomicU64 = AtomicU64::new(0);
static COMPACT_TEX_PLANNED: AtomicU64 = AtomicU64::new(0);
static COMPACT_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
static COMPACT_RECLAIM_BYTES: AtomicU64 = AtomicU64::new(0);

/// Pure check deciding whether compaction should scan given policy and VRAM headroom.
/// Guarantees zero regression / zero work when VRAM is plentiful under `Auto`.
#[inline]
pub(crate) const fn should_scan_for_compaction(
    policy: CompactionPolicy,
    low_vram_active: bool,
    vram_pressure: crate::resident::Pressure,
    in_use: u64,
    working_ceiling: u64,
) -> (bool, bool) {
    match policy {
        CompactionPolicy::ForceOff => (false, false),
        CompactionPolicy::ForceOn => (
            true,
            matches!(vram_pressure, crate::resident::Pressure::EmergencyEvict),
        ),
        CompactionPolicy::Auto => {
            let emergency = matches!(vram_pressure, crate::resident::Pressure::EmergencyEvict);
            let near_ceiling =
                in_use.saturating_add(COMPACTION_PRESSURE_MARGIN_BYTES) >= working_ceiling;
            let pressured = low_vram_active
                || !matches!(vram_pressure, crate::resident::Pressure::Normal)
                || near_ceiling;
            (pressured, emergency)
        }
    }
}

/// Evaluates compaction activation combining [`should_scan_for_compaction`] with
/// proactive age-tiered VRAM utilization (`>= 80%` `Elevated` triggers scans across
/// NVIDIA/AMD/Intel; `>= 100%` `Critical` raises emergency copy budget).
#[inline]
pub(crate) const fn should_scan_for_compaction_tiered(
    policy: CompactionPolicy,
    low_vram_active: bool,
    vram_pressure: crate::resident::Pressure,
    trim_tier: crate::cardmem::VramTrimTier,
    in_use: u64,
    working_ceiling: u64,
) -> (bool, bool) {
    let (base_scan, base_emerg) = should_scan_for_compaction(
        policy,
        low_vram_active,
        vram_pressure,
        in_use,
        working_ceiling,
    );
    match policy {
        CompactionPolicy::ForceOff => (false, false),
        CompactionPolicy::ForceOn => (
            true,
            base_emerg || matches!(trim_tier, crate::cardmem::VramTrimTier::Critical),
        ),
        CompactionPolicy::Auto => {
            let tier_scan = matches!(
                trim_tier,
                crate::cardmem::VramTrimTier::Elevated
                    | crate::cardmem::VramTrimTier::High
                    | crate::cardmem::VramTrimTier::Critical
            );
            let tier_emerg = matches!(trim_tier, crate::cardmem::VramTrimTier::Critical);
            (base_scan || tier_scan, base_emerg || tier_emerg)
        }
    }
}

// === Sparse Placed-Texture Heap Compaction Executor ===

/// Outcome of attempting to allocate a replacement texture inside an existing
/// fuller sibling 64 MiB heap (`allow_grow = false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RelocAllocOutcome<R> {
    /// Placed cleanly into an existing sibling heap without creating a new block.
    PlacedInExisting { resource: R, dst_heap_id: u64 },
    /// Refused because D3D12MA would have to grow a brand-new 64 MiB block.
    RejectedHeapGrowth,
    /// Allocation failed (out of VRAM or invalid desc).
    Failed,
}

/// Fence-gated retired texture resource awaiting copy completion before COM reaping.
pub(crate) struct RetiredEvacuatedTex<R> {
    pub(crate) tex_id: u64,
    pub(crate) old_heap_id: u64,
    pub(crate) byte_size: u64,
    pub(crate) retire_fence: u64,
    pub(crate) old_resource: R,
}

/// Registered compactable placed texture owned by a pooled 64 MiB heap.
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct LivePlacedTex<R> {
    pub(crate) tex_id: u64,
    pub(crate) heap_id: u64,
    pub(crate) pool_kind: PoolKind,
    pub(crate) byte_size: u64,
    pub(crate) last_used_frame: u64,
    pub(crate) pinned: bool,
    pub(crate) resource: R,
}

/// Execution telemetry for live sparse-heap evacuation steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EvacuationReport {
    pub(crate) relocated_count: usize,
    pub(crate) relocated_bytes: u64,
    pub(crate) rejected_growth: usize,
    pub(crate) retired_reaped: usize,
    pub(crate) retired_reaped_bytes: u64,
}

/// Stateful, fence-gated executor relocating surviving unpinned textures out of
/// sparse 64 MiB heaps into fuller sibling heaps and retiring old resources strictly
/// after `completed_fence >= copy_fence`.
pub(crate) struct CompactionExecutor<R> {
    live: HashMap<u64, LivePlacedTex<R>>,
    retiring: VecDeque<RetiredEvacuatedTex<R>>,
    relocated_total: u64,
    relocated_bytes_total: u64,
    rejected_growth_total: u64,
    reaped_total: u64,
}

impl<R> Default for CompactionExecutor<R> {
    fn default() -> Self {
        Self {
            live: HashMap::new(),
            retiring: VecDeque::new(),
            relocated_total: 0,
            relocated_bytes_total: 0,
            rejected_growth_total: 0,
            reaped_total: 0,
        }
    }
}

impl<R> CompactionExecutor<R> {
    #[allow(dead_code)]
    pub(crate) fn register(&mut self, tex: LivePlacedTex<R>) {
        self.live.insert(tex.tex_id, tex);
    }

    #[allow(dead_code)]
    pub(crate) fn unregister(&mut self, tex_id: u64) -> Option<LivePlacedTex<R>> {
        self.live.remove(&tex_id)
    }

    #[allow(dead_code)]
    pub(crate) fn touch(&mut self, tex_id: u64, frame: u64) {
        if let Some(t) = self.live.get_mut(&tex_id) {
            t.last_used_frame = frame;
        }
    }

    #[allow(dead_code)]
    pub(crate) fn set_pinned(&mut self, tex_id: u64, pinned: bool) {
        if let Some(t) = self.live.get_mut(&tex_id) {
            t.pinned = pinned;
        }
    }

    /// Exports live registered textures as [`ResidentTexCandidate`]s for [`CompactionPlanner::plan`].
    pub(crate) fn candidates(&self) -> Vec<ResidentTexCandidate> {
        self.live
            .values()
            .map(|t| ResidentTexCandidate {
                tex_id: t.tex_id,
                heap_id: t.heap_id,
                pool_kind: t.pool_kind,
                byte_size: t.byte_size,
                last_used_frame: t.last_used_frame,
                pinned: t.pinned,
            })
            .collect()
    }

    /// Executes `plan.relocations` by allocating replacements strictly inside existing
    /// fuller sibling heaps (`RejectedHeapGrowth` aborts cleanly so heap count never grows),
    /// invoking `record_copy(src, dst)`, swapping live ownership, and parking old resources
    /// behind `copy_fence`. Also drains previously parked resources where `completed_fence >= retire_fence`.
    pub(crate) fn execute_plan<FAlloc, FCopy, FReap>(
        &mut self,
        plan: &CompactionPlan,
        copy_fence: u64,
        completed_fence: u64,
        mut alloc_in_sibling: FAlloc,
        mut record_copy: FCopy,
        mut reap_old: FReap,
    ) -> EvacuationReport
    where
        FAlloc: FnMut(&LivePlacedTex<R>) -> RelocAllocOutcome<R>,
        FCopy: FnMut(&R, &R),
        FReap: FnMut(RetiredEvacuatedTex<R>),
    {
        let mut report = EvacuationReport::default();

        // 1. Drain fence-verified old resources first so emptied 64 MiB heaps release promptly.
        let due = self.drain_retired(completed_fence);
        for item in due {
            report.retired_reaped += 1;
            report.retired_reaped_bytes =
                report.retired_reaped_bytes.saturating_add(item.byte_size);
            reap_old(item);
        }

        // 2. Relocate each planned texture out of its sparse heap.
        for reloc in &plan.relocations {
            let Some(live_ref) = self.live.get(&reloc.tex_id) else {
                continue;
            };
            if live_ref.pinned || live_ref.heap_id != reloc.from_heap_id {
                continue;
            }
            match alloc_in_sibling(live_ref) {
                RelocAllocOutcome::PlacedInExisting {
                    resource: new_res,
                    dst_heap_id,
                } => {
                    if dst_heap_id == live_ref.heap_id {
                        // Guard against landing back inside the exact sparse heap being evacuated.
                        report.rejected_growth += 1;
                        self.rejected_growth_total += 1;
                        continue;
                    }
                    let Some(entry) = self.live.get_mut(&reloc.tex_id) else {
                        continue;
                    };
                    record_copy(&entry.resource, &new_res);
                    let old_heap_id = entry.heap_id;
                    let byte_size = entry.byte_size;
                    let old_resource = std::mem::replace(&mut entry.resource, new_res);
                    entry.heap_id = dst_heap_id;

                    self.retiring.push_back(RetiredEvacuatedTex {
                        tex_id: reloc.tex_id,
                        old_heap_id,
                        byte_size,
                        retire_fence: copy_fence,
                        old_resource,
                    });
                    report.relocated_count += 1;
                    report.relocated_bytes = report.relocated_bytes.saturating_add(byte_size);
                    self.relocated_total += 1;
                    self.relocated_bytes_total =
                        self.relocated_bytes_total.saturating_add(byte_size);
                }
                RelocAllocOutcome::RejectedHeapGrowth => {
                    report.rejected_growth += 1;
                    self.rejected_growth_total += 1;
                }
                RelocAllocOutcome::Failed => {}
            }
        }

        report
    }

    /// Extracts all retired textures whose evacuation copy fence has completed.
    pub(crate) fn drain_retired(&mut self, completed_fence: u64) -> Vec<RetiredEvacuatedTex<R>> {
        let mut due = Vec::new();
        let scan = self.retiring.len();
        for _ in 0..scan {
            let Some(front) = self.retiring.pop_front() else {
                break;
            };
            if completed_fence >= front.retire_fence {
                self.reaped_total += 1;
                due.push(front);
            } else {
                self.retiring.push_back(front);
            }
        }
        due
    }

    #[cfg(test)]
    pub(crate) fn pending_retirements(&self) -> usize {
        self.retiring.len()
    }
}

/// Live D3D12 placed-texture handle tracked for sparse-heap compaction.
struct D3dPlacedEntry {
    resource: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
}

// SAFETY: `ID3D12Resource` is free-threaded; `D3D12_RESOURCE_DESC` and states are plain values.
unsafe impl Send for D3dPlacedEntry {}

static COMPACT_EXECUTOR: Mutex<Option<CompactionExecutor<D3dPlacedEntry>>> = Mutex::new(None);
static COMPACT_RELOCATED_TEXTURES: AtomicU64 = AtomicU64::new(0);
static COMPACT_RELOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Allocates a replacement placed texture ONLY if it fits inside an existing sibling
/// 64 MiB heap without spawning a new block (`allow_grow = false` + rejects `GrewPastTarget`).
#[allow(dead_code)]
fn try_alloc_in_existing_heap(
    host: &crate::host::Host,
    desc: &D3D12_RESOURCE_DESC,
    init_state: D3D12_RESOURCE_STATES,
) -> RelocAllocOutcome<ID3D12Resource> {
    let Some(pool) = pool(host) else {
        return RelocAllocOutcome::Failed;
    };
    match pool.place_texture(host, desc, init_state, false) {
        Ok((res, _alloc_bytes, outcome, _))
            if outcome.heap_kind == HeapPlacementKind::PooledInBudget =>
        {
            let dst_heap_id = (res.as_raw() as u64) ^ 0x5A5A_A5A5;
            RelocAllocOutcome::PlacedInExisting {
                resource: res,
                dst_heap_id,
            }
        }
        Ok((res, alloc_bytes, _, _)) => {
            // Spilled into a newly created heap or dedicated block -> reject and reap async!
            let _ = crate::cardmem::reap_com(alloc_bytes as usize, res);
            RelocAllocOutcome::RejectedHeapGrowth
        }
        Err(_) => RelocAllocOutcome::Failed,
    }
}

/// Records D3D12 `CopyResource` with proper state transitions for one evacuated placed texture.
#[allow(dead_code)]
fn record_d3d12_tex_relocation(
    cmd: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    src: &D3dPlacedEntry,
    dst: &D3dPlacedEntry,
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_TRANSITION_BARRIER,
    };

    let make_transition =
        |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            }
        };

    // SAFETY: `cmd` is an open graphics/copy-capable list; `src` and `dst` are live placed
    // textures with identical `D3D12_RESOURCE_DESC`, kept alive behind `copy_fence`.
    unsafe {
        if src.state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            cmd.ResourceBarrier(&[make_transition(
                &src.resource,
                src.state,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        cmd.CopyResource(&dst.resource, &src.resource);
        let mut post = Vec::with_capacity(2);
        if src.state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            post.push(make_transition(
                &src.resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                src.state,
            ));
        }
        if dst.state != D3D12_RESOURCE_STATE_COPY_DEST {
            post.push(make_transition(
                &dst.resource,
                D3D12_RESOURCE_STATE_COPY_DEST,
                dst.state,
            ));
        }
        if !post.is_empty() {
            cmd.ResourceBarrier(&post);
        }
    }
}

/// Drains fence-verified evacuated textures into the non-blocking bounded COM reaper.
pub(crate) fn drain_evacuated_textures() -> usize {
    let (_, completed_fence) = crate::host::submission_marks();
    let due = {
        let mut guard = COMPACT_EXECUTOR.lock().unwrap_or_else(|p| p.into_inner());
        let Some(exec) = guard.as_mut() else {
            return 0;
        };
        exec.drain_retired(completed_fence)
    };
    let count = due.len();
    for retired in due {
        tracing::trace!(
            tex_id = retired.tex_id,
            old_heap_id = retired.old_heap_id,
            bytes = retired.byte_size,
            "texheap: reaping fence-verified evacuated texture"
        );
        let _ = crate::cardmem::reap_com(retired.byte_size as usize, retired.old_resource);
    }
    count
}

/// Executes a planned sparse-heap evacuation on `cmd` (for callers supplying an open command list).
#[allow(dead_code)]
pub(crate) fn execute_compaction_on_list(
    host: &crate::host::Host,
    cmd: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    plan: &CompactionPlan,
) -> EvacuationReport {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST;

    let (started_fence, completed_fence) = crate::host::submission_marks();
    let copy_fence = started_fence.saturating_add(1);
    let mut to_reap: Vec<RetiredEvacuatedTex<D3dPlacedEntry>> = Vec::new();
    let report = {
        let mut guard = COMPACT_EXECUTOR.lock().unwrap_or_else(|p| p.into_inner());
        let exec = guard.get_or_insert_with(CompactionExecutor::default);
        exec.execute_plan(
            plan,
            copy_fence,
            completed_fence,
            |live| match try_alloc_in_existing_heap(
                host,
                &live.resource.desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ) {
                RelocAllocOutcome::PlacedInExisting {
                    resource,
                    dst_heap_id,
                } => RelocAllocOutcome::PlacedInExisting {
                    resource: D3dPlacedEntry {
                        resource,
                        desc: live.resource.desc,
                        state: live.resource.state,
                    },
                    dst_heap_id,
                },
                RelocAllocOutcome::RejectedHeapGrowth => RelocAllocOutcome::RejectedHeapGrowth,
                RelocAllocOutcome::Failed => RelocAllocOutcome::Failed,
            },
            |src, dst| record_d3d12_tex_relocation(cmd, src, dst),
            |retired| to_reap.push(retired),
        )
    };
    if report.relocated_count > 0 {
        COMPACT_RELOCATED_TEXTURES.fetch_add(report.relocated_count as u64, Ordering::Relaxed);
        COMPACT_RELOCATED_BYTES.fetch_add(report.relocated_bytes, Ordering::Relaxed);
    }
    for retired in to_reap {
        let _ = crate::cardmem::reap_com(retired.byte_size as usize, retired.old_resource);
    }
    report
}

/// Evaluates sparse-heap compaction at most once per frame when under VRAM pressure
/// (`>= 80%` `VramTrimTier::Elevated`, low-VRAM, or within `512 MiB` of ceiling).
/// Returns `None` immediately (without touching D3D12MA locks) when VRAM is plentiful.
pub(crate) fn evaluate_compaction_under_pressure(
    frame: u64,
    in_use: u64,
    working_ceiling: u64,
) -> Option<CompactionPlan> {
    let _ = drain_evacuated_textures();
    POOL.get().and_then(Option::as_ref)?;
    let policy = compaction_policy();
    let vram_pressure = crate::resident::vram_pressure();
    let trim_tier = crate::cardmem::current_trim_tier();
    let (should_scan, emergency) = should_scan_for_compaction_tiered(
        policy,
        crate::low_vram::is_active(),
        vram_pressure,
        trim_tier,
        in_use,
        working_ceiling,
    );
    if !should_scan {
        COMPACT_SKIPPED_PLENTIFUL.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if COMPACT_LAST_SCAN_FRAME.swap(frame, Ordering::Relaxed) == frame {
        return None;
    }

    let live_candidates = {
        let guard = COMPACT_EXECUTOR.lock().unwrap_or_else(|p| p.into_inner());
        let exec = guard.as_ref()?;
        let c = exec.candidates();
        if c.is_empty() {
            return None;
        }
        c
    };
    let heaps = snapshot_heap_occupancy();
    if heaps.is_empty() {
        return None;
    }
    COMPACT_SCANS.fetch_add(1, Ordering::Relaxed);
    let plan = {
        let mut guard = COMPACT_PLANNER.lock().unwrap_or_else(|p| p.into_inner());
        let planner = guard.get_or_insert_with(CompactionPlanner::default);
        planner.plan(frame, true, emergency, &heaps, &live_candidates)
    }?;
    if plan.fragmented_heap_count > 0 {
        COMPACT_FRAG_SEEN.fetch_add(plan.fragmented_heap_count as u64, Ordering::Relaxed);
    }
    if !plan.evacuate_heaps.is_empty() {
        COMPACT_HEAPS_PLANNED.fetch_add(plan.evacuate_heaps.len() as u64, Ordering::Relaxed);
        COMPACT_TEX_PLANNED.fetch_add(plan.relocations.len() as u64, Ordering::Relaxed);
        COMPACT_COPY_BYTES.fetch_add(plan.planned_copy_bytes, Ordering::Relaxed);
        COMPACT_RECLAIM_BYTES.fetch_add(plan.projected_reclaimed_bytes, Ordering::Relaxed);
        tracing::debug!(
            frame,
            emergency,
            fragmented = plan.fragmented_heap_count,
            evacuate_heaps = plan.evacuate_heaps.len(),
            copy_mb = plan.planned_copy_bytes >> 20,
            reclaim_mb = plan.projected_reclaimed_bytes >> 20,
            "texheap: planned sparse-heap VRAM compaction under pressure"
        );
    }
    Some(plan)
}

/// Returns cumulative sparse-heap compaction telemetry.
pub(crate) fn compaction_telemetry() -> CompactionTelemetry {
    CompactionTelemetry {
        scans: COMPACT_SCANS.load(Ordering::Relaxed),
        skipped_plentiful_vram: COMPACT_SKIPPED_PLENTIFUL.load(Ordering::Relaxed),
        fragmented_heaps_seen: COMPACT_FRAG_SEEN.load(Ordering::Relaxed),
        heaps_planned: COMPACT_HEAPS_PLANNED.load(Ordering::Relaxed),
        textures_planned: COMPACT_TEX_PLANNED.load(Ordering::Relaxed),
        planned_copy_bytes: COMPACT_COPY_BYTES.load(Ordering::Relaxed),
        projected_reclaimed_bytes: COMPACT_RECLAIM_BYTES.load(Ordering::Relaxed),
    }
}

// === Critical Stall-Texture Upload Priority Lending ===

/// Priority lane for asynchronous texture detile/upload workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UploadPriority {
    /// Background bulk mip streaming.
    Bulk,
    /// Draw-blocking / visible stall texture promoted via [`lend`] or [`lend_upload`].
    Critical,
}

/// Maximum consecutive critical uploads popped before yielding one slot to bulk mip
/// streaming (prevents bulk starvation during sustained critical bursts).
const MAX_CONSECUTIVE_CRITICAL_BEFORE_BULK: usize = 8;

/// Two-lane priority queue backing `pegasus-tex-reader`: critical draw-blocking
/// uploads vault ahead of bulk mip streaming with bounded anti-starvation fairness.
pub(crate) struct PriorityUploadQueue<T> {
    critical: VecDeque<T>,
    bulk: VecDeque<T>,
    consecutive_critical: usize,
}

impl<T> Default for PriorityUploadQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> PriorityUploadQueue<T> {
    pub(crate) const fn new() -> Self {
        Self {
            critical: VecDeque::new(),
            bulk: VecDeque::new(),
            consecutive_critical: 0,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.critical.is_empty() && self.bulk.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.critical.len() + self.bulk.len()
    }

    pub(crate) fn push(&mut self, item: T, priority: UploadPriority) {
        match priority {
            UploadPriority::Critical => self.critical.push_back(item),
            UploadPriority::Bulk => self.bulk.push_back(item),
        }
    }

    /// Promotes every queued bulk item matching `predicate` straight to the front
    /// of the critical lane (preserving relative order among promoted items).
    /// Returns the number of items promoted.
    pub(crate) fn promote(&mut self, mut predicate: impl FnMut(&T) -> bool) -> usize {
        if self.bulk.is_empty() {
            return 0;
        }
        let mut promoted = Vec::new();
        let mut idx = 0usize;
        while idx < self.bulk.len() {
            if predicate(&self.bulk[idx]) {
                if let Some(item) = self.bulk.remove(idx) {
                    promoted.push(item);
                }
            } else {
                idx += 1;
            }
        }
        let count = promoted.len();
        for item in promoted.into_iter().rev() {
            self.critical.push_front(item);
        }
        count
    }

    /// Pops the next upload to process: critical first, with bounded anti-starvation
    /// fairness yielding to bulk after `MAX_CONSECUTIVE_CRITICAL_BEFORE_BULK` runs.
    pub(crate) fn pop_next(&mut self) -> Option<(T, UploadPriority)> {
        if !self.critical.is_empty() {
            if !self.bulk.is_empty()
                && self.consecutive_critical >= MAX_CONSECUTIVE_CRITICAL_BEFORE_BULK
            {
                self.consecutive_critical = 0;
                LEND_ANTI_STARVE_BULK.fetch_add(1, Ordering::Relaxed);
                LEND_BULK_POPS.fetch_add(1, Ordering::Relaxed);
                return self.bulk.pop_front().map(|v| (v, UploadPriority::Bulk));
            }
            self.consecutive_critical += 1;
            LEND_CRITICAL_POPS.fetch_add(1, Ordering::Relaxed);
            return self
                .critical
                .pop_front()
                .map(|v| (v, UploadPriority::Critical));
        }
        self.consecutive_critical = 0;
        self.bulk.pop_front().map(|v| {
            LEND_BULK_POPS.fetch_add(1, Ordering::Relaxed);
            (v, UploadPriority::Bulk)
        })
    }
}

/// Telemetry for critical stall-texture upload priority lending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PriorityLendTelemetry {
    pub(crate) active_lends: u32,
    pub(crate) total_lends: u64,
    pub(crate) queue_promotions: u64,
    pub(crate) critical_pops: u64,
    pub(crate) bulk_pops: u64,
    pub(crate) anti_starvation_bulk_pops: u64,
}

static ACTIVE_CRITICAL_LENDS: AtomicU32 = AtomicU32::new(0);
static TOTAL_PRIORITY_LENDS: AtomicU64 = AtomicU64::new(0);
static QUEUE_PROMOTIONS: AtomicU64 = AtomicU64::new(0);
static LEND_CRITICAL_POPS: AtomicU64 = AtomicU64::new(0);
static LEND_BULK_POPS: AtomicU64 = AtomicU64::new(0);
static LEND_ANTI_STARVE_BULK: AtomicU64 = AtomicU64::new(0);
static LENT_KEYS: Mutex<Option<HashMap<u64, u32>>> = Mutex::new(None);

struct PriorityLendGuard {
    tex_key: u64,
}

impl Drop for PriorityLendGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = LENT_KEYS.lock()
            && let Some(map) = guard.as_mut()
            && let Some(cnt) = map.get_mut(&self.tex_key)
        {
            if *cnt <= 1 {
                map.remove(&self.tex_key);
            } else {
                *cnt -= 1;
            }
        }
        ACTIVE_CRITICAL_LENDS.fetch_sub(1, Ordering::Release);
    }
}

/// Scoped critical upload priority lending helper: marks `tex_key` (texture address or
/// mip handle) as draw-blocking, immediately vaults any already-queued upload for `tex_key`
/// ahead of bulk mip streaming, executes `work`, and automatically releases the boost on exit.
#[allow(dead_code)]
pub(crate) fn lend<R>(tex_key: u64, work: impl FnOnce() -> R) -> R {
    if tex_key == 0 {
        return work();
    }
    {
        let mut guard = LENT_KEYS.lock().unwrap_or_else(|p| p.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        *map.entry(tex_key).or_insert(0) += 1;
    }
    ACTIVE_CRITICAL_LENDS.fetch_add(1, Ordering::Release);
    TOTAL_PRIORITY_LENDS.fetch_add(1, Ordering::Relaxed);
    let _guard = PriorityLendGuard { tex_key };
    if crate::texevents::promote_critical_upload(tex_key) {
        QUEUE_PROMOTIONS.fetch_add(1, Ordering::Relaxed);
    }
    work()
}

/// One-shot critical priority boost for a draw-blocking texture whose upload is queued
/// behind bulk mip streaming. Returns `true` if a pending bulk upload was promoted.
pub(crate) fn lend_upload(tex_key: u64) -> bool {
    if tex_key == 0 {
        return false;
    }
    TOTAL_PRIORITY_LENDS.fetch_add(1, Ordering::Relaxed);
    let promoted = crate::texevents::promote_critical_upload(tex_key);
    if promoted {
        QUEUE_PROMOTIONS.fetch_add(1, Ordering::Relaxed);
    }
    promoted
}

/// Returns `true` if `tex_key` currently holds an active critical upload priority lend.
/// Exits on a single relaxed atomic load when no lends are active (zero mutex cost!).
#[inline]
pub(crate) fn is_priority_lent(tex_key: u64) -> bool {
    if tex_key == 0 || ACTIVE_CRITICAL_LENDS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let guard = LENT_KEYS.lock().unwrap_or_else(|p| p.into_inner());
    guard
        .as_ref()
        .is_some_and(|map| map.get(&tex_key).copied().unwrap_or(0) > 0)
}

/// Returns cumulative critical upload priority-lending telemetry.
pub(crate) fn priority_lend_stats() -> PriorityLendTelemetry {
    PriorityLendTelemetry {
        active_lends: ACTIVE_CRITICAL_LENDS.load(Ordering::Relaxed),
        total_lends: TOTAL_PRIORITY_LENDS.load(Ordering::Relaxed),
        queue_promotions: QUEUE_PROMOTIONS.load(Ordering::Relaxed),
        critical_pops: LEND_CRITICAL_POPS.load(Ordering::Relaxed),
        bulk_pops: LEND_BULK_POPS.load(Ordering::Relaxed),
        anti_starvation_bulk_pops: LEND_ANTI_STARVE_BULK.load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::Pressure;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn decodes_all_d3d12ma_placement_flag_combinations() {
        assert_eq!(
            PlacementOutcome::decode(0),
            PlacementOutcome {
                heap_kind: HeapPlacementKind::PooledInBudget,
                aligned_4k: false
            }
        );
        assert_eq!(
            PlacementOutcome::decode(1),
            PlacementOutcome {
                heap_kind: HeapPlacementKind::GrewPastTarget,
                aligned_4k: false
            }
        );
        assert_eq!(
            PlacementOutcome::decode(2),
            PlacementOutcome {
                heap_kind: HeapPlacementKind::DedicatedOversize,
                aligned_4k: false
            }
        );
        assert_eq!(
            PlacementOutcome::decode(4),
            PlacementOutcome {
                heap_kind: HeapPlacementKind::PooledInBudget,
                aligned_4k: true
            }
        );
        assert_eq!(
            PlacementOutcome::decode(5),
            PlacementOutcome {
                heap_kind: HeapPlacementKind::GrewPastTarget,
                aligned_4k: true
            }
        );
    }

    #[test]
    fn compaction_policy_skips_when_vram_is_plentiful_and_activates_under_pressure() {
        assert_eq!(parse_compaction_policy(None), CompactionPolicy::Auto);
        assert_eq!(
            parse_compaction_policy(Some("1")),
            CompactionPolicy::ForceOn
        );
        assert_eq!(
            parse_compaction_policy(Some("0")),
            CompactionPolicy::ForceOff
        );

        // Plentiful VRAM (14 GiB used out of 29.5 GiB ceiling, Normal pressure, non-low-VRAM):
        // strictly NO-OP (zero overhead / zero regression).
        assert_eq!(
            should_scan_for_compaction(
                CompactionPolicy::Auto,
                false,
                Pressure::Normal,
                14 * GIB,
                29 * GIB
            ),
            (false, false)
        );

        // Near ceiling (within 512 MiB) or low-VRAM or elevated pressure -> engages cleanly.
        assert_eq!(
            should_scan_for_compaction(
                CompactionPolicy::Auto,
                false,
                Pressure::Normal,
                29 * GIB - 256 * MIB,
                29 * GIB
            ),
            (true, false)
        );
        assert_eq!(
            should_scan_for_compaction(
                CompactionPolicy::Auto,
                true,
                Pressure::Normal,
                5 * GIB,
                7 * GIB
            ),
            (true, false)
        );
        assert_eq!(
            should_scan_for_compaction(
                CompactionPolicy::Auto,
                false,
                Pressure::EmergencyEvict,
                20 * GIB,
                29 * GIB
            ),
            (true, true)
        );
        assert_eq!(
            should_scan_for_compaction(
                CompactionPolicy::ForceOff,
                true,
                Pressure::EmergencyEvict,
                29 * GIB,
                29 * GIB
            ),
            (false, false)
        );
    }

    #[test]
    fn compaction_planner_evacuates_sparse_heaps_safely_with_headroom_budget_and_cooldown() {
        let mut planner = CompactionPlanner::default();
        let heaps = [
            // Heap 1: severely fragmented (6 MiB / 64 MiB = 9.4% occupied)
            HeapSnapshot {
                heap_id: 1,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 3,
                live_bytes: 6 * MIB,
                capacity_bytes: BLOCK,
            },
            // Heap 2: moderately sparse (12 MiB / 64 MiB = 18.75% occupied)
            HeapSnapshot {
                heap_id: 2,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 4,
                live_bytes: 12 * MIB,
                capacity_bytes: BLOCK,
            },
            // Heap 3: healthy sibling with 24 MiB free (40 MiB / 64 MiB)
            HeapSnapshot {
                heap_id: 3,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 15,
                live_bytes: 40 * MIB,
                capacity_bytes: BLOCK,
            },
            // Heap 4: dedicated oversize texture (never compactable)
            HeapSnapshot {
                heap_id: 4,
                pool_kind: PoolKind::Dedicated,
                live_count: 1,
                live_bytes: 96 * MIB,
                capacity_bytes: 96 * MIB,
            },
            // Heap 5: lone sparse heap in Small4k pool (cannot evacuate sole pool heap)
            HeapSnapshot {
                heap_id: 5,
                pool_kind: PoolKind::Small4k,
                live_count: 2,
                live_bytes: 2 * MIB,
                capacity_bytes: BLOCK,
            },
        ];
        let candidates = [
            ResidentTexCandidate {
                tex_id: 101,
                heap_id: 1,
                pool_kind: PoolKind::NonTarget64k,
                byte_size: 2 * MIB,
                last_used_frame: 10,
                pinned: false,
            },
            ResidentTexCandidate {
                tex_id: 102,
                heap_id: 1,
                pool_kind: PoolKind::NonTarget64k,
                byte_size: 2 * MIB,
                last_used_frame: 50,
                pinned: true, // pinned must be skipped
            },
            ResidentTexCandidate {
                tex_id: 103,
                heap_id: 1,
                pool_kind: PoolKind::NonTarget64k,
                byte_size: 2 * MIB,
                last_used_frame: 20,
                pinned: false,
            },
        ];

        // Normal copy budget (16 MiB): evacuates sparsest Heap 1 (6 MiB); Heap 2 (12 MiB)
        // would push copy_used to 18 MiB > 16 MiB budget so it defers to a later frame.
        // Heap 4 (Dedicated) and Heap 5 (sole heap in Small4k) are never evacuated.
        let plan1 = planner
            .plan(100, true, false, &heaps, &candidates)
            .expect("compaction plan");
        assert_eq!(plan1.fragmented_heap_count, 3); // heaps 1, 2, 5
        assert_eq!(plan1.evacuate_heaps.len(), 1);
        assert_eq!(plan1.evacuate_heaps[0].heap_id, 1);
        assert_eq!(plan1.planned_copy_bytes, 6 * MIB);
        assert_eq!(plan1.projected_reclaimed_bytes, BLOCK);
        assert_eq!(plan1.relocations.len(), 2); // tex 101 & 103 (tex 102 pinned)
        assert_eq!(plan1.relocations[0].tex_id, 101); // coldest first
        assert_eq!(plan1.relocations[1].tex_id, 103);

        // Immediate re-scan on frame 110 skips Heap 1 due to 60-frame cooldown and plans Heap 2.
        let plan2 = planner
            .plan(110, true, false, &heaps, &candidates)
            .expect("second plan");
        assert_eq!(plan2.evacuate_heaps.len(), 1);
        assert_eq!(plan2.evacuate_heaps[0].heap_id, 2);

        // Insufficient sibling free space blocks evacuation cleanly (prevents heap thrashing).
        let tight_heaps = [
            HeapSnapshot {
                heap_id: 10,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 3,
                live_bytes: 14 * MIB,
                capacity_bytes: BLOCK,
            },
            HeapSnapshot {
                heap_id: 11,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 20,
                live_bytes: 58 * MIB, // only 6 MiB free < 14 * 1.15 MiB required
                capacity_bytes: BLOCK,
            },
        ];
        let tight_plan = planner
            .plan(200, true, false, &tight_heaps, &[])
            .expect("tight plan");
        assert!(tight_plan.evacuate_heaps.is_empty());
    }

    #[test]
    fn priority_upload_queue_and_lend_vault_critical_textures_ahead_of_bulk_without_starvation() {
        let mut q = PriorityUploadQueue::new();
        assert!(q.is_empty());
        for addr in [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000] {
            q.push(addr, UploadPriority::Bulk);
        }
        assert!(!q.is_empty());
        assert_eq!(q.len(), 5);

        // Draw-blocking texture 0x4000 jumps ahead of bulk mip streaming.
        assert_eq!(q.promote(|&a| a == 0x4000), 1);
        assert_eq!(q.pop_next(), Some((0x4000, UploadPriority::Critical)));
        assert_eq!(q.pop_next(), Some((0x1000, UploadPriority::Bulk)));

        // Sustained critical burst still yields to bulk after MAX_CONSECUTIVE_CRITICAL_BEFORE_BULK.
        for i in 0..12u64 {
            q.push(0xA000 + i, UploadPriority::Critical);
        }
        let mut popped_crit = 0usize;
        for _ in 0..MAX_CONSECUTIVE_CRITICAL_BEFORE_BULK {
            assert_eq!(q.pop_next().unwrap().1, UploadPriority::Critical);
            popped_crit += 1;
        }
        assert_eq!(popped_crit, MAX_CONSECUTIVE_CRITICAL_BEFORE_BULK);
        // Next pop yields 1 slot to bulk (0x2000) to guarantee zero bulk starvation!
        assert_eq!(q.pop_next(), Some((0x2000, UploadPriority::Bulk)));

        // Scoped `lend()` helper sets active lend flag, cleans up on normal return AND on panic!
        let key = 0xDEAD_BEEFu64;
        assert!(!is_priority_lent(key));
        let val = lend(key, || {
            assert!(is_priority_lent(key));
            42u32
        });
        assert_eq!(val, 42);
        assert!(!is_priority_lent(key));

        let panic_res = std::panic::catch_unwind(|| {
            lend(key, || {
                assert!(is_priority_lent(key));
                panic!("simulated panic during draw-blocking lend");
            });
        });
        assert!(panic_res.is_err());
        assert!(!is_priority_lent(key));
    }

    #[test]
    fn compaction_executor_evacuates_sparse_heap_with_fence_gating_and_no_heap_growth() {
        let mut planner = CompactionPlanner::default();
        let mut exec: CompactionExecutor<String> = CompactionExecutor::default();

        // Register 3 textures in sparse Heap 1 (6 MiB / 64 MiB), one of which is pinned.
        exec.register(LivePlacedTex {
            tex_id: 1,
            heap_id: 1,
            pool_kind: PoolKind::NonTarget64k,
            byte_size: 2 * MIB,
            last_used_frame: 10,
            pinned: false,
            resource: String::from("tex1_heap1"),
        });
        exec.register(LivePlacedTex {
            tex_id: 2,
            heap_id: 1,
            pool_kind: PoolKind::NonTarget64k,
            byte_size: 2 * MIB,
            last_used_frame: 15,
            pinned: false,
            resource: String::from("tex2_heap1"),
        });
        exec.register(LivePlacedTex {
            tex_id: 3,
            heap_id: 1,
            pool_kind: PoolKind::NonTarget64k,
            byte_size: 2 * MIB,
            last_used_frame: 20,
            pinned: true,
            resource: String::from("tex3_pinned"),
        });

        let heaps = [
            HeapSnapshot {
                heap_id: 1,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 3,
                live_bytes: 6 * MIB,
                capacity_bytes: BLOCK,
            },
            HeapSnapshot {
                heap_id: 2,
                pool_kind: PoolKind::NonTarget64k,
                live_count: 16,
                live_bytes: 40 * MIB,
                capacity_bytes: BLOCK,
            },
        ];

        // Elevated VRAM trim tier (>= 80%) activates compaction automatically!
        assert_eq!(
            should_scan_for_compaction_tiered(
                CompactionPolicy::Auto,
                false,
                Pressure::Normal,
                crate::cardmem::VramTrimTier::Elevated,
                13 * GIB,
                16 * GIB
            ),
            (true, false)
        );
        assert_eq!(
            should_scan_for_compaction_tiered(
                CompactionPolicy::Auto,
                false,
                Pressure::Normal,
                crate::cardmem::VramTrimTier::Critical,
                16 * GIB,
                16 * GIB
            ),
            (true, true)
        );

        let candidates = exec.candidates();
        let plan = planner
            .plan(100, true, false, &heaps, &candidates)
            .expect("plan");
        assert_eq!(plan.relocations.len(), 2);

        let mut copies: Vec<(String, String)> = Vec::new();
        let mut reaped: Vec<String> = Vec::new();

        // Execute plan behind copy_fence = 50: tex 1 lands in sibling Heap 2; tex 2 simulates
        // RejectedHeapGrowth (no room without creating a new 64 MiB block) so it stays put safely.
        let r1 = exec.execute_plan(
            &plan,
            50,
            40,
            |live| {
                if live.tex_id == 1 {
                    RelocAllocOutcome::PlacedInExisting {
                        resource: String::from("tex1_heap2"),
                        dst_heap_id: 2,
                    }
                } else {
                    RelocAllocOutcome::RejectedHeapGrowth
                }
            },
            |src, dst| copies.push((src.clone(), dst.clone())),
            |old| reaped.push(old.old_resource),
        );
        assert_eq!(r1.relocated_count, 1);
        assert_eq!(r1.relocated_bytes, 2 * MIB);
        assert_eq!(r1.rejected_growth, 1);
        assert_eq!(r1.retired_reaped, 0);
        assert_eq!(
            copies,
            vec![(String::from("tex1_heap1"), String::from("tex1_heap2"))]
        );
        assert_eq!(exec.pending_retirements(), 1);
        assert!(reaped.is_empty());

        // Fence 49 < 50: old resource MUST NOT be retired before GPU copy completes!
        assert!(exec.drain_retired(49).is_empty());
        assert_eq!(exec.pending_retirements(), 1);

        // Fence 50 >= 50: old resource retires cleanly for COM reaping!
        let due = exec.drain_retired(50);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].tex_id, 1);
        assert_eq!(due[0].old_resource, "tex1_heap1");
        assert_eq!(due[0].old_heap_id, 1);
        assert_eq!(exec.pending_retirements(), 0);
    }

    #[test]
    fn block_granularity_halves_on_low_vram_and_stays_64mib_on_10gb_plus() {
        assert_eq!(block_bytes_for(false), 64 * 1024 * 1024);
        assert_eq!(block_bytes_for(true), 32 * 1024 * 1024);
    }
}
