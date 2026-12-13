//! Sub-allocated host texture heaps backed by D3D12 Memory Allocator (`d3d12ma`).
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

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Once as LogOnce, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
};
use windows::core::{HRESULT as WinHresult, Interface};

use crate::cardmem;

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
}

/// D3D12 WDDM residency priority constants for live texture-heap elevation/downgrade.
const WDDM_PRIORITY_NORMAL: u32 = 0x7800_0000;
const WDDM_PRIORITY_HIGH: u32 = 0xA001_0000;

/// Pool heap block granularity (64 MiB). Textures up to this size suballocate
/// from pooled heaps; larger textures receive a dedicated heap.
pub(crate) const BLOCK: u64 = 64 * 1024 * 1024;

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

/// Process-lifetime handle owning the native D3D12MA pool wrapper.
struct D3d12maPool(NonNull<c_void>);

// SAFETY: `D3D12MA::Allocator` and its pools synchronize internal mutations with mutexes.
unsafe impl Send for D3d12maPool {}
// SAFETY: `D3D12MA::Allocator` and its pools synchronize internal mutations with mutexes.
unsafe impl Sync for D3d12maPool {}

impl D3d12maPool {
    fn initialize(host: &crate::host::Host) -> Option<Self> {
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
                    BLOCK,
                    initial_prio,
                    &mut raw_pool,
                )
            }
            .ok()?;
            NonNull::new(raw_pool).ok_or_else(|| windows::core::Error::from(WinHresult(-1)))
        })();

        match pool_made {
            // initialize global pool
            Ok(ptr) => {
                tracing::info!(
                    block_mib = BLOCK >> 20,
                    "texheap: initialized D3D12MA suballocation pools for placed host textures"
                );
                Some(Self(ptr))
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
                self.0.as_ptr(),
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
        unsafe { ffi_pool_bytes(self.0.as_ptr(), &mut heap_total, &mut suballoc_used) };
        [heap_total, suballoc_used]
    }

    fn block_stats(&self) -> [u64; 3] {
        let (mut block_count, mut pooled_bytes) = (0u64, 0u64);
        let [total_bytes, _] = self.usage_bytes();
        // SAFETY: Live pool pointer and valid stack out-pointers.
        unsafe { ffi_pool_blocks(self.0.as_ptr(), &mut block_count, &mut pooled_bytes) };
        [block_count, pooled_bytes, total_bytes]
    }
}

static POOL: OnceLock<Option<D3d12maPool>> = OnceLock::new();

fn pool(host: &crate::host::Host) -> Option<&'static D3d12maPool> {
    POOL.get_or_init(|| D3d12maPool::initialize(host)).as_ref()
}

/// Name the rest of the crate allocates through (`texheap::texture`).
pub(crate) use self::pooled_texture as texture;

/// Allocates a host texture matching `res_desc` in initial state `init_state` from the
/// D3D12MA texture pools, respecting [`crate::cardmem::may_grow`] budget policy.
#[track_caller]
pub(crate) fn pooled_texture(
    host: &crate::host::Host,
    res_desc: *const D3D12_RESOURCE_DESC,
    init_state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let pool = pool(host)?;
    let allow_grow = cardmem::may_grow(BLOCK);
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
            Some(placed_res)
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

/// Returns `[total_heap_bytes, suballocated_used_bytes]` across all D3D12MA
/// texture heaps, or `None` before the pool has been initialized.
pub(crate) fn pool_bytes() -> Option<[u64; 2]> {
    // usage summary
    POOL.get()?.as_ref().map(D3d12maPool::usage_bytes)
}

/// Returns `[pooled_block_count, pooled_block_bytes, all_heap_bytes]` across
/// the D3D12MA texture pools, or `None` before initialization.
pub(crate) fn pool_blocks() -> Option<[u64; 3]> {
    // block summary
    POOL.get()?.as_ref().map(D3d12maPool::block_stats)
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
            pool.0.as_ptr(),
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
