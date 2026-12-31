//! APU 32-bit device-addressable memory arena and opt-in working-set page pinning.

use std::alloc::Layout;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering as MemOrder};
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::{E_INVALIDARG, HR_E_OUTOFMEMORY, HRESULT, S_OK};

pub(super) const APU_E_ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
const APU_E_NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;

const APU_ADDR_FLOOR: u32 = 0x0001_0000;
const APU_FLAG_NONCACHED: u32 = 2;
const LARGE_ALLOC_LOG_THRESHOLD: usize = 32 << 20;
const PIN_CAP_BYTES: usize = 1024 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Opt-in working-set page pinning (`PEGASUS_AUDIO_LOCK`)
// ---------------------------------------------------------------------------

pub(super) fn parse_env_opt_in(raw: Option<&str>) -> bool {
    let Some(val) = raw.map(str::trim) else {
        return false;
    };
    !val.is_empty()
        && val != "0"
        && !val.eq_ignore_ascii_case("off")
        && !val.eq_ignore_ascii_case("false")
}

fn page_pinning_active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_AUDIO_LOCK").ok();
        parse_env_opt_in(raw.as_deref())
    })
}

static LOCKED_AUDIO_BYTES: AtomicUsize = AtomicUsize::new(0);

#[cfg(target_os = "windows")]
mod page_lock {
    use super::{LOCKED_AUDIO_BYTES, MemOrder};
    use windows_sys::Win32::System::{Memory, Threading};

    pub(super) fn pin(base: *mut u8, len: usize) -> bool {
        // SAFETY: current process pseudo-handle and stack-allocated working-set bounds.
        let proc_handle = unsafe { Threading::GetCurrentProcess() };
        let (mut ws_min, mut ws_max) = (0usize, 0usize);
        let got_bounds =
            unsafe { Threading::GetProcessWorkingSetSize(proc_handle, &mut ws_min, &mut ws_max) };
        if got_bounds != 0 {
            let extra = len.saturating_mul(2).max(64 << 20);
            let new_min = ws_min.saturating_add(extra);
            let new_max = ws_max.max(new_min).saturating_add(extra);
            // SAFETY: expands process working-set quota to allow `VirtualLock`.
            unsafe { Threading::SetProcessWorkingSetSize(proc_handle, new_min, new_max) };
        }
        // SAFETY: `base..base+len` is a live APU arena allocation.
        let pinned = unsafe { Memory::VirtualLock(base.cast(), len) } != 0;
        if pinned {
            LOCKED_AUDIO_BYTES.fetch_add(len, MemOrder::Relaxed);
            if len >= (1 << 20) {
                tracing::info!(
                    mib = len >> 20,
                    "audio: locked APU slab in working set (PEGASUS_AUDIO_LOCK)"
                );
            }
        } else {
            tracing::warn!(len, "audio: VirtualLock declined APU slab");
        }
        pinned
    }

    pub(super) fn unpin(base: *mut u8, len: usize) {
        // SAFETY: unlocks a live range previously pinned by `pin`.
        unsafe { Memory::VirtualUnlock(base.cast(), len) };
        LOCKED_AUDIO_BYTES.fetch_sub(len, MemOrder::Relaxed);
    }
}

#[cfg(not(target_os = "windows"))]
mod page_lock {
    pub(super) fn pin(_base: *mut u8, _len: usize) -> bool {
        false
    }

    pub(super) fn unpin(_base: *mut u8, _len: usize) {}
}

fn try_lock_pages(base: *mut u8, len: usize) -> bool {
    if len == 0 || !page_pinning_active() {
        return false;
    }
    let prior = LOCKED_AUDIO_BYTES.load(MemOrder::Relaxed);
    if prior.saturating_add(len) > PIN_CAP_BYTES {
        tracing::warn!(
            len,
            locked = prior,
            "audio: skipping working-set pin (1 GiB ceiling reached)"
        );
        return false;
    }
    page_lock::pin(base, len)
}

// ---------------------------------------------------------------------------
// APU 32-bit Device-Addressable Memory Arena
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(super) struct DeviceSpan {
    pub(super) start: u32,
    pub(super) end: u32,
}

struct Allocation {
    requested_size: usize,
    device_addr: u32,
    layout: Layout,
    uncached: bool,
    locked: bool,
}

pub(super) struct ApuArena {
    by_host: BTreeMap<usize, Allocation>,
    by_device: BTreeMap<u32, usize>,
    pub(super) free_spans: Vec<DeviceSpan>,
    initialized: bool,
    configured_bytes: [u32; 2],
}

pub(super) static APU_ARENA: RwLock<ApuArena> = RwLock::new(ApuArena {
    by_host: BTreeMap::new(),
    by_device: BTreeMap::new(),
    free_spans: Vec::new(),
    initialized: false,
    configured_bytes: [0, 0],
});

#[inline]
pub(super) fn read_arena() -> RwLockReadGuard<'static, ApuArena> {
    APU_ARENA.read().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn write_arena() -> RwLockWriteGuard<'static, ApuArena> {
    APU_ARENA.write().unwrap_or_else(|e| e.into_inner())
}

impl ApuArena {
    fn ensure_seeded(&mut self) {
        if !self.initialized {
            self.initialized = true;
            self.free_spans.clear();
            self.free_spans.push(DeviceSpan {
                start: APU_ADDR_FLOOR,
                end: u32::MAX,
            });
        }
    }

    fn reserve_device_span(&mut self, len: u32, align: u32) -> Option<u32> {
        self.ensure_seeded();
        let (idx, aligned_start, span_end) =
            self.free_spans.iter().enumerate().find_map(|(i, span)| {
                let addr = span.start.checked_next_multiple_of(align)?;
                let end = addr.checked_add(len)?;
                (end <= span.end).then_some((i, addr, end))
            })?;

        let orig = self.free_spans[idx];
        let has_prefix = orig.start < aligned_start;
        let has_suffix = span_end < orig.end;
        match (has_prefix, has_suffix) {
            (true, true) => {
                self.free_spans[idx] = DeviceSpan {
                    start: orig.start,
                    end: aligned_start,
                };
                self.free_spans.insert(
                    idx + 1,
                    DeviceSpan {
                        start: span_end,
                        end: orig.end,
                    },
                );
            }
            (true, false) => {
                self.free_spans[idx] = DeviceSpan {
                    start: orig.start,
                    end: aligned_start,
                };
            }
            (false, true) => {
                self.free_spans[idx] = DeviceSpan {
                    start: span_end,
                    end: orig.end,
                };
            }
            (false, false) => {
                self.free_spans.remove(idx);
            }
        }
        Some(aligned_start)
    }

    fn release_device_span(&mut self, start: u32, end: u32) {
        let pos = self.free_spans.partition_point(|s| s.start < start);
        let merge_prev = pos > 0 && self.free_spans[pos - 1].end == start;
        let merge_next = pos < self.free_spans.len() && self.free_spans[pos].start == end;
        match (merge_prev, merge_next) {
            (true, true) => {
                self.free_spans[pos - 1].end = self.free_spans[pos].end;
                self.free_spans.remove(pos);
            }
            (true, false) => {
                self.free_spans[pos - 1].end = end;
            }
            (false, true) => {
                self.free_spans[pos].start = start;
            }
            (false, false) => {
                self.free_spans.insert(pos, DeviceSpan { start, end });
            }
        }
    }
}

/// Reason an APU arena slab allocation could not be satisfied.
#[derive(Debug)]
pub(super) enum AllocFailure {
    AddressSpaceExhausted { size: usize, align: usize },
    HostOom { bytes: usize },
}

impl AllocFailure {
    pub(super) fn log_warning(&self) {
        match *self {
            Self::AddressSpaceExhausted { size, align } => {
                tracing::warn!(size, align, "audio: APU device-address range exhausted");
            }
            Self::HostOom { bytes } => {
                tracing::warn!(bytes, "audio: host allocator failed for APU slab");
            }
        }
    }
}

pub(super) fn arena_alloc(
    size: usize,
    align: usize,
    uncached: bool,
) -> Result<(*mut u8, u32), AllocFailure> {
    let Ok(layout) = Layout::from_size_align(size.max(1), align.max(16)) else {
        return Err(AllocFailure::AddressSpaceExhausted { size, align });
    };
    let (Ok(len_u32), Ok(align_u32)) = (u32::try_from(layout.size()), u32::try_from(align)) else {
        return Err(AllocFailure::AddressSpaceExhausted { size, align });
    };

    // Allocate, zero-fill, and optionally page-lock strictly OUTSIDE `APU_ARENA` so
    // TIME_CRITICAL (+15) XMA audio workers calling `device_slice_mut` never stall on
    // multi-megabyte allocations or `VirtualLock` working-set growth.
    // SAFETY: `layout.size() >= 1`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(AllocFailure::HostOom {
            bytes: layout.size(),
        });
    }
    let locked = try_lock_pages(ptr, layout.size());
    let host_addr = ptr as usize;

    let dev_addr = {
        let mut arena = write_arena();
        let Some(dev_addr) = arena.reserve_device_span(len_u32, align_u32) else {
            drop(arena);
            if locked {
                page_lock::unpin(ptr, layout.size());
            }
            // SAFETY: pointer and layout just originated from `alloc_zeroed`.
            unsafe { std::alloc::dealloc(ptr, layout) };
            return Err(AllocFailure::AddressSpaceExhausted { size, align });
        };
        arena.by_host.insert(
            host_addr,
            Allocation {
                requested_size: size,
                device_addr: dev_addr,
                layout,
                uncached,
                locked,
            },
        );
        arena.by_device.insert(dev_addr, host_addr);
        dev_addr
    };

    if size >= LARGE_ALLOC_LOG_THRESHOLD {
        tracing::info!(
            mib = size >> 20,
            host = ?ptr,
            "audio: allocated large title APU slab"
        );
    }
    Ok((ptr, dev_addr))
}

pub(super) fn arena_free(ptr: *mut u8) {
    let entry = {
        let mut arena = write_arena();
        let Some(entry) = arena.by_host.remove(&(ptr as usize)) else {
            return;
        };
        arena.by_device.remove(&entry.device_addr);
        arena.release_device_span(
            entry.device_addr,
            entry.device_addr + entry.layout.size() as u32,
        );
        entry
    };

    if entry.locked {
        page_lock::unpin(ptr, entry.layout.size());
    }
    // SAFETY: pointer and layout originated from `arena_alloc`.
    unsafe { std::alloc::dealloc(ptr, entry.layout) };
}

fn host_to_device(host_addr: usize) -> u32 {
    let arena = read_arena();
    let Some((&base, entry)) = arena.by_host.range(..=host_addr).next_back() else {
        return 0;
    };
    let span = entry.requested_size.max(1);
    if host_addr < base.saturating_add(span) {
        entry.device_addr + (host_addr - base) as u32
    } else {
        0
    }
}

pub(super) fn device_to_host(dev_addr: u32) -> Option<*mut u8> {
    let arena = read_arena();
    let (&base_dev, &base_host) = arena.by_device.range(..=dev_addr).next_back()?;
    let entry = arena.by_host.get(&base_host)?;
    let span = u32::try_from(entry.requested_size.max(1)).ok()?;
    let offset = dev_addr - base_dev;
    (offset < span).then_some((base_host + offset as usize) as *mut u8)
}

/// Resolves a mutable slice inside a single live APU allocation.
pub(super) fn device_slice_mut<'a>(dev_addr: u32, len: usize) -> Option<&'a mut [u8]> {
    let arena = read_arena();
    let (&base_dev, &base_host) = arena.by_device.range(..=dev_addr).next_back()?;
    let entry = arena.by_host.get(&base_host)?;
    let offset = (dev_addr - base_dev) as usize;
    let end = offset.checked_add(len)?;
    if end > entry.requested_size {
        return None;
    }
    // SAFETY: range lies within a live APU allocation shared with title audio code.
    Some(unsafe { std::slice::from_raw_parts_mut((base_host + offset) as *mut u8, len) })
}

/// Binary-compatible `APU_HEAP_STATE` descriptor written by `ApuHeapGetState`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub struct ApuHeapState {
    pub free_bytes: u32,
    pub allocated_bytes: u32,
    pub lost_bytes: u32,
    pub largest_free_bytes: u32,
    pub allocation_count: u32,
}

pub extern "system" fn ApuCreateHeap(cached_bytes: u32, uncached_bytes: u32) -> HRESULT {
    if cached_bytes == 0 {
        return E_INVALIDARG;
    }
    let mut arena = write_arena();
    if arena.initialized {
        return APU_E_ALREADY_ALLOCATED;
    }
    arena.initialized = true;
    arena.configured_bytes = [cached_bytes, uncached_bytes];
    arena.free_spans.clear();
    arena.free_spans.push(DeviceSpan {
        start: APU_ADDR_FLOOR,
        end: u32::MAX,
    });
    S_OK
}

pub extern "system" fn ApuAlloc(
    out_host: *mut *mut c_void,
    out_device: *mut u32,
    byte_len: u32,
    alignment: u32,
    alloc_flags: u32,
) -> HRESULT {
    if out_host.is_null() || byte_len == 0 || alignment < 4 || !alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let uncached = (alloc_flags & APU_FLAG_NONCACHED) != 0;
    let (host_ptr, dev_addr) = match arena_alloc(byte_len as usize, alignment as usize, uncached) {
        Ok(pair) => pair,
        Err(err) => {
            err.log_warning();
            return HR_E_OUTOFMEMORY;
        }
    };
    // SAFETY: `out_host` checked non-null; `out_device` checked before write.
    unsafe {
        out_host.write(host_ptr.cast());
        if !out_device.is_null() {
            out_device.write(dev_addr);
        }
    }
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    arena_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    host_to_device(ptr as usize)
}

pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    device_to_host(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let dev = host_to_device(ptr as usize);
    dev != 0 && (align == 0 || dev.is_multiple_of(align))
}

pub extern "system" fn ApuHeapGetState(out_state: *mut ApuHeapState, heap_flags: u32) -> HRESULT {
    if out_state.is_null() {
        return E_INVALIDARG;
    }
    let query_uncached = if heap_flags == 1 {
        false
    } else if heap_flags == 2 {
        true
    } else {
        return E_INVALIDARG;
    };
    let arena = read_arena();
    if !arena.initialized {
        return APU_E_NOT_ALLOCATED;
    }

    let mut report = ApuHeapState::default();
    let mut committed: u64 = 0;
    for alloc in arena
        .by_host
        .values()
        .filter(|a| a.uncached == query_uncached)
    {
        report.allocation_count = report.allocation_count.saturating_add(1);
        report.allocated_bytes = report
            .allocated_bytes
            .saturating_add(alloc.requested_size as u32);
        let slack = alloc.layout.size().saturating_sub(alloc.requested_size) as u32;
        report.lost_bytes = report.lost_bytes.saturating_add(slack);
        committed += alloc.layout.size() as u64;
    }
    let budget = u64::from(arena.configured_bytes[usize::from(query_uncached)]);
    let free = budget.saturating_sub(committed) as u32;
    report.free_bytes = free;
    report.largest_free_bytes = free;
    // SAFETY: `out_state` verified non-null.
    unsafe { out_state.write(report) };
    S_OK
}
