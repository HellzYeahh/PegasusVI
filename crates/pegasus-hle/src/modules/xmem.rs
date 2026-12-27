//! `xmem.dll` emulation backed by host virtual memory and pagefile sections.
//!
//! Xbox Series consoles share unified physical memory between CPU and GPU.
//! PegasusVI maps title virtual allocations onto host VA space while honoring
//! console address-width constraints (low 4 GiB for 32-bit descriptors, 40–46
//! bit upper bounds for BVH/GPU heaps), 2 MiB alignment, write-watch tracking,
//! on-demand write-combined commits, and 64 KiB physical page aliasing via
//! Win32 placeholders and coalesced `MapViewOfFile3` views.

#![allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc as rust_alloc, dealloc as rust_dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, Once, OnceLock, TryLockError};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, ERROR_SUCCESS, EXCEPTION_ACCESS_VIOLATION, GetLastError,
    HANDLE, INVALID_HANDLE_VALUE, LUID, NTSTATUS,
};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, GetLargePageMinimum, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT,
    MEM_EXTENDED_PARAMETER, MEM_FREE, MEM_LARGE_PAGES, MEM_MAPPED, MEM_PRESERVE_PLACEHOLDER,
    MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
    MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQuery,
    VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const ONE_MIB: usize = 1 << 20;
const WIN32_PAGE_4K: usize = 4096;
const PAGE_BYTES: usize = 64 << 10;
const MBI_LEN: usize = size_of::<MEMORY_BASIC_INFORMATION>();
/// Xbox physical page numbers index 4 KiB frames (`pfn >> 4` packed into 21 bits by titles).
const PFN_STRIDE_4K: usize = PAGE_BYTES >> 12;
/// Upper bound on automatic view coalescing (64 × 64 KiB = 4 MiB) to balance
/// low view counts against remap granularity.
const COALESCE_MAX_BYTES: usize = 64 * PAGE_BYTES;

// Console extensions to Win32 memory flags.
const XMEM_PAGES_2M: u32 = 0x2000_0000;
const XMEM_PAGES_64K_BIT: u32 = 0x0040_0000;
const XMEM_PAGES_64K: u32 = XMEM_PAGES_2M | XMEM_PAGES_64K_BIT;
/// Win32 CPU protection bits plus `PAGE_GUARD`; strips console GPU access and caching bits.
const WIN32_PROT_MASK: u32 = 0x01FF;
/// Console memory flags indicating CPU+GPU accessible memory.
const XMEM_FLAG_GRAPHICS: u64 = 0x3;
/// Console memory flag bit requesting an address below 4 GiB.
const XMEM_FLAG_32BIT: u64 = 0x4;
/// Win32 `MEM_WRITE_WATCH` flag (omitted from `windows-sys` memory constants).
const WIN32_MEM_WRITE_WATCH: u32 = 0x0020_0000;
/// Win32 `MEM_COALESCE_PLACEHOLDERS` flag for `VirtualFree(..., MEM_RELEASE | ...)`.
const WIN32_MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Standard memory transferred from title budget to system budget via `XMemTransferMemory`.
static TRANSFERRED_BYTES: AtomicUsize = AtomicUsize::new(0);

// === Safe Lazy Commit-on-Map (`PEGASUS_XMEM_LAZY_COMMIT`, default ON) ===

static LAZY_SECTIONS_CREATED: AtomicU64 = AtomicU64::new(0);
static LAZY_RESERVED_BYTES: AtomicU64 = AtomicU64::new(0);
static LAZY_COMMITTED_BYTES: AtomicU64 = AtomicU64::new(0);

fn parse_lazy_commit_env(raw: Option<&std::ffi::OsStr>) -> bool {
    match raw {
        None => true,
        Some(v) => {
            let trimmed = v.to_string_lossy();
            let s = trimmed.trim();
            !(s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false"))
        }
    }
}

fn lazy_commit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on =
            parse_lazy_commit_env(pegasus_core::env::var_os("PEGASUS_XMEM_LAZY_COMMIT").as_deref());
        tracing::info!(
            enabled = on,
            "xmem: physical section safe lazy commit-on-map policy"
        );
        on
    })
}

/// Returns `(lazy_sections_created, lazy_reserved_bytes, lazy_committed_bytes)` for telemetry.
pub fn lazy_commit_stats() -> (u64, u64, u64) {
    (
        LAZY_SECTIONS_CREATED.load(Ordering::Relaxed),
        LAZY_RESERVED_BYTES.load(Ordering::Relaxed),
        LAZY_COMMITTED_BYTES.load(Ordering::Relaxed),
    )
}

// === Selective Opt-In 2 MiB Large Pages (`PEGASUS_OPT_LARGE_PAGES`, Artifact #9B) ===

const LARGE_PAGE_BYTES: usize = 2 * ONE_MIB;
/// Minimum host physical RAM to allow 2 MiB large pages (~30 GiB threshold matches 32 GiB
/// systems with BIOS/iGPU carveouts while excluding 16 GiB / 24 GiB machines).
const LARGE_PAGE_MIN_HOST_RAM: u64 = 30 * (1u64 << 30);
/// Hard cap on cumulative 2 MiB large-page memory to prevent non-pageable RAM exhaustion.
const LARGE_PAGE_MAX_TOTAL_BYTES: usize = 6 * (1usize << 30);

static LARGE_PAGE_BYTES_USED: AtomicUsize = AtomicUsize::new(0);
static LARGE_PAGE_ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static LARGE_PAGE_FALLBACK_COUNT: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LargePageProbe {
    Ready { host_ram_gib: u64 },
    DisabledEnv,
    InsufficientRam { host_ram_gib: u64 },
    UnsupportedGranularity { min_bytes: usize },
    NoPrivilege,
    ProbeAllocFailed,
}

fn large_pages_env_enabled() -> bool {
    match pegasus_core::env::var_os("PEGASUS_OPT_LARGE_PAGES") {
        None => true,
        Some(raw) => {
            let trimmed = raw.to_string_lossy();
            let s = trimmed.trim();
            !(s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false"))
        }
    }
}

fn query_host_total_ram_bytes() -> u64 {
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `mem.dwLength` initialized to struct size.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 {
        pegasus_core::sim::clamp_physical_ram(mem.ullTotalPhys, mem.ullAvailPhys).0
    } else {
        0
    }
}

fn enable_lock_memory_privilege() -> bool {
    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: queries current process token with privilege-adjust access.
    if unsafe {
        OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
            &mut token,
        )
    } == 0
    {
        return false;
    }
    let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
    let mut luid = LUID::default();
    // SAFETY: NUL-terminated UTF-16 privilege name into local `LUID`.
    let looked_up =
        unsafe { LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) } != 0;
    if !looked_up {
        // SAFETY: closes handle opened above.
        unsafe { CloseHandle(token) };
        return false;
    }
    let tp = TOKEN_PRIVILEGES {
        PrivilegeCount: 1,
        Privileges: [LUID_AND_ATTRIBUTES {
            Luid: luid,
            Attributes: SE_PRIVILEGE_ENABLED,
        }],
    };
    // SAFETY: valid token handle and single-entry `TOKEN_PRIVILEGES`.
    let adjusted = unsafe {
        AdjustTokenPrivileges(token, 0, &tp, 0, std::ptr::null_mut(), std::ptr::null_mut())
    } != 0;
    // SAFETY: `GetLastError` checks whether Windows actually granted `SeLockMemoryPrivilege`
    // (AdjustTokenPrivileges returns nonzero even with `ERROR_NOT_ALL_ASSIGNED`).
    let granted = adjusted && unsafe { GetLastError() } == ERROR_SUCCESS;
    // SAFETY: closes token handle.
    unsafe { CloseHandle(token) };
    granted
}

fn probe_large_pages() -> LargePageProbe {
    if !large_pages_env_enabled() {
        return LargePageProbe::DisabledEnv;
    }
    let total_ram = query_host_total_ram_bytes();
    let host_ram_gib = total_ram >> 30;
    if total_ram < LARGE_PAGE_MIN_HOST_RAM {
        return LargePageProbe::InsufficientRam { host_ram_gib };
    }
    // SAFETY: pure OS query.
    let min_bytes = unsafe { GetLargePageMinimum() };
    if min_bytes != LARGE_PAGE_BYTES {
        return LargePageProbe::UnsupportedGranularity { min_bytes };
    }
    if !enable_lock_memory_privilege() {
        return LargePageProbe::NoPrivilege;
    }
    // Verify a live 2 MiB `MEM_LARGE_PAGES` commit succeeds on this OS/runtime (Wine/Proton
    // or fragmented hosts fail cleanly here and fall back to normal 4 KiB pages).
    // SAFETY: isolated 2 MiB probe immediately released.
    let probe_ptr = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            LARGE_PAGE_BYTES,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        )
    };
    if probe_ptr.is_null() {
        return LargePageProbe::ProbeAllocFailed;
    }
    // SAFETY: releases the probe allocation made immediately above.
    unsafe { VirtualFree(probe_ptr, 0, MEM_RELEASE) };
    LargePageProbe::Ready { host_ram_gib }
}

fn large_pages_ready() -> bool {
    static STATE: OnceLock<LargePageProbe> = OnceLock::new();
    let state = *STATE.get_or_init(|| {
        let result = probe_large_pages();
        match result {
            LargePageProbe::Ready { host_ram_gib } => tracing::info!(
                enabled = true,
                host_ram_gib,
                cap_gib = LARGE_PAGE_MAX_TOTAL_BYTES >> 30,
                "xmem: 2 MiB MEM_LARGE_PAGES verified and active for non-placeholder CPU heaps"
            ),
            other => tracing::info!(
                enabled = false,
                reason = ?other,
                "xmem: 2 MiB MEM_LARGE_PAGES inactive; using standard 4 KiB pages"
            ),
        }
        result
    });
    matches!(state, LargePageProbe::Ready { .. })
}

/// Pure eligibility guard enforcing Moonshots Kill List #6 (`!MEM_RESERVE_PLACEHOLDER`),
/// write-watch preservation (`(flags & XMEM_FLAG_GRAPHICS) == 0`), fixed-commit 2 MiB
/// alignment, and non-32bit bounds.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eligible_for_large_pages(
    choose_addr: bool,
    is_placeholder: bool,
    defer_wc_commit: bool,
    orig_kind: u32,
    host_kind: u32,
    flags: u64,
    host_prot: u32,
    size: usize,
) -> bool {
    choose_addr
        && !is_placeholder
        && (host_kind & MEM_RESERVE_PLACEHOLDER) == 0
        && !defer_wc_commit
        && (orig_kind & MEM_COMMIT) != 0
        && (orig_kind & (XMEM_PAGES_2M | XMEM_PAGES_64K_BIT)) == XMEM_PAGES_2M
        && (flags & XMEM_FLAG_32BIT) == 0
        && (flags & XMEM_FLAG_GRAPHICS) == 0
        && host_prot == PAGE_READWRITE
        && size >= LARGE_PAGE_BYTES
        && size.is_multiple_of(LARGE_PAGE_BYTES)
}

fn try_reserve_large_page_budget(size: usize, cap: usize) -> bool {
    let mut cur = LARGE_PAGE_BYTES_USED.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(size).filter(|&v| v <= cap) else {
            return false;
        };
        match LARGE_PAGE_BYTES_USED.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
}

/// Returns `(allocs_succeeded, fallbacks_to_4k, bytes_reserved)` for telemetry.
pub fn large_page_stats() -> (u64, u64, usize) {
    (
        LARGE_PAGE_ALLOC_COUNT.load(Ordering::Relaxed),
        LARGE_PAGE_FALLBACK_COUNT.load(Ordering::Relaxed),
        LARGE_PAGE_BYTES_USED.load(Ordering::Relaxed),
    )
}

// === Low-4GiB VA Cushion (protects 32-bit title heaps from GPU driver VA sprawl) ===

struct Low4gReserve {
    base_va: Mutex<Option<usize>>,
}

static LOW4G_RESERVE: Low4gReserve = Low4gReserve {
    base_va: Mutex::new(None),
};

impl Low4gReserve {
    fn acquire(&self) {
        let mut held = self.base_va.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_some() {
            return;
        }
        let max_low4g = (u32::MAX as usize) as *mut c_void;
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut::<c_void>(),
            HighestEndingAddress: max_low4g,
            Alignment: 0,
        };
        let mut ext = MEM_EXTENDED_PARAMETER::default();
        ext.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        ext.Anonymous2.Pointer = (&raw mut req).cast();

        for mib in [512usize, 384, 256] {
            // SAFETY: reserves virtual address space only (zero commit charge).
            let ptr = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    mib * ONE_MIB,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                    &mut ext,
                    1,
                )
            };
            if !ptr.is_null() {
                *held = Some(ptr as usize);
                tracing::info!(
                    base = format_args!("{ptr:p}"),
                    mib,
                    "xmem: reserved low-4GiB VA cushion for 32-bit title heaps"
                );
                let _ = large_pages_ready();
                return;
            }
        }
    }

    fn release(&self) -> bool {
        let mut slot = self.base_va.lock().unwrap_or_else(|e| e.into_inner());
        let Some(va) = slot.take() else {
            return false;
        };
        // SAFETY: `va` was returned by `VirtualAlloc2(..., MEM_RESERVE, ...)` above.
        unsafe { VirtualFree(va as *mut c_void, 0, MEM_RELEASE) };
        tracing::info!(
            base = format_args!("{va:#x}"),
            "xmem: released low-4GiB VA cushion to satisfy 32-bit title allocation"
        );
        true
    }
}

/// Reserves a virtual-only cushion below 4 GiB before D3D12 device creation so
/// display drivers cannot fragment or exhaust low 32-bit VA space needed by
/// the title's 32-bit descriptor heaps.
pub fn reserve_low_4g_headroom() {
    LOW4G_RESERVE.acquire();
}

/// Scans `[0, 4 GiB)` via `VirtualQueryEx` to diagnose 32-bit allocation failures.
fn diagnose_low4g_space() {
    let mut cursor = 0usize;
    let ceiling = 1usize << 32;
    let mut largest_gap = 0usize;
    let mut free_sum = 0usize;
    let mut large_blocks = Vec::new();

    while cursor < ceiling {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our own process address space into `mbi`.
        let at = cursor as *const c_void;
        let written = unsafe { VirtualQueryEx(GetCurrentProcess(), at, &mut mbi, MBI_LEN) };
        if written == 0 || mbi.RegionSize == 0 {
            break;
        }
        let next = cursor.saturating_add(mbi.RegionSize).min(ceiling);
        let bytes = next - cursor;
        if mbi.State == MEM_FREE {
            largest_gap = largest_gap.max(bytes);
            free_sum += bytes;
        } else if bytes >= 32 * ONE_MIB {
            large_blocks.push(format!(
                "{cursor:#x}..{next:#x} ({} MiB, state={:#x}, type={:#x})",
                bytes / ONE_MIB,
                mbi.State,
                mbi.Type
            ));
        }
        cursor = next;
    }

    tracing::warn!(
        largest_gap_mb = largest_gap / ONE_MIB,
        total_free_mb = free_sum / ONE_MIB,
        occupied = ?large_blocks,
        "xmem: low-4GiB VA map after 32-bit allocation failure"
    );
}

// === Virtual Memory API (`XMemVirtualAlloc`, `XMemVirtualQuery`) ===

/// Computes inclusive `(min_va, max_va)` bounds allowed by `XMemVirtualAlloc` flags.
///
/// - `XMEM_FLAG_32BIT`: `[0, 4 GiB - 1]`
/// - Otherwise starts at `4 GiB` (protecting low 32-bit VA space) up to `2^bits - 1`,
///   where `bits` defaults to 40 (required by console RT BVH builders) or `47 - field`
///   for non-zero 3-bit width fields at bits `12..15`.
fn compute_va_bounds(xmem_flags: u64) -> (usize, usize) {
    if (xmem_flags & XMEM_FLAG_32BIT) != 0 {
        return (0, u32::MAX as usize);
    }
    let width_field = (xmem_flags >> 12) & 0x7;
    let addr_bits = if width_field == 0 {
        40
    } else {
        47 - width_field
    };
    (1usize << 32, (1usize << addr_bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    req_base: *mut c_void,
    byte_len: usize,
    alloc_type: u32,
    xmem_flags: u64,
    page_prot: u32,
) -> *mut c_void {
    let (base, size, kind, flags, protect) =
        (req_base, byte_len, alloc_type, xmem_flags, page_prot);
    let orig_kind = kind;
    let orig_protect = protect;
    let (min_va, max_va) = compute_va_bounds(flags);

    let mut addr_req = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: min_va as *mut c_void,
        HighestEndingAddress: max_va as *mut c_void,
        Alignment: if (kind & (XMEM_PAGES_2M | XMEM_PAGES_64K_BIT)) == XMEM_PAGES_2M {
            2 * ONE_MIB
        } else {
            0
        },
    };
    let mut host_prot = match protect & WIN32_PROT_MASK {
        0 => PAGE_NOACCESS,
        bits => bits,
    };

    // Uncommitted 64 KiB page reservations accept `XMemMapPhysicalPages` views later,
    // which require Win32 placeholder reservations on PC.
    let is_placeholder = (kind & XMEM_PAGES_64K) == XMEM_PAGES_64K && (kind & MEM_COMMIT) == 0;
    if is_placeholder {
        if (kind & MEM_REPLACE_PLACEHOLDER) != 0 {
            pegasus_gpu::regions::reserved(
                base as usize,
                size,
                orig_kind,
                flags,
                orig_protect,
                true,
            );
            return base;
        }
        host_prot = PAGE_NOACCESS;
    }

    let mut host_kind = kind & !(XMEM_PAGES_2M | XMEM_PAGES_64K_BIT);
    let defer_wc_commit =
        base.is_null() && pegasus_gpu::wcdemand::on_demand(orig_kind, flags, orig_protect);
    if defer_wc_commit {
        host_kind &= !MEM_COMMIT;
    }
    if is_placeholder {
        host_kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }

    let mut ext = MEM_EXTENDED_PARAMETER::default();
    ext.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    ext.Anonymous2.Pointer = (&raw mut addr_req).cast();

    let choose_addr = base.is_null();
    if choose_addr {
        host_kind |= MEM_RESERVE;
        if (host_kind & MEM_RESERVE_PLACEHOLDER) == 0 {
            host_kind |= WIN32_MEM_WRITE_WATCH;
        }
    }

    let ext_ptr = if choose_addr {
        &mut ext as *mut MEM_EXTENDED_PARAMETER
    } else {
        std::ptr::null_mut()
    };
    let ext_count = u32::from(choose_addr);

    // Selective 2 MiB `MEM_LARGE_PAGES` fast-path (Artifact #9B): strictly contiguous,
    // non-placeholder (`!MEM_RESERVE_PLACEHOLDER`), non-GPU-watched, fixed-commit 2 MiB
    // allocations under the 6 GiB cap, with silent zero-error fallback to 4 KiB pages.
    let mut result: *mut c_void = std::ptr::null_mut();
    let mut used_large_pages = false;
    if eligible_for_large_pages(
        choose_addr,
        is_placeholder,
        defer_wc_commit,
        orig_kind,
        host_kind,
        flags,
        host_prot,
        size,
    ) && large_pages_ready()
        && try_reserve_large_page_budget(size, LARGE_PAGE_MAX_TOTAL_BYTES)
    {
        let lp_kind = MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES;
        // SAFETY: `addr_req` outlives `VirtualAlloc2`; `MEM_LARGE_PAGES` is never paired
        // with `MEM_RESERVE_PLACEHOLDER` or `MEM_WRITE_WATCH`.
        result = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                size,
                lp_kind,
                host_prot,
                &mut ext,
                1,
            )
        };
        if !result.is_null() {
            used_large_pages = true;
            let n = LARGE_PAGE_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::debug!(
                va = format_args!("{result:p}"),
                mib = size / ONE_MIB,
                total_lp_mib = LARGE_PAGE_BYTES_USED.load(Ordering::Relaxed) / ONE_MIB,
                allocs = n,
                "xmem: committed 2 MiB MEM_LARGE_PAGES heap"
            );
        } else {
            LARGE_PAGE_BYTES_USED.fetch_sub(size, Ordering::AcqRel);
            LARGE_PAGE_FALLBACK_COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }

    if result.is_null() {
        // SAFETY: sanitized Win32 allocation flags; `addr_req` outlives `VirtualAlloc2`.
        result = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                host_kind,
                host_prot,
                ext_ptr,
                ext_count,
            )
        };
    }
    let _ = used_large_pages;
    if result.is_null() && choose_addr && (flags & XMEM_FLAG_32BIT) != 0 && LOW4G_RESERVE.release()
    {
        // SAFETY: retrying identical constrained 32-bit allocation after freeing cushion.
        result = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                host_kind,
                host_prot,
                &mut ext,
                1,
            )
        };
    }

    if result.is_null() {
        let os_err = std::io::Error::last_os_error();
        tracing::warn!(
            base_va = format_args!("{base:p}"),
            size,
            mib = size / ONE_MIB,
            orig_kind = format_args!("{orig_kind:#x}"),
            host_kind = format_args!("{host_kind:#x}"),
            flags = format_args!("{flags:#x}"),
            min_va = format_args!("{min_va:#x}"),
            max_va = format_args!("{max_va:#x}"),
            error = %os_err,
            "xmem: XMemVirtualAlloc failed"
        );
        if choose_addr && (flags & XMEM_FLAG_32BIT) != 0 {
            diagnose_low4g_space();
        }
        return std::ptr::null_mut();
    }

    let va = result as usize;
    if choose_addr {
        tracing::debug!(
            va = format_args!("{va:#x}"),
            size,
            host_kind = format_args!("{host_kind:#x}"),
            flags = format_args!("{flags:#x}"),
            "xmem: XMemVirtualAlloc reserved host VA range"
        );
    }
    pegasus_gpu::regions::reserved(va, size, orig_kind, flags, orig_protect, !choose_addr);
    if defer_wc_commit {
        pegasus_gpu::wcdemand::reserved(va, size, host_prot);
    }
    if (host_kind & MEM_RESERVE_PLACEHOLDER) != 0 {
        lock_arena().record_reservation(va, size);
    }
    result
}

/// Extended memory query record matching Xbox `XMEM_MEMORY_BASIC_INFORMATION`.
#[repr(C)]
pub struct BasicInformation {
    region_info: MEMORY_BASIC_INFORMATION,
    xmem_flags: u64,
    tag_id: u32,
    tag_bytes: [u8; 4],
}

pub extern "system" fn XMemVirtualQuery(
    proc_handle: HANDLE,
    query_addr: *const c_void,
    out_info: *mut BasicInformation,
) -> BOOL {
    if out_info.is_null() {
        return 0;
    }
    let mut base_mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: Queries virtual memory region info into local `base_mbi`.
    let queried = unsafe { VirtualQueryEx(proc_handle, query_addr, &mut base_mbi, MBI_LEN) };
    if queried == 0 {
        return 0;
    }
    let xmem_flags = if base_mbi.State == MEM_COMMIT {
        XMEM_FLAG_GRAPHICS
    } else {
        0
    };
    let filled = BasicInformation {
        region_info: base_mbi,
        xmem_flags,
        tag_id: 0,
        tag_bytes: [0; 4],
    };
    // SAFETY: `out_info` checked non-null; caller owns writable `BasicInformation`.
    unsafe { out_info.write(filled) };
    1
}

// === General Allocator (`XMemAlloc`, `XMemFree`, Default Fallbacks & Title Hooks) ===

const ATTR_ALIGN_SHIFT: u64 = 24;
const ATTR_32BIT_MASK: u64 = 1 << 33;
const BLOCK_META_BYTES: usize = 2 * size_of::<usize>();

fn build_alloc_layout(size: usize, attributes: u64) -> Option<Layout> {
    let shift = ((attributes >> ATTR_ALIGN_SHIFT) & 0x1F).max(4);
    let align = 1usize.checked_shl(shift as u32)?;
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocHookFn = extern "system" fn(usize, u64) -> *mut c_void;
type FreeHookFn = extern "system" fn(*mut c_void, u64);

fn resolve_title_hooks() -> [usize; 2] {
    static HOOK_TABLE_VA: OnceLock<usize> = OnceLock::new();
    let table_va = match HOOK_TABLE_VA.get() {
        Some(&va) => va,
        None => match crate::runtime::main_image() {
            Some(image_base) => *HOOK_TABLE_VA.get_or_init(|| {
                // SAFETY: `image_base` is a loaded PE module handle and the symbol is NUL-terminated.
                let va = unsafe {
                    GetProcAddress(image_base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |sym| sym as usize);
                tracing::debug!(
                    present = va != 0,
                    "xmem: probed __XMemAllocationHooks__ export"
                );
                va
            }),
            None => 0,
        },
    };
    if table_va == 0 {
        return [0; 2];
    }
    // SAFETY: `__XMemAllocationHooks__` exports two adjacent function pointers `[alloc, free]`.
    unsafe { (table_va as *const [usize; 2]).read() }
}

pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match resolve_title_hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        addr => {
            // SAFETY: title-exported allocator hook matching `XMemAlloc` ABI.
            let hook: AllocHookFn = unsafe { std::mem::transmute(addr) };
            hook(size, attributes)
        }
    }
}

pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match resolve_title_hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        addr => {
            // SAFETY: title-exported free hook matching `XMemFree` ABI.
            let hook: FreeHookFn = unsafe { std::mem::transmute(addr) };
            hook(address, attributes)
        }
    }
}

pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if (attributes & ATTR_32BIT_MASK) != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            XMEM_FLAG_GRAPHICS | XMEM_FLAG_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = build_alloc_layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `layout.size() >= align >= 16 > 0`.
    let raw_mem = unsafe { rust_alloc(layout) };
    if raw_mem.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `raw_mem` spans `align + size` bytes; `align >= BLOCK_META_BYTES`.
    unsafe {
        let user_ptr = raw_mem.add(layout.align());
        user_ptr
            .sub(BLOCK_META_BYTES)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user_ptr.cast()
    }
}

pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: `address` originated from `XMemAllocDefault` with matching attributes.
    unsafe {
        if (attributes & ATTR_32BIT_MASK) != 0 {
            VirtualFree(address, 0, MEM_RELEASE);
            return;
        }
        let user_ptr = address.cast::<u8>();
        let [total_size, align] = user_ptr.sub(BLOCK_META_BYTES).cast::<[usize; 2]>().read();
        rust_dealloc(
            user_ptr.sub(align),
            Layout::from_size_align_unchecked(total_size, align),
        );
    }
}

pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// === Alias Pool Demand-Commit VEH (keeps GPU-only alias pool uncommitted on CPU) ===

static ALIAS_POOL_PAGE_TARGET: AtomicUsize = AtomicUsize::new(0);
static ALIAS_POOL_FAULT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Vectored exception handler that lazily commits 4 KiB pages inside reserved
/// `MEM_MAPPED` views (the GPU-only alias pool) if title code unexpectedly
/// touches them on the CPU.
///
/// Lock-free by construction: `PhysicalArena`'s mutex may be held across
/// `title_memory_remapping` waits, so a VEH handler must never touch it.
unsafe extern "system" fn alias_pool_fault_veh(exc: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: Windows dispatches a valid `EXCEPTION_POINTERS` to VEH callbacks.
    let record = unsafe { &*(*exc).ExceptionRecord };
    let is_av = record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS;
    if !is_av || record.NumberParameters < 2 || record.ExceptionInformation[0] > 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let fault_va = record.ExceptionInformation[1];
    let fault_page = fault_va & !0xFFF;
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries virtual page state of the current process.
    let queried = unsafe { VirtualQuery(fault_page as *const c_void, &mut mbi, MBI_LEN) };
    if queried == 0 || mbi.Type != MEM_MAPPED || mbi.State != MEM_RESERVE {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: commits one reserved 4 KiB page inside a mapped section view.
    let committed = unsafe {
        VirtualAlloc(
            fault_page as *const c_void,
            WIN32_PAGE_4K,
            MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    if committed.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let count = ALIAS_POOL_FAULT_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 8 || count.is_power_of_two() {
        tracing::warn!(
            count,
            fault_va = format_args!("{fault_va:#x}"),
            rip = format_args!("{:#x}", record.ExceptionAddress as usize),
            is_write = record.ExceptionInformation[0] == 1,
            "xmem: CPU touched uncommitted alias-pool page; committed on demand"
        );
    }
    EXCEPTION_CONTINUE_EXECUTION
}

/// Identifies the title's GPU-only alias pool allocation by its 64 KiB page
/// count so its section stays `SEC_RESERVE` (zero host RAM commit) unless
/// accessed on the CPU, where the installed VEH commits individual 4 KiB pages.
pub fn alias_pool_pages(page_count: usize) {
    ALIAS_POOL_PAGE_TARGET.store(page_count, Ordering::Relaxed);
    static INSTALL_VEH: Once = Once::new();
    INSTALL_VEH.call_once(|| {
        // SAFETY: installs process-wide first-chance VEH for reserved alias views.
        unsafe {
            AddVectoredExceptionHandler(1, Some(alias_pool_fault_veh));
        }
    });
}

// === Physical Page Backing Sections & View Coalescing Arena ===

#[derive(Default)]
struct SlotBitmap {
    words: Vec<u64>,
    scan_pos: usize,
}

impl SlotBitmap {
    fn is_free(&self, idx: usize) -> bool {
        ((self.words[idx / 64] >> (idx % 64)) & 1) == 0
    }

    fn claim(&mut self, capacity: usize, preferred: Option<usize>) -> usize {
        if self.words.is_empty() {
            self.words.resize(capacity.div_ceil(64), 0);
        }
        let chosen = match preferred.filter(|&idx| idx < capacity && self.is_free(idx)) {
            Some(idx) => idx,
            None => {
                while self.scan_pos < capacity && !self.is_free(self.scan_pos) {
                    self.scan_pos += 1;
                }
                self.scan_pos.min(capacity.saturating_sub(1))
            }
        };
        self.words[chosen / 64] |= 1u64 << (chosen % 64);
        chosen
    }
}

/// Pagefile-backed Win32 section providing 64 KiB storage slots for a batch of
/// `XMemAllocatePhysicalPages` handles.
struct BackingSection {
    section_handle: HANDLE,
    page_count: usize,
    is_alias_pool: bool,
    /// `true` when created with `SEC_COMMIT` (all views start committed);
    /// `false` when created with `SEC_RESERVE` (pages commit safely on first map).
    precommitted: bool,
    committed_bits: Box<[AtomicU64]>,
    slot_pool: Mutex<SlotBitmap>,
}

// SAFETY: Win32 section handles are process-global kernel objects safe to share across threads.
unsafe impl Send for BackingSection {}
// SAFETY: all interior state is synchronized via atomics or mutex.
unsafe impl Sync for BackingSection {}

impl Drop for BackingSection {
    fn drop(&mut self) {
        // SAFETY: owned section handle; active mapped views hold kernel references independently.
        unsafe { CloseHandle(self.section_handle) };
    }
}

fn create_pagefile_section(byte_len: usize, sec_flags: u32) -> HANDLE {
    let hi = ((byte_len as u64) >> 32) as u32;
    let lo = byte_len as u32;
    // SAFETY: creates an anonymous pagefile-backed mapping object.
    unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | sec_flags,
            hi,
            lo,
            std::ptr::null(),
        )
    }
}

fn format_commit_limit_diagnostic(
    byte_len: usize,
    os_err: &std::io::Error,
    perf: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    use std::fmt::Write;
    let mut text = format!(
        "pegasus: Windows commit limit exceeded while committing {byte_len} bytes of physical pages: {os_err}.\n"
    );
    if let Some(info) = perf {
        let used_mib = info.CommitTotal.saturating_mul(info.PageSize) / ONE_MIB;
        let max_mib = info.CommitLimit.saturating_mul(info.PageSize) / ONE_MIB;
        let _ = writeln!(text, "System commit usage: {used_mib} MiB / {max_mib} MiB.");
    }
    text.push_str(
        "Free system memory or enlarge the Windows paging file, then restart the title.\n",
    );
    text
}

impl BackingSection {
    fn create(page_count: usize, is_alias_pool: bool) -> Option<Arc<Self>> {
        Self::create_with_mode(page_count, is_alias_pool, lazy_commit_enabled())
    }

    fn create_with_mode(
        page_count: usize,
        is_alias_pool: bool,
        use_lazy_commit: bool,
    ) -> Option<Arc<Self>> {
        let byte_len = page_count.checked_mul(PAGE_BYTES).filter(|&b| b > 0)?;
        let (handle, precommitted) = if is_alias_pool || use_lazy_commit {
            let reserved = create_pagefile_section(byte_len, SEC_RESERVE);
            if !reserved.is_null() && !is_alias_pool {
                LAZY_SECTIONS_CREATED.fetch_add(1, Ordering::Relaxed);
                LAZY_RESERVED_BYTES.fetch_add(byte_len as u64, Ordering::Relaxed);
            }
            (reserved, false)
        } else {
            let committed = create_pagefile_section(byte_len, SEC_COMMIT);
            if !committed.is_null() {
                (committed, true)
            } else {
                let err = std::io::Error::last_os_error();
                tracing::warn!(
                    page_count,
                    error = %err,
                    "xmem: SEC_COMMIT section creation failed; falling back to on-map SEC_RESERVE"
                );
                let reserved = create_pagefile_section(byte_len, SEC_RESERVE);
                if !reserved.is_null() {
                    LAZY_SECTIONS_CREATED.fetch_add(1, Ordering::Relaxed);
                    LAZY_RESERVED_BYTES.fetch_add(byte_len as u64, Ordering::Relaxed);
                }
                (reserved, false)
            }
        };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            tracing::warn!(page_count, error = %err, "xmem: CreateFileMappingW failed");
            return None;
        }
        let init_word = if precommitted { u64::MAX } else { 0u64 };
        let word_count = page_count.div_ceil(64);
        let committed_bits: Box<[AtomicU64]> =
            (0..word_count).map(|_| AtomicU64::new(init_word)).collect();
        Some(Arc::new(Self {
            section_handle: handle,
            page_count,
            is_alias_pool,
            precommitted,
            committed_bits,
            slot_pool: Mutex::new(SlotBitmap::default()),
        }))
    }

    fn claim_slot(&self, preferred: Option<usize>) -> usize {
        self.slot_pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .claim(self.page_count, preferred)
    }

    /// Returns the number of 64 KiB slots in this section committed so far.
    #[cfg(test)]
    fn committed_slot_count(&self) -> usize {
        self.committed_bits
            .iter()
            .map(|w| w.load(Ordering::Acquire).count_ones() as usize)
            .sum::<usize>()
            .min(self.page_count)
    }

    /// Commits backing pages for `[first_slot, first_slot + pages)` through `view_va`.
    ///
    /// For `SEC_RESERVE` sections, each mapped view calls `VirtualAlloc(MEM_COMMIT)` on its
    /// mapped span so both native Windows and Wine/Proton mark the view's PTEs committed without
    /// double-charging already-committed section pages or disturbing existing written contents.
    /// Newly committed 64 KiB slots are counted once in `LAZY_COMMITTED_BYTES`.
    fn ensure_committed(&self, view_va: usize, first_slot: usize, byte_len: usize) -> bool {
        if self.is_alias_pool || self.precommitted {
            return true;
        }
        let page_count = byte_len.div_ceil(PAGE_BYTES);
        let slot_range = first_slot..first_slot + page_count;
        // SAFETY: `[view_va, view_va + byte_len)` is a mapped view of this `SEC_RESERVE` section.
        // Calling `VirtualAlloc(MEM_COMMIT)` on already-committed section slots is idempotent:
        // Windows preserves existing written bytes and charges commit only for newly committed pages.
        let ok = unsafe {
            !VirtualAlloc(
                view_va as *const c_void,
                byte_len,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
            .is_null()
        };
        if ok {
            let mut newly_committed_slots = 0u64;
            for idx in slot_range {
                let mask = 1u64 << (idx % 64);
                let prev = self.committed_bits[idx / 64].fetch_or(mask, Ordering::AcqRel);
                if (prev & mask) == 0 {
                    newly_committed_slots += 1;
                }
            }
            if newly_committed_slots != 0 {
                LAZY_COMMITTED_BYTES.fetch_add(
                    newly_committed_slots * (PAGE_BYTES as u64),
                    Ordering::Relaxed,
                );
            }
            return true;
        }
        let os_err = std::io::Error::last_os_error();
        if os_err.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
            let mut perf = PERFORMANCE_INFORMATION {
                cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
                ..Default::default()
            };
            // SAFETY: `perf` is writable and sized by `perf.cb`.
            let has_perf = unsafe { K32GetPerformanceInfo(&mut perf, perf.cb) } != 0;
            if has_perf && perf.PageSize > 0 {
                let page = perf.PageSize as u64;
                let committed = (perf.CommitTotal as u64).saturating_mul(page);
                let limit = (perf.CommitLimit as u64).saturating_mul(page);
                let real_phys = (perf.PhysicalTotal as u64).saturating_mul(page);
                let (sim_committed, sim_limit) = pegasus_core::sim::clamp_commit_for_process(
                    committed,
                    limit,
                    real_phys,
                    pegasus_gpu::process_commit_bytes(),
                );
                perf.CommitTotal = (sim_committed / page) as usize;
                perf.CommitLimit = (sim_limit / page) as usize;
            }
            let diagnosis =
                format_commit_limit_diagnostic(byte_len, &os_err, has_perf.then_some(&perf));
            pegasus_loader::log_crash(&diagnosis);
            return false;
        }
        tracing::warn!(byte_len, error = %os_err, "xmem: VirtualAlloc(MEM_COMMIT) on view failed");
        false
    }
}

#[derive(Clone)]
struct SectionRun {
    section: Arc<BackingSection>,
    slot_start: usize,
}

impl SectionRun {
    fn continues_after(&self, prev: &SectionRun, prev_pages: usize) -> bool {
        Arc::ptr_eq(&self.section, &prev.section) && self.slot_start == prev.slot_start + prev_pages
    }

    fn shifted(&self, delta_pages: usize) -> Self {
        Self {
            section: Arc::clone(&self.section),
            slot_start: self.slot_start + delta_pages,
        }
    }
}

struct PageRecord {
    section: Arc<BackingSection>,
    assigned_slot: Option<usize>,
}

struct MappedRegion {
    byte_len: usize,
    run: SectionRun,
}

/// Best-effort cache of exact Win32 placeholder intervals `[start, start + len)`.
///
/// Used purely to skip redundant `VirtualFree(MEM_PRESERVE_PLACEHOLDER)` splits;
/// any unexpected map/coalesce failure invalidates overlapping entries and falls
/// back to full OS splitting.
#[derive(Default)]
struct PlaceholderCache {
    intervals: BTreeMap<usize, usize>,
}

impl PlaceholderCache {
    fn is_exact(&self, base: usize, len: usize) -> bool {
        self.intervals.get(&base) == Some(&len)
    }

    fn has_start(&self, addr: usize) -> bool {
        self.intervals.contains_key(&addr)
    }

    fn has_end(&self, addr: usize) -> bool {
        self.intervals
            .range(..addr)
            .next_back()
            .is_some_and(|(&start, &len)| start + len == addr)
    }

    fn clear_overlapping(&mut self, base: usize, len: usize) {
        let end = base.saturating_add(len);
        if let Some((&prev_start, &prev_len)) = self.intervals.range(..base).next_back()
            && prev_start + prev_len > base
        {
            self.intervals.remove(&prev_start);
        }
        let victims: Vec<usize> = self.intervals.range(base..end).map(|(&k, _)| k).collect();
        for key in victims {
            self.intervals.remove(&key);
        }
    }

    fn set_exact(&mut self, base: usize, len: usize) {
        self.clear_overlapping(base, len);
        self.intervals.insert(base, len);
    }

    fn apply_split(&mut self, base: usize, len: usize) {
        let end = base + len;
        let enclosing = self
            .intervals
            .range(..=base)
            .next_back()
            .map(|(&s, &l)| (s, s + l))
            .filter(|&(_, s_end)| s_end >= end);
        self.set_exact(base, len);
        if let Some((orig_start, orig_end)) = enclosing {
            if orig_start < base {
                self.intervals.insert(orig_start, base - orig_start);
            }
            if orig_end > end {
                self.intervals.insert(end, orig_end - end);
            }
        }
    }
}

struct PhysicalArena {
    next_pfn: usize,
    pages: HashMap<usize, PageRecord>,
    reservations: BTreeMap<usize, usize>,
    views: BTreeMap<usize, MappedRegion>,
    placeholders: PlaceholderCache,
}

impl Default for PhysicalArena {
    fn default() -> Self {
        Self {
            // Opaque non-zero base PFN.
            next_pfn: 0x10_0000,
            pages: HashMap::new(),
            reservations: BTreeMap::new(),
            views: BTreeMap::new(),
            placeholders: PlaceholderCache::default(),
        }
    }
}

static ARENA: LazyLock<Mutex<PhysicalArena>> =
    LazyLock::new(|| Mutex::new(PhysicalArena::default()));

fn lock_arena() -> MutexGuard<'static, PhysicalArena> {
    ARENA.lock().unwrap_or_else(|e| e.into_inner())
}

impl PhysicalArena {
    fn record_reservation(&mut self, base: usize, len: usize) {
        self.reservations.insert(base, len);
    }

    fn reservation_page_offset(&self, va: usize) -> Option<usize> {
        let (&base, &len) = self.reservations.range(..=va).next_back()?;
        (va < base + len).then(|| (va - base) / PAGE_BYTES)
    }

    /// Lazily binds a physical page handle to a concrete 64 KiB section slot,
    /// preferring `hint` so sequentially mapped pages land adjacently in their
    /// backing section and coalesce into larger Win32 views.
    fn assign_or_get_run(&mut self, pfn: usize, hint: Option<usize>) -> Option<SectionRun> {
        let entry = self.pages.get_mut(&pfn)?;
        let slot_start = match entry.assigned_slot {
            Some(existing) => existing,
            None => {
                let fresh_slot = entry.section.claim_slot(hint);
                entry.assigned_slot = Some(fresh_slot);
                fresh_slot
            }
        };
        Some(SectionRun {
            section: Arc::clone(&entry.section),
            slot_start,
        })
    }

    fn lookup_assigned_run(&self, pfn: usize) -> Option<SectionRun> {
        let entry = self.pages.get(&pfn)?;
        let slot_start = entry.assigned_slot?;
        Some(SectionRun {
            section: Arc::clone(&entry.section),
            slot_start,
        })
    }

    /// Returns `true` if every requested PFN is already mapped at `[base + k*64K]`.
    fn matches_existing_views(&self, base: usize, pfns: &[usize]) -> bool {
        for (idx, &pfn) in pfns.iter().enumerate() {
            let va = base + idx * PAGE_BYTES;
            let Some(expected) = self.lookup_assigned_run(pfn) else {
                return false;
            };
            let hit = self
                .views
                .range(..=va)
                .next_back()
                .filter(|pair| va < *pair.0 + pair.1.byte_len)
                .is_some_and(|(&start, reg)| {
                    Arc::ptr_eq(&reg.run.section, &expected.section)
                        && reg.run.slot_start + (va - start) / PAGE_BYTES == expected.slot_start
                });
            if !hit {
                return false;
            }
        }
        true
    }

    /// Computes `[lo, hi)` covering every existing view that `unmap_views_in_range`
    /// and optional neighbor coalescing may momentarily unmap and remap.
    fn remapping_envelope(
        &self,
        base: usize,
        len: usize,
        expand_neighbors: bool,
    ) -> (usize, usize) {
        let end = base.saturating_add(len);
        if len == 0 {
            return (base, end);
        }
        let mut lo = base;
        let mut hi = end;
        if let Some((&start, reg)) = self.views.range(..=base).next_back()
            && start + reg.byte_len > base
        {
            lo = lo.min(start);
            hi = hi.max(start + reg.byte_len);
        }
        if let Some((&start, reg)) = self.views.range(base + 1..end).next_back() {
            hi = hi.max(start + reg.byte_len);
        }
        if expand_neighbors {
            if let Some((&pred_va, pred)) = self.views.range(..lo).next_back()
                && pred_va + pred.byte_len == lo
                && pred.byte_len < COALESCE_MAX_BYTES
            {
                lo = pred_va;
            }
            if let Some(succ) = self.views.get(&hi)
                && succ.byte_len < COALESCE_MAX_BYTES
            {
                hi += succ.byte_len;
            }
        }
        (lo, hi)
    }

    fn split_single_edge(&mut self, edge_va: usize) -> bool {
        use pegasus_gpu::MapCall;
        let ok = pegasus_gpu::mapping_call_of(
            MapCall::PlaceholderCut,
            // SAFETY: splits placeholder around one 64 KiB boundary page; no-op on non-placeholders.
            || unsafe {
                VirtualFree(
                    edge_va as *mut c_void,
                    PAGE_BYTES,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                ) != 0
            },
            |&succeeded| succeeded,
        );
        if ok {
            self.placeholders.apply_split(edge_va, PAGE_BYTES);
        }
        ok
    }

    fn coalesce_with_edge_hints(&mut self, base: usize, len: usize, skip_edge: [bool; 2]) -> bool {
        use pegasus_gpu::MapCall;
        if !skip_edge[0] {
            let _ = self.split_single_edge(base);
        }
        if !skip_edge[1] {
            let _ = self.split_single_edge(base + len - PAGE_BYTES);
        }
        let coalesced = pegasus_gpu::mapping_call_of(
            MapCall::PlaceholderCut,
            // SAFETY: coalesces adjacent placeholders covering exactly `[base, base + len)`.
            || unsafe {
                VirtualFree(
                    base as *mut c_void,
                    len,
                    MEM_RELEASE | WIN32_MEM_COALESCE_PLACEHOLDERS,
                ) != 0
            },
            |&succeeded| succeeded,
        );
        if coalesced {
            self.placeholders.set_exact(base, len);
        }
        coalesced
    }

    /// Merges placeholders spanning `[base, base + len)` into a single placeholder.
    fn coalesce_placeholder_span(&mut self, base: usize, len: usize) -> bool {
        if self.placeholders.is_exact(base, len) {
            return true;
        }
        let edge_hints = [
            self.placeholders.has_start(base),
            self.placeholders.has_end(base + len),
        ];
        if self.coalesce_with_edge_hints(base, len, edge_hints) {
            return true;
        }
        edge_hints != [false, false] && self.coalesce_with_edge_hints(base, len, [false, false])
    }

    /// Temporarily unmaps a neighbor view back into a placeholder so it can be
    /// merged into a larger contiguous view without changing its visible data.
    fn lift_neighbor_view(&mut self, view_va: usize) {
        let Some(region) = self.views.remove(&view_va) else {
            return;
        };
        pegasus_gpu::title_memory_view_again(view_va, region.byte_len);
        let lift_ok = pegasus_gpu::mapping_call(true, || {
            // SAFETY: unmaps a view created by this arena, preserving its placeholder.
            unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: view_va as *mut c_void,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            }
        }) != 0;
        if lift_ok {
            self.placeholders.set_exact(view_va, region.byte_len);
        }
        pegasus_gpu::title_memory_view_call(false, region.byte_len / PAGE_BYTES, self.views.len());
    }

    /// Maps `run` across `[base, base + len)` by replacing the underlying placeholder(s).
    ///
    /// `fresh_span` marks the sub-range presenting newly mapped pages (GPU guards
    /// invalidated); bytes outside `fresh_span` preserve identical contents across
    /// a view cut or neighbor coalesce.
    fn install_view(
        &mut self,
        base: usize,
        len: usize,
        run: SectionRun,
        fresh_span: (usize, usize),
    ) -> bool {
        let try_map = |section_handle: HANDLE, slot_start: usize| {
            let sec_offset = (slot_start * PAGE_BYTES) as u64;
            let map_flags = MEM_REPLACE_PLACEHOLDER;
            pegasus_gpu::mapping_call(false, || {
                // SAFETY: replaces an exact placeholder matching `[base, base + len)`.
                unsafe {
                    MapViewOfFile3(
                        section_handle,
                        GetCurrentProcess(),
                        base as *const c_void,
                        sec_offset,
                        len,
                        map_flags,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    )
                }
            })
        };

        use pegasus_gpu::{MapCall, mapping_note};
        let mut mapped = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: std::ptr::null_mut(),
        };
        if self.placeholders.is_exact(base, len) {
            mapping_note(4, 1);
            mapped = try_map(run.section.section_handle, run.slot_start);
            if mapped.Value as usize != base {
                mapping_note(5, 1);
                self.placeholders.clear_overlapping(base, len);
            }
        }
        if mapped.Value as usize != base {
            let split_ok = pegasus_gpu::mapping_call_of(
                MapCall::PlaceholderCut,
                // SAFETY: carves `[base, base + len)` out of a surrounding placeholder.
                || unsafe {
                    VirtualFree(
                        base as *mut c_void,
                        len,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    ) != 0
                },
                |&succeeded| succeeded,
            );
            if split_ok {
                self.placeholders.apply_split(base, len);
            }
            mapped = try_map(run.section.section_handle, run.slot_start);
        }
        if mapped.Value as usize != base
            && len > PAGE_BYTES
            && self.coalesce_placeholder_span(base, len)
        {
            mapped = try_map(run.section.section_handle, run.slot_start);
        }
        if mapped.Value as usize != base && len > PAGE_BYTES {
            let pages = len / PAGE_BYTES;
            pegasus_gpu::title_memory_view_short(pegasus_gpu::ShortView::ByPlaceholders, pages);
            for idx in 0..pages {
                let single = run.shifted(idx);
                if !self.install_view(base + idx * PAGE_BYTES, PAGE_BYTES, single, fresh_span) {
                    return false;
                }
            }
            return true;
        }
        if mapped.Value as usize != base {
            tracing::warn!(
                va = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "xmem: MapViewOfFile3 failed for physical page run"
            );
            return false;
        }

        self.placeholders.clear_overlapping(base, len);
        if !run.section.ensure_committed(base, run.slot_start, len) {
            // SAFETY: roll back newly mapped view into a placeholder on commit failure.
            let reverted =
                unsafe { UnmapViewOfFile2(GetCurrentProcess(), mapped, MEM_PRESERVE_PLACEHOLDER) };
            if reverted != 0 {
                self.placeholders.set_exact(base, len);
            }
            return false;
        }

        let dirty_lo = fresh_span.0.clamp(base, base + len);
        let dirty_hi = fresh_span.1.clamp(base, base + len);
        if dirty_lo < dirty_hi {
            pegasus_gpu::title_memory_remapped(dirty_lo, dirty_hi - dirty_lo);
        }
        pegasus_gpu::title_view_mapped(
            base,
            len,
            run.section.section_handle as usize,
            (run.slot_start * PAGE_BYTES) as u64,
        );
        self.views.insert(base, MappedRegion { byte_len: len, run });
        pegasus_gpu::title_memory_view_call(true, len / PAGE_BYTES, self.views.len());
        true
    }

    /// Maps `[base, base + len)` after opportunistically coalescing adjacent views
    /// that continue the same backing section up to [`COALESCE_MAX_BYTES`].
    fn install_view_coalesced(
        &mut self,
        mut base: usize,
        mut len: usize,
        mut run: SectionRun,
    ) -> bool {
        let fresh_span = (base, base + len);
        let mut merged_neighbors = 0usize;

        if let Some((&prev_va, prev)) = self.views.range(..base).next_back()
            && prev_va + prev.byte_len == base
            && prev.byte_len + len <= COALESCE_MAX_BYTES
            && run.continues_after(&prev.run, prev.byte_len / PAGE_BYTES)
        {
            let prev_len = prev.byte_len;
            let prev_run = prev.run.clone();
            self.lift_neighbor_view(prev_va);
            base = prev_va;
            len += prev_len;
            run = prev_run;
            merged_neighbors += 1;
        }

        let right_va = base + len;
        if let Some(next) = self.views.get(&right_va)
            && next.byte_len + len <= COALESCE_MAX_BYTES
            && next.run.continues_after(&run, len / PAGE_BYTES)
        {
            let next_len = next.byte_len;
            self.lift_neighbor_view(right_va);
            len += next_len;
            merged_neighbors += 1;
        }

        if merged_neighbors > 0 {
            pegasus_gpu::title_memory_view_short(pegasus_gpu::ShortView::ByJoin, merged_neighbors);
            let _ = self.coalesce_placeholder_span(base, len);
        }
        self.install_view(base, len, run, fresh_span)
    }

    /// Unmaps `[base, base + len)` back to placeholders, preserving and remapping
    /// any portions of overlapping views that extend outside `[base, base + len)`.
    fn unmap_views_in_range(&mut self, base: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = base + len;
        let mut overlapping = Vec::new();
        if let Some((&start, reg)) = self.views.range(..=base).next_back()
            && start + reg.byte_len > base
        {
            overlapping.push(start);
        }
        overlapping.extend(self.views.range(base + 1..end).map(|(&va, _)| va));

        for view_va in overlapping {
            let Some(region) = self.views.remove(&view_va) else {
                continue;
            };
            let view_end = view_va + region.byte_len;
            let cut_lo = view_va.max(base);
            let cut_hi = view_end.min(end);
            pegasus_gpu::title_memory_remapped(cut_lo, cut_hi - cut_lo);
            if view_va < cut_lo {
                pegasus_gpu::title_memory_view_again(view_va, cut_lo - view_va);
            }
            if cut_hi < view_end {
                pegasus_gpu::title_memory_view_again(cut_hi, view_end - cut_hi);
            }
            let unmap_ok = pegasus_gpu::mapping_call(true, || {
                // SAFETY: unmaps a tracked arena view back into a placeholder.
                unsafe {
                    UnmapViewOfFile2(
                        GetCurrentProcess(),
                        MEMORY_MAPPED_VIEW_ADDRESS {
                            Value: view_va as *mut c_void,
                        },
                        MEM_PRESERVE_PLACEHOLDER,
                    )
                }
            }) != 0;
            if unmap_ok {
                self.placeholders.set_exact(view_va, region.byte_len);
            }
            pegasus_gpu::title_memory_view_call(
                false,
                region.byte_len / PAGE_BYTES,
                self.views.len(),
            );

            let kept_left = base.saturating_sub(view_va);
            let kept_right = view_end.saturating_sub(end);
            if kept_left + kept_right > 0 {
                pegasus_gpu::title_memory_view_cut((kept_left + kept_right) / PAGE_BYTES);
            }
            if kept_left > 0 {
                self.install_view(view_va, kept_left, region.run.clone(), (view_va, view_va));
            }
            if kept_right > 0 {
                let tail_run = region.run.shifted((end - view_va) / PAGE_BYTES);
                self.install_view(end, kept_right, tail_run, (end, end));
            }
        }
    }

    fn collect_mapped_pages(&self, from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) {
        // Start at the view that covers `from`, if one does, else at `from` itself.
        let below = self.views.range(..=from).next_back();
        let start_key = below
            .filter(|pair| *pair.0 + pair.1.byte_len > from)
            .map_or(from, |(&va, _)| va);
        for (&view_va, reg) in self.views.range(start_key..to) {
            let section_key = Arc::as_ptr(&reg.run.section) as usize;
            let limit = (view_va + reg.byte_len).min(to);
            let mut cursor = if view_va < from {
                view_va + (from - view_va).next_multiple_of(PAGE_BYTES)
            } else {
                view_va
            };
            while cursor < limit {
                let slot_idx = reg.run.slot_start + (cursor - view_va) / PAGE_BYTES;
                out.push((cursor, [section_key, slot_idx]));
                cursor += PAGE_BYTES;
            }
        }
    }
}

/// Non-blocking snapshot callback supplied to `pegasus_gpu::regions::mapped_pages_from`.
///
/// Returns `false` if a mapping operation currently owns the arena lock, avoiding
/// lock-order inversion with GPU-side locks.
fn query_mapped_pages_nonblocking(
    from: usize,
    to: usize,
    out: &mut Vec<(usize, [usize; 2])>,
) -> bool {
    let arena = match ARENA.try_lock() {
        Ok(locked) => locked,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => {
            return false;
        }
    };
    arena.collect_mapped_pages(from, to, out);
    true
}

// === Physical Page Exports (`XMemAllocate/Free/Map/MapScatterPhysicalPages`) ===

pub extern "system" fn XMemAllocatePhysicalPages(
    xmem_flags: u64,
    io_count: *mut usize,
    out_pfns: *mut usize,
) -> BOOL {
    let (flags, count, pages) = (xmem_flags, io_count, out_pfns);
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: `count` verified non-null.
    let requested = unsafe { *count };
    // A count whose byte size does not fit fails before anything is asked of the
    // host, and the caller's count is left as it was. Only a host refusal below
    // reports zero pages back through `count`.
    if requested == 0 || requested.checked_mul(PAGE_BYTES).is_none() {
        return 0;
    }
    let is_alias = requested == ALIAS_POOL_PAGE_TARGET.load(Ordering::Relaxed);
    let Some(section) = BackingSection::create(requested, is_alias) else {
        // SAFETY: `count` verified non-null.
        unsafe { count.write(0) };
        return 0;
    };
    tracing::debug!(
        requested,
        is_alias,
        flags = format_args!("{flags:#x}"),
        "xmem: allocated physical page section"
    );
    let mut arena = lock_arena();
    let base_pfn = arena.next_pfn;
    arena.next_pfn += requested * PFN_STRIDE_4K;
    for idx in 0..requested {
        let pfn = base_pfn + idx * PFN_STRIDE_4K;
        arena.pages.insert(
            pfn,
            PageRecord {
                section: Arc::clone(&section),
                assigned_slot: None,
            },
        );
        // SAFETY: caller provides output array with space for `requested` PFNs.
        unsafe { pages.add(idx).write(pfn) };
    }
    1
}

pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut arena = lock_arena();
    for idx in 0..n {
        // SAFETY: caller provides `n` valid PFN entries.
        let pfn = unsafe { *pages.add(idx) };
        arena.pages.remove(&pfn);
    }
    1
}

#[cfg(feature = "diagnostics")]
thread_local! {
    static IN_SCATTER_CALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "diagnostics")]
#[inline(never)]
fn record_mapping_origin(page_count: usize, is_map: bool) {
    use pegasus_gpu::MappingSource;
    let origin = if IN_SCATTER_CALL.get() {
        MappingSource::ScatterPages
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut caller_frame = std::ptr::null_mut();
        // SAFETY: captures one caller return address above `XMemMapPhysicalPages`.
        let captured =
            unsafe { RtlCaptureStackBackTrace(2, 1, &mut caller_frame, std::ptr::null_mut()) } == 1;
        let main_base = crate::runtime::main_image().unwrap_or_default();
        MappingSource::TitleDirect {
            return_at: if captured { caller_frame as usize } else { 0 },
            image_base: main_base,
        }
    };
    pegasus_gpu::mapping_change(origin, is_map, page_count as u64);
}

pub extern "system" fn XMemMapPhysicalPages(
    target_va: *mut c_void,
    page_count: usize,
    pfn_list: *const usize,
) -> *mut c_void {
    let (address, n, pages) = (target_va, page_count, pfn_list);
    use pegasus_gpu::{ShortView, mapping_note};
    let base_va = address as usize;
    let is_map = !pages.is_null();
    #[cfg(feature = "diagnostics")]
    record_mapping_origin(n, is_map);

    let mut arena = lock_arena();
    if is_map && n > 0 {
        // SAFETY: caller passes `n` PFN entries when `pages` is non-null.
        let requested = unsafe { std::slice::from_raw_parts(pages, n) };
        if arena.matches_existing_views(base_va, requested) {
            mapping_note(3, n as u64);
            return base_va as *mut c_void;
        }
    }

    let (env_lo, env_hi) = arena.remapping_envelope(base_va, n * PAGE_BYTES, is_map);
    let _remap_guard = pegasus_gpu::title_memory_remapping(env_lo, env_hi - env_lo);
    arena.unmap_views_in_range(base_va, n * PAGE_BYTES);
    if !is_map {
        return base_va as *mut c_void;
    }

    // SAFETY: caller passes `n` PFN entries.
    let pfns = unsafe { std::slice::from_raw_parts(pages, n) };
    let base_hint = arena.reservation_page_offset(base_va);
    for (offset, &pfn) in pfns.iter().enumerate() {
        let _ = arena.assign_or_get_run(pfn, base_hint.map(|h| h + offset));
    }

    let mut cursor = 0usize;
    while cursor < n {
        let Some(head_run) = arena.lookup_assigned_run(pfns[cursor]) else {
            tracing::warn!(
                pfn = pfns[cursor],
                "xmem: XMemMapPhysicalPages given unknown PFN"
            );
            return std::ptr::null_mut();
        };
        let mut run_pages = 1usize;
        while cursor + run_pages < n {
            let next_pfn = pfns[cursor + run_pages];
            let continues = arena
                .lookup_assigned_run(next_pfn)
                .is_some_and(|r| r.continues_after(&head_run, run_pages));
            if !continues {
                break;
            }
            run_pages += 1;
        }
        if let Some(&breaker_pfn) = pfns.get(cursor + run_pages)
            && let Some(breaker_run) = arena.lookup_assigned_run(breaker_pfn)
        {
            let reason = if Arc::ptr_eq(&breaker_run.section, &head_run.section) {
                ShortView::ByPlacement
            } else {
                ShortView::BySection
            };
            pegasus_gpu::title_memory_view_short(reason, 1);
        }
        if !arena.install_view_coalesced(
            base_va + cursor * PAGE_BYTES,
            run_pages * PAGE_BYTES,
            head_run,
        ) {
            return std::ptr::null_mut();
        }
        cursor += run_pages;
    }
    address
}

pub extern "system" fn XMemMapPhysicalPagesScatter(
    target_vas: *const *mut c_void,
    entry_count: usize,
    pfn_list: *const usize,
) -> BOOL {
    let (addresses, n, pages) = (target_vas, entry_count, pfn_list);
    use pegasus_gpu::mapping_note;
    if addresses.is_null() {
        return 0;
    }
    // SAFETY: caller supplies `n` target VAs and (when non-null) `n` PFNs.
    let va_slice = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(addresses, n) }
    };
    let pfn_slice = if pages.is_null() {
        None
    } else if n == 0 {
        Some(&[][..])
    } else {
        // SAFETY: caller supplies `n` PFN entries.
        Some(unsafe { std::slice::from_raw_parts(pages, n) })
    };
    let is_unmap = |idx: usize| pfn_slice.is_none_or(|slice| slice[idx] == 0);

    #[cfg(feature = "diagnostics")]
    {
        let mut contiguous_runs = 0u64;
        for idx in 0..n {
            let starts_new = idx == 0
                || va_slice[idx] as usize != va_slice[idx - 1] as usize + PAGE_BYTES
                || is_unmap(idx) != is_unmap(idx - 1);
            if starts_new {
                contiguous_runs += 1;
            }
        }
        mapping_note(0, 1);
        mapping_note(1, n as u64);
        mapping_note(2, contiguous_runs);
    }

    #[cfg(feature = "diagnostics")]
    let _scatter_scope = {
        struct ScatterScope;
        impl Drop for ScatterScope {
            fn drop(&mut self) {
                IN_SCATTER_CALL.set(false);
            }
        }
        IN_SCATTER_CALL.set(true);
        ScatterScope
    };

    // Identify entries already backed by the requested PFN so batching never
    // churns unchanged pages.
    let already_valid: Vec<bool> = {
        let arena = lock_arena();
        (0..n)
            .map(|idx| match pfn_slice {
                Some(pfns) if pfns[idx] != 0 => {
                    arena.matches_existing_views(va_slice[idx] as usize, &pfns[idx..idx + 1])
                }
                _ => false,
            })
            .collect()
    };

    let mut pos = 0usize;
    while pos < n {
        if already_valid[pos] {
            mapping_note(3, 1);
            pos += 1;
            continue;
        }
        let clearing = is_unmap(pos);
        let run_start_va = va_slice[pos] as usize;
        let mut batch = 1usize;
        while pos + batch < n
            && !already_valid[pos + batch]
            && va_slice[pos + batch] as usize == run_start_va + batch * PAGE_BYTES
            && is_unmap(pos + batch) == clearing
        {
            batch += 1;
        }
        let pfn_arg = if clearing {
            std::ptr::null()
        } else {
            // SAFETY: `pfn_slice` is `Some` when `!clearing`, and `pos < n`.
            unsafe { pages.add(pos) }
        };
        if XMemMapPhysicalPages(va_slice[pos], batch, pfn_arg).is_null() {
            return 0;
        }
        pos += batch;
    }
    1
}

// === Working Set Budget & System Memory Transfer ===

/// Paired `(limit, used)` memory accounting slot inside `XMEM_WORKING_SET_STATISTICS`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct MemoryBudgetPair {
    pub limit: usize,
    pub used: usize,
}

/// Console `XMEM_WORKING_SET_STATISTICS` ABI structure (`0x50` bytes on x64).
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title: MemoryBudgetPair,
    pub tools: MemoryBudgetPair,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal: MemoryBudgetPair,
    pub tools_gpu_optimal: MemoryBudgetPair,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

const _: () = assert!(size_of::<WorkingSet>() == 0x50);

pub extern "system" fn XMemGetWorkingSetStatistics(
    selector: u32,
    stats_out: *mut WorkingSet,
) -> BOOL {
    if stats_out.is_null() {
        return 0;
    }
    let resident_used = pegasus_gpu::process_resident_private_bytes() as usize;
    let (gpu_optimal, standard) = pegasus_gpu::console::current().title_memory();
    let title_cap = gpu_optimal + standard - TRANSFERRED_BYTES.load(Ordering::Relaxed);
    let stats = WorkingSet {
        title: MemoryBudgetPair {
            limit: title_cap,
            used: resident_used,
        },
        gpu_optimal: MemoryBudgetPair {
            limit: gpu_optimal,
            used: 0,
        },
        ..Default::default()
    };
    static QUERY_COUNT: AtomicU64 = AtomicU64::new(0);
    let seq = QUERY_COUNT.fetch_add(1, Ordering::Relaxed);
    if seq.is_multiple_of(1024) {
        tracing::debug!(
            query = seq + 1,
            which = selector,
            limit_mb = stats.title.limit >> 20,
            used_mb = stats.title.used >> 20,
            "xmem: reported working-set statistics to title"
        );
    }
    // SAFETY: `stats_out` checked non-null; caller owns writable `WorkingSet`.
    unsafe { stats_out.write(stats) };
    1
}

pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const KIND_TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "xmem: XMemTransferMemory invoked");
    if size == 0 {
        return 1;
    }
    if kind != KIND_TITLE_TO_SYSTEM {
        return 0;
    }
    let Some(aligned_bytes) = size.checked_next_multiple_of(2 * ONE_MIB) else {
        return 0;
    };
    let standard_cap = pegasus_gpu::console::current().title_memory().1;
    let mut cur = TRANSFERRED_BYTES.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur
            .checked_add(aligned_bytes)
            .filter(|&v| v <= standard_cap)
        else {
            return 0;
        };
        match TRANSFERRED_BYTES.compare_exchange_weak(
            cur,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return 1,
            Err(observed) => cur = observed,
        }
    }
}

pub(crate) fn module() -> HleModule {
    const XMEM_DLLS: &[&str] = &["xmem.dll"];
    pegasus_gpu::regions::mapped_pages_from(query_mapped_pages_nonblocking);
    let export_list = vec![
        hle_export!(XMemAlloc),
        hle_export!(XMemAllocDefault),
        hle_export!(XMemAllocatePhysicalPages),
        hle_export!(XMemFree),
        hle_export!(XMemFreeDefault),
        hle_export!(XMemFreePhysicalPages),
        hle_export!(XMemGetWorkingSetStatistics),
        hle_export!(XMemIsToolsMemAvailable),
        hle_export!(XMemMapPhysicalPages),
        hle_export!(XMemMapPhysicalPagesScatter),
        hle_export!(XMemTransferMemory),
        hle_export!(XMemVirtualAlloc),
        hle_export!(XMemVirtualQuery),
    ];
    HleModule {
        name: "xmem",
        dlls: XMEM_DLLS,
        exports: export_list,
    }
}

// Unit tests covering physical page allocation, placeholder coalescing, VA bounds, and 2 MiB large-page guards.
#[cfg(test)]
mod xmem_tests {
    use super::*;

    const TEST_RESERVATION_PAGES: usize = 16;

    /// A page count whose byte size overflows fails and leaves the caller's count
    /// alone; a size the host cannot provide fails and reports zero pages.
    #[test]
    fn physical_page_failures_touch_the_count_only_when_the_host_refuses() {
        let mut numbers = [0usize; 4];
        let overflowing = usize::MAX / 2;
        let mut count = overflowing;
        let ok = XMemAllocatePhysicalPages(0, &mut count, numbers.as_mut_ptr());
        assert_eq!(ok, 0);
        assert_eq!(count, overflowing, "the overflowing count was overwritten");

        let mut count = usize::MAX / PAGE_BYTES;
        let ok = XMemAllocatePhysicalPages(0, &mut count, numbers.as_mut_ptr());
        assert_eq!(ok, 0);
        assert_eq!(count, 0, "a refused section reports zero pages");
        assert_eq!(numbers, [0; 4]);
    }

    /// Allocates a 16-page placeholder reservation, splits it at `split_offsets`,
    /// optionally maps a section view starting at `mapped_page`, and seeds `PlaceholderCache`.
    fn setup_placeholder_fixture(
        split_offsets: &[usize],
        cached_entries: &[(usize, usize)],
        mapped_page: Option<usize>,
    ) -> (usize, PhysicalArena) {
        // SAFETY: allocates an isolated placeholder reservation for unit testing.
        let base_va = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                TEST_RESERVATION_PAGES * PAGE_BYTES,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(base_va, 0, "placeholder reservation must succeed");

        let mut prev_page = 0usize;
        for &boundary in split_offsets {
            let chunk_pages = boundary - prev_page;
            let chunk_va = base_va + prev_page * PAGE_BYTES;
            let chunk_len = chunk_pages * PAGE_BYTES;
            // SAFETY: splits `[prev_page, boundary)` from the remaining placeholder.
            let split_ok = unsafe {
                VirtualFree(
                    chunk_va as *mut c_void,
                    chunk_len,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                )
            };
            assert_ne!(split_ok, 0, "fixture split must succeed");
            if mapped_page == Some(prev_page) {
                let sec = create_pagefile_section(chunk_len, SEC_RESERVE);
                assert!(!sec.is_null(), "fixture section creation must succeed");
                // SAFETY: replaces the placeholder just carved out with a test view.
                let view = unsafe {
                    MapViewOfFile3(
                        sec,
                        GetCurrentProcess(),
                        chunk_va as *const c_void,
                        0,
                        chunk_len,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    )
                };
                // SAFETY: view retains kernel reference to section.
                unsafe { CloseHandle(sec) };
                assert_eq!(view.Value as usize, chunk_va);
            }
            prev_page = boundary;
        }

        let mut arena = PhysicalArena::default();
        for &(start_pg, count_pg) in cached_entries {
            arena
                .placeholders
                .intervals
                .insert(base_va + start_pg * PAGE_BYTES, count_pg * PAGE_BYTES);
        }
        (base_va, arena)
    }

    /// Queries the OS for all placeholder/view regions spanning the test reservation
    /// and releases them before returning `(start_page, page_count)` pairs.
    fn inspect_and_release_fixture(base_va: usize) -> Vec<(usize, usize)> {
        let mut layout = Vec::new();
        let end_va = base_va + TEST_RESERVATION_PAGES * PAGE_BYTES;
        let mut cursor = base_va;
        while cursor < end_va {
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: queries our own fixture VA range.
            let at = cursor as *const c_void;
            let queried_bytes =
                unsafe { VirtualQueryEx(GetCurrentProcess(), at, &mut mbi, MBI_LEN) };
            assert!(queried_bytes > 0);
            assert_eq!(mbi.AllocationBase as usize, cursor);
            layout.push(((cursor - base_va) / PAGE_BYTES, mbi.RegionSize / PAGE_BYTES));
            // SAFETY: frees each placeholder or mapped view created by `setup_placeholder_fixture`.
            let freed = unsafe {
                if mbi.Type == MEM_MAPPED {
                    UnmapViewOfFile2(
                        GetCurrentProcess(),
                        MEMORY_MAPPED_VIEW_ADDRESS {
                            Value: cursor as *mut c_void,
                        },
                        0,
                    )
                } else {
                    VirtualFree(cursor as *mut c_void, 0, MEM_RELEASE)
                }
            };
            assert_ne!(freed, 0);
            cursor += mbi.RegionSize;
        }
        layout
    }

    #[test]
    fn placeholder_coalesce_with_cache_matches_unconditional_split() {
        struct Scenario {
            name: &'static str,
            cuts: &'static [usize],
            cached: &'static [(usize, usize)],
            target: (usize, usize),
            obstacle_view: Option<usize>,
        }
        let scenarios = [
            Scenario {
                name: "extend right past lifted prefix",
                cuts: &[2, 6],
                cached: &[(2, 4)],
                target: (2, 5),
                obstacle_view: None,
            },
            Scenario {
                name: "extend left before lifted suffix",
                cuts: &[7, 11],
                cached: &[(7, 4)],
                target: (6, 5),
                obstacle_view: None,
            },
            Scenario {
                name: "bridge gap between two lifted views",
                cuts: &[2, 6, 7, 10],
                cached: &[(2, 4), (7, 3)],
                target: (2, 8),
                obstacle_view: None,
            },
            Scenario {
                name: "cold cache over undivided reservation",
                cuts: &[],
                cached: &[],
                target: (3, 5),
                obstacle_view: None,
            },
            Scenario {
                name: "four adjacent single-page placeholders",
                cuts: &[4, 5, 6, 7, 8],
                cached: &[(4, 1), (5, 1), (6, 1), (7, 1)],
                target: (4, 4),
                obstacle_view: None,
            },
            Scenario {
                name: "stale start boundary in cache recovers cleanly",
                cuts: &[],
                cached: &[(3, 2)],
                target: (3, 5),
                obstacle_view: None,
            },
            Scenario {
                name: "stale end boundary in cache recovers cleanly",
                cuts: &[2],
                cached: &[(2, 6)],
                target: (2, 5),
                obstacle_view: None,
            },
            Scenario {
                name: "both cached boundaries stale recovers cleanly",
                cuts: &[],
                cached: &[(3, 2), (6, 2)],
                target: (3, 5),
                obstacle_view: None,
            },
            Scenario {
                name: "mapped view blocking tail prevents coalesce",
                cuts: &[2, 6, 8],
                cached: &[(2, 4)],
                target: (2, 5),
                obstacle_view: Some(6),
            },
            Scenario {
                name: "mapped view inside cold-cache target prevents coalesce",
                cuts: &[4, 6],
                cached: &[],
                target: (3, 5),
                obstacle_view: Some(4),
            },
        ];

        for sc in scenarios {
            let run_once = |use_hints: bool| {
                let (base_va, mut arena) =
                    setup_placeholder_fixture(sc.cuts, sc.cached, sc.obstacle_view);
                let target_va = base_va + sc.target.0 * PAGE_BYTES;
                let target_len = sc.target.1 * PAGE_BYTES;
                let ok = if use_hints {
                    arena.coalesce_placeholder_span(target_va, target_len)
                } else {
                    arena.coalesce_with_edge_hints(target_va, target_len, [false, false])
                };
                let cache_state: Vec<(usize, usize)> = arena
                    .placeholders
                    .intervals
                    .iter()
                    .map(|(&va, &len)| ((va - base_va) / PAGE_BYTES, len / PAGE_BYTES))
                    .collect();
                (ok, inspect_and_release_fixture(base_va), cache_state)
            };

            let hinted = run_once(true);
            let baseline = run_once(false);
            assert_eq!(hinted, baseline, "mismatch in scenario: {}", sc.name);
            assert_eq!(hinted.0, sc.obstacle_view.is_none(), "{}", sc.name);
            assert_eq!(hinted.1.contains(&sc.target), hinted.0, "{}", sc.name);
            assert_eq!(hinted.2.contains(&sc.target), hinted.0, "{}", sc.name);
        }
    }

    #[test]
    fn placeholder_cache_boundaries_and_splits() {
        let mut cache = PlaceholderCache::default();
        cache.set_exact(4 * PAGE_BYTES, 2 * PAGE_BYTES);
        assert!(cache.has_start(4 * PAGE_BYTES));
        assert!(cache.has_end(6 * PAGE_BYTES));
        assert!(!cache.has_start(5 * PAGE_BYTES));
        assert!(!cache.has_end(5 * PAGE_BYTES));
        // Only the two edges are known: not the page after the end as a start,
        // nor the first or the following page as an end.
        assert!(!cache.has_start(6 * PAGE_BYTES));
        assert!(!cache.has_end(4 * PAGE_BYTES));
        assert!(!cache.has_end(7 * PAGE_BYTES));

        cache.set_exact(6 * PAGE_BYTES, PAGE_BYTES);
        assert!(cache.has_start(6 * PAGE_BYTES));
        assert!(cache.has_end(6 * PAGE_BYTES));
        assert!(cache.has_end(7 * PAGE_BYTES));

        cache.set_exact(10 * PAGE_BYTES, 5 * PAGE_BYTES);
        cache.apply_split(12 * PAGE_BYTES, PAGE_BYTES);
        assert!(cache.is_exact(10 * PAGE_BYTES, 2 * PAGE_BYTES));
        assert!(cache.is_exact(12 * PAGE_BYTES, PAGE_BYTES));
        assert!(cache.is_exact(13 * PAGE_BYTES, 2 * PAGE_BYTES));
    }

    #[test]
    fn va_bounds_and_slot_bitmap_and_default_allocator() {
        assert_eq!(compute_va_bounds(XMEM_FLAG_32BIT), (0, u32::MAX as usize));
        assert_eq!(compute_va_bounds(0), (1usize << 32, (1usize << 40) - 1));
        assert_eq!(
            compute_va_bounds(1 << 12),
            (1usize << 32, (1usize << 46) - 1)
        );
        assert_eq!(
            compute_va_bounds(7 << 12),
            (1usize << 32, (1usize << 40) - 1)
        );

        let mut slots = SlotBitmap::default();
        assert_eq!(slots.claim(8, Some(3)), 3);
        assert_eq!(slots.claim(8, Some(3)), 0);
        assert_eq!(slots.claim(8, None), 1);

        // 256-byte aligned default heap allocation round-trip.
        let attrs = 8u64 << ATTR_ALIGN_SHIFT;
        let ptr = XMemAllocDefault(128, attrs);
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % 256, 0);
        XMemFreeDefault(ptr, attrs);
    }

    #[test]
    fn large_page_guard_rejects_placeholders_graphics_32bit_and_unaligned() {
        let ok_kind = MEM_RESERVE | MEM_COMMIT | XMEM_PAGES_2M;
        let ok_host = MEM_RESERVE | MEM_COMMIT;
        // Eligible: non-placeholder, fixed-commit 2 MiB CPU heap >= 2 MiB aligned.
        assert!(eligible_for_large_pages(
            true,
            false,
            false,
            ok_kind,
            ok_host,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        // Kill List #6: NEVER allow MEM_LARGE_PAGES on VirtualAlloc2 placeholders.
        assert!(!eligible_for_large_pages(
            true,
            true,
            false,
            ok_kind,
            ok_host | MEM_RESERVE_PLACEHOLDER,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            ok_kind,
            ok_host | MEM_RESERVE_PLACEHOLDER,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        // Never disable MEM_WRITE_WATCH on GPU-watched heaps (`XMEM_FLAG_GRAPHICS`).
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            ok_kind,
            ok_host,
            XMEM_FLAG_GRAPHICS,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        // Never allow 64K page flag, reserve-only, deferred WC commit, 32-bit, or < 2 MiB.
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            MEM_RESERVE | MEM_COMMIT | XMEM_PAGES_64K,
            ok_host,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            MEM_RESERVE | XMEM_PAGES_2M,
            MEM_RESERVE,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            true,
            false,
            true,
            ok_kind,
            MEM_RESERVE,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            ok_kind,
            ok_host,
            XMEM_FLAG_32BIT,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            ok_kind,
            ok_host,
            0,
            PAGE_READWRITE,
            ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            true,
            false,
            false,
            ok_kind,
            ok_host,
            0,
            PAGE_READWRITE,
            3 * ONE_MIB
        ));
        assert!(!eligible_for_large_pages(
            false,
            false,
            false,
            ok_kind,
            ok_host,
            0,
            PAGE_READWRITE,
            4 * ONE_MIB
        ));
    }

    #[test]
    fn large_page_budget_enforces_hard_cap() {
        let cap = 8 * ONE_MIB;
        let before = LARGE_PAGE_BYTES_USED.load(Ordering::Relaxed);
        LARGE_PAGE_BYTES_USED.store(0, Ordering::Relaxed);
        assert!(try_reserve_large_page_budget(4 * ONE_MIB, cap));
        assert!(try_reserve_large_page_budget(4 * ONE_MIB, cap));
        assert!(!try_reserve_large_page_budget(2 * ONE_MIB, cap));
        LARGE_PAGE_BYTES_USED.store(before, Ordering::Relaxed);
    }

    #[test]
    fn lazy_commit_env_defaults_on_and_honors_kill_switch() {
        use std::ffi::OsStr;
        assert!(parse_lazy_commit_env(None));
        assert!(parse_lazy_commit_env(Some(OsStr::new("1"))));
        assert!(parse_lazy_commit_env(Some(OsStr::new("true"))));
        assert!(!parse_lazy_commit_env(Some(OsStr::new("0"))));
        assert!(!parse_lazy_commit_env(Some(OsStr::new("off"))));
        assert!(!parse_lazy_commit_env(Some(OsStr::new("FALSE"))));
    }

    #[test]
    fn lazy_commit_section_commits_on_map_zero_inits_and_survives_unmap_remap_and_aliasing() {
        // Create an 8-page (512 KiB) lazy SEC_RESERVE physical section.
        let section = BackingSection::create_with_mode(8, false, true).expect("lazy section");
        assert!(!section.precommitted);
        assert_eq!(
            section.committed_slot_count(),
            0,
            "fresh lazy section must commit 0 pages before any view is mapped"
        );

        let (base_va, mut arena) = setup_placeholder_fixture(&[], &[], None);
        let view_a = base_va;
        let view_b = base_va + 4 * PAGE_BYTES;

        // 1. Map first 2 pages (slots 0..2) at view_a -> commits ONLY 2 of 8 pages.
        let run_01 = SectionRun {
            section: Arc::clone(&section),
            slot_start: 0,
        };
        assert!(arena.install_view(
            view_a,
            2 * PAGE_BYTES,
            run_01.clone(),
            (view_a, view_a + 2 * PAGE_BYTES)
        ));
        assert_eq!(section.committed_slot_count(), 2);

        // Verify zero-init invariant on freshly committed pages and OS state == MEM_COMMIT.
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our live mapped view.
        assert!(unsafe { VirtualQuery(view_a as *const c_void, &mut mbi, MBI_LEN) } > 0);
        assert_eq!(mbi.State, MEM_COMMIT);
        // SAFETY: view_a owns 2 committed 64 KiB pages.
        let slice_a = unsafe { std::slice::from_raw_parts_mut(view_a as *mut u8, 2 * PAGE_BYTES) };
        assert!(
            slice_a.iter().all(|&b| b == 0),
            "freshly committed pages must be zero-initialized"
        );

        // Write distinctive sentinel patterns into both pages.
        slice_a[0] = 0xDE;
        slice_a[1] = 0xAD;
        slice_a[PAGE_BYTES] = 0xBE;
        slice_a[PAGE_BYTES + 1] = 0xEF;

        // 2. Simultaneous alias mapping of slot 0 at view_b sees live writes immediately
        //    and does not double-count committed slots.
        let run_alias = SectionRun {
            section: Arc::clone(&section),
            slot_start: 0,
        };
        assert!(arena.install_view(view_b, PAGE_BYTES, run_alias, (view_b, view_b + PAGE_BYTES)));
        assert_eq!(section.committed_slot_count(), 2);
        // SAFETY: view_b maps committed slot 0.
        let slice_b = unsafe { std::slice::from_raw_parts_mut(view_b as *mut u8, PAGE_BYTES) };
        assert_eq!(&slice_b[..2], &[0xDE, 0xAD]);
        slice_b[2] = 0x42;
        assert_eq!(
            slice_a[2], 0x42,
            "aliased view must share coherent physical backing"
        );

        // 3. Unmap BOTH views, then remap slots 0..3 at view_b -> existing slots 0..2 retain
        //    written bytes while newly mapped slot 2 commits cleanly as zero-initialized!
        arena.unmap_views_in_range(view_a, 2 * PAGE_BYTES);
        arena.unmap_views_in_range(view_b, PAGE_BYTES);
        let run_012 = SectionRun {
            section: Arc::clone(&section),
            slot_start: 0,
        };
        assert!(arena.install_view(
            view_b,
            3 * PAGE_BYTES,
            run_012,
            (view_b, view_b + 3 * PAGE_BYTES)
        ));
        assert_eq!(section.committed_slot_count(), 3);
        // SAFETY: view_b maps committed slots 0..3.
        let remapped = unsafe { std::slice::from_raw_parts(view_b as *const u8, 3 * PAGE_BYTES) };
        assert_eq!(&remapped[..3], &[0xDE, 0xAD, 0x42]);
        assert_eq!(&remapped[PAGE_BYTES..PAGE_BYTES + 2], &[0xBE, 0xEF]);
        assert!(
            remapped[2 * PAGE_BYTES..3 * PAGE_BYTES]
                .iter()
                .all(|&b| b == 0),
            "newly mapped slot 2 must be zero-initialized"
        );

        // Clean up views and test reservation cleanly.
        arena.unmap_views_in_range(view_b, 3 * PAGE_BYTES);
        let _ = inspect_and_release_fixture(base_va);
        let (sections, reserved, committed) = lazy_commit_stats();
        assert!(
            sections >= 1
                && reserved >= 8 * PAGE_BYTES as u64
                && committed >= 3 * PAGE_BYTES as u64
        );
    }
}
