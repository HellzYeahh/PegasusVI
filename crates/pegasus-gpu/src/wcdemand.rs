//! Commits the title's write-combined heap page by page as it is used.
//!
//! Instead of pre-committing the full console worst-case WC heap at startup,
//! `xmem` reserves the virtual span (`on_demand` / `reserved`), and hooks on
//! the title's external-heap allocator commit backing pages on `allocated` and
//! decommit non-overlapping pages on `freeing`.
//!
//! A lock-free vectored exception handler (VEH) serves as a safety backstop
//! if the title or runtime touches a page outside a currently live allocation
//! (mirroring console behavior where freed WC pages remain mapped). It warns
//! for the first eight such pages and counts every one.
//!
//! The commit and decommit counters are updated while the live-allocation
//! table is still locked, so a figure never shows a call the table does not.

use std::{
    collections::BTreeMap,
    sync::{
        Mutex,
        atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use windows_sys::Win32::System::Memory as vm;

const HOST_PAGE_SIZE: usize = 4096;
const PAGE_OFFSET_MASK: usize = HOST_PAGE_SIZE - 1;

struct DemandConfig {
    target_allocator: AtomicUsize,
    span_start: AtomicUsize,
    span_end: AtomicUsize,
    page_protect: AtomicU32,
}

impl DemandConfig {
    const fn empty() -> Self {
        Self {
            target_allocator: AtomicUsize::new(0),
            span_start: AtomicUsize::new(0),
            span_end: AtomicUsize::new(0),
            page_protect: AtomicU32::new(0),
        }
    }

    #[inline]
    fn contains(&self, addr: usize) -> bool {
        let lo = self.span_start.load(Ordering::Acquire);
        let hi = self.span_end.load(Ordering::Relaxed);
        lo != 0 && addr >= lo && addr < hi
    }
}

struct DemandTelemetry {
    committed_now: AtomicU64,
    committed_peak: AtomicU64,
    veh_fault_commits: AtomicU64,
    failed_commits: AtomicU64,
    period_commits: AtomicU64,
    period_commit_ns: AtomicU64,
    period_decommits: AtomicU64,
    period_decommit_ns: AtomicU64,
    last_snapshot_frame: AtomicU64,
}

impl DemandTelemetry {
    const fn zero() -> Self {
        Self {
            committed_now: AtomicU64::new(0),
            committed_peak: AtomicU64::new(0),
            veh_fault_commits: AtomicU64::new(0),
            failed_commits: AtomicU64::new(0),
            period_commits: AtomicU64::new(0),
            period_commit_ns: AtomicU64::new(0),
            period_decommits: AtomicU64::new(0),
            period_decommit_ns: AtomicU64::new(0),
            last_snapshot_frame: AtomicU64::new(0),
        }
    }
}

static CONFIG: DemandConfig = DemandConfig::empty();
static TELEMETRY: DemandTelemetry = DemandTelemetry::zero();
static ALLOC_MAP: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

#[inline]
const fn page_floor(addr: usize) -> usize {
    addr & !PAGE_OFFSET_MASK
}

#[inline]
const fn page_ceil(addr: usize) -> usize {
    addr.next_multiple_of(HOST_PAGE_SIZE)
}

/// Computes the exact page-aligned subrange `[decommit_lo, decommit_hi)` owned
/// exclusively by `[freed_at, freed_at + freed_len)` with no overlap from
/// neighboring allocations `prev_end` and `next_start`.
fn compute_exclusive_decommit_span(
    freed_at: usize,
    freed_len: usize,
    prev_end: usize,
    next_start: usize,
) -> Option<(usize, usize)> {
    let raw_lo = page_floor(freed_at);
    let raw_hi = page_ceil(freed_at + freed_len);
    let safe_lo = raw_lo.max(page_ceil(prev_end));
    let safe_hi = raw_hi.min(page_floor(next_start));
    (safe_lo < safe_hi).then_some((safe_lo, safe_hi))
}

/// Arms demand-paged commitment for the title's write-combined heap allocator object.
pub fn arm(allocator_ptr: usize) {
    CONFIG
        .target_allocator
        .store(allocator_ptr, Ordering::Release);
}

/// Returns `true` when an `XMemVirtualAlloc` call targets the armed WC heap and
/// should be reserved without upfront physical commitment.
pub fn on_demand(mem_kind: u32, alloc_flags: u64, protect_flags: u32) -> bool {
    CONFIG.target_allocator.load(Ordering::Acquire) != 0
        && crate::regions::is_wc_heap(mem_kind, alloc_flags, protect_flags)
}

/// Registers the reserved virtual range `[base, base + size)` and installs the
/// lock-free VEH backstop handler.
pub fn reserved(base: usize, size: usize, host_protect: u32) {
    CONFIG.page_protect.store(host_protect, Ordering::Relaxed);
    CONFIG.span_end.store(base + size, Ordering::Relaxed);
    CONFIG.span_start.store(base, Ordering::Release);
    install_demand_veh();
}

/// Commits pages covering `[addr, addr + size)` when handed out by the armed WC allocator.
pub fn allocated(allocator_ptr: usize, addr: usize, size: usize) {
    if addr == 0
        || allocator_ptr != CONFIG.target_allocator.load(Ordering::Acquire)
        || !CONFIG.contains(addr)
    {
        return;
    }
    let eff_len = size.max(1);
    let commit_lo = page_floor(addr);
    let commit_hi = page_ceil(addr + eff_len);
    let commit_bytes = commit_hi - commit_lo;

    let mut table = ALLOC_MAP.lock().unwrap_or_else(|p| p.into_inner());
    table.insert(addr, eff_len);

    let t0 = Instant::now();
    let prot = CONFIG.page_protect.load(Ordering::Relaxed);
    // SAFETY: `[commit_lo, commit_hi)` lies inside our reserved WC heap span.
    let ptr =
        unsafe { vm::VirtualAlloc(commit_lo as *const _, commit_bytes, vm::MEM_COMMIT, prot) };
    let dt_ns = t0.elapsed().as_nanos() as u64;

    TELEMETRY
        .period_commit_ns
        .fetch_add(dt_ns, Ordering::Relaxed);
    TELEMETRY.period_commits.fetch_add(1, Ordering::Relaxed);
    if ptr.is_null() {
        let os_err = std::io::Error::last_os_error();
        TELEMETRY.failed_commits.fetch_add(1, Ordering::Relaxed);
        tracing::error!(
            addr = format_args!("{addr:#x}"),
            size = eff_len,
            error = %os_err,
            "wcdemand: VirtualAlloc(MEM_COMMIT) failed"
        );
        return;
    }
    let updated = TELEMETRY
        .committed_now
        .fetch_add(commit_bytes as u64, Ordering::Relaxed)
        + commit_bytes as u64;
    TELEMETRY
        .committed_peak
        .fetch_max(updated, Ordering::Relaxed);
    drop(table);
}

/// Decommits pages exclusively owned by the allocation at `addr` before the
/// title's external-heap allocator recycles the address range.
pub fn freeing(allocator_ptr: usize, addr: usize) {
    if addr == 0
        || allocator_ptr != CONFIG.target_allocator.load(Ordering::Acquire)
        || !CONFIG.contains(addr)
    {
        return;
    }
    let mut table = ALLOC_MAP.lock().unwrap_or_else(|p| p.into_inner());
    let Some(eff_len) = table.remove(&addr) else {
        return;
    };
    let prev_end = table
        .range(..addr)
        .next_back()
        .map_or(0, |(&lo, &len)| lo + len);
    let next_start = table.range(addr..).next().map_or(usize::MAX, |(&lo, _)| lo);
    let spanned_bytes = (page_ceil(addr + eff_len) - page_floor(addr)) as u64;
    TELEMETRY
        .committed_now
        .fetch_sub(spanned_bytes, Ordering::Relaxed);

    if let Some((decommit_lo, decommit_hi)) =
        compute_exclusive_decommit_span(addr, eff_len, prev_end, next_start)
    {
        let t0 = Instant::now();
        // SAFETY: whole pages within our reserved WC heap not overlapping any live allocation;
        // held under `ALLOC_MAP` before the title allocator reclaims the range.
        unsafe {
            vm::VirtualFree(
                decommit_lo as *mut _,
                decommit_hi - decommit_lo,
                vm::MEM_DECOMMIT,
            );
        }
        let dt_ns = t0.elapsed().as_nanos() as u64;
        TELEMETRY
            .period_decommit_ns
            .fetch_add(dt_ns, Ordering::Relaxed);
        TELEMETRY.period_decommits.fetch_add(1, Ordering::Relaxed);
    }
    drop(table);
}

/// Returns cumulative WC demand-commit totals `[now_bytes, peak_bytes, veh_pages, refused]`
/// and per-frame rates `[commits, commit_ms, decommits, decommit_ms]`, or `None` when
/// the WC heap is pre-committed upfront.
pub(crate) fn demand_figures() -> Option<([u64; 4], [f64; 4])> {
    if CONFIG.span_start.load(Ordering::Acquire) == 0 {
        return None;
    }
    let frame_now = crate::queue::presented();
    let prev_frame = TELEMETRY
        .last_snapshot_frame
        .swap(frame_now, Ordering::Relaxed);
    let frame_delta = frame_now.saturating_sub(prev_frame).max(1) as f64;

    let rates = [
        TELEMETRY.period_commits.swap(0, Ordering::Relaxed) as f64 / frame_delta,
        TELEMETRY.period_commit_ns.swap(0, Ordering::Relaxed) as f64 / (1e6 * frame_delta),
        TELEMETRY.period_decommits.swap(0, Ordering::Relaxed) as f64 / frame_delta,
        TELEMETRY.period_decommit_ns.swap(0, Ordering::Relaxed) as f64 / (1e6 * frame_delta),
    ];
    let totals = [
        TELEMETRY.committed_now.load(Ordering::Relaxed),
        TELEMETRY.committed_peak.load(Ordering::Relaxed),
        TELEMETRY.veh_fault_commits.load(Ordering::Relaxed),
        TELEMETRY.failed_commits.load(Ordering::Relaxed),
    ];
    Some((totals, rates))
}

/// Installs the lock-free VEH backstop handler once.
fn install_demand_veh() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };

    unsafe extern "system" fn commit_on_fault(ptrs: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: OS passes valid exception record. The handler takes no lock.
        let rec = unsafe { &*(*ptrs).ExceptionRecord };
        if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || rec.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let access_kind = rec.ExceptionInformation[0];
        let fault_addr = rec.ExceptionInformation[1];
        if access_kind > 1 || !CONFIG.contains(fault_addr) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page_addr = page_floor(fault_addr);
        let prot = CONFIG.page_protect.load(Ordering::Relaxed);
        // SAFETY: commits a single page inside the reserved WC heap span.
        let committed = unsafe {
            vm::VirtualAlloc(page_addr as *const _, HOST_PAGE_SIZE, vm::MEM_COMMIT, prot)
        };
        if committed.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // The first eight are worth a line each; the rest only a count.
        let earlier = TELEMETRY.veh_fault_commits.fetch_add(1, Ordering::Relaxed);
        if earlier < 8 {
            tracing::warn!(
                at = format_args!("{fault_addr:#x}"),
                code = format_args!("{:#x}", rec.ExceptionAddress as usize),
                write = access_kind == 1,
                "wcdemand: access outside a live allocation; page committed on fault"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }

    static HANDLER_ONCE: std::sync::Once = std::sync::Once::new();
    HANDLER_ONCE.call_once(|| {
        // SAFETY: registers a minimal lock-free page-commit VEH scoped strictly to `CONFIG`.
        unsafe {
            AddVectoredExceptionHandler(1, Some(commit_on_fault));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusive_decommit_respects_shared_boundary_pages() {
        // Single isolated 8 KiB allocation spanning pages [0x10000, 0x12000).
        assert_eq!(
            compute_exclusive_decommit_span(0x10000, 0x2000, 0, usize::MAX),
            Some((0x10000, 0x12000)),
        );
        // Neighbor below touches inside page 0x10000 -> only second page 0x11000..0x12000 freed.
        assert_eq!(
            compute_exclusive_decommit_span(0x10200, 0x1800, 0x10100, usize::MAX),
            Some((0x11000, 0x12000)),
        );
        // Neighbors on both sides share the only page -> nothing decommitted.
        assert_eq!(
            compute_exclusive_decommit_span(0x10400, 0x400, 0x10200, 0x10900),
            None,
        );
        // Neighbor above starts cleanly at 0x12000 -> full 0x10000..0x12000 freed.
        assert_eq!(
            compute_exclusive_decommit_span(0x10000, 0x2000, 0x0F000, 0x12000),
            Some((0x10000, 0x12000)),
        );
    }
}

#[cfg(test)]
mod old_edges {
    use super::*;

    fn panics<R>(work: impl FnOnce() -> R) -> Result<R, ()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(|_| ())
    }

    /// Whether this build checks integer overflow (debug and test builds
    /// do, `--release` does not).
    fn overflow_checked() -> bool {
        panics(|| std::hint::black_box(u64::MAX) + std::hint::black_box(1)).is_err()
    }

    /// As the old code (read): the end of a freed allocation is a plain sum.
    #[test]
    fn a_freed_end_past_the_address_space_overflows() {
        assert_eq!(
            compute_exclusive_decommit_span(0x10_0000, 0x3000, 0, usize::MAX),
            Some((0x10_0000, 0x10_3000))
        );
        let over = panics(|| compute_exclusive_decommit_span(usize::MAX - 10, 20, 0, usize::MAX));
        if overflow_checked() {
            assert!(over.is_err());
        } else {
            // The sum wraps to 9, whose page end is below the start.
            assert_eq!(over, Ok(None));
        }
    }
}
