//! Commits the title's write-combined heap page by page as it is used, backed
//! by a bounded `64 MiB` committed-page Keep-LRU.
//!
//! Instead of pre-committing the full console worst-case WC heap at startup,
//! `xmem` reserves the virtual span (`on_demand` / `reserved`), and hooks on
//! the title's external-heap allocator commit backing pages on `allocated` and
//! recycle freed exclusive pages into a bounded `64 MiB` Keep-LRU on `freeing`.
//!
//! Keeping up to `64 MiB` of recently freed WC pages committed avoids hammering
//! `VirtualAlloc`/`VirtualFree` and eliminates cross-core OS page-table
//! shootdown hitches during high-speed world streaming, while strictly capping
//! idle WC commit overhead and flushing immediately under host commit pressure.
//!
//! A lock-free vectored exception handler (VEH) serves as a safety backstop
//! if the title or runtime touches a page outside a currently live allocation
//! (mirroring console behavior where freed WC pages remain mapped). It warns
//! for the first eight such pages and counts every one.
//!
//! The commit, Keep-LRU, and decommit counters are updated while the state
//! table is still locked, so telemetry never diverges from live page state.

use std::{
    collections::BTreeMap,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

use windows_sys::Win32::System::Memory as vm;

const HOST_PAGE_SIZE: usize = 4096;
const PAGE_OFFSET_MASK: usize = HOST_PAGE_SIZE - 1;
/// Default bounded Keep-LRU capacity (`64 MiB`) retaining recently freed WC pages
/// committed for zero-syscall reuse without OS TLB shootdowns.
pub(crate) const KEEP_LRU_DEFAULT_BYTES: usize = 64 << 20;
const KEEP_LRU_MAX_BYTES: usize = 512 << 20;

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
    lru_hits: AtomicU64,
    lru_hit_bytes: AtomicU64,
    lru_misses: AtomicU64,
    lru_cached_bytes: AtomicU64,
    lru_evictions: AtomicU64,
    lru_evicted_bytes: AtomicU64,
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
            lru_hits: AtomicU64::new(0),
            lru_hit_bytes: AtomicU64::new(0),
            lru_misses: AtomicU64::new(0),
            lru_cached_bytes: AtomicU64::new(0),
            lru_evictions: AtomicU64::new(0),
            lru_evicted_bytes: AtomicU64::new(0),
        }
    }
}

/// Cumulative telemetry snapshot for the bounded `64 MiB` WC Keep-LRU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KeepLruStats {
    pub(crate) hits: u64,
    pub(crate) hit_bytes: u64,
    pub(crate) misses: u64,
    pub(crate) cached_bytes: u64,
    pub(crate) evictions: u64,
    pub(crate) evicted_bytes: u64,
}

/// Disjoint page-aligned LRU cache of committed write-combined spans awaiting
/// zero-syscall reuse or oldest-first `MEM_DECOMMIT` eviction above capacity.
struct KeepLru {
    /// Disjoint committed spans `[lo, hi)` with their recency stamp.
    by_addr: BTreeMap<usize, (usize, u64)>,
    /// Recency index `(stamp, lo)` enabling O(log n) oldest-first eviction.
    by_age: BTreeMap<(u64, usize), ()>,
    cached_bytes: usize,
    next_stamp: u64,
}

impl KeepLru {
    const fn new() -> Self {
        Self {
            by_addr: BTreeMap::new(),
            by_age: BTreeMap::new(),
            cached_bytes: 0,
            next_stamp: 1,
        }
    }

    #[inline]
    fn alloc_stamp(&mut self) -> u64 {
        let s = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1).max(1);
        s
    }

    #[inline]
    fn cached_bytes(&self) -> usize {
        self.cached_bytes
    }

    fn insert_raw(&mut self, lo: usize, hi: usize, stamp: u64) {
        debug_assert!(lo < hi && (lo & PAGE_OFFSET_MASK) == 0 && (hi & PAGE_OFFSET_MASK) == 0);
        self.by_addr.insert(lo, (hi, stamp));
        self.by_age.insert((stamp, lo), ());
        self.cached_bytes += hi - lo;
    }

    fn remove_raw(&mut self, lo: usize) -> Option<(usize, u64)> {
        let (hi, stamp) = self.by_addr.remove(&lo)?;
        self.by_age.remove(&(stamp, lo));
        self.cached_bytes = self.cached_bytes.saturating_sub(hi - lo);
        Some((hi, stamp))
    }

    /// Carves `[req_lo, req_hi)` out of any overlapping cached committed spans.
    ///
    /// Returns `(missing_gaps, hit_bytes)` where `missing_gaps` are the sorted,
    /// disjoint page-aligned subranges inside `[req_lo, req_hi)` NOT present in
    /// the Keep-LRU (and therefore requiring `VirtualAlloc(MEM_COMMIT)`).
    fn take_overlaps(&mut self, req_lo: usize, req_hi: usize) -> (Vec<(usize, usize)>, usize) {
        if req_lo >= req_hi {
            return (Vec::new(), 0);
        }
        let mut overlapping: Vec<(usize, usize, u64)> = Vec::new();
        if let Some((&prev_lo, &(prev_hi, prev_stamp))) = self.by_addr.range(..req_lo).next_back()
            && prev_hi > req_lo
        {
            overlapping.push((prev_lo, prev_hi, prev_stamp));
        }
        for (&lo, &(hi, stamp)) in self.by_addr.range(req_lo..req_hi) {
            overlapping.push((lo, hi, stamp));
        }
        if overlapping.is_empty() {
            return (vec![(req_lo, req_hi)], 0);
        }

        let mut missing_gaps = Vec::new();
        let mut cursor = req_lo;
        let mut hit_bytes = 0usize;

        for (lo, hi, stamp) in overlapping {
            let _ = self.remove_raw(lo);
            if lo > cursor {
                missing_gaps.push((cursor, lo.min(req_hi)));
            }
            let ov_lo = lo.max(req_lo);
            let ov_hi = hi.min(req_hi);
            if ov_hi > ov_lo {
                hit_bytes += ov_hi - ov_lo;
                cursor = cursor.max(ov_hi);
            }
            // Preserve leading/trailing remainders with their original age stamp.
            if lo < req_lo {
                self.insert_raw(lo, req_lo, stamp);
            }
            if hi > req_hi {
                self.insert_raw(req_hi, hi, stamp);
            }
        }
        if cursor < req_hi {
            missing_gaps.push((cursor, req_hi));
        }
        (missing_gaps, hit_bytes)
    }

    /// Inserts newly freed committed span `[lo, hi)` (coalescing direct neighbors)
    /// and evicts oldest spans until `cached_bytes <= cap_bytes`.
    fn insert_and_evict(&mut self, lo: usize, hi: usize, cap_bytes: usize) -> Vec<(usize, usize)> {
        if lo >= hi {
            return Vec::new();
        }
        let cap = cap_bytes & !PAGE_OFFSET_MASK;
        if cap == 0 {
            let mut evicted = self.trim_to(0);
            evicted.push((lo, hi));
            return evicted;
        }

        // Strip any stale overlap defensively before coalescing neighbors.
        let _ = self.take_overlaps(lo, hi);

        let mut merged_lo = lo;
        let mut merged_hi = hi;

        if let Some((&prev_lo, &(prev_hi, _))) = self.by_addr.range(..merged_lo).next_back()
            && prev_hi == merged_lo
        {
            let _ = self.remove_raw(prev_lo);
            merged_lo = prev_lo;
        }
        if let Some(&(next_hi, _)) = self.by_addr.get(&merged_hi) {
            let _ = self.remove_raw(merged_hi);
            merged_hi = next_hi;
        }

        let stamp = self.alloc_stamp();
        self.insert_raw(merged_lo, merged_hi, stamp);
        self.trim_to(cap)
    }

    /// Evicts oldest committed spans until `cached_bytes <= max_bytes`.
    fn trim_to(&mut self, max_bytes: usize) -> Vec<(usize, usize)> {
        let cap = max_bytes & !PAGE_OFFSET_MASK;
        let mut evicted = Vec::new();
        while self.cached_bytes > cap {
            let Some(((stamp, lo), ())) = self.by_age.pop_first() else {
                self.cached_bytes = 0;
                break;
            };
            let Some((hi, _)) = self.by_addr.remove(&lo) else {
                continue;
            };
            let span_len = hi - lo;
            self.cached_bytes = self.cached_bytes.saturating_sub(span_len);
            let excess = (self.cached_bytes + span_len).saturating_sub(cap);
            if span_len <= excess {
                evicted.push((lo, hi));
            } else {
                let trim_len = excess.next_multiple_of(HOST_PAGE_SIZE).min(span_len);
                let split_at = lo + trim_len;
                evicted.push((lo, split_at));
                if split_at < hi {
                    self.insert_raw(split_at, hi, stamp);
                }
            }
        }
        evicted
    }
}

struct DemandState {
    live: BTreeMap<usize, usize>,
    keep_lru: KeepLru,
}

impl DemandState {
    const fn new() -> Self {
        Self {
            live: BTreeMap::new(),
            keep_lru: KeepLru::new(),
        }
    }
}

fn parse_keep_lru_cap(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => KEEP_LRU_DEFAULT_BYTES,
        Some(val) => match val.parse::<usize>() {
            Ok(mb) => mb.saturating_mul(1 << 20).min(KEEP_LRU_MAX_BYTES),
            Err(_) => KEEP_LRU_DEFAULT_BYTES,
        },
    }
}

fn keep_lru_cap_bytes() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_WC_KEEP_LRU_MB").ok();
        let cap = parse_keep_lru_cap(raw.as_deref());
        tracing::info!(
            cap_mb = cap >> 20,
            "wcdemand: bounded write-combined Keep-LRU configured"
        );
        cap
    })
}

#[inline]
fn effective_keep_lru_cap() -> usize {
    if crate::resident::host_memory_pressure() == crate::resident::Pressure::EmergencyEvict {
        0
    } else {
        keep_lru_cap_bytes()
    }
}

static CONFIG: DemandConfig = DemandConfig::empty();
static TELEMETRY: DemandTelemetry = DemandTelemetry::zero();
static ALLOC_STATE: Mutex<DemandState> = Mutex::new(DemandState::new());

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

/// Commits pages covering `[addr, addr + size)` when handed out by the armed WC allocator,
/// recycling already-committed pages from the bounded `64 MiB` Keep-LRU without OS syscalls.
pub fn allocated(allocator_ptr: usize, addr: usize, size: usize) {
    if addr == 0
        || allocator_ptr != CONFIG.target_allocator.load(Ordering::Acquire)
        || !CONFIG.contains(addr)
    {
        return;
    }
    let eff_len = size.max(1);

    let mut state = ALLOC_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let prev_end = state
        .live
        .range(..addr)
        .next_back()
        .map_or(0, |(&lo, &len)| lo + len);
    let next_start = state
        .live
        .range(addr.saturating_add(1)..)
        .next()
        .map_or(usize::MAX, |(&lo, _)| lo);
    state.live.insert(addr, eff_len);

    // Pages shared with adjacent live allocations are already committed; only
    // exclusive newly-spanned pages need checking against the Keep-LRU / OS.
    let Some((need_lo, need_hi)) =
        compute_exclusive_decommit_span(addr, eff_len, prev_end, next_start)
    else {
        drop(state);
        return;
    };

    let (missing_gaps, hit_bytes) = state.keep_lru.take_overlaps(need_lo, need_hi);
    TELEMETRY
        .lru_cached_bytes
        .store(state.keep_lru.cached_bytes() as u64, Ordering::Relaxed);
    if hit_bytes > 0 {
        TELEMETRY.lru_hits.fetch_add(1, Ordering::Relaxed);
        TELEMETRY
            .lru_hit_bytes
            .fetch_add(hit_bytes as u64, Ordering::Relaxed);
    }
    if !missing_gaps.is_empty() {
        TELEMETRY.lru_misses.fetch_add(1, Ordering::Relaxed);
        let prot = CONFIG.page_protect.load(Ordering::Relaxed);
        let t0 = Instant::now();
        let mut committed_now_delta = 0u64;
        for (gap_lo, gap_hi) in missing_gaps {
            let gap_bytes = gap_hi - gap_lo;
            // SAFETY: `[gap_lo, gap_hi)` lies inside our reserved WC heap span.
            let ptr =
                unsafe { vm::VirtualAlloc(gap_lo as *const _, gap_bytes, vm::MEM_COMMIT, prot) };
            TELEMETRY.period_commits.fetch_add(1, Ordering::Relaxed);
            if ptr.is_null() {
                let os_err = std::io::Error::last_os_error();
                TELEMETRY.failed_commits.fetch_add(1, Ordering::Relaxed);
                tracing::error!(
                    addr = format_args!("{gap_lo:#x}"),
                    size = gap_bytes,
                    error = %os_err,
                    "wcdemand: VirtualAlloc(MEM_COMMIT) failed"
                );
            } else {
                committed_now_delta += gap_bytes as u64;
            }
        }
        let dt_ns = t0.elapsed().as_nanos() as u64;
        TELEMETRY
            .period_commit_ns
            .fetch_add(dt_ns, Ordering::Relaxed);
        if committed_now_delta != 0 {
            let updated = TELEMETRY
                .committed_now
                .fetch_add(committed_now_delta, Ordering::Relaxed)
                + committed_now_delta;
            TELEMETRY
                .committed_peak
                .fetch_max(updated, Ordering::Relaxed);
        }
    }
    drop(state);
}

fn decommit_evicted_spans(evicted: &[(usize, usize)]) -> usize {
    if evicted.is_empty() {
        return 0;
    }
    let t0 = Instant::now();
    let mut decommitted = 0usize;
    for &(ev_lo, ev_hi) in evicted {
        let len = ev_hi - ev_lo;
        // SAFETY: whole pages within our reserved WC heap not overlapping any live
        // allocation; held under `ALLOC_STATE` before the title allocator reclaims the range.
        unsafe {
            vm::VirtualFree(ev_lo as *mut _, len, vm::MEM_DECOMMIT);
        }
        decommitted += len;
        TELEMETRY.period_decommits.fetch_add(1, Ordering::Relaxed);
    }
    let dt_ns = t0.elapsed().as_nanos() as u64;
    TELEMETRY
        .period_decommit_ns
        .fetch_add(dt_ns, Ordering::Relaxed);
    TELEMETRY
        .lru_evictions
        .fetch_add(evicted.len() as u64, Ordering::Relaxed);
    TELEMETRY
        .lru_evicted_bytes
        .fetch_add(decommitted as u64, Ordering::Relaxed);
    let _ = TELEMETRY
        .committed_now
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            Some(cur.saturating_sub(decommitted as u64))
        });
    decommitted
}

/// Retires pages exclusively owned by the allocation at `addr` into the bounded
/// `64 MiB` Keep-LRU before the title's external-heap allocator recycles the
/// address range, decommitting only oldest pages exceeding capacity.
pub fn freeing(allocator_ptr: usize, addr: usize) {
    if addr == 0
        || allocator_ptr != CONFIG.target_allocator.load(Ordering::Acquire)
        || !CONFIG.contains(addr)
    {
        return;
    }
    let mut state = ALLOC_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(eff_len) = state.live.remove(&addr) else {
        return;
    };
    let prev_end = state
        .live
        .range(..addr)
        .next_back()
        .map_or(0, |(&lo, &len)| lo + len);
    let next_start = state
        .live
        .range(addr..)
        .next()
        .map_or(usize::MAX, |(&lo, _)| lo);

    if let Some((free_lo, free_hi)) =
        compute_exclusive_decommit_span(addr, eff_len, prev_end, next_start)
    {
        let cap = effective_keep_lru_cap();
        let evicted = state.keep_lru.insert_and_evict(free_lo, free_hi, cap);
        TELEMETRY
            .lru_cached_bytes
            .store(state.keep_lru.cached_bytes() as u64, Ordering::Relaxed);
        let _ = decommit_evicted_spans(&evicted);
    }
    drop(state);
}

/// Immediately trims the WC Keep-LRU down to `max_bytes` (e.g. `0` under host
/// commit emergency pressure), returning total bytes decommitted.
pub(crate) fn trim_keep_lru(max_bytes: usize) -> usize {
    if CONFIG.span_start.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut state = ALLOC_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let evicted = state.keep_lru.trim_to(max_bytes);
    TELEMETRY
        .lru_cached_bytes
        .store(state.keep_lru.cached_bytes() as u64, Ordering::Relaxed);
    let freed = decommit_evicted_spans(&evicted);
    drop(state);
    freed
}

/// Returns cumulative telemetry for the bounded `64 MiB` WC Keep-LRU.
pub(crate) fn keep_lru_stats() -> KeepLruStats {
    KeepLruStats {
        hits: TELEMETRY.lru_hits.load(Ordering::Relaxed),
        hit_bytes: TELEMETRY.lru_hit_bytes.load(Ordering::Relaxed),
        misses: TELEMETRY.lru_misses.load(Ordering::Relaxed),
        cached_bytes: TELEMETRY.lru_cached_bytes.load(Ordering::Relaxed),
        evictions: TELEMETRY.lru_evictions.load(Ordering::Relaxed),
        evicted_bytes: TELEMETRY.lru_evicted_bytes.load(Ordering::Relaxed),
    }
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

    #[test]
    fn keep_lru_recycles_within_64mb_and_evicts_oldest_first_above_cap() {
        assert_eq!(KEEP_LRU_DEFAULT_BYTES, 64 << 20);
        assert_eq!(parse_keep_lru_cap(None), KEEP_LRU_DEFAULT_BYTES);
        assert_eq!(parse_keep_lru_cap(Some("0")), 0);
        assert_eq!(parse_keep_lru_cap(Some("64")), 64 << 20);

        let mut lru = KeepLru::new();
        let cap = 64 << 20;
        let base = 0x1_0000_0000usize;
        let chunk = 16 << 20;

        // Four 16 MiB freed spans fill the 64 MiB Keep-LRU with zero evictions.
        for i in 0..4 {
            let lo = base + i * (chunk + HOST_PAGE_SIZE); // intentionally non-adjacent
            let evicted = lru.insert_and_evict(lo, lo + chunk, cap);
            assert!(evicted.is_empty(), "span {i} must stay within 64 MiB cap");
        }
        assert_eq!(lru.cached_bytes(), 64 << 20);

        // Re-allocating the middle 8 MiB of span 1 hits completely with zero missing gaps
        // and preserves the two 4 MiB flanking remainders in the LRU.
        let span1 = base + (chunk + HOST_PAGE_SIZE);
        let (gaps, hits) = lru.take_overlaps(span1 + (4 << 20), span1 + (12 << 20));
        assert!(gaps.is_empty());
        assert_eq!(hits, 8 << 20);
        assert_eq!(lru.cached_bytes(), 56 << 20);

        // Requesting a range spanning cached + uncached pages returns only the uncached gap.
        let (partial_gaps, partial_hits) = lru.take_overlaps(span1 + (8 << 20), span1 + chunk);
        assert_eq!(partial_hits, 4 << 20);
        assert_eq!(partial_gaps, vec![(span1 + (8 << 20), span1 + (12 << 20))]);
        assert_eq!(lru.cached_bytes(), 52 << 20);

        // Inserting a 20 MiB span exceeds 64 MiB by 8 MiB -> evicts oldest (span 0) first!
        let span4 = base + 5 * (chunk + HOST_PAGE_SIZE);
        let evicted = lru.insert_and_evict(span4, span4 + (20 << 20), cap);
        assert_eq!(lru.cached_bytes(), 64 << 20);
        assert_eq!(evicted, vec![(base, base + (8 << 20))]);

        // Emergency pressure trim drains all remaining cached pages cleanly.
        let drained = lru.trim_to(0);
        let drained_bytes: usize = drained.iter().map(|&(a, b)| b - a).sum();
        assert_eq!(drained_bytes, 64 << 20);
        assert_eq!(lru.cached_bytes(), 0);
    }

    #[test]
    fn keep_lru_coalesces_adjacent_freed_spans_and_decommits_real_pages_on_eviction() {
        let len = 8 * HOST_PAGE_SIZE;
        // SAFETY: isolated reserve-only span released at the end of this test.
        let base_ptr =
            unsafe { vm::VirtualAlloc(std::ptr::null(), len, vm::MEM_RESERVE, vm::PAGE_READWRITE) };
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;

        // Commit first 4 pages and write a sentinel pattern.
        // SAFETY: committing pages inside our isolated test span.
        let committed = unsafe {
            vm::VirtualAlloc(
                base as *const _,
                4 * HOST_PAGE_SIZE,
                vm::MEM_COMMIT,
                vm::PAGE_READWRITE,
            )
        };
        assert!(!committed.is_null());
        // SAFETY: `[base, base + 4*4K)` is committed and writable.
        unsafe { std::ptr::write_bytes(base as *mut u8, 0xCC, 4 * HOST_PAGE_SIZE) };

        let mut lru = KeepLru::new();
        // Free two adjacent 2-page chunks into a 4-page cap -> coalesces into one 4-page span, 0 evictions.
        assert!(
            lru.insert_and_evict(base, base + 2 * HOST_PAGE_SIZE, 4 * HOST_PAGE_SIZE)
                .is_empty()
        );
        assert!(
            lru.insert_and_evict(
                base + 2 * HOST_PAGE_SIZE,
                base + 4 * HOST_PAGE_SIZE,
                4 * HOST_PAGE_SIZE
            )
            .is_empty()
        );
        assert_eq!(lru.by_addr.len(), 1);
        assert_eq!(lru.cached_bytes(), 4 * HOST_PAGE_SIZE);

        // Reuse pages 0..2 from LRU -> 0 missing gaps, pages remain committed & readable!
        let (gaps, hits) = lru.take_overlaps(base, base + 2 * HOST_PAGE_SIZE);
        assert!(gaps.is_empty());
        assert_eq!(hits, 2 * HOST_PAGE_SIZE);
        // SAFETY: pages 0..2 stayed committed in the Keep-LRU.
        assert_eq!(unsafe { *(base as *const u8) }, 0xCC);

        // Trim remainder (pages 2..4) and decommit them on Windows kernel.
        let evicted = lru.trim_to(0);
        assert_eq!(
            evicted,
            vec![(base + 2 * HOST_PAGE_SIZE, base + 4 * HOST_PAGE_SIZE)]
        );
        for (lo, hi) in evicted {
            // SAFETY: decommitting isolated test span pages.
            assert_ne!(
                unsafe { vm::VirtualFree(lo as *mut _, hi - lo, vm::MEM_DECOMMIT) },
                0
            );
        }
        // SAFETY: release isolated test reservation.
        assert_ne!(unsafe { vm::VirtualFree(base_ptr, 0, vm::MEM_RELEASE) }, 0);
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
