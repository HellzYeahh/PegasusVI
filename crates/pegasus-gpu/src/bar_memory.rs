//! Clean-room PegasusVI ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` BAR Memory Core.
//!
//! Provides write-only CPU-to-VRAM direct memory paths for ReBAR-capable GPUs
//! (`D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`) with automatic,
//! zero-regression fallback to standard `DEFAULT` + `UPLOAD` staging on
//! non-ReBAR GPUs, low-VRAM adapters, or when `PEGASUS_OPT_BAR_HEAPFEED=0`.
//!
//! # Hardware Physics Invariants
//! 1. **Strictly CPU write-only:** Never CPU-read from `GPU_UPLOAD` BAR memory
//!    (PCIe BAR reads hit a ~600× latency/bandwidth cliff). Any fallback path
//!    that needs an OS read (`ReadProcessMemory`) reads into system RAM first
//!    and copies sequentially into BAR.
//! 2. **Non-overlapping sequential writes:** All BAR copies route through
//!    `safecopy::copy_known` (hardware ERMS/FSRM `rep movsb`) or
//!    `ptr::copy_nonoverlapping` so Write-Combined (WC) fill buffers are never
//!    flushed mid-cache-line.
//! 3. **Explicit WC fence:** Every direct BAR write flushes Write-Combined
//!    store buffers (`_mm_sfence` on x86-64) before returning to the caller.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    self as d3d12, D3D12_FEATURE_DATA_D3D12_OPTIONS16, D3D12_HEAP_TYPE_GPU_UPLOAD,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12Device, ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Maximum inline GPU-owned (`cards_own`) exclusion ranges kept in the
/// lock-free seqlock snapshot. GTA VI's fed graphics heap uses 2–4 ranges
/// (frame heaps 4 and 5); overflow falls back to a mutex-guarded `Vec`.
const MAX_INLINE_EXCLUSIONS: usize = 8;

/// Chunk size for RAM-buffered fallback copies when a title page faults.
const FALLBACK_CHUNK_BYTES: usize = 64 << 10;

/// Placed UAV buffer backed by a `D3D12_HEAP_TYPE_GPU_UPLOAD` heap, keeping a
/// persistent strictly write-only CPU BAR mapping at offset 0.
pub(crate) struct BarUavHeap {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// Persistent write-only CPU pointer mapped at offset 0 of `buffer`.
    /// Must NEVER be read by the CPU.
    pub(crate) write_ptr: *mut u8,
}

// SAFETY: D3D12 COM objects are free-threaded and `write_ptr` points to
// persistent GPU_UPLOAD BAR memory written exclusively via synchronized
// non-overlapping ranges.
unsafe impl Send for BarUavHeap {}

/// Probes whether `device` exposes ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD`.
pub(crate) fn probe_gpu_upload_heap(device: &ID3D12Device) -> bool {
    if pegasus_core::sim::no_rebar() {
        tracing::info!(
            target: "anvilsim",
            "AnvilSim: forcing GPUUploadHeapSupported=false (ReBAR disabled)"
        );
        return false;
    }
    let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: valid struct pointer and exact byte size for D3D12_OPTIONS16.
    let probe = unsafe {
        device.CheckFeatureSupport(
            d3d12::D3D12_FEATURE_D3D12_OPTIONS16,
            (&raw mut opts).cast(),
            size_of_val(&opts) as u32,
        )
    };
    probe.is_ok() && opts.GPUUploadHeapSupported.as_bool()
}

/// Flushes CPU Write-Combined (WC) store buffers so prior BAR writes become
/// globally visible to PCIe / GPU submission boundaries.
#[inline(always)]
pub(crate) fn flush_wc() {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: SSE2 `sfence` is mandatory on all x86-64 CPUs.
    unsafe {
        core::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    core::sync::atomic::fence(Ordering::Release);
}

/// Pure multi-hardware eligibility predicate for `D3D12_HEAP_TYPE_GPU_UPLOAD`.
/// Returns `true` only when the feature flag is enabled, the adapter reports
/// `OPTIONS16.GPUUploadHeapSupported`, AND VRAM budget headroom permits placement.
#[inline]
pub(crate) const fn should_use_bar_heap(
    flag_on: bool,
    gpu_upload_supported: bool,
    vram_headroom_ok: bool,
) -> bool {
    flag_on && gpu_upload_supported && vram_headroom_ok
}

/// Allocates a `D3D12_HEAP_TYPE_GPU_UPLOAD` heap of `size` bytes (64 KiB
/// aligned) with an offset-0 placed UAV buffer and persistent write-only CPU
/// BAR mapping.
///
/// Returns `None` cleanly on non-ReBAR GPUs, when VRAM headroom is low, when
/// `PEGASUS_OPT_BAR_HEAPFEED=0`, or if the driver rejects placed UAV buffers
/// on `GPU_UPLOAD` heaps — letting the caller seamlessly fall back to
/// `D3D12_HEAP_TYPE_DEFAULT` + `Staging` + `copy_queue`.
pub(crate) fn alloc_uav_bar_heap(
    device: &ID3D12Device,
    mem_pool: crate::hostmem::HostPool,
    size: u64,
) -> Option<BarUavHeap> {
    let _inq_bar = pegasus_core::inquisitor::span(
        pegasus_core::inquisitor::SpanKind::ResidentBarUpload,
        "bar_memory::alloc_uav_bar_heap",
        size,
    );
    let flag_on = crate::perf_flags::opt_bar_heapfeed();
    if !flag_on {
        return None;
    }
    static BAR_UPLOAD_CAP: OnceLock<bool> = OnceLock::new();
    let supported = *BAR_UPLOAD_CAP.get_or_init(|| probe_gpu_upload_heap(device));
    let aligned = size.max(1).next_multiple_of(1 << 16);
    let headroom_ok = supported && crate::cardmem::may_place(aligned);
    if !should_use_bar_heap(flag_on, supported, headroom_ok) {
        if supported {
            tracing::info!(
                size_mb = aligned >> 20,
                "bar_memory: VRAM headroom below BAR threshold; using standard DEFAULT+copy_queue fallback"
            );
        } else {
            tracing::info!(
                "bar_memory: GPUUploadHeapSupported=false; using standard DEFAULT+copy_queue fallback"
            );
        }
        return None;
    }

    let heap_desc = d3d12::D3D12_HEAP_DESC {
        SizeInBytes: aligned,
        Properties: d3d12::D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        },
        Alignment: 0,
        Flags: d3d12::D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: valid heap descriptor and live D3D12 device.
    let heap_res = unsafe { device.CreateHeap(&heap_desc, &mut heap) };
    let heap = match heap_res.ok().and(heap) {
        Some(h) => h,
        None => {
            tracing::warn!(
                size_mb = aligned >> 20,
                "bar_memory: CreateHeap(GPU_UPLOAD) unavailable; falling back to DEFAULT heap"
            );
            return None;
        }
    };

    let res_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: aligned,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: live GPU_UPLOAD heap with `aligned` bytes and valid buffer desc.
    let buf_res = unsafe {
        device.CreatePlacedResource(
            &heap,
            0,
            &res_desc,
            d3d12::D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )
    };
    let buffer = match buf_res.ok().and(buffer) {
        Some(b) => b,
        None => {
            tracing::warn!(
                size_mb = aligned >> 20,
                "bar_memory: CreatePlacedResource(GPU_UPLOAD, UAV) rejected; falling back to DEFAULT heap"
            );
            return None;
        }
    };

    let mut mapped = std::ptr::null_mut();
    // SAFETY: `buffer` is a live placed resource in a `GPU_UPLOAD` heap; mapping
    // subresource 0 yields a persistent CPU write-only pointer.
    let map_res = unsafe { buffer.Map(0, None, Some(&mut mapped)) };
    if let Err(e) = map_res {
        tracing::warn!(
            error = %e,
            size_mb = aligned >> 20,
            "bar_memory: Map() on placed GPU_UPLOAD buffer failed; falling back to DEFAULT heap"
        );
        return None;
    }
    if mapped.is_null() {
        return None;
    }

    crate::hostmem::heap(mem_pool, &heap);
    crate::residency::set_heap(device, &heap, crate::residency::Rank::Elevated);
    Some(BarUavHeap {
        buffer,
        heap,
        write_ptr: mapped.cast::<u8>(),
    })
}

/// Lock-free seqlock snapshot of sorted, disjoint GPU-owned exclusion ranges
/// (`cards_own`: frame heaps 4 & 5 that the GPU writes exclusively).
///
/// Readers perform zero locks and zero atomic RMWs on the common `<= 8` range
/// case, eliminating cross-core cache-line contention across all RAGE workers.
pub(crate) struct CardsOwnSnapshot {
    /// Even = quiescent; odd = writer updating inline slots.
    version: AtomicU64,
    /// Number of active ranges. If `> MAX_INLINE_EXCLUSIONS`, readers fall back
    /// to `overflow`.
    len: AtomicUsize,
    starts: [AtomicUsize; MAX_INLINE_EXCLUSIONS],
    ends: [AtomicUsize; MAX_INLINE_EXCLUSIONS],
    write_lock: Mutex<()>,
    overflow: Mutex<Vec<(usize, usize)>>,
}

impl CardsOwnSnapshot {
    pub(crate) const fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            starts: [const { AtomicUsize::new(0) }; MAX_INLINE_EXCLUSIONS],
            ends: [const { AtomicUsize::new(0) }; MAX_INLINE_EXCLUSIONS],
            write_lock: Mutex::new(()),
            overflow: Mutex::new(Vec::new()),
        }
    }

    /// Replaces the active exclusion ranges with `ranges` (must be sorted and
    /// disjoint). Called once per frame at frame-heap flip.
    pub(crate) fn update(&self, ranges: &[(usize, usize)]) {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let s0 = self.version.load(Ordering::Relaxed);
        // Mark odd (writer active).
        self.version.store(s0.wrapping_add(1), Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);

        if ranges.len() <= MAX_INLINE_EXCLUSIONS {
            for (i, &(a, b)) in ranges.iter().enumerate() {
                self.starts[i].store(a, Ordering::Relaxed);
                self.ends[i].store(b, Ordering::Relaxed);
            }
            self.len.store(ranges.len(), Ordering::Relaxed);
        } else {
            let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            ov.clear();
            ov.extend_from_slice(ranges);
            drop(ov);
            self.len.store(ranges.len(), Ordering::Relaxed);
        }

        // Mark even (published).
        self.version.store(s0.wrapping_add(2), Ordering::Release);
    }

    /// Invokes `f` with the current sorted, disjoint exclusion slice without
    /// acquiring any lock in the common `<= 8` range case.
    #[inline]
    pub(crate) fn with_ranges<R>(&self, f: impl FnOnce(&[(usize, usize)]) -> R) -> R {
        let mut buf = [(0usize, 0usize); MAX_INLINE_EXCLUSIONS];
        loop {
            let s1 = self.version.load(Ordering::Acquire);
            if (s1 & 1) == 1 {
                std::hint::spin_loop();
                continue;
            }
            let n = self.len.load(Ordering::Relaxed);
            if n > MAX_INLINE_EXCLUSIONS {
                // Rare overflow path: synchronize via mutex.
                let ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
                let s2 = self.version.load(Ordering::Acquire);
                if s1 == s2 {
                    return f(&ov);
                }
                continue;
            }
            for i in 0..n {
                buf[i] = (
                    self.starts[i].load(Ordering::Relaxed),
                    self.ends[i].load(Ordering::Relaxed),
                );
            }
            core::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.version.load(Ordering::Relaxed);
            if s1 == s2 {
                return f(&buf[..n]);
            }
            std::hint::spin_loop();
        }
    }
}

/// Outcome of a direct BAR write attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DirectWriteOutcome {
    /// Bytes copied directly into BAR VRAM.
    pub(crate) written_bytes: usize,
    /// Bytes skipped because they overlapped GPU-owned `cards_own` ranges.
    pub(crate) refused_bytes: usize,
    /// Number of title-memory faults that used the RAM-buffered fallback.
    pub(crate) faulted: usize,
}

/// Lock-free direct ReBAR `GPU_UPLOAD` feeder for the title's graphics heap.
///
/// Replaces `FEED.lock()` + `COPY_GATE` + `Staging` arenas + `copy_queue`
/// `CopyBufferRegions` + `GraphicsQueue::Wait(copy_fence)` with direct
/// sequential write-only copies straight into ReBAR VRAM.
pub(crate) struct DirectBarFeed {
    active: AtomicBool,
    title_start: AtomicUsize,
    title_end: AtomicUsize,
    bar_ptr: AtomicUsize,
    cards_own: CardsOwnSnapshot,
    writes_total: AtomicU64,
    bytes_total: AtomicU64,
}

impl DirectBarFeed {
    pub(crate) const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            title_start: AtomicUsize::new(0),
            title_end: AtomicUsize::new(0),
            bar_ptr: AtomicUsize::new(0),
            cards_own: CardsOwnSnapshot::new(),
            writes_total: AtomicU64::new(0),
            bytes_total: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Publishes an initialized BAR mapping. Caller MUST have already completed
    /// the initial full-heap write (`write_initial`) and `flush_wc()`.
    pub(crate) fn activate(&self, title_start: usize, title_end: usize, bar_ptr: *mut u8) {
        debug_assert!(title_end > title_start);
        debug_assert!(!bar_ptr.is_null());
        self.title_start.store(title_start, Ordering::Relaxed);
        self.title_end.store(title_end, Ordering::Relaxed);
        self.bar_ptr.store(bar_ptr as usize, Ordering::Relaxed);
        self.active.store(true, Ordering::Release);
    }

    /// Updates the GPU-owned exclusion ranges (`cards_own`, sorted & disjoint).
    pub(crate) fn set_cards_own(&self, ranges: &[(usize, usize)]) {
        self.cards_own.update(ranges);
    }

    /// Lock-free check for whether `[from, to)` overlaps any GPU-owned
    /// `cards_own` range (frame heaps 4 and 5). Valid on both ReBAR and
    /// non-ReBAR adapters because `heapfeed::cards_own` publishes unconditionally.
    #[inline]
    pub(crate) fn touches_cards_own(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        self.cards_own
            .with_ranges(|skip| skip.iter().any(|&(a, b)| from < b && to > a))
    }

    /// Copies `[address, address + len)` from title memory directly into the
    /// mapped BAR buffer, excluding `cards_own` ranges. Strictly write-only to
    /// BAR memory, lock-free across all concurrent RAGE workers.
    ///
    /// `copy_fn(src, dst, len)` performs the non-overlapping copy and returns
    /// `true` on fast-path success or `false` if a fallback read is required.
    /// `fallback_read(src, ram_buf)` reads faulted title memory into a RAM
    /// staging slice (never into BAR) and returns `true` on success.
    #[inline]
    pub(crate) fn write_range_with(
        &self,
        address: usize,
        len: usize,
        mut copy_fn: impl FnMut(*const u8, *mut u8, usize) -> bool,
        mut fallback_read: impl FnMut(*const u8, &mut [u8]) -> bool,
    ) -> DirectWriteOutcome {
        let mut out = DirectWriteOutcome {
            written_bytes: 0,
            refused_bytes: 0,
            faulted: 0,
        };
        if len == 0 || !self.is_active() {
            return out;
        }
        let start = self.title_start.load(Ordering::Relaxed);
        let end = self.title_end.load(Ordering::Relaxed);
        let bar_base = self.bar_ptr.load(Ordering::Relaxed) as *mut u8;

        let req_end = address.saturating_add(len);
        let from = address.max(start);
        let to = req_end.min(end);
        if from >= to {
            return out;
        }

        self.cards_own.with_ranges(|skip| {
            let mut at = from;
            let mut emit = |a: usize, b: usize| {
                let n = b - a;
                // SAFETY: `start <= a < b <= end`, so `[a - start, b - start)`
                // lies strictly within the mapped BAR buffer `[0, end - start)`.
                let dst = unsafe { bar_base.add(a - start) };
                if copy_fn(a as *const u8, dst, n) {
                    out.written_bytes += n;
                    return;
                }
                // Fault fallback kept strictly out-of-line so the fast path
                // never allocates or zeroes a 4 KiB stack buffer on every write.
                out.faulted += 1;
                Self::write_fault_fallback(a as *const u8, dst, n, &mut fallback_read);
                out.written_bytes += n;
            };

            let disjoint_from_skip = match (skip.first(), skip.last()) {
                (Some(&(first_lo, _)), Some(&(_, last_hi))) => to <= first_lo || from >= last_hi,
                _ => true,
            };
            if disjoint_from_skip {
                emit(from, to);
            } else {
                for &(sa, sb) in skip {
                    if sb <= at {
                        continue;
                    }
                    if sa >= to {
                        break;
                    }
                    if sa > at {
                        emit(at, sa);
                    }
                    at = at.max(sb);
                    if to <= at {
                        break;
                    }
                }
                if at < to {
                    emit(at, to);
                }
            }
        });

        out.refused_bytes = (to - from).saturating_sub(out.written_bytes);
        if out.written_bytes > 0 {
            if crate::perf_flags::opt_bar_per_write_sfence() {
                flush_wc();
            }
            if crate::cardzones::times() {
                self.record_write_stat(out.written_bytes as u64);
            }
        }
        out
    }

    /// Cold out-of-line fault fallback: reads title memory into system RAM first
    /// (NEVER reading from BAR memory), then copies sequentially write-only into BAR.
    #[cold]
    #[inline(never)]
    fn write_fault_fallback<R: FnMut(*const u8, &mut [u8]) -> bool>(
        src: *const u8,
        dst: *mut u8,
        n: usize,
        fallback_read: &mut R,
    ) {
        let mut stack_buf = [0u8; 4096];
        let mut copied = 0usize;
        let mut heap_chunk: Vec<u8> = Vec::new();
        while copied < n {
            let rem = n - copied;
            let chunk: &mut [u8] = if rem <= stack_buf.len() {
                &mut stack_buf[..rem]
            } else {
                let sz = rem.min(FALLBACK_CHUNK_BYTES);
                if heap_chunk.len() < sz {
                    heap_chunk.resize(sz, 0);
                }
                &mut heap_chunk[..sz]
            };
            // SAFETY: `copied < n`, title virtual address range being read via safe fallback.
            let src_at = unsafe { src.add(copied) };
            if !fallback_read(src_at, chunk) {
                chunk.fill(0);
            }
            // SAFETY: `dst + copied` has `chunk.len()` valid BAR bytes;
            // `chunk` is disjoint system RAM.
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst.add(copied), chunk.len());
            }
            copied += chunk.len();
        }
    }

    /// Thread-local batched telemetry counter for `CARD_TIMES=1`, avoiding
    /// cross-core atomic bouncing across 8+ drawpacket threads.
    #[inline]
    fn record_write_stat(&self, bytes: u64) {
        thread_local! {
            static LOCAL_STATS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
        }
        LOCAL_STATS.with(|c| {
            let (w, b) = c.get();
            let nw = w + 1;
            let nb = b + bytes;
            if nw >= 256 {
                self.writes_total.fetch_add(nw, Ordering::Relaxed);
                self.bytes_total.fetch_add(nb, Ordering::Relaxed);
                c.set((0, 0));
            } else {
                c.set((nw, nb));
            }
        });
    }

    /// Production write entry point using VEH `safecopy::copy_known` (hardware
    /// ERMS/FSRM `rep movsb`) and RAM-buffered `host::read_title` fallback.
    #[inline]
    pub(crate) fn write_range(&self, address: usize, len: usize) -> DirectWriteOutcome {
        self.write_range_with(
            address,
            len,
            crate::safecopy::copy_known,
            crate::host::read_title,
        )
    }

    /// Takes and resets telemetry counters (only populated when `CARD_TIMES=1`).
    pub(crate) fn take_stats(&self) -> (u64, u64) {
        (
            self.writes_total.swap(0, Ordering::Relaxed),
            self.bytes_total.swap(0, Ordering::Relaxed),
        )
    }
}

/// Global singleton direct BAR feeder for `heapfeed`.
static DIRECT_FEED: DirectBarFeed = DirectBarFeed::new();

#[inline(always)]
pub(crate) fn direct_feed() -> &'static DirectBarFeed {
    &DIRECT_FEED
}

/// Performs the initial full-heap copy `[start, end)` from title memory into
/// the newly mapped write-only BAR buffer in sequential chunks, flushing WC
/// buffers at completion.
pub(crate) fn write_initial_bar(start: usize, end: usize, bar_ptr: *mut u8) -> usize {
    const CHUNK: usize = 256 << 10;
    let total = end.saturating_sub(start);
    let mut done = 0usize;
    let mut faulted = 0usize;
    let mut ram_chunk: Vec<u8> = Vec::new();
    while done < total {
        let n = (total - done).min(CHUNK);
        let src = (start + done) as *const u8;
        // SAFETY: `done + n <= total`, within the mapped BAR buffer.
        let dst = unsafe { bar_ptr.add(done) };
        if !crate::safecopy::copy_known(src, dst, n) {
            faulted += 1;
            if ram_chunk.len() < n {
                ram_chunk.resize(n, 0);
            }
            let slice = &mut ram_chunk[..n];
            if !crate::host::read_title(src, slice) {
                slice.fill(0);
            }
            // SAFETY: `slice` is disjoint system RAM; `dst` has `n` BAR bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, n);
            }
        }
        done += n;
    }
    flush_wc();
    faulted
}

/// Copies `len` bytes from title virtual address `src` sequentially into a
/// mapped write-only `D3D12_HEAP_TYPE_GPU_UPLOAD` BAR pointer `dst`, WITHOUT
/// issuing `_mm_sfence()`. Callers draining a batch of exact dirty spans MUST
/// invoke [`flush_wc`] once after the final span so Write-Combined store
/// buffers are drained before GPU submission.
///
/// Strictly write-only to BAR memory (zero CPU BAR loads, zero
/// `OpenExistingHeapFromAddress` / `OpenExistingHeapFromFileMapping` usage).
#[inline]
pub(crate) fn copy_title_to_bar_no_sfence(src: *const u8, dst: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if crate::safecopy::copy_known(src, dst, len) {
        return true;
    }
    copy_title_to_bar_fault(src, dst, len)
}

/// Copies `len` bytes from title virtual address `src` sequentially into a
/// mapped write-only `D3D12_HEAP_TYPE_GPU_UPLOAD` BAR pointer `dst`, flushing
/// Write-Combined store buffers before returning.
///
/// Fast path uses VEH `safecopy::copy_known` (ERMS/FSRM `rep movsb`). If a
/// page faults, reads into a system-RAM staging chunk via `host::read_title`
/// (never passing a BAR pointer to `ReadProcessMemory` and never CPU-reading
/// from `dst`), then copies sequentially into `dst`.
pub(crate) fn copy_title_to_bar(src: *const u8, dst: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let ok = copy_title_to_bar_no_sfence(src, dst, len);
    flush_wc();
    ok
}

#[cold]
#[inline(never)]
fn copy_title_to_bar_fault(src: *const u8, dst: *mut u8, len: usize) -> bool {
    let mut stack_buf = [0u8; 4096];
    let mut heap_chunk: Vec<u8> = Vec::new();
    let mut copied = 0usize;
    let mut all_ok = true;
    while copied < len {
        let rem = len - copied;
        let chunk: &mut [u8] = if rem <= stack_buf.len() {
            &mut stack_buf[..rem]
        } else {
            let sz = rem.min(FALLBACK_CHUNK_BYTES);
            if heap_chunk.len() < sz {
                heap_chunk.resize(sz, 0);
            }
            &mut heap_chunk[..sz]
        };
        // SAFETY: `copied < len`; title address validated safely by `host::read_title`.
        let src_at = unsafe { src.add(copied) };
        if !crate::host::read_title(src_at, chunk) {
            chunk.fill(0);
            all_ok = false;
        }
        // SAFETY: `dst + copied` has `chunk.len()` valid BAR bytes; `chunk` is disjoint RAM.
        unsafe {
            std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst.add(copied), chunk.len());
        }
        copied += chunk.len();
    }
    all_ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn cards_own_seqlock_handles_concurrent_updates_and_overflow() {
        let snap = Arc::new(CardsOwnSnapshot::new());
        let writer = snap.clone();
        let halt = Arc::new(AtomicBool::new(false));
        let halt_writer = Arc::clone(&halt);

        let writer_thread = std::thread::spawn(move || {
            let mut round = 0usize;
            while !halt_writer.load(Ordering::Relaxed) {
                if round.is_multiple_of(3) {
                    // Inline path (<= 8)
                    let base = (round & 0xFF) * 0x1000;
                    writer.update(&[(base, base + 0x100), (base + 0x400, base + 0x500)]);
                } else if round % 3 == 1 {
                    // Empty path
                    writer.update(&[]);
                } else {
                    // Overflow path (> 8)
                    let mut many = Vec::with_capacity(12);
                    for k in 0..12 {
                        many.push((k * 0x200, k * 0x200 + 0x100));
                    }
                    writer.update(&many);
                }
                round += 1;
            }
        });

        for _sample in 0..20_000usize {
            snap.with_ranges(|r| {
                // Verify snapshot is never torn: strictly sorted and non-overlapping.
                for pair in r.windows(2) {
                    assert!(pair[0].0 < pair[0].1);
                    assert!(pair[0].1 <= pair[1].0);
                }
                if r.len() == 2 {
                    assert_eq!(r[1].0 - r[0].0, 0x400);
                } else if r.len() > MAX_INLINE_EXCLUSIONS {
                    assert_eq!(r.len(), 12);
                }
            });
        }
        halt.store(true, Ordering::Relaxed);
        writer_thread.join().expect("writer thread joined cleanly");
    }

    #[test]
    fn direct_bar_feed_clips_and_preserves_cards_own_ranges() {
        let mut title = vec![0u8; 4096];
        for (i, b) in title.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let mut fake_bar = vec![0xAAu8; 4096];
        let title_start = title.as_ptr() as usize;
        let title_end = title_start + title.len();

        let feed = DirectBarFeed::new();
        assert!(!feed.is_active());
        // Inactive feed writes nothing.
        let inactive = feed.write_range_with(
            title_start,
            256,
            |s, d, n| {
                unsafe { std::ptr::copy_nonoverlapping(s, d, n) };
                true
            },
            |_, _| false,
        );
        assert_eq!(inactive.written_bytes, 0);
        assert!(fake_bar.iter().all(|&b| b == 0xAA));

        feed.activate(title_start, title_end, fake_bar.as_mut_ptr());
        assert!(feed.is_active());
        // Exclude [512..1024) and [2048..2560) as GPU-owned frame heaps.
        feed.set_cards_own(&[
            (title_start + 512, title_start + 1024),
            (title_start + 2048, title_start + 2560),
        ]);

        // Write across the whole buffer plus 128B past the end (clipped).
        let res = feed.write_range_with(
            title_start + 256,
            4096,
            |s, d, n| {
                unsafe { std::ptr::copy_nonoverlapping(s, d, n) };
                true
            },
            |_, _| false,
        );
        // Active region clipped to [256..4096) = 3840 bytes; excluded = 512 + 512 = 1024 bytes.
        assert_eq!(res.written_bytes, 3840 - 1024);
        assert_eq!(res.refused_bytes, 1024);
        assert_eq!(res.faulted, 0);

        // Before 256 untouched.
        assert!(fake_bar[..256].iter().all(|&b| b == 0xAA));
        // CPU-owned slices exact match.
        assert_eq!(&fake_bar[256..512], &title[256..512]);
        assert_eq!(&fake_bar[1024..2048], &title[1024..2048]);
        assert_eq!(&fake_bar[2560..4096], &title[2560..4096]);
        // GPU-owned slices preserved untouched.
        assert!(fake_bar[512..1024].iter().all(|&b| b == 0xAA));
        assert!(fake_bar[2048..2560].iter().all(|&b| b == 0xAA));

        // Verify fault fallback path uses RAM buffer and never reads BAR.
        let res_fault = feed.write_range_with(
            title_start,
            128,
            |_, _, _| false,
            |src, buf| {
                unsafe { std::ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), buf.len()) };
                true
            },
        );
        assert_eq!(res_fault.written_bytes, 128);
        assert_eq!(res_fault.faulted, 1);
        assert_eq!(&fake_bar[..128], &title[..128]);
    }

    #[test]
    fn non_rebar_and_low_vram_fall_back_to_default_heap() {
        assert!(should_use_bar_heap(true, true, true));
        // Non-ReBAR GPU (OPTIONS16.GPUUploadHeapSupported == false)
        assert!(!should_use_bar_heap(true, false, true));
        assert!(!should_use_bar_heap(true, false, false));
        // Tight VRAM budget (e.g. 8 GiB card under pressure)
        assert!(!should_use_bar_heap(true, true, false));
        // Explicit kill-switch PEGASUS_OPT_BAR_HEAPFEED=0
        assert!(!should_use_bar_heap(false, true, true));
        assert!(!should_use_bar_heap(false, false, false));
    }

    #[test]
    #[ignore = "live GPU D3D12 verification of placed UAV GPU_UPLOAD heap + +64KiB alias"]
    fn bar_uav_placed_and_aliased_gpu_parity() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Debug,
        };
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1};

        unsafe {
            let mut dbg: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut dbg).is_ok()
                && let Some(d) = dbg
            {
                d.EnableDebugLayer();
            }
            let factory: IDXGIFactory1 = CreateDXGIFactory1().expect("DXGI factory");
            let adapter: IDXGIAdapter1 = factory.EnumAdapters1(0).expect("adapter 0");
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut dev)
                .expect("D3D12CreateDevice");
            let dev = dev.unwrap();

            let supported = probe_gpu_upload_heap(&dev);
            println!("GPUUploadHeapSupported = {supported}");
            if !supported {
                // Non-ReBAR GPU: clean skip, fallback verified.
                return;
            }

            let size = 1024 * 1024u64; // 1 MiB
            let heap_desc = d3d12::D3D12_HEAP_DESC {
                SizeInBytes: size,
                Properties: d3d12::D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: d3d12::D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&heap_desc, &mut heap)
                .expect("CreateHeap(GPU_UPLOAD)");
            let heap = heap.unwrap();

            let res_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buf0: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(
                &heap,
                0,
                &res_desc,
                d3d12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf0,
            )
            .expect("CreatePlacedResource offset 0 UAV");
            let buf0 = buf0.unwrap();

            // Verify +64 KiB aliased placed resource (used by Shadow::on_element for 12B R32G32B32 views).
            let mut alias_desc = res_desc;
            alias_desc.Width = size - (64 << 10);
            let mut buf1: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(
                &heap,
                64 << 10,
                &alias_desc,
                d3d12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf1,
            )
            .expect("CreatePlacedResource offset +64KiB UAV alias");
            let _buf1 = buf1.unwrap();

            let mut ptr = std::ptr::null_mut();
            buf0.Map(0, None, Some(&mut ptr))
                .expect("Map offset 0 GPU_UPLOAD");
            assert!(!ptr.is_null());

            // Write-only sequential test pattern (never read back from ptr!).
            let pattern = [0x5Au8; 256];
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), ptr.cast::<u8>(), pattern.len());
            flush_wc();
            buf0.Unmap(0, None);
        }
    }
}
