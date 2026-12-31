//! Clean-room PegasusVI Asymmetric UMA DDR5 Reclamation Engine (Pass 11, Strike 11-1).
//!
//! Xbox Series consoles share one unified physical memory pool (UMA), so the title retains
//! CPU-mapped system-RAM copies of static GPU assets (streamed textures, static placed geometry,
//! dehydrated BVH blobs, and immutable Write-Combined buffers) long after they are uploaded to
//! discrete PC VRAM.
//!
//! This module safely returns verified immutable, CPU-read-free whole 4 KiB pages back to the
//! Windows working set via `DiscardVirtualMemory` (falling back to `VirtualAlloc(MEM_RESET)` on
//! Wine/Proton or older OS kernels) while leaving the virtual address range committed so reuse
//! or reallocation never faults.
//!
//! # Hard Physics Safety Invariants
//! - NEVER discards writable buffers, dynamic rings, `Shadow::fed`, `Kind::VertexCopy`,
//!   or any CPU-read physics/collision/skinning buffer.
//! - Only discards strictly whole 4 KiB pages lying wholly inside verified immutable spans.
//! - Controlled by opt-out `PEGASUS_UMA_RECLAIM=0` (`perf_flags::opt_uma_reclaim()`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, Once, RwLock, RwLockReadGuard};

/// Windows page granularity for `DiscardVirtualMemory` / `MEM_RESET`.
pub(crate) const OS_PAGE: usize = 4096;

/// Verified immutable asset classes eligible for post-upload DDR5 reclamation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum AssetClass {
    /// Static `Kind::Placed` read-only geometry buffers (`pieces`) inside physical streamed chunks.
    PlacedGeometry = 0,
    /// Post-rehydrate dehydrated Xbox BVH blobs (`rt/build.rs`), never read by host RT.
    DehydratedBlas = 1,
    /// Immutable `FinalKind::WriteCombined` buffers after permanent VRAM upload.
    WriteCombinedStatic = 2,
    /// Immutable `Kind::VertexCopy` static vertex shadows verified never-refilled and GPU-resident.
    StaticVertexBuffer = 3,
}

/// Candidate descriptor validated before any page discard may occur.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReclaimCandidate {
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) class: AssetClass,
    pub(crate) writable: bool,
    pub(crate) shadow_fed: bool,
    pub(crate) cpu_read_needed: bool,
    pub(crate) window_evictable: bool,
}

impl ReclaimCandidate {
    /// Strict safety predicate enforcing the Moonshots 2.0 kill-list invariants:
    /// writable, ring/fed, CPU-read, or evictable window buffers are NEVER eligible.
    #[inline]
    pub(crate) const fn is_safe(&self) -> bool {
        self.base != 0
            && self.len >= OS_PAGE
            && !self.writable
            && !self.shadow_fed
            && !self.cpu_read_needed
            && !self.window_evictable
    }
}

/// GPU-fence-verified guest page trim candidate (Detour 30 safety invariant):
/// NEVER discards live CPU-writable, dynamic, dirty, readback, or GPU-unread pages.
/// Trimming via safe `DiscardVirtualMemory` / `MEM_RESET` is permitted strictly
/// AFTER `completed_fence >= upload_fence` with `upload_fence > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FenceVerifiedCandidate {
    pub(crate) candidate: ReclaimCandidate,
    /// Submission fence that uploads these bytes into discrete GPU VRAM (`0` = not submitted yet).
    pub(crate) upload_fence: u64,
    /// Additional fence margin after upload (e.g. settle window for static vertex copies).
    pub(crate) settle_submissions: u64,
    pub(crate) dirty: bool,
    pub(crate) dynamic: bool,
    pub(crate) readback: bool,
}

impl FenceVerifiedCandidate {
    /// Returns `true` when this candidate is structurally eligible to enter the
    /// fence-gated queue (immutable, non-dirty, non-dynamic, non-readback).
    #[inline]
    pub(crate) const fn is_structurally_safe(&self) -> bool {
        self.candidate.is_safe() && !self.dirty && !self.dynamic && !self.readback
    }

    /// Returns the fence value at which GPU residency is provably confirmed,
    /// or `None` if the upload has not yet been submitted (`upload_fence == 0`).
    #[cfg(test)]
    #[inline]
    pub(crate) const fn required_fence(&self) -> Option<u64> {
        if self.upload_fence == 0 {
            None
        } else {
            Some(self.upload_fence.saturating_add(self.settle_submissions))
        }
    }

    /// Strict runtime safety gate: provably fenced (`completed_fence >= required_fence`)
    /// AND immutable/non-dirty/non-dynamic/non-readback.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn is_safe_at(&self, completed_fence: u64) -> bool {
        if !self.is_structurally_safe() {
            return false;
        }
        match self.required_fence() {
            Some(req) => completed_fence >= req,
            None => false,
        }
    }
}

/// One queued entry inside [`FenceGatedReclaimQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PendingTrim {
    pub(crate) id: u64,
    pub(crate) generation: u64,
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) class: AssetClass,
    pub(crate) upload_fence: u64,
    pub(crate) settle_submissions: u64,
}

impl PendingTrim {
    #[inline]
    pub(crate) const fn ready_fence(&self) -> Option<u64> {
        if self.upload_fence == 0 {
            None
        } else {
            Some(self.upload_fence.saturating_add(self.settle_submissions))
        }
    }

    #[inline]
    fn overlaps(&self, lo: usize, hi: usize) -> bool {
        let end = self.base.saturating_add(self.len);
        self.base < hi && lo < end
    }
}

/// Bounded queue holding verified immutable guest spans until GPU upload
/// completion (`completed_fence >= ready_fence`).
///
/// Any rewrite, release, end, or GPU-ownership event on an overlapping address
/// range invalidates matching entries before the fence lands so stale or reused
/// pages are NEVER discarded.
#[derive(Default)]
pub(crate) struct FenceGatedReclaimQueue {
    entries: Vec<PendingTrim>,
    pending_bytes: u64,
}

const MAX_PENDING_TRIMS: usize = 8192;

impl FenceGatedReclaimQueue {
    #[cfg(test)]
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    /// Earliest fence value required by any stamped pending entry (`u64::MAX` when none ready to wait).
    pub(crate) fn soonest_ready_fence(&self) -> u64 {
        self.entries
            .iter()
            .filter_map(PendingTrim::ready_fence)
            .min()
            .unwrap_or(u64::MAX)
    }

    /// Enqueues a structurally verified candidate; rejects unsafe/dirty/dynamic/readback
    /// candidates immediately and records refused bytes.
    pub(crate) fn enqueue(
        &mut self,
        id: u64,
        generation: u64,
        cand: FenceVerifiedCandidate,
    ) -> bool {
        if !cand.is_structurally_safe() {
            REFUSED_BYTES.fetch_add(cand.candidate.len as u64, Ordering::Relaxed);
            return false;
        }
        if self.entries.len() >= MAX_PENDING_TRIMS {
            return false;
        }
        self.pending_bytes = self.pending_bytes.saturating_add(cand.candidate.len as u64);
        self.entries.push(PendingTrim {
            id,
            generation,
            base: cand.candidate.base,
            len: cand.candidate.len,
            class: cand.candidate.class,
            upload_fence: cand.upload_fence,
            settle_submissions: cand.settle_submissions,
        });
        PENDING_TRIM_BYTES.store(self.pending_bytes, Ordering::Relaxed);
        true
    }

    /// Stamps all currently unsubmitted entries (`upload_fence == 0`) with the
    /// exact GPU submission fence that will execute their upload copies.
    pub(crate) fn stamp_unsubmitted(&mut self, upload_fence: u64) {
        if upload_fence == 0 {
            return;
        }
        for entry in &mut self.entries {
            if entry.upload_fence == 0 {
                entry.upload_fence = upload_fence;
            }
        }
    }

    /// Cancels any pending entry matching `id` (e.g. piece ended or marked `gpu_owned`).
    pub(crate) fn invalidate_id(&mut self, id: u64) -> u64 {
        let mut removed_bytes = 0u64;
        self.entries.retain(|e| {
            if e.id == id {
                removed_bytes = removed_bytes.saturating_add(e.len as u64);
                false
            } else {
                true
            }
        });
        if removed_bytes != 0 {
            self.pending_bytes = self.pending_bytes.saturating_sub(removed_bytes);
            PENDING_TRIM_BYTES.store(self.pending_bytes, Ordering::Relaxed);
            INVALIDATED_BEFORE_FENCE.fetch_add(removed_bytes, Ordering::Relaxed);
        }
        removed_bytes
    }

    /// Cancels every pending entry overlapping `[lo, hi)` (e.g. vertex buffer refilled
    /// or streaming chunk released/reused before its upload fence completed).
    pub(crate) fn invalidate_range(&mut self, lo: usize, hi: usize) -> u64 {
        if lo >= hi || self.entries.is_empty() {
            return 0;
        }
        let mut removed_bytes = 0u64;
        self.entries.retain(|e| {
            if e.overlaps(lo, hi) {
                removed_bytes = removed_bytes.saturating_add(e.len as u64);
                false
            } else {
                true
            }
        });
        if removed_bytes != 0 {
            self.pending_bytes = self.pending_bytes.saturating_sub(removed_bytes);
            PENDING_TRIM_BYTES.store(self.pending_bytes, Ordering::Relaxed);
            INVALIDATED_BEFORE_FENCE.fetch_add(removed_bytes, Ordering::Relaxed);
        }
        removed_bytes
    }

    /// Extracts all entries whose GPU upload fence has provably completed
    /// (`ready_fence <= completed_fence`). Unsubmitted or in-flight entries stay parked.
    pub(crate) fn drain_ready(&mut self, completed_fence: u64) -> Vec<PendingTrim> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut drained_bytes = 0u64;
        let mut idx = 0usize;
        while idx < self.entries.len() {
            let is_ready = self.entries[idx]
                .ready_fence()
                .is_some_and(|req| completed_fence >= req);
            if is_ready {
                let item = self.entries.swap_remove(idx);
                drained_bytes = drained_bytes.saturating_add(item.len as u64);
                ready.push(item);
            } else {
                idx += 1;
            }
        }
        if drained_bytes != 0 {
            self.pending_bytes = self.pending_bytes.saturating_sub(drained_bytes);
            PENDING_TRIM_BYTES.store(self.pending_bytes, Ordering::Relaxed);
        }
        ready
    }
}

/// Snapshot of cumulative reclaimed DDR5 bytes across all asset classes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReclaimStats {
    pub(crate) pieces_bytes: u64,
    pub(crate) blas_bytes: u64,
    pub(crate) wc_bytes: u64,
    pub(crate) vertex_bytes: u64,
    pub(crate) refused_bytes: u64,
    pub(crate) fence_verified_bytes: u64,
    pub(crate) invalidated_before_fence_bytes: u64,
    pub(crate) pending_trim_bytes: u64,
}

impl ReclaimStats {
    #[inline]
    pub(crate) fn extra_total_bytes(self) -> u64 {
        self.pieces_bytes + self.blas_bytes + self.wc_bytes + self.vertex_bytes
    }
}

static BY_CLASS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static REFUSED_BYTES: AtomicU64 = AtomicU64::new(0);
static FENCE_VERIFIED_BYTES: AtomicU64 = AtomicU64::new(0);
static INVALIDATED_BEFORE_FENCE: AtomicU64 = AtomicU64::new(0);
static PENDING_TRIM_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns cumulative DDR5 bytes reclaimed by this module (in addition to `mips::returned_bytes`).
#[inline]
pub(crate) fn stats() -> ReclaimStats {
    ReclaimStats {
        pieces_bytes: BY_CLASS[AssetClass::PlacedGeometry as usize].load(Ordering::Relaxed),
        blas_bytes: BY_CLASS[AssetClass::DehydratedBlas as usize].load(Ordering::Relaxed),
        wc_bytes: BY_CLASS[AssetClass::WriteCombinedStatic as usize].load(Ordering::Relaxed),
        vertex_bytes: BY_CLASS[AssetClass::StaticVertexBuffer as usize].load(Ordering::Relaxed),
        refused_bytes: REFUSED_BYTES.load(Ordering::Relaxed),
        fence_verified_bytes: FENCE_VERIFIED_BYTES.load(Ordering::Relaxed),
        invalidated_before_fence_bytes: INVALIDATED_BEFORE_FENCE.load(Ordering::Relaxed),
        pending_trim_bytes: PENDING_TRIM_BYTES.load(Ordering::Relaxed),
    }
}

/// Records bytes reclaimed strictly after GPU fence completion (`completed_fence >= upload_fence`).
#[inline]
pub(crate) fn reclaim_fenced_runs(class: AssetClass, runs: &[(usize, usize)]) -> u64 {
    let reclaimed = reclaim_runs(class, runs);
    if reclaimed != 0 {
        FENCE_VERIFIED_BYTES.fetch_add(reclaimed, Ordering::Relaxed);
    }
    reclaimed
}

/// Computes sorted, disjoint, whole-4-KiB-page runs `[first, last)` lying strictly inside the
/// union of `spans` (`(start, end)` half-open byte intervals).
///
/// Partial leading and trailing pages are NEVER included so adjacent live data on shared pages
/// is strictly preserved.
pub(crate) fn whole_page_runs(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    spans.retain(|&(start, end)| start < end);
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = end.max(last.1),
            _ => merged.push((start, end)),
        }
    }
    let mut pages = Vec::with_capacity(merged.len());
    for (start, end) in merged {
        let Some(first) = start.checked_next_multiple_of(OS_PAGE) else {
            continue;
        };
        let last = end & !(OS_PAGE - 1);
        if first < last {
            pages.push((first, last));
        }
    }
    pages
}

/// Computes the whole-4-KiB interior page run for a single validated candidate, preserving an
/// optional `preserve_head_bytes` prefix (e.g. a 4 KiB header page for dehydrated BLAS blobs).
pub(crate) fn candidate_page_run(
    candidate: ReclaimCandidate,
    preserve_head_bytes: usize,
) -> Option<(usize, usize)> {
    if !candidate.is_safe() {
        return None;
    }
    let end = candidate.base.checked_add(candidate.len)?;
    let start = candidate.base.checked_add(preserve_head_bytes)?;
    if start >= end {
        return None;
    }
    let first = start.checked_next_multiple_of(OS_PAGE)?;
    let last = end & !(OS_PAGE - 1);
    (first < last).then_some((first, last))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DiscardOutcome {
    Discarded,
    ResetTook,
    Refused,
}

/// Returns committed physical pages in `[from, to)` back to the OS working set while keeping
/// virtual pages committed (`DiscardVirtualMemory`, with `MEM_RESET` fallback for Wine/Proton).
fn discard_os_run(from: usize, to: usize) -> DiscardOutcome {
    use windows_sys::Win32::System::Memory as memory;
    debug_assert!(from < to && from.is_multiple_of(OS_PAGE) && to.is_multiple_of(OS_PAGE));
    let bytes = to - from;
    // SAFETY: Caller has verified `[from, to)` are committed, read-only post-upload asset pages
    // that remain committed after discard and are not read again on CPU until reallocated/rewritten.
    if unsafe { memory::DiscardVirtualMemory(from as *mut _, bytes) } == 0 {
        return DiscardOutcome::Discarded;
    }
    // SAFETY: `MEM_RESET` leaves page protections unchanged and discards physical backing safely.
    let reset = unsafe {
        memory::VirtualAlloc(
            from as *const _,
            bytes,
            memory::MEM_RESET,
            memory::PAGE_NOACCESS,
        )
    };
    if reset.is_null() {
        DiscardOutcome::Refused
    } else {
        DiscardOutcome::ResetTook
    }
}

/// Reclaims all whole-4-KiB page runs in `runs` under `class` when `PEGASUS_UMA_RECLAIM` is on.
/// Returns total bytes successfully reclaimed (`DiscardVirtualMemory` + `MEM_RESET`).
pub(crate) fn reclaim_runs(class: AssetClass, runs: &[(usize, usize)]) -> u64 {
    if runs.is_empty() || !crate::perf_flags::opt_uma_reclaim() {
        return 0;
    }
    let _zone = pegasus_tracy::zone_fine!("uma_reclaim: discard immutable pages");
    let mut reclaimed = 0u64;
    let mut refused = 0u64;
    for &(from, to) in runs {
        if from >= to || from % OS_PAGE != 0 || to % OS_PAGE != 0 {
            continue;
        }
        let len = (to - from) as u64;
        match discard_os_run(from, to) {
            DiscardOutcome::Discarded | DiscardOutcome::ResetTook => reclaimed += len,
            DiscardOutcome::Refused => refused += len,
        }
    }
    if reclaimed != 0 {
        BY_CLASS[class as usize].fetch_add(reclaimed, Ordering::Relaxed);
    }
    if refused != 0 {
        REFUSED_BYTES.fetch_add(refused, Ordering::Relaxed);
    }
    reclaimed
}

// -----------------------------------------------------------------------------
// Race-Free Off-MainRender Background UMA Reclamation Engine (`D46-P2`)
// -----------------------------------------------------------------------------
//
// `DiscardVirtualMemory` takes the Windows kernel address-space/VAD lock and
// was observed stalling `MainRender` for `67.17 ms` inside `Host::submit`
// (`pieces::take`). All piece & dehydrated-BLAS page discards now execute
// strictly on a single `THREAD_PRIORITY_BELOW_NORMAL` background worker
// (`pegasus-uma-trim`), synchronized against guest chunk reuse via a zero-cost
// fast-path read/write barrier (`DISCARD_GATE` + `DISCARD_IN_FLIGHT`).

static DISCARD_GATE: RwLock<()> = RwLock::new(());
static DISCARD_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_DISCARD_LO: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_DISCARD_HI: AtomicUsize = AtomicUsize::new(0);
static TRIM_PENDING: AtomicBool = AtomicBool::new(false);
static TRIM_WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
static TRIM_WORKER: Once = Once::new();
static BG_QUEUE_NONEMPTY: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
enum BgTrimKind {
    Asset(AssetClass),
    LoadedTexture,
}

#[derive(Clone, Copy)]
struct BgTrimJob {
    lo: usize,
    hi: usize,
    kind: BgTrimKind,
}

static PENDING_BG_TRIMS: Mutex<VecDeque<BgTrimJob>> = Mutex::new(VecDeque::new());

/// RAII read-side guard held by the background trim worker across a single active
/// discard span `[lo, hi)` (or wildcard `[0, usize::MAX)` during brief queue drain)
/// so foreground reuse only waits when an in-flight discard actually overlaps its range.
pub(crate) struct DiscardGuard {
    _lock: RwLockReadGuard<'static, ()>,
}

impl Drop for DiscardGuard {
    fn drop(&mut self) {
        ACTIVE_DISCARD_LO.store(0, Ordering::Release);
        ACTIVE_DISCARD_HI.store(0, Ordering::Release);
        DISCARD_IN_FLIGHT.fetch_sub(1, Ordering::Release);
    }
}

/// Acquires a wildcard read-side discard barrier (used briefly while extracting ready
/// entries from `pieces::LEDGER` into `PENDING_BG_TRIMS` with zero syscalls held).
pub(crate) fn enter_discard_guard() -> DiscardGuard {
    enter_discard_guard_for(0, usize::MAX)
}

fn enter_discard_guard_for(lo: usize, hi: usize) -> DiscardGuard {
    let lock = DISCARD_GATE.read().unwrap_or_else(|e| e.into_inner());
    ACTIVE_DISCARD_LO.store(lo, Ordering::SeqCst);
    ACTIVE_DISCARD_HI.store(hi, Ordering::SeqCst);
    DISCARD_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
    DiscardGuard { _lock: lock }
}

/// Waits for any actively executing background `DiscardVirtualMemory` overlapping
/// `[from, from + bytes)` to finish before RAGE reuses or rewrites guest virtual pages.
///
/// Fast path is a single `Acquire` atomic load (`0` lock contention when idle), and
/// non-overlapping spans bypass `DISCARD_GATE.write()` entirely in ~3 ns.
/// Callers MUST drop `pieces::ledger_write()` before invoking this barrier.
#[inline]
pub(crate) fn synchronize_before_reuse_range(from: usize, bytes: usize) {
    if DISCARD_IN_FLIGHT.load(Ordering::SeqCst) == 0 {
        return;
    }
    let hi = from.saturating_add(bytes.max(1));
    let active_lo = ACTIVE_DISCARD_LO.load(Ordering::Acquire);
    let active_hi = ACTIVE_DISCARD_HI.load(Ordering::Acquire);
    if active_hi != 0 && active_hi != usize::MAX && (active_hi <= from || active_lo >= hi) {
        return;
    }
    let _barrier = DISCARD_GATE.write().unwrap_or_else(|e| e.into_inner());
}

/// Full wildcard reuse barrier (used by tests or callers without an explicit range).
#[cfg(test)]
#[inline]
pub(crate) fn synchronize_before_reuse() {
    if DISCARD_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        let _barrier = DISCARD_GATE.write().unwrap_or_else(|e| e.into_inner());
    }
}

fn ensure_trim_worker() {
    TRIM_WORKER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("pegasus-uma-trim".into())
            .spawn(|| {
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    // SAFETY: Lowers only this dedicated background trim thread.
                    unsafe {
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                }
                loop {
                    {
                        let (lock, cv) = &TRIM_WAKE;
                        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while !*pending {
                            pending = cv.wait(pending).unwrap_or_else(|e| e.into_inner());
                        }
                        *pending = false;
                        TRIM_PENDING.store(false, Ordering::Release);
                    }
                    crate::pieces::drain_ready_trims_bg();
                    drain_pending_bg_trims();
                }
            });
    });
}

/// Non-blocking lock-free-fast-path wakeup for the background UMA trim worker.
/// Safe to invoke from `MainRender` (`pieces::take`) in `< 100 ns`.
#[inline]
pub(crate) fn wake_trim_worker() {
    if !crate::perf_flags::opt_uma_reclaim() {
        return;
    }
    ensure_trim_worker();
    if !TRIM_PENDING.swap(true, Ordering::AcqRel) {
        let (lock, cv) = &TRIM_WAKE;
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        cv.notify_one();
    }
}

fn push_bg_jobs(jobs: impl IntoIterator<Item = BgTrimJob>) {
    let mut added = false;
    {
        let mut queue = PENDING_BG_TRIMS.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            if queue.len() >= 8192 {
                break;
            }
            if job.hi > job.lo {
                queue.push_back(job);
                added = true;
            }
        }
        if added {
            BG_QUEUE_NONEMPTY.store(true, Ordering::Release);
        }
    }
    if added {
        wake_trim_worker();
    }
}

/// Queues fence-verified piece/vertex page runs into the range-cancellable background queue
/// (called from `pieces::drain_ready_trims_bg` under the brief extraction gate).
pub(crate) fn enqueue_fenced_runs_bg(class: AssetClass, runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    let mut queue = PENDING_BG_TRIMS.lock().unwrap_or_else(|e| e.into_inner());
    let mut added = false;
    for &(lo, hi) in runs {
        if queue.len() >= 8192 {
            break;
        }
        if hi > lo {
            queue.push_back(BgTrimJob {
                lo,
                hi,
                kind: BgTrimKind::Asset(class),
            });
            added = true;
        }
    }
    if added {
        BG_QUEUE_NONEMPTY.store(true, Ordering::Release);
    }
}

/// Queues dehydrated Xbox BVH interior page spans for asynchronous background
/// reclamation off command-list recording workers.
pub(crate) fn enqueue_blas_reclaim(spans: Vec<(usize, usize)>) {
    if spans.is_empty() || !crate::perf_flags::opt_uma_reclaim() {
        return;
    }
    let pages = whole_page_runs(spans);
    if pages.is_empty() {
        return;
    }
    push_bg_jobs(pages.into_iter().map(|(lo, hi)| BgTrimJob {
        lo,
        hi,
        kind: BgTrimKind::Asset(AssetClass::DehydratedBlas),
    }));
}

/// Queues post-placement loaded texture page discards off the streaming placement thread.
pub(crate) fn enqueue_loaded_texture_discards(runs: Vec<(usize, usize)>) {
    if runs.is_empty() {
        return;
    }
    ensure_trim_worker();
    let mut added = false;
    {
        let mut queue = PENDING_BG_TRIMS.lock().unwrap_or_else(|e| e.into_inner());
        for (lo, hi) in runs {
            if queue.len() >= 8192 {
                break;
            }
            if hi > lo {
                queue.push_back(BgTrimJob {
                    lo,
                    hi,
                    kind: BgTrimKind::LoadedTexture,
                });
                added = true;
            }
        }
        if added {
            BG_QUEUE_NONEMPTY.store(true, Ordering::Release);
        }
    }
    if added && !TRIM_PENDING.swap(true, Ordering::AcqRel) {
        let (lock, cv) = &TRIM_WAKE;
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        cv.notify_one();
    }
}

/// Queues an immutable `WriteCombinedStatic` buffer for asynchronous background
/// page reclamation off `MainRender` / submit refresh paths.
pub(crate) fn enqueue_wc_reclaim(cand: ReclaimCandidate) {
    if !crate::perf_flags::opt_uma_reclaim() {
        return;
    }
    let Some((lo, hi)) = candidate_page_run(cand, 0) else {
        if cand.len >= OS_PAGE {
            REFUSED_BYTES.fetch_add(cand.len as u64, Ordering::Relaxed);
        }
        return;
    };
    push_bg_jobs(std::iter::once(BgTrimJob {
        lo,
        hi,
        kind: BgTrimKind::Asset(cand.class),
    }));
}

/// Cancels any queued background page discards overlapping `[from, from + bytes)` and
/// waits ONLY if an actively executing discard syscall overlaps that range.
pub(crate) fn invalidate_bg_range(from: usize, bytes: usize) {
    if bytes == 0 {
        return;
    }
    let hi = from.saturating_add(bytes);
    if BG_QUEUE_NONEMPTY.load(Ordering::Acquire) {
        let mut queue = PENDING_BG_TRIMS.lock().unwrap_or_else(|e| e.into_inner());
        if !queue.is_empty() {
            queue.retain(|job| job.hi <= from || job.lo >= hi);
            if queue.is_empty() {
                BG_QUEUE_NONEMPTY.store(false, Ordering::Release);
            }
        }
    }
    synchronize_before_reuse_range(from, bytes);
}

/// Synchronous test helper matching the background `LoadedTexture` discard path.
#[cfg(test)]
pub(crate) fn discard_loaded_texture_runs_sync(runs: &[(usize, usize)]) {
    let mut bytes = [0u64; 3];
    for &(lo, hi) in runs {
        if hi <= lo {
            continue;
        }
        let len = (hi - lo) as u64;
        match discard_os_run(lo, hi) {
            DiscardOutcome::Discarded => bytes[0] += len,
            DiscardOutcome::ResetTook => bytes[1] += len,
            DiscardOutcome::Refused => bytes[2] += len,
        }
    }
    if bytes[0] != 0 || bytes[1] != 0 || bytes[2] != 0 {
        crate::mips::given_up(bytes[0], bytes[1], bytes[2]);
    }
}

/// Backward-compatible alias for `streamed::released` BLAS/texture range invalidation.
#[inline]
pub(crate) fn invalidate_blas_range(from: usize, bytes: usize) {
    invalidate_bg_range(from, bytes);
}

fn drain_pending_bg_trims() {
    while BG_QUEUE_NONEMPTY.load(Ordering::Acquire) {
        // Lock order: `DISCARD_GATE.read()` -> `PENDING_BG_TRIMS` (pop 1) -> unlock queue ->
        // syscall -> drop `DISCARD_GATE.read()`. Foreground order is `PENDING_BG_TRIMS` ->
        // unlock queue -> `DISCARD_GATE.write()` (zero lock inversion, zero race window!).
        let lock = DISCARD_GATE.read().unwrap_or_else(|e| e.into_inner());
        let job_opt = {
            let mut queue = PENDING_BG_TRIMS.lock().unwrap_or_else(|e| e.into_inner());
            let popped = queue.pop_front();
            if let Some(job) = popped {
                ACTIVE_DISCARD_LO.store(job.lo, Ordering::SeqCst);
                ACTIVE_DISCARD_HI.store(job.hi, Ordering::SeqCst);
                DISCARD_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
            } else {
                BG_QUEUE_NONEMPTY.store(false, Ordering::Release);
            }
            popped
        };
        let Some(job) = job_opt else {
            drop(lock);
            break;
        };
        let _guard = DiscardGuard { _lock: lock };
        match job.kind {
            BgTrimKind::Asset(class) => {
                reclaim_fenced_runs(class, &[(job.lo, job.hi)]);
            }
            BgTrimKind::LoadedTexture => {
                let bytes = (job.hi - job.lo) as u64;
                match discard_os_run(job.lo, job.hi) {
                    DiscardOutcome::Discarded => crate::mips::given_up(bytes, 0, 0),
                    DiscardOutcome::ResetTook => crate::mips::given_up(0, bytes, 0),
                    DiscardOutcome::Refused => crate::mips::given_up(0, 0, bytes),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safety_predicate_rejects_writable_fed_cpu_read_and_evictable_windows() {
        let base_ok = ReclaimCandidate {
            base: 0x1000_0000,
            len: 64 * 1024,
            class: AssetClass::PlacedGeometry,
            writable: false,
            shadow_fed: false,
            cpu_read_needed: false,
            window_evictable: false,
        };
        assert!(base_ok.is_safe());
        assert_eq!(
            candidate_page_run(base_ok, 0),
            Some((0x1000_0000, 0x1001_0000))
        );

        // Writable buffers (UAV / rings / VertexCopy) must NEVER be discarded.
        assert!(
            !ReclaimCandidate {
                writable: true,
                ..base_ok
            }
            .is_safe()
        );
        // Shadow::fed ring buffers must NEVER be discarded.
        assert!(
            !ReclaimCandidate {
                shadow_fed: true,
                ..base_ok
            }
            .is_safe()
        );
        // CPU-read physics/collision/skinning/constant buffers must NEVER be discarded.
        assert!(
            !ReclaimCandidate {
                cpu_read_needed: true,
                ..base_ok
            }
            .is_safe()
        );
        // Evictable loose shadow windows must NEVER be discarded (re-read on re-creation!).
        assert!(
            !ReclaimCandidate {
                window_evictable: true,
                ..base_ok
            }
            .is_safe()
        );
        // Too small (< 4 KiB) or null base must NEVER be discarded.
        assert!(
            !ReclaimCandidate {
                len: OS_PAGE - 1,
                ..base_ok
            }
            .is_safe()
        );
        assert!(!ReclaimCandidate { base: 0, ..base_ok }.is_safe());
    }

    #[test]
    fn whole_page_runs_merges_and_trims_partial_edges() {
        // Two adjacent unaligned ranges whose union spans [0x1000, 0x4000) wholly.
        let runs = whole_page_runs(vec![(0x0800, 0x2200), (0x2200, 0x4700)]);
        assert_eq!(runs, vec![(0x1000, 0x4000)]);

        // A single sub-page span or span straddling one page boundary yields zero pages.
        assert!(whole_page_runs(vec![(0x0800, 0x1800)]).is_empty());
        assert!(whole_page_runs(vec![(0x1000, 0x1fff)]).is_empty());

        // Preserving head bytes keeps the first 4 KiB page intact (e.g. BLAS header).
        let blas = ReclaimCandidate {
            base: 0x2000_0000,
            len: 3 * OS_PAGE,
            class: AssetClass::DehydratedBlas,
            writable: false,
            shadow_fed: false,
            cpu_read_needed: false,
            window_evictable: false,
        };
        assert_eq!(
            candidate_page_run(blas, OS_PAGE),
            Some((0x2000_1000, 0x2000_3000))
        );
        assert_eq!(
            candidate_page_run(
                ReclaimCandidate {
                    len: OS_PAGE,
                    ..blas
                },
                OS_PAGE
            ),
            None
        );
    }

    #[test]
    fn real_committed_pages_can_be_discarded_without_faulting() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 4 * OS_PAGE;
        // SAFETY: isolated test allocation freed before returning.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!ptr.is_null());
        // Touch pages so they enter the working set.
        // SAFETY: `ptr` owns `len` committed writable bytes.
        unsafe {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0xAB, len);
        }
        let base = ptr as usize;
        let out = discard_os_run(base, base + len);
        assert!(matches!(
            out,
            DiscardOutcome::Discarded | DiscardOutcome::ResetTook
        ));
        // Pages remain committed and writable after discard (re-touch must not fault).
        // SAFETY: `ptr` remains committed until `VirtualFree`.
        unsafe {
            *ptr.cast::<u8>() = 0x55;
            assert_eq!(*ptr.cast::<u8>(), 0x55);
            VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn fence_gated_reclaim_queue_never_trims_prematurely_or_after_dirty_invalidation() {
        let base_cand = ReclaimCandidate {
            base: 0x3000_0000,
            len: 32 * 1024,
            class: AssetClass::PlacedGeometry,
            writable: false,
            shadow_fed: false,
            cpu_read_needed: false,
            window_evictable: false,
        };

        // Unsubmitted (fence 0), dirty, dynamic, and readback candidates are strictly rejected.
        let unsubmitted = FenceVerifiedCandidate {
            candidate: base_cand,
            upload_fence: 0,
            settle_submissions: 0,
            dirty: false,
            dynamic: false,
            readback: false,
        };
        assert!(!unsubmitted.is_safe_at(100));
        assert!(
            !FenceVerifiedCandidate {
                upload_fence: 5,
                dirty: true,
                ..unsubmitted
            }
            .is_safe_at(100)
        );
        assert!(
            !FenceVerifiedCandidate {
                upload_fence: 5,
                dynamic: true,
                ..unsubmitted
            }
            .is_safe_at(100)
        );
        assert!(
            !FenceVerifiedCandidate {
                upload_fence: 5,
                readback: true,
                ..unsubmitted
            }
            .is_safe_at(100)
        );

        let mut q = FenceGatedReclaimQueue::default();
        // Dirty/readback/dynamic candidates are refused at enqueue time.
        assert!(!q.enqueue(
            1,
            1,
            FenceVerifiedCandidate {
                upload_fence: 10,
                readback: true,
                ..unsubmitted
            }
        ));
        assert!(q.is_empty());

        // Enqueue placed buffer (unstamped -> fence 0) and static vertex buffer (settle=4).
        assert!(q.enqueue(100, 1, unsubmitted));
        assert!(q.enqueue(
            200,
            2,
            FenceVerifiedCandidate {
                candidate: ReclaimCandidate {
                    base: 0x3002_0000,
                    len: 16 * 1024,
                    class: AssetClass::StaticVertexBuffer,
                    ..base_cand
                },
                upload_fence: 0,
                settle_submissions: 4,
                dirty: false,
                dynamic: false,
                readback: false,
            }
        ));
        assert_eq!(q.pending_bytes(), 48 * 1024);
        assert_eq!(q.soonest_ready_fence(), u64::MAX);
        // Unsubmitted entries NEVER drain regardless of completed fence.
        assert!(q.drain_ready(999).is_empty());

        // Stamp submission fence 10 (placed ready @ 10, static vertex ready @ 14).
        q.stamp_unsubmitted(10);
        assert_eq!(q.soonest_ready_fence(), 10);
        // Fence 9 < 10 -> ZERO premature drains!
        assert!(q.drain_ready(9).is_empty());

        // Refilling or releasing the vertex buffer BEFORE fence 14 invalidates it cleanly!
        assert_eq!(q.invalidate_range(0x3002_1000, 0x3002_2000), 16 * 1024);
        assert_eq!(q.pending_bytes(), 32 * 1024);

        // At fence 10, ONLY the intact placed geometry entry drains.
        let drained = q.drain_ready(10);
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].id, 100);
        assert_eq!(drained[0].class, AssetClass::PlacedGeometry);
        assert!(q.is_empty());
        assert_eq!(q.pending_bytes(), 0);
        assert!(q.drain_ready(100).is_empty());
    }

    #[test]
    fn background_reclaim_gate_synchronizes_reuse_without_deadlock() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        // Idle fast path must not block.
        synchronize_before_reuse();

        // While a background discard guard is active, `synchronize_before_reuse` must
        // wait until the discard finishes before allowing page reuse.
        let entered = Arc::new(AtomicBool::new(false));
        let finished_discard = Arc::new(AtomicBool::new(false));
        let entered_w = Arc::clone(&entered);
        let finished_w = Arc::clone(&finished_discard);

        let worker = std::thread::spawn(move || {
            let _guard = enter_discard_guard();
            entered_w.store(true, Ordering::Release);
            std::thread::sleep(Duration::from_millis(25));
            finished_w.store(true, Ordering::Release);
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        synchronize_before_reuse();
        assert!(
            finished_discard.load(Ordering::Acquire),
            "reuse barrier returned before in-flight discard guard dropped"
        );
        worker.join().unwrap();
    }
}
