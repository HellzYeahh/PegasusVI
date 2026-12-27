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

use std::sync::atomic::{AtomicU64, Ordering};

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

/// Reclaims whole interior 4 KiB pages for a single validated candidate.
pub(crate) fn reclaim_candidate(candidate: ReclaimCandidate, preserve_head_bytes: usize) -> u64 {
    if !crate::perf_flags::opt_uma_reclaim() {
        return 0;
    }
    let Some(run) = candidate_page_run(candidate, preserve_head_bytes) else {
        return 0;
    };
    reclaim_runs(candidate.class, &[run])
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
}
