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

/// Snapshot of cumulative reclaimed DDR5 bytes across all asset classes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReclaimStats {
    pub(crate) pieces_bytes: u64,
    pub(crate) blas_bytes: u64,
    pub(crate) wc_bytes: u64,
    pub(crate) refused_bytes: u64,
}

impl ReclaimStats {
    #[inline]
    pub(crate) fn extra_total_bytes(self) -> u64 {
        self.pieces_bytes + self.blas_bytes + self.wc_bytes
    }
}

static BY_CLASS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static REFUSED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns cumulative DDR5 bytes reclaimed by this module (in addition to `mips::returned_bytes`).
#[inline]
pub(crate) fn stats() -> ReclaimStats {
    ReclaimStats {
        pieces_bytes: BY_CLASS[AssetClass::PlacedGeometry as usize].load(Ordering::Relaxed),
        blas_bytes: BY_CLASS[AssetClass::DehydratedBlas as usize].load(Ordering::Relaxed),
        wc_bytes: BY_CLASS[AssetClass::WriteCombinedStatic as usize].load(Ordering::Relaxed),
        refused_bytes: REFUSED_BYTES.load(Ordering::Relaxed),
    }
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
}
