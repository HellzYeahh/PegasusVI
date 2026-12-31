//! Phase 4C `post-place RAM decommit`: immediate `MEM_DECOMMIT` of whole dead
//! 4 KiB class-B RAM pages right after `TxdStore`/particle placement finishes,
//! strictly preserving the `MEM_RESERVE` virtual-address reservation for RAGE
//! teardown and `pager::free_map`.
//!
//! # Safety Contract (Verified Against `crate::pager::arena`)
//! - **Block-backed chunks (`chunk_size >= 61,442` bytes, 64 KiB-aligned):**
//!   Exclusively owned by one resource map until `pager::arena::give_block`
//!   frees the entire block; `new_block` always calls `VirtualAlloc(MEM_COMMIT)`
//!   before handing out the block again. Whole interior 4 KiB loaded-texture
//!   pages inside these chunks are 100% safe to `VirtualFree(MEM_DECOMMIT)`
//!   immediately after placement finishes, recovering Windows virtual commit
//!   charge AND physical RAM right away!
//! - **Small-page chunks (`chunk_size < 61,442` bytes):** Live as 4 KiB slots
//!   inside a shared 64 KiB `SmallPage` whose free slots are reused without
//!   re-calling `VirtualAlloc(MEM_COMMIT)`. These MUST NOT be decommitted here
//!   and are routed cleanly to the existing `DiscardVirtualMemory`/`MEM_RESET`
//!   fallback!
//! - **Strict Interior 4 KiB Alignment:** Partial head/tail pages are NEVER
//!   decommitted (`first = start.next_multiple_of(4096)`, `last = end - end % 4096`).
//! - **Diagnostic Opt-Out:** `PEGASUS_POST_PLACE_DECOMMIT=0` (or `off`/`false`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};

/// Windows virtual-memory page granularity (4 KiB).
pub(crate) const OS_PAGE: usize = 4096;
/// `pager::maps::BLOCK_FROM` (`61,442` bytes): smallest chunk allocated as an
/// exclusive 64 KiB-aligned buddy block (safe for immediate `MEM_DECOMMIT`).
pub(crate) const BLOCK_CHUNK_MIN: usize = 61_442;
/// `pager::PAGE` (`64 KiB`): buddy-block alignment boundary.
const PAGER_BLOCK_ALIGN: usize = 0x1_0000;

static DECOMMITTED_BYTES: AtomicU64 = AtomicU64::new(0);
static DECOMMITTED_RUNS: AtomicU64 = AtomicU64::new(0);
static DECOMMIT_FALLBACK_RUNS: AtomicU64 = AtomicU64::new(0);

/// Diagnostic opt-out parser for `PEGASUS_POST_PLACE_DECOMMIT` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether immediate post-place `MEM_DECOMMIT` is enabled.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_POST_PLACE_DECOMMIT").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "mips/decommit: immediate post-place class-B MEM_DECOMMIT policy"
        );
        on
    })
}

/// Planned page-aligned post-place RAM reclamation split between safe
/// block-owned `MEM_DECOMMIT` runs and small-chunk `DiscardVirtualMemory` runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PostPlacePlan {
    /// Whole 4 KiB page runs inside exclusively-owned `>= 61,442 B` block chunks.
    pub(crate) decommit_runs: Vec<(usize, usize)>,
    /// Whole 4 KiB page runs inside shared `< 61,442 B` small-page chunks (or
    /// when `MEM_DECOMMIT` is disabled) returned to `streamed::placed::give_up`.
    pub(crate) fallback_runs: Vec<(usize, usize)>,
    /// Partial head/tail bytes sharing a 4 KiB page with non-texture data.
    pub(crate) shared_boundary_bytes: u64,
}

/// Returns true when a placed physical chunk `(start, size)` is backed by an
/// exclusively-owned buddy block (never a shared `SmallPage`).
#[inline]
pub(crate) const fn is_decommit_safe_chunk(chunk_start: usize, chunk_size: usize) -> bool {
    chunk_start != 0
        && chunk_size >= BLOCK_CHUNK_MIN
        && chunk_start.is_multiple_of(PAGER_BLOCK_ALIGN)
}

/// Trims `[start, end)` strictly inward to whole 4 KiB OS pages.
#[inline]
pub(crate) const fn trim_to_whole_pages(start: usize, end: usize) -> Option<(usize, usize)> {
    if start >= end {
        return None;
    }
    let Some(first) = start.checked_next_multiple_of(OS_PAGE) else {
        return None;
    };
    let last = end - (end % OS_PAGE);
    if first < last {
        Some((first, last))
    } else {
        None
    }
}

/// Plans page-aligned post-place reclamation for live loaded texture ranges
/// `(tex_start, tex_len)` grouped strictly inside their owning `placed_chunks`.
///
/// Never bridges across distinct chunks or non-texture gaps, never touches
/// partial boundary pages, and never marks shared `SmallPage` chunks for
/// `MEM_DECOMMIT`.
pub(crate) fn plan_post_place_reclaim(
    enabled: bool,
    live_textures: &[(usize, usize)],
    placed_chunks: &[(usize, usize)],
) -> PostPlacePlan {
    let mut plan = PostPlacePlan::default();
    if live_textures.is_empty() || placed_chunks.is_empty() {
        return plan;
    }

    // Partition live textures per enclosing chunk so spans never bridge across chunk boundaries.
    let mut by_chunk: Vec<Vec<(usize, usize)>> = vec![Vec::new(); placed_chunks.len()];
    for &(at, len) in live_textures {
        let Some(end) = at.checked_add(len) else {
            continue;
        };
        if len == 0 {
            continue;
        }
        if let Some((idx, _)) = placed_chunks
            .iter()
            .enumerate()
            .find(|&(_, &(c_start, c_len))| {
                c_start
                    .checked_add(c_len)
                    .is_some_and(|c_end| at >= c_start && end <= c_end)
            })
        {
            by_chunk[idx].push((at, end));
        }
    }

    for (chunk_idx, mut spans) in by_chunk.into_iter().enumerate() {
        if spans.is_empty() {
            continue;
        }
        spans.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            match joined.last_mut() {
                Some(last) if start <= last.1 => last.1 = end.max(last.1),
                _ => joined.push((start, end)),
            }
        }
        let (c_start, c_len) = placed_chunks[chunk_idx];
        let can_decommit = enabled && is_decommit_safe_chunk(c_start, c_len);
        for (start, end) in joined {
            let covered = (end - start) as u64;
            if let Some((first, last)) = trim_to_whole_pages(start, end) {
                let whole = (last - first) as u64;
                plan.shared_boundary_bytes += covered.saturating_sub(whole);
                if can_decommit {
                    plan.decommit_runs.push((first, last));
                } else {
                    plan.fallback_runs.push((first, last));
                }
            } else {
                plan.shared_boundary_bytes += covered;
            }
        }
    }

    plan.decommit_runs.sort_unstable();
    plan.fallback_runs.sort_unstable();
    plan
}

/// Executes `VirtualFree(first, last - first, MEM_DECOMMIT)` on each validated
/// whole-page run, preserving the underlying `MEM_RESERVE` VA reservation.
///
/// Returns `(decommitted_bytes, failed_runs_for_fallback)`.
///
/// # Safety
/// Every `(first, last)` in `runs` must lie inside committed, exclusively-owned
/// virtual memory whose VA reservation stays valid for teardown and whose future
/// reuse re-commits via `VirtualAlloc(MEM_COMMIT)`.
pub(crate) unsafe fn execute_decommit_runs(runs: &[(usize, usize)]) -> (u64, Vec<(usize, usize)>) {
    let mut decommitted = 0u64;
    let mut failed = Vec::new();
    for &(first, last) in runs {
        if first == 0
            || first >= last
            || !first.is_multiple_of(OS_PAGE)
            || !(last - first).is_multiple_of(OS_PAGE)
        {
            continue;
        }
        let len = last - first;
        // Never decommit memory taken as GPU-owned (`crate::regions`).
        if crate::regions::touches_taken(first, len) {
            failed.push((first, last));
            continue;
        }
        // SAFETY: Validated whole 4 KiB pages inside exclusively-owned committed
        // class-B streaming block memory; `MEM_DECOMMIT` preserves `MEM_RESERVE`.
        let ok = unsafe { VirtualFree(first as *mut _, len, MEM_DECOMMIT) };
        if ok != 0 {
            decommitted += len as u64;
            DECOMMITTED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
            DECOMMITTED_RUNS.fetch_add(1, Ordering::Relaxed);
        } else {
            DECOMMIT_FALLBACK_RUNS.fetch_add(1, Ordering::Relaxed);
            failed.push((first, last));
        }
    }
    (decommitted, failed)
}

/// Cumulative post-place decommit counters `(bytes, runs, fallback_runs)`.
#[allow(dead_code)]
pub(crate) fn stats_snapshot() -> (u64, u64, u64) {
    (
        DECOMMITTED_BYTES.load(Ordering::Relaxed),
        DECOMMITTED_RUNS.load(Ordering::Relaxed),
        DECOMMIT_FALLBACK_RUNS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
        VirtualAlloc, VirtualQuery,
    };

    #[test]
    fn trim_to_whole_pages_strictly_excludes_partial_head_and_tail_pages() {
        // Exact 2-page span.
        assert_eq!(
            trim_to_whole_pages(0x1_0000, 0x1_2000),
            Some((0x1_0000, 0x1_2000))
        );
        // Partial head + partial tail -> only interior page [0x1_1000..0x1_2000).
        assert_eq!(
            trim_to_whole_pages(0x1_0001, 0x1_2FFF),
            Some((0x1_1000, 0x1_2000))
        );
        // Sub-page or straddling 2 partial pages -> None (never touches shared pages!).
        assert_eq!(trim_to_whole_pages(0x1_0000, 0x1_0FFF), None);
        assert_eq!(trim_to_whole_pages(0x1_0800, 0x1_17FF), None);
        assert_eq!(trim_to_whole_pages(0x2_0000, 0x2_0000), None);
        assert_eq!(trim_to_whole_pages(usize::MAX - 10, usize::MAX), None);
    }

    #[test]
    fn plan_routes_block_chunks_to_decommit_and_small_chunks_to_fallback_without_bridging() {
        let block_chunk = (0x1000_0000usize, 0x2_0000usize); // 128 KiB block (>= 61442, 64 KiB aligned)
        let small_chunk = (0x2000_0000usize, 0x8000usize); // 32 KiB SmallPage chunk (< 61442)
        let chunks = [block_chunk, small_chunk];

        // Inside block_chunk: two touching textures merge cleanly; third after a 4 KiB gap stays separate.
        // Inside small_chunk: whole 16 KiB texture must route to fallback_runs, NEVER decommit_runs!
        let textures = [
            (0x1000_0800, 0x1800), // 0x1000_0800..0x1000_2000
            (0x1000_2000, 0x2400), // touches -> merged 0x1000_0800..0x1000_4400 -> whole pages 0x1000_1000..0x1000_4000
            (0x1000_6000, 0x2000), // separate after gap -> whole pages 0x1000_6000..0x1000_8000
            (0x2000_1000, 0x4000), // small chunk -> fallback ONLY!
        ];

        let plan = plan_post_place_reclaim(true, &textures, &chunks);
        assert_eq!(
            plan.decommit_runs,
            vec![(0x1000_1000, 0x1000_4000), (0x1000_6000, 0x1000_8000)]
        );
        assert_eq!(plan.fallback_runs, vec![(0x2000_1000, 0x2000_5000)]);
        // Boundary bytes: 0x800 head + 0x400 tail = 0xC00.
        assert_eq!(plan.shared_boundary_bytes, 0xC00);

        // Opt-out (`enabled = false`) routes everything to fallback_runs cleanly.
        let disabled = plan_post_place_reclaim(false, &textures, &chunks);
        assert!(disabled.decommit_runs.is_empty());
        assert_eq!(disabled.fallback_runs.len(), 3);
    }

    #[test]
    fn real_windows_mem_decommit_preserves_va_reservation_guard_pages_and_allows_recommit() {
        // Reserve & commit a 128 KiB (2x 64 KiB) block just like `pager::arena::new_block`.
        const SIZE: usize = 0x2_0000;
        // SAFETY: OS virtual memory reservation owned solely by this unit test.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null(), "VirtualAlloc reserve+commit must succeed");
        let base_addr = base as usize;
        assert!(base_addr.is_multiple_of(PAGER_BLOCK_ALIGN));

        // Write sentinel bytes to head guard page (page 0) and tail guard page (page 31).
        // SAFETY: All `SIZE` bytes are committed `PAGE_READWRITE`.
        unsafe {
            std::ptr::write_bytes(base as *mut u8, 0xA5, OS_PAGE);
            std::ptr::write_bytes((base as *mut u8).add(SIZE - OS_PAGE), 0x5A, OS_PAGE);
        }

        // Simulate a loaded texture spanning partial page 0 (`+0x400`) through partial page 31 (`SIZE - 0x400`).
        let chunks = [(base_addr, SIZE)];
        let textures = [(base_addr + 0x400, SIZE - 0x800)];
        let plan = plan_post_place_reclaim(true, &textures, &chunks);
        assert_eq!(
            plan.decommit_runs,
            vec![(base_addr + OS_PAGE, base_addr + SIZE - OS_PAGE)]
        );
        assert!(plan.fallback_runs.is_empty());

        // Execute real `MEM_DECOMMIT` on the 30 interior 4 KiB pages (120 KiB).
        // SAFETY: Exclusive test-owned block; guard pages untouched.
        let (decommitted, failed) = unsafe { execute_decommit_runs(&plan.decommit_runs) };
        assert!(failed.is_empty());
        assert_eq!(decommitted, (SIZE - 2 * OS_PAGE) as u64);

        // Verify interior pages are now `MEM_RESERVE` (commit dropped, VA reservation intact!).
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: Querying our own live allocation.
        let queried = unsafe {
            VirtualQuery(
                (base_addr + OS_PAGE) as *const _,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_ne!(queried, 0);
        assert_eq!(mbi.State, MEM_RESERVE);
        assert_eq!(mbi.RegionSize, SIZE - 2 * OS_PAGE);

        // Verify head and tail guard pages stayed `MEM_COMMIT` with intact sentinel bytes!
        // SAFETY: Guard pages were excluded from decommit.
        unsafe {
            assert!(
                std::slice::from_raw_parts(base as *const u8, OS_PAGE)
                    .iter()
                    .all(|&b| b == 0xA5)
            );
            assert!(
                std::slice::from_raw_parts((base as *const u8).add(SIZE - OS_PAGE), OS_PAGE)
                    .iter()
                    .all(|&b| b == 0x5A)
            );
        }

        // Verify subsequent `pager::arena::give_block`-style whole-block `MEM_DECOMMIT`
        // AND subsequent `new_block`-style `MEM_COMMIT` reuse succeed cleanly!
        // SAFETY: Live test reservation.
        unsafe {
            assert_ne!(VirtualFree(base, SIZE, MEM_DECOMMIT), 0);
            let recommit = VirtualAlloc(base, SIZE, MEM_COMMIT, PAGE_READWRITE);
            assert_eq!(recommit, base);
            (recommit as *mut u8).write_volatile(0xCC);
            assert_eq!((recommit as *const u8).read_volatile(), 0xCC);
            assert_ne!(VirtualFree(base, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn post_place_decommit_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("false")));
    }
}
