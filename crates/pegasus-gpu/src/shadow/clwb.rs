//! Pass 29C-1 (*Project Phoenix*): Unified `CLWB` Exact-Dirty-Range Engine &
//! Per-Shadow `ClwbDirtyLedger`.
//!
//! Routes exact `(guest_va, byte_len)` cache-writeback announcements from:
//! - `+0x04E4_B670` (`xmem_cache_writeback_range`, 33 callers),
//! - `+0x04EC_C830` (`grc_cache_wb_or_gpu_flush`, 6 callers, `edx == 0` path),
//! - `+0x035A_3B80` (`drawpacket_build` unflushed `0x5C`-byte `draw_record` tail),
//! - and other explicit writeback sites
//!
//! into a two-tier bus:
//! 1. **Tier 1 (`crate::heapfeed`):** Announcements wholly inside `FED_COPY`
//!    skip Tier 2 in 2 atomic loads (zero locks).
//! 2. **Tier 2 (`ClwbShadowDirectory` + `ClwbShadowState`):** Spans outside
//!    `FED_COPY` look up owning mirrored `Shadow` buffers in a 64-way
//!    cache-line-aligned shard directory (`256 KiB` buckets + wide list for
//!    `> 4 MiB` buffers) and record coalesced exact byte intervals into each
//!    shadow's [`ClwbDirtyLedger`].
//!
//! # Hardware Portability & Safety Invariants
//! - Dual-mode **ReBAR** (`GPU_UPLOAD` write-only BAR + single coalesced
//!   `_mm_sfence()`) and **non-ReBAR** (`L0 SHARED` / `Card` copy-queue ring)
//!   across NVIDIA, AMD, and Intel Arc.
//! - **Strictly forbids** `OpenExistingHeapFromAddress` /
//!   `OpenExistingHeapFromFileMapping` (Win11 build 26300 WDDM hazard).
//! - Only promotes non-window mirrored shadows residing in non-coherent CPU
//!   write-back memory (`regions::in_wb_non_coherent`, excluding `WC` and
//!   GPU-coherent heaps) to watch-bypassing `Active` mode; all other buffers
//!   preserve full `crate::watch` fallback.
//! - Controlled by `PEGASUS_CLWB_LEDGER` (default ON; `0`/`off` disables) and
//!   `PEGASUS_CLWB_VERIFY` (default OFF; `1` enables self-healing RAM diff
//!   verification that automatically demotes any mismatched shadow back to
//!   `crate::watch`).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};

use crate::watch::PAGE;

/// Number of cache-line-aligned shards in [`ClwbShadowDirectory`].
const DIR_SHARDS: usize = 64;
/// Bucket granularity for sharded address lookup (`256 KiB`).
const CHUNK_SHIFT: u32 = 18;
#[cfg(test)]
const CHUNK_BYTES: u64 = 1u64 << CHUNK_SHIFT;
/// Buffers larger than `4 MiB` are indexed in `WIDE_ENTRIES` instead of
/// fanning out across many shard buckets.
const MAX_SHARDED_BYTES: u64 = 4 << 20;
/// Adjacent dirty spans separated by at most one cache line (64 B) are merged
/// into a single contiguous copy burst to preserve PCIe TLP efficiency.
const COALESCE_GAP_BYTES: usize = 64;
/// Upper bound on distinct dirty intervals stored per shadow before collapsing
/// into a single bounding interval so memory stays strictly bounded.
const MAX_DIRTY_SPANS: usize = 256;

/// Lifecycle state of a [`ClwbShadowState`].
const MODE_UNQUALIFIED: u8 = 0;
const MODE_ACTIVE: u8 = 1;
const MODE_DEMOTED: u8 = 2;

/// Origin of a `CLWB` dirty-range announcement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClwbSource {
    /// `+0x04E4_B670`: `xmem_cache_writeback_range(addr, len)` (33 callers).
    RangeWriteback,
    /// `+0x04EC_C830`: `grc_cache_wb_or_gpu_flush(addr, 0)` (6 tail-JMP callers).
    DescriptorFlush,
    /// `+0x035A_3B80`: post-return `0x5C`-byte `draw_record` tail.
    DrawpacketRecord,
    /// `+0x050F_75C0`: streamed chunk placement writeback.
    StreamedPlace,
    /// `+0x0532_F140`: Bink video plane writeback.
    VideoPlane,
}

/// Diagnostic telemetry counters for [`ClwbDirtyRangeEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClwbStatsSnapshot {
    pub announced_calls: u64,
    pub announced_bytes: u64,
    pub tier2_hits: u64,
    pub tier2_bytes: u64,
    pub shadows_promoted: u64,
    pub shadows_demoted: u64,
    pub drain_zero_skips: u64,
    pub drain_copied_bytes: u64,
    pub verify_mismatches: u64,
}

static STAT_ANNOUNCED_CALLS: AtomicU64 = AtomicU64::new(0);
static STAT_ANNOUNCED_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_TIER2_HITS: AtomicU64 = AtomicU64::new(0);
static STAT_TIER2_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_PROMOTED: AtomicU64 = AtomicU64::new(0);
static STAT_DEMOTED: AtomicU64 = AtomicU64::new(0);
static STAT_DRAIN_ZERO_SKIPS: AtomicU64 = AtomicU64::new(0);
static STAT_DRAIN_COPIED_BYTES: AtomicU64 = AtomicU64::new(0);
static STAT_VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// Returns a cumulative snapshot of `CLWB` dirty-range engine telemetry.
pub fn stats_snapshot() -> ClwbStatsSnapshot {
    ClwbStatsSnapshot {
        announced_calls: STAT_ANNOUNCED_CALLS.load(Ordering::Relaxed),
        announced_bytes: STAT_ANNOUNCED_BYTES.load(Ordering::Relaxed),
        tier2_hits: STAT_TIER2_HITS.load(Ordering::Relaxed),
        tier2_bytes: STAT_TIER2_BYTES.load(Ordering::Relaxed),
        shadows_promoted: STAT_PROMOTED.load(Ordering::Relaxed),
        shadows_demoted: STAT_DEMOTED.load(Ordering::Relaxed),
        drain_zero_skips: STAT_DRAIN_ZERO_SKIPS.load(Ordering::Relaxed),
        drain_copied_bytes: STAT_DRAIN_COPIED_BYTES.load(Ordering::Relaxed),
        verify_mismatches: STAT_VERIFY_MISMATCHES.load(Ordering::Relaxed),
    }
}

/// Compact sorted, non-overlapping list of exact dirty byte intervals `[lo, hi)`
/// relative to a `Shadow`'s base address.
#[derive(Default, Debug)]
pub(crate) struct ClwbSpanList {
    spans: Vec<(usize, usize)>,
}

impl ClwbSpanList {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn as_slice(&self) -> &[(usize, usize)] {
        &self.spans
    }

    /// Inserts `[lo, hi)`, merging overlapping intervals or adjacent intervals
    /// separated by at most [`COALESCE_GAP_BYTES`].
    pub(crate) fn record(&mut self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        let merge_lo = lo.saturating_sub(COALESCE_GAP_BYTES);
        let merge_hi = hi.saturating_add(COALESCE_GAP_BYTES);
        let first = self.spans.partition_point(|&(_, end)| end < merge_lo);
        let mut stop = first;
        let mut merged_lo = lo;
        let mut merged_hi = hi;
        while stop < self.spans.len() && self.spans[stop].0 <= merge_hi {
            merged_lo = merged_lo.min(self.spans[stop].0);
            merged_hi = merged_hi.max(self.spans[stop].1);
            stop += 1;
        }
        if first == stop {
            self.spans.insert(first, (merged_lo, merged_hi));
        } else {
            self.spans[first] = (merged_lo, merged_hi);
            if stop > first + 1 {
                self.spans.drain(first + 1..stop);
            }
        }
        if self.spans.len() > MAX_DIRTY_SPANS {
            let overall_lo = self.spans.first().map_or(merged_lo, |&(a, _)| a);
            let overall_hi = self.spans.last().map_or(merged_hi, |&(_, b)| b);
            self.spans.clear();
            self.spans.push((overall_lo, overall_hi));
        }
    }

    /// Returns `true` iff any recorded dirty interval intersects `[req_lo, req_hi)`.
    pub(crate) fn has_overlap(&self, req_lo: usize, req_hi: usize) -> bool {
        if req_lo >= req_hi || self.spans.is_empty() {
            return false;
        }
        let idx = self.spans.partition_point(|&(_, end)| end <= req_lo);
        idx < self.spans.len() && self.spans[idx].0 < req_hi
    }

    /// Extracts every dirty sub-interval intersecting `[req_lo, req_hi)` into
    /// `out`, preserving any dirty bytes lying strictly outside `[req_lo, req_hi)`.
    pub(crate) fn drain_intersecting(
        &mut self,
        req_lo: usize,
        req_hi: usize,
        out: &mut Vec<(usize, usize)>,
    ) {
        if req_lo >= req_hi || self.spans.is_empty() {
            return;
        }
        let first = self.spans.partition_point(|&(_, end)| end <= req_lo);
        if first >= self.spans.len() || self.spans[first].0 >= req_hi {
            return;
        }
        let mut stop = first;
        while stop < self.spans.len() && self.spans[stop].0 < req_hi {
            stop += 1;
        }
        let mut left_rem: Option<(usize, usize)> = None;
        let mut right_rem: Option<(usize, usize)> = None;
        for &(a, b) in &self.spans[first..stop] {
            let take_lo = a.max(req_lo);
            let take_hi = b.min(req_hi);
            if take_lo < take_hi {
                out.push((take_lo, take_hi));
            }
            if a < req_lo {
                left_rem = Some((a, req_lo));
            }
            if b > req_hi {
                right_rem = Some((req_hi, b));
            }
        }
        match (left_rem, right_rem) {
            (None, None) => {
                self.spans.drain(first..stop);
            }
            (Some(l), None) => {
                self.spans[first] = l;
                if stop > first + 1 {
                    self.spans.drain(first + 1..stop);
                }
            }
            (None, Some(r)) => {
                self.spans[first] = r;
                if stop > first + 1 {
                    self.spans.drain(first + 1..stop);
                }
            }
            (Some(l), Some(r)) => {
                if stop - first == 1 {
                    self.spans[first] = l;
                    self.spans.insert(first + 1, r);
                } else {
                    self.spans[first] = l;
                    self.spans[first + 1] = r;
                    if stop > first + 2 {
                        self.spans.drain(first + 2..stop);
                    }
                }
            }
        }
    }
}

struct ClwbLedgerInner {
    spans: ClwbSpanList,
    /// Per-64 KiB page baseline-synced bitmap (bit = 1 once initial title bytes
    /// covering the full in-shadow slice of that page have been copied).
    init_pages: Vec<u64>,
    init_page_count: usize,
    total_pages: usize,
    first_page: usize,
}

impl ClwbLedgerInner {
    fn new(start: u64, len: u64) -> Self {
        let page = PAGE as u64;
        let first_page = (start / page) as usize;
        let total_pages = if len == 0 {
            0
        } else {
            ((start.saturating_add(len)).div_ceil(page) - start / page) as usize
        };
        let words = total_pages.div_ceil(64);
        Self {
            spans: ClwbSpanList::default(),
            init_pages: vec![0u64; words],
            init_page_count: 0,
            total_pages,
            first_page,
        }
    }

    #[inline]
    fn page_initialized(&self, rel_page: usize) -> bool {
        let word = rel_page >> 6;
        let bit = 1u64 << (rel_page & 63);
        self.init_pages.get(word).is_some_and(|&w| (w & bit) != 0)
    }

    #[inline]
    fn mark_page_initialized(&mut self, rel_page: usize) {
        let word = rel_page >> 6;
        let bit = 1u64 << (rel_page & 63);
        if let Some(slot) = self.init_pages.get_mut(word)
            && (*slot & bit) == 0
        {
            *slot |= bit;
            self.init_page_count += 1;
        }
    }
}

/// Per-`Shadow` exact-dirty-range ledger (`ClwbDirtyLedger`).
pub(crate) struct ClwbShadowState {
    shadow_id: u64,
    start: u64,
    len: u64,
    /// True only when this mirrored shadow resides in non-coherent CPU WB
    /// memory (never WC heaps, never GPU-coherent heaps, never loose windows).
    eligible: bool,
    mode: AtomicU8,
    all_pages_initialized: AtomicBool,
    dirty_non_empty: AtomicBool,
    inner: Mutex<ClwbLedgerInner>,
}

impl ClwbShadowState {
    /// Creates a new per-`Shadow` ledger, automatically determining whether
    /// `[start, start + len)` is eligible for watch-bypassing `CLWB` tracking.
    pub(crate) fn new(shadow_id: u64, start: u64, len: u64, window: bool) -> Arc<Self> {
        let start_u = start as usize;
        let len_u = len as usize;
        let eligible = !window
            && len > 0
            && !crate::regions::meets_wc_heap(start_u, len_u)
            && !crate::regions::in_coherent(start_u, len_u)
            && crate::regions::in_wb_non_coherent(start_u, len_u);
        Self::with_eligibility(shadow_id, start, len, eligible)
    }

    /// Creates a ledger with explicit `eligible` qualification (used by unit tests
    /// and internal construction).
    pub(crate) fn with_eligibility(
        shadow_id: u64,
        start: u64,
        len: u64,
        eligible: bool,
    ) -> Arc<Self> {
        let inner = ClwbLedgerInner::new(start, len);
        let all_init = inner.total_pages == 0;
        Arc::new(Self {
            shadow_id,
            start,
            len,
            eligible,
            mode: AtomicU8::new(MODE_UNQUALIFIED),
            all_pages_initialized: AtomicBool::new(all_init),
            dirty_non_empty: AtomicBool::new(false),
            inner: Mutex::new(inner),
        })
    }

    #[inline]
    pub(crate) fn shadow_id(&self) -> u64 {
        self.shadow_id
    }

    #[inline]
    pub(crate) fn bounds(&self) -> (u64, u64) {
        (self.start, self.start.saturating_add(self.len))
    }

    /// Returns `true` when this shadow is actively tracked by exact `CLWB`
    /// spans and may bypass `crate::watch` (`GetWriteWatch` / `PAGE_READONLY`
    /// VEH traps).
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.mode.load(Ordering::Acquire) == MODE_ACTIVE
    }

    /// Demotes this shadow back to `crate::watch` fallback permanently
    /// (invoked by `PEGASUS_CLWB_VERIFY=1` if an unannounced write is ever observed).
    pub(crate) fn demote_to_watch(&self) {
        let prev = self.mode.swap(MODE_DEMOTED, Ordering::AcqRel);
        if prev != MODE_DEMOTED {
            STAT_DEMOTED.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                shadow_id = self.shadow_id,
                start = format_args!("{:#x}", self.start),
                len = self.len,
                "clwb_ledger: demoted shadow back to watch.rs fallback"
            );
        }
    }

    /// Records an exact dirty byte span `[abs_lo, abs_hi)` clipped to this
    /// shadow. Promotes an eligible shadow to [`MODE_ACTIVE`] on its first
    /// writeback announcement. Ineligible (WC / GPU-coherent / window) or
    /// demoted shadows return `0` without acquiring the ledger lock.
    pub(crate) fn record_clwb(&self, abs_lo: u64, abs_hi: u64, _source: ClwbSource) -> usize {
        if !self.eligible {
            return 0;
        }
        let end = self.start.saturating_add(self.len);
        let lo = abs_lo.max(self.start);
        let hi = abs_hi.min(end);
        if lo >= hi {
            return 0;
        }
        let rel_lo = (lo - self.start) as usize;
        let rel_hi = (hi - self.start) as usize;

        let cur = self.mode.load(Ordering::Acquire);
        if cur == MODE_DEMOTED {
            return 0;
        }
        if cur == MODE_UNQUALIFIED
            && self
                .mode
                .compare_exchange(
                    MODE_UNQUALIFIED,
                    MODE_ACTIVE,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            STAT_PROMOTED.fetch_add(1, Ordering::Relaxed);
        }

        // Re-check demotion after promotion CAS in case verifier demoted concurrently.
        if self.mode.load(Ordering::Acquire) == MODE_DEMOTED {
            return 0;
        }

        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.spans.record(rel_lo, rel_hi);
        self.dirty_non_empty.store(true, Ordering::Release);
        (hi - lo) as usize
    }

    /// Returns `true` iff any pending exact `CLWB` dirty span overlaps
    /// `[abs_lo, abs_hi)` (used by `Shadow::stale_why`).
    pub(crate) fn has_dirty_in(&self, abs_lo: usize, abs_hi: usize) -> bool {
        if !self.dirty_non_empty.load(Ordering::Acquire) {
            return false;
        }
        let copy_lo = self.start as usize;
        let copy_hi = copy_lo.saturating_add(self.len as usize);
        let lo = abs_lo.max(copy_lo);
        let hi = abs_hi.min(copy_hi);
        if lo >= hi {
            return false;
        }
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        guard.spans.has_overlap(lo - copy_lo, hi - copy_lo)
    }

    /// Drains all bytes needing upload inside `[abs_lo, abs_hi)` into `out_abs`
    /// as sorted, merged absolute `(lo, hi)` byte spans:
    /// 1. Any 64 KiB page never baseline-synced yet is included once and marked
    ///    initialized iff `[abs_lo, abs_hi)` covers its entire in-shadow extent.
    /// 2. Any exact `CLWB` dirty span intersecting `[abs_lo, abs_hi)` is drained
    ///    while preserving dirty spans outside `[abs_lo, abs_hi)`.
    ///
    /// Fast path: when all pages are initialized and `dirty_non_empty == false`,
    /// returns immediately with **zero locks** and **zero copies**.
    pub(crate) fn drain_for_update(
        &self,
        abs_lo: usize,
        abs_hi: usize,
        out_abs: &mut Vec<(usize, usize)>,
    ) {
        out_abs.clear();
        if abs_lo >= abs_hi {
            return;
        }
        if self.all_pages_initialized.load(Ordering::Acquire)
            && !self.dirty_non_empty.load(Ordering::Acquire)
        {
            STAT_DRAIN_ZERO_SKIPS.fetch_add(1, Ordering::Relaxed);
            return;
        }

        let copy_lo = self.start as usize;
        let copy_hi = copy_lo.saturating_add(self.len as usize);
        let lo = abs_lo.max(copy_lo);
        let hi = abs_hi.min(copy_hi);
        if lo >= hi {
            return;
        }
        let rel_lo = lo - copy_lo;
        let rel_hi = hi - copy_lo;

        let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::ClwbDrain);
        let mut rel_spans: Vec<(usize, usize)> = Vec::new();
        {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if !self.all_pages_initialized.load(Ordering::Relaxed) {
                let first_req = lo / PAGE;
                let last_req = (hi - 1) / PAGE;
                let mut run_start: Option<usize> = None;
                let mut run_end: usize = 0;
                for p in first_req..=last_req {
                    let rel_p = p - guard.first_page;
                    if !guard.page_initialized(rel_p) {
                        let page_lo = (p * PAGE).max(copy_lo);
                        let page_hi = ((p + 1) * PAGE).min(copy_hi);
                        let piece_lo = page_lo.max(lo) - copy_lo;
                        let piece_hi = page_hi.min(hi) - copy_lo;
                        match run_start {
                            Some(_) if piece_lo <= run_end => run_end = run_end.max(piece_hi),
                            Some(rs) => {
                                rel_spans.push((rs, run_end));
                                run_start = Some(piece_lo);
                                run_end = piece_hi;
                            }
                            None => {
                                run_start = Some(piece_lo);
                                run_end = piece_hi;
                            }
                        }
                        if lo <= page_lo && page_hi <= hi {
                            guard.mark_page_initialized(rel_p);
                        }
                    }
                }
                if let Some(rs) = run_start {
                    rel_spans.push((rs, run_end));
                }
                if guard.init_page_count >= guard.total_pages {
                    self.all_pages_initialized.store(true, Ordering::Release);
                }
            }
            guard
                .spans
                .drain_intersecting(rel_lo, rel_hi, &mut rel_spans);
            self.dirty_non_empty
                .store(!guard.spans.is_empty(), Ordering::Release);
        }

        if rel_spans.is_empty() {
            return;
        }
        if rel_spans.len() > 1 {
            rel_spans.sort_unstable();
            let mut dst = 0usize;
            for src in 1..rel_spans.len() {
                let (a, b) = rel_spans[src];
                if a <= rel_spans[dst].1.saturating_add(COALESCE_GAP_BYTES) {
                    rel_spans[dst].1 = rel_spans[dst].1.max(b);
                } else {
                    dst += 1;
                    rel_spans[dst] = (a, b);
                }
            }
            rel_spans.truncate(dst + 1);
        }
        out_abs.extend(
            rel_spans
                .into_iter()
                .map(|(a, b)| (copy_lo + a, copy_lo + b)),
        );
    }

    #[inline]
    pub(crate) fn note_copied(&self, bytes: usize) {
        if bytes > 0 {
            STAT_DRAIN_COPIED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn note_verify_mismatch(&self) {
        STAT_VERIFY_MISMATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

// === 64-Way Cache-Line-Aligned Shadow Directory ===

struct DirEntry {
    id: u64,
    start: u64,
    end: u64,
    state: Weak<ClwbShadowState>,
}

#[repr(align(64))]
struct DirShard {
    count: AtomicUsize,
    entries: RwLock<Vec<DirEntry>>,
}

impl DirShard {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            entries: RwLock::new(Vec::new()),
        }
    }
}

/// Lock-free / 64-shard address directory mapping non-fed guest VA spans to
/// live mirrored `Shadow` ledgers with zero global lock contention.
pub(crate) struct ClwbShadowDirectory {
    total: AtomicUsize,
    shards: [DirShard; DIR_SHARDS],
    wide_count: AtomicUsize,
    wide: RwLock<Vec<DirEntry>>,
}

impl ClwbShadowDirectory {
    const fn new() -> Self {
        Self {
            total: AtomicUsize::new(0),
            shards: [const { DirShard::new() }; DIR_SHARDS],
            wide_count: AtomicUsize::new(0),
            wide: RwLock::new(Vec::new()),
        }
    }

    #[inline]
    const fn shard_for_chunk(chunk: u64) -> usize {
        ((chunk ^ (chunk >> 6)) as usize) & (DIR_SHARDS - 1)
    }

    pub(crate) fn register(&self, state: &Arc<ClwbShadowState>) {
        if !state.eligible {
            return;
        }
        let (start, end) = state.bounds();
        if start >= end {
            return;
        }
        let len = end - start;
        let id = state.shadow_id();
        if len > MAX_SHARDED_BYTES {
            let mut w = self.wide.write().unwrap_or_else(PoisonError::into_inner);
            w.retain(|e| e.state.strong_count() > 0 && e.id != id);
            w.push(DirEntry {
                id,
                start,
                end,
                state: Arc::downgrade(state),
            });
            self.wide_count.store(w.len(), Ordering::Release);
            self.total.fetch_add(1, Ordering::Release);
            return;
        }

        let first_chunk = start >> CHUNK_SHIFT;
        let last_chunk = (end - 1) >> CHUNK_SHIFT;
        // Deduplicate shard indices if a multi-chunk span wraps modulo 64.
        let mut touched = [false; DIR_SHARDS];
        for chunk in first_chunk..=last_chunk {
            let s_idx = Self::shard_for_chunk(chunk);
            if touched[s_idx] {
                continue;
            }
            touched[s_idx] = true;
            let shard = &self.shards[s_idx];
            let mut entries = shard
                .entries
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            entries.retain(|e| e.state.strong_count() > 0 && e.id != id);
            entries.push(DirEntry {
                id,
                start,
                end,
                state: Arc::downgrade(state),
            });
            shard.count.store(entries.len(), Ordering::Release);
        }
        self.total.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn unregister(&self, state: &ClwbShadowState) {
        let (start, end) = state.bounds();
        if start >= end {
            return;
        }
        let len = end - start;
        let id = state.shadow_id();
        let mut removed = false;
        if len > MAX_SHARDED_BYTES {
            let mut w = self.wide.write().unwrap_or_else(PoisonError::into_inner);
            let before = w.len();
            w.retain(|e| e.id != id && e.state.strong_count() > 0);
            removed = w.len() < before;
            self.wide_count.store(w.len(), Ordering::Release);
        } else {
            let first_chunk = start >> CHUNK_SHIFT;
            let last_chunk = (end - 1) >> CHUNK_SHIFT;
            let mut touched = [false; DIR_SHARDS];
            for chunk in first_chunk..=last_chunk {
                let s_idx = Self::shard_for_chunk(chunk);
                if touched[s_idx] {
                    continue;
                }
                touched[s_idx] = true;
                let shard = &self.shards[s_idx];
                if shard.count.load(Ordering::Acquire) == 0 {
                    continue;
                }
                let mut entries = shard
                    .entries
                    .write()
                    .unwrap_or_else(PoisonError::into_inner);
                let before = entries.len();
                entries.retain(|e| e.id != id && e.state.strong_count() > 0);
                if entries.len() < before {
                    removed = true;
                }
                shard.count.store(entries.len(), Ordering::Release);
            }
        }
        if removed {
            let _ = self
                .total
                .try_update(Ordering::AcqRel, Ordering::Relaxed, |n| {
                    Some(n.saturating_sub(1))
                });
        }
    }

    /// Delivers `[lo, hi)` to every registered shadow overlapping it,
    /// returning `(matched_shadows, total_recorded_bytes)`.
    pub(crate) fn deliver_range(&self, lo: u64, hi: u64, source: ClwbSource) -> (usize, usize) {
        if lo >= hi || self.total.load(Ordering::Acquire) == 0 {
            return (0, 0);
        }
        let _stall = crate::stall_prof::scope(crate::stall_prof::StallBucket::ClwbDeliver);
        let mut hits = 0usize;
        let mut bytes = 0usize;

        // Deduplicate shadows straddling multiple 256 KiB chunks.
        let mut seen_inline = [0u64; 16];
        let mut seen_len = 0usize;
        let mut seen_overflow: Vec<u64> = Vec::new();
        let mut mark_seen = |id: u64| -> bool {
            if seen_inline[..seen_len].contains(&id) {
                return false;
            }
            if seen_len < seen_inline.len() {
                seen_inline[seen_len] = id;
                seen_len += 1;
                return true;
            }
            if seen_overflow.contains(&id) {
                return false;
            }
            seen_overflow.push(id);
            true
        };

        let first_chunk = lo >> CHUNK_SHIFT;
        let last_chunk = (hi - 1) >> CHUNK_SHIFT;
        let max_chunks = (last_chunk - first_chunk + 1).min(DIR_SHARDS as u64);
        let mut visited_shard = [false; DIR_SHARDS];
        for step in 0..max_chunks {
            let s_idx = Self::shard_for_chunk(first_chunk + step);
            if visited_shard[s_idx] {
                continue;
            }
            visited_shard[s_idx] = true;
            let shard = &self.shards[s_idx];
            if shard.count.load(Ordering::Acquire) == 0 {
                continue;
            }
            let entries = shard.entries.read().unwrap_or_else(PoisonError::into_inner);
            for entry in entries.iter() {
                if entry.start < hi
                    && entry.end > lo
                    && mark_seen(entry.id)
                    && let Some(state) = entry.state.upgrade()
                {
                    let rec = state.record_clwb(lo, hi, source);
                    if rec > 0 {
                        hits += 1;
                        bytes += rec;
                    }
                }
            }
        }

        if self.wide_count.load(Ordering::Acquire) != 0 {
            let entries = self.wide.read().unwrap_or_else(PoisonError::into_inner);
            for entry in entries.iter() {
                if entry.start < hi
                    && entry.end > lo
                    && mark_seen(entry.id)
                    && let Some(state) = entry.state.upgrade()
                {
                    let rec = state.record_clwb(lo, hi, source);
                    if rec > 0 {
                        hits += 1;
                        bytes += rec;
                    }
                }
            }
        }
        (hits, bytes)
    }
}

static CLWB_DIR: ClwbShadowDirectory = ClwbShadowDirectory::new();

pub(crate) fn register_shadow(state: &Arc<ClwbShadowState>) {
    CLWB_DIR.register(state);
}

pub(crate) fn unregister_shadow(state: &ClwbShadowState) {
    CLWB_DIR.unregister(state);
}

/// Clips `[lo, hi)` around an optional excluded `[excl_lo, excl_hi)` interval
/// (e.g., `heapfeed`'s `FED_COPY`), emitting up to two disjoint outside spans.
#[inline]
pub(crate) fn clip_outside_fed(
    lo: u64,
    hi: u64,
    fed: Option<(u64, u64)>,
) -> ([Option<(u64, u64)>; 2], bool) {
    if lo >= hi {
        return ([None, None], false);
    }
    let Some((fed_lo, fed_hi)) = fed else {
        return ([Some((lo, hi)), None], false);
    };
    if lo >= fed_lo && hi <= fed_hi {
        return ([None, None], true);
    }
    if hi <= fed_lo || lo >= fed_hi {
        return ([Some((lo, hi)), None], false);
    }
    let left = (lo < fed_lo).then_some((lo, fed_lo));
    let right = (hi > fed_hi).then_some((fed_hi, hi));
    ([left, right], true)
}

/// Unified `ClwbDirtyRangeEngine` entry point invoked by title-side `clwb` and
/// `drawpacket_build` hooks (`pegasus_hle::clwb::announce`).
///
/// Ranges wholly inside `heapfeed`'s `FED_COPY` exit in two atomic loads with
/// zero lock overhead; ranges partially or wholly outside `FED_COPY` are
/// recorded into Tier-2 [`ClwbShadowState`] dirty ledgers when
/// `PEGASUS_CLWB_LEDGER` is enabled.
#[inline]
pub fn announce_outside_fed(guest_va: usize, byte_len: usize, source: ClwbSource) {
    if guest_va == 0 || byte_len == 0 || !crate::perf_flags::opt_clwb_ledger() {
        return;
    }
    STAT_ANNOUNCED_CALLS.fetch_add(1, Ordering::Relaxed);
    STAT_ANNOUNCED_BYTES.fetch_add(byte_len as u64, Ordering::Relaxed);

    let lo = guest_va as u64;
    let hi = lo.saturating_add(byte_len as u64);
    let (outside_spans, _) = clip_outside_fed(lo, hi, crate::heapfeed::fed_bounds());
    let mut total_hits = 0usize;
    let mut total_bytes = 0usize;
    for span in outside_spans.into_iter().flatten() {
        let (h, b) = CLWB_DIR.deliver_range(span.0, span.1, source);
        total_hits += h;
        total_bytes += b;
    }
    if total_hits > 0 {
        STAT_TIER2_HITS.fetch_add(total_hits as u64, Ordering::Relaxed);
        STAT_TIER2_BYTES.fetch_add(total_bytes as u64, Ordering::Relaxed);
    }
}

/// Returns whether the `PEGASUS_CLWB_LEDGER` engine is enabled.
#[inline]
pub fn is_enabled() -> bool {
    crate::perf_flags::opt_clwb_ledger()
}

/// Public re-export hook point for `pegasus_gpu::clwb`.
#[cfg(test)]
pub(crate) const fn chunk_bytes_for_test() -> u64 {
    CHUNK_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_list_merges_overlapping_and_cacheline_adjacent_ranges_and_drains_partially() {
        let mut list = ClwbSpanList::default();
        // Two 64B cache-line writes separated by 64B coalesce into one PCIe burst.
        list.record(0x100, 0x140);
        list.record(0x180, 0x1C0);
        assert_eq!(list.as_slice(), &[(0x100, 0x1C0)]);

        // A distant write stays separate.
        list.record(0x1000, 0x105C);
        assert_eq!(list.as_slice(), &[(0x100, 0x1C0), (0x1000, 0x105C)]);
        assert!(list.has_overlap(0x1020, 0x1030));
        assert!(!list.has_overlap(0x200, 0x1000));

        // Draining a middle slice [0x140, 0x180) splits (0x100, 0x1C0) and preserves both tails!
        let mut drained = Vec::new();
        list.drain_intersecting(0x140, 0x180, &mut drained);
        assert_eq!(drained, vec![(0x140, 0x180)]);
        assert_eq!(
            list.as_slice(),
            &[(0x100, 0x140), (0x180, 0x1C0), (0x1000, 0x105C)]
        );

        // Draining [0, 0x200) leaves (0x1000, 0x105C) untouched.
        drained.clear();
        list.drain_intersecting(0x0, 0x200, &mut drained);
        assert_eq!(drained, vec![(0x100, 0x140), (0x180, 0x1C0)]);
        assert_eq!(list.as_slice(), &[(0x1000, 0x105C)]);

        // Inserting MAX_DIRTY_SPANS + 1 disjoint spans collapses cleanly into one bounding span.
        let mut big = ClwbSpanList::default();
        for i in 0..=MAX_DIRTY_SPANS {
            let base = i * 512;
            big.record(base, base + 64);
        }
        assert_eq!(big.as_slice().len(), 1);
        assert_eq!(big.as_slice()[0].0, 0);
        assert_eq!(big.as_slice()[0].1, MAX_DIRTY_SPANS * 512 + 64);
    }

    #[test]
    fn partial_initial_sync_never_drops_uninitialized_pages_and_fast_skips_clean_updates() {
        let base = 0x2000_0000usize;
        let len = 2 * PAGE;
        let state = ClwbShadowState::with_eligibility(77, base as u64, len as u64, true);
        assert!(!state.is_active());

        // First CLWB announcement promotes eligible shadow to Active.
        assert_eq!(
            state.record_clwb(
                base as u64 + 0x100,
                base as u64 + 0x15C,
                ClwbSource::DrawpacketRecord
            ),
            0x5C
        );
        assert!(state.is_active());

        // First update covers only page 0 -> syncs all of page 0, leaves page 1 uninitialized.
        let mut out = Vec::new();
        state.drain_for_update(base, base + PAGE, &mut out);
        assert_eq!(out, vec![(base, base + PAGE)]);

        // Second update of page 0 with no new CLWB -> 0 bytes copied!
        state.drain_for_update(base, base + PAGE, &mut out);
        assert!(out.is_empty());

        // Page 1 was NOT initialized yet -> first ask of page 1 copies page 1 whole!
        state.drain_for_update(base + PAGE, base + 2 * PAGE, &mut out);
        assert_eq!(out, vec![(base + PAGE, base + 2 * PAGE)]);

        // Now all pages are initialized; clean update hits the lock-free zero-skip fast path.
        assert!(state.all_pages_initialized.load(Ordering::Acquire));
        state.drain_for_update(base, base + 2 * PAGE, &mut out);
        assert!(out.is_empty());

        // A 92-byte drawpacket record CLWB copies ONLY 92 bytes instead of 64 KiB!
        state.record_clwb(
            (base + PAGE + 0x200) as u64,
            (base + PAGE + 0x25C) as u64,
            ClwbSource::DrawpacketRecord,
        );
        state.drain_for_update(base, base + 2 * PAGE, &mut out);
        assert_eq!(out, vec![(base + PAGE + 0x200, base + PAGE + 0x25C)]);

        // Demotion turns off Active mode permanently.
        state.demote_to_watch();
        assert!(!state.is_active());
        assert_eq!(
            state.record_clwb(base as u64, base as u64 + 64, ClwbSource::RangeWriteback),
            0
        );
        assert!(!state.is_active());
    }

    #[test]
    fn sharded_directory_routes_normal_straddling_and_wide_shadows_and_cleans_up() {
        let dir = ClwbShadowDirectory::new();
        let c = chunk_bytes_for_test();
        let small = ClwbShadowState::with_eligibility(1, 0x1_0000_0000, c * 2, true);
        let wide = ClwbShadowState::with_eligibility(2, 0x2_0000_0000, MAX_SHARDED_BYTES * 2, true);
        dir.register(&small);
        dir.register(&wide);

        // Straddling two 256 KiB chunks delivers once (deduplicated) to `small`.
        let (hits, bytes) = dir.deliver_range(
            0x1_0000_0000 + c - 32,
            0x1_0000_0000 + c + 32,
            ClwbSource::RangeWriteback,
        );
        assert_eq!(hits, 1);
        assert_eq!(bytes, 64);
        assert!(small.is_active());
        assert!(small.has_dirty_in(
            (0x1_0000_0000 + c - 32) as usize,
            (0x1_0000_0000 + c + 32) as usize
        ));

        // Wide (> 4 MiB) shadow is delivered via WIDE list.
        let (hits_w, bytes_w) = dir.deliver_range(
            0x2_0000_0000 + 0x400,
            0x2_0000_0000 + 0x480,
            ClwbSource::DescriptorFlush,
        );
        assert_eq!(hits_w, 1);
        assert_eq!(bytes_w, 0x80);
        assert!(wide.is_active());

        // Unregister removes both cleanly.
        dir.unregister(&small);
        dir.unregister(&wide);
        assert_eq!(dir.total.load(Ordering::Acquire), 0);
        let (hits_after, _) =
            dir.deliver_range(0x1_0000_0000, 0x1_0000_0100, ClwbSource::RangeWriteback);
        assert_eq!(hits_after, 0);
    }

    #[test]
    fn clip_outside_fed_skips_fed_interior_and_preserves_straddling_tails() {
        let fed = Some((0x1000, 0x3000));
        // Wholly inside fed -> skipped.
        assert_eq!(clip_outside_fed(0x1200, 0x1400, fed), ([None, None], true));
        // Wholly outside fed -> untouched.
        assert_eq!(
            clip_outside_fed(0x4000, 0x4200, fed),
            ([Some((0x4000, 0x4200)), None], false)
        );
        // Straddling both sides -> both tails preserved.
        assert_eq!(
            clip_outside_fed(0x0800, 0x3800, fed),
            ([Some((0x0800, 0x1000)), Some((0x3000, 0x3800))], true)
        );
        // No fed bounds -> untouched.
        assert_eq!(
            clip_outside_fed(0x1200, 0x1400, None),
            ([Some((0x1200, 0x1400)), None], false)
        );
    }

    #[test]
    fn ineligible_shadow_never_bypasses_watch_fallback() {
        let wc_shadow = ClwbShadowState::with_eligibility(99, 0x3000_0000, 0x10000, false);
        let recorded = wc_shadow.record_clwb(0x3000_0000, 0x3000_0040, ClwbSource::RangeWriteback);
        assert_eq!(recorded, 0);
        assert!(
            !wc_shadow.is_active(),
            "WC/coherent/window shadow must keep watch.rs fallback"
        );
    }
}
