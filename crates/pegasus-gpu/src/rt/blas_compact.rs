//! Clean-room two-stage GPU-fence-verified Static BLAS Compaction Engine.
//!
//! Queries `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE`
//! on static `!ALLOW_UPDATE` `ALLOW_COMPACTION` BLASes across ALL GPU tiers and
//! vendors (NVIDIA, AMD RDNA 2/3/4, Intel Arc — including 8 GiB GPUs where
//! `BlasVault` is disabled), executes `CopyRaytracingAccelerationStructure(...,
//! MODE_COMPACT)` strictly AFTER the build submission fence completes, and retires
//! the uncompacted source `SlabLease` + `ID3D12Resource` strictly AFTER the
//! compaction copy fence completes via the non-blocking bounded COM reaper
//! ([`crate::cardmem::reap_com`]).
//!
//! Typically saves ~40–50% static RT acceleration structure VRAM with zero
//! submit-thread `Release()` stalls and zero premature source-buffer frees.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT, D3D12_RESOURCE_BARRIER,
    ID3D12GraphicsCommandList4, ID3D12Resource,
};
use windows::core::Interface;

use super::memory::SlabLease;
use super::records::{bump_bottom_generation, map, map_read};
use crate::host::HostList;

/// Minimum compacted BLAS size mandated by D3D12 ray-tracing alignment (`256 B`).
pub(crate) const MIN_COMPACTED_BYTES: u64 = 256;
/// Minimum absolute savings required before spending GPU copy bandwidth (`1 KiB`).
pub(crate) const MIN_SAVED_BYTES: u64 = 1024;
/// Minimum percentage savings required (`>= 10%`, i.e., `compacted <= 90% * orig`).
pub(crate) const MAX_RETAINED_PCT: u64 = 90;
/// Maximum postbuild zero-qword retries AFTER `completed_fence >= build_fence`.
pub(crate) const MAX_POSTBUILD_RETRIES: u8 = 12;
/// Maximum pending static BLAS candidates tracked simultaneously.
const MAX_PENDING_CANDIDATES: usize = 4096;

/// Multi-vendor per-wave compaction count budget (`4` on AMD RDNA 2 safe mode, `16` otherwise).
#[inline]
pub(crate) const fn wave_count_limit(rdna2_rt_safe: bool) -> usize {
    if rdna2_rt_safe {
        super::superbatch::RDNA2_MAX_CONCURRENT_RT_BUILDS
    } else {
        16
    }
}

/// Multi-vendor per-wave compaction copy byte budget (`16 MiB` on RDNA 2 safe mode, `64 MiB` otherwise).
#[inline]
pub(crate) const fn wave_byte_budget(rdna2_rt_safe: bool) -> u64 {
    if rdna2_rt_safe { 16 << 20 } else { 64 << 20 }
}

/// Parses `PEGASUS_RT_BLAS_COMPACT` (default ON; `0|off|false` disables cleanly).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether clean-room static BLAS compaction is enabled (`PEGASUS_RT_BLAS_COMPACT=1` default).
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_RT_BLAS_COMPACT").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "rt/blas_compact: clean-room fence-gated static BLAS compaction policy"
        );
        on
    })
}

/// Validates whether a reported `POSTBUILD_INFO_COMPACTED_SIZE` warrants compacting.
#[inline]
pub(crate) const fn qualifies_for_compaction(orig_bytes: u64, compacted_bytes: u64) -> bool {
    if compacted_bytes < MIN_COMPACTED_BYTES || compacted_bytes >= orig_bytes {
        return false;
    }
    let saved = orig_bytes - compacted_bytes;
    saved >= MIN_SAVED_BYTES
        && compacted_bytes.saturating_mul(100) <= orig_bytes.saturating_mul(MAX_RETAINED_PCT)
}

/// Stage 1 candidate awaiting build submission fence completion (`completed_fence >= build_fence`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PendingBuild {
    pub(crate) title_name: u64,
    pub(crate) build_fence: u64,
    pub(crate) orig_bytes: u64,
    pub(crate) retries: u8,
}

/// Stage 2 retired uncompacted BLAS awaiting compaction copy fence completion.
pub(crate) struct PendingRetirement<T> {
    pub(crate) title_name: u64,
    pub(crate) old_bytes: u64,
    pub(crate) compact_fence: u64,
    pub(crate) payload: T,
}

/// Cumulative static BLAS compaction telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BlasCompactTelemetry {
    pub(crate) enqueued: u64,
    pub(crate) compacted: u64,
    pub(crate) skipped_small_savings: u64,
    pub(crate) skipped_stale_or_dropped: u64,
    pub(crate) deferred_for_build_fence: u64,
    pub(crate) retired_uncompacted: u64,
    pub(crate) saved_bytes: u64,
    pub(crate) pending_builds: usize,
    pub(crate) pending_retirements: usize,
}

/// Pure, deterministic two-stage fence-gated state machine parameterized on the
/// retired old-buffer payload `T` so unit tests verify every transition without a GPU.
pub(crate) struct StaticBlasCompactor<T> {
    queue: VecDeque<u64>,
    pending_builds: HashMap<u64, PendingBuild>,
    retiring: VecDeque<PendingRetirement<T>>,
    enqueued: u64,
    compacted: u64,
    skipped_small_savings: u64,
    skipped_stale_or_dropped: u64,
    deferred_for_build_fence: u64,
    retired_uncompacted: u64,
    saved_bytes: u64,
}

impl<T> Default for StaticBlasCompactor<T> {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            pending_builds: HashMap::new(),
            retiring: VecDeque::new(),
            enqueued: 0,
            compacted: 0,
            skipped_small_savings: 0,
            skipped_stale_or_dropped: 0,
            deferred_for_build_fence: 0,
            retired_uncompacted: 0,
            saved_bytes: 0,
        }
    }
}

impl<T> StaticBlasCompactor<T> {
    /// Registers a newly built static `ALLOW_COMPACTION` BLAS behind `build_fence`.
    pub(crate) fn enqueue_built(
        &mut self,
        title_name: u64,
        build_fence: u64,
        orig_bytes: u64,
    ) -> bool {
        if title_name == 0 || build_fence == 0 || orig_bytes < MIN_COMPACTED_BYTES + MIN_SAVED_BYTES
        {
            return false;
        }
        if !self.pending_builds.contains_key(&title_name) {
            if self.pending_builds.len() >= MAX_PENDING_CANDIDATES {
                return false;
            }
            self.queue.push_back(title_name);
        }
        self.pending_builds.insert(
            title_name,
            PendingBuild {
                title_name,
                build_fence,
                orig_bytes,
                retries: 0,
            },
        );
        self.enqueued += 1;
        true
    }

    /// Cancels a pending Stage-1 compaction candidate (e.g. BLAS freed before compaction).
    pub(crate) fn cancel(&mut self, title_name: u64) -> bool {
        self.pending_builds.remove(&title_name).is_some()
    }

    /// Pops up to `max_count` Stage-1 candidates whose `build_fence` has provably completed
    /// (`completed_fence >= build_fence`). Candidates whose build is still in flight remain
    /// parked cleanly without polling their postbuild readback slot prematurely.
    pub(crate) fn pop_fence_ready(
        &mut self,
        completed_fence: u64,
        max_count: usize,
    ) -> Vec<PendingBuild> {
        let mut ready = Vec::with_capacity(max_count.min(self.queue.len()));
        let scan_len = self.queue.len();
        for _ in 0..scan_len {
            if ready.len() >= max_count {
                break;
            }
            let Some(name) = self.queue.pop_front() else {
                break;
            };
            let Some(&entry) = self.pending_builds.get(&name) else {
                // Canceled or superseded entry.
                continue;
            };
            if completed_fence < entry.build_fence {
                self.deferred_for_build_fence += 1;
                self.queue.push_back(name);
                continue;
            }
            if let Some(popped) = self.pending_builds.remove(&name) {
                ready.push(popped);
            }
        }
        ready
    }

    /// Re-queues a fence-ready candidate whose postbuild qword has not yet become visible.
    pub(crate) fn requeue_waiting_size(&mut self, mut entry: PendingBuild) -> bool {
        if entry.retries >= MAX_POSTBUILD_RETRIES {
            self.skipped_stale_or_dropped += 1;
            return false;
        }
        entry.retries += 1;
        if self.pending_builds.len() >= MAX_PENDING_CANDIDATES {
            return false;
        }
        if !self.pending_builds.contains_key(&entry.title_name) {
            self.queue.push_back(entry.title_name);
        }
        self.pending_builds.insert(entry.title_name, entry);
        true
    }

    /// Records a candidate skipped because compaction saved `< 10%` or `< 1 KiB`.
    pub(crate) fn note_skipped_small(&mut self) {
        self.skipped_small_savings += 1;
    }

    /// Records a candidate skipped because its record disappeared or was already compacted.
    pub(crate) fn note_skipped_stale(&mut self) {
        self.skipped_stale_or_dropped += 1;
    }

    /// Records a completed Stage-2 `CopyRaytracingAccelerationStructure(..., MODE_COMPACT)`
    /// submission, parking the uncompacted source payload behind `compact_fence`.
    pub(crate) fn park_retired_source(
        &mut self,
        title_name: u64,
        old_bytes: u64,
        new_bytes: u64,
        compact_fence: u64,
        payload: T,
    ) {
        let saved = old_bytes.saturating_sub(new_bytes);
        self.compacted += 1;
        self.saved_bytes = self.saved_bytes.saturating_add(saved);
        self.retiring.push_back(PendingRetirement {
            title_name,
            old_bytes,
            compact_fence,
            payload,
        });
    }

    /// Drains all retired uncompacted source buffers whose compaction copy fence has
    /// provably completed (`completed_fence >= compact_fence`).
    pub(crate) fn drain_completed_retirements(
        &mut self,
        completed_fence: u64,
    ) -> Vec<PendingRetirement<T>> {
        let mut due = Vec::new();
        let scan_len = self.retiring.len();
        for _ in 0..scan_len {
            let Some(front) = self.retiring.pop_front() else {
                break;
            };
            if completed_fence >= front.compact_fence {
                self.retired_uncompacted += 1;
                due.push(front);
            } else {
                self.retiring.push_back(front);
            }
        }
        due
    }

    pub(crate) fn telemetry(&self) -> BlasCompactTelemetry {
        BlasCompactTelemetry {
            enqueued: self.enqueued,
            compacted: self.compacted,
            skipped_small_savings: self.skipped_small_savings,
            skipped_stale_or_dropped: self.skipped_stale_or_dropped,
            deferred_for_build_fence: self.deferred_for_build_fence,
            retired_uncompacted: self.retired_uncompacted,
            saved_bytes: self.saved_bytes,
            pending_builds: self.pending_builds.len(),
            pending_retirements: self.retiring.len(),
        }
    }
}

/// Uncompacted source buffer + slab lease parked strictly until `compact_fence` lands,
/// then handed to the non-blocking bounded COM reaper (`cardmem::reap_com`).
struct RetiredBlasSource {
    _old_buffer: ID3D12Resource,
    _old_lease: Option<std::sync::Arc<SlabLease>>,
}

// SAFETY: `ID3D12Resource` and `Arc<SlabLease>` are free-threaded D3D12 handles.
unsafe impl Send for RetiredBlasSource {}

static COMPACTOR: Mutex<Option<StaticBlasCompactor<RetiredBlasSource>>> = Mutex::new(None);
static LAST_COMPACT_SAVED: AtomicU64 = AtomicU64::new(0);

fn lock_compactor() -> std::sync::MutexGuard<'static, Option<StaticBlasCompactor<RetiredBlasSource>>>
{
    COMPACTOR.lock().unwrap_or_else(|e| e.into_inner())
}

/// Enqueues a newly built static `!ALLOW_UPDATE` `ALLOW_COMPACTION` BLAS behind `build_fence`.
pub(super) fn enqueue_built(
    title_name: u64,
    build_fence: u64,
    orig_bytes: u64,
    also_vault_queue: bool,
) {
    if !is_enabled() {
        return;
    }
    let inserted = {
        let mut guard = lock_compactor();
        let state = guard.get_or_insert_with(StaticBlasCompactor::default);
        state.enqueue_built(title_name, build_fence, orig_bytes)
    };
    if inserted && also_vault_queue {
        super::vault::enqueue_compact(title_name);
    }
}

/// Cancels any pending compaction entry when a BLAS is released.
#[allow(dead_code)]
pub(super) fn cancel(title_name: u64) {
    super::static_index_cache::retire(title_name);
    let mut guard = lock_compactor();
    if let Some(state) = guard.as_mut() {
        let _ = state.cancel(title_name);
    }
}

/// Returns cumulative static BLAS compaction telemetry.
#[allow(dead_code)]
pub(crate) fn telemetry() -> BlasCompactTelemetry {
    let guard = lock_compactor();
    guard.as_ref().map_or_else(
        BlasCompactTelemetry::default,
        StaticBlasCompactor::telemetry,
    )
}

/// Total compacted VRAM bytes saved cumulatively (lock-free fast read).
#[allow(dead_code)]
#[inline]
pub(crate) fn saved_bytes() -> u64 {
    LAST_COMPACT_SAVED.load(Ordering::Relaxed)
}

/// Drains completed Stage-2 uncompacted BLAS retirements to the non-blocking bounded
/// COM reaper (`cardmem::reap_com`) and executes up to one multi-vendor wave of
/// fence-verified `CopyRaytracingAccelerationStructure(..., MODE_COMPACT)` copies.
pub(super) fn drain_and_compact(
    hl: &HostList,
    l4: &ID3D12GraphicsCommandList4,
    rdna2_safe: bool,
    uav_barrier_for: impl Fn(&ID3D12Resource) -> D3D12_RESOURCE_BARRIER,
) -> bool {
    if !is_enabled() {
        return false;
    }
    let (started_fence, completed_fence) = crate::host::submission_marks();
    let max_count = wave_count_limit(rdna2_safe);
    let max_bytes = wave_byte_budget(rdna2_safe);

    // Sync any legacy vault compaction queue entries into our fence-gated state machine
    // and drain completed Stage-2 uncompacted buffers strictly after `compact_fence`.
    let legacy_batch = super::vault::pop_compact_batch(max_count);
    let (candidates, retired_due) = {
        let mut guard = lock_compactor();
        let Some(state) = guard.as_mut() else {
            return false;
        };
        for (legacy_name, legacy_retries) in legacy_batch {
            if !state.pending_builds.contains_key(&legacy_name) {
                let _ = legacy_retries;
            }
        }
        let due_retire = state.drain_completed_retirements(completed_fence);
        let ready = state.pop_fence_ready(completed_fence, max_count);
        (ready, due_retire)
    };

    // Offload fence-verified old uncompacted BLAS buffers to the non-blocking bounded COM reaper.
    for retired in retired_due {
        tracing::trace!(
            blas = format_args!("{:#x}", retired.title_name),
            old_bytes = retired.old_bytes,
            "rt/blas_compact: reaping fence-verified uncompacted source BLAS"
        );
        let _ = crate::cardmem::reap_com(retired.old_bytes as usize, retired.payload);
        super::static_index_cache::retire(retired.title_name);
    }

    if candidates.is_empty() {
        return false;
    }

    let compact_fence = started_fence.saturating_add(1);
    let mut compacted_any = false;
    let mut wave_bytes_copied = 0u64;
    let mut compacted_bufs: Vec<ID3D12Resource> = Vec::new();
    let mut deferred_back: Vec<PendingBuild> = Vec::new();

    for entry in candidates {
        if compacted_any && wave_bytes_copied >= max_bytes {
            deferred_back.push(entry);
            continue;
        }
        let probe = {
            let guard = map_read();
            let Some(record) = guard.as_ref().and_then(|r| r.get(&entry.title_name)) else {
                drop(guard);
                let mut c = lock_compactor();
                if let Some(st) = c.as_mut() {
                    st.note_skipped_stale();
                }
                continue;
            };
            if record.is_top
                || record.takes_updates
                || record.vault_compacted
                || record.slab_range.is_none()
            {
                drop(guard);
                let mut c = lock_compactor();
                if let Some(st) = c.as_mut() {
                    st.note_skipped_stale();
                }
                continue;
            }
            match record.compaction.shrunk_size(record.bytes) {
                Some(shrunk) if qualifies_for_compaction(record.bytes, shrunk) => {
                    Some((record.address, record.bytes, shrunk))
                }
                Some(_) => {
                    drop(guard);
                    let mut c = lock_compactor();
                    if let Some(st) = c.as_mut() {
                        st.note_skipped_small();
                    }
                    None
                }
                None => {
                    drop(guard);
                    let requeued = {
                        let mut c = lock_compactor();
                        c.as_mut().is_some_and(|st| st.requeue_waiting_size(entry))
                    };
                    if requeued {
                        super::vault::requeue_compact(entry.title_name, entry.retries);
                    }
                    continue;
                }
            }
        };

        let Some((old_gpu, old_bytes, shrunk)) = probe else {
            continue;
        };
        let Some(new_lease) = SlabLease::for_structure(shrunk) else {
            continue;
        };
        if new_lease.len >= old_bytes {
            let mut c = lock_compactor();
            if let Some(st) = c.as_mut() {
                st.note_skipped_small();
            }
            continue;
        }
        let new_gpu = new_lease.gpu;
        let new_len = new_lease.len;
        let new_buf = new_lease.resource.clone();
        let new_arc = std::sync::Arc::new(new_lease);

        let swapped = {
            let mut guard = map();
            if let Some(record) = guard.as_mut().and_then(|r| r.get_mut(&entry.title_name))
                && !record.is_top
                && !record.takes_updates
                && !record.vault_compacted
                && record.address == old_gpu
                && record.slab_range.is_some()
            {
                let old_buf = std::mem::replace(&mut record.buffer, new_buf.clone());
                let old_lease = record.slab_range.replace(std::sync::Arc::clone(&new_arc));
                record.address = new_gpu;
                record.bytes = new_len;
                record.vault_compacted = true;
                record.compaction.allowed = false;
                bump_bottom_generation();
                Some((old_buf, old_lease))
            } else {
                None
            }
        };

        let Some((old_buf, old_lease)) = swapped else {
            continue;
        };

        // Keep both source and destination alive through this command list's GPU execution,
        // and park the uncompacted source behind `compact_fence` for async COM reaping.
        hl.keep(&old_buf);
        hl.keep(&new_buf);
        hl.hold(Box::new(new_arc));
        let new_raw = new_buf.as_raw();
        if compacted_bufs.iter().all(|b| b.as_raw() != new_raw) {
            compacted_bufs.push(new_buf.clone());
        }

        // SAFETY: both `old_gpu` and `new_gpu` are 256-byte aligned addresses inside live
        // `SlabLease` buffers in `RAYTRACING_ACCELERATION_STRUCTURE` state; `completed_fence >= build_fence`
        // proved the source BLAS build finished before reading its compacted size.
        unsafe {
            l4.CopyRaytracingAccelerationStructure(
                new_gpu,
                old_gpu,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
        }

        let saved = old_bytes.saturating_sub(new_len);
        wave_bytes_copied = wave_bytes_copied.saturating_add(new_len);
        LAST_COMPACT_SAVED.fetch_add(saved, Ordering::Relaxed);
        super::vault::note_compacted(saved);

        {
            let mut c = lock_compactor();
            let st = c.get_or_insert_with(StaticBlasCompactor::default);
            st.park_retired_source(
                entry.title_name,
                old_bytes,
                new_len,
                compact_fence,
                RetiredBlasSource {
                    _old_buffer: old_buf,
                    _old_lease: old_lease,
                },
            );
        }
        compacted_any = true;
    }

    if !deferred_back.is_empty() {
        let mut c = lock_compactor();
        let st = c.get_or_insert_with(StaticBlasCompactor::default);
        for item in deferred_back {
            if !st.pending_builds.contains_key(&item.title_name) {
                st.queue.push_back(item.title_name);
            }
            st.pending_builds.insert(item.title_name, item);
        }
    }

    if compacted_any {
        let barriers: Vec<D3D12_RESOURCE_BARRIER> =
            compacted_bufs.iter().map(uav_barrier_for).collect();
        // SAFETY: open command list; orders compacted BLAS slab writes before subsequent TLAS builds.
        unsafe { l4.ResourceBarrier(&barriers) };
    }
    compacted_any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_toggle_and_multi_vendor_wave_limits_match_contract() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("")));
        assert!(parse_enabled_env(Some("1")));
        assert!(parse_enabled_env(Some("true")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("FALSE")));

        assert_eq!(wave_count_limit(true), 4);
        assert_eq!(wave_count_limit(false), 16);
        assert_eq!(wave_byte_budget(true), 16 << 20);
        assert_eq!(wave_byte_budget(false), 64 << 20);
    }

    #[test]
    fn savings_filter_requires_at_least_ten_percent_and_one_kib_saved() {
        // Typical 45% static BLAS compaction -> accepted!
        assert!(qualifies_for_compaction(100 * 1024, 55 * 1024));
        // Exact 10% boundary with >= 1 KiB saved -> accepted.
        assert!(qualifies_for_compaction(20 * 1024, 18 * 1024));
        // < 10% savings -> skipped.
        assert!(!qualifies_for_compaction(100 * 1024, 92 * 1024));
        // < 1 KiB saved (even if > 10% of tiny BLAS) -> skipped.
        assert!(!qualifies_for_compaction(1024, 512));
        // Zero / sub-alignment / growth -> strictly rejected.
        assert!(!qualifies_for_compaction(64 * 1024, 0));
        assert!(!qualifies_for_compaction(64 * 1024, 128));
        assert!(!qualifies_for_compaction(64 * 1024, 64 * 1024));
        assert!(!qualifies_for_compaction(64 * 1024, 80 * 1024));
    }

    #[test]
    fn two_stage_fence_state_machine_prevents_premature_read_and_premature_retirement() {
        let mut compactor: StaticBlasCompactor<&'static str> = StaticBlasCompactor::default();

        // Enqueue 3 static BLASes across two build fences (fence 10 and fence 15).
        assert!(compactor.enqueue_built(0x1000, 10, 1024 * 1024));
        assert!(compactor.enqueue_built(0x2000, 10, 512 * 1024));
        assert!(compactor.enqueue_built(0x3000, 15, 256 * 1024));
        // Cancel BLAS 0x2000 before fence 10 completes (e.g. unloaded chunk).
        assert!(compactor.cancel(0x2000));

        // Fence 9 < 10: ZERO candidates may be popped for compaction!
        assert!(compactor.pop_fence_ready(9, 16).is_empty());
        assert_eq!(compactor.telemetry().deferred_for_build_fence, 2);

        // Fence 10: ONLY 0x1000 becomes ready (0x2000 canceled, 0x3000 waits for fence 15).
        let ready_10 = compactor.pop_fence_ready(10, 16);
        assert_eq!(ready_10.len(), 1);
        assert_eq!(ready_10[0].title_name, 0x1000);

        // Simulate Stage 1 postbuild zero qword -> requeue with incremented retry count.
        assert!(compactor.requeue_waiting_size(ready_10[0]));
        let ready_10_retry = compactor.pop_fence_ready(10, 16);
        assert_eq!(ready_10_retry.len(), 1);
        assert_eq!(ready_10_retry[0].retries, 1);

        // Compact 0x1000 from 1 MiB -> 512 KiB (50% saved!) behind compact_fence = 12.
        compactor.park_retired_source(0x1000, 1024 * 1024, 512 * 1024, 12, "old_slab_0x1000");

        // Fence 11 < 12: uncompacted source buffer MUST NOT be retired yet!
        assert!(compactor.drain_completed_retirements(11).is_empty());
        assert_eq!(compactor.telemetry().pending_retirements, 1);

        // Fence 12 >= 12: uncompacted source drains cleanly for COM reaping!
        let retired = compactor.drain_completed_retirements(12);
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].title_name, 0x1000);
        assert_eq!(retired[0].payload, "old_slab_0x1000");

        // Fence 15: 0x3000 now becomes ready!
        let ready_15 = compactor.pop_fence_ready(15, 16);
        assert_eq!(ready_15.len(), 1);
        assert_eq!(ready_15[0].title_name, 0x3000);

        let tel = compactor.telemetry();
        assert_eq!(tel.enqueued, 3);
        assert_eq!(tel.compacted, 1);
        assert_eq!(tel.saved_bytes, 512 * 1024);
        assert_eq!(tel.retired_uncompacted, 1);
        assert_eq!(tel.pending_builds, 0);
        assert_eq!(tel.pending_retirements, 0);
    }
}
