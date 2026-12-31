//! O(1) contiguous native descriptor table resolution and 64-slot block-epoch
//! change detection for `draw/tables/build.rs` and `Pass 41` `PromotedTableRange`
//! (`PEGASUS_C6_TABLES=1`).
//!
//! # Snapshot Ordering Contract
//! Callers MUST capture [`NativeTableEpochStamp::capture`] **BEFORE** reading
//! 32-byte title records from descriptor heap memory. Any concurrent mutation to
//! any slot in the covered 64-slot blocks bumps `block_epochs` with `Release`,
//! guaranteeing subsequent `all_blocks_unchanged` / `unchanged_blocks_mask` checks
//! (`Acquire`) never miss a write or reuse a stale table word.

use pegasus_shader::emit::PromotedBinding;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE,
};

use super::heap_map::{BLOCK_SLOTS, ContiguousTableSpan, NativeHeapMapping};

/// Inline block-epoch capacity (`8` blocks = `449..512` title slots with zero heap allocation).
const INLINE_BLOCKS: usize = 8;

/// Snapshot of 64-slot block mutation epochs covering `[first_slot .. first_slot + count)`
/// inside one registered [`NativeHeapMapping`], plus global `stage::changed` and
/// `descriptor::table::forget` epochs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeTableEpochStamp {
    pub heap_id: usize,
    pub first_slot: u32,
    pub count: u32,
    pub first_block: u32,
    pub block_count: u32,
    pub stage_change_epoch: u64,
    pub views_ended_epoch: u64,
    inline: [u64; INLINE_BLOCKS],
    spill: Vec<u64>,
}

impl NativeTableEpochStamp {
    /// Captures all 64-slot block epochs covering `[first_slot .. first_slot + count)`
    /// with `Acquire` ordering. Must be called BEFORE reading title descriptor records.
    #[must_use]
    pub fn capture(map: &NativeHeapMapping, first_slot: u32, count: u32) -> Option<Self> {
        Self::capture_with_epochs(
            map,
            first_slot,
            count,
            super::stage_change_epoch(),
            super::views_ended_epoch(),
        )
    }

    /// Captures block epochs with caller-provided global invalidation epochs (for
    /// deterministic unit testing without cross-test global static interference).
    #[must_use]
    pub fn capture_with_epochs(
        map: &NativeHeapMapping,
        first_slot: u32,
        count: u32,
        stage_change_epoch: u64,
        views_ended_epoch: u64,
    ) -> Option<Self> {
        if count == 0 {
            return None;
        }
        let end = first_slot.checked_add(count)?;
        if end > map.tracked_slots() {
            return None;
        }
        let first_block = first_slot >> 6;
        let last_block = (end - 1) >> 6;
        let block_count = last_block - first_block + 1;

        let mut inline = [0u64; INLINE_BLOCKS];
        let mut spill = Vec::new();
        let n = block_count as usize;
        if n <= INLINE_BLOCKS {
            for (i, dst) in inline[..n].iter_mut().enumerate() {
                *dst = map.block_epoch(first_block as usize + i)?;
            }
        } else {
            spill.reserve_exact(n);
            for i in 0..n {
                spill.push(map.block_epoch(first_block as usize + i)?);
            }
        }

        Some(Self {
            heap_id: map.heap_id(),
            first_slot,
            count,
            first_block,
            block_count,
            stage_change_epoch,
            views_ended_epoch,
            inline,
            spill,
        })
    }

    #[inline]
    fn saved_epochs(&self) -> &[u64] {
        let n = self.block_count as usize;
        if n <= INLINE_BLOCKS {
            &self.inline[..n]
        } else {
            &self.spill
        }
    }

    /// Returns `true` iff NO mutation occurred in any 64-slot block covering this table
    /// span AND neither `stage::changed` nor `descriptor::table::forget` fired since capture.
    #[inline]
    #[must_use]
    pub fn all_blocks_unchanged(&self, map: &NativeHeapMapping) -> bool {
        self.all_blocks_unchanged_with_epochs(
            map,
            super::stage_change_epoch(),
            super::views_ended_epoch(),
        )
    }

    /// Deterministic variant of [`Self::all_blocks_unchanged`] taking explicit global epochs.
    #[inline]
    #[must_use]
    pub fn all_blocks_unchanged_with_epochs(
        &self,
        map: &NativeHeapMapping,
        stage_change_epoch: u64,
        views_ended_epoch: u64,
    ) -> bool {
        if self.block_count == 0
            || self.heap_id != map.heap_id()
            || self.stage_change_epoch != stage_change_epoch
            || self.views_ended_epoch != views_ended_epoch
        {
            return false;
        }
        let fb = self.first_block as usize;
        for (i, &saved) in self.saved_epochs().iter().enumerate() {
            if map.block_epoch(fb + i) != Some(saved) {
                return false;
            }
        }
        true
    }

    /// Validate one sparse read without scanning every block of a global table.
    #[inline]
    pub(crate) fn slot_unchanged(&self, map: &NativeHeapMapping, slot: u32) -> bool {
        self.slot_unchanged_with_epochs(
            map,
            slot,
            super::stage_change_epoch(),
            super::views_ended_epoch(),
        )
    }

    #[inline]
    fn slot_unchanged_with_epochs(
        &self,
        map: &NativeHeapMapping,
        slot: u32,
        stage_change_epoch: u64,
        views_ended_epoch: u64,
    ) -> bool {
        if slot.wrapping_sub(self.first_slot) >= self.count
            || self.heap_id != map.heap_id()
            || self.stage_change_epoch != stage_change_epoch
            || self.views_ended_epoch != views_ended_epoch
        {
            return false;
        }
        let block = slot >> 6;
        map.block_epoch(block as usize)
            == Some(self.saved_epochs()[(block - self.first_block) as usize])
    }

    /// Evaluates per-block epoch invariance ONCE for an upcoming table pass, returning a
    /// [`BlockEpochCheck`] allowing `O(1)` lock-free, atomic-free per-entry queries inside
    /// `draw/tables/build.rs`.
    #[must_use]
    pub fn evaluate_blocks(&self, map: &NativeHeapMapping) -> BlockEpochCheck {
        self.evaluate_blocks_with_epochs(
            map,
            super::stage_change_epoch(),
            super::views_ended_epoch(),
        )
    }

    /// Deterministic variant of [`Self::evaluate_blocks`] taking explicit global epochs.
    #[must_use]
    pub fn evaluate_blocks_with_epochs(
        &self,
        map: &NativeHeapMapping,
        stage_change_epoch: u64,
        views_ended_epoch: u64,
    ) -> BlockEpochCheck {
        let total = self.block_count;
        if total == 0
            || self.heap_id != map.heap_id()
            || self.stage_change_epoch != stage_change_epoch
            || self.views_ended_epoch != views_ended_epoch
        {
            return BlockEpochCheck::all_changed(self.first_block, total);
        }
        self.compare_blocks(|i| map.block_epoch(self.first_block as usize + i))
    }

    /// Compare against the exact version that the rebuild will save. Loading
    /// the map again between deciding to carry a record and stamping it could
    /// attach a writer's newer epoch to the old bytes.
    pub(crate) fn compare_snapshot(&self, fresh: &Self) -> BlockEpochCheck {
        if self.heap_id != fresh.heap_id
            || self.first_slot != fresh.first_slot
            || self.count != fresh.count
            || self.stage_change_epoch != fresh.stage_change_epoch
            || self.views_ended_epoch != fresh.views_ended_epoch
        {
            return BlockEpochCheck::all_changed(self.first_block, self.block_count);
        }
        let epochs = fresh.saved_epochs();
        self.compare_blocks(|i| epochs.get(i).copied())
    }

    fn compare_blocks(&self, get: impl Fn(usize) -> Option<u64>) -> BlockEpochCheck {
        let total = self.block_count;
        let saved = self.saved_epochs();
        let mut unchanged_count = 0u32;
        if saved.len() <= 64 {
            let mut mask = 0u64;
            for (i, &ep) in saved.iter().enumerate() {
                if get(i) == Some(ep) {
                    mask |= 1u64 << i;
                    unchanged_count += 1;
                }
            }
            BlockEpochCheck {
                first_block: self.first_block,
                block_count: total,
                unchanged_blocks: unchanged_count,
                inline_mask: mask,
                spill_mask: Vec::new(),
            }
        } else {
            let mut spill_mask = vec![0u64; saved.len().div_ceil(64)];
            for (i, &ep) in saved.iter().enumerate() {
                if get(i) == Some(ep) {
                    spill_mask[i >> 6] |= 1u64 << (i & 63);
                    unchanged_count += 1;
                }
            }
            BlockEpochCheck {
                first_block: self.first_block,
                block_count: total,
                unchanged_blocks: unchanged_count,
                inline_mask: 0,
                spill_mask,
            }
        }
    }
}

/// Precomputed per-64-slot-block unchanged bitmask produced by
/// [`NativeTableEpochStamp::evaluate_blocks`] so inner draw loops query block
/// invariance with a single register bit test (zero atomics inside the entry loop).
#[derive(Clone, Debug, Default)]
pub struct BlockEpochCheck {
    first_block: u32,
    block_count: u32,
    unchanged_blocks: u32,
    inline_mask: u64,
    spill_mask: Vec<u64>,
}

impl BlockEpochCheck {
    #[inline]
    fn all_changed(first_block: u32, block_count: u32) -> Self {
        Self {
            first_block,
            block_count,
            unchanged_blocks: 0,
            inline_mask: 0,
            spill_mask: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn any_unchanged(&self) -> bool {
        self.unchanged_blocks > 0
    }

    #[inline]
    #[must_use]
    pub const fn all_unchanged(&self) -> bool {
        self.block_count > 0 && self.unchanged_blocks == self.block_count
    }

    #[inline]
    #[must_use]
    pub const fn unchanged_blocks(&self) -> u32 {
        self.unchanged_blocks
    }

    #[inline]
    #[must_use]
    pub const fn total_blocks(&self) -> u32 {
        self.block_count
    }

    /// Returns `true` iff the 64-slot block containing title heap slot `abs_slot`
    /// has not mutated since the owning [`NativeTableEpochStamp`] was captured.
    #[inline]
    #[must_use]
    pub fn is_slot_unchanged(&self, abs_slot: u32) -> bool {
        if self.unchanged_blocks == 0 {
            return false;
        }
        let block = abs_slot >> 6;
        let Some(rel) = block.checked_sub(self.first_block) else {
            return false;
        };
        if rel >= self.block_count {
            return false;
        }
        if self.block_count <= 64 {
            ((self.inline_mask >> rel) & 1) != 0
        } else {
            let idx = (rel >> 6) as usize;
            ((self.spill_mask[idx] >> (rel & 63)) & 1) != 0
        }
    }
}

/// Contiguous title descriptor range extracted from a `Pass 41` (`PEGASUS_C6_TABLES=1`)
/// `PromotedTablePlan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromotedTableRange {
    /// Root parameter index carrying the source descriptor table address.
    pub table_slot: u8,
    /// Minimum dword offset across all entries (multiple of 8 = 32 B view slot).
    pub first_dword: u32,
    /// Number of title view slots spanning `[min_slot ..= max_slot]`.
    pub slot_count: u32,
    /// `true` iff entries are strictly contiguous (`slot_count == entries.len()`).
    pub strictly_contiguous: bool,
}

/// Multi-vendor host descriptor table root handles resolved strictly via `host_inc`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HostTableHandle {
    pub first_slot: u32,
    pub count: u32,
    pub host_inc: u32,
    pub cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
}

/// Stateless O(1) contiguous table resolver bridging [`NativeHeapMapping`] with
/// `draw/tables/` and `Pass 41`'s `PromotedTableRange` (`PEGASUS_C6_TABLES=1`).
pub struct ContiguousTableResolver;

/// Maximum title slot span covered by a single promoted-table epoch fast-check
/// (`512` slots = `8` inline blocks = zero heap allocation).
const MAX_PROMOTED_SPAN_SLOTS: u32 = (INLINE_BLOCKS as u32) * BLOCK_SLOTS;

impl ContiguousTableResolver {
    /// Analyzes a `PromotedTablePlan`'s bindings to determine whether all entries reside
    /// within one single title root table and bounded slot span suitable for O(1)
    /// `NativeHeapMapping` block-epoch validation.
    #[must_use]
    pub fn analyze_promoted_entries(entries: &[PromotedBinding]) -> Option<PromotedTableRange> {
        let first = entries.first()?;
        let table_slot = first.table_slot;
        let mut min_slot = u32::MAX;
        let mut max_slot = 0u32;

        for b in entries {
            if b.table_slot != table_slot || !b.table_dword.is_multiple_of(8) {
                return None;
            }
            let slot = b.table_dword / 8;
            min_slot = min_slot.min(slot);
            max_slot = max_slot.max(slot);
        }

        let slot_count = max_slot.checked_sub(min_slot)?.checked_add(1)?;
        if slot_count == 0 || slot_count > MAX_PROMOTED_SPAN_SLOTS {
            return None;
        }
        let strictly_contiguous = slot_count as usize == entries.len()
            && entries
                .iter()
                .enumerate()
                .all(|(i, b)| b.table_dword / 8 == min_slot + i as u32);

        Some(PromotedTableRange {
            table_slot,
            first_dword: min_slot * 8,
            slot_count,
            strictly_contiguous,
        })
    }

    /// Pure-arithmetic slot-range resolution for a speculative title descriptor table span,
    /// avoiding atomic validity/direct-copy bitmap scans on the per-draw promoted-table hit path.
    #[inline]
    #[must_use]
    pub fn resolve_title_slot_bounds(
        map: &NativeHeapMapping,
        table_addr: u64,
        first_offset_slots: u32,
        slot_count: u32,
    ) -> Option<(u32, u32)> {
        if slot_count == 0 {
            return None;
        }
        let stride = u64::from(map.title_stride());
        let byte_offset = u64::from(first_offset_slots).checked_mul(stride)?;
        let span_va = table_addr.checked_add(byte_offset)?;
        let title_base = map.title_base();
        if span_va < title_base || span_va >= map.title_end() {
            return None;
        }
        let delta = span_va - title_base;
        if !delta.is_multiple_of(stride) {
            return None;
        }
        let first_slot = u32::try_from(delta / stride).ok()?;
        let end = first_slot.checked_add(slot_count)?;
        if end > map.tracked_slots() {
            return None;
        }
        Some((first_slot, slot_count))
    }

    /// Resolves a speculative title descriptor table span starting at
    /// `table_addr + first_offset_slots * title_stride` strictly parameterized by
    /// `host_inc`. Returns `None` cleanly without triggering a strict invariant
    /// violation when the speculative span falls outside/misaligned or its `max_slot`
    /// extends past `map.tracked_slots()`.
    #[inline]
    #[must_use]
    pub fn resolve_title_span(
        map: &NativeHeapMapping,
        table_addr: u64,
        first_offset_slots: u32,
        slot_count: u32,
    ) -> Option<ContiguousTableSpan> {
        let (first_slot, count) =
            Self::resolve_title_slot_bounds(map, table_addr, first_offset_slots, slot_count)?;
        let span_va = map.title_base() + u64::from(first_slot) * u64::from(map.title_stride());
        map.resolve_contiguous_table(span_va, count)
    }

    /// Resolves a host shader-visible table root handle (including dynamic `SINGLES` or
    /// `STAGED` slots used by `PromotedTablePlan`) strictly via `map.host_inc()` (`32 B`
    /// NV/AMD and `64 B` Intel Arc), never assuming `host_inc == 32`.
    #[inline]
    #[must_use]
    pub fn resolve_host_table_handle(
        map: &NativeHeapMapping,
        first_host_slot: u32,
        count: u32,
    ) -> Option<HostTableHandle> {
        if count == 0 {
            return None;
        }
        let end = first_host_slot.checked_add(count)?;
        if end > map.host_total_slots() {
            return None;
        }
        let cpu_ptr = map.host_cpu_ptr(first_host_slot)?;
        let gpu_ptr = map.host_gpu_ptr(first_host_slot)?;
        super::note_promoted_resolution();
        Some(HostTableHandle {
            first_slot: first_host_slot,
            count,
            host_inc: map.host_inc(),
            cpu: D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_ptr },
            gpu: D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu_ptr },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_desc::heap_map::{NativeHeapDesc, NativeHeapKind, ViewClass};
    use pegasus_shader::emit::PromotedKind;

    fn make_view_map(slots: u32, host_inc: u32, host_total: u32) -> NativeHeapMapping {
        NativeHeapMapping::new(
            NativeHeapDesc {
                heap_id: 0x5555,
                kind: NativeHeapKind::CbvSrvUav,
                title_base: 0x100_0000_0000,
                title_stride: 32,
                title_count: slots,
                host_cpu_start: 0x200_0000_0000,
                host_gpu_start: 0x300_0000_0000,
                shadow_cpu_start: 0x400_0000_0000,
                host_inc,
                host_title_limit: slots,
                host_total_slots: host_total,
                null_slot: slots,
            },
            true,
        )
        .unwrap()
    }

    fn binding(table_slot: u8, slot_idx: u32, kind: PromotedKind) -> PromotedBinding {
        PromotedBinding {
            table_slot,
            table_dword: slot_idx * 8,
            kind,
            register: slot_idx,
            dxil_shape: if kind == PromotedKind::Cbv { 13 } else { 2 },
            comp_ty: if kind == PromotedKind::Cbv {
                256
            } else {
                0x409
            },
            cbv_bytes: if kind == PromotedKind::Cbv { 256 } else { 0 },
        }
    }

    #[test]
    fn d47_sparse_owed_reads_validate_only_the_requested_block() {
        let map = make_view_map(8192, 32, 16384);
        let stamp = NativeTableEpochStamp::capture_with_epochs(&map, 7, 5000, 41, 59).unwrap();
        map.invalidate_slot(65);
        let unchanged = |slot| stamp.slot_unchanged_with_epochs(&map, slot, 41, 59);
        assert!(unchanged(7));
        assert!(!unchanged(6));
        assert!(!unchanged(65));
        assert!(unchanged(5006));
        assert!(!unchanged(5007));
        assert!(!stamp.slot_unchanged_with_epochs(&map, 7, 42, 59));
        assert!(!stamp.slot_unchanged_with_epochs(&map, 7, 41, 60));
    }

    #[test]
    fn d47_rebuild_uses_one_version_for_reuse_and_publication() {
        let map = make_view_map(8192, 32, 16384);
        for count in [128, 8192] {
            let prior = NativeTableEpochStamp::capture_with_epochs(&map, 0, count, 7, 9).unwrap();
            let observed =
                NativeTableEpochStamp::capture_with_epochs(&map, 0, count, 7, 9).unwrap();
            // A writer after sampling must not bless carried bytes with its newer version.
            map.invalidate_slot(65);
            assert!(prior.compare_snapshot(&observed).is_slot_unchanged(65));
            assert!(!observed.all_blocks_unchanged_with_epochs(&map, 7, 9));
            let next = NativeTableEpochStamp::capture_with_epochs(&map, 0, count, 7, 9).unwrap();
            let recheck = observed.compare_snapshot(&next);
            assert!(!recheck.is_slot_unchanged(65));
            assert!(recheck.is_slot_unchanged(0));
            if count > 128 {
                assert!(recheck.is_slot_unchanged(count - 1));
            }
            for (stage, ended) in [(8, 9), (7, 10)] {
                let newer =
                    NativeTableEpochStamp::capture_with_epochs(&map, 0, count, stage, ended)
                        .unwrap();
                assert!(!next.compare_snapshot(&newer).any_unchanged());
            }
        }
    }

    #[test]
    fn block_epoch_stamp_elides_unchanged_blocks_and_catches_single_slot_mutations() {
        let map = make_view_map(512, 32, 1024);
        for s in 0..256 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        let stamp =
            NativeTableEpochStamp::capture_with_epochs(&map, 0, 256, 1, 1).expect("capture stamp");
        assert!(stamp.all_blocks_unchanged_with_epochs(&map, 1, 1));

        // Mutating slot 130 (block 2) invalidates ONLY block 2; blocks 0, 1, 3 stay unchanged!
        map.invalidate_slot(130);
        assert!(!stamp.all_blocks_unchanged_with_epochs(&map, 1, 1));
        let check = stamp.evaluate_blocks_with_epochs(&map, 1, 1);
        assert!(!check.all_unchanged());
        assert!(check.any_unchanged());
        assert_eq!(check.unchanged_blocks(), 3);
        assert_eq!(check.total_blocks(), 4);
        assert!(check.is_slot_unchanged(0));
        assert!(check.is_slot_unchanged(63));
        assert!(check.is_slot_unchanged(64));
        assert!(check.is_slot_unchanged(127));
        assert!(!check.is_slot_unchanged(128));
        assert!(!check.is_slot_unchanged(130));
        assert!(!check.is_slot_unchanged(191));
        assert!(check.is_slot_unchanged(192));
        assert!(check.is_slot_unchanged(255));
    }

    #[test]
    fn block_epoch_stamp_large_table_spill_over_64_blocks() {
        // 5000 slots = 79 blocks (> INLINE_BLOCKS=8 and > 64-bit inline_mask -> exercises spill!).
        let map = make_view_map(6000, 64, 8192);
        for s in 0..5000 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        let stamp = NativeTableEpochStamp::capture_with_epochs(&map, 0, 5000, 7, 9)
            .expect("capture large table stamp");
        assert_eq!(stamp.block_count, 79);
        assert!(stamp.all_blocks_unchanged_with_epochs(&map, 7, 9));

        // Mutate one slot in block 70 (slot 4490).
        map.invalidate_slot(70 * 64 + 10);
        let check = stamp.evaluate_blocks_with_epochs(&map, 7, 9);
        assert_eq!(check.unchanged_blocks(), 78);
        assert_eq!(check.total_blocks(), 79);
        assert!(check.is_slot_unchanged(0));
        assert!(check.is_slot_unchanged(69 * 64 + 63));
        assert!(!check.is_slot_unchanged(70 * 64));
        assert!(!check.is_slot_unchanged(70 * 64 + 10));
        assert!(check.is_slot_unchanged(71 * 64));
        assert!(check.is_slot_unchanged(4999));
    }

    #[test]
    fn block_epoch_stamp_invalidates_immediately_on_stage_changed_and_views_forgotten() {
        let _guard = crate::native_desc::GLOBAL_EPOCH_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let map = make_view_map(128, 64, 512);
        map.mark_valid(10, ViewClass::TexSrv, true, false);
        let stamp = NativeTableEpochStamp::capture(&map, 8, 16).unwrap();
        assert!(stamp.all_blocks_unchanged(&map));

        crate::native_desc::on_stage_changed(0x1000, 0x2000);
        assert!(
            !stamp.all_blocks_unchanged(&map),
            "stage::changed must invalidate cached table epoch stamps"
        );

        let stamp2 = NativeTableEpochStamp::capture(&map, 8, 16).unwrap();
        assert!(stamp2.all_blocks_unchanged(&map));
        crate::native_desc::on_views_forgotten();
        assert!(
            !stamp2.all_blocks_unchanged(&map),
            "descriptor::table::forget must invalidate cached table epoch stamps"
        );
    }

    #[test]
    fn contiguous_table_resolver_handles_promoted_tables_across_nvidia_amd_and_intel_arc() {
        let entries = vec![
            binding(2, 4, PromotedKind::Srv),
            binding(2, 5, PromotedKind::Srv),
            binding(2, 6, PromotedKind::Cbv),
            binding(2, 7, PromotedKind::Srv),
        ];
        let range =
            ContiguousTableResolver::analyze_promoted_entries(&entries).expect("contiguous range");
        assert_eq!(range.table_slot, 2);
        assert_eq!(range.first_dword, 32);
        assert_eq!(range.slot_count, 4);
        assert!(range.strictly_contiguous);

        // Multi-table bindings are cleanly rejected from single-span fast path.
        let mixed_tables = vec![
            binding(2, 0, PromotedKind::Srv),
            binding(3, 1, PromotedKind::Srv),
        ];
        assert!(ContiguousTableResolver::analyze_promoted_entries(&mixed_tables).is_none());

        // Verify exact host GPU handle math on NVIDIA (32B, 1M), AMD (32B, 2M), Intel Arc (64B, 1M).
        for (inc, total, dyn_slot) in [
            (32u32, 1_000_000u32, 606_800u32),
            (32u32, 2_097_152u32, 1_704_000u32),
            (64u32, 1_000_000u32, 606_800u32),
        ] {
            let title_limit = crate::descriptor::host::title_end(total);
            let map = make_view_map(title_limit, inc, total);
            let table_addr = map.title_base() + 100 * 32;
            let title_span = ContiguousTableResolver::resolve_title_span(
                &map,
                table_addr,
                range.first_dword / 8,
                range.slot_count,
            )
            .expect("resolve title span");
            assert_eq!(title_span.first_slot, 104);
            assert_eq!(title_span.count, 4);
            assert_eq!(title_span.host_inc, inc);
            assert_eq!(
                title_span.gpu_ptr,
                map.host_gpu_start() + 104u64 * u64::from(inc)
            );

            let host_tbl = ContiguousTableResolver::resolve_host_table_handle(&map, dyn_slot, 4)
                .expect("resolve dynamic host promoted table handle");
            assert_eq!(host_tbl.host_inc, inc);
            assert_eq!(
                host_tbl.gpu.ptr,
                map.host_gpu_start() + u64::from(dyn_slot) * u64::from(inc)
            );
            assert_eq!(
                host_tbl.cpu.ptr,
                map.host_cpu_start() + (dyn_slot as usize) * (inc as usize)
            );
        }
    }

    /// Live RTX 5090 / host D3D12 device test verifying real `GetDescriptorHandleIncrementSize`,
    /// real shader-visible `CBV_SRV_UAV` + `SAMPLER` heaps paired with CPU-only shadow heaps,
    /// `NativeHeapMapping` handle math, and hardware `CopyDescriptorsSimple` with 0 errors.
    /// Gracefully skips if no D3D12 hardware/WARP device is available.
    #[test]
    fn live_d3d12_native_desc_heaps_and_copy_descriptors_simple() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
        };

        let mut device_opt: Option<ID3D12Device> = None;
        // SAFETY: Standard D3D12 device creation probe; graceful skip if headless/unavailable.
        let created = unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device_opt) };
        let Ok(()) = created else {
            eprintln!("skipping live D3D12 native_desc test: no D3D12 device available");
            return;
        };
        let Some(device) = device_opt else {
            return;
        };

        let profile = crate::native_desc::DescriptorStrideProfile::from_device(&device);
        assert!(
            profile.validate().is_ok(),
            "real device descriptor increments must validate: {profile:?}"
        );
        eprintln!(
            "live D3D12 DescriptorStrideProfile: view={}B sampler={}B rtv={}B dsv={}B",
            profile.cbv_srv_uav_inc, profile.sampler_inc, profile.rtv_inc, profile.dsv_inc
        );

        // 1. Create real shader-visible CBV_SRV_UAV heap + CPU-only shadow heap.
        const VIEW_SLOTS: u32 = 256;
        let gpu_view_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: VIEW_SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let shadow_view_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: VIEW_SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: valid D3D12 descriptor heap descriptions on live device.
        let gpu_view_heap: ID3D12DescriptorHeap =
            unsafe { device.CreateDescriptorHeap(&gpu_view_desc) }
                .expect("create shader-visible CBV_SRV_UAV heap");
        let shadow_view_heap: ID3D12DescriptorHeap =
            unsafe { device.CreateDescriptorHeap(&shadow_view_desc) }
                .expect("create CPU-only shadow CBV_SRV_UAV heap");

        // SAFETY: live descriptor heaps.
        let (view_cpu_start, view_gpu_start, view_shadow_start) = unsafe {
            (
                gpu_view_heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu_view_heap.GetGPUDescriptorHandleForHeapStart().ptr,
                shadow_view_heap.GetCPUDescriptorHandleForHeapStart().ptr,
            )
        };

        let view_map = NativeHeapMapping::new(
            NativeHeapDesc {
                heap_id: 0x000D_3D12_0001,
                kind: crate::native_desc::NativeHeapKind::CbvSrvUav,
                title_base: 0x0000_0050_0000_0000,
                title_stride: 32,
                title_count: VIEW_SLOTS,
                host_cpu_start: view_cpu_start,
                host_gpu_start: view_gpu_start,
                shadow_cpu_start: view_shadow_start,
                host_inc: profile.cbv_srv_uav_inc,
                host_title_limit: VIEW_SLOTS,
                host_total_slots: VIEW_SLOTS,
                null_slot: VIEW_SLOTS - 1,
            },
            true,
        )
        .expect("live view NativeHeapMapping");

        // Create a real committed 4 KiB buffer to populate genuine SRVs in shadow slots 0..16.
        let buf_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut buf_opt: Option<ID3D12Resource> = None;
        // SAFETY: valid committed default buffer on live device.
        unsafe {
            device
                .CreateCommittedResource(
                    &buf_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &buf_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buf_opt,
                )
                .expect("create committed buffer");
        }
        let buf = buf_opt.expect("committed buffer");

        let mut srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        srv_desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: 0,
            NumElements: 1024,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };

        for slot in 0..16u32 {
            let shadow_h = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: view_map.shadow_cpu_ptr(slot).unwrap(),
            };
            let gpu_cpu_h = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: view_map.host_cpu_ptr(slot).unwrap(),
            };
            // SAFETY: valid buffer, shadow slot, and shader-visible slot.
            unsafe {
                device.CreateShaderResourceView(&buf, Some(&srv_desc), shadow_h);
                device.CopyDescriptorsSimple(
                    1,
                    gpu_cpu_h,
                    shadow_h,
                    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                );
            }
            view_map.mark_valid(slot, ViewClass::TexSrv, true, false);
        }

        // Verify contiguous table resolution + hardware CopyDescriptorsSimple [0..16) -> [64..80).
        let src_span = view_map
            .resolve_contiguous_table(view_map.title_base(), 16)
            .expect("resolve src span");
        assert!(src_span.all_valid && src_span.all_direct_copy_ok);
        assert_eq!(src_span.host_inc, profile.cbv_srv_uav_inc);

        let dst_title_va = view_map.title_base() + 64 * 32;
        let dst_span = view_map
            .resolve_contiguous_table(dst_title_va, 16)
            .expect("resolve dst span");
        assert_eq!(
            dst_span.gpu_ptr,
            view_gpu_start + 64 * u64::from(profile.cbv_srv_uav_inc)
        );

        // SAFETY: `src_span.shadow_cpu_ptr` is in a non-shader-visible heap; both dst ranges are in bounds.
        unsafe {
            device.CopyDescriptorsSimple(
                16,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dst_span.shadow_cpu_ptr,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: src_span.shadow_cpu_ptr,
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            device.CopyDescriptorsSimple(
                16,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: dst_span.cpu_ptr,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: src_span.shadow_cpu_ptr,
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        for s in 64..80u32 {
            view_map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        assert!(view_map.is_range_valid(64, 16));
        assert!(view_map.is_range_direct_copyable(64, 16));

        // 2. Create real shader-visible SAMPLER heap + CPU-only shadow sampler heap.
        const SAMP_SLOTS: u32 = 64;
        let gpu_samp_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: SAMP_SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let shadow_samp_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            NumDescriptors: SAMP_SLOTS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: valid sampler heap descriptions on live device.
        let gpu_samp_heap: ID3D12DescriptorHeap =
            unsafe { device.CreateDescriptorHeap(&gpu_samp_desc) }
                .expect("create shader-visible SAMPLER heap");
        let shadow_samp_heap: ID3D12DescriptorHeap =
            unsafe { device.CreateDescriptorHeap(&shadow_samp_desc) }
                .expect("create CPU-only shadow SAMPLER heap");

        // SAFETY: live sampler heaps.
        let (samp_cpu_start, samp_gpu_start, samp_shadow_start) = unsafe {
            (
                gpu_samp_heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu_samp_heap.GetGPUDescriptorHandleForHeapStart().ptr,
                shadow_samp_heap.GetCPUDescriptorHandleForHeapStart().ptr,
            )
        };

        let samp_map = NativeHeapMapping::new(
            NativeHeapDesc {
                heap_id: 0x000D_3D12_0002,
                kind: crate::native_desc::NativeHeapKind::Sampler,
                title_base: 0x0000_0051_0000_0000,
                title_stride: 16,
                title_count: SAMP_SLOTS,
                host_cpu_start: samp_cpu_start,
                host_gpu_start: samp_gpu_start,
                shadow_cpu_start: samp_shadow_start,
                host_inc: profile.sampler_inc,
                host_title_limit: SAMP_SLOTS,
                host_total_slots: SAMP_SLOTS,
                null_slot: u32::MAX,
            },
            true,
        )
        .expect("live sampler NativeHeapMapping");

        let sampler_desc = D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxAnisotropy: 1,
            MaxLOD: f32::MAX,
            ..Default::default()
        };
        for slot in 0..8u32 {
            let sh = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: samp_map.shadow_cpu_ptr(slot).unwrap(),
            };
            let gh = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: samp_map.host_cpu_ptr(slot).unwrap(),
            };
            // SAFETY: valid sampler slots.
            unsafe {
                device.CreateSampler(&sampler_desc, sh);
                device.CopyDescriptorsSimple(1, gh, sh, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            }
            samp_map.mark_valid(slot, ViewClass::Sampler, true, false);
        }

        // Hardware CopyDescriptorsSimple on samplers [0..8) -> [16..24).
        let samp_dst = samp_map
            .resolve_contiguous_table(samp_map.title_base() + 16 * 16, 8)
            .expect("resolve sampler dst span");
        assert_eq!(
            samp_dst.gpu_ptr,
            samp_gpu_start + 16 * u64::from(profile.sampler_inc)
        );
        // SAFETY: CPU-only shadow source -> shader-visible & shadow destinations.
        unsafe {
            device.CopyDescriptorsSimple(
                8,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: samp_dst.shadow_cpu_ptr,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: samp_map.shadow_cpu_ptr(0).unwrap(),
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            );
            device.CopyDescriptorsSimple(
                8,
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: samp_dst.cpu_ptr,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: samp_map.shadow_cpu_ptr(0).unwrap(),
                },
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            );
        }
        for s in 16..24u32 {
            samp_map.mark_valid(s, ViewClass::Sampler, true, false);
        }
        assert!(samp_map.is_range_direct_copyable(16, 8));

        // Verify zero D3D12 device removal or strict violations.
        // SAFETY: live device query.
        let reason = unsafe { device.GetDeviceRemovedReason() };
        assert!(reason.is_ok(), "D3D12 device removed: {reason:?}");
        assert_eq!(view_map.strict_violations(), 0);
        assert_eq!(samp_map.strict_violations(), 0);
    }

    #[test]
    fn speculative_promoted_table_oob_returns_none_with_zero_strict_violations() {
        for host_inc in [32u32, 64u32] {
            // Uncapped strict map: `max_slot` past `title_count` (504 + 16 = 520 > 512)
            // must return `None` cleanly without triggering a strict violation / panic.
            let strict_map = make_view_map(512, host_inc, 1024);
            let near_end_va = strict_map.title_base() + 504 * 32;
            assert!(
                ContiguousTableResolver::resolve_title_span(&strict_map, near_end_va, 0, 16)
                    .is_none()
            );
            assert!(
                ContiguousTableResolver::resolve_title_span(&strict_map, near_end_va, 4, 8)
                    .is_none()
            );
            // Misaligned speculative address inside `[title_base, title_end)` also returns
            // `None` cleanly with zero strict violations.
            assert!(
                ContiguousTableResolver::resolve_title_span(
                    &strict_map,
                    strict_map.title_base() + 16,
                    0,
                    4,
                )
                .is_none()
            );
            assert_eq!(
                strict_map.strict_violations(),
                0,
                "speculative OOB/misaligned promoted table must record 0 strict violations (inc={host_inc}B)"
            );

            // Capped strict map (`tracked_slots = 256 < title_count = 512`): span crossing
            // `host_title_limit` (`250 + 16 = 266 > 256`) returns `None` with 0 violations.
            let capped_map = NativeHeapMapping::new(
                NativeHeapDesc {
                    heap_id: 0x5556,
                    kind: NativeHeapKind::CbvSrvUav,
                    title_base: 0x100_0000_0000,
                    title_stride: 32,
                    title_count: 512,
                    host_cpu_start: 0x200_0000_0000,
                    host_gpu_start: 0x300_0000_0000,
                    shadow_cpu_start: 0x400_0000_0000,
                    host_inc,
                    host_title_limit: 256,
                    host_total_slots: 512,
                    null_slot: 256,
                },
                true,
            )
            .unwrap();
            let crossing_va = capped_map.title_base() + 250 * 32;
            assert!(
                ContiguousTableResolver::resolve_title_span(&capped_map, crossing_va, 0, 16)
                    .is_none()
            );
            assert_eq!(capped_map.strict_violations(), 0);
        }
    }
}
