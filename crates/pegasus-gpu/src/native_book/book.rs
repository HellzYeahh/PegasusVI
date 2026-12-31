//! Generation-tagged, lock-stripped native RAGE resource book (`NativeResourceBook`).
//!
//! Tracks live native-classified RAGE allocations by both `(title_va, size)` interval
//! and ABA-safe [`NativeHandle`] (`{ id, generation }`), with:
//! - A cache-line-aligned seqlock fast-rejection envelope (`min_va`, `max_va`, `active_count`)
//!   so hot lookups outside tracked spans take **zero locks and zero atomic RMWs**.
//! - 16-way VA-striped `RwLock<SpanShard>` maps for lock-stripped concurrent interval lookup.
//! - 16-way striped `RwLock<SlotShard>` generation-tagged handle tables so slot reuse
//!   after fence-gated retirement can never alias a stale [`NativeHandle`].
//! - Named-seam strict invariant verification (`PEGASUS_SEAM_STRICT=1`) catching
//!   overlapping conflicting [`ResourcePurpose`] live registrations and invalid
//!   retirement generations, while safely degrading in normal player builds.

mod physical;
pub(crate) use physical::{Binding, Kind};

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockWriteGuard};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::purpose::{HeapBacking, ResourcePurpose};
use super::retire::{FenceTicket, MultiQueueRetireRing, SendD3D12Resource};

/// Number of VA-range span stripes (256 MiB per stripe -> 4 GiB wrap period).
const SPAN_SHARDS: usize = 16;
const SPAN_STRIPE_SHIFT: u32 = 28; // 256 MiB
#[cfg(test)]
const SPAN_STRIPE_BYTES: u64 = 1u64 << SPAN_STRIPE_SHIFT;

/// Number of generation-tagged handle-slot shards.
const SLOT_SHARDS: usize = 16;

/// Generation-tagged handle identifying a live registration in [`NativeResourceBook`].
///
/// `generation == 0` is reserved for [`NativeHandle::INVALID`]. Whenever a slot is
/// retired and recycled after GPU fence completion, its generation increments (skipping `0`)
/// so stale handles fail ABA checks deterministically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeHandle {
    pub id: u32,
    pub generation: u32,
}

impl NativeHandle {
    /// Sentinel invalid handle.
    pub const INVALID: Self = Self {
        id: u32::MAX,
        generation: 0,
    };

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0 && self.id != u32::MAX
    }
}

/// Registration descriptor passed to [`NativeResourceBook::register`].
pub struct NativeEntryDesc {
    pub title_va: u64,
    pub size: u64,
    pub purpose: ResourcePurpose,
    pub backing: HeapBacking,
    pub watch_exempt: bool,
    /// `true` iff this entry lives in a layer-owned `D3D12_HEAP_TYPE_READBACK` shelf
    /// (`copyback::buffers`), which is never CPU-written by the title even though it
    /// resides outside `regions::owned`.
    pub host_shelf: bool,
    pub gpu_va: u64,
    pub resource: Option<ID3D12Resource>,
    pub mem_flags: u16,
    pub bind_flags: u16,
    pub source_tag: &'static str,
}

impl NativeEntryDesc {
    /// Builds a minimal descriptor with optional resource/GPU VA unset.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        title_va: u64,
        size: u64,
        purpose: ResourcePurpose,
        backing: HeapBacking,
        watch_exempt: bool,
        mem_flags: u16,
        bind_flags: u16,
        source_tag: &'static str,
    ) -> Self {
        Self {
            title_va,
            size,
            purpose,
            backing,
            watch_exempt,
            host_shelf: false,
            gpu_va: 0,
            resource: None,
            mem_flags,
            bind_flags,
            source_tag,
        }
    }

    /// Marks this registration as a layer-owned host `D3D12_HEAP_TYPE_READBACK` shelf.
    #[must_use]
    pub const fn with_host_shelf(mut self) -> Self {
        self.host_shelf = true;
        self
    }
}

/// Cheap owned snapshot returned by [`NativeResourceBook::lookup_span`] /
/// [`NativeResourceBook::lookup_handle`] without holding any internal lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeRecordView {
    pub handle: NativeHandle,
    pub title_va: u64,
    pub size: u64,
    pub purpose: ResourcePurpose,
    pub backing: HeapBacking,
    pub watch_exempt: bool,
    pub host_shelf: bool,
    pub gpu_va: u64,
    pub retiring: bool,
    pub mem_flags: u16,
    pub bind_flags: u16,
}

/// Telemetry snapshot for [`NativeResourceBook`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeBookStats {
    pub live_total: u64,
    pub live_by_purpose: [u64; ResourcePurpose::COUNT],
    pub live_bytes_by_purpose: [u64; ResourcePurpose::COUNT],
    pub registered_total: u64,
    pub retired_total: u64,
    pub retiring_pending: u64,
    pub strict_violations: u64,
    pub watch_bypassed: u64,
}

/// Cache-line-aligned seqlock publishing the global `[min_va, max_va)` envelope
/// and `active_count` for zero-lock, zero-RMW fast rejection on hot paths.
#[repr(align(64))]
struct EnvelopeSeqlock {
    version: AtomicU64,
    active_count: AtomicU64,
    min_va: AtomicU64,
    max_va: AtomicU64,
}

impl EnvelopeSeqlock {
    const fn empty() -> Self {
        Self {
            version: AtomicU64::new(0),
            active_count: AtomicU64::new(0),
            min_va: AtomicU64::new(u64::MAX),
            max_va: AtomicU64::new(0),
        }
    }

    fn publish(&self, active_count: u64, min_va: u64, max_va: u64) {
        let v0 = self.version.load(Ordering::Relaxed);
        debug_assert_eq!(v0 & 1, 0);
        self.version.store(v0.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.active_count.store(active_count, Ordering::Relaxed);
        self.min_va.store(min_va, Ordering::Relaxed);
        self.max_va.store(max_va, Ordering::Relaxed);
        self.version.store(v0.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn try_load(&self) -> Option<(u64, u64, u64)> {
        let v1 = self.version.load(Ordering::Acquire);
        if (v1 & 1) != 0 {
            return None;
        }
        let count = self.active_count.load(Ordering::Acquire);
        let min_va = self.min_va.load(Ordering::Acquire);
        let max_va = self.max_va.load(Ordering::Acquire);
        std::sync::atomic::fence(Ordering::Acquire);
        if self.version.load(Ordering::Acquire) != v1 {
            return None;
        }
        Some((count, min_va, max_va))
    }
}

#[derive(Clone, Copy)]
struct SpanEntry {
    handle: NativeHandle,
    start: u64,
    end: u64,
    purpose: ResourcePurpose,
    backing: HeapBacking,
    watch_exempt: bool,
    host_shelf: bool,
    gpu_va: u64,
    mem_flags: u16,
    bind_flags: u16,
}

impl SpanEntry {
    #[inline]
    const fn to_view(self) -> NativeRecordView {
        NativeRecordView {
            handle: self.handle,
            title_va: self.start,
            size: self.end.saturating_sub(self.start),
            purpose: self.purpose,
            backing: self.backing,
            watch_exempt: self.watch_exempt,
            host_shelf: self.host_shelf,
            gpu_va: self.gpu_va,
            retiring: false,
            mem_flags: self.mem_flags,
            bind_flags: self.bind_flags,
        }
    }
}

#[derive(Clone, Copy)]
struct ShardBounds {
    count: u64,
    min_va: u64,
    max_va: u64,
}

impl ShardBounds {
    const EMPTY: Self = Self {
        count: 0,
        min_va: u64::MAX,
        max_va: 0,
    };
}

#[repr(align(64))]
struct SpanShard {
    /// Keyed by `clipped_start = entry.start.max(stripe_start)` so every disjoint
    /// live allocation overlapping this stripe is found in `O(log N)` via `range(..=addr)`.
    by_clipped_start: RwLock<BTreeMap<u64, SpanEntry>>,
}

impl SpanShard {
    const fn new() -> Self {
        Self {
            by_clipped_start: RwLock::new(BTreeMap::new()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Free,
    Live,
    Retiring,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Release {
    Handle,
    Address,
    Texture,
}

struct HandleSlot {
    // An exact-span registration is shared by distinct texture objects and
    // possibly a separate address-based seam. All are scoped to this generation.
    texture_owners: usize,
    address_owner: bool,
    // Owners can snapshot their tickets in a different order than they release.
    // Retain the per-queue maxima for this generation until the last claim.
    release_ticket: FenceTicket,
    generation: u32,
    state: SlotState,
    title_va: u64,
    size: u64,
    purpose: ResourcePurpose,
    backing: HeapBacking,
    watch_exempt: bool,
    host_shelf: bool,
    gpu_va: u64,
    mem_flags: u16,
    bind_flags: u16,
    resource: Option<SendD3D12Resource>,
    pins: Vec<Arc<dyn physical::Pin>>,
}

struct PendingRetirement {
    handle: NativeHandle,
    ticket: FenceTicket,
    resource: Option<SendD3D12Resource>,
    pins: Vec<Arc<dyn physical::Pin>>,
}

struct SlotShardInner {
    slots: Vec<HandleSlot>,
    free_list: Vec<u32>,
}

impl SlotShardInner {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_list: Vec::new(),
        }
    }
}

#[repr(align(64))]
struct SlotShard {
    inner: RwLock<SlotShardInner>,
}

impl SlotShard {
    const fn new() -> Self {
        Self {
            inner: RwLock::new(SlotShardInner::new()),
        }
    }
}

#[inline]
const fn next_generation(generation: u32) -> u32 {
    let bumped = generation.wrapping_add(1);
    if bumped == 0 { 1 } else { bumped }
}

#[inline]
const fn span_shard_index(addr: u64) -> usize {
    ((addr >> SPAN_STRIPE_SHIFT) as usize) & (SPAN_SHARDS - 1)
}

#[inline]
const fn slot_shard_and_local(id: u32) -> (usize, usize) {
    ((id as usize) & (SLOT_SHARDS - 1), (id as usize) >> 4)
}

#[inline]
const fn pack_slot_id(shard: usize, local: usize) -> Option<u32> {
    let shifted = local.checked_shl(4);
    match shifted {
        Some(v) => {
            let combined = v | shard;
            if combined < (u32::MAX as usize) {
                Some(combined as u32)
            } else {
                None
            }
        }
        None => None,
    }
}

/// Enumerates `(shard_idx, clipped_start)` pairs covering half-open `[start, end)`.
/// Caps at `SPAN_SHARDS` even for giant synthetic spans.
fn stripes_for_range(start: u64, end: u64) -> Vec<(usize, u64)> {
    if start >= end {
        return Vec::new();
    }
    let first_stripe = start >> SPAN_STRIPE_SHIFT;
    let last_stripe = (end - 1) >> SPAN_STRIPE_SHIFT;
    let stripe_span = last_stripe.saturating_sub(first_stripe).saturating_add(1);
    if stripe_span == 1 {
        return vec![((first_stripe as usize) & (SPAN_SHARDS - 1), start)];
    }
    let count = stripe_span.min(SPAN_SHARDS as u64) as usize;
    let mut out = Vec::with_capacity(count);
    for step in 0..count {
        let stripe_id = first_stripe + step as u64;
        let stripe_base = stripe_id << SPAN_STRIPE_SHIFT;
        let clipped = if step == 0 { start } else { stripe_base };
        let shard_idx = (stripe_id as usize) & (SPAN_SHARDS - 1);
        out.push((shard_idx, clipped));
    }
    out
}

struct BookCore {
    strict: bool,
    envelope: EnvelopeSeqlock,
    host_shelf_envelope: EnvelopeSeqlock,
    host_shelves: RwLock<BTreeMap<u64, (u64, NativeHandle)>>,
    bounds_lock: Mutex<[ShardBounds; SPAN_SHARDS]>,
    span_shards: [SpanShard; SPAN_SHARDS],
    slot_shards: [SlotShard; SLOT_SHARDS],
    next_slot_shard: AtomicUsize,
    live_by_purpose: [AtomicU64; ResourcePurpose::COUNT],
    live_bytes_by_purpose: [AtomicU64; ResourcePurpose::COUNT],
    registered_total: AtomicU64,
    retired_total: AtomicU64,
    retiring_pending: AtomicU64,
    strict_violations: AtomicU64,
    watch_bypassed: AtomicU64,
}

impl BookCore {
    fn new(strict: bool) -> Self {
        Self {
            strict,
            envelope: EnvelopeSeqlock::empty(),
            host_shelf_envelope: EnvelopeSeqlock::empty(),
            host_shelves: RwLock::new(BTreeMap::new()),
            bounds_lock: Mutex::new([ShardBounds::EMPTY; SPAN_SHARDS]),
            span_shards: std::array::from_fn(|_| SpanShard::new()),
            slot_shards: std::array::from_fn(|_| SlotShard::new()),
            next_slot_shard: AtomicUsize::new(0),
            live_by_purpose: [const { AtomicU64::new(0) }; ResourcePurpose::COUNT],
            live_bytes_by_purpose: [const { AtomicU64::new(0) }; ResourcePurpose::COUNT],
            registered_total: AtomicU64::new(0),
            retired_total: AtomicU64::new(0),
            retiring_pending: AtomicU64::new(0),
            strict_violations: AtomicU64::new(0),
            watch_bypassed: AtomicU64::new(0),
        }
    }

    fn report_strict_violation(&self, seam: &'static str, detail: String) {
        let count = self.strict_violations.fetch_add(1, Ordering::Relaxed) + 1;
        if self.strict {
            tracing::error!(
                seam,
                violation_count = count,
                "{seam}: PEGASUS_SEAM_STRICT violation: {detail}"
            );
            panic!("{seam}: PEGASUS_SEAM_STRICT violation: {detail}");
        } else if count <= 8 || count.is_power_of_two() {
            tracing::warn!(
                seam,
                violation_count = count,
                "{seam}: invariant degraded safely (PEGASUS_SEAM_STRICT=0): {detail}"
            );
        }
    }

    #[inline]
    fn compute_shard_bounds(map: &BTreeMap<u64, SpanEntry>) -> ShardBounds {
        // Live spans in each stripe are pairwise disjoint and ordered by `clipped_start`,
        // so the global min `start` and max `end` in this stripe lie at the BTreeMap ends in O(log N).
        match (map.first_key_value(), map.last_key_value()) {
            (Some((_, first)), Some((_, last))) => ShardBounds {
                count: map.len() as u64,
                min_va: first.start,
                max_va: last.end,
            },
            _ => ShardBounds::EMPTY,
        }
    }

    /// Updates `ShardBounds` for all modified locked shards and publishes the updated
    /// `EnvelopeSeqlock` atomically in one `bounds_lock` critical section (Level 3 leaf lock).
    fn publish_shard_bounds_batch(&self, updated: &[(usize, ShardBounds)]) {
        if updated.is_empty() {
            return;
        }
        let mut all = self.bounds_lock.lock().unwrap_or_else(|e| e.into_inner());
        for &(shard_idx, bounds) in updated {
            all[shard_idx] = bounds;
        }
        let mut total_count = 0u64;
        let mut global_min = u64::MAX;
        let mut global_max = 0u64;
        for b in all.iter() {
            if b.count > 0 {
                total_count += b.count;
                global_min = global_min.min(b.min_va);
                global_max = global_max.max(b.max_va);
            }
        }
        self.envelope.publish(total_count, global_min, global_max);
    }

    fn publish_host_shelf_envelope_locked(&self, shelves: &BTreeMap<u64, (u64, NativeHandle)>) {
        match (shelves.first_key_value(), shelves.last_key_value()) {
            (Some((&first_start, _)), Some((_, &(last_end, _)))) => {
                self.host_shelf_envelope
                    .publish(shelves.len() as u64, first_start, last_end);
            }
            _ => self.host_shelf_envelope.publish(0, u64::MAX, 0),
        }
    }

    fn insert_host_shelf(&self, start: u64, end: u64, handle: NativeHandle) {
        let mut shelves = self.host_shelves.write().unwrap_or_else(|e| e.into_inner());
        shelves.insert(start, (end, handle));
        self.publish_host_shelf_envelope_locked(&shelves);
    }

    fn remove_host_shelf(&self, start: u64, expected: NativeHandle) {
        let mut shelves = self.host_shelves.write().unwrap_or_else(|e| e.into_inner());
        if shelves.get(&start).is_some_and(|&(_, h)| h == expected) {
            shelves.remove(&start);
            self.publish_host_shelf_envelope_locked(&shelves);
        }
    }

    /// Acquires write guards for `shard_indices` in strictly ascending deduplicated order
    /// (Level 1 of the canonical lock hierarchy: `span_shards[asc] -> slot_shards[one] -> bounds_lock`).
    fn lock_span_shards_ascending<'a>(
        &'a self,
        sorted_unique_shards: &[usize],
    ) -> Vec<(usize, RwLockWriteGuard<'a, BTreeMap<u64, SpanEntry>>)> {
        let mut guards = Vec::with_capacity(sorted_unique_shards.len());
        for &shard_idx in sorted_unique_shards {
            let guard = self.span_shards[shard_idx]
                .by_clipped_start
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guards.push((shard_idx, guard));
        }
        guards
    }

    fn remove_from_span_shards(&self, title_va: u64, size: u64, expected: NativeHandle) {
        let end = title_va.saturating_add(size);
        let stripes = stripes_for_range(title_va, end);
        if stripes.is_empty() {
            return;
        }
        let mut lock_set: Vec<usize> = stripes.iter().map(|&(idx, _)| idx).collect();
        lock_set.sort_unstable();
        lock_set.dedup();

        let mut guards = self.lock_span_shards_ascending(&lock_set);
        let mut updated = Vec::with_capacity(lock_set.len());
        let mut removed_host_shelf = false;
        for &(shard_idx, clipped_start) in &stripes {
            if let Ok(pos) = guards.binary_search_by_key(&shard_idx, |&(idx, _)| idx) {
                let map = &mut guards[pos].1;
                if map
                    .get(&clipped_start)
                    .is_some_and(|e| e.handle == expected)
                {
                    if let Some(removed) = map.remove(&clipped_start)
                        && removed.host_shelf
                    {
                        removed_host_shelf = true;
                    }
                    updated.push((shard_idx, Self::compute_shard_bounds(map)));
                }
            }
        }
        if removed_host_shelf {
            self.remove_host_shelf(title_va, expected);
        }
        self.publish_shard_bounds_batch(&updated);
    }

    fn finalize_slot(&self, handle: NativeHandle, resource: Option<SendD3D12Resource>) {
        drop(resource);
        let (shard_idx, local_idx) = slot_shard_and_local(handle.id);
        let mut shard = self.slot_shards[shard_idx]
            .inner
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = shard.slots.get_mut(local_idx)
            && slot.generation == handle.generation
            && slot.state == SlotState::Retiring
        {
            slot.generation = next_generation(slot.generation);
            slot.state = SlotState::Free;
            slot.title_va = 0;
            slot.size = 0;
            slot.gpu_va = 0;
            slot.resource = None;
            shard.free_list.push(handle.id);
            self.retiring_pending.fetch_sub(1, Ordering::Relaxed);
            self.retired_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Queries whether `handle` is still `SlotState::Live` (Level 2 read lock,
    /// safe while holding Level 1 `span_shards` write locks).
    fn is_slot_live(&self, handle: NativeHandle) -> bool {
        if !handle.is_valid() {
            return false;
        }
        let (shard_idx, local_idx) = slot_shard_and_local(handle.id);
        let shard = self.slot_shards[shard_idx]
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner());
        shard
            .slots
            .get(local_idx)
            .is_some_and(|s| s.generation == handle.generation && s.state == SlotState::Live)
    }

    /// Both final release and overlap replacement seal the generation under
    /// the slot lock. Only the fence callback may return its ID to the free list.
    fn begin_retirement(&self, handle: NativeHandle, slot: &mut HandleSlot) -> PendingRetirement {
        slot.state = SlotState::Retiring;
        let purpose = slot.purpose.index();
        self.live_by_purpose[purpose].fetch_sub(1, Ordering::Relaxed);
        self.live_bytes_by_purpose[purpose].fetch_sub(slot.size, Ordering::Relaxed);
        self.retiring_pending.fetch_add(1, Ordering::Relaxed);
        PendingRetirement {
            handle,
            ticket: slot.release_ticket,
            resource: slot.resource.take(),
            pins: std::mem::take(&mut slot.pins),
        }
    }

    /// Caller holds the covering span locks. A racing final release may
    /// already have taken responsibility for this generation.
    fn supersede_slot_locked(&self, stale: NativeHandle) -> Option<PendingRetirement> {
        let (shard_idx, local_idx) = slot_shard_and_local(stale.id);
        let mut shard = self.slot_shards[shard_idx]
            .inner
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let slot = shard.slots.get_mut(local_idx)?;
        if slot.generation != stale.generation || slot.state != SlotState::Live {
            return None;
        }
        Some(self.begin_retirement(stale, slot))
    }
}

/// Helper locating the mutable `BTreeMap` inside an ascending-sorted guard vector.
#[inline]
fn find_guard_mut<'a, 'b>(
    guards: &'a mut [(usize, RwLockWriteGuard<'b, BTreeMap<u64, SpanEntry>>)],
    shard_idx: usize,
) -> Option<&'a mut BTreeMap<u64, SpanEntry>> {
    let pos = guards
        .binary_search_by_key(&shard_idx, |&(idx, _)| idx)
        .ok()?;
    Some(&mut guards[pos].1)
}

/// Generation-tagged, lock-stripped native RAGE resource book.
#[derive(Clone)]
pub struct NativeResourceBook {
    core: Arc<BookCore>,
}

impl Default for NativeResourceBook {
    fn default() -> Self {
        Self::new(super::seam_strict())
    }
}

impl NativeResourceBook {
    /// Creates a new [`NativeResourceBook`] with explicit strict-invariant mode.
    #[must_use]
    pub fn new(strict: bool) -> Self {
        Self {
            core: Arc::new(BookCore::new(strict)),
        }
    }

    /// Registers a newly classified RAGE allocation and returns its ABA-safe [`NativeHandle`].
    ///
    /// If an overlapping live registration exists with a **different** [`ResourcePurpose`]:
    /// - Under `PEGASUS_SEAM_STRICT=1`: logs a loud named-seam error and panics.
    /// - Under normal mode (`PEGASUS_SEAM_STRICT=0`): increments `strict_violations`,
    ///   warns, and cleanly supersedes the stale overlapping entry without crashing.
    pub fn register(&self, desc: NativeEntryDesc) -> NativeHandle {
        self.register_inner(desc, None, super::global_retire_ring())
    }

    /// Each live texture keeps one generation-tagged claim. A duplicate
    /// notification for that same object passes its existing handle.
    pub(super) fn register_texture(
        &self,
        desc: NativeEntryDesc,
        previous: NativeHandle,
    ) -> NativeHandle {
        self.register_inner(desc, Some(previous), super::global_retire_ring())
    }

    fn register_inner(
        &self,
        desc: NativeEntryDesc,
        texture: Option<NativeHandle>,
        retire_ring: &MultiQueueRetireRing,
    ) -> NativeHandle {
        if desc.title_va == 0 || desc.size == 0 {
            self.core.report_strict_violation(
                "native_book::register",
                format!(
                    "zero VA or size from {} (va={:#x}, size={})",
                    desc.source_tag, desc.title_va, desc.size
                ),
            );
            return NativeHandle::INVALID;
        }
        let start = desc.title_va;
        let end = start.saturating_add(desc.size);
        let stripes = stripes_for_range(start, end);
        let mut lock_set: Vec<usize> = stripes.iter().map(|&(idx, _)| idx).collect();
        lock_set.sort_unstable();
        lock_set.dedup();

        // Acquire all affected `span_shards` write locks in strictly ascending deduplicated
        // order and hold them atomically across overlap scan, idempotency check, old-entry
        // superseding/removal, slot allocation, span insertion, and bounds publication.
        // If a discovered overlapping entry extends into stripes outside `lock_set`, drop
        // guards, widen `lock_set` (still sorted+deduped), and retry — zero TOCTOU, zero deadlock.
        let mut superseded = Vec::new();
        let mut deferred_non_strict_warnings: Vec<String> = Vec::new();

        let result_handle = loop {
            let mut guards = self.core.lock_span_shards_ascending(&lock_set);

            // 1. Scan locked intersecting stripes for overlapping entries.
            let mut overlapping: Vec<(NativeHandle, u64, u64, ResourcePurpose, bool)> = Vec::new();
            for &(shard_idx, _) in &stripes {
                if let Some(map) = find_guard_mut(&mut guards, shard_idx) {
                    for entry in map
                        .range(..end)
                        .rev()
                        .map(|(_, e)| e)
                        .take_while(|e| e.end > start)
                    {
                        if entry.start < end
                            && entry.end > start
                            && !overlapping.iter().any(|o| o.0 == entry.handle)
                        {
                            overlapping.push((
                                entry.handle,
                                entry.start,
                                entry.end,
                                entry.purpose,
                                entry.host_shelf,
                            ));
                        }
                    }
                }
            }

            // Ensure every stripe spanned by any overlapping entry is also write-locked
            // before mutating so no partial cross-stripe ghost entry can survive.
            let mut need_widen = false;
            for &(_, old_start, old_end, _, _) in &overlapping {
                for (extra_shard, _) in stripes_for_range(old_start, old_end) {
                    if lock_set.binary_search(&extra_shard).is_err() {
                        lock_set.push(extra_shard);
                        need_widen = true;
                    }
                }
            }
            if need_widen {
                drop(guards);
                lock_set.sort_unstable();
                lock_set.dedup();
                continue;
            }

            // 2. Partition overlapping entries: strip any already-retiring ghost entries
            //    (whose `retire_handle` already transitioned the slot out of `Live`) without
            //    touching their slots/counters; collect truly `Live` overlaps.
            let mut dirty_shards: Vec<usize> = Vec::new();
            let mut mark_dirty = |idx: usize| {
                if !dirty_shards.contains(&idx) {
                    dirty_shards.push(idx);
                }
            };
            let mut live_overlaps: Vec<(NativeHandle, u64, u64, ResourcePurpose, bool)> =
                Vec::new();
            for (old_handle, old_start, old_end, old_purpose, old_host_shelf) in overlapping {
                if self.core.is_slot_live(old_handle) {
                    live_overlaps.push((
                        old_handle,
                        old_start,
                        old_end,
                        old_purpose,
                        old_host_shelf,
                    ));
                } else {
                    let mut ghost_host_shelf = false;
                    for (s_idx, clipped) in stripes_for_range(old_start, old_end) {
                        if let Some(map) = find_guard_mut(&mut guards, s_idx)
                            && map.get(&clipped).is_some_and(|e| e.handle == old_handle)
                        {
                            if let Some(removed) = map.remove(&clipped)
                                && removed.host_shelf
                            {
                                ghost_host_shelf = true;
                            }
                            mark_dirty(s_idx);
                        }
                    }
                    if ghost_host_shelf {
                        self.core.remove_host_shelf(old_start, old_handle);
                    }
                }
            }

            // 3. Idempotent fast path: if dual seams observe the exact same live
            //    `(start, end, purpose)` without attaching a new COM resource, preserve the
            //    existing handle and counters cleanly.
            let incoming_watch_exempt =
                desc.watch_exempt && desc.purpose.is_watch_exempt_candidate();
            let incoming_host_shelf = incoming_watch_exempt
                && desc.host_shelf
                && desc.purpose == ResourcePurpose::Readback;
            if live_overlaps.len() == 1
                && desc.resource.is_none()
                && desc.gpu_va == 0
                && live_overlaps[0].1 == start
                && live_overlaps[0].2 == end
                && live_overlaps[0].3 == desc.purpose
                && live_overlaps[0].4 == incoming_host_shelf
            {
                if !dirty_shards.is_empty() {
                    let updated: Vec<(usize, ShardBounds)> = dirty_shards
                        .iter()
                        .filter_map(|&s_idx| {
                            let pos = guards.binary_search_by_key(&s_idx, |&(i, _)| i).ok()?;
                            Some((s_idx, BookCore::compute_shard_bounds(&guards[pos].1)))
                        })
                        .collect();
                    self.core.publish_shard_bounds_batch(&updated);
                }
                // Revalidate while adding the claim. A concurrent last release
                // may already have marked this slot Retiring after the scan.
                let handle = live_overlaps[0].0;
                let (idx, local) = slot_shard_and_local(handle.id);
                let mut shard = self.core.slot_shards[idx]
                    .inner
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                let slot = &mut shard.slots[local];
                if slot.generation != handle.generation || slot.state != SlotState::Live {
                    continue;
                }
                if let Some(previous) = texture {
                    if previous != handle {
                        slot.texture_owners += 1;
                    }
                } else {
                    slot.address_owner = true;
                }
                break handle;
            }

            // 4. Check for conflicting-purpose live overlaps. In strict mode, publish any
            //    retiring-strip updates and DROP all locks BEFORE panicking so no shard lock
            //    is ever poisoned!
            let mut strict_panic_detail: Option<String> = None;
            for &(old_handle, old_start, old_end, old_purpose, _) in &live_overlaps {
                if old_purpose != desc.purpose {
                    let detail = format!(
                        "overlapping conflicting ResourcePurpose from {}: new [{start:#x}..{end:#x}) ({}) overlaps live handle {:?} [{old_start:#x}..{old_end:#x}) ({}) without prior retirement",
                        desc.source_tag,
                        desc.purpose.label(),
                        old_handle,
                        old_purpose.label(),
                    );
                    if self.core.strict {
                        strict_panic_detail = Some(detail);
                        break;
                    }
                    deferred_non_strict_warnings.push(detail);
                }
            }
            if let Some(detail) = strict_panic_detail {
                if !dirty_shards.is_empty() {
                    let updated: Vec<(usize, ShardBounds)> = dirty_shards
                        .iter()
                        .filter_map(|&s_idx| {
                            let pos = guards.binary_search_by_key(&s_idx, |&(i, _)| i).ok()?;
                            Some((s_idx, BookCore::compute_shard_bounds(&guards[pos].1)))
                        })
                        .collect();
                    self.core.publish_shard_bounds_batch(&updated);
                }
                drop(guards);
                self.core
                    .report_strict_violation("native_book::register", detail);
                return NativeHandle::INVALID;
            }

            // 5. Supersede all remaining live overlapping entries while holding all affected
            //    `span_shards` write locks (strictly preserving pairwise disjointness).
            for &(old_handle, old_start, old_end, _, _) in &live_overlaps {
                let mut superseded_host_shelf = false;
                for (s_idx, clipped) in stripes_for_range(old_start, old_end) {
                    if let Some(map) = find_guard_mut(&mut guards, s_idx)
                        && map.get(&clipped).is_some_and(|e| e.handle == old_handle)
                    {
                        if let Some(removed) = map.remove(&clipped)
                            && removed.host_shelf
                        {
                            superseded_host_shelf = true;
                        }
                        mark_dirty(s_idx);
                    }
                }
                if superseded_host_shelf {
                    self.core.remove_host_shelf(old_start, old_handle);
                }
                if let Some(pending) = self.core.supersede_slot_locked(old_handle) {
                    superseded.push(pending);
                }
            }

            // 6. Allocate generation-tagged handle slot across 16 striped shards (Level 2).
            let preferred_shard =
                self.core.next_slot_shard.fetch_add(1, Ordering::Relaxed) & (SLOT_SHARDS - 1);
            let mut handle = NativeHandle::INVALID;
            let watch_exempt = desc.watch_exempt && desc.purpose.is_watch_exempt_candidate();
            let host_shelf =
                watch_exempt && desc.host_shelf && desc.purpose == ResourcePurpose::Readback;
            let mut pending_res = desc.resource.map(SendD3D12Resource);

            for probe in 0..SLOT_SHARDS {
                let shard_idx = (preferred_shard + probe) & (SLOT_SHARDS - 1);
                let mut shard = self.core.slot_shards[shard_idx]
                    .inner
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(id) = shard.free_list.pop() {
                    let (_, local_idx) = slot_shard_and_local(id);
                    let slot = &mut shard.slots[local_idx];
                    let generation = if slot.generation == 0 {
                        1
                    } else {
                        slot.generation
                    };
                    slot.texture_owners = usize::from(texture.is_some());
                    slot.address_owner = texture.is_none();
                    slot.release_ticket = FenceTicket::EMPTY;
                    slot.generation = generation;
                    slot.state = SlotState::Live;
                    slot.title_va = start;
                    slot.size = desc.size;
                    slot.purpose = desc.purpose;
                    slot.backing = desc.backing;
                    slot.watch_exempt = watch_exempt;
                    slot.host_shelf = host_shelf;
                    slot.gpu_va = desc.gpu_va;
                    slot.mem_flags = desc.mem_flags;
                    slot.bind_flags = desc.bind_flags;
                    slot.resource = pending_res.take();
                    handle = NativeHandle { id, generation };
                    break;
                }
                let local_idx = shard.slots.len();
                if let Some(id) = pack_slot_id(shard_idx, local_idx) {
                    shard.slots.push(HandleSlot {
                        texture_owners: usize::from(texture.is_some()),
                        address_owner: texture.is_none(),
                        release_ticket: FenceTicket::EMPTY,
                        generation: 1,
                        state: SlotState::Live,
                        title_va: start,
                        size: desc.size,
                        purpose: desc.purpose,
                        backing: desc.backing,
                        watch_exempt,
                        host_shelf,
                        gpu_va: desc.gpu_va,
                        mem_flags: desc.mem_flags,
                        bind_flags: desc.bind_flags,
                        resource: pending_res.take(),
                        pins: Vec::new(),
                    });
                    handle = NativeHandle { id, generation: 1 };
                    break;
                }
            }

            if !handle.is_valid() {
                if !dirty_shards.is_empty() {
                    let updated: Vec<(usize, ShardBounds)> = dirty_shards
                        .iter()
                        .filter_map(|&s_idx| {
                            let pos = guards.binary_search_by_key(&s_idx, |&(i, _)| i).ok()?;
                            Some((s_idx, BookCore::compute_shard_bounds(&guards[pos].1)))
                        })
                        .collect();
                    self.core.publish_shard_bounds_batch(&updated);
                }
                break NativeHandle::INVALID;
            }

            // 7. Insert the new span into all locked VA stripes and publish bounds atomically.
            let entry = SpanEntry {
                handle,
                start,
                end,
                purpose: desc.purpose,
                backing: desc.backing,
                watch_exempt,
                host_shelf,
                gpu_va: desc.gpu_va,
                mem_flags: desc.mem_flags,
                bind_flags: desc.bind_flags,
            };
            for &(shard_idx, clipped_start) in &stripes {
                if let Some(map) = find_guard_mut(&mut guards, shard_idx) {
                    map.insert(clipped_start, entry);
                    mark_dirty(shard_idx);
                }
            }
            if host_shelf {
                self.core.insert_host_shelf(start, end, handle);
            }

            let updated: Vec<(usize, ShardBounds)> = dirty_shards
                .iter()
                .filter_map(|&s_idx| {
                    let pos = guards.binary_search_by_key(&s_idx, |&(i, _)| i).ok()?;
                    Some((s_idx, BookCore::compute_shard_bounds(&guards[pos].1)))
                })
                .collect();
            self.core.publish_shard_bounds_batch(&updated);

            self.core.live_by_purpose[desc.purpose.index()].fetch_add(1, Ordering::Relaxed);
            self.core.live_bytes_by_purpose[desc.purpose.index()]
                .fetch_add(desc.size, Ordering::Relaxed);
            self.core.registered_total.fetch_add(1, Ordering::Relaxed);
            break handle;
        };

        for detail in deferred_non_strict_warnings {
            self.core
                .report_strict_violation("native_book::register", detail);
        }
        // Enqueue can immediately run the finalizer. All span and slot
        // guards must be gone before a callback takes a slot lock or drops COM.
        for pending in superseded {
            self.enqueue_retirement(pending, retire_ring);
        }
        result_handle
    }

    /// Looks up a live registration by its generation-tagged [`NativeHandle`].
    /// Retiring slots remain visible until their fence completes. Freed or stale handles return `None`.
    #[must_use]
    pub fn lookup_handle(&self, handle: NativeHandle) -> Option<NativeRecordView> {
        if !handle.is_valid() {
            return None;
        }
        let (shard_idx, local_idx) = slot_shard_and_local(handle.id);
        let shard = self.core.slot_shards[shard_idx]
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let slot = shard.slots.get(local_idx)?;
        if slot.generation != handle.generation || slot.state == SlotState::Free {
            return None;
        }
        Some(NativeRecordView {
            handle,
            title_va: slot.title_va,
            size: slot.size,
            purpose: slot.purpose,
            backing: slot.backing,
            watch_exempt: slot.watch_exempt,
            host_shelf: slot.host_shelf,
            gpu_va: slot.physical_va(),
            retiring: slot.state == SlotState::Retiring,
            mem_flags: slot.mem_flags,
            bind_flags: slot.bind_flags,
        })
    }

    /// Looks up the live native registration wholly covering `[addr, addr + len)`.
    ///
    /// Rejects addresses outside `[min_va, max_va)` (or when `active_count == 0`) via
    /// the lock-free seqlock envelope with **zero locks and zero atomic RMWs**.
    #[inline]
    #[must_use]
    pub fn lookup_span(&self, addr: u64, len: u64) -> Option<NativeRecordView> {
        let rec = self.span_metadata(addr, len)?;
        self.lookup_handle(rec.handle).filter(|r| !r.retiring)
    }

    // Watch queries only need the immutable span fields, never the backing.
    pub(super) fn span_metadata(&self, addr: u64, len: u64) -> Option<NativeRecordView> {
        if len == 0 {
            return None;
        }
        let end = addr.checked_add(len)?;
        if let Some((count, min_va, max_va)) = self.core.envelope.try_load()
            && (count == 0 || end <= min_va || addr >= max_va)
        {
            return None;
        }
        let shard_idx = span_shard_index(addr);
        let map = self.core.span_shards[shard_idx]
            .by_clipped_start
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let (_, entry) = map.range(..=addr).next_back()?;
        (entry.start <= addr && end <= entry.end).then(|| entry.to_view())
    }

    /// Returns `true` iff `[addr, addr + len)` is wholly covered by a live
    /// `watch_exempt` (`GpuOnly` or `Readback`) entry in this book.
    ///
    /// Takes zero locks and zero atomic RMWs on out-of-envelope addresses.
    #[inline]
    #[must_use]
    pub fn is_watch_exempt(&self, addr: u64, len: u64) -> bool {
        self.span_metadata(addr, len)
            .is_some_and(|rec| rec.watch_exempt && !rec.retiring)
    }

    /// Collects all live `watch_exempt` (`GpuOnly` or `Readback`) sub-spans overlapping
    /// `[from, to)` clipped to `[from, to)`, returning `(start, end, host_shelf)` tuples.
    ///
    /// Takes zero locks and zero atomic RMWs on out-of-envelope ranges.
    #[must_use]
    pub fn watch_exempt_ranges_meeting(&self, from: u64, to: u64) -> Vec<(u64, u64, bool)> {
        if from >= to {
            return Vec::new();
        }
        if let Some((count, min_va, max_va)) = self.core.envelope.try_load()
            && (count == 0 || to <= min_va || from >= max_va)
        {
            return Vec::new();
        }
        let stripes = stripes_for_range(from, to);
        let mut seen_shards: [bool; SPAN_SHARDS] = [false; SPAN_SHARDS];
        let mut out = Vec::new();
        for &(shard_idx, _) in &stripes {
            if seen_shards[shard_idx] {
                continue;
            }
            seen_shards[shard_idx] = true;
            let map = self.core.span_shards[shard_idx]
                .by_clipped_start
                .read()
                .unwrap_or_else(|e| e.into_inner());
            for entry in map
                .range(..to)
                .rev()
                .map(|(_, e)| e)
                .take_while(|e| e.end > from)
            {
                if entry.watch_exempt && entry.start < to && entry.end > from {
                    let s = entry.start.max(from);
                    let e = entry.end.min(to);
                    if s < e {
                        out.push((s, e, entry.host_shelf));
                    }
                }
            }
        }
        if out.len() > 1 {
            out.sort_unstable_by_key(|&(s, e, _)| (s, e));
            out.dedup();
        }
        out
    }

    /// Returns `true` iff `[addr, addr + len)` is wholly covered by a live layer-owned
    /// `D3D12_HEAP_TYPE_READBACK` shelf (`host_shelf == true`).
    ///
    /// Fast-rejects out-of-envelope addresses via `host_shelf_envelope` in two L1 loads
    /// with zero locks and zero atomic RMWs.
    #[inline]
    #[must_use]
    pub fn is_watch_exempt_host_shelf(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        if let Some((count, min_va, max_va)) = self.core.host_shelf_envelope.try_load()
            && (count == 0 || end <= min_va || addr >= max_va)
        {
            return false;
        }
        let shelves = self
            .core
            .host_shelves
            .read()
            .unwrap_or_else(|e| e.into_inner());
        shelves
            .range(..=addr)
            .next_back()
            .is_some_and(|(&s, &(e, _))| s <= addr && e >= end)
    }

    /// Collects all live `host_shelf` readback sub-spans overlapping `[from, to)`, clipped
    /// to `[from, to)`. Fast-rejects out-of-envelope ranges with zero locks and zero allocs.
    #[inline]
    #[must_use]
    pub fn host_shelf_ranges_meeting(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        if from >= to {
            return Vec::new();
        }
        if let Some((count, min_va, max_va)) = self.core.host_shelf_envelope.try_load()
            && (count == 0 || to <= min_va || from >= max_va)
        {
            return Vec::new();
        }
        let shelves = self
            .core
            .host_shelves
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for (&start, &(end, _)) in shelves
            .range(..to)
            .rev()
            .take_while(|&(_, &(end, _))| end > from)
        {
            let s = start.max(from);
            let e = end.min(to);
            if s < e {
                out.push((s, e));
            }
        }
        out.reverse();
        out
    }

    /// Retires a live registration by [`NativeHandle`] behind multi-queue `ticket`.
    ///
    /// Immediately unlists the VA span so fresh allocations at the same VA can
    /// register cleanly, while keeping any `ID3D12Resource` and slot generation
    /// reserved in `retire_ring` until **every** queue in `ticket` completes.
    ///
    /// Passing an invalid, already-retired, or generation-mismatched handle triggers
    /// a `PEGASUS_SEAM_STRICT` violation (panics in strict mode; degrades safely otherwise).
    pub fn retire_handle(
        &self,
        handle: NativeHandle,
        ticket: FenceTicket,
        retire_ring: &MultiQueueRetireRing,
    ) -> bool {
        self.retire_handle_inner(handle, ticket, retire_ring, Release::Handle)
    }

    /// Supersession can legitimately invalidate a texture claim before Drop.
    pub(super) fn release_texture(
        &self,
        handle: NativeHandle,
        ticket: FenceTicket,
        retire_ring: &MultiQueueRetireRing,
    ) -> bool {
        self.retire_handle_inner(handle, ticket, retire_ring, Release::Texture)
    }

    fn retire_handle_inner(
        &self,
        handle: NativeHandle,
        ticket: FenceTicket,
        retire_ring: &MultiQueueRetireRing,
        release: Release,
    ) -> bool {
        let report_stale = release == Release::Handle;
        if !handle.is_valid() {
            if report_stale {
                self.core.report_strict_violation(
                    "native_book::retire_handle",
                    format!("attempted retirement of invalid handle {handle:?}"),
                );
            }
            return false;
        }
        let (shard_idx, local_idx) = slot_shard_and_local(handle.id);
        let taken = {
            let mut shard = self.core.slot_shards[shard_idx]
                .inner
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let Some(slot) = shard.slots.get_mut(local_idx) else {
                drop(shard);
                if report_stale {
                    self.core.report_strict_violation(
                        "native_book::retire_handle",
                        format!(
                            "handle id {} out of bounds (gen={})",
                            handle.id, handle.generation
                        ),
                    );
                }
                return false;
            };
            if slot.generation != handle.generation || slot.state != SlotState::Live {
                let actual_gen = slot.generation;
                let actual_state = match slot.state {
                    SlotState::Free => "Free",
                    SlotState::Live => "Live",
                    SlotState::Retiring => "Retiring",
                };
                drop(shard);
                if report_stale {
                    self.core.report_strict_violation(
                        "native_book::retire_handle",
                        format!(
                            "stale/invalid retirement generation for handle {handle:?} (slot gen={actual_gen}, state={actual_state})"
                        ),
                    );
                }
                return false;
            }
            // Validate the claim before recording its ticket. A stale VA-only
            // notification must not impose a fence on an unrelated texture.
            if (release == Release::Texture && slot.texture_owners == 0)
                || (release == Release::Address && !slot.address_owner)
            {
                return false;
            }
            // Serialize the merge with claim removal and the Live -> Retiring
            // transition. Even explicit retirement honors earlier owners' work.
            slot.release_ticket = slot.release_ticket.merge(ticket);
            match release {
                Release::Texture => slot.texture_owners -= 1,
                Release::Address => slot.address_owner = false,
                Release::Handle => {}
            }
            if release != Release::Handle && (slot.texture_owners != 0 || slot.address_owner) {
                return false;
            }
            (
                slot.title_va,
                slot.size,
                self.core.begin_retirement(handle, slot),
            )
        };

        let (va, size, pending) = taken;
        self.core.remove_from_span_shards(va, size, handle);
        self.enqueue_retirement(pending, retire_ring);
        true
    }

    fn enqueue_retirement(&self, pending: PendingRetirement, retire_ring: &MultiQueueRetireRing) {
        let core = Arc::clone(&self.core);
        retire_ring.retire_native_handle(
            pending.handle,
            pending.ticket,
            Some(Box::new(move |h| {
                drop(pending.pins);
                core.finalize_slot(h, pending.resource);
            })),
        );
    }

    pub(crate) fn release_shelf(&self, handle: NativeHandle) {
        if handle.is_valid() {
            self.retire_handle_inner(
                handle,
                super::current_gpu_ticket(),
                super::global_retire_ring(),
                Release::Address,
            );
        }
    }

    /// Releases the address claim at exact `title_va` behind `ticket`.
    /// Returns `None` if untracked or still held by a texture.
    pub fn retire_by_va(
        &self,
        title_va: u64,
        ticket: FenceTicket,
        retire_ring: &MultiQueueRetireRing,
    ) -> Option<NativeHandle> {
        if title_va == 0 {
            return None;
        }
        if let Some((count, min_va, max_va)) = self.core.envelope.try_load()
            && (count == 0 || title_va < min_va || title_va >= max_va)
        {
            return None;
        }
        let shard_idx = span_shard_index(title_va);
        let handle = {
            let map = self.core.span_shards[shard_idx]
                .by_clipped_start
                .read()
                .unwrap_or_else(|e| e.into_inner());
            map.get(&title_va)
                .filter(|e| e.start == title_va)
                .map(|e| e.handle)
        }?;
        self.retire_handle_inner(handle, ticket, retire_ring, Release::Address)
            .then_some(handle)
    }

    /// Increments the `watch_bypassed` counter when `shadow/refresh.rs` or `watch.rs`
    /// elides a redundant write-watch query for a `watch_exempt` GPU-owned span.
    #[inline]
    pub fn note_watch_bypassed(&self) {
        self.core.watch_bypassed.fetch_add(1, Ordering::Relaxed);
    }

    /// Captures a point-in-time telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> NativeBookStats {
        let live_by_purpose: [u64; ResourcePurpose::COUNT] =
            std::array::from_fn(|i| self.core.live_by_purpose[i].load(Ordering::Relaxed));
        let live_bytes_by_purpose: [u64; ResourcePurpose::COUNT] =
            std::array::from_fn(|i| self.core.live_bytes_by_purpose[i].load(Ordering::Relaxed));
        let live_total = live_by_purpose.iter().sum();
        NativeBookStats {
            live_total,
            live_by_purpose,
            live_bytes_by_purpose,
            registered_total: self.core.registered_total.load(Ordering::Relaxed),
            retired_total: self.core.retired_total.load(Ordering::Relaxed),
            retiring_pending: self.core.retiring_pending.load(Ordering::Relaxed),
            strict_violations: self.core.strict_violations.load(Ordering::Relaxed),
            watch_bypassed: self.core.watch_bypassed.load(Ordering::Relaxed),
        }
    }

    /// Exposes the current lock-free envelope `(active_count, min_va, max_va)` for testing.
    #[cfg(test)]
    pub(crate) fn envelope_snapshot(&self) -> (u64, u64, u64) {
        self.core.envelope.try_load().unwrap_or((0, u64::MAX, 0))
    }

    /// Exposes the current `EnvelopeSeqlock` version counter for monotonicity checks.
    #[cfg(test)]
    pub(crate) fn envelope_version(&self) -> u64 {
        self.core.envelope.version.load(Ordering::Acquire)
    }

    /// Verifies pairwise disjointness in every `SpanShard`, exact `EnvelopeSeqlock`
    /// bounds, and handle-slot consistency (test-only quiescent audit).
    #[cfg(test)]
    pub(crate) fn verify_invariants(&self) {
        let mut expected_count = 0u64;
        let mut expected_min = u64::MAX;
        let mut expected_max = 0u64;
        for s_idx in 0..SPAN_SHARDS {
            let map = self.core.span_shards[s_idx]
                .by_clipped_start
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let mut prev_end = 0u64;
            for (&clipped, entry) in map.iter() {
                assert!(entry.start < entry.end, "empty span in shard {s_idx}");
                assert!(
                    clipped >= entry.start && clipped < entry.end,
                    "clipped_start {clipped:#x} outside [{:#x}..{:#x})",
                    entry.start,
                    entry.end
                );
                assert!(
                    entry.start >= prev_end,
                    "overlapping spans in shard {s_idx}: prev_end={prev_end:#x} > start={:#x}",
                    entry.start
                );
                prev_end = entry.end;
                expected_count += 1;
                expected_min = expected_min.min(entry.start);
                expected_max = expected_max.max(entry.end);
            }
        }
        assert_eq!(
            self.envelope_snapshot(),
            (expected_count, expected_min, expected_max),
            "EnvelopeSeqlock drifted from SpanShards"
        );
    }

    /// Retires all currently live handles behind `FenceTicket::EMPTY` (test cleanup).
    #[cfg(test)]
    pub(crate) fn retire_all_live(&self, ring: &MultiQueueRetireRing) {
        let mut live_handles = Vec::new();
        for s_idx in 0..SLOT_SHARDS {
            let shard = self.core.slot_shards[s_idx]
                .inner
                .read()
                .unwrap_or_else(|e| e.into_inner());
            for (local_idx, slot) in shard.slots.iter().enumerate() {
                if slot.state == SlotState::Live
                    && let Some(id) = pack_slot_id(s_idx, local_idx)
                {
                    live_handles.push(NativeHandle {
                        id,
                        generation: slot.generation,
                    });
                }
            }
        }
        for h in live_handles {
            let _ = self.retire_handle_inner(h, FenceTicket::EMPTY, ring, Release::Handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_book::retire::QueueKind;

    #[test]
    fn supersession_waits_for_released_alias_fences_while_publishing_replacement() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        let va = 0x1000_0000;
        let desc = |size| {
            NativeEntryDesc::new(
                va,
                size,
                ResourcePurpose::GpuOnly,
                HeapBacking::Default,
                true,
                0,
                0,
                "shared",
            )
        };
        let old = book.register_texture(desc(0x10000), NativeHandle::INVALID);
        assert_eq!(
            book.register_texture(desc(0x10000), NativeHandle::INVALID),
            old
        );
        let ticket = FenceTicket::new([9, 7, 0, 0, 0, 0]);
        assert!(!book.release_texture(old, ticket, &ring));

        // Make early recycling observable even on a freshly allocated book.
        let (shard, _) = slot_shard_and_local(old.id);
        book.core.next_slot_shard.store(shard, Ordering::Relaxed);
        let new = book.register_inner(desc(0x20000), Some(NativeHandle::INVALID), &ring);
        assert_ne!(new.id, old.id);
        assert_eq!(book.lookup_span(va, 0x20000).unwrap().handle, new);
        assert!(book.lookup_handle(old).is_some_and(|r| r.retiring));
        assert_eq!(book.stats().live_total, 1);
        assert_eq!(book.stats().retiring_pending, 1);
        assert_eq!(ring.pending_len(), 1);
        assert_eq!(book.stats().retired_total, 0);
        assert!(!book.release_texture(old, FenceTicket::EMPTY, &ring));
        assert_eq!(ring.advance_completed(QueueKind::Direct, 9), 0);
        assert!(book.lookup_handle(old).is_some_and(|r| r.retiring));
        assert_eq!(ring.advance_completed(QueueKind::Compute, 7), 1);
        assert!(book.lookup_handle(old).is_none());
        assert_eq!(book.stats().retiring_pending, 0);
        assert_eq!(book.stats().retired_total, 1);
        assert_eq!(book.lookup_span(va, 1).unwrap().handle, new);
    }

    #[test]
    fn shared_generation_merges_fences_even_when_the_last_releaser_has_an_older_ticket() {
        // Reproduce the interleaving without timing dependencies: A snapshots
        // first, B and C relinquish their claims, then A takes the slot lock.
        for address_last in [false, true] {
            let book = NativeResourceBook::new(true);
            let ring = MultiQueueRetireRing::new();
            let va = 0x1000_0000;
            let desc = || {
                NativeEntryDesc::new(
                    va,
                    0x10000,
                    ResourcePurpose::GpuOnly,
                    HeapBacking::Default,
                    true,
                    0,
                    0,
                    "shared",
                )
            };
            let h = book.register_texture(desc(), NativeHandle::INVALID);
            assert_eq!(book.register_texture(desc(), NativeHandle::INVALID), h);
            assert_eq!(book.register(desc()), h);
            let a = FenceTicket::new([2, 1, 4, 0, 0, 0]);
            let b = FenceTicket::new([9, 3, 4, 0, 0, 0]);
            let c = FenceTicket::new([4, 7, 4, 0, 0, 0]);
            assert!(!book.release_texture(h, b, &ring));
            if address_last {
                assert!(!book.release_texture(h, c, &ring));
                assert_eq!(book.retire_by_va(va, a, &ring), Some(h));
            } else {
                assert_eq!(book.retire_by_va(va, c, &ring), None);
                assert!(book.release_texture(h, a, &ring));
            }
            assert!(book.lookup_span(va, 1).is_none());
            ring.advance_all_completed(a.marks);
            assert!(book.lookup_handle(h).is_some_and(|r| r.retiring));
            // Each non-final ticket must contribute its own maximum.
            if address_last {
                ring.advance_completed(QueueKind::Direct, 9);
                assert!(book.lookup_handle(h).is_some());
                ring.advance_completed(QueueKind::Compute, 7);
            } else {
                ring.advance_completed(QueueKind::Compute, 7);
                assert!(book.lookup_handle(h).is_some());
                ring.advance_completed(QueueKind::Direct, 9);
            }
            assert!(book.lookup_handle(h).is_none());
            assert_eq!(book.stats().retired_total, 1);
        }
    }

    #[test]
    fn shared_generation_carries_fences_through_forced_retirement_but_not_slot_reuse() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        let desc = || {
            NativeEntryDesc::new(
                0x1000_0000,
                0x10000,
                ResourcePurpose::GpuOnly,
                HeapBacking::Default,
                true,
                0,
                0,
                "shared",
            )
        };
        let old = book.register_texture(desc(), NativeHandle::INVALID);
        assert_eq!(book.register_texture(desc(), NativeHandle::INVALID), old);
        let late = FenceTicket::single(QueueKind::Copy, 12);
        assert!(!book.release_texture(old, late, &ring));
        assert!(book.retire_handle(old, FenceTicket::EMPTY, &ring));
        assert!(book.lookup_handle(old).is_some_and(|r| r.retiring));
        ring.advance_completed(QueueKind::Copy, 12);

        // A fresh ring has no completed marks, so a leaked ticket would stall it.
        let next = MultiQueueRetireRing::new();
        for _ in 1..SLOT_SHARDS {
            let h = book.register_texture(desc(), NativeHandle::INVALID);
            assert!(book.release_texture(h, FenceTicket::EMPTY, &next));
        }
        let h = book.register_texture(desc(), NativeHandle::INVALID);
        assert_eq!(h.id, old.id);
        assert_ne!(h.generation, old.generation);
        assert!(!book.release_texture(old, late, &next));
        assert_eq!(book.retire_by_va(0x1000_0000, late, &next), None);
        assert!(book.release_texture(h, FenceTicket::EMPTY, &next));
        assert!(book.lookup_handle(h).is_none());
    }

    #[test]
    fn recycled_texture_slot_rejects_late_drop_and_waits_for_last_owner_fence() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        let span = || {
            NativeEntryDesc::new(
                0x1000_0000,
                0x10000,
                ResourcePurpose::GpuOnly,
                HeapBacking::Default,
                true,
                0,
                0,
                "texture",
            )
        };
        let old = book.register_texture(span(), NativeHandle::INVALID);
        assert!(book.retire_handle(old, FenceTicket::EMPTY, &ring));
        // Cycle through the other shards to force reuse of the same slot and VA.
        for _ in 1..SLOT_SHARDS {
            let h = book.register_texture(span(), NativeHandle::INVALID);
            assert!(book.release_texture(h, FenceTicket::EMPTY, &ring));
        }
        let h = book.register_texture(span(), NativeHandle::INVALID);
        assert_eq!(h.id, old.id);
        assert_ne!(h.generation, old.generation);
        assert!(!book.release_texture(old, FenceTicket::EMPTY, &ring));
        assert_eq!(book.register_texture(span(), NativeHandle::INVALID), h);
        assert_eq!(book.register_texture(span(), h), h);
        assert!(!book.release_texture(h, FenceTicket::EMPTY, &ring));
        assert_eq!(book.lookup_span(0x1000_0000, 1).unwrap().handle, h);
        let ticket = FenceTicket::new([5, 2, 0, 0, 0, 0]);
        assert!(book.release_texture(h, ticket, &ring));
        assert!(book.lookup_span(0x1000_0000, 1).is_none());
        ring.advance_completed(QueueKind::Direct, 5);
        assert!(book.lookup_handle(h).unwrap().retiring);
        ring.advance_completed(QueueKind::Compute, 2);
        assert!(book.lookup_handle(h).is_none());
        assert_eq!(book.stats().strict_violations, 0);
    }

    #[test]
    fn generation_tag_aba_safety_and_fence_gated_retirement() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();

        let h1 = book.register(NativeEntryDesc::new(
            0x2000_0000,
            0x4000,
            ResourcePurpose::GpuOnly,
            HeapBacking::Default,
            true,
            0x0004,
            0x0080,
            "test::uav",
        ));
        assert!(h1.is_valid());
        assert_eq!(h1.generation, 1);

        let rec = book.lookup_span(0x2000_1000, 0x1000).unwrap();
        assert_eq!(rec.handle, h1);
        assert_eq!(rec.purpose, ResourcePurpose::GpuOnly);
        assert!(book.is_watch_exempt(0x2000_0000, 0x4000));
        // Spanning past the end must not match.
        assert!(book.lookup_span(0x2000_3000, 0x2000).is_none());
        assert!(!book.is_watch_exempt(0x2000_3000, 0x2000));

        // Retire behind Direct=5, Compute=2.
        let ticket = FenceTicket::new([5, 2, 0, 0, 0, 0]);
        assert!(book.retire_by_va(0x2000_0000, ticket, &ring) == Some(h1));
        // Span is unlisted immediately so a fresh allocation at the same VA can proceed.
        assert!(book.lookup_span(0x2000_0000, 0x1000).is_none());
        assert!(!book.is_watch_exempt(0x2000_0000, 0x1000));
        // Handle stays marked Retiring until GPU fences finish.
        assert!(book.lookup_handle(h1).is_some_and(|v| v.retiring));
        assert_eq!(book.stats().retiring_pending, 1);
        assert_eq!(book.stats().retired_total, 0);

        // Advance only Direct -> still pending.
        ring.advance_completed(QueueKind::Direct, 5);
        assert_eq!(book.stats().retiring_pending, 1);
        assert!(book.lookup_handle(h1).is_some_and(|v| v.retiring));

        // Advance Compute -> finalized and slot recycled with bumped generation.
        ring.advance_completed(QueueKind::Compute, 2);
        assert_eq!(book.stats().retiring_pending, 0);
        assert_eq!(book.stats().retired_total, 1);
        assert!(book.lookup_handle(h1).is_none());

        // Re-register 16 entries so the recycled shard slot is reused; verify generation == 2.
        let mut reused = None;
        for i in 0..SLOT_SHARDS {
            let h = book.register(NativeEntryDesc::new(
                0x3000_0000 + (i as u64) * 0x1_0000,
                0x1000,
                ResourcePurpose::Upload,
                HeapBacking::GpuUploadRebar,
                false,
                0x0004,
                0x0001,
                "test::reuse",
            ));
            if h.id == h1.id {
                reused = Some(h);
            }
        }
        let h2 = reused.expect("freed slot must be recycled");
        assert_eq!(h2.id, h1.id);
        assert_eq!(h2.generation, 2);
        // Stale h1 MUST NOT resolve to h2 (ABA proof).
        assert!(book.lookup_handle(h1).is_none());
        assert_eq!(book.lookup_handle(h2).unwrap().handle, h2);
    }

    #[test]
    fn seqlock_envelope_fast_rejects_and_cross_stripe_spans_lookup_cleanly() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        assert_eq!(book.envelope_snapshot(), (0, u64::MAX, 0));
        assert!(book.lookup_span(0x1000_0000, 0x100).is_none());

        // Allocation crossing a 256 MiB stripe boundary (`0x1000_0000`).
        let base = SPAN_STRIPE_BYTES - 0x4000;
        let len = 0x1_0000;
        let h = book.register(NativeEntryDesc::new(
            base,
            len,
            ResourcePurpose::Readback,
            HeapBacking::Readback,
            true,
            0x0014,
            0x0080,
            "test::cross_stripe",
        ));
        let (count, min_va, max_va) = book.envelope_snapshot();
        assert!(count >= 2);
        assert_eq!(min_va, base);
        assert_eq!(max_va, base + len);

        // Queries in first stripe, across boundary, and in second stripe all resolve.
        assert_eq!(book.lookup_span(base, 0x1000).unwrap().handle, h);
        assert_eq!(
            book.lookup_span(SPAN_STRIPE_BYTES - 0x100, 0x400)
                .unwrap()
                .handle,
            h
        );
        assert_eq!(
            book.lookup_span(SPAN_STRIPE_BYTES + 0x1000, 0x1000)
                .unwrap()
                .handle,
            h
        );
        // Out-of-envelope queries fast-reject cleanly.
        assert!(book.lookup_span(base - 0x1000, 0x1000).is_none());
        assert!(book.lookup_span(base + len, 0x1000).is_none());

        // Retire immediately (empty ticket) -> envelope resets to empty.
        assert!(book.retire_handle(h, FenceTicket::EMPTY, &ring));
        assert_eq!(book.envelope_snapshot(), (0, u64::MAX, 0));
    }

    #[test]
    fn strict_mode_panics_on_conflicting_purpose_overlap_and_stale_retire() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();
        let h = book.register(NativeEntryDesc::new(
            0x4000_0000,
            0x8000,
            ResourcePurpose::GpuOnly,
            HeapBacking::Default,
            true,
            0x0004,
            0x0080,
            "test::gpu",
        ));

        // Overlapping Upload atop live GpuOnly without retirement -> MUST panic in strict mode.
        let overlap_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            book.register(NativeEntryDesc::new(
                0x4000_2000,
                0x2000,
                ResourcePurpose::Upload,
                HeapBacking::GpuUploadRebar,
                false,
                0x0004,
                0x0001,
                "test::conflict",
            ));
        }));
        assert!(overlap_res.is_err());
        assert_eq!(book.stats().strict_violations, 1);

        // Retire validly, then attempt double-retire with stale generation -> MUST panic in strict mode.
        assert!(book.retire_handle(h, FenceTicket::EMPTY, &ring));
        let stale_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            book.retire_handle(h, FenceTicket::EMPTY, &ring);
        }));
        assert!(stale_res.is_err());
        assert_eq!(book.stats().strict_violations, 2);
    }

    #[test]
    fn non_strict_mode_degrades_safely_without_crashing() {
        let book = NativeResourceBook::new(false);
        let ring = MultiQueueRetireRing::new();
        let h1 = book.register(NativeEntryDesc::new(
            0x5000_0000,
            0x8000,
            ResourcePurpose::GpuOnly,
            HeapBacking::Default,
            true,
            0x0004,
            0x0080,
            "test::gpu",
        ));
        // Conflicting overlap degrades safely: increments strict_violations and supersedes cleanly.
        let h2 = book.register(NativeEntryDesc::new(
            0x5000_2000,
            0x2000,
            ResourcePurpose::Upload,
            HeapBacking::UploadStagingFallback,
            false,
            0x0004,
            0x0004,
            "test::upload",
        ));
        assert!(h2.is_valid());
        assert_eq!(book.stats().strict_violations, 1);
        assert_eq!(
            book.lookup_span(0x5000_2000, 0x1000).unwrap().purpose,
            ResourcePurpose::Upload
        );
        // Stale h1 retirement degrades safely to `false`.
        assert!(!book.retire_handle(h1, FenceTicket::EMPTY, &ring));
        assert_eq!(book.stats().strict_violations, 2);
    }

    #[test]
    fn idempotent_same_span_same_purpose_registration_reuses_handle() {
        let book = NativeResourceBook::new(true);
        let h1 = book.register(NativeEntryDesc::new(
            0x6000_0000,
            0x4000,
            ResourcePurpose::Readback,
            HeapBacking::Readback,
            true,
            0x0014,
            0x0080,
            "copyback::readbacks::created",
        ));
        let h2 = book.register(NativeEntryDesc::new(
            0x6000_0000,
            0x4000,
            ResourcePurpose::Readback,
            HeapBacking::Readback,
            true,
            0x0014,
            0x0080,
            "gbuf_create_resource",
        ));
        assert_eq!(h1, h2);
        let st = book.stats();
        assert_eq!(st.registered_total, 1);
        assert_eq!(st.retired_total, 0);
        assert_eq!(st.strict_violations, 0);
    }

    #[test]
    fn concurrent_overlapping_register_lookup_and_retire_preserves_disjointness_and_envelope() {
        use std::sync::Barrier;

        const THREADS: usize = 8;
        const ITERS: usize = 400;

        // Non-strict book hammering heavily overlapping & cross-stripe VA spans across 8 threads.
        let book = NativeResourceBook::new(false);
        let ring = Arc::new(MultiQueueRetireRing::new());
        let barrier = Arc::new(Barrier::new(THREADS));
        // Span pool intentionally straddles a 256 MiB stripe boundary (`SPAN_STRIPE_BYTES`)
        // to stress multi-shard lock-set widening & ascending lock-order deadlock freedom!
        let bases: [u64; 6] = [
            SPAN_STRIPE_BYTES - 0x4000,
            SPAN_STRIPE_BYTES - 0x2000,
            SPAN_STRIPE_BYTES,
            SPAN_STRIPE_BYTES + 0x2000,
            SPAN_STRIPE_BYTES * 2 - 0x3000,
            SPAN_STRIPE_BYTES * 2 + 0x1000,
        ];
        let sizes: [u64; 4] = [0x2000, 0x4000, 0x8000, 0x1_0000];
        let purposes = [
            ResourcePurpose::GpuOnly,
            ResourcePurpose::Upload,
            ResourcePurpose::Readback,
        ];

        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let book = book.clone();
            let ring = Arc::clone(&ring);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut prev_ver = 0u64;
                barrier.wait();
                for step in 0..ITERS {
                    let v = book.envelope_version();
                    assert!(
                        v >= prev_ver,
                        "EnvelopeSeqlock version regressed: {v} < {prev_ver}"
                    );
                    prev_ver = v;

                    let base = bases[(tid + step) % bases.len()];
                    let size = sizes[(tid * 3 + step) % sizes.len()];
                    let purpose = purposes[(tid + step) % purposes.len()];
                    let backing = match purpose {
                        ResourcePurpose::GpuOnly => HeapBacking::Default,
                        ResourcePurpose::Upload => HeapBacking::GpuUploadRebar,
                        ResourcePurpose::Readback => HeapBacking::Readback,
                        ResourcePurpose::CpuOnly => HeapBacking::TitleBacked,
                    };
                    let h = book.register(NativeEntryDesc::new(
                        base,
                        size,
                        purpose,
                        backing,
                        purpose.is_watch_exempt_candidate(),
                        0x0004,
                        0x0080,
                        "stress::overlap",
                    ));
                    assert!(h.is_valid());

                    // Concurrent lookups across the span and across the stripe boundary.
                    let _ = book.lookup_span(base, 0x1000);
                    let _ = book.lookup_span(SPAN_STRIPE_BYTES, 0x100);
                    let _ = book.is_watch_exempt(base, 0x1000);

                    if (step & 1) == 0 {
                        let ticket = FenceTicket::single(QueueKind::Direct, (step as u64) + 1);
                        let _ = book.retire_by_va(base, ticket, &ring);
                    }
                    if (step & 7) == 0 {
                        ring.advance_completed(QueueKind::Direct, (step as u64) + 1);
                    }
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        ring.advance_completed(QueueKind::Direct, u64::MAX / 2);

        // Verify strict pairwise disjointness and exact envelope bounds mid-flight (quiescent).
        book.verify_invariants();

        // Drain all remaining live entries and verify zero handle leaks & empty envelope.
        book.retire_all_live(&ring);
        ring.advance_completed(QueueKind::Direct, u64::MAX);
        book.verify_invariants();

        let st = book.stats();
        assert_eq!(st.live_total, 0, "leaked live handles: {st:?}");
        assert_eq!(st.retiring_pending, 0, "stranded retiring handles: {st:?}");
        assert_eq!(
            st.registered_total, st.retired_total,
            "registered vs retired mismatch: {st:?}"
        );
        assert_eq!(book.envelope_snapshot(), (0, u64::MAX, 0));
    }

    #[test]
    fn host_shelf_envelope_fast_rejects_and_tracks_insert_supersede_retire() {
        let book = NativeResourceBook::new(true);
        let ring = MultiQueueRetireRing::new();

        assert!(!book.is_watch_exempt_host_shelf(0x9000_0000, 0x1000));
        assert!(
            book.host_shelf_ranges_meeting(0x9000_0000, 0x9001_0000)
                .is_empty()
        );

        // Non-host-shelf GpuOnly entry must NOT populate host_shelf_envelope.
        let h_gpu = book.register(NativeEntryDesc::new(
            0x8000_0000,
            0x1_0000,
            ResourcePurpose::GpuOnly,
            HeapBacking::Default,
            true,
            0,
            0,
            "test::gpu",
        ));
        assert!(h_gpu.is_valid());
        assert!(!book.is_watch_exempt_host_shelf(0x8000_0000, 0x1000));
        assert!(
            book.host_shelf_ranges_meeting(0x8000_0000, 0x8001_0000)
                .is_empty()
        );

        // Host readback shelf populates host_shelf_envelope and answers range queries cleanly.
        let h_rb1 = book.register(
            NativeEntryDesc::new(
                0x9000_4000,
                0x4000,
                ResourcePurpose::Readback,
                HeapBacking::Readback,
                true,
                0,
                0,
                "test::rb1",
            )
            .with_host_shelf(),
        );
        assert!(book.is_watch_exempt_host_shelf(0x9000_4000, 0x4000));
        assert!(book.is_watch_exempt_host_shelf(0x9000_5000, 0x1000));
        assert!(!book.is_watch_exempt_host_shelf(0x9000_3000, 0x2000));
        assert_eq!(
            book.host_shelf_ranges_meeting(0x9000_0000, 0x9001_0000),
            vec![(0x9000_4000, 0x9000_8000)]
        );

        // Superseding the shelf with a non-shelf entry clears the shelf cleanly.
        let h_rb2 = book.register(NativeEntryDesc::new(
            0x9000_4000,
            0x4000,
            ResourcePurpose::Readback,
            HeapBacking::Readback,
            true,
            0,
            0,
            "test::rb2_no_shelf",
        ));
        assert!(h_rb2.is_valid());
        assert_ne!(h_rb2, h_rb1);
        assert!(!book.is_watch_exempt_host_shelf(0x9000_4000, 0x4000));
        assert!(
            book.host_shelf_ranges_meeting(0x9000_0000, 0x9001_0000)
                .is_empty()
        );
        assert!(book.retire_handle(h_rb2, FenceTicket::EMPTY, &ring));

        // Re-registering and retiring clears host_shelf_envelope cleanly.
        let h_rb3 = book.register(
            NativeEntryDesc::new(
                0x9000_8000,
                0x2000,
                ResourcePurpose::Readback,
                HeapBacking::Readback,
                true,
                0,
                0,
                "test::rb3",
            )
            .with_host_shelf(),
        );
        assert!(book.is_watch_exempt_host_shelf(0x9000_8000, 0x2000));
        assert!(book.retire_handle(h_rb3, FenceTicket::EMPTY, &ring));
        assert!(!book.is_watch_exempt_host_shelf(0x9000_8000, 0x2000));
        assert!(
            book.host_shelf_ranges_meeting(0x9000_0000, 0x9001_0000)
                .is_empty()
        );
    }
}
