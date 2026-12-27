//! The staging region: a run of slots in the first shader-visible view heap,
//! the shared pool of free slots, and the per-slot words that say which
//! per-frame set currently owns a slot.

use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12DescriptorHeap};
use windows::core::Interface;

use super::frames::Framed;
use super::lock;

/// Number of cache-line-aligned shards for [`Region::returned`] free staging slots.
pub(super) const RETURNED_STRIPES: usize = 4;

static NEXT_RETURNED_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static RETURNED_STRIPE: usize = NEXT_RETURNED_STRIPE.fetch_add(1, Relaxed) % RETURNED_STRIPES;
}

#[inline]
fn thread_returned_stripe() -> usize {
    RETURNED_STRIPE.with(|&s| s)
}

/// Keeps a value on its own 64-byte cache line, so the counters recording
/// threads write do not evict the lines every bind reads.
#[repr(align(64))]
pub(super) struct OwnLine<T>(pub(super) T);

impl<T> std::ops::Deref for OwnLine<T> {
    type Target = T;

    fn deref(&self) -> &T {
        let OwnLine(inner) = self;
        inner
    }
}

pub(super) struct Region {
    /// Keeps the heap alive for as long as its slots are named.
    heap: ID3D12DescriptorHeap,
    /// CPU address of staging slot 0, and the distance between slots.
    first_cpu: usize,
    stride: usize,
    /// Heap index of staging slot 0, and the number of staging slots.
    pub(super) base: u32,
    pub(super) len: u32,
    /// Raw-view shift table of the heap (`super::super::host::write_shift`).
    pub(super) shifts: Option<Arc<super::super::host::ShiftTable>>,
    /// Staging slots below this were handed out at least once.
    pub(super) high_water: OwnLine<AtomicU32>,
    /// Slots given back, sharded across [`RETURNED_STRIPES`] queues to avoid
    /// contention between recording threads and list retirement.
    pub(super) returned: [OwnLine<Mutex<Vec<u32>>>; RETURNED_STRIPES],
    /// Per staging slot: serial of the per-frame set that owns the view
    /// there, or 0 (a kept view's slot, a free slot, or one a change met).
    pub(super) owner: Box<[AtomicU64]>,
    /// Per staging slot: the per-frame view a set put there, published
    /// before the owner word; null once the slot is free again.
    pub(super) framed: Box<[AtomicPtr<Framed>]>,
}
// SAFETY: D3D12 heaps may be used from any thread.
unsafe impl Send for Region {}
// SAFETY: see above.
unsafe impl Sync for Region {}

static REGION: OwnLine<OnceLock<Region>> = OwnLine(OnceLock::new());

/// The staging region, once a view heap set one up.
#[inline(always)]
pub(super) fn region() -> Option<&'static Region> {
    REGION.0.get()
}

/// Makes slots `first_slot .. first_slot + count` of `view_heap` the
/// staging region. The heap's slot 0 sits at CPU address `cpu` with slots
/// `stride` bytes apart, and `shift_table` is its raw-view shift table.
/// Only the first heap to call this gets a region; tables of any later
/// heap go on naming single slots.
pub(crate) fn set_up_region(
    view_heap: &ID3D12DescriptorHeap,
    cpu: usize,
    stride: u32,
    first_slot: u32,
    count: u32,
    shift_table: Option<Arc<super::super::host::ShiftTable>>,
) {
    let stride = stride as usize;
    let slots = count as usize;
    let region = Region {
        heap: view_heap.clone(),
        first_cpu: cpu + stride * first_slot as usize,
        stride,
        base: first_slot,
        len: count,
        shifts: shift_table,
        high_water: OwnLine(AtomicU32::new(0)),
        returned: std::array::from_fn(|_| OwnLine(Mutex::new(Vec::new()))),
        owner: std::iter::repeat_with(|| AtomicU64::new(0))
            .take(slots)
            .collect(),
        framed: std::iter::repeat_with(|| AtomicPtr::new(std::ptr::null_mut()))
            .take(slots)
            .collect(),
    };
    if REGION.set(region).is_err() {
        tracing::warn!(
            "staged views: another shader-visible view heap was made; its tables keep naming single slots"
        );
    }
}

/// True when staging lives in `candidate`.
pub(crate) fn region_in(candidate: &ID3D12DescriptorHeap) -> bool {
    region().is_some_and(|r| r.heap.as_raw() == candidate.as_raw())
}

/// Turns heap index `heap_index` into a staging slot number (`crate::draw`
/// keeps one bit per staging slot); `None` if it lies outside the region.
pub(crate) fn numbered(heap_index: u32) -> Option<usize> {
    let region = region()?;
    let slot = heap_index.checked_sub(region.base)?;
    (slot < region.len).then_some(slot as usize)
}

impl Region {
    /// CPU handle of staging slot `slot`.
    pub(super) fn handle(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.first_cpu + self.stride * slot as usize,
        }
    }

    /// Heap index of staging slot `slot`.
    pub(super) fn index_of(&self, slot: u32) -> u32 {
        self.base + slot
    }

    /// Returns one staging slot to the shard matching `slot`.
    pub(super) fn push_returned(&self, slot: u32) {
        let idx = (slot as usize) & (RETURNED_STRIPES - 1);
        lock(&self.returned[idx]).push(slot);
    }

    /// Returns a batch of staging slots to this thread's preferred shard.
    pub(super) fn extend_returned(&self, slots: impl IntoIterator<Item = u32>) {
        let idx = thread_returned_stripe();
        lock(&self.returned[idx]).extend(slots);
    }

    /// Drains up to `max` returned staging slots into `out`, preferring an
    /// uncontended shard before falling back to blocking locks.
    pub(super) fn take_returned(&self, out: &mut Vec<u32>, max: usize) {
        let start = thread_returned_stripe();
        // Pass 1: try-lock preferred shard first, then siblings.
        for step in 0..RETURNED_STRIPES {
            let idx = (start + step) & (RETURNED_STRIPES - 1);
            if let Ok(mut bucket) = self.returned[idx].try_lock()
                && !bucket.is_empty()
            {
                let keep = bucket.len().saturating_sub(max);
                out.extend(bucket.drain(keep..));
                return;
            }
        }
        // Pass 2: check shards with a regular lock if try_lock saw contention or emptiness.
        for step in 0..RETURNED_STRIPES {
            let idx = (start + step) & (RETURNED_STRIPES - 1);
            let mut bucket = lock(&self.returned[idx]);
            if !bucket.is_empty() {
                let keep = bucket.len().saturating_sub(max);
                out.extend(bucket.drain(keep..));
                return;
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn returned_len(&self) -> usize {
        self.returned.iter().map(|bucket| lock(bucket).len()).sum()
    }
}

/// A host view in a staging slot and the host resource it shows. Dropping
/// it returns the slot to the pool and retires the resource; only the list
/// order (`super::lists`) drops one.
pub(super) struct StagingSlot {
    pub(super) slot: u32,
    /// Heap index of `slot`.
    pub(super) index: u32,
    pub(super) resource: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Diagnostics: the note its making left (`crate::nullviews::last_note`).
    #[cfg(feature = "diagnostics")]
    pub(super) null_note: u8,
}
// SAFETY: D3D12 resources may be used from any thread.
unsafe impl Send for StagingSlot {}
// SAFETY: see above.
unsafe impl Sync for StagingSlot {}

impl Drop for StagingSlot {
    fn drop(&mut self) {
        if let Some(region) = region() {
            region.push_returned(self.slot);
        }
        // Submitted work may still read through the view.
        if let Some(shown) = self.resource.take() {
            crate::host::retire(shown);
        }
    }
}
