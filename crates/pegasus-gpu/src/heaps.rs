//! Places short-lived buffers and sparse-tile runs inside shared 128 MiB heaps.
//!
//! Sub-allocates short-lived D3D12 buffers (`<= 32 MiB`) and 64 KiB sparse-tile
//! extents out of reusable 128 MiB backing heaps across four memory kinds
//! (`Card`, `Upload`, `ReadBack`, `Shared`) so per-frame churn avoids expensive
//! kernel `CreateCommittedResource` allocations.
//!
//! # Allocation & Reclamation Strategy
//! - **Fullest-fit selection:** Picks the fullest backing heap that contains a
//!   contiguous free extent `>= aligned_len`, packing live ranges tightly so
//!   under-utilized heaps drain completely and release back to D3D12.
//! - **Lock-free heap creation/destruction:** `CreateHeap` and `ID3D12Heap::drop`
//!   always execute outside the arena mutex so heavy driver calls never stall
//!   concurrent frees or allocations.
//! - **Automatic COM release tracking:** Placed buffers attach a lightweight
//!   `IUnknown` private-data object (`ExtentReclaimer`) that coalesces the slice
//!   back into its heap free list when D3D12 destroys the resource.
//! - **One empty spare per kind:** Retains at most one completely empty heap per
//!   [`HeapKind`] to absorb frame-boundary churn without thrashing `CreateHeap`.

use std::{
    collections::BTreeMap,
    ffi::c_void,
    sync::{
        Mutex,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
};

use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
    ID3D12Heap, ID3D12Resource,
};
use windows::{
    Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC,
    core::{GUID, HRESULT, IUnknown, Interface},
};

use crate::hostmem::{self, HostPool, MemoryPlace};

const CARD_BACKING_HEAP_BYTES: u64 = 128 << 20;
const BAR_UPLOAD_BACKING_HEAP_BYTES: u64 = 64 << 20;
const UPLOAD_BACKING_HEAP_BYTES: u64 = 32 << 20;
const SHARED_BACKING_HEAP_BYTES: u64 = 16 << 20;
const PLACEMENT_GRANULARITY: u64 = 64 << 10;
/// Minimum sub-allocation alignment floor under Agility `1.621` `TIGHT_ALIGNMENT` Tier 1
/// (ensures constant/structured buffer view alignment across NVIDIA, AMD, and Intel).
const TIGHT_ALIGN_FLOOR: u64 = 256;

/// Which memory a backing heap is made of. The value indexes `ARENAS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum HeapKind {
    /// Video memory (`D3D12_HEAP_TYPE_DEFAULT`).
    CardMemory,
    /// CPU-written upload memory (`D3D12_HEAP_TYPE_UPLOAD`).
    UploadMemory,
    /// CPU-read readback memory (`D3D12_HEAP_TYPE_READBACK`).
    ReadBackMemory,
    /// Write-back system memory (`CUSTOM`, pool `L0`) that shaders can also use.
    Shared,
    /// ReBAR CPU-write-only VRAM upload memory (`D3D12_HEAP_TYPE_GPU_UPLOAD`).
    /// Sub-allocates `HostList::upload`, `texevents::bar_slab`, and RT tables without
    /// per-allocation kernel `CreateCommittedResource` WDDM VidMm paging stalls.
    BarUpload,
}

impl HeapKind {
    /// Backing heap size tuned per pool so `Shared` and `ReadBackMemory` never pin
    /// oversized `128 MiB` L0 slabs for a few MiB of transient buffers, while `BarUpload`
    /// holds `32 MiB` texture slabs and tight-aligned command-list uploads with zero churn.
    #[inline]
    pub(crate) const fn backing_bytes(self) -> u64 {
        match self {
            HeapKind::CardMemory => CARD_BACKING_HEAP_BYTES,
            HeapKind::BarUpload => BAR_UPLOAD_BACKING_HEAP_BYTES,
            HeapKind::UploadMemory => UPLOAD_BACKING_HEAP_BYTES,
            HeapKind::ReadBackMemory | HeapKind::Shared => SHARED_BACKING_HEAP_BYTES,
        }
    }

    /// Maximum single placed sub-allocation accepted by this heap kind (`<= backing / 2`,
    /// capped at `32 MiB` for `CardMemory` and `BarUpload`).
    #[inline]
    const fn max_suballoc_bytes(self) -> u64 {
        match self {
            HeapKind::CardMemory | HeapKind::BarUpload => 32 << 20,
            HeapKind::UploadMemory => 16 << 20,
            HeapKind::ReadBackMemory | HeapKind::Shared => 8 << 20,
        }
    }

    /// Heap creation flags: applies `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` strictly to
    /// overwritten staging/upload/BAR/shared buffer heaps (never RT/DS targets;
    /// `CardMemory` stays zeroed for sparse tile runs and indirect scratch).
    #[inline]
    fn heap_flags(self) -> windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAGS {
        match self {
            HeapKind::CardMemory => D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            HeapKind::UploadMemory
            | HeapKind::ReadBackMemory
            | HeapKind::Shared
            | HeapKind::BarUpload => {
                crate::agility12::heap_flags_not_zeroed(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, false)
            }
        }
    }

    #[inline]
    fn memory_place(self) -> MemoryPlace {
        if matches!(self, HeapKind::CardMemory | HeapKind::BarUpload) {
            MemoryPlace::Vram
        } else {
            MemoryPlace::Pc
        }
    }

    fn heap_properties(self) -> D3D12_HEAP_PROPERTIES {
        let mut props = D3D12_HEAP_PROPERTIES::default();
        props.Type = match self {
            HeapKind::CardMemory => D3D12_HEAP_TYPE_DEFAULT,
            HeapKind::UploadMemory => D3D12_HEAP_TYPE_UPLOAD,
            HeapKind::ReadBackMemory => D3D12_HEAP_TYPE_READBACK,
            HeapKind::Shared => D3D12_HEAP_TYPE_CUSTOM,
            HeapKind::BarUpload => D3D12_HEAP_TYPE_GPU_UPLOAD,
        };
        if self == HeapKind::Shared {
            props.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            props.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        }
        props
    }
}

/// Coalescing byte-extent free list tracking one fixed-size backing heap.
struct FreeExtentMap {
    /// Maps free span start offset -> span byte length (always disjoint & non-adjacent).
    spans: BTreeMap<u64, u64>,
    total_free: u64,
    capacity: u64,
}

impl FreeExtentMap {
    fn with_initial_alloc(capacity: u64, initial_len: u64) -> Self {
        // The first `initial_len` bytes are handed out at once; the rest is one free span.
        // Plain subtraction, as before: a first piece longer than the heap
        // overflows (a panic with overflow checks, a wrap in release), and
        // then no free span is filed.
        let rest = capacity - initial_len;
        let free_spans = if capacity > initial_len {
            BTreeMap::from([(initial_len, rest)])
        } else {
            BTreeMap::new()
        };
        Self {
            spans: free_spans,
            total_free: rest,
            capacity,
        }
    }

    #[inline]
    fn is_completely_empty(&self) -> bool {
        self.total_free == self.capacity
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn find_first_fit(&self, req_len: u64) -> Option<(u64, u64)> {
        self.spans
            .iter()
            .find(|&(_, &span_len)| span_len >= req_len)
            .map(|(&off, &span_len)| (off, span_len))
    }

    /// Finds the lowest free span that can hold `req_len` bytes starting at a multiple of `align`.
    /// Returns `(span_start, span_len, aligned_offset)`.
    fn find_first_fit_aligned(&self, req_len: u64, align: u64) -> Option<(u64, u64, u64)> {
        let step = align.max(1);
        for (&span_start, &span_len) in &self.spans {
            if span_len < req_len {
                continue;
            }
            let Some(aligned) = span_start.checked_next_multiple_of(step) else {
                continue;
            };
            let lead = aligned - span_start;
            if span_len >= lead && span_len - lead >= req_len {
                return Some((span_start, span_len, aligned));
            }
        }
        None
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn carve(&mut self, offset: u64, span_len: u64, req_len: u64) {
        self.carve_aligned(offset, span_len, offset, req_len);
    }

    /// Carves `[aligned_offset, aligned_offset + req_len)` out of `[span_start, span_start + span_len)`,
    /// returning any leading alignment padding and trailing remainder back into `spans`.
    fn carve_aligned(&mut self, span_start: u64, span_len: u64, aligned_offset: u64, req_len: u64) {
        self.spans.remove(&span_start);
        let lead = aligned_offset - span_start;
        if lead > 0 {
            self.spans.insert(span_start, lead);
        }
        let tail = span_len - lead - req_len;
        if tail > 0 {
            self.spans.insert(aligned_offset + req_len, tail);
        }
        self.total_free -= req_len;
    }

    fn release_coalesced(&mut self, mut start: u64, mut len: u64) {
        self.total_free += len;
        if let Some((&prev_start, &prev_len)) = self.spans.range(..start).next_back() {
            if prev_start + prev_len == start {
                self.spans.remove(&prev_start);
                start = prev_start;
                len += prev_len;
            }
        }
        let next_start = start + len;
        if let Some(next_len) = self.spans.remove(&next_start) {
            len += next_len;
        }
        self.spans.insert(start, len);
    }
}

struct BackingHeap {
    com_heap: ID3D12Heap,
    extents: FreeExtentMap,
}

struct KindArena {
    heaps_by_slot: Vec<Option<BackingHeap>>,
    creation_failed: bool,
}

impl KindArena {
    const fn empty() -> Self {
        Self {
            heaps_by_slot: Vec::new(),
            creation_failed: false,
        }
    }

    fn try_allocate_existing(
        &mut self,
        aligned_len: u64,
        align: u64,
    ) -> Option<(ID3D12Heap, usize, u64)> {
        let mut best: Option<(u64, usize, u64, u64, u64)> = None;
        for (slot_idx, entry) in self.heaps_by_slot.iter().enumerate() {
            let Some(backing) = entry.as_ref() else {
                continue;
            };
            if backing.extents.total_free < aligned_len {
                continue;
            }
            if let Some((span_start, span_len, aligned_off)) =
                backing.extents.find_first_fit_aligned(aligned_len, align)
            {
                let better = match best {
                    None => true,
                    Some((best_free, ..)) => backing.extents.total_free < best_free,
                };
                if better {
                    best = Some((
                        backing.extents.total_free,
                        slot_idx,
                        span_start,
                        span_len,
                        aligned_off,
                    ));
                }
            }
        }
        let (_, slot_idx, span_start, span_len, aligned_off) = best?;
        let backing = self.heaps_by_slot[slot_idx].as_mut()?;
        backing
            .extents
            .carve_aligned(span_start, span_len, aligned_off, aligned_len);
        Some((backing.com_heap.clone(), slot_idx, aligned_off))
    }

    fn install_heap(&mut self, backing: BackingHeap) -> usize {
        if let Some(empty_idx) = self.heaps_by_slot.iter().position(Option::is_none) {
            self.heaps_by_slot[empty_idx] = Some(backing);
            empty_idx
        } else {
            self.heaps_by_slot.push(Some(backing));
            self.heaps_by_slot.len() - 1
        }
    }

    fn release_slice(
        &mut self,
        slot_idx: usize,
        offset: u64,
        len: u64,
        max_empty_spares: usize,
    ) -> Option<BackingHeap> {
        let backing = self.heaps_by_slot.get_mut(slot_idx)?.as_mut()?;
        backing.extents.release_coalesced(offset, len);
        if !backing.extents.is_completely_empty() {
            return None;
        }
        let empty_others = self
            .heaps_by_slot
            .iter()
            .enumerate()
            .filter(|&(idx, entry)| {
                idx != slot_idx
                    && entry
                        .as_ref()
                        .is_some_and(|other| other.extents.is_completely_empty())
            })
            .count();
        if empty_others >= max_empty_spares {
            self.heaps_by_slot[slot_idx].take()
        } else {
            None
        }
    }
}

// SAFETY: `ID3D12Heap` COM pointers are thread-safe; free-list mutations occur under `ARENAS`.
unsafe impl Send for KindArena {}

static ARENAS: Mutex<[KindArena; 5]> = Mutex::new([
    KindArena::empty(),
    KindArena::empty(),
    KindArena::empty(),
    KindArena::empty(),
    KindArena::empty(),
]);

struct HeapStats {
    buffers_placed: AtomicU64,
    buffers_returned: AtomicU64,
    leaked_slices: AtomicU64,
    heaps_released: AtomicU64,
    tight_buffers_placed: AtomicU64,
}

impl HeapStats {
    const fn zero() -> Self {
        Self {
            buffers_placed: AtomicU64::new(0),
            buffers_returned: AtomicU64::new(0),
            leaked_slices: AtomicU64::new(0),
            heaps_released: AtomicU64::new(0),
            tight_buffers_placed: AtomicU64::new(0),
        }
    }
}

static STATS: HeapStats = HeapStats::zero();

fn lock_arenas() -> std::sync::MutexGuard<'static, [KindArena; 5]> {
    ARENAS.lock().unwrap_or_else(|p| p.into_inner())
}

#[track_caller]
fn checkout_slice(
    device: &ID3D12Device,
    heap_kind: HeapKind,
    aligned_len: u64,
    align: u64,
) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut arenas = lock_arenas();
        let arena = &mut arenas[heap_kind as usize];
        if let Some(found) = arena.try_allocate_existing(aligned_len, align) {
            return Some(found);
        }
        if arena.creation_failed {
            return None;
        }
    }

    let backing_bytes = heap_kind.backing_bytes();
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: backing_bytes,
        Properties: heap_kind.heap_properties(),
        Alignment: 0,
        Flags: heap_kind.heap_flags(),
    };
    let mut created: Option<ID3D12Heap> = None;
    // SAFETY: valid device and buffer-only heap descriptor; runs unlocked.
    let hr = unsafe { device.CreateHeap(&heap_desc, &mut created) };
    let Some(com_heap) = hr.ok().and(created) else {
        let mut arenas = lock_arenas();
        let arena = &mut arenas[heap_kind as usize];
        if !arena.creation_failed {
            arena.creation_failed = true;
            tracing::warn!(
                kind = heap_kind as usize,
                size_mb = backing_bytes >> 20,
                "heaps: CreateHeap failed; falling back to committed buffers for this kind"
            );
        }
        return None;
    };

    crate::made::at("placed buffer heap", backing_bytes);
    hostmem::heap_of_pieces(heap_kind.memory_place(), backing_bytes);
    let prio = match heap_kind {
        HeapKind::CardMemory => crate::residency::Rank::Critical,
        HeapKind::BarUpload => crate::residency::Rank::Elevated,
        _ => crate::residency::Rank::Low,
    };
    crate::residency::set_heap(device, &com_heap, prio);
    crate::host::name(&com_heap, || String::from("pegasus placed-buffer heap"));

    let backing = BackingHeap {
        com_heap: com_heap.clone(),
        extents: FreeExtentMap::with_initial_alloc(backing_bytes, aligned_len),
    };
    let slot_idx = lock_arenas()[heap_kind as usize].install_heap(backing);
    Some((com_heap, slot_idx, 0))
}

fn return_slice(heap_kind: HeapKind, slot_idx: usize, offset: u64, len: u64, count_buffer: bool) {
    let max_empty_spares = match heap_kind {
        HeapKind::CardMemory => {
            if crate::low_vram::is_active() {
                crate::low_vram::card_spare_heaps()
            } else {
                crate::resident::card_spare_heaps()
            }
        }
        HeapKind::BarUpload => {
            if crate::resident::is_active()
                && crate::resident::vram_pressure() == crate::resident::Pressure::Normal
            {
                2
            } else {
                1
            }
        }
        _ => 1,
    };
    let evicted =
        lock_arenas()[heap_kind as usize].release_slice(slot_idx, offset, len, max_empty_spares);
    if count_buffer {
        STATS.buffers_returned.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(heap_to_drop) = evicted {
        hostmem::heap_of_pieces_gone(heap_kind.memory_place(), heap_kind.backing_bytes());
        STATS.heaps_released.fetch_add(1, Ordering::Relaxed);
        drop(heap_to_drop);
    }
}

/// Releases completely-empty `CardMemory` backing heaps beyond `keep_empty` outside the arena lock.
pub(crate) fn trim_card_spares(keep_empty: usize) {
    let evicted: Vec<BackingHeap> = {
        let mut arenas = lock_arenas();
        let arena = &mut arenas[HeapKind::CardMemory as usize];
        let mut kept = 0usize;
        let mut drop_list = Vec::new();
        for slot in &mut arena.heaps_by_slot {
            if slot
                .as_ref()
                .is_some_and(|b| b.extents.is_completely_empty())
            {
                if kept < keep_empty {
                    kept += 1;
                } else if let Some(heap) = slot.take() {
                    drop_list.push(heap);
                }
            }
        }
        drop_list
    };
    for heap_to_drop in evicted {
        hostmem::heap_of_pieces_gone(
            HeapKind::CardMemory.memory_place(),
            HeapKind::CardMemory.backing_bytes(),
        );
        STATS.heaps_released.fetch_add(1, Ordering::Relaxed);
        drop(heap_to_drop);
    }
}

const RECLAIMER_GUID: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

/// The three `IUnknown` entries, in COM order.
#[repr(C)]
struct ReclaimerVtbl {
    query_interface_fn:
        unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref_fn: unsafe extern "system" fn(*mut c_void) -> u32,
    release_fn: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// COM object attached to a placed buffer; its last release gives the
/// buffer's slice back to the heap. The table pointer must stay first.
#[repr(C)]
struct ExtentReclaimer {
    vtbl: &'static ReclaimerVtbl,
    refs: AtomicU32,
    bucket: HostPool,
    heap_kind: HeapKind,
    slot_idx: usize,
    offset: u64,
    len: u64,
}

static RECLAIMER_VTBL: ReclaimerVtbl = ReclaimerVtbl {
    query_interface_fn: ExtentReclaimer::qi,
    add_ref_fn: ExtentReclaimer::inc,
    release_fn: ExtentReclaimer::dec,
};

impl ExtentReclaimer {
    fn into_unknown(
        bucket: HostPool,
        heap_kind: HeapKind,
        slot_idx: usize,
        offset: u64,
        len: u64,
    ) -> IUnknown {
        let boxed = Box::new(ExtentReclaimer {
            vtbl: &RECLAIMER_VTBL,
            refs: AtomicU32::new(1),
            bucket,
            heap_kind,
            slot_idx,
            offset,
            len,
        });
        // SAFETY: the table pointer sits at offset 0 as `IUnknown` expects; the
        // box's one reference moves into the returned interface.
        unsafe { IUnknown::from_raw(Box::into_raw(boxed).cast()) }
    }

    unsafe extern "system" fn qi(
        this: *mut c_void,
        iid: *const GUID,
        out_ptr: *mut *mut c_void,
    ) -> HRESULT {
        if out_ptr.is_null() {
            return E_POINTER;
        }
        // SAFETY: COM hands valid pointers; `this` is a live reclaimer.
        let wants_unknown = !iid.is_null() && unsafe { *iid } == IUnknown::IID;
        // SAFETY: `out_ptr` was checked above.
        unsafe {
            if wants_unknown {
                Self::inc(this);
                out_ptr.write(this);
                return S_OK;
            }
            out_ptr.write(std::ptr::null_mut());
        }
        E_NOINTERFACE
    }

    /// # Safety
    /// `this` must point to a live reclaimer made by `into_unknown`.
    unsafe fn counter<'a>(this: *mut c_void) -> &'a AtomicU32 {
        // SAFETY: guaranteed by the caller.
        unsafe { &(*this.cast::<ExtentReclaimer>()).refs }
    }

    unsafe extern "system" fn inc(this: *mut c_void) -> u32 {
        // SAFETY: COM only calls this on a live reclaimer.
        let count = unsafe { Self::counter(this) };
        count.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn dec(this: *mut c_void) -> u32 {
        // SAFETY: COM only calls this on a live reclaimer. AcqRel orders every
        // earlier use before the free below.
        let count = unsafe { Self::counter(this) };
        let before = count.fetch_sub(1, Ordering::AcqRel);
        if before == 1 {
            // SAFETY: the last release; the box from `into_unknown` is freed here.
            let last = unsafe { Box::from_raw(this.cast::<ExtentReclaimer>()) };
            hostmem::piece_back(last.bucket, last.heap_kind.memory_place(), last.len);
            return_slice(last.heap_kind, last.slot_idx, last.offset, last.len, true);
        }
        before - 1
    }
}

/// Computes placed buffer `(slice_size, slice_align)` from a driver `GetResourceAllocationInfo`
/// query under Agility `1.621` `TIGHT_ALIGNMENT` Tier 1, or falls back to `64 KiB`.
#[inline]
fn resolve_tight_layout(
    byte_size: u64,
    queried_size: u64,
    queried_align: u64,
) -> Option<(u64, u64)> {
    if queried_size == 0 || queried_size == u64::MAX || !queried_align.is_power_of_two() {
        return None;
    }
    let align = queried_align.max(TIGHT_ALIGN_FLOOR);
    let size = queried_size
        .max(byte_size.max(1))
        .checked_next_multiple_of(align)?;
    Some((size, align))
}

/// Sub-allocates a placed D3D12 buffer of `byte_size` from a backing heap of `kind`.
///
/// Uses Agility `1.621` `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` Tier 1 for eligible
/// non-UAV, non-RTAS buffers (packing small SRV/CBV/VB/IB/Upload/ReadBack buffers down to
/// `256 B` instead of `64 KiB`), with automatic `64 KiB` fallback on older drivers/GPUs.
///
/// Returns `None` if `byte_size` exceeds the heap kind's sub-allocation ceiling or placement
/// fails, signaling the caller to fall back to `CreateCommittedResource`.
#[track_caller]
pub(crate) fn placed_buffer(
    device: &ID3D12Device,
    heap_kind: HeapKind,
    bucket: HostPool,
    byte_size: u64,
    initial_state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let width = byte_size.max(1);
    let mut res_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };

    let mut is_tight = false;
    let (aligned, align) = if crate::agility12::tight_alignment_enabled()
        && crate::agility12::buffer_eligible_for_tight_alignment(flags, initial_state)
    {
        let mut tight_desc = res_desc;
        tight_desc.Alignment = 0;
        tight_desc.Flags = flags | crate::agility12::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
        // SAFETY: valid device and 1-element buffer descriptor with `Alignment == 0`.
        let info = unsafe { device.GetResourceAllocationInfo(0, &[tight_desc]) };
        if let Some((size, step)) = resolve_tight_layout(width, info.SizeInBytes, info.Alignment) {
            res_desc = tight_desc;
            is_tight = true;
            (size, step)
        } else {
            (
                width.next_multiple_of(PLACEMENT_GRANULARITY),
                PLACEMENT_GRANULARITY,
            )
        }
    } else {
        (
            width.next_multiple_of(PLACEMENT_GRANULARITY),
            PLACEMENT_GRANULARITY,
        )
    };

    if aligned > heap_kind.max_suballoc_bytes() {
        return None;
    }
    let (com_heap, slot_idx, offset) = checkout_slice(device, heap_kind, aligned, align)?;

    let mut placed_res: Option<ID3D12Resource> = None;
    // SAFETY: `com_heap` owns an exclusive `[offset, offset + aligned)` slice aligned to `align`.
    let hr = unsafe {
        device.CreatePlacedResource(
            &com_heap,
            offset,
            &res_desc,
            initial_state,
            None,
            &mut placed_res,
        )
    };
    let Some(placed_buffer) = hr.as_ref().ok().and(placed_res) else {
        return_slice(heap_kind, slot_idx, offset, aligned, true);
        static WARN_ONCE: std::sync::Once = std::sync::Once::new();
        WARN_ONCE.call_once(|| {
            tracing::warn!(
                error = ?hr.err(),
                byte_size,
                is_tight,
                align,
                kind = heap_kind as usize,
                "heaps: CreatePlacedResource failed; falling back to committed buffer (logged once)"
            );
        });
        return None;
    };

    let reclaimer = ExtentReclaimer::into_unknown(bucket, heap_kind, slot_idx, offset, aligned);
    // SAFETY: attaches reclaimer so D3D12 frees the slice on final resource destruction.
    if unsafe { placed_buffer.SetPrivateDataInterface(&RECLAIMER_GUID, &reclaimer) }.is_err() {
        // Keep the slice pinned out of reuse rather than double-aliasing live GPU memory.
        std::mem::forget(reclaimer);
        STATS.leaked_slices.fetch_add(1, Ordering::Relaxed);
    }
    hostmem::piece(bucket, heap_kind.memory_place(), aligned);
    STATS.buffers_placed.fetch_add(1, Ordering::Relaxed);
    if is_tight {
        STATS.tight_buffers_placed.fetch_add(1, Ordering::Relaxed);
    }
    Some(placed_buffer)
}

/// Owned 64 KiB-aligned backing-heap extent reserved for sparse-resource tile mappings.
///
/// The holder must drop `TileRun` only after unmapping every tile and waiting for
/// GPU completion of all submissions referencing the mapped pages.
pub(crate) struct TileRun {
    com_heap: ID3D12Heap,
    slot_idx: usize,
    offset: u64,
    byte_len: u64,
    heap_kind: HeapKind,
    bucket: HostPool,
}

// SAFETY: `ID3D12Heap` is free-threaded; drop synchronizes through `ARENAS`.
unsafe impl Send for TileRun {}
unsafe impl Sync for TileRun {}

impl TileRun {
    /// Returns the backing `ID3D12Heap` containing this tile run.
    pub(crate) fn backing_heap(&self) -> &ID3D12Heap {
        &self.com_heap
    }

    /// Returns the 64 KiB-aligned byte offset within [`Self::backing_heap`].
    pub(crate) fn heap_offset(&self) -> u64 {
        self.offset
    }
}

impl Drop for TileRun {
    fn drop(&mut self) {
        hostmem::piece_back(self.bucket, self.heap_kind.memory_place(), self.byte_len);
        return_slice(
            self.heap_kind,
            self.slot_idx,
            self.offset,
            self.byte_len,
            false,
        );
    }
}

/// Reserves a tile-aligned extent of `byte_len` bytes inside a backing heap of `kind`.
pub(crate) fn tiles(
    device: &ID3D12Device,
    heap_kind: HeapKind,
    bucket: HostPool,
    byte_len: u64,
) -> Option<TileRun> {
    if byte_len == 0
        || !byte_len.is_multiple_of(PLACEMENT_GRANULARITY)
        || byte_len > heap_kind.max_suballoc_bytes()
    {
        return None;
    }
    let (com_heap, slot_idx, offset) =
        checkout_slice(device, heap_kind, byte_len, PLACEMENT_GRANULARITY)?;
    hostmem::piece(bucket, heap_kind.memory_place(), byte_len);
    Some(TileRun {
        com_heap,
        slot_idx,
        offset,
        byte_len,
        heap_kind,
        bucket,
    })
}

/// Number of buffers placed using Agility `1.621` `TIGHT_ALIGNMENT` Tier 1.
#[inline]
pub(crate) fn tight_placed_count() -> u64 {
    STATS.tight_buffers_placed.load(Ordering::Relaxed)
}

/// Returns `[placed, returned, leaked, active_heaps, released_heaps]` for `crate::made`.
pub(crate) fn heap_counts() -> [u64; 5] {
    let active_heaps: u64 = lock_arenas()
        .iter()
        .map(|arena| arena.heaps_by_slot.iter().flatten().count() as u64)
        .sum();
    [
        STATS.buffers_placed.load(Ordering::Relaxed),
        STATS.buffers_returned.load(Ordering::Relaxed),
        STATS.leaked_slices.load(Ordering::Relaxed),
        active_heaps,
        STATS.heaps_released.load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_extent_map_coalesces_left_right_and_middle() {
        let cap = 4 * PLACEMENT_GRANULARITY;
        let mut map = FreeExtentMap::with_initial_alloc(cap, PLACEMENT_GRANULARITY);
        assert!(!map.is_completely_empty());
        assert_eq!(map.total_free, 3 * PLACEMENT_GRANULARITY);

        // Carve two more blocks: [0..1], [1..2], [2..3] allocated; [3..4] free.
        let (off1, len1) = map.find_first_fit(PLACEMENT_GRANULARITY).unwrap();
        assert_eq!(off1, PLACEMENT_GRANULARITY);
        map.carve(off1, len1, PLACEMENT_GRANULARITY);

        let (off2, len2) = map.find_first_fit(PLACEMENT_GRANULARITY).unwrap();
        assert_eq!(off2, 2 * PLACEMENT_GRANULARITY);
        map.carve(off2, len2, PLACEMENT_GRANULARITY);
        assert_eq!(map.total_free, PLACEMENT_GRANULARITY);

        // Free [0..1] (disjoint), then [2..3] (merges right with [3..4]), then [1..2] (bridges both).
        map.release_coalesced(0, PLACEMENT_GRANULARITY);
        assert_eq!(map.spans.len(), 2);
        map.release_coalesced(2 * PLACEMENT_GRANULARITY, PLACEMENT_GRANULARITY);
        assert_eq!(map.spans.len(), 2);
        map.release_coalesced(PLACEMENT_GRANULARITY, PLACEMENT_GRANULARITY);
        assert_eq!(map.spans.len(), 1);
        assert_eq!(map.spans.get(&0), Some(&cap));
        assert!(map.is_completely_empty());
    }

    #[test]
    fn aligned_free_extent_map_packs_tight_and_64k_slices_cleanly() {
        let cap = 2 * PLACEMENT_GRANULARITY;
        // Start with a single 256-byte tight-aligned buffer at offset 0.
        let mut map = FreeExtentMap::with_initial_alloc(cap, 256);
        assert_eq!(map.total_free, cap - 256);

        // Next 512-byte tight buffer aligns to 256 -> lands right at offset 256.
        let (s1, l1, off1) = map.find_first_fit_aligned(512, 256).unwrap();
        assert_eq!(off1, 256);
        map.carve_aligned(s1, l1, off1, 512);

        // A 64 KiB tile run skips over [768, 65536) and lands at 65536, preserving leading gap!
        let (s2, l2, off2) = map
            .find_first_fit_aligned(PLACEMENT_GRANULARITY, PLACEMENT_GRANULARITY)
            .unwrap();
        assert_eq!(off2, PLACEMENT_GRANULARITY);
        map.carve_aligned(s2, l2, off2, PLACEMENT_GRANULARITY);
        assert_eq!(map.spans.get(&768), Some(&(PLACEMENT_GRANULARITY - 768)));

        // Releasing all three slices coalesces completely back to [0, cap).
        map.release_coalesced(off2, PLACEMENT_GRANULARITY);
        map.release_coalesced(off1, 512);
        map.release_coalesced(0, 256);
        assert!(map.is_completely_empty());
        assert_eq!(map.spans.len(), 1);
        assert_eq!(map.spans.get(&0), Some(&cap));
    }

    #[test]
    fn tight_layout_math_and_per_kind_heap_sizes() {
        // Tier 1 driver reporting 8 B alignment gets floored safely to 256 B.
        assert_eq!(resolve_tight_layout(64, 64, 8), Some((256, 256)));
        assert_eq!(resolve_tight_layout(1024, 1024, 256), Some((1024, 256)));
        assert_eq!(resolve_tight_layout(4096, 4096, 4096), Some((4096, 4096)));
        // Invalid/error GetResourceAllocationInfo falls back cleanly (None -> 64 KiB).
        assert_eq!(resolve_tight_layout(256, u64::MAX, 256), None);
        assert_eq!(resolve_tight_layout(256, 256, 0), None);
        assert_eq!(resolve_tight_layout(256, 256, 300), None);

        // Smaller backing heaps for Shared & ReadBack avoid pinning 128 MiB L0 slabs;
        // BarUpload pools 64 MiB GPU_UPLOAD heaps with CREATE_NOT_ZEROED.
        assert_eq!(HeapKind::CardMemory.backing_bytes(), 128 << 20);
        assert_eq!(HeapKind::BarUpload.backing_bytes(), 64 << 20);
        assert_eq!(HeapKind::UploadMemory.backing_bytes(), 32 << 20);
        assert_eq!(HeapKind::ReadBackMemory.backing_bytes(), 16 << 20);
        assert_eq!(HeapKind::Shared.backing_bytes(), 16 << 20);
        assert_ne!(
            HeapKind::BarUpload.heap_flags().0
                & windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0,
            0
        );
        assert_ne!(
            HeapKind::UploadMemory.heap_flags().0
                & windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0,
            0
        );
        assert_eq!(
            HeapKind::CardMemory.heap_flags().0
                & windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0,
            0
        );
    }
}

#[cfg(test)]
mod old_edges {
    use super::*;

    fn panics<R>(work: impl FnOnce() -> R) -> Result<R, ()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).map_err(|_| ())
    }

    /// Whether this build checks integer overflow (debug and test builds
    /// do, `--release` does not).
    fn overflow_checked() -> bool {
        panics(|| std::hint::black_box(u64::MAX) + std::hint::black_box(1)).is_err()
    }

    /// As the old code (read): the free bytes are a plain difference and a
    /// free span is filed only when the heap is longer than the first piece.
    #[test]
    fn a_first_piece_longer_than_the_heap_overflows() {
        let map = FreeExtentMap::with_initial_alloc(100, 40);
        assert_eq!(map.total_free, 60);
        assert_eq!(map.spans.len(), 1);
        let whole = FreeExtentMap::with_initial_alloc(100, 100);
        assert_eq!((whole.total_free, whole.spans.len()), (0, 0));
        let over = panics(|| {
            let m = FreeExtentMap::with_initial_alloc(100, 101);
            (m.total_free, m.spans.len())
        });
        if overflow_checked() {
            assert!(over.is_err());
        } else {
            assert_eq!(over, Ok((u64::MAX, 0)));
        }
    }
}
