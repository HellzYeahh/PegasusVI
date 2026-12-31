//! Shared backing-heap sub-allocator for short-lived buffers and sparse tile runs.
//!
//! Places transient D3D12 buffers and 64 KiB sparse tile runs inside reusable
//! per-kind backing `ID3D12Heap` slabs (`CardMemory`, `BarUpload`, `UploadMemory`,
//! `ReadBackMemory`, `Shared`) using fullest-fit extent selection, Agility 1.621
//! `TIGHT_ALIGNMENT` Tier 1 packing for eligible non-UAV/non-RTAS buffers,
//! `CREATE_NOT_ZEROED` on overwritten upload/staging heaps, lock-free heap
//! creation/eviction, and automatic COM `IUnknown` private-data reclamation.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD,
    D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAGS, D3D12_RESOURCE_STATES, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device,
    ID3D12Heap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

use crate::hostmem::{self, HostPool, MemoryPlace};

const CARD_SLAB_BYTES: u64 = 128 << 20;
const CARD_SLAB_BYTES_LOW_VRAM: u64 = 64 << 20;
const BAR_SLAB_BYTES: u64 = 64 << 20;
const BAR_SLAB_BYTES_LOW_VRAM: u64 = 32 << 20;
const UPLOAD_SLAB_BYTES: u64 = 32 << 20;
const UPLOAD_SLAB_BYTES_LOW_VRAM: u64 = 16 << 20;
const SYSTEM_SLAB_BYTES: u64 = 16 << 20;
const TILE_ALIGN: u64 = 64 << 10;
const TIGHT_ALIGN_MIN: u64 = 256;

/// Backing heap memory category indexing `ARENA_TABLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum HeapKind {
    CardMemory = 0,
    UploadMemory = 1,
    ReadBackMemory = 2,
    Shared = 3,
    BarUpload = 4,
}

impl HeapKind {
    /// Backing slab size tuned per memory pool for normal (`>= 10 GiB`) GPUs.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn backing_bytes(self) -> u64 {
        self.backing_bytes_for(false)
    }

    /// Backing slab size tuned per memory pool, halving oversized VRAM/WDDM-commit
    /// slabs on `< 10 GiB` GPUs to reduce idle heap slack and private commit bloat.
    #[inline]
    pub(crate) const fn backing_bytes_for(self, low_vram: bool) -> u64 {
        match (self, low_vram) {
            (Self::CardMemory, false) => CARD_SLAB_BYTES,
            (Self::CardMemory, true) => CARD_SLAB_BYTES_LOW_VRAM,
            (Self::BarUpload, false) => BAR_SLAB_BYTES,
            (Self::BarUpload, true) => BAR_SLAB_BYTES_LOW_VRAM,
            (Self::UploadMemory, false) => UPLOAD_SLAB_BYTES,
            (Self::UploadMemory, true) => UPLOAD_SLAB_BYTES_LOW_VRAM,
            (Self::ReadBackMemory | Self::Shared, _) => SYSTEM_SLAB_BYTES,
        }
    }

    #[inline]
    const fn max_piece_bytes_for(self, low_vram: bool) -> u64 {
        match (self, low_vram) {
            (Self::CardMemory, _) => 32 << 20,
            // Allow 32.1-48 MiB BAR upload surges to sub-allocate inside pooled 64 MiB
            // `BarUpload` slabs instead of falling through to kernel `CreateCommittedResource`.
            (Self::BarUpload, false) => 48 << 20,
            (Self::BarUpload, true) => 16 << 20,
            (Self::UploadMemory, false) => 16 << 20,
            (Self::UploadMemory, true) => 8 << 20,
            (Self::ReadBackMemory | Self::Shared, _) => 8 << 20,
        }
    }

    /// Heap flags enabling `CREATE_NOT_ZEROED` strictly on overwritten upload/staging
    /// heaps while leaving `CardMemory` zero-initialized for sparse tiles and indirect scratch.
    #[inline]
    fn heap_flags(self) -> D3D12_HEAP_FLAGS {
        match self {
            Self::CardMemory => D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            Self::UploadMemory | Self::ReadBackMemory | Self::Shared | Self::BarUpload => {
                crate::agility12::heap_flags_not_zeroed(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, false)
            }
        }
    }

    #[inline]
    fn residency_place(self) -> MemoryPlace {
        match self {
            Self::CardMemory | Self::BarUpload => MemoryPlace::Vram,
            Self::UploadMemory | Self::ReadBackMemory | Self::Shared => MemoryPlace::Pc,
        }
    }

    fn properties(self) -> D3D12_HEAP_PROPERTIES {
        let mut p = D3D12_HEAP_PROPERTIES {
            Type: match self {
                Self::CardMemory => D3D12_HEAP_TYPE_DEFAULT,
                Self::UploadMemory => D3D12_HEAP_TYPE_UPLOAD,
                Self::ReadBackMemory => D3D12_HEAP_TYPE_READBACK,
                Self::Shared => D3D12_HEAP_TYPE_CUSTOM,
                Self::BarUpload => D3D12_HEAP_TYPE_GPU_UPLOAD,
            },
            ..Default::default()
        };
        if self == Self::Shared {
            p.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            p.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        }
        p
    }
}

/// Coalescing free-span map covering a single fixed-capacity backing heap.
struct ExtentBook {
    free_runs: BTreeMap<u64, u64>,
    free_bytes: u64,
    total_bytes: u64,
}

impl ExtentBook {
    fn from_first_take(total_bytes: u64, taken_len: u64) -> Self {
        let remaining = total_bytes - taken_len;
        let mut free_runs = BTreeMap::new();
        if total_bytes > taken_len {
            free_runs.insert(taken_len, remaining);
        }
        Self {
            free_runs,
            free_bytes: remaining,
            total_bytes,
        }
    }

    #[inline]
    fn is_empty_slab(&self) -> bool {
        self.free_bytes == self.total_bytes
    }

    fn find_aligned_run(&self, needed: u64, align: u64) -> Option<(u64, u64, u64)> {
        let step = align.max(1);
        for (&run_start, &run_len) in &self.free_runs {
            if run_len < needed {
                continue;
            }
            let Some(aligned) = run_start.checked_next_multiple_of(step) else {
                continue;
            };
            let prefix = aligned - run_start;
            if run_len >= prefix && run_len - prefix >= needed {
                return Some((run_start, run_len, aligned));
            }
        }
        None
    }

    fn split_run(&mut self, run_start: u64, run_len: u64, take_at: u64, take_len: u64) {
        self.free_runs.remove(&run_start);
        let head = take_at - run_start;
        if head != 0 {
            self.free_runs.insert(run_start, head);
        }
        let tail = run_len - head - take_len;
        if tail != 0 {
            self.free_runs.insert(take_at + take_len, tail);
        }
        self.free_bytes -= take_len;
    }

    fn free_and_merge(&mut self, mut start: u64, mut len: u64) {
        self.free_bytes += len;
        if let Some((&prev_start, &prev_len)) = self.free_runs.range(..start).next_back()
            && prev_start + prev_len == start
        {
            self.free_runs.remove(&prev_start);
            start = prev_start;
            len += prev_len;
        }
        let right = start + len;
        if let Some(next_len) = self.free_runs.remove(&right) {
            len += next_len;
        }
        self.free_runs.insert(start, len);
    }
}

struct Slab {
    heap: ID3D12Heap,
    book: ExtentBook,
    /// Timestamp recorded when the last fence-retired extent left this slab empty.
    /// `None` whenever at least one live resource or tile run occupies the slab.
    emptied_at: Option<Instant>,
}

struct PoolArena {
    slabs: Vec<Option<Slab>>,
    disabled_on_oom: bool,
}

impl PoolArena {
    const fn new() -> Self {
        Self {
            slabs: Vec::new(),
            disabled_on_oom: false,
        }
    }

    fn take_fullest(&mut self, len: u64, align: u64) -> Option<(ID3D12Heap, usize, u64)> {
        let mut chosen: Option<(u64, usize, u64, u64, u64)> = None;
        for (idx, maybe_slab) in self.slabs.iter().enumerate() {
            let Some(slab) = maybe_slab.as_ref() else {
                continue;
            };
            if slab.book.free_bytes < len {
                continue;
            }
            if let Some((r_start, r_len, aligned)) = slab.book.find_aligned_run(len, align)
                && chosen.is_none_or(|(best_free, ..)| slab.book.free_bytes < best_free)
            {
                chosen = Some((slab.book.free_bytes, idx, r_start, r_len, aligned));
            }
        }
        let (_, idx, r_start, r_len, aligned) = chosen?;
        let slab = self.slabs[idx].as_mut()?;
        slab.book.split_run(r_start, r_len, aligned, len);
        slab.emptied_at = None;
        Some((slab.heap.clone(), idx, aligned))
    }

    fn insert_slab(&mut self, slab: Slab) -> usize {
        if let Some(pos) = self.slabs.iter().position(Option::is_none) {
            self.slabs[pos] = Some(slab);
            pos
        } else {
            self.slabs.push(Some(slab));
            self.slabs.len() - 1
        }
    }

    fn release_extent(
        &mut self,
        idx: usize,
        offset: u64,
        len: u64,
        spare_limit: usize,
    ) -> Option<Slab> {
        let slab = self.slabs.get_mut(idx)?.as_mut()?;
        slab.book.free_and_merge(offset, len);
        if !slab.book.is_empty_slab() {
            return None;
        }
        let other_empties = self
            .slabs
            .iter()
            .enumerate()
            .filter(|&(i, s)| i != idx && s.as_ref().is_some_and(|sl| sl.book.is_empty_slab()))
            .count();
        if other_empties >= spare_limit {
            self.slabs[idx].take()
        } else {
            if let Some(retained) = self.slabs[idx].as_mut() {
                retained.emptied_at = Some(Instant::now());
            }
            None
        }
    }
}

// SAFETY: `ID3D12Heap` COM handles are thread-safe; mutations are mutex-serialized.
unsafe impl Send for PoolArena {}

static ARENA_TABLE: [Mutex<PoolArena>; 5] = [
    Mutex::new(PoolArena::new()),
    Mutex::new(PoolArena::new()),
    Mutex::new(PoolArena::new()),
    Mutex::new(PoolArena::new()),
    Mutex::new(PoolArena::new()),
];

/// Maximum buffer width eligible for cached `TIGHT_ALIGNMENT` Tier 1 sizing.
///
/// On NVIDIA Blackwell/Ada D3D12 drivers, `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`
/// packs buffers `<= 64 KiB` on sub-tile (`256 B`–`4 KiB`) boundaries, whereas buffers
/// `> 64 KiB` still round `SizeInBytes` up to `64 KiB` (`TILE_ALIGN`) — e.g. `181,504 B`
/// requires `196,608 B` (`id=638` / GPU hang if placed with a `256 B`-rounded extent!).
/// Keeping `>= TILE_ALIGN` buffers on standard `64 KiB` placement eliminates both
/// runtime `GetResourceAllocationInfo` calls and any possibility of extent overlap.
const TIGHT_CACHE_MAX_WIDTH: u64 = TILE_ALIGN - TIGHT_ALIGN_MIN;

/// Cached D3D12 `TIGHT_ALIGNMENT` Tier 1 buffer alignment per `D3D12_RESOURCE_FLAGS` bitmask
/// strictly for `width <= TIGHT_CACHE_MAX_WIDTH`, validated at both `width = 1` and
/// `width = TIGHT_CACHE_MAX_WIDTH`. Value `u64::MAX` falls back to live queries.
static TIGHT_ALIGN_CACHE: Mutex<Vec<(i32, u64)>> = Mutex::new(Vec::new());

#[inline]
fn tight_width_eligible(width: u64) -> bool {
    width > 0 && width <= TIGHT_CACHE_MAX_WIDTH
}

fn cached_tight_buffer_align(device: &ID3D12Device, flags: D3D12_RESOURCE_FLAGS) -> Option<u64> {
    let key = flags.0;
    {
        let cache = TIGHT_ALIGN_CACHE
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if let Some(&(_, cached)) = cache.iter().find(|&&(k, _)| k == key) {
            return (cached != u64::MAX).then_some(cached);
        }
    }
    let mut probe_lo = buffer_desc_for(1, flags);
    probe_lo.Alignment = 0;
    probe_lo.Flags = flags | crate::agility12::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
    let mut probe_hi = buffer_desc_for(TIGHT_CACHE_MAX_WIDTH, flags);
    probe_hi.Alignment = 0;
    probe_hi.Flags = flags | crate::agility12::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
    // SAFETY: Valid single-element buffer probe descriptors with `Alignment == 0`.
    let info_lo = unsafe { device.GetResourceAllocationInfo(0, &[probe_lo]) };
    let info_hi = unsafe { device.GetResourceAllocationInfo(0, &[probe_hi]) };
    let align_lo = info_lo.Alignment.max(TIGHT_ALIGN_MIN);
    let align_hi = info_hi.Alignment.max(TIGHT_ALIGN_MIN);
    let cached = if info_lo.Alignment.is_power_of_two()
        && info_hi.Alignment.is_power_of_two()
        && align_lo == align_hi
        && align_lo < TILE_ALIGN
        && info_lo.SizeInBytes > 0
        && info_lo.SizeInBytes != u64::MAX
        && info_lo.SizeInBytes <= align_lo
        && info_hi.SizeInBytes > 0
        && info_hi.SizeInBytes != u64::MAX
        && info_hi.SizeInBytes <= TIGHT_CACHE_MAX_WIDTH.next_multiple_of(align_lo)
    {
        align_lo
    } else {
        u64::MAX
    };
    let mut cache = TIGHT_ALIGN_CACHE
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    if !cache.iter().any(|&(k, _)| k == key) {
        cache.push((key, cached));
    }
    (cached != u64::MAX).then_some(cached)
}

struct ArenaMetrics {
    placed: AtomicU64,
    returned: AtomicU64,
    leaked: AtomicU64,
    slabs_freed: AtomicU64,
    tight_placed: AtomicU64,
}

impl ArenaMetrics {
    const fn new() -> Self {
        Self {
            placed: AtomicU64::new(0),
            returned: AtomicU64::new(0),
            leaked: AtomicU64::new(0),
            slabs_freed: AtomicU64::new(0),
            tight_placed: AtomicU64::new(0),
        }
    }
}

static METRICS: ArenaMetrics = ArenaMetrics::new();

#[inline]
fn lock_arena(kind: HeapKind) -> std::sync::MutexGuard<'static, PoolArena> {
    ARENA_TABLE[kind as usize]
        .lock()
        .unwrap_or_else(|err| err.into_inner())
}

#[track_caller]
fn acquire_extent(
    device: &ID3D12Device,
    kind: HeapKind,
    len: u64,
    align: u64,
) -> Option<(ID3D12Heap, usize, u64)> {
    {
        let mut arena = lock_arena(kind);
        if let Some(hit) = arena.take_fullest(len, align) {
            return Some(hit);
        }
        if arena.disabled_on_oom {
            return None;
        }
    }

    let slab_size = kind.backing_bytes_for(crate::low_vram::is_active());
    if len > slab_size {
        return None;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: slab_size,
        Properties: kind.properties(),
        Alignment: 0,
        Flags: kind.heap_flags(),
    };
    let mut heap_out: Option<ID3D12Heap> = None;
    // SAFETY: Valid device and buffer-only heap descriptor; runs without arena lock held.
    let status = unsafe { device.CreateHeap(&desc, &mut heap_out) };
    let heap = match status.ok().and(heap_out) {
        Some(h) => h,
        None => {
            let mut arena = lock_arena(kind);
            if !arena.disabled_on_oom {
                arena.disabled_on_oom = true;
                tracing::warn!(
                    kind = kind as usize,
                    size_mb = slab_size >> 20,
                    "heaps: CreateHeap failed; falling back to committed buffers for this kind"
                );
            }
            return None;
        }
    };

    crate::made::at("placed buffer heap", slab_size);
    hostmem::heap_of_pieces(kind.residency_place(), slab_size);
    let rank = match kind {
        HeapKind::CardMemory => crate::residency::Rank::Critical,
        HeapKind::BarUpload => crate::residency::Rank::Elevated,
        _ => crate::residency::Rank::Low,
    };
    crate::residency::set_heap(device, &heap, rank);
    crate::host::name(&heap, || String::from("pegasus placed-buffer heap"));

    let slab = Slab {
        heap: heap.clone(),
        book: ExtentBook::from_first_take(slab_size, len),
        emptied_at: None,
    };
    let idx = lock_arena(kind).insert_slab(slab);
    Some((heap, idx, 0))
}

/// Pure spare-slab retention cap across GPU/RAM pressure states:
/// - Keeps a warm `BarUpload` slab (`64 MiB` normal, `32 MiB` low-VRAM) below
///   `PriorityDowngrade` so BAR upload bursts never thrash `CreateHeap`/`Release` on every
///   frame, dropping to `0` under `PriorityDowngrade` or `EmergencyEvict`.
/// - Keeps 1 warm `UploadMemory`/`ReadBackMemory`/`Shared` slab below `PriorityDowngrade`
///   (even on `< 10 GiB` GPUs) while letting age-tiered `trim_idle_slabs` evict genuinely
///   idle slabs.
/// - Scales `CardMemory` spare retention down smoothly (`3 -> 2 -> 1 -> 0`) as VRAM or host
///   commit tightens.
#[inline]
pub(crate) const fn spare_cap_for_state(
    kind: HeapKind,
    low_vram: bool,
    low_vram_card_spares: usize,
    resident_active: bool,
    vram_pressure: crate::resident::Pressure,
    host_pressure: crate::resident::Pressure,
) -> usize {
    use crate::resident::Pressure;
    let tight = (vram_pressure as u8) >= (Pressure::PriorityDowngrade as u8)
        || (host_pressure as u8) >= (Pressure::PriorityDowngrade as u8);
    match kind {
        HeapKind::CardMemory => {
            if low_vram {
                if (host_pressure as u8) >= (Pressure::EmergencyEvict as u8) {
                    0
                } else {
                    low_vram_card_spares
                }
            } else {
                crate::resident::card_spare_heaps_for(resident_active, vram_pressure, host_pressure)
            }
        }
        HeapKind::BarUpload => {
            if tight {
                return 0;
            }
            if low_vram || matches!(host_pressure, Pressure::SoftCapped) {
                return 1;
            }
            let bonus = resident_active && matches!(vram_pressure, Pressure::Normal);
            if bonus { 2 } else { 1 }
        }
        HeapKind::UploadMemory | HeapKind::ReadBackMemory | HeapKind::Shared => {
            if tight {
                0
            } else {
                1
            }
        }
    }
}

fn spare_cap_for(kind: HeapKind) -> usize {
    let low_vram = crate::low_vram::is_active();
    spare_cap_for_state(
        kind,
        low_vram,
        if low_vram {
            crate::low_vram::card_spare_heaps()
        } else {
            1
        },
        crate::resident::is_active(),
        crate::resident::vram_pressure(),
        crate::resident::host_memory_pressure(),
    )
}

/// `Send` wrapper for offloading retired `ID3D12Heap` slabs onto the bounded COM reaper.
/// Field `0` is held purely for its `Drop` semantics on the reaper thread.
struct SendSlab(#[allow(dead_code)] Slab);

// SAFETY: `ID3D12Heap` COM handles are free-threaded and `Slab` is exclusively owned after removal.
unsafe impl Send for SendSlab {}

fn drop_retired_slab(kind: HeapKind, slab: Slab) {
    let bytes = slab.book.total_bytes;
    hostmem::heap_of_pieces_gone(kind.residency_place(), bytes);
    METRICS.slabs_freed.fetch_add(1, Ordering::Relaxed);
    let _ = crate::cardmem::reap_com(bytes as usize, SendSlab(slab));
}

fn recycle_extent(kind: HeapKind, idx: usize, offset: u64, len: u64, is_buffer: bool) {
    let spares = spare_cap_for(kind);
    let dropped_slab = lock_arena(kind).release_extent(idx, offset, len, spares);
    if is_buffer {
        METRICS.returned.fetch_add(1, Ordering::Relaxed);
    }
    if let Some(slab) = dropped_slab {
        drop_retired_slab(kind, slab);
    }
}

/// Pure selector picking oldest completely-empty, idle-aged slab indices to evict
/// while retaining the newest empty slabs covering at least `reserve_bytes`.
///
/// Each input element is `(slot_idx, is_empty, total_bytes, idle_duration)`.
/// Non-empty slabs (live GPU resources) are NEVER eligible for eviction.
pub(crate) fn select_idle_eviction_indices(
    entries: &[(usize, bool, u64, Option<Duration>)],
    max_idle: Duration,
    reserve_bytes: u64,
) -> Vec<usize> {
    // Collect all empty slabs with their idle age (youngest first so we retain hot ones).
    let mut empties: Vec<(usize, u64, Duration)> = entries
        .iter()
        .filter_map(|&(idx, is_empty, bytes, idle)| {
            is_empty.then_some((idx, bytes, idle.unwrap_or(Duration::ZERO)))
        })
        .collect();
    if empties.is_empty() {
        return Vec::new();
    }
    // Sort ascending by idle duration (newest empty slabs first; tie-break by index).
    empties.sort_by_key(|&(idx, _, idle)| (idle, idx));

    let mut kept_bytes = 0u64;
    let mut evict = Vec::new();
    for (idx, bytes, idle) in empties {
        if kept_bytes < reserve_bytes {
            kept_bytes = kept_bytes.saturating_add(bytes);
            continue;
        }
        if idle >= max_idle {
            evict.push(idx);
        }
    }
    evict
}

/// Proactively evicts completely-empty, fence-retired backing slabs across all 5 heap
/// kinds that have sat idle for at least `max_idle`, retaining a warm working reserve
/// (`card_reserve_bytes` for `CardMemory`, `bar_reserve_bytes` for `BarUpload`, and
/// up to 1 host slab while host pressure is below `PriorityDowngrade`).
///
/// Never evicts a slab with any live placement (`!is_empty_slab()`), and releases
/// COM heaps outside `ARENA_TABLE` (offloading `<= 64 MiB` slabs onto the non-blocking
/// bounded COM reaper). Returns `(slabs_freed, bytes_freed)`.
pub(crate) fn trim_idle_slabs(
    max_idle: Duration,
    card_reserve_bytes: u64,
    bar_reserve_bytes: u64,
) -> (usize, u64) {
    const ALL_KINDS: [HeapKind; 5] = [
        HeapKind::CardMemory,
        HeapKind::BarUpload,
        HeapKind::UploadMemory,
        HeapKind::ReadBackMemory,
        HeapKind::Shared,
    ];
    let now = Instant::now();
    let low_vram = crate::low_vram::is_active();
    let host_tight =
        crate::resident::host_memory_pressure() >= crate::resident::Pressure::PriorityDowngrade;
    let vram_tight =
        crate::resident::vram_pressure() >= crate::resident::Pressure::PriorityDowngrade;

    let mut to_drop: Vec<(HeapKind, Slab)> = Vec::new();
    for kind in ALL_KINDS {
        let reserve = match kind {
            HeapKind::CardMemory => card_reserve_bytes,
            HeapKind::BarUpload => bar_reserve_bytes,
            HeapKind::UploadMemory | HeapKind::ReadBackMemory | HeapKind::Shared => {
                if host_tight || vram_tight {
                    0
                } else {
                    kind.backing_bytes_for(low_vram)
                }
            }
        };
        let mut arena = lock_arena(kind);
        let entries: Vec<(usize, bool, u64, Option<Duration>)> = arena
            .slabs
            .iter()
            .enumerate()
            .filter_map(|(idx, maybe)| {
                let s = maybe.as_ref()?;
                let idle = s.emptied_at.map(|t| now.saturating_duration_since(t));
                Some((idx, s.book.is_empty_slab(), s.book.total_bytes, idle))
            })
            .collect();
        for idx in select_idle_eviction_indices(&entries, max_idle, reserve) {
            if let Some(slab) = arena.slabs[idx].take() {
                to_drop.push((kind, slab));
            }
        }
    }

    let freed_slabs = to_drop.len();
    let mut freed_bytes = 0u64;
    for (kind, slab) in to_drop {
        freed_bytes = freed_bytes.saturating_add(slab.book.total_bytes);
        drop_retired_slab(kind, slab);
    }
    (freed_slabs, freed_bytes)
}

/// Evicts excess empty `CardMemory` slabs beyond `keep_empty` outside the arena lock.
pub(crate) fn trim_card_spares(keep_empty: usize) {
    let to_drop: Vec<Slab> = {
        let mut arena = lock_arena(HeapKind::CardMemory);
        let mut retained = 0usize;
        let mut evicted = Vec::new();
        for entry in &mut arena.slabs {
            if entry.as_ref().is_some_and(|s| s.book.is_empty_slab()) {
                if retained < keep_empty {
                    retained += 1;
                } else if let Some(slab) = entry.take() {
                    evicted.push(slab);
                }
            }
        }
        evicted
    };
    for slab in to_drop {
        drop_retired_slab(HeapKind::CardMemory, slab);
    }
}

/// Evicts excess empty host-backed / BAR upload slabs (`UploadMemory`, `ReadBackMemory`,
/// `Shared`, `BarUpload`) beyond each kind's active spare cap outside the arena lock when
/// host RAM or commit tightens.
pub(crate) fn trim_host_spares() {
    const KINDS: [HeapKind; 4] = [
        HeapKind::UploadMemory,
        HeapKind::ReadBackMemory,
        HeapKind::Shared,
        HeapKind::BarUpload,
    ];
    let mut to_drop: Vec<(HeapKind, Slab)> = Vec::new();
    for kind in KINDS {
        let keep_empty = spare_cap_for(kind);
        let mut arena = lock_arena(kind);
        let mut retained = 0usize;
        for entry in &mut arena.slabs {
            if entry.as_ref().is_some_and(|s| s.book.is_empty_slab()) {
                if retained < keep_empty {
                    retained += 1;
                } else if let Some(slab) = entry.take() {
                    to_drop.push((kind, slab));
                }
            }
        }
    }
    for (kind, slab) in to_drop {
        drop_retired_slab(kind, slab);
    }
}

const SLICE_TAG_GUID: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

#[repr(C)]
struct UnknownVtbl {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct SliceReclaimer {
    vtbl: &'static UnknownVtbl,
    refs: AtomicU32,
    pool: HostPool,
    kind: HeapKind,
    slab_idx: usize,
    offset: u64,
    len: u64,
}

static SLICE_VTBL: UnknownVtbl = UnknownVtbl {
    query: SliceReclaimer::com_qi,
    add_ref: SliceReclaimer::com_add_ref,
    release: SliceReclaimer::com_release,
};

impl SliceReclaimer {
    fn into_com(
        pool: HostPool,
        kind: HeapKind,
        slab_idx: usize,
        offset: u64,
        len: u64,
    ) -> IUnknown {
        let boxed = Box::new(Self {
            vtbl: &SLICE_VTBL,
            refs: AtomicU32::new(1),
            pool,
            kind,
            slab_idx,
            offset,
            len,
        });
        // SAFETY: `vtbl` is at offset `0` matching `IUnknown` ABI; owns initial refcount `1`.
        unsafe { IUnknown::from_raw(Box::into_raw(boxed).cast()) }
    }

    unsafe extern "system" fn com_qi(
        raw_self: *mut c_void,
        iid: *const GUID,
        out_iface: *mut *mut c_void,
    ) -> HRESULT {
        if out_iface.is_null() {
            return E_POINTER;
        }
        // SAFETY: Valid COM pointer check against `IUnknown::IID`.
        let matched = !iid.is_null() && unsafe { *iid } == IUnknown::IID;
        // SAFETY: `out_iface` verified non-null above.
        unsafe {
            if matched {
                Self::com_add_ref(raw_self);
                std::ptr::write(out_iface, raw_self);
                return S_OK;
            }
            std::ptr::write(out_iface, std::ptr::null_mut());
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn com_add_ref(raw_self: *mut c_void) -> u32 {
        // SAFETY: Live `SliceReclaimer` created by `into_com`.
        let refs = unsafe { &(*raw_self.cast::<Self>()).refs };
        refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn com_release(raw_self: *mut c_void) -> u32 {
        // SAFETY: Live `SliceReclaimer` created by `into_com`.
        let refs = unsafe { &(*raw_self.cast::<Self>()).refs };
        let prev = refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Final reference reached; reconstruct box and return extent.
            let owned = unsafe { Box::from_raw(raw_self.cast::<Self>()) };
            hostmem::piece_back(owned.pool, owned.kind.residency_place(), owned.len);
            recycle_extent(owned.kind, owned.slab_idx, owned.offset, owned.len, true);
        }
        prev - 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SliceLayout {
    size: u64,
    align: u64,
}

#[inline]
fn compute_tight_layout(
    byte_size: u64,
    queried_size: u64,
    queried_align: u64,
) -> Option<SliceLayout> {
    if queried_size == 0 || queried_size == u64::MAX || !queried_align.is_power_of_two() {
        return None;
    }
    let align = queried_align.max(TIGHT_ALIGN_MIN);
    let size = queried_size
        .max(byte_size.max(1))
        .checked_next_multiple_of(align)?;
    Some(SliceLayout { size, align })
}

fn buffer_desc_for(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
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
    }
}

/// Sub-allocates a placed D3D12 buffer from a shared backing slab of `heap_kind`,
/// using Agility `1.621` `TIGHT_ALIGNMENT` Tier 1 when eligible and falling back
/// cleanly to `64 KiB` alignment or `None` (caller falls back to committed).
#[track_caller]
pub(crate) fn placed_buffer(
    device: &ID3D12Device,
    heap_kind: HeapKind,
    bucket: HostPool,
    byte_size: u64,
    init_state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let width = byte_size.max(1);
    let mut desc = buffer_desc_for(width, flags);
    let mut used_tight = false;

    let layout = if tight_width_eligible(width)
        && crate::agility12::tight_alignment_enabled()
        && crate::agility12::buffer_eligible_for_tight_alignment(flags, init_state)
    {
        let mut tight_desc = desc;
        tight_desc.Alignment = 0;
        tight_desc.Flags = flags | crate::agility12::D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT;
        let tight_opt = if let Some(align) = cached_tight_buffer_align(device, flags) {
            width
                .checked_next_multiple_of(align)
                .map(|size| SliceLayout { size, align })
        } else {
            // SAFETY: Valid single-element buffer descriptor with `Alignment == 0`.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[tight_desc]) };
            compute_tight_layout(width, info.SizeInBytes, info.Alignment)
        };
        if let Some(tight) = tight_opt {
            desc = tight_desc;
            used_tight = true;
            tight
        } else {
            SliceLayout {
                size: width.next_multiple_of(TILE_ALIGN),
                align: TILE_ALIGN,
            }
        }
    } else {
        SliceLayout {
            size: width.next_multiple_of(TILE_ALIGN),
            align: TILE_ALIGN,
        }
    };

    if layout.size > heap_kind.max_piece_bytes_for(crate::low_vram::is_active()) {
        return None;
    }

    let (heap, slab_idx, offset) = acquire_extent(device, heap_kind, layout.size, layout.align)?;
    let mut created: Option<ID3D12Resource> = None;
    // SAFETY: Exclusive aligned extent inside `heap`.
    let status = unsafe {
        device.CreatePlacedResource(&heap, offset, &desc, init_state, None, &mut created)
    };
    let Some(resource) = status.as_ref().ok().and(created) else {
        recycle_extent(heap_kind, slab_idx, offset, layout.size, true);
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::warn!(
                error = ?status.err(),
                byte_size,
                is_tight = used_tight,
                align = layout.align,
                kind = heap_kind as usize,
                "heaps: CreatePlacedResource failed; falling back to committed buffer (logged once)"
            );
        });
        return None;
    };

    let reclaimer = SliceReclaimer::into_com(bucket, heap_kind, slab_idx, offset, layout.size);
    // SAFETY: Attaches private COM lifetime tracker so D3D12 recycles extent on destruction.
    if unsafe { resource.SetPrivateDataInterface(&SLICE_TAG_GUID, &reclaimer) }.is_err() {
        std::mem::forget(reclaimer);
        METRICS.leaked.fetch_add(1, Ordering::Relaxed);
    }
    hostmem::piece(bucket, heap_kind.residency_place(), layout.size);
    METRICS.placed.fetch_add(1, Ordering::Relaxed);
    if used_tight {
        METRICS.tight_placed.fetch_add(1, Ordering::Relaxed);
    }
    Some(resource)
}

/// Owned 64 KiB-aligned backing-heap extent reserved for sparse tile mappings.
pub(crate) struct TileRun {
    heap: ID3D12Heap,
    slab_idx: usize,
    offset: u64,
    bytes: u64,
    kind: HeapKind,
    pool: HostPool,
}

// SAFETY: `ID3D12Heap` is free-threaded; drop recycles through mutex-protected `ARENA_TABLE`.
unsafe impl Send for TileRun {}
// SAFETY: Shared read access to immutable handle and offset fields.
unsafe impl Sync for TileRun {}

impl TileRun {
    #[inline]
    pub(crate) fn backing_heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    #[inline]
    pub(crate) fn heap_offset(&self) -> u64 {
        self.offset
    }
}

impl Drop for TileRun {
    fn drop(&mut self) {
        hostmem::piece_back(self.pool, self.kind.residency_place(), self.bytes);
        recycle_extent(self.kind, self.slab_idx, self.offset, self.bytes, false);
    }
}

/// Reserves a 64 KiB-aligned tile run inside a backing slab of `heap_kind`.
pub(crate) fn tiles(
    device: &ID3D12Device,
    heap_kind: HeapKind,
    bucket: HostPool,
    byte_len: u64,
) -> Option<TileRun> {
    if byte_len == 0
        || !byte_len.is_multiple_of(TILE_ALIGN)
        || byte_len > heap_kind.max_piece_bytes_for(crate::low_vram::is_active())
    {
        return None;
    }
    let (heap, slab_idx, offset) = acquire_extent(device, heap_kind, byte_len, TILE_ALIGN)?;
    hostmem::piece(bucket, heap_kind.residency_place(), byte_len);
    Some(TileRun {
        heap,
        slab_idx,
        offset,
        bytes: byte_len,
        kind: heap_kind,
        pool: bucket,
    })
}

/// Returns count of buffers placed with Agility `1.621` `TIGHT_ALIGNMENT` Tier 1.
#[inline]
pub(crate) fn tight_placed_count() -> u64 {
    METRICS.tight_placed.load(Ordering::Relaxed)
}

/// Returns `[placed, returned, leaked, active_slabs, freed_slabs]` for `crate::made`.
pub(crate) fn heap_counts() -> [u64; 5] {
    let active_slabs: u64 = ARENA_TABLE
        .iter()
        .map(|slot| {
            slot.lock()
                .unwrap_or_else(|err| err.into_inner())
                .slabs
                .iter()
                .flatten()
                .count() as u64
        })
        .sum();
    [
        METRICS.placed.load(Ordering::Relaxed),
        METRICS.returned.load(Ordering::Relaxed),
        METRICS.leaked.load(Ordering::Relaxed),
        active_slabs,
        METRICS.slabs_freed.load(Ordering::Relaxed),
    ]
}

// Extent coalescing, tight-alignment layout, and boundary arithmetic tests.
#[cfg(test)]
mod unit_tests {
    use super::{ExtentBook, HeapKind, SliceLayout, TILE_ALIGN, compute_tight_layout};

    #[test]
    fn extent_book_merges_left_right_and_bridging_frees() {
        let cap = 4 * TILE_ALIGN;
        let mut book = ExtentBook::from_first_take(cap, TILE_ALIGN);
        assert!(!book.is_empty_slab());
        assert_eq!(book.free_bytes, 3 * TILE_ALIGN);

        let (s1, l1, o1) = book.find_aligned_run(TILE_ALIGN, TILE_ALIGN).unwrap();
        assert_eq!(o1, TILE_ALIGN);
        book.split_run(s1, l1, o1, TILE_ALIGN);

        let (s2, l2, o2) = book.find_aligned_run(TILE_ALIGN, TILE_ALIGN).unwrap();
        assert_eq!(o2, 2 * TILE_ALIGN);
        book.split_run(s2, l2, o2, TILE_ALIGN);
        assert_eq!(book.free_bytes, TILE_ALIGN);

        book.free_and_merge(0, TILE_ALIGN);
        assert_eq!(book.free_runs.len(), 2);
        book.free_and_merge(2 * TILE_ALIGN, TILE_ALIGN);
        assert_eq!(book.free_runs.len(), 2);
        book.free_and_merge(TILE_ALIGN, TILE_ALIGN);
        assert_eq!(book.free_runs.len(), 1);
        assert_eq!(book.free_runs.get(&0), Some(&cap));
        assert!(book.is_empty_slab());
    }

    #[test]
    fn extent_book_mixes_tight_256b_and_64k_aligned_slices() {
        let cap = 2 * TILE_ALIGN;
        let mut book = ExtentBook::from_first_take(cap, 256);
        assert_eq!(book.free_bytes, cap - 256);

        let (s1, l1, o1) = book.find_aligned_run(512, 256).unwrap();
        assert_eq!(o1, 256);
        book.split_run(s1, l1, o1, 512);

        let (s2, l2, o2) = book.find_aligned_run(TILE_ALIGN, TILE_ALIGN).unwrap();
        assert_eq!(o2, TILE_ALIGN);
        book.split_run(s2, l2, o2, TILE_ALIGN);
        assert_eq!(book.free_runs.get(&768), Some(&(TILE_ALIGN - 768)));

        book.free_and_merge(o2, TILE_ALIGN);
        book.free_and_merge(o1, 512);
        book.free_and_merge(0, 256);
        assert!(book.is_empty_slab());
        assert_eq!(book.free_runs.len(), 1);
        assert_eq!(book.free_runs.get(&0), Some(&cap));
    }

    #[test]
    fn tight_alignment_layout_and_heap_kind_tuning() {
        assert_eq!(
            compute_tight_layout(64, 64, 8),
            Some(SliceLayout {
                size: 256,
                align: 256
            })
        );
        assert_eq!(
            compute_tight_layout(1024, 1024, 256),
            Some(SliceLayout {
                size: 1024,
                align: 256
            })
        );
        assert_eq!(
            compute_tight_layout(4096, 4096, 4096),
            Some(SliceLayout {
                size: 4096,
                align: 4096
            })
        );
        assert_eq!(compute_tight_layout(256, u64::MAX, 256), None);
        assert_eq!(compute_tight_layout(256, 256, 0), None);
        assert_eq!(compute_tight_layout(256, 256, 300), None);

        assert_eq!(HeapKind::CardMemory.backing_bytes(), 128 << 20);
        assert_eq!(HeapKind::BarUpload.backing_bytes(), 64 << 20);
        assert_eq!(HeapKind::UploadMemory.backing_bytes(), 32 << 20);
        assert_eq!(HeapKind::ReadBackMemory.backing_bytes(), 16 << 20);
        assert_eq!(HeapKind::Shared.backing_bytes(), 16 << 20);

        // `< 10 GiB` low-VRAM slab sizing halves oversized VRAM/WDDM slabs while keeping
        // every `max_piece_bytes_for(true)` strictly within its backing slab.
        assert_eq!(HeapKind::CardMemory.backing_bytes_for(true), 64 << 20);
        assert_eq!(HeapKind::BarUpload.backing_bytes_for(true), 32 << 20);
        assert_eq!(HeapKind::UploadMemory.backing_bytes_for(true), 16 << 20);
        assert_eq!(HeapKind::ReadBackMemory.backing_bytes_for(true), 16 << 20);
        assert_eq!(HeapKind::Shared.backing_bytes_for(true), 16 << 20);
        for kind in [
            HeapKind::CardMemory,
            HeapKind::BarUpload,
            HeapKind::UploadMemory,
            HeapKind::ReadBackMemory,
            HeapKind::Shared,
        ] {
            assert!(kind.max_piece_bytes_for(false) <= kind.backing_bytes_for(false));
            assert!(kind.max_piece_bytes_for(true) <= kind.backing_bytes_for(true));
        }

        let not_zeroed = windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0;
        assert_ne!(HeapKind::BarUpload.heap_flags().0 & not_zeroed, 0);
        assert_ne!(HeapKind::UploadMemory.heap_flags().0 & not_zeroed, 0);
        assert_eq!(HeapKind::CardMemory.heap_flags().0 & not_zeroed, 0);
    }

    #[test]
    fn initial_take_past_capacity_matches_overflow_contract() {
        let normal = ExtentBook::from_first_take(100, 40);
        assert_eq!((normal.free_bytes, normal.free_runs.len()), (60, 1));
        let exact = ExtentBook::from_first_take(100, 100);
        assert_eq!((exact.free_bytes, exact.free_runs.len()), (0, 0));

        let checked = std::panic::catch_unwind(|| {
            let _ = std::hint::black_box(u64::MAX) + std::hint::black_box(1);
        })
        .is_err();
        let over = std::panic::catch_unwind(|| {
            let b = ExtentBook::from_first_take(100, 101);
            (b.free_bytes, b.free_runs.len())
        });
        if checked {
            assert!(over.is_err());
        } else {
            assert_eq!(over.unwrap(), (u64::MAX, 0));
        }
    }

    #[test]
    fn bar_upload_piece_cap_absorbs_32_1_mb_surges_and_preserves_soft_capped_warm_slab() {
        use crate::resident::Pressure;
        // 32.1 MiB BAR upload surge fits inside pooled 64 MiB BarUpload slab on normal GPUs.
        assert!(33 * (1 << 20) <= HeapKind::BarUpload.max_piece_bytes_for(false));
        assert!(
            HeapKind::BarUpload.max_piece_bytes_for(false)
                <= HeapKind::BarUpload.backing_bytes_for(false)
        );

        // Under SoftCapped host pressure, keep 1 warm 64 MiB BarUpload slab (zero CreateHeap thrash)
        // and trim CardMemory spares from 3 -> 2 (256 MiB reserve); drop BarUpload to 0 on PriorityDowngrade.
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::BarUpload,
                false,
                1,
                true,
                Pressure::Normal,
                Pressure::Normal
            ),
            2
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::BarUpload,
                false,
                1,
                true,
                Pressure::Normal,
                Pressure::SoftCapped
            ),
            1
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::BarUpload,
                false,
                1,
                true,
                Pressure::Normal,
                Pressure::PriorityDowngrade
            ),
            0
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::CardMemory,
                false,
                1,
                true,
                Pressure::Normal,
                Pressure::Normal
            ),
            3
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::CardMemory,
                false,
                1,
                true,
                Pressure::Normal,
                Pressure::SoftCapped
            ),
            2
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::CardMemory,
                false,
                1,
                true,
                Pressure::Normal,
                Pressure::EmergencyEvict
            ),
            0
        );
        // Low-VRAM GPUs retain 1 warm BarUpload (32 MiB) & 1 warm Upload/Shared (16 MiB)
        // slab during Normal/SoftCapped gameplay to eliminate 373x CreateHeap churn,
        // dropping cleanly to 0 under PriorityDowngrade / EmergencyEvict.
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::BarUpload,
                true,
                1,
                false,
                Pressure::Normal,
                Pressure::Normal
            ),
            1
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::BarUpload,
                true,
                1,
                false,
                Pressure::SoftCapped,
                Pressure::Normal
            ),
            1
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::BarUpload,
                true,
                0,
                false,
                Pressure::PriorityDowngrade,
                Pressure::Normal
            ),
            0
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::UploadMemory,
                true,
                1,
                false,
                Pressure::Normal,
                Pressure::Normal
            ),
            1
        );
        assert_eq!(
            super::spare_cap_for_state(
                HeapKind::UploadMemory,
                true,
                0,
                false,
                Pressure::PriorityDowngrade,
                Pressure::Normal
            ),
            0
        );
    }

    #[test]
    fn idle_slab_eviction_never_touches_live_slabs_and_keeps_warm_reserve() {
        use std::time::Duration;
        const SLAB_128M: u64 = 128 << 20;
        let max_idle = Duration::from_secs(20);
        let entries = [
            // slot 0: live (non-empty) -> MUST NEVER be evicted even if old
            (0, false, SLAB_128M, Some(Duration::from_secs(600))),
            // slot 1: empty 5s (youngest -> retained in 256 MiB reserve)
            (1, true, SLAB_128M, Some(Duration::from_secs(5))),
            // slot 2: empty 12s (second youngest -> retained in 256 MiB reserve)
            (2, true, SLAB_128M, Some(Duration::from_secs(12))),
            // slot 3: empty 19s (above reserve, but below 20s idle age -> keep for now)
            (3, true, SLAB_128M, Some(Duration::from_secs(19))),
            // slot 4: empty 20s (above reserve and >= 20s idle -> EVICT)
            (4, true, SLAB_128M, Some(Duration::from_secs(20))),
            // slot 5: empty 90s (above reserve and >= 20s idle -> EVICT)
            (5, true, SLAB_128M, Some(Duration::from_secs(90))),
        ];
        let evicted = super::select_idle_eviction_indices(&entries, max_idle, 256 << 20);
        assert_eq!(evicted, vec![4, 5]);

        // With zero reserve (EmergencyEvict/Critical), every empty slab >= max_idle is evicted,
        // while live slot 0 and young slots (< 20s) stay untouched.
        let evicted_zero = super::select_idle_eviction_indices(&entries, max_idle, 0);
        assert_eq!(evicted_zero, vec![4, 5]);
        let evicted_2s = super::select_idle_eviction_indices(&entries, Duration::from_secs(2), 0);
        assert_eq!(evicted_2s, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn tight_width_guard_excludes_64kib_and_above_buffers() {
        // Buffers `>= 64 KiB` (`TILE_ALIGN`) must NEVER use cached sub-64 KiB tight sizing,
        // preventing NVIDIA `id=638` / extent overlap (`181,504 B` needing `196,608 B`).
        assert!(!super::tight_width_eligible(0));
        assert!(super::tight_width_eligible(1));
        assert!(super::tight_width_eligible(256));
        assert!(super::tight_width_eligible(super::TIGHT_CACHE_MAX_WIDTH));
        assert!(!super::tight_width_eligible(TILE_ALIGN));
        assert!(!super::tight_width_eligible(181_504));
        assert!(!super::tight_width_eligible(4 << 20));
    }
}
