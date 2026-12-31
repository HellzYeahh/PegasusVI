//! Multi-vendor stride-parameterized native descriptor heap map (`NativeHeapMap`
//! & `NativeHeapMapping`).
//!
//! Captures exact host D3D12 handle increments across all 4 heap types (`CBV_SRV_UAV`,
//! `SAMPLER`, `RTV`, `DSV`) so descriptor slot and table address math NEVER assumes
//! `host_inc == 32`:
//! - NVIDIA RTX (`view_inc = 32 B`, `sampler_inc = 32 B`, `1,000,000` view slots)
//! - AMD RDNA / RADV (`view_inc = 32 B`, `sampler_inc = 32 B`, `2,097,152` view slots)
//! - Intel Arc (`view_inc = 64 B`, `sampler_inc = 32 B`, `1,000,000` view slots)
//! - Compact sampler drivers (`sampler_inc = 16 B`)
//!
//! Each registered shader-visible heap carries:
//! - A lock-free 1-bit-per-slot **validity bitmap** (`Box<[AtomicU64]>`, ~76–125 KiB for
//!   600K–1M slots) and **direct-copy eligibility bitmap** (`Box<[AtomicU64]>`) supporting
//!   `O(count / 64)` word-aligned range validation.
//! - Per-64-slot **mutation epoch counters** (`Box<[AtomicU64]>`) bumped on every slot
//!   write, overwrite, free, unmake, or transient table fill — guaranteeing stale
//!   descriptors can NEVER be bound or reused.
//! - Packed per-slot [`ViewClass`] + buffer-view metadata (`Box<[AtomicU8]>`).

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Slots covered by one bitmap word and one block-mutation epoch counter.
pub const BLOCK_SLOTS: u32 = 64;

/// Maximum sane host descriptor handle increment in bytes (4 KiB safety ceiling).
const MAX_DESCRIPTOR_INC: u32 = 4096;

/// Packed `slot_meta` bitmask for [`ViewClass`] (low 4 bits).
const META_CLASS_MASK: u8 = 0x0F;
/// Packed `slot_meta` flag: slot holds a buffer-backed view (`BufSrv`, `Cbv`, buffer `Uav`).
const META_FLAG_BUFFER: u8 = 0x20;

/// D3D12 descriptor heap category.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeHeapKind {
    CbvSrvUav = 0,
    Sampler = 1,
    Rtv = 2,
    Dsv = 3,
}

impl NativeHeapKind {
    /// Xbox Series title descriptor stride in bytes (matches `descriptor::increment`).
    #[inline]
    #[must_use]
    pub const fn title_stride(self) -> u32 {
        match self {
            Self::CbvSrvUav => 32,
            Self::Sampler => 16,
            Self::Rtv | Self::Dsv => 128,
        }
    }

    /// Corresponding host D3D12 descriptor heap type.
    #[inline]
    #[must_use]
    pub const fn d3d12_type(self) -> D3D12_DESCRIPTOR_HEAP_TYPE {
        match self {
            Self::CbvSrvUav => D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            Self::Sampler => D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            Self::Rtv => D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            Self::Dsv => D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
        }
    }
}

/// Recorded host view category for a materialized slot in [`NativeHeapMapping`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewClass {
    Unset = 0,
    TexSrv = 1,
    BufSrv = 2,
    Cbv = 3,
    Uav = 4,
    Rtas = 5,
    Sampler = 6,
    Null = 7,
}

impl ViewClass {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw & META_CLASS_MASK {
            1 => Self::TexSrv,
            2 => Self::BufSrv,
            3 => Self::Cbv,
            4 => Self::Uav,
            5 => Self::Rtas,
            6 => Self::Sampler,
            7 => Self::Null,
            _ => Self::Unset,
        }
    }
}

/// Host D3D12 descriptor handle increment profile queried across all 4 heap types.
///
/// All handle arithmetic is strictly parameterized by these increments and uses
/// overflow-checked multiplication/addition so both `32 B` (NV/AMD) and `64 B`
/// (Intel Arc) view heaps, `16 B` / `32 B` sampler heaps, and both `1,000,000`
/// (`PORTABLE_VIEWS`) and `2,097,152` (`UNCAPPED_VIEWS`) heap sizes work identically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DescriptorStrideProfile {
    pub cbv_srv_uav_inc: u32,
    pub sampler_inc: u32,
    pub rtv_inc: u32,
    pub dsv_inc: u32,
}

impl DescriptorStrideProfile {
    /// Queries exact increments for all 4 heap types from a live host `ID3D12Device`.
    #[must_use]
    pub fn from_device(device: &ID3D12Device) -> Self {
        // SAFETY: `device` is a live `ID3D12Device` and all 4 enum constants are valid heap types.
        unsafe {
            Self {
                cbv_srv_uav_inc: device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
                sampler_inc: device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER),
                rtv_inc: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV),
                dsv_inc: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV),
            }
        }
    }

    /// Constructs a validated profile from explicit increments.
    #[must_use]
    pub const fn new(
        cbv_srv_uav_inc: u32,
        sampler_inc: u32,
        rtv_inc: u32,
        dsv_inc: u32,
    ) -> Option<Self> {
        let profile = Self {
            cbv_srv_uav_inc,
            sampler_inc,
            rtv_inc,
            dsv_inc,
        };
        match profile.validate() {
            Ok(()) => Some(profile),
            Err(_) => None,
        }
    }

    /// Canonical NVIDIA RTX stride profile (`32 B` view, `32 B` sampler).
    #[inline]
    #[must_use]
    pub const fn nvidia_rtx() -> Self {
        Self {
            cbv_srv_uav_inc: 32,
            sampler_inc: 32,
            rtv_inc: 8,
            dsv_inc: 8,
        }
    }

    /// Canonical AMD RDNA / RADV stride profile (`32 B` view, `32 B` sampler).
    #[inline]
    #[must_use]
    pub const fn amd_radv() -> Self {
        Self {
            cbv_srv_uav_inc: 32,
            sampler_inc: 32,
            rtv_inc: 16,
            dsv_inc: 16,
        }
    }

    /// Canonical Intel Arc stride profile (`64 B` view, `32 B` sampler).
    #[inline]
    #[must_use]
    pub const fn intel_arc() -> Self {
        Self {
            cbv_srv_uav_inc: 64,
            sampler_inc: 32,
            rtv_inc: 32,
            dsv_inc: 32,
        }
    }

    /// Compact sampler driver profile (`32 B` view, `16 B` sampler).
    #[inline]
    #[must_use]
    pub const fn compact_sampler() -> Self {
        Self {
            cbv_srv_uav_inc: 32,
            sampler_inc: 16,
            rtv_inc: 8,
            dsv_inc: 8,
        }
    }

    /// Validates all 4 increments are non-zero, 4-byte aligned, and within bounds.
    pub const fn validate(&self) -> Result<(), &'static str> {
        if self.cbv_srv_uav_inc < 16
            || self.cbv_srv_uav_inc > MAX_DESCRIPTOR_INC
            || !self.cbv_srv_uav_inc.is_multiple_of(4)
        {
            return Err("invalid cbv_srv_uav_inc");
        }
        if self.sampler_inc < 8
            || self.sampler_inc > MAX_DESCRIPTOR_INC
            || !self.sampler_inc.is_multiple_of(4)
        {
            return Err("invalid sampler_inc");
        }
        if self.rtv_inc < 4 || self.rtv_inc > MAX_DESCRIPTOR_INC || !self.rtv_inc.is_multiple_of(4)
        {
            return Err("invalid rtv_inc");
        }
        if self.dsv_inc < 4 || self.dsv_inc > MAX_DESCRIPTOR_INC || !self.dsv_inc.is_multiple_of(4)
        {
            return Err("invalid dsv_inc");
        }
        Ok(())
    }

    /// Returns the host increment in bytes for `kind`.
    #[inline]
    #[must_use]
    pub const fn increment(&self, kind: NativeHeapKind) -> u32 {
        match kind {
            NativeHeapKind::CbvSrvUav => self.cbv_srv_uav_inc,
            NativeHeapKind::Sampler => self.sampler_inc,
            NativeHeapKind::Rtv => self.rtv_inc,
            NativeHeapKind::Dsv => self.dsv_inc,
        }
    }

    /// Computes `base_cpu + slot * inc(kind)` with overflow checking.
    #[inline]
    #[must_use]
    pub const fn cpu_handle_at(
        &self,
        base_cpu: usize,
        kind: NativeHeapKind,
        slot: u32,
    ) -> Option<usize> {
        let inc = self.increment(kind) as usize;
        let Some(offset) = (slot as usize).checked_mul(inc) else {
            return None;
        };
        base_cpu.checked_add(offset)
    }

    /// Computes `base_gpu + slot * inc(kind)` with overflow checking.
    #[inline]
    #[must_use]
    pub const fn gpu_handle_at(
        &self,
        base_gpu: u64,
        kind: NativeHeapKind,
        slot: u32,
    ) -> Option<u64> {
        let inc = self.increment(kind) as u64;
        let Some(offset) = (slot as u64).checked_mul(inc) else {
            return None;
        };
        base_gpu.checked_add(offset)
    }

    /// Computes total byte span `count * inc(kind)` with overflow checking.
    #[inline]
    #[must_use]
    pub const fn span_bytes(&self, kind: NativeHeapKind, count: u32) -> Option<u64> {
        (count as u64).checked_mul(self.increment(kind) as u64)
    }
}

/// Validates a single heap increment for `kind`.
#[inline]
const fn is_valid_host_inc(kind: NativeHeapKind, inc: u32) -> bool {
    let min = match kind {
        NativeHeapKind::CbvSrvUav => 16,
        NativeHeapKind::Sampler => 8,
        NativeHeapKind::Rtv | NativeHeapKind::Dsv => 4,
    };
    inc >= min && inc <= MAX_DESCRIPTOR_INC && inc.is_multiple_of(4)
}

/// Registration parameters for a shader-visible title/host descriptor heap pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeHeapDesc {
    /// Stable unique heap identifier (typically `&descriptor::Heap as *const Heap as usize`).
    pub heap_id: usize,
    pub kind: NativeHeapKind,
    /// Title descriptor heap base VA (`Heap::start`).
    pub title_base: u64,
    /// Title descriptor stride in bytes (`32 B` views, `16 B` samplers).
    pub title_stride: u32,
    /// Title descriptor slot count (`HeapDesc::count`).
    pub title_count: u32,
    /// Host shader-visible heap CPU start handle.
    pub host_cpu_start: usize,
    /// Host shader-visible heap GPU start handle.
    pub host_gpu_start: u64,
    /// Optional paired CPU-only (`FLAG_NONE`) shadow heap CPU start handle (`0` if none).
    pub shadow_cpu_start: usize,
    /// Exact device handle increment (`32 B` NV/AMD, `64 B` Intel Arc; `16 B`/`32 B` samplers).
    pub host_inc: u32,
    /// Number of title slots mirrored by the host heap (`HostHeap::count`).
    pub host_title_limit: u32,
    /// Total descriptor capacity of the host shader-visible heap (`PORTABLE_VIEWS` / `UNCAPPED_VIEWS` / `SAMPLERS`).
    pub host_total_slots: u32,
    /// Null slot index in the host view heap (`u32::MAX` for sampler heaps).
    pub null_slot: u32,
}

/// Resolved host handle and state for one title descriptor slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedSlot {
    pub heap_id: usize,
    pub kind: NativeHeapKind,
    pub slot: u32,
    pub cpu_ptr: usize,
    pub gpu_ptr: u64,
    pub shadow_cpu_ptr: usize,
    pub host_inc: u32,
    pub valid: bool,
    pub direct_copy_ok: bool,
    pub view_class: ViewClass,
}

/// Resolved host span for a contiguous title descriptor table `[first_slot .. first_slot + count)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContiguousTableSpan {
    pub heap_id: usize,
    pub kind: NativeHeapKind,
    pub first_slot: u32,
    pub count: u32,
    pub cpu_ptr: usize,
    pub gpu_ptr: u64,
    pub shadow_cpu_ptr: usize,
    pub host_inc: u32,
    pub all_valid: bool,
    pub all_direct_copy_ok: bool,
}

impl ContiguousTableSpan {
    /// Computes the host GPU descriptor handle for entry `offset` inside this span
    /// using the exact multi-vendor `host_inc` (`32 B` NV/AMD, `64 B` Intel Arc).
    #[inline]
    #[must_use]
    pub const fn gpu_ptr_at(&self, offset: u32) -> Option<u64> {
        if offset >= self.count {
            return None;
        }
        let Some(delta) = (offset as u64).checked_mul(self.host_inc as u64) else {
            return None;
        };
        self.gpu_ptr.checked_add(delta)
    }

    /// Computes the host CPU descriptor handle for entry `offset` inside this span
    /// using the exact multi-vendor `host_inc`.
    #[inline]
    #[must_use]
    pub const fn cpu_ptr_at(&self, offset: u32) -> Option<usize> {
        if offset >= self.count {
            return None;
        }
        let Some(delta) = (offset as usize).checked_mul(self.host_inc as usize) else {
            return None;
        };
        self.cpu_ptr.checked_add(delta)
    }
}

/// Per-heap lock-free native descriptor mapping with 1-bit-per-slot validity bitmap,
/// direct-copy eligibility bitmap, and 64-slot block-mutation epoch counters.
pub struct NativeHeapMapping {
    desc: NativeHeapDesc,
    title_end: u64,
    tracked_slots: u32,
    strict: bool,
    /// 1 bit per tracked title slot: `1` iff the host descriptor slot holds a valid,
    /// up-to-date host view matching the title record.
    validity_bits: Box<[AtomicU64]>,
    /// 1 bit per tracked title slot: `1` iff the slot's CPU shadow descriptor is
    /// self-contained and eligible for hardware `CopyDescriptorsSimple` (non-registry,
    /// non-RTAS, non-buffer, non-waiting).
    direct_copy_bits: Box<[AtomicU64]>,
    /// 1 bit per tracked title slot: `1` iff the slot currently tracks a buffer view
    /// (`BufSrv`, `Cbv`, buffer `Uav`) so `on_stage_changed` invalidates only buffer slots.
    buffer_view_bits: Box<[AtomicU64]>,
    /// Level-1 hierarchical summary: 1 bit per `buffer_view_bits` word (`64` words / bit).
    buffer_view_l1: Box<[AtomicU64]>,
    /// Level-2 hierarchical summary: 1 bit per `buffer_view_l1` word (4 words = 32 B for 1M slots;
    /// 8 words = 64 B for 2M AMD heaps). Lets empty `invalidate_all_buffer_views` return in ~2 ns
    /// with zero `LOCK` instructions instead of scanning 15,625+ words.
    buffer_view_l2: Box<[AtomicU64]>,
    /// Serializes concurrent slow-path `invalidate_all_buffer_views` sweeps so no caller
    /// observes `l2 == 0` while another sweep is still clearing `validity_bits`.
    invalidate_mu: Mutex<()>,
    /// `1` while a thread holds `invalidate_mu` and is mid-sweep (Dekker pair with `l2`).
    invalidate_in_flight: AtomicU32,
    /// Monotonic mutation epoch per 64-slot block (starts at `1`, incremented with `Release`
    /// on EVERY write, invalidation, free, unmake, or transient fill touching that block).
    block_epochs: Box<[AtomicU64]>,
    /// Packed `ViewClass` (low 4 bits) + buffer flag (bit 5) per tracked slot.
    slot_meta: Box<[AtomicU8]>,
    /// Strict invariant violation counter local to this heap mapping.
    strict_violations: AtomicU64,
}

impl NativeHeapMapping {
    /// Creates a new [`NativeHeapMapping`] after validating strides, capacities, and overflow bounds.
    pub fn new(desc: NativeHeapDesc, strict: bool) -> Option<Self> {
        if desc.title_stride == 0
            || !desc.title_stride.is_multiple_of(4)
            || !is_valid_host_inc(desc.kind, desc.host_inc)
        {
            super::report_strict_violation(
                strict,
                "native_desc::NativeHeapMapping::new",
                format!(
                    "invalid title_stride={} or host_inc={} for {:?}",
                    desc.title_stride, desc.host_inc, desc.kind
                ),
            );
            return None;
        }
        let title_bytes = u64::from(desc.title_stride).checked_mul(u64::from(desc.title_count))?;
        let title_end = desc.title_base.checked_add(title_bytes)?;
        let tracked_slots = desc.host_title_limit.min(desc.title_count);
        if tracked_slots > desc.host_total_slots {
            super::report_strict_violation(
                strict,
                "native_desc::NativeHeapMapping::new",
                format!(
                    "tracked_slots ({tracked_slots}) exceeds host_total_slots ({})",
                    desc.host_total_slots
                ),
            );
            return None;
        }
        // Verify host CPU/GPU spans cannot overflow `usize` / `u64` across full capacity.
        let host_span_u64 =
            u64::from(desc.host_total_slots).checked_mul(u64::from(desc.host_inc))?;
        let _ = desc.host_gpu_start.checked_add(host_span_u64)?;
        let host_span_usize =
            (desc.host_total_slots as usize).checked_mul(desc.host_inc as usize)?;
        let _ = desc.host_cpu_start.checked_add(host_span_usize)?;
        if desc.shadow_cpu_start != 0 {
            let shadow_span = (tracked_slots as usize).checked_mul(desc.host_inc as usize)?;
            let _ = desc.shadow_cpu_start.checked_add(shadow_span)?;
        }

        let word_count = (tracked_slots as usize).div_ceil(BLOCK_SLOTS as usize);
        let l1_count = word_count.div_ceil(BLOCK_SLOTS as usize);
        let l2_count = l1_count.div_ceil(BLOCK_SLOTS as usize);
        Some(Self {
            desc,
            title_end,
            tracked_slots,
            strict,
            validity_bits: (0..word_count).map(|_| AtomicU64::new(0)).collect(),
            direct_copy_bits: (0..word_count).map(|_| AtomicU64::new(0)).collect(),
            buffer_view_bits: (0..word_count).map(|_| AtomicU64::new(0)).collect(),
            buffer_view_l1: (0..l1_count).map(|_| AtomicU64::new(0)).collect(),
            buffer_view_l2: (0..l2_count).map(|_| AtomicU64::new(0)).collect(),
            invalidate_mu: Mutex::new(()),
            invalidate_in_flight: AtomicU32::new(0),
            block_epochs: (0..word_count).map(|_| AtomicU64::new(1)).collect(),
            slot_meta: (0..tracked_slots as usize)
                .map(|_| AtomicU8::new(0))
                .collect(),
            strict_violations: AtomicU64::new(0),
        })
    }

    #[inline]
    #[must_use]
    pub const fn desc(&self) -> &NativeHeapDesc {
        &self.desc
    }

    #[inline]
    #[must_use]
    pub const fn heap_id(&self) -> usize {
        self.desc.heap_id
    }

    #[inline]
    #[must_use]
    pub const fn kind(&self) -> NativeHeapKind {
        self.desc.kind
    }

    #[inline]
    #[must_use]
    pub const fn title_base(&self) -> u64 {
        self.desc.title_base
    }

    #[inline]
    #[must_use]
    pub const fn title_end(&self) -> u64 {
        self.title_end
    }

    #[inline]
    #[must_use]
    pub const fn title_stride(&self) -> u32 {
        self.desc.title_stride
    }

    #[inline]
    #[must_use]
    pub const fn host_inc(&self) -> u32 {
        self.desc.host_inc
    }

    #[inline]
    #[must_use]
    pub const fn host_cpu_start(&self) -> usize {
        self.desc.host_cpu_start
    }

    #[inline]
    #[must_use]
    pub const fn host_gpu_start(&self) -> u64 {
        self.desc.host_gpu_start
    }

    #[inline]
    #[must_use]
    pub const fn shadow_cpu_start(&self) -> usize {
        self.desc.shadow_cpu_start
    }

    #[inline]
    #[must_use]
    pub const fn tracked_slots(&self) -> u32 {
        self.tracked_slots
    }

    #[inline]
    #[must_use]
    pub const fn host_total_slots(&self) -> u32 {
        self.desc.host_total_slots
    }

    #[inline]
    #[must_use]
    pub const fn null_slot(&self) -> u32 {
        self.desc.null_slot
    }

    /// Exact count of currently valid slots computed on demand via lock-free bitmap
    /// `POPCNT` (~4 us once per 5-second telemetry line, zero hot-path global atomic RMWs).
    #[inline]
    #[must_use]
    pub fn valid_count(&self) -> u64 {
        self.validity_bits
            .iter()
            .map(|w| u64::from(w.load(Ordering::Relaxed).count_ones()))
            .sum()
    }

    /// Monotonic whole-heap mutation counter derived on demand from per-block epochs
    /// (starts at `1`, zero hot-path cross-core global cache-line contention).
    #[inline]
    #[must_use]
    pub fn heap_epoch(&self) -> u64 {
        let base = (self.block_epochs.len() as u64).saturating_sub(1);
        let sum: u64 = self
            .block_epochs
            .iter()
            .fold(0u64, |acc, e| acc.wrapping_add(e.load(Ordering::Acquire)));
        sum.wrapping_sub(base)
    }

    #[inline]
    #[must_use]
    pub fn block_count(&self) -> usize {
        self.block_epochs.len()
    }

    #[inline]
    #[must_use]
    pub fn block_epoch(&self, block_idx: usize) -> Option<u64> {
        self.block_epochs
            .get(block_idx)
            .map(|e| e.load(Ordering::Acquire))
    }

    #[inline]
    #[must_use]
    pub fn strict_violations(&self) -> u64 {
        self.strict_violations.load(Ordering::Relaxed)
    }

    fn report_violation(&self, seam: &'static str, detail: String) {
        self.strict_violations.fetch_add(1, Ordering::Relaxed);
        super::report_strict_violation(self.strict, seam, detail);
    }

    /// Computes host CPU handle for `host_slot` (`0 .. host_total_slots`) using `host_inc`.
    #[inline]
    #[must_use]
    pub fn host_cpu_ptr(&self, host_slot: u32) -> Option<usize> {
        if host_slot >= self.desc.host_total_slots {
            return None;
        }
        let offset = (host_slot as usize).checked_mul(self.desc.host_inc as usize)?;
        self.desc.host_cpu_start.checked_add(offset)
    }

    /// Computes host GPU handle for `host_slot` (`0 .. host_total_slots`) using `host_inc`.
    #[inline]
    #[must_use]
    pub fn host_gpu_ptr(&self, host_slot: u32) -> Option<u64> {
        if host_slot >= self.desc.host_total_slots {
            return None;
        }
        let offset = u64::from(host_slot).checked_mul(u64::from(self.desc.host_inc))?;
        self.desc.host_gpu_start.checked_add(offset)
    }

    /// Computes CPU-only shadow heap handle for `title_slot` (`0 .. tracked_slots`) using `host_inc`.
    #[inline]
    #[must_use]
    pub fn shadow_cpu_ptr(&self, title_slot: u32) -> Option<usize> {
        if self.desc.shadow_cpu_start == 0 || title_slot >= self.tracked_slots {
            return None;
        }
        let offset = (title_slot as usize).checked_mul(self.desc.host_inc as usize)?;
        self.desc.shadow_cpu_start.checked_add(offset)
    }

    /// Marks `slot` valid with `class`, `direct_copy_ok`, and `is_buffer`, bumping its
    /// 64-slot block epoch (`Release`).
    pub fn mark_valid(&self, slot: u32, class: ViewClass, direct_copy_ok: bool, is_buffer: bool) {
        if slot >= self.tracked_slots {
            // Note: on capped `PORTABLE_VIEWS` heaps, slots in `[host_title_limit..title_count)`
            // are legitimately ignored without panicking; only slots >= `title_count` violate bounds.
            if slot >= self.desc.title_count {
                self.report_violation(
                    "native_desc::mark_valid",
                    format!(
                        "slot {slot} out of title heap bounds (title_count={}, tracked={})",
                        self.desc.title_count, self.tracked_slots
                    ),
                );
            }
            return;
        }
        let word = (slot >> 6) as usize;
        let bit = 1u64 << (slot & 63);
        let meta = (class as u8 & META_CLASS_MASK) | if is_buffer { META_FLAG_BUFFER } else { 0 };
        self.slot_meta[slot as usize].store(meta, Ordering::Relaxed);

        if is_buffer {
            // Unconditional `fetch_or` preserves the linearizable `bits -> l1 -> l2`
            // Dekker invariant against concurrent `invalidate_all_buffer_views` sweeps.
            self.buffer_view_bits[word].fetch_or(bit, Ordering::Release);
            let l1_idx = word >> 6;
            let l1_bit = 1u64 << (word & 63);
            self.buffer_view_l1[l1_idx].fetch_or(l1_bit, Ordering::Release);
            let l2_idx = l1_idx >> 6;
            let l2_bit = 1u64 << (l1_idx & 63);
            self.buffer_view_l2[l2_idx].fetch_or(l2_bit, Ordering::Release);
        } else if (self.buffer_view_bits[word].load(Ordering::Acquire) & bit) != 0 {
            self.buffer_view_bits[word].fetch_and(!bit, Ordering::Release);
        }

        let effective_direct = direct_copy_ok && !is_buffer && self.desc.shadow_cpu_start != 0;
        let cur_direct = self.direct_copy_bits[word].load(Ordering::Acquire);
        if effective_direct {
            if (cur_direct & bit) == 0 {
                self.direct_copy_bits[word].fetch_or(bit, Ordering::Release);
            }
        } else if (cur_direct & bit) != 0 {
            self.direct_copy_bits[word].fetch_and(!bit, Ordering::Release);
        }

        // Unconditional `AcqRel` publishes `slot_meta` even when updating an already-valid slot.
        self.validity_bits[word].fetch_or(bit, Ordering::AcqRel);
        // A sweep may have consumed the leaf between publishing the summary
        // and publishing validity. Its unconditional validity RMW either
        // follows ours (clearing it) or precedes ours (Acquire observes the
        // consumed leaf). Never leave a valid buffer unreachable by a sweep.
        if is_buffer && self.buffer_view_bits[word].load(Ordering::Acquire) & bit == 0 {
            self.validity_bits[word].fetch_and(!bit, Ordering::AcqRel);
        }
        self.block_epochs[word].fetch_add(1, Ordering::Release);
    }

    /// Re-publishes validity for an unchanged materialized slot (`before == key`) without
    /// spuriously bumping the block epoch if already valid; bumps epoch if transitioning `0 -> 1`.
    pub fn ensure_valid(&self, slot: u32, class: ViewClass, direct_copy_ok: bool, is_buffer: bool) {
        if slot >= self.tracked_slots {
            return;
        }
        let word = (slot >> 6) as usize;
        let bit = 1u64 << (slot & 63);
        if (self.validity_bits[word].load(Ordering::Acquire) & bit) != 0 {
            return;
        }
        self.mark_valid(slot, class, direct_copy_ok, is_buffer);
    }

    /// Atomically clears `slot`'s validity & direct-copy bits (`Release`) and ALWAYS
    /// bumps its 64-slot block mutation epoch so stale descriptors or cached tables can
    /// never reuse outdated data.
    pub fn invalidate_slot(&self, slot: u32) {
        if slot >= self.tracked_slots {
            if slot >= self.desc.title_count {
                self.report_violation(
                    "native_desc::invalidate_slot",
                    format!(
                        "slot {slot} out of title heap bounds (title_count={}, tracked={})",
                        self.desc.title_count, self.tracked_slots
                    ),
                );
            }
            return;
        }
        let word = (slot >> 6) as usize;
        let bit = 1u64 << (slot & 63);
        if (self.direct_copy_bits[word].load(Ordering::Acquire) & bit) != 0 {
            self.direct_copy_bits[word].fetch_and(!bit, Ordering::Release);
        }
        let buffer = self.buffer_view_bits[word].load(Ordering::Acquire) & bit != 0;
        if buffer {
            self.buffer_view_bits[word].fetch_and(!bit, Ordering::Release);
        }
        if buffer || self.validity_bits[word].load(Ordering::Acquire) & bit != 0 {
            self.validity_bits[word].fetch_and(!bit, Ordering::AcqRel);
        }
        // `slot_meta` is intentionally NOT zeroed here: readers (`view_class`,
        // `resolve_slot`) gate on `validity_bits` (`Acquire`), and `mark_valid`
        // stores `slot_meta` before publishing `validity_bits` (`AcqRel`). Leaving
        // `slot_meta` untouched prevents racing against a concurrent `mark_valid`.
        self.block_epochs[word].fetch_add(1, Ordering::Release);
    }

    /// Atomically clears validity & direct-copy bits across `[first_slot .. first_slot + count)`
    /// in word-aligned steps (`O(count / 64)`) and ALWAYS bumps every touched 64-slot block's
    /// mutation epoch.
    pub fn invalidate_range(&self, first_slot: u32, count: u32) {
        self.clear_range(first_slot, count, false);
    }

    /// Only after the title seqlock invalidations, with every destination
    /// stripe held. No host publisher can race the validity check here.
    pub(crate) fn invalidate_remade_range(&self, first_slot: u32, count: u32) {
        self.clear_range(first_slot, count, true);
    }

    fn clear_range(&self, first_slot: u32, count: u32, remade_only: bool) {
        if count == 0 || first_slot >= self.tracked_slots {
            return;
        }
        let end = first_slot.saturating_add(count).min(self.tracked_slots);
        let mut cur = first_slot;
        while cur < end {
            let word = (cur >> 6) as usize;
            let bit_lo = cur & 63;
            let take = (BLOCK_SLOTS - bit_lo).min(end - cur);
            let mask = word_mask(bit_lo, take);
            if remade_only && self.validity_bits[word].load(Ordering::Acquire) & mask == 0 {
                cur += take;
                continue;
            }
            if (self.direct_copy_bits[word].load(Ordering::Acquire) & mask) != 0 {
                self.direct_copy_bits[word].fetch_and(!mask, Ordering::Release);
            }
            let buffer = self.buffer_view_bits[word].load(Ordering::Acquire) & mask != 0;
            if buffer {
                self.buffer_view_bits[word].fetch_and(!mask, Ordering::Release);
            }
            if buffer || self.validity_bits[word].load(Ordering::Acquire) & mask != 0 {
                self.validity_bits[word].fetch_and(!mask, Ordering::AcqRel);
            }
            self.block_epochs[word].fetch_add(1, Ordering::Release);
            cur += take;
        }
    }

    /// Invalidates every slot currently holding a buffer-backed view (`BufSrv`, `Cbv`,
    /// buffer `Uav`) in `O(active_buffer_words)` via a 2-level hierarchical bitmap
    /// (`l2 -> l1 -> buffer_view_bits`), avoiding `O(heap_slots / 64)` `LOCK XCHG` scans
    /// on every `descriptor::stage::changed` notification.
    pub fn invalidate_all_buffer_views(&self) {
        if self.desc.kind != NativeHeapKind::CbvSrvUav {
            return;
        }
        // Fast path: 4–8 plain `MOV` loads (32–64 B, zero `LOCK` ops) when no buffer views
        // are active and no concurrent sweep is mid-clear.
        if self
            .buffer_view_l2
            .iter()
            .all(|w| w.load(Ordering::SeqCst) == 0)
            && self.invalidate_in_flight.load(Ordering::Acquire) == 0
        {
            return;
        }
        let _guard = self.invalidate_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.invalidate_in_flight.store(1, Ordering::SeqCst);
        for l2_idx in 0..self.buffer_view_l2.len() {
            if self.buffer_view_l2[l2_idx].load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut l2_mask = self.buffer_view_l2[l2_idx].swap(0, Ordering::SeqCst);
            while l2_mask != 0 {
                let l1_off = l2_mask.trailing_zeros() as usize;
                l2_mask &= l2_mask - 1;
                let l1_idx = (l2_idx << 6) + l1_off;
                if l1_idx >= self.buffer_view_l1.len() {
                    break;
                }
                if self.buffer_view_l1[l1_idx].load(Ordering::Acquire) == 0 {
                    continue;
                }
                let mut l1_mask = self.buffer_view_l1[l1_idx].swap(0, Ordering::AcqRel);
                while l1_mask != 0 {
                    let w_off = l1_mask.trailing_zeros() as usize;
                    l1_mask &= l1_mask - 1;
                    let word = (l1_idx << 6) + w_off;
                    if word >= self.buffer_view_bits.len() {
                        break;
                    }
                    if self.buffer_view_bits[word].load(Ordering::Acquire) == 0 {
                        continue;
                    }
                    let buf_mask = self.buffer_view_bits[word].swap(0, Ordering::AcqRel);
                    if buf_mask == 0 {
                        continue;
                    }
                    if (self.direct_copy_bits[word].load(Ordering::Relaxed) & buf_mask) != 0 {
                        self.direct_copy_bits[word].fetch_and(!buf_mask, Ordering::Release);
                    }
                    // Pair with mark_valid even when the publisher has not
                    // reached its validity RMW yet.
                    self.validity_bits[word].fetch_and(!buf_mask, Ordering::AcqRel);
                    self.block_epochs[word].fetch_add(1, Ordering::Release);
                }
            }
        }
        self.invalidate_in_flight.store(0, Ordering::Release);
    }

    /// Returns `true` iff `slot` is valid in the lock-free bitmap (`Acquire`).
    #[inline]
    #[must_use]
    pub fn is_slot_valid(&self, slot: u32) -> bool {
        if slot >= self.tracked_slots {
            return false;
        }
        let word = (slot >> 6) as usize;
        let bit = 1u64 << (slot & 63);
        (self.validity_bits[word].load(Ordering::Acquire) & bit) != 0
    }

    /// Returns `true` iff `slot` is both valid AND direct-copy eligible (`Acquire`).
    #[inline]
    #[must_use]
    pub fn is_slot_direct_copyable(&self, slot: u32) -> bool {
        if slot >= self.tracked_slots {
            return false;
        }
        let word = (slot >> 6) as usize;
        let bit = 1u64 << (slot & 63);
        let valid = self.validity_bits[word].load(Ordering::Acquire);
        let direct = self.direct_copy_bits[word].load(Ordering::Acquire);
        ((valid & direct) & bit) != 0
    }

    /// Returns the recorded [`ViewClass`] of `slot` (`ViewClass::Unset` if invalid/OOB).
    #[inline]
    #[must_use]
    pub fn view_class(&self, slot: u32) -> ViewClass {
        if !self.is_slot_valid(slot) {
            return ViewClass::Unset;
        }
        ViewClass::from_u8(self.slot_meta[slot as usize].load(Ordering::Acquire))
    }

    /// Returns `true` iff every slot in `[first_slot .. first_slot + count)` is marked valid,
    /// checked in `O(count / 64)` word-aligned atomic `Acquire` loads.
    #[inline]
    #[must_use]
    pub fn is_range_valid(&self, first_slot: u32, count: u32) -> bool {
        all_bits_set(&self.validity_bits, self.tracked_slots, first_slot, count)
    }

    /// Returns `true` iff every slot in `[first_slot .. first_slot + count)` is both valid AND
    /// eligible for hardware `CopyDescriptorsSimple`, checked in `O(count / 64)` atomic loads.
    #[inline]
    #[must_use]
    pub fn is_range_direct_copyable(&self, first_slot: u32, count: u32) -> bool {
        if count == 0 || self.desc.shadow_cpu_start == 0 {
            return false;
        }
        let Some(end) = first_slot.checked_add(count) else {
            return false;
        };
        if end > self.tracked_slots {
            return false;
        }
        let mut cur = first_slot;
        while cur < end {
            let w = (cur >> 6) as usize;
            let bit_lo = cur & 63;
            let take = (BLOCK_SLOTS - bit_lo).min(end - cur);
            let mask = word_mask(bit_lo, take);
            let both = self.validity_bits[w].load(Ordering::Acquire)
                & self.direct_copy_bits[w].load(Ordering::Acquire);
            if (both & mask) != mask {
                return false;
            }
            cur += take;
        }
        true
    }

    /// Returns the `valid & direct_copy` 64-bit word at `block_idx` (`Acquire`).
    #[inline]
    #[must_use]
    pub(crate) fn direct_copy_word(&self, block_idx: usize) -> u64 {
        let Some(v) = self.validity_bits.get(block_idx) else {
            return 0;
        };
        let Some(d) = self.direct_copy_bits.get(block_idx) else {
            return 0;
        };
        v.load(Ordering::Acquire) & d.load(Ordering::Acquire)
    }

    /// Translates `title_va` inside this heap to its slot index, checking exact `title_stride`
    /// alignment (triggering strict violation on misalignment).
    #[inline]
    pub fn slot_index_for_va(&self, title_va: u64) -> Option<u32> {
        if title_va < self.desc.title_base || title_va >= self.title_end {
            return None;
        }
        let delta = title_va - self.desc.title_base;
        let stride = u64::from(self.desc.title_stride);
        if !delta.is_multiple_of(stride) {
            self.report_violation(
                "native_desc::resolve_slot",
                format!(
                    "misaligned title VA {title_va:#x} in heap {:?} (base={:#x}, title_stride={stride})",
                    self.desc.kind, self.desc.title_base
                ),
            );
            return None;
        }
        u32::try_from(delta / stride).ok()
    }

    /// O(1) slot resolution strictly parameterized by `host_inc` (`32 B` NV/AMD, `64 B` Intel Arc).
    pub fn resolve_slot(&self, title_va: u64) -> Option<ResolvedSlot> {
        let slot = self.slot_index_for_va(title_va)?;
        if slot >= self.tracked_slots {
            return None;
        }
        let cpu_ptr = self.host_cpu_ptr(slot)?;
        let gpu_ptr = self.host_gpu_ptr(slot)?;
        let shadow_cpu_ptr = self.shadow_cpu_ptr(slot).unwrap_or(0);
        let word = (slot >> 6) as usize;
        let bit = 1u64 << (slot & 63);
        let valid = (self.validity_bits[word].load(Ordering::Acquire) & bit) != 0;
        let direct_copy_ok =
            valid && (self.direct_copy_bits[word].load(Ordering::Acquire) & bit) != 0;
        let view_class = if valid {
            ViewClass::from_u8(self.slot_meta[slot as usize].load(Ordering::Acquire))
        } else {
            ViewClass::Unset
        };
        Some(ResolvedSlot {
            heap_id: self.desc.heap_id,
            kind: self.desc.kind,
            slot,
            cpu_ptr,
            gpu_ptr,
            shadow_cpu_ptr,
            host_inc: self.desc.host_inc,
            valid,
            direct_copy_ok,
            view_class,
        })
    }

    /// O(1) contiguous descriptor table resolution strictly parameterized by `host_inc`.
    pub fn resolve_contiguous_table(
        &self,
        title_table_va: u64,
        count: u32,
    ) -> Option<ContiguousTableSpan> {
        if count == 0 {
            return None;
        }
        let first_slot = self.slot_index_for_va(title_table_va)?;
        let Some(end) = first_slot.checked_add(count) else {
            self.report_violation(
                "native_desc::resolve_contiguous_table",
                format!("slot count overflow: first_slot={first_slot}, count={count}"),
            );
            return None;
        };
        if end > self.tracked_slots {
            if end > self.desc.title_count {
                self.report_violation(
                    "native_desc::resolve_contiguous_table",
                    format!(
                        "table span [{first_slot}..{end}) exceeds title_count={}",
                        self.desc.title_count
                    ),
                );
            }
            return None;
        }
        let cpu_ptr = self.host_cpu_ptr(first_slot)?;
        let gpu_ptr = self.host_gpu_ptr(first_slot)?;
        let shadow_cpu_ptr = self.shadow_cpu_ptr(first_slot).unwrap_or(0);
        let all_valid = self.is_range_valid(first_slot, count);
        let all_direct_copy_ok = all_valid && self.is_range_direct_copyable(first_slot, count);
        Some(ContiguousTableSpan {
            heap_id: self.desc.heap_id,
            kind: self.desc.kind,
            first_slot,
            count,
            cpu_ptr,
            gpu_ptr,
            shadow_cpu_ptr,
            host_inc: self.desc.host_inc,
            all_valid,
            all_direct_copy_ok,
        })
    }
}

/// Process-wide (or test-isolated) registry of active shader-visible [`NativeHeapMapping`]s
/// with a zero-lock `[min_va, max_va)` fast-rejection envelope for non-heap addresses.
pub struct NativeHeapMap {
    strict: bool,
    heaps: RwLock<Vec<Arc<NativeHeapMapping>>>,
    heap_count: AtomicUsize,
    min_va: AtomicU64,
    max_va: AtomicU64,
    strict_violations: AtomicU64,
}

impl NativeHeapMap {
    #[must_use]
    pub fn new(strict: bool) -> Self {
        Self {
            strict,
            heaps: RwLock::new(Vec::new()),
            heap_count: AtomicUsize::new(0),
            min_va: AtomicU64::new(u64::MAX),
            max_va: AtomicU64::new(0),
            strict_violations: AtomicU64::new(0),
        }
    }

    fn update_envelope_locked(&self, list: &[Arc<NativeHeapMapping>]) {
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for h in list {
            lo = lo.min(h.title_base());
            hi = hi.max(h.title_end());
        }
        self.min_va.store(lo, Ordering::Release);
        self.max_va.store(hi, Ordering::Release);
        self.heap_count.store(list.len(), Ordering::Release);
    }

    /// Registers a shader-visible heap mapping (replacing any stale mapping with the same `heap_id`).
    pub fn register_heap(&self, desc: NativeHeapDesc) -> Option<Arc<NativeHeapMapping>> {
        let mapping = Arc::new(NativeHeapMapping::new(desc, self.strict)?);
        let mut list = self.heaps.write().unwrap_or_else(|e| e.into_inner());
        list.retain(|existing| existing.heap_id() != desc.heap_id);
        list.push(Arc::clone(&mapping));
        self.update_envelope_locked(&list);
        Some(mapping)
    }

    /// Unregisters the heap with `heap_id`, returning `true` if found.
    pub fn unregister_heap(&self, heap_id: usize) -> bool {
        let mut list = self.heaps.write().unwrap_or_else(|e| e.into_inner());
        let before = list.len();
        list.retain(|existing| existing.heap_id() != heap_id);
        let removed = list.len() != before;
        if removed {
            self.update_envelope_locked(&list);
        }
        removed
    }

    /// Looks up a registered mapping by `heap_id`.
    #[must_use]
    pub fn get_by_id(&self, heap_id: usize) -> Option<Arc<NativeHeapMapping>> {
        if self.heap_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let list = self.heaps.read().unwrap_or_else(|e| e.into_inner());
        list.iter().find(|h| h.heap_id() == heap_id).cloned()
    }

    /// Finds the mapping containing `title_va` (zero locks when empty or outside `[min_va, max_va)`).
    #[must_use]
    pub fn find_by_va(&self, title_va: u64) -> Option<Arc<NativeHeapMapping>> {
        if self.heap_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let lo = self.min_va.load(Ordering::Acquire);
        let hi = self.max_va.load(Ordering::Acquire);
        if title_va < lo || title_va >= hi {
            return None;
        }
        let list = self.heaps.read().unwrap_or_else(|e| e.into_inner());
        list.iter()
            .find(|h| title_va >= h.title_base() && title_va < h.title_end())
            .cloned()
    }

    /// O(1) slot resolution by title VA across all registered heaps.
    #[must_use]
    pub fn resolve_slot(&self, title_va: u64) -> Option<ResolvedSlot> {
        let mapping = self.find_by_va(title_va)?;
        mapping.resolve_slot(title_va)
    }

    /// O(1) contiguous table resolution by title VA and slot count across all registered heaps.
    #[must_use]
    pub fn resolve_contiguous_table(
        &self,
        title_table_va: u64,
        count: u32,
    ) -> Option<ContiguousTableSpan> {
        let mapping = self.find_by_va(title_table_va)?;
        mapping.resolve_contiguous_table(title_table_va, count)
    }

    /// Invalidates the slot at `title_va` if it resides in any registered shader-visible heap.
    pub fn invalidate_va(&self, title_va: u64) -> bool {
        let Some(mapping) = self.find_by_va(title_va) else {
            return false;
        };
        if let Some(slot) = mapping.slot_index_for_va(title_va) {
            mapping.invalidate_slot(slot);
            return true;
        }
        false
    }

    /// Invalidates `count` contiguous slots starting at `title_va`.
    pub fn invalidate_range_va(&self, title_va: u64, count: u32) -> bool {
        if count == 0 {
            return false;
        }
        let Some(mapping) = self.find_by_va(title_va) else {
            return false;
        };
        if let Some(first_slot) = mapping.slot_index_for_va(title_va) {
            mapping.invalidate_range(first_slot, count);
            return true;
        }
        false
    }

    /// Broadcasts buffer-view invalidation to every registered `CBV_SRV_UAV` heap.
    pub fn invalidate_buffer_views(&self) {
        if self.heap_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let list = self.heaps.read().unwrap_or_else(|e| e.into_inner());
        for mapping in list.iter() {
            mapping.invalidate_all_buffer_views();
        }
    }

    /// Returns `(heap_count, total_valid_slots, strict_violations)` for telemetry.
    #[must_use]
    pub fn summary(&self) -> (usize, u64, u64) {
        let list = self.heaps.read().unwrap_or_else(|e| e.into_inner());
        let valid: u64 = list.iter().map(|h| h.valid_count()).sum();
        let viol: u64 = list
            .iter()
            .map(|h| h.strict_violations())
            .sum::<u64>()
            .saturating_add(self.strict_violations.load(Ordering::Relaxed));
        (list.len(), valid, viol)
    }
}

/// Builds a 64-bit bitmask covering `take` bits starting at `bit_lo` (`1 <= take <= 64`).
#[inline]
pub(crate) const fn word_mask(bit_lo: u32, take: u32) -> u64 {
    if take >= 64 {
        u64::MAX
    } else {
        ((1u64 << take) - 1) << bit_lo
    }
}

/// Word-aligned atomic `Acquire` check that all bits in `[first .. first + count)` are `1`.
#[inline]
fn all_bits_set(bits: &[AtomicU64], limit: u32, first: u32, count: u32) -> bool {
    if count == 0 {
        return false;
    }
    let Some(end) = first.checked_add(count) else {
        return false;
    };
    if end > limit {
        return false;
    }
    let mut cur = first;
    while cur < end {
        let w = (cur >> 6) as usize;
        let bit_lo = cur & 63;
        let take = (BLOCK_SLOTS - bit_lo).min(end - cur);
        let mask = word_mask(bit_lo, take);
        if (bits[w].load(Ordering::Acquire) & mask) != mask {
            return false;
        }
        cur += take;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::host::{PORTABLE_VIEWS, UNCAPPED_VIEWS, title_end};

    fn make_desc(
        heap_id: usize,
        kind: NativeHeapKind,
        title_base: u64,
        title_count: u32,
        host_inc: u32,
        host_title_limit: u32,
        host_total_slots: u32,
    ) -> NativeHeapDesc {
        NativeHeapDesc {
            heap_id,
            kind,
            title_base,
            title_stride: kind.title_stride(),
            title_count,
            host_cpu_start: 0x0001_0000_0000,
            host_gpu_start: 0x0008_0000_0000,
            shadow_cpu_start: 0x0002_0000_0000,
            host_inc,
            host_title_limit,
            host_total_slots,
            null_slot: if kind == NativeHeapKind::Sampler {
                u32::MAX
            } else {
                host_title_limit
            },
        }
    }

    #[test]
    fn multi_vendor_stride_matrix_nvidia_amd_intel_arc_and_compact_samplers() {
        // 1. NVIDIA RTX: 32B views, 32B samplers, 1,000,000 view slots (PORTABLE_VIEWS).
        let nv = DescriptorStrideProfile::nvidia_rtx();
        assert!(nv.validate().is_ok());
        assert_eq!(nv.increment(NativeHeapKind::CbvSrvUav), 32);
        assert_eq!(nv.increment(NativeHeapKind::Sampler), 32);
        assert_eq!(
            nv.span_bytes(NativeHeapKind::CbvSrvUav, PORTABLE_VIEWS),
            Some(32_000_000)
        );
        let nv_limit = title_end(PORTABLE_VIEWS);
        let nv_map = NativeHeapMapping::new(
            make_desc(
                1,
                NativeHeapKind::CbvSrvUav,
                0x10_0000_0000,
                PORTABLE_VIEWS,
                nv.cbv_srv_uav_inc,
                nv_limit,
                PORTABLE_VIEWS,
            ),
            true,
        )
        .expect("NVIDIA mapping");
        let slot_k = 123_456u32;
        let title_va = 0x10_0000_0000 + u64::from(slot_k) * 32;
        let resolved_nv = nv_map.resolve_slot(title_va).expect("NV slot resolves");
        assert_eq!(resolved_nv.slot, slot_k);
        assert_eq!(resolved_nv.host_inc, 32);
        assert_eq!(
            resolved_nv.gpu_ptr,
            0x0008_0000_0000 + u64::from(slot_k) * 32
        );
        assert_eq!(
            resolved_nv.cpu_ptr,
            0x0001_0000_0000 + (slot_k as usize) * 32
        );

        // 2. AMD / RADV: 32B views, 32B samplers, 2,097,152 view slots (UNCAPPED_VIEWS).
        let amd = DescriptorStrideProfile::amd_radv();
        assert!(amd.validate().is_ok());
        assert_eq!(
            amd.span_bytes(NativeHeapKind::CbvSrvUav, UNCAPPED_VIEWS),
            Some(67_108_864)
        );
        let amd_limit = title_end(UNCAPPED_VIEWS);
        let amd_map = NativeHeapMapping::new(
            make_desc(
                2,
                NativeHeapKind::CbvSrvUav,
                0x20_0000_0000,
                UNCAPPED_VIEWS,
                amd.cbv_srv_uav_inc,
                amd_limit,
                UNCAPPED_VIEWS,
            ),
            true,
        )
        .expect("AMD 2M mapping");
        let high_slot = 1_500_000u32;
        let amd_va = 0x20_0000_0000 + u64::from(high_slot) * 32;
        let resolved_amd = amd_map.resolve_slot(amd_va).expect("AMD 2M slot resolves");
        assert_eq!(resolved_amd.slot, high_slot);
        assert_eq!(resolved_amd.host_inc, 32);
        assert_eq!(
            resolved_amd.gpu_ptr,
            0x0008_0000_0000 + u64::from(high_slot) * 32
        );

        // 3. Intel Arc: 64B views, 32B samplers, 1,000,000 view slots.
        // Title VA steps by 32B, while host CPU/GPU handles step by 64B!
        let arc = DescriptorStrideProfile::intel_arc();
        assert!(arc.validate().is_ok());
        assert_eq!(arc.increment(NativeHeapKind::CbvSrvUav), 64);
        assert_eq!(
            arc.span_bytes(NativeHeapKind::CbvSrvUav, PORTABLE_VIEWS),
            Some(64_000_000)
        );
        assert_eq!(
            arc.span_bytes(NativeHeapKind::CbvSrvUav, UNCAPPED_VIEWS),
            Some(134_217_728)
        );
        let arc_map = NativeHeapMapping::new(
            make_desc(
                3,
                NativeHeapKind::CbvSrvUav,
                0x30_0000_0000,
                PORTABLE_VIEWS,
                arc.cbv_srv_uav_inc,
                nv_limit,
                PORTABLE_VIEWS,
            ),
            true,
        )
        .expect("Intel Arc 64B mapping");
        let k = 42_017u32;
        let arc_title_va = 0x30_0000_0000 + u64::from(k) * 32;
        let resolved_arc = arc_map
            .resolve_slot(arc_title_va)
            .expect("Arc slot resolves");
        assert_eq!(resolved_arc.slot, k);
        assert_eq!(resolved_arc.host_inc, 64);
        assert_eq!(
            resolved_arc.gpu_ptr,
            0x0008_0000_0000 + u64::from(k) * 64,
            "Intel Arc must multiply host GPU handle by 64B while reading 32B title VA"
        );
        assert_eq!(
            resolved_arc.cpu_ptr,
            0x0001_0000_0000 + (k as usize) * 64,
            "Intel Arc must multiply host CPU handle by 64B"
        );
        assert_eq!(
            resolved_arc.shadow_cpu_ptr,
            0x0002_0000_0000 + (k as usize) * 64,
            "Intel Arc shadow heap must also step by 64B"
        );
        let span_arc = arc_map
            .resolve_contiguous_table(arc_title_va, 16)
            .expect("Arc contiguous table");
        assert_eq!(span_arc.first_slot, k);
        assert_eq!(span_arc.host_inc, 64);
        assert_eq!(
            span_arc.gpu_ptr_at(0),
            Some(0x0008_0000_0000 + u64::from(k) * 64)
        );
        assert_eq!(
            span_arc.gpu_ptr_at(7),
            Some(0x0008_0000_0000 + u64::from(k + 7) * 64)
        );
        assert_eq!(span_arc.gpu_ptr_at(16), None);

        // 4. Compact 16B sampler vs 32B sampler.
        let compact = DescriptorStrideProfile::compact_sampler();
        assert!(compact.validate().is_ok());
        let samp16 = NativeHeapMapping::new(
            make_desc(
                4,
                NativeHeapKind::Sampler,
                0x40_0000_0000,
                2048,
                16,
                2048,
                2048,
            ),
            true,
        )
        .expect("16B sampler");
        let samp32 = NativeHeapMapping::new(
            make_desc(
                5,
                NativeHeapKind::Sampler,
                0x41_0000_0000,
                2048,
                32,
                2048,
                2048,
            ),
            true,
        )
        .expect("32B sampler");
        let s16 = samp16.resolve_slot(0x40_0000_0000 + 19 * 16).unwrap();
        let s32 = samp32.resolve_slot(0x41_0000_0000 + 19 * 16).unwrap();
        assert_eq!(s16.slot, 19);
        assert_eq!(s32.slot, 19);
        assert_eq!(s16.gpu_ptr, 0x0008_0000_0000 + 19 * 16);
        assert_eq!(s32.gpu_ptr, 0x0008_0000_0000 + 19 * 32);

        // Overflow checks on extreme base addresses.
        assert_eq!(
            arc.gpu_handle_at(u64::MAX - 32, NativeHeapKind::CbvSrvUav, 1),
            None
        );
        assert_eq!(
            arc.cpu_handle_at(usize::MAX - 32, NativeHeapKind::CbvSrvUav, 1),
            None
        );
        assert!(DescriptorStrideProfile::new(0, 32, 8, 8).is_none());
        assert!(DescriptorStrideProfile::new(33, 32, 8, 8).is_none());
        assert!(DescriptorStrideProfile::new(32, 0, 8, 8).is_none());
    }

    #[test]
    fn validity_bitmap_and_block_epoch_invalidation_across_word_boundaries() {
        let map = NativeHeapMapping::new(
            make_desc(
                10,
                NativeHeapKind::CbvSrvUav,
                0x50_0000_0000,
                512,
                32,
                512,
                1024,
            ),
            true,
        )
        .expect("test mapping");

        // Mark multi-word span [60..200) (spans blocks 0, 1, 2, 3 — 140 slots).
        for s in 60..200u32 {
            map.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        assert_eq!(map.valid_count(), 140);
        assert!(map.is_range_valid(60, 140));
        assert!(map.is_range_direct_copyable(60, 140));
        assert!(map.is_range_valid(64, 64), "exact 64-bit word boundary");
        assert!(map.is_range_valid(63, 2), "cross-word 2-slot span");
        assert!(!map.is_range_valid(59, 141));
        assert!(!map.is_range_valid(60, 141));
        assert!(!map.is_range_valid(60, 0));
        assert_eq!(map.view_class(127), ViewClass::TexSrv);
        assert_eq!(map.view_class(59), ViewClass::Unset);

        let ep0 = map.block_epoch(0).unwrap();
        let ep1 = map.block_epoch(1).unwrap();
        let ep2 = map.block_epoch(2).unwrap();
        let ep3 = map.block_epoch(3).unwrap();

        // Invalidate a single slot in block 1 (slot 100): ONLY block 1 epoch bumps.
        map.invalidate_slot(100);
        assert_eq!(map.valid_count(), 139);
        assert!(!map.is_slot_valid(100));
        assert!(!map.is_range_valid(60, 140));
        assert!(map.is_range_valid(60, 40));
        assert!(map.is_range_valid(101, 99));
        assert_eq!(map.block_epoch(0).unwrap(), ep0);
        assert!(map.block_epoch(1).unwrap() > ep1);
        assert_eq!(map.block_epoch(2).unwrap(), ep2);
        assert_eq!(map.block_epoch(3).unwrap(), ep3);

        // Invalidating an ALREADY invalid slot MUST STILL bump its block epoch!
        let ep1_after_first = map.block_epoch(1).unwrap();
        map.invalidate_slot(100);
        assert_eq!(
            map.valid_count(),
            139,
            "double-invalidate must not underflow valid_count"
        );
        assert!(map.block_epoch(1).unwrap() > ep1_after_first);

        // Multi-word range invalidation spanning blocks 1..=3.
        map.invalidate_range(120, 80); // [120..200)
        assert_eq!(map.valid_count(), 59); // [60..100) + [101..120) = 40 + 19 = 59
        assert!(map.block_epoch(2).unwrap() > ep2);
        assert!(map.block_epoch(3).unwrap() > ep3);
        assert!(!map.is_range_valid(119, 2));
        assert!(map.is_range_valid(101, 19));

        // Buffer view invalidation on `stage::changed` clears ONLY buffer slots, leaving textures intact.
        map.mark_valid(10, ViewClass::BufSrv, false, true);
        map.mark_valid(11, ViewClass::Cbv, false, true);
        map.mark_valid(12, ViewClass::Uav, false, true);
        map.mark_valid(13, ViewClass::TexSrv, true, false);
        assert_eq!(map.valid_count(), 63);
        map.invalidate_all_buffer_views();
        assert!(!map.is_slot_valid(10));
        assert!(!map.is_slot_valid(11));
        assert!(!map.is_slot_valid(12));
        assert!(
            map.is_slot_valid(13),
            "non-buffer texture must remain valid"
        );
        assert_eq!(map.valid_count(), 60);
    }

    #[test]
    #[should_panic(expected = "PEGASUS_SEAM_STRICT")]
    fn strict_mode_panics_on_misaligned_title_va() {
        let map = NativeHeapMapping::new(
            make_desc(
                20,
                NativeHeapKind::CbvSrvUav,
                0x60_0000_0000,
                128,
                32,
                128,
                256,
            ),
            true,
        )
        .unwrap();
        let _ = map.resolve_slot(0x60_0000_0000 + 12);
    }

    #[test]
    #[should_panic(expected = "PEGASUS_SEAM_STRICT")]
    fn strict_mode_panics_on_invalid_host_inc() {
        let _ = NativeHeapMapping::new(
            make_desc(
                21,
                NativeHeapKind::CbvSrvUav,
                0x61_0000_0000,
                128,
                0,
                128,
                256,
            ),
            true,
        );
    }

    #[test]
    fn non_strict_mode_degrades_safely_on_misalignment_and_oob() {
        let map = NativeHeapMapping::new(
            make_desc(
                22,
                NativeHeapKind::CbvSrvUav,
                0x62_0000_0000,
                128,
                64,
                128,
                256,
            ),
            false,
        )
        .unwrap();
        assert!(map.resolve_slot(0x62_0000_0000 + 4).is_none());
        assert!(map.resolve_contiguous_table(0x62_0000_0000, 200).is_none());
        map.mark_valid(999, ViewClass::TexSrv, true, false);
        assert!(map.strict_violations() >= 3);
    }

    #[test]
    fn d47_copy_preparation_preserves_seqlock_invalidation_and_catches_republication() {
        let map = NativeHeapMapping::new(
            make_desc(
                32,
                NativeHeapKind::CbvSrvUav,
                0x80_0000_0000,
                128,
                32,
                128,
                256,
            ),
            true,
        )
        .unwrap();
        for slot in 62..=65 {
            map.mark_valid(slot, ViewClass::TexSrv, true, false);
        }
        let first = map.block_epoch(0);
        map.invalidate_slot(63);
        map.invalidate_slot(64);
        assert_ne!(first, map.block_epoch(0));
        let invalid = map.block_epoch(0);
        // A host draw raced the title write and remade one of the two destinations.
        map.mark_valid(64, ViewClass::TexSrv, true, false);
        let remade = map.block_epoch(1);
        map.invalidate_remade_range(63, 2);
        assert_eq!(invalid, map.block_epoch(0));
        assert_ne!(remade, map.block_epoch(1));
        assert!(!map.is_slot_valid(63));
        assert!(!map.is_slot_direct_copyable(64));
        assert!(map.is_slot_direct_copyable(62));
        assert!(map.is_slot_direct_copyable(65));
    }

    #[test]
    fn d47_buffer_publication_cannot_escape_a_final_sweep() {
        let map = NativeHeapMapping::new(
            make_desc(
                31,
                NativeHeapKind::CbvSrvUav,
                0x70_0000_0000,
                4096,
                32,
                4096,
                8192,
            ),
            true,
        )
        .unwrap();
        map.mark_valid(63, ViewClass::TexSrv, true, false);
        let start = std::sync::Barrier::new(3);
        std::thread::scope(|scope| {
            for lane in 0..2 {
                let (map, start) = (&map, &start);
                scope.spawn(move || {
                    start.wait();
                    for i in 0..32768 {
                        let slot = (i % 64) * 64 + lane;
                        map.mark_valid(slot, ViewClass::BufSrv, false, true);
                        if i % 5 == 0 {
                            map.invalidate_slot(slot);
                        }
                    }
                });
            }
            start.wait();
            for _ in 0..8192 {
                map.invalidate_all_buffer_views();
            }
        });
        map.invalidate_all_buffer_views();
        assert!(map.is_slot_direct_copyable(63));
        assert_eq!(map.valid_count(), 1, "a buffer lost its summary bit");
    }

    #[test]
    fn concurrent_eight_thread_mark_invalidate_and_epoch_stress() {
        use std::sync::Barrier;

        const SLOTS: u32 = 1024;
        const THREADS: usize = 8;
        const ITERS: usize = 2000;

        let map = Arc::new(
            NativeHeapMapping::new(
                make_desc(
                    30,
                    NativeHeapKind::CbvSrvUav,
                    0x70_0000_0000,
                    SLOTS,
                    64,
                    SLOTS,
                    2048,
                ),
                true,
            )
            .unwrap(),
        );
        let barrier = Arc::new(Barrier::new(THREADS));

        std::thread::scope(|s| {
            for tid in 0..THREADS {
                let map = Arc::clone(&map);
                let barrier = Arc::clone(&barrier);
                s.spawn(move || {
                    barrier.wait();
                    let base = ((tid as u32) * 128) % SLOTS;
                    for i in 0..ITERS {
                        let slot = (base + ((i as u32 * 7 + tid as u32) % 128)) % SLOTS;
                        let block = (slot >> 6) as usize;
                        let ep_before = map.block_epoch(block).unwrap();
                        if (i + tid) % 3 == 0 {
                            map.mark_valid(slot, ViewClass::TexSrv, true, false);
                        } else if (i + tid) % 3 == 1 {
                            map.mark_valid(slot, ViewClass::BufSrv, false, true);
                        } else {
                            map.invalidate_slot(slot);
                        }
                        let ep_after = map.block_epoch(block).unwrap();
                        assert!(
                            ep_after > ep_before,
                            "mutation must monotonically advance block epoch"
                        );

                        // Cross-block range validity + VA resolution checks under live contention.
                        let _ = map.is_range_valid(base, 72);
                        let _ =
                            map.resolve_contiguous_table(0x70_0000_0000 + u64::from(base) * 32, 72);
                        if i % 100 == 0 && tid == 0 {
                            map.invalidate_all_buffer_views();
                        }
                    }
                });
            }
        });

        // After quiescence, verify exact valid_count conservation against actual bitmap popcount.
        let mut actual_valid = 0u64;
        for slot in 0..SLOTS {
            if map.is_slot_valid(slot) {
                actual_valid += 1;
            }
        }
        assert_eq!(map.valid_count(), actual_valid);
        assert_eq!(map.strict_violations(), 0);

        // Verify full invalidation drains valid_count cleanly back to 0.
        map.invalidate_range(0, SLOTS);
        assert_eq!(map.valid_count(), 0);
        assert!(!map.is_range_valid(0, 1));
    }

    #[test]
    fn heap_map_registry_lifecycle_and_va_routing() {
        let reg = NativeHeapMap::new(true);
        let h1 = reg
            .register_heap(make_desc(
                101,
                NativeHeapKind::CbvSrvUav,
                0x80_0000_0000,
                256,
                64,
                256,
                512,
            ))
            .expect("register view heap");
        let h2 = reg
            .register_heap(make_desc(
                102,
                NativeHeapKind::Sampler,
                0x90_0000_0000,
                128,
                32,
                128,
                2048,
            ))
            .expect("register sampler heap");

        h1.mark_valid(5, ViewClass::TexSrv, true, false);
        h2.mark_valid(9, ViewClass::Sampler, true, false);

        let r1 = reg.resolve_slot(0x80_0000_0000 + 5 * 32).unwrap();
        assert_eq!(r1.heap_id, 101);
        assert_eq!(r1.host_inc, 64);
        assert!(r1.valid && r1.direct_copy_ok);
        assert_eq!(r1.view_class, ViewClass::TexSrv);

        let r2 = reg.resolve_slot(0x90_0000_0000 + 9 * 16).unwrap();
        assert_eq!(r2.heap_id, 102);
        assert_eq!(r2.host_inc, 32);
        assert!(r2.valid && r2.direct_copy_ok);
        assert_eq!(r2.view_class, ViewClass::Sampler);

        assert_eq!(reg.summary(), (2, 2, 0));
        assert!(reg.invalidate_va(0x80_0000_0000 + 5 * 32));
        assert_eq!(reg.summary(), (2, 1, 0));
        assert!(!reg.invalidate_va(0x1234_0000));
        assert!(reg.unregister_heap(101));
        assert_eq!(reg.summary(), (1, 1, 0));
    }

    #[test]
    fn hierarchical_buffer_view_invalidation_handles_sparse_1m_and_2m_heaps() {
        // Test across multiple L1 and L2 words (2M AMD-sized heap capacity: 2,097,152 slots).
        let total = 2_097_152u32;
        let mapping = NativeHeapMapping::new(
            make_desc(
                77,
                NativeHeapKind::CbvSrvUav,
                0x100_0000_0000,
                total,
                32,
                total,
                total,
            ),
            true,
        )
        .expect("2M heap mapping");

        // Empty heap invalidation must be a no-op and not bump epoch.
        let epoch0 = mapping.heap_epoch();
        mapping.invalidate_all_buffer_views();
        assert_eq!(mapping.heap_epoch(), epoch0);

        // Place texture views and sparse buffer views spanning L2 word 0, L2 word 3, and L2 word 7.
        let tex_slots = [0u32, 65, 500_000, 1_500_000, total - 1];
        let buf_slots = [1u32, 4_097, 262_144, 1_048_577, total - 2];
        for &s in &tex_slots {
            mapping.mark_valid(s, ViewClass::TexSrv, true, false);
        }
        for &s in &buf_slots {
            mapping.mark_valid(s, ViewClass::BufSrv, false, true);
        }
        assert_eq!(
            mapping.valid_count(),
            (tex_slots.len() + buf_slots.len()) as u64
        );

        // First sweep clears ALL sparse buffer views across all L2 words while keeping textures valid.
        mapping.invalidate_all_buffer_views();
        assert_eq!(mapping.valid_count(), tex_slots.len() as u64);
        for &s in &tex_slots {
            assert!(mapping.is_slot_valid(s), "texture slot {s} must stay valid");
        }
        for &s in &buf_slots {
            assert!(
                !mapping.is_slot_valid(s),
                "buffer slot {s} must be invalidated"
            );
        }

        // Second sweep on now-empty buffer bits must be a fast no-op.
        let epoch1 = mapping.heap_epoch();
        mapping.invalidate_all_buffer_views();
        assert_eq!(mapping.heap_epoch(), epoch1);

        // Re-marking a buffer view must repopulate L1/L2 and clear cleanly on a third sweep.
        mapping.mark_valid(1_048_577, ViewClass::Cbv, false, true);
        assert!(mapping.is_slot_valid(1_048_577));
        mapping.invalidate_all_buffer_views();
        assert!(!mapping.is_slot_valid(1_048_577));
        assert_eq!(mapping.valid_count(), tex_slots.len() as u64);
    }
}
