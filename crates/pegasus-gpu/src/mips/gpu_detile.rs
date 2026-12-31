//! Cross-vendor GPU compute GFX10.3 2D texture detiler (`Pass 39A`).
//!
//! Offloads console tiled-to-linear texture detiling from CPU threads onto a
//! dedicated D3D12 compute queue using the wave-agnostic SM 6.6 shader in
//! `shaders/detile/gpu_detile.hlsl`.
//!
//! Key design invariants:
//! - **Cross-vendor portability**: self-contained root signature (12 root
//!   constants `b0` + root SRV `t0` + root UAV `u0`) with zero descriptor-heap
//!   assumptions and zero `[WaveSize]` locks (NVIDIA Wave32, AMD Wave32/64,
//!   Intel Arc SIMD8/16/32, `1M` and `2M` view heaps).
//! - **Non-ReBAR safe & VRAM-budget aware**: stages raw tiled Xbox bytes via
//!   bounded fence-gated `UPLOAD` -> `DEFAULT` scratch slots and sub-allocates
//!   output linear `DEFAULT` UAV buffers through `crate::heaps::placed_buffer`
//!   (`HeapKind::CardMemory`), trimming scratch under VRAM pressure and falling
//!   back cleanly to CPU detile on emergency VRAM exhaustion, unsupported
//!   surfaces, tiny sub-threshold mips, or `PEGASUS_GPU_DETILE=0`.
//! - **Enhanced Barriers**: transitions `src_tiled` (`COPY_DEST -> SHADER_RESOURCE`)
//!   and `dst_linear` (`UNORDERED_ACCESS -> COPY_SOURCE`) through
//!   `ID3D12GraphicsCommandList7::Barrier` when supported (with legacy
//!   `ResourceBarrier` fallback), waiting on the compute fence before handing
//!   `dst_linear` to `DrainStep::Upload`.

use std::ffi::c_void;
use std::mem::{ManuallyDrop, size_of};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use pegasus_formats::texture::{Dimension, Layout, Swizzle};
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COPY_SOURCE,
    D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_SYNC_COMPUTE_SHADING,
    D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_TYPE_BUFFER, D3D12_BUFFER_BARRIER,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS12, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_FLAG_NONE,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    ID3D12CommandAllocator, ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12PipelineState, ID3D12Resource,
    ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

use super::detile::{ALIGN, span_of};
use crate::heaps::HeapKind;
use crate::host::{Host, root_constants, root_signature_of, root_view};
use crate::hostmem::{self, HostPool};

/// Precompiled wave-agnostic SM 6.6 GFX10.3 texture detiler DXIL bytecode.
pub const GPU_DETILE_DXIL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/detile/gpu_detile.dxil"));

/// Environment kill-switch (`PEGASUS_GPU_DETILE=0` forces CPU detiling; default ON).
pub const GPU_DETILE_ENV: &str = "PEGASUS_GPU_DETILE";

/// Minimum total linear output bytes for a `detile_read` batch to use GPU compute.
/// Smaller batches (standalone tail mips / tiny icons) stay on the sub-microsecond CPU path.
pub(crate) const MIN_GPU_DETILE_BYTES: u64 = 64 * 1024;

/// Number of reusable fence-gated staging slots on normal (`>= 10 GiB`) vs low-VRAM GPUs.
const SLOTS_NORMAL: usize = 2;
const SLOTS_LOW_VRAM: usize = 1;

/// Maximum per-slot scratch buffer size kept resident between dispatches.
const RETAIN_CAP_NORMAL: u64 = 16 << 20;
const RETAIN_CAP_LOW_VRAM: u64 = 8 << 20;

/// Maximum single-job source or destination byte size routed to GPU detile.
const MAX_JOB_BYTES_NORMAL: u64 = 64 << 20;
const MAX_JOB_BYTES_LOW_VRAM: u64 = 16 << 20;

/// Granularity for rounding scratch staging buffers to avoid reallocation churn.
const SCRATCH_GRANULARITY: u64 = 64 << 10;

/// Number of 32-bit root constants in `cbuffer DetileParams : register(b0)`.
const ROOT_CONSTANT_COUNT: u32 = 12;

/// Threadgroup X/Y edge matching `[numthreads(8, 8, 1)]` in `gpu_detile.hlsl`.
const GROUP_EDGE: u32 = 8;

/// Root constants matching `cbuffer DetileParams : register(b0)` in `shaders/detile/gpu_detile.hlsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DetileParams {
    pub(crate) src_base_offset: u32,
    pub(crate) dst_base_offset: u32,
    pub(crate) width_elems: u32,
    pub(crate) height_elems: u32,
    pub(crate) dst_row_pitch: u32,
    pub(crate) tiles_x: u32,
    pub(crate) tail_x: u32,
    pub(crate) tail_y: u32,
    pub(crate) bpe_log2: u32,
    pub(crate) tile_log2: u32,
    pub(crate) is_display: u32,
    pub(crate) work_width: u32,
}

const _: () = assert!(size_of::<DetileParams>() == (ROOT_CONSTANT_COUNT as usize) * 4);

/// Planned per-subresource compute dispatch coupled with its source byte extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubresourceJob {
    pub(crate) params: DetileParams,
    /// Relative start byte inside the caller's `read.bytes` buffer.
    pub(crate) src_start: u64,
    /// Relative exclusive end byte inside the caller's `read.bytes` buffer.
    pub(crate) src_end: u64,
}

/// Runtime telemetry counters for GPU compute detiling.
static GPU_DETILE_BATCHES: AtomicU64 = AtomicU64::new(0);
static GPU_DETILE_SUBRESOURCES: AtomicU64 = AtomicU64::new(0);
static GPU_DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
static GPU_DETILE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Pure parser for `PEGASUS_GPU_DETILE` (`0|off|false|no|disabled` disables; default enabled).
pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "disabled"
        )
    })
}

/// Returns whether GPU compute texture detiling is enabled (`PEGASUS_GPU_DETILE`, default ON).
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var(GPU_DETILE_ENV).ok();
        let on = parse_enabled(raw.as_deref());
        if !on {
            tracing::info!("mips: GPU compute detiler disabled via PEGASUS_GPU_DETILE=0");
        }
        on
    })
}

/// Classifies whether `layout` can be detiled by `gpu_detile.hlsl`.
///
/// Returns `Some((tile_log2, is_display))` for single-sampled non-XOR 2D thin
/// layouts (`SW_256B_S/D`, `SW_4KB_S/D`, `SW_64KB_S/D`) with 1/2/4/8/16-byte
/// elements, and `None` for 3D volumes, 1D textures, MSAA, `LINEAR`, or XOR
/// swizzles (all of which fall back cleanly to the CPU detiler).
pub(crate) fn classify_2d_swizzle(layout: &Layout) -> Option<(u32, u32)> {
    if layout.desc.dimension != Dimension::Tex2d
        || layout.thick
        || layout.desc.samples != 1
        || !layout.desc.element_bytes.is_power_of_two()
        || layout.desc.element_bytes > 16
    {
        return None;
    }
    match layout.desc.swizzle {
        Swizzle::SW_256B_S => Some((8, 0)),
        Swizzle::SW_256B_D => Some((8, 1)),
        Swizzle::SW_4KB_S => Some((12, 0)),
        Swizzle::SW_4KB_D => Some((12, 1)),
        Swizzle::SW_64KB_S => Some((16, 0)),
        Swizzle::SW_64KB_D => Some((16, 1)),
        _ => None,
    }
}

/// Builds a [`SubresourceJob`] for one `(mip_idx, slice)` inside `read_bytes_len`
/// starting at logical image offset `read_offset`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_subresource_job(
    layout: &Layout,
    mip_idx: u32,
    slice: u32,
    read_offset: u64,
    read_bytes_len: u64,
    dst_base_offset: u64,
    dst_row_pitch: u32,
    dst_rows: u32,
) -> Option<SubresourceJob> {
    let (tile_log2, is_display) = classify_2d_swizzle(layout)?;
    let mip = layout.mips.get(mip_idx as usize)?;
    if slice >= layout.slices || mip.width == 0 || mip.height == 0 || mip.depth != 1 {
        return None;
    }

    let elem_bytes = layout.desc.element_bytes;
    let active_row_bytes = u64::from(mip.width).checked_mul(u64::from(elem_bytes))?;
    if mip.height > dst_rows
        || active_row_bytes > u64::from(dst_row_pitch)
        || (dst_row_pitch & 3) != 0
        || (dst_base_offset & 3) != 0
    {
        return None;
    }

    let (span_start, span_end) = span_of(layout, mip_idx, slice);
    let src_start = span_start.checked_sub(read_offset)?;
    let src_end = span_end.checked_sub(read_offset)?;
    if src_end > read_bytes_len || src_end <= src_start || (src_start & 3) != 0 {
        return None;
    }

    let dst_base_u32 = u32::try_from(dst_base_offset).ok()?;
    let dst_span = u64::from(mip.height.saturating_sub(1))
        .checked_mul(u64::from(dst_row_pitch))?
        .checked_add(active_row_bytes.next_multiple_of(4))?;
    if dst_base_offset.checked_add(dst_span)? > u64::from(u32::MAX) - 16 {
        return None;
    }

    let bpe_log2 = elem_bytes.trailing_zeros();
    let x_shift = layout.block[0].trailing_zeros();
    let tiles_x = if mip.tail.is_some() {
        0
    } else {
        mip.pitch >> x_shift
    };
    let (tail_x, tail_y) = mip.tail.map_or((0, 0), |t| (t.x, t.y));
    let work_width = match bpe_log2 {
        0 => mip.width.div_ceil(4),
        1 => mip.width.div_ceil(2),
        _ => mip.width,
    };

    Some(SubresourceJob {
        params: DetileParams {
            src_base_offset: 0, // Rebased against the batch trim window prior to dispatch.
            dst_base_offset: dst_base_u32,
            width_elems: mip.width,
            height_elems: mip.height,
            dst_row_pitch,
            tiles_x,
            tail_x,
            tail_y,
            bpe_log2,
            tile_log2,
            is_display,
            work_width,
        },
        src_start,
        src_end,
    })
}

/// Computes the 16-byte-aligned source trim window `[trim_base, trim_end)` and
/// rebases every [`SubresourceJob::params`] `src_base_offset` into that window.
pub(crate) fn finalize_batch_jobs(
    jobs: &[SubresourceJob],
    max_src_bytes: u64,
) -> Option<(u64, u64, Vec<DetileParams>)> {
    if jobs.is_empty() {
        return None;
    }
    let min_start = jobs.iter().map(|j| j.src_start).min()?;
    let max_end = jobs.iter().map(|j| j.src_end).max()?;
    let trim_base = min_start & !15u64;
    let span = max_end.checked_sub(trim_base)?;
    if span == 0 || span > max_src_bytes || span > u64::from(u32::MAX) - 16 {
        return None;
    }

    let mut params = Vec::with_capacity(jobs.len());
    for job in jobs {
        let rel_start = job.src_start.checked_sub(trim_base)?;
        if (rel_start & 3) != 0 {
            return None;
        }
        let mut p = job.params;
        p.src_base_offset = u32::try_from(rel_start).ok()?;
        params.push(p);
    }
    Some((trim_base, max_end, params))
}

/// Plain linear buffer description helper.
fn linear_buffer_desc(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Width: bytes.max(16),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    }
}

/// Creates a committed D3D12 buffer, optionally registering it in `hostmem`.
fn create_committed_buffer(
    device: &ID3D12Device,
    heap_type: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_TYPE,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    initial_state: D3D12_RESOURCE_STATES,
    account_in_hostmem: bool,
) -> Option<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = linear_buffer_desc(bytes, flags);
    let mut resource: Option<ID3D12Resource> = None;
    // SAFETY: valid device, heap properties, and buffer descriptor.
    let ok = unsafe {
        device.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            initial_state,
            None,
            &mut resource,
        )
    };
    let resource = ok.ok().and(resource)?;
    if account_in_hostmem {
        hostmem::committed(HostPool::Upload, &props, &resource);
    }
    Some(resource)
}

/// Records a single legacy transition barrier and releases its cloned COM handle.
///
/// # Safety
/// `list` must be open and `resource` must remain live across command list execution.
unsafe fn record_legacy_transition(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    // SAFETY: `barrier` is valid for the synchronous `ResourceBarrier` call, then
    // its cloned `pResource` reference is explicitly released via `ManuallyDrop::drop`.
    unsafe {
        list.ResourceBarrier(std::slice::from_ref(&barrier));
        ManuallyDrop::drop(&mut (*barrier.Anonymous.Transition).pResource);
    }
}

/// Reusable persistently mapped `UPLOAD` staging buffer owned by one [`StagingSlot`].
struct MappedUpload {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    capacity: u64,
}

// SAFETY: `ID3D12Resource` is free-threaded; exclusive mutable access to `mapped`
// is enforced by `StagingSlot` ownership.
unsafe impl Send for MappedUpload {}

impl Drop for MappedUpload {
    fn drop(&mut self) {
        // SAFETY: persistently mapped whole buffer owned exclusively by `self`.
        unsafe { self.buffer.Unmap(0, None) };
    }
}

/// One fence-gated compute execution slot holding its own allocator, command list,
/// event handle, and reusable staging buffers.
struct StagingSlot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    list_v7: Option<ID3D12GraphicsCommandList7>,
    event: HANDLE,
    src_upload: Option<MappedUpload>,
    src_tiled: Option<(ID3D12Resource, u64)>,
    // Unconfirmed submissions must retain both the pool slot and every external
    // operand. A later higher signal on the same queue can retire a failed mark.
    pending: Option<(u64, ID3D12Resource, Option<ID3D12Resource>)>,
}

// SAFETY: D3D12 command objects and Win32 auto-reset event handles are safe to move
// between threads; only one thread holds a `StagingSlot` at a time.
unsafe impl Send for StagingSlot {}

impl Drop for StagingSlot {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: owned Win32 event handle created by `CreateEventW`.
            let _ = unsafe { CloseHandle(self.event) };
        }
    }
}

impl StagingSlot {
    fn create(device: &ID3D12Device, enhanced_barriers: bool) -> Option<Self> {
        // SAFETY: valid device and compute command list type.
        let allocator: ID3D12CommandAllocator = unsafe {
            device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                .ok()?
        };
        // SAFETY: valid allocator and compute command list type.
        let list: ID3D12GraphicsCommandList = unsafe {
            device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
                .ok()?
        };
        // SAFETY: newly created list is open; close immediately before first Reset.
        unsafe { list.Close().ok()? };
        let list_v7 = enhanced_barriers
            .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
            .flatten();
        // SAFETY: standard auto-reset unnamed Win32 event.
        let event = unsafe { CreateEventW(None, false, false, None).ok()? };
        Some(Self {
            allocator,
            list,
            list_v7,
            event,
            src_upload: None,
            src_tiled: None,
            pending: None,
        })
    }

    fn reusable(&mut self, queue: &Mutex<QueueState>) -> bool {
        if let Some((mark, _, _)) = &self.pending {
            let q = queue.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the queue retains its monotonic fence for the pool lifetime.
            let completed = unsafe { q.fence.GetCompletedValue() };
            if completed == u64::MAX || completed < *mark {
                return false;
            }
            self.pending = None;
        }
        true
    }

    fn ensure_staging(
        &mut self,
        device: &ID3D12Device,
        needed: u64,
        account_in_hostmem: bool,
    ) -> Option<(&MappedUpload, &ID3D12Resource)> {
        let rounded = needed.next_multiple_of(SCRATCH_GRANULARITY);
        let need_upload = self.src_upload.as_ref().is_none_or(|u| u.capacity < needed);
        if need_upload {
            self.src_upload = None;
            let buffer = create_committed_buffer(
                device,
                D3D12_HEAP_TYPE_UPLOAD,
                rounded,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                account_in_hostmem,
            )?;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: freshly created UPLOAD buffer, write-only mapping.
            unsafe { buffer.Map(0, None, Some(&mut ptr)).ok()? };
            self.src_upload = Some(MappedUpload {
                buffer,
                mapped: ptr.cast::<u8>(),
                capacity: rounded,
            });
        }

        let need_tiled = self.src_tiled.as_ref().is_none_or(|(_, cap)| *cap < needed);
        if need_tiled {
            self.src_tiled = None;
            let buffer = create_committed_buffer(
                device,
                D3D12_HEAP_TYPE_DEFAULT,
                rounded,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COMMON,
                account_in_hostmem,
            )?;
            self.src_tiled = Some((buffer, rounded));
        }

        Some((self.src_upload.as_ref()?, &self.src_tiled.as_ref()?.0))
    }

    fn trim_scratch(&mut self, retain_cap: u64) {
        if self
            .src_upload
            .as_ref()
            .is_some_and(|u| u.capacity > retain_cap)
        {
            self.src_upload = None;
        }
        if self
            .src_tiled
            .as_ref()
            .is_some_and(|(_, cap)| *cap > retain_cap)
        {
            self.src_tiled = None;
        }
    }
}

struct QueueState {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    next_fence: u64,
}

// SAFETY: D3D12 queue and fence COM objects are free-threaded; mutations serialized by `Mutex`.
unsafe impl Send for QueueState {}

struct SlotPool {
    available: Mutex<Vec<StagingSlot>>,
    ready: Condvar,
}

/// RAII lease ensuring a popped [`StagingSlot`] always returns to the pool.
struct SlotGuard<'a> {
    pool: &'a SlotPool,
    slot: Option<StagingSlot>,
}

impl<'a> SlotGuard<'a> {
    fn acquire(pool: &'a SlotPool) -> Self {
        let mut avail = pool.available.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(slot) = avail.pop() {
                return Self {
                    pool,
                    slot: Some(slot),
                };
            }
            avail = pool.ready.wait(avail).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn slot_mut(&mut self) -> &mut StagingSlot {
        self.slot.as_mut().expect("SlotGuard always holds slot")
    }
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut avail = self
                .pool
                .available
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.pending.is_some() {
                // Prefer a healthy slot so a later signal can retire this one.
                avail.insert(0, slot);
            } else {
                avail.push(slot);
            }
            self.pool.ready.notify_one();
        }
    }
}

/// Self-contained D3D12 compute detiler bound to one [`ID3D12Device`].
pub(crate) struct GpuDetiler {
    device: ID3D12Device,
    root_sig: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    queue: Mutex<QueueState>,
    slots: SlotPool,
    enhanced_barriers: bool,
    account_in_hostmem: bool,
}

// SAFETY: all fields are thread-safe or mutex-guarded.
unsafe impl Send for GpuDetiler {}
// SAFETY: all fields are thread-safe or mutex-guarded.
unsafe impl Sync for GpuDetiler {}

impl GpuDetiler {
    /// Creates a new [`GpuDetiler`] on `device` with `slot_count` fence-gated
    /// compute execution slots.
    pub(crate) fn new(
        device: &ID3D12Device,
        slot_count: usize,
        account_in_hostmem: bool,
    ) -> Option<Self> {
        let params = [
            root_constants(0, ROOT_CONSTANT_COUNT),
            root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let root_sig = match root_signature_of(device, &params) {
            Ok(rs) => rs,
            Err(error) => {
                tracing::warn!(%error, "gpu_detile: failed to create compute root signature");
                return None;
            }
        };

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root_sig.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: GPU_DETILE_DXIL.as_ptr().cast(),
                BytecodeLength: GPU_DETILE_DXIL.len(),
            },
            ..Default::default()
        };
        // SAFETY: `GPU_DETILE_DXIL` is static valid SM 6.6 DXIL; `pRootSignature` is dropped below.
        let pso_res: windows::core::Result<ID3D12PipelineState> =
            unsafe { device.CreateComputePipelineState(&pso_desc) };
        let mut pso_desc = pso_desc;
        // SAFETY: matches `ManuallyDrop::new` above.
        unsafe { ManuallyDrop::drop(&mut pso_desc.pRootSignature) };
        let pso = match pso_res {
            Ok(p) => p,
            Err(error) => {
                tracing::warn!(%error, "gpu_detile: failed to create SM 6.6 compute PSO");
                return None;
            }
        };

        let queue_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        // SAFETY: standard compute queue creation.
        let queue: ID3D12CommandQueue = match unsafe { device.CreateCommandQueue(&queue_desc) } {
            Ok(q) => q,
            Err(error) => {
                tracing::warn!(%error, "gpu_detile: failed to create async compute queue");
                return None;
            }
        };
        // SAFETY: standard fence creation.
        let fence: ID3D12Fence = match unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(f) => f,
            Err(error) => {
                tracing::warn!(%error, "gpu_detile: failed to create compute fence");
                return None;
            }
        };

        let mut options12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: querying `D3D12_OPTIONS12` feature support.
        let enhanced_barriers = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    std::ptr::from_mut(&mut options12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                )
                .is_ok()
        } && options12.EnhancedBarriersSupported.as_bool();

        let count = slot_count.max(1);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(StagingSlot::create(device, enhanced_barriers)?);
        }

        Some(Self {
            device: device.clone(),
            root_sig,
            pso,
            queue: Mutex::new(QueueState {
                queue,
                fence,
                next_fence: 0,
            }),
            slots: SlotPool {
                available: Mutex::new(slots),
                ready: Condvar::new(),
            },
            enhanced_barriers,
            account_in_hostmem,
        })
    }

    /// Uploads `src_bytes` into a fence-gated `DEFAULT` SRV buffer, dispatches
    /// every [`DetileParams`] into `dst_linear`, emits `UNORDERED_ACCESS -> COPY_SOURCE`,
    /// and waits for GPU completion before returning.
    pub(crate) fn dispatch_batch(
        &self,
        src_bytes: &[u8],
        dst_linear: &ID3D12Resource,
        jobs: &[DetileParams],
        retain_cap: u64,
    ) -> bool {
        if src_bytes.is_empty() || jobs.is_empty() {
            return false;
        }
        // SAFETY: read-only device health check before touching command queues.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            return false;
        }

        let copy_len_aligned = (src_bytes.len() as u64).next_multiple_of(16);
        let mut guard = SlotGuard::acquire(&self.slots);
        let slot = guard.slot_mut();

        if !slot.reusable(&self.queue) {
            return false;
        }

        let Some((src_upload, src_tiled)) =
            slot.ensure_staging(&self.device, copy_len_aligned, self.account_in_hostmem)
        else {
            return false;
        };

        // Stage raw console-tiled bytes into write-combined UPLOAD memory and zero
        // any trailing `< 16`-byte alignment pad so 32-bit raw shader loads stay clean.
        // SAFETY: `src_upload.capacity >= copy_len_aligned >= src_bytes.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(src_bytes.as_ptr(), src_upload.mapped, src_bytes.len());
            let pad = (copy_len_aligned as usize) - src_bytes.len();
            if pad != 0 {
                std::ptr::write_bytes(src_upload.mapped.add(src_bytes.len()), 0, pad);
            }
        }

        let src_upload_res = src_upload.buffer.clone();
        let src_tiled_res = src_tiled.clone();

        // SAFETY: slot allocator/list are idle after retirement; all buffers live
        // through fence completion.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                slot.allocator.Reset()?;
                slot.list.Reset(&slot.allocator, Some(&self.pso))?;

                slot.list
                    .CopyBufferRegion(&src_tiled_res, 0, &src_upload_res, 0, copy_len_aligned);

                // Pre-dispatch barrier: COPY_DEST -> NON_PIXEL_SHADER_RESOURCE on `src_tiled`.
                if let Some(v7) = &slot.list_v7 {
                    let mut pre = D3D12_BUFFER_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC_COPY,
                        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        pResource: ManuallyDrop::new(Some(src_tiled_res.clone())),
                        Offset: 0,
                        Size: u64::MAX,
                    };
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: &pre,
                        },
                    };
                    v7.Barrier(&[group]);
                    ManuallyDrop::drop(&mut pre.pResource);
                } else {
                    record_legacy_transition(
                        &slot.list,
                        &src_tiled_res,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    );
                }

                slot.list.SetComputeRootSignature(&self.root_sig);
                slot.list
                    .SetComputeRootShaderResourceView(1, src_tiled_res.GetGPUVirtualAddress());
                slot.list
                    .SetComputeRootUnorderedAccessView(2, dst_linear.GetGPUVirtualAddress());

                for job in jobs {
                    slot.list.SetComputeRoot32BitConstants(
                        0,
                        ROOT_CONSTANT_COUNT,
                        std::ptr::from_ref(job).cast(),
                        0,
                    );
                    let gx = job.work_width.div_ceil(GROUP_EDGE);
                    let gy = job.height_elems.div_ceil(GROUP_EDGE);
                    slot.list.Dispatch(gx, gy, 1);
                }

                // Post-dispatch barrier: UNORDERED_ACCESS -> COPY_SOURCE on `dst_linear`.
                if let Some(v7) = &slot.list_v7 {
                    let mut post = D3D12_BUFFER_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        SyncAfter: D3D12_BARRIER_SYNC_COPY,
                        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        pResource: ManuallyDrop::new(Some(dst_linear.clone())),
                        Offset: 0,
                        Size: u64::MAX,
                    };
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: &post,
                        },
                    };
                    v7.Barrier(&[group]);
                    ManuallyDrop::drop(&mut post.pResource);
                } else {
                    record_legacy_transition(
                        &slot.list,
                        dst_linear,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    );
                }

                slot.list.Close()?;
                Ok(())
            })()
        };

        if let Err(error) = recorded {
            tracing::warn!(%error, "gpu_detile: command list recording failed");
            return false;
        }

        let Ok(closed) = slot.list.cast::<ID3D12CommandList>() else {
            return false;
        };

        if !self.execute(slot, closed, dst_linear, None) {
            return false;
        }
        slot.trim_scratch(retain_cap);
        true
    }

    fn execute(
        &self,
        slot: &mut StagingSlot,
        closed: ID3D12CommandList,
        buffer: &ID3D12Resource,
        readback: Option<&ID3D12Resource>,
    ) -> bool {
        let (fence, mark, signal) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            q.next_fence += 1;
            let mark = q.next_fence;
            // SAFETY: closed list, exclusive slot, operands live through retirement.
            let signal = unsafe {
                q.queue.ExecuteCommandLists(&[Some(closed)]);
                q.queue.Signal(&q.fence, mark)
            };
            (q.fence.clone(), mark, signal)
        };
        let retired = retire_submission(
            (buffer, readback),
            signal.is_ok(),
            || wait_for_fence(&fence, mark, slot.event),
            |(buffer, readback)| slot.pending = Some((mark, buffer.clone(), readback.cloned())),
        );
        if !retired {
            tracing::warn!(
                mark,
                ?signal,
                "gpu_detile: retaining unconfirmed submission"
            );
        }
        retired
    }

    /// Non-blocking trim skips every unconfirmed submission.
    pub(crate) fn trim_idle_scratch(&self, retain_cap: u64) {
        let mut avail = self
            .slots
            .available
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for slot in avail.iter_mut() {
            if slot.reusable(&self.queue) {
                slot.trim_scratch(retain_cap);
            }
        }
    }

    /// Reads back `[offset .. offset + len)` from a GPU-resident `DEFAULT` buffer
    /// (in `COMMON`/`COPY_SOURCE` state) into host memory on the compute queue.
    pub(crate) fn readback_range(
        &self,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
    ) -> Option<Vec<u8>> {
        if len == 0 {
            return Some(Vec::new());
        }
        // SAFETY: read-only device health check before touching command queues.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            return None;
        }
        let readback = create_committed_buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            len,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            false,
        )?;

        let mut guard = SlotGuard::acquire(&self.slots);
        let slot = guard.slot_mut();

        if !slot.reusable(&self.queue) {
            return None;
        }

        // SAFETY: slot allocator/list are idle; `buffer` and `readback` outlive the wait.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                slot.allocator.Reset()?;
                slot.list.Reset(&slot.allocator, None)?;
                slot.list
                    .CopyBufferRegion(&readback, 0, buffer, offset, len);
                slot.list.Close()?;
                Ok(())
            })()
        };
        recorded.ok()?;

        let closed = slot.list.cast::<ID3D12CommandList>().ok()?;
        if !self.execute(slot, closed, buffer, Some(&readback)) {
            return None;
        }

        let length = usize::try_from(len).ok()?;
        let readable = D3D12_RANGE {
            Begin: 0,
            End: length,
        };
        let untouched = D3D12_RANGE::default();
        let mut mapped: *mut c_void = std::ptr::null_mut();
        // SAFETY: GPU copy finished; mapping readback buffer for read-only CPU copy.
        unsafe {
            readback
                .Map(0, Some(&raw const readable), Some(&mut mapped))
                .ok()?;
            let out = std::slice::from_raw_parts(mapped.cast::<u8>(), length).to_vec();
            readback.Unmap(0, Some(&raw const untouched));
            Some(out)
        }
    }
}

fn retire_submission<T>(
    operands: T,
    signaled: bool,
    wait: impl FnOnce() -> bool,
    retain: impl FnOnce(T),
) -> bool {
    if signaled && wait() {
        return true;
    }
    retain(operands);
    false
}

fn wait_for_fence(fence: &ID3D12Fence, target: u64, event: HANDLE) -> bool {
    // SAFETY: valid D3D12 fence and Win32 auto-reset event handle.
    unsafe {
        let done = fence.GetCompletedValue();
        if done == u64::MAX {
            return false;
        }
        if done >= target {
            return true;
        }
        if fence.SetEventOnCompletion(target, event).is_err() {
            return false;
        }
        WaitForSingleObject(event, INFINITE);
        let after = fence.GetCompletedValue();
        after != u64::MAX && after >= target
    }
}

static GLOBAL_DETILER: OnceLock<Option<GpuDetiler>> = OnceLock::new();

/// Returns the process-wide [`GpuDetiler`] only if already initialized (never
/// creates D3D12 resources).
fn global_detiler_if_init() -> Option<&'static GpuDetiler> {
    GLOBAL_DETILER.get().and_then(Option::as_ref)
}

/// Process-wide [`GpuDetiler`] lazily bound to the live [`Host`] device.
fn global_detiler(host: &Host) -> Option<&'static GpuDetiler> {
    GLOBAL_DETILER
        .get_or_init(|| {
            let slots = if crate::low_vram::is_active() {
                SLOTS_LOW_VRAM
            } else {
                SLOTS_NORMAL
            };
            let made = GpuDetiler::new(&host.device, slots, true);
            if let Some(ref d) = made {
                tracing::info!(
                    slots,
                    enhanced_barriers = d.enhanced_barriers,
                    "mips: initialized cross-vendor SM 6.6 GPU compute texture detiler"
                );
            }
            made
        })
        .as_ref()
}

/// Pure scratch retention policy obeying BOTH GPU VRAM pressure and host memory
/// pressure so pinned `UPLOAD` (L0) and `DEFAULT` (VRAM) staging buffers drop to
/// `0` whenever either pool enters `PriorityDowngrade` or `EmergencyEvict`.
pub(crate) const fn scratch_retain_cap(
    low_vram: bool,
    vram_pressure: crate::resident::Pressure,
    host_pressure: crate::resident::Pressure,
) -> u64 {
    use crate::resident::Pressure;
    if (vram_pressure as u8) >= (Pressure::PriorityDowngrade as u8)
        || (host_pressure as u8) >= (Pressure::PriorityDowngrade as u8)
    {
        0
    } else if low_vram {
        RETAIN_CAP_LOW_VRAM
    } else {
        RETAIN_CAP_NORMAL
    }
}

/// Allocates a `DEFAULT` UAV output buffer of `dst_alloc_size` bytes for linear
/// detiled footprints, preferring pooled `HeapKind::CardMemory` placement.
fn alloc_dst_linear(host: &Host, dst_alloc_size: u64) -> Option<ID3D12Resource> {
    if let Some(placed) = crate::heaps::placed_buffer(
        &host.device,
        HeapKind::CardMemory,
        HostPool::Upload,
        dst_alloc_size,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        return Some(placed);
    }
    host.uav_buffer(HostPool::Upload, dst_alloc_size)
}

/// Attempts to detile `jobs` from `read_bytes` into a freshly allocated `DEFAULT`
/// UAV linear buffer of `total_dst_bytes` (rounded up to [`ALIGN`]).
///
/// Returns `None` on any unsupported condition, VRAM emergency, or D3D12 error
/// so the caller falls back cleanly to CPU detiling.
pub(crate) fn detile_batch_on_gpu(
    read_bytes: &[u8],
    jobs: &[SubresourceJob],
    total_dst_bytes: u64,
) -> Option<ID3D12Resource> {
    if !is_enabled() || total_dst_bytes < MIN_GPU_DETILE_BYTES {
        return None;
    }

    let vram_pressure = crate::resident::vram_pressure();
    let host_pressure = crate::resident::host_memory_pressure();
    if vram_pressure == crate::resident::Pressure::EmergencyEvict {
        if let Some(detiler) = global_detiler_if_init() {
            detiler.trim_idle_scratch(0);
        }
        GPU_DETILE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let low_vram = crate::low_vram::is_active();
    let max_job_bytes = if low_vram {
        MAX_JOB_BYTES_LOW_VRAM
    } else {
        MAX_JOB_BYTES_NORMAL
    };
    let dst_alloc_size = total_dst_bytes.checked_next_multiple_of(ALIGN)?;
    if dst_alloc_size > max_job_bytes || dst_alloc_size > u64::from(u32::MAX) - 16 {
        GPU_DETILE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let (trim_base, trim_end, params) = finalize_batch_jobs(jobs, max_job_bytes)?;
    let src_window = read_bytes.get(trim_base as usize..trim_end as usize)?;

    let host = crate::host::host()?;
    let detiler = global_detiler(host)?;
    let dst_linear = alloc_dst_linear(host, dst_alloc_size)?;

    let retain_cap = scratch_retain_cap(low_vram, vram_pressure, host_pressure);

    if !detiler.dispatch_batch(src_window, &dst_linear, &params, retain_cap) {
        GPU_DETILE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    GPU_DETILE_BATCHES.fetch_add(1, Ordering::Relaxed);
    GPU_DETILE_SUBRESOURCES.fetch_add(params.len() as u64, Ordering::Relaxed);
    GPU_DETILE_BYTES.fetch_add(total_dst_bytes, Ordering::Relaxed);
    Some(dst_linear)
}

/// Reads back `[offset .. offset + len)` from a GPU-detiled `DEFAULT` buffer on
/// the live host device (used only if `loaded::level_image` is called before drain).
pub(crate) fn readback_gpu_upload(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
) -> Option<Vec<u8>> {
    let host = crate::host::host()?;
    let detiler = global_detiler(host)?;
    detiler.readback_range(buffer, offset, len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pegasus_formats::texture::{Desc, Dimension, Layout, Swizzle};

    const HLSL_SOURCE: &str = include_str!("../../../../shaders/detile/gpu_detile.hlsl");

    /// Exact Rust port of `spread4` from `shaders/detile/gpu_detile.hlsl`.
    fn hlsl_spread4(mut v: u32) -> u32 {
        v &= 0xF;
        v = (v | (v << 2)) & 0x33;
        v = (v | (v << 1)) & 0x55;
        v
    }

    /// Exact Rust port of `micro_offset_256b` from `shaders/detile/gpu_detile.hlsl`.
    fn hlsl_micro_offset_256b(x: u32, y: u32, bpe_log2: u32, is_display: u32) -> u32 {
        if is_display == 0 {
            match bpe_log2 {
                4 => ((y & 3) << 4) | ((x & 3) << 6),
                3 => ((x & 1) << 3) | ((y & 3) << 4) | (((x >> 1) & 3) << 6),
                2 => ((x & 3) << 2) | ((y & 7) << 4) | (((x >> 2) & 1) << 7),
                1 => ((x & 7) << 1) | ((y & 7) << 4) | (((x >> 3) & 1) << 7),
                _ => (x & 15) | ((y & 15) << 4),
            }
        } else {
            match bpe_log2 {
                4 => {
                    ((x & 1) << 4) | ((y & 1) << 5) | (((x >> 1) & 1) << 6) | (((y >> 1) & 1) << 7)
                }
                3 => {
                    ((x & 1) << 3) | ((y & 1) << 4) | (((x >> 1) & 3) << 5) | (((y >> 1) & 1) << 7)
                }
                2 => {
                    ((x & 3) << 2) | ((y & 3) << 4) | (((x >> 2) & 1) << 6) | (((y >> 2) & 1) << 7)
                }
                1 => ((x & 7) << 1) | ((y & 7) << 4) | (((x >> 3) & 1) << 7),
                _ => {
                    (x & 7)
                        | (((y >> 1) & 1) << 3)
                        | ((y & 1) << 4)
                        | (((y >> 2) & 1) << 5)
                        | (((x >> 3) & 1) << 6)
                        | (((y >> 3) & 1) << 7)
                }
            }
        }
    }

    /// Exact Rust port of `compute_tiled_offset` from `shaders/detile/gpu_detile.hlsl`.
    fn hlsl_compute_tiled_offset(p: &DetileParams, x: u32, y: u32) -> u32 {
        let gx = x + p.tail_x;
        let gy = y + p.tail_y;

        let micro_elems_log2 = 8 - p.bpe_log2;
        let x_micro_bits = (micro_elems_log2 + 1) >> 1;
        let y_micro_bits = micro_elems_log2 >> 1;
        let macro_pairs = (p.tile_log2 - 8) >> 1;
        let x_shift = x_micro_bits + macro_pairs;
        let y_shift = y_micro_bits + macro_pairs;

        let tile_x = gx >> x_shift;
        let tile_y = gy >> y_shift;
        let tile_off = (tile_y * p.tiles_x + tile_x) << p.tile_log2;

        let x_local = gx & ((1u32 << x_shift) - 1);
        let y_local = gy & ((1u32 << y_shift) - 1);

        let micro_off = hlsl_micro_offset_256b(x_local, y_local, p.bpe_log2, p.is_display);
        let mx = x_local >> x_micro_bits;
        let my = y_local >> y_micro_bits;
        let macro_off = (hlsl_spread4(my) << 8) | (hlsl_spread4(mx) << 9);

        p.src_base_offset + tile_off + macro_off + micro_off
    }

    fn load_u32(buf: &[u8], off: u32) -> u32 {
        let i = (off & !3) as usize;
        u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])
    }

    fn store_u32(buf: &mut [u8], off: u32, val: u32) {
        let i = (off & !3) as usize;
        buf[i..i + 4].copy_from_slice(&val.to_le_bytes());
    }

    /// Executes the exact `gpu_detile.hlsl` `main()` thread loop on CPU buffers.
    fn emulate_hlsl_dispatch(src: &[u8], dst: &mut [u8], p: &DetileParams) {
        for y in 0..p.height_elems {
            let dst_row_base = p.dst_base_offset + y * p.dst_row_pitch;
            for wx in 0..p.work_width {
                match p.bpe_log2 {
                    4 => {
                        let s = hlsl_compute_tiled_offset(p, wx, y);
                        let d = dst_row_base + (wx << 4);
                        for k in 0..4u32 {
                            store_u32(dst, d + k * 4, load_u32(src, s + k * 4));
                        }
                    }
                    3 => {
                        let s = hlsl_compute_tiled_offset(p, wx, y);
                        let d = dst_row_base + (wx << 3);
                        for k in 0..2u32 {
                            store_u32(dst, d + k * 4, load_u32(src, s + k * 4));
                        }
                    }
                    2 => {
                        let s = hlsl_compute_tiled_offset(p, wx, y);
                        store_u32(dst, dst_row_base + (wx << 2), load_u32(src, s));
                    }
                    1 => {
                        let x0 = wx << 1;
                        let packed = if (x0 + 2) <= p.width_elems
                            && (p.tail_x & 1) == 0
                            && (p.src_base_offset & 3) == 0
                        {
                            load_u32(src, hlsl_compute_tiled_offset(p, x0, y))
                        } else {
                            let off0 = hlsl_compute_tiled_offset(p, x0, y);
                            let w0 = load_u32(src, off0 & !3);
                            let lo = (w0 >> ((off0 & 2) * 8)) & 0xFFFF;
                            let hi = if (x0 + 1) < p.width_elems {
                                let off1 = hlsl_compute_tiled_offset(p, x0 + 1, y);
                                let w1 = load_u32(src, off1 & !3);
                                (w1 >> ((off1 & 2) * 8)) & 0xFFFF
                            } else {
                                0
                            };
                            lo | (hi << 16)
                        };
                        store_u32(dst, dst_row_base + (wx << 2), packed);
                    }
                    _ => {
                        let x0 = wx << 2;
                        let packed = if (x0 + 4) <= p.width_elems
                            && (p.tail_x & 3) == 0
                            && (p.src_base_offset & 3) == 0
                        {
                            load_u32(src, hlsl_compute_tiled_offset(p, x0, y))
                        } else {
                            let mut acc = 0u32;
                            for k in 0..4u32 {
                                let xk = x0 + k;
                                if xk < p.width_elems {
                                    let offk = hlsl_compute_tiled_offset(p, xk, y);
                                    let wk = load_u32(src, offk & !3);
                                    let byte_val = (wk >> ((offk & 3) * 8)) & 0xFF;
                                    acc |= byte_val << (k * 8);
                                }
                            }
                            acc
                        };
                        store_u32(dst, dst_row_base + (wx << 2), packed);
                    }
                }
            }
        }
    }

    /// Deterministic non-repeating byte pattern so any single-byte addressing error fails.
    fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for chunk in out.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bytes = state.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        out
    }

    fn full_mip_count(w: u32, h: u32) -> u32 {
        (32 - w.max(h).leading_zeros()).min(16)
    }

    #[test]
    fn failed_signal_or_registration_keeps_submitted_resources_out_of_pool() {
        use std::sync::Arc;
        for (signal, completed) in [(false, false), (true, false), (true, true)] {
            let owner = Arc::new(());
            let mut held = None;
            let retired = retire_submission(
                owner.clone(),
                signal,
                || completed,
                |lease| held = Some(lease),
            );
            assert_eq!(retired, signal && completed);
            assert_eq!(Arc::strong_count(&owner), if retired { 1 } else { 2 });
            drop(held);
            assert_eq!(Arc::strong_count(&owner), 1);
        }
    }

    #[test]
    fn gpu_detile_dxil_is_signed_valid_and_wave_agnostic() {
        assert!(
            GPU_DETILE_DXIL.len() >= 20,
            "DXIL too small: {}",
            GPU_DETILE_DXIL.len()
        );
        assert_eq!(
            &GPU_DETILE_DXIL[0..4],
            b"DXBC",
            "GPU_DETILE_DXIL must carry valid DXBC container magic"
        );
        assert!(
            GPU_DETILE_DXIL[4..20].iter().any(|&b| b != 0),
            "GPU_DETILE_DXIL must carry a non-zero dxil.dll validator digest"
        );
        assert!(
            !HLSL_SOURCE.contains("[WaveSize"),
            "gpu_detile.hlsl must stay strictly wave-agnostic (no [WaveSize])"
        );
        assert!(
            !HLSL_SOURCE.contains("ResourceDescriptorHeap"),
            "gpu_detile.hlsl must stay self-contained without 1M/2M descriptor heap indexing"
        );

        // Verify both compute-queue Enhanced Buffer Barriers satisfy D3D12 compute rules.
        use pegasus_framegraph::hazard::{BufferBarrierDesc, is_valid_buffer_barrier};
        let pre_dispatch = BufferBarrierDesc {
            sync_before: D3D12_BARRIER_SYNC_COPY.0 as u32,
            sync_after: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            access_before: D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32,
            access_after: D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32,
        };
        let post_dispatch = BufferBarrierDesc {
            sync_before: D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32,
            sync_after: D3D12_BARRIER_SYNC_COPY.0 as u32,
            access_before: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32,
            access_after: D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32,
        };
        assert!(is_valid_buffer_barrier(pre_dispatch, true, false));
        assert!(is_valid_buffer_barrier(post_dispatch, true, false));
    }

    #[test]
    fn kill_switch_and_eligibility_fallback_matrix() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some(" 0 ")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some("no")));
        assert!(!parse_enabled(Some("disabled")));

        // Supported 2D non-XOR swizzles.
        for (sw, expect) in [
            (Swizzle::SW_256B_S, Some((8, 0))),
            (Swizzle::SW_256B_D, Some((8, 1))),
            (Swizzle::SW_4KB_S, Some((12, 0))),
            (Swizzle::SW_4KB_D, Some((12, 1))),
            (Swizzle::SW_64KB_S, Some((16, 0))),
            (Swizzle::SW_64KB_D, Some((16, 1))),
            (Swizzle::LINEAR, None),
            (Swizzle::SW_64KB_S_X, None),
            (Swizzle::SW_4KB_S_X, None),
            (Swizzle::SW_64KB_S_T, None),
        ] {
            let layout = Layout::new(&Desc {
                swizzle: sw,
                dimension: Dimension::Tex2d,
                element_bytes: 16,
                block: 4,
                samples: 1,
                mips: 1,
                width: 256,
                height: 256,
                depth: 1,
            })
            .unwrap();
            assert_eq!(classify_2d_swizzle(&layout), expect, "swizzle={sw:?}");
        }

        // 3D volumes, 1D textures, and MSAA cleanly fall back (`None`).
        let vol = Layout::new(&Desc {
            swizzle: Swizzle::SW_64KB_S,
            dimension: Dimension::Tex3d,
            element_bytes: 8,
            block: 1,
            samples: 1,
            mips: 1,
            width: 32,
            height: 32,
            depth: 32,
        })
        .unwrap();
        assert_eq!(classify_2d_swizzle(&vol), None);

        let tex1d = Layout::new(&Desc {
            swizzle: Swizzle::SW_4KB_S,
            dimension: Dimension::Tex1d,
            element_bytes: 4,
            block: 1,
            samples: 1,
            mips: 1,
            width: 256,
            height: 1,
            depth: 1,
        })
        .unwrap();
        assert_eq!(classify_2d_swizzle(&tex1d), None);

        let msaa = Layout::new(&Desc {
            swizzle: Swizzle::SW_64KB_S,
            dimension: Dimension::Tex2d,
            element_bytes: 4,
            block: 1,
            samples: 4,
            mips: 1,
            width: 256,
            height: 256,
            depth: 1,
        })
        .unwrap();
        assert_eq!(classify_2d_swizzle(&msaa), None);
    }

    #[test]
    fn scratch_retain_cap_obeys_vram_and_host_memory_pressure() {
        use crate::resident::Pressure;

        // Normal & SoftCapped retain tier-appropriate scratch caps.
        for vram in [Pressure::Normal, Pressure::SoftCapped] {
            for host in [Pressure::Normal, Pressure::SoftCapped] {
                assert_eq!(scratch_retain_cap(false, vram, host), RETAIN_CAP_NORMAL);
                assert_eq!(scratch_retain_cap(true, vram, host), RETAIN_CAP_LOW_VRAM);
            }
        }

        // PriorityDowngrade or EmergencyEvict in EITHER VRAM or host memory drops retain_cap to 0.
        for low_vram in [false, true] {
            for high in [Pressure::PriorityDowngrade, Pressure::EmergencyEvict] {
                assert_eq!(scratch_retain_cap(low_vram, high, Pressure::Normal), 0);
                assert_eq!(scratch_retain_cap(low_vram, Pressure::Normal, high), 0);
                assert_eq!(scratch_retain_cap(low_vram, high, high), 0);
            }
        }
    }

    #[test]
    fn reference_hlsl_bit_exact_parity_across_all_bpe_swizzles_mips_npot_and_arrays() {
        struct Case {
            label: &'static str,
            swizzle: Swizzle,
            element_bytes: u32,
            block: u32,
            width: u32,
            height: u32,
            depth: u32,
            mips: u32,
        }

        let mut cases: Vec<Case> = Vec::new();

        // 1. Exhaustive matrix across ALL 5 element sizes (1, 2, 4, 8, 16 B) and ALL
        //    supported thin 2D swizzles (SW_256B_S/D, SW_4KB_S/D, SW_64KB_S/D) covering
        //    tail mips down to 1x1, odd/NPOT dimensions, and multi-slice arrays.
        for swizzle in [
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_64KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_D,
        ] {
            for &bpe in &[1u32, 2, 4, 8, 16] {
                let block = if bpe >= 8 { 4 } else { 1 };
                // Tail-only & tiny dimensions (1x1, 2x2, 4x4).
                for &(w, h) in &[(1, 1), (2, 2), (4, 4), (3, 5), (7, 13)] {
                    cases.push(Case {
                        label: "tiny_and_odd",
                        swizzle,
                        element_bytes: bpe,
                        block,
                        width: w,
                        height: h,
                        depth: 1,
                        mips: full_mip_count(w, h),
                    });
                }
                // Full mip chain with multi-slice 2D array (3 slices, odd NPOT).
                cases.push(Case {
                    label: "full_chain_array",
                    swizzle,
                    element_bytes: bpe,
                    block,
                    width: 131,
                    height: 77,
                    depth: 3,
                    mips: full_mip_count(131, 77),
                });
            }
        }

        // 2. Uncompressed 8B & 16B (block=1, e.g. RGBA16F / RGBA32F) + BCn 1920x1080 & 1024x1024.
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
            for &bpe in &[8u32, 16] {
                cases.push(Case {
                    label: "uncompressed_wide",
                    swizzle,
                    element_bytes: bpe,
                    block: 1,
                    width: 67,
                    height: 53,
                    depth: 2,
                    mips: full_mip_count(67, 53),
                });
                cases.push(Case {
                    label: "npot_1920x1080_bcn",
                    swizzle,
                    element_bytes: bpe,
                    block: 4,
                    width: 1920,
                    height: 1080,
                    depth: 1,
                    mips: full_mip_count(1920, 1080),
                });
                cases.push(Case {
                    label: "large_1024x1024_bcn",
                    swizzle,
                    element_bytes: bpe,
                    block: 4,
                    width: 1024,
                    height: 1024,
                    depth: 1,
                    mips: full_mip_count(1024, 1024),
                });
            }
            // 6-face cubemap (multi-slice 2D array) BC7 + RGBA8.
            cases.push(Case {
                label: "cubemap_bc7",
                swizzle,
                element_bytes: 16,
                block: 4,
                width: 256,
                height: 256,
                depth: 6,
                mips: full_mip_count(256, 256),
            });
            cases.push(Case {
                label: "npot_1920x1080_r8",
                swizzle,
                element_bytes: 1,
                block: 1,
                width: 1920,
                height: 1080,
                depth: 1,
                mips: 1,
            });
        }

        let mut total_subresources = 0usize;
        for (idx, c) in cases.iter().enumerate() {
            let layout = Layout::new(&Desc {
                swizzle: c.swizzle,
                dimension: Dimension::Tex2d,
                element_bytes: c.element_bytes,
                block: c.block,
                samples: 1,
                mips: c.mips,
                width: c.width,
                height: c.height,
                depth: c.depth,
            })
            .expect("valid test layout");

            let tiled = fill_pattern(layout.size as usize, idx as u64 + 1);
            let mut padded_src = tiled.clone();
            padded_src.resize(padded_src.len().next_multiple_of(16), 0);

            let mut jobs = Vec::new();
            let mut metas = Vec::new();
            let mut dst_cursor = 0u64;
            for slice in 0..layout.slices {
                for mip_idx in 0..layout.desc.mips {
                    let mip = &layout.mips[mip_idx as usize];
                    let active_row = mip.width * layout.desc.element_bytes;
                    let row_pitch = active_row.next_multiple_of(256);
                    dst_cursor = dst_cursor.next_multiple_of(ALIGN);
                    let job = plan_subresource_job(
                        &layout,
                        mip_idx,
                        slice,
                        0,
                        tiled.len() as u64,
                        dst_cursor,
                        row_pitch,
                        mip.height,
                    )
                    .expect("supported 2D job");
                    let fp_bytes = u64::from(mip.height.saturating_sub(1)) * u64::from(row_pitch)
                        + u64::from(active_row);
                    metas.push((
                        mip_idx, slice, dst_cursor, row_pitch, active_row, mip.height,
                    ));
                    jobs.push(job);
                    dst_cursor += fp_bytes;
                }
            }

            let dst_alloc = dst_cursor.next_multiple_of(ALIGN) as usize;
            let (trim_base, trim_end, params) =
                finalize_batch_jobs(&jobs, u64::MAX).expect("finalize");
            let mut src_win = padded_src[trim_base as usize..trim_end as usize].to_vec();
            src_win.resize(src_win.len().next_multiple_of(16), 0);

            let mut gpu_linear = vec![0xAAu8; dst_alloc];
            for p in &params {
                emulate_hlsl_dispatch(&src_win, &mut gpu_linear, p);
            }

            for &(mip_idx, slice, dst_off, row_pitch, active_row, rows) in &metas {
                let mut cpu_linear = vec![0xAAu8; (rows as usize) * (row_pitch as usize)];
                layout
                    .detile(
                        &tiled,
                        mip_idx,
                        slice,
                        &mut cpu_linear,
                        row_pitch as usize,
                        (rows as usize) * (row_pitch as usize),
                    )
                    .expect("cpu detile");

                for y in 0..rows as usize {
                    let g_off = dst_off as usize + y * row_pitch as usize;
                    let c_off = y * row_pitch as usize;
                    assert_eq!(
                        &gpu_linear[g_off..g_off + active_row as usize],
                        &cpu_linear[c_off..c_off + active_row as usize],
                        "mismatch in case {} ({:?} bpe={} blk={} {}x{}x{} mip={} slice={} row={})",
                        c.label,
                        c.swizzle,
                        c.element_bytes,
                        c.block,
                        c.width,
                        c.height,
                        c.depth,
                        mip_idx,
                        slice,
                        y
                    );
                }
                total_subresources += 1;
            }
        }
        assert!(
            total_subresources >= 400,
            "expected exhaustive parity sweep, ran {total_subresources} subresources"
        );
    }

    #[test]
    fn partial_read_rebasing_matches_full_layout_bit_exact() {
        let layout = Layout::new(&Desc {
            swizzle: Swizzle::SW_64KB_S,
            dimension: Dimension::Tex2d,
            element_bytes: 16,
            block: 4,
            samples: 1,
            mips: 9,
            width: 512,
            height: 512,
            depth: 4,
        })
        .unwrap();
        let full_tiled = fill_pattern(layout.size as usize, 0xCAFE_BABE);

        // Simulate a partial storage read covering only slice 2, mip 1 (non-zero offset).
        let (start, stop) = span_of(&layout, 1, 2);
        let partial_bytes = &full_tiled[start as usize..stop as usize];
        let mip = &layout.mips[1];
        let active_row = mip.width * layout.desc.element_bytes;
        let row_pitch = active_row.next_multiple_of(256);

        let job = plan_subresource_job(
            &layout,
            1,
            2,
            start,
            partial_bytes.len() as u64,
            0,
            row_pitch,
            mip.height,
        )
        .expect("partial read job");
        let (trim_base, trim_end, params) = finalize_batch_jobs(&[job], u64::MAX).unwrap();
        let mut src_win = partial_bytes[trim_base as usize..trim_end as usize].to_vec();
        src_win.resize(src_win.len().next_multiple_of(16), 0);

        let mut gpu_out = vec![0u8; (mip.height * row_pitch).next_multiple_of(512) as usize];
        emulate_hlsl_dispatch(&src_win, &mut gpu_out, &params[0]);

        let mut cpu_out = vec![0u8; (mip.height * row_pitch) as usize];
        layout
            .detile(
                &full_tiled,
                1,
                2,
                &mut cpu_out,
                row_pitch as usize,
                (mip.height * row_pitch) as usize,
            )
            .unwrap();

        for y in 0..mip.height as usize {
            let off = y * row_pitch as usize;
            assert_eq!(
                &gpu_out[off..off + active_row as usize],
                &cpu_out[off..off + active_row as usize],
                "partial read row {y} mismatch"
            );
        }
    }

    /// Hardware D3D12 compute dispatch parity test (run serialized by Coordinator on RTX 5090).
    ///
    /// Uploads console-tiled bytes to D3D12, dispatches `GPU_DETILE_DXIL` with
    /// Enhanced Barriers, reads back the linear UAV buffer, and asserts exact
    /// `BLAKE3` and byte-for-byte parity against `pegasus_formats::texture::Layout::detile`
    /// across all element sizes (1/2/4/8/16 B), `SW_4KB_S` + `SW_64KB_S`, tail mips
    /// down to 1x1, odd/NPOT dimensions, 1024x1024, and multi-slice 2D arrays.
    /// Also validates a `DIRECT` queue `CopyTextureRegion` from the GPU-detiled
    /// `DEFAULT` UAV buffer into a Texture2D with zero D3D12 debug errors.
    #[test]
    #[ignore = "Live D3D12 GPU compute test; Coordinator runs serialized on RTX 5090"]
    fn gpu_detile_live_d3d12_bit_exact_parity() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_MESSAGE, D3D12_MESSAGE_SEVERITY_CORRUPTION,
            D3D12_MESSAGE_SEVERITY_ERROR, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_SUBRESOURCE_FOOTPRINT,
            D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_LOCATION_0,
            D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            D3D12CreateDevice, D3D12GetDebugInterface, ID3D12Debug, ID3D12InfoQueue,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

        // SAFETY: isolated `--ignored` hardware GPU test.
        let (device, info_queue) = unsafe {
            let mut dbg: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut dbg).is_ok()
                && let Some(dbg) = dbg
            {
                dbg.EnableDebugLayer();
            }
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev)
                .expect("D3D12 hardware device");
            let dev = dev.expect("hardware device");
            let iq = dev.cast::<ID3D12InfoQueue>().ok();
            (dev, iq)
        };

        let detiler = GpuDetiler::new(&device, 2, false).expect("GpuDetiler::new");

        let matrix: &[(&str, Swizzle, u32, u32, u32, u32, u32)] = &[
            ("1b_4kb_odd_chain", Swizzle::SW_4KB_S, 1, 1, 19, 13, 2),
            ("1b_64kb_npot", Swizzle::SW_64KB_S, 1, 1, 333, 197, 1),
            ("2b_4kb_odd_chain", Swizzle::SW_4KB_S, 2, 1, 37, 29, 2),
            ("2b_64kb_npot", Swizzle::SW_64KB_S, 2, 1, 257, 131, 1),
            ("4b_4kb_odd_chain", Swizzle::SW_4KB_S, 4, 1, 67, 53, 3),
            ("4b_64kb_1920x1080", Swizzle::SW_64KB_S, 4, 1, 1920, 1080, 1),
            ("8b_4kb_bc1_chain", Swizzle::SW_4KB_S, 8, 4, 131, 77, 2),
            ("8b_64kb_bc1_1024", Swizzle::SW_64KB_S, 8, 4, 1024, 1024, 1),
            ("16b_4kb_bc7_tail", Swizzle::SW_4KB_S, 16, 4, 19, 15, 2),
            (
                "16b_64kb_bc7_1920x1080",
                Swizzle::SW_64KB_S,
                16,
                4,
                1920,
                1080,
                1,
            ),
            ("16b_64kb_bc7_cube", Swizzle::SW_64KB_S, 16, 4, 256, 256, 6),
            (
                "16b_64kb_bc7_1024",
                Swizzle::SW_64KB_S,
                16,
                4,
                1024,
                1024,
                1,
            ),
            ("1b_64kb_1x1", Swizzle::SW_64KB_S, 1, 1, 1, 1, 1),
            ("2b_64kb_3x5", Swizzle::SW_64KB_S, 2, 1, 3, 5, 1),
            ("16b_4kb_4x4", Swizzle::SW_4KB_S, 16, 4, 4, 4, 1),
        ];

        for (idx, &(label, swizzle, bpe, block, w, h, depth)) in matrix.iter().enumerate() {
            let mips = full_mip_count(w, h);
            let layout = Layout::new(&Desc {
                swizzle,
                dimension: Dimension::Tex2d,
                element_bytes: bpe,
                block,
                samples: 1,
                mips,
                width: w,
                height: h,
                depth,
            })
            .expect("layout");
            let tiled = fill_pattern(layout.size as usize, 0x1000 + idx as u64);

            let mut jobs = Vec::new();
            let mut metas = Vec::new();
            let mut dst_cursor = 0u64;
            for slice in 0..layout.slices {
                for mip_idx in 0..layout.desc.mips {
                    let mip = &layout.mips[mip_idx as usize];
                    let active_row = mip.width * bpe;
                    let row_pitch = active_row.next_multiple_of(256);
                    dst_cursor = dst_cursor.next_multiple_of(ALIGN);
                    let job = plan_subresource_job(
                        &layout,
                        mip_idx,
                        slice,
                        0,
                        tiled.len() as u64,
                        dst_cursor,
                        row_pitch,
                        mip.height,
                    )
                    .expect("job");
                    let fp_bytes = u64::from(mip.height.saturating_sub(1)) * u64::from(row_pitch)
                        + u64::from(active_row);
                    metas.push((
                        mip_idx, slice, dst_cursor, row_pitch, active_row, mip.height,
                    ));
                    jobs.push(job);
                    dst_cursor += fp_bytes;
                }
            }

            let dst_alloc = dst_cursor.next_multiple_of(ALIGN);
            let dst_buf = create_committed_buffer(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                dst_alloc,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
                false,
            )
            .expect("dst UAV buffer");

            let (trim_base, trim_end, params) = finalize_batch_jobs(&jobs, u64::MAX).unwrap();
            assert!(
                detiler.dispatch_batch(
                    &tiled[trim_base as usize..trim_end as usize],
                    &dst_buf,
                    &params,
                    RETAIN_CAP_NORMAL,
                ),
                "GPU detile dispatch failed for {label}"
            );

            let gpu_bytes = detiler
                .readback_range(&dst_buf, 0, dst_alloc)
                .expect("readback");

            for &(mip_idx, slice, dst_off, row_pitch, active_row, rows) in &metas {
                let mut cpu_linear = vec![0u8; (rows as usize) * (row_pitch as usize)];
                layout
                    .detile(
                        &tiled,
                        mip_idx,
                        slice,
                        &mut cpu_linear,
                        row_pitch as usize,
                        (rows as usize) * (row_pitch as usize),
                    )
                    .expect("cpu detile");

                let mut gpu_hasher = blake3::Hasher::new();
                let mut cpu_hasher = blake3::Hasher::new();
                for y in 0..rows as usize {
                    let g_off = dst_off as usize + y * row_pitch as usize;
                    let c_off = y * row_pitch as usize;
                    let g_row = &gpu_bytes[g_off..g_off + active_row as usize];
                    let c_row = &cpu_linear[c_off..c_off + active_row as usize];
                    gpu_hasher.update(g_row);
                    cpu_hasher.update(c_row);
                }
                assert_eq!(
                    gpu_hasher.finalize(),
                    cpu_hasher.finalize(),
                    "BLAKE3 mismatch on live GPU for {label} mip={mip_idx} slice={slice}"
                );
            }

            // Cross-queue CopyTextureRegion verification (matches Host::mips_send contract).
            if label == "4b_64kb_1920x1080" {
                unsafe {
                    let dq: ID3D12CommandQueue = device
                        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                            ..Default::default()
                        })
                        .expect("direct queue");
                    let da: ID3D12CommandAllocator = device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                        .expect("direct alloc");
                    let dl: ID3D12GraphicsCommandList = device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None)
                        .expect("direct list");
                    let df: ID3D12Fence = device
                        .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                        .expect("direct fence");
                    let ev = CreateEventW(None, false, false, None).expect("event");

                    let tex_desc = D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(w),
                        Height: h,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        ..Default::default()
                    };
                    let mut tex: Option<ID3D12Resource> = None;
                    device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                ..Default::default()
                            },
                            D3D12_HEAP_FLAG_NONE,
                            &tex_desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut tex,
                        )
                        .expect("tex2d");
                    let tex = tex.expect("tex2d");

                    let (_, _, dst_off, row_pitch, _, _) = metas[0];
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&tex),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: 0,
                        },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&dst_buf),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: dst_off,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                    Width: w,
                                    Height: h,
                                    Depth: 1,
                                    RowPitch: row_pitch,
                                },
                            },
                        },
                    };
                    dl.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    dl.Close().expect("close");
                    let closed: ID3D12CommandList = dl.cast().unwrap();
                    dq.ExecuteCommandLists(&[Some(closed)]);
                    dq.Signal(&df, 1).expect("signal");
                    assert!(wait_for_fence(&df, 1, ev), "direct CopyTextureRegion wait");
                    let _ = CloseHandle(ev);
                }
            }
        }

        if let Some(iq) = info_queue {
            // SAFETY: querying debug layer error count on this test device.
            unsafe {
                let n = iq.GetNumStoredMessages();
                let mut errors = Vec::new();
                for i in 0..n {
                    let mut len = 0usize;
                    if iq.GetMessage(i, None, &mut len).is_ok() && len > 0 {
                        let mut buf = vec![0u64; len.div_ceil(size_of::<u64>())];
                        let ptr: *mut D3D12_MESSAGE = buf.as_mut_ptr().cast();
                        if iq.GetMessage(i, Some(ptr), &mut len).is_ok() {
                            let msg = &*ptr;
                            if msg.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                                || msg.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                            {
                                let raw = std::slice::from_raw_parts(
                                    msg.pDescription,
                                    msg.DescriptionByteLength,
                                );
                                let text = String::from_utf8_lossy(raw);
                                errors.push(format!(
                                    "[id={:?}] {}",
                                    msg.ID,
                                    text.trim_end_matches('\0')
                                ));
                            }
                        }
                    }
                }
                assert!(
                    errors.is_empty(),
                    "D3D12 debug layer reported errors:\n{}",
                    errors.join("\n")
                );
            }
        }
    }
}
