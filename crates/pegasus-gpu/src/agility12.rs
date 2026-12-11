//! DirectX 12 Agility SDK `1.621.0` runtime capability probing and raw COM bindings for
//! `ID3D12GraphicsCommandList11` (Fence Barriers Tier 1/2) and
//! `ID3D12GraphicsCommandList12` (native batched Async Commands:
//! `CopyBufferRegions`, `CopyTextureRegions`, `CopyResources`, `FillBuffers`,
//! `ClearTextureSubresources`, `ResolveSubresourceRegionAsync`), plus
//! `D3D12_FEATURE_D3D12_OPTIONS22` (`Max1DDispatchSize`, `CreateByteOffsetViews`,
//! `ShaderExecutionReorderingActuallyReorders`), `D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS`,
//! and `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL`.
//!
//! Every capability is probed at device creation via `CheckFeatureSupport` and
//! every command-list cast goes through `IUnknown::QueryInterface`, gracefully
//! falling back to legacy D3D12 methods on older drivers or runtimes.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_GROUP, D3D12_BOX, D3D12_CLEAR_FLAGS, D3D12_COMMAND_LIST_TYPE,
    D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_FEATURE, D3D12_FENCE_FLAGS, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_QUERY_TYPE,
    D3D12_RESOLVE_MODE, D3D12_TILE_COPY_FLAGS, D3D12_TILE_REGION_SIZE,
    D3D12_TILED_RESOURCE_COORDINATE, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList,
    ID3D12GraphicsCommandList10_Vtbl, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, IUnknown_Vtbl, Interface};

/// `D3D12_FEATURE_FENCE_BARRIERS = 59` (Agility 1.620.2).
const D3D12_FEATURE_FENCE_BARRIERS: D3D12_FEATURE = D3D12_FEATURE(59);
/// `D3D12_FEATURE_ASYNC_COMMANDS = 63` (Agility 1.620.2).
const D3D12_FEATURE_ASYNC_COMMANDS: D3D12_FEATURE = D3D12_FEATURE(63);
/// `D3D12_FEATURE_D3D12_OPTIONS22 = 65` (Agility 1.620.2).
const D3D12_FEATURE_D3D12_OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS = 72` (Agility 1.621.0).
const D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS: D3D12_FEATURE = D3D12_FEATURE(72);
/// `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL = 81` (Agility 1.621.0).
const D3D12_FEATURE_UAV_OF_DEPTH_STENCIL: D3D12_FEATURE = D3D12_FEATURE(81);

/// `D3D12_FENCE_FLAG_ALLOW_COMMAND_LIST_BARRIERS = 0x8` (Tier 1 within-queue command-list fence barriers).
pub(crate) const D3D12_FENCE_FLAG_ALLOW_COMMAND_LIST_BARRIERS: D3D12_FENCE_FLAGS =
    D3D12_FENCE_FLAGS(0x8);
/// `D3D12_FENCE_FLAG_ALLOW_QUEUE_AND_CPU_SYNC = 0x10` (Tier 2 cross-queue & CPU sync).
pub(crate) const D3D12_FENCE_FLAG_ALLOW_QUEUE_AND_CPU_SYNC: D3D12_FENCE_FLAGS =
    D3D12_FENCE_FLAGS(0x10);

/// `D3D12_ASYNC_COMMANDS_IMPL_NATIVE = 2`.
pub(crate) const ASYNC_COMMANDS_IMPL_NATIVE: u32 = 2;

/// `IID_ID3D12GraphicsCommandList11` (`823aee5b-c932-4b15-b4c4-4a28e7c34dea`).
pub(crate) const IID_ID3D12_GRAPHICS_COMMAND_LIST11: GUID =
    GUID::from_u128(0x823aee5b_c932_4b15_b4c4_4a28e7c34dea);

/// `IID_ID3D12GraphicsCommandList12` (`9524ea5e-c1b0-4fe5-a203-a75abc5d8e3a`).
pub(crate) const IID_ID3D12_GRAPHICS_COMMAND_LIST12: GUID =
    GUID::from_u128(0x9524ea5e_c1b0_4fe5_a203_a75abc5d8e3a);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3D12_FEATURE_DATA_FENCE_BARRIERS {
    node_index: u32,
    command_list_type: D3D12_COMMAND_LIST_TYPE,
    fence_barriers_tier: u32,
    support_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3D12_FEATURE_DATA_ASYNC_COMMANDS {
    impl_kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3D12_FEATURE_DATA_D3D12_OPTIONS22 {
    ser_actually_reorders: i32,
    create_byte_offset_views_supported: i32,
    max_1d_dispatch_size: u32,
    max_1d_dispatch_mesh_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS {
    max_groupshared_cs: u32,
    max_groupshared_as: u32,
    max_groupshared_ms: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL {
    uav_of_depth_stencil_supported: i32,
    d32s8_interleaved: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_CLEAR_DATA {
    pub(crate) uints: [u32; 4],
}

pub(crate) const D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE: u32 = 0;
pub(crate) const D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE: u32 = 1;
pub(crate) const D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_BUFFER: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_TEXTURE_COPY_REGION {
    pub(crate) dest_x: u32,
    pub(crate) dest_y: u32,
    pub(crate) dest_z: u32,
    pub(crate) source_box: *const D3D12_BOX,
}

// SAFETY: `source_box` is `null` in `FULL_SUBRESOURCE_REGION` (immutable static).
unsafe impl Sync for D3D12_TEXTURE_COPY_REGION {}

pub(crate) static FULL_SUBRESOURCE_REGION: D3D12_TEXTURE_COPY_REGION = D3D12_TEXTURE_COPY_REGION {
    dest_x: 0,
    dest_y: 0,
    dest_z: 0,
    source_box: std::ptr::null(),
};

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_TEXTURE_TEXTURE_COPY_DESC {
    pub(crate) dest: *mut c_void,
    pub(crate) dest_subresource_index: u32,
    pub(crate) source: *mut c_void,
    pub(crate) source_subresource_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_BUFFER_TEXTURE_COPY_DESC {
    pub(crate) buffer: *mut c_void,
    pub(crate) texture: *mut c_void,
    pub(crate) subresource_index: u32,
    pub(crate) placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union D3D12_TEXTURE_COPY_DESC_0 {
    pub(crate) texture_texture_copy: D3D12_TEXTURE_TEXTURE_COPY_DESC,
    pub(crate) buffer_texture_copy: D3D12_BUFFER_TEXTURE_COPY_DESC,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_TEXTURE_COPY_DESC {
    pub(crate) desc_type: u32,
    pub(crate) num_regions: u32,
    pub(crate) copy_regions: *const D3D12_TEXTURE_COPY_REGION,
    pub(crate) u: D3D12_TEXTURE_COPY_DESC_0,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_CLEAR_TEXTURE_DESC {
    pub(crate) texture: *mut c_void,
    pub(crate) subresource_index: u32,
    pub(crate) clear_value: D3D12_CLEAR_DATA,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) region: *const D3D12_BOX,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_FILL_BUFFER_DESC {
    pub(crate) buffer: *mut c_void,
    pub(crate) offset: u64,
    pub(crate) fill_value: D3D12_CLEAR_DATA,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) raw_pattern_size_in_bytes: u32,
    pub(crate) repeat_count: u32,
}

#[repr(C)]
struct ID3D12GraphicsCommandList11_Vtbl {
    base__: ID3D12GraphicsCommandList10_Vtbl,
    WaitBarrier: unsafe extern "system" fn(
        this: *mut c_void,
        num_barrier_groups: u32,
        barrier_groups: *const D3D12_BARRIER_GROUP,
        num_fences: u32,
        fences: *const *mut c_void,
        fence_values: *const u64,
    ),
    SignalBarrier: unsafe extern "system" fn(
        this: *mut c_void,
        num_barrier_groups: u32,
        barrier_groups: *const D3D12_BARRIER_GROUP,
        fence: *mut c_void,
        fence_value: u64,
    ),
}

#[repr(C)]
struct ID3D12GraphicsCommandList12_Vtbl {
    base__: ID3D12GraphicsCommandList11_Vtbl,
    CopyBufferRegions: unsafe extern "system" fn(
        this: *mut c_void,
        num_regions: u32,
        dest_buffers: *const *mut c_void,
        dest_offsets: *const u64,
        source_buffers: *const *mut c_void,
        source_offsets: *const u64,
        sizes: *const u64,
    ),
    CopyTextureRegions: unsafe extern "system" fn(
        this: *mut c_void,
        num_copy_descs: u32,
        copy_descs: *const D3D12_TEXTURE_COPY_DESC,
    ),
    CopyResources: unsafe extern "system" fn(
        this: *mut c_void,
        num_source_dest_pairs: u32,
        dest_resources: *const *mut c_void,
        source_resources: *const *mut c_void,
    ),
    CopyTilesAsync: unsafe extern "system" fn(
        this: *mut c_void,
        tiled_resource: *mut c_void,
        tile_region_start_coordinate: *const D3D12_TILED_RESOURCE_COORDINATE,
        tile_region_size: *const D3D12_TILE_REGION_SIZE,
        buffer: *mut c_void,
        buffer_offset: u64,
        flags: D3D12_TILE_COPY_FLAGS,
    ),
    ResolveSubresourceRegionAsync: unsafe extern "system" fn(
        this: *mut c_void,
        dest_resource: *mut c_void,
        dest_subresource: u32,
        dest_x: u32,
        dest_y: u32,
        source_resource: *mut c_void,
        source_subresource: u32,
        source_rect: *const RECT,
        format: DXGI_FORMAT,
        resolve_mode: D3D12_RESOLVE_MODE,
    ),
    ResolveQueryDataAsync: unsafe extern "system" fn(
        this: *mut c_void,
        query_heap: *mut c_void,
        query_type: D3D12_QUERY_TYPE,
        start_index: u32,
        num_queries: u32,
        dest_buffer: *mut c_void,
        dest_offset: u64,
    ),
    ClearBoundDepthStencilView: unsafe extern "system" fn(
        this: *mut c_void,
        clear_flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        num_regions: u32,
        regions: *const D3D12_BOX,
    ),
    ClearBoundRenderTargetViews: unsafe extern "system" fn(
        this: *mut c_void,
        render_target_mask: u32,
        clear_values: *const D3D12_CLEAR_DATA,
        num_regions: *const u32,
        regions: *const *const D3D12_BOX,
    ),
    ClearTextureSubresources: unsafe extern "system" fn(
        this: *mut c_void,
        num_clear_descs: u32,
        clear_descs: *const D3D12_CLEAR_TEXTURE_DESC,
    ),
    FillBuffers: unsafe extern "system" fn(
        this: *mut c_void,
        num_fill_descs: u32,
        fill_descs: *const D3D12_FILL_BUFFER_DESC,
    ),
}

/// Probed Agility SDK `1.621.0` capabilities on the active D3D12 device.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Caps {
    pub(crate) fence_barriers_direct: u32,
    pub(crate) fence_barriers_compute: u32,
    pub(crate) fence_barriers_copy: u32,
    pub(crate) fence_barriers_flags: u32,
    pub(crate) async_commands_impl: u32,
    pub(crate) ser_actually_reorders: bool,
    pub(crate) create_byte_offset_views: bool,
    pub(crate) max_1d_dispatch_size: u32,
    pub(crate) max_1d_dispatch_mesh_size: u32,
    pub(crate) max_groupshared_cs: u32,
    pub(crate) max_groupshared_as: u32,
    pub(crate) max_groupshared_ms: u32,
    pub(crate) uav_of_depth_stencil: bool,
    pub(crate) d32s8_interleaved: bool,
}

static CAPS: OnceLock<Caps> = OnceLock::new();

/// Telemetry counters: `[buf_batches, buf_regions, tex_batches, tex_descs, res_batches, res_pairs, wide_1d_dispatches, native_depth_uavs]`.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Queries Agility SDK `1.621.0` capabilities once at device creation.
pub(crate) fn init(device: &ID3D12Device) -> Caps {
    *CAPS.get_or_init(|| {
        let mut caps = Caps::default();
        let query_fb = |ty: D3D12_COMMAND_LIST_TYPE| -> (u32, u32) {
            let mut data = D3D12_FEATURE_DATA_FENCE_BARRIERS {
                node_index: 0,
                command_list_type: ty,
                fence_barriers_tier: 0,
                support_flags: 0,
            };
            // SAFETY: valid D3D12 device and output struct matching D3D12_FEATURE_FENCE_BARRIERS (59).
            let ok = unsafe {
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_FENCE_BARRIERS,
                        (&raw mut data).cast(),
                        std::mem::size_of::<D3D12_FEATURE_DATA_FENCE_BARRIERS>() as u32,
                    )
                    .is_ok()
            };
            if ok {
                (data.fence_barriers_tier, data.support_flags)
            } else {
                (0, 0)
            }
        };
        let (d_tier, d_flags) = query_fb(D3D12_COMMAND_LIST_TYPE_DIRECT);
        let (c_tier, _) = query_fb(D3D12_COMMAND_LIST_TYPE_COMPUTE);
        let (x_tier, _) = query_fb(D3D12_COMMAND_LIST_TYPE_COPY);
        caps.fence_barriers_direct = d_tier;
        caps.fence_barriers_compute = c_tier;
        caps.fence_barriers_copy = x_tier;
        caps.fence_barriers_flags = d_flags;

        let mut ac = D3D12_FEATURE_DATA_ASYNC_COMMANDS::default();
        // SAFETY: valid D3D12 device and output struct matching D3D12_FEATURE_ASYNC_COMMANDS (63).
        if unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_ASYNC_COMMANDS,
                    (&raw mut ac).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_ASYNC_COMMANDS>() as u32,
                )
                .is_ok()
        } {
            caps.async_commands_impl = ac.impl_kind;
        }

        let mut o22 = D3D12_FEATURE_DATA_D3D12_OPTIONS22::default();
        // SAFETY: valid D3D12 device and output struct matching D3D12_FEATURE_D3D12_OPTIONS22 (65).
        if unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS22,
                    (&raw mut o22).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS22>() as u32,
                )
                .is_ok()
        } {
            caps.ser_actually_reorders = o22.ser_actually_reorders != 0;
            caps.create_byte_offset_views = o22.create_byte_offset_views_supported != 0;
            caps.max_1d_dispatch_size = o22.max_1d_dispatch_size;
            caps.max_1d_dispatch_mesh_size = o22.max_1d_dispatch_mesh_size;
        }

        let mut vgs = D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS::default();
        // SAFETY: valid D3D12 device and output struct matching D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS (72).
        if unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_VARIABLE_GROUPSHARED_LIMITS,
                    (&raw mut vgs).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS>() as u32,
                )
                .is_ok()
        } {
            caps.max_groupshared_cs = vgs.max_groupshared_cs;
            caps.max_groupshared_as = vgs.max_groupshared_as;
            caps.max_groupshared_ms = vgs.max_groupshared_ms;
        }

        let mut uod = D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL::default();
        // SAFETY: valid D3D12 device and output struct matching D3D12_FEATURE_UAV_OF_DEPTH_STENCIL (81).
        if unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_UAV_OF_DEPTH_STENCIL,
                    (&raw mut uod).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL>() as u32,
                )
                .is_ok()
        } {
            caps.uav_of_depth_stencil = uod.uav_of_depth_stencil_supported != 0;
            caps.d32s8_interleaved = uod.d32s8_interleaved != 0;
        }

        tracing::info!(
            fb_direct = caps.fence_barriers_direct,
            fb_compute = caps.fence_barriers_compute,
            fb_copy = caps.fence_barriers_copy,
            fb_flags = caps.fence_barriers_flags,
            async_cmds = caps.async_commands_impl,
            ser_reorders = caps.ser_actually_reorders,
            byte_offset_views = caps.create_byte_offset_views,
            max_1d_dispatch = caps.max_1d_dispatch_size,
            max_1d_mesh = caps.max_1d_dispatch_mesh_size,
            max_gs_cs = caps.max_groupshared_cs,
            uav_depth = caps.uav_of_depth_stencil,
            d32s8_interleaved = caps.d32s8_interleaved,
            cl12_enabled = crate::perf_flags::opt_cl12_async(),
            wide_1d_enabled = crate::perf_flags::opt_wide_dispatch_1d(),
            uav_depth_enabled = caps.uav_of_depth_stencil && crate::perf_flags::opt_uav_depth(),
            "host device: Agility 1.621.0 capabilities"
        );
        caps
    })
}

#[inline]
pub(crate) fn caps() -> Caps {
    CAPS.get().copied().unwrap_or_default()
}

/// True when `D3D12_FEATURE_ASYNC_COMMANDS == NATIVE (2)` and `PEGASUS_CL12_ASYNC` is enabled.
#[inline]
pub(crate) fn cl12_async_enabled() -> bool {
    caps().async_commands_impl == ASYNC_COMMANDS_IMPL_NATIVE && crate::perf_flags::opt_cl12_async()
}

/// True when `D3D12_FEATURE_UAV_OF_DEPTH_STENCIL` is supported and `PEGASUS_UAV_DEPTH` is enabled.
#[inline]
pub(crate) fn uav_of_depth_stencil_enabled() -> bool {
    caps().uav_of_depth_stencil && crate::perf_flags::opt_uav_depth()
}

#[inline]
pub(crate) fn record_native_depth_uav() {
    STATS[7].fetch_add(1, Ordering::Relaxed);
}

/// Effective 1D dispatch X group limit (`Max1DDispatchSize` when `OPTIONS22` and
/// `PEGASUS_WIDE_DISPATCH_1D` are active, else legacy `65_535`).
#[inline]
pub(crate) fn max_1d_dispatch_size() -> u32 {
    if crate::perf_flags::opt_wide_dispatch_1d() {
        caps().max_1d_dispatch_size.max(crate::indirect::PART)
    } else {
        crate::indirect::PART
    }
}

/// True when `OPTIONS22.Max1DDispatchSize` can execute all `OVER` 1D dispatches
/// (`<= 262,140` groups in X, `y == 1 && z == 1`) in a single `ExecuteIndirect`
/// without GPU clamping or 4-way splitting.
#[inline]
pub(crate) fn wide_1d_dispatch_on() -> bool {
    max_1d_dispatch_size() >= crate::indirect::SPLIT * crate::indirect::PART
}

#[inline]
pub(crate) fn record_wide_1d_dispatch() {
    STATS[6].fetch_add(1, Ordering::Relaxed);
}

/// Emits a periodic summary of Agility 1.621.0 CL12, OPTIONS22 & native depth UAV utilization when active.
pub(crate) fn report_line(frames: f64) {
    let [bb, br, tb, td, rb, rp, w1d] =
        [0, 1, 2, 3, 4, 5, 6].map(|i| STATS[i].swap(0, Ordering::Relaxed));
    let ndu = STATS[7].load(Ordering::Relaxed);
    if (bb | tb | rb | w1d | ndu) == 0 {
        return;
    }
    tracing::info!(
        "agility 1.621.0: CL12 CopyBufferRegions {:.1} calls ({:.1} regions/f), CopyTextureRegions {:.1} calls ({:.1} descs/f), CopyResources {:.1} calls ({:.1} pairs/f), wide 1D dispatches {:.1}/f, native depth UAVs {}",
        bb as f64 / frames,
        br as f64 / frames,
        tb as f64 / frames,
        td as f64 / frames,
        rb as f64 / frames,
        rp as f64 / frames,
        w1d as f64 / frames,
        ndu,
    );
}

/// RAII wrapper around a raw `ID3D12GraphicsCommandList11` COM pointer.
pub(crate) struct CommandList11 {
    ptr: *mut c_void,
}

impl CommandList11 {
    pub(crate) fn from_list(list: &ID3D12GraphicsCommandList) -> Option<Self> {
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: `list` is a live COM object; `QueryInterface` addrefs `out` on `S_OK`.
        let hr = unsafe { list.query(&IID_ID3D12_GRAPHICS_COMMAND_LIST11, &mut out) };
        if hr.is_ok() && !out.is_null() {
            Some(Self { ptr: out })
        } else {
            None
        }
    }

    #[inline]
    unsafe fn vtbl(&self) -> &'static ID3D12GraphicsCommandList11_Vtbl {
        unsafe { &*(*(self.ptr as *const *const ID3D12GraphicsCommandList11_Vtbl)) }
    }

    pub(crate) unsafe fn signal_barrier(
        &self,
        groups: &[D3D12_BARRIER_GROUP],
        fence: &ID3D12Fence,
        value: u64,
    ) {
        unsafe {
            (self.vtbl().SignalBarrier)(
                self.ptr,
                groups.len() as u32,
                if groups.is_empty() {
                    std::ptr::null()
                } else {
                    groups.as_ptr()
                },
                fence.as_raw(),
                value,
            );
        }
    }

    pub(crate) unsafe fn wait_barrier(
        &self,
        groups: &[D3D12_BARRIER_GROUP],
        fences: &[*mut c_void],
        values: &[u64],
    ) {
        debug_assert_eq!(fences.len(), values.len());
        unsafe {
            (self.vtbl().WaitBarrier)(
                self.ptr,
                groups.len() as u32,
                if groups.is_empty() {
                    std::ptr::null()
                } else {
                    groups.as_ptr()
                },
                fences.len() as u32,
                fences.as_ptr(),
                values.as_ptr(),
            );
        }
    }
}

impl Drop for CommandList11 {
    fn drop(&mut self) {
        // SAFETY: balanced `Release` matching `QueryInterface` in `from_list`.
        unsafe {
            let vtbl = &*(*(self.ptr as *const *const IUnknown_Vtbl));
            (vtbl.Release)(self.ptr);
        }
    }
}

/// RAII wrapper around a raw `ID3D12GraphicsCommandList12` COM pointer.
pub(crate) struct CommandList12 {
    ptr: *mut c_void,
}

impl CommandList12 {
    pub(crate) fn from_list(list: &ID3D12GraphicsCommandList) -> Option<Self> {
        if !cl12_async_enabled() {
            return None;
        }
        let mut out: *mut c_void = std::ptr::null_mut();
        // SAFETY: `list` is a live COM object; `QueryInterface` addrefs `out` on `S_OK`.
        let hr = unsafe { list.query(&IID_ID3D12_GRAPHICS_COMMAND_LIST12, &mut out) };
        if hr.is_ok() && !out.is_null() {
            Some(Self { ptr: out })
        } else {
            None
        }
    }

    #[inline]
    unsafe fn vtbl(&self) -> &'static ID3D12GraphicsCommandList12_Vtbl {
        unsafe { &*(*(self.ptr as *const *const ID3D12GraphicsCommandList12_Vtbl)) }
    }

    /// Dispatches a batch of disjoint buffer-to-buffer copies in one native
    /// `ID3D12GraphicsCommandList12::CopyBufferRegions` call.
    pub(crate) unsafe fn copy_buffer_regions(
        &self,
        dsts: &[*mut c_void],
        dst_offsets: &[u64],
        srcs: &[*mut c_void],
        src_offsets: &[u64],
        sizes: &[u64],
    ) {
        let n = sizes.len();
        if n == 0 {
            return;
        }
        debug_assert_eq!(dsts.len(), n);
        debug_assert_eq!(dst_offsets.len(), n);
        debug_assert_eq!(srcs.len(), n);
        debug_assert_eq!(src_offsets.len(), n);
        unsafe {
            (self.vtbl().CopyBufferRegions)(
                self.ptr,
                n as u32,
                dsts.as_ptr(),
                dst_offsets.as_ptr(),
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                sizes.as_ptr(),
            );
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(n as u64, Ordering::Relaxed);
    }

    /// Dispatches a batch of independent texture copies in one native
    /// `ID3D12GraphicsCommandList12::CopyTextureRegions` call.
    ///
    /// **Driver invariant (NVIDIA `621.47` / Agility `1.620.2`):** For
    /// `BUFFER_TO_TEXTURE` descriptors, each `CopyTextureRegions` call MUST
    /// contain at most one descriptor per unique destination `ID3D12Resource`
    /// (passing multiple subresources of the same texture in one batch corrupts
    /// earlier subresources silently on `621.47`).
    pub(crate) unsafe fn copy_texture_regions(&self, regions: &[D3D12_TEXTURE_COPY_DESC]) {
        if regions.is_empty() {
            return;
        }
        unsafe {
            (self.vtbl().CopyTextureRegions)(self.ptr, regions.len() as u32, regions.as_ptr());
        }
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(regions.len() as u64, Ordering::Relaxed);
    }

    /// Dispatches a batch of independent whole-resource copies in one native
    /// `ID3D12GraphicsCommandList12::CopyResources` call.
    pub(crate) unsafe fn copy_resources(&self, dsts: &[*mut c_void], srcs: &[*mut c_void]) {
        let n = dsts.len();
        if n == 0 {
            return;
        }
        debug_assert_eq!(srcs.len(), n);
        unsafe {
            (self.vtbl().CopyResources)(self.ptr, n as u32, dsts.as_ptr(), srcs.as_ptr());
        }
        STATS[4].fetch_add(1, Ordering::Relaxed);
        STATS[5].fetch_add(n as u64, Ordering::Relaxed);
    }
}

impl Drop for CommandList12 {
    fn drop(&mut self) {
        // SAFETY: balanced `Release` matching `QueryInterface` in `from_list`.
        unsafe {
            let vtbl = &*(*(self.ptr as *const *const IUnknown_Vtbl));
            (vtbl.Release)(self.ptr);
        }
    }
}

/// Reusable thread-local SOA staging arrays for `CopyBufferRegions` so hot
/// copy-queue and card-sync submissions perform zero heap allocations per send.
#[derive(Default)]
pub(crate) struct BufferCopyBatch {
    pub(crate) dsts: Vec<*mut c_void>,
    pub(crate) dst_offsets: Vec<u64>,
    pub(crate) srcs: Vec<*mut c_void>,
    pub(crate) src_offsets: Vec<u64>,
    pub(crate) sizes: Vec<u64>,
}

impl BufferCopyBatch {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.dsts.clear();
        self.dst_offsets.clear();
        self.srcs.clear();
        self.src_offsets.clear();
        self.sizes.clear();
    }

    #[inline]
    pub(crate) fn push(
        &mut self,
        dst: &ID3D12Resource,
        dst_offset: u64,
        src: &ID3D12Resource,
        src_offset: u64,
        size: u64,
    ) {
        self.dsts.push(dst.as_raw());
        self.dst_offsets.push(dst_offset);
        self.srcs.push(src.as_raw());
        self.src_offsets.push(src_offset);
        self.sizes.push(size);
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.sizes.is_empty()
    }

    #[inline]
    pub(crate) unsafe fn flush(&mut self, cl12: &CommandList12) {
        if !self.sizes.is_empty() {
            unsafe {
                cl12.copy_buffer_regions(
                    &self.dsts,
                    &self.dst_offsets,
                    &self.srcs,
                    &self.src_offsets,
                    &self.sizes,
                );
            }
            self.dsts.clear();
            self.dst_offsets.clear();
            self.srcs.clear();
            self.src_offsets.clear();
            self.sizes.clear();
        }
    }
}

thread_local! {
    static BUF_BATCH: RefCell<BufferCopyBatch> = RefCell::new(BufferCopyBatch::default());
    static TEX_BATCH: RefCell<Vec<D3D12_TEXTURE_COPY_DESC>> = const { RefCell::new(Vec::new()) };
}

/// Executes `f` with a cleared thread-local [`BufferCopyBatch`].
#[inline]
pub(crate) fn with_buffer_batch<R>(f: impl FnOnce(&mut BufferCopyBatch) -> R) -> R {
    BUF_BATCH.with(|cell| {
        let mut batch = cell.borrow_mut();
        batch.clear();
        let out = f(&mut batch);
        batch.clear();
        out
    })
}

/// Executes `f` with a cleared thread-local `Vec<D3D12_TEXTURE_COPY_DESC>`.
#[inline]
pub(crate) fn with_texture_batch<R>(f: impl FnOnce(&mut Vec<D3D12_TEXTURE_COPY_DESC>) -> R) -> R {
    TEX_BATCH.with(|cell| {
        let mut batch = cell.borrow_mut();
        batch.clear();
        let out = f(&mut batch);
        batch.clear();
        out
    })
}

/// Helper to construct a full-subresource `BUFFER_TO_TEXTURE` copy descriptor.
#[inline]
pub(crate) fn buf_to_tex_desc(
    buffer: &ID3D12Resource,
    texture: &ID3D12Resource,
    subresource_index: u32,
    placed_footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_DESC {
    D3D12_TEXTURE_COPY_DESC {
        desc_type: D3D12_TEXTURE_COPY_DESC_TYPE_BUFFER_TO_TEXTURE,
        num_regions: 1,
        copy_regions: &raw const FULL_SUBRESOURCE_REGION,
        u: D3D12_TEXTURE_COPY_DESC_0 {
            buffer_texture_copy: D3D12_BUFFER_TEXTURE_COPY_DESC {
                buffer: buffer.as_raw(),
                texture: texture.as_raw(),
                subresource_index,
                placed_footprint,
            },
        },
    }
}

/// Helper to construct a full-subresource `TEXTURE_TO_TEXTURE` copy descriptor.
#[inline]
pub(crate) fn tex_to_tex_desc(
    dest: &ID3D12Resource,
    dest_subresource_index: u32,
    source: &ID3D12Resource,
    source_subresource_index: u32,
) -> D3D12_TEXTURE_COPY_DESC {
    D3D12_TEXTURE_COPY_DESC {
        desc_type: D3D12_TEXTURE_COPY_DESC_TYPE_TEXTURE_TO_TEXTURE,
        num_regions: 1,
        copy_regions: &raw const FULL_SUBRESOURCE_REGION,
        u: D3D12_TEXTURE_COPY_DESC_0 {
            texture_texture_copy: D3D12_TEXTURE_TEXTURE_COPY_DESC {
                dest: dest.as_raw(),
                dest_subresource_index,
                source: source.as_raw(),
                source_subresource_index,
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn agility_16202_struct_layouts_match_d3d12_h() {
        assert_eq!(size_of::<D3D12_FEATURE_DATA_FENCE_BARRIERS>(), 16);
        assert_eq!(size_of::<D3D12_FEATURE_DATA_ASYNC_COMMANDS>(), 4);
        assert_eq!(size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS22>(), 16);
        assert_eq!(
            size_of::<D3D12_FEATURE_DATA_VARIABLE_GROUPSHARED_LIMITS>(),
            12
        );
        assert_eq!(size_of::<D3D12_FEATURE_DATA_UAV_OF_DEPTH_STENCIL>(), 8);
        assert_eq!(size_of::<D3D12_CLEAR_DATA>(), 16);

        assert_eq!(size_of::<D3D12_TEXTURE_COPY_REGION>(), 24);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_REGION, source_box), 16);

        assert_eq!(size_of::<D3D12_TEXTURE_TEXTURE_COPY_DESC>(), 32);
        assert_eq!(offset_of!(D3D12_TEXTURE_TEXTURE_COPY_DESC, source), 16);

        assert_eq!(size_of::<D3D12_BUFFER_TEXTURE_COPY_DESC>(), 56);
        assert_eq!(
            offset_of!(D3D12_BUFFER_TEXTURE_COPY_DESC, placed_footprint),
            24
        );

        assert_eq!(size_of::<D3D12_TEXTURE_COPY_DESC>(), 72);
        assert_eq!(align_of::<D3D12_TEXTURE_COPY_DESC>(), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_DESC, copy_regions), 8);
        assert_eq!(offset_of!(D3D12_TEXTURE_COPY_DESC, u), 16);

        assert_eq!(size_of::<D3D12_CLEAR_TEXTURE_DESC>(), 40);
        assert_eq!(offset_of!(D3D12_CLEAR_TEXTURE_DESC, region), 32);
        assert_eq!(size_of::<D3D12_FILL_BUFFER_DESC>(), 48);
        assert_eq!(offset_of!(D3D12_FILL_BUFFER_DESC, repeat_count), 40);

        // Verify vtable extension sizes: CL11 adds 2 slots over CL10; CL12 adds 10 slots over CL11.
        let ptr = size_of::<*const c_void>();
        assert_eq!(
            size_of::<ID3D12GraphicsCommandList11_Vtbl>()
                - size_of::<ID3D12GraphicsCommandList10_Vtbl>(),
            2 * ptr
        );
        assert_eq!(
            size_of::<ID3D12GraphicsCommandList12_Vtbl>()
                - size_of::<ID3D12GraphicsCommandList11_Vtbl>(),
            10 * ptr
        );
    }
}
