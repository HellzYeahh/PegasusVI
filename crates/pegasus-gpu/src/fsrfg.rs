//! PegasusVI AMD FSR Frame Generation backend (FSR 3.1 / FSR 4 via `crate::ffx`).
//!
//! Drives AMD's frame-interpolation API directly on the host graphics command list
//! without replacing the swap chain (`NO_SWAPCHAIN_CONTEXT_NOTIFY`), issuing
//! Configure -> PrepareV2 -> Generate in strict per-frame sequence with optional
//! HUD-less color exclusion (`crate::hudless`).

use std::ffi::c_void;
use std::sync::atomic::{self, Ordering};

use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::Interface;

use crate::ffx;

const FLAG_MV_DISPLAY_RES: u32 = 1 << 1;
const FLAG_MV_JITTERED: u32 = 1 << 2;
const FLAG_DEPTH_INVERTED: u32 = 1 << 3;
const FLAG_HDR_COLOR: u32 = 1 << 5;
const FLAG_NO_SWAPCHAIN_NOTIFY: u32 = 1 << 3;

/// FidelityFX Frame Generation SDK header version (4.0.2).
const FFX_FG_SDK_VERSION: u32 = (4 << 22) | 2;
const TRANSFER_FN_SRGB: u32 = 0;
const TRANSFER_FN_SCRGB: u32 = 2;

#[repr(C)]
struct FgCreateDesc {
    header: ffx::FfxHeader,
    create_flags: u32,
    display_dims: [u32; 2],
    max_render_dims: [u32; 2],
    backbuffer_fmt: u32,
}

#[repr(C)]
struct FgCreateVersionDesc {
    header: ffx::FfxHeader,
    header_version: u32,
}

#[repr(C)]
struct FgConfigureDesc {
    header: ffx::FfxHeader,
    dxgi_swapchain: *mut c_void,
    present_cb: *const c_void,
    present_cb_ctx: *mut c_void,
    gen_cb: *const c_void,
    gen_cb_ctx: *mut c_void,
    is_enabled: bool,
    async_compute: bool,
    hudless: ffx::FfxResource,
    dispatch_flags: u32,
    present_only_gen: bool,
    viewport_rect: [i32; 4],
    frame_id: u64,
}

#[repr(C)]
struct FgPrepareV2Desc {
    header: ffx::FfxHeader,
    frame_id: u64,
    dispatch_flags: u32,
    cmd_list: *mut c_void,
    render_dims: [u32; 2],
    jitter_px: [f32; 2],
    mv_scale: [f32; 2],
    delta_ms: f32,
    reset: bool,
    clip_near: f32,
    clip_far: f32,
    fov_y_rad: f32,
    view_space_meters: f32,
    depth: ffx::FfxResource,
    motion_vectors: ffx::FfxResource,
    cam_pos: [f32; 3],
    cam_up: [f32; 3],
    cam_right: [f32; 3],
    cam_forward: [f32; 3],
}

#[repr(C)]
struct FgDispatchDesc {
    header: ffx::FfxHeader,
    cmd_list: *mut c_void,
    present_color: ffx::FfxResource,
    outputs: [ffx::FfxResource; 4],
    num_outputs: u32,
    reset: bool,
    transfer_fn: u32,
    luminance_nits: [f32; 2],
    viewport_rect: [i32; 4],
    frame_id: u64,
}

#[repr(C)]
#[derive(Default)]
struct FgGpuMemory {
    total_bytes: u64,
    aliasable_bytes: u64,
}

#[repr(C)]
struct FgGpuMemoryQuery {
    header: ffx::FfxHeader,
    out_usage: *mut FgGpuMemory,
}

const _ABI_CHECK: () = {
    assert!(std::mem::size_of::<ffx::FfxResource>() == 48);
    assert!(std::mem::size_of::<FgCreateDesc>() == 40);
    assert!(std::mem::size_of::<FgConfigureDesc>() == 144);
    assert!(std::mem::size_of::<FgPrepareV2Desc>() == 232);
    assert!(std::mem::size_of::<FgDispatchDesc>() == 312);
};

fn is_scrgb_hdr(fmt: dxgi::DXGI_FORMAT) -> bool {
    fmt == dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
}

/// Encodes FSR frame-generation context creation flags from current upscaler input properties.
pub(crate) fn flags(
    reversed_z: bool,
    jittered_mv: bool,
    display_res_mv: bool,
    color_fmt: dxgi::DXGI_FORMAT,
) -> u32 {
    let mut bits = 0u32;
    if reversed_z {
        bits |= FLAG_DEPTH_INVERTED;
    }
    if jittered_mv {
        bits |= FLAG_MV_JITTERED;
    }
    if display_res_mv {
        bits |= FLAG_MV_DISPLAY_RES;
    }
    if is_scrgb_hdr(color_fmt) {
        bits |= FLAG_HDR_COLOR;
    }
    bits
}

/// Live FidelityFX frame-generation context synchronized under `dlssfg`'s presentation lock.
pub(crate) struct FsrFgContext {
    raw: ffx::Context,
    frame_counter: atomic::AtomicU64,
    pub(crate) provider: String, // active FFX FG provider version
    pub(crate) memory: u64,      // GPU memory footprint in bytes
}
pub(crate) use FsrFgContext as Context;

// SAFETY: FidelityFX context handle is accessed exclusively under `dlssfg` mutex synchronization.
unsafe impl Send for FsrFgContext {}
unsafe impl Sync for FsrFgContext {}

impl Drop for FsrFgContext {
    fn drop(&mut self) {
        let Some(table) = ffx::table() else { return };
        // SAFETY: valid handle whose referencing command lists have retired on GPU.
        let rc = unsafe { (table.destroy)(&mut self.raw, std::ptr::null()) };
        if rc != ffx::OK {
            tracing::warn!(
                rc,
                "pegasus fsrfg: failed to destroy FidelityFX frame-gen context"
            );
        }
    }
}

/// Per-frame inputs required to generate one interpolated FSR frame.
pub(crate) struct FsrFgFrame<'a> {
    pub swap_chain: *mut c_void,                    // host IDXGISwapChain*
    pub depth: &'a d3d12::ID3D12Resource,           // scene depth copy
    pub vectors: &'a d3d12::ID3D12Resource,         // scene motion vectors copy
    pub picture: &'a d3d12::ID3D12Resource,         // native presented color surface
    pub output: &'a d3d12::ID3D12Resource,          // interpolated output UAV target
    pub size: [u32; 2],                             // output width & height
    pub format: dxgi::DXGI_FORMAT,                  // swap surface DXGI format
    pub render: [u32; 2],                           // internal render width & height
    pub jitter: [f32; 2],                           // subpixel camera jitter
    pub vectors_scale: [f32; 2],                    // motion vector pixel scale
    pub planes: [f32; 2],                           // [near, far] clip distances
    pub fov: f32,                                   // vertical FOV in radians
    pub frame_ms: f32,                              // frame delta in milliseconds
    pub reset: bool,                                // temporal history reset flag
    pub position: [f32; 3],                         // world camera origin
    pub up: [f32; 3],                               // world camera up axis
    pub right: [f32; 3],                            // world camera right axis
    pub forward: [f32; 3],                          // world camera forward axis
    pub hudless: Option<&'a d3d12::ID3D12Resource>, // optional pre-HUD color snapshot
}
pub(crate) use FsrFgFrame as Frame;

impl FsrFgContext {
    /// Creates an AMD FidelityFX frame-generation context for the given display & render bounds.
    pub(crate) fn make(
        display_dims: [u32; 2],
        fmt: dxgi::DXGI_FORMAT,
        render_cap: [u32; 2],
        create_flags: u32,
    ) -> Result<Self, String> {
        let table = ffx::table().ok_or_else(|| String::from("FidelityFX runtime unavailable"))?;
        let mut backend =
            ffx::dx12_backend().ok_or_else(|| String::from("host D3D12 device unavailable"))?;
        let mut ver_desc = FgCreateVersionDesc {
            header: ffx::FfxHeader {
                kind: ffx::CREATE_FRAMEGENERATION_VERSION,
                next: &mut backend.header,
            },
            header_version: FFX_FG_SDK_VERSION,
        };
        let mut create_desc = FgCreateDesc {
            header: ffx::FfxHeader {
                kind: ffx::CREATE_FRAMEGENERATION,
                next: &mut ver_desc.header,
            },
            create_flags,
            display_dims,
            max_render_dims: render_cap,
            backbuffer_fmt: ffx::surface_format(fmt),
        };
        let mut raw_ctx: ffx::Context = std::ptr::null_mut();
        // SAFETY: stack-pinned descriptor chain remains live across `ffxCreateContext`.
        let rc = unsafe { (table.create)(&mut raw_ctx, &mut create_desc.header, std::ptr::null()) };
        if rc != ffx::OK || raw_ctx.is_null() {
            return Err(format!("ffxCreateContext(FG) failed with code {rc}"));
        }
        let provider = ffx::provider(&mut raw_ctx).unwrap_or_else(|| String::from("?"));
        let mut usage = FgGpuMemory::default();
        let mut mem_q = FgGpuMemoryQuery {
            header: ffx::FfxHeader::of_kind(ffx::QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE),
            out_usage: &mut usage,
        };
        // SAFETY: valid initialized context and writable memory-usage query.
        let memory = if unsafe { (table.query)(&mut raw_ctx, &mut mem_q.header) } == ffx::OK {
            usage.total_bytes
        } else {
            0
        };
        Ok(Context {
            raw: raw_ctx,
            frame_counter: atomic::AtomicU64::new(0),
            provider,
            memory,
        })
    }

    /// Records Configure, PrepareV2, and FrameGeneration dispatch into `cmd_list`.
    pub(crate) fn generate(
        &self,
        cmd_list: &d3d12::ID3D12GraphicsCommandList,
        params: &Frame,
    ) -> Result<(), String> {
        let table = ffx::table().ok_or_else(|| String::from("FidelityFX runtime unavailable"))?;
        let frame_id = self.frame_counter.fetch_add(1, Ordering::Relaxed);
        let rect = [0i32, 0, params.size[0] as i32, params.size[1] as i32];
        let mut ctx_handle = self.raw;

        let cfg = FgConfigureDesc {
            header: ffx::FfxHeader::of_kind(ffx::CONFIGURE_FRAMEGENERATION),
            dxgi_swapchain: params.swap_chain,
            present_cb: std::ptr::null(),
            present_cb_ctx: std::ptr::null_mut(),
            gen_cb: std::ptr::null(),
            gen_cb_ctx: std::ptr::null_mut(),
            is_enabled: true,
            async_compute: false,
            hudless: params.hudless.map_or(ffx::FfxResource::NONE, |tex| {
                ffx::resource(tex, ffx::STATE_COMPUTE_READ)
            }),
            dispatch_flags: FLAG_NO_SWAPCHAIN_NOTIFY,
            present_only_gen: false,
            viewport_rect: rect,
            frame_id,
        };
        // SAFETY: valid context and stack-live configure descriptor.
        let rc = unsafe { (table.configure)(&mut ctx_handle, &cfg.header) };
        if rc != ffx::OK {
            return Err(format!("ffxConfigure(FG) failed with code {rc}"));
        }

        let prep = FgPrepareV2Desc {
            header: ffx::FfxHeader::of_kind(ffx::DISPATCH_FRAMEGENERATION_PREPARE_V2),
            frame_id,
            dispatch_flags: FLAG_NO_SWAPCHAIN_NOTIFY,
            cmd_list: cmd_list.as_raw(),
            render_dims: params.render,
            jitter_px: params.jitter,
            mv_scale: params.vectors_scale.map(|s| if s == 0.0 { 1.0 } else { s }),
            delta_ms: params.frame_ms,
            reset: params.reset,
            clip_near: params.planes[0],
            clip_far: params.planes[1],
            fov_y_rad: params.fov,
            view_space_meters: 0.0,
            depth: ffx::resource(params.depth, ffx::STATE_COMPUTE_READ),
            motion_vectors: ffx::resource(params.vectors, ffx::STATE_COMPUTE_READ),
            cam_pos: params.position,
            cam_up: params.up,
            cam_right: params.right,
            cam_forward: params.forward,
        };
        // SAFETY: valid open command list, context, and live depth/MV textures.
        let rc = unsafe { (table.dispatch)(&mut ctx_handle, &prep.header) };
        if rc != ffx::OK {
            return Err(format!("ffxDispatch(FG PrepareV2) failed with code {rc}"));
        }

        let mut output_slots = [ffx::FfxResource::NONE; 4];
        output_slots[0] = ffx::resource(params.output, ffx::STATE_UNORDERED_ACCESS);
        let scrgb = is_scrgb_hdr(params.format);
        let gen_desc = FgDispatchDesc {
            header: ffx::FfxHeader::of_kind(ffx::DISPATCH_FRAMEGENERATION),
            cmd_list: cmd_list.as_raw(),
            present_color: ffx::resource(params.picture, ffx::STATE_COMPUTE_READ),
            outputs: output_slots,
            num_outputs: 1,
            reset: params.reset,
            transfer_fn: if scrgb {
                TRANSFER_FN_SCRGB
            } else {
                TRANSFER_FN_SRGB
            },
            luminance_nits: if scrgb { [0.0, 80.0] } else { [0.0, 0.0] },
            viewport_rect: rect,
            frame_id,
        };
        // SAFETY: valid open command list, context, and live color/output surfaces.
        let rc = unsafe { (table.dispatch)(&mut ctx_handle, &gen_desc.header) };
        if rc != ffx::OK {
            return Err(format!("ffxDispatch(FG Generate) failed with code {rc}"));
        }
        Ok(())
    }
}
