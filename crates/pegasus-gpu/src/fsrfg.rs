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
const TRANSFER_FN_PQ: u32 = 1;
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

/// Latches `true` if `amd_fidelityfx_framegeneration_dx12.dll` raises an SEH fault
/// (e.g. incompatible DLL on RDNA 2 / Proton) so FSR-FG degrades cleanly after one fault
/// instead of re-entering a faulting DLL across multiple frames.
static RUNTIME_FAULTED: atomic::AtomicBool = atomic::AtomicBool::new(false);

/// Returns `true` if the FidelityFX frame-generation runtime previously raised a hardware SEH fault.
#[inline]
pub(crate) fn runtime_faulted() -> bool {
    RUNTIME_FAULTED.load(Ordering::Acquire)
}

fn mark_runtime_faulted() {
    RUNTIME_FAULTED.store(true, Ordering::Release);
}

fn is_scrgb_hdr(fmt: dxgi::DXGI_FORMAT) -> bool {
    fmt == dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
}

fn is_pq_hdr(fmt: dxgi::DXGI_FORMAT, pq_color: bool) -> bool {
    pq_color && fmt == dxgi::DXGI_FORMAT_R10G10B10A2_UNORM
}

/// Resolves `(transfer_fn, min_max_luminance_nits, hdr_color_flag)` for an FSR-FG surface.
fn transfer_config(
    fmt: dxgi::DXGI_FORMAT,
    pq_color: bool,
    hdr_bounds: Option<[f32; 3]>,
) -> (u32, [f32; 2], bool) {
    if is_scrgb_hdr(fmt) {
        (TRANSFER_FN_SCRGB, [0.0, 80.0], true)
    } else if is_pq_hdr(fmt, pq_color) {
        let lum = hdr_bounds
            .filter(|[min, max, _]| {
                min.is_finite() && max.is_finite() && *min >= 0.0 && *max > *min && *max >= 100.0
            })
            .map_or([0.001, 1_000.0], |[min, max, _]| [min, max]);
        (TRANSFER_FN_PQ, lum, true)
    } else {
        (TRANSFER_FN_SRGB, [0.0, 0.0], false)
    }
}

/// Encodes FSR frame-generation context creation flags from current upscaler input properties.
pub(crate) fn flags(
    reversed_z: bool,
    jittered_mv: bool,
    display_res_mv: bool,
    color_fmt: dxgi::DXGI_FORMAT,
    pq_color: bool,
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
    if transfer_config(color_fmt, pq_color, None).2 {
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
        if self.raw.is_null() {
            return;
        }
        let Some(table) = ffx::table() else {
            self.raw = std::ptr::null_mut();
            return;
        };
        let mut raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        let rc = ffx::call_guarded("ffxDestroyContext(FG)", || {
            // SAFETY: valid handle whose referencing command lists have retired on GPU.
            unsafe { (table.destroy)(&mut raw, std::ptr::null()) }
        });
        match rc {
            Ok(ffx::OK) => {}
            Ok(code) => tracing::warn!(
                rc = code,
                "pegasus fsrfg: failed to destroy FidelityFX frame-gen context"
            ),
            Err(_) => mark_runtime_faulted(),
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
    pub pq_color: bool,                             // BT.2020 PQ HDR10 picture encoding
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

/// Clamps non-finite or non-positive frame delta times so FidelityFX Frame Generation
/// never receives `0.0`, negative, or `NaN` `frameTimeDelta` on native/first-frame transitions.
#[inline]
fn sanitize_delta_ms(frame_ms: f32) -> f32 {
    if frame_ms.is_finite() && frame_ms > 0.0 {
        frame_ms.clamp(0.1, 1000.0)
    } else {
        16.666_666
    }
}

#[inline]
fn sanitize_mv_scale(scale: [f32; 2]) -> [f32; 2] {
    scale.map(|s| if s.is_finite() && s != 0.0 { s } else { 1.0 })
}

#[inline]
fn sanitize_jitter(jitter: [f32; 2]) -> [f32; 2] {
    jitter.map(|j| if j.is_finite() { j } else { 0.0 })
}

impl FsrFgContext {
    /// Creates an AMD FidelityFX frame-generation context for the given display & render bounds.
    pub(crate) fn make(
        display_dims: [u32; 2],
        fmt: dxgi::DXGI_FORMAT,
        render_cap: [u32; 2],
        create_flags: u32,
    ) -> Result<Self, String> {
        if runtime_faulted() {
            return Err(String::from(
                "FidelityFX frame-gen disabled after prior hardware SEH fault",
            ));
        }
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
        let rc = ffx::call_guarded("ffxCreateContext(FG)", || {
            // SAFETY: stack-pinned descriptor chain remains live across `ffxCreateContext`.
            unsafe { (table.create)(&mut raw_ctx, &mut create_desc.header, std::ptr::null()) }
        })
        .map_err(|fault| {
            mark_runtime_faulted();
            format!("ffxCreateContext(FG) SEH fault: {fault}")
        })?;
        if rc != ffx::OK || raw_ctx.is_null() {
            // Older FidelityFX 3.1.x runtimes (common on RDNA 2 installs) can reject the 4.0.2
            // `CREATE_FRAMEGENERATION_VERSION` header; retry linked directly to the DX12 backend.
            create_desc.header.next = &mut backend.header;
            raw_ctx = std::ptr::null_mut();
            let retry = ffx::call_guarded("ffxCreateContext(FG fallback)", || {
                // SAFETY: `create_desc` and `backend` remain pinned on this stack frame.
                unsafe { (table.create)(&mut raw_ctx, &mut create_desc.header, std::ptr::null()) }
            })
            .map_err(|fault| {
                mark_runtime_faulted();
                format!("ffxCreateContext(FG fallback) SEH fault: {fault}")
            })?;
            if retry == ffx::OK && !raw_ctx.is_null() {
                tracing::info!(
                    first_rc = rc,
                    "pegasus fsrfg: FidelityFX FG context succeeded without 4.0.2 version tag"
                );
            } else {
                return Err(format!(
                    "ffxCreateContext(FG) failed with code {rc} (fallback {retry})"
                ));
            }
        }
        let provider = ffx::provider(&mut raw_ctx).unwrap_or_else(|| String::from("?"));
        let mut usage = FgGpuMemory::default();
        let mut mem_q = FgGpuMemoryQuery {
            header: ffx::FfxHeader::of_kind(ffx::QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE),
            out_usage: &mut usage,
        };
        let memory = if ffx::call_guarded("ffxQuery(FG memory)", || {
            // SAFETY: valid initialized context and writable memory-usage query.
            unsafe { (table.query)(&mut raw_ctx, &mut mem_q.header) }
        }) == Ok(ffx::OK)
        {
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
        if runtime_faulted() {
            return Err(String::from(
                "FidelityFX frame-gen disabled after prior hardware SEH fault",
            ));
        }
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
            // Synchronous on the graphics command list: safe across RDNA 2 (`rdna2_rt_safe`),
            // RDNA 3/4, NVIDIA, Intel, and Linux/Proton RADV without async-compute queue hazards.
            async_compute: false,
            hudless: params.hudless.map_or(ffx::FfxResource::NONE, |tex| {
                ffx::resource(tex, ffx::STATE_COMPUTE_READ)
            }),
            dispatch_flags: FLAG_NO_SWAPCHAIN_NOTIFY,
            present_only_gen: false,
            viewport_rect: rect,
            frame_id,
        };
        let rc = ffx::call_guarded("ffxConfigure(FG)", || {
            // SAFETY: valid context and stack-live configure descriptor.
            unsafe { (table.configure)(&mut ctx_handle, &cfg.header) }
        })
        .map_err(|fault| {
            mark_runtime_faulted();
            format!("ffxConfigure(FG) SEH fault: {fault}")
        })?;
        if rc != ffx::OK {
            return Err(format!("ffxConfigure(FG) failed with code {rc}"));
        }

        let prep = FgPrepareV2Desc {
            header: ffx::FfxHeader::of_kind(ffx::DISPATCH_FRAMEGENERATION_PREPARE_V2),
            frame_id,
            dispatch_flags: FLAG_NO_SWAPCHAIN_NOTIFY,
            cmd_list: cmd_list.as_raw(),
            render_dims: params.render,
            jitter_px: sanitize_jitter(params.jitter),
            mv_scale: sanitize_mv_scale(params.vectors_scale),
            delta_ms: sanitize_delta_ms(params.frame_ms),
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
        let rc = ffx::call_guarded("ffxDispatch(FG PrepareV2)", || {
            // SAFETY: valid open command list, context, and live depth/MV textures.
            unsafe { (table.dispatch)(&mut ctx_handle, &prep.header) }
        })
        .map_err(|fault| {
            mark_runtime_faulted();
            format!("ffxDispatch(FG PrepareV2) SEH fault: {fault}")
        })?;
        if rc != ffx::OK {
            return Err(format!("ffxDispatch(FG PrepareV2) failed with code {rc}"));
        }

        let mut output_slots = [ffx::FfxResource::NONE; 4];
        output_slots[0] = ffx::resource(params.output, ffx::STATE_UNORDERED_ACCESS);
        let (transfer_fn, luminance_nits, _) =
            transfer_config(params.format, params.pq_color, crate::hdr::display_info());
        let gen_desc = FgDispatchDesc {
            header: ffx::FfxHeader::of_kind(ffx::DISPATCH_FRAMEGENERATION),
            cmd_list: cmd_list.as_raw(),
            present_color: ffx::resource(params.picture, ffx::STATE_COMPUTE_READ),
            outputs: output_slots,
            num_outputs: 1,
            reset: params.reset,
            transfer_fn,
            luminance_nits,
            viewport_rect: rect,
            frame_id,
        };
        let rc = ffx::call_guarded("ffxDispatch(FG Generate)", || {
            // SAFETY: valid open command list, context, and live color/output surfaces.
            unsafe { (table.dispatch)(&mut ctx_handle, &gen_desc.header) }
        })
        .map_err(|fault| {
            mark_runtime_faulted();
            format!("ffxDispatch(FG Generate) SEH fault: {fault}")
        })?;
        if rc != ffx::OK {
            return Err(format!("ffxDispatch(FG Generate) failed with code {rc}"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_config_selects_srgb_pq_and_scrgb_cleanly() {
        // Default SDR (8-bit or 10-bit non-PQ) stays SRGB with no HDR flag.
        assert_eq!(
            transfer_config(dxgi::DXGI_FORMAT_R8G8B8A8_UNORM, false, None),
            (TRANSFER_FN_SRGB, [0.0, 0.0], false)
        );
        assert_eq!(
            transfer_config(
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                false,
                Some([0.001, 1000.0, 500.0])
            ),
            (TRANSFER_FN_SRGB, [0.0, 0.0], false)
        );
        assert_eq!(
            flags(
                true,
                true,
                false,
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                false
            ) & FLAG_HDR_COLOR,
            0
        );

        // HDR10 PQ selects TRANSFER_FN_PQ, EDID/fallback luminance bounds, and FLAG_HDR_COLOR.
        assert_eq!(
            transfer_config(
                dxgi::DXGI_FORMAT_R10G10B10A2_UNORM,
                true,
                Some([0.0005, 1400.0, 600.0])
            ),
            (TRANSFER_FN_PQ, [0.0005, 1400.0], true)
        );
        assert_eq!(
            transfer_config(dxgi::DXGI_FORMAT_R10G10B10A2_UNORM, true, None),
            (TRANSFER_FN_PQ, [0.001, 1000.0], true)
        );
        assert_ne!(
            flags(true, true, false, dxgi::DXGI_FORMAT_R10G10B10A2_UNORM, true) & FLAG_HDR_COLOR,
            0
        );

        // scRGB FP16 keeps TRANSFER_FN_SCRGB with 80-nit reference white and FLAG_HDR_COLOR.
        assert_eq!(
            transfer_config(dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT, false, None),
            (TRANSFER_FN_SCRGB, [0.0, 80.0], true)
        );
        assert_ne!(
            flags(
                false,
                false,
                false,
                dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
                false
            ) & FLAG_HDR_COLOR,
            0
        );
    }

    #[test]
    fn sanitize_delta_ms_clamps_invalid_and_extreme_values() {
        assert!((sanitize_delta_ms(16.666) - 16.666).abs() < 1e-4);
        assert!((sanitize_delta_ms(0.0) - 16.666_666).abs() < 1e-4);
        assert!((sanitize_delta_ms(-5.0) - 16.666_666).abs() < 1e-4);
        assert!((sanitize_delta_ms(f32::NAN) - 16.666_666).abs() < 1e-4);
        assert!((sanitize_delta_ms(f32::INFINITY) - 16.666_666).abs() < 1e-4);
        assert_eq!(sanitize_delta_ms(0.01), 0.1);
        assert_eq!(sanitize_delta_ms(5000.0), 1000.0);
        assert_eq!(sanitize_mv_scale([0.0, f32::NAN]), [1.0, 1.0]);
        assert_eq!(sanitize_jitter([f32::NAN, -0.25]), [0.0, -0.25]);
    }

    #[test]
    fn pq_transfer_config_rejects_malformed_edid_bounds() {
        for bad in [
            [f32::NAN, 1000.0, 400.0],
            [0.001, f32::INFINITY, 400.0],
            [-1.0, 1000.0, 400.0],
            [500.0, 400.0, 300.0],
            [0.0, 50.0, 50.0],
        ] {
            assert_eq!(
                transfer_config(dxgi::DXGI_FORMAT_R10G10B10A2_UNORM, true, Some(bad)),
                (TRANSFER_FN_PQ, [0.001, 1_000.0], true),
                "bad EDID {bad:?} must fall back to 0.001..1000 nits"
            );
        }
    }
}
