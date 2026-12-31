//! PegasusVI DLSS Ray Reconstruction G-buffer guide extractor and
//! clean-room Raw Reflections ("Beer RR") controller.
//!
//! Unpacks the title's deferred opaque render targets (diffuse albedo, packed
//! smoothness + 24-bit octahedral world normal, encoded specular F0) plus the
//! raw pre-denoiser RT reflection hit distance (when Raw Reflections is active)
//! or full-resolution Opaque `CS_SpatialFilter` specular hit-distance snapshot
//! into the guide textures required by NGX Ray Reconstruction (`diffuse`,
//! `specular`, `normal+roughness` with packed roughness in `.w`,
//! `specular_hit_distance`, plus virtual-hit-point `specular_motion_vectors`
//! and sanitized `raw_specular_radiance`), plus an optional debug inspector
//! (`PEGASUS_RR_SHOW`).

pub(crate) mod guides;
pub(crate) mod object_mvs;
pub(crate) mod raw_refl;

pub use guides::{
    DenoiserBackendKind, DenoiserGuideFlags, rr2_guide_passes, rr2_guides_active,
    rr2_guides_requested, rr2_guides_status, set_rr2_guides,
};
pub use raw_refl::{
    raw_reflections_active, raw_reflections_requested, raw_reflections_status, set_raw_reflections,
};

use std::ffi::c_void;
use std::sync::atomic::{self, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12 as d3d12;
use windows::Win32::Graphics::Dxgi::Common as dxgi;
use windows::core::{Interface, s};

use crate::barriers::{
    ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS,
    LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS,
};
use crate::host::HostList;
use crate::resource;

static TRACKING_ENABLED: atomic::AtomicBool = atomic::AtomicBool::new(false);
static GUIDE_PASS_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static HIT_DIST_BOUND_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static LOGGED_SPATIAL_HIT_DIST: atomic::AtomicBool = atomic::AtomicBool::new(false);
static LOGGED_FALLBACK_HIT_DIST: atomic::AtomicBool = atomic::AtomicBool::new(false);
static MISSING_GBUFFER_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static MISSING_CAMERA_COUNT: atomic::AtomicU64 = atomic::AtomicU64::new(0);
static DISABLED_REASON: OnceLock<String> = OnceLock::new();

fn mark_unavailable(reason: String) {
    if DISABLED_REASON.set(reason.clone()).is_ok() {
        tracing::warn!(
            reason,
            "pegasus RR guide pass disabled; falling back to DLSS SR"
        );
    }
}

#[derive(Clone)]
struct CapturedGBuffer {
    fingerprint: u64,
    surfaces: [(usize, Arc<resource::HostTexture>); 3],
    dims: [u32; 2],
    formats: [dxgi::DXGI_FORMAT; 3],
    albedo_is_srgb: bool,
    seen_frame: u64,
}

static GBUFFER_CACHE: Mutex<Vec<CapturedGBuffer>> = Mutex::new(Vec::new());
const MAX_CACHED_GBUFFERS: usize = 4;
const MAX_STALE_FRAMES: u64 = 4;

#[derive(Clone)]
struct CapturedHitDistance {
    guest_ptr: usize,
    surface: Arc<resource::HostTexture>,
    dims: [u32; 2],
    srv_format: dxgi::DXGI_FORMAT,
    seen_frame: u64,
}

static HIT_DIST_CACHE: Mutex<Option<CapturedHitDistance>> = Mutex::new(None);

/// `CS_SpatialFilter_Std` and `CS_SpatialFilter` resolve Opaque reflection `f34` into
/// `Uav s1+80` (`+320` bytes, `R16G16B16A16_FLOAT`), writing the active reflection
/// trace sub-rect `[0..trace_w, 0..trace_h]` (from `Cbv s0+1032`, e.g. `1112x624` at
/// High or `2224x1248` at Ultra) with signed world-space hit distance in `.x`
/// (`-t` for valid filtered pixels, `+t` for zero-weight neighbor fallback, `10000`
/// sentinel on miss).
const SPATIAL_FILTER_STD_HASH: &str = "63381c3250b287fa";
const SPATIAL_FILTER_HASH: &str = "ff6fdf23ce0b9048";
const SPATIAL_FILTER_F10_UAV_OFFSET: u64 = 320;
const SPATIAL_FILTER_TRACE_SRV_OFFSET: u64 = 128; // `Srv s1+32` (ray-binning tex at [trace_w, trace_h])
const SPATIAL_TRACE_CBV_OFFSET: u64 = 1032 * 4; // `Cbv s0+1032` (`+0x00`: float4(trace_w, trace_h, inv_w, inv_h))
const TEMPORAL_RESOLVE_F10_SRV_OFFSET: u64 = 64;
#[cfg(test)]
const SPATIAL_MISS_SENTINEL_CUTOFF: f32 = 9999.0;

/// Returns `true` for the two Opaque reflection spatial filter compute passes that
/// write full-res `f10` (`Uav s1+80`, byte offset `320`).
#[inline]
pub(crate) fn is_spatial_filter(shader_hash: &str) -> bool {
    matches!(shader_hash, SPATIAL_FILTER_STD_HASH | SPATIAL_FILTER_HASH)
}

/// Returns `true` for Opaque reflection temporal resolve passes that consume `f10`
/// via `Srv s1+16` (`+64` bytes, in `LAYOUT_GENERIC_READ`).
#[inline]
pub(crate) fn is_temporal_resolve_opaque(shader_hash: &str) -> bool {
    matches!(
        shader_hash,
        "71883e40620a567a" // CS_TemporalResolve2_Opaque_FrameStatistics
        | "3c9d23fa83d63d43" // CS_TemporalResolveOpaque2
        | "81c535cf85fd9fd5" // CS_TemporalResolveOpaque
        | "4031c6c05fa7ec48" // CS_TemporalResolveOpaque_FrameStatistics
    )
}

/// Returns `true` when `shader_hash` needs a post-dispatch RR hook (disabling
/// speculative indirect continuation fast-path in `draw/indirect_exec.rs`).
#[inline]
pub(crate) fn touches_shader(shader_hash: &str) -> bool {
    is_spatial_filter(shader_hash)
        || (raw_reflections_active() && is_temporal_resolve_opaque(shader_hash))
}

/// Returns `true` when `shader_hash` matches any compute-dispatch RR hook
/// (`before_compute`, `note_raytrace_vbuffer`, or `after_compute`).
/// Precomputed once per [`crate::pipeline::host::HostPipeline`] so ~99% of
/// compute dispatches skip all RR string checks with a single bool test.
#[inline]
pub(crate) fn any_compute_hook(shader_hash: &str) -> bool {
    is_spatial_filter(shader_hash)
        || is_temporal_resolve_opaque(shader_hash)
        || raytrace_vbuffer_hit_dist_offset(shader_hash).is_some()
}

/// Filters `RaytraceVBuffer_*` dispatches by user-data word `u6` (`0 = Opaque`,
/// `1 = Alpha`, `2 = Water`) so Alpha/Water never overwrite Opaque hit distance.
#[inline]
pub(crate) fn is_opaque_raytrace_vbuffer_kind(kind: Option<u32>) -> bool {
    kind == Some(0)
}

const MAX_HIT_DIST_STALE_FRAMES: u64 = 2;

/// Pipelined hit-distance freshness check allowing RAGE's 1-frame worker lookahead
/// plus F10 warming lead-in while dropping stale hit distance within ~40 ms if
/// reflections stop.
#[inline]
pub(crate) fn is_hit_distance_fresh(seen_frame: u64, cur_frame: u64) -> bool {
    cur_frame.saturating_sub(seen_frame) <= MAX_HIT_DIST_STALE_FRAMES
}

struct SpatialSnap {
    dims: [u32; 2],
    srv_format: dxgi::DXGI_FORMAT,
    resource: d3d12::ID3D12Resource,
}

// SAFETY: D3D12 committed textures are thread-safe COM objects.
unsafe impl Send for SpatialSnap {}
unsafe impl Sync for SpatialSnap {}

#[derive(Clone)]
struct CapturedSpatialHitDistance {
    snap: Arc<SpatialSnap>,
    seen_frame: u64,
}

#[derive(Default)]
struct SpatialTrack {
    cleared_frame: Option<u64>,
    cleared_list_id: u64,
    cleared_guest_ptr: usize,
    cleared_by_std: bool,
    cleared_pending_snap: bool,
    latest_snap: Option<CapturedSpatialHitDistance>,
}

static SPATIAL_TRACK: Mutex<SpatialTrack> = Mutex::new(SpatialTrack {
    cleared_frame: None,
    cleared_list_id: 0,
    cleared_guest_ptr: 0,
    cleared_by_std: false,
    cleared_pending_snap: false,
    latest_snap: None,
});

#[allow(clippy::too_many_arguments)]
fn should_preclear_spatial_f10(
    cleared_frame: Option<u64>,
    cleared_list_id: u64,
    cleared_guest_ptr: usize,
    cleared_by_std: bool,
    cleared_pending_snap: bool,
    cur_frame: u64,
    list_id: u64,
    guest_ptr: usize,
    shader_hash: &str,
) -> bool {
    if guest_ptr == 0 {
        return false;
    }
    // Same command-list recording + same guest resource: already pre-cleared for this
    // pass even if `Present` advanced `cur_frame` mid-list.
    if cleared_frame.is_some() && cleared_guest_ptr == guest_ptr && cleared_list_id == list_id {
        return false;
    }
    // `CS_SpatialFilter` running after `CS_SpatialFilter_Std` on a different list before
    // the snapshot has been taken: preserve `Std`'s tiles even across a `Present` boundary.
    if shader_hash == SPATIAL_FILTER_HASH
        && cleared_by_std
        && cleared_pending_snap
        && cleared_guest_ptr == guest_ptr
        && cleared_frame.is_some_and(|f| is_hit_distance_fresh(f, cur_frame))
    {
        return false;
    }
    true
}

fn should_snapshot_before_temporal(
    cleared_frame: Option<u64>,
    cleared_guest_ptr: usize,
    cleared_pending_snap: bool,
    cur_frame: u64,
    bound_srv_guest_ptr: usize,
) -> bool {
    bound_srv_guest_ptr != 0
        && cleared_pending_snap
        && cleared_guest_ptr == bound_srv_guest_ptr
        && cleared_frame.is_some_and(|f| is_hit_distance_fresh(f, cur_frame))
}

/// Byte offset inside compute descriptor table 1 where each `RaytraceVBuffer_*`
/// variant stores world-space `CommittedRayT()` (`-1.0f` on miss) into channel `.x`.
pub(crate) fn raytrace_vbuffer_hit_dist_offset(shader_hash: &str) -> Option<u64> {
    match shader_hash {
        "6d7fe7745ab9c6d8" // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
        | "41d9434155880e8a" // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
        | "08e50a381bf0a55d" // RaytraceVBuffer_RayBinning_ShaderBinning_Shared
        | "8e5d070d8d4793ea" // RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
        => Some(576),
        "0fa0a1fcb90a8d21" // RaytraceVBuffer_ShaderBinning
        | "381ef16494cc782d" // RaytraceVBuffer_ShaderBinning_WithFar
        => Some(544),
        _ => None,
    }
}

/// Maps a 2D float (or typeless float-compatible) hit-distance UAV format to a legal SRV format.
fn hit_dist_srv_format(fmt: dxgi::DXGI_FORMAT) -> Option<dxgi::DXGI_FORMAT> {
    Some(match fmt {
        dxgi::DXGI_FORMAT_R16_FLOAT | dxgi::DXGI_FORMAT_R16_TYPELESS => dxgi::DXGI_FORMAT_R16_FLOAT,
        dxgi::DXGI_FORMAT_R32_FLOAT | dxgi::DXGI_FORMAT_R32_TYPELESS => dxgi::DXGI_FORMAT_R32_FLOAT,
        dxgi::DXGI_FORMAT_R16G16_FLOAT | dxgi::DXGI_FORMAT_R16G16_TYPELESS => {
            dxgi::DXGI_FORMAT_R16G16_FLOAT
        }
        dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT | dxgi::DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT
        }
        dxgi::DXGI_FORMAT_R32G32_FLOAT | dxgi::DXGI_FORMAT_R32G32_TYPELESS => {
            dxgi::DXGI_FORMAT_R32G32_FLOAT
        }
        dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT | dxgi::DXGI_FORMAT_R32G32B32A32_TYPELESS => {
            dxgi::DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        _ => return None,
    })
}

/// Validates `float4(trace_w, trace_h, inv_trace_w, inv_trace_h)` from `Cbv s0+1032`
/// against the backing `f10` texture dimensions (`tex_dims`).
fn parse_spatial_active_dims(trace_rect: [f32; 4], tex_dims: [u32; 2]) -> Option<[u32; 2]> {
    if !trace_rect.iter().all(|v| v.is_finite()) {
        return None;
    }
    let w = trace_rect[0].round();
    let h = trace_rect[1].round();
    if w < 1.0
        || h < 1.0
        || w > f32::from(u16::MAX)
        || h > f32::from(u16::MAX)
        || (trace_rect[0] - w).abs() > 0.01
        || (trace_rect[1] - h).abs() > 0.01
    {
        return None;
    }
    if (trace_rect[0] * trace_rect[2] - 1.0).abs() > 0.01
        || (trace_rect[1] * trace_rect[3] - 1.0).abs() > 0.01
    {
        return None;
    }
    let dims = [w as u32, h as u32];
    (dims[0] <= tex_dims[0] && dims[1] <= tex_dims[1]).then_some(dims)
}

/// Decodes Opaque `CS_SpatialFilter` signed `f10.x` hit distance identically to
/// `GUIDE_SHADER_HLSL` (`unpack_flags & 8u`).
#[cfg(test)]
fn decode_spatial_hit_distance(raw_t: f32) -> f32 {
    if !raw_t.is_finite() {
        return 0.0;
    }
    if raw_t < 0.0 {
        (-raw_t).min(65504.0)
    } else if raw_t > 0.0 && raw_t < SPATIAL_MISS_SENTINEL_CUTOFF {
        raw_t.min(65504.0)
    } else {
        0.0
    }
}

fn bound_srv_tex2d_dims(state: &crate::draw::State, table_byte_offset: u64) -> Option<[u32; 2]> {
    let table = state.compute_table(1)?;
    let crate::descriptor::View::Shader(title_res, _) =
        crate::descriptor::view(table + table_byte_offset)?
    else {
        return None;
    };
    let copy = crate::resource::host_copy_made(title_res as crate::object::This)?;
    // SAFETY: live D3D12 host texture held by `Arc`.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
    {
        return None;
    }
    Some([desc.Width as u32, desc.Height])
}

/// Resolves the active reflection trace sub-rect `[trace_w, trace_h]` written into `f10`
/// from `Cbv s0+1032` (`+0x00`: `float4(trace_w, trace_h, inv_w, inv_h)`), falling back
/// to `Srv s1+32` dims (for `CS_SpatialFilter*`) and finally `tex_dims`.
fn spatial_active_dims(
    state: &crate::draw::State,
    tex_dims: [u32; 2],
    allow_spatial_srv_fallback: bool,
) -> [u32; 2] {
    if let Some(table0) = state.compute_table(0)
        && let Some(crate::descriptor::View::Constant(addr, size)) =
            crate::descriptor::view(table0.wrapping_add(SPATIAL_TRACE_CBV_OFFSET))
        && addr != 0
        && size >= 64
    {
        let ptr = addr as *const u8;
        if crate::texture::committed(ptr, 64) {
            // SAFETY: verified committed 64-byte range in title CBV memory (`Cbv s0+1032`).
            let trace_rect = unsafe { (ptr as *const [f32; 4]).read_unaligned() };
            if let Some(dims) = parse_spatial_active_dims(trace_rect, tex_dims) {
                return dims;
            }
        }
    }
    if allow_spatial_srv_fallback
        && let Some(srv_dims) = bound_srv_tex2d_dims(state, SPATIAL_FILTER_TRACE_SRV_OFFSET)
        && srv_dims[0] <= tex_dims[0]
        && srv_dims[1] <= tex_dims[1]
    {
        return srv_dims;
    }
    tex_dims
}

fn bound_f10_target(
    state: &crate::draw::State,
    table_byte_offset: u64,
    expect_uav: bool,
) -> Option<(
    usize,
    Arc<resource::HostTexture>,
    [u32; 2],
    dxgi::DXGI_FORMAT,
)> {
    let table = state.compute_table(1)?;
    let title_res = match (
        expect_uav,
        crate::descriptor::view(table + table_byte_offset)?,
    ) {
        (true, crate::descriptor::View::Unordered(r, _, _))
        | (false, crate::descriptor::View::Shader(r, _)) => r,
        _ => return None,
    };
    let copy = crate::resource::host_copy_made(title_res as crate::object::This)?;
    // SAFETY: live D3D12 host texture held by `Arc`.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
    {
        return None;
    }
    let srv_fmt = hit_dist_srv_format(desc.Format)?;
    Some((title_res, copy, [desc.Width as u32, desc.Height], srv_fmt))
}

fn subresource_0(texture: &d3d12::ID3D12Resource) -> d3d12::D3D12_TEXTURE_COPY_LOCATION {
    d3d12::D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed interface pointer kept alive on `cmd_list` by caller.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: d3d12::D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: d3d12::D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

/// Copies the active Opaque `f10` sub-rect (`[0..active_dims[0], 0..active_dims[1]]`) into
/// PegasusVI's owned `SpatialSnap` committed texture (`LAYOUT_COMMON`) before RAGE's
/// post-temporal `UNDEFINED` discard barrier can alias it away on `<10 GiB` GPUs.
fn snapshot_spatial_f10(
    cmd_list: &HostList,
    src_copy: &Arc<resource::HostTexture>,
    active_dims: [u32; 2],
    srv_fmt: dxgi::DXGI_FORMAT,
    src_in_uav_layout: bool,
    cur_frame: u64,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(ctx) = acquire_extractor(&host.device) else {
        return;
    };
    let Some(snap) = ctx.acquire_spatial_snap(&host.device, active_dims, srv_fmt) else {
        return;
    };

    let src_box = d3d12::D3D12_BOX {
        left: 0,
        top: 0,
        front: 0,
        right: active_dims[0],
        bottom: active_dims[1],
        back: 1,
    };
    let compute = cmd_list.is_compute_type();
    let [dst_in, dst_out] = crate::barriers::around_for(
        &snap.resource,
        SUBRESOURCE_ZERO,
        LAYOUT_COMMON,
        ACCESS_COPY_DEST,
        compute,
    );
    let raw_list = cmd_list.d3d_list();
    let v7 = cmd_list.d3d_list_v7();
    crate::cardzones::own(cmd_list, "layer: RR spatial hit-distance snapshot");
    // SAFETY: open command list, live textures kept alive on `cmd_list` below,
    // `src_box` verified `<= tex_dims` and `== snap.dims`.
    unsafe {
        if src_in_uav_layout {
            let [src_in, src_out] = crate::barriers::around_for(
                &src_copy.texture,
                SUBRESOURCE_ZERO,
                LAYOUT_UNORDERED_ACCESS,
                ACCESS_COPY_SOURCE,
                compute,
            );
            crate::barriers::record_textures_v7(v7, &[dst_in, src_in]);
            raw_list.CopyTextureRegion(
                &subresource_0(&snap.resource),
                0,
                0,
                0,
                &subresource_0(&src_copy.texture),
                Some(&src_box),
            );
            crate::barriers::record_textures_v7(v7, &[dst_out, src_out]);
        } else {
            // `CS_TemporalResolve*` reads `f10` in `LAYOUT_GENERIC_READ` with `COPY_SOURCE`
            // and `SYNC_COPY` already granted by `barriers/tables.rs`.
            crate::barriers::record_textures_v7(v7, &[dst_in]);
            raw_list.CopyTextureRegion(
                &subresource_0(&snap.resource),
                0,
                0,
                0,
                &subresource_0(&src_copy.texture),
                Some(&src_box),
            );
            crate::barriers::record_textures_v7(v7, &[dst_out]);
        }
    }
    cmd_list.keep(&src_copy.texture);
    cmd_list.keep(&snap.resource);
    cmd_list.hold(Box::new(Arc::clone(src_copy)));
    cmd_list.hold(Box::new(Arc::clone(&snap)));

    let mut track = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
    track.cleared_pending_snap = false;
    track.latest_snap = Some(CapturedSpatialHitDistance {
        snap,
        seen_frame: cur_frame,
    });
}

/// Called BEFORE `draw::State::bind` for compute dispatches so pre-clearing `f10`
/// never clobbers the title's bound PSO, root signature, or descriptor heaps.
///
/// 1. Before the first of `{CS_SpatialFilter_Std, CS_SpatialFilter}` on a frame,
///    zero-clears `f10` (`Uav s1+80`) via a 1-dispatch compute pass + UAV barrier
///    so inactive/unwritten tiles carry clean `[0,0,0,0]` instead of stale history.
/// 2. Before `CS_TemporalResolve*` (fallback if `CS_SpatialFilter` was skipped on a
///    lower reflection tier after `CS_SpatialFilter_Std` ran), snapshots `f10` into
///    our owned `SpatialSnap` before RAGE's subsequent `UNDEFINED` discard.
pub(crate) fn before_compute(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    shader_hash: &str,
) {
    if !following() || DISABLED_REASON.get().is_some() {
        return;
    }
    if is_spatial_filter(shader_hash) {
        // Beer RR: capture raw pre-denoiser RT reflection radiance (+0x100), linear
        // hit distance (+0x40), and ray direction (+0x60) before CS_SpatialFilter runs.
        raw_refl::capture_before_spatial(cmd_list, draw_state);

        let Some((title_res, copy, tex_dims, uav_fmt)) =
            bound_f10_target(draw_state, SPATIAL_FILTER_F10_UAV_OFFSET, true)
        else {
            return;
        };
        let active_dims = spatial_active_dims(draw_state, tex_dims, true);
        let cur_frame = crate::frame::frame_index();
        let list_id = cmd_list.id();
        let do_clear = {
            let track = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
            should_preclear_spatial_f10(
                track.cleared_frame,
                track.cleared_list_id,
                track.cleared_guest_ptr,
                track.cleared_by_std,
                track.cleared_pending_snap,
                cur_frame,
                list_id,
                title_res,
                shader_hash,
            )
        };
        if !do_clear {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        if !supports_typed_uav_store(&host.device, uav_fmt) {
            return;
        }
        let Some(ctx) = acquire_extractor(&host.device) else {
            return;
        };
        let Some(clear_pso) = ctx.clear_pso(&host.device) else {
            return;
        };
        let slot = ctx.alloc_ring_base();
        let compute = cmd_list.is_compute_type();
        let uav_barrier =
            crate::barriers::uav_texture_barrier(&copy.texture, SUBRESOURCE_ZERO, compute);
        let raw_list = cmd_list.d3d_list();
        crate::cardzones::own(cmd_list, "layer: RR spatial hit-distance pre-clear");
        // SAFETY: open command list, live `f10` in `LAYOUT_UNORDERED_ACCESS`, kept alive below.
        unsafe {
            let dst = ctx.cpu_handle(slot);
            host.device.CreateUnorderedAccessView(
                &copy.texture,
                None::<&d3d12::ID3D12Resource>,
                Some(&tex2d_uav(uav_fmt)),
                dst,
            );
            crate::shows::wrote(dst, Some(&copy.texture), "pegasus RR spatial f10 clear UAV");
            raw_list.SetDescriptorHeaps(&[Some(ctx.heap.clone())]);
            raw_list.SetComputeRootSignature(&ctx.clear_root_sig);
            raw_list.SetPipelineState(clear_pso);
            raw_list.SetComputeRoot32BitConstants(
                0,
                CLEAR_DIM_DWORDS,
                active_dims.as_ptr().cast(),
                0,
            );
            raw_list.SetComputeRootDescriptorTable(1, ctx.gpu_handle(slot));
            raw_list.Dispatch(
                active_dims[0].div_ceil(GROUP_EDGE),
                active_dims[1].div_ceil(GROUP_EDGE),
                1,
            );
            crate::barriers::record_textures_v7(cmd_list.d3d_list_v7(), &[uav_barrier]);
        }
        cmd_list.keep(&copy.texture);
        cmd_list.hold(Box::new(Arc::clone(&copy)));
        draw_state.after_foreign(cmd_list);

        let mut track = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
        track.cleared_frame = Some(cur_frame);
        track.cleared_list_id = list_id;
        track.cleared_guest_ptr = title_res;
        track.cleared_by_std = shader_hash == SPATIAL_FILTER_STD_HASH;
        track.cleared_pending_snap = true;
        return;
    }

    if is_temporal_resolve_opaque(shader_hash) {
        let cur_frame = crate::frame::frame_index();
        let needs_fallback_snap = {
            let track = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
            track.cleared_pending_snap
                && track
                    .cleared_frame
                    .is_some_and(|f| is_hit_distance_fresh(f, cur_frame))
        };
        if !needs_fallback_snap {
            return;
        }
        let Some((title_res, copy, tex_dims, srv_fmt)) =
            bound_f10_target(draw_state, TEMPORAL_RESOLVE_F10_SRV_OFFSET, false)
        else {
            return;
        };
        let matched = {
            let track = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
            should_snapshot_before_temporal(
                track.cleared_frame,
                track.cleared_guest_ptr,
                track.cleared_pending_snap,
                cur_frame,
                title_res,
            )
        };
        if matched {
            let active_dims = spatial_active_dims(draw_state, tex_dims, false);
            snapshot_spatial_f10(cmd_list, &copy, active_dims, srv_fmt, false, cur_frame);
        }
    }
}

/// Called right AFTER a compute dispatch finishes:
/// - When Beer RR Raw Reflections is active, overwrites the console spatial or
///   temporal reflection denoiser radiance UAV with sanitized raw pre-denoiser
///   specular radiance so `nvngx_dlssd.dll` is never fed double-denoised input.
/// - Snapshots the active `f10` sub-rect right after `CS_SpatialFilter`
///   (`ff6fdf23ce0b9048`) while still in `UNORDERED_ACCESS`.
pub(crate) fn after_compute(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    shader_hash: &str,
) {
    if !following() || DISABLED_REASON.get().is_some() {
        return;
    }
    if raw_reflections_active()
        && (is_spatial_filter(shader_hash) || is_temporal_resolve_opaque(shader_hash))
    {
        raw_refl::overwrite_denoiser_output_after_compute(cmd_list, draw_state, shader_hash);
    }
    if shader_hash != SPATIAL_FILTER_HASH {
        return;
    }
    let Some((_, copy, tex_dims, srv_fmt)) =
        bound_f10_target(draw_state, SPATIAL_FILTER_F10_UAV_OFFSET, true)
    else {
        return;
    };
    let active_dims = spatial_active_dims(draw_state, tex_dims, true);
    let cur_frame = crate::frame::frame_index();
    snapshot_spatial_f10(cmd_list, &copy, active_dims, srv_fmt, true, cur_frame);
}

/// Captures RAGE's Opaque reflection `CommittedRayT()` hit-distance UAV texture
/// (`ud[6] == 0` only — rejecting Alpha `1` and Water `2`) as a defense-in-depth
/// fallback when `RaytraceVBuffer_*` dispatches while RR tracking is active.
pub(crate) fn note_raytrace_vbuffer(
    state: &crate::draw::State,
    pipeline: &crate::pipeline::host::HostPipeline,
    shader_hash: &str,
) {
    if !following() {
        return;
    }
    let Some(byte_offset) = raytrace_vbuffer_hit_dist_offset(shader_hash) else {
        return;
    };
    let kind = state
        .compute_user_data_word(pipeline, 6)
        .or_else(|| state.compute_constant(2, 0));
    let is_opaque = is_opaque_raytrace_vbuffer_kind(kind);
    let trans_kind = guides::TranslucencyKind::from_raytrace_kind(kind);
    if !is_opaque && (trans_kind.is_none() || !guides::rr2_guides_active()) {
        return;
    }
    let Some(table) = state.compute_table(1) else {
        return;
    };
    let Some(crate::descriptor::View::Unordered(title_res, _, _)) =
        crate::descriptor::view(table + byte_offset)
    else {
        return;
    };
    let Some(copy) = crate::resource::host_copy_made(title_res as crate::object::This) else {
        return;
    };
    // SAFETY: live D3D12 host texture held by `Arc`.
    let desc = unsafe { copy.texture.GetDesc() };
    if desc.Dimension != d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Height == 0
    {
        return;
    }
    let Some(srv_format) = hit_dist_srv_format(desc.Format) else {
        return;
    };
    let cur_frame = crate::frame::frame_index();
    if is_opaque {
        let mut cache = HIT_DIST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
        *cache = Some(CapturedHitDistance {
            guest_ptr: title_res,
            surface: copy,
            dims: [desc.Width as u32, desc.Height],
            srv_format,
            seen_frame: cur_frame,
        });
    } else if let Some(tk) = trans_kind {
        guides::note_translucency_hit_distance(
            tk,
            title_res,
            copy,
            [desc.Width as u32, desc.Height],
            srv_format,
            cur_frame,
        );
    }
}

enum HitDistSource {
    /// Beer RR primary: raw pre-denoiser `RaytraceVBuffer` linear `SpecularHitDistance`
    /// captured directly from `CS_SpatialFilter*` `table1 + 0x40` into an owned texture.
    RawOwned(Arc<raw_refl::OwnedSnapTex>),
    /// Primary when Beer RR is off: full-res Opaque `CS_SpatialFilter` `f10` copied into
    /// our owned texture (pre-cleared, zero stale trails, immune to `poolheap` aliasing).
    SpatialOwned(Arc<SpatialSnap>),
    /// Defense-in-depth fallback: Opaque-only (`u6 == 0`) `RaytraceVBuffer` `f34`,
    /// never used when `pool_is_shared()` is active.
    RaytraceTitle(CapturedHitDistance),
}

impl HitDistSource {
    fn dims(&self) -> [u32; 2] {
        match self {
            Self::RawOwned(s) => s.dims,
            Self::SpatialOwned(s) => s.dims,
            Self::RaytraceTitle(c) => c.dims,
        }
    }

    fn srv_format(&self) -> dxgi::DXGI_FORMAT {
        match self {
            Self::RawOwned(s) => s.srv_format,
            Self::SpatialOwned(s) => s.srv_format,
            Self::RaytraceTitle(c) => c.srv_format,
        }
    }

    fn texture(&self) -> &d3d12::ID3D12Resource {
        match self {
            Self::RawOwned(s) => &s.resource,
            Self::SpatialOwned(s) => &s.resource,
            Self::RaytraceTitle(c) => &c.surface.texture,
        }
    }

    fn source_label(&self) -> &'static str {
        match self {
            Self::RawOwned(_) => "beer_rr_raw_f34",
            Self::SpatialOwned(_) => "spatial_filter_f10",
            Self::RaytraceTitle(_) => "raytrace_vbuffer_f34_fallback",
        }
    }
}

fn find_fresh_hit_distance(raw_frame: Option<&raw_refl::RawReflFrame>) -> Option<HitDistSource> {
    if let Some(hit) = raw_frame.and_then(|f| f.hit_dist.as_ref()) {
        return Some(HitDistSource::RawOwned(Arc::clone(hit)));
    }
    let cur_frame = crate::frame::frame_index();
    {
        let track = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = track
            .latest_snap
            .as_ref()
            .filter(|e| is_hit_distance_fresh(e.seen_frame, cur_frame))
        {
            return Some(HitDistSource::SpatialOwned(Arc::clone(&entry.snap)));
        }
    }
    if crate::cardmem::pool_is_shared() {
        return None;
    }
    let cache = HIT_DIST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    cache
        .as_ref()
        .filter(|entry| is_hit_distance_fresh(entry.seen_frame, cur_frame))
        .cloned()
        .map(HitDistSource::RaytraceTitle)
}

/// Returns whether G-buffer target capture is active for Ray Reconstruction.
#[inline]
pub(crate) fn following() -> bool {
    TRACKING_ENABLED.load(Ordering::Relaxed)
}

/// Enables or disables G-buffer tracking; turning off releases cached guide surfaces.
pub(crate) fn follow(active: bool) {
    if TRACKING_ENABLED.swap(active, Ordering::Relaxed) && !active {
        forget();
        if let Some(Some(ctx)) = EXTRACTOR.get() {
            ctx.surfaces
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            ctx.spatial_snap
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
        }
        if let Some(Some(rr2_ctx)) = RR2_EXTRACTOR.get() {
            rr2_ctx
                .extra_surfaces
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
        }
    }
}

/// Clears cached G-buffer, hit-distance, translucency, 4-TLAS motion ring, and Beer RR snapshots.
pub(crate) fn forget() {
    let mut cache = GBUFFER_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    cache.clear();
    let mut hit = HIT_DIST_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    *hit = None;
    let mut spatial = SPATIAL_TRACK.lock().unwrap_or_else(|p| p.into_inner());
    *spatial = SpatialTrack::default();
    raw_refl::forget_snaps();
    guides::forget_translucency_caches();
    object_mvs::reset();
}

fn is_rgba8_family(fmt: dxgi::DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
            | dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
    )
}

/// Inspects a bound RTV set and caches it if it matches the title's 6-RT deferred G-buffer.
pub(crate) fn note(rtvs: &[crate::descriptor::RtvRecord]) {
    if rtvs.len() != 6 {
        return;
    }
    let fingerprint = rtvs[..4]
        .iter()
        .fold(0u64, |acc, rec| acc.rotate_left(13) ^ (rec.resource as u64));
    let cur_frame = crate::frame::frame_index();
    let Some(rt0) = crate::resource::host_copy(rtvs[0].resource) else {
        return;
    };

    let mut cache = GBUFFER_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(existing) = cache
        .iter_mut()
        .find(|entry| entry.fingerprint == fingerprint)
    {
        if Arc::ptr_eq(&existing.surfaces[0].1, &rt0) {
            existing.seen_frame = cur_frame;
            return;
        }
        cache.retain(|entry| entry.fingerprint != fingerprint);
    }

    let Some(rt1) = crate::resource::host_copy(rtvs[1].resource) else {
        return;
    };
    let Some(rt2) = crate::resource::host_copy(rtvs[2].resource) else {
        return;
    };
    let Some(rt3) = crate::resource::host_copy(rtvs[3].resource) else {
        return;
    };
    let host_copies = [rt0, rt1, rt2, rt3];

    // SAFETY: live D3D12 host texture references held by Arc.
    let descs = std::array::from_fn::<_, 4, _>(|i| unsafe { host_copies[i].texture.GetDesc() });
    let base_w = descs[0].Width;
    let base_h = descs[0].Height;
    let valid = descs.iter().all(|d| {
        d.Dimension == d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.DepthOrArraySize == 1
            && d.SampleDesc.Count == 1
            && is_rgba8_family(d.Format)
            && d.Width == base_w
            && d.Height == base_h
    });
    if !valid {
        return;
    }

    let albedo_is_srgb = rtvs[0]
        .desc()
        .is_some_and(|d| d.Format == dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    let [hc0, hc1, hc2, _hc3] = host_copies;
    let surfaces = [
        (rtvs[0].resource as usize, hc0),
        (rtvs[1].resource as usize, hc1),
        (rtvs[2].resource as usize, hc2),
    ];
    let entry = CapturedGBuffer {
        fingerprint,
        surfaces,
        dims: [base_w as u32, base_h],
        formats: [descs[0].Format, descs[1].Format, descs[2].Format],
        albedo_is_srgb,
        seen_frame: cur_frame,
    };

    if cache.len() >= MAX_CACHED_GBUFFERS
        && let Some(evict_idx) = cache
            .iter()
            .enumerate()
            .min_by_key(|(_, e)| e.seen_frame)
            .map(|(i, _)| i)
    {
        cache.swap_remove(evict_idx);
    }
    cache.push(entry);
}

fn find_fresh_gbuffer(dims: [u32; 2]) -> Option<CapturedGBuffer> {
    let cur_frame = crate::frame::frame_index();
    let cache = GBUFFER_CACHE.lock().unwrap_or_else(|p| p.into_inner());
    cache
        .iter()
        .filter(|entry| {
            entry.dims == dims && entry.seen_frame.saturating_add(MAX_STALE_FRAMES) >= cur_frame
        })
        .max_by_key(|entry| entry.seen_frame)
        .cloned()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UnpackUniforms {
    cam_right: [f32; 3],
    half_fov_tan_x: f32,
    cam_up: [f32; 3],
    half_fov_tan_y: f32,
    cam_back: [f32; 3],
    unpack_flags: u32,
    inv_render_dims: [f32; 2],
    viz_uv_scale: [f32; 2],
    hit_dist_scale: [f32; 2],
    hit_dist_max: [u32; 2],
    dispatch_dims: [u32; 2],
    viz_channel: u32,
    heap_tag: u32,
    raw_scale: [f32; 2],
    raw_max: [u32; 2],
    prev_vp_rows: [[f32; 4]; 4],
}

const UNIFORM_DWORDS: u32 = (std::mem::size_of::<UnpackUniforms>() / 4) as u32;
const _: () = assert!(UNIFORM_DWORDS == 44);
const CLEAR_DIM_DWORDS: u32 = 2;

const SRV_SLOTS: u32 = 5;
const UAV_SLOTS: u32 = 6;
const SLOTS_PER_DISPATCH: u32 = SRV_SLOTS + UAV_SLOTS;
const RING_FRAMES: u32 = 32;
const GROUP_EDGE: u32 = 8;
const SUBRESOURCE_ZERO: [u32; 6] = [0; 6];

static PREV_VIEW_PROJ: Mutex<Option<[[f32; 4]; 4]>> = Mutex::new(None);
static LOGGED_RAW_HIT_DIST: atomic::AtomicBool = atomic::AtomicBool::new(false);

const CLEAR_F10_HLSL: &str = r#"
cbuffer ClearDims : register(b0) {
    uint width;
    uint height;
};
RWTexture2D<float4> dst_f10 : register(u0);

[numthreads(8, 8, 1)]
void cs_clear(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= width || tid.y >= height) {
        return;
    }
    dst_f10[tid.xy] = float4(0.0, 0.0, 0.0, 0.0);
}
"#;

const GUIDE_SHADER_HLSL: &str = r#"
cbuffer UnpackUniforms : register(b0) {
    float3 cam_right;     float half_fov_tan_x;
    float3 cam_up;        float half_fov_tan_y;
    float3 cam_back;      uint  unpack_flags;
    float2 inv_render;    float2 viz_scale;
    float2 hit_scale;     uint2 hit_max;
    uint2  dispatch_dims; uint  viz_mode; uint heap_tag;
    float2 raw_scale;     uint2 raw_max;
    float4 prev_vp_row0;
    float4 prev_vp_row1;
    float4 prev_vp_row2;
    float4 prev_vp_row3;
};
Texture2D<float4> src_rt0      : register(t0);
Texture2D<float4> src_rt1      : register(t1);
Texture2D<float4> src_rt2      : register(t2);
Texture2D<float4> src_hit_dist : register(t3);
Texture2D<float4> src_raw_refl : register(t4);
RWTexture2D<float4> dst_diffuse       : register(u0);
RWTexture2D<float4> dst_specular      : register(u1);
RWTexture2D<float4> dst_norm_rgh      : register(u2);
RWTexture2D<float>  dst_spec_hit_dist : register(u3);
RWTexture2D<float2> dst_spec_mv       : register(u4);
RWTexture2D<float4> dst_raw_spec_rad  : register(u5);

#ifdef VIZ_OVERLAY
[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dispatch_dims.x || tid.y >= dispatch_dims.y) {
        return;
    }
    int3 coord = int3(int2((float2(tid.xy) + 0.5) * viz_scale), 0);
    float4 nr = src_rt2.Load(coord);
    float hd = saturate(src_hit_dist.Load(coord).x * 0.02);
    float3 raw_rad = src_raw_refl.Load(coord).rgb;
    float3 rgb = (viz_mode == 1u) ? src_rt0.Load(coord).rgb
               : (viz_mode == 2u) ? src_rt1.Load(coord).rgb
               : (viz_mode == 3u) ? (nr.xyz * 0.5 + 0.5)
               : (viz_mode == 4u) ? nr.www
               : (viz_mode == 5u) ? hd.xxx
               : (viz_mode == 6u) ? (raw_rad * rcp(1.0 + raw_rad))
               : float3(saturate(abs(raw_rad.xy) * 16.0), 0.0);
    dst_diffuse[tid.xy] = float4(rgb, 1.0);
}
#else
float3 decode_oct_world_normal(float3 gba) {
    uint3 b = uint3(gba * 255.0 + 0.5);
    uint packed = b.x | (b.y << 8u) | (b.z << 16u);
    float ox = float(packed & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    float oy = float((packed >> 12u) & 0xFFFu) * (2.0 / 4095.0) - 1.0;
    float oz = 1.0 - abs(ox) - abs(oy);
    float fold = saturate(-oz);
    float3 vec = float3(ox + (ox >= 0.0 ? -fold : fold), oy + (oy >= 0.0 ? -fold : fold), oz);
    return vec * rsqrt(max(dot(vec, vec), 1e-12));
}

float3 env_brdf_specular_albedo(float3 f0, float rough, float ndotv) {
    const float4 k0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 k1 = float4( 1.0,  0.0425,  1.04, -0.04);
    float4 r = rough * k0 + k1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    float2 term = float2(-1.04, 1.04) * a004 + r.zw;
    return saturate(f0 * term.x + term.y * saturate(f0.g * 50.0));
}

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= dispatch_dims.x || tid.y >= dispatch_dims.y) {
        return;
    }
    int3 coord = int3(tid.xy, 0);
    float3 diffuse = src_rt0.Load(coord).rgb;
    if ((unpack_flags & 1u) != 0u) {
        diffuse = diffuse * (diffuse * (diffuse * 0.305306011 + 0.682171111) + 0.012522878);
    }
    float4 rt1 = src_rt1.Load(coord);
    float3 rt2 = src_rt2.Load(coord).rgb;
    float3 sq = rt2 * rt2;
    float3 f0 = sq * (2.0 - sq);
    float3 world_n = decode_oct_world_normal(rt1.gba);
    float rough = saturate(1.0 - rt1.r);

    float2 cur_uv = (float2(tid.xy) + 0.5) * inv_render;
    float2 ndc = cur_uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float3 view_ray = normalize(cam_right * (ndc.x * half_fov_tan_x) + cam_up * (ndc.y * half_fov_tan_y) - cam_back);
    float ndotv = saturate(dot(world_n, -view_ray));
    float3 spec = env_brdf_specular_albedo(f0, rough, ndotv);

    float hit_d = 0.0;
    if ((unpack_flags & 2u) != 0u) {
        uint2 hc = ((unpack_flags & 4u) != 0u)
            ? tid.xy
            : min(uint2((float2(tid.xy) + 0.5) * hit_scale), hit_max);
        float raw_t = src_hit_dist.Load(int3(int2(hc), 0)).x;
        if ((unpack_flags & 8u) != 0u) {
            if (isfinite(raw_t)) {
                if (raw_t < 0.0) {
                    hit_d = min(-raw_t, 65504.0);
                } else if (raw_t > 0.0 && raw_t < 9999.0) {
                    hit_d = min(raw_t, 65504.0);
                }
            }
        } else if (isfinite(raw_t) && raw_t > 0.0) {
            hit_d = min(raw_t, 65504.0);
        }
    }

    float3 raw_rad = float3(0.0, 0.0, 0.0);
    if ((unpack_flags & 16u) != 0u) {
        uint2 rc = min(uint2((float2(tid.xy) + 0.5) * raw_scale), raw_max);
        float3 sample_rad = src_raw_refl.Load(int3(int2(rc), 0)).rgb;
        if (all(isfinite(sample_rad))) {
            raw_rad = clamp(sample_rad, 0.0, 65504.0);
        }
    }

    float2 spec_mv = float2(0.0, 0.0);
    if ((unpack_flags & 32u) != 0u && hit_d > 0.0 && hit_d < 65000.0) {
        float3 virtual_vec = view_ray * hit_d;
        float4 prev_clip = prev_vp_row0 * virtual_vec.x
            + prev_vp_row1 * virtual_vec.y
            + prev_vp_row2 * virtual_vec.z
            + prev_vp_row3;
        if (abs(prev_clip.w) > 1e-5) {
            float2 prev_ndc = prev_clip.xy * rcp(prev_clip.w);
            float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, prev_ndc.y * -0.5 + 0.5);
            float2 mv = (prev_uv - cur_uv) * float2(dispatch_dims);
            if (all(isfinite(mv))) {
                spec_mv = clamp(mv, -2048.0, 2048.0);
            }
        }
    }

    if (!any(diffuse) && !any(rt1) && !any(rt2)) {
        diffuse = 0.5;
        spec = 0.0;
        world_n = 0.0;
        rough = 0.0;
        hit_d = 0.0;
        spec_mv = 0.0;
        raw_rad = 0.0;
    }
    dst_diffuse[tid.xy]       = float4(diffuse, 1.0);
    dst_specular[tid.xy]      = float4(spec, 1.0);
    dst_norm_rgh[tid.xy]      = float4(world_n, rough);
    dst_spec_hit_dist[tid.xy] = hit_d;
    dst_spec_mv[tid.xy]       = spec_mv;
    dst_raw_spec_rad[tid.xy]  = float4(raw_rad, 1.0);
}
#endif
"#;

const TARGET_FORMATS: [dxgi::DXGI_FORMAT; UAV_SLOTS as usize] = [
    dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
    dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
    dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
    dxgi::DXGI_FORMAT_R16_FLOAT,
    dxgi::DXGI_FORMAT_R16G16_FLOAT,
    dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT,
];

struct GuideSurfaces {
    dims: [u32; 2],
    resources: [d3d12::ID3D12Resource; UAV_SLOTS as usize],
}

// SAFETY: D3D12 resources are thread-safe COM objects.
unsafe impl Send for GuideSurfaces {}
unsafe impl Sync for GuideSurfaces {}

const PSO_UNPACK: usize = 0;
const PSO_VIZ: usize = 1;

struct ExtractorContext {
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    desc_stride: u32,
    ring_cursor: atomic::AtomicU32,
    root_sig: d3d12::ID3D12RootSignature,
    clear_root_sig: d3d12::ID3D12RootSignature,
    psos: [OnceLock<Option<d3d12::ID3D12PipelineState>>; 2],
    clear_pso: OnceLock<Option<d3d12::ID3D12PipelineState>>,
    surfaces: Mutex<Option<Arc<GuideSurfaces>>>,
    spatial_snap: Mutex<Option<Arc<SpatialSnap>>>,
}

// SAFETY: D3D12 COM objects and atomic/mutex-guarded state are thread-safe.
unsafe impl Send for ExtractorContext {}
unsafe impl Sync for ExtractorContext {}

static EXTRACTOR: OnceLock<Option<ExtractorContext>> = OnceLock::new();

fn acquire_extractor(device: &d3d12::ID3D12Device) -> Option<&'static ExtractorContext> {
    EXTRACTOR
        .get_or_init(|| {
            ExtractorContext::create(device)
                .map_err(|err| {
                    mark_unavailable(format!("descriptor heap or root signature ({err})"))
                })
                .ok()
        })
        .as_ref()
}

pub(crate) fn supports_typed_uav_store(
    device: &d3d12::ID3D12Device,
    fmt: dxgi::DXGI_FORMAT,
) -> bool {
    let mut query = d3d12::D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: fmt,
        ..Default::default()
    };
    // SAFETY: valid format-support query struct.
    let status = unsafe {
        device.CheckFeatureSupport(
            d3d12::D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut query).cast(),
            std::mem::size_of_val(&query) as u32,
        )
    };
    status.is_ok()
        && (query.Support1.0 & d3d12::D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0) != 0
        && (query.Support2.0 & d3d12::D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) != 0
}

impl ExtractorContext {
    fn create(device: &d3d12::ID3D12Device) -> windows::core::Result<Self> {
        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let table_ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: SRV_SLOTS,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: UAV_SLOTS,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: SRV_SLOTS,
            },
        ];
        let root_params = [
            crate::host::root_constants(0, UNIFORM_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: table_ranges.len() as u32,
                        pDescriptorRanges: table_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sig_desc = d3d12::D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: root_params.len() as u32,
            pParameters: root_params.as_ptr(),
            NumStaticSamplers: 0u32,
            pStaticSamplers: std::ptr::null::<d3d12::D3D12_STATIC_SAMPLER_DESC>(),
            Flags: d3d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: serialized blob and descriptor heap creation on valid device.
        unsafe {
            let mut sig_blob: Option<ID3DBlob> = None;
            d3d12::D3D12SerializeRootSignature(
                &sig_desc,
                d3d12::D3D_ROOT_SIGNATURE_VERSION_1,
                &mut sig_blob,
                None,
            )?;
            let sig_blob = sig_blob.ok_or_else(windows::core::Error::empty)?;
            let sig_bytes = std::slice::from_raw_parts(
                sig_blob.GetBufferPointer().cast::<u8>(),
                sig_blob.GetBufferSize(),
            );
            let root_sig: d3d12::ID3D12RootSignature = device.CreateRootSignature(0, sig_bytes)?;
            let clear_uav_range = [d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            }];
            let clear_root_params = [
                crate::host::root_constants(0, CLEAR_DIM_DWORDS),
                d3d12::D3D12_ROOT_PARAMETER {
                    ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: clear_uav_range.len() as u32,
                            pDescriptorRanges: clear_uav_range.as_ptr(),
                        },
                    },
                    ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let clear_root_sig = crate::host::root_signature_of(device, &clear_root_params)?;
            let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_ty,
                NumDescriptors: SLOTS_PER_DISPATCH * RING_FRAMES,
                Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let heap: d3d12::ID3D12DescriptorHeap = device.CreateDescriptorHeap(&heap_desc)?;
            let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_base = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let desc_stride = device.GetDescriptorHandleIncrementSize(heap_ty);
            Ok(ExtractorContext {
                heap,
                cpu_base,
                gpu_base,
                desc_stride,
                ring_cursor: atomic::AtomicU32::new(0),
                root_sig,
                clear_root_sig,
                psos: [OnceLock::new(), OnceLock::new()],
                clear_pso: OnceLock::new(),
                surfaces: Mutex::new(None),
                spatial_snap: Mutex::new(None),
            })
        }
    }

    fn pso(
        &self,
        device: &d3d12::ID3D12Device,
        variant: usize,
    ) -> Option<&d3d12::ID3D12PipelineState> {
        self.psos[variant]
            .get_or_init(|| {
                let limit = pegasus_shader::emit::view_heap_limit();
                let sm66_bytes = if variant == PSO_VIZ {
                    raw_refl::select_cs66_pair(
                        raw_refl::RAW_REFL_VIZ_CS66_1M,
                        raw_refl::RAW_REFL_VIZ_CS66_2M,
                        limit,
                    )
                } else {
                    raw_refl::select_cs66_pair(
                        raw_refl::RAW_REFL_GUIDE_CS66_1M,
                        raw_refl::RAW_REFL_GUIDE_CS66_2M,
                        limit,
                    )
                };
                // Prefer dual-heap SM 6.6 DXIL; fall back seamlessly to `cs_5_1` FXC if declined.
                // SAFETY: live root signature and embedded SM 6.6 DXIL bytecode slice.
                let sm66_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: sm66_bytes.as_ptr().cast(),
                            BytecodeLength: sm66_bytes.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                if let Ok(p) = sm66_res {
                    return Some(p);
                }

                let prefix = if variant == PSO_VIZ {
                    "#define VIZ_OVERLAY 1\n"
                } else {
                    ""
                };
                let src = format!("{prefix}{GUIDE_SHADER_HLSL}");
                let compiled = crate::host::compile(&src, s!("cs_main"), s!("cs_5_1"));
                let bytecode = match compiled {
                    Ok(b) => b,
                    Err(err) => {
                        mark_unavailable(format!("guide shader compile variant {variant} ({err})"));
                        return None;
                    }
                };
                // SAFETY: live root signature and shader bytecode slice during PSO creation.
                let pso_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytecode.as_ptr().cast(),
                            BytecodeLength: bytecode.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                match pso_res {
                    Ok(p) => Some(p),
                    Err(err) => {
                        mark_unavailable(format!("guide PSO variant {variant} ({err})"));
                        None
                    }
                }
            })
            .as_ref()
    }

    fn clear_pso(&self, device: &d3d12::ID3D12Device) -> Option<&d3d12::ID3D12PipelineState> {
        self.clear_pso
            .get_or_init(|| {
                let bytecode = match crate::host::compile(CLEAR_F10_HLSL, s!("cs_clear"), s!("cs_5_1")) {
                    Ok(b) => b,
                    Err(err) => {
                        tracing::warn!(error = %err, "pegasus RR: spatial f10 clear shader compile failed");
                        return None;
                    }
                };
                // SAFETY: live `clear_root_sig` and compiled bytecode during PSO creation.
                let pso_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.clear_root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: bytecode.as_ptr().cast(),
                            BytecodeLength: bytecode.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                match pso_res {
                    Ok(p) => Some(p),
                    Err(err) => {
                        tracing::warn!(error = %err, "pegasus RR: spatial f10 clear PSO creation failed");
                        None
                    }
                }
            })
            .as_ref()
    }

    fn acquire_spatial_snap(
        &self,
        device: &d3d12::ID3D12Device,
        dims: [u32; 2],
        srv_format: dxgi::DXGI_FORMAT,
    ) -> Option<Arc<SpatialSnap>> {
        let mut guard = self.spatial_snap.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = guard
            .as_ref()
            .filter(|s| s.dims == dims && s.srv_format == srv_format)
        {
            return Some(Arc::clone(existing));
        }
        let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(dims[0]),
            Height: dims[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: srv_format,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: d3d12::D3D12_RESOURCE_FLAG_NONE,
        };
        let mut tex_opt: Option<d3d12::ID3D12Resource> = None;
        // SAFETY: valid default-heap committed 2D texture in `COMMON`.
        let hr = unsafe {
            device.CreateCommittedResource(
                &heap_props,
                d3d12::D3D12_HEAP_FLAG_NONE,
                &desc,
                d3d12::D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut tex_opt,
            )
        };
        match (hr, tex_opt) {
            (Ok(()), Some(resource)) => {
                crate::hostmem::committed(
                    crate::hostmem::HostPool::Sharpen,
                    &heap_props,
                    &resource,
                );
                tracing::info!(
                    width = dims[0],
                    height = dims[1],
                    format = srv_format.0,
                    "pegasus RR allocated owned SpatialFilter hit-distance snapshot texture"
                );
                let fresh = Arc::new(SpatialSnap {
                    dims,
                    srv_format,
                    resource,
                });
                *guard = Some(Arc::clone(&fresh));
                Some(fresh)
            }
            (err, _) => {
                tracing::warn!(
                    width = dims[0],
                    height = dims[1],
                    format = srv_format.0,
                    error = ?err,
                    "pegasus RR: failed to allocate SpatialFilter hit-distance snapshot"
                );
                None
            }
        }
    }

    fn acquire_surfaces(
        &self,
        device: &d3d12::ID3D12Device,
        dims: [u32; 2],
    ) -> Option<Arc<GuideSurfaces>> {
        let mut guard = self.surfaces.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = guard.as_ref().filter(|g| g.dims == dims) {
            return Some(Arc::clone(existing));
        }
        if let Some(bad_fmt) = TARGET_FORMATS
            .into_iter()
            .find(|&f| !supports_typed_uav_store(device, f))
        {
            mark_unavailable(format!(
                "format {} lacks typed UAV store support",
                bad_fmt.0
            ));
            return None;
        }
        let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut built = Vec::with_capacity(TARGET_FORMATS.len());
        for fmt in TARGET_FORMATS {
            let desc = d3d12::D3D12_RESOURCE_DESC {
                Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: u64::from(dims[0]),
                Height: dims[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            };
            let mut tex_opt: Option<d3d12::ID3D12Resource> = None;
            // SAFETY: valid default-heap UAV texture allocation.
            let hr = unsafe {
                device.CreateCommittedResource(
                    &heap_props,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &desc,
                    d3d12::D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex_opt,
                )
            };
            match (hr, tex_opt) {
                (Ok(()), Some(tex)) => {
                    crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap_props, &tex);
                    built.push(tex);
                }
                (err, _) => {
                    mark_unavailable(format!(
                        "guide surface {}x{} fmt={} ({err:?})",
                        dims[0], dims[1], fmt.0
                    ));
                    return None;
                }
            }
        }
        let resources: [d3d12::ID3D12Resource; UAV_SLOTS as usize] = built.try_into().ok()?;
        tracing::info!(
            width = dims[0],
            height = dims[1],
            "pegasus RR guide surfaces allocated (FP16 diffuse, FP16 specular, FP16 normal+packed roughness, FP16 specular_hit_distance)"
        );
        let fresh = Arc::new(GuideSurfaces { dims, resources });
        *guard = Some(Arc::clone(&fresh));
        Some(fresh)
    }

    fn alloc_ring_base(&self) -> u32 {
        (self.ring_cursor.fetch_add(1, Ordering::Relaxed) % RING_FRAMES) * SLOTS_PER_DISPATCH
    }

    fn cpu_handle(&self, slot: u32) -> d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (slot * self.desc_stride) as usize,
        }
    }

    fn gpu_handle(&self, slot: u32) -> d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(slot * self.desc_stride),
        }
    }
}

/// Extracted Ray Reconstruction guide handles and camera projection matrices
/// backed by the vendor-agnostic [`guides::DenoiserGuideSet`] abstraction.
pub(crate) type Guides = guides::DenoiserGuideSet;

// === Clean-Room RR 2.0 Guide Suite (4-TLAS Object MVs, Glass/Water Translucency, Firefly/Energy) ===

#[repr(C)]
#[derive(Clone, Copy)]
struct Rr2GuideUniforms {
    cam_right: [f32; 3],
    half_fov_tan_x: f32,
    cam_up: [f32; 3],
    half_fov_tan_y: f32,
    cam_back: [f32; 3],
    unpack_flags: u32,
    cam_origin: [f32; 3],
    moving_obj_count: u32,
    inv_render_dims: [f32; 2],
    hit_dist_scale: [f32; 2],
    hit_dist_max: [u32; 2],
    dispatch_dims: [u32; 2],
    raw_scale: [f32; 2],
    raw_max: [u32; 2],
    trans_scale: [f32; 2],
    trans_max: [u32; 2],
    firefly_ratio: f32,
    firefly_floor: f32,
    energy_min_gain: f32,
    energy_max_gain: f32,
    prev_vp_rows: [[f32; 4]; 4],
    heap_tag: u32,
    rr2_flags: u32,
    _pad: [u32; 2],
}

const RR2_UNIFORM_DWORDS: u32 = (std::mem::size_of::<Rr2GuideUniforms>() / 4) as u32;
const _: () = assert!(RR2_UNIFORM_DWORDS == 56);

const RR2_SRV_SLOTS: u32 = 7;
const RR2_UAV_SLOTS: u32 = 8;
const RR2_SLOTS_PER_DISPATCH: u32 = RR2_SRV_SLOTS + RR2_UAV_SLOTS;
const RR2_OBJ_STRIDE: u32 = std::mem::size_of::<object_mvs::MovingObjectGpuRecord>() as u32;
const _: () = assert!(RR2_OBJ_STRIDE == 64);

/// Exact `cs_5_1` FXC fallback matching `rr2_guides_cs66.hlsl` when a driver declines SM 6.6 PSOs.
const RR2_GUIDES_CS51_HLSL: &str = r#"
static const uint NULL_SLOT = 999999u;

struct MovingObjectGpuRecord {
    float4 center_radius_sq;
    float4 prev_from_curr_row0;
    float4 prev_from_curr_row1;
    float4 prev_from_curr_row2;
};

cbuffer Rr2GuideUniforms : register(b0) {
    float3 cam_right;       float half_fov_tan_x;
    float3 cam_up;          float half_fov_tan_y;
    float3 cam_back;        uint  unpack_flags;
    float3 cam_origin;      uint  moving_obj_count;
    float2 inv_render;      float2 hit_scale;
    uint2  hit_max;         uint2  dispatch_dims;
    float2 raw_scale;       uint2  raw_max;
    float2 trans_scale;     uint2  trans_max;
    float  firefly_ratio;   float  firefly_floor;
    float  energy_min_gain; float  energy_max_gain;
    float4 prev_vp_row0;
    float4 prev_vp_row1;
    float4 prev_vp_row2;
    float4 prev_vp_row3;
    uint   heap_tag;        uint   rr2_flags;
    uint   _pad0;           uint   _pad1;
};

Texture2D<float4> src_rt0               : register(t0);
Texture2D<float4> src_rt1               : register(t1);
Texture2D<float4> src_rt2               : register(t2);
Texture2D<float4> src_hit_dist          : register(t3);
Texture2D<float4> src_raw_refl          : register(t4);
Texture2D<float4> src_trans_hit_dist    : register(t5);
StructuredBuffer<MovingObjectGpuRecord> src_moving_objs : register(t6);

RWTexture2D<float4> dst_diffuse            : register(u0);
RWTexture2D<float4> dst_specular           : register(u1);
RWTexture2D<float4> dst_norm_rgh           : register(u2);
RWTexture2D<float>  dst_spec_hit_dist      : register(u3);
RWTexture2D<float2> dst_spec_mv            : register(u4);
RWTexture2D<float4> dst_raw_spec_rad       : register(u5);
RWTexture2D<float4> dst_translucency_guide : register(u6);
RWTexture2D<float2> dst_firefly_mask       : register(u7);

groupshared float3 gs_raw_tile[10][10];
groupshared float  gs_hit_tile[10][10];
groupshared uint   gs_aabb_min_x;
groupshared uint   gs_aabb_min_y;
groupshared uint   gs_aabb_min_z;
groupshared uint   gs_aabb_max_x;
groupshared uint   gs_aabb_max_y;
groupshared uint   gs_aabb_max_z;
groupshared uint   gs_has_hits;
groupshared uint   gs_tile_obj_count;
groupshared uint   gs_tile_objs[32];

uint float_to_ordered_u32(float f) {
    uint u = asuint(f);
    uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}
float ordered_u32_to_float(uint u) {
    uint mask = ((u & 0x80000000u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return asfloat(u ^ mask);
}
float3 decode_oct_world_normal(float3 gba) {
    uint3 b = uint3(gba * 255.0 + 0.5);
    uint packed = b.x | (b.y << 8u) | (b.z << 16u);
    float ox = float(packed & 0xfffu) * (2.0 / 4095.0) - 1.0;
    float oy = float((packed >> 12u) & 0xfffu) * (2.0 / 4095.0) - 1.0;
    float oz = 1.0 - abs(ox) - abs(oy);
    float fold = saturate(-oz);
    float3 vec = float3(ox + (ox >= 0.0 ? -fold : fold), oy + (oy >= 0.0 ? -fold : fold), oz);
    return vec * rsqrt(max(dot(vec, vec), 1e-12));
}
float2 encode_oct_normal(float3 n) {
    float denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 p = n.xy * rcp(denom);
    if (n.z < 0.0) {
        float2 signs = float2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
        p = (1.0 - abs(p.yx)) * signs;
    }
    return p;
}
float3 env_brdf_specular_albedo(float3 f0, float rough, float ndotv) {
    const float4 k0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 k1 = float4( 1.0,  0.0425,  1.04, -0.04);
    float4 r = rough * k0 + k1;
    float a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    float2 term = float2(-1.04, 1.04) * a004 + r.zw;
    return saturate(f0 * term.x + term.y * saturate(f0.g * 50.0));
}
float sample_opaque_hit_dist(int2 px) {
    if ((unpack_flags & 2u) == 0u) return 0.0;
    uint2 clamped_px = uint2(clamp(px, int2(0, 0), int2(dispatch_dims) - int2(1, 1)));
    uint2 hc = ((unpack_flags & 4u) != 0u)
        ? clamped_px
        : min(uint2((float2(clamped_px) + 0.5) * hit_scale), hit_max);
    float raw_t = src_hit_dist.Load(int3(int2(hc), 0)).x;
    if ((unpack_flags & 8u) != 0u) {
        if (isfinite(raw_t)) {
            if (raw_t < 0.0) return min(-raw_t, 65504.0);
            if (raw_t > 0.0 && raw_t < 9999.0) return min(raw_t, 65504.0);
        }
        return 0.0;
    }
    return (isfinite(raw_t) && raw_t > 0.0) ? min(raw_t, 65504.0) : 0.0;
}
float3 sample_raw_radiance(int2 px) {
    if ((unpack_flags & 16u) == 0u) return float3(0.0, 0.0, 0.0);
    uint2 clamped_px = uint2(clamp(px, int2(0, 0), int2(dispatch_dims) - int2(1, 1)));
    uint2 rc = min(uint2((float2(clamped_px) + 0.5) * raw_scale), raw_max);
    float3 sample_rad = src_raw_refl.Load(int3(int2(rc), 0)).rgb;
    return all(isfinite(sample_rad)) ? clamp(sample_rad, 0.0, 65504.0) : float3(0.0, 0.0, 0.0);
}

[numthreads(8, 8, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    bool in_bounds = (tid.x < dispatch_dims.x) && (tid.y < dispatch_dims.y);
    int2 tile_base = int2(gid.xy * 8u) - int2(1, 1);
    for (uint flat = gidx; flat < 100u; flat += 64u) {
        uint ty = flat / 10u;
        uint tx = flat - ty * 10u;
        int2 px = tile_base + int2(int(tx), int(ty));
        gs_raw_tile[ty][tx] = sample_raw_radiance(px);
        gs_hit_tile[ty][tx] = sample_opaque_hit_dist(px);
    }
    if (gidx == 0u) {
        gs_aabb_min_x = 0xFFFFFFFFu;
        gs_aabb_min_y = 0xFFFFFFFFu;
        gs_aabb_min_z = 0xFFFFFFFFu;
        gs_aabb_max_x = 0u;
        gs_aabb_max_y = 0u;
        gs_aabb_max_z = 0u;
        gs_has_hits = 0u;
        gs_tile_obj_count = 0u;
    }
    float3 diffuse = 0.0;
    float4 rt1 = 0.0;
    float4 rt2 = 0.0;
    float3 world_n = 0.0;
    float rough = 0.0;
    float3 spec = 0.0;
    float2 cur_uv = 0.0;
    float3 view_ray = float3(0.0, 0.0, -1.0);
    float ndotv = 0.0;
    float hit_d = 0.0;
    float4 trans_guide = 0.0;
    bool is_sky = true;

    if (in_bounds) {
        int3 coord = int3(int2(tid.xy), 0);
        diffuse = src_rt0.Load(coord).rgb;
        if ((unpack_flags & 1u) != 0u) {
            diffuse = diffuse * (diffuse * (diffuse * 0.305306011 + 0.682171111) + 0.012522878);
        }
        rt1 = src_rt1.Load(coord);
        rt2 = src_rt2.Load(coord);
        is_sky = (!any(diffuse) && !any(rt1) && !any(rt2.rgb));
        float3 sq = rt2.rgb * rt2.rgb;
        float3 f0 = sq * (2.0 - sq);
        world_n = decode_oct_world_normal(rt1.gba);
        rough = saturate(1.0 - rt1.r);
        cur_uv = (float2(tid.xy) + 0.5) * inv_render;
        float2 ndc = cur_uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
        view_ray = normalize(cam_right * (ndc.x * half_fov_tan_x) + cam_up * (ndc.y * half_fov_tan_y) - cam_back);
        ndotv = saturate(dot(world_n, -view_ray));
        spec = env_brdf_specular_albedo(f0, rough, ndotv);
        hit_d = sample_opaque_hit_dist(int2(tid.xy));

        bool has_trans_alpha = ((rr2_flags & 2u) != 0u);
        bool has_trans_water = ((rr2_flags & 4u) != 0u);
        if (has_trans_alpha || has_trans_water) {
            uint2 tc = min(uint2((float2(tid.xy) + 0.5) * trans_scale), trans_max);
            float raw_trans_t = src_trans_hit_dist.Load(int3(int2(tc), 0)).x;
            float trans_t = (isfinite(raw_trans_t) && raw_trans_t > 0.0 && raw_trans_t < 65000.0) ? min(raw_trans_t, 65504.0) : 0.0;
            if (trans_t > 0.0) {
                float trans_rough = has_trans_water ? min(rough, 0.08) : min(rough, 0.14);
                float3 trans_f0 = has_trans_water ? float3(0.02, 0.02, 0.02) : float3(0.04, 0.04, 0.04);
                float signed_hit = has_trans_water ? -trans_t : trans_t;
                trans_guide = float4(encode_oct_normal(world_n), trans_rough, signed_hit);
                if (rough < 0.25 && (hit_d <= 0.0 || trans_t < hit_d)) {
                    hit_d = trans_t;
                    rough = trans_rough;
                    spec = max(spec, env_brdf_specular_albedo(trans_f0, trans_rough, ndotv));
                }
            }
        }
    }

    float3 virtual_world_pos = cam_origin + view_ray * hit_d;
    bool active_obj_mvs = ((rr2_flags & 1u) != 0u) && (moving_obj_count > 0u);
    if (in_bounds && !is_sky && active_obj_mvs && hit_d > 0.0 && hit_d < 65000.0) {
        InterlockedMin(gs_aabb_min_x, float_to_ordered_u32(virtual_world_pos.x));
        InterlockedMin(gs_aabb_min_y, float_to_ordered_u32(virtual_world_pos.y));
        InterlockedMin(gs_aabb_min_z, float_to_ordered_u32(virtual_world_pos.z));
        InterlockedMax(gs_aabb_max_x, float_to_ordered_u32(virtual_world_pos.x));
        InterlockedMax(gs_aabb_max_y, float_to_ordered_u32(virtual_world_pos.y));
        InterlockedMax(gs_aabb_max_z, float_to_ordered_u32(virtual_world_pos.z));
        InterlockedOr(gs_has_hits, 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (active_obj_mvs && gs_has_hits != 0u) {
        float3 tile_min = float3(ordered_u32_to_float(gs_aabb_min_x), ordered_u32_to_float(gs_aabb_min_y), ordered_u32_to_float(gs_aabb_min_z));
        float3 tile_max = float3(ordered_u32_to_float(gs_aabb_max_x), ordered_u32_to_float(gs_aabb_max_y), ordered_u32_to_float(gs_aabb_max_z));
        for (uint idx = gidx; idx < moving_obj_count; idx += 64u) {
            float4 cr = src_moving_objs[idx].center_radius_sq;
            float3 closest = clamp(cr.xyz, tile_min, tile_max);
            float3 d = cr.xyz - closest;
            if (dot(d, d) <= cr.w) {
                uint slot = 0u;
                InterlockedAdd(gs_tile_obj_count, 1u, slot);
                if (slot < 32u) gs_tile_objs[slot] = idx;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!in_bounds) return;

    uint lx = gtid.x + 1u;
    uint ly = gtid.y + 1u;
    float3 raw_rad = gs_raw_tile[ly][lx];
    float spark_weight = 0.0;
    float energy_gain = 1.0;

    if (((unpack_flags & 16u) != 0u) && ((rr2_flags & 8u) != 0u) && !is_sky) {
        float yc = max(dot(raw_rad, float3(0.2126, 0.7152, 0.0722)), 0.0);
        float max1 = 0.0;
        float max2 = 0.0;
        float luma_sum = 0.0;
        float valid_hits = 0.0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float3 n_rgb = gs_raw_tile[uint(int(ly) + dy)][uint(int(lx) + dx)];
                float yn = max(dot(n_rgb, float3(0.2126, 0.7152, 0.0722)), 0.0);
                luma_sum += yn;
                if (yn >= max1) { max2 = max1; max1 = yn; } else if (yn > max2) { max2 = yn; }
                valid_hits += (gs_hit_tile[uint(int(ly) + dy)][uint(int(lx) + dx)] > 0.0) ? 1.0 : 0.0;
            }
        }
        if (yc > firefly_floor) {
            float mean_y = luma_sum * 0.125;
            if ((yc > max(max1 * firefly_ratio, firefly_floor)) && (yc > max2 * (firefly_ratio * 1.25))) {
                float soft_cap = min(yc, max(max1 * 1.5, mean_y * 3.0 + 0.25));
                float scale = saturate(soft_cap * rcp(max(yc, 1e-6)));
                raw_rad *= scale;
                spark_weight = saturate(1.0 - scale);
            }
        }
        float grazing = (1.0 - ndotv) * (1.0 - ndotv);
        float valid_ratio = valid_hits * 0.125;
        energy_gain = clamp((1.0 + 0.22 * rough * (0.4 + 0.6 * grazing)) * (1.0 + 0.12 * (1.0 - valid_ratio) * rough), energy_min_gain, energy_max_gain);
        raw_rad = clamp(raw_rad * energy_gain, 0.0, 65504.0);
    }

    float2 spec_mv = 0.0;
    if (((unpack_flags & 32u) != 0u) && !is_sky && hit_d > 0.0 && hit_d < 65000.0) {
        float3 prev_world_pos = virtual_world_pos;
        uint tile_n = min(gs_tile_obj_count, 32u);
        if (active_obj_mvs && tile_n > 0u) {
            float best_norm_d2 = 1.0;
            int best_obj = -1;
            for (uint k = 0u; k < tile_n; ++k) {
                uint obj_idx = gs_tile_objs[k];
                float4 cr = src_moving_objs[obj_idx].center_radius_sq;
                float3 dv = virtual_world_pos - cr.xyz;
                float norm_d2 = dot(dv, dv) * rcp(max(cr.w, 1e-4));
                if (norm_d2 < best_norm_d2) {
                    best_norm_d2 = norm_d2;
                    best_obj = int(obj_idx);
                }
            }
            if (best_obj >= 0) {
                MovingObjectGpuRecord rec = src_moving_objs[uint(best_obj)];
                float4 p4 = float4(virtual_world_pos, 1.0);
                prev_world_pos = float3(
                    dot(rec.prev_from_curr_row0, p4),
                    dot(rec.prev_from_curr_row1, p4),
                    dot(rec.prev_from_curr_row2, p4));
            }
        }
        float4 prev_clip = prev_vp_row0 * prev_world_pos.x + prev_vp_row1 * prev_world_pos.y + prev_vp_row2 * prev_world_pos.z + prev_vp_row3;
        if (abs(prev_clip.w) > 1e-5) {
            float2 prev_ndc = prev_clip.xy * rcp(prev_clip.w);
            float2 prev_uv = float2(prev_ndc.x * 0.5 + 0.5, prev_ndc.y * -0.5 + 0.5);
            float2 mv = (prev_uv - cur_uv) * float2(dispatch_dims);
            if (all(isfinite(mv))) spec_mv = clamp(mv, -2048.0, 2048.0);
        }
    }

    if (is_sky) {
        diffuse = 0.5; spec = 0.0; world_n = 0.0; rough = 0.0; hit_d = 0.0;
        spec_mv = 0.0; raw_rad = 0.0; trans_guide = 0.0; spark_weight = 0.0; energy_gain = 1.0;
    }
    float heap_guard = (heap_tag == NULL_SLOT) ? 0.0 : 1.0;
    dst_diffuse[tid.xy]            = float4(diffuse, 1.0);
    dst_specular[tid.xy]           = float4(spec, 1.0);
    dst_norm_rgh[tid.xy]           = float4(world_n, rough);
    dst_spec_hit_dist[tid.xy]      = hit_d * heap_guard;
    dst_spec_mv[tid.xy]            = spec_mv;
    dst_raw_spec_rad[tid.xy]       = float4(raw_rad, energy_gain);
    dst_translucency_guide[tid.xy] = trans_guide;
    dst_firefly_mask[tid.xy]       = float2(spark_weight, energy_gain);
}
"#;

struct Rr2ExtraSurfaces {
    dims: [u32; 2],
    resources: [d3d12::ID3D12Resource; 2],
}

// SAFETY: D3D12 committed textures are thread-safe COM objects.
unsafe impl Send for Rr2ExtraSurfaces {}
unsafe impl Sync for Rr2ExtraSurfaces {}

struct Rr2ExtractorContext {
    heap: d3d12::ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    desc_stride: u32,
    ring_cursor: atomic::AtomicU32,
    root_sig: d3d12::ID3D12RootSignature,
    pso: OnceLock<Option<d3d12::ID3D12PipelineState>>,
    extra_surfaces: Mutex<Option<Arc<Rr2ExtraSurfaces>>>,
    obj_upload_buf: d3d12::ID3D12Resource,
    obj_upload_mapped: usize,
}

// SAFETY: D3D12 COM resources and persistently mapped upload ring are accessed per-slot via atomic cursor.
unsafe impl Send for Rr2ExtractorContext {}
unsafe impl Sync for Rr2ExtractorContext {}

static RR2_EXTRACTOR: OnceLock<Option<Rr2ExtractorContext>> = OnceLock::new();

fn acquire_rr2_extractor(device: &d3d12::ID3D12Device) -> Option<&'static Rr2ExtractorContext> {
    RR2_EXTRACTOR
        .get_or_init(|| {
            if !guides::all_rr2_formats_supported(device) {
                tracing::warn!(
                    "pegasus RR 2.0 guides: adapter lacks typed UAV store for extra guide formats; staying on v3.4.2 path"
                );
                return None;
            }
            match Rr2ExtractorContext::create(device) {
                Ok(ctx) => Some(ctx),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "pegasus RR 2.0 guides: failed to initialize context; staying on v3.4.2 path"
                    );
                    None
                }
            }
        })
        .as_ref()
}

impl Rr2ExtractorContext {
    fn create(device: &d3d12::ID3D12Device) -> windows::core::Result<Self> {
        let heap_ty = d3d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let table_ranges = [
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: RR2_SRV_SLOTS,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            d3d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d3d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: RR2_UAV_SLOTS,
                BaseShaderRegister: 0u32,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: RR2_SRV_SLOTS,
            },
        ];
        let root_params = [
            crate::host::root_constants(0, RR2_UNIFORM_DWORDS),
            d3d12::D3D12_ROOT_PARAMETER {
                ParameterType: d3d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: d3d12::D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: d3d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: table_ranges.len() as u32,
                        pDescriptorRanges: table_ranges.as_ptr(),
                    },
                },
                ShaderVisibility: d3d12::D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let upload_bytes = u64::from(RING_FRAMES)
            * (object_mvs::MAX_MOVING_OBJECTS as u64)
            * u64::from(RR2_OBJ_STRIDE);
        let upload_heap = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let upload_desc = d3d12::D3D12_RESOURCE_DESC {
            Dimension: d3d12::D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: upload_bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: dxgi::DXGI_FORMAT_UNKNOWN,
            SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: d3d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: d3d12::D3D12_RESOURCE_FLAG_NONE,
        };
        // SAFETY: live device creating RR2 root signature, shader-visible heap, and upload buffer.
        unsafe {
            let root_sig = crate::host::root_signature_of(device, &root_params)?;
            let heap_desc = d3d12::D3D12_DESCRIPTOR_HEAP_DESC {
                Type: heap_ty,
                NumDescriptors: RR2_SLOTS_PER_DISPATCH * RING_FRAMES,
                Flags: d3d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let heap: d3d12::ID3D12DescriptorHeap = device.CreateDescriptorHeap(&heap_desc)?;
            let cpu_base = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu_base = heap.GetGPUDescriptorHandleForHeapStart().ptr;
            let desc_stride = device.GetDescriptorHandleIncrementSize(heap_ty);

            let mut buf_opt: Option<d3d12::ID3D12Resource> = None;
            device.CreateCommittedResource(
                &upload_heap,
                d3d12::D3D12_HEAP_FLAG_NONE,
                &upload_desc,
                d3d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buf_opt,
            )?;
            let obj_upload_buf = buf_opt.ok_or_else(windows::core::Error::empty)?;
            crate::hostmem::committed(
                crate::hostmem::HostPool::Upload,
                &upload_heap,
                &obj_upload_buf,
            );
            let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
            let empty_read = d3d12::D3D12_RANGE { Begin: 0, End: 0 };
            obj_upload_buf.Map(0, Some(&empty_read), Some(&mut mapped_ptr))?;
            Ok(Self {
                heap,
                cpu_base,
                gpu_base,
                desc_stride,
                ring_cursor: atomic::AtomicU32::new(0),
                root_sig,
                pso: OnceLock::new(),
                extra_surfaces: Mutex::new(None),
                obj_upload_buf,
                obj_upload_mapped: mapped_ptr as usize,
            })
        }
    }

    fn pso(&self, device: &d3d12::ID3D12Device) -> Option<&d3d12::ID3D12PipelineState> {
        self.pso
            .get_or_init(|| {
                let cs66 = raw_refl::select_cs66_pair(
                    guides::RR2_GUIDES_CS66_1M,
                    guides::RR2_GUIDES_CS66_2M,
                    pegasus_shader::emit::view_heap_limit(),
                );
                // SAFETY: live root signature and embedded offline-validated SM 6.6 DXIL.
                let sm66_res = unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs66.as_ptr().cast(),
                            BytecodeLength: cs66.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc)
                };
                if let Ok(p) = sm66_res {
                    return Some(p);
                }
                tracing::warn!(
                    "pegasus RR 2.0 guides: SM 6.6 PSO declined by driver; falling back to cs_5_1"
                );
                let cs51 =
                    crate::host::compile(RR2_GUIDES_CS51_HLSL, s!("cs_main"), s!("cs_5_1")).ok()?;
                // SAFETY: live root signature and compiled FXC cs_5_1 bytecode.
                unsafe {
                    let desc = d3d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&self.root_sig),
                        CS: d3d12::D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs51.as_ptr().cast(),
                            BytecodeLength: cs51.len(),
                        },
                        ..Default::default()
                    };
                    device.CreateComputePipelineState(&desc).ok()
                }
            })
            .as_ref()
    }

    fn acquire_extra_surfaces(
        &self,
        device: &d3d12::ID3D12Device,
        dims: [u32; 2],
    ) -> Option<Arc<Rr2ExtraSurfaces>> {
        let mut guard = self
            .extra_surfaces
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = guard.as_ref().filter(|s| s.dims == dims) {
            return Some(Arc::clone(existing));
        }
        let heap_props = d3d12::D3D12_HEAP_PROPERTIES {
            Type: d3d12::D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut built = Vec::with_capacity(2);
        for fmt in guides::RR2_EXTRA_TARGET_FORMATS {
            let desc = d3d12::D3D12_RESOURCE_DESC {
                Dimension: d3d12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: u64::from(dims[0]),
                Height: dims[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: dxgi::DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: d3d12::D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: d3d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            };
            let mut tex_opt: Option<d3d12::ID3D12Resource> = None;
            // SAFETY: valid default-heap UAV texture allocation.
            let hr = unsafe {
                device.CreateCommittedResource(
                    &heap_props,
                    d3d12::D3D12_HEAP_FLAG_NONE,
                    &desc,
                    d3d12::D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex_opt,
                )
            };
            match (hr, tex_opt) {
                (Ok(()), Some(tex)) => {
                    crate::hostmem::committed(crate::hostmem::HostPool::Sharpen, &heap_props, &tex);
                    built.push(tex);
                }
                _ => return None,
            }
        }
        let resources: [d3d12::ID3D12Resource; 2] = built.try_into().ok()?;
        let fresh = Arc::new(Rr2ExtraSurfaces { dims, resources });
        *guard = Some(Arc::clone(&fresh));
        Some(fresh)
    }

    fn alloc_ring_frame(&self) -> u32 {
        self.ring_cursor.fetch_add(1, Ordering::Relaxed) % RING_FRAMES
    }

    fn cpu_handle(&self, slot: u32) -> d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu_base + (slot * self.desc_stride) as usize,
        }
    }

    fn gpu_handle(&self, slot: u32) -> d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
        d3d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu_base + u64::from(slot * self.desc_stride),
        }
    }

    fn upload_moving_objects(
        &self,
        ring_frame: u32,
        records: &[object_mvs::MovingObjectGpuRecord],
    ) -> (u64, u32) {
        let count = records.len().min(object_mvs::MAX_MOVING_OBJECTS);
        let first_elem = u64::from(ring_frame) * (object_mvs::MAX_MOVING_OBJECTS as u64);
        if count > 0 && self.obj_upload_mapped != 0 {
            let byte_off = (first_elem as usize) * (RR2_OBJ_STRIDE as usize);
            // SAFETY: persistently mapped upload ring holds `RING_FRAMES * MAX_MOVING_OBJECTS`
            // records; `ring_frame` rotates across 32 in-flight frames.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    records.as_ptr(),
                    (self.obj_upload_mapped + byte_off) as *mut object_mvs::MovingObjectGpuRecord,
                    count,
                );
            }
        }
        (first_elem, count as u32)
    }
}

fn structured_srv(first_element: u64, num_elements: u32) -> d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
    d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: dxgi::DXGI_FORMAT_UNKNOWN,
        ViewDimension: d3d12::D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: d3d12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: d3d12::D3D12_BUFFER_SRV {
                FirstElement: first_element,
                NumElements: num_elements.max(1),
                StructureByteStride: RR2_OBJ_STRIDE,
                Flags: d3d12::D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    }
}

fn tex2d_srv(fmt: dxgi::DXGI_FORMAT) -> d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
    d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: d3d12::D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: d3d12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: d3d12::D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

pub(crate) fn tex2d_uav(fmt: dxgi::DXGI_FORMAT) -> d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
    d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: d3d12::D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: d3d12::D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: d3d12::D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    }
}

/// Dispatches the G-buffer guide unpack compute pass into `cmd_list` ahead of RR evaluation.
pub(crate) use record_guide_pass as record;

pub(crate) fn record_guide_pass(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    color_ptr: *mut c_void,
    render_dims: [u32; 2],
    clip_planes: [f32; 2],
    fov_rad: f32,
    reversed_z: bool,
) -> Option<Guides> {
    if DISABLED_REASON.get().is_some() {
        return None;
    }
    let Some(cam) = crate::dlssfg::view_matrices(clip_planes, fov_rad, reversed_z) else {
        if MISSING_CAMERA_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!("pegasus RR: camera matrices unavailable; deferring frame to DLSS SR");
        }
        return None;
    };
    // SAFETY: borrowed host D3D12 color texture alive for the duration of this call.
    let color_res = unsafe { d3d12::ID3D12Resource::from_raw_borrowed(&color_ptr) }?;
    // SAFETY: live D3D12 resource.
    let color_desc = unsafe { color_res.GetDesc() };
    let tex_dims = [color_desc.Width as u32, color_desc.Height];

    let Some(gb) = find_fresh_gbuffer(tex_dims)
        .filter(|_| render_dims[0] <= tex_dims[0] && render_dims[1] <= tex_dims[1])
    else {
        if MISSING_GBUFFER_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(
                width = tex_dims[0],
                height = tex_dims[1],
                "pegasus RR: no matching G-buffer captured recently; deferring frame to DLSS SR"
            );
        }
        return None;
    };

    let host = crate::host::host()?;
    let ctx = acquire_extractor(&host.device)?;
    let pso = ctx.pso(&host.device, PSO_UNPACK)?;
    let guides = ctx.acquire_surfaces(&host.device, tex_dims)?;

    let rt0_view_fmt = match (gb.formats[0], gb.albedo_is_srgb) {
        (dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS, true) => dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        (dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS, false) => dxgi::DXGI_FORMAT_R8G8B8A8_UNORM,
        (concrete, _) => concrete,
    };
    let linear_fmt = |f: dxgi::DXGI_FORMAT| {
        if f == dxgi::DXGI_FORMAT_R8G8B8A8_TYPELESS {
            dxgi::DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            f
        }
    };
    let srv_formats = [
        rt0_view_fmt,
        linear_fmt(gb.formats[1]),
        linear_fmt(gb.formats[2]),
    ];

    let raw_frame = raw_refl::latest_fresh_frame();
    let hit_dist = find_fresh_hit_distance(raw_frame.as_ref());
    let has_hit_dist = hit_dist.is_some();
    let hit_dist_direct = hit_dist.as_ref().is_some_and(|hd| hd.dims() == render_dims);
    let (hit_dist_scale, hit_dist_max) = match hit_dist.as_ref() {
        Some(hd) => {
            let hd_dims = hd.dims();
            (
                [
                    hd_dims[0] as f32 / render_dims[0].max(1) as f32,
                    hd_dims[1] as f32 / render_dims[1].max(1) as f32,
                ],
                [hd_dims[0].saturating_sub(1), hd_dims[1].saturating_sub(1)],
            )
        }
        None => ([1.0, 1.0], [0, 0]),
    };

    let (raw_scale, raw_max) = match raw_frame.as_ref() {
        Some(rf) => {
            let rd = rf.radiance.dims;
            (
                [
                    rd[0] as f32 / render_dims[0].max(1) as f32,
                    rd[1] as f32 / render_dims[1].max(1) as f32,
                ],
                [rd[0].saturating_sub(1), rd[1].saturating_sub(1)],
            )
        }
        None => ([1.0, 1.0], [0, 0]),
    };

    // Compose current view-projection rows (row-vector convention matching shader mul)
    // and swap with previous frame's matrix for virtual reflection Specular Motion Vectors.
    let cur_vp = {
        let v = cam.world_to_view;
        let p = cam.view_to_clip;
        let mut rows = [[0.0f32; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                rows[r][c] = v[r * 4] * p[c]
                    + v[r * 4 + 1] * p[4 + c]
                    + v[r * 4 + 2] * p[8 + c]
                    + v[r * 4 + 3] * p[12 + c];
            }
        }
        rows
    };
    let prev_vp_opt = {
        let mut guard = PREV_VIEW_PROJ.lock().unwrap_or_else(|p| p.into_inner());
        guard.replace(cur_vp)
    };

    let mut unpack_flags =
        u32::from(gb.albedo_is_srgb && rt0_view_fmt != dxgi::DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    if let Some(hd) = hit_dist.as_ref() {
        unpack_flags |= 2u32;
        if hit_dist_direct {
            unpack_flags |= 4u32;
        }
        if matches!(hd, HitDistSource::SpatialOwned(_)) {
            unpack_flags |= 8u32;
        }
    }
    if raw_frame.is_some() {
        unpack_flags |= 16u32;
    }
    if prev_vp_opt.is_some() {
        unpack_flags |= 32u32;
    }

    let uniforms = UnpackUniforms {
        cam_right: cam.axes[0],
        half_fov_tan_x: cam.tangents[0],
        cam_up: cam.axes[1],
        half_fov_tan_y: cam.tangents[1],
        cam_back: cam.axes[2],
        unpack_flags,
        inv_render_dims: [
            1.0 / render_dims[0].max(1) as f32,
            1.0 / render_dims[1].max(1) as f32,
        ],
        viz_uv_scale: [1.0, 1.0],
        hit_dist_scale,
        hit_dist_max,
        dispatch_dims: render_dims,
        viz_channel: 0,
        heap_tag: 0,
        raw_scale,
        raw_max,
        prev_vp_rows: prev_vp_opt.unwrap_or([[0.0; 4]; 4]),
    };

    // Check whether the clean-room RR 2.0 Guide Suite (4-TLAS moving-object specular MVs,
    // glass/water translucency guides, pre-denoiser energy norm & 3x3 firefly suppression)
    // is active for this frame. Strictly bypassed when `PEGASUS_RR2_GUIDES=0` or Raw
    // Reflections is off so v3.4.2 behavior remains bit-for-bit preserved.
    let rr2_setup = guides::rr2_guides_active()
        .then(|| {
            let rr2_ctx = acquire_rr2_extractor(&host.device)?;
            let rr2_pso = rr2_ctx.pso(&host.device)?;
            let rr2_extra = rr2_ctx.acquire_extra_surfaces(&host.device, tex_dims)?;
            Some((rr2_ctx, rr2_pso, rr2_extra))
        })
        .flatten();

    const STATE_NON_PS_SRV: u32 = 0x40;
    for (guest_ptr, copy) in &gb.surfaces {
        cmd_list.uses(*guest_ptr as crate::object::This, copy, STATE_NON_PS_SRV);
    }
    if let Some(HitDistSource::RaytraceTitle(hd)) = hit_dist.as_ref() {
        cmd_list.uses(
            hd.guest_ptr as crate::object::This,
            &hd.surface,
            STATE_NON_PS_SRV,
        );
    }

    let trans_hit = if rr2_setup.is_some() {
        let found = guides::find_fresh_translucency_hit(crate::frame::frame_index());
        if let Some(th) = found.as_ref() {
            cmd_list.uses(
                th.guest_ptr as crate::object::This,
                &th.surface,
                STATE_NON_PS_SRV,
            );
        }
        found
    } else {
        None
    };

    // Stack-allocated enhanced barrier pairs (6 base guide UAVs + up to 2 RR2 extra UAVs
    // + up to 2 owned snapshots): zero heap allocations per frame and compute-list safe.
    const MAX_GUIDE_BARRIERS: usize = UAV_SLOTS as usize + 4;
    let compute = cmd_list.is_compute_type();
    let mut pre_buf: [std::mem::MaybeUninit<crate::barriers::TextureBarrier>; MAX_GUIDE_BARRIERS] =
        [const { std::mem::MaybeUninit::uninit() }; MAX_GUIDE_BARRIERS];
    let mut post_buf: [std::mem::MaybeUninit<crate::barriers::TextureBarrier>; MAX_GUIDE_BARRIERS] =
        [const { std::mem::MaybeUninit::uninit() }; MAX_GUIDE_BARRIERS];
    let mut barrier_len = 0usize;
    for res in &guides.resources {
        let [enter, exit] = crate::barriers::around_for(
            res,
            SUBRESOURCE_ZERO,
            LAYOUT_COMMON,
            ACCESS_UNORDERED_ACCESS,
            compute,
        );
        pre_buf[barrier_len].write(enter);
        post_buf[barrier_len].write(exit);
        barrier_len += 1;
    }
    if let Some((_, _, rr2_extra)) = rr2_setup.as_ref() {
        for res in &rr2_extra.resources {
            let [enter, exit] = crate::barriers::around_for(
                res,
                SUBRESOURCE_ZERO,
                LAYOUT_COMMON,
                ACCESS_UNORDERED_ACCESS,
                compute,
            );
            pre_buf[barrier_len].write(enter);
            post_buf[barrier_len].write(exit);
            barrier_len += 1;
        }
    }
    match hit_dist.as_ref() {
        Some(HitDistSource::RawOwned(snap)) => {
            let [snap_in, snap_out] = crate::barriers::around_for(
                &snap.resource,
                SUBRESOURCE_ZERO,
                LAYOUT_COMMON,
                ACCESS_SHADER_RESOURCE,
                compute,
            );
            pre_buf[barrier_len].write(snap_in);
            post_buf[barrier_len].write(snap_out);
            barrier_len += 1;
        }
        Some(HitDistSource::SpatialOwned(snap)) => {
            let [snap_in, snap_out] = crate::barriers::around_for(
                &snap.resource,
                SUBRESOURCE_ZERO,
                LAYOUT_COMMON,
                ACCESS_SHADER_RESOURCE,
                compute,
            );
            pre_buf[barrier_len].write(snap_in);
            post_buf[barrier_len].write(snap_out);
            barrier_len += 1;
        }
        _ => {}
    }
    if let Some(rf) = raw_frame.as_ref() {
        let [rad_in, rad_out] = crate::barriers::around_for(
            &rf.radiance.resource,
            SUBRESOURCE_ZERO,
            LAYOUT_COMMON,
            ACCESS_SHADER_RESOURCE,
            compute,
        );
        pre_buf[barrier_len].write(rad_in);
        post_buf[barrier_len].write(rad_out);
        barrier_len += 1;
    }
    // SAFETY: `pre_buf[..barrier_len]` and `post_buf[..barrier_len]` were all initialized above.
    let (pre_barriers, post_barriers) = unsafe {
        (
            std::slice::from_raw_parts(
                pre_buf.as_ptr().cast::<crate::barriers::TextureBarrier>(),
                barrier_len,
            ),
            std::slice::from_raw_parts(
                post_buf.as_ptr().cast::<crate::barriers::TextureBarrier>(),
                barrier_len,
            ),
        )
    };

    let (hd_tex, hd_fmt) = match hit_dist.as_ref() {
        Some(hd) => (hd.texture(), hd.srv_format()),
        None => (&gb.surfaces[0].1.texture, srv_formats[0]),
    };
    let (raw_tex, raw_fmt) = match raw_frame.as_ref() {
        Some(rf) => (&rf.radiance.resource, rf.radiance.srv_format),
        None => (&gb.surfaces[0].1.texture, srv_formats[0]),
    };

    let raw_list = cmd_list.d3d_list();
    let v7 = cmd_list.d3d_list_v7();
    let mut guide_flags = guides::DenoiserGuideFlags::NONE;
    if has_hit_dist {
        guide_flags = guide_flags.union(guides::DenoiserGuideFlags::SPECULAR_HIT_DISTANCE);
    }
    if prev_vp_opt.is_some() {
        guide_flags = guide_flags.union(guides::DenoiserGuideFlags::SPECULAR_MOTION_VECTORS);
    }
    if raw_frame.is_some() {
        guide_flags = guide_flags.union(guides::DenoiserGuideFlags::RAW_PRE_DENOISER_RADIANCE);
    }

    let mut out_translucency_ptr: Option<*mut c_void> = None;
    let mut out_firefly_ptr: Option<*mut c_void> = None;

    if let Some((rr2_ctx, rr2_pso, rr2_extra)) = rr2_setup.as_ref() {
        let _inq_rr = pegasus_core::inquisitor::span(
            pegasus_core::inquisitor::SpanKind::RrObjectMvs,
            "rr::object_mvs_guide_pass",
            0,
        );
        let moving_objs = object_mvs::snapshot_for_guide_pass(cam.cam_origin);
        let ring_frame = rr2_ctx.alloc_ring_frame();
        let base_slot = ring_frame * RR2_SLOTS_PER_DISPATCH;
        let (first_elem, moving_obj_count) =
            rr2_ctx.upload_moving_objects(ring_frame, &moving_objs);

        let (trans_scale, trans_max, trans_flag_bit) = match trans_hit.as_ref() {
            Some(th) => (
                [
                    th.dims[0] as f32 / render_dims[0].max(1) as f32,
                    th.dims[1] as f32 / render_dims[1].max(1) as f32,
                ],
                [th.dims[0].saturating_sub(1), th.dims[1].saturating_sub(1)],
                th.kind.rr2_flag_bit(),
            ),
            None => ([1.0, 1.0], [0, 0], 0u32),
        };

        let mut rr2_flags = 8u32; // firefly suppression & pre-denoiser energy normalization
        if moving_obj_count > 0 {
            rr2_flags |= 1u32;
            guide_flags = guide_flags.union(guides::DenoiserGuideFlags::OBJECT_SPACE_SPECULAR_MVS);
        }
        if trans_flag_bit != 0 {
            rr2_flags |= trans_flag_bit;
            guide_flags = guide_flags.union(guides::DenoiserGuideFlags::TRANSLUCENCY_GLASS_WATER);
        }
        guide_flags = guide_flags.union(guides::DenoiserGuideFlags::ENERGY_NORM_FIREFLY_MASK);

        let tuning = guides::Rr2GuideTuning::default();
        let rr2_uniforms = Rr2GuideUniforms {
            cam_right: cam.axes[0],
            half_fov_tan_x: cam.tangents[0],
            cam_up: cam.axes[1],
            half_fov_tan_y: cam.tangents[1],
            cam_back: cam.axes[2],
            unpack_flags,
            cam_origin: cam.cam_origin,
            moving_obj_count,
            inv_render_dims: [
                1.0 / render_dims[0].max(1) as f32,
                1.0 / render_dims[1].max(1) as f32,
            ],
            hit_dist_scale,
            hit_dist_max,
            dispatch_dims: render_dims,
            raw_scale,
            raw_max,
            trans_scale,
            trans_max,
            firefly_ratio: tuning.firefly_ratio,
            firefly_floor: tuning.firefly_floor,
            energy_min_gain: tuning.energy_min_gain,
            energy_max_gain: tuning.energy_max_gain,
            prev_vp_rows: prev_vp_opt.unwrap_or([[0.0; 4]; 4]),
            heap_tag: 0,
            rr2_flags,
            _pad: [0; 2],
        };

        crate::cardzones::own(
            cmd_list,
            "layer: Ray Reconstruction 2.0 guides (4-TLAS MVs + translucency + firefly/energy)",
        );
        #[cfg(feature = "diagnostics")]
        cmd_list.note_op(|| {
            String::from("pegasus RR 2.0 guide suite (FP16 diffuse/specular/normal+rgh/hitdist/obj-specmv/rawrefl/translucency/firefly)")
        });

        let (tr_tex, tr_fmt) = match trans_hit.as_ref() {
            Some(th) => (&th.surface.texture, th.srv_format),
            None => (&gb.surfaces[0].1.texture, srv_formats[0]),
        };

        // SAFETY: open command list, live descriptors, and tracked textures kept alive below.
        unsafe {
            for (idx, ((_, copy), fmt)) in gb.surfaces.iter().zip(srv_formats).enumerate() {
                let dst = rr2_ctx.cpu_handle(base_slot + idx as u32);
                host.device
                    .CreateShaderResourceView(&copy.texture, Some(&tex2d_srv(fmt)), dst);
                crate::shows::wrote(dst, Some(&copy.texture), "pegasus RR2 gbuffer SRV");
            }
            let hd_dst = rr2_ctx.cpu_handle(base_slot + 3);
            host.device
                .CreateShaderResourceView(hd_tex, Some(&tex2d_srv(hd_fmt)), hd_dst);
            crate::shows::wrote(
                hd_dst,
                Some(hd_tex),
                "pegasus RR2 specular hit-distance SRV",
            );

            let raw_dst = rr2_ctx.cpu_handle(base_slot + 4);
            host.device
                .CreateShaderResourceView(raw_tex, Some(&tex2d_srv(raw_fmt)), raw_dst);
            crate::shows::wrote(raw_dst, Some(raw_tex), "pegasus RR2 raw radiance SRV");

            let tr_dst = rr2_ctx.cpu_handle(base_slot + 5);
            host.device
                .CreateShaderResourceView(tr_tex, Some(&tex2d_srv(tr_fmt)), tr_dst);
            crate::shows::wrote(
                tr_dst,
                Some(tr_tex),
                "pegasus RR2 translucency hit-dist SRV",
            );

            let obj_dst = rr2_ctx.cpu_handle(base_slot + 6);
            host.device.CreateShaderResourceView(
                &rr2_ctx.obj_upload_buf,
                Some(&structured_srv(first_elem, moving_obj_count)),
                obj_dst,
            );
            crate::shows::wrote(
                obj_dst,
                Some(&rr2_ctx.obj_upload_buf),
                "pegasus RR2 4-TLAS moving objects SRV",
            );

            for (idx, (tex, fmt)) in guides.resources.iter().zip(TARGET_FORMATS).enumerate() {
                let dst = rr2_ctx.cpu_handle(base_slot + RR2_SRV_SLOTS + idx as u32);
                host.device.CreateUnorderedAccessView(
                    tex,
                    None::<&d3d12::ID3D12Resource>,
                    Some(&tex2d_uav(fmt)),
                    dst,
                );
                crate::shows::wrote(dst, Some(tex), "pegasus RR2 base guide UAV");
            }
            for (idx, (tex, fmt)) in rr2_extra
                .resources
                .iter()
                .zip(guides::RR2_EXTRA_TARGET_FORMATS)
                .enumerate()
            {
                let dst = rr2_ctx.cpu_handle(base_slot + RR2_SRV_SLOTS + UAV_SLOTS + idx as u32);
                host.device.CreateUnorderedAccessView(
                    tex,
                    None::<&d3d12::ID3D12Resource>,
                    Some(&tex2d_uav(fmt)),
                    dst,
                );
                crate::shows::wrote(dst, Some(tex), "pegasus RR2 extra guide UAV");
            }

            crate::barriers::record_textures_v7(v7, pre_barriers);
            raw_list.SetDescriptorHeaps(&[Some(rr2_ctx.heap.clone())]);
            raw_list.SetComputeRootSignature(&rr2_ctx.root_sig);
            raw_list.SetPipelineState(*rr2_pso);
            raw_list.SetComputeRoot32BitConstants(
                0,
                RR2_UNIFORM_DWORDS,
                (&raw const rr2_uniforms).cast(),
                0,
            );
            raw_list.SetComputeRootDescriptorTable(1, rr2_ctx.gpu_handle(base_slot));
            raw_list.Dispatch(
                render_dims[0].div_ceil(GROUP_EDGE),
                render_dims[1].div_ceil(GROUP_EDGE),
                1,
            );
            crate::barriers::record_textures_v7(v7, post_barriers);
        }

        for tex in &rr2_extra.resources {
            cmd_list.keep(tex);
        }
        cmd_list.keep(&rr2_ctx.obj_upload_buf);
        if let Some(th) = trans_hit.as_ref() {
            cmd_list.hold(Box::new(Arc::clone(&th.surface)));
        }
        out_translucency_ptr = Some(rr2_extra.resources[0].as_raw());
        out_firefly_ptr = Some(rr2_extra.resources[1].as_raw());
        guides::note_rr2_pass_recorded(trans_hit.is_some());
    } else {
        crate::cardzones::own(
            cmd_list,
            "layer: Ray Reconstruction's guides from the G-buffer",
        );
        #[cfg(feature = "diagnostics")]
        cmd_list.note_op(|| {
            String::from(
                "pegasus RR guide unpack (FP16 diffuse/specular/normal+rgh/hitdist/specmv/rawrefl)",
            )
        });

        let base_slot = ctx.alloc_ring_base();
        // SAFETY: open command list, live descriptors, and tracked textures kept alive below.
        unsafe {
            for (idx, ((_, copy), fmt)) in gb.surfaces.iter().zip(srv_formats).enumerate() {
                let dst = ctx.cpu_handle(base_slot + idx as u32);
                host.device
                    .CreateShaderResourceView(&copy.texture, Some(&tex2d_srv(fmt)), dst);
                crate::shows::wrote(dst, Some(&copy.texture), "pegasus RR gbuffer SRV");
            }
            let hd_dst = ctx.cpu_handle(base_slot + 3);
            host.device
                .CreateShaderResourceView(hd_tex, Some(&tex2d_srv(hd_fmt)), hd_dst);
            crate::shows::wrote(hd_dst, Some(hd_tex), "pegasus RR specular hit-distance SRV");

            let raw_dst = ctx.cpu_handle(base_slot + 4);
            host.device
                .CreateShaderResourceView(raw_tex, Some(&tex2d_srv(raw_fmt)), raw_dst);
            crate::shows::wrote(raw_dst, Some(raw_tex), "pegasus Beer RR raw radiance SRV");

            for (idx, (tex, fmt)) in guides.resources.iter().zip(TARGET_FORMATS).enumerate() {
                let dst = ctx.cpu_handle(base_slot + SRV_SLOTS + idx as u32);
                host.device.CreateUnorderedAccessView(
                    tex,
                    None::<&d3d12::ID3D12Resource>,
                    Some(&tex2d_uav(fmt)),
                    dst,
                );
                crate::shows::wrote(dst, Some(tex), "pegasus RR guide UAV");
            }
            crate::barriers::record_textures_v7(v7, pre_barriers);
            raw_list.SetDescriptorHeaps(&[Some(ctx.heap.clone())]);
            raw_list.SetComputeRootSignature(&ctx.root_sig);
            raw_list.SetPipelineState(pso);
            raw_list.SetComputeRoot32BitConstants(
                0,
                UNIFORM_DWORDS,
                (&raw const uniforms).cast(),
                0,
            );
            raw_list.SetComputeRootDescriptorTable(1, ctx.gpu_handle(base_slot));
            raw_list.Dispatch(
                render_dims[0].div_ceil(GROUP_EDGE),
                render_dims[1].div_ceil(GROUP_EDGE),
                1,
            );
            crate::barriers::record_textures_v7(v7, post_barriers);
        }
    }

    if crate::diag_snapshot::is_recording() {
        crate::cardzones::own(cmd_list, crate::diag_snapshot::targets::ZONE_DIAG_READBACK);
        crate::diag_snapshot::targets::capture_rr_guides(
            cmd_list,
            &guides.resources[0],
            &guides.resources[1],
            &guides.resources[2],
            hit_dist.is_some().then_some(&guides.resources[3]),
        );
    }

    for tex in &guides.resources {
        cmd_list.keep(tex);
    }
    for (_, copy) in &gb.surfaces {
        cmd_list.hold(Box::new(Arc::clone(copy)));
    }
    if let Some(rf) = raw_frame.as_ref() {
        cmd_list.keep(&rf.radiance.resource);
        cmd_list.hold(Box::new(Arc::clone(&rf.radiance)));
    }
    if let Some(hd) = hit_dist.as_ref() {
        match hd {
            HitDistSource::RawOwned(snap) => {
                cmd_list.keep(&snap.resource);
                cmd_list.hold(Box::new(Arc::clone(snap)));
            }
            HitDistSource::SpatialOwned(snap) => {
                cmd_list.keep(&snap.resource);
                cmd_list.hold(Box::new(Arc::clone(snap)));
            }
            HitDistSource::RaytraceTitle(entry) => {
                cmd_list.hold(Box::new(Arc::clone(&entry.surface)));
            }
        }
        HIT_DIST_BOUND_COUNT.fetch_add(1, Ordering::Relaxed);
        let first_for_source = match hd {
            HitDistSource::RawOwned(_) => !LOGGED_RAW_HIT_DIST.swap(true, Ordering::Relaxed),
            HitDistSource::SpatialOwned(_) => {
                !LOGGED_SPATIAL_HIT_DIST.swap(true, Ordering::Relaxed)
            }
            HitDistSource::RaytraceTitle(_) => {
                !LOGGED_FALLBACK_HIT_DIST.swap(true, Ordering::Relaxed)
            }
        };
        if first_for_source {
            let hd_dims = hd.dims();
            tracing::info!(
                source = hd.source_label(),
                hit_w = hd_dims[0],
                hit_h = hd_dims[1],
                hit_fmt = hd.srv_format().0,
                render_w = render_dims[0],
                render_h = render_dims[1],
                direct_1to1 = hit_dist_direct,
                "pegasus RR bound world-space SpecularHitDistance guide (DLSSD.SpecularHitDistance)"
            );
        }
    }
    draw_state.after_foreign(cmd_list);

    if GUIDE_PASS_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            render_w = render_dims[0],
            render_h = render_dims[1],
            gbuf_w = tex_dims[0],
            gbuf_h = tex_dims[1],
            formats = format_args!(
                "{} {} {}",
                gb.formats[0].0, gb.formats[1].0, gb.formats[2].0
            ),
            albedo_srgb = gb.albedo_is_srgb,
            has_specular_hit_distance = has_hit_dist,
            "pegasus RR first guide unpack pass recorded"
        );
    }

    Some(Guides {
        diffuse: guides.resources[0].as_raw(),
        specular: guides.resources[1].as_raw(),
        normals: guides.resources[2].as_raw(),
        specular_hit_distance: has_hit_dist.then(|| guides.resources[3].as_raw()),
        specular_motion_vectors: prev_vp_opt.map(|_| guides.resources[4].as_raw()),
        raw_specular_radiance: raw_frame.as_ref().map(|_| guides.resources[5].as_raw()),
        translucency_guide: out_translucency_ptr,
        firefly_mask: out_firefly_ptr,
        world_to_view: cam.world_to_view,
        view_to_clip: cam.view_to_clip,
        aspect: cam.aspect,
        render_dims,
        flags: guide_flags,
    })
}

fn active_viz_channel() -> u32 {
    enum VizPolicy {
        Fixed(u32),
        Rotating(std::time::Instant, f32),
    }
    static POLICY: OnceLock<VizPolicy> = OnceLock::new();
    let policy = POLICY.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_RR_SHOW").unwrap_or_default();
        match raw.trim() {
            "albedo" | "1" => VizPolicy::Fixed(1),
            "specular" | "2" => VizPolicy::Fixed(2),
            "normal" | "3" => VizPolicy::Fixed(3),
            "roughness" | "4" => VizPolicy::Fixed(4),
            "hitdist" | "5" => VizPolicy::Fixed(5),
            "rawrefl" | "6" => VizPolicy::Fixed(6),
            "specmv" | "7" => VizPolicy::Fixed(7),
            s if s == "cycle" || s.starts_with("cycle:") => {
                let period = s
                    .strip_prefix("cycle:")
                    .and_then(|num| num.trim().parse::<f32>().ok())
                    .filter(|secs| *secs >= 0.5)
                    .unwrap_or(4.0);
                VizPolicy::Rotating(std::time::Instant::now(), period)
            }
            _ => VizPolicy::Fixed(0),
        }
    });
    match policy {
        VizPolicy::Fixed(ch) => *ch,
        VizPolicy::Rotating(start, step_secs) => {
            static PREV_CH: atomic::AtomicU32 = atomic::AtomicU32::new(u32::MAX);
            let ch = (start.elapsed().as_secs_f32() / step_secs) as u32 % 5;
            if PREV_CH.swap(ch, Ordering::Relaxed) != ch {
                let labels = [
                    "final",
                    "diffuse_albedo",
                    "specular_albedo",
                    "world_normal",
                    "roughness",
                ];
                tracing::info!(
                    frame = crate::frame::frame_index(),
                    channel = labels[ch as usize],
                    "pegasus RR guide viewer channel"
                );
            }
            ch
        }
    }
}

/// Optionally overwrites the upscaled output with a debug RR guide channel (`PEGASUS_RR_SHOW`).
pub(crate) fn show(
    cmd_list: &HostList,
    draw_state: &mut crate::draw::State,
    output_ptr: *mut c_void,
    render_dims: [u32; 2],
    output_dims: [u32; 2],
) {
    let channel = active_viz_channel();
    if channel == 0 || DISABLED_REASON.get().is_some() {
        return;
    }
    // SAFETY: borrowed host output texture valid for duration of this call.
    let Some(out_tex) = (unsafe { d3d12::ID3D12Resource::from_raw_borrowed(&output_ptr) }) else {
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some(ctx) = acquire_extractor(&host.device) else {
        return;
    };
    let Some(pso) = ctx.pso(&host.device, PSO_VIZ) else {
        return;
    };
    let Some(guides) = ctx
        .surfaces
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
    else {
        return;
    };

    // SAFETY: live D3D12 output texture.
    let out_desc = unsafe { out_tex.GetDesc() };
    let uniforms = UnpackUniforms {
        cam_right: [0.0; 3],
        half_fov_tan_x: 0.0,
        cam_up: [0.0; 3],
        half_fov_tan_y: 0.0,
        cam_back: [0.0; 3],
        unpack_flags: 0,
        inv_render_dims: [0.0; 2],
        viz_uv_scale: [
            render_dims[0] as f32 / output_dims[0].max(1) as f32,
            render_dims[1] as f32 / output_dims[1].max(1) as f32,
        ],
        hit_dist_scale: [1.0, 1.0],
        hit_dist_max: [0, 0],
        dispatch_dims: output_dims,
        viz_channel: channel,
        heap_tag: 0,
        raw_scale: [1.0, 1.0],
        raw_max: [0, 0],
        prev_vp_rows: [[0.0; 4]; 4],
    };

    let base_slot = ctx.alloc_ring_base();
    crate::cardzones::own(
        cmd_list,
        "layer: a Ray Reconstruction guide drawn over the picture",
    );
    let raw_list = cmd_list.d3d_list();
    // SAFETY: open list, live output in UAV layout, and extracted guide SRVs.
    unsafe {
        let fifth_idx = if channel == 7 { 4 } else { 5 };
        let viz_srvs = [
            (&guides.resources[0], TARGET_FORMATS[0]),
            (&guides.resources[1], TARGET_FORMATS[1]),
            (&guides.resources[2], TARGET_FORMATS[2]),
            (&guides.resources[3], TARGET_FORMATS[3]),
            (&guides.resources[fifth_idx], TARGET_FORMATS[fifth_idx]),
        ];
        for (idx, (tex, fmt)) in viz_srvs.into_iter().enumerate() {
            let dst = ctx.cpu_handle(base_slot + idx as u32);
            host.device
                .CreateShaderResourceView(tex, Some(&tex2d_srv(fmt)), dst);
            crate::shows::wrote(dst, Some(tex), "pegasus RR viz SRV");
        }
        for idx in SRV_SLOTS..SLOTS_PER_DISPATCH {
            let dst = ctx.cpu_handle(base_slot + idx);
            host.device.CreateUnorderedAccessView(
                out_tex,
                None::<&d3d12::ID3D12Resource>,
                Some(&tex2d_uav(out_desc.Format)),
                dst,
            );
            crate::shows::wrote(dst, Some(out_tex), "pegasus RR viz UAV");
        }
        raw_list.SetDescriptorHeaps(&[Some(ctx.heap.clone())]);
        raw_list.SetComputeRootSignature(&ctx.root_sig);
        raw_list.SetPipelineState(pso);
        raw_list.SetComputeRoot32BitConstants(0, UNIFORM_DWORDS, (&raw const uniforms).cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, ctx.gpu_handle(base_slot));
        raw_list.Dispatch(
            output_dims[0].div_ceil(GROUP_EDGE),
            output_dims[1].div_ceil(GROUP_EDGE),
            1,
        );
    }

    for tex in &guides.resources {
        cmd_list.keep(tex);
    }
    draw_state.after_foreign(cmd_list);
}

/// Returns total Ray Reconstruction guide unpack passes recorded so far.
pub fn passes() -> u64 {
    GUIDE_PASS_COUNT.load(Ordering::Relaxed)
}

/// Returns total Ray Reconstruction frames where `DLSSD.SpecularHitDistance` was bound.
pub fn hit_distance_passes() -> u64 {
    HIT_DIST_BOUND_COUNT.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raytrace_vbuffer_hit_distance_offsets_and_formats_match_verified_shaders() {
        for hash in [
            "6d7fe7745ab9c6d8",
            "41d9434155880e8a",
            "08e50a381bf0a55d",
            "8e5d070d8d4793ea",
        ] {
            assert_eq!(raytrace_vbuffer_hit_dist_offset(hash), Some(576));
        }
        for hash in ["0fa0a1fcb90a8d21", "381ef16494cc782d"] {
            assert_eq!(raytrace_vbuffer_hit_dist_offset(hash), Some(544));
        }
        assert_eq!(raytrace_vbuffer_hit_dist_offset("b1eb5db361c10621"), None);

        assert_eq!(
            hit_dist_srv_format(dxgi::DXGI_FORMAT_R16_FLOAT),
            Some(dxgi::DXGI_FORMAT_R16_FLOAT)
        );
        assert_eq!(
            hit_dist_srv_format(dxgi::DXGI_FORMAT_R16_TYPELESS),
            Some(dxgi::DXGI_FORMAT_R16_FLOAT)
        );
        assert_eq!(
            hit_dist_srv_format(dxgi::DXGI_FORMAT_R32_TYPELESS),
            Some(dxgi::DXGI_FORMAT_R32_FLOAT)
        );
        assert_eq!(hit_dist_srv_format(dxgi::DXGI_FORMAT_R8_UINT), None);
        assert_eq!(TARGET_FORMATS.len(), 6);
        assert_eq!(TARGET_FORMATS[0], dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(TARGET_FORMATS[1], dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(TARGET_FORMATS[2], dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(TARGET_FORMATS[3], dxgi::DXGI_FORMAT_R16_FLOAT);
        assert_eq!(TARGET_FORMATS[4], dxgi::DXGI_FORMAT_R16G16_FLOAT);
        assert_eq!(TARGET_FORMATS[5], dxgi::DXGI_FORMAT_R16G16B16A16_FLOAT);
        assert_eq!(UNIFORM_DWORDS, 44);
    }

    #[test]
    fn spatial_filter_and_temporal_resolve_hashes_and_clear_cadence() {
        assert!(is_spatial_filter("63381c3250b287fa"));
        assert!(is_spatial_filter("ff6fdf23ce0b9048"));
        assert!(!is_spatial_filter("71883e40620a567a"));
        assert!(!is_spatial_filter("6d7fe7745ab9c6d8"));

        assert!(touches_shader("63381c3250b287fa"));
        assert!(touches_shader("ff6fdf23ce0b9048"));
        assert!(!touches_shader("71883e40620a567a"));

        assert!(is_temporal_resolve_opaque("71883e40620a567a"));
        assert!(is_temporal_resolve_opaque("3c9d23fa83d63d43"));
        assert!(!is_temporal_resolve_opaque("9a33a94e28209a2f")); // Water, not Opaque

        // Pre-clear once before #3169 (Std), skip before #3170 on same pass/resource.
        assert!(should_preclear_spatial_f10(
            None,
            0,
            0,
            false,
            false,
            100,
            1,
            0xBEEF,
            SPATIAL_FILTER_STD_HASH
        ));
        assert!(!should_preclear_spatial_f10(
            Some(100),
            1,
            0xBEEF,
            true,
            true,
            100,
            1,
            0xBEEF,
            SPATIAL_FILTER_HASH
        ));
        // Even if `Present` advances `cur_frame` mid-list (100 -> 101), do not wipe #3169.
        assert!(!should_preclear_spatial_f10(
            Some(100),
            1,
            0xBEEF,
            true,
            true,
            101,
            1,
            0xBEEF,
            SPATIAL_FILTER_HASH
        ));
        // Even if #3170 runs on a second list after `Present` crossed (100 -> 101) before
        // snapshot_spatial_f10 fires, preserve #3169's output.
        assert!(!should_preclear_spatial_f10(
            Some(100),
            1,
            0xBEEF,
            true,
            true,
            101,
            2,
            0xBEEF,
            SPATIAL_FILTER_HASH
        ));
        // Once the snapshot clears `cleared_pending_snap`, the next pass pre-clears again
        // (even for a lone `CS_SpatialFilter` on a fresh list).
        assert!(should_preclear_spatial_f10(
            Some(100),
            1,
            0xBEEF,
            true,
            false,
            101,
            3,
            0xBEEF,
            SPATIAL_FILTER_HASH
        ));
        // Next frame `CS_SpatialFilter_Std` on a new list pre-clears again.
        assert!(should_preclear_spatial_f10(
            Some(100),
            1,
            0xBEEF,
            true,
            false,
            101,
            3,
            0xBEEF,
            SPATIAL_FILTER_STD_HASH
        ));
        // Temporal fallback snap triggers when cleared_pending_snap is true and fresh,
        // including across a `Present` boundary (100 -> 101), and stops once snapped.
        assert!(should_snapshot_before_temporal(
            Some(100),
            0xBEEF,
            true,
            100,
            0xBEEF
        ));
        assert!(should_snapshot_before_temporal(
            Some(100),
            0xBEEF,
            true,
            101,
            0xBEEF
        ));
        assert!(!should_snapshot_before_temporal(
            Some(100),
            0xBEEF,
            false,
            101,
            0xBEEF
        ));
        assert!(!should_snapshot_before_temporal(
            Some(100),
            0xBEEF,
            true,
            103,
            0xBEEF
        ));
        assert!(!should_snapshot_before_temporal(
            Some(100),
            0xBEEF,
            true,
            100,
            0xDEAD
        ));
    }

    #[test]
    fn raytrace_vbuffer_filters_opaque_only_and_allows_pipelined_lookahead_freshness() {
        assert!(is_opaque_raytrace_vbuffer_kind(Some(0)));
        assert!(!is_opaque_raytrace_vbuffer_kind(Some(1))); // Alpha rejected
        assert!(!is_opaque_raytrace_vbuffer_kind(Some(2))); // Water rejected
        assert!(!is_opaque_raytrace_vbuffer_kind(None));

        // cur - seen in {0, 1, 2} is fresh (covers RAGE's 1-frame worker lookahead + F10 lead-in).
        assert!(is_hit_distance_fresh(500, 500));
        assert!(is_hit_distance_fresh(499, 500));
        assert!(is_hit_distance_fresh(498, 500));
        assert!(is_hit_distance_fresh(501, 500)); // concurrent Present + worker update
        // cur - seen >= 3 is stale (~40+ ms after reflections stop).
        assert!(!is_hit_distance_fresh(497, 500));
        assert!(!is_hit_distance_fresh(0, 3));
        assert!(!is_hit_distance_fresh(0, 100));
    }

    #[test]
    fn spatial_active_dims_and_signed_hit_distance_decoding() {
        // Half-res High reflection trace rect inside full-res 2224x1248 f10 texture.
        assert_eq!(
            parse_spatial_active_dims([1112.0, 624.0, 1.0 / 1112.0, 1.0 / 624.0], [2224, 1248]),
            Some([1112, 624])
        );
        // Full-res Ultra reflection trace rect matches 1:1.
        assert_eq!(
            parse_spatial_active_dims([2224.0, 1248.0, 1.0 / 2224.0, 1.0 / 1248.0], [2224, 1248]),
            Some([2224, 1248])
        );
        // Out-of-bounds, mismatched reciprocals, non-integer, or non-finite values rejected.
        assert_eq!(
            parse_spatial_active_dims([4096.0, 2160.0, 1.0 / 4096.0, 1.0 / 2160.0], [2224, 1248]),
            None
        );
        assert_eq!(
            parse_spatial_active_dims([1112.0, 624.0, 0.5, 0.5], [2224, 1248]),
            None
        );
        assert_eq!(
            parse_spatial_active_dims([1112.5, 624.0, 1.0 / 1112.5, 1.0 / 624.0], [2224, 1248]),
            None
        );
        assert_eq!(
            parse_spatial_active_dims([f32::NAN, 624.0, 0.0, 1.0 / 624.0], [2224, 1248]),
            None
        );

        // Signed f10.x decode contract:
        // - Valid filtered geometry hit (`-t`) -> `+t`
        assert_eq!(decode_spatial_hit_distance(-12.5), 12.5);
        // - Valid filtered sky reflection (`-10000.0`) -> `10000.0` (infinity parallax for RR)
        assert_eq!(decode_spatial_hit_distance(-10000.0), 10000.0);
        // - Valid filtered huge distance clamps to FP16 max `65504.0`
        assert_eq!(decode_spatial_hit_distance(-90000.0), 65504.0);
        // - Zero-weight fallback valid neighbor hit (`+t < 9999`) -> `+t`
        assert_eq!(decode_spatial_hit_distance(4.25), 4.25);
        // - Zero-weight fallback miss sentinel (`+10000.0`) -> `0.0`
        assert_eq!(decode_spatial_hit_distance(10000.0), 0.0);
        // - Cleared / unwritten tile (`0.0`, `-0.0`) & non-finite -> `0.0`
        assert_eq!(decode_spatial_hit_distance(0.0), 0.0);
        assert_eq!(decode_spatial_hit_distance(-0.0), 0.0);
        assert_eq!(decode_spatial_hit_distance(f32::NAN), 0.0);
        assert_eq!(decode_spatial_hit_distance(f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn rr_guide_and_clear_hlsl_compile_cleanly_with_fxc() {
        let unpack = crate::host::compile(GUIDE_SHADER_HLSL, s!("cs_main"), s!("cs_5_1"))
            .expect("GUIDE_SHADER_HLSL unpack variant must compile");
        assert!(!unpack.is_empty());

        let viz_src = format!("#define VIZ_OVERLAY 1\n{GUIDE_SHADER_HLSL}");
        let viz = crate::host::compile(&viz_src, s!("cs_main"), s!("cs_5_1"))
            .expect("GUIDE_SHADER_HLSL viz variant must compile");
        assert!(!viz.is_empty());

        let clear = crate::host::compile(CLEAR_F10_HLSL, s!("cs_clear"), s!("cs_5_1"))
            .expect("CLEAR_F10_HLSL must compile");
        assert!(!clear.is_empty());

        let rr2_cs51 = crate::host::compile(RR2_GUIDES_CS51_HLSL, s!("cs_main"), s!("cs_5_1"))
            .expect("RR2_GUIDES_CS51_HLSL fallback must compile cleanly");
        assert!(!rr2_cs51.is_empty());
        assert_eq!(RR2_UNIFORM_DWORDS, 56);
        assert_eq!(RR2_OBJ_STRIDE, 64);
    }
}
