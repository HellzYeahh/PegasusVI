//! Phase 4A `depth-copy`: intercept 1:1 `D16` cached shadow-map copies
//! (`CS_DepthCopy` / `CS_DepthCopyMasked`) and record native
//! `CopyTextureRegion` directly on the real host depth subresources, bypassing
//! UAV colour-twin allocation and copy churn.
//!
//! # Subresource & Tier Staging Rules
//! - Strictly decodes 2D / 2DArray `D16` SRV and UAV descriptor words
//!   (`D3D12_SHADER_RESOURCE_VIEW_DESC` / `D3D12_UNORDERED_ACCESS_VIEW_DESC`),
//!   skipping buffers, non-D16 views, MSAA textures, and ambiguous multi-mip or
//!   multi-slice views so subresource 0 is NEVER overwritten blindly.
//! - Extracts exact `(mip_slice, array_slice)` and computes exact D3D12
//!   subresource index `mip + array * mip_levels` plus mip dimensions
//!   `(max(1, w >> mip), max(1, h >> mip))`.
//! - When `dst_tier <= src_tier` (same tier or copying into a smaller/equal
//!   shadow tier), records a single direct `CopyTextureRegion(dst, src, box)`.
//! - When `dst_tier > src_tier` (copying a lower-tier cached shadow map into a
//!   higher-tier target atlas subresource, e.g. `512×512 mip 0 -> 1024×1024 mip 1`),
//!   routes through an intermediate 256B-row-aligned `DXGI_FORMAT_R16_UNORM`
//!   buffer (`CopyTextureRegion(src -> staging)`, `COPY_DEST -> COPY_SOURCE`,
//!   `CopyTextureRegion(staging -> dst)`).
//! - Flushes pending `DrawState` indirect/mega draws before issuing raw barriers
//!   and `CopyTextureRegion`.
//! - Diagnostic opt-out: `PEGASUS_DEPTH_COPY=0` (or `off`/`false`).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BOX, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY, D3D12_SUBRESOURCE_FOOTPRINT,
    D3D12_TEXTURE_COPY_LOCATION, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
    D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM,
    DXGI_FORMAT_UNKNOWN,
};

use crate::host::HostList;
use crate::hostmem::HostPool;
use crate::object::This;

/// `D3D12_RESOURCE_STATE_COPY_DEST` / `COPY_SOURCE` legacy bits for `list::copies::uses`.
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// Diagnostic opt-out parser for `PEGASUS_DEPTH_COPY` (default ON).
pub(crate) fn parse_enabled_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")),
    }
}

/// Returns whether native `CopyTextureRegion` replacement for D16 depth copies is enabled.
#[inline]
pub(crate) fn is_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_DEPTH_COPY").ok();
        let on = parse_enabled_env(raw.as_deref());
        tracing::info!(
            enabled = on,
            "list/depth_copy: native CopyTextureRegion shadow depth copy policy"
        );
        on
    })
}

/// Which depth-copy compute shader is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DepthCopyShader {
    /// `CS_DepthCopy` (`shadowSmartBlit::DepthCopy`): unconditional 1:1 depth copy.
    Unmasked,
    /// `CS_DepthCopyMasked` (`shadowSmartBlit::DepthCopyMasked`): masked depth copy.
    Masked,
    /// Any other shader.
    None,
}

/// Decoded single-subresource 2D `D16` texture view target extracted from
/// `descriptor::View::Shader` or `descriptor::View::Unordered`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedD16Subresource {
    pub(crate) format: DXGI_FORMAT,
    pub(crate) subresource: u32,
    pub(crate) sub_width: u32,
    pub(crate) sub_height: u32,
    pub(crate) resource_tier: u32,
    pub(crate) sample_count: u32,
}

/// Describes one candidate 1:1 D16 cached shadow map copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DepthCopyRequest {
    pub(crate) shader: DepthCopyShader,
    pub(crate) src_format: DXGI_FORMAT,
    pub(crate) dst_format: DXGI_FORMAT,
    pub(crate) src_width: u32,
    pub(crate) src_height: u32,
    pub(crate) dst_width: u32,
    pub(crate) dst_height: u32,
    pub(crate) src_samples: u32,
    pub(crate) dst_samples: u32,
    pub(crate) src_subresource: u32,
    pub(crate) dst_subresource: u32,
    /// `[left, top, right, bottom]` inside `src_subresource`.
    pub(crate) src_rect: [u32; 4],
    /// `[dst_x, dst_y]` inside `dst_subresource`.
    pub(crate) dst_origin: [u32; 2],
    /// Source shadow-map resolution tier (e.g. 512, 1024, 2048).
    pub(crate) src_tier: u32,
    /// Destination shadow-map resolution tier (e.g. 512, 1024, 2048).
    pub(crate) dst_tier: u32,
    /// True when `CS_DepthCopyMasked` has a non-trivial active mask requiring pixel-wise test.
    pub(crate) has_active_mask: bool,
}

/// Planned execution path for a `CS_DepthCopy` / `CS_DepthCopyMasked` dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DepthCopyRoute {
    /// Direct single `CopyTextureRegion(dst, src, box)` (`dst_tier <= src_tier`).
    DirectCopyTextureRegion {
        src_subresource: u32,
        dst_subresource: u32,
        /// `[left, top, front, right, bottom, back]`
        src_box: [u32; 6],
        /// `[x, y, z]`
        dst_origin: [u32; 3],
    },
    /// Intermediate staged `CopyTextureRegion` (`dst_tier > src_tier`).
    StagedCopyTextureRegion {
        src_subresource: u32,
        dst_subresource: u32,
        src_box: [u32; 6],
        dst_origin: [u32; 3],
        row_pitch: u32,
        staging_bytes: u64,
    },
    /// Keep original compute dispatch unchanged.
    FallbackCompute,
}

/// True for 16-bit single-plane depth/typeless shadow formats.
#[inline]
pub(crate) fn is_d16_family(fmt: DXGI_FORMAT) -> bool {
    matches!(
        fmt,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_TYPELESS
    )
}

#[inline]
fn host_view_desc<D: Copy>(words: &[u32; 10]) -> D {
    const { assert!(size_of::<D>() <= size_of::<[u32; 10]>()) };
    let mut renamed = *words;
    renamed[0] = crate::resource::pc_format(words[0]);
    // SAFETY: plain D3D12 POD view struct matching `HostViewWords` layout.
    unsafe { renamed.as_ptr().cast::<D>().read_unaligned() }
}

/// Decodes a single 2D/2DArray `D16` SRV subresource from `tex_desc` and optional
/// title `HostViewWords`. Returns `None` for buffers, non-2D/non-D16 textures,
/// MSAA textures, or ambiguous multi-mip / multi-slice views.
pub(crate) fn decode_d16_srv_subresource(
    tex_desc: &D3D12_RESOURCE_DESC,
    view_words: Option<&[u32; 10]>,
) -> Option<ResolvedD16Subresource> {
    if tex_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || tex_desc.SampleDesc.Count != 1
        || !is_d16_family(tex_desc.Format)
        || tex_desc.MipLevels == 0
        || tex_desc.DepthOrArraySize == 0
    {
        return None;
    }
    let mip_levels = u32::from(tex_desc.MipLevels);
    let array_slices = u32::from(tex_desc.DepthOrArraySize);
    let (mip_slice, array_slice, view_fmt) = match view_words {
        None => {
            if mip_levels != 1 || array_slices != 1 {
                return None;
            }
            (0u32, 0u32, tex_desc.Format)
        }
        Some(words) => {
            let srv: D3D12_SHADER_RESOURCE_VIEW_DESC = host_view_desc(words);
            if srv.Format != DXGI_FORMAT_UNKNOWN && !is_d16_family(srv.Format) {
                return None;
            }
            let fmt = if srv.Format == DXGI_FORMAT_UNKNOWN {
                tex_desc.Format
            } else {
                srv.Format
            };
            match srv.ViewDimension {
                D3D12_SRV_DIMENSION_TEXTURE2D => {
                    // SAFETY: `ViewDimension == TEXTURE2D`.
                    let t2d = unsafe { srv.Anonymous.Texture2D };
                    let visible_mips = if t2d.MipLevels == u32::MAX {
                        mip_levels.saturating_sub(t2d.MostDetailedMip)
                    } else {
                        t2d.MipLevels
                    };
                    if visible_mips != 1 || t2d.PlaneSlice != 0 {
                        return None;
                    }
                    (t2d.MostDetailedMip, 0u32, fmt)
                }
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                    // SAFETY: `ViewDimension == TEXTURE2DARRAY`.
                    let arr = unsafe { srv.Anonymous.Texture2DArray };
                    let visible_mips = if arr.MipLevels == u32::MAX {
                        mip_levels.saturating_sub(arr.MostDetailedMip)
                    } else {
                        arr.MipLevels
                    };
                    if visible_mips != 1 || arr.ArraySize != 1 || arr.PlaneSlice != 0 {
                        return None;
                    }
                    (arr.MostDetailedMip, arr.FirstArraySlice, fmt)
                }
                _ => return None,
            }
        }
    };
    if mip_slice >= mip_levels || array_slice >= array_slices {
        return None;
    }
    let full_w = u32::try_from(tex_desc.Width).ok()?;
    let full_h = tex_desc.Height;
    let sub_width = (full_w >> mip_slice).max(1);
    let sub_height = (full_h >> mip_slice).max(1);
    let subresource = mip_slice.checked_add(array_slice.checked_mul(mip_levels)?)?;
    Some(ResolvedD16Subresource {
        format: view_fmt,
        subresource,
        sub_width,
        sub_height,
        resource_tier: full_w.max(full_h),
        sample_count: tex_desc.SampleDesc.Count,
    })
}

/// Decodes a single 2D/2DArray `D16` UAV subresource from `tex_desc` and optional
/// title `HostViewWords`. Returns `None` for buffers, non-2D/non-D16 textures,
/// MSAA textures, or multi-slice UAV views.
pub(crate) fn decode_d16_uav_subresource(
    tex_desc: &D3D12_RESOURCE_DESC,
    view_words: Option<&[u32; 10]>,
) -> Option<ResolvedD16Subresource> {
    if tex_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || tex_desc.SampleDesc.Count != 1
        || !is_d16_family(tex_desc.Format)
        || tex_desc.MipLevels == 0
        || tex_desc.DepthOrArraySize == 0
    {
        return None;
    }
    let mip_levels = u32::from(tex_desc.MipLevels);
    let array_slices = u32::from(tex_desc.DepthOrArraySize);
    let (mip_slice, array_slice, view_fmt) = match view_words {
        None => {
            if mip_levels != 1 || array_slices != 1 {
                return None;
            }
            (0u32, 0u32, tex_desc.Format)
        }
        Some(words) => {
            let uav: D3D12_UNORDERED_ACCESS_VIEW_DESC = host_view_desc(words);
            if uav.Format != DXGI_FORMAT_UNKNOWN && !is_d16_family(uav.Format) {
                return None;
            }
            let fmt = if uav.Format == DXGI_FORMAT_UNKNOWN {
                tex_desc.Format
            } else {
                uav.Format
            };
            match uav.ViewDimension {
                D3D12_UAV_DIMENSION_TEXTURE2D => {
                    // SAFETY: `ViewDimension == TEXTURE2D`.
                    let t2d = unsafe { uav.Anonymous.Texture2D };
                    if t2d.PlaneSlice != 0 {
                        return None;
                    }
                    (t2d.MipSlice, 0u32, fmt)
                }
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                    // SAFETY: `ViewDimension == TEXTURE2DARRAY`.
                    let arr = unsafe { uav.Anonymous.Texture2DArray };
                    if arr.ArraySize != 1 || arr.PlaneSlice != 0 {
                        return None;
                    }
                    (arr.MipSlice, arr.FirstArraySlice, fmt)
                }
                _ => return None,
            }
        }
    };
    if mip_slice >= mip_levels || array_slice >= array_slices {
        return None;
    }
    let full_w = u32::try_from(tex_desc.Width).ok()?;
    let full_h = tex_desc.Height;
    let sub_width = (full_w >> mip_slice).max(1);
    let sub_height = (full_h >> mip_slice).max(1);
    let subresource = mip_slice.checked_add(array_slice.checked_mul(mip_levels)?)?;
    Some(ResolvedD16Subresource {
        format: view_fmt,
        subresource,
        sub_width,
        sub_height,
        resource_tier: full_w.max(full_h),
        sample_count: tex_desc.SampleDesc.Count,
    })
}

/// Pure routing decision for `CS_DepthCopy` / `CS_DepthCopyMasked`.
pub(crate) fn plan_depth_copy(enabled: bool, req: &DepthCopyRequest) -> DepthCopyRoute {
    if !enabled || req.shader == DepthCopyShader::None {
        return DepthCopyRoute::FallbackCompute;
    }
    if req.shader == DepthCopyShader::Masked && req.has_active_mask {
        return DepthCopyRoute::FallbackCompute;
    }
    if !is_d16_family(req.src_format) || !is_d16_family(req.dst_format) {
        return DepthCopyRoute::FallbackCompute;
    }
    if req.src_samples != 1 || req.dst_samples != 1 {
        return DepthCopyRoute::FallbackCompute;
    }
    let [left, top, right, bottom] = req.src_rect;
    if right <= left || bottom <= top {
        return DepthCopyRoute::FallbackCompute;
    }
    let copy_w = right - left;
    let copy_h = bottom - top;
    if right > req.src_width || bottom > req.src_height {
        return DepthCopyRoute::FallbackCompute;
    }
    let [dst_x, dst_y] = req.dst_origin;
    if dst_x.saturating_add(copy_w) > req.dst_width || dst_y.saturating_add(copy_h) > req.dst_height
    {
        return DepthCopyRoute::FallbackCompute;
    }
    if req.src_tier == 0 || req.dst_tier == 0 {
        return DepthCopyRoute::FallbackCompute;
    }

    let src_box = [left, top, 0, right, bottom, 1];
    let dst_origin = [dst_x, dst_y, 0];

    if req.dst_tier > req.src_tier {
        let raw_row = copy_w.saturating_mul(2);
        let pitch_align = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        let row_pitch = raw_row.next_multiple_of(pitch_align);
        let Some(staging_bytes) = u64::from(row_pitch).checked_mul(u64::from(copy_h)) else {
            return DepthCopyRoute::FallbackCompute;
        };
        DepthCopyRoute::StagedCopyTextureRegion {
            src_subresource: req.src_subresource,
            dst_subresource: req.dst_subresource,
            src_box,
            dst_origin,
            row_pitch,
            staging_bytes,
        }
    } else {
        DepthCopyRoute::DirectCopyTextureRegion {
            src_subresource: req.src_subresource,
            dst_subresource: req.dst_subresource,
            src_box,
            dst_origin,
        }
    }
}

/// Records the planned native `CopyTextureRegion` (direct or staged) onto `host`.
///
/// # Safety
/// `host` must be an open recording list and `src_res` / `dst_res` must be live D3D12
/// resources matching `route` dimensions and subresources.
pub(crate) unsafe fn record_native_depth_copy(
    host: &HostList,
    src_title: This,
    dst_title: This,
    src_res: &ID3D12Resource,
    dst_res: &ID3D12Resource,
    route: DepthCopyRoute,
    staging_override: Option<ID3D12Resource>,
) -> bool {
    match route {
        DepthCopyRoute::FallbackCompute => false,
        DepthCopyRoute::DirectCopyTextureRegion {
            src_subresource,
            dst_subresource,
            src_box,
            dst_origin,
        } => {
            if !src_title.is_null() {
                super::copies::uses(host, src_title, COPY_SOURCE);
            }
            if !dst_title.is_null() {
                super::copies::uses(host, dst_title, COPY_DEST);
                crate::texture::host_written(dst_title);
            }
            let src_loc = subresource_location(src_res, src_subresource);
            let dst_loc = subresource_location(dst_res, dst_subresource);
            let d3d_box = D3D12_BOX {
                left: src_box[0],
                top: src_box[1],
                front: src_box[2],
                right: src_box[3],
                bottom: src_box[4],
                back: src_box[5],
            };
            host.coalesce.note_mixed_work();
            // SAFETY: open list, live resources, validated 1:1 D16 box.
            unsafe {
                host.d3d_list().CopyTextureRegion(
                    &dst_loc,
                    dst_origin[0],
                    dst_origin[1],
                    dst_origin[2],
                    &src_loc,
                    Some(&d3d_box),
                );
            }
            DIRECT_COPIES.fetch_add(1, Ordering::Relaxed);
            true
        }
        DepthCopyRoute::StagedCopyTextureRegion {
            src_subresource,
            dst_subresource,
            src_box,
            dst_origin,
            row_pitch,
            staging_bytes,
        } => {
            let staging = match staging_override {
                Some(buf) => buf,
                None => {
                    let Some(gpu) = crate::host::host() else {
                        return false;
                    };
                    let Some(buf) = gpu.uav_buffer(HostPool::Bind, staging_bytes) else {
                        return false;
                    };
                    buf
                }
            };
            if !src_title.is_null() {
                super::copies::uses(host, src_title, COPY_SOURCE);
            }
            if !dst_title.is_null() {
                super::copies::uses(host, dst_title, COPY_DEST);
                crate::texture::host_written(dst_title);
            }
            let copy_w = src_box[3] - src_box[0];
            let copy_h = src_box[4] - src_box[1];
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R16_UNORM,
                    Width: copy_w,
                    Height: copy_h,
                    Depth: 1,
                    RowPitch: row_pitch,
                },
            };
            let src_loc = subresource_location(src_res, src_subresource);
            let dst_loc = subresource_location(dst_res, dst_subresource);
            let stage_loc = footprint_location(&staging, footprint);
            let d3d_box = D3D12_BOX {
                left: src_box[0],
                top: src_box[1],
                front: src_box[2],
                right: src_box[3],
                bottom: src_box[4],
                back: src_box[5],
            };
            host.coalesce.note_mixed_work();
            // SAFETY: open list, live resources, 256B-row-pitched staging buffer kept on `host`.
            unsafe {
                let cmd = host.d3d_list();
                cmd.CopyTextureRegion(&stage_loc, 0, 0, 0, &src_loc, Some(&d3d_box));
                cmd.ResourceBarrier(&[crate::host::transition(
                    &staging,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                cmd.CopyTextureRegion(
                    &dst_loc,
                    dst_origin[0],
                    dst_origin[1],
                    dst_origin[2],
                    &stage_loc,
                    None,
                );
            }
            host.keep(&staging);
            STAGED_COPIES.fetch_add(1, Ordering::Relaxed);
            true
        }
    }
}

#[inline]
fn subresource_location(res: &ID3D12Resource, subresource: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    let mut loc = D3D12_TEXTURE_COPY_LOCATION {
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        ..Default::default()
    };
    // SAFETY: `pResource` is `ManuallyDrop<Option<ID3D12Resource>>`, so borrowing
    // the COM pointer for the synchronous `CopyTextureRegion` call does not alter refcount.
    unsafe {
        loc.pResource = std::mem::transmute_copy(res);
    }
    loc.Anonymous.SubresourceIndex = subresource;
    loc
}

#[inline]
fn footprint_location(
    buf: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    let mut loc = D3D12_TEXTURE_COPY_LOCATION {
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        ..Default::default()
    };
    // SAFETY: `pResource` is `ManuallyDrop<Option<ID3D12Resource>>`, so borrowing
    // the COM pointer for the synchronous `CopyTextureRegion` call does not alter refcount.
    unsafe {
        loc.pResource = std::mem::transmute_copy(buf);
    }
    loc.Anonymous.PlacedFootprint = footprint;
    loc
}

/// Shader-hash registry for `CS_DepthCopy` and `CS_DepthCopyMasked`.
#[derive(Default)]
struct DepthCopyRegistry {
    unmasked: HashSet<String>,
    masked: HashSet<String>,
}

/// Registry fast-path state: `0` = uninitialized, `1` = initialized empty, `2` = active.
static REGISTRY_STATE: AtomicU8 = AtomicU8::new(0);
static DIRECT_COPIES: AtomicU64 = AtomicU64::new(0);
static STAGED_COPIES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static REGISTRY: OnceLock<Mutex<DepthCopyRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<DepthCopyRegistry> {
    REGISTRY.get_or_init(|| {
        let mut reg = DepthCopyRegistry::default();
        // Optional explicit shader hash registration (`PEGASUS_DEPTH_COPY_SHADERS=copy:<h>,masked:<h>`).
        if let Ok(raw) = pegasus_core::env::var("PEGASUS_DEPTH_COPY_SHADERS") {
            for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((kind, hash)) = item.split_once(':') {
                    let h = hash.trim().to_ascii_lowercase();
                    if h.is_empty() {
                        continue;
                    }
                    match kind.trim().to_ascii_lowercase().as_str() {
                        "copy" | "unmasked" | "depthcopy" => {
                            reg.unmasked.insert(h);
                        }
                        "masked" | "depthcopymasked" => {
                            reg.masked.insert(h);
                        }
                        _ => {}
                    }
                }
            }
        }
        let mode = if reg.unmasked.is_empty() && reg.masked.is_empty() {
            1
        } else {
            2
        };
        let _ = REGISTRY_STATE.compare_exchange(0, mode, Ordering::Release, Ordering::Relaxed);
        Mutex::new(reg)
    })
}

#[inline]
fn registry_active() -> bool {
    match REGISTRY_STATE.load(Ordering::Acquire) {
        2 => true,
        1 => false,
        _ => {
            let _ = registry();
            REGISTRY_STATE.load(Ordering::Acquire) == 2
        }
    }
}

/// Registers a 16-hex compute shader hash as `CS_DepthCopy` or `CS_DepthCopyMasked`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn register_depth_copy_shader(hash: &str, shader: DepthCopyShader) {
    let key = hash.trim().to_ascii_lowercase();
    if key.is_empty() || shader == DepthCopyShader::None {
        return;
    }
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    match shader {
        DepthCopyShader::Unmasked => {
            reg.unmasked.insert(key);
        }
        DepthCopyShader::Masked => {
            reg.masked.insert(key);
        }
        DepthCopyShader::None => {}
    }
    REGISTRY_STATE.store(2, Ordering::Release);
}

/// Classifies a bound compute shader by explicit hash registry OR pipeline label.
#[inline]
pub(crate) fn classify_shader_or_label(hash: Option<&str>, label: Option<&str>) -> DepthCopyShader {
    if let Some(h) = hash
        && registry_active()
    {
        let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        if reg.unmasked.contains(h) {
            return DepthCopyShader::Unmasked;
        }
        if reg.masked.contains(h) {
            return DepthCopyShader::Masked;
        }
    }
    if let Some(name) = label {
        if name.contains("CS_DepthCopyMasked") || name.contains("DepthCopyMasked") {
            return DepthCopyShader::Masked;
        }
        if name.contains("CS_DepthCopy") || name.contains("DepthCopy") {
            return DepthCopyShader::Unmasked;
        }
    }
    DepthCopyShader::None
}

/// Attempts to resolve a bound `CS_DepthCopy` / `CS_DepthCopyMasked` dispatch
/// from the currently bound compute table descriptors and replace it with a
/// native `CopyTextureRegion` on the real host depth subresources.
///
/// Invokes `before_copy()` strictly after validation passes and immediately
/// before recording native copy barriers/commands so pending `DrawState`
/// indirect/mega batches are flushed in exact submission order.
///
/// Returns `true` if the native copy was recorded (caller skips the compute
/// dispatch); returns `false` on any mismatch or unavailable view (caller runs
/// the original compute dispatch unchanged).
pub(crate) fn try_intercept_dispatch(
    host: &HostList,
    shader_hash: Option<&str>,
    pipeline_label: Option<&str>,
    compute_table_handle: u64,
    groups: [u32; 3],
    threads: bool,
    before_copy: impl FnOnce(),
) -> bool {
    if !is_enabled() || compute_table_handle == 0 {
        return false;
    }
    let shader = classify_shader_or_label(shader_hash, pipeline_label);
    if shader == DepthCopyShader::None {
        return false;
    }
    // Scan first 8 slots of compute table 0 strictly for single-subresource 2D D16 SRV & UAV views.
    const VIEW_STRIDE: u64 = 32;
    let mut src_hit: Option<(This, &ID3D12Resource, ResolvedD16Subresource)> = None;
    let mut dst_hit: Option<(This, &ID3D12Resource, ResolvedD16Subresource)> = None;
    let mut has_mask_srv = false;
    for slot in 0..8u64 {
        let Some(view) = crate::descriptor::view(compute_table_handle + slot * VIEW_STRIDE) else {
            continue;
        };
        if view.views_buffer() {
            continue;
        }
        match view {
            crate::descriptor::View::Shader(obj, words) if obj != 0 => {
                let res = obj as This;
                let Some(host_res) = crate::resource::is_resource(res)
                    .then(|| crate::resource::host_resource(res))
                    .flatten()
                else {
                    continue;
                };
                // SAFETY: live host texture COM object.
                let desc = unsafe { host_res.GetDesc() };
                if let Some(sub) = decode_d16_srv_subresource(&desc, words.as_ref()) {
                    if src_hit.is_none() {
                        src_hit = Some((res, host_res, sub));
                    } else if shader == DepthCopyShader::Masked {
                        has_mask_srv = true;
                    }
                } else if shader == DepthCopyShader::Masked {
                    // Non-D16 SRV (e.g. mask texture) bound to `CS_DepthCopyMasked`.
                    has_mask_srv = true;
                }
            }
            crate::descriptor::View::Unordered(obj, _, words) if obj != 0 => {
                let res = obj as This;
                if dst_hit.is_some() {
                    continue;
                }
                let Some(host_res) = crate::resource::is_resource(res)
                    .then(|| crate::resource::host_resource(res))
                    .flatten()
                else {
                    continue;
                };
                // SAFETY: live host texture COM object.
                let desc = unsafe { host_res.GetDesc() };
                if let Some(sub) = decode_d16_uav_subresource(&desc, words.as_ref()) {
                    dst_hit = Some((res, host_res, sub));
                }
            }
            _ => {}
        }
    }
    let (Some((src_obj, src_host, src_sub)), Some((dst_obj, dst_host, dst_sub))) =
        (src_hit, dst_hit)
    else {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    };
    // Require exact 1:1 subresource match (different full-resource tiers such as
    // `512x512 mip 0 -> 1024x1024 mip 1` are allowed and route cleanly to staging!).
    let (req_w, req_h) = if threads {
        (groups[0], groups[1])
    } else {
        (groups[0].saturating_mul(8), groups[1].saturating_mul(8))
    };
    if req_w < src_sub.sub_width
        || req_h < src_sub.sub_height
        || src_sub.sub_width != dst_sub.sub_width
        || src_sub.sub_height != dst_sub.sub_height
    {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let req = DepthCopyRequest {
        shader,
        src_format: src_sub.format,
        dst_format: dst_sub.format,
        src_width: src_sub.sub_width,
        src_height: src_sub.sub_height,
        dst_width: dst_sub.sub_width,
        dst_height: dst_sub.sub_height,
        src_samples: src_sub.sample_count,
        dst_samples: dst_sub.sample_count,
        src_subresource: src_sub.subresource,
        dst_subresource: dst_sub.subresource,
        src_rect: [0, 0, src_sub.sub_width, src_sub.sub_height],
        dst_origin: [0, 0],
        src_tier: src_sub.resource_tier,
        dst_tier: dst_sub.resource_tier,
        has_active_mask: has_mask_srv,
    };
    let route = plan_depth_copy(true, &req);
    if route == DepthCopyRoute::FallbackCompute {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    // Flush pending DrawState indirect/mega draws before emitting raw copy barriers!
    before_copy();
    // SAFETY: `host` is open and both validated host D16 subresources are live.
    unsafe { record_native_depth_copy(host, src_obj, dst_obj, src_host, dst_host, route, None) }
}

/// Snapshot of `(direct_copies, staged_copies, fallbacks)`.
#[cfg(test)]
pub(crate) fn stats_snapshot() -> (u64, u64, u64) {
    (
        DIRECT_COPIES.load(Ordering::Relaxed),
        STAGED_COPIES.load(Ordering::Relaxed),
        FALLBACKS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_TEX2D_ARRAY_SRV, D3D12_TEX2D_ARRAY_UAV,
        D3D12_TEX2D_SRV, D3D12_TEX2D_UAV,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };

    fn tex2d_desc(w: u64, h: u32, mips: u16, slices: u16, fmt: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: slices,
            MipLevels: mips,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        }
    }

    fn srv_to_words(desc: D3D12_SHADER_RESOURCE_VIEW_DESC) -> [u32; 10] {
        let mut words = [0u32; 10];
        // SAFETY: POD layout <= 40 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const desc).cast::<u8>(),
                words.as_mut_ptr().cast::<u8>(),
                size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>(),
            );
        }
        words
    }

    fn uav_to_words(desc: D3D12_UNORDERED_ACCESS_VIEW_DESC) -> [u32; 10] {
        let mut words = [0u32; 10];
        // SAFETY: POD layout <= 40 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const desc).cast::<u8>(),
                words.as_mut_ptr().cast::<u8>(),
                size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>(),
            );
        }
        words
    }

    fn sample_req() -> DepthCopyRequest {
        DepthCopyRequest {
            shader: DepthCopyShader::Unmasked,
            src_format: DXGI_FORMAT_R16_TYPELESS,
            dst_format: DXGI_FORMAT_D16_UNORM,
            src_width: 1024,
            src_height: 1024,
            dst_width: 1024,
            dst_height: 1024,
            src_samples: 1,
            dst_samples: 1,
            src_subresource: 0,
            dst_subresource: 2,
            src_rect: [0, 0, 512, 512],
            dst_origin: [256, 256],
            src_tier: 1024,
            dst_tier: 1024,
            has_active_mask: false,
        }
    }

    #[test]
    fn depth_copy_decodes_2d_and_array_subresources_and_rejects_buffers_or_multi_slice() {
        // 1. Cross-tier 512x512 (mip 0, slice 3) -> 1024x1024 (mip 1 = 512x512, slice 2):
        let src_tex = tex2d_desc(512, 512, 4, 6, DXGI_FORMAT_R16_TYPELESS);
        let mut src_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: 0x1688,
            ..Default::default()
        };
        src_srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
            MostDetailedMip: 0,
            MipLevels: 1,
            FirstArraySlice: 3,
            ArraySize: 1,
            PlaneSlice: 0,
            ResourceMinLODClamp: 0.0,
        };
        let src_res = decode_d16_srv_subresource(&src_tex, Some(&srv_to_words(src_srv)))
            .expect("valid single-slice D16 SRV");
        assert_eq!(src_res.subresource, 3 * 4); // mip 0 + slice 3 * 4 mips
        assert_eq!((src_res.sub_width, src_res.sub_height), (512, 512));
        assert_eq!(src_res.resource_tier, 512);

        let dst_tex = tex2d_desc(1024, 1024, 5, 4, DXGI_FORMAT_R16_TYPELESS);
        let mut dst_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            ..Default::default()
        };
        dst_uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
            MipSlice: 1,
            FirstArraySlice: 2,
            ArraySize: 1,
            PlaneSlice: 0,
        };
        let dst_res = decode_d16_uav_subresource(&dst_tex, Some(&uav_to_words(dst_uav)))
            .expect("valid single-slice D16 UAV");
        assert_eq!(dst_res.subresource, 1 + 2 * 5); // mip 1 + slice 2 * 5 mips
        assert_eq!((dst_res.sub_width, dst_res.sub_height), (512, 512));
        assert_eq!(dst_res.resource_tier, 1024);

        // Feeding decoded subresources into `plan_depth_copy` reaches `StagedCopyTextureRegion`!
        let req = DepthCopyRequest {
            shader: DepthCopyShader::Unmasked,
            src_format: src_res.format,
            dst_format: dst_res.format,
            src_width: src_res.sub_width,
            src_height: src_res.sub_height,
            dst_width: dst_res.sub_width,
            dst_height: dst_res.sub_height,
            src_samples: src_res.sample_count,
            dst_samples: dst_res.sample_count,
            src_subresource: src_res.subresource,
            dst_subresource: dst_res.subresource,
            src_rect: [0, 0, src_res.sub_width, src_res.sub_height],
            dst_origin: [0, 0],
            src_tier: src_res.resource_tier,
            dst_tier: dst_res.resource_tier,
            has_active_mask: false,
        };
        assert_eq!(
            plan_depth_copy(true, &req),
            DepthCopyRoute::StagedCopyTextureRegion {
                src_subresource: 12,
                dst_subresource: 11,
                src_box: [0, 0, 0, 512, 512, 1],
                dst_origin: [0, 0, 0],
                row_pitch: 1024,
                staging_bytes: 512 * 1024,
            }
        );

        // 2. Rejects buffers, non-D16 textures, multi-mip views, and multi-slice views.
        let mut buf_desc = src_tex;
        buf_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        assert!(decode_d16_srv_subresource(&buf_desc, None).is_none());

        let rgba_tex = tex2d_desc(512, 512, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert!(decode_d16_srv_subresource(&rgba_tex, None).is_none());

        let mut multi_mip = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 0x1688,
            ..Default::default()
        };
        multi_mip.Anonymous.Texture2D = D3D12_TEX2D_SRV {
            MostDetailedMip: 0,
            MipLevels: 2,
            PlaneSlice: 0,
            ResourceMinLODClamp: 0.0,
        };
        assert!(decode_d16_srv_subresource(&src_tex, Some(&srv_to_words(multi_mip))).is_none());

        let mut single_2d_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R16_UNORM,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        single_2d_uav.Anonymous.Texture2D = D3D12_TEX2D_UAV {
            MipSlice: 2,
            PlaneSlice: 0,
        };
        let sub_2d = decode_d16_uav_subresource(&dst_tex, Some(&uav_to_words(single_2d_uav)))
            .expect("valid single mip 2D UAV");
        assert_eq!(sub_2d.subresource, 2);
        assert_eq!((sub_2d.sub_width, sub_2d.sub_height), (256, 256));
    }

    #[test]
    fn depth_copy_routes_direct_when_same_or_smaller_tier_and_staged_when_larger_tier() {
        let same_tier = sample_req();
        assert_eq!(
            plan_depth_copy(true, &same_tier),
            DepthCopyRoute::DirectCopyTextureRegion {
                src_subresource: 0,
                dst_subresource: 2,
                src_box: [0, 0, 0, 512, 512, 1],
                dst_origin: [256, 256, 0],
            }
        );

        let smaller_dst_tier = DepthCopyRequest {
            src_tier: 2048,
            dst_tier: 1024,
            ..same_tier
        };
        assert!(matches!(
            plan_depth_copy(true, &smaller_dst_tier),
            DepthCopyRoute::DirectCopyTextureRegion { .. }
        ));

        // Target tier > source tier -> intermediate staged copy with 256B aligned pitch!
        let larger_dst_tier = DepthCopyRequest {
            src_tier: 512,
            dst_tier: 1024,
            src_rect: [0, 0, 300, 200],
            ..same_tier
        };
        assert_eq!(
            plan_depth_copy(true, &larger_dst_tier),
            DepthCopyRoute::StagedCopyTextureRegion {
                src_subresource: 0,
                dst_subresource: 2,
                src_box: [0, 0, 0, 300, 200, 1],
                dst_origin: [256, 256, 0],
                row_pitch: 768,
                staging_bytes: 768 * 200,
            }
        );
    }

    #[test]
    fn depth_copy_falls_back_on_disabled_non_d16_msaa_mask_or_bounds_violation() {
        let req = sample_req();
        assert_eq!(
            plan_depth_copy(false, &req),
            DepthCopyRoute::FallbackCompute
        );

        let d32 = DepthCopyRequest {
            src_format: DXGI_FORMAT_D32_FLOAT,
            ..req
        };
        assert_eq!(plan_depth_copy(true, &d32), DepthCopyRoute::FallbackCompute);

        let msaa = DepthCopyRequest {
            src_samples: 4,
            ..req
        };
        assert_eq!(
            plan_depth_copy(true, &msaa),
            DepthCopyRoute::FallbackCompute
        );

        let masked_active = DepthCopyRequest {
            shader: DepthCopyShader::Masked,
            has_active_mask: true,
            ..req
        };
        assert_eq!(
            plan_depth_copy(true, &masked_active),
            DepthCopyRoute::FallbackCompute
        );
        let masked_clear = DepthCopyRequest {
            shader: DepthCopyShader::Masked,
            has_active_mask: false,
            ..req
        };
        assert!(matches!(
            plan_depth_copy(true, &masked_clear),
            DepthCopyRoute::DirectCopyTextureRegion { .. }
        ));

        let oob = DepthCopyRequest {
            dst_origin: [900, 0],
            ..req
        };
        assert_eq!(plan_depth_copy(true, &oob), DepthCopyRoute::FallbackCompute);
    }

    #[test]
    fn depth_copy_classifies_by_label_and_hash_registry() {
        assert_eq!(
            classify_shader_or_label(None, Some("shadowSmartBlit::CS_DepthCopy")),
            DepthCopyShader::Unmasked
        );
        assert_eq!(
            classify_shader_or_label(None, Some("shadowSmartBlit::CS_DepthCopyMasked")),
            DepthCopyShader::Masked
        );
        assert_eq!(
            classify_shader_or_label(None, Some("unrelated_compute")),
            DepthCopyShader::None
        );
        register_depth_copy_shader("deadbeef00112233", DepthCopyShader::Unmasked);
        assert_eq!(
            classify_shader_or_label(Some("deadbeef00112233"), None),
            DepthCopyShader::Unmasked
        );
    }

    #[test]
    fn depth_copy_records_native_direct_and_staged_copy_texture_region_on_mock_host_list() {
        use crate::host::fake_resource::stand_in;
        use crate::host::pix_test_support::{FakePixCall, mock_host_list};

        let (mut host, journal) = mock_host_list();
        host.mark_for_title();
        let src = stand_in(0x1000);
        let dst = stand_in(0x2000);
        let stage = stand_in(0x3000);

        let direct = plan_depth_copy(true, &sample_req());
        // SAFETY: open mock list and live fake resources.
        assert!(unsafe {
            record_native_depth_copy(
                &host,
                std::ptr::null(),
                std::ptr::null(),
                &src,
                &dst,
                direct,
                None,
            )
        });

        let staged = plan_depth_copy(
            true,
            &DepthCopyRequest {
                src_tier: 512,
                dst_tier: 1024,
                ..sample_req()
            },
        );
        // SAFETY: open mock list and live fake resources.
        assert!(unsafe {
            record_native_depth_copy(
                &host,
                std::ptr::null(),
                std::ptr::null(),
                &src,
                &dst,
                staged,
                Some(stage),
            )
        });

        host.close_immediate();
        let ops = journal.ops.lock().unwrap();
        assert!(
            matches!(
                ops.as_slice(),
                [
                    FakePixCall::CopyTextureRegion([256, 256, 0]),
                    FakePixCall::CopyTextureRegion([0, 0, 0]),
                    FakePixCall::ResourceBarrier { count: 1, .. },
                    FakePixCall::CopyTextureRegion([256, 256, 0]),
                    FakePixCall::Close,
                ]
            ),
            "unexpected recorded ops: {ops:?}"
        );
        drop(ops);
        journal.assert_clean();
        let _ = stats_snapshot();
    }

    #[test]
    fn depth_copy_env_parser_defaults_on_and_honors_opt_out() {
        assert!(parse_enabled_env(None));
        assert!(parse_enabled_env(Some("1")));
        assert!(!parse_enabled_env(Some("0")));
        assert!(!parse_enabled_env(Some("off")));
        assert!(!parse_enabled_env(Some("false")));
    }
}
