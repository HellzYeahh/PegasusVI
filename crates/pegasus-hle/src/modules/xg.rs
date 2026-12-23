//! Xbox Graphics (`xg_xs.dll`) texture layout and CPU tile/detile computer.
//!
//! Translates console `D3D12_RESOURCE_DESC` inputs (`0x100 | swizzle_mode` in
//! `layout`) into [`pegasus_formats::texture::Texture`] geometry, serves
//! `XG_RESOURCE_LAYOUT` descriptors, computes CPU texel byte offsets, copies
//! between linear and swizzled subresources, and reports 64 KiB tiled-resource
//! mip packings.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::slice;
use std::sync::atomic::{AtomicU32, Ordering};

use pegasus_formats::texture::{
    Dimension, Error, Layout, Mip, Plane, Swizzle, Texture, TextureDesc,
};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK, put};
use crate::{HleModule, hle_export};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

const MAX_MIP_LEVELS: usize = 15;
const TILE_BYTES_64K: u64 = 64 * 1024;

const LAYOUT_UNKNOWN: u32 = 0;
const LAYOUT_ROW_MAJOR: u32 = 1;
const LAYOUT_SWIZZLE_FLAG: u32 = 0x100;
const LAYOUT_SWIZZLE_MAX: u32 = 0x1ff;

const RESOURCE_FLAG_RT: u32 = 1;
const RESOURCE_FLAG_DS: u32 = 2;

const DIM_TEXTURE_1D: u32 = 2;
const DIM_TEXTURE_2D: u32 = 3;
const DIM_TEXTURE_3D: u32 = 4;

const PLANE_USAGE_DEFAULT: u32 = 1;
const PLANE_USAGE_DEPTH: u32 = 7;
const PLANE_USAGE_STENCIL: u32 = 8;

/// Binary-compatible Xbox `D3D12_RESOURCE_DESC` (`0x38` bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ResourceDesc {
    pub resource_dim: u32,
    pub align_bytes: u64,
    pub width_texels: u64,
    pub height_texels: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub dxgi_format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub tile_layout: u32,
    pub resource_flags: u32,
}
const _: () = assert!(size_of::<ResourceDesc>() == 0x38);

impl ResourceDesc {
    /// Selects the console's optimal swizzle mode: 1D stays linear, depth-stencil
    /// wins over render-target, render-target selects 64 KiB `R_X`, and regular
    /// sampled textures default to 4 KiB standard swizzle.
    fn pick_swizzle(&self) -> Swizzle {
        if self.resource_dim == DIM_TEXTURE_1D {
            return Swizzle::LINEAR;
        }
        if (self.resource_flags & RESOURCE_FLAG_DS) != 0 {
            Swizzle::SW_64KB_Z_X
        } else if (self.resource_flags & RESOURCE_FLAG_RT) != 0 {
            Swizzle::SW_64KB_R_X
        } else {
            Swizzle::SW_4KB_S
        }
    }

    fn decode_swizzle(&self) -> Result<Swizzle, Error> {
        match self.tile_layout {
            LAYOUT_UNKNOWN => Ok(self.pick_swizzle()),
            LAYOUT_ROW_MAJOR => Ok(Swizzle::LINEAR),
            code if (LAYOUT_SWIZZLE_FLAG..=LAYOUT_SWIZZLE_MAX).contains(&code) => {
                Ok(Swizzle(code - LAYOUT_SWIZZLE_FLAG))
            }
            _ => Err(Error::Invalid),
        }
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_texture_desc(&self) -> Result<TextureDesc, Error> {
        let dimension = match self.resource_dim {
            DIM_TEXTURE_1D => Dimension::Tex1d,
            DIM_TEXTURE_2D => Dimension::Tex2d,
            DIM_TEXTURE_3D => Dimension::Tex3d,
            _ => return Err(Error::Invalid),
        };
        let width = u32::try_from(self.width_texels).map_err(|_| Error::Invalid)?;
        let swizzle = self.decode_swizzle()?;
        Ok(TextureDesc {
            dimension,
            width,
            height: self.height_texels,
            depth_or_array: u32::from(self.depth_or_array_size),
            mips: u32::from(self.mip_levels),
            format: self.dxgi_format,
            samples: self.sample_count.max(1),
            swizzle,
        })
    }
}

/// Binary-compatible `XG_MIPLEVEL_LAYOUT` (`0x70` bytes).
#[derive(Debug, Default, Clone, Copy)]
#[repr(C)]
pub struct MipOut {
    pub size_bytes: u64,
    pub offset_bytes: u64,
    pub slice_size_bytes: u64,
    pub pitch_in_texels: u32,
    pub pitch_in_bytes: u32,
    pub align_bytes: u32,
    pub padded_dims: [u32; 3],
    pub element_dims: [u32; 2],
    pub texel_dims: [u32; 2],
    pub depth_or_array_size: u32,
    pub sample_count: u32,
    pub swizzle_mode: u32,
    pub bank_rot: [u64; 2],
    pub slice_depth_tiles: u32,
    pub is_in_tail: u32,
    pub tail_offset_xy: u32,
}
const _: () = assert!(size_of::<MipOut>() == 0x70);

/// Binary-compatible `XG_PLANE_LAYOUT` (`0x6c8` bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct PlaneOut {
    pub plane_usage: u32,
    pub size_bytes: u64,
    pub slice_size_bytes: u64,
    pub offset_bytes: u64,
    pub align_bytes: u64,
    pub bytes_per_element: u32,
    pub num_standard_mips: u32,
    pub num_tail_mips: u32,
    pub mip_layouts: [MipOut; MAX_MIP_LEVELS],
}
const _: () = assert!(size_of::<PlaneOut>() == 0x6c8);

/// Binary-compatible `XG_RESOURCE_LAYOUT` (`0x1b40` bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct LayoutOut {
    pub size_bytes: u64,
    pub align_bytes: u64,
    pub mip_count: u32,
    pub plane_count: u32,
    pub plane_layouts: [PlaneOut; 4],
    pub resource_dim: u32,
}
const _: () = assert!(size_of::<LayoutOut>() == 0x1b40);

/// Binary-compatible `D3D12_PACKED_MIP_INFO` (`12` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PackedMips {
    pub num_standard_mips: u8,
    pub num_packed_mips: u8,
    pub num_tiles_for_packed: u32,
    pub start_tile_index: u32,
}
const _: () = assert!(size_of::<PackedMips>() == 12);

/// Binary-compatible `D3D12_SUBRESOURCE_TILING` (`12` bytes).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct SubresourceTiling {
    pub width_in_tiles: u32,
    pub height_in_tiles: u16,
    pub depth_in_tiles: u16,
    pub start_tile_index: u32,
}
const _: () = assert!(size_of::<SubresourceTiling>() == 12);

/// Maps a base swizzle mode to its 256-byte mip-tail swizzle identifier.
fn mip_tail_swizzle_mode(mode: Swizzle) -> u32 {
    match mode.0 {
        2 | 6 | 10 | 18 | 22 | 26 => Swizzle::SW_256B_D.0,
        23 | 27 => 3,
        24 => mode.0,
        _ => Swizzle::SW_256B_S.0,
    }
}

fn build_mip_out(layout: &Layout, level: usize, mip: &Mip) -> MipOut {
    let desc = &layout.desc;
    let is_volume = matches!(desc.dimension, Dimension::Tex3d);
    let depth_or_array = if is_volume { mip.depth } else { desc.depth };
    let padded_depth = if is_volume {
        mip.depth_pitch
    } else {
        desc.depth
    };
    let layer_multiplier = if is_volume { mip.depth_pitch } else { 1 };

    let pitch_bytes = mip.pitch * desc.element_bytes;
    let slice_area = u64::from(pitch_bytes) * u64::from(mip.rows);
    let in_tail = mip.tail.is_some();

    let (offset, slice_size, tail_position) = match mip.tail {
        None => (mip.offset, slice_area * u64::from(desc.samples), 0),
        Some(tail) if layout.thick => (
            0,
            layout.alignment / u64::from(layout.block[2]),
            tail.x | (tail.y << 11),
        ),
        Some(tail) => (u64::from(tail.offset), slice_area, 0),
    };

    MipOut {
        size_bytes: slice_size * u64::from(layer_multiplier),
        offset_bytes: offset,
        slice_size_bytes: slice_size,
        pitch_in_texels: mip.pitch * desc.block,
        pitch_in_bytes: pitch_bytes,
        align_bytes: if in_tail {
            256
        } else {
            layout.alignment as u32
        },
        padded_dims: [mip.pitch, mip.rows, padded_depth],
        element_dims: [mip.width, mip.height],
        texel_dims: [(desc.width >> level).max(1), (desc.height >> level).max(1)],
        depth_or_array_size: depth_or_array,
        sample_count: desc.samples,
        swizzle_mode: if in_tail {
            mip_tail_swizzle_mode(desc.swizzle)
        } else {
            desc.swizzle.0
        },
        bank_rot: [0; 2],
        slice_depth_tiles: layout.block[2],
        is_in_tail: u32::from(in_tail),
        tail_offset_xy: tail_position,
    }
}

fn fill_plane_out(dst: &mut PlaneOut, plane: &Plane, report_depth_usage: bool) {
    let layout = &plane.layout;
    dst.plane_usage = if plane.stencil {
        PLANE_USAGE_STENCIL
    } else if report_depth_usage {
        PLANE_USAGE_DEPTH
    } else {
        PLANE_USAGE_DEFAULT
    };
    dst.offset_bytes = plane.offset;
    dst.size_bytes = layout.size;
    dst.slice_size_bytes = layout.slice_size;
    dst.align_bytes = layout.alignment;
    dst.bytes_per_element = layout.desc.element_bytes;
    dst.num_standard_mips = layout.first_tail_mip;
    dst.num_tail_mips = layout.desc.mips - layout.first_tail_mip;
    for (level, mip) in layout.mips.iter().enumerate() {
        dst.mip_layouts[level] = build_mip_out(layout, level, mip);
    }
}

fn build_packed_mip_info(layout: &Layout) -> PackedMips {
    let standard = layout.first_tail_mip;
    let packed = layout.desc.mips - standard;
    let tail_bytes = if packed == 0 {
        0
    } else if standard == 0 {
        layout.slice_size
    } else {
        layout.mips[(standard - 1) as usize].offset
    };
    PackedMips {
        num_standard_mips: standard as u8,
        num_packed_mips: packed as u8,
        num_tiles_for_packed: (tail_bytes / TILE_BYTES_64K) as u32,
        start_tile_index: 0,
    }
}

/// Computes `D3D12_SUBRESOURCE_TILING` entries starting at `first` up to `capacity`.
///
/// Mirrors console XG behavior: when a mip tail is present, at most 2 slices are
/// emitted and all entries past slice 0 are zeroed.
fn collect_subresource_tilings(
    layout: &Layout,
    first: u32,
    capacity: u32,
) -> Vec<SubresourceTiling> {
    let std_levels = layout.first_tail_mip;
    if std_levels == 0 || capacity == 0 {
        return Vec::new();
    }
    let has_tail = std_levels < layout.desc.mips;
    let exposed_slices = if has_tail {
        layout.slices.min(2)
    } else {
        layout.slices
    };
    let total_entries = std_levels.saturating_mul(exposed_slices);
    if first >= total_entries {
        return Vec::new();
    }
    let emit_count = (total_entries - first).min(capacity) as usize;
    let mut result = Vec::with_capacity(emit_count);

    for idx in first..first + emit_count as u32 {
        if has_tail && idx >= std_levels {
            result.push(SubresourceTiling::default());
            continue;
        }
        let level = (idx % std_levels) as usize;
        let slice_index = u64::from(idx / std_levels);
        let mip = &layout.mips[level];
        let tile_offset = (slice_index * layout.slice_size + mip.offset) / TILE_BYTES_64K;
        result.push(SubresourceTiling {
            width_in_tiles: mip.pitch / layout.block[0],
            height_in_tiles: (mip.rows / layout.block[1]) as u16,
            depth_in_tiles: 1,
            start_tile_index: tile_offset as u32,
        });
    }
    result
}

#[repr(C)]
struct ComputerVtable([*const (); 13]);

// SAFETY: Static table containing function addresses only.
unsafe impl Sync for ComputerVtable {}

/// Reference-counted COM texture layout computer (`XGTextureAddressComputer`).
#[repr(C)]
pub struct Computer {
    vtable_ptr: &'static ComputerVtable,
    ref_count: AtomicU32,
    resource_desc: ResourceDesc,
    resolved_mips: u32,
    compiled_texture: Texture,
}

type This = *mut Computer;

impl Computer {
    fn create(desc: ResourceDesc) -> Result<Self, Error> {
        let parsed = desc.to_texture_desc()?;
        let texture = Texture::new(&parsed)?;
        let level_count = texture.planes[0].layout.mips.len();
        if level_count > MAX_MIP_LEVELS {
            return Err(Error::Invalid);
        }
        Ok(Self {
            vtable_ptr: &COMPUTER_VTABLE,
            ref_count: AtomicU32::new(1),
            resource_desc: desc,
            resolved_mips: level_count as u32,
            compiled_texture: texture,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_subresource(
        &self,
        into_tiled: bool,
        dst: *mut u8,
        plane_index: u32,
        subresource: u32,
        src: *const u8,
        row_pitch: u32,
        depth_pitch: u32,
    ) -> HRESULT {
        if dst.is_null() || src.is_null() {
            return E_INVALIDARG;
        }
        let Some(plane) = self.compiled_texture.planes.get(plane_index as usize) else {
            return E_INVALIDARG;
        };
        let layout = &plane.layout;
        let level = subresource % self.resolved_mips;
        let slice_idx = subresource / self.resolved_mips;
        let mip = &layout.mips[level as usize];

        let row_bytes = row_pitch as usize;
        let slice_bytes = depth_pitch as usize;
        let active_row_bytes = mip.width as usize * layout.desc.element_bytes as usize;

        let outcome = if slice_idx >= layout.slices
            || (self.resource_desc.resource_dim == DIM_TEXTURE_3D && slice_idx != 0)
        {
            Err(Error::Invalid)
        } else if !layout.addressable() {
            Err(Error::Unsupported)
        } else if row_bytes < active_row_bytes {
            Err(Error::TooSmall)
        } else {
            let plane_base = plane.offset as usize;
            let tiled_span = layout.bytes_from(level) as usize;
            let linear_span = (mip.depth - 1) as usize * slice_bytes
                + (mip.height - 1) as usize * row_bytes
                + active_row_bytes;

            // SAFETY: Title supplies disjoint valid buffers covering `tiled_span`
            // from `plane_base` and `linear_span` for the requested subresource.
            unsafe {
                if into_tiled {
                    let tiled_dst = slice::from_raw_parts_mut(dst.add(plane_base), tiled_span);
                    let linear_src = slice::from_raw_parts(src, linear_span);
                    layout.tile(
                        tiled_dst,
                        level,
                        slice_idx,
                        linear_src,
                        row_bytes,
                        slice_bytes,
                    )
                } else {
                    let tiled_src = slice::from_raw_parts(src.add(plane_base), tiled_span);
                    let linear_dst = slice::from_raw_parts_mut(dst, linear_span);
                    layout.detile(
                        tiled_src,
                        level,
                        slice_idx,
                        linear_dst,
                        row_bytes,
                        slice_bytes,
                    )
                }
            }
        };

        match outcome {
            Ok(()) => S_OK,
            Err(err) => {
                let direction = if into_tiled { "tile" } else { "detile" };
                tracing::warn!(
                    ?err,
                    direction,
                    desc = ?self.resource_desc,
                    subresource,
                    "xg subresource copy failed"
                );
                if matches!(err, Error::Unsupported) {
                    E_NOTIMPL
                } else {
                    E_INVALIDARG
                }
            }
        }
    }
}

fn deref_computer<'a>(this: This) -> &'a Computer {
    // SAFETY: Vtable methods are invoked exclusively on live `Computer` allocations.
    unsafe { &*this }
}

pub extern "system" fn XGSuggestSwizzleMode(
    desc: *const ResourceDesc,
    _flags: u32,
    out_layout: *mut u32,
) -> HRESULT {
    // SAFETY: Caller supplies readable `ResourceDesc` or null.
    let Some(resource) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    put(out_layout, LAYOUT_SWIZZLE_FLAG | resource.pick_swizzle().0)
}

pub extern "system" fn XGCreateTextureComputer(
    desc: *const ResourceDesc,
    out_computer: *mut This,
) -> HRESULT {
    if desc.is_null() || out_computer.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null `desc` checked above.
    let resource = unsafe { desc.read() };
    let Ok(computer) = Computer::create(resource) else {
        tracing::warn!(
            desc = ?resource,
            "xg texture computer: unsupported resource descriptor"
        );
        return E_INVALIDARG;
    };
    tracing::trace!(
        width = resource.width_texels,
        height = resource.height_texels,
        format = resource.dxgi_format,
        layout = format_args!("{:#x}", resource.tile_layout),
        size = computer.compiled_texture.size,
        "xg texture computer created"
    );
    put(out_computer, Box::into_raw(Box::new(computer)))
}

extern "system" fn computer_add_ref(this: This) -> u32 {
    deref_computer(this)
        .ref_count
        .fetch_add(1, Ordering::Relaxed)
        + 1
}

extern "system" fn computer_release(this: This) -> u32 {
    let remaining = deref_computer(this)
        .ref_count
        .fetch_sub(1, Ordering::AcqRel)
        - 1;
    if remaining == 0 {
        // SAFETY: Reference count reached zero on allocation created by `Box::into_raw`.
        drop(unsafe { Box::from_raw(this) });
    }
    remaining
}

extern "system" fn computer_get_layout(this: This, out_layout: *mut LayoutOut) -> HRESULT {
    if out_layout.is_null() {
        return E_INVALIDARG;
    }
    let comp = deref_computer(this);
    let tex = &comp.compiled_texture;
    // SAFETY: Non-null caller-owned `LayoutOut`; all-zero bit pattern is valid.
    let target = unsafe {
        out_layout.write_bytes(0, 1);
        &mut *out_layout
    };
    target.resource_dim = comp.resource_desc.resource_dim;
    target.mip_count = comp.resolved_mips;
    target.size_bytes = tex.size;
    target.align_bytes = tex.alignment;
    target.plane_count = tex.planes.len() as u32;

    let report_depth = (comp.resource_desc.resource_flags & RESOURCE_FLAG_DS) != 0
        && (target.plane_count > 1 || comp.resolved_mips == 1);
    for (slot, plane) in target.plane_layouts.iter_mut().zip(&tex.planes) {
        fill_plane_out(slot, plane, report_depth);
    }
    S_OK
}

extern "system" fn computer_element_offset(
    this: This,
    plane_index: u32,
    mip_level: u32,
    x: u64,
    y: u32,
    z_or_slice: u32,
    _sample: u32,
    out_bit_pos: *mut u32,
) -> u64 {
    if !out_bit_pos.is_null() {
        // SAFETY: Caller supplies optional writable `u32` bit-position slot.
        unsafe { out_bit_pos.write(0) };
    }
    let Some(plane) = deref_computer(this)
        .compiled_texture
        .planes
        .get(plane_index as usize)
    else {
        return 0;
    };
    let x_u32 = u32::try_from(x).unwrap_or(u32::MAX);
    match plane.layout.offset(mip_level, x_u32, y, z_or_slice) {
        Ok(rel) => plane.offset + rel,
        Err(err) => {
            tracing::warn!(
                ?err,
                mip = mip_level,
                x = x_u32,
                y,
                z = z_or_slice,
                "xg element_offset out of bounds"
            );
            0
        }
    }
}

extern "system" fn computer_copy_into(
    this: This,
    tiled_base: *mut u8,
    plane_index: u32,
    subresource: u32,
    linear_src: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
) -> HRESULT {
    deref_computer(this).copy_subresource(
        true,
        tiled_base,
        plane_index,
        subresource,
        linear_src,
        row_pitch,
        depth_pitch,
    )
}

#[allow(clippy::too_many_arguments)]
extern "system" fn computer_copy_from(
    this: This,
    linear_dst: *mut u8,
    plane_index: u32,
    subresource: u32,
    _sample: u32,
    tiled_base: *const u8,
    row_pitch: u32,
    depth_pitch: u32,
) -> HRESULT {
    deref_computer(this).copy_subresource(
        false,
        linear_dst,
        plane_index,
        subresource,
        tiled_base,
        row_pitch,
        depth_pitch,
    )
}

extern "system" fn computer_get_tiling(
    this: This,
    out_tiles: *mut u32,
    out_packed: *mut PackedMips,
    out_shape: *mut [u32; 3],
    in_out_count: *mut u32,
    first_subresource: u32,
    out_tilings: *mut SubresourceTiling,
) -> HRESULT {
    let layout = &deref_computer(this).compiled_texture.planes[0].layout;
    if layout.alignment != TILE_BYTES_64K {
        return E_FAIL;
    }
    if layout.thick {
        return E_NOTIMPL;
    }
    // SAFETY: Non-null output pointers have storage matching their ABI types.
    unsafe {
        if !out_tiles.is_null() {
            out_tiles.write((layout.size / TILE_BYTES_64K) as u32);
        }
        if !out_packed.is_null() {
            out_packed.write(build_packed_mip_info(layout));
        }
        if !out_shape.is_null() {
            let [bx, by, bz] = layout.block;
            let texel_block = layout.desc.block;
            out_shape.write([bx * texel_block, by * texel_block, bz]);
        }
        if !in_out_count.is_null() {
            let room = in_out_count.read();
            let entries = collect_subresource_tilings(layout, first_subresource, room);
            for (idx, entry) in entries.iter().enumerate() {
                out_tilings.add(idx).write(*entry);
            }
            in_out_count.write(entries.len() as u32);
        }
    }
    S_OK
}

extern "system" fn computer_unimplemented(this: This) -> HRESULT {
    tracing::warn!(
        desc = ?deref_computer(this).resource_desc,
        "xg texture computer unimplemented vtable slot"
    );
    E_NOTIMPL
}

#[allow(clippy::erasing_op, clippy::eq_op)]
const fn build_computer_vtable() -> ComputerVtable {
    let mut slots = [computer_unimplemented as *const (); 13];
    slots[0x00 / 8] = computer_add_ref as *const ();
    slots[0x08 / 8] = computer_release as *const ();
    slots[0x10 / 8] = computer_get_layout as *const ();
    slots[0x30 / 8] = computer_element_offset as *const ();
    slots[0x40 / 8] = computer_copy_into as *const ();
    slots[0x48 / 8] = computer_copy_from as *const ();
    slots[0x50 / 8] = computer_get_tiling as *const ();
    ComputerVtable(slots)
}

static COMPUTER_VTABLE: ComputerVtable = build_computer_vtable();

pub(crate) fn module() -> HleModule {
    let xg_exports = [
        hle_export!(XGCreateTextureComputer),
        hle_export!(XGSuggestSwizzleMode),
    ];
    HleModule {
        name: "xg",
        dlls: &["xg_xs.dll"],
        exports: xg_exports.to_vec(),
    }
}

#[cfg(test)]
mod xg_layout_tests {
    use super::*;
    use std::ptr;

    const SAMPLE_ARRAY_2D: ResourceDesc = ResourceDesc {
        resource_dim: DIM_TEXTURE_2D,
        align_bytes: 0,
        width_texels: 257,
        height_texels: 129,
        depth_or_array_size: 3,
        mip_levels: 0,
        dxgi_format: 28,
        sample_count: 1,
        sample_quality: 0,
        tile_layout: LAYOUT_SWIZZLE_FLAG | Swizzle::SW_64KB_S.0,
        resource_flags: 0,
    };

    #[test]
    fn swizzle_suggestion_prioritizes_1d_linear_then_depth_then_rt() {
        let cases = [
            (
                ResourceDesc {
                    resource_dim: DIM_TEXTURE_1D,
                    resource_flags: RESOURCE_FLAG_DS | RESOURCE_FLAG_RT,
                    ..SAMPLE_ARRAY_2D
                },
                Swizzle::LINEAR,
            ),
            (
                ResourceDesc {
                    resource_flags: RESOURCE_FLAG_DS | RESOURCE_FLAG_RT,
                    ..SAMPLE_ARRAY_2D
                },
                Swizzle::SW_64KB_Z_X,
            ),
            (
                ResourceDesc {
                    resource_flags: RESOURCE_FLAG_RT,
                    ..SAMPLE_ARRAY_2D
                },
                Swizzle::SW_64KB_R_X,
            ),
            (SAMPLE_ARRAY_2D, Swizzle::SW_4KB_S),
        ];
        for (desc, expected) in cases {
            let mut suggested = 0u32;
            assert_eq!(XGSuggestSwizzleMode(&desc, 0, &mut suggested), S_OK);
            assert_eq!(suggested, LAYOUT_SWIZZLE_FLAG | expected.0);
        }
    }

    #[test]
    fn packed_array_tiling_caps_slices_and_zeroes_slice_one() {
        let comp = Computer::create(SAMPLE_ARRAY_2D).unwrap();
        let layout = &comp.compiled_texture.planes[0].layout;
        let packed = build_packed_mip_info(layout);
        assert!(packed.num_packed_mips > 0 && packed.num_standard_mips > 0);

        let last_std = u32::from(packed.num_standard_mips) - 1;
        let window = collect_subresource_tilings(layout, last_std, 2);
        assert_eq!(window.len(), 2);
        assert_eq!(window[0].start_tile_index, packed.num_tiles_for_packed);
        assert_eq!(window[1], SubresourceTiling::default());

        let all = collect_subresource_tilings(layout, 0, u32::MAX);
        assert_eq!(all.len(), 2 * usize::from(packed.num_standard_mips));
        assert!(collect_subresource_tilings(layout, u32::MAX, 4).is_empty());
    }

    #[test]
    fn invalid_descriptors_never_publish_computer_handle() {
        let mut handle = ptr::null_mut();
        for bad in [
            ResourceDesc {
                mip_levels: 16,
                ..SAMPLE_ARRAY_2D
            },
            ResourceDesc {
                tile_layout: 0x209,
                ..SAMPLE_ARRAY_2D
            },
            ResourceDesc {
                width_texels: 1 << 32,
                ..SAMPLE_ARRAY_2D
            },
        ] {
            assert_eq!(XGCreateTextureComputer(&bad, &mut handle), E_INVALIDARG);
            assert!(handle.is_null());
        }
    }

    #[test]
    fn stencil_plane_round_trip_honors_plane_offset_and_row_padding() {
        let mut comp = Computer::create(ResourceDesc {
            width_texels: 3,
            height_texels: 2,
            dxgi_format: 45,
            tile_layout: LAYOUT_ROW_MAJOR,
            mip_levels: 1,
            ..SAMPLE_ARRAY_2D
        })
        .unwrap();
        let mut tiled = vec![0u8; comp.compiled_texture.size as usize];
        let src = [1u8, 2, 3, 0xff, 4, 5, 6];
        let mut dst = [0u8; 7];
        let tiled_ptr = tiled.as_mut_ptr();

        assert_eq!(
            computer_copy_into(&mut comp, tiled_ptr, 1, 2, src.as_ptr(), 4, 0),
            S_OK
        );
        let offset = computer_element_offset(&mut comp, 1, 0, 0, 0, 2, 0, ptr::null_mut()) as usize;
        assert!(tiled[..offset].iter().all(|&b| b == 0));
        assert_eq!(tiled[offset], 1);

        assert_eq!(
            computer_copy_from(&mut comp, dst.as_mut_ptr(), 1, 2, 0, tiled_ptr, 4, 0),
            S_OK
        );
        assert_eq!(dst, [1, 2, 3, 0, 4, 5, 6]);
        assert_eq!(
            computer_copy_into(&mut comp, tiled_ptr, 1, 3, src.as_ptr(), 4, 0),
            E_INVALIDARG
        );
    }

    #[test]
    fn create_addref_and_release_manage_reference_count() {
        let mut ptr_out = ptr::null_mut();
        assert_eq!(
            XGCreateTextureComputer(&SAMPLE_ARRAY_2D, &mut ptr_out),
            S_OK
        );
        assert!(!ptr_out.is_null());
        assert_eq!(computer_add_ref(ptr_out), 2);
        assert_eq!(computer_release(ptr_out), 1);
        assert_eq!(computer_release(ptr_out), 0);
    }
}
