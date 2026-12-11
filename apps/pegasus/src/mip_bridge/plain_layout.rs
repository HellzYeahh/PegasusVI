//! ABI-compatible linear `LinearLayout` object and XG vtable for CPU-sampled
//! loaded textures served from host-detiled images.

use pegasus_hle::mips as hle_mips;

use super::{WarningKind, is_block_format, runtime, warn_once};
use crate::title_mem::TitleImage;

#[derive(Clone, Copy)]
pub(super) struct SurfaceMeasures {
    pub(super) pitch_bytes: u32,
    pub(super) slice_pitch: u32,
    pub(super) row_count: u32,
    pub(super) slice_depth: u32,
}

/// Copies a host-detiled `PlainLevel` into a destination buffer laid out according
/// to `measures`.
///
/// # Safety
/// `dst` must point to at least `dst_len` writable bytes.
pub(super) unsafe fn copy_cpu_image_to_buffer(
    image: &hle_mips::PlainLevel,
    measures: SurfaceMeasures,
    dst: *mut u8,
    dst_len: usize,
    caller_tag: &str,
) {
    let src_slice_bytes = (image.row_len as usize) * (image.rows as usize);
    let src_slices = if src_slice_bytes != 0 {
        image.bytes.len() / src_slice_bytes
    } else {
        0
    };
    if image.row_len != measures.pitch_bytes
        || image.rows != measures.row_count
        || src_slices < (measures.slice_depth as usize)
    {
        warn_once(WarningKind::LoadedLayoutDrift, || {
            format!(
                "{caller_tag}: image {}B x {} rows x {src_slices} slices != layout {}B x {} rows x {} slices",
                image.row_len,
                image.rows,
                measures.pitch_bytes,
                measures.row_count,
                measures.slice_depth
            )
        });
    }
    let copy_cols = image.row_len.min(measures.pitch_bytes) as usize;
    let copy_rows = measures.row_count.min(image.rows) as usize;
    let copy_depth = (measures.slice_depth as usize).min(src_slices);
    for z_idx in 0..copy_depth {
        for y_idx in 0..copy_rows {
            let src_off = z_idx * src_slice_bytes + y_idx * (image.row_len as usize);
            let dst_off =
                z_idx * (measures.slice_pitch as usize) + y_idx * (measures.pitch_bytes as usize);
            if dst_off + copy_cols <= dst_len {
                if let Some(row_bytes) = image.bytes.get(src_off..src_off + copy_cols) {
                    // SAFETY: Bounds verified against `dst_len` above.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            row_bytes.as_ptr(),
                            dst.add(dst_off),
                            copy_cols,
                        );
                    }
                }
            }
        }
    }
}

/// 72-byte title XG layout object header plus 4-byte element stride used by our
/// linear vtable callbacks.
#[allow(dead_code)]
#[repr(C)]
pub struct LinearLayout {
    vtable: &'static LinearLayoutVtable,
    computer_ptr: u64,
    tiled_row_pitch: u32,
    mip_level: u32,
    subresource_idx: u32,
    slice_override: u32,
    pub(super) pitch_bytes: u32,
    pub(super) slice_pitch: u32,
    pub(super) row_count: u32,
    pub(super) slice_depth: u32,
    elem_bytes: u32,
    reserved_pad: u32,
    pub(super) total_bytes: u64,
    slice_bytes: u64,
    element_stride: u32,
}

const _: () = assert!(std::mem::offset_of!(LinearLayout, pitch_bytes) == 32);
const _: () = assert!(std::mem::offset_of!(LinearLayout, elem_bytes) == 48);
const _: () = assert!(std::mem::offset_of!(LinearLayout, slice_bytes) == 64);
const _: () = assert!(std::mem::offset_of!(LinearLayout, element_stride) == 72);

impl LinearLayout {
    pub(super) fn measures(&self) -> SurfaceMeasures {
        SurfaceMeasures {
            pitch_bytes: self.pitch_bytes,
            slice_pitch: self.slice_pitch,
            row_count: self.row_count,
            slice_depth: self.slice_depth,
        }
    }
}

#[allow(dead_code)]
#[repr(C)]
struct LinearLayoutVtable {
    dtor_fn: extern "system" fn(*mut LinearLayout, u32) -> *mut LinearLayout,
    elem_size_fn: extern "system" fn(*const LinearLayout) -> u32,
    texel_off_fn: extern "system" fn(*const LinearLayout, u32, u32, u32, u32) -> u64,
    linear_off_fn: extern "system" fn(*const LinearLayout, u32, u32, u32) -> u32,
    tile_xfer_fn: extern "system" fn(*const LinearLayout, *mut u8, *const u8) -> u8,
    detile_xfer_fn: extern "system" fn(*const LinearLayout, *mut u8, *const u8) -> u8,
    slice_len_fn: extern "system" fn(*const LinearLayout) -> u64,
    plain_len_fn: extern "system" fn(*const LinearLayout) -> u32,
}

static LINEAR_LAYOUT_VTABLE: LinearLayoutVtable = LinearLayoutVtable {
    dtor_fn: vt_destroy,
    elem_size_fn: vt_elem_bytes,
    texel_off_fn: vt_texel_offset,
    linear_off_fn: vt_linear_offset,
    tile_xfer_fn: vt_linear_copy,
    detile_xfer_fn: vt_linear_copy,
    slice_len_fn: vt_slice_size,
    plain_len_fn: vt_plain_size,
};

extern "system" fn vt_destroy(layout: *mut LinearLayout, _delete_flag: u32) -> *mut LinearLayout {
    layout
}

extern "system" fn vt_elem_bytes(layout: *const LinearLayout) -> u32 {
    // SAFETY: Caller passes a valid `LinearLayout` allocated by this module.
    unsafe { (*layout).elem_bytes }
}

extern "system" fn vt_texel_offset(
    layout: *const LinearLayout,
    x: u32,
    y: u32,
    z: u32,
    _sample: u32,
) -> u64 {
    // SAFETY: Valid `LinearLayout` pointer.
    let obj = unsafe { &*layout };
    let eff_z = if obj.slice_override != 0 {
        obj.slice_override
    } else {
        z
    };
    u64::from(x) * u64::from(obj.element_stride)
        + u64::from(y) * u64::from(obj.pitch_bytes)
        + u64::from(eff_z) * u64::from(obj.slice_pitch)
}

extern "system" fn vt_linear_offset(layout: *const LinearLayout, x: u32, y: u32, z: u32) -> u32 {
    // SAFETY: Valid `LinearLayout` pointer.
    let obj = unsafe { &*layout };
    obj.elem_bytes
        .wrapping_mul(x)
        .wrapping_add(obj.pitch_bytes.wrapping_mul(y))
        .wrapping_add(obj.slice_pitch.wrapping_mul(z))
}

extern "system" fn vt_linear_copy(layout: *const LinearLayout, dst: *mut u8, src: *const u8) -> u8 {
    // SAFETY: Valid `LinearLayout` and caller-owned buffers of at least `slice_pitch * slice_depth` bytes.
    unsafe {
        let len = ((*layout).slice_pitch as usize) * ((*layout).slice_depth as usize);
        if (dst as *const u8) != src && len != 0 {
            std::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
    1
}

extern "system" fn vt_slice_size(layout: *const LinearLayout) -> u64 {
    // SAFETY: Valid `LinearLayout` pointer.
    unsafe { (*layout).slice_bytes }
}

extern "system" fn vt_plain_size(layout: *const LinearLayout) -> u32 {
    // SAFETY: Valid `LinearLayout` pointer.
    unsafe { (*layout).slice_pitch.wrapping_mul((*layout).slice_depth) }
}

/// Allocates a leaked process-lifetime `LinearLayout` matching the title's
/// `tex_xg_layout_create_q` description block.
///
/// # Safety
/// `desc_block` must point to at least 24 readable bytes in the title's XG layout descriptor format.
pub(super) unsafe fn create_linear_layout(desc_block: usize) -> usize {
    let rt = runtime();
    let calls = &rt.spec.calls;
    // SAFETY: Reads title description block and invokes title's geometry pitch calculators.
    let built = unsafe {
        let fmt = TitleImage::read::<u8>(desc_block + 7);
        let level = TitleImage::read::<u32>(desc_block + 16);
        let slice_idx = TitleImage::read::<u32>(desc_block + 20);
        let bc_shift = if is_block_format(fmt) { 2u32 } else { 0u32 };
        let bits = rt.img.call1(calls.bits_per_element, u64::from(fmt)) as u32;

        let fmt64 = u64::from(fmt);
        let lvl64 = u64::from(level);
        let width = u64::from(TitleImage::read::<u16>(desc_block));
        let height = u64::from(TitleImage::read::<u16>(desc_block + 2));
        let depth_or_arr = u64::from(TitleImage::read::<u16>(desc_block + 4));
        let dim = u64::from(TitleImage::read::<u8>(desc_block + 6));
        let mip_count = u32::from(TitleImage::read::<u8>(desc_block + 0x0A));

        let pitch_bytes = (rt.img.call3(calls.row_pitch, width, fmt64, lvl64) as u32) << bc_shift;
        let slice_pitch = rt.img.call2(calls.slice_pitch, desc_block as u64, lvl64) as u32;
        let row_count = (rt.img.call3(calls.level_extent, height, fmt64, lvl64) as u32) >> bc_shift;
        let slice_depth = rt.img.call3(calls.level_depth, depth_or_arr, dim, lvl64) as u32;
        let element_stride = if bc_shift != 0 {
            (2 * bits) & 0x1FFF_FFFE
        } else {
            bits >> 3
        };

        LinearLayout {
            vtable: &LINEAR_LAYOUT_VTABLE,
            computer_ptr: 0,
            tiled_row_pitch: pitch_bytes,
            mip_level: level,
            subresource_idx: level.wrapping_add(slice_idx.wrapping_mul(mip_count)),
            slice_override: 0,
            pitch_bytes,
            slice_pitch,
            row_count,
            slice_depth,
            elem_bytes: bits >> 3,
            reserved_pad: 0,
            total_bytes: u64::from(slice_pitch) * u64::from(slice_depth),
            slice_bytes: u64::from(slice_pitch),
            element_stride,
        }
    };
    Box::leak(Box::new(built)) as *mut LinearLayout as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_layout_vtable_computes_offsets_and_copies_linearly() {
        let obj = LinearLayout {
            vtable: &LINEAR_LAYOUT_VTABLE,
            computer_ptr: 0,
            tiled_row_pitch: 64,
            mip_level: 0,
            subresource_idx: 0,
            slice_override: 0,
            pitch_bytes: 64,
            slice_pitch: 256,
            row_count: 4,
            slice_depth: 2,
            elem_bytes: 4,
            reserved_pad: 0,
            total_bytes: 512,
            slice_bytes: 256,
            element_stride: 16,
        };
        assert_eq!(vt_elem_bytes(&obj), 4);
        assert_eq!(vt_texel_offset(&obj, 2, 3, 1, 0), 2 * 16 + 3 * 64 + 256);
        assert_eq!(vt_linear_offset(&obj, 2, 3, 1), 2 * 4 + 3 * 64 + 256);
        assert_eq!(vt_slice_size(&obj), 256);
        assert_eq!(vt_plain_size(&obj), 512);

        let src = vec![0x5Au8; 512];
        let mut dst = vec![0u8; 512];
        assert_eq!(vt_linear_copy(&obj, dst.as_mut_ptr(), src.as_ptr()), 1);
        assert_eq!(dst, src);
    }
}
