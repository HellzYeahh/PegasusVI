//! GPU address getter and placed/rewritten texture SRV descriptor hooks.

use pegasus_hle::mips as hle_mips;

use super::{MipRuntime, WarningKind, resolve_texture_gpu_addr, runtime, warn_once};
use crate::title_mem::{AlignedBuf, TitleImage};

pub(super) extern "system" fn hook_gpu_address(tex_raw: u64) -> u64 {
    let addr = resolve_texture_gpu_addr(tex_raw as usize);
    if hle_mips::is_handle(addr) && !hle_mips::is_loaded(addr) {
        warn_once(WarningKind::GpuAddrOnMipHandle, || {
            format!("tex_get_gpu_address queried mip handle {addr:#x} on texture {tex_raw:#x}")
        });
    }
    addr
}

fn emit_placed_srv(
    rt: &MipRuntime,
    tex_addr: usize,
    res_desc: &AlignedBuf<56>,
    view_words: &AlignedBuf<64>,
    slot_addr: u64,
) -> u64 {
    if hle_mips::is_handle(resolve_texture_gpu_addr(tex_addr)) {
        // SAFETY: Both descriptor buffers are 16-byte aligned and live across the call.
        unsafe {
            hle_mips::view(
                res_desc.addr() as *const [u32; 14],
                view_words.addr() as *const [u32; 16],
                slot_addr,
            );
            rt.img.call2(rt.spec.calls.publish_record, slot_addr, 0)
        }
    } else {
        // SAFETY: Forwards standard non-handle textures to `desc_create_placed_srv`.
        unsafe {
            rt.img.call3(
                rt.spec.calls.create_placed_srv,
                res_desc.addr() as u64,
                view_words.addr() as u64,
                slot_addr,
            )
        }
    }
}

fn compose_view_words(rt: &MipRuntime, tex_addr: usize, srv: &AlignedBuf<40>) -> AlignedBuf<64> {
    let mut words = AlignedBuf::<64>::zeroed();
    // SAFETY: Populates 64-byte hardware view block from 40-byte SRV descriptor.
    unsafe {
        let _ = rt.img.call2(
            rt.spec.calls.view_desc,
            words.mut_addr() as u64,
            srv.addr() as u64,
        );
    }
    words.set_u64(0x28, resolve_texture_gpu_addr(tex_addr));
    // SAFETY: Reads texture descriptor flags byte `+0x45`.
    let flags13 = unsafe { TitleImage::read::<u8>(tex_addr + 0x45) };
    words.set_u32(
        0x3C,
        if (flags13 & 0x40) != 0 {
            0xFFFF_FFFC
        } else {
            3
        },
    );
    words
}

#[inline]
fn encode_component_mapping(raw_mode: u32) -> u32 {
    if raw_mode == 2 {
        0x1688
    } else {
        (raw_mode & 0xFFFF_EFFF) ^ 0x1924
    }
}

/// Resolves the DXGI view format for a depth/stencil or planar texture slice.
/// Returns `None` when the requested plane index is invalid for `tex_fmt`.
fn resolve_plane_format(tex_fmt: u32, plane: u32, fmt_override: u8) -> Option<u32> {
    let default_fmt = if fmt_override != 0 {
        u32::from(fmt_override)
    } else {
        tex_fmt
    };
    if tex_fmt == 0x37 {
        return (plane == 1).then_some(0x38);
    }
    if tex_fmt == 0x28 {
        return (plane == 1).then_some(0x29);
    }
    if tex_fmt == 0x76 || tex_fmt == 0x14 {
        if (plane.wrapping_sub(1) as u8) > 1 {
            return None;
        }
        return Some(tex_fmt + 1 + u32::from(plane == 2));
    }
    if plane != 0 && !(plane == 1 && tex_fmt == 0x38) {
        return None;
    }
    Some(default_fmt)
}

/// Maps the title's SRV dimension override or intrinsic resource geometry into a
/// D3D12 `D3D12_SRV_DIMENSION` numeric code. Returns `None` for invalid views.
fn resolve_srv_dimension(
    dim_override: u8,
    tex_dim: u8,
    arr_sz: u16,
    msaa: u8,
    flags13: i8,
) -> Option<u32> {
    const OVERRIDE_TABLE: [u32; 13] = [0, 0, 2, 3, 4, 6, 5, 7, 9, 10, 8, 8, 0];
    if dim_override == 0 {
        let is_array = arr_sz > 1 || flags13 < 0;
        let code = match tex_dim {
            0 => {
                if is_array {
                    3
                } else {
                    2
                }
            }
            1 if msaa != 0 => {
                if is_array {
                    7
                } else {
                    6
                }
            }
            1 => {
                if is_array {
                    5
                } else {
                    4
                }
            }
            2 => {
                if arr_sz > 6 || flags13 < 0 {
                    10
                } else {
                    9
                }
            }
            3 => 8u32,
            _ => return None,
        };
        return Some(code);
    }
    if dim_override == 1 || dim_override == 12 {
        return None;
    }
    // Codes past the end of the table read as 0, as the title's own lookup does.
    let code = OVERRIDE_TABLE.get(usize::from(dim_override)).copied();
    Some(code.unwrap_or(0))
}

pub(super) extern "system" fn hook_write_view(view_raw: u64, tex_raw: u64, params_raw: u64) -> u64 {
    let rt = runtime();
    let view = view_raw as usize;
    let tex_addr = tex_raw as usize;
    let params = params_raw as usize;

    let mut slot_addr = 0u64;
    // SAFETY: Allocates a descriptor view-pool slot and binds it into `view+0x18`.
    unsafe {
        let _ = rt.img.call1(
            rt.spec.calls.view_alloc,
            (&mut slot_addr as *mut u64) as u64,
        );
        TitleImage::write::<u64>(view + 0x18, slot_addr);
    }

    // SAFETY: Reads live texture and SRV parameter fields passed by caller.
    let (tex_fmt, p_fmt_override, p_comp_map, p_plane, p_dim_override, p_alias_flag, min_lod_f32) = unsafe {
        (
            u32::from(TitleImage::read::<u8>(tex_addr + 0x3F)),
            TitleImage::read::<u8>(params + 0x1A),
            TitleImage::read::<u32>(params),
            u32::from(TitleImage::read::<u8>(params + 0x18)),
            TitleImage::read::<u8>(params + 0x19),
            TitleImage::read::<u8>(params + 0x1B),
            TitleImage::read::<u32>(params + 0x14) as f32,
        )
    };

    let Some(format) = resolve_plane_format(tex_fmt, p_plane, p_fmt_override) else {
        return 0;
    };

    let mut srv = AlignedBuf::<40>::zeroed();
    srv.set_u32(0x00, format);
    srv.set_u32(0x08, encode_component_mapping(p_comp_map));

    // SAFETY: Reads texture array size, dimension, MSAA count, and high flags byte.
    let (arr_sz, tex_dim, msaa, flags13) = unsafe {
        (
            TitleImage::read::<u16>(tex_addr + 0x3C),
            TitleImage::read::<u8>(tex_addr + 0x3E),
            TitleImage::read::<u8>(tex_addr + 0x41),
            TitleImage::read::<i8>(tex_addr + 0x45),
        )
    };

    let Some(view_dim) = resolve_srv_dimension(p_dim_override, tex_dim, arr_sz, msaa, flags13)
    else {
        return 0;
    };

    // SAFETY: Copies range subfields from live `params` struct.
    unsafe {
        match view_dim {
            4 => {
                srv.set_u32(0x04, 4);
                srv.set_f32(0x1C, min_lod_f32);
                srv.set_u64(0x10, TitleImage::read::<u64>(params + 0x04));
                srv.set_u32(0x18, u32::from(format == 0x16 || format == 0x78));
            }
            2 | 8 | 9 => {
                srv.set_u32(0x04, view_dim);
                srv.set_u64(0x10, TitleImage::read::<u64>(params + 0x04));
                srv.set_f32(0x18, min_lod_f32);
            }
            5 => {
                srv.set_u32(0x04, 5);
                srv.copy_from_title::<16>(0x10, params + 0x04);
                srv.set_f32(0x24, min_lod_f32);
            }
            10 => {
                srv.set_u32(0x04, 10);
                srv.set_u64(0x10, TitleImage::read::<u64>(params + 0x04));
                srv.set_u32(0x18, TitleImage::read::<u32>(params + 0x0C).wrapping_mul(6));
                srv.set_u32(0x1C, TitleImage::read::<u32>(params + 0x10));
                srv.set_f32(0x20, min_lod_f32);
            }
            3u32 => {
                srv.set_u32(0x04, 3);
                srv.copy_from_title::<16>(0x10, params + 0x04);
                srv.set_f32(0x20, min_lod_f32);
            }
            6 => {
                srv.set_u32(0x04, 6);
                srv.set_u32(0x10, 0);
            }
            7 => {
                srv.set_u32(0x04, 7);
                srv.set_u64(0x10, TitleImage::read::<u64>(params + 0x0C));
            }
            _ => {}
        }
    }

    let alias_fmt = if p_alias_flag == 1 {
        // SAFETY: Reads alias format byte at `tex+0x4B`.
        u32::from(unsafe { TitleImage::read::<u8>(tex_addr + 0x4B) })
    } else {
        0
    };
    if alias_fmt != 0 {
        srv.set_u32(0x00, alias_fmt);
    } else if rt.is_state_tracked(tex_addr) {
        // SAFETY: Tracked resource creates SRV directly through its D3D resource object.
        unsafe {
            let d3d_res = TitleImage::read::<u64>(tex_addr + 0x20);
            let _ = rt.img.call3(
                rt.spec.calls.create_srv,
                d3d_res,
                srv.addr() as u64,
                slot_addr,
            );
        }
        return 1;
    }

    let words = compose_view_words(rt, tex_addr, &srv);
    let mut res_desc = AlignedBuf::<56>::zeroed();
    if alias_fmt != 0 {
        // SAFETY: Queries resource description via vtable `+0x50` and applies alias format.
        unsafe {
            let d3d_res = TitleImage::read::<usize>(tex_addr + 0x20);
            if hle_mips::is_handle(TitleImage::read::<u64>(tex_addr + 0x18)) {
                warn_once(WarningKind::AliasViewOnHandle, || {
                    format!("alias-format view requested on handle-backed texture {tex_addr:#x}")
                });
            }
            type GetDescFn = extern "system" fn(usize, usize) -> u64;
            let get_desc: GetDescFn = TitleImage::vtable_fn(d3d_res, 0x50);
            get_desc(d3d_res, res_desc.mut_addr());
        }
        res_desc.set_u32(0x20, alias_fmt);
        let cur_flag = res_desc.bytes_mut()[0x30];
        res_desc.set_u8(0x30, cur_flag & 0xFA);
    } else {
        // SAFETY: Reads texture bind flags at `tex+0x0E`.
        let bind = unsafe { TitleImage::read::<u16>(tex_addr + 0x0E) };
        rt.build_d3d_desc(&mut res_desc, tex_addr + 0x38, bind);
    }

    emit_placed_srv(rt, tex_addr, &res_desc, &words, slot_addr);
    1
}

pub(super) extern "system" fn hook_rewrite_view(
    view_raw: u64,
    first_raw: u64,
    mode_raw: u64,
) -> u64 {
    let rt = runtime();
    let view = view_raw as usize;
    // SAFETY: Reads live texture pointer, slot, and texture descriptor attributes.
    let (tex_addr, slot_addr, format, mip_cnt, arr_sz, tex_dim, flags12, flags13) = unsafe {
        let tex_addr = TitleImage::read::<usize>(view + 0x08);
        let slot_addr = TitleImage::read::<u64>(view + 0x18);
        (
            tex_addr,
            slot_addr,
            u32::from(TitleImage::read::<u8>(tex_addr + 0x3F)),
            u32::from(TitleImage::read::<u8>(tex_addr + 0x42)),
            TitleImage::read::<u16>(tex_addr + 0x3C),
            TitleImage::read::<u8>(tex_addr + 0x3E),
            TitleImage::read::<u8>(tex_addr + 0x44),
            TitleImage::read::<i8>(tex_addr + 0x45),
        )
    };

    let first_mip = if (first_raw as u32) == 15 {
        mip_cnt.wrapping_sub(1)
    } else {
        first_raw as u32
    };

    let mut srv = AlignedBuf::<40>::zeroed();
    srv.set_u32(0x00, format);
    srv.set_u32(0x08, encode_component_mapping(mode_raw as u32));

    let mut use_shifted_desc = false;
    if (tex_dim < 2 && arr_sz >= 2) || (tex_dim == 2 && arr_sz >= 7) || flags13 < 0 {
        srv.set_u32(0x04, 5);
        srv.set_u32(0x10, first_mip);
        srv.set_u32(0x14, mip_cnt.wrapping_sub(first_mip));
        srv.set_u32(0x18, 0);
        srv.set_u32(0x1C, if tex_dim == 3 { 1 } else { u32::from(arr_sz) });
        srv.set_u32(0x20, u32::from(format == 0x16));
        srv.set_u32(0x24, 0);
    } else if tex_dim == 2 {
        srv.set_u32(0x04, 9);
        srv.set_u32(0x10, first_mip);
        srv.set_u32(0x14, mip_cnt.wrapping_sub(first_mip));
        srv.set_u32(0x18, 0);
        // SAFETY: Checks whether texture memory is a raw handle with no D3D resource object.
        let is_raw_handle = unsafe {
            TitleImage::read::<usize>(tex_addr + 0x20) == 0
                && hle_mips::is_handle(TitleImage::read::<u64>(tex_addr + 0x18))
        };
        use_shifted_desc = (flags12 & 0x10) == 0
            && !rt.is_state_tracked(tex_addr)
            && first_mip != mip_cnt.wrapping_sub(1)
            && !is_raw_handle;
    } else if tex_dim == 3 && arr_sz >= 2 {
        srv.set_u32(0x04, 8);
        srv.set_u32(0x10, first_mip);
        srv.set_u32(0x14, mip_cnt.wrapping_sub(first_mip));
        srv.set_u32(0x18, 0);
    } else {
        srv.set_u32(0x04, 4);
        srv.set_u32(0x10, first_mip);
        srv.set_u32(0x14, mip_cnt.wrapping_sub(first_mip));
        srv.set_u32(0x18, u32::from(format == 0x16));
        srv.set_u32(0x1C, 0);
    }

    if !use_shifted_desc && rt.is_state_tracked(tex_addr) {
        // SAFETY: Tracked texture writes SRV through its D3D resource object.
        return unsafe {
            let d3d_res = TitleImage::read::<u64>(tex_addr + 0x20);
            rt.img.call3(
                rt.spec.calls.create_srv,
                d3d_res,
                srv.addr() as u64,
                slot_addr,
            )
        };
    }

    if use_shifted_desc {
        srv.set_u32(0x10, 0);
    }

    let words = compose_view_words(rt, tex_addr, &srv);
    let mut res_desc = AlignedBuf::<56>::zeroed();
    // SAFETY: Reads texture bind flags at `tex+0x0E`.
    let bind = unsafe { TitleImage::read::<u16>(tex_addr + 0x0E) };
    rt.build_d3d_desc(&mut res_desc, tex_addr + 0x38, bind);
    if use_shifted_desc {
        res_desc.set_u64(0x10, res_desc.get_u64(0x10) >> (first_mip & 0x3F));
        res_desc.set_u32(0x18, res_desc.get_u32(0x18) >> (first_mip & 0x1F));
        res_desc.set_u16(0x1E, res_desc.get_u16(0x1E).wrapping_sub(first_mip as u16));
    }
    emit_placed_srv(rt, tex_addr, &res_desc, &words, slot_addr)
}

#[cfg(test)]
mod tests {
    use super::{resolve_plane_format, resolve_srv_dimension};

    #[test]
    fn plane_format_maps_depth_stencil_and_rejects_invalid_planes() {
        assert_eq!(resolve_plane_format(0x37, 1, 0), Some(0x38));
        assert_eq!(resolve_plane_format(0x37, 0, 0), None);
        assert_eq!(resolve_plane_format(0x28, 1, 0), Some(0x29));
        assert_eq!(resolve_plane_format(0x76, 1, 0), Some(0x77));
        assert_eq!(resolve_plane_format(0x76, 2, 0), Some(0x78));
        assert_eq!(resolve_plane_format(0x76, 3, 0), None);
        assert_eq!(resolve_plane_format(0x14, 2, 0), Some(0x16));
        assert_eq!(resolve_plane_format(0x1C, 0, 0x1D), Some(0x1D));
        assert_eq!(resolve_plane_format(0x1C, 1, 0), None);
        assert_eq!(resolve_plane_format(0x38, 1, 0), Some(0x38));
    }

    #[test]
    fn srv_dimension_handles_overrides_and_intrinsic_geometry() {
        assert_eq!(resolve_srv_dimension(0, 1, 1, 0, 0), Some(4));
        assert_eq!(resolve_srv_dimension(0, 1, 2, 0, 0), Some(5));
        assert_eq!(resolve_srv_dimension(0, 1, 1, 4, 0), Some(6));
        assert_eq!(resolve_srv_dimension(0, 2, 6, 0, 0), Some(9));
        assert_eq!(resolve_srv_dimension(0, 2, 12, 0, 0), Some(10));
        assert_eq!(resolve_srv_dimension(0, 3, 1, 0, 0), Some(8));
        assert_eq!(resolve_srv_dimension(1, 1, 1, 0, 0), None);
        assert_eq!(resolve_srv_dimension(12, 1, 1, 0, 0), None);
        assert_eq!(resolve_srv_dimension(5, 1, 1, 0, 0), Some(6));
        assert_eq!(resolve_srv_dimension(6, 1, 1, 0, 0), Some(5));
        assert_eq!(resolve_srv_dimension(10, 1, 1, 0, 0), Some(8));
    }
}
