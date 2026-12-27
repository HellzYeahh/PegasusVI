//! Loaded-texture placement, release, one-shot CPU readback, eight CPU sampler
//! view fills, colour-ramp accessors, linear row readers, and wind readbacks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc as SharedArc, LazyLock, Mutex, RwLock};

use pegasus_game::mips::{ViewLayout as CpuViewLayout, ViewTexture as CpuViewTexture};
use pegasus_hle::mips as hle_mips;

use super::plain_layout::{
    LinearLayout, SurfaceMeasures, copy_cpu_image_to_buffer, create_linear_layout,
};
use super::views::{hook_gpu_address, hook_write_view};
use super::{
    MipRuntime, WarningKind, abort_untranscribed, is_block_format, is_cpu_reader_handle,
    read_tex_memory, resolve_texture_gpu_addr, runtime, warn_once,
};
use crate::title_mem::{
    AlignedBuf, TitleImage, title_tls_block, unpoison_mutex, unpoison_read, unpoison_write,
};

const COLOUR_RAMP_FORMAT: u64 = 0x1C;
const ROW_SENTINEL: u32 = 0xFFFF_BBFF;

static NO_CPU_IMAGE_COUNT: AtomicU64 = AtomicU64::new(0);
static PINNED_VIEW_IMAGES: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());
static RAMP_IMAGE_CACHE: LazyLock<RwLock<HashMap<u64, Box<[u8]>>>> =
    LazyLock::new(Default::default);
static RAMP_CACHE_COUNT: AtomicUsize = AtomicUsize::new(0);
static ROWS_DATA_CACHE: LazyLock<RwLock<HashMap<u64, SharedArc<[u8]>>>> =
    LazyLock::new(Default::default);
static ROWS_CACHE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Decodes `(row_count, dwords_per_row)` packed in the texture's width field.
#[inline]
pub(super) fn decode_row_dimensions(width: u16) -> (u32, u32) {
    let shift_bits = 8u16.saturating_sub(width & 7);
    (u32::from(width) >> shift_bits, 1u32 << shift_bits)
}

fn loaded_handle_of(tex_addr: usize) -> Option<u64> {
    if tex_addr == 0 {
        return None;
    }
    let addr = resolve_texture_gpu_addr(tex_addr);
    hle_mips::is_loaded(addr).then_some(addr)
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn ensure_title_tls_initialized(rt: &MipRuntime) {
    let tls_array: usize;
    // SAFETY: Reads Windows x64 TEB TLS pointer array (`gs:[0x58]`).
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, readonly, preserves_flags),
        );
    }
    // SAFETY: Indexes the thread's TLS slot using the title's `TlsIndex` global.
    unsafe {
        let idx = rt.img.global_unaligned::<u32>(rt.spec.globals.tls_index) as usize;
        let tls_blk = TitleImage::read::<usize>(tls_array + 8 * idx);
        if TitleImage::read::<u8>(tls_blk + 8) == 0 {
            let _ = rt.img.call0(rt.spec.calls.tls_init);
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn ensure_title_tls_initialized(_rt: &MipRuntime) {}

fn complete_readback_once(rt: &MipRuntime, item_addr: usize) {
    let g = &rt.spec.globals;
    ensure_title_tls_initialized(rt);
    // SAFETY: Frees readback item destination/struct and marks readback complete.
    unsafe {
        let _ = rt.img.call1(rt.spec.calls.item_free_dest, item_addr as u64);
        let _ = rt.img.call1(rt.spec.calls.item_free, item_addr as u64);
        TitleImage::write::<u64>(rt.img.rva(g.readback_item), 0);
        TitleImage::write::<u8>(rt.img.rva(g.readback_done), 1);
    }
}

pub(super) extern "system" fn hook_readback_once() -> u64 {
    let rt = runtime();
    let g = &rt.spec.globals;
    let calls = &rt.spec.calls;

    // SAFETY: Operates on verified title readback globals, dictionary, texture, and item.
    unsafe {
        if rt.img.global_unaligned::<u8>(g.readback_done) != 0 {
            return 0;
        }
        let dict_id = u64::from(rt.img.global_unaligned::<u32>(g.readback_dict));
        if (rt.img.call1(calls.dict_ready, dict_id) as u8) == 0 {
            return 0;
        }
        let tex_ptr = rt
            .img
            .call2(calls.texture_by_hash, dict_id, g.readback_hash);
        TitleImage::write::<u64>(rt.img.rva(g.readback_texture), tex_ptr);
        if tex_ptr == 0 {
            return 0;
        }

        let handle = read_tex_memory(tex_ptr);
        if !hle_mips::is_handle(handle) {
            warn_once(WarningKind::CpuReaderHandle, || {
                format!("CPU readback texture memory is non-handle {handle:#x}")
            });
            return 0;
        }
        if !is_cpu_reader_handle(handle) {
            warn_once(WarningKind::CpuReaderHandle, || {
                format!("CPU readback handle {handle:#x} was not marked for CPU read")
            });
        }

        let Some(detiled) = hle_mips::cpu_image(handle) else {
            if NO_CPU_IMAGE_COUNT.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::debug!(
                    "mip_bridge: CPU reader awaiting detiled image; will retry next tick"
                );
            }
            return 0;
        };

        let item_addr = rt.img.call1(calls.readback_item, tex_ptr) as usize;
        TitleImage::write::<u64>(rt.img.rva(g.readback_item), item_addr as u64);
        if item_addr == 0 {
            return 0;
        }
        ensure_title_tls_initialized(rt);

        let width = u32::from(TitleImage::read::<u16>(item_addr + 0x08));
        let height = u32::from(TitleImage::read::<u16>(item_addr + 0x0A));
        let depth = if TitleImage::read::<u8>(item_addr + 0x0E) == 3 {
            u32::from(TitleImage::read::<u16>(item_addr + 0x0C)).max(1)
        } else {
            1
        };
        let fmt = TitleImage::read::<u8>(item_addr + 0x0F);

        let layout_dims: Option<(u32, u32, u64, u64)> = if is_block_format(fmt) {
            let blk_bytes =
                (2 * (rt.img.call1(calls.bits_per_element, u64::from(fmt)) as u32)) & 0x1FFF_FFFE;
            let bw = ((width + 3) & !3) >> 2;
            let bh = ((height + 3) & !3) >> 2;
            let row_b = blk_bytes.wrapping_mul(bw);
            Some((
                row_b,
                bh,
                u64::from(row_b),
                u64::from(row_b) * u64::from(bh),
            ))
        } else {
            let layout_obj = TitleImage::read::<usize>(item_addr + 0x38);
            let linear_vt = if layout_obj != 0 {
                TitleImage::read::<usize>(TitleImage::read::<usize>(layout_obj) + 24)
            } else {
                0
            };
            if layout_obj != 0 && linear_vt == rt.img.rva(calls.linear_offset) {
                let row_b = TitleImage::read::<u32>(layout_obj + 48).wrapping_mul(width);
                Some((
                    row_b,
                    height,
                    u64::from(TitleImage::read::<u32>(layout_obj + 32)),
                    u64::from(TitleImage::read::<u32>(layout_obj + 36)),
                ))
            } else {
                None
            }
        };

        let dims_match =
            detiled.width == width && detiled.height == height && detiled.depth == depth;
        let Some((row_b, row_cnt, pitch, slice_stride)) = layout_dims.filter(|_| dims_match) else {
            warn_once(WarningKind::CpuReaderFit, || {
                format!(
                    "CPU reader image ({}x{}x{}) incompatible with item ({width}x{height}x{depth}, fmt {fmt})",
                    detiled.width, detiled.height, detiled.depth
                )
            });
            complete_readback_once(rt, item_addr);
            return 0;
        };

        if detiled.row_len != row_b || detiled.rows != row_cnt || pitch < u64::from(row_b) {
            warn_once(WarningKind::CpuReaderFit, || {
                format!(
                    "CPU reader row stride mismatch: image {}B x {} vs item {row_b}B x {row_cnt} (pitch {pitch})",
                    detiled.row_len, detiled.rows
                )
            });
        }

        let copy_cols = u64::from(detiled.row_len.min(row_b)) as usize;
        let buf_len = (slice_stride * u64::from(depth - 1)
            + pitch * u64::from(row_cnt.max(1) - 1)
            + u64::from(row_b)) as usize;
        let mut linear = vec![0u8; buf_len];
        for z_slice in 0..u64::from(depth) {
            for y_row in 0..u64::from(row_cnt.min(detiled.rows)) {
                let src_off = ((z_slice * u64::from(detiled.rows) + y_row)
                    * u64::from(detiled.row_len)) as usize;
                let dst_off = (slice_stride * z_slice + pitch * y_row) as usize;
                if let Some(chunk) = detiled.bytes.get(src_off..src_off + copy_cols) {
                    linear[dst_off..dst_off + copy_cols].copy_from_slice(chunk);
                }
            }
        }

        TitleImage::write::<u64>(item_addr + 0x18, linear.as_ptr() as u64);
        TitleImage::write::<u8>(item_addr + 0x4A, 1);

        let tls_ctx = TitleImage::read::<usize>(title_tls_block() + 0x12A8);
        TitleImage::write::<u8>(tls_ctx + 0x121A4, 1);

        type ReadTexelFn =
            extern "system" fn(usize, usize, u64, u64, u64, u64, u64, u64, u64) -> u64;
        let fetch_texel: ReadTexelFn = TitleImage::vtable_fn(item_addr, 0);
        let dst_table = rt.img.rva(g.readback_table);
        let mut texel_out = AlignedBuf::<16>::zeroed();
        let mut col_base = 0i32;
        for col_x in 0..width {
            for row_y in 0..height {
                fetch_texel(
                    item_addr,
                    texel_out.mut_addr(),
                    u64::from(col_x),
                    u64::from(row_y),
                    0,
                    0,
                    0,
                    2,
                    0,
                );
                let flat_idx = col_base.wrapping_add(row_y as i32) as i64;
                TitleImage::write::<[u8; 16]>(
                    (dst_table as i64 + 16 * flat_idx) as usize,
                    *texel_out.bytes_mut(),
                );
            }
            col_base = col_base.wrapping_add(height as i32);
        }

        drop(linear);
        complete_readback_once(rt, item_addr);
        tracing::debug!(
            width,
            height,
            retries = NO_CPU_IMAGE_COUNT.load(Ordering::Relaxed),
            "mip_bridge: completed one-shot CPU texture readback"
        );
    }
    0
}

pub(super) extern "system" fn hook_init_loaded(tex_raw: u64, map_raw: u64) -> u64 {
    let rt = runtime();
    let calls = &rt.spec.calls;
    let tex_addr = tex_raw as usize;

    // SAFETY: Places loaded texture object, allocates host loaded handle, and builds SRV.
    unsafe {
        let _ = rt.img.call2(calls.place_base, tex_raw, map_raw);
        TitleImage::write::<usize>(tex_addr, rt.img.rva(rt.spec.globals.loaded_vtable));

        let bind = TitleImage::read::<u16>(tex_addr + 0x0E);
        if (rt.img.call1(calls.needs_state_track, u64::from(bind)) as u8) != 0 {
            let slices = if TitleImage::read::<u8>(tex_addr + 0x3E) != 3 {
                u32::from(TitleImage::read::<u16>(tex_addr + 0x3C))
            } else {
                1
            };
            let _ = rt.img.call4(
                calls.alloc_state_track,
                tex_raw,
                u64::from(TitleImage::read::<u8>(tex_addr + 0x42)),
                u64::from(slices),
                u64::from(bind),
            );
        }

        let total_bytes = u32::from(TitleImage::read::<u16>(tex_addr + 0x0C) & 0x0FFF)
            .wrapping_mul(TitleImage::read::<u32>(tex_addr + 0x08));
        let query_plain = || rt.img.call1(calls.plain_size, (tex_addr + 0x38) as u64) as u32;
        if total_bytes < query_plain() {
            let mut mips = TitleImage::read::<u8>(tex_addr + 0x42).wrapping_sub(1);
            loop {
                TitleImage::write::<u8>(tex_addr + 0x42, mips);
                if mips < 2 {
                    break;
                }
                let needed = query_plain();
                mips = mips.wrapping_sub(1);
                if total_bytes >= needed {
                    break;
                }
            }
        }

        let placed_mem = TitleImage::read::<u64>(tex_addr + 0x18);
        let loaded_handle = if placed_mem == 0 || hle_mips::is_handle(placed_mem) {
            warn_once(WarningKind::LoadedMemUnexpected, || {
                format!(
                    "loaded texture {tex_addr:#x} placed with unexpected memory {placed_mem:#x}"
                )
            });
            None
        } else {
            let mut d3d_desc = AlignedBuf::<56>::zeroed();
            rt.build_d3d_desc(&mut d3d_desc, tex_addr + 0x38, bind);
            let (rows, words) = decode_row_dimensions(TitleImage::read::<u16>(tex_addr + 0x38));
            let prefix_bytes = rows.wrapping_mul(words).wrapping_mul(4) as usize;
            let loaded_info = hle_mips::LoadedPlacement {
                texture_object: tex_addr,
                console_desc: std::array::from_fn(|i| d3d_desc.get_u32(4 * i)),
                bytes_at: placed_mem as usize,
                size: u64::from(total_bytes),
                cpu_row_reach: prefix_bytes,
            };
            Some(hle_mips::hand_out_loaded(&loaded_info))
        };

        let mut placement = AlignedBuf::<48>::zeroed();
        placement.set_u64(0x10, loaded_handle.unwrap_or(placed_mem));
        placement.set_u64(0x18, u64::from(total_bytes));
        let ok = (rt.img.call4(
            calls.create_resource,
            tex_raw,
            placement.addr() as u64,
            0,
            0,
        ) as u8)
            != 0;
        if let Some(handle) = loaded_handle {
            hle_mips::field_names(handle, TitleImage::read::<u64>(tex_addr + 0x18) == handle);
        }
        if !ok {
            abort_untranscribed(
                0x1_4032_522D,
                "tex_create_d3d_resource failed for loaded texture",
            );
        }

        let srv_ptr = TitleImage::read::<usize>(tex_addr + 0x28);
        let _ = rt.img.call1(calls.view_init, srv_ptr as u64);

        let arr_sz = TitleImage::read::<u16>(tex_addr + 0x3C);
        let flags13 = TitleImage::read::<i8>(tex_addr + 0x45);
        let (dim_bits, kind_bits) = match TitleImage::read::<u8>(tex_addr + 0x3E) {
            0 => (
                0u8,
                if arr_sz <= 1 && flags13 >= 0 {
                    0x20u8
                } else {
                    0x30
                },
            ),
            1 if TitleImage::read::<u8>(tex_addr + 0x41) != 0 => (
                1u8,
                if arr_sz <= 1 && flags13 >= 0 {
                    0x50
                } else {
                    0x70
                },
            ),
            1 => (
                1u8,
                if arr_sz <= 1 && flags13 >= 0 {
                    0x40
                } else {
                    0x60
                },
            ),
            2 => (
                2u8,
                if arr_sz <= 6 && flags13 >= 0 {
                    0x80
                } else {
                    0x90
                },
            ),
            3 => (3u8, 0xA0u8),
            _ => (4u8, 0x10u8),
        };
        TitleImage::write::<usize>(srv_ptr + 0x08, tex_addr);
        TitleImage::write::<u8>(srv_ptr + 0x10, kind_bits | dim_bits);
        TitleImage::write::<u32>(srv_ptr + 0x12, u32::MAX);
        TitleImage::write::<u16>(srv_ptr + 0x16, u16::MAX);

        let mut params = AlignedBuf::<32>::zeroed();
        params.copy_from_title::<16>(4, rt.img.rva(rt.spec.globals.view_params_all));
        params.set_u64(0x14, 0);
        params.set_u32(0x00, u32::from(TitleImage::read::<u16>(tex_addr + 0x4C)));
        let mut clamped = AlignedBuf::<16>::zeroed();
        let _ = rt.img.call3(
            calls.view_params_clamp,
            tex_raw,
            clamped.mut_addr() as u64,
            params.mut_addr() as u64,
        );
        if (hook_write_view(srv_ptr as u64, tex_raw, params.addr() as u64) as u8) == 0 {
            abort_untranscribed(
                0x1_4032_5233,
                "desc_write_texture_srv failed for loaded texture",
            );
        }
    }
    tex_raw
}

pub(super) extern "system" fn hook_tex_release(tex_raw: u64) -> u64 {
    let rt = runtime();
    let calls = &rt.spec.calls;
    let tex_addr = tex_raw as usize;

    // SAFETY: Releases texture resource/owned memory and unregisters any loaded handle.
    unsafe {
        let mem_field = TitleImage::read::<u64>(tex_addr + 0x18);
        if (TitleImage::read::<u8>(tex_addr + 0x44) & 0x40) != 0 && mem_field != 0 {
            abort_untranscribed(
                0x1_44FB_0508,
                "tex_release on flag 0x40 texture with memory",
            );
        }

        let mut parts = AlignedBuf::<32>::zeroed();
        parts.set_u64(0x00, TitleImage::read::<u64>(tex_addr + 0x20));
        let mut mem_flags = TitleImage::read::<u16>(tex_addr + 0x10);
        let owned_addr = if (mem_flags & 4) != 0 {
            let resolved = hook_gpu_address(tex_raw);
            mem_flags = TitleImage::read::<u16>(tex_addr + 0x10);
            resolved
        } else {
            0
        };
        parts.set_u64(0x08, owned_addr);
        parts.set_u32(0x10, TitleImage::read::<u32>(tex_addr + 0x14));
        parts.set_u8(0x14, (mem_flags & 3) as u8);
        parts.set_u8(0x15, ((mem_flags >> 6) & 1) as u8);

        if (TitleImage::read::<u8>(tex_addr + 0x0E) & 0x40) != 0 {
            let is_private_alloc = (mem_flags & 4) != 0 || {
                let mut attr_node = TitleImage::read::<u64>(tex_addr + 0x30);
                let mut result = true;
                while attr_node != 0 {
                    let link = TitleImage::read::<u64>(attr_node as usize);
                    if (link & 7) == 2 {
                        result = TitleImage::read::<u8>(attr_node as usize + 0x11) == 0xFF;
                        break;
                    }
                    attr_node = link & !7;
                }
                result
            };
            if is_private_alloc && (TitleImage::read::<u8>(tex_addr + 0x45) & 4) != 0 {
                let cpu_addr = rt.img.call2(
                    calls.cpu_address_of,
                    mem_field,
                    TitleImage::read::<u64>(tex_addr + 0x20),
                );
                let vfree_ptr: usize = rt.img.global_unaligned(rt.spec.globals.virtual_free);
                type VirtualFreeFn = extern "system" fn(u64, u64, u32) -> i32;
                let vfree: VirtualFreeFn = std::mem::transmute(vfree_ptr);
                vfree(cpu_addr, 0, 0x8000);
            }
        }

        let _ = rt.img.call1(calls.release_parts, parts.addr() as u64);
        TitleImage::write::<u64>(tex_addr + 0x20, 0);

        if hle_mips::is_loaded(mem_field) {
            hle_mips::field_names(mem_field, false);
            if RAMP_CACHE_COUNT.load(Ordering::Acquire) != 0 {
                let mut cache = unpoison_write(&RAMP_IMAGE_CACHE);
                if cache.remove(&mem_field).is_some() {
                    RAMP_CACHE_COUNT.store(cache.len(), Ordering::Release);
                }
            }
            if ROWS_CACHE_COUNT.load(Ordering::Acquire) != 0 {
                let mut cache = unpoison_write(&ROWS_DATA_CACHE);
                if cache.remove(&mem_field).is_some() {
                    ROWS_CACHE_COUNT.store(cache.len(), Ordering::Release);
                }
            }
        }
    }
    0
}

// === Eight CPU Sampler View Fills ===

unsafe fn build_loaded_cpu_view(
    tex_addr: usize,
    handle: u64,
    stock_layout: usize,
    site_va: u64,
) -> (usize, u64) {
    // SAFETY: Caller verified `tex_addr` is live and `stock_layout` is null or a title XG layout.
    unsafe {
        let level = if stock_layout != 0 {
            TitleImage::read::<u32>(stock_layout + 20)
        } else {
            warn_once(WarningKind::CpuViewLayoutDrift, || {
                format!("CPU view fill at {site_va:#x} had null layout; defaulting to mip 0")
            });
            0
        };

        let mut desc_blk = AlignedBuf::<32>::zeroed();
        desc_blk.copy_from_title::<14>(0, tex_addr + 0x38);
        desc_blk.set_u8(14, (TitleImage::read::<u16>(tex_addr + 0x10) & 3) as u8);
        desc_blk.set_u32(16, level);
        desc_blk.set_u32(24, u32::from(TitleImage::read::<u16>(tex_addr + 0x0E)));

        let layout_addr = create_linear_layout(desc_blk.addr());
        let lin = &*(layout_addr as *const LinearLayout);
        if stock_layout != 0 {
            let s_row = TitleImage::read::<u32>(stock_layout + 32);
            let s_rows = TitleImage::read::<u32>(stock_layout + 40);
            if (s_row, s_rows) != (lin.pitch_bytes, lin.row_count) {
                warn_once(WarningKind::CpuViewLayoutDrift, || {
                    format!(
                        "CPU view fill at {site_va:#x}: stock layout ({s_row}B x {s_rows}) != level {level} ({}B x {})",
                        lin.pitch_bytes, lin.row_count
                    )
                });
            }
        }

        let Some(detiled) = hle_mips::level_image(handle, level) else {
            abort_untranscribed(
                site_va,
                "CPU sampler view loaded texture missing plain image",
            );
        };
        let mut linear = vec![0u8; lin.total_bytes as usize].into_boxed_slice();
        copy_cpu_image_to_buffer(
            &detiled,
            lin.measures(),
            linear.as_mut_ptr(),
            linear.len(),
            "CPU sampler view",
        );
        let texel_ptr = linear.as_ptr() as u64;
        unpoison_mutex(&PINNED_VIEW_IMAGES).push(linear);
        (layout_addr, texel_ptr)
    }
}

fn run_cpu_view_fill(fill_idx: usize) {
    let rt = runtime();
    let cfg = &rt.spec.fills[fill_idx];
    let view_addr = rt.img.rva(cfg.view);
    let site_va = 0x1_4000_0000u64 + (cfg.function.rva as u64);

    // SAFETY: Operates on verified global CPU sampler view record and texture getters.
    unsafe {
        if TitleImage::read::<u64>(view_addr + 8) != 0 {
            return;
        }
        let (tex_addr, swizzle_tex) = match cfg.texture {
            CpuViewTexture::Global(rva) => {
                let global_ptr: usize = rt.img.global_unaligned(rva);
                if global_ptr == 0 {
                    return;
                }
                (global_ptr, global_ptr)
            }
            CpuViewTexture::Getter { call, thrice } => {
                if thrice && rt.img.call0(call) == 0 {
                    return;
                }
                let primary = rt.img.call0(call) as usize;
                let secondary = if thrice {
                    rt.img.call0(call) as usize
                } else {
                    primary
                };
                if primary == 0 {
                    return;
                }
                (primary, secondary)
            }
        };

        let is_swizzled9 = usize::from(TitleImage::read::<u8>(swizzle_tex + 0x40) == 9);
        let width = TitleImage::read::<u16>(tex_addr + 0x38);
        let height = TitleImage::read::<u16>(tex_addr + 0x3A);
        let (layout_idx, effective_h) = match cfg.layout {
            CpuViewLayout::Fixed(idx) => (idx, height),
            CpuViewLayout::ByHeight {
                height: match_h,
                switch_at: at,
                otherwise,
            } => {
                if height == match_h {
                    (at, match_h)
                } else {
                    (otherwise, height)
                }
            }
        };

        let stock_layout = TitleImage::read::<usize>(
            rt.img.rva(rt.spec.globals.view_layouts) + 8 * (layout_idx + 10 * is_swizzled9),
        );
        let packed_dims = (u64::from(effective_h) << 32) | u64::from(width);
        let (final_layout, texels_ptr) = match loaded_handle_of(tex_addr) {
            Some(handle) => build_loaded_cpu_view(tex_addr, handle, stock_layout, site_va),
            None => (
                stock_layout,
                rt.img.call2(
                    rt.spec.calls.cpu_address_of,
                    TitleImage::read::<u64>(tex_addr + 0x18),
                    TitleImage::read::<u64>(tex_addr + 0x20),
                ),
            ),
        };

        TitleImage::write::<usize>(view_addr + 24, final_layout);
        TitleImage::write::<u64>(view_addr + 16, packed_dims);
        TitleImage::write::<u64>(view_addr + 8, texels_ptr);
    }
}

extern "system" fn fill_view_slot<const IDX: usize>() -> u64 {
    run_cpu_view_fill(IDX);
    0
}

pub(super) const CPU_VIEW_FILL_HOOKS: [(&str, extern "system" fn() -> u64); 8] = [
    ("tex_cpu_view_fill_rgba8_256x128_q", fill_view_slot::<0>),
    ("tex_cpu_view_fill_heightmap_bc7_q", fill_view_slot::<1>),
    (
        "tex_cpu_view_fill_watersystemheightmap_q",
        fill_view_slot::<2>,
    ),
    ("tex_cpu_view_fill_efc05bbf_q", fill_view_slot::<3>),
    ("tex_cpu_view_fill_9eaefcc6_q", fill_view_slot::<4>),
    ("tex_cpu_view_fill_98d5b7cd_q", fill_view_slot::<5>),
    ("tex_cpu_view_fill_f8abfe2d_q", fill_view_slot::<6>),
    ("tex_cpu_view_fill_230beef4_q", fill_view_slot::<7>),
];

// === Colour Ramp & Archetype Linear Row Readers ===

pub(super) extern "system" fn hook_ramp_address(mem_arg: u64, res_arg: u64) -> u64 {
    let rt = runtime();
    let handle = if res_arg != 0 {
        // SAFETY: Resource object vtable `+0x58` returns GPU address/handle.
        unsafe {
            type GpuAddrFn = extern "system" fn(u64) -> u64;
            let query: GpuAddrFn = TitleImage::vtable_fn(res_arg as usize, 0x58);
            query(res_arg)
        }
    } else {
        mem_arg
    };

    if !hle_mips::is_loaded(handle) {
        warn_once(WarningKind::ColourRampNoHandle, || {
            format!("colour ramp texture (mem {mem_arg:#x}, res {res_arg:#x}) lacks loaded handle")
        });
        // SAFETY: Fall back to stock `tex_cpu_address_of_q`.
        return unsafe { rt.img.call2(rt.spec.calls.cpu_address_of, mem_arg, res_arg) };
    }

    if RAMP_CACHE_COUNT.load(Ordering::Acquire) != 0
        && let Some(cached) = unpoison_read(&RAMP_IMAGE_CACHE).get(&handle)
    {
        return cached.as_ptr() as u64;
    }

    let Some(detiled) = hle_mips::level_image(handle, 0) else {
        warn_once(WarningKind::ColourRampNoHandle, || {
            format!("colour ramp loaded handle {handle:#x} has no plain image")
        });
        return 0;
    };

    // SAFETY: Queries title's row pitch for format 0x1C level 0.
    let pitch_bytes = unsafe {
        rt.img.call3(
            rt.spec.calls.row_pitch,
            u64::from(detiled.width),
            COLOUR_RAMP_FORMAT,
            0,
        ) as u32
    };
    let measures = SurfaceMeasures {
        pitch_bytes,
        slice_pitch: pitch_bytes.wrapping_mul(detiled.rows),
        row_count: detiled.rows,
        slice_depth: 1,
    };
    let mut linear = vec![0u8; measures.slice_pitch as usize].into_boxed_slice();
    // SAFETY: `linear` has `measures.slice_pitch` writable bytes.
    unsafe {
        copy_cpu_image_to_buffer(
            &detiled,
            measures,
            linear.as_mut_ptr(),
            linear.len(),
            "colour ramp",
        );
    }
    let mut cache = unpoison_write(&RAMP_IMAGE_CACHE);
    let ptr = cache.entry(handle).or_insert(linear).as_ptr() as u64;
    RAMP_CACHE_COUNT.store(cache.len(), Ordering::Release);
    ptr
}

pub(super) extern "system" fn hook_ramp_layout(desc_block: u64) -> u64 {
    // SAFETY: Caller passes valid 24-byte XG layout description block.
    unsafe { create_linear_layout(desc_block as usize) as u64 }
}

fn resolve_rows_bytes(handle: u64, byte_len: usize) -> SharedArc<[u8]> {
    if let Some(prefix) = hle_mips::placed_row_prefix(handle, byte_len) {
        return prefix;
    }
    if ROWS_CACHE_COUNT.load(Ordering::Acquire) != 0
        && let Some(cached) = unpoison_read(&ROWS_DATA_CACHE).get(&handle)
        && cached.len() >= byte_len
    {
        return SharedArc::clone(cached);
    }
    let Some(rebuilt) = hle_mips::memory_start(handle, byte_len) else {
        abort_untranscribed(
            0x1_4404_D956,
            "rows reader loaded texture lacks rebuildable memory",
        );
    };
    let shared: SharedArc<[u8]> = rebuilt.into();
    let mut cache = unpoison_write(&ROWS_DATA_CACHE);
    cache.insert(handle, SharedArc::clone(&shared));
    ROWS_CACHE_COUNT.store(cache.len(), Ordering::Release);
    shared
}

pub(super) extern "system" fn hook_rows_from_memory(obj_raw: u64) {
    let rt = runtime();
    let calls = &rt.spec.calls;
    let obj = obj_raw as usize;

    // SAFETY: Reads archetype extension object, drawable texture list, and populates row arrays.
    unsafe {
        let arch_ptr = TitleImage::read::<u64>(obj + 0x08);
        if arch_ptr == 0 {
            return;
        }
        let draw_ptr = rt.img.call1(calls.archetype_drawable, arch_ptr) as usize;
        if draw_ptr == 0 {
            return;
        }
        let mut tex_list =
            (TitleImage::read::<u64>(TitleImage::read::<usize>(draw_ptr + 0x10) + 0x30) & !7)
                as usize;

        let prev_cnt = TitleImage::read::<u32>(obj + 0x24) as usize;
        let prev_rows = TitleImage::read::<usize>(obj + 0x28);
        for i in 0..prev_cnt {
            let slot = prev_rows + 16 * i;
            TitleImage::write::<u32>(slot + 4, 0);
            let vals = TitleImage::read::<u64>(slot + 8);
            if vals != 0 {
                let _ = rt.img.call1(calls.free, vals);
            }
            TitleImage::write::<u32>(slot, 0);
            TitleImage::write::<u64>(slot + 8, 0);
        }
        TitleImage::write::<u32>(obj + 0x24, 0);
        if tex_list == 0 {
            return;
        }

        let default_view: u64 = rt.img.global_unaligned(rt.spec.globals.default_view);
        let (tex_addr, row_cnt, words_per_row) = loop {
            let candidate = TitleImage::read::<usize>(tex_list);
            if candidate == 0 {
                return;
            }
            tex_list += size_of::<usize>();
            if TitleImage::read::<u64>(candidate + 0x28) != default_view
                && TitleImage::read::<u64>(candidate + 0x18) != 0
            {
                let (row_num, word_num) =
                    decode_row_dimensions(TitleImage::read::<u16>(candidate + 0x38));
                if row_num != 0 {
                    break (candidate, row_num, word_num);
                }
            }
        };

        if TitleImage::read::<u32>(obj + 0x20) < row_cnt {
            let new_buf = rt
                .img
                .call2(calls.alloc_aligned, 8, u64::from(row_cnt << 4));
            if TitleImage::read::<u32>(obj + 0x24) != 0 {
                abort_untranscribed(0x1_4404_DA28, "object still holds rows after clear");
            }
            let old_buf = TitleImage::read::<u64>(obj + 0x28);
            if old_buf != 0 {
                let _ = rt.img.call1(calls.free, old_buf);
            }
            TitleImage::write::<u64>(obj + 0x28, new_buf);
            TitleImage::write::<u32>(obj + 0x20, row_cnt);
        }

        let rows_base = TitleImage::read::<usize>(obj + 0x28);
        if rows_base == 0 {
            abort_untranscribed(0x1_4404_D8FF, "failed allocating row descriptor array");
        }
        std::slice::from_raw_parts_mut(rows_base as *mut u8, 16 * (row_cnt as usize)).fill(0);
        TitleImage::write::<u32>(obj + 0x24, row_cnt);

        let mem_field = TitleImage::read::<u64>(tex_addr + 0x18);
        let loaded_bytes = if hle_mips::is_loaded(mem_field) {
            Some(resolve_rows_bytes(
                mem_field,
                4 * (row_cnt as usize) * (words_per_row as usize),
            ))
        } else if hle_mips::is_handle(mem_field) {
            abort_untranscribed(
                0x1_4404_D956,
                "rows reader encountered non-loaded mip handle",
            );
        } else {
            None
        };

        let mut row_vals = Vec::with_capacity(words_per_row as usize);
        for row_idx in 0..row_cnt {
            let shift = TitleImage::read::<u8>(tex_addr + 0x38) & 7;
            let row_byte_off = (u64::from((0x100u32 >> shift).wrapping_mul(row_idx)) << 2) as usize;
            row_vals.clear();
            for col in 0..(words_per_row as usize) {
                let word_off = row_byte_off + 4 * col;
                let val = match &loaded_bytes {
                    Some(buf) => match buf.get(word_off..word_off + 4) {
                        Some(slice) => u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
                        None => abort_untranscribed(
                            0x1_4404_D956,
                            "rows reader exceeded loaded texture byte prefix",
                        ),
                    },
                    None => TitleImage::read::<u32>(
                        TitleImage::read::<usize>(tex_addr + 0x18) + word_off,
                    ),
                };
                if val == ROW_SENTINEL {
                    break;
                }
                row_vals.push(val);
            }

            let val_cnt = row_vals.len() as u32;
            let dst_vals = if val_cnt == 0 {
                0
            } else {
                let alloc = rt
                    .img
                    .call2(calls.alloc_aligned, 4, u64::from(val_cnt) << 2);
                if alloc == 0 {
                    abort_untranscribed(0x1_4404_DA0A, "failed allocating row value buffer");
                }
                std::ptr::copy_nonoverlapping(
                    row_vals.as_ptr(),
                    alloc as *mut u32,
                    val_cnt as usize,
                );
                alloc
            };

            let slot = TitleImage::read::<usize>(obj + 0x28) + 16 * (row_idx as usize);
            TitleImage::write::<u32>(slot + 4, 0);
            let old_vals = TitleImage::read::<u64>(slot + 8);
            if old_vals != 0 {
                let _ = rt.img.call1(calls.free, old_vals);
            }
            TitleImage::write::<u32>(slot, val_cnt);
            TitleImage::write::<u32>(slot + 4, val_cnt);
            TitleImage::write::<u64>(slot + 8, dst_vals);
        }
    }
}

// === Wind Synchronous Level Readback Caches ===

fn sync_level_readback_item(rt: &MipRuntime, tex: u64, level: u32, copy_out: bool) -> usize {
    // SAFETY: Calls title `gctx_texture_readback_sync_level_q(tex, level, copy_out)`.
    unsafe {
        rt.img.call3(
            rt.spec.calls.readback_sync_level,
            tex,
            u64::from(level),
            u64::from(copy_out),
        ) as usize
    }
}

unsafe fn populate_loaded_readback_item(
    rt: &MipRuntime,
    item_addr: usize,
    handle: u64,
    site_va: u64,
) {
    let calls = &rt.spec.calls;
    // SAFETY: Caller passes a newly constructed readback item for loaded `handle`.
    unsafe {
        if TitleImage::read::<u64>(item_addr + 0x50) != 0 {
            warn_once(WarningKind::LoadedCopyDest, || {
                format!(
                    "readback item {item_addr:#x} of loaded handle {handle:#x} carries copy dest"
                )
            });
        }
        let layout_ptr = TitleImage::read::<usize>(item_addr + 0x38);
        if layout_ptr == 0
            || TitleImage::read::<usize>(layout_ptr) != rt.img.rva(rt.spec.globals.layout_vtable)
        {
            abort_untranscribed(site_va, "loaded readback item missing title XG layout");
        }
        type PlainSizeFn = extern "system" fn(usize) -> u32;
        let query_plain_sz: PlainSizeFn = TitleImage::vtable_fn(layout_ptr, 56);
        let plain_bytes = query_plain_sz(layout_ptr);
        TitleImage::write::<u32>(item_addr + 0x24, plain_bytes);

        let dst_buf = rt.img.call1(calls.new16, u64::from(plain_bytes)) as usize;
        if dst_buf == 0 {
            abort_untranscribed(site_va, "xmem_new16 returned null for readback item image");
        }

        let level = TitleImage::read::<u32>(item_addr + 0x40);
        let Some(detiled) = hle_mips::level_image(handle, level) else {
            abort_untranscribed(site_va, "wind readback loaded texture missing plain image");
        };
        let measures = SurfaceMeasures {
            pitch_bytes: TitleImage::read::<u32>(layout_ptr + 32),
            slice_pitch: TitleImage::read::<u32>(layout_ptr + 36),
            row_count: TitleImage::read::<u32>(layout_ptr + 40),
            slice_depth: TitleImage::read::<u32>(layout_ptr + 44),
        };
        copy_cpu_image_to_buffer(
            &detiled,
            measures,
            dst_buf as *mut u8,
            plain_bytes as usize,
            "wind readback",
        );

        let _ = rt.img.call1(calls.item_free_source, item_addr as u64);
        TitleImage::write::<u64>(item_addr + 0x18, dst_buf as u64);
        let mut recorded_sz = TitleImage::read::<u32>(item_addr + 0x24);
        if recorded_sz == 0 {
            recorded_sz = rt.img.call1(calls.plain_size, (item_addr + 0x08) as u64) as u32;
        }
        TitleImage::write::<u32>(item_addr + 0x24, recorded_sz);
        TitleImage::write::<u8>(item_addr + 0x4A, 1);
        TitleImage::write::<u8>(item_addr + 0x49, 1);
    }
}

pub(super) extern "system" fn hook_bc_level0(tex_raw: u64) -> u64 {
    let rt = runtime();
    let tex_addr = tex_raw as usize;
    // SAFETY: Allocates 0x4508-byte block cache and populates level 0 readback item.
    unsafe {
        let cache_ptr = rt.img.call1(rt.spec.calls.new16, 0x4508) as usize;
        let handle = loaded_handle_of(tex_addr);
        let item_addr = sync_level_readback_item(rt, tex_raw, 0, handle.is_none());
        if let Some(h) = handle
            && item_addr != 0
        {
            populate_loaded_readback_item(rt, item_addr, h, 0x1_456E_19AE);
        }
        TitleImage::write::<u64>(cache_ptr, item_addr as u64);
        if !is_block_format(TitleImage::read::<u8>(tex_addr + 0x3F)) {
            abort_untranscribed(
                0x1_456E_1A3C,
                "wind level-0 readback on non-block format texture",
            );
        }
        std::slice::from_raw_parts_mut((cache_ptr + 0x4008) as *mut u8, 0x400).fill(0xFF);
        std::slice::from_raw_parts_mut((cache_ptr + 0x4408) as *mut u8, 0x100).fill(0);
        cache_ptr as u64
    }
}

pub(super) extern "system" fn hook_wind_levels(entry_raw: u64) -> u64 {
    let rt = runtime();
    let calls = &rt.spec.calls;
    let entry = entry_raw as usize;

    // SAFETY: Initializes per-level wind readback caches on live title wind entry.
    unsafe {
        let tex = TitleImage::read::<u64>(entry + 0xD0);
        if tex == 0 || TitleImage::read::<u32>(entry + 0xDC) != 0 {
            return tex;
        }
        let mut level_cnt = 1u32;
        if TitleImage::read::<u8>(entry + 0xB9) == 1 {
            level_cnt = u32::from(TitleImage::read::<u8>(tex as usize + 0x42));
            if level_cnt == 0 {
                TitleImage::write::<u32>(entry + 0xDC, 0);
                return tex;
            }
        }
        let prev_cnt = if TitleImage::read::<u32>(entry + 0xD8) >= level_cnt {
            0
        } else {
            let _ = rt.img.call2(
                calls.array_reserve,
                (entry + 0xD8) as u64,
                u64::from(level_cnt),
            );
            TitleImage::read::<u32>(entry + 0xDC)
        };
        if prev_cnt != level_cnt {
            let arr_base = TitleImage::read::<usize>(entry + 0xE0);
            std::slice::from_raw_parts_mut(
                (arr_base + 8 * (prev_cnt as usize)) as *mut u8,
                8 * (level_cnt.wrapping_sub(prev_cnt) as usize),
            )
            .fill(0);
        }
        TitleImage::write::<u32>(entry + 0xDC, level_cnt);

        let handle = loaded_handle_of(tex as usize);
        for level in 0..level_cnt {
            let cache_ptr = rt.img.call1(calls.new16, 0x1010) as usize;
            if cache_ptr != 0 {
                let item_addr = sync_level_readback_item(
                    rt,
                    TitleImage::read::<u64>(entry + 0xD0),
                    level,
                    false,
                );
                if let Some(h) = handle
                    && item_addr != 0
                {
                    populate_loaded_readback_item(rt, item_addr, h, 0x1_4097_83AA);
                }
                for off in (0..0x1000).step_by(16) {
                    TitleImage::write::<u32>(cache_ptr + off, u32::MAX);
                    TitleImage::write::<u16>(cache_ptr + off + 12, 0);
                    TitleImage::write::<u64>(cache_ptr + off + 4, 0xDEAD_BEEF_DEAD_BEEF);
                }
                TitleImage::write::<u64>(cache_ptr + 0x1008, item_addr as u64);
                TitleImage::write::<u32>(cache_ptr + 0x1000, 0x100);
            }
            let arr_base = TitleImage::read::<usize>(entry + 0xE0);
            TitleImage::write::<usize>(arr_base + 8 * (level as usize), cache_ptr);
        }
        TitleImage::read::<u64>(entry + 0xE0)
    }
}

#[cfg(test)]
mod tests {
    use super::{ROW_SENTINEL, decode_row_dimensions, resolve_rows_bytes};
    use pegasus_hle::mips as hle_mips;

    fn register_test_loaded(backing: &[u8], prefix_len: usize) -> u64 {
        let info = hle_mips::LoadedPlacement {
            texture_object: 0usize,
            console_desc: [0u32; 14],
            bytes_at: backing.as_ptr() as usize,
            size: backing.len() as u64,
            cpu_row_reach: prefix_len,
        };
        hle_mips::hand_out_loaded(&info)
    }

    #[test]
    fn loaded_rows_survive_placement_without_gpu_image() {
        let dims = decode_row_dimensions(13);
        assert_eq!(dims, (1, 8));
        let prefix_len = (dims.0 * dims.1 * 4) as usize;
        let mut backing: Vec<u8> = [0x1234_5678u32, ROW_SENTINEL, 2, 3, 4, 5, 6, 7, 8]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let expected = backing[..prefix_len].to_vec();
        let handle = register_test_loaded(&backing, prefix_len);
        hle_mips::field_names(handle, true);
        backing.fill(0);
        assert!(hle_mips::memory_start(handle, prefix_len).is_none());
        assert!(hle_mips::placed_row_prefix(handle, prefix_len + 1).is_none());
        let recovered = resolve_rows_bytes(handle, prefix_len);
        hle_mips::field_names(handle, false);
        assert!(hle_mips::placed_row_prefix(handle, prefix_len).is_none());
        assert_eq!(recovered.as_ref(), expected.as_slice());
    }

    #[test]
    fn short_placement_supplies_only_its_original_words() {
        let backing: Vec<u8> = [42u32, ROW_SENTINEL]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let handle = register_test_loaded(&backing, 32);
        hle_mips::field_names(handle, true);
        let recovered = resolve_rows_bytes(handle, 32);
        hle_mips::field_names(handle, false);
        assert_eq!(recovered.as_ref(), backing.as_slice());
    }
}
