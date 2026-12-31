//! PegasusVI streamed GPU buffer bridge (`pegasus_hle::pieces` integration).
//!
//! Replaces six buffer/root-view/lock routines in the mapped title image and
//! retargets thirteen `+0x18` buffer loads to `+0x38` so streamed buffers residing
//! in the paging arena expose device-visible piece addresses to D3D12 while keeping
//! CPU-mapped system memory at `+0x18`:
//! - `gbuf_create_resource`: allocates or resolves a piece address for arena buffers,
//!   creates the optional D3D12 resource and CBV record against the GPU address,
//!   and emits write-combined heap lifecycle notifications when armed.
//! - `gctx_set_root_srv` / `cctx_set_root_srv`: records GPU root SRV addresses
//!   without console window translation and reports sizes to `pegasus_hle::rootsize`.
//! - `xmem_bvh_title_geometry_from_drawable_q`: reads VB/IB/packed-index GPU
//!   addresses from `+0x38`.
//! - `gbuf_uav_alias_slot_create_q`: resolves source piece backing for UAV aliases.
//! - `tex_lock`: maps unbacked buffers via CPU memory `+0x18` while preserving
//!   texture and format-44 window remapping and write-combined heap lock notifications.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use pegasus_game::hooks as game_hooks;
use pegasus_hle::rootsize as hle_rootsize;

use crate::title_mem::{AlignedBuf, TitleImage, verify_function_prologues};

struct StreamBufferEnv {
    table: game_hooks::Pieces,
    img: TitleImage,
}

static STREAM_ENV: OnceLock<StreamBufferEnv> = OnceLock::new();
static TRACK_WCHEAP_LOCKS: AtomicBool = AtomicBool::new(false);
static TRACK_WCHEAP_CREATES: AtomicBool = AtomicBool::new(false);

fn env() -> &'static StreamBufferEnv {
    STREAM_ENV
        .get()
        .expect("stream_buffers::install must initialize STREAM_ENV before title execution")
}

/// Arms write-combined heap lock and (optionally) creation notifications inside
/// the replaced `tex_lock` and `gbuf_create_resource` routines.
pub fn notify_wcheap_hooks_active(track_creates: bool) {
    TRACK_WCHEAP_LOCKS.store(true, Ordering::Relaxed);
    TRACK_WCHEAP_CREATES.store(track_creates, Ordering::Relaxed);
}

impl StreamBufferEnv {
    fn pager_windows(&self) -> (u64, u64, u64) {
        let g = &self.table.globals;
        // SAFETY: Title globals are 8-byte aligned entries inside the mapped image.
        unsafe {
            (
                self.img.global_unaligned(g.window_a),
                self.img.global_unaligned(g.window_size),
                self.img.global_unaligned(g.window_b),
            )
        }
    }

    fn remap_gpu_window_to_cpu(&self, addr: u64) -> u64 {
        let (win_cpu, span, win_gpu) = self.pager_windows();
        remap_window_address(addr, win_gpu, span, win_cpu)
    }

    fn check_fatal_hresult(&self, hr: i32) {
        // SAFETY: `check_hresult` is a 1-arg `extern "system"` title routine.
        unsafe {
            let _ = self
                .img
                .call1(self.table.calls.check_hresult, hr as u32 as u64);
        }
    }
}

/// Translates an address inside `[src_base, src_base + span)` to `dst_base`.
#[inline]
fn remap_window_address(addr: u64, src_base: u64, span: u64, dst_base: u64) -> u64 {
    if addr >= src_base && addr < src_base.wrapping_add(span) {
        addr - src_base + dst_base
    } else {
        addr
    }
}

/// Computes the rounded buffer byte size and D3D12 resource flags encoded from
/// a RAGE buffer's bind mask (`+0x0E`).
#[inline]
fn pack_buffer_desc_params(byte_len: u32, bind: u16) -> (u32, u32) {
    let aligned_len = if (bind & 0x07) != 0 {
        byte_len.wrapping_add(15) & !15
    } else {
        byte_len
    };
    let d3d_flags = ((u32::from(bind) >> 5) | (u32::from(bind) << 13)) & 0x0002_0004;
    (aligned_len, d3d_flags)
}

extern "system" fn hook_create_buffer(buf: usize, init: usize) -> u64 {
    let report_wcheap = TRACK_WCHEAP_CREATES.load(Ordering::Relaxed);
    // SAFETY: `buf` is a live RAGE buffer object; `init` is null or a live init block.
    let (allocates_mem, has_src_bytes) = match init {
        0 => (true, false),
        addr => unsafe {
            (
                TitleImage::read::<u64>(addr + 0x10) == 0,
                TitleImage::read::<u64>(addr) != 0,
            )
        },
    };

    if report_wcheap {
        // SAFETY: `buf` header fields (`bind`, `mem_flags`) are populated prior to call.
        let pre = unsafe { crate::title_hooks::read_buffer_desc(buf as *const u8) };
        pegasus_hle::wcheap::creating(
            pre.bind_flags,
            pre.memory_flags,
            allocates_mem,
            has_src_bytes,
        );
    }

    // SAFETY: Caller passed live title pointers.
    let created = unsafe { create_buffer_body(buf, init) };

    if created {
        // SAFETY: Buffer succeeded and remains live across notification.
        let post = unsafe { crate::title_hooks::read_buffer_desc(buf as *const u8) };
        if report_wcheap {
            if allocates_mem {
                pegasus_hle::wcheap::created(post, has_src_bytes);
            } else {
                pegasus_hle::wcheap::created_borrowed(post);
            }
        }
        crate::title_hooks::native_seams::on_buffer_created(
            post.address as u64,
            post.bytes as u64,
            post.memory_flags,
            post.bind_flags,
            allocates_mem,
        );
    }
    if report_wcheap {
        pegasus_hle::wcheap::create_ended(created);
    }

    u64::from(created)
}

/// # Safety
/// `buf` must point to a live `rage_gpu_buffer` and `init` must be null or a valid
/// `rage_buffer_init_data` structure.
unsafe fn create_buffer_body(buf: usize, init: usize) -> bool {
    let ctx = env();
    let calls = &ctx.table.calls;
    let globals = &ctx.table.globals;

    // SAFETY: Offsets verified against retail `game_scarlett_master.exe` `gbuf_create_resource`.
    unsafe {
        let bind = TitleImage::read::<u16>(buf + 0x0E);
        let elem_count = TitleImage::read::<u32>(buf + 0x08);
        let elem_stride = u32::from(TitleImage::read::<u16>(buf + 0x0C) & 0x0FFF);
        let raw_bytes = elem_count.wrapping_mul(elem_stride);
        let (aligned_bytes, d3d_flags) = pack_buffer_desc_params(raw_bytes, bind);

        let mut res_desc = AlignedBuf::<64>::zeroed();
        res_desc.set_u32(0x00, 1);
        res_desc.set_u64(0x10, u64::from(aligned_bytes));
        res_desc.set_u64(0x18, 0x0001_0001_0000_0001);
        let layout_qword: u64 = ctx.img.global_unaligned(globals.buffer_desc);
        res_desc.set_u64(0x20, layout_qword);
        res_desc.set_u64(0x28, layout_qword);
        res_desc.set_u32(0x30, d3d_flags);

        let backing_addr = if init == 0 || TitleImage::read::<u64>(init + 0x10) == 0 {
            let mem_flags = TitleImage::read::<u8>(buf + 0x10);
            let gpu_kind = u64::from((mem_flags >> 3) & 3);
            let cpu_kind = u64::from(mem_flags & 3);
            let allocated = ctx.img.call4(
                calls.alloc_gpu_memory,
                gpu_kind,
                cpu_kind,
                u64::from(raw_bytes),
                16,
            );
            if allocated == 0 {
                return false;
            }
            TitleImage::write::<u8>(buf + 0x10, TitleImage::read::<u8>(buf + 0x10) | 0x04);
            if init != 0 {
                let init_src = TitleImage::read::<u64>(init);
                if init_src != 0 {
                    let copy_len = TitleImage::read::<u64>(init + 0x08) as usize;
                    std::ptr::copy_nonoverlapping(
                        init_src as *const u8,
                        allocated as *mut u8,
                        copy_len,
                    );
                }
            }
            allocated
        } else {
            TitleImage::read::<u64>(init + 0x10)
        };

        let mut fresh_piece = None;
        let (gpu_addr, cpu_addr) = if pegasus_hle::pieces::holds(backing_addr, 1) {
            (
                backing_addr,
                pegasus_hle::pieces::system(backing_addr).unwrap_or(backing_addr),
            )
        } else {
            let vtable = TitleImage::read::<usize>(buf);
            fresh_piece = pegasus_hle::pieces::make(
                buf,
                vtable,
                backing_addr as usize,
                raw_bytes as usize,
                bind,
            );
            (fresh_piece.unwrap_or(backing_addr), backing_addr)
        };

        let wants_res = (ctx.img.call1(calls.wants_d3d_resource, buf as u64) & 0xFF) != 0;
        if wants_res {
            let device: usize = ctx.img.global_unaligned(globals.device);
            type CreatePlacedAtAddr =
                extern "system" fn(usize, u64, *const u8, u32, usize, usize, usize) -> i32;
            let create_at_addr: CreatePlacedAtAddr = TitleImage::vtable_fn(device, 0x428);
            let hr = create_at_addr(
                device,
                gpu_addr,
                res_desc.as_ptr(),
                u32::MAX,
                0,
                ctx.img.rva(globals.resource_iid),
                buf + 0x20,
            );
            ctx.check_fatal_hresult(hr);
            if hr < 0 {
                let mf = TitleImage::read::<u16>(buf + 0x10);
                if (mf & 0x04) != 0 {
                    let _ = ctx
                        .img
                        .call2(calls.free_gpu_memory, u64::from(mf & 3), backing_addr);
                }
                if let Some(piece_addr) = fresh_piece {
                    pegasus_hle::pieces::unmade(piece_addr);
                }
                return false;
            }
        } else {
            TitleImage::write::<u64>(buf + 0x20, 0);
        }

        TitleImage::write::<u64>(buf + 0x18, cpu_addr);
        TitleImage::write::<u64>(buf + 0x38, gpu_addr);

        if (bind & 0x04) != 0 {
            let mut pool_slot = [0u64; 7];
            let _ = ctx
                .img
                .call1(calls.view_pool_alloc, pool_slot.as_mut_ptr() as u64);
            let cbv_record = pool_slot[0];
            TitleImage::write::<u64>(buf + 0x38, cbv_record);

            let main_dev: usize = ctx.img.global_unaligned(globals.device_main);
            if TitleImage::read::<u8>(main_dev + 0x18) != 0 {
                let cbv_desc = [gpu_addr, u64::from(aligned_bytes)];
                type WriteCbvFn = extern "system" fn(usize, *const u64, u64) -> u64;
                let write_cbv: WriteCbvFn = TitleImage::vtable_fn(main_dev, 0x88);
                write_cbv(main_dev, cbv_desc.as_ptr(), cbv_record);
            } else {
                TitleImage::write::<u64>(cbv_record as usize, gpu_addr.wrapping_add(1u64 << 52));
                TitleImage::write::<u64>(
                    cbv_record as usize + 8,
                    ((u64::from(aligned_bytes) + 15) >> 4) | 0x0002_403C_0000_0000,
                );
            }
        }

        true
    }
}

extern "system" fn hook_gfx_root_srv(context: usize, gpu_addr: u64, raw_size: u64) -> u64 {
    let ctx = env();
    let cfg = &ctx.table;
    // SAFETY: `context` is a live graphics command recording context.
    unsafe {
        let prev_page = TitleImage::read::<u64>(context + cfg.graphics_page_at);
        TitleImage::write::<u64>(context + cfg.graphics_page_at, 0);
        if prev_page != 0 {
            let _ = ctx
                .img
                .call2(cfg.calls.transient_page_release, context as u64, prev_page);
        }
        let byte_size = u64::from(raw_size as u32);
        TitleImage::write::<u64>(context + cfg.graphics_address_at, gpu_addr);
        TitleImage::write::<u64>(context + cfg.graphics_size_at, byte_size);
        let dirty = TitleImage::read::<u8>(context + cfg.graphics_dirty_at);
        TitleImage::write::<u8>(context + cfg.graphics_dirty_at, dirty | 0x10);
        pegasus_hle::rootsize::learned(false, gpu_addr, byte_size);
        byte_size
    }
}

extern "system" fn hook_compute_root_srv(context: usize, gpu_addr: u64, raw_size: u64) -> u64 {
    let cfg = &env().table;
    // SAFETY: `context` is a live compute command recording context.
    unsafe {
        let byte_size = u64::from(raw_size as u32);
        TitleImage::write::<u64>(context + cfg.compute_address_at, gpu_addr);
        TitleImage::write::<u64>(context + cfg.compute_size_at, byte_size);
        let dirty = TitleImage::read::<u8>(context + cfg.compute_dirty_at);
        TitleImage::write::<u8>(context + cfg.compute_dirty_at, dirty | 0x10);
        pegasus_hle::rootsize::learned(true, gpu_addr, byte_size);
        byte_size
    }
}

extern "system" fn hook_bvh_drawable_geometry(
    out_desc: usize,
    drawable_geom: usize,
    is_opaque: u64,
    use_own_format: u64,
) -> u64 {
    // SAFETY: Title drawable geometry and 48-byte output descriptor are live for the call.
    unsafe {
        let packed_ib = TitleImage::read::<usize>(drawable_geom + 0x40);
        let vb = TitleImage::read::<usize>(drawable_geom + 0x08);
        let ib = TitleImage::read::<usize>(drawable_geom + 0x10);
        let idx_count = if packed_ib != 0 {
            (TitleImage::read::<u32>(packed_ib + 0x0A) & 0x7F_FFFF).wrapping_mul(3)
        } else {
            TitleImage::read::<u32>(ib + 0x08)
        };
        let vb_fmt = TitleImage::read::<usize>(vb + 0x40);

        let cur_flags = TitleImage::read::<u8>(out_desc);
        let next_flags = ((is_opaque as u8).wrapping_shl(1) | (cur_flags & 0xF8)).wrapping_add(1);
        TitleImage::write::<u8>(out_desc, next_flags);
        TitleImage::write::<u64>(out_desc + 0x08, TitleImage::read::<u64>(vb + 0x38));
        TitleImage::write::<u8>(out_desc + 0x18, 6);
        TitleImage::write::<u16>(out_desc + 0x1A, 12);
        TitleImage::write::<u32>(out_desc + 0x24, TitleImage::read::<u32>(vb_fmt));
        TitleImage::write::<u32>(
            out_desc + 0x1C,
            TitleImage::read::<u32>(vb_fmt + 0x138) >> 10,
        );
        TitleImage::write::<u32>(out_desc + 0x20, idx_count);

        if packed_ib != 0 || ib == 0 {
            TitleImage::write::<u64>(out_desc + 0x10, 0);
            TitleImage::write::<u8>(out_desc + 0x19, 0x39);
        } else {
            TitleImage::write::<u64>(out_desc + 0x10, TitleImage::read::<u64>(ib + 0x38));
            let ib_fmt = if (TitleImage::read::<u16>(ib + 0x0C) & 0x0FFF) == 2 {
                0x39u8
            } else {
                0x2Au8
            };
            TitleImage::write::<u8>(out_desc + 0x19, ib_fmt);
        }
        TitleImage::write::<u64>(out_desc + 0x28, 0);

        if (use_own_format as u8) != 0 {
            TitleImage::write::<u8>(out_desc + 0x18, TitleImage::read::<u8>(vb_fmt + 0x104));
            TitleImage::write::<u16>(
                out_desc + 0x1A,
                u16::from(TitleImage::read::<u8>(vb_fmt + 0xD0)),
            );
        }
        if packed_ib != 0 {
            let packed_buf = TitleImage::read::<usize>(packed_ib);
            TitleImage::write::<u64>(out_desc + 0x10, TitleImage::read::<u64>(packed_buf + 0x38));
            TitleImage::write::<u8>(out_desc + 0x19, 0x35);
        }
        TitleImage::write::<u64>(out_desc + 0x28, 0);
        let vb_gpu = TitleImage::read::<u64>(out_desc + 0x08);
        let ib_gpu = TitleImage::read::<u64>(out_desc + 0x10);
        pegasus_hle::rt_omm::pair_bvh_geometry(drawable_geom, ib_gpu, vb_gpu);
    }
    0
}

extern "system" fn hook_uav_alias_slot_create(slot: usize, cache_key: u64, src_desc: usize) -> u64 {
    let ctx = env();
    let calls = &ctx.table.calls;
    // SAFETY: `slot` and `src_desc` are live title structs; helper functions match build ABI.
    unsafe {
        let byte_len = TitleImage::read::<u32>(src_desc + 0x28);
        let src_buf = TitleImage::read::<usize>(src_desc + 0x10);
        let mut init_block = AlignedBuf::<0x28>::zeroed();
        if src_buf != 0 {
            let backing = pegasus_hle::pieces::alias_source(src_buf, u64::from(byte_len))
                .unwrap_or_else(|| TitleImage::read::<u64>(src_buf + 0x18));
            init_block.set_u64(0x10, backing);
            init_block.set_u64(0x18, u64::from(byte_len));
        } else {
            let copy_src = TitleImage::read::<u64>(src_desc + 0x18);
            if copy_src == 0 {
                return 0;
            }
            init_block.set_u64(0x00, copy_src);
            init_block.set_u64(0x08, u64::from(byte_len));
        }

        let elem_stride = (ctx.img.call1(calls.bits_per_element, 0x39) as u32) >> 3;
        type NewRwBufFn =
            extern "system" fn(u64, u64, u64, *const u8, u64, u64, u64, u64, u64) -> usize;
        let new_rw_buf: NewRwBufFn = ctx.img.fn_at(calls.new_rw);
        let rw_buf = new_rw_buf(
            u64::from(byte_len >> 1),
            u64::from(elem_stride),
            0,
            init_block.as_ptr(),
            0x88,
            0,
            0xFF,
            0x39,
            0,
        );
        TitleImage::write::<usize>(slot + 0x10, rw_buf);

        let ref_count = &*((slot + 0x08) as *const AtomicU32);
        if rw_buf == 0 {
            TitleImage::write::<u64>(slot, 0);
            ref_count.swap(0, Ordering::SeqCst);
            let _ = ctx
                .img
                .call1(calls.alias_views_release, (slot + 0x18) as u64);
            TitleImage::write::<usize>(slot + 0x10, 0);
            return 0;
        }

        let _ = ctx
            .img
            .call2(calls.alias_make_views, (slot + 0x18) as u64, rw_buf as u64);
        let srv_view = TitleImage::read::<u64>(slot + 0x18);
        let uav_view = TitleImage::read::<u64>(slot + 0x20);
        if srv_view == 0 || uav_view == 0 {
            let _ = ctx
                .img
                .call1(calls.alias_views_release, (slot + 0x18) as u64);
            let held_buf = TitleImage::read::<usize>(slot + 0x10);
            let _ = ctx.img.call1(calls.buffer_release, held_buf as u64);
            TitleImage::write::<u64>(slot, 0);
            ref_count.swap(0, Ordering::SeqCst);
            TitleImage::write::<usize>(slot + 0x10, 0);
            return 0;
        }

        TitleImage::write::<u64>(slot, cache_key);
        ref_count.swap(1, Ordering::SeqCst);
        1
    }
}

extern "system" fn hook_tex_lock(lock_ptr: usize) -> u64 {
    // SAFETY: `lock_ptr` and its referenced resource object are live during the call.
    let locked = unsafe { lock_resource_body(lock_ptr) };
    if locked && TRACK_WCHEAP_LOCKS.load(Ordering::Relaxed) {
        // SAFETY: Lock fields are populated after a successful lock.
        let desc = unsafe { crate::title_hooks::read_lock_desc(lock_ptr as *const u8) };
        pegasus_hle::wcheap::locked(desc);
    }
    u64::from(locked)
}

/// # Safety
/// `lock_ptr` must be a live `rage_tex_lock` whose resource pointer (`+0x30`) is valid.
unsafe fn lock_resource_body(lock_ptr: usize) -> bool {
    let ctx = env();
    // SAFETY: Offsets verified against retail `game_scarlett_master.exe` `tex_lock`.
    unsafe {
        let res_obj = TitleImage::read::<usize>(lock_ptr + 0x30);
        let mem_flags = TitleImage::read::<u16>(res_obj + 0x10);
        let resource_kind = mem_flags & 0x1F80;
        let total_bytes = TitleImage::read::<u32>(res_obj + 0x08)
            .wrapping_mul(u32::from(TitleImage::read::<u16>(res_obj + 0x0C) & 0x0FFF));
        let base_delta = if (mem_flags & 0x2040) != 0 {
            u64::from(TitleImage::read::<u32>(res_obj + 0x14))
        } else {
            0
        };

        if resource_kind == 0x0980 {
            let subres = TitleImage::read::<u32>(lock_ptr + 0x38);
            let mip_cnt = u32::from(TitleImage::read::<u8>(res_obj + 0x42));
            let d3d_res = TitleImage::read::<usize>(res_obj + 0x20);
            let mip_idx = subres % mip_cnt;
            let tex_fmt = TitleImage::read::<u8>(res_obj + 0x3F);
            let plane_cnt = if tex_fmt == 0x14 || tex_fmt == 0x76 {
                2
            } else {
                1
            };
            let array_slice = subres / mip_cnt / plane_cnt;
            let slice_cnt = if TitleImage::read::<u8>(res_obj + 0x3E) != 3 {
                u32::from(TitleImage::read::<u16>(res_obj + 0x3C))
            } else {
                1
            };
            let plane_idx = subres / slice_cnt.wrapping_mul(mip_cnt);
            let swizzle_arg = (mem_flags & 0xFF00) | (((mem_flags & 0xFF) >> 3) & 3);

            let mut plane_info = AlignedBuf::<0x6D0>::zeroed();
            type PlaneLayoutFn = extern "system" fn(usize, usize, u64, u64, u64) -> u64;
            let get_plane_layout: PlaneLayoutFn = ctx.img.fn_at(ctx.table.calls.plane_layout);
            get_plane_layout(
                plane_info.mut_addr(),
                res_obj + 0x38,
                u64::from(TitleImage::read::<u16>(res_obj + 0x0E)),
                u64::from(swizzle_arg),
                u64::from(plane_idx),
            );

            let lvl_off = 0x38 + 0x70 * (mip_idx as usize);
            let slice_stride = plane_info.get_u64(0x10);
            let sub_offset = u64::from(array_slice)
                .wrapping_mul(slice_stride)
                .wrapping_add(plane_info.get_u64(lvl_off + 0x08));
            let sub_size = plane_info.get_u64(lvl_off);
            let row_pitch = plane_info.get_u32(lvl_off + 0x1C);
            let slice_pitch = plane_info.get_u64(lvl_off + 0x10) as u32;

            let map_range = [
                u64::from(sub_offset as u32),
                u64::from((sub_size as u32).wrapping_add(sub_offset as u32)),
            ];
            type MapFn = extern "system" fn(usize, u32, *const u64, usize) -> i32;
            let map_res: MapFn = TitleImage::vtable_fn(d3d_res, 0x40);
            let hr = map_res(d3d_res, 0, map_range.as_ptr(), lock_ptr);
            ctx.check_fatal_hresult(hr);
            if hr < 0 {
                return false;
            }
            TitleImage::write::<u32>(lock_ptr + 0x08, row_pitch);
            TitleImage::write::<u32>(lock_ptr + 0x0C, slice_pitch);
            TitleImage::write::<u32>(lock_ptr + 0x18, sub_size as u32);
            TitleImage::write::<usize>(lock_ptr + 0x10, d3d_res);
            let mapped = TitleImage::read::<u64>(lock_ptr);
            let cpu_ptr =
                ctx.remap_gpu_window_to_cpu(u64::from(sub_offset as u32).wrapping_add(mapped));
            TitleImage::write::<u64>(lock_ptr, cpu_ptr);
            return true;
        }

        if resource_kind == 0x1600 && TitleImage::read::<u64>(res_obj + 0x18) != 0 {
            let cpu_base = ctx.remap_gpu_window_to_cpu(TitleImage::read::<u64>(res_obj + 0x18));
            let sub_off = u64::from(TitleImage::read::<u32>(lock_ptr + 0x38));
            TitleImage::write::<u64>(lock_ptr, cpu_base.wrapping_add(sub_off));
            TitleImage::write::<u64>(lock_ptr + 0x08, 0);
            TitleImage::write::<u32>(lock_ptr + 0x18, total_bytes);
            TitleImage::write::<u64>(lock_ptr + 0x10, 0);
            return true;
        }

        let d3d_res = TitleImage::read::<usize>(res_obj + 0x20);
        if d3d_res == 0 {
            let cpu_base = TitleImage::read::<u64>(res_obj + 0x18);
            TitleImage::write::<u64>(lock_ptr, cpu_base.wrapping_add(base_delta));
            TitleImage::write::<u64>(lock_ptr + 0x08, 0);
            TitleImage::write::<u32>(lock_ptr + 0x18, total_bytes);
            TitleImage::write::<u64>(lock_ptr + 0x10, 0);
            return true;
        }

        let map_range = [0u64, u64::from(total_bytes)];
        type MapFn = extern "system" fn(usize, u32, *const u64, usize) -> i32;
        let map_res: MapFn = TitleImage::vtable_fn(d3d_res, 0x40);
        let hr = map_res(
            d3d_res,
            TitleImage::read::<u32>(lock_ptr + 0x38),
            map_range.as_ptr(),
            lock_ptr,
        );
        ctx.check_fatal_hresult(hr);
        if hr < 0 {
            return false;
        }
        TitleImage::write::<u64>(lock_ptr + 0x08, 0);
        TitleImage::write::<u32>(lock_ptr + 0x18, total_bytes);
        TitleImage::write::<usize>(lock_ptr + 0x10, d3d_res);
        let mapped = TitleImage::read::<u64>(lock_ptr);
        TitleImage::write::<u64>(lock_ptr, mapped.wrapping_add(base_delta));
        true
    }
}

/// Transactionally validates and installs all streamed-buffer replacements and
/// `+0x18 -> +0x38` load patches before title threads start.
pub fn install_bridge(build_hash: &str, img: TitleImage) -> Result<(), String> {
    let Some(table) = game_hooks::hooks(build_hash).and_then(|h| h.pieces) else {
        return Err("streamed-buffer hook table unavailable for this build".into());
    };
    let hooks: [(&str, &game_hooks::Function, usize); 6] = [
        (
            "gbuf_create_resource",
            &table.create,
            hook_create_buffer as *const () as usize,
        ),
        ("tex_lock", &table.lock, hook_tex_lock as *const () as usize),
        (
            "gctx_set_root_srv",
            &table.graphics_root_view,
            hook_gfx_root_srv as *const () as usize,
        ),
        (
            "cctx_set_root_srv",
            &table.compute_root_view,
            hook_compute_root_srv as *const () as usize,
        ),
        (
            "xmem_bvh_title_geometry_from_drawable_q",
            &table.bvh_geometry,
            hook_bvh_drawable_geometry as *const () as usize,
        ),
        (
            "gbuf_uav_alias_slot_create_q",
            &table.uav_alias,
            hook_uav_alias_slot_create as *const () as usize,
        ),
    ];

    // SAFETY: Image is mapped and idle prior to title startup.
    if let Err((label, rva)) = unsafe { verify_function_prologues(img, &hooks) } {
        return Err(format!(
            "stream_buffers prologue mismatch for {label} at title+{rva:#x}"
        ));
    }
    for patch_site in table.loads {
        // SAFETY: Image is mapped and readable at each load site.
        let live_bytes = unsafe { img.code_slice(patch_site.rva, patch_site.old.len()) };
        if live_bytes != patch_site.old || patch_site.new.len() != patch_site.old.len() {
            return Err(format!(
                "stream_buffers load opcode mismatch at title+{:#x}",
                patch_site.rva
            ));
        }
    }

    let _ = STREAM_ENV.set(StreamBufferEnv { table, img });
    pegasus_hle::pieces::classes(
        img.rva(table.globals.placed_vtable),
        img.rva(table.globals.vertex_vtable),
    );

    for patch_site in table.loads {
        // SAFETY: Verified above before any title code executes.
        if let Err(err) =
            unsafe { img.install_patch(patch_site.rva, patch_site.old, patch_site.new) }
        {
            let at = patch_site.rva;
            panic!("stream_buffers load patch failed at title+{at:#x}: {err}");
        }
    }
    tracing::debug!(
        count = table.loads.len(),
        "stream_buffers: patched buffer root-view address loads to +0x38"
    );

    for (label, func, target_fn) in hooks {
        // SAFETY: Verified above; no title threads running.
        if let Err(err) = unsafe { img.install_replace(func, target_fn) } {
            let at = func.rva;
            panic!("stream_buffers replace failed for {label} at title+{at:#x}: {err}");
        }
        tracing::debug!("stream_buffers: replaced {label} at title+{:#x}", func.rva);
    }

    hle_rootsize::note_hooked();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{pack_buffer_desc_params, remap_window_address};

    #[test]
    fn buffer_desc_params_align_cbv_vb_ib_and_encode_uav_flags() {
        assert_eq!(pack_buffer_desc_params(13, 0x04), (16, 0));
        assert_eq!(pack_buffer_desc_params(13, 0x01), (16, 0));
        assert_eq!(pack_buffer_desc_params(13, 0x08), (13, 0));
        assert_eq!(pack_buffer_desc_params(64, 0x80), (64, 0x0000_0004));
        assert_eq!(pack_buffer_desc_params(64, 0x10), (64, 0x0002_0000));
        assert_eq!(pack_buffer_desc_params(64, 0x90), (64, 0x0002_0004));
    }

    #[test]
    fn window_remap_translates_only_addresses_inside_source_span() {
        let gpu_base = 0x2000_0000u64;
        let cpu_base = 0x1000_0000u64;
        let span = 0x0400_0000u64;
        assert_eq!(
            remap_window_address(0x2000_1234, gpu_base, span, cpu_base),
            0x1000_1234
        );
        assert_eq!(
            remap_window_address(0x2400_0000, gpu_base, span, cpu_base),
            0x2400_0000
        );
        assert_eq!(
            remap_window_address(0x0FFF_FFFF, gpu_base, span, cpu_base),
            0x0FFF_FFFF
        );
    }
}
