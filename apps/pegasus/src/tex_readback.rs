//! PegasusVI GPU-to-CPU texture readback bridge (`pegasus_hle::copyback::buffers`).
//!
//! On Xbox Series unified memory the title reads GPU-rendered water heightmaps,
//! region maps, and readback items directly from texture addresses. On discrete PC
//! GPUs this bridge redirects those seven title setup/copy/free functions and one
//! query call site onto host readback buffers managed by `pegasus_hle::copyback`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pegasus_game::hooks as game_hooks;
use pegasus_hle::copyback::buffers as cb_buf;
use pegasus_hle::copyback::buffers::ReadbackCase;

use crate::title_mem::{TitleImage, title_tls_block, verify_call_site, verify_function_prologues};

struct ReadbackEnv {
    table: game_hooks::CopyBack,
    img: TitleImage,
}

static READBACK_ENV: OnceLock<ReadbackEnv> = OnceLock::new();
static FIRST_ITEM_LOGGED: AtomicBool = AtomicBool::new(false);

fn env() -> &'static ReadbackEnv {
    READBACK_ENV
        .get()
        .expect("tex_readback::install must run before title threads invoke readback hooks")
}

fn fatal_readback_failure(context: &str, detail: &str) -> ! {
    tracing::error!("tex_readback fatal: {context}: {detail}");
    std::process::abort()
}

fn acquire_texture_readback_ptr(resource: usize, kind: ReadbackCase) -> u64 {
    match cb_buf::texture_buffer(resource, kind) {
        Ok(host_addr) => host_addr as u64,
        Err(reason) => fatal_readback_failure(
            &format!("unable to allocate CPU readback buffer ({kind:?})"),
            reason,
        ),
    }
}

impl ReadbackEnv {
    fn format_bits_per_element(&self, format_id: u8) -> u32 {
        // SAFETY: Title helper takes one format byte and returns bit count.
        unsafe {
            self.img
                .call1(self.table.calls.bits_per_element, u64::from(format_id)) as u32
        }
    }

    /// Reads (or lazily initializes) the calling thread's cached title thread ID
    /// inside its static TLS block.
    fn current_title_thread_id(&self) -> u64 {
        let g = &self.table.globals;
        // SAFETY: Accesses calling thread's verified title TLS block offsets.
        unsafe {
            let tls_block = title_tls_block();
            if TitleImage::read::<u8>(tls_block + g.tls_thread_id_set) != 1 {
                TitleImage::write::<u8>(tls_block + g.tls_thread_id_set, 1);
                let tid = self.img.call0(self.table.calls.thread_id);
                TitleImage::write::<u64>(tls_block + g.tls_thread_id, tid);
            }
            TitleImage::read::<u64>(tls_block + g.tls_thread_id)
        }
    }
}

extern "system" fn hook_rtgt_cpu_view_init(view_ptr: u64, rtgt_ptr: u64, _unused: u64) -> u64 {
    let ctx = env();
    let view = view_ptr as usize;
    let rtgt = rtgt_ptr as usize;
    let tid = ctx.current_title_thread_id();
    if rtgt == 0 || tid == u64::MAX {
        return tid;
    }
    // SAFETY: `view` and `rtgt` are live title render-target view structures.
    unsafe {
        let tex = TitleImage::read::<usize>(rtgt + 0x08);
        TitleImage::write::<u64>(view, rtgt as u64);
        let bpp = ctx.format_bits_per_element(TitleImage::read::<u8>(tex + 0x3F)) >> 3;
        TitleImage::write::<u32>(view + 0x10, bpp);

        let mip_level = (TitleImage::read::<u8>(rtgt + 0x12) >> 1) & 0x0F;
        let width = (u32::from(TitleImage::read::<u16>(tex + 0x38)) >> mip_level).max(1);
        let height = (u32::from(TitleImage::read::<u16>(tex + 0x3A)) >> mip_level).max(1);
        TitleImage::write::<u32>(view + 0x14, width);
        TitleImage::write::<u32>(view + 0x18, height);

        let cpu_addr = acquire_texture_readback_ptr(
            TitleImage::read::<usize>(tex + 0x20),
            ReadbackCase::RegionMap,
        );
        TitleImage::write::<u64>(view + 0x08, cpu_addr);
        cpu_addr
    }
}

extern "system" fn hook_water_query_views_setup(
    query_ptr: u64,
    slots_ptr: u64,
    param_a: f32,
    param_b: f32,
    param_c: f32,
) -> u64 {
    let ctx = env();
    let calls = &ctx.table.calls;
    let g = &ctx.table.globals;
    let query = query_ptr as usize;
    let slots = slots_ptr as usize;

    // SAFETY: Title query/slot structures and sampler-fill routines match retail build ABI.
    unsafe {
        let _ = ctx.img.call0(calls.fill_watersystemheightmap);
        let v0_ready = ctx.img.global_unaligned::<u64>(g.views[0]) != 0;
        let _ = ctx.img.call0(calls.fill_heightmap_bc7);
        let v01_ready = ctx.img.global_unaligned::<u64>(g.views[1]) != 0 && v0_ready;
        let _ = ctx.img.call0(calls.fill_rgba8_256x128);

        TitleImage::write::<u32>(query + 0x0C, 3);
        let mut all_valid = ctx.img.global_unaligned::<u64>(g.views[2]) != 0 && v01_ready;
        let mut idx = 0usize;

        loop {
            if !all_valid || TitleImage::read::<u32>(slots + 0x08 + 16 * idx) == 0 {
                return 0;
            }
            let prev_slot = TitleImage::read::<usize>(slots + 0x68 + 8 * idx);
            let curr_slot = TitleImage::read::<usize>(slots + 0x50 + 8 * idx);
            if curr_slot == 0 || prev_slot == 0 {
                return 0;
            }

            let entry_base = query + 32 * idx;
            let layout_val: u64 = ctx.img.global_unaligned(g.region_map_layout);

            let curr_tex =
                TitleImage::read::<usize>(TitleImage::read::<usize>(curr_slot + 0x10) + 0x08);
            if curr_tex != 0 {
                let dims = (u64::from(TitleImage::read::<u16>(curr_tex + 0x3A)) << 32)
                    | u64::from(TitleImage::read::<u16>(curr_tex + 0x38));
                TitleImage::write::<u64>(entry_base + 0x28, layout_val);
                TitleImage::write::<u64>(entry_base + 0x20, dims);
                let mut cpu_ptr = TitleImage::read::<u64>(curr_slot + 0x18);
                if cpu_ptr == 0 {
                    cpu_ptr = acquire_texture_readback_ptr(
                        TitleImage::read::<usize>(curr_tex + 0x20),
                        ReadbackCase::RegionMap,
                    );
                }
                TitleImage::write::<u64>(entry_base + 0x18, cpu_ptr);
            }

            let prev_tex =
                TitleImage::read::<usize>(TitleImage::read::<usize>(prev_slot + 0x10) + 0x08);
            let prev_ptr = if prev_tex == 0 {
                TitleImage::read::<u64>(entry_base + 0x78)
            } else {
                let dims = (u64::from(TitleImage::read::<u16>(prev_tex + 0x3A)) << 32)
                    | u64::from(TitleImage::read::<u16>(prev_tex + 0x38));
                TitleImage::write::<u64>(entry_base + 0x88, layout_val);
                TitleImage::write::<u64>(entry_base + 0x80, dims);
                let mut cpu_ptr = TitleImage::read::<u64>(prev_slot + 0x18);
                if cpu_ptr == 0 {
                    cpu_ptr = acquire_texture_readback_ptr(
                        TitleImage::read::<usize>(prev_tex + 0x20),
                        ReadbackCase::RegionMap,
                    );
                }
                TitleImage::write::<u64>(entry_base + 0x78, cpu_ptr);
                cpu_ptr
            };

            all_valid = prev_ptr != 0 && TitleImage::read::<u64>(entry_base + 0x18) != 0;
            idx = idx.wrapping_add(1);
            if idx >= TitleImage::read::<u32>(query + 0x0C) as usize {
                break;
            }
        }

        if all_valid {
            TitleImage::write::<f32>(query + 0x04, param_a);
            TitleImage::write::<f32>(query + 0x08, param_b);
            TitleImage::write::<f32>(query, param_c);
            TitleImage::write::<u64>(query + 0xD0, ctx.img.rva(g.query_sampler) as u64);
            let scale: f32 = ctx.img.global_unaligned(g.query_scale);
            TitleImage::write::<f32>(query + 0xD8, scale);
        }
        u64::from(all_valid)
    }
}

extern "system" fn hook_water_uav_target_create_view(
    target_obj: u64,
    format: u64,
    width: u64,
    height: u64,
    cpu_flag: u64,
) -> u64 {
    let ctx = env();
    // SAFETY: Invokes 7-arg `tex_water_uav_target_create_q` then populates CPU readback ptr.
    unsafe {
        type CreateUavTargetFn = extern "system" fn(u64, u64, u64, u64, u64, u64, u64) -> u64;
        let create_fn: CreateUavTargetFn = ctx.img.fn_at(ctx.table.calls.uav_target_create);
        create_fn(target_obj, format, width, height, 0, cpu_flag & 0xFF, 0);

        let obj_addr = target_obj as usize;
        if TitleImage::read::<u64>(obj_addr + 0x10) != 0 {
            return 0;
        }
        if ctx.current_title_thread_id() == u64::MAX {
            return 0;
        }
        let tex = TitleImage::read::<usize>(TitleImage::read::<usize>(obj_addr) + 0x08);
        let cpu_addr = acquire_texture_readback_ptr(
            TitleImage::read::<usize>(tex + 0x20),
            ReadbackCase::WaterTarget,
        );
        TitleImage::write::<u64>(obj_addr + 0x10, cpu_addr);
    }
    0
}

/// Set A readback buffers are already zero-initialized before their first GPU copy.
extern "system" fn hook_water_targets_a_clear_noop() -> u64 {
    0
}

extern "system" fn hook_water_query_item_create(item_ptr: u64, layout_ptr: u64) -> u64 {
    let ctx = env();
    let calls = &ctx.table.calls;
    let item = item_ptr as usize;
    // SAFETY: Initializes query item fields, buffers, square UAV target, and eager readback buffer.
    unsafe {
        TitleImage::write::<u32>(item + 0x38, 0);
        TitleImage::write::<u32>(item + 0x30, 2);
        let _ = ctx.img.call2(calls.query_item_buffer, item_ptr, layout_ptr);
        let _ = ctx
            .img
            .call2(calls.query_item_buffer, item_ptr + 0x18, layout_ptr);

        type CreateSquareFn = extern "system" fn(u64, u64, u64, u64, u64) -> u64;
        let create_sq: CreateSquareFn = ctx.img.fn_at(calls.uav_target_create_square);
        create_sq(item_ptr + 0x278, 0x32, 0x40, 0, 0);

        let tex = TitleImage::read::<usize>(TitleImage::read::<usize>(item + 0x278) + 0x08);
        TitleImage::write::<u64>(item + 0x288, tex as u64);
        acquire_texture_readback_ptr(
            TitleImage::read::<usize>(tex + 0x20),
            ReadbackCase::QueryTarget,
        );
        tex as u64
    }
}

extern "system" fn hook_query_step_cpu_address(_mem: u64, resource_ptr: u64) -> u64 {
    let cpu_addr = acquire_texture_readback_ptr(resource_ptr as usize, ReadbackCase::QueryTarget);
    #[cfg(feature = "diagnostics")]
    pegasus_hle::copyback::check::read_buffer(cpu_addr as usize);
    cpu_addr
}

extern "system" fn hook_copy_from_texture_memory(ctx_ptr: u64, item_ptr: u64) -> u64 {
    let env_ref = env();
    let g = &env_ref.table.globals;
    let calls = &env_ref.table.calls;
    let gfx_ctx = ctx_ptr as usize;
    let item = item_ptr as usize;

    // SAFETY: Accesses live graphics context, command list, and readback item.
    unsafe {
        let dst_addr = TitleImage::read::<u64>(item + 0x50);
        if dst_addr == 0 {
            return 0;
        }
        let mut cmd_list = TitleImage::read::<usize>(gfx_ctx + g.context_list);
        if cmd_list == 0 {
            let _ = env_ref
                .img
                .call1(calls.cmdlist_begin, (gfx_ctx + g.context_begin) as u64);
            cmd_list = TitleImage::read::<usize>(gfx_ctx + g.context_list);
        }
        if cb_buf::item_copy(cmd_list, dst_addr as usize) {
            return 0;
        }
        let copy_bytes = u64::from(TitleImage::read::<u32>(item + 0x24));
        let tex_obj = TitleImage::read::<u64>(item + 0x30);
        let src_gpu = env_ref.img.call1(calls.gpu_address, tex_obj);
        let dst_now = TitleImage::read::<u64>(item + 0x50);
        type CopyMemToMemFn = extern "system" fn(usize, u64, u64, u64, u32) -> u64;
        let copy_mem: CopyMemToMemFn = TitleImage::vtable_fn(cmd_list, 0x1F0);
        copy_mem(cmd_list, dst_now, src_gpu, copy_bytes, 0);
    }
    0
}

extern "system" fn hook_free_readback_copy_dest(item_ptr: u64) -> u64 {
    let env_ref = env();
    let item = item_ptr as usize;
    // SAFETY: Frees host-allocated readback block or forwards to title allocator.
    unsafe {
        let dst_addr = TitleImage::read::<u64>(item + 0x50);
        if dst_addr != 0 {
            if !cb_buf::item_free(dst_addr as usize) {
                crate::title_hooks::native_seams::on_readback_item_released(dst_addr);
                let _ = env_ref.img.call1(env_ref.table.calls.free, dst_addr);
            }
            TitleImage::write::<u64>(item + 0x50, 0);
        }
    }
    0
}

/// Reports whether a texture resource is written by the GPU and must read back
/// through a host readback block.
pub(crate) fn is_gpu_written(resource: usize) -> bool {
    cb_buf::card_written(resource)
}

/// Allocates a linear host readback block for a readback item targeting a
/// GPU-written texture, wiring `+0x50`, `+0x18`, and `+0x24`.
///
/// # Safety
/// `item` must be a live `rage_tex_readback_item` and `layout` its newly built layout object.
pub(crate) unsafe fn allocate_item_block(item: usize, resource: usize, layout_obj: usize) -> u64 {
    if layout_obj == 0 {
        fatal_readback_failure(
            "cannot allocate readback item block",
            "title returned null plain layout object",
        );
    }
    // SAFETY: Caller guarantees live item and layout object with standard XG vtable.
    unsafe {
        type PlainSizeFn = extern "system" fn(usize) -> u64;
        type TexelOffsetFn = extern "system" fn(usize, u32, u32, u32, u32) -> u64;
        let query_size: PlainSizeFn = TitleImage::vtable_fn(layout_obj, 56);
        let query_offset: TexelOffsetFn = TitleImage::vtable_fn(layout_obj, 16);

        let item_pitch = TitleImage::read::<u32>(item + 0x58);
        let layout_bytes = query_size(layout_obj) & 0xFFFF_FFFF;
        let row1_offset = query_offset(layout_obj, 0, 1, 0, 0);
        if row1_offset != u64::from(item_pitch) {
            static PITCH_WARNED: AtomicBool = AtomicBool::new(false);
            if !PITCH_WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    row1_offset,
                    item_pitch,
                    "tex_readback: layout row stride differs from item pitch"
                );
            }
        }

        let mip_level = TitleImage::read::<u32>(item + 0x40);
        let array_slice = TitleImage::read::<u32>(item + 0x44);
        let existing_bytes = u64::from(TitleImage::read::<u32>(item + 0x24));
        let alloc_bytes = layout_bytes.max(existing_bytes) as u32;

        let block_ptr =
            match cb_buf::item_block(resource, mip_level, array_slice, item_pitch, alloc_bytes) {
                Ok(ptr) => ptr as u64,
                Err(reason) => {
                    fatal_readback_failure("cannot allocate readback item block", reason)
                }
            };
        TitleImage::write::<u64>(item + 0x50, block_ptr);
        TitleImage::write::<u64>(item + 0x18, block_ptr);
        TitleImage::write::<u32>(item + 0x24, layout_bytes as u32);

        if !FIRST_ITEM_LOGGED.swap(true, Ordering::Relaxed) {
            tracing::debug!(
                width = TitleImage::read::<u16>(item + 0x08),
                height = TitleImage::read::<u16>(item + 0x0A),
                format = format_args!("{:#x}", TitleImage::read::<u8>(item + 0x0F)),
                mip_level,
                item_pitch,
                layout_bytes,
                "tex_readback: allocated first host readback block for GPU-written texture"
            );
        }
        layout_bytes
    }
}

#[cfg(feature = "diagnostics")]
mod diag_probes {
    use pegasus_hle::copyback::check as cb_check;

    use super::*;
    use crate::title_mem::TrampolineSlot;

    static REGION_SAMPLE_ORIG: TrampolineSlot = TrampolineSlot::empty();
    static SET_B_SAMPLE_ORIG: TrampolineSlot = TrampolineSlot::empty();
    static SET_A_SAMPLE_ORIG: TrampolineSlot = TrampolineSlot::empty();

    extern "system" fn probe_region_sample(query: u64, out: u64, xy: u64, extra: u64) -> u64 {
        cb_check::read_views(query as usize);
        // SAFETY: Trampoline matches 4-arg title signature.
        let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { REGION_SAMPLE_ORIG.load_fn() };
        orig(query, out, xy, extra)
    }

    extern "system" fn probe_set_b_sample(kind: u64, cells: u64, count: u64, out: u64) -> u64 {
        let ctx = env();
        let cfg = &ctx.table.set_b;
        // SAFETY: Reads ring slot and water set B record pointers from mapped image.
        unsafe {
            let slot_idx = (ctx.img.global_unaligned::<u32>(cfg.slot) as usize + 1) % 3;
            let (base_rva, slot_stride, rec_count) = cfg.kinds[(kind as u32).min(2) as usize];
            for r in 0..rec_count {
                let rec_addr = ctx.img.rva(base_rva) + slot_idx * slot_stride + r * cfg.record;
                let cpu_ptrs = cfg
                    .pointers
                    .map(|off| TitleImage::read::<usize>(rec_addr + off));
                let is_written = TitleImage::read::<u32>(rec_addr + cfg.written) == 1;
                cb_check::read_water(cb_check::WaterSlot::B, &cpu_ptrs, Some(is_written));
            }
        }
        // SAFETY: Trampoline matches 4-arg title signature.
        let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { SET_B_SAMPLE_ORIG.load_fn() };
        orig(kind, cells, count, out)
    }

    extern "system" fn probe_set_a_sample(entry_raw: u64, xy: u64, arg_a: u64, arg_b: u64) -> u64 {
        let ptr_offsets = env().table.set_a_pointers;
        if entry_raw != 0 {
            let mut cpu_ptrs = [0usize; 8];
            let count = ptr_offsets.len().min(8);
            for (dst, &off) in cpu_ptrs[..count].iter_mut().zip(ptr_offsets.iter()) {
                // SAFETY: `entry_raw` is a live query entry passed by the title.
                *dst = unsafe { TitleImage::read::<usize>(entry_raw as usize + off) };
            }
            cb_check::read_water(cb_check::WaterSlot::A, &cpu_ptrs[..count], None);
        }
        // SAFETY: Trampoline matches 4-arg title signature.
        let orig: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { SET_A_SAMPLE_ORIG.load_fn() };
        orig(entry_raw, xy, arg_a, arg_b)
    }

    pub(super) fn install_probes(img: TitleImage, cfg: &game_hooks::CopyBack) {
        let detours: [(&str, &game_hooks::Function, usize, &TrampolineSlot); 3] = [
            (
                "tex_water_region_map_sample_q",
                &cfg.region_sample,
                probe_region_sample as *const () as usize,
                &REGION_SAMPLE_ORIG,
            ),
            (
                "tex_water_set_b_sample_cpu",
                &cfg.set_b_sample,
                probe_set_b_sample as *const () as usize,
                &SET_B_SAMPLE_ORIG,
            ),
            (
                "tex_water_query_sample_set_a_q",
                &cfg.set_a_sample,
                probe_set_a_sample as *const () as usize,
                &SET_A_SAMPLE_ORIG,
            ),
        ];
        for (label, func, hook_fn, slot) in detours {
            // SAFETY: Image mapped and idle prior to title startup.
            let res = unsafe { img.install_detour(func, hook_fn, slot) };
            let at = func.rva;
            if let Err(err) = res {
                tracing::debug!("tex_readback diag: skipped {label} at title+{at:#x}: {err}");
            } else {
                tracing::debug!("tex_readback diag: detoured {label} at title+{at:#x}");
            }
        }
    }
}

/// Validates and installs all GPU-to-CPU readback replacements and call-site hooks
/// before title execution begins.
pub fn install_bridge(build_hash: &str, img: TitleImage) -> Result<(), String> {
    let Some(table) = game_hooks::hooks(build_hash).and_then(|h| h.copy_back) else {
        return Err("tex_readback hook table unavailable for this build".into());
    };
    let hooks: [(&str, &game_hooks::Function, usize); 7] = [
        (
            "tex_water_query_item_create",
            &table.query_item_create,
            hook_water_query_item_create as *const () as usize,
        ),
        (
            "tex_rtgt_cpu_view_init_q",
            &table.view_init,
            hook_rtgt_cpu_view_init as *const () as usize,
        ),
        (
            "tex_water_query_cpu_views_setup_q",
            &table.views_setup,
            hook_water_query_views_setup as *const () as usize,
        ),
        (
            "tex_water_uav_target_create_cpu_view_q",
            &table.target_create,
            hook_water_uav_target_create_view as *const () as usize,
        ),
        (
            "tex_water_targets_a_clear_cpu_q",
            &table.targets_a_clear,
            hook_water_targets_a_clear_noop as *const () as usize,
        ),
        (
            "gctx_copy_from_texture_memory_q",
            &table.copy_from_texture,
            hook_copy_from_texture_memory as *const () as usize,
        ),
        (
            "tex_readback_item_free_copy_dest_q",
            &table.free_copy_dest,
            hook_free_readback_copy_dest as *const () as usize,
        ),
    ];

    // SAFETY: Image is mapped and idle before title threads spawn.
    if let Err((label, rva)) = unsafe { verify_function_prologues(img, &hooks) } {
        return Err(format!(
            "tex_readback prologue mismatch for {label} at title+{rva:#x}"
        ));
    }
    let query_call = table.query_read;
    // SAFETY: Image is mapped and readable at `query_call.rva`.
    if !unsafe { verify_call_site(img, &query_call) } {
        return Err(format!(
            "tex_readback call-site mismatch at title+{:#x}",
            query_call.rva
        ));
    }

    let _ = READBACK_ENV.set(ReadbackEnv { table, img });

    // SAFETY: Call site verified above; signature matches `tex_cpu_address_of_q`.
    if let Err(err) = unsafe {
        img.install_call_site(
            &query_call,
            hook_query_step_cpu_address as *const () as usize,
        )
    } {
        let at = query_call.rva;
        panic!("tex_readback call-site patch failed at title+{at:#x}: {err}");
    }
    tracing::debug!(
        "tex_readback: retargeted water query readback call at title+{:#x}",
        query_call.rva
    );

    for (label, func, target_fn) in hooks {
        // SAFETY: Prologues verified above; no title threads running.
        if let Err(err) = unsafe { img.install_replace(func, target_fn) } {
            let at = func.rva;
            panic!("tex_readback replace failed for {label} at title+{at:#x}: {err}");
        }
        tracing::debug!("tex_readback: replaced {label} at title+{:#x}", func.rva);
    }

    #[cfg(feature = "diagnostics")]
    diag_probes::install_probes(img, &table);

    Ok(())
}
