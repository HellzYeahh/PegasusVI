//! Mip-streaming residency update, commit, drop, release, readiness, swap-in,
//! and slot memory-free replacements.

use std::sync::atomic::Ordering;

use pegasus_hle::mips::{self as hle_mips, RangeKind as MipRangeKind};

use super::{
    MipJobEntry, MipRuntime, MipSlot, WarningKind, abort_untranscribed, allocate_mip_handle,
    allocate_whole_handle_counted, is_small_range, read_tex_memory, release_in_place_handle,
    release_whole_handle, runtime, set_in_place_levels, warn_once, write_tex_memory,
};
use crate::title_mem::TitleImage;

/// Iterates active entries in a circular mip-job ring (`read_idx..write_idx mod cap`).
unsafe fn visit_job_ring(job: usize, mut on_entry: impl FnMut(MipJobEntry)) {
    // SAFETY: Caller holds `g_tex_mip_lock` on a live mip-residency job.
    unsafe {
        let mut cursor = TitleImage::read::<u32>(job + 0x68);
        let stop_idx = TitleImage::read::<u32>(job + 0x6C);
        if stop_idx == cursor {
            return;
        }
        let ring = TitleImage::read::<usize>(job + 0x60);
        let ring_cap = TitleImage::read::<u32>(ring + 0x10);
        let entries_base = TitleImage::read::<usize>(ring);
        loop {
            on_entry(MipJobEntry(entries_base + 16 * (cursor as usize)));
            cursor = cursor.wrapping_add(1);
            if cursor == ring_cap {
                cursor = 0;
            }
            if cursor == stop_idx {
                break;
            }
        }
    }
}

fn create_fresh_whole_texture(
    rt: &MipRuntime,
    ti_ptr: usize,
    first_entry: u32,
    rounded_bytes: u32,
    view_bytes: u32,
    small_counter: &mut i32,
) -> u64 {
    let mip_class = rt.class_of(ti_ptr);
    let hash = rt.texinfo_name_hash(ti_ptr);
    let handle = allocate_whole_handle_counted(
        rt,
        ti_ptr,
        mip_class,
        first_entry,
        rounded_bytes,
        hash,
        small_counter,
    );
    let effective_view = if view_bytes != 0 {
        view_bytes
    } else {
        rounded_bytes
    };
    rt.create_placed_texture(hash, mip_class, handle, u64::from(effective_view))
}

fn attach_slot_texture(rt: &MipRuntime, slot: MipSlot, fresh_tex: u64) {
    let existing = slot.texture();
    if existing != 0 {
        rt.take_texture_storage(existing, fresh_tex);
    } else {
        slot.set_texture(fresh_tex);
        slot.set_resident_levels(0);
    }
}

fn release_in_place_texture(tex: u64) {
    let handle = read_tex_memory(tex);
    if handle != 0 {
        release_in_place_handle(handle);
        write_tex_memory(tex, 0);
    }
}

fn commit_job_levels(rt: &MipRuntime, ti_ptr: usize, entry: MipJobEntry) {
    let slot = rt.slot_of(ti_ptr);
    let cur_lvls = entry.current_levels();
    let wanted = entry.target_levels();
    if cur_lvls == 0 && wanted == 0 {
        slot.set_texture(entry.mem_handle());
        slot.set_resident_levels(0);
        return;
    }

    let mip_class = rt.class_of(ti_ptr);
    let reload_cap = mip_class.whole_reload_cap();
    if reload_cap >= wanted {
        let entry_mem = entry.mem_handle();
        let handle = if entry_mem == 0 {
            read_tex_memory(slot.texture())
        } else if cur_lvls != 0 {
            entry_mem
        } else {
            let fresh_handle = read_tex_memory(entry_mem);
            attach_slot_texture(rt, slot, entry_mem);
            fresh_handle
        };
        let first_entry = mip_class.first_entry_for(entry.target_levels());
        let byte_len = u32::from(mip_class.entry_pages_4k(first_entry)) << 12;
        rt.read_or_skip(
            handle,
            hle_mips::wants_reads(handle),
            ti_ptr,
            first_entry,
            0,
            0,
            byte_len,
        );
        hle_mips::issued(handle);
        return;
    }

    let (handle, resident_base) = if cur_lvls == 0 {
        attach_slot_texture(rt, slot, entry.mem_handle());
        (read_tex_memory(slot.texture()), 0)
    } else if reload_cap < cur_lvls {
        let existing_handle = read_tex_memory(slot.texture());
        set_in_place_levels(existing_handle, mip_class.first_entry_for(wanted));
        (existing_handle, cur_lvls)
    } else {
        (entry.mem_handle(), 0)
    };

    let needs_read = hle_mips::wants_reads(handle);
    let next_entry = mip_class.first_entry_for(resident_base + 1);
    let start_4k = if resident_base == 0 {
        0
    } else {
        mip_class.entry_offset_4k(next_entry)
    };
    let slice_cnt = mip_class.slice_count();
    if slice_cnt != 0 {
        let dst_off = u32::from(mip_class.entry_offset_4k(next_entry)) << 12;
        let last_entry = mip_class.first_entry_for(wanted);
        let span_4k = mip_class
            .entry_pages_4k(last_entry)
            .wrapping_add(mip_class.entry_offset_4k(last_entry))
            .wrapping_sub(start_4k);
        let span_bytes = u32::from(span_4k) << 12;
        if slice_cnt == 1 {
            rt.read_or_skip(
                handle, needs_read, ti_ptr, next_entry, 0, dst_off, span_bytes,
            );
            hle_mips::issued(handle);
            return;
        }
    }

    if (resident_base as u8) < (wanted as u8) {
        let mut level_k = resident_base;
        loop {
            level_k += 1;
            let entry_idx = mip_class.first_entry_for(level_k);
            // SAFETY: Reads texinfo class key and invokes `tex_mip_class_level_bytes`.
            let lvl_bytes = unsafe {
                let key = u64::from(TitleImage::read::<u32>(ti_ptr));
                rt.img
                    .call2(rt.spec.calls.level_bytes, key, u64::from(entry_idx))
                    as u32
            };
            if slice_cnt != 0 {
                let slice_bytes = lvl_bytes & 0x0FFF_0000;
                let mut src_extra = 0u32;
                let base_4k = u32::from(mip_class.entry_offset_4k(entry_idx));
                let stride_4k = u32::from(mip_class.slice_stride_4k());
                for slice_idx in 0..u32::from(slice_cnt) {
                    let dst_off = base_4k.wrapping_add(slice_idx.wrapping_mul(stride_4k)) << 12;
                    rt.read_or_skip(
                        handle,
                        needs_read,
                        ti_ptr,
                        entry_idx,
                        src_extra,
                        dst_off,
                        slice_bytes,
                    );
                    src_extra = src_extra.wrapping_add(slice_bytes);
                }
            }
            if level_k == wanted {
                break;
            }
        }
    }
    hle_mips::issued(handle);
}

fn drop_job_levels(rt: &MipRuntime, ti_ptr: usize, entry: MipJobEntry, small_counter: &mut i32) {
    let slot = rt.slot_of(ti_ptr);
    let cur_lvls = entry.current_levels();
    let wanted = entry.target_levels();
    if cur_lvls == 0 && wanted == 0 {
        if slot.state_dword() == 0 && slot.texture() != 0 {
            rt.release_texture_ref(slot.texture());
            slot.clear_texture();
            slot.set_resident_levels(0);
        }
        return;
    }

    let mip_class = rt.class_of(ti_ptr);
    let reload_cap = mip_class.whole_reload_cap();
    let retain_shell = if reload_cap >= cur_lvls {
        if wanted != 0 {
            abort_untranscribed(0x1_443C_4F4E, "whole set dropped to non-zero level count");
        }
        let raw_bytes =
            u32::from(mip_class.entry_pages_4k(mip_class.first_entry_for(cur_lvls))) << 12;
        let rounded = rt.round_alloc_size(raw_bytes);
        let tex = slot.texture();
        if let Some(counted) = release_whole_handle(read_tex_memory(tex), rounded) {
            *small_counter = small_counter.wrapping_sub(counted as i32);
        }
        write_tex_memory(tex, 0);
        entry.mem_handle() != 0 || slot.state_dword() != 0
    } else if wanted == 0 {
        let state_val = slot.state_dword();
        let entry_mem = entry.mem_handle();
        release_in_place_texture(slot.texture());
        entry_mem != 0 || state_val != 0
    } else {
        let handle = read_tex_memory(slot.texture());
        set_in_place_levels(handle, mip_class.first_entry_for(wanted));
        hle_mips::issued(handle);
        if u32::from(slot.resident_levels()) > wanted {
            slot.set_resident_levels(wanted);
        }
        return;
    };

    if retain_shell {
        rt.take_texture_storage(slot.texture(), 0);
        rt.set_texture_min_mip(slot.texture(), 0);
    } else {
        rt.release_texture_ref(slot.texture());
        slot.clear_texture();
    }
    slot.set_resident_levels(0);
}

pub(super) extern "system" fn hook_residency_update(job_raw: u64) -> u64 {
    let rt = runtime();
    let job = job_raw as usize;
    let mut small_counter = 0i32;

    hle_mips::begin_residency_job();

    // SAFETY: Runs under `g_tex_mip_lock` over a live title mip-residency job.
    unsafe {
        visit_job_ring(job, |entry| {
            let word = entry.header_word();
            if (word & 7) as u8 > (word >> 61) as u8 {
                let ti_ptr = entry.texinfo();
                let target = word >> 61;
                if target == 0 || u64::from(rt.class_of(ti_ptr).whole_reload_cap()) < target {
                    drop_job_levels(rt, ti_ptr, entry, &mut small_counter);
                }
            }
        });

        let pages_out = TitleImage::read::<i32>(job + 0x7C);
        if pages_out < 0 {
            rt.release_pool_bytes(pages_out.wrapping_mul(-65_536) as i64 as u64);
        }

        visit_job_ring(job, |entry| {
            let ti_ptr = entry.texinfo();
            let mip_class = rt.class_of(ti_ptr);
            let cur_lvls = entry.current_levels();
            let wanted = entry.target_levels();
            let reload_cap = mip_class.whole_reload_cap();

            if cur_lvls >= wanted {
                if wanted >= 1 && reload_cap >= wanted {
                    let first_entry = mip_class.first_entry_for(wanted);
                    let raw_bytes = u32::from(mip_class.entry_pages_4k(first_entry)) << 12;
                    let rounded = rt.round_alloc_size(raw_bytes);
                    let handle = allocate_whole_handle_counted(
                        rt,
                        ti_ptr,
                        mip_class,
                        first_entry,
                        rounded,
                        rt.texinfo_name_hash(ti_ptr),
                        &mut small_counter,
                    );
                    entry.set_mem_handle(handle);
                    rt.read_or_skip(
                        handle,
                        hle_mips::wants_reads(handle),
                        ti_ptr,
                        first_entry,
                        0,
                        0,
                        raw_bytes,
                    );
                    hle_mips::issued(handle);
                    rt.slot_of(ti_ptr)
                        .set_requested_levels(entry.target_levels());
                }
                return;
            }

            if cur_lvls == 0 {
                let new_tex = if reload_cap >= wanted {
                    let first_entry = mip_class.first_entry_for(wanted);
                    let raw_bytes = u32::from(mip_class.entry_pages_4k(first_entry)) << 12;
                    let rounded = rt.round_alloc_size(raw_bytes);
                    create_fresh_whole_texture(
                        rt,
                        ti_ptr,
                        first_entry,
                        rounded,
                        mip_class.full_bytes(),
                        &mut small_counter,
                    )
                } else {
                    let hash = rt.texinfo_name_hash(ti_ptr);
                    let handle = allocate_mip_handle(
                        rt,
                        MipRangeKind::InPlace,
                        ti_ptr,
                        mip_class,
                        mip_class.first_entry_for(wanted),
                        mip_class.full_bytes(),
                        hash,
                    );
                    let view_span = u64::from(
                        mip_class
                            .full_bytes()
                            .wrapping_sub(u32::from(mip_class.in_place_base_off())),
                    );
                    rt.create_placed_texture(hash, mip_class, handle, view_span)
                };
                if new_tex == 0 {
                    abort_untranscribed(0x1_4012_3060, "tex_create returned null for mip slot");
                }
                entry.set_mem_handle(new_tex);
            } else if reload_cap >= wanted {
                let first_entry = mip_class.first_entry_for(wanted);
                let raw_bytes = u32::from(mip_class.entry_pages_4k(first_entry)) << 12;
                let rounded = rt.round_alloc_size(raw_bytes);
                let handle = allocate_whole_handle_counted(
                    rt,
                    ti_ptr,
                    mip_class,
                    first_entry,
                    rounded,
                    rt.texinfo_name_hash(ti_ptr),
                    &mut small_counter,
                );
                entry.set_mem_handle(handle);
            } else if reload_cap >= cur_lvls {
                let hash = rt.texinfo_name_hash(ti_ptr);
                let handle = allocate_mip_handle(
                    rt,
                    MipRangeKind::InPlace,
                    ti_ptr,
                    mip_class,
                    mip_class.first_entry_for(wanted),
                    mip_class.full_bytes(),
                    hash,
                );
                entry.set_mem_handle(handle);
            }
            commit_job_levels(rt, entry.texinfo(), entry);
        });

        let pages_in = TitleImage::read::<i32>(job + 0x78);
        let delta_release =
            i64::from(pages_in.wrapping_shl(16)).wrapping_sub(i64::from(small_counter)) as u64;
        rt.release_pool_bytes(delta_release);

        TitleImage::write::<u64>(job + 0x58, u64::MAX);
        let pending_head = rt.img.rva(rt.spec.globals.jobs_pending);
        let head_job = TitleImage::read::<usize>(pending_head);
        TitleImage::write::<usize>(pending_head, TitleImage::read::<usize>(head_job));
        TitleImage::write::<usize>(job, 0);

        let reading_head = rt.img.rva(rt.spec.globals.jobs_reading);
        let reading_tail = rt.img.rva(rt.spec.globals.jobs_reading_tail);
        let link_slot = if TitleImage::read::<usize>(reading_head) != 0 {
            TitleImage::read::<usize>(reading_tail)
        } else {
            reading_head
        };
        TitleImage::write::<usize>(link_slot, job);
        TitleImage::write::<usize>(reading_tail, job);

        let issued_seq = rt.img.call0(rt.spec.calls.issued_seq);
        hle_mips::finish_residency_job(job + 0x58, issued_seq);
        issued_seq
    }
}

pub(super) extern "system" fn hook_release_levels(texinfo_raw: u64, entry_raw: u64) -> u64 {
    let rt = runtime();
    let ti_ptr = texinfo_raw as usize;
    let entry = MipJobEntry(entry_raw as usize);
    let cur_lvls = entry.current_levels();
    if cur_lvls == 0 {
        return 0;
    }
    let wanted = entry.target_levels();
    let slot = rt.slot_of(ti_ptr);
    let mip_class = rt.class_of(ti_ptr);
    let reload_cap = mip_class.whole_reload_cap();

    if reload_cap >= cur_lvls {
        slot.set_requested_levels(wanted);
        slot.pending_loads().fetch_sub(1, Ordering::SeqCst);
        if slot.pending_loads().load(Ordering::SeqCst) == 0 {
            slot.set_resident_levels(entry.target_levels());
            let first = slot.visible_first_mip(mip_class);
            if mip_class.defers_view_update() {
                rt.set_texture_min_mip(slot.texture(), first);
            } else {
                rt.set_slot_min_mip(ti_ptr, first);
            }
        }
        let raw_bytes =
            u32::from(mip_class.entry_pages_4k(mip_class.first_entry_for(entry.current_levels())))
                << 12;
        let rounded = rt.round_alloc_size(raw_bytes);
        let to_release = release_whole_handle(entry.mem_handle(), rounded)
            .or_else(|| (!is_small_range(rounded)).then_some(rounded));
        if let Some(bytes) = to_release
            && bytes != 0
        {
            rt.release_pool_bytes(u64::from(bytes));
        }
    } else if reload_cap >= wanted {
        slot.set_requested_levels(wanted);
        slot.pending_loads().fetch_sub(1, Ordering::SeqCst);
        if slot.pending_loads().load(Ordering::SeqCst) == 0 {
            slot.set_resident_levels(entry.target_levels());
            rt.set_slot_min_mip(ti_ptr, slot.visible_first_mip(mip_class));
        }
        let cur_entry = mip_class.first_entry_for(entry.current_levels());
        let span_4k = u32::from(mip_class.entry_offset_4k(cur_entry))
            + u32::from(mip_class.entry_pages_4k(cur_entry));
        let release_bytes = (span_4k << 12).wrapping_add(0xFFFF) & 0x3FFF_0000;
        release_in_place_handle(entry.mem_handle());
        rt.release_pool_bytes(u64::from(release_bytes));
    }
    0
}

pub(super) extern "system" fn hook_release_ready(class_key: u64, levels: u64, old_mem: u64) -> u64 {
    let cur_lvls = (levels & 7) as u32;
    if cur_lvls == 0 {
        return 1;
    }
    let mip_class = runtime().class_for_key(class_key as u32);
    let reload_cap = mip_class.whole_reload_cap();
    if reload_cap < cur_lvls && u64::from(reload_cap) < (levels >> 61) {
        return 1;
    }
    if !hle_mips::is_handle(old_mem) {
        warn_once(WarningKind::InvalidHandle, || {
            format!("release_ready checked non-handle {old_mem:#x}")
        });
        return 1;
    }
    u64::from(!hle_mips::reads_pending(old_mem))
}

pub(super) extern "system" fn hook_drop_ready(texinfo_raw: u64, levels: u64) -> u64 {
    let rt = runtime();
    let ti_ptr = texinfo_raw as usize;
    let cur_lvls = (levels & 7) as u32;
    let wanted = (levels >> 61) as u32;
    if cur_lvls == 0 && wanted == 0 {
        return 1;
    }
    let mip_class = rt.class_of(ti_ptr);
    if mip_class.whole_reload_cap() < cur_lvls {
        if mip_class.slice_count() == 0 {
            return 1;
        }
    } else if wanted != 0 {
        return 1;
    }
    let handle = read_tex_memory(rt.slot_of(ti_ptr).texture());
    if !hle_mips::is_handle(handle) {
        warn_once(WarningKind::InvalidHandle, || {
            format!("drop_ready checked non-handle {handle:#x}")
        });
        return 1;
    }
    u64::from(!hle_mips::reads_pending(handle))
}

pub(super) extern "system" fn hook_swap_in(texinfo_raw: u64, entry_raw: u64) -> u64 {
    let rt = runtime();
    let ti_ptr = texinfo_raw as usize;
    let entry = MipJobEntry(entry_raw as usize);
    #[cfg(feature = "diagnostics")]
    let target_lvls = entry.target_levels();

    let slot = rt.slot_of(ti_ptr);
    let tex = slot.texture();
    if tex != 0 {
        let cur_lvls = entry.current_levels();
        let wanted = entry.target_levels();
        let mip_class = rt.class_of(ti_ptr);
        let reload_cap = mip_class.whole_reload_cap();

        if cur_lvls != 0 && (reload_cap >= cur_lvls || reload_cap >= wanted) {
            let prev_handle = read_tex_memory(tex);
            let kib_count = if reload_cap >= cur_lvls {
                let byte_span = if reload_cap >= wanted {
                    u32::from(mip_class.entry_pages_4k(mip_class.first_entry_for(wanted))) << 12
                } else {
                    mip_class
                        .full_bytes()
                        .wrapping_sub(u32::from(mip_class.in_place_base_off()))
                };
                byte_span / 1024
            } else {
                4 * u32::from(mip_class.entry_pages_4k(mip_class.first_entry_for(wanted)))
            };
            write_tex_memory(tex, entry.mem_handle());
            // SAFETY: Updates texture header stride (`+0x0C`) and count (`+0x08`).
            unsafe {
                let tex_addr = tex as usize;
                let cur_stride = TitleImage::read::<u16>(tex_addr + 0x0C);
                TitleImage::write::<u16>(tex_addr + 0x0C, (cur_stride & 0xF000) | 0x0400);
                TitleImage::write::<u32>(tex_addr + 0x08, kib_count);
            }
            entry.set_mem_handle(prev_handle);
            slot.pending_loads().fetch_add(1, Ordering::SeqCst);
        } else {
            if slot.pending_loads().load(Ordering::SeqCst) == 0 {
                slot.set_resident_levels(entry.target_levels());
            }
            entry.set_mem_handle(0);
            slot.set_requested_levels(entry.target_levels());
        }

        if !mip_class.defers_view_update() || entry.mem_handle() == 0 {
            rt.set_texture_min_mip(slot.texture(), slot.visible_first_mip(mip_class));
        }
    }

    #[cfg(feature = "diagnostics")]
    if ti_ptr != 0 {
        pegasus_hle::texevents::mips::swapped(ti_ptr, target_lvls as u8);
    }
    0
}

pub(super) extern "system" fn hook_slot_free_memory(texinfo_raw: u64, slot_tex_ptr: u64) -> u64 {
    let rt = runtime();
    let ti_ptr = texinfo_raw as usize;
    // SAFETY: Caller passes pointer to the slot's texture field.
    let tex = unsafe { TitleImage::read::<u64>(slot_tex_ptr as usize) };
    if read_tex_memory(tex) != 0 {
        let mip_class = rt.class_of(ti_ptr);
        // SAFETY: Reads slot index (`texinfo+6`).
        let slot_idx = unsafe { TitleImage::read::<u16>(ti_ptr + 6) };
        let slot = rt.slot_of(ti_ptr);
        let requested = u32::from(slot.requested_levels());
        let is_in_place = if requested != 0 {
            mip_class.whole_reload_cap() < requested
        } else {
            mip_class.whole_reload_cap() == 0
        };
        if is_in_place {
            release_in_place_texture(tex);
        } else {
            // SAFETY: Calls `tex_mip_slot_requested_bytes_q(class_key, slot_idx)`.
            let req_bytes = unsafe {
                let key = u64::from(TitleImage::read::<u32>(ti_ptr));
                rt.img
                    .call2(rt.spec.calls.requested_bytes, key, u64::from(slot_idx))
                    as u32
            };
            let rounded = rt.round_alloc_size(req_bytes);
            let owner_tex = slot.texture();
            let to_release = release_whole_handle(read_tex_memory(owner_tex), rounded)
                .or_else(|| (!is_small_range(rounded)).then_some(rounded));
            write_tex_memory(owner_tex, 0);
            if let Some(bytes) = to_release
                && bytes != 0
            {
                rt.release_pool_bytes(u64::from(bytes));
            }
        }
    }
    // SAFETY: Clears slot texture field and pushes slot back onto title free list.
    unsafe {
        TitleImage::write::<u64>(slot_tex_ptr as usize, 0);
        let _ = rt.img.call1(rt.spec.calls.push_free, texinfo_raw);
    }
    tex
}
