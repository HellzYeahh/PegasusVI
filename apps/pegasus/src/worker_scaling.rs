//! PegasusVI parallel subrender recording worker expansion (`5 -> 6..8` workers).
//!
//! Expands the title's compiled-in five command-recording worker threads up to
//! eight (`PEGASUS_SUBRENDER_WORKERS=5..8`; defaults to max supported unless
//! `PEGASUS_ASYNC_COMPUTE=1` retains the stock 5-worker + async-compute layout):
//! 1. Relocates static per-worker / per-slot arrays near the image via
//!    `pegasus_loader::move_data` with extra trailing capacity.
//! 2. Installs setter replay thunks, object-size growth patches (particle manager,
//!    async queue, render-phase objects), and constructor/viewport detours.
//! 3. Patches thread index assignment, waiter tag decoding, rank bounds, context
//!    slot bitmasks, and overflow tracking/shadow-view trampolines.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock, RwLock};

use pegasus_game::subrender::{Act, By, Fill, Site, Subrender, Table};

use crate::title_mem::{
    TitleImage, TrampolineSlot, rel32_call_target, unpoison_read, unpoison_write,
};

const STOCK_WORKERS: usize = 5;
const LEGACY_MAX_SLOT_MASK_WORKERS: usize = 8;
const WIDE_MAX_WORKERS: usize = 12;
const OVERFLOW_CELL_SLOTS: usize = (WIDE_MAX_WORKERS - STOCK_WORKERS) * 2;
/// Native hardware tracker slot mask (`0x1475e7eb8`, 12 slots `0..11` shared across 473 sites).
const NATIVE_TRACKER_MASK: u32 = 0x0FFF;

struct WorkerTopology {
    spec: &'static Subrender,
    img: TitleImage,
    relocated_bases: Vec<usize>,
    extra_indices: &'static [u8],
}

static TOPOLOGY: OnceLock<WorkerTopology> = OnceLock::new();
static ACTIVE_WORKER_COUNT: AtomicUsize = AtomicUsize::new(STOCK_WORKERS);

/// Returns the active subrender command-recording worker count (`5` stock or `6..=12` expanded).
#[allow(dead_code)]
#[must_use]
pub(crate) fn active_worker_count() -> usize {
    ACTIVE_WORKER_COUNT.load(Ordering::Acquire)
}

#[inline]
fn extra_slot_offset(indexing: By, extra_ord: usize, tls_idx: u8) -> usize {
    match indexing {
        By::Slot => usize::from(tls_idx) + 1,
        By::Worker => usize::from(tls_idx),
        By::Thread | By::Rank => STOCK_WORKERS + extra_ord,
    }
}

#[inline]
fn array_element_counts(indexing: By, peak_idx: u8) -> (usize, usize) {
    match indexing {
        By::Slot => (STOCK_WORKERS + 1, usize::from(peak_idx) + 2),
        By::Worker => (STOCK_WORKERS, usize::from(peak_idx) + 1),
        By::Thread | By::Rank => (STOCK_WORKERS, 16),
    }
}

#[inline]
fn compute_relocated_bytes(table: &Table, peak_idx: u8) -> usize {
    let (stock_n, expanded_n) = array_element_counts(table.by, peak_idx);
    table.len - stock_n * table.stride + expanded_n * table.stride
}

impl WorkerTopology {
    fn for_each_extra_slot(&self, table_idx: usize, mut visitor: impl FnMut(usize, usize)) {
        let tbl = &self.spec.tables[table_idx];
        let (stock_n, _) = array_element_counts(tbl.by, 0);
        for &row_off in tbl.rows {
            let row_base = self.relocated_bases[table_idx] + row_off;
            let stock_tail = row_base + (stock_n - 1) * tbl.stride;
            for (ord, &tls_idx) in self.extra_indices.iter().enumerate() {
                let extra_addr = row_base + extra_slot_offset(tbl.by, ord, tls_idx) * tbl.stride;
                visitor(extra_addr, stock_tail);
            }
        }
    }
}

/// Overflow storage for texture state-record queue slots `5..12` (two pointers per slot).
static OVERFLOW_TRACK_CELLS: RwLock<
    Option<HashMap<usize, &'static [AtomicU64; OVERFLOW_CELL_SLOTS]>>,
> = RwLock::new(None);

extern "C" fn resolve_overflow_track_cell(
    record_addr: usize,
    slot: usize,
    field_kind: usize,
) -> *const AtomicU64 {
    let cell_idx = ((slot - STOCK_WORKERS) * 2 + field_kind).min(OVERFLOW_CELL_SLOTS - 1);
    if let Some(cells) = unpoison_read(&OVERFLOW_TRACK_CELLS)
        .as_ref()
        .and_then(|map| map.get(&record_addr).copied())
    {
        return &cells[cell_idx];
    }
    let mut guard = unpoison_write(&OVERFLOW_TRACK_CELLS);
    let cells = *guard
        .get_or_insert_with(HashMap::new)
        .entry(record_addr)
        .or_insert_with(|| Box::leak(Box::new([const { AtomicU64::new(0) }; OVERFLOW_CELL_SLOTS])));
    &cells[cell_idx]
}

/// Wide 32-bit replacement for the 8-bit graphics context slot bitmask (`0x1475ddb7c`)
/// used when `worker_count > 8` (`9..=12` workers under `PEGASUS_OPT_WIDE_WORKERS=1`).
static WIDE_CONTEXT_SLOT_MASK: AtomicU32 = AtomicU32::new(0);

/// Contention-safe atomic wrapper over the 12 native context-tracker slots (`0x1475e7eb8`,
/// `0x0FFF`). Guarantees `[ctx + 0x12190]` always receives a valid `0..11` slot (never `-1`)
/// even when 12 recording workers + main thread transiently overlap.
static WIDE_TRACKER_MASK: AtomicU32 = AtomicU32::new(NATIVE_TRACKER_MASK);
static WIDE_TRACKER_WAITS: AtomicU64 = AtomicU64::new(0);

extern "C" fn wide_context_slot_acquire() -> i32 {
    let mut cur = WIDE_CONTEXT_SLOT_MASK.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return -1;
        }
        let bit = cur & cur.wrapping_neg();
        let next = cur - bit;
        match WIDE_CONTEXT_SLOT_MASK.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return bit.trailing_zeros() as i32,
            Err(observed) => cur = observed,
        }
    }
}

extern "C" fn wide_context_slot_release(slot: i32) {
    if (0..32).contains(&slot) {
        WIDE_CONTEXT_SLOT_MASK.fetch_or(1u32 << (slot as u32), Ordering::Release);
    }
}

extern "C" fn wide_tracker_acquire_slot() -> u32 {
    let mut spins = 0u32;
    loop {
        let mut cur = WIDE_TRACKER_MASK.load(Ordering::Acquire);
        while cur != 0 {
            let bit = cur & cur.wrapping_neg();
            let next = cur - bit;
            match WIDE_TRACKER_MASK.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return bit.trailing_zeros(),
                Err(observed) => cur = observed,
            }
        }
        if spins == 0 {
            WIDE_TRACKER_WAITS.fetch_add(1, Ordering::Relaxed);
        }
        spins = spins.saturating_add(1);
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

extern "C" fn wide_tracker_release_slot(slot: u32) {
    if slot < 12 {
        WIDE_TRACKER_MASK.fetch_or(1u32 << slot, Ordering::Release);
    }
}

fn reset_overflow_track_cells(record_addr: usize, _tag: usize) {
    if let Some(cells) = unpoison_read(&OVERFLOW_TRACK_CELLS)
        .as_ref()
        .and_then(|map| map.get(&record_addr).copied())
    {
        for slot in cells {
            slot.store(0, Ordering::Relaxed);
        }
    }
}

#[repr(C, align(16))]
struct ShadowViewCopy([u8; 32]);

static SHADOW_VIEW_CACHE: RwLock<Option<HashMap<(usize, usize, usize), usize>>> = RwLock::new(None);

extern "C" fn resolve_extra_shadow_view(row: usize, scaled: usize, target: usize) -> usize {
    // One private copy per (row, worker, target): scaled indices step by 16 per worker.
    let key = (row, scaled >> 4, target);
    let cached = unpoison_read(&SHADOW_VIEW_CACHE)
        .as_ref()
        .and_then(|map| map.get(&key).copied());
    let view_addr = cached.unwrap_or_else(|| {
        let mut guard = unpoison_write(&SHADOW_VIEW_CACHE);
        *guard
            .get_or_insert_with(HashMap::new)
            .entry(key)
            .or_insert_with(|| {
                Box::leak(Box::new(ShadowViewCopy([0u8; 32]))) as *mut ShadowViewCopy as usize
            })
    });
    // SAFETY: Copies the primary thread's live 32-byte `rage_tex_view` template into the
    // calling worker's dedicated per-thread view record.
    unsafe {
        let row_first = TitleImage::read::<usize>(row);
        let template_ptr = TitleImage::read::<usize>(row_first + target * size_of::<usize>());
        std::ptr::copy_nonoverlapping(template_ptr as *const u8, view_addr as *mut u8, 32);
    }
    view_addr
}

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "C" {
    fn pegasus_ws_shadow_view_r12();
    fn pegasus_ws_shadow_view_r15();
    fn pegasus_ws_track_load_first();
    fn pegasus_ws_track_store_first();
    fn pegasus_ws_track_clear_second();
    fn pegasus_ws_track_load_second();
    fn pegasus_ws_track_store_second();
    fn pegasus_ws_track_clear_first();
    fn pegasus_ws_wide_slot_acquire_shim();
    fn pegasus_ws_wide_slot_release_shim();
    fn pegasus_ws_wide_tracker_acquire_shim();
    fn pegasus_ws_wide_tracker_release_shim();
}

// Unified Win64 register-preserving trampoline + eight fast-path/slow-path stubs
// for state-record tracking slots (`>= 5`) and per-worker shadow views (`>= 80`).
#[cfg(all(windows, target_arch = "x86_64"))]
core::arch::global_asm!(
    "
    .globl pegasus_ws_call_track
pegasus_ws_call_track:
    pushfq; push rbp; mov rbp, rsp; push r11
    lea r11, [rip + {track_fn}]
    jmp pegasus_ws_preserve_and_invoke

    .globl pegasus_ws_call_shadow
pegasus_ws_call_shadow:
    pushfq; push rbp; mov rbp, rsp; push r11
    lea r11, [rip + {shadow_fn}]

pegasus_ws_preserve_and_invoke:
    push r10; push r9; push r8; push rdx; push rcx
    sub rsp, 0x80; and rsp, -16
    movups [rsp + 0x20], xmm0; movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2; movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4; movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]; mov rdx, [rbp + 32]; mov r8, [rbp + 24]
    call r11
    movups xmm5, [rsp + 0x70]; movups xmm4, [rsp + 0x60]
    movups xmm3, [rsp + 0x50]; movups xmm2, [rsp + 0x40]
    movups xmm1, [rsp + 0x30]; movups xmm0, [rsp + 0x20]
    lea rsp, [rbp - 48]; pop rcx; pop rdx; pop r8; pop r9; pop r10; pop r11
    pop rbp; popfq; ret

    .globl pegasus_ws_shadow_view_r12
pegasus_ws_shadow_view_r12:
    pushfq; cmp eax, 80; jae 2f
    mov rax, [rax + rdx]; mov r12, [rax + rcx*8]; popfq; ret
2:  push rdx; push rax; push rcx
    call pegasus_ws_call_shadow
    add rsp, 24; mov r12, rax; popfq; ret

    .globl pegasus_ws_shadow_view_r15
pegasus_ws_shadow_view_r15:
    pushfq; cmp eax, 80; jae 2f
    mov rax, [rax + rdx]; mov r15, [rax + rcx*8]; popfq; ret
2:  push rdx; push rax; push rcx
    call pegasus_ws_call_shadow
    add rsp, 24; mov r15, rax; popfq; ret

    .globl pegasus_ws_track_load_first
pegasus_ws_track_load_first:
    cmp edi, 5; jae 2f
    mov r12, [r13 + rdi*8]; ret
2:  push rax; push r13; push rdi; push 0
    call pegasus_ws_call_track
    add rsp, 24; mov r12, [rax]; pop rax; ret

    .globl pegasus_ws_track_store_first
pegasus_ws_track_store_first:
    cmp edi, 5; jae 2f
    mov [r13 + rdi*8], r12; ret
2:  push rax; push r13; push rdi; push 0
    call pegasus_ws_call_track
    add rsp, 24; mov [rax], r12; pop rax; ret

    .globl pegasus_ws_track_clear_second
pegasus_ws_track_clear_second:
    pushfq; cmp edi, 5; jae 2f
    mov qword ptr [r13 + rdi*8 + 0x28], 0; popfq; ret
2:  push rax; push r13; push rdi; push 1
    call pegasus_ws_call_track
    add rsp, 24; mov qword ptr [rax], 0; pop rax; popfq; ret

    .globl pegasus_ws_track_load_second
pegasus_ws_track_load_second:
    cmp r12d, 5; jae 2f
    mov rbx, [r14 + r12*8 + 0x28]; ret
2:  push rax; push r14; push r12; push 1
    call pegasus_ws_call_track
    add rsp, 24; mov rbx, [rax]; pop rax; ret

    .globl pegasus_ws_track_store_second
pegasus_ws_track_store_second:
    cmp r12d, 5; jae 2f
    mov [r14 + r12*8 + 0x28], rbx; ret
2:  push rax; push r14; push r12; push 1
    call pegasus_ws_call_track
    add rsp, 24; mov [rax], rbx; pop rax; ret

    .globl pegasus_ws_track_clear_first
pegasus_ws_track_clear_first:
    pushfq; cmp r12d, 5; jae 2f
    mov qword ptr [r14 + r12*8], 0; popfq; ret
2:  push rax; push r14; push r12; push 0
    call pegasus_ws_call_track
    add rsp, 24; mov qword ptr [rax], 0; pop rax; popfq; ret

    // LTCG-safe register-preserving shims for wide `0x1475ddb7c` context slots (9..12 workers)
    // and `0x1475e7eb8` 12-slot tracker trampoline.
    .globl pegasus_ws_wide_slot_acquire_shim
pegasus_ws_wide_slot_acquire_shim:
    push rbp; mov rbp, rsp
    push r9; push r10; push r11
    sub rsp, 0x80; and rsp, -16
    movups [rsp + 0x20], xmm0; movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2; movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4; movups [rsp + 0x70], xmm5
    call {wide_slot_acq}
    movups xmm5, [rsp + 0x70]; movups xmm4, [rsp + 0x60]
    movups xmm3, [rsp + 0x50]; movups xmm2, [rsp + 0x40]
    movups xmm1, [rsp + 0x30]; movups xmm0, [rsp + 0x20]
    lea rsp, [rbp - 24]; pop r11; pop r10; pop r9; pop rbp; ret

    .globl pegasus_ws_wide_slot_release_shim
pegasus_ws_wide_slot_release_shim:
    cmp ecx, -1; je 3f
    pushfq; push rbp; mov rbp, rsp
    push rcx; push rdx; push r8; push r9; push r10; push r11
    sub rsp, 0x80; and rsp, -16
    movups [rsp + 0x20], xmm0; movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2; movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4; movups [rsp + 0x70], xmm5
    call {wide_slot_rel}
    movups xmm5, [rsp + 0x70]; movups xmm4, [rsp + 0x60]
    movups xmm3, [rsp + 0x50]; movups xmm2, [rsp + 0x40]
    movups xmm1, [rsp + 0x30]; movups xmm0, [rsp + 0x20]
    lea rsp, [rbp - 48]; pop r11; pop r10; pop r9; pop r8; pop rdx; pop rcx
    pop rbp; popfq
3:  ret

    .globl pegasus_ws_wide_tracker_acquire_shim
pegasus_ws_wide_tracker_acquire_shim:
    push rbp; mov rbp, rsp
    push rcx; push r10; push r11
    sub rsp, 0x80; and rsp, -16
    movups [rsp + 0x20], xmm0; movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2; movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4; movups [rsp + 0x70], xmm5
    call {wide_trk_acq}
    movups xmm5, [rsp + 0x70]; movups xmm4, [rsp + 0x60]
    movups xmm3, [rsp + 0x50]; movups xmm2, [rsp + 0x40]
    movups xmm1, [rsp + 0x30]; movups xmm0, [rsp + 0x20]
    lea rsp, [rbp - 24]; pop r11; pop r10; pop rcx; pop rbp
    mov dword ptr [rcx + 0x12190], eax
    ret

    .globl pegasus_ws_wide_tracker_release_shim
pegasus_ws_wide_tracker_release_shim:
    push rbp; mov rbp, rsp
    push rcx; push r8; push r9; push r10; push r11
    sub rsp, 0x80; and rsp, -16
    movups [rsp + 0x20], xmm0; movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2; movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4; movups [rsp + 0x70], xmm5
    movzx ecx, byte ptr [rcx + 0x12190]
    call {wide_trk_rel}
    movups xmm5, [rsp + 0x70]; movups xmm4, [rsp + 0x60]
    movups xmm3, [rsp + 0x50]; movups xmm2, [rsp + 0x40]
    movups xmm1, [rsp + 0x30]; movups xmm0, [rsp + 0x20]
    lea rsp, [rbp - 40]; pop r11; pop r10; pop r9; pop r8; pop rcx; pop rbp
    mov dword ptr [rcx + 0x12190], 0x80808080
    ret
    ",
    track_fn = sym resolve_overflow_track_cell,
    shadow_fn = sym resolve_extra_shadow_view,
    wide_slot_acq = sym wide_context_slot_acquire,
    wide_slot_rel = sym wide_context_slot_release,
    wide_trk_acq = sym wide_tracker_acquire_slot,
    wide_trk_rel = sym wide_tracker_release_slot,
);

static RUN_PHASES_ORIG: TrampolineSlot = TrampolineSlot::empty();
static ARRAY_RESET_ORIG: TrampolineSlot = TrampolineSlot::empty();
static VIEWPORTS_CREATE_ORIG: TrampolineSlot = TrampolineSlot::empty();
static VIEWPORTS_REFRESH_ORIG: TrampolineSlot = TrampolineSlot::empty();
static PARTICLES_CTOR_ORIG: TrampolineSlot = TrampolineSlot::empty();

extern "system" fn hook_run_phases(list: usize, arg_b: usize, arg_c: usize, arg_d: usize) -> u64 {
    static INIT_ONCE: Once = Once::new();
    INIT_ONCE.call_once(|| {
        let Some(topo) = TOPOLOGY.get() else { return };
        let spec = topo.spec;
        for (tbl_idx, tbl) in spec.tables.iter().enumerate() {
            if tbl.fill == Fill::Copy {
                topo.for_each_extra_slot(tbl_idx, |dst_addr, src_last| {
                    // SAFETY: Both slots lie inside relocated arrays of `tbl.stride` bytes
                    // before any extra worker thread is created.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_last as *const u8,
                            dst_addr as *mut u8,
                            tbl.stride,
                        );
                        for &fix_off in tbl.fix {
                            let ptr_field = (dst_addr + fix_off) as *mut usize;
                            let target = ptr_field.read();
                            if let Some(rel) = target.checked_sub(src_last)
                                && rel < tbl.stride
                            {
                                ptr_field.write(dst_addr + rel);
                            }
                        }
                    }
                });
            }
        }
        // SAFETY: Creates wait semaphores for expanded workers on the render thread.
        let make_sem: extern "system" fn(u32) -> usize =
            unsafe { topo.img.fn_at(spec.semaphore_create) };
        topo.for_each_extra_slot(spec.wait_semaphores, |slot_addr, _| {
            // SAFETY: Relocated semaphore handle array has 16 entries.
            unsafe { TitleImage::write::<usize>(slot_addr, make_sem(0)) };
        });
        pegasus_loader::replay_for(topo.extra_indices);
    });

    // SAFETY: Detour trampoline matches 4-arg `frame_run_render_phases` signature.
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { RUN_PHASES_ORIG.load_fn() };
    orig(list, arg_b, arg_c, arg_d)
}

extern "system" fn hook_array_reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: Detour trampoline matches original reset function.
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { ARRAY_RESET_ORIG.load_fn() };
    let ret = orig(a, b, c, d);
    if let Some(topo) = TOPOLOGY.get() {
        let tbl_idx = topo.spec.reset.1;
        let stride = topo.spec.tables[tbl_idx].stride;
        topo.for_each_extra_slot(tbl_idx, |slot_addr, _| {
            // SAFETY: Relocated array slot of `stride` bytes.
            unsafe { std::ptr::write_bytes(slot_addr as *mut u8, 0xFF, stride) };
        });
    }
    ret
}

fn mirror_built_elements(first_arg: usize, entry_idx: usize) {
    let Some(topo) = TOPOLOGY.get() else { return };
    let spec = &topo.spec.built[entry_idx];
    let (stock_n, _) = array_element_counts(spec.by, 0);
    let callee_addr = rel32_call_target(topo.img.rva(spec.call.rva), &spec.call.bytes);

    for &row_delta in spec.rows {
        let stock_last = first_arg.wrapping_add_signed(row_delta);
        for (ord, &tls_idx) in topo.extra_indices.iter().enumerate() {
            let elem_pos = extra_slot_offset(spec.by, ord, tls_idx);
            let extra_addr = match spec.into {
                Some(tbl_idx) => topo.relocated_bases[tbl_idx] + elem_pos * spec.stride,
                None => stock_last + (elem_pos - (stock_n - 1)) * spec.stride,
            };
            // SAFETY: Targets relocated array or grown object slot matching title ABI.
            unsafe {
                if matches!(spec.act, Act::Call) {
                    let ctor: extern "system" fn(usize) -> usize = std::mem::transmute(callee_addr);
                    ctor(extra_addr);
                } else {
                    std::ptr::copy_nonoverlapping(
                        stock_last as *const u8,
                        extra_addr as *mut u8,
                        spec.stride,
                    );
                }
            }
        }
    }
}

fn sync_extra_slot_viewports() {
    let Some(topo) = TOPOLOGY.get() else { return };
    let vp_cfg = &topo.spec.slot_viewports;
    let vp_table = topo.relocated_bases[vp_cfg.table] as *mut usize;
    // SAFETY: Relocated viewport pointer table has space for all expanded slots.
    unsafe {
        let template_vp = vp_table.add(STOCK_WORKERS + 1).read();
        if template_vp == 0 {
            return;
        }
        let alloc_vp: extern "system" fn(usize) -> usize = topo.img.fn_at(vp_cfg.allocate);
        for &tls_idx in topo.extra_indices {
            let base_slot = usize::from(tls_idx) + 1;
            for entry_slot in [base_slot, base_slot + 1] {
                let mut vp_ptr = vp_table.add(entry_slot).read();
                if vp_ptr == 0 {
                    vp_ptr = alloc_vp(vp_cfg.size);
                    if vp_ptr == 0 {
                        continue;
                    }
                }
                std::ptr::copy_nonoverlapping(
                    template_vp as *const u8,
                    vp_ptr as *mut u8,
                    vp_cfg.size,
                );
                vp_table.add(entry_slot).write(vp_ptr);
            }
        }
    }
}

extern "system" fn hook_viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: Detour trampoline matches original signature.
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { VIEWPORTS_CREATE_ORIG.load_fn() };
    let ret = orig(a, b, c, d);
    sync_extra_slot_viewports();
    ret
}

extern "system" fn hook_viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: Detour trampoline matches original signature.
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { VIEWPORTS_REFRESH_ORIG.load_fn() };
    let ret = orig(a, b, c, d);
    sync_extra_slot_viewports();
    ret
}

fn compute_particle_extension(spec: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let slot_count = usize::from(*spec.added.iter().max().unwrap_or(&0)) + 1;
    let mut cursor = spec.particles.size;
    let layout = spec.particles.arrays.map(|(_, stride, fill_byte)| {
        let byte_len = slot_count * stride;
        let entry = (cursor, byte_len, fill_byte);
        cursor += byte_len.next_multiple_of(8);
        entry
    });
    (layout, cursor.next_multiple_of(16))
}

extern "system" fn hook_particles_ctor(this: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: Detour trampoline matches particle manager constructor.
    let orig: extern "system" fn(usize, usize, usize, usize) -> usize =
        unsafe { PARTICLES_CTOR_ORIG.load_fn() };
    let ret = orig(this, b, c, d);
    if let Some(topo) = TOPOLOGY.get() {
        let (ext_arrays, _) = compute_particle_extension(topo.spec);
        for (offset, byte_len, fill_byte) in ext_arrays {
            // SAFETY: Object allocation size was patched to cover trailing extension arrays.
            unsafe { std::ptr::write_bytes((this + offset) as *mut u8, fill_byte, byte_len) };
        }
    }
    ret
}

fn compute_async_queue_bytes(spec: &Subrender) -> usize {
    let total_slots = usize::from(*spec.added.iter().max().unwrap_or(&0)) + 2;
    (spec.async_queue.events_at + total_slots * size_of::<usize>()).next_multiple_of(16)
}

extern "system" fn hook_async_queue_ctor(this: usize, b: usize, c: usize, d: usize) -> usize {
    let Some(topo) = TOPOLOGY.get() else { return 0 };
    let q_cfg = &topo.spec.async_queue;
    let ctor_addr = rel32_call_target(topo.img.rva(q_cfg.construct.rva), &q_cfg.construct.bytes);
    // SAFETY: Calls original async-queue constructor then initializes extra event handles.
    unsafe {
        let ctor: extern "system" fn(usize, usize, usize, usize) -> usize =
            std::mem::transmute(ctor_addr);
        let ret = ctor(this, b, c, d);
        let make_event: extern "system" fn() -> usize = topo.img.fn_at(q_cfg.event_create);
        let slot_end =
            (compute_async_queue_bytes(topo.spec) - q_cfg.events_at) / size_of::<usize>();
        for slot in (STOCK_WORKERS + 1)..slot_end {
            TitleImage::write::<usize>(
                this + q_cfg.events_at + slot * size_of::<usize>(),
                make_event(),
            );
        }
        ret
    }
}

fn encode_index_store_stub(spec: &Subrender) -> Vec<u8> {
    let delta = spec.added[0] - STOCK_WORKERS as u8;
    let mut code = Vec::with_capacity(spec.index_store.old.len() + 18);
    code.extend_from_slice(spec.index_store.old);
    code.extend_from_slice(&[0x40, 0x80, 0xFE, STOCK_WORKERS as u8, 0x72, 0x04]);
    code.extend_from_slice(&[0x40, 0x80, 0xC6, delta]);
    code.extend_from_slice(&[0x40, 0x88, 0xB0]);
    code.extend_from_slice(&(spec.index_at as u32).to_le_bytes());
    code.push(0xC3);
    code
}

fn encode_tag_decode_stub(spec: &Subrender) -> Vec<u8> {
    let delta = spec.added[0] - STOCK_WORKERS as u8;
    let mut code = Vec::with_capacity(spec.tag_index.old.len() + 11);
    code.extend_from_slice(spec.tag_index.old);
    code.extend_from_slice(&[0x41, 0x80, 0xFA, spec.added[0], 0x72, 0x04]);
    code.extend_from_slice(&[0x41, 0x83, 0xEA, delta]);
    code.push(0xC3);
    code
}

fn encode_indirect_jmp(target_addr: usize) -> [u8; 14] {
    let mut jmp = [0u8; 14];
    jmp[0] = 0xFF;
    jmp[1] = 0x25;
    jmp[6..14].copy_from_slice(&(target_addr as u64).to_le_bytes());
    jmp
}

fn patch_tail_bytes(site: &Site, trailing: &[u8]) -> Vec<u8> {
    let mut buf = site.old.to_vec();
    let split = buf.len() - trailing.len();
    buf[split..].copy_from_slice(trailing);
    buf
}

fn wide_workers_opt_enabled() -> bool {
    match pegasus_core::env::var_os("PEGASUS_OPT_WIDE_WORKERS") {
        None => true,
        Some(raw) => {
            let text = raw.to_string_lossy();
            let s = text.trim();
            !(s == "0" || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false"))
        }
    }
}

/// Computes the default recording worker count from the active domain's physical
/// core and logical CPU counts without oversubscribing small or non-HT domains:
/// - `<= 6` active logical CPUs (e.g. `6C/6T` uniform non-HT): stays at `STOCK_WORKERS` (`5`).
/// - `7` active logical CPUs: `6`; `8..=10` active logical CPUs (e.g. `4C/8T`, `8C/8T`, or
///   unlocked `Core Ultra 5 225F` `6P+4E` `10C/10T` non-HT): `7` (leaves 1–3 CPUs clear for
///   `title-main`, `pegasus-submit`, and `Pool 0/1` without oversubscribing non-HT cores).
/// - `11..=15` active logical CPUs (`6C/12T`, `245K` `14C/14T`), or `<= 8` physical cores
///   with SMT (`8C/16T` `7800X3D`, `7950X3D` CCD0, `14900K` `8P/16T`): `8`.
/// - Wide CPUs (`wide_enabled`): `>= 12` physical AND `>= 20` logical (`12C/24T`, `265K`
///   `20C/20T`, `285K` `24C/24T`, `16C/32T`) -> `12`; `>= 10` physical AND `>= 16` logical
///   (`10C/20T`) -> `10`.
fn default_workers_for_host(
    active_physical_cores: usize,
    active_logical_cpus: usize,
    wide_enabled: bool,
    max_supported: usize,
) -> usize {
    let target = if active_logical_cpus <= 6 {
        STOCK_WORKERS
    } else if active_logical_cpus == 7 {
        6
    } else if active_logical_cpus <= 10 {
        7
    } else if !wide_enabled {
        LEGACY_MAX_SLOT_MASK_WORKERS
    } else if active_physical_cores >= 12 && active_logical_cpus >= 20 {
        WIDE_MAX_WORKERS
    } else if active_physical_cores >= 10 && active_logical_cpus >= 16 {
        10
    } else {
        LEGACY_MAX_SLOT_MASK_WORKERS
    };
    target.min(max_supported)
}

fn verify_wide_sites(spec: &Subrender, img: TitleImage) -> bool {
    let sites = [
        spec.context_slots,
        spec.context_slot_release,
        spec.context_slot_acquire,
        spec.tracker_acquire,
        spec.tracker_release,
    ];
    sites.iter().all(|s| {
        // SAFETY: `img.rva(s.rva)` points inside the mapped read-only `.text` section.
        let actual =
            unsafe { std::slice::from_raw_parts(img.rva(s.rva) as *const u8, s.old.len()) };
        actual == s.old
    })
}

fn resolve_requested_workers(
    max_supported: usize,
    active_physical_cores: usize,
    active_logical_cpus: usize,
    wide_enabled: bool,
) -> Option<usize> {
    if let Ok(raw) = pegasus_core::env::var("PEGASUS_SUBRENDER_WORKERS") {
        return match raw.trim().parse::<usize>() {
            Ok(n) if n == STOCK_WORKERS => None,
            Ok(n) if (STOCK_WORKERS + 1..=max_supported).contains(&n) => Some(n),
            _ => {
                tracing::warn!(
                    requested = %raw,
                    min = STOCK_WORKERS,
                    max = max_supported,
                    "worker_scaling: ignoring out-of-range PEGASUS_SUBRENDER_WORKERS; keeping stock workers"
                );
                None
            }
        };
    }
    if let Ok(raw) = pegasus_core::env::var("PEGASUS_ASYNC_COMPUTE") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => return None,
            "0" | "false" | "no" | "off" => {
                let target = default_workers_for_host(
                    active_physical_cores,
                    active_logical_cpus,
                    wide_enabled,
                    max_supported,
                );
                return (target > STOCK_WORKERS).then_some(target);
            }
            _ => {}
        }
    }
    let target = default_workers_for_host(
        active_physical_cores,
        active_logical_cpus,
        wide_enabled,
        max_supported,
    );
    (target > STOCK_WORKERS).then_some(target)
}

/// Expands the title's command-recording workers before any other hooks or detours
/// are installed (array relocation rewrites RIP-relative loads across the image),
/// then installs the deadlock-free LPT Subrender phase scheduler (`PEGASUS_LPT_DISPATCH`).
pub fn expand_recording_workers(build_hash: &str, img: TitleImage) {
    let active_workers = expand_recording_workers_inner(build_hash, img);
    ACTIVE_WORKER_COUNT.store(active_workers, Ordering::Release);
    crate::title_hooks::subrender_sched::install(build_hash, img, active_workers);
}

fn expand_recording_workers_inner(build_hash: &str, img: TitleImage) -> usize {
    let Some(table_spec) = pegasus_game::hooks::hooks(build_hash).and_then(|h| h.subrender) else {
        tracing::warn!("worker_scaling: no build table available; keeping {STOCK_WORKERS} workers");
        return STOCK_WORKERS;
    };
    let wide_enabled = wide_workers_opt_enabled();
    let max_limit = if wide_enabled {
        WIDE_MAX_WORKERS
    } else {
        LEGACY_MAX_SLOT_MASK_WORKERS
    };
    let cap =
        (STOCK_WORKERS + table_spec.added.len().min(pegasus_loader::MAX_ADDED)).min(max_limit);
    let active_phys = pegasus_hle::modules::placement::active_domain_physical_cores();
    let active_logical = pegasus_hle::modules::placement::active_domain_logical_cpus();
    let Some(mut worker_count) =
        resolve_requested_workers(cap, active_phys, active_logical, wide_enabled)
    else {
        return STOCK_WORKERS;
    };
    if worker_count > LEGACY_MAX_SLOT_MASK_WORKERS && !verify_wide_sites(table_spec, img) {
        tracing::warn!(
            requested = worker_count,
            fallback = LEGACY_MAX_SLOT_MASK_WORKERS,
            "worker_scaling: wide-worker byte verification failed; falling back to 8 workers"
        );
        worker_count = LEGACY_MAX_SLOT_MASK_WORKERS.min(cap);
    }
    let extra_indices = &table_spec.added[..worker_count - STOCK_WORKERS];
    let Some(tls_slot) = pegasus_loader::title_tls_index() else {
        tracing::warn!(
            "worker_scaling: title TLS index unavailable; keeping {STOCK_WORKERS} workers"
        );
        return STOCK_WORKERS;
    };
    let peak_idx = *table_spec.added.iter().max().unwrap_or(&0);

    let tables = table_spec.tables.iter();
    let move_specs: Vec<pegasus_loader::Moved> = tables
        .map(|tbl| pegasus_loader::Moved {
            rva: tbl.rva as u32,
            len: tbl.len as u32,
            room: compute_relocated_bytes(tbl, peak_idx) as u32,
            sites: tbl.sites,
            extra: tbl.extra,
            fields: tbl.fields,
        })
        .collect();

    // SAFETY: Image is mapped at `img.base()`, matches verified build hash, and has no active hooks yet.
    let relocated_bases = match unsafe { pegasus_loader::move_data(img.base(), &move_specs) } {
        Ok(addrs) => addrs,
        Err(err) => {
            tracing::warn!(
                "worker_scaling: array relocation failed ({err}); keeping {STOCK_WORKERS} workers"
            );
            return STOCK_WORKERS;
        }
    };

    let total_sites: u32 = table_spec.tables.iter().map(|tbl| tbl.sites).sum();
    tracing::debug!(
        tables = table_spec.tables.len(),
        sites = total_sites,
        "worker_scaling: relocated static worker arrays"
    );

    let topo = TOPOLOGY.get_or_init(|| WorkerTopology {
        spec: table_spec,
        img,
        relocated_bases,
        extra_indices,
    });
    for (tbl_idx, tbl) in table_spec.tables.iter().enumerate() {
        if tbl.fill == Fill::Ones {
            topo.for_each_extra_slot(tbl_idx, |slot_addr, _| {
                // SAFETY: Newly allocated trailing element inside relocated table.
                unsafe { std::ptr::write_bytes(slot_addr as *mut u8, 0xFF, tbl.stride) };
            });
        }
    }

    match apply_worker_patches(table_spec, img, tls_slot, worker_count) {
        Ok(setter_cnt) => {
            tracing::info!(
                workers = worker_count,
                wide_mode = worker_count > LEGACY_MAX_SLOT_MASK_WORKERS,
                active_physical_cores = active_phys,
                active_logical_cpus = active_logical,
                extra_indices = ?extra_indices,
                replayed_setters = setter_cnt,
                "worker_scaling: expanded subrender workers (async compute disabled)"
            );
            worker_count
        }
        Err(err) => {
            tracing::warn!("worker_scaling: {err}; keeping {STOCK_WORKERS} workers");
            STOCK_WORKERS
        }
    }
}

fn apply_worker_patches(
    spec: &'static Subrender,
    img: TitleImage,
    tls_slot: u32,
    worker_count: usize,
) -> Result<usize, String> {
    let apply_patch = |label: &str, rva: usize, old: &[u8], new: &[u8]| -> Result<(), String> {
        // SAFETY: Exact build image mapped at `img.base()`, idle prior to startup.
        unsafe { pegasus_loader::patch(img.rva(rva), old, new) }
            .map_err(|err| format!("patch failed for {label} at title+{rva:#x}: {err}"))
    };

    let resolve_ranges = |rvas: &[usize]| -> Result<Vec<(usize, usize)>, String> {
        let u32_rvas: Vec<u32> = rvas.iter().map(|&r| r as u32).collect();
        // SAFETY: Reads PE `.pdata` function unwind table from mapped image.
        let ends = unsafe { pegasus_loader::function_ends(img.base(), &u32_rvas) };
        ends.iter()
            .zip(rvas)
            .map(|(maybe_end, &start_rva)| {
                maybe_end
                    .map(|end_rva| (img.rva(start_rva), img.rva(end_rva as usize)))
                    .ok_or_else(|| format!("no unwind entry for function at title+{start_rva:#x}"))
            })
            .collect()
    };

    let apply_detour =
        |label: &str, rva: usize, target: usize, slot: &TrampolineSlot| -> Result<(), String> {
            let (fn_start, fn_end) = resolve_ranges(&[rva])?[0];
            // SAFETY: Verified function bounds inside mapped image before startup.
            unsafe { pegasus_loader::detour_found(fn_start, fn_end, target, slot.atomic()) }
                .map_err(|err| format!("detour failed for {label} at title+{rva:#x}: {err}"))
        };

    // Configure setter replay engine for expanded worker indices.
    pegasus_loader::replay_bytes(tls_slot, spec.flag_at, spec.index_at);
    let dirty_base = TOPOLOGY
        .get()
        .map_or(0, |t| t.relocated_bases[spec.dirty_words]);
    pegasus_loader::replay_dirty(std::array::from_fn(|row| {
        dirty_base + spec.tables[spec.dirty_words].rows[row]
    }));

    let replay_starts: Vec<usize> = spec.replay.iter().map(|&(rva, _)| rva).collect();
    let replay_ranges = resolve_ranges(&replay_starts)?;
    let replay_specs: Vec<(usize, usize, u32)> = replay_ranges
        .iter()
        .zip(spec.replay)
        .map(|(&(start, end), &(_, dirty_mask))| (start, end, dirty_mask))
        .collect();
    // SAFETY: All replay target functions validated via PE unwind metadata.
    let replay_failures = unsafe { pegasus_loader::replay_install(&replay_specs) };
    if let Some((addr, err)) = replay_failures.first() {
        return Err(format!(
            "{} of {} setter replays failed (first at {addr:#x}): {err}",
            replay_failures.len(),
            spec.replay.len()
        ));
    }

    // Extend particle manager, async queue, and object allocations.
    let p_cfg = &spec.particles;
    let (ext_arrays, grown_particle_sz) = compute_particle_extension(spec);
    let p_sz_bytes = (grown_particle_sz as u32).to_le_bytes();
    apply_patch(
        "particle alloc size",
        p_cfg.alloc.rva,
        p_cfg.alloc.old,
        &patch_tail_bytes(&p_cfg.alloc, &p_sz_bytes),
    )?;
    apply_patch(
        "particle free size",
        p_cfg.free.rva,
        p_cfg.free.old,
        &patch_tail_bytes(&p_cfg.free, &p_sz_bytes),
    )?;
    apply_detour(
        "particle ctor",
        p_cfg.constructor,
        hook_particles_ctor as *const () as usize,
        &PARTICLES_CTOR_ORIG,
    )?;
    for &(use_rva, arr_idx) in p_cfg.uses {
        let old_off = (p_cfg.arrays[arr_idx].0 as u32).to_le_bytes();
        let new_off = (ext_arrays[arr_idx].0 as u32).to_le_bytes();
        apply_patch("particle array offset", use_rva, &old_off, &new_off)?;
    }

    let q_cfg = &spec.async_queue;
    let q_sz_bytes = (compute_async_queue_bytes(spec) as u32).to_le_bytes();
    apply_patch(
        "async queue alloc size",
        q_cfg.alloc.rva,
        q_cfg.alloc.old,
        &patch_tail_bytes(&q_cfg.alloc, &q_sz_bytes),
    )?;
    apply_patch(
        "async queue free size",
        q_cfg.free.rva,
        q_cfg.free.old,
        &patch_tail_bytes(&q_cfg.free, &q_sz_bytes),
    )?;
    // SAFETY: Direct call site verified by `call_site`.
    unsafe {
        pegasus_loader::call_site(
            img.rva(q_cfg.construct.rva),
            &q_cfg.construct.bytes,
            hook_async_queue_ctor as *const () as usize,
        )
    }
    .map_err(|err| format!("async queue ctor call patch failed: {err}"))?;

    for (entry_ord, built_spec) in spec.built.iter().enumerate() {
        // SAFETY: Direct call site patched to invoke `mirror_built_elements` after original call.
        unsafe {
            pegasus_loader::call_after(
                img.rva(built_spec.call.rva),
                &built_spec.call.bytes,
                mirror_built_elements,
                entry_ord,
            )
        }
        .map_err(|err| {
            format!(
                "built-element hook failed at title+{:#x}: {err}",
                built_spec.call.rva
            )
        })?;
    }
    for (site, grown_sz) in spec.grown {
        apply_patch(
            "grown object size",
            site.rva,
            site.old,
            &patch_tail_bytes(site, &grown_sz.to_le_bytes()),
        )?;
    }

    apply_detour(
        "slot viewports create",
        spec.slot_viewports.create,
        hook_viewports_create as *const () as usize,
        &VIEWPORTS_CREATE_ORIG,
    )?;
    apply_detour(
        "slot viewports refresh",
        spec.slot_viewports.refresh,
        hook_viewports_refresh as *const () as usize,
        &VIEWPORTS_REFRESH_ORIG,
    )?;
    apply_detour(
        "worker array reset",
        spec.reset.0,
        hook_array_reset as *const () as usize,
        &ARRAY_RESET_ORIG,
    )?;

    // Patch thread-index assignment, waiter tag decode, rank bounds, and overflow stubs.
    let tag_code = encode_tag_decode_stub(spec);
    // SAFETY: Verified call-stub site before startup.
    unsafe {
        pegasus_loader::call_stub(img.rva(spec.tag_index.rva), spec.tag_index.old, &tag_code)
    }
    .map_err(|err| {
        format!(
            "waiter tag stub failed at title+{:#x}: {err}",
            spec.tag_index.rva
        )
    })?;

    let store_code = encode_index_store_stub(spec);
    // SAFETY: Verified call-stub site before startup.
    unsafe {
        pegasus_loader::call_stub(
            img.rva(spec.index_store.rva),
            spec.index_store.old,
            &store_code,
        )
    }
    .map_err(|err| {
        format!(
            "index store stub failed at title+{:#x}: {err}",
            spec.index_store.rva
        )
    })?;

    let max_rank = (STOCK_WORKERS + spec.added.len() - 1) as u8;
    for bound_site in &spec.rank_bounds {
        apply_patch(
            "rank bound",
            bound_site.rva,
            bound_site.old,
            &patch_tail_bytes(bound_site, &[max_rank]),
        )?;
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        let track_stubs: [unsafe extern "C" fn(); 6] = [
            pegasus_ws_track_load_first,
            pegasus_ws_track_store_first,
            pegasus_ws_track_clear_second,
            pegasus_ws_track_load_second,
            pegasus_ws_track_store_second,
            pegasus_ws_track_clear_first,
        ];
        for (site, stub_fn) in spec.track_slots.iter().zip(track_stubs) {
            let jmp_bytes = encode_indirect_jmp(stub_fn as usize);
            // SAFETY: Verified instruction replacement site for overflow tracking cell.
            unsafe { pegasus_loader::call_stub(img.rva(site.rva), site.old, &jmp_bytes) }
                .map_err(|err| format!("track-slot stub failed at title+{:#x}: {err}", site.rva))?;
        }

        let shadow_stubs: [unsafe extern "C" fn(); 2] =
            [pegasus_ws_shadow_view_r12, pegasus_ws_shadow_view_r15];
        for (site, stub_fn) in spec.shadow_views.iter().zip(shadow_stubs) {
            let jmp_bytes = encode_indirect_jmp(stub_fn as usize);
            // SAFETY: Verified instruction replacement site for per-worker shadow views.
            unsafe { pegasus_loader::call_stub(img.rva(site.rva), site.old, &jmp_bytes) }.map_err(
                |err| format!("shadow-view stub failed at title+{:#x}: {err}", site.rva),
            )?;
        }
    }

    // SAFETY: Direct call site patched to reset overflow cells after title clears a state record.
    unsafe {
        pegasus_loader::call_after(
            img.rva(spec.track_made.rva),
            &spec.track_made.bytes,
            reset_overflow_track_cells,
            0,
        )
    }
    .map_err(|err| {
        format!(
            "state-record reset hook failed at title+{:#x}: {err}",
            spec.track_made.rva
        )
    })?;

    // Commit slot bitmask (8-bit legacy path for <= 8 workers; wide atomic u32 slot
    // allocator + 12-slot-safe `0x1475e7eb8` tracker trampoline for 9..=12 workers),
    // render-phase entry detour, async-compute disable, and final worker count.
    if worker_count <= LEGACY_MAX_SLOT_MASK_WORKERS {
        let slot_mask = ((1u32 << worker_count) - 1) as u8;
        apply_patch(
            "context slot bitmask",
            spec.context_slots.rva,
            spec.context_slots.old,
            &patch_tail_bytes(&spec.context_slots, &[slot_mask]),
        )?;
    } else {
        WIDE_CONTEXT_SLOT_MASK.store((1u32 << worker_count) - 1, Ordering::Release);
        WIDE_TRACKER_MASK.store(NATIVE_TRACKER_MASK, Ordering::Release);
        apply_patch(
            "context slot bitmask (wide sentinel)",
            spec.context_slots.rva,
            spec.context_slots.old,
            &patch_tail_bytes(&spec.context_slots, &[0xFF]),
        )?;
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let acq_jmp =
                encode_indirect_jmp(pegasus_ws_wide_slot_acquire_shim as *const () as usize);
            // SAFETY: Byte-verified inline 49-byte `0x1475ddb7c` acquire loop before startup.
            unsafe {
                pegasus_loader::call_stub(
                    img.rva(spec.context_slot_acquire.rva),
                    spec.context_slot_acquire.old,
                    &acq_jmp,
                )
            }
            .map_err(|err| format!("wide context slot acquire stub failed: {err}"))?;

            let mut rel_patch = vec![0x90u8; spec.context_slot_release.old.len()];
            rel_patch[..14].copy_from_slice(&encode_indirect_jmp(
                pegasus_ws_wide_slot_release_shim as *const () as usize,
            ));
            apply_patch(
                "wide context slot release",
                spec.context_slot_release.rva,
                spec.context_slot_release.old,
                &rel_patch,
            )?;

            let mut trk_acq_patch = vec![0x90u8; spec.tracker_acquire.old.len()];
            trk_acq_patch[..14].copy_from_slice(&encode_indirect_jmp(
                pegasus_ws_wide_tracker_acquire_shim as *const () as usize,
            ));
            apply_patch(
                "wide 12-slot tracker acquire",
                spec.tracker_acquire.rva,
                spec.tracker_acquire.old,
                &trk_acq_patch,
            )?;

            let mut trk_rel_patch = vec![0x90u8; spec.tracker_release.old.len()];
            trk_rel_patch[..14].copy_from_slice(&encode_indirect_jmp(
                pegasus_ws_wide_tracker_release_shim as *const () as usize,
            ));
            apply_patch(
                "wide 12-slot tracker release",
                spec.tracker_release.rva,
                spec.tracker_release.old,
                &trk_rel_patch,
            )?;
        }
    }
    apply_detour(
        "frame_run_render_phases",
        spec.run_phases,
        hook_run_phases as *const () as usize,
        &RUN_PHASES_ORIG,
    )?;
    apply_patch(
        "async compute toggle",
        spec.async_compute.rva,
        spec.async_compute.old,
        &patch_tail_bytes(&spec.async_compute, &[0]),
    )?;
    apply_patch(
        "recording worker count",
        spec.count.rva,
        spec.count.old,
        &patch_tail_bytes(&spec.count, &(worker_count as u32).to_le_bytes()),
    )?;

    Ok(spec.replay.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_jmp_encodes_rip_relative_ff25_and_target() {
        let addr = 0x0000_7FF6_1234_5678usize;
        let bytes = encode_indirect_jmp(addr);
        assert_eq!(&bytes[..6], &[0xFF, 0x25, 0, 0, 0, 0]);
        assert_eq!(
            u64::from_le_bytes(bytes[6..14].try_into().unwrap()),
            addr as u64
        );
    }

    #[test]
    fn overflow_track_cells_isolate_records_and_reset_cleanly() {
        let rec_a = 0x1000_0000usize;
        let rec_b = 0x2000_0000usize;
        let cell_a5_0 = resolve_overflow_track_cell(rec_a, 5, 0);
        let cell_a5_1 = resolve_overflow_track_cell(rec_a, 5, 1);
        let cell_b5_0 = resolve_overflow_track_cell(rec_b, 5, 0);
        // SAFETY: Returned pointers reference `'static` leaked `AtomicU64` arrays.
        unsafe {
            (*cell_a5_0).store(0xAAAA, Ordering::Relaxed);
            (*cell_a5_1).store(0xBBBB, Ordering::Relaxed);
            (*cell_b5_0).store(0xCCCC, Ordering::Relaxed);
            reset_overflow_track_cells(rec_a, 0);
            assert_eq!((*cell_a5_0).load(Ordering::Relaxed), 0);
            assert_eq!((*cell_a5_1).load(Ordering::Relaxed), 0);
            assert_eq!((*cell_b5_0).load(Ordering::Relaxed), 0xCCCC);
        }
        // Verify widened slots 8..11 (for 10..12 workers) map to distinct cells without aliasing.
        let rec_c = 0x3000_0000usize;
        let ptrs: Vec<usize> = (5..WIDE_MAX_WORKERS)
            .flat_map(|slot| [0usize, 1].map(move |field| (slot, field)))
            .map(|(slot, field)| resolve_overflow_track_cell(rec_c, slot, field) as usize)
            .collect();
        let unique: std::collections::HashSet<usize> = ptrs.iter().copied().collect();
        assert_eq!(unique.len(), OVERFLOW_CELL_SLOTS);
    }

    #[test]
    fn default_worker_scaling_avoids_oversubscription_and_scales_cleanly_across_topologies() {
        // Small / non-HT uniform CPUs (4C/4T, 6C/6T): stay at stock 5 workers.
        assert_eq!(default_workers_for_host(4, 4, true, 12), 5);
        assert_eq!(default_workers_for_host(6, 6, true, 12), 5);
        // 7-9T / 8C non-HT: cap cleanly below logical CPUs.
        assert_eq!(default_workers_for_host(7, 7, true, 12), 6);
        assert_eq!(default_workers_for_host(4, 8, true, 12), 7);
        assert_eq!(default_workers_for_host(8, 8, true, 12), 7);
        // Core Ultra 5 225F (6P+4E unlocked = 10C/10T non-HT): 7 workers (leaves 3 cores
        // for TitleMain, PegasusSubmit, and Pool 0/1 instead of oversubscribing to 10!).
        assert_eq!(default_workers_for_host(10, 10, true, 12), 7);
        // 6C/12T and Core Ultra 5 245K (14C/14T): 8 workers.
        assert_eq!(default_workers_for_host(6, 12, true, 12), 8);
        assert_eq!(default_workers_for_host(14, 14, true, 12), 8);
        // 8C/16T (Ryzen 7 7800X3D, Ryzen 9 7950X3D CCD0, i9-14900K 8P/16T): optimal 8 workers.
        assert_eq!(default_workers_for_host(8, 16, true, 12), 8);
        // 10C/20T wide: 10 workers.
        assert_eq!(default_workers_for_host(10, 20, true, 12), 10);
        // Core Ultra 7 265K (20C/20T), Core Ultra 9 285K (24C/24T), 12C/24T, 16C/32T: 12 workers.
        assert_eq!(default_workers_for_host(20, 20, true, 12), 12);
        assert_eq!(default_workers_for_host(24, 24, true, 12), 12);
        assert_eq!(default_workers_for_host(12, 24, true, 12), 12);
        assert_eq!(default_workers_for_host(16, 32, true, 12), 12);
        // Kill-switch PEGASUS_OPT_WIDE_WORKERS=0 caps defaults at 8 on wide CPUs while
        // preserving small-CPU protection.
        assert_eq!(default_workers_for_host(16, 32, false, 12), 8);
        assert_eq!(default_workers_for_host(6, 6, false, 12), 5);
        assert_eq!(default_workers_for_host(10, 10, false, 12), 7);
    }

    #[test]
    fn wide_context_slot_and_tracker_allocators_cover_12_workers_cleanly() {
        WIDE_CONTEXT_SLOT_MASK.store((1u32 << 12) - 1, Ordering::Release);
        let mut acquired = Vec::new();
        for _ in 0..12 {
            let s = wide_context_slot_acquire();
            assert!((0..12).contains(&s));
            acquired.push(s);
        }
        assert_eq!(wide_context_slot_acquire(), -1);
        let uniq: std::collections::HashSet<i32> = acquired.iter().copied().collect();
        assert_eq!(uniq.len(), 12);
        for s in acquired {
            wide_context_slot_release(s);
        }
        assert_eq!(
            WIDE_CONTEXT_SLOT_MASK.load(Ordering::Acquire),
            (1u32 << 12) - 1
        );

        WIDE_TRACKER_MASK.store(NATIVE_TRACKER_MASK, Ordering::Release);
        let mut trk = Vec::new();
        for _ in 0..12 {
            let s = wide_tracker_acquire_slot();
            assert!(s < 12);
            trk.push(s);
        }
        for s in trk {
            wide_tracker_release_slot(s);
        }
        assert_eq!(
            WIDE_TRACKER_MASK.load(Ordering::Acquire),
            NATIVE_TRACKER_MASK
        );
    }
}
