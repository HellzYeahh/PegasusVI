//! Render-state setter replay hooks for extra recording slots added beyond
//! the console build's compiled thread count.
//!
//! When a title state-setter is invoked from a non-recording thread (TLS flag
//! byte == 0), the assembly trampoline replays the call once per added slot by
//! temporarily switching the calling thread's TLS flag/index bytes, then runs
//! the original call last so the thread's own state finishes identically.
//! Dirty-flag setters instead OR their dirty bitmask into every added slot's
//! dirty words upon return.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering};

use iced_x86 as x86;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::patcher::{DetourError, install_detour};

/// Maximum number of additional recording thread slots supported for replay.
pub const MAX_ADDED: usize = 0x10;

static TLS_ARRAY_BYTE_OFF: AtomicUsize = AtomicUsize::new(0);
static TLS_FLAG_OFF: AtomicUsize = AtomicUsize::new(0);
static TLS_SLOT_IDX_OFF: AtomicUsize = AtomicUsize::new(0);
static EXTRA_SLOT_IDS: [AtomicU8; MAX_ADDED] = [const { AtomicU8::new(0) }; MAX_ADDED];
static EXTRA_SLOT_LEN: AtomicUsize = AtomicUsize::new(0);
static REPLAY_COUNTER: AtomicUsize = AtomicUsize::new(0);
static DIRTY_TABLE_PTRS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

thread_local! {
    static REENTRY_DEPTH: Cell<u32> = const { Cell::new(0) };
    static SAVED_SLOT_ID: Cell<u8> = const { Cell::new(0) };
    static TLS_SPOOFED: Cell<bool> = const { Cell::new(false) };
}

/// Per-detoured-function descriptor referenced by generated stubs (`r11` on entry).
#[repr(C)]
struct ReplayDesc {
    /// Trampoline pointer to the original title function (must remain at offset +0).
    orig_trampoline: AtomicUsize,
    /// Non-zero bitmask for dirty-only setters; zero for full replay setters.
    dirty_bits: u32,
}

fn current_tls_block_va() -> usize {
    let tls_arr: usize;
    // SAFETY: loads current thread's TEB TLS array pointer from `gs:[0x58]`.
    unsafe {
        std::arch::asm!(
            "mov {out}, gs:[0x58]",
            out = out(reg) tls_arr,
            options(nostack, readonly, preserves_flags)
        );
    }
    // SAFETY: reads the title's static TLS block pointer at the configured slot byte offset.
    unsafe { ((tls_arr + TLS_ARRAY_BYTE_OFF.load(Ordering::Relaxed)) as *const usize).read() }
}

extern "C" fn replay_prepare(desc: *const ReplayDesc) -> u32 {
    // SAFETY: `desc` points to a leaked `ReplayDesc` allocated by `replay_install`.
    if unsafe { (*desc).dirty_bits } != 0 {
        return 0;
    }
    let prev_depth = REENTRY_DEPTH.get();
    REENTRY_DEPTH.set(prev_depth + 1);
    if prev_depth != 0 {
        return 0;
    }
    EXTRA_SLOT_LEN.load(Ordering::Relaxed) as u32
}

extern "C" fn replay_select_slot(_desc: *const ReplayDesc, remaining: u32) {
    let total = EXTRA_SLOT_LEN.load(Ordering::Relaxed);
    let Some(slot_pos) = total.checked_sub(remaining as usize) else {
        return;
    };
    let blk = current_tls_block_va();
    // SAFETY: modifies the calling thread's own title TLS flag and index bytes.
    unsafe {
        let idx_ptr = (blk + TLS_SLOT_IDX_OFF.load(Ordering::Relaxed)) as *mut u8;
        if slot_pos == 0 {
            SAVED_SLOT_ID.set(idx_ptr.read());
            TLS_SPOOFED.set(true);
            REPLAY_COUNTER.fetch_add(1, Ordering::Relaxed);
        }
        idx_ptr.write(EXTRA_SLOT_IDS[slot_pos].load(Ordering::Relaxed));
        ((blk + TLS_FLAG_OFF.load(Ordering::Relaxed)) as *mut u8).write(1);
    }
}

extern "C" fn replay_restore_tls(_desc: *const ReplayDesc) {
    if !TLS_SPOOFED.replace(false) {
        return;
    }
    let blk = current_tls_block_va();
    // SAFETY: restores the calling thread's original TLS flag and index bytes.
    unsafe {
        ((blk + TLS_SLOT_IDX_OFF.load(Ordering::Relaxed)) as *mut u8).write(SAVED_SLOT_ID.get());
        ((blk + TLS_FLAG_OFF.load(Ordering::Relaxed)) as *mut u8).write(0);
    }
}

extern "C" fn replay_finish(desc: *const ReplayDesc) {
    // SAFETY: `desc` points to a leaked `ReplayDesc`.
    let mask = unsafe { (*desc).dirty_bits };
    if mask == 0 {
        REENTRY_DEPTH.set(REENTRY_DEPTH.get() - 1);
        return;
    }
    let count = EXTRA_SLOT_LEN.load(Ordering::Acquire);
    for slot_atom in &EXTRA_SLOT_IDS[..count] {
        let slot_idx = usize::from(slot_atom.load(Ordering::Relaxed)) + 1;
        for row_ptr in &DIRTY_TABLE_PTRS {
            let word_va = row_ptr.load(Ordering::Relaxed) + slot_idx * 4;
            // SAFETY: caller guarantees `DIRTY_TABLE_PTRS` point to live per-slot u32 arrays.
            unsafe {
                (*(word_va as *const AtomicU32)).fetch_or(mask, Ordering::Relaxed);
            }
        }
    }
}

macro_rules! replay_call_orig {
    (emit) => {
        "
        lea rsi, qword ptr [rbp + 0x30]
        lea rdi, qword ptr [rsp + 0x20]
        mov ecx, 0x8
        rep movsq                     # copy 8 caller stack args into callee arg area
        mov rcx, qword ptr [rsp + 0x68]
        mov rdx, qword ptr [rsp + 0x70]
        mov r8,  qword ptr [rsp + 0x78]
        mov r9,  qword ptr [rsp + 0x80]
        mov r10, qword ptr [rsp + 0x88]
        movaps xmm0, xmmword ptr [rsp + 0xA0]
        movaps xmm1, xmmword ptr [rsp + 0xB0]
        movaps xmm2, xmmword ptr [rsp + 0xC0]
        movaps xmm3, xmmword ptr [rsp + 0xD0]
        call qword ptr [r14]
        "
    };
}

core::arch::global_asm!(
    core::concat!(
        "
        .globl pegasus_slot_replay_trampoline
        .def pegasus_slot_replay_trampoline; .scl 2; .type 32; .endef
        .seh_proc pegasus_slot_replay_trampoline
    pegasus_slot_replay_trampoline:
        mov rax, qword ptr gs:[0x58]
        add rax, qword ptr [rip + {tls_off}]
        mov rax, qword ptr [rax + 0]
        add rax, qword ptr [rip + {flag_off}]
        cmp byte ptr [rax + 0], 0
        je 20f
        jmp qword ptr [r11 + 0]
    20:
        push rbp                      # establish frame pointer over caller stack args
        .seh_pushreg rbp              # unwind record: rbp
        mov rbp, rsp                  # [rbp+0x30] = 5th stack arg
        .seh_setframe rbp, 0          # unwind frame anchored at rbp
        push r14                      # callee-saved desc pointer
        .seh_pushreg r14
        push r13                      # callee-saved replay loop counter
        .seh_pushreg r13
        push rsi                      # callee-saved arg copy source
        .seh_pushreg rsi              # unwind record: rsi
        push rdi                      # callee-saved arg copy dest
        .seh_pushreg rdi              # unwind record: rdi
        sub rsp, 0x110                # 16B-aligned local spill + 8 stack-arg copy area
        .seh_stackalloc 0x110
        .seh_endprologue              # end Win64 SEH prologue
        mov qword ptr [rsp + 0x68], rcx
        mov qword ptr [rsp + 0x70], rdx
        mov qword ptr [rsp + 0x78], r8
        mov qword ptr [rsp + 0x80], r9
        mov qword ptr [rsp + 0x88], r10
        movaps xmmword ptr [rsp + 0xA0], xmm0
        movaps xmmword ptr [rsp + 0xB0], xmm1
        movaps xmmword ptr [rsp + 0xC0], xmm2
        movaps xmmword ptr [rsp + 0xD0], xmm3
        mov r14, r11
        mov rcx, r14
        call {on_prepare}
        mov r13d, eax
    21:
        test r13d, r13d
        jz 22f
        mov rcx, r14
        mov edx, r13d
        call {on_select}
        ",
        replay_call_orig!(emit),
        "
        sub r13d, 1
        jmp 21b
    22:
        mov rcx, r14
        call {on_restore}
        ",
        replay_call_orig!(emit),
        "
        mov qword ptr [rsp + 0x90], rax
        movaps xmmword ptr [rsp + 0xE0], xmm0
        mov rcx, r14
        call {on_finish}
        mov rax, qword ptr [rsp + 0x90]
        movaps xmm0, xmmword ptr [rsp + 0xE0]
        add rsp, 0x110
        pop rdi                       # restore callee-saved rdi
        pop rsi                       # restore callee-saved rsi
        pop r13                       # restore callee-saved r13
        pop r14                       # restore callee-saved r14
        pop rbp                       # restore caller frame pointer
        ret
        .seh_endproc                  # end SEH unwind span
        "
    ),
    tls_off = sym TLS_ARRAY_BYTE_OFF,
    flag_off = sym TLS_FLAG_OFF,
    on_prepare = sym replay_prepare,
    on_select = sym replay_select_slot,
    on_restore = sym replay_restore_tls,
    on_finish = sym replay_finish,
);

unsafe extern "C" {
    fn pegasus_slot_replay_trampoline();
}

/// Decodes at least 5 leading bytes of `[fn_start, fn_end)` for detouring,
/// gathering RIP-relative / `call rel32` displacement offsets and rejecting
/// any function whose body branches back into the displaced prefix.
unsafe fn extract_relocatable_prologue(
    fn_start: usize,
    fn_end: usize,
) -> Option<(Vec<u8>, Vec<usize>)> {
    // SAFETY: `[fn_start, fn_end)` is a mapped function range by caller contract.
    let bytes = unsafe { std::slice::from_raw_parts(fn_start as *const u8, fn_end - fn_start) };
    let mut dec = x86::Decoder::with_ip(64, bytes, fn_start as u64, x86::DecoderOptions::NONE);
    let mut prefix_len = 0usize;
    let mut disp_offsets = Vec::new();

    while prefix_len < 5 {
        let inst = dec.decode();
        if inst.is_invalid() {
            return None;
        }
        let consts = dec.get_constant_offsets(&inst);
        match inst.flow_control() {
            x86::FlowControl::Next => {
                if inst.is_ip_rel_memory_operand() {
                    if consts.displacement_size() != 4 {
                        return None;
                    }
                    disp_offsets.push(prefix_len + consts.displacement_offset());
                }
            }
            x86::FlowControl::Call if inst.len() == 5 && bytes[prefix_len] == 0xE8 => {
                disp_offsets.push(prefix_len + 1);
            }
            _ => return None,
        }
        prefix_len += inst.len();
    }

    while dec.can_decode() {
        let inst = dec.decode();
        if inst.is_invalid() {
            break;
        }
        if matches!(
            inst.flow_control(),
            x86::FlowControl::ConditionalBranch | x86::FlowControl::UnconditionalBranch
        ) {
            let dest = inst.near_branch_target() as usize;
            if dest > fn_start && dest < fn_start + prefix_len {
                return None;
            }
        }
    }

    Some((bytes[..prefix_len].to_vec(), disp_offsets))
}

/// Installs a detour on `[fn_va, fn_end)` after auto-decoding its relocatable prologue.
///
/// # Safety
/// `[fn_va, fn_end)` must be a mapped quiescent function; `hook_va` must match its ABI.
pub unsafe fn detour_found(
    fn_va: usize,
    fn_end: usize,
    hook_va: usize,
    orig_slot: &AtomicUsize,
) -> Result<(), crate::patcher::DetourError> {
    // SAFETY: forwards caller contract to prologue decoder and detour installer.
    unsafe {
        let Some((prologue, rels)) = extract_relocatable_prologue(fn_va, fn_end) else {
            return Err(DetourError::OtherCode(fn_va));
        };
        install_detour(fn_va, &prologue, &rels, hook_va, orig_slot)
    }
}

/// Configures the TLS array index and intra-block offsets of the recording flag and slot index bytes.
pub fn replay_bytes(slot_index: u32, flag_offset: usize, index_offset: usize) {
    TLS_ARRAY_BYTE_OFF.store(slot_index as usize * 8, Ordering::Relaxed);
    TLS_FLAG_OFF.store(flag_offset, Ordering::Relaxed);
    TLS_SLOT_IDX_OFF.store(index_offset, Ordering::Relaxed);
}

/// Registers the slot index bytes of dynamically added recording threads.
pub fn replay_for(extra_slots: &[u8]) {
    let clamped = extra_slots.len().min(MAX_ADDED);
    for idx in 0..clamped {
        EXTRA_SLOT_IDS[idx].store(extra_slots[idx], Ordering::Relaxed);
    }
    EXTRA_SLOT_LEN.store(clamped, Ordering::Release);
}

/// Registers base addresses of the three per-slot dirty-bitmask rows.
pub fn replay_dirty(dirty_rows: [usize; 3]) {
    for (slot, addr) in DIRTY_TABLE_PTRS.iter().zip(dirty_rows) {
        slot.store(addr, Ordering::Relaxed);
    }
}

/// Returns total number of setter calls replayed across extra slots since launch.
pub fn replays_done() -> usize {
    REPLAY_COUNTER.load(Ordering::Relaxed)
}

/// Detours each `(start_va, end_va, dirty_mask)` function through its generated
/// replay loader stub. Returns any functions that failed to install along with the reason.
///
/// # Safety
/// Every `(start_va, end_va)` range must describe a mapped quiescent title function;
/// `replay_bytes` must be configured prior to calling.
pub unsafe fn replay_install(targets: &[(usize, usize, u32)]) -> Vec<(usize, DetourError)> {
    const LOADER_STRIDE: usize = 24;
    let descs: &'static [ReplayDesc] = Box::leak(
        targets
            .iter()
            .map(|&(_, _, dirty_bits)| ReplayDesc {
                orig_trampoline: AtomicUsize::new(0),
                dirty_bits,
            })
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );

    let alloc_len = (targets.len() * LOADER_STRIDE).max(1);
    // SAFETY: allocates a private RW page block for per-function loader stubs.
    let stub_base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            alloc_len,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    } as usize;
    if stub_base == 0 {
        return targets
            .iter()
            .map(|&(fn_va, _, _)| (fn_va, DetourError::NoRoom(fn_va)))
            .collect();
    }

    let tramp_va = pegasus_slot_replay_trampoline as *const () as u64;
    for (idx, desc) in descs.iter().enumerate() {
        let mut stub = [0xCCu8; LOADER_STRIDE];
        // mov r11, desc; mov rax, pegasus_slot_replay_trampoline; jmp rax
        stub[0..2].copy_from_slice(&[0x49, 0xBB]);
        stub[2..10].copy_from_slice(&(desc as *const ReplayDesc as u64).to_le_bytes());
        stub[10..12].copy_from_slice(&[0x48, 0xB8]);
        stub[12..20].copy_from_slice(&tramp_va.to_le_bytes());
        stub[20..22].copy_from_slice(&[0xFF, 0xE0]);
        // SAFETY: writes inside our newly allocated RW buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                stub.as_ptr(),
                (stub_base + idx * LOADER_STRIDE) as *mut u8,
                LOADER_STRIDE,
            );
        }
    }

    let mut prev_prot = 0u32;
    // SAFETY: marks the stub block RX and flushes icache before installing detours.
    unsafe {
        let stubs = stub_base as *const _;
        VirtualProtect(stubs, alloc_len, PAGE_EXECUTE_READ, &mut prev_prot);
        FlushInstructionCache(GetCurrentProcess(), stub_base as *const _, alloc_len);
    }

    let mut failures = Vec::new();
    for (idx, &(fn_va, fn_end, _)) in targets.iter().enumerate() {
        // SAFETY: forwards mapped function range contract.
        let outcome = unsafe {
            match extract_relocatable_prologue(fn_va, fn_end) {
                Some((pro, rels)) => install_detour(
                    fn_va,
                    &pro,
                    &rels,
                    stub_base + idx * LOADER_STRIDE,
                    &descs[idx].orig_trampoline,
                ),
                None => Err(DetourError::OtherCode(fn_va)),
            }
        };
        if let Err(err) = outcome {
            failures.push((fn_va, err));
        }
    }
    failures
}
