//! Post-call epilogue hooks for individual `call rel32` sites in title code.
//!
//! Redirects a single `E8 rel32` instruction to a generated site loader stub
//! that jumps into a shared Win64 assembly bridge. The bridge stashes the real
//! return address and `rcx` on a thread-local stack, calls the original callee
//! with unmodified arguments and stack frame, then invokes a Rust callback with
//! `(orig_rcx, user_cookie)` before returning the callee's `rax` and `xmm0`.

use std::{cell::RefCell, sync::Mutex};

use windows_sys::Win32::System::{
    Diagnostics::Debug::FlushInstructionCache,
    Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
    },
    Threading::GetCurrentProcess,
};

use crate::patcher::{DetourError, call_site};

#[derive(Clone, Copy)]
struct EpilogueHookDesc {
    target_callee: usize,
    callback: fn(usize, usize),
    user_cookie: usize,
}

#[derive(Clone, Copy)]
struct InFlightCall {
    desc_idx: usize,
    caller_rip: usize,
    saved_rcx: usize,
}

static HOOK_TABLE: Mutex<Vec<EpilogueHookDesc>> = Mutex::new(Vec::new());

thread_local! {
    static CALL_STACK: RefCell<Vec<InFlightCall>> = const { RefCell::new(Vec::new()) };
}

extern "C" fn on_call_enter(desc_idx: usize, caller_rip: usize, saved_rcx: usize) -> usize {
    CALL_STACK.with_borrow_mut(|stack| {
        stack.push(InFlightCall {
            desc_idx,
            caller_rip,
            saved_rcx,
        });
    });
    HOOK_TABLE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())[desc_idx]
        .target_callee
}

extern "C" fn on_call_exit() -> usize {
    let frame = CALL_STACK
        .with_borrow_mut(|stack| stack.pop())
        .expect("balanced epilogue hook call stack");
    let desc = HOOK_TABLE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())[frame.desc_idx];
    (desc.callback)(frame.saved_rcx, desc.user_cookie);
    frame.caller_rip
}

unsafe extern "C" {
    fn pegasus_epilogue_bridge();
}

core::arch::global_asm!(
    "
    .globl pegasus_epilogue_bridge
    .def pegasus_epilogue_bridge; .scl 2; .type 32; .endef
pegasus_epilogue_bridge:
    sub rsp, 0x98                # 16B-aligned frame: [0..0x20) shadow, [0x20..0x48) GPRs, [0x50..0x90) XMM0..3
    mov qword ptr [rsp + 0x20], rcx
    mov qword ptr [rsp + 0x28], rdx
    mov qword ptr [rsp + 0x30], r8
    mov qword ptr [rsp + 0x38], r9
    mov qword ptr [rsp + 0x40], r10
    movaps xmmword ptr [rsp + 0x50], xmm0
    movaps xmmword ptr [rsp + 0x60], xmm1
    movaps xmmword ptr [rsp + 0x70], xmm2
    movaps xmmword ptr [rsp + 0x80], xmm3
    mov r8, qword ptr [rsp + 0x20]
    mov rdx, qword ptr [rsp + 0x98]
    mov rcx, r11                 # desc_idx -> arg0
    call {on_enter}
    movaps xmm0, xmmword ptr [rsp + 0x50]
    movaps xmm1, xmmword ptr [rsp + 0x60]
    movaps xmm2, xmmword ptr [rsp + 0x70]
    movaps xmm3, xmmword ptr [rsp + 0x80]
    mov r10, qword ptr [rsp + 0x40]
    mov r9, qword ptr [rsp + 0x38]
    mov r8, qword ptr [rsp + 0x30]
    mov rdx, qword ptr [rsp + 0x28]
    mov rcx, qword ptr [rsp + 0x20]
    add rsp, 0x98
    lea r11, [rip + 3f]
    mov qword ptr [rsp], r11
    jmp rax                      # tail-transfer into original callee with untouched stack/regs
3:
    sub rsp, 0x50                # callee RET popped return addr so rsp is 16B-aligned
    mov qword ptr [rsp + 0x20], rax
    movaps xmmword ptr [rsp + 0x30], xmm0
    call {on_exit}
    mov r10, rax
    mov rax, qword ptr [rsp + 0x20]
    movaps xmm0, xmmword ptr [rsp + 0x30]
    add rsp, 0x50
    jmp r10
    ",
    on_enter = sym on_call_enter,
    on_exit = sym on_call_exit,
);

/// Hooks a single `call rel32` instruction at `call_va` (verified against `expected_call`) so
/// `on_return(orig_rcx, ctx_cookie)` executes immediately upon return from the callee.
///
/// # Safety
/// `call_va` must point to a mapped `E8 rel32` instruction matching `expected_call` whose callee
/// returns normally (no longjmp/SEH unwind past it), patched while no title code runs.
pub unsafe fn call_after(
    call_va: usize,
    expected_call: &[u8; 5],
    on_return: fn(usize, usize),
    ctx_cookie: usize,
) -> Result<(), crate::patcher::DetourError> {
    const LOADER_BYTES: usize = 24;
    let rel_disp = i32::from_le_bytes([
        expected_call[1],
        expected_call[2],
        expected_call[3],
        expected_call[4],
    ]);
    let target_callee = (call_va + 5).wrapping_add_signed(rel_disp as isize);

    let desc_idx = {
        let mut table = HOOK_TABLE
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let id = table.len();
        table.push(EpilogueHookDesc {
            target_callee,
            callback: on_return,
            user_cookie: ctx_cookie,
        });
        id
    };

    // Emit: mov r11, desc_idx; mov rax, pegasus_epilogue_bridge; jmp rax
    let mut loader = [0xCCu8; LOADER_BYTES];
    loader[0..2].copy_from_slice(&[0x49, 0xBB]);
    loader[2..10].copy_from_slice(&(desc_idx as u64).to_le_bytes());
    loader[10..12].copy_from_slice(&[0x48, 0xB8]);
    loader[12..20].copy_from_slice(&(pegasus_epilogue_bridge as *const () as u64).to_le_bytes());
    loader[20..22].copy_from_slice(&[0xFF, 0xE0]);

    // SAFETY: allocates a private executable page for the 24-byte stub and patches `call_va`.
    unsafe {
        let stub_mem = VirtualAlloc(
            std::ptr::null(),
            LOADER_BYTES,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        ) as usize;
        if stub_mem == 0 {
            return Err(DetourError::NoRoom(call_va));
        }
        std::ptr::copy_nonoverlapping(loader.as_ptr(), stub_mem as *mut u8, LOADER_BYTES);
        let mut prev = 0u32;
        let stub = stub_mem as *const _;
        VirtualProtect(stub, LOADER_BYTES, PAGE_EXECUTE_READ, &mut prev);
        FlushInstructionCache(GetCurrentProcess(), stub_mem as *const _, LOADER_BYTES);
        call_site(call_va, expected_call, stub_mem)
    }
}

#[cfg(test)]
mod epilogue_hook_tests {
    use super::call_after;
    use super::{FlushInstructionCache, GetCurrentProcess, PAGE_EXECUTE_READ, VirtualProtect};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SEEN_RCX: AtomicUsize = AtomicUsize::new(0);
    static SEEN_COOKIE: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn test_callee(a: usize, b: usize) -> usize {
        a.wrapping_mul(3).wrapping_add(b)
    }

    fn record_exit(orig_rcx: usize, cookie: usize) {
        SEEN_RCX.store(orig_rcx, Ordering::Relaxed);
        SEEN_COOKIE.store(cookie, Ordering::Relaxed);
    }

    #[test]
    fn call_after_preserves_args_return_value_and_delivers_cookie() {
        let callee_va = test_callee as *const () as usize;
        let page = crate::tls::near(callee_va, 0).expect("near page");
        let wrapper_va = page as usize;
        let site_va = wrapper_va + 4;
        let rel = i32::try_from(callee_va as i64 - (site_va + 5) as i64)
            .expect("rel32")
            .to_le_bytes();
        let expected_call = [0xE8u8, rel[0], rel[1], rel[2], rel[3]];
        let mut code = [0x90u8; 14];
        code[0..4].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
        code[4..9].copy_from_slice(&expected_call);
        code[9..14].copy_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret

        // SAFETY: allocates private executable wrapper and hooks its direct call.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            let mut prev = 0u32;
            VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut prev);
            FlushInstructionCache(GetCurrentProcess(), page.cast(), code.len());

            call_after(site_va, &expected_call, record_exit, 0xC001_CAFE).expect("hook call");
            let invoke: extern "C" fn(usize, usize) -> usize = std::mem::transmute(wrapper_va);
            SEEN_RCX.store(0, Ordering::Relaxed);
            SEEN_COOKIE.store(0, Ordering::Relaxed);
            assert_eq!(invoke(14, 5), 47);
        }
        assert_eq!(SEEN_RCX.load(Ordering::Relaxed), 14);
        assert_eq!(SEEN_COOKIE.load(Ordering::Relaxed), 0xC001_CAFE);
    }
}
