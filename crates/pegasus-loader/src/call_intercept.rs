//! Register-preserving Win64 call-site and function-entry interception thunks.
//!
//! Emits compact x86-64 machine code on near executable pages that saves all
//! volatile GPRs, `RFLAGS`, and `XMM0..XMM5`, invokes a Rust `Before` observer
//! with a mutable pointer to [`Regs`], restores machine state identically, and
//! resumes execution at the hooked target (optionally replacing [`Regs::ret`]
//! with an [`after_stub`] to observe the function's return value).
//!
//! Small hooks in the title's code: a `call rel32` redirected to a thunk
//! (call-site redirect), or a function entry turned into a jump to one
//! (entry hook), adapted from GPL-3.0 open-source community work (see NOTICE).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory as win_mem;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Register word stored in a saved Win64 volatile frame.
type RegVal = u64;

/// Volatile GPR frame pushed onto the stack by the pre-call trampoline, ordered
/// from lowest stack address to highest; `ret` aliases the return address slot.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VolatileFrame {
    pub r11: RegVal,
    pub r10: RegVal,
    pub r9: RegVal,
    pub r8: RegVal,
    pub rdx: RegVal,
    pub rcx: RegVal,
    pub rax: RegVal,
    pub flags: RegVal,
    pub ret: RegVal,
}

/// Public alias preserving the legacy register-frame name for downstream hooks.
pub type Regs = VolatileFrame;

/// Callback invoked before the target code runs with full access to saved volatile state.
pub type Before = unsafe extern "C" fn(*mut VolatileFrame);

/// Callback invoked when a function whose return address was swapped with [`after_stub`] returns.
/// Receives `(return_rax, out_real_rip)`.
pub type After = unsafe extern "C" fn(RegVal, *mut RegVal);

/// Minimal x86-64 instruction encoder for Win64 ABI trampolines.
struct X64Asm {
    buf: Vec<u8>,
}

impl X64Asm {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(128),
        }
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    fn push_volatile_gprs_and_flags(&mut self) {
        // pushfq; push rax; push rcx; push rdx; push r8; push r9; push r10; push r11
        self.emit(&[
            0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
        ]);
    }

    fn pop_volatile_gprs_and_flags(&mut self) {
        // pop r11; pop r10; pop r9; pop r8; pop rdx; pop rcx; pop rax; popfq
        self.emit(&[
            0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D,
        ]);
    }

    fn sub_rsp_i32(&mut self, amount: u32) {
        self.emit(&[0x48, 0x81, 0xEC]);
        self.emit(&amount.to_le_bytes());
    }

    fn add_rsp_i32(&mut self, amount: u32) {
        self.emit(&[0x48, 0x81, 0xC4]);
        self.emit(&amount.to_le_bytes());
    }

    fn save_xmm_at_rsp(&mut self, reg_idx: u8, disp8: u8) {
        // movdqu [rsp + disp8], xmmN
        self.emit(&[0xF3, 0x0F, 0x7F, 0x44 | (reg_idx << 3), 0x24, disp8]);
    }

    fn load_xmm_from_rsp(&mut self, reg_idx: u8, disp8: u8) {
        // movdqu xmmN, [rsp + disp8]
        self.emit(&[0xF3, 0x0F, 0x6F, 0x44 | (reg_idx << 3), 0x24, disp8]);
    }

    fn lea_rcx_rsp_disp32(&mut self, disp: u32) {
        self.emit(&[0x48, 0x8D, 0x8C, 0x24]);
        self.emit(&disp.to_le_bytes());
    }

    fn call_abs64_via_rax(&mut self, target_fn: usize) {
        self.emit(&[0x48, 0xB8]);
        self.emit(&(target_fn as u64).to_le_bytes());
        self.emit(&[0xFF, 0xD0]);
    }

    fn jmp_abs64_rip_indirect(&mut self, dest: usize) {
        self.emit(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        self.emit(&(dest as u64).to_le_bytes());
    }

    fn finish(self) -> Vec<u8> {
        let Self { buf } = self;
        buf
    }
}

/// Checks whether the first 5 bytes of `bytes` at address `call_va` encode `call callee_va`.
pub fn is_call_to(bytes: &[u8], call_va: usize, callee_va: usize) -> bool {
    if bytes.len() < 5 || bytes[0] != 0xE8 {
        return false;
    }
    let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    let dest = (call_va as i64)
        .wrapping_add(5)
        .wrapping_add(i64::from(rel)) as usize;
    dest == callee_va
}

fn assemble_before_trampoline(observer: usize, prologue: &[u8], resume_va: usize) -> Vec<u8> {
    // On entry after CALL/JMP: rsp is 8-mod-16 (return addr at [rsp]).
    // Pushing 8 qwords (64B) keeps rsp 8-mod-16; subtracting 0x88 (32B shadow + 96B XMM0..5 + 8B align)
    // aligns rsp to 16 bytes before invoking `observer(rcx = &Regs)`.
    let mut asm = X64Asm::new();
    asm.push_volatile_gprs_and_flags();
    asm.sub_rsp_i32(0x88);
    for reg in 0..6u8 {
        asm.save_xmm_at_rsp(reg, 0x20 + reg * 0x10);
    }
    asm.lea_rcx_rsp_disp32(0x88);
    asm.call_abs64_via_rax(observer);
    for reg in 0..6u8 {
        asm.load_xmm_from_rsp(reg, 0x20 + reg * 0x10);
    }
    asm.add_rsp_i32(0x88);
    asm.pop_volatile_gprs_and_flags();
    asm.emit(prologue);
    asm.jmp_abs64_rip_indirect(resume_va);
    asm.finish()
}

fn assemble_after_trampoline(observer: usize) -> Vec<u8> {
    // Entered via `ret` from the hooked function (rsp is 0-mod-16).
    // Reserve 8B slot for real return address, push rax, allocate 0x30 (32B shadow + 16B xmm0).
    let mut asm = X64Asm::new();
    asm.emit(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8 (slot for real rip)
    asm.emit(&[0x50]); // push rax
    asm.emit(&[0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
    asm.save_xmm_at_rsp(0, 0x20);
    asm.emit(&[0x48, 0x89, 0xC1]); // mov rcx, rax
    asm.emit(&[0x48, 0x8D, 0x54, 0x24, 0x38]); // lea rdx, [rsp + 0x38]
    asm.call_abs64_via_rax(observer);
    asm.load_xmm_from_rsp(0, 0x20);
    asm.emit(&[0x48, 0x83, 0xC4, 0x30, 0x58, 0xC3]); // add rsp, 0x30; pop rax; ret
    asm.finish()
}

fn commit_rx_page(near_va: usize, machine_code: &[u8]) -> Result<usize> {
    if machine_code.len() > 4096 {
        bail!("generated call-intercept thunk exceeds one 4 KiB page");
    }
    let page_ptr = crate::tls::near(near_va, 0)?;
    // SAFETY: `page_ptr` is a freshly allocated writable 4 KiB page.
    unsafe {
        std::ptr::copy_nonoverlapping(machine_code.as_ptr(), page_ptr, machine_code.len());
    }
    let mut prev_prot = 0u32;
    // SAFETY: seals our freshly populated page as RX and flushes icache.
    if unsafe {
        win_mem::VirtualProtect(
            page_ptr.cast(),
            4096,
            win_mem::PAGE_EXECUTE_READ,
            &mut prev_prot,
        )
    } == 0
    {
        bail!(
            "VirtualProtect(RX) failed for intercept thunk: {}",
            std::io::Error::last_os_error()
        );
    }
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), page_ptr.cast(), machine_code.len());
    }
    Ok(page_ptr as usize)
}

unsafe fn overwrite_code(dest_va: usize, payload: &[u8]) -> Result<()> {
    let mut prev_prot = 0u32;
    // SAFETY: caller guarantees `dest_va..dest_va+payload.len()` is mapped and quiescent.
    if unsafe {
        win_mem::VirtualProtect(
            dest_va as *const _,
            payload.len(),
            win_mem::PAGE_EXECUTE_READWRITE,
            &mut prev_prot,
        )
    } == 0
    {
        bail!(
            "VirtualProtect(RWX) failed at {dest_va:#x}: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: span is writable and no thread is executing it.
    unsafe {
        std::ptr::copy_nonoverlapping(payload.as_ptr(), dest_va as *mut u8, payload.len());
        win_mem::VirtualProtect(
            dest_va as *const _,
            payload.len(),
            prev_prot,
            &mut prev_prot,
        );
        FlushInstructionCache(GetCurrentProcess(), dest_va as *const _, payload.len());
    }
    Ok(())
}

fn encode_disp32(after_insn_va: usize, dest_va: usize) -> Result<[u8; 4]> {
    let delta = dest_va as i64 - after_insn_va as i64;
    i32::try_from(delta)
        .map(i32::to_le_bytes)
        .map_err(|_| anyhow::anyhow!("intercept thunk out of +/-2 GiB rel32 reach"))
}

/// Redirects a verified `call callee_va` at `call_va` through a register-preserving
/// thunk invoking `observer` prior to jumping into `callee_va`.
///
/// # Safety
/// `call_va` must point to mapped title code not yet executing.
pub unsafe fn redirect_call(call_va: usize, callee_va: usize, observer: Before) -> Result<()> {
    // SAFETY: mapped 5-byte call instruction by caller contract.
    let existing = unsafe { std::slice::from_raw_parts(call_va as *const u8, 5) };
    if !is_call_to(existing, call_va, callee_va) {
        bail!("instruction at {call_va:#x} ({existing:02x?}) is not call {callee_va:#x}");
    }
    let thunk_va = commit_rx_page(
        call_va,
        &assemble_before_trampoline(observer as usize, &[], callee_va),
    )?;
    let disp = encode_disp32(call_va + 5, thunk_va)?;
    let call_insn = [0xE8, disp[0], disp[1], disp[2], disp[3]];
    // SAFETY: forwards caller contract to `overwrite_code`.
    unsafe { overwrite_code(call_va, &call_insn) }
}

/// Hooks function entry `entry_va` (verified against `expected_prologue`, at least 5 bytes)
/// by replacing the prologue with a jump to a register-preserving thunk that runs
/// `observer`, executes the displaced bytes, and continues at `entry_va + expected_prologue.len()`.
///
/// # Safety
/// `entry_va` must be mapped code with no branch targeting the interior of `expected_prologue`
/// and no active execution while patching.
pub unsafe fn hook_entry(
    entry_va: usize,
    expected_prologue: &[u8],
    observer: Before,
) -> Result<()> {
    let min_jump_len = 5usize;
    if expected_prologue.len() < min_jump_len {
        bail!(
            "entry prologue length {} is shorter than a 5-byte jump",
            expected_prologue.len()
        );
    }
    // SAFETY: mapped function prologue by caller contract.
    let existing =
        unsafe { std::slice::from_raw_parts(entry_va as *const u8, expected_prologue.len()) };
    if existing != expected_prologue {
        bail!(
            "entry bytes at {entry_va:#x} ({existing:02x?}) do not match {expected_prologue:02x?}"
        );
    }
    let thunk_va = commit_rx_page(
        entry_va,
        &assemble_before_trampoline(
            observer as usize,
            expected_prologue,
            entry_va + expected_prologue.len(),
        ),
    )?;
    let disp = encode_disp32(entry_va + 5, thunk_va)?;
    let mut patch_buf = vec![0x90u8; expected_prologue.len()];
    patch_buf[0] = 0xE9;
    patch_buf[1..5].copy_from_slice(&disp);
    // SAFETY: forwards caller contract to `overwrite_code`.
    unsafe { overwrite_code(entry_va, &patch_buf) }
}

/// Verifies that bytes at `patch_va` match `expected_bytes`, then overwrites them with `replacement`.
///
/// # Safety
/// `patch_va` must be mapped quiescent code with room for `expected_bytes.len()` and `replacement.len()`.
pub unsafe fn patch_bytes(
    patch_va: usize,
    expected_bytes: &[u8],
    replacement: &[u8],
) -> Result<()> {
    // SAFETY: mapped code by caller contract.
    let existing =
        unsafe { std::slice::from_raw_parts(patch_va as *const u8, expected_bytes.len()) };
    if existing != expected_bytes {
        bail!(
            "bytes at {patch_va:#x} ({existing:02x?}) do not match expected {expected_bytes:02x?}"
        );
    }
    // SAFETY: forwards caller contract to `overwrite_code`.
    unsafe { overwrite_code(patch_va, replacement) }
}

/// Returns (creating once and caching) the executable stub address for an [`After`] handler.
pub fn after_stub(exit_cb: After) -> Result<usize> {
    static CACHE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    static HINT_VA: AtomicUsize = AtomicUsize::new(0);

    let key = exit_cb as usize;
    let mut entries = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&(_, cached_va)) = entries.iter().find(|&&(fn_va, _)| fn_va == key) {
        return Ok(cached_va);
    }
    let anchor = match HINT_VA.load(Ordering::Relaxed) {
        0 => key,
        prev => prev,
    };
    let stub_va = commit_rx_page(anchor, &assemble_after_trampoline(key))?;
    HINT_VA.store(stub_va, Ordering::Relaxed);
    entries.push((key, stub_va));
    Ok(stub_va)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    static CALL_LOG: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static ENTRY_LOG: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static EXIT_LOG: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    static EXIT_STUB_VA: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn weighted_sum(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a * 10_000 + b * 1_000 + c * 100 + d
    }

    unsafe extern "C" fn capture_call(regs: *mut Regs) {
        // SAFETY: trampoline passes a valid stack pointer to `Regs`.
        let snapshot = unsafe { *regs };
        CALL_LOG.lock().unwrap().push(snapshot);
    }

    thread_local! {
        static SAVED_RETS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn hijack_entry_return(regs: *mut Regs) {
        // SAFETY: trampoline passes a valid mutable `Regs`.
        let frame = unsafe { &mut *regs };
        ENTRY_LOG.lock().unwrap().push(*frame);
        SAVED_RETS.with(|stk| stk.borrow_mut().push(frame.ret));
        frame.ret = EXIT_STUB_VA.load(Ordering::Relaxed) as u64;
    }

    unsafe extern "C" fn capture_exit(ret_val: u64, out_rip: *mut u64) {
        let orig_rip = SAVED_RETS
            .with(|stk| stk.borrow_mut().pop())
            .expect("matching saved return address");
        EXIT_LOG.lock().unwrap().push((ret_val, orig_rip));
        // SAFETY: `after_stub` reserves a valid qword return slot on the stack.
        unsafe { *out_rip = orig_rip };
    }

    #[test]
    fn recognizes_direct_e8_call_targets() {
        let call_va = 0x1_4001_2000usize;
        let callee_va = 0x1_4001_2090usize;
        let disp = ((callee_va - (call_va + 5)) as i32).to_le_bytes();
        let bytes = [0xE8, disp[0], disp[1], disp[2], disp[3]];
        assert!(is_call_to(&bytes, call_va, callee_va));
        assert!(!is_call_to(&bytes, call_va, callee_va + 4));
        assert!(!is_call_to(
            &[0xE9, disp[0], disp[1], disp[2], disp[3]],
            call_va,
            callee_va
        ));
        assert!(!is_call_to(&bytes[..4], call_va, callee_va));
    }

    #[test]
    fn redirect_call_observes_win64_args_without_clobbering_result() {
        let callee_va = weighted_sum as *const () as usize;
        // sub rsp, 0x28; call callee; add rsp, 0x28; ret
        let mut stub = [
            0x48u8, 0x83, 0xEC, 0x28, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xC3,
        ];
        let page_ptr = crate::tls::near(callee_va, 0).unwrap();
        let wrapper_va = page_ptr as usize;
        let call_site_va = wrapper_va + 4;
        stub[5..9].copy_from_slice(&encode_disp32(call_site_va + 5, callee_va).unwrap());

        // SAFETY: populates and marks a private test page executable.
        unsafe {
            std::ptr::copy_nonoverlapping(stub.as_ptr(), page_ptr, stub.len());
            let mut prev = 0u32;
            win_mem::VirtualProtect(page_ptr.cast(), 4096, win_mem::PAGE_EXECUTE_READ, &mut prev);
            FlushInstructionCache(GetCurrentProcess(), page_ptr.cast(), stub.len());

            assert!(redirect_call(call_site_va, callee_va + 2, capture_call).is_err());
            redirect_call(call_site_va, callee_va, capture_call).unwrap();

            let wrapper: extern "C" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(wrapper_va);
            CALL_LOG.lock().unwrap().clear();
            assert_eq!(wrapper(3, 4, 5, 6), 34_506);
            assert_eq!(wrapper(7, 8, 9, 1), 78_901);
        }

        let captured = CALL_LOG.lock().unwrap().clone();
        assert_eq!(captured.len(), 2);
        assert_eq!(
            (
                captured[0].rcx,
                captured[0].rdx,
                captured[0].r8,
                captured[0].r9
            ),
            (3, 4, 5, 6)
        );
        assert_eq!(captured[0].ret as usize, call_site_va + 5);
        assert_eq!((captured[1].rcx, captured[1].r9), (7, 1));
    }

    #[test]
    fn hook_entry_and_after_stub_observe_entry_args_and_return_value() {
        // push rbx; push rbp; sub rsp, 0x28 | lea rax, [rcx+rdx] | add rsp, 0x28; pop rbp; pop rbx; ret
        let entry_bytes = [0x53u8, 0x55, 0x48, 0x83, 0xEC, 0x28];
        let mut fn_code = entry_bytes.to_vec();
        fn_code.extend_from_slice(&[
            0x48, 0x8D, 0x04, 0x11, 0x48, 0x83, 0xC4, 0x28, 0x5D, 0x5B, 0xC3,
        ]);
        let fn_va = commit_rx_page(capture_call as *const () as usize, &fn_code).unwrap();
        EXIT_STUB_VA.store(after_stub(capture_exit).unwrap(), Ordering::Relaxed);

        // SAFETY: tests mismatched-prologue rejection, valid hook installation, and live execution.
        unsafe {
            assert!(
                hook_entry(
                    fn_va,
                    &[0x56, 0x55, 0x48, 0x83, 0xEC, 0x28],
                    hijack_entry_return
                )
                .is_err()
            );
            assert_eq!(
                std::slice::from_raw_parts(fn_va as *const u8, entry_bytes.len()),
                &entry_bytes
            );

            hook_entry(fn_va, &entry_bytes, hijack_entry_return).unwrap();
            let func: extern "C" fn(u64, u64) -> u64 = std::mem::transmute(fn_va);
            ENTRY_LOG.lock().unwrap().clear();
            EXIT_LOG.lock().unwrap().clear();
            assert_eq!(func(19, 23), 42);
            assert_eq!(func(100, 55), 155);
        }

        let entries = ENTRY_LOG.lock().unwrap().clone();
        let exits = EXIT_LOG.lock().unwrap().clone();
        assert_eq!((entries[0].rcx, entries[0].rdx), (19, 23));
        assert_eq!(
            exits.iter().map(|&(v, _)| v).collect::<Vec<_>>(),
            vec![42, 155]
        );
        assert_eq!(exits[0].1, entries[0].ret);
    }
}
