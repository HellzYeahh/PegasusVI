//! Instrumented Win32 `Sleep` shim for frame-wait attribution.
//!
//! Captures the immediate x86-64 return address before creating a Rust stack frame,
//! converts it into a title-image RVA when inside the main module, and delegates
//! the actual host wait to `pegasus_gpu::framewaits::title_sleep`.
#![allow(non_snake_case)]

use windows_sys::Win32::System::Threading as host_thr;

use crate::{HleExport, HleModule, runtime};

/// Exported `Sleep(dwMilliseconds)` entry point.
///
/// Loads the caller's return address from `[rsp]` into `rdx` (second Win64 integer
/// argument) and tail-jumps to [`sleep_with_return_address`] while keeping `ecx`
/// (`duration_ms`) intact.
#[unsafe(naked)]
extern "system" fn sleep_trampoline(_duration_ms: u32) {
    core::arch::naked_asm!(
        "mov rdx, qword ptr [rsp]",
        "jmp {target}",
        target = sym sleep_with_return_address,
    )
}

extern "system" fn sleep_with_return_address(duration_ms: u32, return_ip: usize) {
    let caller_rva = match runtime::main_image() {
        Some(image_base) => return_ip.checked_sub(image_base).unwrap_or(0),
        None => 0,
    };
    pegasus_gpu::framewaits::title_sleep(caller_rva, duration_ms, || {
        // SAFETY: Host Win32 `Sleep` has no memory-safety preconditions.
        unsafe { host_thr::Sleep(duration_ms) }
    });
}

pub(crate) fn module() -> HleModule {
    const WAIT_DLLS: &[&str] = &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"];
    const MODULE_NAME: &str = "waits";
    HleModule {
        name: MODULE_NAME,
        dlls: WAIT_DLLS,
        exports: vec![HleExport {
            name: "Sleep",
            address: sleep_trampoline as *const () as usize,
        }],
    }
}
