//! Instrumented Win32 `Sleep` shim for title frame-wait attribution.
//!
//! Captures the caller's immediate x86-64 return IP before establishing a Rust
//! frame, resolves it to a main-image RVA when applicable, and delegates the
//! timed host wait through `pegasus_gpu::framewaits::title_sleep`.

#![allow(non_snake_case)]

use windows_sys::Win32::System::Threading::Sleep as win32_sleep;

use crate::{HleExport, HleModule, runtime};

/// Exported `Sleep(dwMilliseconds)` entry point.
///
/// Copies the return address at `[rsp]` into `rdx` (second Win64 integer register)
/// and tail-jumps to [`dispatch_sleep`] without altering `ecx` (`millis`).
#[unsafe(naked)]
extern "system" fn sleep_entry(_millis: u32) {
    core::arch::naked_asm!(
        "mov rdx, qword ptr [rsp]",
        "jmp {handler}",
        handler = sym dispatch_sleep,
    )
}

extern "system" fn dispatch_sleep(millis: u32, caller_ip: usize) {
    let rva = runtime::main_image()
        .and_then(|base| caller_ip.checked_sub(base))
        .unwrap_or(0);
    pegasus_gpu::framewaits::title_sleep(rva, millis, || {
        // SAFETY: Host Win32 `Sleep` takes a plain millisecond duration with no preconditions.
        unsafe { win32_sleep(millis) };
    });
}

pub(crate) fn module() -> HleModule {
    const DLL_PATTERNS: &[&str] = &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"];
    HleModule {
        name: "waits",
        dlls: DLL_PATTERNS,
        exports: vec![HleExport {
            name: "Sleep",
            address: sleep_entry as *const () as usize,
        }],
    }
}
