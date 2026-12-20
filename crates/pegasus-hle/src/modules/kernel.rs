//! Kernel32, Loader, Debug, Error-Handling, and UCRT runtime shims for Xbox titles.
//!
//! Overrides only the Windows APIs whose semantics differ between Xbox Series and
//! desktop PC (main-module handle identity, title-packaged DLL loading, HLE pseudo-module
//! resolution, dynamic `GetProcAddress` override interception, crash/abort diagnostics,
//! and isolated title `argc`/`argv`). All remaining Win32 exports pass through via
//! [`crate::HostPolicy`].

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{FreeLibrary as win32_free_library, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{
    LPTOP_LEVEL_EXCEPTION_FILTER, RtlCaptureStackBackTrace,
    SetUnhandledExceptionFilter as win32_set_unhandled_filter,
};
use windows_sys::Win32::System::LibraryLoader::{
    DisableThreadLibraryCalls as win32_disable_tls_calls, GetModuleFileNameA as win32_mod_name_a,
    GetModuleFileNameW as win32_mod_name_w, GetModuleHandleA as win32_mod_handle_a,
    GetModuleHandleW as win32_mod_handle_w, GetProcAddress as win32_get_proc,
    LoadLibraryExA as win32_load_lib_ex_a, LoadLibraryExW as win32_load_lib_ex_w,
};
use windows_sys::Win32::System::Threading::TerminateProcess as win32_terminate_process;

use crate::modules::files::host;
use crate::{HleExport, HleModule, HostPolicy, hle_export, registry, runtime};

const WIN32_ERR_INSUFFICIENT_BUFFER: u32 = 122;
const WIN32_ERR_MOD_NOT_FOUND: u32 = 126;
const WIN32_ERR_PROC_NOT_FOUND: u32 = 127;

/// Flags indicating a data/resource-only `LoadLibraryEx` call that executes no code:
/// `DONT_RESOLVE_DLL_REFERENCES | LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE | LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE`.
const NON_EXEC_LOAD_FLAGS: u32 = 0x01 | 0x02 | 0x20 | 0x40;

unsafe extern "C" {
    #[link_name = "exit"]
    fn host_crt_exit(status: i32) -> !;
    #[link_name = "abort"]
    fn host_crt_abort() -> !;
    #[link_name = "signal"]
    fn host_crt_signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
}

// === String, Path, and Backtrace Helpers ===

fn decode_ansi_cstr(ptr: *const u8) -> String {
    // SAFETY: Win32 caller supplies a NUL-terminated ANSI string.
    unsafe { CStr::from_ptr(ptr.cast()) }
        .to_string_lossy()
        .into_owned()
}

fn decode_wide_cstr(ptr: *const u16) -> String {
    // SAFETY: Win32 caller supplies a NUL-terminated UTF-16 string.
    unsafe {
        let mut len = 0usize;
        while *ptr.add(len) != 0 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }
}

/// Copies `src` into `dst` following Win32 `GetModuleFileName` truncation rules:
/// always writes a trailing NUL when `dst` is non-empty, and sets
/// `ERROR_INSUFFICIENT_BUFFER` + returns `dst.len()` if truncated.
fn write_win32_path_buffer<T: Copy + Default>(src: &[T], dst: &mut [T]) -> u32 {
    if dst.is_empty() {
        // SAFETY: Sets current thread's Win32 last-error code.
        unsafe { SetLastError(WIN32_ERR_INSUFFICIENT_BUFFER) };
        return 0;
    }
    let max_chars = dst.len() - 1;
    let copy_len = src.len().min(max_chars);
    dst[..copy_len].copy_from_slice(&src[..copy_len]);
    dst[copy_len] = T::default();
    if copy_len < src.len() {
        // SAFETY: Sets current thread's Win32 last-error code.
        unsafe { SetLastError(WIN32_ERR_INSUFFICIENT_BUFFER) };
        return dst.len() as u32;
    }
    copy_len as u32
}

/// Formats up to `max_frames` caller return addresses above `skip` as `module+rva`.
fn capture_symbolized_trace(skip: u32, max_frames: usize) -> String {
    let mut frames = vec![std::ptr::null_mut(); max_frames];
    // SAFETY: `frames` holds `max_frames` writable pointer slots.
    let count = unsafe {
        RtlCaptureStackBackTrace(
            skip,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    frames[..usize::from(count)]
        .iter()
        .map(|&addr| pegasus_loader::locate(addr as usize))
        .collect::<Vec<_>>()
        .join(" < ")
}

/// Returns the calling stack above the immediate HLE shim for diagnostics logs.
#[cfg(feature = "diagnostics")]
pub(crate) fn callers() -> String {
    capture_symbolized_trace(2, 12)
}

#[cfg(not(feature = "diagnostics"))]
fn callers_for_exit() -> String {
    capture_symbolized_trace(2, 12)
}

#[cfg(feature = "diagnostics")]
fn callers_for_exit() -> String {
    callers()
}

// === Module Resolution & Pseudo-Handles ===

#[inline]
fn pseudo_handle(module: &HleModule) -> *mut c_void {
    (module as *const HleModule) as *mut c_void
}

#[inline]
fn flags_execute_code(load_flags: u32) -> bool {
    (load_flags & NON_EXEC_LOAD_FLAGS) == 0
}

/// Strips directory segments and appends `.dll` when no extension dot is present,
/// matching the Windows loader's module-name normalization.
fn normalize_dll_basename(raw_path: &str) -> String {
    let leaf = raw_path.rsplit(['\\', '/']).next().unwrap_or(raw_path);
    if leaf.contains('.') {
        leaf.to_owned()
    } else {
        format!("{leaf}.dll")
    }
}

fn log_blocked_dll_once(dll_name: &str) {
    static BLOCKED: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let key = dll_name.to_ascii_lowercase();
    let mut seen = BLOCKED.lock().unwrap_or_else(|p| p.into_inner());
    if !seen.contains(&key) {
        tracing::warn!(dll = key, "kernel: blocked non-allowlisted host DLL");
        seen.push(key);
    }
}

enum ModuleResolution {
    /// Resolved to a mapped title image, an HLE pseudo-module, or a blocked failure (`null`).
    Handled(*mut c_void),
    /// Allowlisted desktop Windows DLL: forward to the real OS loader.
    DelegateToHost,
}

fn resolve_module_name(raw_name: &str, allow_dynamic_map: bool) -> ModuleResolution {
    let dll_name = normalize_dll_basename(raw_name);

    // Give the title DLL loader first chance on executable loads so concurrent threads
    // synchronize on initialization instead of picking up an unpatched DLL from disk.
    if allow_dynamic_map {
        match runtime::load_title_dll(&dll_name) {
            Ok(Some(base)) => return ModuleResolution::Handled(base as *mut c_void),
            Ok(None) => {}
            Err(reason) => {
                tracing::error!(dll = dll_name, %reason, "kernel: title DLL mapping failed");
                // SAFETY: Sets thread Win32 error code.
                unsafe { SetLastError(WIN32_ERR_MOD_NOT_FOUND) };
                return ModuleResolution::Handled(std::ptr::null_mut());
            }
        }
    }

    if let Some(mapped_base) = runtime::image_named(&dll_name) {
        return ModuleResolution::Handled(mapped_base as *mut c_void);
    }

    let allowed_on_host = HostPolicy::default().allows(&dll_name);
    if !allowed_on_host
        && let Some(hle_mod) = registry().iter().find(|entry| entry.serves(&dll_name))
    {
        if allow_dynamic_map {
            tracing::debug!(dll = dll_name, "kernel: returned HLE pseudo-module handle");
        }
        return ModuleResolution::Handled(pseudo_handle(hle_mod));
    }

    if allowed_on_host {
        return ModuleResolution::DelegateToHost;
    }

    log_blocked_dll_once(&dll_name);
    // SAFETY: Sets thread Win32 error code.
    unsafe { SetLastError(WIN32_ERR_MOD_NOT_FOUND) };
    ModuleResolution::Handled(std::ptr::null_mut())
}

fn lookup_title_image_path(module: *mut c_void) -> Option<String> {
    let base = if module.is_null() {
        runtime::main_image()?
    } else {
        module as usize
    };
    runtime::image_path(base).map(|path| path.to_string_lossy().into_owned())
}

/// Checks whether a dynamic `GetProcAddress` against a real host DLL targets a symbol
/// overridden by PegasusVI (such as file or socket guards), preventing bypasses.
fn intercept_host_export(module: *mut c_void, proc_name: *const u8) -> Option<*mut c_void> {
    if module.is_null() || runtime::image_path(module as usize).is_some() {
        return None;
    }
    let symbol = if (proc_name as usize) < 0x1_0000 {
        format!("#{}", proc_name as usize)
    } else {
        decode_ansi_cstr(proc_name)
    };

    let mut path_buf = [0u16; 260];
    // SAFETY: Queries Win32 path of `module` into stack-allocated UTF-16 buffer.
    let written = unsafe { win32_mod_name_w(module, path_buf.as_mut_ptr(), path_buf.len() as u32) };
    let len = (written as usize).min(path_buf.len());
    let full_path = String::from_utf16_lossy(&path_buf[..len]);
    let dll_leaf = full_path.rsplit('\\').next()?;
    crate::registry::lookup(dll_leaf, &symbol).map(|addr| addr as *mut c_void)
}

// === Loader & Module Win32 Exports ===

pub extern "system" fn GetModuleHandleW(name: *const u16) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    match resolve_module_name(&decode_wide_cstr(name), false) {
        ModuleResolution::Handled(h) => h,
        // SAFETY: Forwarding original title argument to host `GetModuleHandleW`.
        ModuleResolution::DelegateToHost => unsafe { win32_mod_handle_w(name) },
    }
}

pub extern "system" fn GetModuleHandleA(name: *const u8) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    match resolve_module_name(&decode_ansi_cstr(name), false) {
        ModuleResolution::Handled(h) => h,
        // SAFETY: Forwarding original title argument to host `GetModuleHandleA`.
        ModuleResolution::DelegateToHost => unsafe { win32_mod_handle_a(name) },
    }
}

pub extern "system" fn GetModuleFileNameW(
    module: *mut c_void,
    out_buf: *mut u16,
    buf_chars: u32,
) -> u32 {
    let Some(path) = lookup_title_image_path(module) else {
        // SAFETY: Forwarding original title arguments to host `GetModuleFileNameW`.
        return unsafe { win32_mod_name_w(module, out_buf, buf_chars) };
    };
    let units: Vec<u16> = path.encode_utf16().collect();
    // SAFETY: Caller supplies a writable buffer of `buf_chars` UTF-16 code units.
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, buf_chars as usize) };
    write_win32_path_buffer(&units, dst)
}

pub extern "system" fn GetModuleFileNameA(
    module: *mut c_void,
    out_buf: *mut u8,
    buf_bytes: u32,
) -> u32 {
    let Some(path) = lookup_title_image_path(module) else {
        // SAFETY: Forwarding original title arguments to host `GetModuleFileNameA`.
        return unsafe { win32_mod_name_a(module, out_buf, buf_bytes) };
    };
    // SAFETY: Caller supplies a writable buffer of `buf_bytes` bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(out_buf, buf_bytes as usize) };
    write_win32_path_buffer(path.as_bytes(), dst)
}

pub extern "system" fn LoadLibraryExA(
    name: *const u8,
    reserved_file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let ModuleResolution::Handled(h) =
            resolve_module_name(&decode_ansi_cstr(name), flags_execute_code(flags))
    {
        return h;
    }
    // SAFETY: Forwarding original title arguments to host `LoadLibraryExA`.
    unsafe { win32_load_lib_ex_a(name, reserved_file, flags) }
}

pub extern "system" fn LoadLibraryExW(
    name: *const u16,
    reserved_file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let ModuleResolution::Handled(h) =
            resolve_module_name(&decode_wide_cstr(name), flags_execute_code(flags))
    {
        return h;
    }
    // SAFETY: Forwarding original title arguments to host `LoadLibraryExW`.
    unsafe { win32_load_lib_ex_w(name, reserved_file, flags) }
}

pub extern "system" fn LoadLibraryA(name: *const u8) -> *mut c_void {
    LoadLibraryExA(name, std::ptr::null_mut(), 0)
}

pub extern "system" fn LoadLibraryW(name: *const u16) -> *mut c_void {
    LoadLibraryExW(name, std::ptr::null_mut(), 0)
}

pub extern "system" fn GetProcAddress(module: *mut c_void, proc_name: *const u8) -> *mut c_void {
    let resolved_mod = if module.is_null() {
        runtime::main_image().unwrap_or(0) as *mut c_void
    } else {
        module
    };

    if let Some(hle_mod) = registry().iter().find(|m| pseudo_handle(m) == resolved_mod) {
        if (proc_name as usize) < 0x1_0000 {
            tracing::warn!(
                module = hle_mod.name,
                ordinal = proc_name as usize,
                "kernel: HLE pseudo-module GetProcAddress rejects ordinal lookups"
            );
            // SAFETY: Sets calling thread's Win32 error code.
            unsafe { SetLastError(WIN32_ERR_PROC_NOT_FOUND) };
            return std::ptr::null_mut();
        }
        // SAFETY: Non-ordinal pointer is a NUL-terminated ASCII export name.
        let sym_name = unsafe { CStr::from_ptr(proc_name.cast()) }.to_string_lossy();
        if let Some(exp) = hle_mod.exports.iter().find(|e| e.name == sym_name) {
            return exp.address as *mut c_void;
        }
        tracing::warn!(
            module = hle_mod.name,
            symbol = %sym_name,
            "kernel: unimplemented HLE GetProcAddress symbol"
        );
        // SAFETY: Sets calling thread's Win32 error code.
        unsafe { SetLastError(WIN32_ERR_PROC_NOT_FOUND) };
        return std::ptr::null_mut();
    }

    if let Some(override_addr) = intercept_host_export(resolved_mod, proc_name) {
        return override_addr;
    }
    // SAFETY: Forwarding original lookup to host `GetProcAddress`.
    unsafe { win32_get_proc(resolved_mod, proc_name) }
        .map_or(std::ptr::null_mut(), |fp| fp as *mut c_void)
}

pub extern "system" fn FreeLibrary(module: *mut c_void) -> i32 {
    let is_synthetic = registry().iter().any(|m| pseudo_handle(m) == module)
        || runtime::image_path(module as usize).is_some();
    if is_synthetic {
        return 1;
    }
    // SAFETY: Forwarding real host HMODULE to `FreeLibrary`.
    unsafe { win32_free_library(module) }
}

pub extern "system" fn DisableThreadLibraryCalls(module: *mut c_void) -> i32 {
    if let Some(ok) = pegasus_loader::disable_thread_calls(module as usize) {
        return i32::from(ok);
    }
    // SAFETY: Forwarding real host HMODULE to `DisableThreadLibraryCalls`.
    unsafe { win32_disable_tls_calls(module) }
}

// === Debug Output, Crash Chaining, and Process Termination ===

pub extern "system" fn OutputDebugStringA(msg: *const u8) {
    if !msg.is_null() {
        let decoded = decode_ansi_cstr(msg);
        pegasus_loader::note_title_output(decoded.trim());
        tracing::info!(target: "title", "{}", decoded.trim_end());
    }
}

pub extern "system" fn OutputDebugStringW(msg: *const u16) {
    if !msg.is_null() {
        let decoded = decode_wide_cstr(msg);
        pegasus_loader::note_title_output(decoded.trim());
        tracing::info!(target: "title", "{}", decoded.trim_end());
    }
}

pub extern "C" fn exit(code: i32) -> ! {
    tracing::info!(exit_code = code, stack = %callers_for_exit(), "title invoked CRT exit");
    crate::modules::gameinput::shutdown();
    // SAFETY: Invokes process CRT exit.
    unsafe { host_crt_exit(code) }
}

pub extern "C" fn abort() -> ! {
    tracing::error!(stack = %callers_for_exit(), "title invoked CRT abort");
    crate::modules::gameinput::shutdown();
    // SAFETY: Invokes process CRT abort.
    unsafe { host_crt_abort() }
}

pub extern "C" fn terminate() -> ! {
    tracing::error!(stack = %callers_for_exit(), "title invoked CRT terminate");
    crate::modules::gameinput::shutdown();
    // SAFETY: Invokes process CRT abort.
    unsafe { host_crt_abort() }
}

pub extern "C" fn _invalid_parameter_noinfo_noreturn() -> ! {
    tracing::error!(stack = %callers_for_exit(), "title hit CRT invalid-parameter handler");
    // SAFETY: Invokes process CRT abort.
    unsafe { host_crt_abort() }
}

/// Registers a host UCRT `SIGABRT` signal handler so unexpected aborts (exit code 3,
/// including uncaught exceptions inside host DLLs or Wine/Proton) capture a symbolized
/// stack trace into the PegasusVI crash log before process exit.
pub fn log_crt_aborts() {
    const CRT_SIGABRT: i32 = 22;

    extern "C" fn on_sigabrt(_signum: i32) {
        let trace = capture_symbolized_trace(0, 40);
        let thread = std::thread::current();
        let report = format!(
            "host SIGABRT (exit 3) on thread {:?} ({}): {trace}",
            thread.id(),
            thread.name().unwrap_or("unnamed"),
        );
        pegasus_loader::log_crash(&report);
    }

    // SAFETY: Installs a C-ABI `SIGABRT` handler with the host UCRT.
    unsafe {
        let _ = host_crt_signal(CRT_SIGABRT, on_sigabrt);
    }
}

/// Title-registered top-level exception filter chained behind PegasusVI's crash reporter.
static TITLE_UNHANDLED_FILTER: AtomicUsize = AtomicUsize::new(0);

extern "system" fn unhandled_exception_trampoline(exc_ptrs: *const c_void) -> i32 {
    // SAFETY: OS invokes top-level filter with valid `EXCEPTION_POINTERS`.
    unsafe { pegasus_loader::report_unhandled(exc_ptrs.cast()) };
    let title_fn_addr = TITLE_UNHANDLED_FILTER.load(Ordering::Acquire);
    if title_fn_addr == 0 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    type TitleFilterFn = extern "system" fn(*const c_void) -> i32;
    // SAFETY: Address was supplied by the title to `SetUnhandledExceptionFilter`.
    let title_filter: TitleFilterFn = unsafe { std::mem::transmute(title_fn_addr) };
    title_filter(exc_ptrs)
}

pub extern "system" fn SetUnhandledExceptionFilter(filter: usize) -> usize {
    // SAFETY: Registers our C-ABI top-level exception filter with Windows.
    unsafe {
        let cb: LPTOP_LEVEL_EXCEPTION_FILTER = std::mem::transmute::<
            extern "system" fn(*const c_void) -> i32,
            LPTOP_LEVEL_EXCEPTION_FILTER,
        >(unhandled_exception_trampoline);
        win32_set_unhandled_filter(cb);
    }
    TITLE_UNHANDLED_FILTER.swap(filter, Ordering::AcqRel)
}

pub extern "system" fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32 {
    if process as isize == -1 {
        tracing::info!(
            exit_code,
            stack = %callers_for_exit(),
            "title invoked TerminateProcess on self"
        );
        crate::modules::gameinput::shutdown();
    }
    // SAFETY: Forwarding process handle and exit code to host `TerminateProcess`.
    unsafe { win32_terminate_process(process, exit_code) }
}

// === Isolated Title UCRT Command-Line Arguments ===

/// Process-lifetime leaked `argc`/`argv` storage isolated from `pegasus.exe`'s CLI flags.
struct TitleArgvStore {
    argc_va: usize,
    argv_va: usize,
}

static TITLE_ARGV: OnceLock<TitleArgvStore> = OnceLock::new();

impl TitleArgvStore {
    fn allocate_static(exe_path: &Path, extra_args: &[String]) -> Self {
        let mut ptrs: Vec<*mut c_char> = Vec::with_capacity(extra_args.len() + 2);
        if let Ok(exe_c) = CString::new(exe_path.to_string_lossy().into_owned()) {
            ptrs.push(exe_c.into_raw());
        }
        for arg in extra_args {
            if let Ok(arg_c) = CString::new(arg.as_str()) {
                ptrs.push(arg_c.into_raw());
            }
        }
        let count = ptrs.len() as c_int;
        ptrs.push(std::ptr::null_mut());

        let count_box: &'static mut c_int = Box::leak(Box::new(count));
        let ptr_slice: &'static mut [*mut c_char] = Box::leak(ptrs.into_boxed_slice());
        let argv_box: &'static mut *mut *mut c_char = Box::leak(Box::new(ptr_slice.as_mut_ptr()));
        Self {
            argc_va: (count_box as *mut c_int) as usize,
            argv_va: (argv_box as *mut *mut *mut c_char) as usize,
        }
    }
}

/// Publishes the title executable path and launch arguments exposed via `__p___argc` / `__p___argv`.
pub fn set_title_args(exe_path: &Path, extra_args: &[String]) {
    let _ = TITLE_ARGV.set(TitleArgvStore::allocate_static(exe_path, extra_args));
}

pub extern "C" fn __p___argc() -> *mut c_int {
    if let Some(store) = TITLE_ARGV.get() {
        return store.argc_va as *mut c_int;
    }
    let host_fn = host!("ucrtbase.dll", "__p___argc": extern "C" fn() -> *mut c_int);
    host_fn()
}

pub extern "C" fn __p___argv() -> *mut *mut *mut c_char {
    if let Some(store) = TITLE_ARGV.get() {
        return store.argv_va as *mut *mut *mut c_char;
    }
    let host_fn = host!("ucrtbase.dll", "__p___argv": extern "C" fn() -> *mut *mut *mut c_char);
    host_fn()
}

/// Absorbs UCRT `_register_thread_local_exe_atexit_callback` so a second process-wide
/// registration from title CRT startup does not trigger UCRT `terminate()`.
pub extern "C" fn _register_thread_local_exe_atexit_callback(_callback: usize) {}

pub(crate) fn module() -> HleModule {
    const KERNEL_DLLS: &[&str] = &[
        "api-ms-win-core-debug-*",
        "api-ms-win-core-errorhandling-*",
        "api-ms-win-core-libraryloader-*",
        "api-ms-win-core-processthreads-*",
        "api-ms-win-crt-runtime-*",
        "kernel32.dll",
        "kernelbase.dll",
    ];
    let exports = vec![
        hle_export!(DisableThreadLibraryCalls),
        hle_export!(FreeLibrary),
        hle_export!(GetModuleFileNameA),
        hle_export!(GetModuleFileNameW),
        hle_export!(GetModuleHandleA),
        hle_export!(GetModuleHandleW),
        hle_export!(GetProcAddress),
        hle_export!(LoadLibraryA),
        hle_export!(LoadLibraryExA),
        hle_export!(LoadLibraryExW),
        hle_export!(LoadLibraryW),
        hle_export!(OutputDebugStringA),
        hle_export!(OutputDebugStringW),
        hle_export!(SetUnhandledExceptionFilter),
        hle_export!(TerminateProcess),
        hle_export!(_invalid_parameter_noinfo_noreturn),
        hle_export!(abort),
        hle_export!(exit),
        hle_export!(terminate),
        HleExport {
            name: "__p___argc",
            address: __p___argc as *const () as usize,
        },
        HleExport {
            name: "__p___argv",
            address: __p___argv as *const () as usize,
        },
        HleExport {
            name: "_register_thread_local_exe_atexit_callback",
            address: _register_thread_local_exe_atexit_callback as *const () as usize,
        },
    ];
    HleModule {
        name: "kernel",
        dlls: KERNEL_DLLS,
        exports,
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::{
        WIN32_ERR_INSUFFICIENT_BUFFER, flags_execute_code, normalize_dll_basename,
        write_win32_path_buffer,
    };
    use windows_sys::Win32::Foundation::GetLastError;

    #[test]
    fn dll_basename_normalization_strips_dirs_and_defaults_extension() {
        assert_eq!(normalize_dll_basename(r"G:\bin\xaudio2_9"), "xaudio2_9.dll");
        assert_eq!(normalize_dll_basename("foo/bar/Custom.DLL"), "Custom.DLL");
        assert_eq!(normalize_dll_basename("kernel32"), "kernel32.dll");
    }

    #[test]
    fn load_library_flags_distinguish_code_vs_resource_loads() {
        assert!(flags_execute_code(0));
        assert!(flags_execute_code(0x0000_0800)); // LOAD_LIBRARY_SEARCH_SYSTEM32
        assert!(!flags_execute_code(0x01)); // DONT_RESOLVE_DLL_REFERENCES
        assert!(!flags_execute_code(0x02)); // LOAD_LIBRARY_AS_DATAFILE
        assert!(!flags_execute_code(0x20)); // LOAD_LIBRARY_AS_IMAGE_RESOURCE
        assert!(!flags_execute_code(0x40)); // LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE
    }

    #[test]
    fn path_buffer_copy_matches_get_module_file_name_truncation_contract() {
        let mut exact = [0xAAu8; 6];
        let written = write_win32_path_buffer(b"hello", &mut exact);
        assert_eq!(written, 5);
        assert_eq!(&exact, b"hello\0");

        let mut short = [0xAAu8; 4];
        let trunc = write_win32_path_buffer(b"hello", &mut short);
        assert_eq!(trunc, 4);
        assert_eq!(&short, b"hel\0");
        // SAFETY: Reads calling thread's Win32 last-error code.
        assert_eq!(unsafe { GetLastError() }, WIN32_ERR_INSUFFICIENT_BUFFER);

        let mut empty = [];
        assert_eq!(write_win32_path_buffer(b"hi", &mut empty), 0);
        // SAFETY: Reads calling thread's Win32 last-error code.
        assert_eq!(unsafe { GetLastError() }, WIN32_ERR_INSUFFICIENT_BUFFER);
    }
}
