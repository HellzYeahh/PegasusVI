//! Dynamic `dbghelp.dll` mid-stall live stack walker, symbolizer, and RAGE title
//! image RVA resolver.
//!
//! # Zero-Deadlock Microsecond Suspend Architecture
//! Suspending a game thread while it might hold the Windows heap lock or loader
//! lock and then allocating memory or invoking `dbghelp.dll` would risk deadlock.
//! Instead, [`capture_thread_stack`]:
//! 1. Acquires the `DbgHelp` engine mutex *before* suspending the target thread.
//! 2. Suspends the target thread behind an RAII [`SuspendGuard`] whose `Drop`
//!    unconditionally calls `ResumeThread` (even on unwind).
//! 3. Captures `CONTEXT` (`CONTEXT_FULL`) and copies up to `128 KiB` of the
//!    target thread's active stack region (`[Rsp .. stack_top)`) into a
//!    pre-allocated scratch buffer using zero heap allocations and zero locks.
//! 4. **Immediately resumes the target thread** (typically `< 50 µs` pause!).
//! 5. Runs `dbghelp.dll`'s `StackWalk64` against the immutable stack snapshot
//!    (via a custom `ReadProcessMemoryRoutine64` callback), then resolves
//!    `SymFromAddrW`, `SymGetLineFromAddrW64`, `GetModuleHandleExW` module+RVA,
//!    and registered `game_scarlett_master.exe+0xRVA` frames while the game
//!    thread is already running freely again.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::config::title_image;
use super::current_tid;

/// Maximum stack frames captured per thread walk.
pub const MAX_STACK_FRAMES: usize = 32;

/// Execution state inferred from `GetThreadTimes` delta and top stack wait frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadExecState {
    /// Thread is actively consuming CPU cycles (spin-loop, heavy compute, lock-free loop).
    CpuSpinning,
    /// Thread is blocked in an OS kernel wait / sleep / lock / I/O primitive.
    BlockedWaiting,
    /// Insufficient data to distinguish spinning vs blocked.
    Unknown,
}

impl ThreadExecState {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuSpinning => "CPU-spinning",
            Self::BlockedWaiting => "OS-blocked/waiting",
            Self::Unknown => "unknown",
        }
    }
}

/// One resolved stack frame from a live thread walk or current-thread backtrace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackFrame {
    pub address: u64,
    pub module_name: String,
    pub module_rva: u64,
    pub symbol_name: Option<String>,
    pub symbol_offset: u64,
    pub source_file: Option<String>,
    pub source_line: Option<u32>,
    pub is_pegasus_code: bool,
    pub is_title_code: bool,
    pub is_driver_or_os: bool,
}

impl StackFrame {
    /// Formats this frame cleanly for `VERDICT.md`, `SUMMARY.md`, and logs.
    ///
    /// Title image frames always format as `game_scarlett_master.exe+0x00123456`.
    pub fn format_display(&self) -> String {
        if self.is_title_code {
            return match &self.symbol_name {
                Some(sym) => format!(
                    "{}+0x{:08X} ({sym}+0x{:X})",
                    self.module_name, self.module_rva, self.symbol_offset
                ),
                None => format!("{}+0x{:08X}", self.module_name, self.module_rva),
            };
        }
        let loc = match (&self.source_file, self.source_line) {
            (Some(file), Some(line)) if line > 0 => format!(" ({file}:{line})"),
            _ => String::new(),
        };
        match &self.symbol_name {
            Some(sym) => {
                if self.symbol_offset > 0 {
                    format!("{}!{sym}+0x{:X}{loc}", self.module_name, self.symbol_offset)
                } else {
                    format!("{}!{sym}{loc}", self.module_name)
                }
            }
            None => {
                if !self.module_name.is_empty() {
                    format!("{}+0x{:08X}{loc}", self.module_name, self.module_rva)
                } else {
                    format!("0x{:016X}", self.address)
                }
            }
        }
    }

    /// Concise culprit token used in deduplication signatures and summary tables.
    pub fn culprit_token(&self) -> String {
        if self.is_title_code {
            return format!("{}+0x{:08X}", self.module_name, self.module_rva);
        }
        if let Some(sym) = &self.symbol_name {
            return sym.clone();
        }
        if !self.module_name.is_empty() {
            format!("{}+0x{:08X}", self.module_name, self.module_rva)
        } else {
            format!("0x{:016X}", self.address)
        }
    }

    /// Returns `true` if this frame belongs to Inquisitor's own stackwalk plumbing
    /// and should be skipped when highlighting the application culprit frame.
    fn is_inquisitor_internal(&self) -> bool {
        self.symbol_name.as_deref().is_some_and(|s| {
            s.contains("inquisitor::stackwalk::") || s.contains("inquisitor::watchdog::")
        })
    }
}

/// Complete captured stack and thread execution telemetry for a single TID.
#[derive(Debug, Clone)]
pub struct CapturedStack {
    pub tid: u32,
    pub thread_name: Option<String>,
    /// Measured suspend-to-resume pause duration on the target thread (microseconds).
    pub suspend_us: u64,
    /// Total capture + symbolization duration (microseconds).
    pub total_capture_us: u64,
    pub kernel_time_ms: f64,
    pub user_time_ms: f64,
    pub exec_state: ThreadExecState,
    pub frames: Vec<StackFrame>,
    pub error: Option<String>,
}

impl CapturedStack {
    /// Returns the highest-priority application/title culprit frame:
    /// prefers the first non-internal `is_pegasus_code || is_title_code` frame,
    /// never blaming `ntdll!NtWaitForSingleObject` when a PegasusVI or RAGE frame
    /// exists beneath it on the stack.
    pub fn first_culprit_frame(&self) -> Option<&StackFrame> {
        self.frames
            .iter()
            .find(|f| (f.is_pegasus_code || f.is_title_code) && !f.is_inquisitor_internal())
            .or_else(|| {
                self.frames
                    .iter()
                    .find(|f| !f.is_driver_or_os && !f.is_inquisitor_internal())
            })
            .or_else(|| self.frames.first())
    }

    /// Returns `true` if this thread is blocked waiting in an OS wait primitive
    /// (`NtWaitForSingleObject`, `WaitOnAddress`, `Sleep`, `futex`, etc.).
    pub(crate) fn is_waiting_on_os(&self) -> bool {
        self.exec_state == ThreadExecState::BlockedWaiting
            || self.frames.iter().take(4).any(|f| {
                f.symbol_name
                    .as_deref()
                    .is_some_and(is_blocking_wait_symbol)
            })
    }

    /// Formats the captured stack as numbered lines with `[CULPRIT]` marker.
    pub fn format_lines(&self, max_lines: usize) -> Vec<String> {
        let culprit_addr = self.first_culprit_frame().map(|f| f.address);
        self.frames
            .iter()
            .take(max_lines)
            .enumerate()
            .map(|(idx, frame)| {
                let tag = if Some(frame.address) == culprit_addr
                    && (frame.is_pegasus_code || frame.is_title_code)
                {
                    " [CULPRIT]"
                } else if frame.is_title_code {
                    " [TITLE]"
                } else if frame.is_pegasus_code {
                    " [PEGASUS]"
                } else if frame.is_driver_or_os {
                    " [OS/DRV]"
                } else {
                    ""
                };
                format!("#{idx:02} {}{tag}", frame.format_display())
            })
            .collect()
    }
}

/// Warms up dynamic `dbghelp.dll` loading, `SymInitializeW`, and the host
/// executable's sibling PDB on a background thread (called by Watchdog startup)
/// so the very first mid-stall stack capture has zero cold-load latency.
pub(crate) fn warm_up() {
    #[cfg(all(windows, target_arch = "x86_64"))]
    win64::warm_up_dbghelp();
}

/// Captures a live symbolized call stack for any thread `tid` in the current process.
///
/// If `tid` equals the calling thread's TID, falls back to [`capture_current_stack`]
/// rather than self-suspending.
pub fn capture_thread_stack(tid: u32, max_frames: usize) -> CapturedStack {
    let limit = max_frames.clamp(1, MAX_STACK_FRAMES);
    if tid == 0 || tid == current_tid() {
        return capture_current_stack_inner(1, limit);
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::capture_remote_thread_stack(tid, limit)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        CapturedStack {
            tid,
            thread_name: None,
            suspend_us: 0,
            total_capture_us: 0,
            kernel_time_ms: 0.0,
            user_time_ms: 0.0,
            exec_state: ThreadExecState::Unknown,
            frames: Vec::new(),
            error: Some("remote thread stack walking requires x86_64 Windows".to_string()),
        }
    }
}

/// Captures a symbolized call stack for the calling thread via `RtlCaptureStackBackTrace`.
pub fn capture_current_stack(skip: usize) -> CapturedStack {
    capture_current_stack_inner(skip.saturating_add(1), MAX_STACK_FRAMES)
}

fn capture_current_stack_inner(skip: usize, max_frames: usize) -> CapturedStack {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        win64::capture_self_stack(skip, max_frames)
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = (skip, max_frames);
        CapturedStack {
            tid: current_tid(),
            thread_name: std::thread::current().name().map(str::to_string),
            suspend_us: 0,
            total_capture_us: 0,
            kernel_time_ms: 0.0,
            user_time_ms: 0.0,
            exec_state: ThreadExecState::CpuSpinning,
            frames: Vec::new(),
            error: Some("stack capture requires x86_64 Windows".to_string()),
        }
    }
}

/// Formats a standalone address against the registered title image if applicable.
pub fn format_title_rva_if_match(addr: u64) -> Option<String> {
    let info = title_image()?;
    let rva = info.rva_of(addr)?;
    Some(format!("{}+0x{:08X}", info.name, rva))
}

fn is_os_or_driver_module(module_lower: &str) -> bool {
    const EXACT: &[&str] = &[
        "ntdll.dll",
        "kernel32.dll",
        "kernelbase.dll",
        "win32u.dll",
        "user32.dll",
        "gdi32.dll",
        "gdi32full.dll",
        "ucrtbase.dll",
        "advapi32.dll",
        "sechost.dll",
        "rpcrt4.dll",
        "combase.dll",
        "ole32.dll",
        "shell32.dll",
        "imm32.dll",
        "d3d12.dll",
        "d3d12core.dll",
        "d3d12sdklayers.dll",
        "dxgi.dll",
        "dxcompiler.dll",
        "dxil.dll",
        "nvwgf2umx.dll",
        "nvgpucomp64.dll",
        "nvldumdx.dll",
        "nvapi64.dll",
        "amdxc64.dll",
        "atidxx64.dll",
        "igc64.dll",
        "vulkan-1.dll",
        "sdl3.dll",
        "dbghelp.dll",
        "dbgcore.dll",
        "dstorage.dll",
        "dstoragecore.dll",
        "xaudio2_9.dll",
        "winmm.dll",
    ];
    if EXACT.contains(&module_lower) {
        return true;
    }
    const PREFIXES: &[&str] = &[
        "vcruntime",
        "msvcp",
        "api-ms-win-",
        "d3dcompiler",
        "nvngx",
        "sl.",
        "libxess",
        "ffx_",
        "igd12",
        "igdgmm",
        "amdxc",
        "ati",
    ];
    PREFIXES.iter().any(|p| module_lower.starts_with(p))
}

fn is_runtime_or_os_symbol(sym: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "std::",
        "core::",
        "alloc::",
        "test::",
        "panic_unwind::",
        "__rust_",
        "__scrt_",
        "invoke_main",
        "mainCRTStartup",
        "BaseThreadInitThunk",
        "RtlUserThreadStart",
        "Nt",
        "Zw",
        "Sleep",
        "WaitFor",
        "AcquireSRWLock",
        "EnterCriticalSection",
    ];
    PREFIXES.iter().any(|p| sym.starts_with(p))
        || sym.contains("::sys::pal::")
        || sym.contains("::sys::sync::")
        || sym.contains("::sys::thread::")
        || sym.contains("std::thread::sleep")
        || sym.contains("std::sync::")
}

fn is_blocking_wait_symbol(sym: &str) -> bool {
    const TOKENS: &[&str] = &[
        "NtWaitForSingleObject",
        "NtWaitForMultipleObjects",
        "NtDelayExecution",
        "NtRemoveIoCompletion",
        "NtWaitForAlertByThreadId",
        "NtWaitForKeyedEvent",
        "ZwWaitForSingleObject",
        "ZwWaitForMultipleObjects",
        "ZwWaitForAlertByThreadId",
        "ZwDelayExecution",
        "RtlWaitOnAddress",
        "WaitOnAddress",
        "SleepEx",
        "Sleep",
        "WaitForSingleObject",
        "WaitForMultipleObjects",
        "AcquireSRWLock",
        "RtlEnterCriticalSection",
        "RtlSleepConditionVariable",
        "SwitchToThread",
        "std::thread::sleep",
        "std::thread::park",
        "condvar",
        "futex",
    ];
    TOKENS.iter().any(|tok| sym.contains(tok))
}

fn trim_source_path(raw: &str) -> String {
    for marker in ["\\crates\\", "\\apps\\", "/crates/", "/apps/"] {
        if let Some(pos) = raw.find(marker) {
            return raw[pos + 1..].replace('\\', "/");
        }
    }
    raw.rsplit(['\\', '/']).next().unwrap_or(raw).to_string()
}

fn current_exe_module_lower() -> &'static str {
    static STEM: OnceLock<String> = OnceLock::new();
    STEM.get_or_init(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
            })
            .unwrap_or_default()
    })
    .as_str()
}

pub(crate) fn classify_frame(
    address: u64,
    module_name: String,
    module_rva: u64,
    symbol_name: Option<String>,
    symbol_offset: u64,
    source_file: Option<String>,
    source_line: Option<u32>,
) -> StackFrame {
    if let Some(title) = title_image()
        && let Some(rva) = title.rva_of(address)
    {
        return StackFrame {
            address,
            module_name: title.name.to_string(),
            module_rva: rva,
            symbol_name,
            symbol_offset,
            source_file,
            source_line,
            is_pegasus_code: false,
            is_title_code: true,
            is_driver_or_os: false,
        };
    }

    let mod_lower = module_name.to_ascii_lowercase();
    let is_os_dll = is_os_or_driver_module(&mod_lower);
    let is_rt_sym = symbol_name.as_deref().is_some_and(is_runtime_or_os_symbol);

    let src_is_pegasus = source_file
        .as_deref()
        .is_some_and(|f| f.starts_with("crates/pegasus-") || f.starts_with("apps/pegasus"));
    let sym_is_pegasus = symbol_name.as_deref().is_some_and(|s| {
        s.contains("pegasus_") || s.contains("pegasus::") || s.starts_with("pegasus")
    });
    let mod_is_pegasus = mod_lower.starts_with("pegasus")
        || (!mod_lower.is_empty() && mod_lower == current_exe_module_lower());

    let (is_pegasus_code, is_driver_or_os) = if is_os_dll || is_rt_sym {
        (false, true)
    } else if sym_is_pegasus || src_is_pegasus || mod_is_pegasus {
        (true, false)
    } else {
        (false, false)
    };

    StackFrame {
        address,
        module_name,
        module_rva,
        symbol_name,
        symbol_offset,
        source_file,
        source_line,
        is_pegasus_code,
        is_title_code: false,
        is_driver_or_os,
    }
}

/// Per-TID cached `(qpc_ns, cpu_100ns)` sample to detect CPU spinning vs waiting.
struct TidCpuHistory {
    last_qpc: u64,
    last_cpu_100ns: u64,
}

static TID_CPU_HISTORY: OnceLock<Mutex<HashMap<u32, TidCpuHistory>>> = OnceLock::new();

fn infer_exec_state(
    tid: u32,
    now_qpc: u64,
    cpu_100ns: u64,
    frames: &[StackFrame],
) -> ThreadExecState {
    // First check top frames for unmistakable OS wait primitives.
    if frames.iter().take(4).any(|f| {
        f.symbol_name
            .as_deref()
            .is_some_and(is_blocking_wait_symbol)
    }) {
        // Still update history for future comparisons.
        update_cpu_history(tid, now_qpc, cpu_100ns);
        return ThreadExecState::BlockedWaiting;
    }

    if let Some(prev) = update_cpu_history(tid, now_qpc, cpu_100ns) {
        let wall_us = super::qpc_to_us(now_qpc.saturating_sub(prev.last_qpc));
        if (1_000..=500_000).contains(&wall_us) {
            let cpu_us = cpu_100ns.saturating_sub(prev.last_cpu_100ns) / 10;
            let pct = (cpu_us as f64) / (wall_us as f64);
            if pct >= 0.45 {
                return ThreadExecState::CpuSpinning;
            }
            if pct <= 0.05 {
                return ThreadExecState::BlockedWaiting;
            }
        }
    }

    if frames.is_empty() {
        ThreadExecState::Unknown
    } else if frames
        .first()
        .is_some_and(|f| f.is_pegasus_code || f.is_title_code)
    {
        ThreadExecState::CpuSpinning
    } else {
        ThreadExecState::Unknown
    }
}

fn update_cpu_history(tid: u32, now_qpc: u64, cpu_100ns: u64) -> Option<TidCpuHistory> {
    let map = TID_CPU_HISTORY.get_or_init(|| Mutex::new(HashMap::with_capacity(32)));
    let mut guard = map.lock().ok()?;
    if guard.len() > 128 {
        guard.clear();
    }
    guard.insert(
        tid,
        TidCpuHistory {
            last_qpc: now_qpc,
            last_cpu_100ns: cpu_100ns,
        },
    )
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod win64 {
    use core::ffi::c_void;
    use std::collections::HashSet;
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, HMODULE};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddrModeFlat, CONTEXT, IMAGEHLP_LINEW64, ReadProcessMemory, RtlCaptureStackBackTrace,
        STACKFRAME64, SYMBOL_INFOW, SYMOPT_DEFERRED_LOADS, SYMOPT_LOAD_LINES, SYMOPT_UNDNAME,
    };
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW, GetProcAddress, LoadLibraryW,
    };
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::SystemInformation::IMAGE_FILE_MACHINE_AMD64;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetThreadTimes, OpenThread, ResumeThread,
        SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
    };

    use super::{
        CapturedStack, MAX_STACK_FRAMES, StackFrame, ThreadExecState, classify_frame,
        infer_exec_state, trim_source_path,
    };
    use crate::inquisitor::{current_tid, qpc_elapsed_us, qpc_now, qpc_to_ms};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetThreadContext(h_thread: HANDLE, lp_context: *mut CONTEXT) -> i32;
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut c_void,
        ) -> *mut c_void;
    }

    /// `CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT`.
    const CONTEXT_FULL_AMD64: u32 = 0x0010_000B;

    /// Pre-allocated snapshot buffer copied from target `[Rsp .. stack_top)` while
    /// suspended (zero allocations during suspend!).
    const STACK_SNAPSHOT_CAP: usize = 128 * 1024;
    const MAX_SYM_NAME_CHARS: usize = 512;

    type FnSymSetOptions = unsafe extern "system" fn(u32) -> u32;
    type FnSymInitializeW = unsafe extern "system" fn(HANDLE, *const u16, i32) -> i32;
    type FnSymRefreshModuleList = unsafe extern "system" fn(HANDLE) -> i32;
    type FnSymLoadModuleExW = unsafe extern "system" fn(
        HANDLE,
        HANDLE,
        *const u16,
        *const u16,
        u64,
        u32,
        *mut c_void,
        u32,
    ) -> u64;
    type FnSymUnloadModule64 = unsafe extern "system" fn(HANDLE, u64) -> i32;
    type FnSymFromAddrW =
        unsafe extern "system" fn(HANDLE, u64, *mut u64, *mut SYMBOL_INFOW) -> i32;
    type FnSymGetLineFromAddrW64 =
        unsafe extern "system" fn(HANDLE, u64, *mut u32, *mut IMAGEHLP_LINEW64) -> i32;
    type FnReadMem64 = unsafe extern "system" fn(HANDLE, u64, *mut c_void, u32, *mut u32) -> i32;
    type FnTableAccess64 = unsafe extern "system" fn(HANDLE, u64) -> *mut c_void;
    type FnGetModuleBase64 = unsafe extern "system" fn(HANDLE, u64) -> u64;
    type FnTranslateAddress64 = unsafe extern "system" fn(HANDLE, HANDLE, *mut c_void) -> u64;
    type FnStackWalk64 = unsafe extern "system" fn(
        u32,
        HANDLE,
        HANDLE,
        *mut STACKFRAME64,
        *mut c_void,
        Option<FnReadMem64>,
        Option<FnTableAccess64>,
        Option<FnGetModuleBase64>,
        Option<FnTranslateAddress64>,
    ) -> i32;

    #[repr(C, align(16))]
    struct AlignedContext(CONTEXT);

    #[repr(C)]
    struct SymbolInfoWBuf {
        info: SYMBOL_INFOW,
        name_tail: [u16; MAX_SYM_NAME_CHARS],
    }

    struct HandleGuard(HANDLE);

    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an owned Win32 kernel handle returned by `OpenThread`.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    /// Unconditionally resumes a suspended thread on drop (including panic unwind).
    struct SuspendGuard {
        handle: HANDLE,
        suspended: bool,
    }

    impl SuspendGuard {
        fn try_suspend(handle: HANDLE) -> Option<Self> {
            // SAFETY: `handle` has `THREAD_SUSPEND_RESUME` access rights.
            let prev = unsafe { SuspendThread(handle) };
            if prev == u32::MAX {
                None
            } else {
                Some(Self {
                    handle,
                    suspended: true,
                })
            }
        }
    }

    impl Drop for SuspendGuard {
        fn drop(&mut self) {
            if self.suspended {
                // SAFETY: balances the matching successful `SuspendThread`.
                unsafe { ResumeThread(self.handle) };
                self.suspended = false;
            }
        }
    }

    // Active immutable stack snapshot exposed to `read_snapshot_memory` while `DBGHELP_ENGINE`
    // mutex is held (after target thread is already resumed).
    static SNAP_RSP: AtomicU64 = AtomicU64::new(0);
    static SNAP_PTR: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
    static SNAP_LEN: AtomicUsize = AtomicUsize::new(0);

    struct ActiveSnapGuard;

    impl ActiveSnapGuard {
        fn install(rsp: u64, buf: &[u8]) -> Self {
            SNAP_RSP.store(rsp, Ordering::Relaxed);
            SNAP_PTR.store(buf.as_ptr().cast_mut(), Ordering::Relaxed);
            SNAP_LEN.store(buf.len(), Ordering::Release);
            Self
        }
    }

    impl Drop for ActiveSnapGuard {
        fn drop(&mut self) {
            SNAP_LEN.store(0, Ordering::Release);
            SNAP_PTR.store(core::ptr::null_mut(), Ordering::Relaxed);
            SNAP_RSP.store(0, Ordering::Relaxed);
        }
    }

    /// Custom `StackWalk64` memory reader: serves stack addresses strictly from our
    /// post-resume snapshot buffer and non-stack addresses safely via `ReadProcessMemory`.
    unsafe extern "system" fn read_snapshot_memory(
        h_process: HANDLE,
        qw_base_address: u64,
        lp_buffer: *mut c_void,
        n_size: u32,
        lp_number_of_bytes_read: *mut u32,
    ) -> i32 {
        if lp_buffer.is_null() || n_size == 0 {
            if !lp_number_of_bytes_read.is_null() {
                // SAFETY: caller-provided non-null output pointer.
                unsafe { *lp_number_of_bytes_read = 0 };
            }
            return 0;
        }
        let snap_len = SNAP_LEN.load(Ordering::Acquire);
        let snap_rsp = SNAP_RSP.load(Ordering::Relaxed);
        let snap_ptr = SNAP_PTR.load(Ordering::Relaxed);
        if snap_len > 0
            && !snap_ptr.is_null()
            && qw_base_address >= snap_rsp
            && let Some(rel) = qw_base_address.checked_sub(snap_rsp)
            && (rel as usize) < snap_len
        {
            let avail = snap_len - (rel as usize);
            let copy_n = avail.min(n_size as usize);
            // SAFETY: `snap_ptr` points to an immutable slice of length `snap_len`
            // alive for the full duration of `StackWalk64`; `lp_buffer` has `n_size` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    snap_ptr.add(rel as usize),
                    lp_buffer.cast::<u8>(),
                    copy_n,
                );
                if !lp_number_of_bytes_read.is_null() {
                    *lp_number_of_bytes_read = copy_n as u32;
                }
            }
            return 1;
        }

        let mut bytes_read: usize = 0;
        // SAFETY: `ReadProcessMemory` safely validates virtual pages without faulting.
        let ok = unsafe {
            ReadProcessMemory(
                h_process,
                qw_base_address as *const c_void,
                lp_buffer,
                n_size as usize,
                &mut bytes_read,
            )
        };
        if !lp_number_of_bytes_read.is_null() {
            // SAFETY: caller-provided non-null output pointer.
            unsafe { *lp_number_of_bytes_read = bytes_read as u32 };
        }
        ok
    }

    /// Custom x64 function-table lookup using live `kernel32!RtlLookupFunctionEntry`
    /// so `.pdata` unwinding never degrades even when sibling PDBs are loaded directly
    /// to overcome `/PDBALTPATH` mismatches.
    unsafe extern "system" fn lookup_function_table_64(
        _h_process: HANDLE,
        addr_base: u64,
    ) -> *mut c_void {
        let mut image_base = 0u64;
        // SAFETY: `RtlLookupFunctionEntry` queries live OS x64 unwind tables read-only.
        unsafe { RtlLookupFunctionEntry(addr_base, &mut image_base, core::ptr::null_mut()) }
    }

    struct DbgHelpFns {
        sym_refresh_module_list: Option<FnSymRefreshModuleList>,
        sym_load_module_ex_w: Option<FnSymLoadModuleExW>,
        sym_unload_module64: Option<FnSymUnloadModule64>,
        sym_from_addr_w: FnSymFromAddrW,
        sym_get_line_from_addr_w64: Option<FnSymGetLineFromAddrW64>,
        stack_walk64: FnStackWalk64,
        sym_get_module_base64: FnGetModuleBase64,
    }

    struct DbgHelpEngine {
        fns: Option<DbgHelpFns>,
        stack_scratch: Vec<u8>,
        last_refresh_qpc: u64,
        pdb_attempted_bases: HashSet<u64>,
    }

    impl DbgHelpEngine {
        fn init() -> Self {
            let fns = load_dbghelp_once();
            Self {
                fns,
                stack_scratch: vec![0u8; STACK_SNAPSHOT_CAP],
                last_refresh_qpc: qpc_now(),
                pdb_attempted_bases: HashSet::with_capacity(16),
            }
        }

        fn maybe_refresh_modules(&mut self, h_proc: HANDLE) {
            let now = qpc_now();
            if qpc_to_ms(now.saturating_sub(self.last_refresh_qpc)) < 2000.0 {
                return;
            }
            if let Some(fns) = &self.fns
                && let Some(refresh) = fns.sym_refresh_module_list
            {
                // SAFETY: `DBGHELP_ENGINE` mutex serializes all `dbghelp.dll` calls.
                unsafe { refresh(h_proc) };
                self.last_refresh_qpc = now;
            }
        }

        /// Handles binaries built with `/PDBALTPATH:pegasus.pdb` (such as
        /// `pegasus_runtime.dll` or cargo test binaries) where the sibling
        /// `<stem>.pdb` sits right beside the loaded `.exe`/`.dll`.
        fn try_load_sibling_pdb(
            &mut self,
            h_proc: HANDLE,
            module_base: u64,
            module_path: &str,
        ) -> bool {
            if module_base == 0 || module_path.is_empty() {
                return false;
            }
            if !self.pdb_attempted_bases.insert(module_base) {
                return false;
            }
            let Some(fns) = &self.fns else {
                return false;
            };
            let (Some(load_ex), Some(unload)) = (fns.sym_load_module_ex_w, fns.sym_unload_module64)
            else {
                return false;
            };

            let mod_path = PathBuf::from(module_path);
            let pdb_path = mod_path.with_extension("pdb");
            if !pdb_path.is_file() {
                return false;
            }
            let image_size = read_pe_image_size(module_base).unwrap_or(0x0100_0000);
            let stem = mod_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "module".to_string());
            let mut pdb_wide: Vec<u16> = pdb_path.as_os_str().encode_wide().collect();
            pdb_wide.push(0);
            let mut stem_wide: Vec<u16> = stem.encode_utf16().collect();
            stem_wide.push(0);

            // SAFETY: serialized under `DBGHELP_ENGINE`; replaces symbol-less module entry
            // with direct sibling PDB mapping at the module's exact loaded base & image size.
            unsafe {
                let _ = unload(h_proc, module_base);
                let loaded = load_ex(
                    h_proc,
                    core::ptr::null_mut(),
                    pdb_wide.as_ptr(),
                    stem_wide.as_ptr(),
                    module_base,
                    image_size,
                    core::ptr::null_mut(),
                    0,
                );
                loaded != 0
            }
        }

        fn symbolize_pc(&mut self, h_proc: HANDLE, addr: u64) -> StackFrame {
            let (module_name, module_rva, module_base, module_full_path) =
                resolve_module_and_rva(addr);

            let mut symbol_name = None;
            let mut symbol_offset = 0u64;
            let mut source_file = None;
            let mut source_line = None;

            if self.fns.is_some() {
                // First attempt symbol resolution.
                if let Some(fns) = &self.fns
                    && let Some((sym, disp)) = sym_from_addr(fns.sym_from_addr_w, h_proc, addr)
                {
                    symbol_name = Some(sym);
                    symbol_offset = disp;
                } else if !module_name.is_empty() {
                    // Try sibling `<stem>.pdb` (fixes `/PDBALTPATH:pegasus.pdb` for
                    // `pegasus_runtime.dll` and `cargo test` binaries).
                    let loaded_sibling =
                        self.try_load_sibling_pdb(h_proc, module_base, &module_full_path);
                    if !loaded_sibling {
                        self.maybe_refresh_modules(h_proc);
                    }
                    if let Some(fns2) = &self.fns
                        && let Some((sym, disp)) = sym_from_addr(fns2.sym_from_addr_w, h_proc, addr)
                    {
                        symbol_name = Some(sym);
                        symbol_offset = disp;
                    }
                }

                if let Some(fns2) = &self.fns
                    && let Some(get_line) = fns2.sym_get_line_from_addr_w64
                    && let Some((file, line)) = sym_get_line(get_line, h_proc, addr)
                {
                    source_file = Some(trim_source_path(&file));
                    source_line = Some(line);
                }
            }

            classify_frame(
                addr,
                module_name,
                module_rva,
                symbol_name,
                symbol_offset,
                source_file,
                source_line,
            )
        }
    }

    static DBGHELP_ENGINE: OnceLock<Mutex<DbgHelpEngine>> = OnceLock::new();

    fn engine() -> &'static Mutex<DbgHelpEngine> {
        DBGHELP_ENGINE.get_or_init(|| Mutex::new(DbgHelpEngine::init()))
    }

    fn build_symbol_search_path() -> Vec<u16> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut push_dir = |p: PathBuf| {
            let key = p.to_string_lossy().to_ascii_lowercase();
            if !key.is_empty() && seen.insert(key) {
                dirs.push(p);
            }
        };

        if let Ok(exe) = std::env::current_exe()
            && let Some(parent) = exe.parent()
        {
            push_dir(parent.to_path_buf());
        }
        if let Ok(bin) = crate::config::runtime_bin_dir() {
            push_dir(bin);
        }
        if let Ok(cwd) = std::env::current_dir() {
            push_dir(cwd);
        }

        let joined = dirs
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join(";");
        let mut wide: Vec<u16> = std::ffi::OsStr::new(&joined).encode_wide().collect();
        wide.push(0);
        wide
    }

    unsafe fn load_proc<T>(module: HMODULE, name: &'static [u8]) -> Option<T> {
        debug_assert!(name.last() == Some(&0));
        // SAFETY: `module` is a loaded DLL handle and `name` is NUL-terminated ASCII.
        let proc = unsafe { GetProcAddress(module, name.as_ptr()) }?;
        // SAFETY: caller guarantees `T` matches the exact exported `extern "system"` signature.
        Some(unsafe { core::mem::transmute_copy::<_, T>(&proc) })
    }

    fn load_dbghelp_once() -> Option<DbgHelpFns> {
        let dll_wide: Vec<u16> = "dbghelp.dll\0".encode_utf16().collect();
        // SAFETY: dynamically loads Windows system `dbghelp.dll` with zero link-time dep.
        let hmod = unsafe { LoadLibraryW(dll_wide.as_ptr()) };
        if hmod.is_null() {
            return None;
        }

        // SAFETY: all symbol names and signatures match Windows `dbghelp.h` x64 ABI.
        let (
            sym_set_options,
            sym_initialize_w,
            sym_refresh_module_list,
            sym_load_module_ex_w,
            sym_unload_module64,
            sym_from_addr_w,
            sym_get_line_from_addr_w64,
            stack_walk64,
            sym_get_module_base64,
        ) = unsafe {
            (
                load_proc::<FnSymSetOptions>(hmod, b"SymSetOptions\0")?,
                load_proc::<FnSymInitializeW>(hmod, b"SymInitializeW\0")?,
                load_proc::<FnSymRefreshModuleList>(hmod, b"SymRefreshModuleList\0"),
                load_proc::<FnSymLoadModuleExW>(hmod, b"SymLoadModuleExW\0"),
                load_proc::<FnSymUnloadModule64>(hmod, b"SymUnloadModule64\0"),
                load_proc::<FnSymFromAddrW>(hmod, b"SymFromAddrW\0")?,
                load_proc::<FnSymGetLineFromAddrW64>(hmod, b"SymGetLineFromAddrW64\0"),
                load_proc::<FnStackWalk64>(hmod, b"StackWalk64\0")?,
                load_proc::<FnGetModuleBase64>(hmod, b"SymGetModuleBase64\0")?,
            )
        };

        // SAFETY: process pseudo-handle and NUL-terminated UTF-16 search path.
        unsafe {
            sym_set_options(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
            let search_path = build_symbol_search_path();
            let h_proc = GetCurrentProcess();
            let _ = sym_initialize_w(h_proc, search_path.as_ptr(), 1);
        }

        Some(DbgHelpFns {
            sym_refresh_module_list,
            sym_load_module_ex_w,
            sym_unload_module64,
            sym_from_addr_w,
            sym_get_line_from_addr_w64,
            stack_walk64,
            sym_get_module_base64,
        })
    }

    fn sym_from_addr(f: FnSymFromAddrW, h_proc: HANDLE, addr: u64) -> Option<(String, u64)> {
        // SAFETY: `SymbolInfoWBuf` is plain C data, zero-initialized safely.
        let mut buf: SymbolInfoWBuf = unsafe { core::mem::zeroed() };
        buf.info.SizeOfStruct = core::mem::size_of::<SYMBOL_INFOW>() as u32;
        buf.info.MaxNameLen = MAX_SYM_NAME_CHARS as u32;
        let mut disp = 0u64;
        // SAFETY: `buf` provides `SYMBOL_INFOW` header plus `MAX_SYM_NAME_CHARS` `u16`s.
        let ok = unsafe { f(h_proc, addr, &mut disp, &mut buf.info) };
        if ok == 0 {
            return None;
        }
        let len = (buf.info.NameLen as usize).min(MAX_SYM_NAME_CHARS);
        if len == 0 {
            return None;
        }
        // SAFETY: `Name` inside `SymbolInfoWBuf` is followed contiguously by `name_tail`.
        let slice = unsafe { core::slice::from_raw_parts(buf.info.Name.as_ptr(), len) };
        Some((String::from_utf16_lossy(slice), disp))
    }

    fn sym_get_line(
        f: FnSymGetLineFromAddrW64,
        h_proc: HANDLE,
        addr: u64,
    ) -> Option<(String, u32)> {
        // SAFETY: `IMAGEHLP_LINEW64` is plain C data.
        let mut line: IMAGEHLP_LINEW64 = unsafe { core::mem::zeroed() };
        line.SizeOfStruct = core::mem::size_of::<IMAGEHLP_LINEW64>() as u32;
        let mut disp = 0u32;
        // SAFETY: valid struct with `SizeOfStruct` populated.
        let ok = unsafe { f(h_proc, addr, &mut disp, &mut line) };
        if ok == 0 || line.FileName.is_null() {
            return None;
        }
        let mut len = 0usize;
        // SAFETY: `FileName` is a NUL-terminated UTF-16 string owned by `dbghelp.dll`.
        unsafe {
            while len < 1024 && *line.FileName.add(len) != 0 {
                len += 1;
            }
            let slice = core::slice::from_raw_parts(line.FileName, len);
            Some((String::from_utf16_lossy(slice), line.LineNumber))
        }
    }

    /// Reads `OptionalHeader.SizeOfImage` from an in-memory PE header safely.
    fn read_pe_image_size(module_base: u64) -> Option<u32> {
        if module_base == 0 {
            return None;
        }
        let mut hdr = [0u8; 4096];
        let mut read = 0usize;
        // SAFETY: `ReadProcessMemory` safely validates pages without faulting.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                module_base as *const c_void,
                hdr.as_mut_ptr().cast::<c_void>(),
                hdr.len(),
                &mut read,
            )
        };
        if ok == 0 || read < 0x100 || hdr[0] != b'M' || hdr[1] != b'Z' {
            return None;
        }
        let e_lfanew = u32::from_le_bytes(hdr[0x3C..0x40].try_into().ok()?) as usize;
        // PE signature (4) + COFF header (20) + SizeOfImage offset inside OptionalHeader (56).
        let sz_off = e_lfanew.checked_add(4 + 20 + 56)?;
        if sz_off + 4 > read || &hdr[e_lfanew..e_lfanew + 4] != b"PE\0\0" {
            return None;
        }
        let size = u32::from_le_bytes(hdr[sz_off..sz_off + 4].try_into().ok()?);
        (size > 0).then_some(size)
    }

    fn resolve_module_and_rva(addr: u64) -> (String, u64, u64, String) {
        let mut hmod: HMODULE = core::ptr::null_mut();
        // SAFETY: `GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | UNCHANGED_REFCOUNT`
        // resolves containing module without altering refcount.
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                addr as *const u16,
                &mut hmod,
            )
        };
        if ok == 0 || hmod.is_null() {
            return (String::new(), 0, 0, String::new());
        }
        let base = hmod as u64;
        let rva = addr.saturating_sub(base);
        let mut path_buf = [0u16; 512];
        // SAFETY: `hmod` is valid and `path_buf` is 512 `u16`s.
        let len = unsafe { GetModuleFileNameW(hmod, path_buf.as_mut_ptr(), path_buf.len() as u32) };
        if len == 0 {
            return (String::new(), rva, base, String::new());
        }
        let full = String::from_utf16_lossy(&path_buf[..(len as usize).min(path_buf.len())]);
        let name = full.rsplit(['\\', '/']).next().unwrap_or(&full).to_string();
        (name, rva, base, full)
    }

    fn filetime_to_100ns(ft: FILETIME) -> u64 {
        (u64::from(ft.dwHighDateTime) << 32) | u64::from(ft.dwLowDateTime)
    }

    fn query_thread_times(handle: HANDLE) -> (u64, u64) {
        let mut creation: FILETIME = unsafe { core::mem::zeroed() };
        let mut exit: FILETIME = unsafe { core::mem::zeroed() };
        let mut kernel: FILETIME = unsafe { core::mem::zeroed() };
        let mut user: FILETIME = unsafe { core::mem::zeroed() };
        // SAFETY: valid thread handle and stack output structs.
        let ok =
            unsafe { GetThreadTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) };
        if ok == 0 {
            (0, 0)
        } else {
            (filetime_to_100ns(kernel), filetime_to_100ns(user))
        }
    }

    pub(super) fn warm_up_dbghelp() {
        let Ok(mut eng) = engine().lock() else {
            return;
        };
        // Pre-warm symbolization for our own executable so `/PDBALTPATH` sibling PDB
        // loading finishes off-path before the first stall ever happens.
        // SAFETY: process pseudo-handle.
        let h_proc = unsafe { GetCurrentProcess() };
        let probe_pc = warm_up_dbghelp as *const () as usize as u64;
        let _ = eng.symbolize_pc(h_proc, probe_pc);
    }

    pub(super) fn capture_remote_thread_stack(tid: u32, max_frames: usize) -> CapturedStack {
        let total_t0 = qpc_now();
        let Ok(mut eng) = engine().lock() else {
            return CapturedStack {
                tid,
                thread_name: None,
                suspend_us: 0,
                total_capture_us: qpc_elapsed_us(total_t0),
                kernel_time_ms: 0.0,
                user_time_ms: 0.0,
                exec_state: ThreadExecState::Unknown,
                frames: Vec::new(),
                error: Some("dbghelp engine mutex poisoned".to_string()),
            };
        };

        // SAFETY: opens target thread in current process with minimal required rights.
        let raw_handle = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                tid,
            )
        };
        if raw_handle.is_null() {
            return CapturedStack {
                tid,
                thread_name: None,
                suspend_us: 0,
                total_capture_us: qpc_elapsed_us(total_t0),
                kernel_time_ms: 0.0,
                user_time_ms: 0.0,
                exec_state: ThreadExecState::Unknown,
                frames: Vec::new(),
                error: Some(format!("OpenThread({tid}) failed")),
            };
        }
        let handle = HandleGuard(raw_handle);

        let (kernel_100ns, user_100ns) = query_thread_times(handle.0);
        let kernel_time_ms = (kernel_100ns as f64) / 10_000.0;
        let user_time_ms = (user_100ns as f64) / 10_000.0;

        // SAFETY: `AlignedContext` is 16-byte aligned and zero-initialized before setting flags.
        let mut aligned_ctx: AlignedContext = unsafe { core::mem::zeroed() };
        aligned_ctx.0.ContextFlags = CONTEXT_FULL_AMD64;

        let mut copy_len = 0usize;
        let mut ctx_ok = false;
        let suspend_t0 = qpc_now();
        {
            let Some(_suspend_guard) = SuspendGuard::try_suspend(handle.0) else {
                return CapturedStack {
                    tid,
                    thread_name: None,
                    suspend_us: 0,
                    total_capture_us: qpc_elapsed_us(total_t0),
                    kernel_time_ms,
                    user_time_ms,
                    exec_state: ThreadExecState::Unknown,
                    frames: Vec::new(),
                    error: Some(format!("SuspendThread({tid}) failed")),
                };
            };

            // CRITICAL SECTION: target thread is suspended!
            // Zero heap allocations, zero mutexes, zero `dbghelp` calls here.
            // SAFETY: target thread is suspended; `aligned_ctx` is 16-byte aligned.
            if unsafe { GetThreadContext(handle.0, &mut aligned_ctx.0) } != 0 {
                ctx_ok = true;
                let rsp = aligned_ctx.0.Rsp as usize;
                if rsp != 0 {
                    // SAFETY: `VirtualQuery` is a direct syscall querying stack page bounds.
                    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
                    let vq = unsafe {
                        VirtualQuery(
                            rsp as *const c_void,
                            &mut mbi,
                            core::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                        )
                    };
                    if vq != 0 && mbi.State == MEM_COMMIT {
                        let region_base = mbi.BaseAddress as usize;
                        let region_end = region_base.saturating_add(mbi.RegionSize);
                        if region_end > rsp {
                            let avail = region_end - rsp;
                            copy_len = avail.min(eng.stack_scratch.len());
                            // SAFETY: `[rsp .. rsp + copy_len)` lies inside a committed
                            // memory region of the suspended thread's stack; `stack_scratch`
                            // is pre-allocated and disjoint.
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    rsp as *const u8,
                                    eng.stack_scratch.as_mut_ptr(),
                                    copy_len,
                                );
                            }
                        }
                    }
                }
            }
            // `_suspend_guard` drops here -> `ResumeThread` fires unconditionally!
        }
        let suspend_us = qpc_elapsed_us(suspend_t0);

        if !ctx_ok {
            return CapturedStack {
                tid,
                thread_name: None,
                suspend_us,
                total_capture_us: qpc_elapsed_us(total_t0),
                kernel_time_ms,
                user_time_ms,
                exec_state: ThreadExecState::Unknown,
                frames: Vec::new(),
                error: Some(format!("GetThreadContext({tid}) failed")),
            };
        }

        // Target thread is now running freely again. Unwind from our immutable snapshot!
        let initial_rip = aligned_ctx.0.Rip;
        let initial_rsp = aligned_ctx.0.Rsp;
        let mut raw_pcs = [0u64; MAX_STACK_FRAMES];
        let mut pc_count = 0usize;

        // SAFETY: process pseudo-handle.
        let h_proc = unsafe { GetCurrentProcess() };

        if let Some(fns) = &eng.fns {
            let _snap_guard = ActiveSnapGuard::install(initial_rsp, &eng.stack_scratch[..copy_len]);
            // SAFETY: `STACKFRAME64` is plain C data.
            let mut frame: STACKFRAME64 = unsafe { core::mem::zeroed() };
            frame.AddrPC.Offset = aligned_ctx.0.Rip;
            frame.AddrPC.Mode = AddrModeFlat;
            frame.AddrFrame.Offset = aligned_ctx.0.Rbp;
            frame.AddrFrame.Mode = AddrModeFlat;
            frame.AddrStack.Offset = aligned_ctx.0.Rsp;
            frame.AddrStack.Mode = AddrModeFlat;

            let mut prev_sp = u64::MAX;
            while pc_count < max_frames {
                // SAFETY: `DBGHELP_ENGINE` mutex is held; `read_snapshot_memory` reads stack
                // bytes strictly from our immutable snapshot while the target runs freely.
                let ok = unsafe {
                    (fns.stack_walk64)(
                        u32::from(IMAGE_FILE_MACHINE_AMD64),
                        h_proc,
                        core::ptr::null_mut(),
                        &mut frame,
                        (&mut aligned_ctx.0 as *mut CONTEXT).cast::<c_void>(),
                        Some(read_snapshot_memory),
                        Some(lookup_function_table_64),
                        Some(fns.sym_get_module_base64),
                        None,
                    )
                };
                if ok == 0 {
                    break;
                }
                let pc = frame.AddrPC.Offset;
                if pc == 0 {
                    break;
                }
                if pc_count > 0 && raw_pcs[pc_count - 1] == pc && frame.AddrStack.Offset == prev_sp
                {
                    break;
                }
                prev_sp = frame.AddrStack.Offset;
                raw_pcs[pc_count] = pc;
                pc_count += 1;
                if frame.AddrReturn.Offset == 0 {
                    break;
                }
            }
        }

        if pc_count == 0 && initial_rip != 0 {
            raw_pcs[0] = initial_rip;
            pc_count = 1;
        }

        let mut frames = Vec::with_capacity(pc_count);
        for &pc in &raw_pcs[..pc_count] {
            frames.push(eng.symbolize_pc(h_proc, pc));
        }

        let exec_state = infer_exec_state(
            tid,
            total_t0,
            kernel_100ns.saturating_add(user_100ns),
            &frames,
        );

        CapturedStack {
            tid,
            thread_name: None,
            suspend_us,
            total_capture_us: qpc_elapsed_us(total_t0),
            kernel_time_ms,
            user_time_ms,
            exec_state,
            frames,
            error: None,
        }
    }

    pub(super) fn capture_self_stack(skip: usize, max_frames: usize) -> CapturedStack {
        let t0 = qpc_now();
        let tid = current_tid();
        let limit = max_frames.clamp(1, MAX_STACK_FRAMES);
        let mut raw = [core::ptr::null_mut::<c_void>(); MAX_STACK_FRAMES];
        // SAFETY: `raw` has length `MAX_STACK_FRAMES >= limit`.
        let count = unsafe {
            RtlCaptureStackBackTrace(
                skip as u32,
                limit as u32,
                raw.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        } as usize;

        // SAFETY: pseudo-handles for current thread & process.
        let (kernel_100ns, user_100ns) = unsafe { query_thread_times(GetCurrentThread()) };
        let h_proc = unsafe { GetCurrentProcess() };

        let mut frames = Vec::with_capacity(count);
        if let Ok(mut eng) = engine().lock() {
            for &ptr in &raw[..count.min(limit)] {
                let pc = ptr as u64;
                if pc != 0 {
                    frames.push(eng.symbolize_pc(h_proc, pc));
                }
            }
        }

        CapturedStack {
            tid,
            thread_name: std::thread::current().name().map(str::to_string),
            suspend_us: 0,
            total_capture_us: qpc_elapsed_us(t0),
            kernel_time_ms: (kernel_100ns as f64) / 10_000.0,
            user_time_ms: (user_100ns as f64) / 10_000.0,
            exec_state: ThreadExecState::CpuSpinning,
            frames,
            error: None,
        }
    }
}
