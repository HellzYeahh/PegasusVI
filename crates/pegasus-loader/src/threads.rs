//! Process-wide thread lifecycle forwarding and ordered process-exit teardown
//! for mapped Xbox title images.
//!
//! Prepared title binaries have their native entry points and TLS callback
//! pointers stripped so Windows will not run them automatically. A linker-placed
//! host TLS callback in `.CRT$XLAV` intercepts every `DLL_THREAD_ATTACH` and
//! `DLL_THREAD_DETACH` across the process and replays those notices onto all
//! attached title modules in Windows loader order. On process exit, a CRT
//! `atexit` hook terminates peer threads and delivers `DLL_PROCESS_DETACH`
//! (DLLs in reverse attach order, then the main executable) under a 5-second
//! hard-termination watchdog.

use std::collections::HashSet;
use std::ffi::{CStr, c_void};
use std::sync::atomic as atom;
use std::sync::{Arc, Mutex, MutexGuard, Once};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading as wdk_thr;
use windows_sys::Win32::{
    Foundation as win_base,
    System::{Diagnostics::ToolHelp as win_th, LibraryLoader as win_lib, Threading as win_thr},
};

use crate::{DLL_PROCESS_DETACH, LoadedImage};

const REASON_THREAD_ATTACH: u32 = 2;
const REASON_THREAD_DETACH: u32 = 3;
const EXIT_WATCHDOG_LIMIT: Duration = Duration::from_secs(5);

struct TrackedModule<T> {
    base: usize,
    is_dll: bool,
    has_static_tls: bool,
    attached: bool,
    suppress_thread_dllmain: bool,
    payload: T,
}

/// Ordered lifecycle table for mapped title images (generic over payload for pure unit tests).
struct LifecycleTable<T> {
    entries: Vec<TrackedModule<T>>,
}

impl<T: Clone> LifecycleTable<T> {
    const fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn register(&mut self, base: usize, is_dll: bool, has_static_tls: bool, payload: T) {
        self.entries.retain(|item| item.base != base);
        self.entries.push(TrackedModule {
            base,
            is_dll,
            has_static_tls,
            attached: false,
            suppress_thread_dllmain: false,
            payload,
        });
    }

    /// Marks `base` attached and moves it to the tail to reflect initialization order.
    fn mark_attached(&mut self, base: usize) {
        if let Some(idx) = self.entries.iter().position(|item| item.base == base) {
            let mut item = self.entries.remove(idx);
            item.attached = true;
            self.entries.push(item);
        }
    }

    fn mark_detached(&mut self, base: usize) {
        if let Some(item) = self.entries.iter_mut().find(|item| item.base == base) {
            item.attached = false;
        }
    }

    fn unregister(&mut self, base: usize) {
        self.entries.retain(|item| item.base != base);
    }

    fn disable_thread_dllmain(&mut self, base: usize) -> Option<bool> {
        let entry = self.entries.iter_mut().find(|item| item.base == base)?;
        if entry.has_static_tls {
            return Some(false);
        }
        entry.suppress_thread_dllmain = true;
        Some(true)
    }

    fn snapshot_attached(&self) -> Vec<(T, bool)> {
        self.entries
            .iter()
            .filter(|item| item.attached)
            .map(|item| (item.payload.clone(), !item.suppress_thread_dllmain))
            .collect()
    }

    /// Marks all attached entries detached and returns `(dlls, exes)` in reverse attach order.
    fn drain_for_process_exit(&mut self) -> (Vec<T>, Vec<T>) {
        let mut dlls = Vec::new();
        let mut exes = Vec::new();
        for item in self.entries.iter_mut().rev() {
            if !item.attached {
                continue;
            }
            item.attached = false;
            if item.is_dll {
                dlls.push(item.payload.clone());
            } else {
                exes.push(item.payload.clone());
            }
        }
        (dlls, exes)
    }
}

static MODULE_TABLE: Mutex<LifecycleTable<Arc<LoadedImage>>> = Mutex::new(LifecycleTable::empty());
static PROCESS_EXITING: atom::AtomicBool = atom::AtomicBool::new(false);

fn lock_table() -> MutexGuard<'static, LifecycleTable<Arc<LoadedImage>>> {
    MODULE_TABLE.lock().unwrap_or_else(|err| err.into_inner())
}

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> i32;
}

/// Records a newly mapped image so it can receive thread notices once attached.
pub(crate) fn mapped(image: &LoadedImage) {
    // Keep the `.CRT$XLAV` callback reference alive against linker section GC.
    // SAFETY: volatile read of our own static function pointer.
    unsafe { std::ptr::from_ref(&HOST_TLS_CALLBACK).read_volatile() };

    let info = image.info();
    lock_table().register(
        image.base(),
        info.is_dll(),
        info.tls.is_some(),
        Arc::new(image.clone()),
    );
}

/// Marks `base` as initialized in attach order and registers our process-exit hook.
pub(crate) fn attached(base: usize) {
    lock_table().mark_attached(base);

    static REGISTER_EXIT: Once = Once::new();
    // Register ahead of title `atexit` handlers so CRT LIFO runs title exit
    // callbacks first, followed by our `DLL_PROCESS_DETACH` sequence.
    // SAFETY: registering an `extern "C" fn()` with the host CRT exit table.
    REGISTER_EXIT.call_once(|| unsafe {
        atexit(process_exit_teardown);
    });
}

pub(crate) fn detached(base: usize) {
    lock_table().mark_detached(base);
}

pub(crate) fn unmapped(base: usize) {
    lock_table().unregister(base);
}

/// Implements `DisableThreadLibraryCalls` for a title module base address.
///
/// Returns `None` if `base` is not a tracked title image, `Some(false)` when
/// the image uses static TLS (matching Windows), or `Some(true)` on success.
pub fn disable_thread_calls(base: usize) -> Option<bool> {
    lock_table().disable_thread_dllmain(base)
}

/// Linker-placed PE TLS callback sorted ahead of `.CRT$XLB` so it runs before
/// standard host callbacks on every thread creation and exit.
#[used]
#[unsafe(link_section = ".CRT$XLAV")]
static HOST_TLS_CALLBACK: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) =
    on_host_tls_event;

unsafe extern "system" fn on_host_tls_event(_: *mut c_void, reason: u32, _: *mut c_void) {
    if reason != REASON_THREAD_ATTACH && reason != REASON_THREAD_DETACH {
        return;
    }
    if PROCESS_EXITING.load(atom::Ordering::SeqCst) {
        return;
    }

    // Snapshot while holding the mutex, then release before invoking title code
    // because callbacks may dynamically load or attach additional modules.
    let targets = lock_table().snapshot_attached();
    if targets.is_empty() {
        return;
    }

    // Rust's standard library initializes its own per-thread state after PE TLS
    // callbacks return and aborts if title-triggered logging touches that state
    // prematurely. Preserve and restore our host module's static TLS slice around attach.
    let _tls_restore = (reason == REASON_THREAD_ATTACH && current_thread_started_in_host_module())
        .then(HostTlsBackup::capture);

    #[cfg(feature = "diagnostics")]
    if reason == REASON_THREAD_ATTACH {
        crate::tls_guard::arm_current_thread();
    }

    let forward_one = |(img, call_dllmain): &(Arc<LoadedImage>, bool)| {
        // SAFETY: all attached modules have bound IAT entries.
        unsafe { img.notify(reason, *call_dllmain, std::ptr::null_mut()) };
    };

    if reason == REASON_THREAD_ATTACH {
        targets.iter().for_each(forward_one);
    } else {
        targets.iter().rev().for_each(forward_one);
    }
}

/// CRT `atexit` handler emulating Windows `ExitProcess` teardown order for
/// mapped title images.
extern "C" fn process_exit_teardown() {
    let (dlls, exes) = lock_table().drain_for_process_exit();
    PROCESS_EXITING.store(true, atom::Ordering::SeqCst);
    if dlls.is_empty() && exes.is_empty() {
        return;
    }

    // When `pegasus-loader` runs inside `pegasus_runtime.dll` (Native PE mode),
    // CRT `atexit` executes inside `DllMain(DLL_PROCESS_DETACH)` while Windows
    // holds the OS loader lock and has already terminated peer threads. Never
    // spawn a watchdog thread under the loader lock.
    if !running_in_primary_exe() {
        let terminating_sentinel = std::ptr::without_provenance_mut::<c_void>(1);
        for img in dlls.iter().chain(&exes) {
            // SAFETY: attached companion modules are bound; non-null `reserved` signals exit.
            unsafe { img.notify(DLL_PROCESS_DETACH, true, terminating_sentinel) };
        }
        return;
    }

    tracing::info!(
        images = dlls.len() + exes.len(),
        "process exit: stopping peer threads and detaching title modules"
    );

    let watchdog_tid = launch_exit_watchdog();
    terminate_peer_threads(watchdog_tid);

    let terminating_sentinel = std::ptr::without_provenance_mut::<c_void>(1);
    for img in dlls.iter().chain(&exes) {
        // SAFETY: attached modules are bound; non-null `reserved` signals process exit.
        unsafe { img.notify(DLL_PROCESS_DETACH, true, terminating_sentinel) };
    }
}

/// Spawns a lock-free hard-exit watchdog before stopping peer threads (a killed
/// thread could hold the heap or loader lock, blocking later thread creation).
fn launch_exit_watchdog() -> u32 {
    static WATCHDOG_TID: atom::AtomicU32 = atom::AtomicU32::new(0);
    drop(std::thread::spawn(|| {
        // SAFETY: reads current OS thread ID.
        let tid = unsafe { win_thr::GetCurrentThreadId() };
        WATCHDOG_TID.store(tid, atom::Ordering::SeqCst);
        std::thread::sleep(EXIT_WATCHDOG_LIMIT);
        force_terminate_self();
    }));

    let started = Instant::now();
    loop {
        let tid = WATCHDOG_TID.load(atom::Ordering::SeqCst);
        if tid != 0 {
            return tid;
        }
        if started.elapsed() >= EXIT_WATCHDOG_LIMIT {
            force_terminate_self();
        }
        std::thread::yield_now();
    }
}

/// Immediately terminates the current process without touching heap or locks.
fn force_terminate_self() {
    // SAFETY: terminating our own exiting process after deadline expiry.
    unsafe {
        win_thr::TerminateProcess(win_thr::GetCurrentProcess(), 1);
    }
}

/// Terminates all other threads in this process except `watchdog_tid` and
/// Windows thread-pool workers starting inside `ntdll.dll` (whose termination
/// triggers OS fail-fast).
fn terminate_peer_threads(watchdog_tid: u32) {
    // SAFETY: plain process/thread ID queries.
    let (pid, self_tid) = unsafe {
        (
            win_thr::GetCurrentProcessId(),
            win_thr::GetCurrentThreadId(),
        )
    };
    let mut processed = HashSet::new();

    loop {
        let discovered = snapshot_peer_tids(pid, self_tid, watchdog_tid);
        let fresh: Vec<u32> = discovered
            .into_iter()
            .filter(|tid| processed.insert(*tid))
            .collect();
        if fresh.is_empty() {
            break;
        }
        for tid in fresh {
            terminate_non_pool_thread(tid);
        }
    }
}

fn terminate_non_pool_thread(tid: u32) {
    let flags = win_thr::THREAD_TERMINATE | win_thr::THREAD_QUERY_INFORMATION;
    // SAFETY: opens a peer thread in this exiting process.
    let handle = unsafe { win_thr::OpenThread(flags, 0, tid) };
    if handle.is_null() {
        return;
    }
    if !thread_starts_in_module(handle, Some(c"ntdll.dll")) {
        // SAFETY: peer thread is not an OS thread-pool worker; process is exiting.
        unsafe { win_thr::TerminateThread(handle, 0) };
    }
    // SAFETY: closes the handle obtained from `OpenThread`.
    unsafe { win_base::CloseHandle(handle) };
}

fn snapshot_peer_tids(pid: u32, self_tid: u32, skip_tid: u32) -> Vec<u32> {
    // SAFETY: enumerates threads via Win32 ToolHelp snapshot.
    let snap = unsafe { win_th::CreateToolhelp32Snapshot(win_th::TH32CS_SNAPTHREAD, 0) };
    if snap == win_base::INVALID_HANDLE_VALUE {
        return Vec::new();
    }
    let mut out = Vec::new();
    // SAFETY: zero-initialized `THREADENTRY32` with `dwSize` set before iteration.
    let mut entry: win_th::THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<win_th::THREADENTRY32>() as u32;

    // SAFETY: `snap` is open and `entry.dwSize` matches struct size.
    let mut has_entry = unsafe { win_th::Thread32First(snap, &mut entry) } != 0;
    while has_entry {
        if entry.th32OwnerProcessID == pid
            && entry.th32ThreadID != self_tid
            && entry.th32ThreadID != skip_tid
        {
            out.push(entry.th32ThreadID);
        }
        // SAFETY: advancing ToolHelp thread enumeration.
        has_entry = unsafe { win_th::Thread32Next(snap, &mut entry) } != 0;
    }
    // SAFETY: closing our ToolHelp snapshot handle.
    unsafe { win_base::CloseHandle(snap) };
    out
}

/// Mirror of `IMAGE_TLS_DIRECTORY64` emitted by MSVC/LLD as `_tls_used`.
#[repr(C)]
struct HostTlsDirectory64 {
    raw_start: usize,
    raw_end: usize,
    slot_index_ptr: *const u32,
    callbacks_va: usize,
    zero_fill_size: u32,
    characteristics: u32,
}

unsafe extern "C" {
    static _tls_used: HostTlsDirectory64;
}

/// RAII backup of the host executable's static TLS block for the current thread.
struct HostTlsBackup {
    block_ptr: *mut u8,
    saved_bytes: Vec<u8>,
}

impl HostTlsBackup {
    fn capture() -> Self {
        let tls_array: *const *mut u8;
        // SAFETY: reads `TEB.ThreadLocalStoragePointer` and `_tls_used` initialized
        // by Windows prior to invoking PE TLS callbacks on this thread.
        let (block_ptr, block_len) = unsafe {
            std::arch::asm!(
                "mov {}, gs:[0x58]",
                out(reg) tls_array,
                options(nostack, readonly)
            );
            let dir = &raw const _tls_used;
            let slot = (*dir).slot_index_ptr.read() as usize;
            let block_ptr = *tls_array.add(slot);
            let raw_span = (*dir).raw_end.saturating_sub((*dir).raw_start);
            let block_len = raw_span + (*dir).zero_fill_size as usize;
            (block_ptr, block_len)
        };
        // SAFETY: current thread's static TLS block spans `block_len` readable bytes.
        let saved_bytes = unsafe { std::slice::from_raw_parts(block_ptr, block_len) }.to_vec();
        Self {
            block_ptr,
            saved_bytes,
        }
    }
}

impl Drop for HostTlsBackup {
    fn drop(&mut self) {
        // SAFETY: restores the identical static TLS slice on the same thread.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.saved_bytes.as_ptr(),
                self.block_ptr,
                self.saved_bytes.len(),
            );
        }
    }
}

fn own_module_handle() -> win_base::HMODULE {
    let mut handle = std::ptr::null_mut();
    let flags = win_lib::GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
        | win_lib::GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    // SAFETY: resolves the HMODULE owning this code without altering refcount.
    let ok = unsafe {
        win_lib::GetModuleHandleExW(
            flags,
            (on_host_tls_event as *const ()) as *const u16,
            &mut handle,
        )
    };
    if ok != 0 {
        handle
    } else {
        std::ptr::null_mut()
    }
}

fn running_in_primary_exe() -> bool {
    let own = own_module_handle();
    if own.is_null() {
        return true;
    }
    // SAFETY: queries primary executable HMODULE without altering refcount.
    let primary = unsafe { win_lib::GetModuleHandleA(std::ptr::null()) };
    own == primary
}

fn current_thread_started_in_host_module() -> bool {
    // SAFETY: pseudo-handle representing the calling thread.
    let this_thread = unsafe { win_thr::GetCurrentThread() };
    thread_starts_in_handle(this_thread, own_module_handle())
}

/// Returns true when `thread`'s Win32 start address falls inside `expected_module`.
fn thread_starts_in_handle(thread: win_base::HANDLE, expected_module: win_base::HMODULE) -> bool {
    if expected_module.is_null() {
        return false;
    }
    let mut start_addr = 0usize;
    // SAFETY: queries one pointer-sized Win32 start address for `thread`.
    let nt_status = unsafe {
        wdk_thr::NtQueryInformationThread(
            thread,
            wdk_thr::ThreadQuerySetWin32StartAddress,
            (&raw mut start_addr).cast::<c_void>(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    if nt_status != 0 {
        return false;
    }

    let mut owner_module = std::ptr::null_mut();
    let query_flags = win_lib::GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
        | win_lib::GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    // SAFETY: resolves owning HMODULE for `start_addr` without altering refcount.
    let resolved = unsafe {
        win_lib::GetModuleHandleExW(query_flags, start_addr as *const u16, &mut owner_module)
    };
    resolved != 0 && owner_module == expected_module
}

/// Returns true when `thread`'s Win32 start address falls inside `module_name`
/// (or the host executable when `module_name` is `None`).
fn thread_starts_in_module(thread: win_base::HANDLE, module_name: Option<&CStr>) -> bool {
    let query_name = module_name.map_or(std::ptr::null(), |name| name.as_ptr().cast::<u8>());
    // SAFETY: queries an existing loaded module handle without incrementing refcount.
    let expected_module = unsafe { win_lib::GetModuleHandleA(query_name) };
    thread_starts_in_handle(thread, expected_module)
}

#[cfg(test)]
mod thread_lifecycle_tests {
    use super::{LifecycleTable, disable_thread_calls, thread_starts_in_module, win_thr};

    #[test]
    fn lifecycle_table_orders_attach_and_exit_detach() {
        let mut tbl = LifecycleTable::empty();
        tbl.register(0x1000, false, true, "game.exe");
        tbl.register(0x2000, true, false, "a.dll");
        tbl.register(0x3000, true, true, "b.dll");

        assert_eq!(tbl.disable_thread_dllmain(0x3000), Some(false));
        assert_eq!(tbl.disable_thread_dllmain(0x2000), Some(true));
        assert_eq!(tbl.disable_thread_dllmain(0x9999), None);

        tbl.mark_attached(0x3000);
        tbl.mark_attached(0x2000);
        tbl.mark_attached(0x1000);
        assert_eq!(
            tbl.snapshot_attached(),
            vec![("b.dll", true), ("a.dll", false), ("game.exe", true)]
        );

        let (dlls, exes) = tbl.drain_for_process_exit();
        assert_eq!(dlls, vec!["a.dll", "b.dll"]);
        assert_eq!(exes, vec!["game.exe"]);
        assert!(tbl.snapshot_attached().is_empty());
    }

    #[test]
    fn host_thread_origin_detection_distinguishes_exe_and_ntdll() {
        let (in_exe, in_ntdll) = std::thread::spawn(|| {
            // SAFETY: pseudo-handle of this thread.
            let me = unsafe { win_thr::GetCurrentThread() };
            (
                thread_starts_in_module(me, None),
                thread_starts_in_module(me, Some(c"ntdll.dll")),
            )
        })
        .join()
        .expect("join probe thread");
        assert!(in_exe);
        assert!(!in_ntdll);
        assert_eq!(disable_thread_calls(0xDEAD_BEEF), None);
    }
}
