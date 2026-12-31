//! Title application lifecycle, window subclassing, Ghost-Mode headless window
//! control, graceful suspend/shutdown, and clean process relaunch handoff.
//!
//! On Xbox Series consoles, closing or relaunching a title first invokes
//! registered suspend callbacks with a 1-second deadline and then terminates
//! the process cleanly. This module intercepts top-level Win32 window creation,
//! fits oversized console render extents to the desktop work area, suppresses
//! Win32 menu-modal pauses (`Alt`/`F10`), routes overlay/mouse messages, and
//! enforces `PEGASUS_HIDDEN_WINDOW=1` Ghost-Mode visibility rules.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::{OsString, c_void};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{
    CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, HINSTANCE, HWND, LPARAM, LRESULT,
    RECT, WPARAM,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, TerminateProcess, WaitForSingleObject,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

/// Win32 `ERROR_INVALID_PARAMETER`.
const ERR_INVALID_PARAM: u32 = 87;

/// Maximum time granted to title suspend routines before process exit proceeds.
const SUSPEND_TIMEOUT: Duration = Duration::from_secs(1);

/// Maximum time a relaunched process waits for its predecessor to exit.
const PREDECESSOR_WAIT_MS: u32 = 30_000;

/// Environment variable passing an inheritable handle to the exiting instance.
const PREDECESSOR_HANDLE_ENV: &str = "PEGASUS_RELAUNCHED_FROM";

/// Window property storing the title's original `WNDPROC`.
const ORIG_WNDPROC_PROP: PCWSTR = w!("pegasus.orig_wndproc");

type AppStateCallback = extern "system" fn(quiesced: u8, user_ctx: *mut c_void);

#[derive(Clone, Copy)]
struct SuspendHook {
    token: usize,
    callback: AppStateCallback,
    user_ctx: usize,
}

struct SuspendTable {
    next_token: AtomicUsize,
    entries: Mutex<Vec<SuspendHook>>,
}

impl SuspendTable {
    const fn new() -> Self {
        Self {
            next_token: AtomicUsize::new(1),
            entries: Mutex::new(Vec::new()),
        }
    }

    fn lock_entries(&self) -> MutexGuard<'_, Vec<SuspendHook>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn register(&self, callback: AppStateCallback, user_ctx: *mut c_void) -> usize {
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        self.lock_entries().push(SuspendHook {
            token,
            callback,
            user_ctx: user_ctx as usize,
        });
        token
    }

    fn unregister(&self, token: usize) {
        self.lock_entries().retain(|entry| entry.token != token);
    }

    fn snapshot(&self) -> Vec<SuspendHook> {
        self.lock_entries().clone()
    }
}

static SUSPEND_TABLE: SuspendTable = SuspendTable::new();

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<AppStateCallback>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(callback) = routine else {
        return ERR_INVALID_PARAM;
    };
    if registration.is_null() {
        return ERR_INVALID_PARAM;
    }
    let token = SUSPEND_TABLE.register(callback, context);
    // SAFETY: Caller supplies a non-null out pointer for the registration token.
    unsafe { registration.write(token) };
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    SUSPEND_TABLE.unregister(registration);
}

fn hidden_window_requested() -> bool {
    pegasus_core::switch::on("PEGASUS_HIDDEN_WINDOW")
}

/// Adjusts top-level window creation styles when `PEGASUS_HIDDEN_WINDOW=1`:
/// strips `WS_VISIBLE` and adds `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` so the
/// title's own window never steals focus or appears on screen/taskbar.
fn adjust_window_styles(parent: HWND, ex_style: u32, style: u32, hidden: bool) -> (u32, u32) {
    if hidden && parent.is_null() {
        (
            ex_style | wm::WS_EX_NOACTIVATE | wm::WS_EX_TOOLWINDOW,
            style & !wm::WS_VISIBLE,
        )
    } else {
        (ex_style, style)
    }
}

/// Translates a `ShowWindow` command when `PEGASUS_HIDDEN_WINDOW=1`.
fn effective_show_cmd(cmd_show: i32, hidden: bool) -> i32 {
    if hidden { wm::SW_HIDE } else { cmd_show }
}

/// Scales `(width, height)` proportionally to fit inside `work_area` minus
/// `frame_overhead`, preserving client aspect ratio; leaves non-positive sizes
/// (such as `CW_USEDEFAULT`) unchanged.
fn compute_fitted_outer_size(
    work_area: &RECT,
    width: i32,
    height: i32,
    frame_overhead: (i32, i32),
) -> (i32, i32) {
    let (pad_x, pad_y) = frame_overhead;
    let avail_w = work_area.right - work_area.left - pad_x;
    let avail_h = work_area.bottom - work_area.top - pad_y;
    if width <= 0 || height <= 0 || avail_w <= 0 || avail_h <= 0 {
        return (width, height);
    }
    if width <= avail_w && height <= avail_h {
        return (width + pad_x, height + pad_y);
    }
    let ratio = (f64::from(avail_w) / f64::from(width)).min(f64::from(avail_h) / f64::from(height));
    let client_w = (f64::from(width) * ratio) as i32;
    let client_h = (f64::from(height) * ratio) as i32;
    (client_w + pad_x, client_h + pad_y)
}

/// Fits and centers top-level windows whose requested dimensions exceed the
/// primary monitor work area.
fn resolve_window_geometry(
    parent: HWND,
    orig_x: i32,
    orig_y: i32,
    orig_w: i32,
    orig_h: i32,
    frame_overhead: (i32, i32),
) -> (i32, i32, i32, i32) {
    if !parent.is_null() {
        return (orig_x, orig_y, orig_w, orig_h);
    }
    let mut work_area = RECT::default();
    // SAFETY: `work_area` is a writable `RECT` populated by `SystemParametersInfoW`.
    let ok = unsafe {
        wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut work_area).cast(), 0)
    };
    if ok == 0 {
        return (orig_x, orig_y, orig_w, orig_h);
    }
    let (fit_w, fit_h) = compute_fitted_outer_size(&work_area, orig_w, orig_h, frame_overhead);
    if (fit_w, fit_h) == (orig_w, orig_h) {
        return (orig_x, orig_y, orig_w, orig_h);
    }
    tracing::debug!(
        requested_w = orig_w,
        requested_h = orig_h,
        fitted_w = fit_w,
        fitted_h = fit_h,
        "fitted title window to desktop work area"
    );
    let centered_x = work_area.left + (work_area.right - work_area.left - fit_w) / 2;
    let centered_y = work_area.top + (work_area.bottom - work_area.top - fit_h) / 2;
    (centered_x, centered_y, fit_w, fit_h)
}

/// Computes non-client border overhead when the title creates an overlapped
/// top-level ANSI window sized to an extended ultrawide/16:10 output extent.
fn extended_client_frame_overhead(
    parent: HWND,
    style: u32,
    ex_style: u32,
    has_menu: bool,
    width: i32,
    height: i32,
) -> (i32, i32) {
    if !parent.is_null() || (style & wm::WS_OVERLAPPEDWINDOW) != wm::WS_OVERLAPPEDWINDOW {
        return (0, 0);
    }
    let dims = (width as u32, height as u32);
    if !pegasus_game::settings::is_extended_output_size(dims.0, dims.1)
        || crate::settings::requested_resolution() != Some(dims)
    {
        return (0, 0);
    }
    let mut border_rect = RECT::default();
    // SAFETY: `border_rect` is a writable stack `RECT`; styles match window creation.
    let ok =
        unsafe { wm::AdjustWindowRectEx(&mut border_rect, style, i32::from(has_menu), ex_style) };
    if ok == 0 {
        return (0, 0);
    }
    (
        border_rect.right - border_rect.left,
        border_rect.bottom - border_rect.top,
    )
}

pub extern "system" fn CreateWindowExW(
    dw_ex_style: u32,
    class_name: PCWSTR,
    window_name: PCWSTR,
    dw_style: u32,
    pos_x: i32,
    pos_y: i32,
    width_px: i32,
    height_px: i32,
    parent_hwnd: HWND,
    hmenu: HMENU,
    hinst: HINSTANCE,
    lp_param: *const c_void,
) -> HWND {
    let hidden = hidden_window_requested();
    let (fit_x, fit_y, fit_w, fit_h) =
        resolve_window_geometry(parent_hwnd, pos_x, pos_y, width_px, height_px, (0, 0));
    let (adj_ex, adj_style) = adjust_window_styles(parent_hwnd, dw_ex_style, dw_style, hidden);
    // SAFETY: Forwards title creation arguments with validated geometry and Ghost-Mode styles.
    let hwnd = unsafe {
        wm::CreateWindowExW(
            adj_ex,
            class_name,
            window_name,
            adj_style,
            fit_x,
            fit_y,
            fit_w,
            fit_h,
            parent_hwnd,
            hmenu,
            hinst,
            lp_param,
        )
    };
    attach_window_hooks(hwnd, hidden);
    hwnd
}

pub extern "system" fn CreateWindowExA(
    dw_ex_style: u32,
    class_name: PCSTR,
    window_name: PCSTR,
    dw_style: u32,
    pos_x: i32,
    pos_y: i32,
    width_px: i32,
    height_px: i32,
    parent_hwnd: HWND,
    hmenu: HMENU,
    hinst: HINSTANCE,
    lp_param: *const c_void,
) -> HWND {
    let hidden = hidden_window_requested();
    let (adj_ex, adj_style) = adjust_window_styles(parent_hwnd, dw_ex_style, dw_style, hidden);
    let overhead = extended_client_frame_overhead(
        parent_hwnd,
        adj_style,
        adj_ex,
        !hmenu.is_null(),
        width_px,
        height_px,
    );
    let (fit_x, fit_y, fit_w, fit_h) =
        resolve_window_geometry(parent_hwnd, pos_x, pos_y, width_px, height_px, overhead);
    // SAFETY: Forwards title creation arguments with validated client-fitted geometry and styles.
    let hwnd = unsafe {
        wm::CreateWindowExA(
            adj_ex,
            class_name,
            window_name,
            adj_style,
            fit_x,
            fit_y,
            fit_w,
            fit_h,
            parent_hwnd,
            hmenu,
            hinst,
            lp_param,
        )
    };
    attach_window_hooks(hwnd, hidden);
    hwnd
}

/// Intercepts the title's `ShowWindow` so `PEGASUS_HIDDEN_WINDOW=1` keeps the
/// title window strictly hidden (`SW_HIDE`) instead of popping up over the desktop.
pub extern "system" fn ShowWindow(hwnd: HWND, cmd_show: i32) -> i32 {
    let cmd = effective_show_cmd(cmd_show, hidden_window_requested());
    // SAFETY: Forwarding the title's `ShowWindow` handle with validated show command.
    unsafe { wm::ShowWindow(hwnd, cmd) }
}

fn attach_window_hooks(hwnd: HWND, hidden: bool) {
    #[cfg(windows)]
    {
        let handler = super::gameinput::mouse::handle_window_message;
        pegasus_gpu::on_presenter_message(Some(handler));
    }
    if hwnd.is_null() {
        return;
    }
    // SAFETY: Subclasses the window just created on this thread and saves the prior WNDPROC first.
    unsafe {
        let prev_proc = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, ORIG_WNDPROC_PROP, prev_proc as *mut c_void);
        wm::SetWindowLongPtrW(
            hwnd,
            wm::GWLP_WNDPROC,
            subclass_wndproc as *const () as isize,
        );
    }
    if !hidden {
        crate::modules::theme::apply(hwnd);
    }
}

fn dispatch_host_overlay_message(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> Option<LRESULT> {
    if msg == wm::WM_SETTINGCHANGE {
        crate::modules::theme::apply_for_setting(hwnd, lparam);
    }
    if pegasus_gpu::alt_enter(hwnd, msg, wparam, lparam) {
        return Some(0);
    }
    let handled_by_mouse =
        crate::modules::gameinput::mouse::handle_window_message(hwnd, msg, wparam, lparam);
    if handled_by_mouse {
        return Some(LRESULT::from(msg == wm::WM_SETCURSOR));
    }
    None
}

fn intercept_syscommand(msg: u32, wparam: WPARAM) -> Option<LRESULT> {
    if msg != wm::WM_SYSCOMMAND {
        return None;
    }
    let cmd = (wparam & 0xFFF0) as u32;
    if cmd == wm::SC_CLOSE {
        end_title("window closed", Box::new(|| {}));
        return Some(0);
    }
    // Block modal keyboard menu loop triggered by Alt or F10 (stalls title thread).
    if cmd == wm::SC_KEYMENU {
        return Some(0);
    }
    None
}

extern "system" fn subclass_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if let Some(res) = intercept_syscommand(msg, wparam)
        .or_else(|| dispatch_host_overlay_message(hwnd, msg, wparam, lparam))
    {
        return res;
    }
    // SAFETY: Retrieves the saved original WNDPROC stored during `attach_window_hooks`.
    unsafe {
        let saved = wm::GetPropW(hwnd, ORIG_WNDPROC_PROP);
        if msg == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, ORIG_WNDPROC_PROP);
        }
        let orig: wm::WNDPROC = std::mem::transmute::<*mut c_void, wm::WNDPROC>(saved);
        wm::CallWindowProcW(orig, hwnd, msg, wparam, lparam)
    }
}

fn flush_and_terminate() -> ! {
    crate::modules::xgamesave::flush_pending_commits();
    crate::modules::gameinput::shutdown();
    pegasus_gpu::pipeline::save_pipeline_cache();
    let _ = pegasus_gpu::hyperion_pieces::flush_recorded_pieces();
    pegasus_core::inquisitor::flush_reports();
    pegasus_core::inquisitor::shutdown();
    // SAFETY: Mirrors Xbox console termination once suspend routines finish or time out.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
    std::process::exit(0);
}

/// Requests a graceful clean title exit from the F1 Settings Menu (`Exit Game` button / `F4`),
/// running registered suspend callbacks, executing `before_terminate` (settings flush),
/// flushing pending game saves and pipeline caches, and terminating cleanly with exit code `0`.
pub(crate) fn request_clean_exit(reason: &'static str, before_terminate: Box<dyn FnOnce() + Send>) {
    end_title(reason, before_terminate);
}

/// Runs registered console suspend callbacks (with a 1-second watchdog deadline),
/// executes `after_suspend` exactly once, flushes saves/caches, and exits.
pub(crate) fn end_title(reason: &'static str, after_suspend: Box<dyn FnOnce() + Send>) {
    static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
    if SHUTTING_DOWN.swap(true, Ordering::SeqCst) {
        return;
    }

    let hooks = SUSPEND_TABLE.snapshot();
    tracing::info!(
        reason,
        callbacks = hooks.len(),
        "initiating title suspend sequence"
    );

    let post_action = Arc::new(Mutex::new(Some(after_suspend)));
    let complete_exit = move |outcome: &'static str| {
        let mut slot = post_action.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!(outcome, "terminating title process");
        if let Some(action) = slot.take() {
            action();
        }
        flush_and_terminate();
    };

    let watchdog_exit = complete_exit.clone();
    std::thread::spawn(move || {
        pegasus_tracy::thread_name("pegasus: title suspend routines");
        crate::modules::placement::pin_title_thread();
        for hook in hooks {
            (hook.callback)(1, hook.user_ctx as *mut c_void);
        }
        complete_exit("suspend callbacks finished");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_TIMEOUT);
        watchdog_exit("suspend deadline elapsed");
    });
}

/// Attaches an inheritable duplicate handle of the current process in `PEGASUS_RELAUNCHED_FROM`
/// so a replacement `pegasus` process waits until this instance exits before opening shared files.
pub(crate) fn pass_relaunch_handle(command: &mut Command) {
    let mut dup_handle: HANDLE = std::ptr::null_mut();
    // SAFETY: Creates an inheritable duplicate of the current process pseudo-handle.
    let current = unsafe { GetCurrentProcess() };
    let ok = unsafe {
        DuplicateHandle(
            current,
            current,
            current,
            &mut dup_handle,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    };
    if ok != 0 {
        command.env(PREDECESSOR_HANDLE_ENV, (dup_handle as usize).to_string());
    }
}

/// Spawns a replacement `pegasus` process with `args` after suspend completes; the
/// new process waits for this process handle to signal exit before resuming title files.
pub(crate) fn relaunch(args: Vec<OsString>) {
    let launch_result = std::env::current_exe().and_then(|exe_path| {
        let mut child_cmd = Command::new(exe_path);
        child_cmd.args(&args);
        pass_relaunch_handle(&mut child_cmd);
        child_cmd.spawn()
    });
    match launch_result {
        Ok(child) => tracing::info!(
            child_pid = child.id(),
            ?args,
            "spawned relaunched pegasus process"
        ),
        Err(err) => {
            tracing::warn!(error = %err, "failed to spawn relaunched pegasus process; exiting")
        }
    }
}

/// In a relaunched `pegasus` process, blocks up to 30 seconds for the predecessor
/// process to exit so shared save/storage files never overlap.
pub fn wait_for_previous() {
    let Some(raw_val) = pegasus_core::env::var(PREDECESSOR_HANDLE_ENV)
        .ok()
        .and_then(|txt| txt.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: Invoked once during single-threaded startup before spawning workers.
    unsafe { std::env::remove_var(PREDECESSOR_HANDLE_ENV) };
    let predecessor = raw_val as HANDLE;
    // SAFETY: Inherited process handle duplicated by `pass_relaunch_handle`.
    unsafe {
        WaitForSingleObject(predecessor, PREDECESSOR_WAIT_MS);
        CloseHandle(predecessor);
    }
}

pub(crate) fn module() -> HleModule {
    const DLL_PATTERNS: &[&str] = &[
        "api-ms-win-core-psm-appnotify-*",
        "ext-ms-win-rtcore-ntuser-window-*",
    ];
    let exports = vec![
        hle_export!(ShowWindow),
        hle_export!(CreateWindowExA),
        hle_export!(CreateWindowExW),
        hle_export!(RegisterAppStateChangeNotification),
        hle_export!(UnregisterAppStateChangeNotification),
    ];
    HleModule {
        name: "lifecycle",
        dlls: DLL_PATTERNS,
        exports,
    }
}

// Unit tests covering aspect-preserving window fitting, suspend registry, and Ghost-Mode overrides.
#[cfg(test)]
mod lifecycle_tests {
    use super::{
        ERR_INVALID_PARAM, HWND, RECT, SuspendTable, adjust_window_styles,
        compute_fitted_outer_size, effective_show_cmd, wm,
    };

    #[test]
    fn fitted_window_keeps_the_client_aspect_and_legacy_sizes() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1450,
        };
        assert_eq!(
            compute_fitted_outer_size(&area, 1920, 1200, (16, 39)),
            (1936, 1239)
        );
        assert_eq!(
            compute_fitted_outer_size(&area, 1920, 1080, (0, 0)),
            (1920, 1080)
        );
        assert_eq!(compute_fitted_outer_size(&area, 0, 0, (0, 0)), (0, 0));
        for (w, h) in [
            (2560, 1600),
            (3840, 2400),
            (2560, 1080),
            (3440, 1440),
            (3840, 1600),
            (5120, 1440),
        ] {
            let (outer_w, outer_h) = compute_fitted_outer_size(&area, w, h, (16, 39));
            assert!(outer_w <= 2560 && outer_h <= 1400);
            assert!(((outer_w - 16) * h - (outer_h - 39) * w).abs() <= w);
        }
    }

    #[test]
    fn hidden_window_strips_visible_from_top_level_and_suppresses_show() {
        let null_parent: HWND = std::ptr::null_mut();
        let child_parent: HWND = 0x1234usize as HWND;
        let orig_style = wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE;

        assert_eq!(
            adjust_window_styles(null_parent, 0, orig_style, false),
            (0, orig_style)
        );
        let (hid_ex, hid_style) = adjust_window_styles(null_parent, 0, orig_style, true);
        assert_eq!(hid_style & wm::WS_VISIBLE, 0);
        assert_ne!(hid_ex & wm::WS_EX_NOACTIVATE, 0);
        assert_ne!(hid_ex & wm::WS_EX_TOOLWINDOW, 0);

        // Child controls keep their styles untouched.
        assert_eq!(
            adjust_window_styles(child_parent, 0, orig_style, true),
            (0, orig_style)
        );

        assert_eq!(
            effective_show_cmd(wm::SW_SHOWNORMAL, false),
            wm::SW_SHOWNORMAL
        );
        assert_eq!(effective_show_cmd(wm::SW_SHOWNORMAL, true), wm::SW_HIDE);
        assert_eq!(effective_show_cmd(wm::SW_SHOW, true), wm::SW_HIDE);
    }

    #[test]
    fn suspend_registry_registers_snapshots_and_unregisters() {
        extern "system" fn dummy(_: u8, _: *mut std::ffi::c_void) {}
        let table = SuspendTable::new();
        let t1 = table.register(dummy, std::ptr::null_mut());
        let t2 = table.register(dummy, 0x10usize as *mut std::ffi::c_void);
        assert_ne!(t1, t2);
        assert_eq!(table.snapshot().len(), 2);
        table.unregister(t1);
        let remaining = table.snapshot();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].token, t2);
        assert_eq!(
            super::RegisterAppStateChangeNotification(
                None,
                std::ptr::null_mut(),
                std::ptr::null_mut()
            ),
            ERR_INVALID_PARAM
        );
    }
}
