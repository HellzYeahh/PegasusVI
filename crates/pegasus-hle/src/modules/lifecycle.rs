//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a relaunch spawns a new
//! `pegasus` instance that waits for this process to exit cleanly.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

type Routine = extern "system" fn(quiesced: u8, context: *mut c_void);

/// Registration id, routine and context of each suspend routine.
static ROUTINES: Mutex<Vec<(usize, Routine, usize)>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<(usize, Routine, usize)>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    routines().push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("pegasus.wndproc");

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

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height, (0, 0));
    let (ex_style, style) =
        adjust_window_styles(parent, ex_style, style, hidden_window_requested());
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (ex_style, style) =
        adjust_window_styles(parent, ex_style, style, hidden_window_requested());
    // Retail imports only the ANSI creation entry (+6793C48). +247853A
    // passes the output pixels as the *outer* dimensions of
    // its overlapped window. Fit the client instead, so the compositor gets
    // the requested aspect even when the window needs a caption and borders.
    let mut frame = RECT::default();
    let border = if parent.is_null()
        && style & wm::WS_OVERLAPPEDWINDOW == wm::WS_OVERLAPPEDWINDOW
        && pegasus_game::settings::is_extended_output_size(width as u32, height as u32)
        && crate::settings::requested_resolution() == Some((width as u32, height as u32))
        // SAFETY: the rectangle is writable and the styles are the actual creation styles.
        && unsafe { wm::AdjustWindowRectEx(&mut frame, style, i32::from(!menu.is_null()), ex_style) } != 0
    {
        (frame.right - frame.left, frame.bottom - frame.top)
    } else {
        (0, 0)
    };
    let (x, y, width, height) = fit(parent, x, y, width, height, border);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// Intercepts the title's `ShowWindow` so `PEGASUS_HIDDEN_WINDOW=1` keeps the
/// title window strictly hidden (`SW_HIDE`) instead of popping up over the desktop.
pub extern "system" fn ShowWindow(hwnd: HWND, cmd_show: i32) -> i32 {
    let cmd = effective_show_cmd(cmd_show, hidden_window_requested());
    // SAFETY: forwarding the title's `ShowWindow` handle with validated show command.
    unsafe { wm::ShowWindow(hwnd, cmd) }
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches).
fn fit(
    parent: HWND,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    border: (i32, i32),
) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let fitted = fit_into(&area, width, height, border);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::debug!(
        requested_w = width,
        requested_h = height,
        fitted_w = fitted.0,
        fitted_h = fitted.1,
        "fitted title window to desktop work area"
    );
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32, border: (i32, i32)) -> (i32, i32) {
    let aw = area.right - area.left - border.0;
    let ah = area.bottom - area.top - border.1;
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 {
        return (width, height);
    }
    if width <= aw && height <= ah {
        return (width + border.0, height + border.1);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32 + border.0,
        (f64::from(height) * scale) as i32 + border.1,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    #[cfg(windows)]
    {
        let handler = super::gameinput::mouse::handle_window_message;
        pegasus_gpu::on_presenter_message(Some(handler));
    }
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
    }
    if !hidden_window_requested() {
        super::theme::apply(hwnd);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // Forward theme changes and host Alt+Enter borderless fullscreen toggles.
    if message == wm::WM_SETTINGCHANGE {
        super::theme::apply_for_setting(hwnd, lparam);
    }
    let toggled_fullscreen = pegasus_gpu::alt_enter(hwnd, message, wparam, lparam);
    if toggled_fullscreen {
        return 0;
    }
    if super::gameinput::mouse::handle_window_message(hwnd, message, wparam, lparam) {
        return if message == wm::WM_SETCURSOR { 1 } else { 0 };
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let suspend = routines().clone();
    tracing::info!(
        reason = why,
        callbacks = suspend.len(),
        "initiating title suspend sequence"
    );
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |outcome: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!(outcome, "terminating title process");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        pegasus_tracy::thread_name("pegasus: title suspend routines");
        crate::modules::placement::pin_title_thread();
        for (_, routine, context) in suspend {
            routine(1, context as *mut c_void);
        }
        finish("suspend callbacks finished");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("suspend deadline elapsed");
    });
}

/// Environment variable carrying an inheritable handle to the exiting `pegasus` process.
const RELAUNCHED_FROM: &str = "PEGASUS_RELAUNCHED_FROM";

/// Attaches an inheritable duplicate handle of the current process in `PEGASUS_RELAUNCHED_FROM`
/// so a replacement `pegasus` process waits until this instance exits before opening shared files.
pub(crate) fn pass_relaunch_handle(command: &mut std::process::Command) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    if duplicated {
        command.env(RELAUNCHED_FROM, (me as usize).to_string());
    }
}

/// Spawns a replacement `pegasus` process with `args` after suspend completes; the
/// new process waits for this process handle to signal exit before resuming title files.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        pass_relaunch_handle(&mut command);
        command.spawn()
    });
    match spawned {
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
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = pegasus_core::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // Drain any in-flight asynchronous save commits before process termination.
    crate::modules::xgamesave::flush_pending_commits();
    // Ensure controller haptics, adaptive triggers, and input hooks wind down cleanly.
    crate::modules::gameinput::shutdown();
    // Compiled host pipelines kept for the next run.
    pegasus_gpu::pipeline::save_pipeline_cache();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
            hle_export!(ShowWindow),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_window_keeps_the_client_aspect_and_legacy_sizes() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1450,
        };
        assert_eq!(fit_into(&area, 1920, 1200, (16, 39)), (1936, 1239));
        assert_eq!(fit_into(&area, 1920, 1080, (0, 0)), (1920, 1080));
        assert_eq!(fit_into(&area, 0, 0, (0, 0)), (0, 0));
        for (w, h) in [
            (2560, 1600),
            (3840, 2400),
            (2560, 1080),
            (3440, 1440),
            (3840, 1600),
            (5120, 1440),
        ] {
            let (outer_w, outer_h) = fit_into(&area, w, h, (16, 39));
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
}
