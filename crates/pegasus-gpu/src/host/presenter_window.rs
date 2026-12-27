//! The window the picture is shown in, and the messages it gets.
//!
//! When the title has no window of its own the host makes one on a thread
//! that does nothing but pump its messages. Whichever window shows the
//! picture, three things look at its messages before the default handling:
//! the keyboard menu is swallowed (Alt or F10 would otherwise park the
//! window's thread in a modal menu loop), Alt+Enter switches the window
//! between how it was and borderless over its monitor, and the runtime may
//! install one handler (`pegasus-hle`'s mouse input) that sees the rest.
//!
//! The swap chain is never resized for Alt+Enter: its buffers keep the
//! title's size and are stretched to the window, so neither the copy into
//! them nor frame generation needs to know.

use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, Ordering};

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

use super::{OVERSIZED_SWAPCHAIN, SHOWN_IN};

/// A window of the given client size, made on a thread of its own that
/// then pumps its messages for as long as the process lives.
pub(super) fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (reply, made) = std::sync::mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("pegasus-window".into())
        .spawn(move || {
            let created = make_window(width, height);
            let pump_after = created.is_ok();
            // A window handle is not `Send`; it crosses as a number.
            let _ = reply.send(created.map(|hwnd| hwnd.0 as usize));
            if pump_after {
                pump();
            }
        });
    spawned.map_err(|_| windows::core::Error::empty())?;
    let raw = made.recv().map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(raw as *mut _))
}

/// Whether `PEGASUS_HIDDEN_WINDOW` asks for an invisible, non-activating presenter window
/// (used by automated benchmark/verification runs so they never steal focus or cover the desktop).
pub(super) fn hidden_window_on() -> bool {
    pegasus_core::switch::on("PEGASUS_HIDDEN_WINDOW")
}

/// Extended and standard Win32 styles for our presenter window.
/// When `hidden` is false (default), produces the normal visible desktop window.
/// When `hidden` is true, omits `WS_VISIBLE` and adds `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`
/// so the window never steals focus, never shows a taskbar button, and never renders on screen.
fn window_creation_styles(hidden: bool) -> (WINDOW_EX_STYLE, WINDOW_STYLE) {
    if hidden {
        (WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW, WS_OVERLAPPEDWINDOW)
    } else {
        (WINDOW_EX_STYLE(0), WS_OVERLAPPEDWINDOW | WS_VISIBLE)
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("PegasusVI");
    let hidden = hidden_window_on();
    let (ex_style, window_style) = window_creation_styles(hidden);
    // SAFETY: registers our window class (again is harmless) and creates a
    // window of it; every pointer passed lives through its call.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let frame_style = WS_OVERLAPPEDWINDOW;
        let mut outer = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut outer, frame_style, false)?;
        CreateWindowExW(
            ex_style,
            CLASS,
            w!("PegasusVI"),
            window_style,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            outer.right - outer.left,
            outer.bottom - outer.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

/// The message loop of the window's thread.
fn pump() {
    let mut message = MSG::default();
    // SAFETY: this thread's own message queue; `message` outlives each call.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// A handler the runtime installs for the presenting window's messages:
/// window, message, wparam, lparam; true when it took the message.
pub type PresenterMessageHook = fn(*mut std::ffi::c_void, u32, usize, isize) -> bool;

/// The installed [`PresenterMessageHook`] as a raw pointer; null for none.
/// A function pointer fits a data pointer on every target this builds for.
static HANDLER: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

fn handler_from(raw: *mut ()) -> Option<PresenterMessageHook> {
    // SAFETY: `HANDLER` holds either null or a `PresenterMessageHook` put
    // there by `on_presenter_message`.
    (!raw.is_null()).then(|| unsafe { std::mem::transmute(raw) })
}

/// Installs `handler` for the presenting window's messages, or removes the
/// one installed with `None`. Returns the handler it replaces.
pub fn on_presenter_message(handler: Option<PresenterMessageHook>) -> Option<PresenterMessageHook> {
    let raw = match handler {
        Some(function) => function as *mut (),
        None => std::ptr::null_mut(),
    };
    handler_from(HANDLER.swap(raw, Ordering::AcqRel))
}

/// Gives a message to the installed handler. True when there is one and it
/// took the message.
pub fn pass_presenter_message(
    target: *mut std::ffi::c_void,
    message: u32,
    word: usize,
    long: isize,
) -> bool {
    match handler_from(HANDLER.load(Ordering::Acquire)) {
        Some(handler) => handler(target, message, word, long),
        None => false,
    }
}

/// Everything the host's own window does before the default handling, in
/// order; true when the message went no further.
fn presenter_takes(target: *mut std::ffi::c_void, message: u32, word: usize, long: isize) -> bool {
    // The command is the low word without its lowest four bits, which the
    // system uses for itself.
    let keyboard_menu = message == WM_SYSCOMMAND && word & 0xFFF0 == SC_KEYMENU as usize;
    keyboard_menu
        || alt_enter(target, message, word, long)
        || pass_presenter_message(target, message, word, long)
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if presenter_takes(hwnd.0, message, wparam.0, lparam.0) {
        LRESULT::default()
    } else {
        // SAFETY: the default handling, for our own window.
        unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
    }
}

/// Posted to the presenting window (from the thread that makes the swap
/// chain) to make it borderless on its own thread, where moving a window
/// cannot wait on the thread that posted. An application message number.
pub(super) const WM_APP_BORDERLESS: u32 = WM_APP + 0x4C;

/// Bit 29 of a key message's flags: Alt is down.
const ALT_DOWN: isize = 1 << 29;
/// Bit 30 of a key message's flags: the key was down already (a repeat).
const WAS_DOWN: isize = 1 << 30;

/// Whether `hwnd` is the window the picture is shown in.
fn is_shown_in(hwnd: *mut std::ffi::c_void) -> bool {
    hwnd as usize == SHOWN_IN.load(Ordering::Acquire)
}

/// For a window procedure (ours, or the title's through `pegasus-hle`),
/// before anything else sees the message. True when the message was
/// Alt+Enter in the window the picture is shown in, or the host's own
/// request to go borderless; such a message goes no further.
pub fn alt_enter(target: *mut std::ffi::c_void, message: u32, word: usize, long: isize) -> bool {
    match message {
        WM_APP_BORDERLESS => {
            if !hidden_window_on() {
                if !borderless_now() {
                    toggle_borderless(HWND(target));
                } else {
                    refresh_borderless_composition(HWND(target));
                }
            }
            true
        }
        WM_ACTIVATEAPP => {
            pegasus_core::inquisitor::set_window_focused(word != 0 || hidden_window_on());
            false
        }
        WM_ACTIVATE if is_shown_in(target) => {
            pegasus_core::inquisitor::set_window_focused(
                (word & 0xFFFF) != 0 || hidden_window_on(),
            );
            follow_activation(target, word);
            false
        }
        WM_SYSKEYDOWN | WM_SYSCHAR => {
            // The key itself, or the character it makes, which the default
            // procedure would turn into the window menu's key.
            let key_is_enter = if message == WM_SYSKEYDOWN {
                word == 0x0D
            } else {
                word == usize::from(b'\r')
            };
            if !key_is_enter || long & ALT_DOWN == 0 || !is_shown_in(target) {
                return false;
            }
            let first_press = message == WM_SYSKEYDOWN && long & WAS_DOWN == 0;
            if first_press {
                toggle_borderless(HWND(target));
            }
            true
        }
        _ => false,
    }
}

/// While a borderless window one row short of its monitor is active it is
/// kept above the taskbar; when it is left (Alt+Tab) it gives that up.
fn follow_activation(target: *mut std::ffi::c_void, word: usize) {
    let raised = {
        let saved = saved_window();
        matches!(&*saved, Some(before) if before.window == target as usize && before.raised)
    };
    if !raised {
        return;
    }
    let active = word & 0xFFFF != WA_INACTIVE as usize;
    let place = if active { HWND_TOPMOST } else { HWND_NOTOPMOST };
    let only_z_order = SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOOWNERZORDER | SWP_NOSIZE;
    let shown = HWND(target);
    // SAFETY: the shown window, on its own thread; only its Z order changes.
    let _ = unsafe { SetWindowPos(shown, Some(place), 0, 0, 0, 0, only_z_order) };
}

/// A window as it was before [`toggle_borderless`] spread it over its
/// monitor: what is needed to put it back.
struct SavedWindow {
    window: usize,
    frame_style: isize,
    edge_style: isize,
    restore_to: WINDOWPLACEMENT,
    /// Made topmost when it went borderless (see `toggle_borderless`).
    raised: bool,
}

// SAFETY: the window handle is held as a number; the rest is plain data.
unsafe impl Send for SavedWindow {}

/// The window that is borderless now, with how it was before.
static SAVED: Mutex<Option<SavedWindow>> = Mutex::new(None);

fn saved_window() -> std::sync::MutexGuard<'static, Option<SavedWindow>> {
    SAVED
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn borderless_now() -> bool {
    saved_window().is_some()
}

/// If the window went borderless at exact monitor height on early boot frames
/// before the swap chain grew larger than the monitor (e.g. a 2560x1440 title
/// plane activating a 3840x2160 separate UI plane), switch the live borderless
/// window to DWM-composed `full_height - 1` + `HWND_TOPMOST`.
fn refresh_borderless_composition(shown: HWND) {
    let want_composed = !switched_on("PEGASUS_BORDERLESS_EXACT")
        && (swap_chain_oversized()
            || switched_on("PEGASUS_NO_TEARING")
            || switched_on("PEGASUS_BORDERLESS_COMPOSED"));
    if !want_composed {
        return;
    }
    let already_raised = {
        let saved = saved_window();
        match &*saved {
            Some(before) if before.window == shown.0 as usize => before.raised,
            _ => return,
        }
    };
    if already_raised {
        return;
    }
    let mut screen = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: live shown window on its own thread; `screen` has `cbSize` set.
    unsafe {
        if !GetMonitorInfoW(
            MonitorFromWindow(shown, MONITOR_DEFAULTTONEAREST),
            &mut screen,
        )
        .as_bool()
        {
            return;
        }
        let area = screen.rcMonitor;
        let width = area.right - area.left;
        let height = (area.bottom - area.top).saturating_sub(1);
        let _ = SetWindowPos(
            shown,
            Some(HWND_TOPMOST),
            area.left,
            area.top,
            width,
            height,
            SWP_FRAMECHANGED | SWP_NOOWNERZORDER,
        );
    }
    let mut saved = saved_window();
    if let Some(before) = saved.as_mut()
        && before.window == shown.0 as usize
    {
        before.raised = true;
    }
    tracing::debug!("borderless window switched to composed height for oversized swap chain");
}

/// Whether the setting `name` is "1", "on" or "true" (any case, spaces
/// around allowed).
fn switched_on(name: &str) -> bool {
    let Ok(value) = pegasus_core::env::var(name) else {
        return false;
    };
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "on" | "true"
    )
}

fn swap_chain_oversized() -> bool {
    OVERSIZED_SWAPCHAIN.load(Ordering::Relaxed)
}

/// Spreads `shown` over its monitor without a frame, or, if it already is,
/// puts back its frame, place and size. Runs on the window's thread.
///
/// Normally the borderless window is exactly the monitor's size. It is one
/// row shorter, so that the desktop composes it instead of flipping it to
/// the screen directly, when the swap chain is larger than the monitor or
/// with `PEGASUS_NO_TEARING` or `PEGASUS_BORDERLESS_COMPOSED`; then the
/// shell no longer treats it as full screen and would leave the taskbar
/// over it, so it is made topmost while active. `PEGASUS_BORDERLESS_EXACT`
/// keeps the exact size whatever else is set.
fn toggle_borderless(shown: HWND) {
    // The lock is not held while the window moves: moving sends it messages.
    let before = saved_window().take();
    // SAFETY: the window this was called for, on its own thread; each call
    // gets live pointers to structures sized for it.
    unsafe {
        if let Some(before) = before.filter(|saved| saved.window == shown.0 as usize) {
            SetWindowLongPtrW(shown, GWL_STYLE, before.frame_style);
            SetWindowLongPtrW(shown, GWL_EXSTYLE, before.edge_style);
            let _ = SetWindowPlacement(shown, &before.restore_to);
            // Redraw the frame; a window made topmost gives that up too.
            let keep_order = SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOOWNERZORDER | SWP_NOSIZE;
            let (place, how) = if before.raised {
                (Some(HWND_NOTOPMOST), keep_order)
            } else {
                (None, keep_order | SWP_NOZORDER)
            };
            let _ = SetWindowPos(shown, place, 0, 0, 0, 0, how);
            tracing::debug!("Alt+Enter put the window back as it was");
            return;
        }

        let mut place = WINDOWPLACEMENT {
            length: size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        let mut screen = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        let placed = GetWindowPlacement(shown, &mut place).is_ok();
        if !placed
            || !GetMonitorInfoW(
                MonitorFromWindow(shown, MONITOR_DEFAULTTONEAREST),
                &mut screen,
            )
            .as_bool()
        {
            tracing::warn!(
                "Alt+Enter left the window as it is: its place or its monitor is not known"
            );
            return;
        }

        let frame_style = GetWindowLongPtrW(shown, GWL_STYLE);
        let edge_style = GetWindowLongPtrW(shown, GWL_EXSTYLE);
        let frame_bits = WS_OVERLAPPEDWINDOW.0 as isize;
        let edge_bits =
            (WS_EX_CLIENTEDGE | WS_EX_DLGMODALFRAME | WS_EX_STATICEDGE | WS_EX_WINDOWEDGE).0
                as isize;
        SetWindowLongPtrW(shown, GWL_STYLE, frame_style & !frame_bits);
        SetWindowLongPtrW(shown, GWL_EXSTYLE, edge_style & !edge_bits);

        let area = screen.rcMonitor;
        let (width, full_height) = (area.right - area.left, area.bottom - area.top);
        let exact = switched_on("PEGASUS_BORDERLESS_EXACT");
        let composed = !exact
            && (swap_chain_oversized()
                || switched_on("PEGASUS_NO_TEARING")
                || switched_on("PEGASUS_BORDERLESS_COMPOSED"));
        let height = if composed {
            full_height.saturating_sub(1)
        } else {
            full_height
        };
        let order = if composed { HWND_TOPMOST } else { HWND_TOP };
        let _ = SetWindowPos(
            shown,
            Some(order),
            area.left,
            area.top,
            width,
            height,
            SWP_FRAMECHANGED | SWP_NOOWNERZORDER,
        );
        *saved_window() = Some(SavedWindow {
            window: shown.0 as usize,
            frame_style,
            edge_style,
            restore_to: place,
            raised: composed,
        });
        tracing::debug!(
            left = area.left,
            top = area.top,
            width,
            height = full_height,
            "Alt+Enter spread the window over its monitor, without a frame"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::Mutex;

    use super::*;

    /// One test touches the shared handler and shown window at a time.
    static SERIAL: Mutex<()> = Mutex::new(());
    /// What the test handler was given, in order.
    static SEEN: Mutex<Vec<(usize, u32, usize, isize)>> = Mutex::new(Vec::new());

    fn seen() -> std::sync::MutexGuard<'static, Vec<(usize, u32, usize, isize)>> {
        SEEN.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Notes every message and takes only left-button presses.
    fn noting_handler(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> bool {
        seen().push((hwnd as usize, message, wparam, lparam));
        matches!(message, WM_LBUTTONDOWN)
    }

    /// Puts back the handler and shown window a test found, even if it fails.
    struct PutBack {
        earlier: Option<PresenterMessageHook>,
        shown_in: usize,
    }

    impl Drop for PutBack {
        fn drop(&mut self) {
            on_presenter_message(self.earlier);
            SHOWN_IN.store(self.shown_in, Ordering::Release);
            seen().clear();
        }
    }

    #[test]
    fn messages_reach_the_installed_handler_after_the_hosts_own_checks() {
        let _serial = SERIAL
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let shown_in = SHOWN_IN.load(Ordering::Acquire);
        let _put_back = PutBack {
            earlier: on_presenter_message(None),
            shown_in,
        };
        seen().clear();
        let fake = 0x5050usize as *mut c_void;

        // No handler: nothing is taken.
        assert!(!pass_presenter_message(fake, WM_LBUTTONDOWN, 1, 2));
        assert!(!presenter_takes(fake, WM_LBUTTONDOWN, 1, 2));

        // Installing returns the previous handler, which was none.
        assert!(on_presenter_message(Some(noting_handler)).is_none());

        // A message the handler takes ends in the procedure with 0, without
        // the default handling.
        assert!(pass_presenter_message(fake, WM_LBUTTONDOWN, 0x11, 0x22));
        assert_eq!(
            window_proc(HWND(fake), WM_LBUTTONDOWN, WPARAM(0x33), LPARAM(0x44)),
            LRESULT(0)
        );
        // One it does not take is not taken.
        assert!(!presenter_takes(fake, WM_MOUSEMOVE, 0x55, 0x66));
        assert_eq!(
            *seen(),
            [
                (0x5050, WM_LBUTTONDOWN, 0x11, 0x22),
                (0x5050, WM_LBUTTONDOWN, 0x33, 0x44),
                (0x5050, WM_MOUSEMOVE, 0x55, 0x66)
            ]
        );
        seen().clear();

        // The keyboard menu, whatever its low bits, never reaches the
        // handler; another system command does.
        let keyboard_menu = WPARAM(SC_KEYMENU as usize | 0x0003);
        assert_eq!(
            window_proc(HWND(fake), WM_SYSCOMMAND, keyboard_menu, LPARAM(0)),
            LRESULT(0)
        );
        assert!(seen().is_empty());
        assert!(!presenter_takes(
            fake,
            WM_SYSCOMMAND,
            SC_RESTORE as usize,
            0
        ));
        assert_eq!(*seen(), [(0x5050, WM_SYSCOMMAND, SC_RESTORE as usize, 0)]);
        seen().clear();

        // In the shown window Alt+Enter (here its character) is taken before
        // the handler sees it; Alt+F10 goes on to the handler.
        SHOWN_IN.store(fake as usize, Ordering::Release);
        let enter_character = WPARAM(usize::from(b'\r'));
        assert_eq!(
            window_proc(HWND(fake), WM_SYSCHAR, enter_character, LPARAM(1 << 29)),
            LRESULT(0)
        );
        assert!(seen().is_empty());
        assert!(!presenter_takes(fake, WM_SYSKEYDOWN, 0x79, 1 << 29));
        assert_eq!(*seen(), [(0x5050, WM_SYSKEYDOWN, 0x79, 1 << 29)]);

        // Removing gives back the installed handler and stops the calls.
        let taken_out = on_presenter_message(None);
        assert!(taken_out.is_some_and(|handler| std::ptr::fn_addr_eq(
            handler,
            noting_handler as PresenterMessageHook
        )));
        seen().clear();
        assert!(!pass_presenter_message(fake, WM_LBUTTONDOWN, 1, 2));
        assert!(seen().is_empty());
    }

    #[test]
    fn hidden_window_styles_omit_visible_and_prevent_activation_or_taskbar_entry() {
        let (vis_ex, vis_style) = window_creation_styles(false);
        assert_eq!(vis_ex, WINDOW_EX_STYLE(0));
        assert_ne!(vis_style.0 & WS_VISIBLE.0, 0);
        assert_eq!(vis_style, WS_OVERLAPPEDWINDOW | WS_VISIBLE);

        let (hid_ex, hid_style) = window_creation_styles(true);
        assert_eq!(hid_style.0 & WS_VISIBLE.0, 0);
        assert_eq!(hid_style, WS_OVERLAPPEDWINDOW);
        assert_ne!(hid_ex.0 & WS_EX_NOACTIVATE.0, 0);
        assert_ne!(hid_ex.0 & WS_EX_TOOLWINDOW.0, 0);
    }
}
