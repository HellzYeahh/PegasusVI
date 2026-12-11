//! Finding the window to show the picture in, and telling whether a window we showed it in is
//! still there.

use super::*;

/// Whether `handle` still names a window.
pub(super) fn window_alive(handle: HWND) -> bool {
    // SAFETY: `IsWindow` accepts any handle, live or not, and only answers whether it is a window.
    let alive = unsafe { IsWindow(Some(handle)) };
    alive.as_bool()
}

/// The first visible top-level window this process owns, in the system's window order: the
/// title's own window, once it has made one.
pub(super) fn title_window() -> Option<HWND> {
    /// Called for each top-level window; `slot` points at the caller's answer. Returns false to
    /// stop the walk once a window is found.
    extern "system" fn consider(candidate: HWND, slot: LPARAM) -> windows::core::BOOL {
        let mut owner_pid = 0u32;
        // SAFETY: `candidate` comes from the walk; `slot` is the `Option<HWND>` that
        // `title_window` keeps alive for the whole walk.
        let ours = unsafe {
            GetWindowThreadProcessId(candidate, Some(&mut owner_pid));
            owner_pid == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(candidate).as_bool()
        };
        if !ours {
            return windows::core::BOOL::from(true);
        }
        // SAFETY: as above.
        unsafe { *(slot.0 as *mut Option<HWND>) = Some(candidate) };
        windows::core::BOOL::from(false)
    }
    let mut answer = None::<HWND>;
    let slot = LPARAM(std::ptr::from_mut(&mut answer) as isize);
    // SAFETY: the callback writes nothing but `answer`, which lives past the call. A walk the
    // callback stops early reports an error; the answer is all that matters.
    let _ = unsafe { EnumWindows(Some(consider), slot) };
    answer
}
