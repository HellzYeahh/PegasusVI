//! Windows DWM immersive dark title-bar integration.
//!
//! Configured via `PEGASUS_DARK_TITLE`:
//! - unset / `auto`: follow Windows `AppsUseLightTheme` registry preference
//! - `1`: force dark title bar
//! - `0`: leave the default host title bar unchanged
//!
//! Ported from Darner (`theme.rs`, GPL-3.0-or-later).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TitleBarTheme {
    FollowSystem,
    ForceDark,
    LeaveHostDefault,
}

impl TitleBarTheme {
    fn from_env_value(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("1") => Self::ForceDark,
            Some("0") => Self::LeaveHostDefault,
            _ => Self::FollowSystem,
        }
    }

    fn resolve_dark_flag(self, light_theme_dword: Option<u32>) -> Option<bool> {
        match self {
            Self::LeaveHostDefault => None,
            Self::ForceDark => Some(true),
            Self::FollowSystem => Some(light_theme_dword == Some(0)),
        }
    }
}

#[cfg(windows)]
pub(crate) use win32::{apply, apply_for_setting};

#[cfg(windows)]
mod win32 {
    use super::TitleBarTheme;
    use windows_sys::Win32::Foundation::{HWND, LPARAM};
    use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
    use windows_sys::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_DWORD, RegGetValueW};
    use windows_sys::Win32::UI::WindowsAndMessaging as winmsg;
    use windows_sys::core::w;

    const DWMWA_IMMERSIVE_DARK_MODE_PRE_20H1: u32 = 19;

    fn read_apps_use_light_theme() -> Option<u32> {
        let mut dword = 0u32;
        let mut byte_len = std::mem::size_of::<u32>() as u32;
        // SAFETY: Output pointer and size describe `dword` for a REG_DWORD query.
        let status = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER,
                w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
                w!("AppsUseLightTheme"),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&raw mut dword).cast(),
                &mut byte_len,
            )
        };
        (status == 0).then_some(dword)
    }

    pub(crate) fn apply(hwnd: HWND) {
        let configured = pegasus_core::env::var("PEGASUS_DARK_TITLE").ok();
        let mode = TitleBarTheme::from_env_value(configured.as_deref());
        let Some(use_dark) = mode.resolve_dark_flag(read_apps_use_light_theme()) else {
            return;
        };
        let flag = i32::from(use_dark);
        // SAFETY: `flag` is a valid 4-byte BOOL value for DWM dark-mode attributes.
        let applied = unsafe {
            let try_attr = |attr: u32| {
                DwmSetWindowAttribute(
                    hwnd,
                    attr,
                    (&raw const flag).cast(),
                    std::mem::size_of::<i32>() as u32,
                ) >= 0
            };
            try_attr(DWMWA_USE_IMMERSIVE_DARK_MODE as u32)
                || try_attr(DWMWA_IMMERSIVE_DARK_MODE_PRE_20H1)
        };
        if !applied {
            return;
        }
        // SAFETY: Triggers non-client frame repaint without moving/resizing/activating `hwnd`.
        unsafe {
            winmsg::SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                0,
                0,
                0,
                0,
                winmsg::SWP_FRAMECHANGED
                    | winmsg::SWP_NOMOVE
                    | winmsg::SWP_NOSIZE
                    | winmsg::SWP_NOZORDER
                    | winmsg::SWP_NOACTIVATE,
            );
        }
        tracing::debug!(use_dark, "applied DWM title-bar theme");
    }

    pub(crate) fn apply_for_setting(hwnd: HWND, lparam: LPARAM) {
        if lparam == 0 {
            return;
        }
        let wide_ptr = lparam as *const u16;
        // SAFETY: `WM_SETTINGCHANGE` passes a NUL-terminated UTF-16 key name in `lparam`.
        let is_color_set = unsafe {
            let mut len = 0usize;
            while len < 64 && *wide_ptr.add(len) != 0 {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(wide_ptr, len);
            slice.iter().copied().eq("ImmersiveColorSet".encode_utf16())
        };
        if is_color_set {
            apply(hwnd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TitleBarTheme;

    #[test]
    fn dark_title_theme_resolution() {
        assert_eq!(
            TitleBarTheme::from_env_value(None),
            TitleBarTheme::FollowSystem
        );
        assert_eq!(
            TitleBarTheme::from_env_value(Some("1")),
            TitleBarTheme::ForceDark
        );
        assert_eq!(
            TitleBarTheme::from_env_value(Some("0")),
            TitleBarTheme::LeaveHostDefault
        );
        assert_eq!(
            TitleBarTheme::FollowSystem.resolve_dark_flag(Some(0)),
            Some(true)
        );
        assert_eq!(
            TitleBarTheme::FollowSystem.resolve_dark_flag(Some(1)),
            Some(false)
        );
        assert_eq!(
            TitleBarTheme::ForceDark.resolve_dark_flag(Some(1)),
            Some(true)
        );
        assert_eq!(
            TitleBarTheme::LeaveHostDefault.resolve_dark_flag(Some(0)),
            None
        );
    }
}
