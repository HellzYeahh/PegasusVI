//! Desktop Window Manager (DWM) dark title-bar policy for PegasusVI windows.
//!
//! Honors `PEGASUS_DARK_TITLE`:
//! - `"1"` forces dark window chrome.
//! - `"0"` disables DWM overrides so Windows keeps its default frame.
//! - Unset or `"auto"` mirrors the current user's `AppsUseLightTheme` preference.

/// Policy governing whether DWM immersive dark chrome is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DarkChromePolicy {
    SystemPreference,
    AlwaysDark,
    Disabled,
}

impl DarkChromePolicy {
    fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some("1") => Self::AlwaysDark,
            Some("0") => Self::Disabled,
            _ => Self::SystemPreference,
        }
    }

    fn desired_dark_mode(self, apps_use_light_theme: Option<u32>) -> Option<bool> {
        match self {
            Self::Disabled => None,
            Self::AlwaysDark => Some(true),
            Self::SystemPreference => Some(matches!(apps_use_light_theme, Some(0))),
        }
    }
}

/// Checks whether a UTF-16 `WM_SETTINGCHANGE` key slice matches `"ImmersiveColorSet"`.
#[cfg_attr(not(windows), allow(dead_code))]
fn is_immersive_color_set(utf16_key: &[u16]) -> bool {
    const TARGET: &str = "ImmersiveColorSet";
    utf16_key.iter().copied().eq(TARGET.encode_utf16())
}

#[cfg(windows)]
pub(crate) use host_dwm::{apply, apply_for_setting};

#[cfg(windows)]
mod host_dwm {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::null_mut;

    use windows_sys::Win32::Foundation::{HWND, LPARAM};
    use windows_sys::Win32::Graphics::Dwm as win_dwm;
    use windows_sys::Win32::System::Registry as win_reg;
    use windows_sys::Win32::UI::WindowsAndMessaging as win_ui;
    use windows_sys::core::{PCWSTR, w as wide_lit};

    use super::{DarkChromePolicy, is_immersive_color_set};

    /// Undocumented attribute index used on Windows 10 builds prior to 20H1 (build 18985).
    const DWM_DARK_MODE_LEGACY_ATTR: u32 = 19;
    /// Maximum UTF-16 units scanned when inspecting a `WM_SETTINGCHANGE` area string.
    const MAX_SETTING_KEY_UNITS: usize = 64;

    const PERSONALIZE_SUBKEY: PCWSTR =
        wide_lit!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize");
    const LIGHT_THEME_VALUE_NAME: PCWSTR = wide_lit!("AppsUseLightTheme");

    fn query_user_light_theme_dword() -> Option<u32> {
        let mut reg_dword: u32 = 0;
        let mut byte_count = size_of::<u32>() as u32;
        let dst: *mut c_void = (&raw mut reg_dword).cast();
        // SAFETY: `reg_dword` is a 4-byte stack slot matching `RRF_RT_REG_DWORD` and `byte_count`.
        let status = unsafe {
            win_reg::RegGetValueW(
                win_reg::HKEY_CURRENT_USER,
                PERSONALIZE_SUBKEY,
                LIGHT_THEME_VALUE_NAME,
                win_reg::RRF_RT_REG_DWORD,
                null_mut(),
                dst,
                &mut byte_count,
            )
        };
        (status == 0).then_some(reg_dword)
    }

    fn set_dark_attribute(window: HWND, enable_dark: bool) -> bool {
        let flag_dword: i32 = i32::from(enable_dark);
        let flag_ptr: *const c_void = (&raw const flag_dword).cast();
        let flag_bytes = size_of::<i32>() as u32;
        let candidate_attrs = [
            win_dwm::DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
            DWM_DARK_MODE_LEGACY_ATTR,
        ];
        candidate_attrs.into_iter().any(|attr_id| {
            // SAFETY: `flag_ptr` points to a valid 4-byte Win32 BOOL for DWM attributes.
            unsafe { win_dwm::DwmSetWindowAttribute(window, attr_id, flag_ptr, flag_bytes) >= 0 }
        })
    }

    fn refresh_nonclient_frame(window: HWND) {
        let swp_flags = win_ui::SWP_FRAMECHANGED
            | win_ui::SWP_NOMOVE
            | win_ui::SWP_NOSIZE
            | win_ui::SWP_NOZORDER
            | win_ui::SWP_NOACTIVATE;
        // SAFETY: Redraws non-client window chrome in place without moving or activating `window`.
        unsafe {
            win_ui::SetWindowPos(window, null_mut(), 0, 0, 0, 0, swp_flags);
        }
    }

    /// Evaluates `PEGASUS_DARK_TITLE` and Windows theme settings and updates `window` chrome.
    pub(crate) fn apply(window: HWND) {
        let env_raw = pegasus_core::env::var("PEGASUS_DARK_TITLE").ok();
        let policy = DarkChromePolicy::parse(env_raw.as_deref());
        let Some(enable_dark) = policy.desired_dark_mode(query_user_light_theme_dword()) else {
            return;
        };
        if set_dark_attribute(window, enable_dark) {
            refresh_nonclient_frame(window);
            tracing::debug!(enable_dark, "updated DWM window title-bar theme");
        }
    }

    /// Reacts to `WM_SETTINGCHANGE` notifications when Windows switches light/dark color sets.
    pub(crate) fn apply_for_setting(window: HWND, raw_lparam: LPARAM) {
        let ptr = raw_lparam as *const u16;
        if ptr.is_null() {
            return;
        }
        // SAFETY: `WM_SETTINGCHANGE` passes a NUL-terminated UTF-16 string pointer in `lparam`.
        let matched = unsafe {
            let mut count = 0usize;
            while count < MAX_SETTING_KEY_UNITS && *ptr.add(count) != 0 {
                count += 1;
            }
            is_immersive_color_set(std::slice::from_raw_parts(ptr, count))
        };
        if !matched {
            return;
        }
        apply(window);
    }
}

// Theme policy and UTF-16 setting-name unit tests.
#[cfg(test)]
mod theme_tests {
    use super::{DarkChromePolicy, is_immersive_color_set};

    #[test]
    fn env_policy_and_registry_resolution() {
        assert_eq!(
            DarkChromePolicy::parse(None),
            DarkChromePolicy::SystemPreference
        );
        assert_eq!(
            DarkChromePolicy::parse(Some(" auto ")),
            DarkChromePolicy::SystemPreference
        );
        assert_eq!(
            DarkChromePolicy::parse(Some(" 1 ")),
            DarkChromePolicy::AlwaysDark
        );
        assert_eq!(
            DarkChromePolicy::parse(Some("0")),
            DarkChromePolicy::Disabled
        );

        assert_eq!(
            DarkChromePolicy::SystemPreference.desired_dark_mode(Some(0)),
            Some(true)
        );
        assert_eq!(
            DarkChromePolicy::SystemPreference.desired_dark_mode(Some(1)),
            Some(false)
        );
        assert_eq!(
            DarkChromePolicy::SystemPreference.desired_dark_mode(None),
            Some(false)
        );
        assert_eq!(
            DarkChromePolicy::AlwaysDark.desired_dark_mode(Some(1)),
            Some(true)
        );
        assert_eq!(DarkChromePolicy::Disabled.desired_dark_mode(Some(0)), None);
    }

    #[test]
    fn setting_change_key_matching_handles_immersive_color_set_only() {
        let hit: Vec<u16> = "ImmersiveColorSet".encode_utf16().collect();
        let miss: Vec<u16> = "Environment".encode_utf16().collect();
        assert!(is_immersive_color_set(&hit));
        assert!(!is_immersive_color_set(&miss));
        assert!(!is_immersive_color_set(&[]));
    }
}
