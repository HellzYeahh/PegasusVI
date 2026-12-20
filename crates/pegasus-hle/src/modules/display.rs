//! Xbox runtime display, shell deferral, and capture COM services.
//!
//! Exposes three static COM objects registered into `xgameruntime.dll`:
//! - HDR display mode negotiation (`HDR_PROVIDER` / `HDR_IID`)
//! - Shell URI stub and display idle-timeout power requests (`SHELL`)
//! - Screenshot/clip capture stub (`CAPTURE_PROVIDER` / `CAPTURE_IID_2026`)
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::ptr::NonNull;

use super::xasync::E_INVALIDARG;
use super::xgameruntime as xgr;
use xgr::{Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, add_ref, missing, put, text};

const fn make_guid(d1: u32, d2: u16, d3: u16, d4_be: u64) -> Guid {
    Guid::new(d1, d2, d3, d4_be.to_be_bytes())
}

/// Provider GUID for `XDisplayTryEnableHdrMode`.
pub const HDR_PROVIDER: Guid = make_guid(0x03f0_fe74, 0xfdd9, 0x4e5c, 0xb630_f933_9c47_acc5);

/// Interface GUID requested by titles for HDR display control.
pub const HDR_IID: Guid = make_guid(0x35f0_7670, 0x706e, 0x4bfb, 0x9476_0907_98c5_ebf3);

/// Provider and interface GUID for shell URI launch and screen-timeout deferrals.
pub const SHELL: Guid = make_guid(0x1b33_9674, 0x328d, 0x4283, 0xa200_3171_f18d_3639);

/// Provider GUID for console screenshot and clip capture.
pub const CAPTURE_PROVIDER: Guid = make_guid(0xa4f1_aee2, 0x4bf1, 0x4485, 0xb008_a7c2_6d52_ac27);

/// 2026 title interface GUID for capture operations (`+0x28`: take screenshot).
pub const CAPTURE_IID_2026: Guid = make_guid(0x22e6_72d7, 0xb4e3, 0x406c, 0xbd50_8f0d_2523_6f9e);

type ComThis = *const Object;

const HDR_MODE_ENABLED: u32 = 1;
const HDR_MODE_DISABLED: u32 = 2;

/// `XDisplayHdrModeInfo` wire layout populated when HDR10 output is active.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct HdrLuminanceInfo {
    min_tone_map_nits: f32,
    max_tone_map_nits: f32,
    max_full_frame_nits: f32,
}

impl HdrLuminanceInfo {
    fn from_limits([min_nits, max_nits, full_nits]: [f32; 3]) -> Self {
        Self {
            min_tone_map_nits: min_nits,
            max_tone_map_nits: max_nits,
            max_full_frame_nits: full_nits,
        }
    }
}

/// Converts a Win32 error code into its `FACILITY_WIN32` `HRESULT`.
#[inline]
const fn hresult_from_win32(code: u32) -> HRESULT {
    (0x8007_0000_u32 | (code & 0xFFFF)) as HRESULT
}

fn last_win32_hresult() -> HRESULT {
    // SAFETY: `GetLastError` reads thread-local error state with no preconditions.
    let err = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    hresult_from_win32(err)
}

/// RAII wrapper around a Win32 `PowerCreateRequest` handle so setup failure never leaks.
struct DisplayPowerLease {
    raw: *mut c_void,
}

impl DisplayPowerLease {
    fn acquire() -> Result<Self, HRESULT> {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Power::{
            PowerCreateRequest, PowerRequestDisplayRequired, PowerSetRequest,
        };
        use windows_sys::Win32::System::Threading::{
            POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
        };

        let mut utf16_reason: Vec<u16> = "PegasusVI display active deferral\0"
            .encode_utf16()
            .collect();
        let mut ctx = REASON_CONTEXT {
            Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
            ..Default::default()
        };
        ctx.Reason.SimpleReasonString = utf16_reason.as_mut_ptr();

        // SAFETY: `ctx` references a live NUL-terminated UTF-16 string copied by the OS.
        let handle = unsafe { PowerCreateRequest(&ctx) };
        if handle == INVALID_HANDLE_VALUE || handle.is_null() {
            return Err(last_win32_hresult());
        }
        let lease = Self { raw: handle };
        // SAFETY: `lease.raw` is a newly created valid power request handle.
        if unsafe { PowerSetRequest(lease.raw, PowerRequestDisplayRequired) } == 0 {
            return Err(last_win32_hresult());
        }
        Ok(lease)
    }

    fn into_raw(mut self) -> *mut c_void {
        let out = self.raw;
        self.raw = std::ptr::null_mut();
        out
    }

    fn release_raw(handle: *mut c_void) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Power::{PowerClearRequest, PowerRequestDisplayRequired};

        if handle.is_null() {
            return;
        }
        // SAFETY: `handle` was returned by `DisplayPowerLease::acquire`.
        unsafe {
            PowerClearRequest(handle, PowerRequestDisplayRequired);
            CloseHandle(handle);
        }
    }
}

impl Drop for DisplayPowerLease {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Cleanup path when `PowerSetRequest` failed before handoff.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.raw) };
        }
    }
}

mod hdr_service {
    use super::{
        ComThis, HDR_MODE_DISABLED, HDR_MODE_ENABLED, HdrLuminanceInfo, Methods, NonNull, add_ref,
        c_void, missing,
    };

    /// Slot `0x20`: enables HDR10 (`1`) if `PEGASUS_HDR=1` and display supports HDR, else SDR (`2`).
    extern "system" fn try_enable_hdr(
        _this: ComThis,
        preference: u32,
        out_info: *mut c_void,
    ) -> u32 {
        let Some(limits) = pegasus_gpu::hdr::display_info() else {
            tracing::debug!(preference, "display HDR disabled; presenting SDR");
            return HDR_MODE_DISABLED;
        };
        let info = HdrLuminanceInfo::from_limits(limits);
        if let Some(dst) = NonNull::new(out_info.cast::<HdrLuminanceInfo>()) {
            // SAFETY: Title provides a writable 3-float `XDisplayHdrModeInfo` buffer.
            unsafe { dst.as_ptr().write(info) };
        }
        tracing::info!(
            preference,
            min_nits = info.min_tone_map_nits,
            max_nits = info.max_tone_map_nits,
            full_nits = info.max_full_frame_nits,
            "display HDR10 output active"
        );
        HDR_MODE_ENABLED
    }

    pub(super) static VTABLE: Methods<5> = Methods([
        missing::<0> as *const (),
        add_ref as *const (),
        add_ref as *const (),
        missing::<3> as *const (),
        try_enable_hdr as *const (), // +0x20
    ]);
}

mod shell_service {
    use super::{
        ComThis, DisplayPowerLease, E_INVALIDARG, HRESULT, Methods, NOT_SUPPORTED, add_ref, c_char,
        c_void, missing, put, text,
    };

    /// Slot `0x18`: offline stub for console URI launches.
    extern "system" fn launch_uri(
        _this: ComThis,
        _user: *const c_void,
        uri: *const c_char,
    ) -> HRESULT {
        let target = text(uri).unwrap_or_default();
        tracing::debug!(uri = target, "shell URI launch blocked offline");
        NOT_SUPPORTED
    }

    /// Slot `0x20`: acquires a display-required Win32 power request handle.
    extern "system" fn acquire_deferral(_this: ComThis, out_handle: *mut *mut c_void) -> HRESULT {
        if out_handle.is_null() {
            return E_INVALIDARG;
        }
        match DisplayPowerLease::acquire() {
            Ok(lease) => put(out_handle, lease.into_raw()),
            Err(hr) => hr,
        }
    }

    /// Slot `0x28`: clears and closes a display deferral handle from `acquire_deferral`.
    extern "system" fn close_deferral(_this: ComThis, handle: *mut c_void) {
        DisplayPowerLease::release_raw(handle);
    }

    pub(super) static VTABLE: Methods<6> = Methods([
        missing::<0> as *const (),
        add_ref as *const (),
        add_ref as *const (),
        launch_uri as *const (),       // +0x18
        acquire_deferral as *const (), // +0x20
        close_deferral as *const (),   // +0x28
    ]);
}

mod capture_service {
    use super::{ComThis, HRESULT, Methods, NOT_SUPPORTED, add_ref, c_void, missing};

    /// Slot `0x28`: console capture stub (unsupported offline).
    extern "system" fn take_screenshot(
        _this: ComThis,
        _user: *const c_void,
        _out_result: *mut c_void,
    ) -> HRESULT {
        tracing::debug!("capture screenshot unsupported");
        NOT_SUPPORTED
    }

    pub(super) static VTABLE: Methods<6> = Methods([
        missing::<0> as *const (),
        add_ref as *const (),
        add_ref as *const (),
        missing::<3> as *const (),    // +0x18 diagnostic screenshot
        missing::<4> as *const (),    // +0x20 diagnostic clip
        take_screenshot as *const (), // +0x28
    ]);
}

pub static HDR_OBJECT: Object = Object::new("hdr", &hdr_service::VTABLE);
pub static SHELL_OBJECT: Object = Object::new("shell", &shell_service::VTABLE);
pub static CAPTURE_OBJECT: Object = Object::new("capture", &capture_service::VTABLE);

pub const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

#[cfg(test)]
mod display_unit_tests {
    use super::{
        CAPTURE_IID_2026, CAPTURE_PROVIDER, HDR_IID, HDR_PROVIDER, HdrLuminanceInfo, INTERFACES,
        SHELL, hresult_from_win32,
    };

    #[test]
    fn hdr_luminance_info_matches_console_abi_layout() {
        assert_eq!(std::mem::size_of::<HdrLuminanceInfo>(), 12);
        assert_eq!(std::mem::offset_of!(HdrLuminanceInfo, min_tone_map_nits), 0);
        assert_eq!(std::mem::offset_of!(HdrLuminanceInfo, max_tone_map_nits), 4);
        assert_eq!(
            std::mem::offset_of!(HdrLuminanceInfo, max_full_frame_nits),
            8
        );
    }

    #[test]
    fn win32_hresult_conversion_and_interface_table_are_consistent() {
        assert_eq!(hresult_from_win32(5), 0x8007_0005_u32 as i32);
        assert_eq!(hresult_from_win32(87), 0x8007_0057_u32 as i32);
        assert_eq!(INTERFACES.len(), 3);
        assert_eq!(INTERFACES[0].0, HDR_PROVIDER);
        assert_eq!(INTERFACES[0].1, HDR_IID);
        assert_eq!(INTERFACES[1].0, SHELL);
        assert_eq!(INTERFACES[2].0, CAPTURE_PROVIDER);
        assert_eq!(INTERFACES[2].1, CAPTURE_IID_2026);
    }
}
