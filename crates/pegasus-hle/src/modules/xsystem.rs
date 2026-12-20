//! `XSystem` runtime identity, analytics descriptor, and OEM `ConsoleMode`
//! registry virtualization.
//!
//! Reports a single offline retail console matching the active profile selected
//! in [`pegasus_gpu::console`].
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use pegasus_gpu::console::{self, Console};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, VtableBuilder, put_string};

pub const PROVIDER: Guid = Guid::from_groups(
    0xe349_bd1a,
    0xfc20,
    0x4e40,
    0xb99c,
    [0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f],
);

pub const IID: Guid = Guid::from_groups(
    0x6fd7_1f09,
    0x7513,
    0x49f0,
    0x89bc,
    [0xbf, 0xaf, 0x5d, 0xf6, 0xf8, 0x52],
);

/// Retail 2026 interface GUID sharing slots `0x18`, `0x20`, and `0x28`.
pub const IID_2026: Guid = Guid::from_groups(
    0x1861_cf2e,
    0xe18b,
    0x4834,
    0xa9f5,
    [0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf],
);

/// Analytics descriptor provider/interface GUID.
pub const ANALYTICS: Guid = Guid::from_groups(
    0xb884_675d,
    0xb738,
    0x4a9c,
    0x815d,
    [0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b],
);

pub static OBJECT: Object = Object::new("system", &VTABLE);
pub static ANALYTICS_OBJECT: Object = Object::new("analytics", &ANALYTICS_VTABLE);

pub const INTERFACES: &[Interface] = &[
    (PROVIDER, IID, &OBJECT),
    (PROVIDER, IID_2026, &OBJECT),
    (ANALYTICS, ANALYTICS, &ANALYTICS_OBJECT),
];

/// Fixed 38-character console identifier (`39` bytes with NUL).
const OFFLINE_CONSOLE_ID: &str = "00000000000000000000000000000000000001";
/// Retail sandbox identifier.
const OFFLINE_SANDBOX_ID: &str = "RETAIL";
/// Fixed 44-character base64 device identifier (`45` bytes with NUL).
const OFFLINE_DEVICE_ID: &str = "VkljdG9yeSBvZmZsaW5lIGRldmljZSBpZGVudGl0eSE=";

type This = *const Object;

/// Binary-compatible `XVersion` (`8` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Version {
    pub major_ver: u16,
    pub minor_ver: u16,
    pub build_num: u16,
    pub rev_num: u16,
}
const _: () = assert!(size_of::<Version>() == 8);

/// Binary-compatible `XSystemAnalyticsInfo` (`144` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct AnalyticsInfo {
    pub os_version: Version,
    pub hosting_os_version: Version,
    pub device_family: [u8; 64],
    pub device_form: [u8; 64],
}
const _: () = assert!(size_of::<AnalyticsInfo>() == 144);

const CONSOLE_OS_VERSION: Version = Version {
    major_ver: 10,
    minor_ver: 0,
    build_num: 22000,
    rev_num: 0,
};

fn encode_fixed_cstr(value: &str) -> [u8; 64] {
    let mut slot = [0u8; 64];
    let bytes = value.as_bytes();
    let count = bytes.len().min(slot.len() - 1);
    slot[..count].copy_from_slice(&bytes[..count]);
    slot
}

fn build_analytics_info(profile: Console) -> AnalyticsInfo {
    AnalyticsInfo {
        os_version: CONSOLE_OS_VERSION,
        hosting_os_version: CONSOLE_OS_VERSION,
        device_family: encode_fixed_cstr("Xbox"),
        device_form: encode_fixed_cstr(profile.analytics_form()),
    }
}

extern "system" fn get_console_id(
    _: This,
    buffer_size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    put_string(OFFLINE_CONSOLE_ID, buffer_size, buffer, used)
}

extern "system" fn get_sandbox_id(
    _: This,
    buffer_size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    put_string(OFFLINE_SANDBOX_ID, buffer_size, buffer, used)
}

extern "system" fn get_device_id(
    _: This,
    buffer_size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HRESULT {
    put_string(OFFLINE_DEVICE_ID, buffer_size, buffer, used)
}

/// Hidden-sret ABI: populates caller-owned `AnalyticsInfo` and returns its address.
extern "system" fn get_analytics_info(_: This, out: *mut AnalyticsInfo) -> *mut AnalyticsInfo {
    let snapshot = build_analytics_info(console::current());
    // SAFETY: Title allocates full `AnalyticsInfo` return buffer per x64 MSVC ABI.
    unsafe { out.write(snapshot) };
    out
}

static VTABLE: Methods<6> = VtableBuilder::<6>::with_iunknown()
    .bind(0x18, get_console_id as *const ())
    .bind(0x20, get_sandbox_id as *const ())
    .bind(0x28, get_device_id as *const ())
    .finish();

static ANALYTICS_VTABLE: Methods<4> = VtableBuilder::<4>::with_iunknown()
    .bind(0x18, get_analytics_info as *const ())
    .finish();

/// Virtualizes `HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM\ConsoleMode`
/// so title CRT/SDK device-type probes observe the selected Xbox hardware model
/// without touching the host registry.
mod device_type {
    #![allow(non_snake_case)]

    use std::ffi::c_void;
    use std::ptr;

    use pegasus_gpu::console::{self, Console};

    use crate::modules::files::host;
    use crate::{HleModule, hle_export};

    type HKey = *mut c_void;

    const HKEY_LOCAL_MACHINE: HKey = 0xffff_ffff_8000_0002_u64 as HKey;
    const OEM_SUBKEY_PATH: &str = r"Software\Microsoft\Windows NT\CurrentVersion\OEM";
    const CONSOLE_MODE_VALUE: &str = "ConsoleMode";

    const ERROR_SUCCESS: u32 = 0;
    const ERROR_FILE_NOT_FOUND: u32 = 2;
    const ERROR_INVALID_PARAMETER: u32 = 87;
    const ERROR_MORE_DATA: u32 = 234;
    const REG_DWORD: u32 = 4;

    /// Synthetic sentinel address representing the virtual OEM key.
    static VIRTUAL_OEM_KEY: u8 = 0;

    fn virtual_key_handle() -> HKey {
        ptr::from_ref(&VIRTUAL_OEM_KEY).cast_mut().cast()
    }

    /// Registry DWORD value mapped by GDK title code to `XSystemDeviceType`.
    pub(super) fn console_mode_dword(profile: Console) -> u32 {
        match profile {
            Console::SeriesX | Console::Ps5Pro => 0x64,
            Console::SeriesS => 0x60,
        }
    }

    /// Case-insensitive comparison of a NUL-terminated UTF-16 string against an ASCII literal.
    fn utf16_eq_ascii_ignore_case(wide: *const u16, expected_ascii: &str) -> bool {
        if wide.is_null() {
            return false;
        }
        debug_assert!(expected_ascii.is_ascii());
        for (offset, target_byte) in expected_ascii.bytes().chain(Some(0u8)).enumerate() {
            // SAFETY: Caller passes a NUL-terminated UTF-16 buffer; mismatch or NUL stops reads.
            let code_unit = unsafe { *wide.add(offset) };
            if code_unit > 0x7f || !(code_unit as u8).eq_ignore_ascii_case(&target_byte) {
                return false;
            }
        }
        true
    }

    /// Intercepts opens targeting the virtual OEM key or any descendant of it.
    fn intercept_open(parent: HKey, subkey: *const u16, out_key: *mut HKey) -> Option<u32> {
        if parent == virtual_key_handle() {
            return Some(ERROR_FILE_NOT_FOUND);
        }
        if parent == HKEY_LOCAL_MACHINE
            && !out_key.is_null()
            && utf16_eq_ascii_ignore_case(subkey, OEM_SUBKEY_PATH)
        {
            // SAFETY: Non-null output pointer receives one `HKey`.
            unsafe { out_key.write(virtual_key_handle()) };
            return Some(ERROR_SUCCESS);
        }
        None
    }

    fn answer_console_mode_query(
        value_name: *const u16,
        out_type: *mut u32,
        out_data: *mut u8,
        in_out_bytes: *mut u32,
    ) -> u32 {
        if !utf16_eq_ascii_ignore_case(value_name, CONSOLE_MODE_VALUE) {
            return ERROR_FILE_NOT_FOUND;
        }
        if !out_data.is_null() && in_out_bytes.is_null() {
            return ERROR_INVALID_PARAMETER;
        }

        const DWORD_BYTES: u32 = size_of::<u32>() as u32;
        if !out_type.is_null() {
            // SAFETY: Caller supplied writable `u32` type output.
            unsafe { out_type.write(REG_DWORD) };
        }
        if out_data.is_null() {
            if !in_out_bytes.is_null() {
                // SAFETY: Size-only probe writes required byte length without reading old value.
                unsafe { in_out_bytes.write(DWORD_BYTES) };
            }
            return ERROR_SUCCESS;
        }

        // SAFETY: Both `out_data` and `in_out_bytes` were checked non-null above.
        let provided = unsafe { in_out_bytes.replace(DWORD_BYTES) };
        if provided < DWORD_BYTES {
            return ERROR_MORE_DATA;
        }

        let profile = console::current();
        let mode_value = console_mode_dword(profile);
        // SAFETY: Caller confirmed `provided >= 4` bytes; buffer need not be 4-byte aligned.
        unsafe { out_data.cast::<u32>().write_unaligned(mode_value) };
        tracing::debug!(
            profile = profile.name(),
            "xsystem console device type queried"
        );
        ERROR_SUCCESS
    }

    pub extern "system" fn RegOpenKeyW(root: HKey, subkey: *const u16, out_key: *mut HKey) -> u32 {
        if let Some(status) = intercept_open(root, subkey, out_key) {
            return status;
        }
        let host_fn = host!(
            "advapi32.dll",
            "RegOpenKeyW": extern "system" fn(HKey, *const u16, *mut HKey) -> u32
        );
        host_fn(root, subkey, out_key)
    }

    pub extern "system" fn RegOpenKeyExW(
        root: HKey,
        subkey: *const u16,
        options: u32,
        sam_desired: u32,
        out_key: *mut HKey,
    ) -> u32 {
        if let Some(status) = intercept_open(root, subkey, out_key) {
            return status;
        }
        let host_fn = host!(
            "advapi32.dll",
            "RegOpenKeyExW": extern "system" fn(HKey, *const u16, u32, u32, *mut HKey) -> u32
        );
        host_fn(root, subkey, options, sam_desired, out_key)
    }

    pub extern "system" fn RegQueryValueExW(
        key: HKey,
        value_name: *const u16,
        reserved: *mut u32,
        out_type: *mut u32,
        out_data: *mut u8,
        in_out_bytes: *mut u32,
    ) -> u32 {
        if key == virtual_key_handle() {
            return answer_console_mode_query(value_name, out_type, out_data, in_out_bytes);
        }
        let host_fn = host!(
            "advapi32.dll",
            "RegQueryValueExW": extern "system" fn(
                HKey, *const u16, *mut u32, *mut u32, *mut u8, *mut u32
            ) -> u32
        );
        host_fn(key, value_name, reserved, out_type, out_data, in_out_bytes)
    }

    pub extern "system" fn RegCloseKey(key: HKey) -> u32 {
        if key == virtual_key_handle() {
            return ERROR_SUCCESS;
        }
        let host_fn = host!("advapi32.dll", "RegCloseKey": extern "system" fn(HKey) -> u32);
        host_fn(key)
    }

    pub(crate) fn module() -> HleModule {
        let reg_exports = [
            hle_export!(RegOpenKeyW),
            hle_export!(RegOpenKeyExW),
            hle_export!(RegQueryValueExW),
            hle_export!(RegCloseKey),
        ];
        HleModule {
            name: "device type",
            dlls: &["advapi32.dll", "api-ms-win-core-registry-*"],
            exports: reg_exports.to_vec(),
        }
    }

    #[cfg(test)]
    mod oem_registry_tests {
        use super::*;
        use std::ptr::{null, null_mut};

        fn to_wide_nul(text: &str) -> Vec<u16> {
            text.encode_utf16().chain(Some(0)).collect()
        }

        #[test]
        fn virtual_oem_key_answers_console_mode_and_never_escapes() {
            let mut key: HKey = null_mut();
            let subkey = to_wide_nul(&OEM_SUBKEY_PATH.to_lowercase());
            assert_eq!(
                intercept_open(HKEY_LOCAL_MACHINE, subkey.as_ptr(), &mut key),
                Some(ERROR_SUCCESS)
            );
            assert_eq!(key, virtual_key_handle());
            assert_eq!(
                intercept_open(key, null(), null_mut()),
                Some(ERROR_FILE_NOT_FOUND)
            );
            assert_eq!(RegCloseKey(key), ERROR_SUCCESS);

            let value_name = to_wide_nul("consoleMODE");
            let mut reg_type = 0u32;
            let mut len = 99u32;
            assert_eq!(
                answer_console_mode_query(value_name.as_ptr(), &mut reg_type, null_mut(), &mut len),
                ERROR_SUCCESS
            );
            assert_eq!(reg_type, REG_DWORD);
            assert_eq!(len, 4);

            let mut unaligned = [0xeeu8; 5];
            let dst = unaligned[1..].as_mut_ptr();
            assert_eq!(
                answer_console_mode_query(value_name.as_ptr(), &mut reg_type, dst, null_mut()),
                ERROR_INVALID_PARAMETER
            );
            let mut short_len = 2u32;
            assert_eq!(
                answer_console_mode_query(value_name.as_ptr(), &mut reg_type, dst, &mut short_len),
                ERROR_MORE_DATA
            );
            assert_eq!(short_len, 4);
            assert_eq!(unaligned, [0xee; 5]);

            assert_eq!(
                answer_console_mode_query(value_name.as_ptr(), &mut reg_type, dst, &mut short_len),
                ERROR_SUCCESS
            );
            assert_eq!(unaligned[0], 0xee);
            assert_eq!(
                unaligned[1..],
                console_mode_dword(console::current()).to_ne_bytes()
            );
        }
    }
}

pub(crate) use device_type::module;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::S_OK;

    #[test]
    fn analytics_and_console_mode_align_per_hardware_profile() {
        for profile in [Console::SeriesX, Console::Ps5Pro] {
            assert_eq!(device_type::console_mode_dword(profile), 0x64);
            assert_eq!(
                build_analytics_info(profile).device_form,
                encode_fixed_cstr("Xbox Series X")
            );
        }
        assert_eq!(device_type::console_mode_dword(Console::SeriesS), 0x60);
        assert_eq!(
            build_analytics_info(Console::SeriesS).device_form,
            encode_fixed_cstr("Xbox Series S")
        );
    }

    #[test]
    fn system_string_getters_return_expected_offline_identities() {
        let mut buf = [0u8; 64];
        let mut used = 0usize;
        assert_eq!(
            get_sandbox_id(&OBJECT, buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(&buf[..used], b"RETAIL\0");

        assert_eq!(
            get_console_id(&OBJECT, buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(used, 39);

        assert_eq!(
            get_device_id(&OBJECT, buf.len(), buf.as_mut_ptr(), &mut used),
            S_OK
        );
        assert_eq!(used, 45);
    }
}
