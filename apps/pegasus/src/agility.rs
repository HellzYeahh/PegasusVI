//! D3D12 Agility SDK loader exports and Windows 10 pre-26100 ReBAR (`GPU_UPLOAD`)
//! experimental feature opt-in embedded into `pegasus.exe`.
//!
//! Together with the linker `/EXPORT:D3D12SDKVersion,DATA` and
//! `/EXPORT:D3D12SDKPath,DATA` flags emitted by `build.rs`, these symbols instruct
//! the Windows Direct3D 12 loader to resolve `D3D12Core.dll` and validation layers
//! from the staged `.\D3D12\` directory beside the executable instead of the OS
//! inbox runtime (no-op under vkd3d-proton).
//!
//! On Windows 11 24H2 (`build >= 26100`), `D3D12_HEAP_TYPE_GPU_UPLOAD` (ReBAR)
//! is natively supported by the OS. On Windows 10 and pre-26100 Windows 11 builds,
//! Agility SDK `1.615+` / `1.621.0` gates `GPUUploadHeapSupported` behind
//! `D3D12EnableExperimentalFeatures(1, &D3D12GPUUploadHeapsOnUnsupportedOS, ...)`
//! (requiring Windows Developer Mode). Calling [`enable_win10_gpu_upload_heaps`]
//! once before `D3D12CreateDevice` keeps ReBAR enabled on Windows 10 while staying
//! a strict no-op on Windows 11 `26100+` and Wine/Proton.

use std::ffi::{c_char, c_void};

/// Agility SDK ABI version corresponding to `Microsoft.Direct3D.D3D12` 1.621.0.
#[used]
#[unsafe(no_mangle)]
pub static D3D12SDKVersion: u32 = 621;

/// Minimum Windows OS build with inbox non-experimental `D3D12_HEAP_TYPE_GPU_UPLOAD`
/// support (Windows 11 24H2 / WDDM 3.2).
pub(crate) const WIN11_24H2_BUILD: u32 = 26_100;

/// Official Microsoft `d3d12.h` experimental feature GUID
/// `D3D12GPUUploadHeapsOnUnsupportedOS` (`45dc51f3-767f-4588-b206-0baa2b16fbae`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawGuid {
    pub(crate) data1: u32,
    pub(crate) data2: u16,
    pub(crate) data3: u16,
    pub(crate) data4: [u8; 8],
}

pub(crate) const D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS: RawGuid = RawGuid {
    data1: 0x45dc_51f3,
    data2: 0x767f,
    data3: 0x4588,
    data4: [0xb2, 0x06, 0x0b, 0xaa, 0x2b, 0x16, 0xfb, 0xae],
};

/// Transparent `const char *` wrapper for exporting the static Agility SDK search path.
#[repr(transparent)]
pub struct ExportedSdkPath(*const c_char);

// SAFETY: Always wraps a `'static` NUL-terminated ASCII C string literal in `.rdata`.
unsafe impl Sync for ExportedSdkPath {}

impl ExportedSdkPath {
    #[cfg(test)]
    fn as_ptr(&self) -> *const c_char {
        self.0
    }
}

/// Relative search path pointing at the staged Agility SDK folder next to `pegasus.exe`.
#[used]
#[unsafe(no_mangle)]
pub static D3D12SDKPath: ExportedSdkPath = ExportedSdkPath(c".\\D3D12\\".as_ptr());

/// Pure eligibility predicate for invoking `D3D12EnableExperimentalFeatures` with
/// `D3D12GPUUploadHeapsOnUnsupportedOS`.
///
/// Strict no-op on Wine/Proton and on Windows 11 `26100+` (or newer major versions).
#[inline]
#[must_use]
pub(crate) const fn should_enable_win10_gpu_upload(
    major_version: u32,
    build_number: u32,
    is_wine: bool,
) -> bool {
    !is_wine && major_version == 10 && build_number > 0 && build_number < WIN11_24H2_BUILD
}

/// Outcome of the startup Windows 10 ReBAR experimental-feature opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Win10RebarStatus {
    /// Strict no-op on Win11 `26100+`, Wine/Proton, or non-Windows hosts.
    NotNeeded,
    /// `D3D12EnableExperimentalFeatures` succeeded (`S_OK`) on pre-26100 Windows.
    Enabled { build: u32 },
    /// Pre-26100 Windows without Developer Mode enabled or unsupported runtime.
    Unavailable { build: u32, hresult: i32 },
}

#[cfg(windows)]
#[repr(C)]
struct RtlOsVersionInfoW {
    os_version_info_size: u32,
    major_version: u32,
    minor_version: u32,
    build_number: u32,
    platform_id: u32,
    csd_version: [u16; 128],
}

#[cfg(windows)]
fn query_windows_version_and_wine() -> (u32, u32, bool) {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

    type RtlGetVersionFn = unsafe extern "system" fn(*mut RtlOsVersionInfoW) -> i32;

    // SAFETY: `ntdll.dll` is permanently loaded in every Win32 process.
    let ntdll = unsafe { GetModuleHandleA(c"ntdll.dll".as_ptr().cast()) };
    if ntdll.is_null() {
        return (0, 0, false);
    }
    // SAFETY: Valid `ntdll.dll` handle and NUL-terminated ASCII export names.
    let is_wine = unsafe { GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()) }.is_some();
    // SAFETY: `RtlGetVersion` matches `unsafe extern "system" fn(*mut RtlOsVersionInfoW) -> i32`.
    let rtl_get_ver: Option<RtlGetVersionFn> = unsafe {
        GetProcAddress(ntdll, c"RtlGetVersion".as_ptr().cast())
            .map(|sym| std::mem::transmute::<unsafe extern "system" fn() -> isize, RtlGetVersionFn>(sym))
    };
    let Some(get_ver) = rtl_get_ver else {
        return (0, 0, is_wine);
    };
    let mut info = RtlOsVersionInfoW {
        os_version_info_size: size_of::<RtlOsVersionInfoW>() as u32,
        major_version: 0,
        minor_version: 0,
        build_number: 0,
        platform_id: 0,
        csd_version: [0u16; 128],
    };
    // SAFETY: Properly sized output struct passed to `RtlGetVersion`.
    let status = unsafe { get_ver(&mut info) };
    if status == 0 {
        (info.major_version, info.build_number, is_wine)
    } else {
        (0, 0, is_wine)
    }
}

/// On Windows 10 / pre-26100 builds, enables `D3D12GPUUploadHeapsOnUnsupportedOS`
/// before D3D12 device creation so Agility SDK `1.615+` / `1.621.0` keeps
/// `GPUUploadHeapSupported == 1` when Developer Mode is enabled.
///
/// Strict no-op on Windows 11 `26100+` and Wine/Proton.
#[cfg(windows)]
pub(crate) fn enable_win10_gpu_upload_heaps() -> Win10RebarStatus {
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleHandleA, GetProcAddress, LoadLibraryA,
    };

    let (major, build, is_wine) = query_windows_version_and_wine();
    if !should_enable_win10_gpu_upload(major, build, is_wine) {
        return Win10RebarStatus::NotNeeded;
    }

    type EnableExpFn = unsafe extern "system" fn(
        num_features: u32,
        iids: *const RawGuid,
        cfg_structs: *mut c_void,
        cfg_sizes: *mut u32,
    ) -> i32;

    // Load `d3d12.dll` (the inbox shim that forwards to staged `.\D3D12\D3D12Core.dll`).
    // SAFETY: Static NUL-terminated ASCII module name.
    let d3d12 = unsafe {
        let h = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if !h.is_null() {
            h
        } else {
            LoadLibraryA(c"d3d12.dll".as_ptr().cast())
        }
    };
    if d3d12.is_null() {
        return Win10RebarStatus::Unavailable {
            build,
            hresult: -1,
        };
    }
    // SAFETY: Valid module handle and official `d3d12.dll` export signature.
    let enable_fn: Option<EnableExpFn> = unsafe {
        GetProcAddress(d3d12, c"D3D12EnableExperimentalFeatures".as_ptr().cast())
            .map(|sym| std::mem::transmute::<unsafe extern "system" fn() -> isize, EnableExpFn>(sym))
    };
    let Some(enable) = enable_fn else {
        return Win10RebarStatus::Unavailable {
            build,
            hresult: -1,
        };
    };

    let feature = D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS;
    // SAFETY: Valid 1-element GUID array; `D3D12GPUUploadHeapsOnUnsupportedOS`
    // takes no configuration structs (per Microsoft `d3d12.h`).
    let hr = unsafe { enable(1, &feature, std::ptr::null_mut(), std::ptr::null_mut()) };
    if hr >= 0 {
        tracing::info!(
            os_build = build,
            agility_sdk = D3D12SDKVersion,
            "agility: enabled D3D12GPUUploadHeapsOnUnsupportedOS for pre-26100 ReBAR support"
        );
        Win10RebarStatus::Enabled { build }
    } else {
        tracing::info!(
            os_build = build,
            hresult = format_args!("{:#010x}", hr as u32),
            "agility: pre-26100 GPU Upload Heaps unavailable (enable Windows Developer Mode for Win10 ReBAR; falling back cleanly)"
        );
        Win10RebarStatus::Unavailable { build, hresult: hr }
    }
}

#[cfg(not(windows))]
pub(crate) fn enable_win10_gpu_upload_heaps() -> Win10RebarStatus {
    Win10RebarStatus::NotNeeded
}

#[cfg(test)]
mod agility_abi_tests {
    use std::ffi::CStr;

    use super::{
        D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS, D3D12SDKPath, D3D12SDKVersion, WIN11_24H2_BUILD,
        should_enable_win10_gpu_upload,
    };

    #[test]
    fn agility_sdk_exports_match_1_621_0_contract() {
        assert_eq!(D3D12SDKVersion, 621);
        // SAFETY: `D3D12SDKPath` points to a static NUL-terminated C string literal.
        let path = unsafe { CStr::from_ptr(D3D12SDKPath.as_ptr()) };
        assert_eq!(path, c".\\D3D12\\");
    }

    #[test]
    fn win10_rebar_eligibility_is_strict_noop_on_win11_26100_and_wine() {
        // Windows 10 22H2 (19045) and Win11 23H2 (22631) qualify.
        assert!(should_enable_win10_gpu_upload(10, 19_045, false));
        assert!(should_enable_win10_gpu_upload(10, 22_631, false));
        assert!(should_enable_win10_gpu_upload(
            10,
            WIN11_24H2_BUILD - 1,
            false
        ));
        // Windows 11 24H2+ (26100+) and future major OS versions are strict no-ops.
        assert!(!should_enable_win10_gpu_upload(10, WIN11_24H2_BUILD, false));
        assert!(!should_enable_win10_gpu_upload(10, 26_200, false));
        assert!(!should_enable_win10_gpu_upload(11, 19_045, false));
        // Wine/Proton and unknown builds are strict no-ops.
        assert!(!should_enable_win10_gpu_upload(10, 19_045, true));
        assert!(!should_enable_win10_gpu_upload(10, 0, false));
    }

    #[test]
    fn experimental_gpu_upload_guid_matches_windows_sdk_d3d12_header() {
        assert_eq!(D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS.data1, 0x45dc_51f3);
        assert_eq!(D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS.data2, 0x767f);
        assert_eq!(D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS.data3, 0x4588);
        assert_eq!(
            D3D12_GPU_UPLOAD_HEAPS_ON_UNSUPPORTED_OS.data4,
            [0xb2, 0x06, 0x0b, 0xaa, 0x2b, 0x16, 0xfb, 0xae]
        );
    }
}
