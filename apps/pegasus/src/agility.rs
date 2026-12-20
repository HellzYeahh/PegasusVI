//! D3D12 Agility SDK loader exports embedded into `pegasus.exe`.
//!
//! Together with the linker `/EXPORT:D3D12SDKVersion,DATA` and
//! `/EXPORT:D3D12SDKPath,DATA` flags emitted by `build.rs`, these symbols instruct
//! the Windows Direct3D 12 loader to resolve `D3D12Core.dll` and validation layers
//! from the staged `.\D3D12\` directory beside the executable instead of the OS
//! inbox runtime (no-op under vkd3d-proton).

use std::ffi::c_char;

/// Agility SDK ABI version corresponding to `Microsoft.Direct3D.D3D12` 1.621.0.
#[used]
#[unsafe(no_mangle)]
pub static D3D12SDKVersion: u32 = 621;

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

#[cfg(test)]
mod agility_abi_tests {
    use std::ffi::CStr;

    use super::{D3D12SDKPath, D3D12SDKVersion};

    #[test]
    fn agility_sdk_exports_match_1_621_0_contract() {
        assert_eq!(D3D12SDKVersion, 621);
        // SAFETY: `D3D12SDKPath` points to a static NUL-terminated C string literal.
        let path = unsafe { CStr::from_ptr(D3D12SDKPath.as_ptr()) };
        assert_eq!(path, c".\\D3D12\\");
    }
}
