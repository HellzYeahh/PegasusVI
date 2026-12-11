//! D3D12 Agility SDK export symbols consumed by the Windows D3D12 loader.
//!
//! Exporting `D3D12SDKVersion` and `D3D12SDKPath` (via linker `/EXPORT:...,DATA`
//! emitted in `build.rs`) directs the host loader to load `D3D12Core.dll` and
//! `d3d12SDKLayers.dll` from `.\D3D12\` next to `pegasus.exe` rather than the
//! inbox OS runtime, guaranteeing `ID3D12Device15` / byte-offset buffer view
//! support across Windows 11 builds. Ignored cleanly under vkd3d-proton.

/// Agility SDK interface version matching NuGet package `Microsoft.Direct3D.D3D12` 1.621.0.
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: u32 = 621;

/// ABI wrapper matching C's `const char *` data export for `D3D12SDKPath`.
#[repr(transparent)]
pub struct AgilitySdkPath(*const std::ffi::c_char);

// SAFETY: Wraps a `'static` NUL-terminated C string literal in read-only memory.
unsafe impl Sync for AgilitySdkPath {}

/// Relative directory containing the staged Agility SDK binaries beside `pegasus.exe`.
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: AgilitySdkPath = AgilitySdkPath(c".\\D3D12\\".as_ptr());
