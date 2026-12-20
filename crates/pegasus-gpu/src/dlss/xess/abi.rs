//! Private x64 ABI for the verified XeSS-SR 2.0.2 component of SDK 3.0.2.
//! All handles and entry points stay on the SDK thread.
use std::ffi::c_void;
use std::fs::OpenOptions;
use std::os::windows::{ffi::OsStrExt, fs::OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use windows_sys::Win32::System::LibraryLoader as loader;

type Ptr = *mut c_void;
type Size = [u32; 2];
type Version = [u16; 4];

#[derive(Default)]
#[repr(C)]
pub(super) struct Init {
    pub output: Size,
    pub quality: i32,
    pub flags: u32,
    pub create_node: u32,
    pub visible_node: u32,
    pub buffers: Ptr,
    pub buffers_offset: u64,
    pub textures: Ptr,
    pub textures_offset: u64,
    pub pipelines: Ptr,
}

#[derive(Default)]
#[repr(C)]
pub(super) struct Execute {
    pub color: Ptr,
    pub velocity: Ptr,
    pub depth: Ptr,
    pub exposure: Ptr,
    pub mask: Ptr,
    pub output: Ptr,
    pub jitter: [f32; 2],
    pub exposure_scale: f32,
    pub reset: u32,
    pub input: Size,
    pub color_base: Size,
    pub motion_base: Size,
    pub depth_base: Size,
    pub mask_base: Size,
    pub reserved: Size,
    pub output_base: Size,
    pub heap: Ptr,
    pub heap_offset: u32,
}

// Checked against a separate MSVC x64 sizeof/alignof/offsetof probe of
// xess.h and xess_d3d12.h. Intel's quality and result enums are 32-bit.
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Ptr>() == 8 && align_of::<Ptr>() == 8);
    assert!(size_of::<Version>() == 8 && align_of::<Version>() == 2);
    assert!(size_of::<Size>() == 8 && align_of::<Size>() == 4);
    assert!(size_of::<Init>() == 64 && align_of::<Init>() == 8);
    assert!(offset_of!(Init, output) == 0 && offset_of!(Init, quality) == 8);
    assert!(offset_of!(Init, flags) == 12 && offset_of!(Init, create_node) == 16);
    assert!(offset_of!(Init, visible_node) == 20 && offset_of!(Init, buffers) == 24);
    assert!(offset_of!(Init, buffers_offset) == 32 && offset_of!(Init, textures) == 40);
    assert!(offset_of!(Init, textures_offset) == 48 && offset_of!(Init, pipelines) == 56);
    assert!(size_of::<Execute>() == 136 && align_of::<Execute>() == 8);
    assert!(offset_of!(Execute, color) == 0 && offset_of!(Execute, velocity) == 8);
    assert!(offset_of!(Execute, depth) == 16 && offset_of!(Execute, exposure) == 24);
    assert!(offset_of!(Execute, mask) == 32 && offset_of!(Execute, output) == 40);
    assert!(offset_of!(Execute, jitter) == 48 && offset_of!(Execute, exposure_scale) == 56);
    assert!(offset_of!(Execute, reset) == 60 && offset_of!(Execute, input) == 64);
    assert!(offset_of!(Execute, color_base) == 72 && offset_of!(Execute, motion_base) == 80);
    assert!(offset_of!(Execute, depth_base) == 88 && offset_of!(Execute, mask_base) == 96);
    assert!(offset_of!(Execute, reserved) == 104 && offset_of!(Execute, output_base) == 112);
    assert!(offset_of!(Execute, heap) == 120 && offset_of!(Execute, heap_offset) == 128);
};

type GetVersion = unsafe extern "C" fn(*mut Version) -> i32;
type Create = unsafe extern "C" fn(Ptr, *mut Ptr) -> i32;
type Destroy = unsafe extern "C" fn(Ptr) -> i32;
type Bounds = unsafe extern "C" fn(Ptr, *const Size, i32, *mut Size, *mut Size, *mut Size) -> i32;
type Initialize = unsafe extern "C" fn(Ptr, *const Init) -> i32;
type Velocity = unsafe extern "C" fn(Ptr, f32, f32) -> i32;
type Exposure = unsafe extern "C" fn(Ptr, f32) -> i32;
type Record = unsafe extern "C" fn(Ptr, Ptr, *const Execute) -> i32;

struct Module(Ptr);

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: owns the reference from LoadLibraryExW, including on probe failure.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

pub(super) struct Api {
    pub create: Create,
    pub destroy: Destroy,
    pub bounds: Bounds,
    pub init: Initialize,
    pub velocity: Velocity,
    pub exposure: Exposure,
    pub execute: Record,
    _module: Module,
}

pub(super) fn result(op: &'static str, code: i32) -> Result<(), String> {
    match code {
        0 => Ok(()),
        1 | 2 => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(op, code, "XeSS SR SDK warning"));
            Ok(())
        }
        _ => Err(format!("XeSS SR {op} returned {code}")),
    }
}

pub(super) fn library_path(exe: &Path) -> Option<PathBuf> {
    use std::path::{Component, Prefix};
    let Some(Component::Prefix(prefix)) = exe.components().next() else {
        return None;
    };
    if !matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)) {
        return None;
    }
    exe.parent()
        .filter(|p| p.is_absolute())
        .map(|p| p.join("xess").join("libxess.dll"))
}

// Pin the exact verified distribution *before* running any DLL entry point.
// Hashing uses the system CNG SHA-256 provider. The read handle excludes
// writers and deletes until the image is mapped. No PATH or CWD fallback.
const FILE_BYTES: u64 = 77_795_704;
const DIGEST: [u8; 32] = [
    0x25, 0x16, 0x59, 0xdd, 0x84, 0xa3, 0xe8, 0x4d, 0xe6, 0x7c, 0x88, 0x6a, 0x41, 0x86, 0xe0, 0x1f,
    0x3e, 0xca, 0x49, 0xb0, 0x06, 0x41, 0x90, 0x6f, 0xe3, 0x8b, 0xb6, 0xb8, 0x07, 0xe5, 0xd5, 0xb7,
];

#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(
        alg: *mut Ptr,
        id: *const u16,
        provider: *const u16,
        flags: u32,
    ) -> i32;
    fn BCryptHash(
        alg: Ptr,
        secret: *const u8,
        secret_size: u32,
        data: *const u8,
        size: u32,
        out: *mut u8,
        out_size: u32,
    ) -> i32;
    fn BCryptCloseAlgorithmProvider(alg: Ptr, flags: u32) -> i32;
}

fn matches_digest(data: &[u8]) -> bool {
    let Ok(len) = u32::try_from(data.len()) else {
        return false;
    };
    let mut alg = null_mut();
    let mut hash = [0u8; 32];
    let name = [83u16, 72, 65, 50, 53, 54, 0]; // SHA256
    // SAFETY: NUL-terminated algorithm, bounded buffers, provider released exactly once.
    unsafe {
        if BCryptOpenAlgorithmProvider(&mut alg, name.as_ptr(), std::ptr::null(), 0) < 0 {
            return false;
        }
        let rc = BCryptHash(
            alg,
            std::ptr::null(),
            0,
            data.as_ptr(),
            len,
            hash.as_mut_ptr(),
            32,
        );
        let _ = BCryptCloseAlgorithmProvider(alg, 0);
        rc >= 0 && hash == DIGEST
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn FindFirstFileW(file_name: *const u16, find_data: *mut Win32FindDataW) -> Ptr;
    fn FindClose(handle: Ptr) -> i32;
}

#[repr(C)]
struct Win32FindDataW {
    file_attributes: u32,
    creation_time: [u32; 2],
    last_access_time: [u32; 2],
    last_write_time: [u32; 2],
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u16; 260],
    alternate_file_name: [u16; 14],
}

const _: () = {
    assert!(std::mem::size_of::<Win32FindDataW>() == 592);
    assert!(std::mem::offset_of!(Win32FindDataW, reserved0) == 36);
};

const FILE_ATTR_REPARSE_POINT: u32 = 0x0400;
const IO_REPARSE_TAG_CLOUD: u32 = 0x9000_001A;
const IO_REPARSE_TAG_CLOUD_MASK: u32 = 0x0000_F000;
const IO_REPARSE_TAG_PROJFS: u32 = 0x9000_001C;

/// Permits non-redirecting Windows cloud/projection placeholders (`IO_REPARSE_TAG_CLOUD*`
/// and `IO_REPARSE_TAG_PROJFS`) while rejecting symlinks (`0xA000000C`), junctions/mount points
/// (`0xA0000003`), WSL symlinks (`0xA000001D`), and unknown non-cloud reparse tags.
pub(super) fn is_permitted_reparse_tag(tag: u32) -> bool {
    (tag & !IO_REPARSE_TAG_CLOUD_MASK) == IO_REPARSE_TAG_CLOUD || tag == IO_REPARSE_TAG_PROJFS
}

/// Returns `true` when `path` is a symlink, junction, or unknown non-cloud reparse point.
pub(super) fn is_unsafe_reparse_point(path: &Path, meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    if meta.file_type().is_symlink() {
        return true;
    }
    if meta.file_attributes() & FILE_ATTR_REPARSE_POINT == 0 {
        return false;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    while wide.len() > 3 && matches!(wide.last().copied(), Some(0x5C | 0x2F)) {
        wide.pop();
    }
    wide.push(0);
    // SAFETY: `Win32FindDataW` is plain POD and `wide` is NUL-terminated UTF-16.
    let mut data: Win32FindDataW = unsafe { std::mem::zeroed() };
    let handle = unsafe { FindFirstFileW(wide.as_ptr(), &mut data) };
    if handle == (-1isize as Ptr) {
        return true;
    }
    // SAFETY: `handle` is valid and non-INVALID_HANDLE_VALUE.
    unsafe { FindClose(handle) };
    if data.file_attributes & FILE_ATTR_REPARSE_POINT == 0 {
        return false;
    }
    !is_permitted_reparse_tag(data.reserved0)
}

fn load_module(path: &Path) -> Result<Module, String> {
    use std::io::Read;
    let dir = path.parent().ok_or("missing XeSS directory")?;
    for p in [dir, path] {
        let m = p
            .symlink_metadata()
            .map_err(|_| "missing xess/libxess.dll")?;
        if is_unsafe_reparse_point(p, &m) {
            return Err("XeSS directory and DLL must not be redirection reparse points".into());
        }
    }
    let mut file = OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(path)
        .map_err(|_| "cannot open xess/libxess.dll")?;
    if file.metadata().map_err(|_| "missing XeSS metadata")?.len() != FILE_BYTES {
        return Err("unsupported libxess.dll size".into());
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(FILE_BYTES as usize)
        .map_err(|_| "cannot allocate XeSS verification buffer")?;
    (&mut file)
        .take(FILE_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|_| "cannot read libxess.dll")?;
    if !matches_digest(&bytes) {
        return Err("unverified libxess.dll SHA-256".into());
    }
    drop(bytes);
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: absolute pinned DLL, no search-path mutation, no unbounded directory search.
    let handle = unsafe {
        loader::LoadLibraryExW(
            wide.as_ptr(),
            null_mut(),
            loader::LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if handle.is_null() {
        return Err(format!(
            "libxess.dll or dependency load failed ({})",
            std::io::Error::last_os_error()
        ));
    }
    let module = Module(handle);
    let mut loaded = vec![0u16; 32768];
    // SAFETY: live module and writable path buffer.
    let n = unsafe { loader::GetModuleFileNameW(handle, loaded.as_mut_ptr(), loaded.len() as u32) }
        as usize;
    if n == 0 || n >= loaded.len() || loaded[..n] != wide[..wide.len() - 1] {
        return Err("unexpected XeSS module path".into());
    }
    Ok(module)
}

fn verified_version(v: Version) -> bool {
    // The SDK bundle and the SR component have separate version numbers.
    v[..3] == [2, 0, 2]
}

impl Api {
    pub fn load(path: &Path) -> Result<Self, String> {
        let module = load_module(path)?;
        macro_rules! resolve {
            ($name:literal,$ty:ty) => {{
                // SAFETY: pinned AMD64 image and NUL-terminated export name.
                let proc = unsafe { loader::GetProcAddress(module.0, $name.as_ptr().cast()) }
                    .ok_or_else(|| format!("missing XeSS export {}", $name.to_string_lossy()))?;
                // SAFETY: concrete signature checked against the matching D3D12 headers.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, $ty>(proc) }
            }};
        }
        let version_fn = resolve!(c"xessGetVersion", GetVersion);
        let api = Self {
            create: resolve!(c"xessD3D12CreateContext", Create),
            destroy: resolve!(c"xessDestroyContext", Destroy),
            bounds: resolve!(c"xessGetOptimalInputResolution", Bounds),
            init: resolve!(c"xessD3D12Init", Initialize),
            velocity: resolve!(c"xessSetVelocityScale", Velocity),
            exposure: resolve!(c"xessSetExposureMultiplier", Exposure),
            execute: resolve!(c"xessD3D12Execute", Record),
            _module: module,
        };
        let mut v = [0u16; 4];
        // SAFETY: writable version record, all required exports resolved.
        result("version", unsafe { version_fn(&mut v) })?;
        if !verified_version(v) {
            return Err(format!("unexpected XeSS SR API version {v:?}"));
        }
        Ok(api)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_documented_warnings_are_nonfatal() {
        for code in [0, 1, 2] {
            assert!(result("test", code).is_ok());
        }
        for code in [-1000, -2, -1, 3, i32::MAX] {
            assert!(result("test", code).is_err());
        }
    }
    #[test]
    fn reject_wrong_component_or_unverified_bytes() {
        assert!(verified_version([2, 0, 2, 0]));
        assert!(!verified_version([3, 0, 2, 0]));
        assert!(!verified_version([2, 0, 99, 0]));
        assert!(!matches_digest(b"placeholder"));
    }

    #[test]
    fn absolute_executable_sibling_only() {
        assert!(library_path(Path::new("//example/share/runner.exe")).is_none());
        assert!(library_path(Path::new("bin/runner.exe")).is_none());
        let root = Path::new("C:/example/bin");
        assert_eq!(
            library_path(&root.join("runner.exe")),
            Some(root.join("xess/libxess.dll"))
        );
    }

    #[test]
    fn reparse_tag_classification_permits_cloud_and_projfs_only() {
        for allowed in [
            0x9000_001A,
            0x9000_101A,
            0x9000_601A,
            0x9000_F01A,
            0x9000_001C,
        ] {
            assert!(is_permitted_reparse_tag(allowed), "{allowed:#x}");
        }
        for rejected in [
            0xA000_0003, // IO_REPARSE_TAG_MOUNT_POINT
            0xA000_000C, // IO_REPARSE_TAG_SYMLINK
            0xA000_001D, // IO_REPARSE_TAG_LX_SYMLINK
            0x8000_001B, // IO_REPARSE_TAG_APPEXECLINK
            0x9000_0000, // unknown non-cloud tag
            0x0000_0000,
        ] {
            assert!(!is_permitted_reparse_tag(rejected), "{rejected:#x}");
        }
    }
}
