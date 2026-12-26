//! Private Win64 interface for the verified XeSS-FG 1.3.1 and XeLL 1.3.2 pair.
//! The SDK bundle version (3.0.2) is not either component's API version.

use std::ffi::{CStr, c_void};
use std::fs::OpenOptions;
use std::io::Read;
use std::mem::{align_of, offset_of, size_of, size_of_val};
use std::os::windows::{
    ffi::OsStrExt,
    fs::{MetadataExt, OpenOptionsExt},
};
use std::path::Path;
use std::ptr::{null, null_mut};
use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FULLSCREEN_DESC};
use windows::core::GUID;
use windows_sys::Win32::{
    Foundation::{FreeLibrary, HMODULE},
    System::LibraryLoader as loader,
};

pub(super) type Ptr = *mut c_void;
type Version = [u16; 4];

#[repr(C)]
#[derive(Default)]
pub(super) struct Init {
    pub app_swap: Ptr,
    pub flags: u32,
    pub max_extra: u32,
    pub creation_node: u32,
    pub visible_node: u32,
    pub buffer_heap: Ptr,
    pub buffer_offset: u64,
    pub texture_heap: Ptr,
    pub texture_offset: u64,
    pub library: Ptr,
    pub ui_mode: i32,
}
#[repr(C)]
#[derive(Default)]
pub(super) struct Properties {
    descriptors: u32,
    buffers: u64,
    textures: u64,
    constants: u64,
    pub max_extra: u32,
}
#[repr(C)]
pub(super) struct Resource {
    pub kind: i32,
    pub validity: i32,
    pub base: [u32; 2],
    pub size: [u32; 2],
    pub texture: Ptr,
    pub state: i32,
}
#[repr(C)]
pub(super) struct Constants {
    pub view: [[f32; 4]; 4],
    pub projection: [[f32; 4]; 4],
    pub jitter: [f32; 2],
    pub scale: [f32; 2],
    pub reset: u32,
    pub frame_ms: f32,
}
#[repr(C)]
#[derive(Default)]
pub(super) struct Status {
    pub frames: u32,
    pub result: i32,
    pub enabled: u32,
}
#[repr(C)]
#[derive(Default, PartialEq)]
pub(super) struct SleepMode {
    pub interval_us: u32,
    // MSVC packs low latency, boost (unsupported) and 30 reserved bits in one word.
    pub flags: u32,
}

// Independent offsets from pack(8) MSVC x64 records. Check at compile time before any call.
macro_rules! layout {
    ($ty:ty, $size:expr, $align:expr $(, $field:ident=$at:expr)*) => {
        const _: () = {
            assert!(size_of::<$ty>()==$size && align_of::<$ty>()==$align);
            $(assert!(offset_of!($ty,$field)==$at);)*
        };
    };
}
layout!(Ptr, 8, 8);
layout!(Version, 8, 2);
layout!([u32; 2], 8, 4);
layout!(
    Init,
    72,
    8,
    app_swap = 0,
    flags = 8,
    max_extra = 12,
    creation_node = 16,
    visible_node = 20,
    buffer_heap = 24,
    buffer_offset = 32,
    texture_heap = 40,
    texture_offset = 48,
    library = 56,
    ui_mode = 64
);
layout!(
    Properties,
    40,
    8,
    descriptors = 0,
    buffers = 8,
    textures = 16,
    constants = 24,
    max_extra = 32
);
layout!(
    Resource,
    40,
    8,
    kind = 0,
    validity = 4,
    base = 8,
    size = 16,
    texture = 24,
    state = 32
);
layout!(
    Constants,
    152,
    4,
    view = 0,
    projection = 64,
    jitter = 128,
    scale = 136,
    reset = 144,
    frame_ms = 148
);
layout!(Status, 12, 4, frames = 0, result = 4, enabled = 8);
layout!(SleepMode, 8, 4, interval_us = 0, flags = 4);

type GetVersion = unsafe extern "C" fn(*mut Version) -> i32;
type Create = unsafe extern "C" fn(Ptr, *mut Ptr) -> i32;
type Destroy = unsafe extern "C" fn(Ptr) -> i32;
type Set = unsafe extern "C" fn(Ptr, u32) -> i32;
pub(super) struct Api {
    pub create: Create,
    pub destroy: Destroy,
    pub properties: unsafe extern "C" fn(Ptr, *mut Properties) -> i32,
    pub latency: unsafe extern "C" fn(Ptr, Ptr) -> i32,
    pub init: unsafe extern "C" fn(
        Ptr,
        Ptr,
        *const DXGI_SWAP_CHAIN_DESC1,
        *const DXGI_SWAP_CHAIN_FULLSCREEN_DESC,
        Ptr,
        Ptr,
        *const Init,
    ) -> i32,
    pub params: unsafe extern "C" fn(Ptr, *mut Init) -> i32,
    pub proxy: unsafe extern "C" fn(Ptr, *const GUID, *mut Ptr) -> i32,
    pub enable: Set,
    pub count: Set,
    pub tag: unsafe extern "C" fn(Ptr, Ptr, u32, *const Resource) -> i32,
    pub constants: unsafe extern "C" fn(Ptr, u32, *const Constants) -> i32,
    pub present_id: Set,
    pub status: unsafe extern "C" fn(Ptr, *mut Status) -> i32,
    pub ll_create: Create,
    pub ll_destroy: Destroy,
    pub ll_set: unsafe extern "C" fn(Ptr, *const SleepMode) -> i32,
    pub ll_get: unsafe extern "C" fn(Ptr, *mut SleepMode) -> i32,
    pub sleep: Set,
    pub marker: unsafe extern "C" fn(Ptr, u32, i32) -> i32,
    _fg: Module,
    _ll: Module,
}

struct Module(HMODULE);
// SAFETY: an owned LoadLibrary reference can be shared and released from any thread.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: one successful load, after the last user of this table.
        if !self.0.is_null() {
            unsafe {
                FreeLibrary(self.0);
            }
        }
    }
}

// Use Windows CNG to pin the two signed release files before LoadLibrary can run DllMain.
#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(
        out: *mut Ptr,
        id: *const u16,
        provider: *const u16,
        flags: u32,
    ) -> i32;
    fn BCryptHash(
        alg: Ptr,
        key: *const u8,
        key_len: u32,
        input: *const u8,
        len: u32,
        out: *mut u8,
        n: u32,
    ) -> i32;
    fn BCryptCloseAlgorithmProvider(alg: Ptr, flags: u32) -> i32;
}

fn sha256(bytes: &[u8]) -> Result<String, String> {
    let mut alg = null_mut();
    let mut digest = [0u8; 32];
    let name: Vec<_> = "SHA256\0".encode_utf16().collect();
    // SAFETY: bounded file length, NUL-terminated algorithm, no secret, fixed output.
    unsafe {
        if BCryptOpenAlgorithmProvider(&mut alg, name.as_ptr(), null(), 0) < 0 {
            return Err("SHA256 unavailable".into());
        }
        let rc = BCryptHash(
            alg,
            null(),
            0,
            bytes.as_ptr(),
            bytes.len() as u32,
            digest.as_mut_ptr(),
            32,
        );
        BCryptCloseAlgorithmProvider(alg, 0);
        if rc < 0 {
            return Err("SHA256 failed".into());
        }
    }
    Ok(digest.iter().map(|b| format!("{b:02X}")).collect())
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
    assert!(size_of::<Win32FindDataW>() == 592);
    assert!(offset_of!(Win32FindDataW, reserved0) == 36);
};

const FILE_ATTR_REPARSE_POINT: u32 = 0x0400;
const IO_REPARSE_TAG_CLOUD: u32 = 0x9000_001A;
const IO_REPARSE_TAG_CLOUD_MASK: u32 = 0x0000_F000;
const IO_REPARSE_TAG_PROJFS: u32 = 0x9000_001C;

/// Permits non-redirecting Windows cloud/projection placeholders (`IO_REPARSE_TAG_CLOUD*`
/// and `IO_REPARSE_TAG_PROJFS`) while rejecting symlinks, junctions/mount points, and unknown tags.
fn is_permitted_reparse_tag(tag: u32) -> bool {
    (tag & !IO_REPARSE_TAG_CLOUD_MASK) == IO_REPARSE_TAG_CLOUD || tag == IO_REPARSE_TAG_PROJFS
}

fn is_unsafe_reparse_point(path: &Path, meta: &std::fs::Metadata) -> bool {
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

impl Module {
    fn load(dir: &Path, name: &str, size: u64, hash: &str) -> Result<Self, String> {
        let path = dir.join(name);
        let safe_entry = |p: &Path| {
            p.symlink_metadata()
                .is_ok_and(|m| !is_unsafe_reparse_point(p, &m))
        };
        if !path.is_absolute() || !safe_entry(dir) || !safe_entry(&path) {
            return Err(format!("missing or redirected xess/{name}"));
        }
        // Share only reads through verification and load.
        let file = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&path)
            .map_err(|e| format!("{name}: {e}"))?;
        let mut bytes = Vec::new();
        (&file)
            .take(size + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 != size || sha256(&bytes)? != hash {
            return Err(format!(
                "{name} does not match the verified SDK 3.0.2 release"
            ));
        }
        let mut wide: Vec<_> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        // SAFETY: validated absolute UTF-16 path, restricted dependency search.
        let raw = unsafe {
            loader::LoadLibraryExW(
                wide.as_ptr(),
                null_mut(),
                loader::LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if raw.is_null() {
            return Err(format!("{name}: {}", std::io::Error::last_os_error()));
        }
        let module = Self(raw);
        let mut loaded = vec![0u16; 32768];
        // SAFETY: owned module, writable bounded buffer.
        let len =
            unsafe { loader::GetModuleFileNameW(raw, loaded.as_mut_ptr(), loaded.len() as u32) }
                as usize;
        if len == 0 || len >= loaded.len() || loaded[..len] != wide[..wide.len() - 1] {
            return Err(format!("{name}: unexpected module path"));
        }
        Ok(module)
    }

    unsafe fn symbol<F: Copy>(&self, name: &CStr) -> Result<F, String> {
        // SAFETY: caller matches each C export to its header and pins the DLL for F's lifetime.
        let addr = unsafe { loader::GetProcAddress(self.0, name.as_ptr().cast()) }
            .ok_or_else(|| format!("missing {}", name.to_string_lossy()))?;
        assert_eq!(size_of::<F>(), size_of_val(&addr));
        Ok(unsafe { std::mem::transmute_copy(&addr) })
    }
}

fn verify_version(label: &str, read: GetVersion, expected: [u16; 3]) -> Result<(), String> {
    let mut version = [0; 4];
    // SAFETY: pack-compatible output and a live export.
    let rc = unsafe { read(&mut version) };
    if rc != 0 || version[..3] != expected {
        return Err(format!("{label} version check failed ({rc}, {version:?})"));
    }
    Ok(())
}

impl Api {
    // A failed native destroy leaves opaque users in the process. Keep the two
    // loader references alive rather than unmapping code under those users.
    pub fn pin_modules(&mut self) {
        self._fg.0 = null_mut();
        self._ll.0 = null_mut();
    }
    pub fn load() -> Result<Self, String> {
        let exe = pegasus_core::runtime_exe_path().map_err(|e| e.to_string())?;
        let dir = exe.parent().ok_or("runner directory missing")?.join("xess");
        let ll = Module::load(
            &dir,
            "libxell.dll",
            415368,
            "D2030DCD694FDA8F2EC7E044B13E6DB8F0B56D4BA9113A5EFAD334E3F3DED8C7",
        )?;
        let fg = Module::load(
            &dir,
            "libxess_fg.dll",
            22957432,
            "EC5E0C65E075570C6EDE72618BB666D0BE0C2E10B2EA9762C0FE8CB8E375AB27",
        )?;
        // SAFETY: function types match the respective 1.3 C headers, handles owned by Api.
        unsafe {
            verify_version("XeLL", ll.symbol(c"xellGetVersion")?, [1, 3, 2])?;
            verify_version("XeSS-FG", fg.symbol(c"xefgSwapChainGetVersion")?, [1, 3, 1])?;
            Ok(Self {
                create: fg.symbol(c"xefgSwapChainD3D12CreateContext")?,
                destroy: fg.symbol(c"xefgSwapChainDestroy")?,
                properties: fg.symbol(c"xefgSwapChainGetProperties")?,
                latency: fg.symbol(c"xefgSwapChainSetLatencyReduction")?,
                init: fg.symbol(c"xefgSwapChainD3D12InitFromSwapChainDesc")?,
                params: fg.symbol(c"xefgSwapChainD3D12GetInitializationParameters")?,
                proxy: fg.symbol(c"xefgSwapChainD3D12GetSwapChainPtr")?,
                enable: fg.symbol(c"xefgSwapChainSetEnabled")?,
                count: fg.symbol(c"xefgSwapChainSetNumInterpolatedFrames")?,
                tag: fg.symbol(c"xefgSwapChainD3D12TagFrameResource")?,
                constants: fg.symbol(c"xefgSwapChainTagFrameConstants")?,
                present_id: fg.symbol(c"xefgSwapChainSetPresentId")?,
                status: fg.symbol(c"xefgSwapChainGetLastPresentStatus")?,
                ll_create: ll.symbol(c"xellD3D12CreateContext")?,
                ll_destroy: ll.symbol(c"xellDestroyContext")?,
                ll_set: ll.symbol(c"xellSetSleepMode")?,
                ll_get: ll.symbol(c"xellGetSleepMode")?,
                sleep: ll.symbol(c"xellSleep")?,
                marker: ll.symbol(c"xellAddMarkerData")?,
                _fg: fg,
                _ll: ll,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_permitted_reparse_tag;

    #[test]
    fn xess_fg_reparse_tag_filter_matches_xess_sr_policy() {
        for allowed in [0x9000_001A, 0x9000_101A, 0x9000_F01A, 0x9000_001C] {
            assert!(is_permitted_reparse_tag(allowed), "{allowed:#x}");
        }
        for rejected in [0xA000_0003, 0xA000_000C, 0xA000_001D, 0x8000_001B, 0] {
            assert!(!is_permitted_reparse_tag(rejected), "{rejected:#x}");
        }
    }
}
