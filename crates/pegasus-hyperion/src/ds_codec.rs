//! Clean-room dynamic loader and RAII COM bridge for Microsoft DirectStorage `1.4.0`
//! built-in compression codecs (`GDeflate` and `Zstd`) via `dstorage.dll`.
//!
//! # ABI Verification
//! Verified directly against Microsoft `DirectStorage 1.4.0` `dstorage.h`:
//! - `IID_IDSTORAGE_COMPRESSION_CODEC = 84ef5121-9b43-4d03-b5c1-cc34606b262d`
//! - `DSTORAGE_COMPRESSION_FORMAT_GDEFLATE = 1`
//! - `DSTORAGE_COMPRESSION_FORMAT_ZSTD = 2`
//! - `IDStorageCompressionCodec` vtable order (slots `0..=5`):
//!   `QueryInterface`, `AddRef`, `Release`, `CompressBuffer`, `DecompressBuffer`,
//!   `CompressBufferBound`.
//!
//! # Thread Safety
//! Per Microsoft DirectStorage documentation, `IDStorageCompressionCodec` instances
//! are **not** thread-safe. [`DsCodecModule`] is `Send + Sync` and spawns one
//! single-threaded [`DsCodecInstance`] (`num_threads = 1`, `Send`, `!Sync`) per
//! worker thread.

#![allow(non_snake_case)]

use std::cell::Cell;
use std::ffi::{OsStr, c_void};
use std::marker::PhantomData;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LoadLibraryExW, LoadLibraryW,
};

use crate::error::{HyperionError, Result};
use crate::format::{CompressionLevel, PgtxCodec};

/// Exact Win32 `dstorage.h` binary COM ABI for `IDStorageCompressionCodec`.
pub mod abi {
    use std::ffi::c_void;

    /// Win32 `HRESULT` return code.
    pub type HRESULT = i32;

    pub const S_OK: HRESULT = 0;

    /// `DSTORAGE_COMPRESSION_FORMAT` discriminants (`UINT8`).
    pub const DSTORAGE_COMPRESSION_FORMAT_NONE: u8 = 0;
    pub const DSTORAGE_COMPRESSION_FORMAT_GDEFLATE: u8 = 1;
    pub const DSTORAGE_COMPRESSION_FORMAT_ZSTD: u8 = 2;

    /// Binary Win32 `GUID` layout matching `REFIID`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(C)]
    pub struct Guid {
        pub data1: u32,
        pub data2: u16,
        pub data3: u16,
        pub data4: [u8; 8],
    }

    impl Guid {
        #[must_use]
        pub const fn from_parts(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
            Self {
                data1,
                data2,
                data3,
                data4,
            }
        }
    }

    /// `IDStorageCompressionCodec` IID (`84ef5121-9b43-4d03-b5c1-cc34606b262d`).
    pub const IID_IDSTORAGE_COMPRESSION_CODEC: Guid = Guid::from_parts(
        0x84EF_5121,
        0x9B43,
        0x4D03,
        [0xB5, 0xC1, 0xCC, 0x34, 0x60, 0x6B, 0x26, 0x2D],
    );

    /// Raw nano-COM object header for `IDStorageCompressionCodec`.
    #[repr(C)]
    pub struct IDStorageCompressionCodecRaw {
        pub vtbl: *const IDStorageCompressionCodecVtbl,
    }

    /// Exact vtable layout of Microsoft `IDStorageCompressionCodec` (`dstorage.h` 1.1–1.4).
    #[repr(C)]
    pub struct IDStorageCompressionCodecVtbl {
        // IUnknown (slots 0..=2)
        pub query_interface: unsafe extern "system" fn(
            this: *mut IDStorageCompressionCodecRaw,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub add_ref: unsafe extern "system" fn(this: *mut IDStorageCompressionCodecRaw) -> u32,
        pub release: unsafe extern "system" fn(this: *mut IDStorageCompressionCodecRaw) -> u32,
        // IDStorageCompressionCodec (slots 3..=5)
        pub compress_buffer: unsafe extern "system" fn(
            this: *mut IDStorageCompressionCodecRaw,
            uncompressed_data: *const c_void,
            uncompressed_size: usize,
            compression_setting: i32,
            compressed_buf: *mut c_void,
            compressed_buf_size: usize,
            compressed_size_out: *mut usize,
        ) -> HRESULT,
        pub decompress_buffer: unsafe extern "system" fn(
            this: *mut IDStorageCompressionCodecRaw,
            compressed_data: *const c_void,
            compressed_size: usize,
            uncompressed_buf: *mut c_void,
            uncompressed_buf_size: usize,
            uncompressed_size_out: *mut usize,
        ) -> HRESULT,
        pub compress_buffer_bound: unsafe extern "system" fn(
            this: *mut IDStorageCompressionCodecRaw,
            uncompressed_size: usize,
        ) -> usize,
    }

    /// Exported `DStorageCreateCompressionCodec` function signature in `dstorage.dll`.
    pub type FnDStorageCreateCompressionCodec = unsafe extern "system" fn(
        format: u8,
        num_threads: u32,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT;

    const _: () = {
        let ptr_sz = size_of::<usize>();
        assert!(size_of::<Guid>() == 16);
        assert!(size_of::<IDStorageCompressionCodecVtbl>() == 6 * ptr_sz);
        assert!(std::mem::offset_of!(IDStorageCompressionCodecVtbl, query_interface) == 0);
        assert!(std::mem::offset_of!(IDStorageCompressionCodecVtbl, add_ref) == ptr_sz);
        assert!(std::mem::offset_of!(IDStorageCompressionCodecVtbl, release) == 2 * ptr_sz);
        assert!(std::mem::offset_of!(IDStorageCompressionCodecVtbl, compress_buffer) == 3 * ptr_sz);
        assert!(
            std::mem::offset_of!(IDStorageCompressionCodecVtbl, decompress_buffer) == 4 * ptr_sz
        );
        assert!(
            std::mem::offset_of!(IDStorageCompressionCodecVtbl, compress_buffer_bound)
                == 5 * ptr_sz
        );
    };
}

use abi::{
    DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, DSTORAGE_COMPRESSION_FORMAT_ZSTD,
    FnDStorageCreateCompressionCodec, IDStorageCompressionCodecRaw,
    IID_IDSTORAGE_COMPRESSION_CODEC,
};

/// Result of probing local `dstorage.dll` compression codec availability.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DsCodecSupport {
    pub dll_present: bool,
    pub dll_path: Option<PathBuf>,
    pub gdeflate: bool,
    pub zstd: bool,
}

/// Shared dynamically loaded `dstorage.dll` module exposing `DStorageCreateCompressionCodec`.
///
/// Safe to share across worker threads via `Arc<DsCodecModule>`. Each worker thread creates
/// its own non-`Sync` [`DsCodecInstance`] via [`Self::create_codec`].
pub struct DsCodecModule {
    module: HMODULE,
    core_module: Option<HMODULE>,
    dll_path: PathBuf,
    create_codec_fn: FnDStorageCreateCompressionCodec,
}

// SAFETY: Win32 HMODULE handles and resolved function exports are process-global immutable values.
unsafe impl Send for DsCodecModule {}
unsafe impl Sync for DsCodecModule {}

impl Drop for DsCodecModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: Valid module handle returned by LoadLibraryExW / LoadLibraryW.
            unsafe {
                FreeLibrary(self.module);
            }
        }
        if let Some(core) = self.core_module
            && !core.is_null()
        {
            // SAFETY: Valid sibling `dstoragecore.dll` handle loaded alongside `dstorage.dll`.
            unsafe {
                FreeLibrary(core);
            }
        }
    }
}

impl std::fmt::Debug for DsCodecModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DsCodecModule")
            .field("dll_path", &self.dll_path)
            .finish_non_exhaustive()
    }
}

fn to_wide_nul(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

fn load_dll_handle(candidate: &Path) -> HMODULE {
    let wide = to_wide_nul(candidate.as_os_str());
    if candidate.is_absolute() {
        // Include the DLL's own directory so sibling `dstoragecore.dll` resolves cleanly.
        // SAFETY: Null-terminated UTF-16 path passed to Win32 LoadLibraryExW.
        let handle = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        };
        if !handle.is_null() {
            return handle;
        }
    }
    // SAFETY: Null-terminated UTF-16 path passed to Win32 LoadLibraryW.
    unsafe { LoadLibraryW(wide.as_ptr()) }
}

/// Returns the ordered search list for `dstorage.dll`.
#[must_use]
pub fn candidate_dstorage_dll_paths() -> Vec<PathBuf> {
    let mut paths = Vec::with_capacity(4);
    if let Some(env_path) = std::env::var_os("PEGASUS_DSTORAGE_DLL")
        && !env_path.is_empty()
    {
        paths.push(PathBuf::from(env_path));
    }
    if let Ok(bin_dir) = pegasus_core::runtime_bin_dir() {
        let runtime_dll = bin_dir.join("dstorage.dll");
        if !paths.contains(&runtime_dll) {
            paths.push(runtime_dll);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let exe_dll = dir.join("dstorage.dll");
        if !paths.contains(&exe_dll) {
            paths.push(exe_dll);
        }
    }
    paths.push(PathBuf::from("dstorage.dll"));
    paths
}

impl DsCodecModule {
    /// Loads `dstorage.dll` using the standard PegasusVI search order:
    /// `PEGASUS_DSTORAGE_DLL`, `pegasus_core::runtime_bin_dir()`, executable directory,
    /// then standard Windows DLL search path.
    pub fn load() -> Result<Arc<Self>> {
        let mut last_tried = Vec::new();
        for candidate in candidate_dstorage_dll_paths() {
            if candidate.is_absolute() && !candidate.is_file() {
                continue;
            }
            last_tried.push(candidate.display().to_string());
            if let Ok(module) = Self::load_from_path(&candidate) {
                return Ok(module);
            }
        }
        Err(HyperionError::DsCodec {
            message: format!(
                "dstorage.dll with DStorageCreateCompressionCodec not found (searched: {})",
                last_tried.join(", ")
            ),
        })
    }

    /// Loads `dstorage.dll` directly from `path` and resolves `DStorageCreateCompressionCodec`.
    pub fn load_from_path(path: &Path) -> Result<Arc<Self>> {
        // Pre-load sibling `dstoragecore.dll` if present beside `dstorage.dll`, because
        // `dstorage.dll` dynamically looks up `dstoragecore.dll` inside `DStorageCreateCompressionCodec`.
        let core_module = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|dir| dir.join("dstoragecore.dll"))
            .filter(|p| p.is_file())
            .map(|p| load_dll_handle(&p))
            .filter(|h| !h.is_null());

        let handle = load_dll_handle(path);
        if handle.is_null() {
            if let Some(core) = core_module {
                // SAFETY: Release pre-loaded sibling handle on failure.
                unsafe {
                    FreeLibrary(core);
                }
            }
            return Err(HyperionError::DsCodec {
                message: format!("LoadLibrary failed for {}", path.display()),
            });
        }
        // SAFETY: Valid HMODULE and NUL-terminated ASCII export name.
        let sym = unsafe {
            GetProcAddress(
                handle,
                c"DStorageCreateCompressionCodec".as_ptr().cast::<u8>(),
            )
        };
        let Some(func) = sym else {
            // SAFETY: Free module we just loaded on missing export.
            unsafe {
                FreeLibrary(handle);
                if let Some(core) = core_module {
                    FreeLibrary(core);
                }
            }
            return Err(HyperionError::DsCodec {
                message: format!(
                    "DStorageCreateCompressionCodec export missing in {}",
                    path.display()
                ),
            });
        };
        // SAFETY: Exported Win32 ABI matches `FnDStorageCreateCompressionCodec`.
        let create_codec_fn: FnDStorageCreateCompressionCodec =
            unsafe { std::mem::transmute(func) };
        Ok(Arc::new(Self {
            module: handle,
            core_module,
            dll_path: path.to_path_buf(),
            create_codec_fn,
        }))
    }

    /// Path that successfully loaded `dstorage.dll`.
    #[must_use]
    pub fn dll_path(&self) -> &Path {
        &self.dll_path
    }

    /// Creates a thread-private `IDStorageCompressionCodec` instance for `codec`.
    ///
    /// Pass `num_threads = 1` when calling from parallel baker worker threads so each thread
    /// owns an isolated codec without oversubscribing CPU cores.
    pub fn create_codec(
        self: &Arc<Self>,
        codec: PgtxCodec,
        num_threads: u32,
    ) -> Result<DsCodecInstance> {
        let format = match codec {
            PgtxCodec::GDeflate => DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
            PgtxCodec::Zstd => DSTORAGE_COMPRESSION_FORMAT_ZSTD,
            other => {
                return Err(HyperionError::DsCodec {
                    message: format!(
                        "codec '{}' is not a DirectStorage compression format",
                        other.as_str()
                    ),
                });
            }
        };
        let mut raw_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Valid function pointer, valid IID pointer, valid out-pointer.
        let hr = unsafe {
            (self.create_codec_fn)(
                format,
                num_threads,
                &IID_IDSTORAGE_COMPRESSION_CODEC,
                &mut raw_ptr,
            )
        };
        if hr < 0 || raw_ptr.is_null() {
            return Err(HyperionError::DsCodec {
                message: format!(
                    "DStorageCreateCompressionCodec(format={format}, threads={num_threads}) failed with HRESULT 0x{:08X}",
                    hr as u32
                ),
            });
        }
        Ok(DsCodecInstance {
            raw: raw_ptr.cast::<IDStorageCompressionCodecRaw>(),
            _module: Some(Arc::clone(self)),
            _not_sync: PhantomData,
        })
    }
}

/// Thread-private RAII wrapper over a Microsoft `IDStorageCompressionCodec` COM object.
///
/// Intentionally `Send` (can be moved to a worker thread) and `!Sync` (enforcing Microsoft's
/// non-thread-safe requirement at compile time).
pub struct DsCodecInstance {
    raw: *mut IDStorageCompressionCodecRaw,
    _module: Option<Arc<DsCodecModule>>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: A single `IDStorageCompressionCodec` may be transferred exclusively between threads,
// provided it is never used concurrently (enforced by `!Sync`).
unsafe impl Send for DsCodecInstance {}

impl Drop for DsCodecInstance {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Valid COM pointer with an owned reference released exactly once.
            unsafe {
                let vtbl = (*self.raw).vtbl;
                ((*vtbl).release)(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

impl DsCodecInstance {
    /// Wraps an already-acquired `IDStorageCompressionCodec` pointer, taking ownership of one
    /// COM reference. Intended for FFI integration and mock-COM unit tests.
    ///
    /// # Safety
    /// `raw` must be a non-null, valid COM object implementing `IDStorageCompressionCodecVtbl`
    /// with at least one owned reference that will be released on `Drop`.
    #[must_use]
    pub unsafe fn from_raw(
        raw: *mut IDStorageCompressionCodecRaw,
        module: Option<Arc<DsCodecModule>>,
    ) -> Self {
        Self {
            raw,
            _module: module,
            _not_sync: PhantomData,
        }
    }

    /// Queries the upper-bound compressed byte length for an input of `uncompressed_size` bytes.
    #[must_use]
    pub fn compress_bound(&mut self, uncompressed_size: usize) -> usize {
        // SAFETY: `self.raw` is a live COM instance and `&mut self` guarantees exclusive access.
        unsafe {
            let vtbl = (*self.raw).vtbl;
            ((*vtbl).compress_buffer_bound)(self.raw, uncompressed_size)
        }
    }

    /// Compresses `plain` using the codec's configured DirectStorage format and `level`.
    pub fn compress(&mut self, plain: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
        let bound = self.compress_bound(plain.len()).max(64);
        let mut out = vec![0u8; bound];
        let mut actual_size: usize = 0;
        // SAFETY: Exclusive access to `self.raw`, valid input/output slices and out-size pointer.
        let hr = unsafe {
            let vtbl = (*self.raw).vtbl;
            ((*vtbl).compress_buffer)(
                self.raw,
                plain.as_ptr().cast::<c_void>(),
                plain.len(),
                level as i32,
                out.as_mut_ptr().cast::<c_void>(),
                out.len(),
                &mut actual_size,
            )
        };
        if hr < 0 {
            return Err(HyperionError::DsCodec {
                message: format!(
                    "IDStorageCompressionCodec::CompressBuffer failed with HRESULT 0x{:08X}",
                    hr as u32
                ),
            });
        }
        if actual_size > out.len() {
            return Err(HyperionError::DsCodec {
                message: format!(
                    "CompressBuffer reported {actual_size} B exceeding buffer capacity {} B",
                    out.len()
                ),
            });
        }
        out.truncate(actual_size);
        Ok(out)
    }

    /// Decompresses `compressed` into an exact `expected_len` output buffer.
    pub fn decompress_exact(&mut self, compressed: &[u8], expected_len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; expected_len];
        let mut actual_size: usize = 0;
        // SAFETY: Exclusive access to `self.raw`, valid input/output slices and out-size pointer.
        let hr = unsafe {
            let vtbl = (*self.raw).vtbl;
            ((*vtbl).decompress_buffer)(
                self.raw,
                compressed.as_ptr().cast::<c_void>(),
                compressed.len(),
                out.as_mut_ptr().cast::<c_void>(),
                out.len(),
                &mut actual_size,
            )
        };
        if hr < 0 {
            return Err(HyperionError::DsCodec {
                message: format!(
                    "IDStorageCompressionCodec::DecompressBuffer failed with HRESULT 0x{:08X}",
                    hr as u32
                ),
            });
        }
        if actual_size != expected_len {
            return Err(HyperionError::DsCodec {
                message: format!(
                    "DecompressBuffer length mismatch: expected {expected_len} B, got {actual_size} B"
                ),
            });
        }
        Ok(out)
    }
}

/// Probes whether `dstorage.dll` is loadable and whether `GDeflate` and `Zstd` codecs instantiate.
#[must_use]
pub fn probe_ds_codec_support() -> DsCodecSupport {
    let Ok(module) = DsCodecModule::load() else {
        return DsCodecSupport::default();
    };
    let gdeflate = module.create_codec(PgtxCodec::GDeflate, 1).is_ok();
    let zstd = module.create_codec(PgtxCodec::Zstd, 1).is_ok();
    DsCodecSupport {
        dll_present: true,
        dll_path: Some(module.dll_path().to_path_buf()),
        gdeflate,
        zstd,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::abi::*;
    use super::*;

    #[repr(C)]
    struct MockCodec {
        raw: IDStorageCompressionCodecRaw,
        refs: AtomicU32,
        last_level: i32,
    }

    unsafe extern "system" fn mock_qi(
        _this: *mut IDStorageCompressionCodecRaw,
        _riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if !ppv.is_null() {
            unsafe {
                *ppv = ptr::null_mut();
            }
        }
        -0x7FFF_BFFE // E_NOINTERFACE
    }

    unsafe extern "system" fn mock_add_ref(this: *mut IDStorageCompressionCodecRaw) -> u32 {
        let obj = unsafe { &*this.cast::<MockCodec>() };
        obj.refs.fetch_add(1, Ordering::AcqRel) + 1
    }

    unsafe extern "system" fn mock_release(this: *mut IDStorageCompressionCodecRaw) -> u32 {
        let obj = unsafe { &*this.cast::<MockCodec>() };
        obj.refs.fetch_sub(1, Ordering::AcqRel) - 1
    }

    unsafe extern "system" fn mock_compress_bound(
        _this: *mut IDStorageCompressionCodecRaw,
        uncompressed_size: usize,
    ) -> usize {
        uncompressed_size + 8
    }

    unsafe extern "system" fn mock_compress(
        this: *mut IDStorageCompressionCodecRaw,
        uncompressed_data: *const c_void,
        uncompressed_size: usize,
        compression_setting: i32,
        compressed_buf: *mut c_void,
        compressed_buf_size: usize,
        compressed_size_out: *mut usize,
    ) -> HRESULT {
        let obj = unsafe { &mut *this.cast::<MockCodec>() };
        obj.last_level = compression_setting;
        let needed = uncompressed_size + 4;
        if compressed_buf_size < needed {
            return -0x7FF8_FF86; // E_BOUNDS
        }
        let src = unsafe {
            std::slice::from_raw_parts(uncompressed_data.cast::<u8>(), uncompressed_size)
        };
        let dst = unsafe { std::slice::from_raw_parts_mut(compressed_buf.cast::<u8>(), needed) };
        dst[0..4].copy_from_slice(&0xD514_0001u32.to_le_bytes());
        for (o, &b) in dst[4..].iter_mut().zip(src.iter()) {
            *o = b ^ 0x5A;
        }
        unsafe {
            *compressed_size_out = needed;
        }
        S_OK
    }

    unsafe extern "system" fn mock_decompress(
        _this: *mut IDStorageCompressionCodecRaw,
        compressed_data: *const c_void,
        compressed_size: usize,
        uncompressed_buf: *mut c_void,
        uncompressed_buf_size: usize,
        uncompressed_size_out: *mut usize,
    ) -> HRESULT {
        if compressed_size < 4 {
            return -0x7FF8_FFA9; // E_INVALIDARG
        }
        let src =
            unsafe { std::slice::from_raw_parts(compressed_data.cast::<u8>(), compressed_size) };
        if src[0..4] != 0xD514_0001u32.to_le_bytes() {
            return -0x7FF8_FFA9;
        }
        let plain_len = compressed_size - 4;
        if uncompressed_buf_size < plain_len {
            return -0x7FF8_FF86;
        }
        let dst =
            unsafe { std::slice::from_raw_parts_mut(uncompressed_buf.cast::<u8>(), plain_len) };
        for (o, &b) in dst.iter_mut().zip(src[4..].iter()) {
            *o = b ^ 0x5A;
        }
        unsafe {
            *uncompressed_size_out = plain_len;
        }
        S_OK
    }

    static MOCK_VTBL: IDStorageCompressionCodecVtbl = IDStorageCompressionCodecVtbl {
        query_interface: mock_qi,
        add_ref: mock_add_ref,
        release: mock_release,
        compress_buffer: mock_compress,
        decompress_buffer: mock_decompress,
        compress_buffer_bound: mock_compress_bound,
    };

    #[test]
    fn mock_com_codec_roundtrip_and_refcount_release() {
        let mut mock = Box::new(MockCodec {
            raw: IDStorageCompressionCodecRaw { vtbl: &MOCK_VTBL },
            refs: AtomicU32::new(1),
            last_level: 99,
        });
        let raw_ptr = ptr::addr_of_mut!(mock.raw);
        let payload: Vec<u8> = (0..1024).map(|i| ((i * 19) ^ (i >> 2)) as u8).collect();
        {
            let mut codec = unsafe { DsCodecInstance::from_raw(raw_ptr, None) };
            assert_eq!(codec.compress_bound(payload.len()), payload.len() + 8);
            let compressed = codec
                .compress(&payload, CompressionLevel::BestRatio)
                .expect("mock compress");
            assert_eq!(compressed.len(), payload.len() + 4);
            let restored = codec
                .decompress_exact(&compressed, payload.len())
                .expect("mock decompress");
            assert_eq!(restored, payload);
        }
        assert_eq!(mock.refs.load(Ordering::Acquire), 0);
        assert_eq!(mock.last_level, CompressionLevel::BestRatio as i32);
    }

    #[test]
    fn vtable_and_guid_constants_match_directstorage_1_4() {
        assert_eq!(IID_IDSTORAGE_COMPRESSION_CODEC.data1, 0x84EF_5121);
        assert_eq!(IID_IDSTORAGE_COMPRESSION_CODEC.data2, 0x9B43);
        assert_eq!(IID_IDSTORAGE_COMPRESSION_CODEC.data3, 0x4D03);
        assert_eq!(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, 1);
        assert_eq!(DSTORAGE_COMPRESSION_FORMAT_ZSTD, 2);
    }

    #[test]
    fn live_dstorage_dll_gdeflate_and_zstd_roundtrip_when_env_configured() {
        let Some(dll) = std::env::var_os("PEGASUS_DSTORAGE_DLL") else {
            return;
        };
        let path = PathBuf::from(dll);
        if !path.is_file() {
            return;
        }
        let support = probe_ds_codec_support();
        assert!(
            support.dll_present,
            "dstorage.dll should load via PEGASUS_DSTORAGE_DLL"
        );
        assert!(support.gdeflate, "DS 1.4.0 must expose GDeflate codec");
        assert!(support.zstd, "DS 1.4.0 must expose Zstd codec");

        let module = DsCodecModule::load_from_path(&path).expect("load dstorage.dll");
        let plain: Vec<u8> = (0..65536usize)
            .map(|i| ((i / 16).wrapping_mul(17) ^ (i & 0xF)) as u8)
            .collect();

        for codec in [PgtxCodec::GDeflate, PgtxCodec::Zstd] {
            let mut inst = module.create_codec(codec, 1).expect("create live DS codec");
            let compressed = inst
                .compress(&plain, CompressionLevel::Default)
                .expect("live DS compress");
            assert!(
                compressed.len() < plain.len(),
                "{} should shrink structured payload ({} >= {})",
                codec.as_str(),
                compressed.len(),
                plain.len()
            );
            let restored = inst
                .decompress_exact(&compressed, plain.len())
                .expect("live DS decompress");
            assert_eq!(restored, plain, "{} roundtrip mismatch", codec.as_str());
        }
    }
}
