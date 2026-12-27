//! Clean-room Windows PC `DirectStorage` (`dstorage.dll`) GPU streaming engine
//! and async Win32 overlapped-I/O + ReBAR `GPU_UPLOAD` fallback for `.pgtx` packs.
//!
//! # Zero-Bake Instant Play Invariant
//! When `packs/` is absent or contains zero valid `.pgtx` packs, [`HyperionStreamEngine`]
//! initializes in [`HyperionBackendKind::Disabled`] with zero file handles, zero COM
//! allocations, and zero runtime overhead so stock PegasusVI streaming runs untouched.
//!
//! # Dynamic `dstorage.dll` Loading (Zero SDK Build Dependency)
//! Loads `dstorage.dll` dynamically at runtime via `LoadLibraryW` + `GetProcAddress`
//! (`DStorageGetFactory`), binds minimal verified COM vtables (`IDStorageFactory`,
//! `IDStorageFile`, `IDStorageQueue1`, optional `IDStorageQueue2`, `IDStorageStatusArray`),
//! configures a `32 MiB` staging buffer, queries GPU GDeflate support, and submits
//! batched NVMe→VRAM texture region / multi-subresource / buffer transfers signaled via
//! host `ID3D12Fence`.
//!
//! # Automatic Fallback When `dstorage.dll` Is Absent
//! If `dstorage.dll` is not installed on the user's PC, Hyperion transparently activates
//! [`HyperionBackendKind::OverlappedRebarFallback`]: Win32 `FILE_FLAG_OVERLAPPED` async
//! reads directly from 64-byte-aligned `.pgtx` packs into ReBAR `GPU_UPLOAD` BAR memory
//! (strictly write-only + `_mm_sfence`) or standard `UPLOAD` staging, still eliminating
//! 100% of CPU Xbox BCPack decompression and GFX10.3 detiling.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{CStr, OsStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use pegasus_hyperion::{PackStore, PgtxCodec, PgtxEntry, PgtxKey, PgtxPack};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence, ID3D12Resource};
use windows::core::Interface;
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, FALSE, FreeLibrary, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS,
    FILE_GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, ReadFile,
};
use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent};

use crate::bar_memory;

/// Exact Windows PC DirectStorage (`dstorage.h`) binary COM ABI definitions.
pub mod abi {
    use std::ffi::{c_char, c_void};
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION;

    /// Win32 `HRESULT` return code.
    pub type HRESULT = i32;

    pub const S_OK: HRESULT = 0;
    pub const E_PENDING: HRESULT = -0x7FFF_FFF6; // 0x8000_000A
    pub const E_NOINTERFACE: HRESULT = -0x7FFF_BFFE; // 0x8000_4002
    pub const E_INVALIDARG: HRESULT = -0x7FF8_FFA9; // 0x8007_0057

    /// Standard 32 MiB DirectStorage staging buffer size (`DSTORAGE_STAGING_BUFFER_SIZE_32MB`).
    pub const DSTORAGE_STAGING_BUFFER_SIZE_32MB: u32 = 32 * 1024 * 1024;
    /// Minimum DirectStorage queue capacity (`DSTORAGE_MIN_QUEUE_CAPACITY = 0x80`).
    pub const DSTORAGE_MIN_QUEUE_CAPACITY: u16 = 0x80;
    /// Maximum DirectStorage queue capacity (`DSTORAGE_MAX_QUEUE_CAPACITY = 0x2000`).
    pub const DSTORAGE_MAX_QUEUE_CAPACITY: u16 = 0x2000;

    /// `DSTORAGE_REQUEST_SOURCE_TYPE` (`UINT64`).
    pub const DSTORAGE_REQUEST_SOURCE_FILE: u64 = 0;
    pub const DSTORAGE_REQUEST_SOURCE_MEMORY: u64 = 1;

    /// `DSTORAGE_REQUEST_DESTINATION_TYPE` (`UINT64`).
    pub const DSTORAGE_REQUEST_DESTINATION_MEMORY: u64 = 0;
    pub const DSTORAGE_REQUEST_DESTINATION_BUFFER: u64 = 1;
    pub const DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION: u64 = 2;
    pub const DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES: u64 = 3;
    pub const DSTORAGE_REQUEST_DESTINATION_TILES: u64 = 4;

    /// `DSTORAGE_PRIORITY` (`INT8`).
    pub const DSTORAGE_PRIORITY_LOW: i8 = -1;
    pub const DSTORAGE_PRIORITY_NORMAL: i8 = 0;
    pub const DSTORAGE_PRIORITY_HIGH: i8 = 1;
    pub const DSTORAGE_PRIORITY_REALTIME: i8 = 2;

    /// `DSTORAGE_COMPRESSION_FORMAT` (`UINT8`).
    pub const DSTORAGE_COMPRESSION_FORMAT_NONE: u8 = 0;
    pub const DSTORAGE_COMPRESSION_FORMAT_GDEFLATE: u8 = 1;
    pub const DSTORAGE_COMPRESSION_FORMAT_ZSTD: u8 = 2;

    /// `DSTORAGE_COMPRESSION_SUPPORT` bitflags (`UINT32`).
    pub const DSTORAGE_COMPRESSION_SUPPORT_NONE: u32 = 0x00;
    pub const DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED: u32 = 0x01;
    pub const DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK: u32 = 0x02;
    pub const DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK: u32 = 0x04;
    pub const DSTORAGE_COMPRESSION_SUPPORT_USES_COMPUTE_QUEUE: u32 = 0x08;
    pub const DSTORAGE_COMPRESSION_SUPPORT_USES_COPY_QUEUE: u32 = 0x10;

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
        pub const fn from_parts(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
            Self {
                data1,
                data2,
                data3,
                data4,
            }
        }
    }

    /// `IDStorageFactory` IID (`6924ea0c-c3cd-4826-b10a-f64f4ed927c1`).
    pub const IID_IDSTORAGE_FACTORY: Guid = Guid::from_parts(
        0x6924_EA0C,
        0xC3CD,
        0x4826,
        [0xB1, 0x0A, 0xF6, 0x4F, 0x4E, 0xD9, 0x27, 0xC1],
    );
    /// `IDStorageFile` IID (`5de95e7b-955a-4868-a73c-243b29f4b8da`).
    pub const IID_IDSTORAGE_FILE: Guid = Guid::from_parts(
        0x5DE9_5E7B,
        0x955A,
        0x4868,
        [0xA7, 0x3C, 0x24, 0x3B, 0x29, 0xF4, 0xB8, 0xDA],
    );
    /// `IDStorageQueue` IID (`cfdbd83f-9e06-4fda-8ea5-69042137f49b`).
    pub const IID_IDSTORAGE_QUEUE: Guid = Guid::from_parts(
        0xCFDB_D83F,
        0x9E06,
        0x4FDA,
        [0x8E, 0xA5, 0x69, 0x04, 0x21, 0x37, 0xF4, 0x9B],
    );
    /// `IDStorageQueue1` IID (`dd2f482c-5eff-41e8-9c9e-d2374b278128`).
    pub const IID_IDSTORAGE_QUEUE1: Guid = Guid::from_parts(
        0xDD2F_482C,
        0x5EFF,
        0x41E8,
        [0x9C, 0x9E, 0xD2, 0x37, 0x4B, 0x27, 0x81, 0x28],
    );
    /// `IDStorageQueue2` IID (`b1c9d643-3a49-44a2-b46f-653649470d18`).
    pub const IID_IDSTORAGE_QUEUE2: Guid = Guid::from_parts(
        0xB1C9_D643,
        0x3A49,
        0x44A2,
        [0xB4, 0x6F, 0x65, 0x36, 0x49, 0x47, 0x0D, 0x18],
    );
    /// `IDStorageStatusArray` IID (`82397587-7cd5-453b-a02e-31379bd64656`).
    pub const IID_IDSTORAGE_STATUS_ARRAY: Guid = Guid::from_parts(
        0x8239_7587,
        0x7CD5,
        0x453B,
        [0xA0, 0x2E, 0x31, 0x37, 0x9B, 0xD6, 0x46, 0x56],
    );

    /// `DSTORAGE_QUEUE_DESC` binary layout (`32` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageQueueDesc {
        pub source_type: u64,
        pub capacity: u16,
        pub priority: i8,
        pub name: *const c_char,
        pub device: *mut c_void,
    }

    /// `DSTORAGE_QUEUE_INFO` binary layout (`40` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageQueueInfo {
        pub desc: DStorageQueueDesc,
        pub empty_slot_count: u16,
        pub request_count_until_auto_submit: u16,
    }

    /// `DSTORAGE_REQUEST_OPTIONS` binary layout (`16` bytes on x64 Windows).
    ///
    /// Matches MSVC bitfield layout:
    /// - Byte 0: `CompressionFormat : 8`
    /// - Bytes 1..8: `Reserved1[7]` (zero)
    /// - Bytes 8..16: `SourceType : 1 | (DestinationType : 7) << 1 | (Reserved : 56) << 8`
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[repr(C)]
    pub struct DStorageRequestOptions {
        pub compression_format: u8,
        pub reserved1: [u8; 7],
        pub source_and_dest: u64,
    }

    impl DStorageRequestOptions {
        /// Encodes `(compression_format, source_type, destination_type)` into exact wire bits.
        #[must_use]
        pub const fn new(compression_format: u8, source_type: u64, destination_type: u64) -> Self {
            let packed = (source_type & 0x1) | ((destination_type & 0x7F) << 1);
            Self {
                compression_format,
                reserved1: [0; 7],
                source_and_dest: packed,
            }
        }

        #[must_use]
        pub const fn source_type(self) -> u64 {
            self.source_and_dest & 0x1
        }

        #[must_use]
        pub const fn destination_type(self) -> u64 {
            (self.source_and_dest >> 1) & 0x7F
        }
    }

    /// `DSTORAGE_SOURCE_FILE` binary layout (`24` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageSourceFile {
        pub source: *mut IDStorageFile,
        pub offset: u64,
        pub size: u32,
    }

    /// `DSTORAGE_SOURCE_MEMORY` binary layout (`16` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageSourceMemory {
        pub source: *const c_void,
        pub size: u32,
    }

    /// `DSTORAGE_SOURCE` union (`24` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub union DStorageSource {
        pub memory: DStorageSourceMemory,
        pub file: DStorageSourceFile,
    }

    /// `DSTORAGE_DESTINATION_MEMORY` binary layout (`16` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageDestinationMemory {
        pub buffer: *mut c_void,
        pub size: u32,
    }

    /// `DSTORAGE_DESTINATION_BUFFER` binary layout (`24` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageDestinationBuffer {
        pub resource: *mut c_void,
        pub offset: u64,
        pub size: u32,
    }

    /// Win32 `D3D12_BOX` binary layout (`24` bytes, 4-byte aligned).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[repr(C)]
    pub struct D3d12Box {
        pub left: u32,
        pub top: u32,
        pub front: u32,
        pub right: u32,
        pub bottom: u32,
        pub back: u32,
    }

    impl D3d12Box {
        /// Builds a full 2D/3D subresource region box `[0..width, 0..height, 0..depth]`.
        #[must_use]
        pub const fn full(width: u32, height: u32, depth: u32) -> Self {
            Self {
                left: 0,
                top: 0,
                front: 0,
                right: width,
                bottom: height,
                back: depth,
            }
        }
    }

    /// `DSTORAGE_DESTINATION_TEXTURE_REGION` binary layout (`40` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageDestinationTextureRegion {
        pub resource: *mut c_void,
        pub subresource_index: u32,
        pub region: D3d12Box,
    }

    /// `DSTORAGE_DESTINATION_MULTIPLE_SUBRESOURCES` binary layout (`16` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageDestinationMultipleSubresources {
        pub resource: *mut c_void,
        pub first_subresource: u32,
    }

    /// Win32 `D3D12_TILED_RESOURCE_COORDINATE` (`16` bytes, 4-byte aligned).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct D3d12TiledResourceCoordinate {
        pub x: u32,
        pub y: u32,
        pub z: u32,
        pub subresource: u32,
    }

    /// Win32 `D3D12_TILE_REGION_SIZE` (`16` bytes, 4-byte aligned).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct D3d12TileRegionSize {
        pub num_tiles: u32,
        pub use_box: i32,
        pub width: u32,
        pub height: u16,
        pub depth: u16,
    }

    /// `DSTORAGE_DESTINATION_TILES` binary layout (`40` bytes on x64 Windows).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageDestinationTiles {
        pub resource: *mut c_void,
        pub tiled_region_start_coordinate: D3d12TiledResourceCoordinate,
        pub tile_region_size: D3d12TileRegionSize,
    }

    /// `DSTORAGE_DESTINATION` union (`40` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub union DStorageDestination {
        pub memory: DStorageDestinationMemory,
        pub buffer: DStorageDestinationBuffer,
        pub texture: DStorageDestinationTextureRegion,
        pub multiple_subresources: DStorageDestinationMultipleSubresources,
        pub tiles: DStorageDestinationTiles,
    }

    /// `DSTORAGE_REQUEST` binary layout (`104` bytes = `0x68` on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageRequest {
        pub options: DStorageRequestOptions,
        pub source: DStorageSource,
        pub destination: DStorageDestination,
        pub uncompressed_size: u32,
        pub cancellation_tag: u64,
        pub name: *const c_char,
    }

    // Compile-time ABI size and field-offset locks against MSVC x64 `dstorage.h`.
    const _: () = {
        assert!(size_of::<DStorageQueueDesc>() == 32);
        assert!(std::mem::offset_of!(DStorageQueueDesc, source_type) == 0);
        assert!(std::mem::offset_of!(DStorageQueueDesc, capacity) == 8);
        assert!(std::mem::offset_of!(DStorageQueueDesc, priority) == 10);
        assert!(std::mem::offset_of!(DStorageQueueDesc, name) == 16);
        assert!(std::mem::offset_of!(DStorageQueueDesc, device) == 24);

        assert!(size_of::<DStorageQueueInfo>() == 40);
        assert!(size_of::<DStorageRequestOptions>() == 16);
        assert!(std::mem::offset_of!(DStorageRequestOptions, compression_format) == 0);
        assert!(std::mem::offset_of!(DStorageRequestOptions, source_and_dest) == 8);

        assert!(size_of::<DStorageSourceFile>() == 24);
        assert!(std::mem::offset_of!(DStorageSourceFile, source) == 0);
        assert!(std::mem::offset_of!(DStorageSourceFile, offset) == 8);
        assert!(std::mem::offset_of!(DStorageSourceFile, size) == 16);
        assert!(size_of::<DStorageSource>() == 24);

        assert!(size_of::<D3d12Box>() == 24);
        assert!(size_of::<DStorageDestinationTextureRegion>() == 40);
        assert!(std::mem::offset_of!(DStorageDestinationTextureRegion, resource) == 0);
        assert!(std::mem::offset_of!(DStorageDestinationTextureRegion, subresource_index) == 8);
        assert!(std::mem::offset_of!(DStorageDestinationTextureRegion, region) == 12);

        assert!(size_of::<DStorageDestinationMultipleSubresources>() == 16);
        assert!(std::mem::offset_of!(DStorageDestinationMultipleSubresources, resource) == 0);
        assert!(
            std::mem::offset_of!(DStorageDestinationMultipleSubresources, first_subresource) == 8
        );

        assert!(size_of::<DStorageDestinationBuffer>() == 24);
        assert!(size_of::<DStorageDestinationTiles>() == 40);
        assert!(size_of::<DStorageDestination>() == 40);

        assert!(size_of::<DStorageRequest>() == 104);
        assert!(std::mem::offset_of!(DStorageRequest, options) == 0);
        assert!(std::mem::offset_of!(DStorageRequest, source) == 16);
        assert!(std::mem::offset_of!(DStorageRequest, destination) == 40);
        assert!(std::mem::offset_of!(DStorageRequest, uncompressed_size) == 80);
        assert!(std::mem::offset_of!(DStorageRequest, cancellation_tag) == 88);
        assert!(std::mem::offset_of!(DStorageRequest, name) == 96);
    };

    // --- Raw nano-COM interface wrappers and vtables ---

    #[repr(C)]
    pub struct IDStorageFactory {
        pub vtbl: *const IDStorageFactoryVtbl,
    }

    #[repr(C)]
    pub struct IDStorageFactoryVtbl {
        // IUnknown (slots 0..=2)
        pub query_interface: unsafe extern "system" fn(
            this: *mut IDStorageFactory,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub add_ref: unsafe extern "system" fn(this: *mut IDStorageFactory) -> u32,
        pub release: unsafe extern "system" fn(this: *mut IDStorageFactory) -> u32,
        // IDStorageFactory (slots 3..=7)
        pub create_queue: unsafe extern "system" fn(
            this: *mut IDStorageFactory,
            desc: *const DStorageQueueDesc,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub open_file: unsafe extern "system" fn(
            this: *mut IDStorageFactory,
            path: *const u16,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub create_status_array: unsafe extern "system" fn(
            this: *mut IDStorageFactory,
            capacity: u32,
            name: *const c_char,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub set_debug_flags:
            unsafe extern "system" fn(this: *mut IDStorageFactory, flags: u32),
        pub set_staging_buffer_size:
            unsafe extern "system" fn(this: *mut IDStorageFactory, size: u32) -> HRESULT,
    }

    #[repr(C)]
    pub struct IDStorageFile {
        pub vtbl: *const IDStorageFileVtbl,
    }

    #[repr(C)]
    pub struct IDStorageFileVtbl {
        // IUnknown (slots 0..=2)
        pub query_interface: unsafe extern "system" fn(
            this: *mut IDStorageFile,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub add_ref: unsafe extern "system" fn(this: *mut IDStorageFile) -> u32,
        pub release: unsafe extern "system" fn(this: *mut IDStorageFile) -> u32,
        // IDStorageFile (slots 3..=4)
        pub close: unsafe extern "system" fn(this: *mut IDStorageFile),
        pub get_file_information: unsafe extern "system" fn(
            this: *mut IDStorageFile,
            info: *mut BY_HANDLE_FILE_INFORMATION,
        ) -> HRESULT,
    }

    #[repr(C)]
    pub struct IDStorageStatusArray {
        pub vtbl: *const IDStorageStatusArrayVtbl,
    }

    #[repr(C)]
    pub struct IDStorageStatusArrayVtbl {
        // IUnknown (slots 0..=2)
        pub query_interface: unsafe extern "system" fn(
            this: *mut IDStorageStatusArray,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub add_ref: unsafe extern "system" fn(this: *mut IDStorageStatusArray) -> u32,
        pub release: unsafe extern "system" fn(this: *mut IDStorageStatusArray) -> u32,
        // IDStorageStatusArray (slots 3..=4)
        pub is_complete:
            unsafe extern "system" fn(this: *mut IDStorageStatusArray, index: u32) -> bool,
        pub get_hresult:
            unsafe extern "system" fn(this: *mut IDStorageStatusArray, index: u32) -> HRESULT,
    }

    #[repr(C)]
    pub struct IDStorageQueue1 {
        pub vtbl: *const IDStorageQueue1Vtbl,
    }

    #[repr(C)]
    pub struct IDStorageQueue1Vtbl {
        // IUnknown (slots 0..=2)
        pub query_interface: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
        pub add_ref: unsafe extern "system" fn(this: *mut IDStorageQueue1) -> u32,
        pub release: unsafe extern "system" fn(this: *mut IDStorageQueue1) -> u32,
        // IDStorageQueue (slots 3..=11)
        pub enqueue_request: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            request: *const DStorageRequest,
        ),
        pub enqueue_status: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            status_array: *mut IDStorageStatusArray,
            index: u32,
        ),
        pub enqueue_signal: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            fence: *mut c_void,
            value: u64,
        ),
        pub submit: unsafe extern "system" fn(this: *mut IDStorageQueue1),
        pub cancel_requests_with_tag: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            mask: u64,
            value: u64,
        ),
        pub close: unsafe extern "system" fn(this: *mut IDStorageQueue1),
        pub get_error_event: unsafe extern "system" fn(this: *mut IDStorageQueue1) -> HANDLE,
        pub retrieve_error_record: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            record: *mut c_void,
        ),
        pub query: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            info: *mut DStorageQueueInfo,
        ),
        // IDStorageQueue1 (slot 12)
        pub enqueue_set_event:
            unsafe extern "system" fn(this: *mut IDStorageQueue1, handle: HANDLE),
    }

    #[repr(C)]
    pub struct IDStorageQueue2 {
        pub vtbl: *const IDStorageQueue2Vtbl,
    }

    #[repr(C)]
    pub struct IDStorageQueue2Vtbl {
        pub base: IDStorageQueue1Vtbl,
        // IDStorageQueue2 (slot 13)
        pub get_compression_support: unsafe extern "system" fn(
            this: *mut IDStorageQueue2,
            format: u8,
        ) -> u32,
    }

    /// Exported `DStorageGetFactory(REFIID riid, void **ppv)` signature from `dstorage.dll`.
    pub type FnDStorageGetFactory =
        unsafe extern "system" fn(riid: *const Guid, ppv: *mut *mut c_void) -> HRESULT;
}

use abi::*;

/// Active Hyperion streaming backend selected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HyperionBackendKind {
    /// Zero-bake instant play mode (`packs/` absent or empty): 0 overhead no-op.
    Disabled,
    /// Native Windows PC `dstorage.dll` GPU queue (`IDStorageQueue1` / `IDStorageQueue2`).
    DirectStorageGpu,
    /// `dstorage.dll` absent: Win32 `FILE_FLAG_OVERLAPPED` async NVMe read + ReBAR `GPU_UPLOAD`
    /// (or staging upload) DMA directly from `.pgtx` packs, bypassing 100% of BCPack & detiling.
    OverlappedRebarFallback,
}

impl HyperionBackendKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::DirectStorageGpu => "directstorage_gpu",
            Self::OverlappedRebarFallback => "overlapped_rebar_fallback",
        }
    }
}

/// GPU GDeflate capability reported by `IDStorageQueue2::GetCompressionSupport`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GDeflateSupport {
    pub raw_flags: u32,
    pub gpu_optimized: bool,
    pub gpu_fallback: bool,
    pub cpu_fallback: bool,
    pub uses_compute_queue: bool,
    pub uses_copy_queue: bool,
}

impl GDeflateSupport {
    #[must_use]
    pub const fn from_flags(flags: u32) -> Self {
        Self {
            raw_flags: flags,
            gpu_optimized: (flags & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED) != 0,
            gpu_fallback: (flags & DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK) != 0,
            cpu_fallback: (flags & DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK) != 0,
            uses_compute_queue: (flags & DSTORAGE_COMPRESSION_SUPPORT_USES_COMPUTE_QUEUE) != 0,
            uses_copy_queue: (flags & DSTORAGE_COMPRESSION_SUPPORT_USES_COPY_QUEUE) != 0,
        }
    }

    #[must_use]
    pub const fn has_gpu_acceleration(self) -> bool {
        self.gpu_optimized || self.gpu_fallback
    }
}

/// Snapshot of runtime Hyperion streaming state and counters.
#[derive(Debug, Clone)]
pub struct HyperionStatus {
    pub backend: HyperionBackendKind,
    pub dstorage_dll_loaded: bool,
    pub rebar_gpu_upload_available: bool,
    pub staging_buffer_bytes: u32,
    pub gdeflate: GDeflateSupport,
    pub pack_count: usize,
    pub total_entries: u64,
    pub requests_submitted: u64,
    pub bytes_streamed: u64,
    pub dstorage_hits: u64,
    pub fallback_hits: u64,
    pub errors: u64,
}

#[derive(Default)]
struct HyperionCounters {
    requests_submitted: AtomicU64,
    bytes_streamed: AtomicU64,
    dstorage_hits: AtomicU64,
    fallback_hits: AtomicU64,
    errors: AtomicU64,
}

/// Maps a `.pgtx` entry codec to the Windows `DSTORAGE_COMPRESSION_FORMAT` discriminant.
/// Returns `None` for codecs (`Zlib`) that DirectStorage does not natively decompress.
#[must_use]
pub const fn dstorage_compression_for_codec(codec: PgtxCodec) -> Option<u8> {
    match codec {
        PgtxCodec::Uncompressed => Some(DSTORAGE_COMPRESSION_FORMAT_NONE),
        PgtxCodec::GDeflate => Some(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE),
        PgtxCodec::Zlib => None,
    }
}

/// Builds a `DSTORAGE_REQUEST` targeting a single D3D12 texture subresource region.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_texture_region_request(
    file: *mut IDStorageFile,
    entry: &PgtxEntry,
    compression_format: u8,
    target_resource: *mut c_void,
    subresource_index: u32,
    region: D3d12Box,
    cancellation_tag: u64,
    name: *const c_char,
) -> DStorageRequest {
    DStorageRequest {
        options: DStorageRequestOptions::new(
            compression_format,
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
        ),
        source: DStorageSource {
            file: DStorageSourceFile {
                source: file,
                offset: entry.payload_offset,
                size: entry.compressed_size,
            },
        },
        destination: DStorageDestination {
            texture: DStorageDestinationTextureRegion {
                resource: target_resource,
                subresource_index,
                region,
            },
        },
        uncompressed_size: entry.uncompressed_size,
        cancellation_tag,
        name,
    }
}

/// Builds a `DSTORAGE_REQUEST` targeting multiple contiguous texture subresources.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_multiple_subresources_request(
    file: *mut IDStorageFile,
    offset: u64,
    compressed_size: u32,
    uncompressed_size: u32,
    compression_format: u8,
    target_resource: *mut c_void,
    first_subresource: u32,
    cancellation_tag: u64,
    name: *const c_char,
) -> DStorageRequest {
    DStorageRequest {
        options: DStorageRequestOptions::new(
            compression_format,
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES,
        ),
        source: DStorageSource {
            file: DStorageSourceFile {
                source: file,
                offset,
                size: compressed_size,
            },
        },
        destination: DStorageDestination {
            multiple_subresources: DStorageDestinationMultipleSubresources {
                resource: target_resource,
                first_subresource,
            },
        },
        uncompressed_size,
        cancellation_tag,
        name,
    }
}

/// Builds a `DSTORAGE_REQUEST` targeting a D3D12 buffer range (`DSTORAGE_REQUEST_DESTINATION_BUFFER`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_buffer_request(
    file: *mut IDStorageFile,
    offset: u64,
    compressed_size: u32,
    uncompressed_size: u32,
    compression_format: u8,
    target_buffer: *mut c_void,
    dst_offset: u64,
    cancellation_tag: u64,
    name: *const c_char,
) -> DStorageRequest {
    DStorageRequest {
        options: DStorageRequestOptions::new(
            compression_format,
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_BUFFER,
        ),
        source: DStorageSource {
            file: DStorageSourceFile {
                source: file,
                offset,
                size: compressed_size,
            },
        },
        destination: DStorageDestination {
            buffer: DStorageDestinationBuffer {
                resource: target_buffer,
                offset: dst_offset,
                size: uncompressed_size,
            },
        },
        uncompressed_size,
        cancellation_tag,
        name,
    }
}

// ---------------------------------------------------------------------------
// Dynamic `dstorage.dll` COM Runtime
// ---------------------------------------------------------------------------

/// Owned Win32 `HMODULE` for `dstorage.dll` plus resolved `DStorageGetFactory`.
struct DynamicDStorageModule {
    module: windows_sys::Win32::Foundation::HMODULE,
    get_factory: FnDStorageGetFactory,
}

// SAFETY: Win32 module handles and resolved export pointers are process-wide immutable values.
unsafe impl Send for DynamicDStorageModule {}
unsafe impl Sync for DynamicDStorageModule {}

impl Drop for DynamicDStorageModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: Valid module handle returned by `LoadLibraryW`.
            unsafe {
                FreeLibrary(self.module);
            }
        }
    }
}

fn to_wide_nul(path: &OsStr) -> Vec<u16> {
    let mut wide: Vec<u16> = path.encode_wide().collect();
    wide.push(0);
    wide
}

/// Attempts to dynamically load `dstorage.dll` without requiring any link-time SDK import.
fn load_dstorage_dll() -> Option<DynamicDStorageModule> {
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
    if let Some(custom) = pegasus_core::env::var_os("PEGASUS_DSTORAGE_DLL") {
        candidates.push(PathBuf::from(custom));
    }
    if let Ok(bin_dir) = pegasus_core::runtime_bin_dir() {
        let local = bin_dir.join("dstorage.dll");
        if local.is_file() {
            candidates.push(local);
        }
    }
    // Standard Windows DLL search path fallback.
    candidates.push(PathBuf::from("dstorage.dll"));

    for candidate in candidates {
        let wide = to_wide_nul(candidate.as_os_str());
        // SAFETY: `wide` is NUL-terminated UTF-16.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            continue;
        }
        let proc_name = c"DStorageGetFactory";
        // SAFETY: `module` is a live HMODULE and `proc_name` is a static NUL-terminated ASCII name.
        let sym = unsafe { GetProcAddress(module, proc_name.as_ptr().cast::<u8>()) };
        let Some(func_ptr) = sym else {
            // SAFETY: Release library that does not export `DStorageGetFactory`.
            unsafe {
                FreeLibrary(module);
            }
            continue;
        };
        // SAFETY: `DStorageGetFactory` ABI matches `FnDStorageGetFactory` per Microsoft `dstorage.h`.
        let get_factory: FnDStorageGetFactory = unsafe { std::mem::transmute(func_ptr) };
        tracing::info!(
            dll = %candidate.display(),
            "hyperion: loaded Windows PC DirectStorage (dstorage.dll)"
        );
        return Some(DynamicDStorageModule {
            module,
            get_factory,
        });
    }
    None
}

/// Probes whether `dstorage.dll` exporting `DStorageGetFactory` is loadable on this PC.
#[must_use]
pub fn probe_dstorage_dll_available() -> bool {
    load_dstorage_dll().is_some()
}

/// Safe RAII wrapper around live Windows PC DirectStorage COM objects.
pub struct DirectStorageRuntime {
    _module: Option<DynamicDStorageModule>,
    factory: *mut IDStorageFactory,
    queue: *mut IDStorageQueue1,
    queue2: *mut IDStorageQueue2,
    status_array: *mut IDStorageStatusArray,
    status_capacity: u32,
    staging_buffer_bytes: u32,
    gdeflate: GDeflateSupport,
    open_files: Mutex<HashMap<PathBuf, *mut IDStorageFile>>,
}

// SAFETY: DirectStorage COM interfaces (`IDStorageFactory`, `IDStorageFile`, `IDStorageQueue1/2`,
// `IDStorageStatusArray`) are free-threaded; mutable maps are mutex-guarded.
unsafe impl Send for DirectStorageRuntime {}
unsafe impl Sync for DirectStorageRuntime {}

impl DirectStorageRuntime {
    /// Initializes DirectStorage from `dstorage.dll` bound to `device` with a `32 MiB` staging buffer.
    pub fn try_create(
        device: &ID3D12Device,
        queue_capacity: u16,
        staging_bytes: u32,
    ) -> anyhow::Result<Self> {
        let module = load_dstorage_dll()
            .ok_or_else(|| anyhow::anyhow!("dstorage.dll not found on system"))?;
        let get_factory = module.get_factory;
        // SAFETY: `device.as_raw()` is a live COM `ID3D12Device*` kept valid by host D3D12.
        unsafe {
            Self::from_factory_fn(
                Some(module),
                get_factory,
                device.as_raw(),
                queue_capacity,
                staging_bytes,
            )
        }
    }

    /// Constructs a [`DirectStorageRuntime`] from any `DStorageGetFactory` entry point.
    ///
    /// # Safety
    /// `get_factory` must return a valid COM `IDStorageFactory`, and `d3d12_device_raw`
    /// must be either a valid `ID3D12Device*` or a mock pointer accepted by a test factory.
    unsafe fn from_factory_fn(
        module: Option<DynamicDStorageModule>,
        get_factory: FnDStorageGetFactory,
        d3d12_device_raw: *mut c_void,
        queue_capacity: u16,
        staging_bytes: u32,
    ) -> anyhow::Result<Self> {
        let mut factory_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Caller promises valid `get_factory`.
        let hr = unsafe { get_factory(&IID_IDSTORAGE_FACTORY, &mut factory_raw) };
        if hr < 0 || factory_raw.is_null() {
            anyhow::bail!("DStorageGetFactory failed with HRESULT {hr:#010x}");
        }
        let factory = factory_raw.cast::<IDStorageFactory>();

        let clamped_staging = staging_bytes.max(1 << 20);
        // SAFETY: Live `IDStorageFactory` pointer with valid vtable.
        let stage_hr = unsafe { ((*(*factory).vtbl).set_staging_buffer_size)(factory, clamped_staging) };
        if stage_hr < 0 {
            tracing::warn!(
                hr = format_args!("{stage_hr:#010x}"),
                staging_mb = clamped_staging >> 20,
                "hyperion: IDStorageFactory::SetStagingBufferSize returned non-OK HRESULT"
            );
        }

        let clamped_cap = queue_capacity.clamp(DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_MAX_QUEUE_CAPACITY);
        let queue_name = c"PegasusVI-Hyperion-GPU";
        let qdesc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: clamped_cap,
            priority: DSTORAGE_PRIORITY_HIGH,
            name: queue_name.as_ptr(),
            device: d3d12_device_raw,
        };

        let mut queue_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Live `factory` and valid `DStorageQueueDesc`.
        let qhr = unsafe {
            ((*(*factory).vtbl).create_queue)(
                factory,
                &qdesc,
                &IID_IDSTORAGE_QUEUE1,
                &mut queue_raw,
            )
        };
        if qhr < 0 || queue_raw.is_null() {
            // SAFETY: Release factory on error path.
            unsafe {
                ((*(*factory).vtbl).release)(factory);
            }
            anyhow::bail!("IDStorageFactory::CreateQueue(IDStorageQueue1) failed: {qhr:#010x}");
        }
        let queue = queue_raw.cast::<IDStorageQueue1>();

        // Probe optional IDStorageQueue2 for GPU GDeflate support (DirectStorage 1.2+).
        let mut queue2_raw: *mut c_void = ptr::null_mut();
        // SAFETY: QueryInterface on live `queue`.
        let q2_hr = unsafe {
            ((*(*queue).vtbl).query_interface)(queue, &IID_IDSTORAGE_QUEUE2, &mut queue2_raw)
        };
        let (queue2, gdeflate) = if q2_hr >= 0 && !queue2_raw.is_null() {
            let q2 = queue2_raw.cast::<IDStorageQueue2>();
            // SAFETY: Live `IDStorageQueue2` interface.
            let support_bits = unsafe {
                ((*(*q2).vtbl).get_compression_support)(q2, DSTORAGE_COMPRESSION_FORMAT_GDEFLATE)
            };
            (q2, GDeflateSupport::from_flags(support_bits))
        } else {
            (ptr::null_mut(), GDeflateSupport::default())
        };

        // Allocate a status array (64 slots) for batched completion status polling.
        let status_capacity = 64u32;
        let status_name = c"PegasusVI-Hyperion-Status";
        let mut status_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Live `factory`.
        let shr = unsafe {
            ((*(*factory).vtbl).create_status_array)(
                factory,
                status_capacity,
                status_name.as_ptr(),
                &IID_IDSTORAGE_STATUS_ARRAY,
                &mut status_raw,
            )
        };
        let status_array = if shr >= 0 && !status_raw.is_null() {
            status_raw.cast::<IDStorageStatusArray>()
        } else {
            ptr::null_mut()
        };

        Ok(Self {
            _module: module,
            factory,
            queue,
            queue2,
            status_array,
            status_capacity,
            staging_buffer_bytes: clamped_staging,
            gdeflate,
            open_files: Mutex::new(HashMap::new()),
        })
    }

    /// Configured staging buffer size in bytes (default `32 MiB`).
    #[must_use]
    pub const fn staging_buffer_bytes(&self) -> u32 {
        self.staging_buffer_bytes
    }

    /// Reported GPU GDeflate support capability.
    #[must_use]
    pub const fn gdeflate_support(&self) -> GDeflateSupport {
        self.gdeflate
    }

    /// Opens (or returns cached) `IDStorageFile` for `path`.
    pub fn open_pack_file(&self, path: &Path) -> anyhow::Result<*mut IDStorageFile> {
        let mut guard = self.open_files.lock().expect("open_files lock poisoned");
        if let Some(&existing) = guard.get(path) {
            return Ok(existing);
        }
        let wide = to_wide_nul(path.as_os_str());
        let mut file_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Live `self.factory` and NUL-terminated UTF-16 `wide`.
        let hr = unsafe {
            ((*(*self.factory).vtbl).open_file)(
                self.factory,
                wide.as_ptr(),
                &IID_IDSTORAGE_FILE,
                &mut file_raw,
            )
        };
        if hr < 0 || file_raw.is_null() {
            anyhow::bail!(
                "IDStorageFactory::OpenFile({}) failed with HRESULT {hr:#010x}",
                path.display()
            );
        }
        let file = file_raw.cast::<IDStorageFile>();
        guard.insert(path.to_path_buf(), file);
        Ok(file)
    }

    /// Enqueues a single raw `DSTORAGE_REQUEST` onto the GPU DirectStorage queue.
    ///
    /// # Safety
    /// Any pointers inside `request` (file handle, destination resource, optional name)
    /// must remain valid until the submitted batch completes.
    pub unsafe fn enqueue_request(&self, request: &DStorageRequest) {
        // SAFETY: Live `self.queue` and caller-validated `request`.
        unsafe {
            ((*(*self.queue).vtbl).enqueue_request)(self.queue, request);
        }
    }

    /// Enqueues a texture region transfer directly from `.pgtx` pack `pack_path` into
    /// `target_resource` subresource `subresource_index`.
    ///
    /// # Safety
    /// `target_resource` must be a valid `ID3D12Resource*` in `D3D12_RESOURCE_STATE_COMMON`
    /// belonging to the queue's D3D12 device and alive until fence completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_texture_region_raw(
        &self,
        pack_path: &Path,
        entry: &PgtxEntry,
        target_resource: *mut c_void,
        subresource_index: u32,
        region: D3d12Box,
        cancellation_tag: u64,
        debug_name: Option<&CStr>,
    ) -> anyhow::Result<()> {
        let codec = entry
            .codec_kind()
            .map_err(|e| anyhow::anyhow!("invalid entry codec: {e}"))?;
        let comp_fmt = dstorage_compression_for_codec(codec).ok_or_else(|| {
            anyhow::anyhow!(
                "codec '{}' is not natively handled by DirectStorage GPU queue",
                codec.as_str()
            )
        })?;
        let file = self.open_pack_file(pack_path)?;
        let req = build_texture_region_request(
            file,
            entry,
            comp_fmt,
            target_resource,
            subresource_index,
            region,
            cancellation_tag,
            debug_name.map_or(ptr::null(), CStr::as_ptr),
        );
        // SAFETY: `file` is cached inside `self.open_files` and `target_resource` is guaranteed live by caller.
        unsafe { self.enqueue_request(&req) };
        Ok(())
    }

    /// Safe wrapper accepting a live `windows::...::ID3D12Resource`.
    pub fn enqueue_texture_region(
        &self,
        pack_path: &Path,
        entry: &PgtxEntry,
        target: &ID3D12Resource,
        subresource_index: u32,
        region: D3d12Box,
        cancellation_tag: u64,
    ) -> anyhow::Result<()> {
        // SAFETY: `target.as_raw()` is a live COM `ID3D12Resource*`.
        unsafe {
            self.enqueue_texture_region_raw(
                pack_path,
                entry,
                target.as_raw(),
                subresource_index,
                region,
                cancellation_tag,
                None,
            )
        }
    }

    /// Enqueues a multi-subresource texture load (`DSTORAGE_REQUEST_DESTINATION_MULTIPLE_SUBRESOURCES`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_multiple_subresources(
        &self,
        pack_path: &Path,
        offset: u64,
        compressed_size: u32,
        uncompressed_size: u32,
        codec: PgtxCodec,
        target: &ID3D12Resource,
        first_subresource: u32,
        cancellation_tag: u64,
    ) -> anyhow::Result<()> {
        let comp_fmt = dstorage_compression_for_codec(codec)
            .ok_or_else(|| anyhow::anyhow!("codec '{}' requires CPU fallback", codec.as_str()))?;
        let file = self.open_pack_file(pack_path)?;
        let req = build_multiple_subresources_request(
            file,
            offset,
            compressed_size,
            uncompressed_size,
            comp_fmt,
            target.as_raw(),
            first_subresource,
            cancellation_tag,
            ptr::null(),
        );
        // SAFETY: Live file and D3D12 resource.
        unsafe { self.enqueue_request(&req) };
        Ok(())
    }

    /// Enqueues a D3D12 buffer load (`DSTORAGE_REQUEST_DESTINATION_BUFFER`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_buffer(
        &self,
        pack_path: &Path,
        offset: u64,
        compressed_size: u32,
        uncompressed_size: u32,
        codec: PgtxCodec,
        target_buffer: &ID3D12Resource,
        dst_offset: u64,
        cancellation_tag: u64,
    ) -> anyhow::Result<()> {
        let comp_fmt = dstorage_compression_for_codec(codec)
            .ok_or_else(|| anyhow::anyhow!("codec '{}' requires CPU fallback", codec.as_str()))?;
        let file = self.open_pack_file(pack_path)?;
        let req = build_buffer_request(
            file,
            offset,
            compressed_size,
            uncompressed_size,
            comp_fmt,
            target_buffer.as_raw(),
            dst_offset,
            cancellation_tag,
            ptr::null(),
        );
        // SAFETY: Live file and D3D12 buffer resource.
        unsafe { self.enqueue_request(&req) };
        Ok(())
    }

    /// Enqueues a status entry marker on the internal `IDStorageStatusArray`.
    pub fn enqueue_status(&self, slot_index: u32) -> bool {
        if self.status_array.is_null() || slot_index >= self.status_capacity {
            return false;
        }
        // SAFETY: Live queue + status array + bounds-checked slot index.
        unsafe {
            ((*(*self.queue).vtbl).enqueue_status)(self.queue, self.status_array, slot_index);
        }
        true
    }

    /// Checks whether status slot `slot_index` has completed, returning `Some(hr)` when done.
    #[must_use]
    pub fn poll_status(&self, slot_index: u32) -> Option<HRESULT> {
        if self.status_array.is_null() || slot_index >= self.status_capacity {
            return None;
        }
        // SAFETY: Live status array and bounds-checked index.
        let complete = unsafe { ((*(*self.status_array).vtbl).is_complete)(self.status_array, slot_index) };
        if complete {
            // SAFETY: Live status array and bounds-checked index.
            Some(unsafe {
                ((*(*self.status_array).vtbl).get_hresult)(self.status_array, slot_index)
            })
        } else {
            None
        }
    }

    /// Enqueues a D3D12 fence signal (`IDStorageQueue::EnqueueSignal`) and calls `Submit()`.
    ///
    /// # Safety
    /// `fence_raw` must be a valid `ID3D12Fence*` alive until completion.
    pub unsafe fn signal_and_submit_raw(&self, fence_raw: *mut c_void, value: u64) {
        // SAFETY: Live queue and caller-validated `ID3D12Fence*`.
        unsafe {
            ((*(*self.queue).vtbl).enqueue_signal)(self.queue, fence_raw, value);
            ((*(*self.queue).vtbl).submit)(self.queue);
        }
    }

    /// Safe wrapper signaling a host `ID3D12Fence` and submitting all queued transfers.
    pub fn signal_and_submit(&self, fence: &ID3D12Fence, value: u64) {
        // SAFETY: `fence.as_raw()` is a live COM `ID3D12Fence*`.
        unsafe {
            self.signal_and_submit_raw(fence.as_raw(), value);
        }
    }

    /// Submits queued requests without attaching a fence signal.
    pub fn submit(&self) {
        // SAFETY: Live queue.
        unsafe {
            ((*(*self.queue).vtbl).submit)(self.queue);
        }
    }

    /// Queries live queue capacity / empty-slot telemetry via `IDStorageQueue::Query`.
    #[must_use]
    pub fn query_info(&self) -> DStorageQueueInfo {
        let mut info = DStorageQueueInfo {
            desc: DStorageQueueDesc {
                source_type: 0,
                capacity: 0,
                priority: 0,
                name: ptr::null(),
                device: ptr::null_mut(),
            },
            empty_slot_count: 0,
            request_count_until_auto_submit: 0,
        };
        // SAFETY: Live queue and writable `info`.
        unsafe {
            ((*(*self.queue).vtbl).query)(self.queue, &mut info);
        }
        info
    }
}

impl Drop for DirectStorageRuntime {
    fn drop(&mut self) {
        if let Ok(mut files) = self.open_files.lock() {
            for (_, file) in files.drain() {
                if !file.is_null() {
                    // SAFETY: Owned `IDStorageFile*` created by `OpenFile`.
                    unsafe {
                        ((*(*file).vtbl).close)(file);
                        ((*(*file).vtbl).release)(file);
                    }
                }
            }
        }
        if !self.status_array.is_null() {
            // SAFETY: Owned `IDStorageStatusArray*`.
            unsafe {
                ((*(*self.status_array).vtbl).release)(self.status_array);
            }
        }
        if !self.queue2.is_null() {
            // SAFETY: Owned `IDStorageQueue2*` ref from QueryInterface.
            unsafe {
                ((*(*self.queue2).vtbl).base.release)(self.queue2.cast());
            }
        }
        if !self.queue.is_null() {
            // SAFETY: Owned `IDStorageQueue1*`.
            unsafe {
                ((*(*self.queue).vtbl).close)(self.queue);
                ((*(*self.queue).vtbl).release)(self.queue);
            }
        }
        if !self.factory.is_null() {
            // SAFETY: Owned `IDStorageFactory*`.
            unsafe {
                ((*(*self.factory).vtbl).release)(self.factory);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fast Async Win32 Overlapped-I/O + ReBAR `GPU_UPLOAD` Fallback
// ---------------------------------------------------------------------------

/// Owned Win32 file handle opened with `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`.
struct OverlappedFileHandle(HANDLE);

// SAFETY: Win32 overlapped file handles support concurrent positioned reads using distinct OVERLAPPED structs.
unsafe impl Send for OverlappedFileHandle {}
unsafe impl Sync for OverlappedFileHandle {}

impl OverlappedFileHandle {
    fn open(path: &Path) -> std::io::Result<Self> {
        let wide = to_wide_nul(path.as_os_str());
        // SAFETY: NUL-terminated UTF-16 path; read-only shared access with overlapped I/O.
        let handle = unsafe {
            CreateFileW(
                wide.as_ptr(),
                FILE_GENERIC_READ,
                FILE_SHARE_READ,
                ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE || handle.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(handle))
    }

    /// Executes a positioned Win32 overlapped read of `dst.len()` bytes starting at `offset`.
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: Manual-reset unnamed event for this overlapped transfer.
        let event = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
        if event.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut cursor = 0usize;
        let result = (|| -> std::io::Result<()> {
            while cursor < dst.len() {
                // SAFETY: Reset manual-reset event before issuing overlapped ReadFile.
                unsafe {
                    ResetEvent(event);
                }
                let file_off = offset + cursor as u64;
                let chunk = (dst.len() - cursor).min(u32::MAX as usize) as u32;
                let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
                overlapped.Anonymous.Anonymous.Offset = file_off as u32;
                overlapped.Anonymous.Anonymous.OffsetHigh = (file_off >> 32) as u32;
                overlapped.hEvent = event;

                let mut bytes_read = 0u32;
                // SAFETY: `self.0` is an open overlapped file handle; `dst[cursor..]` is valid writable memory.
                let ok = unsafe {
                    ReadFile(
                        self.0,
                        dst.as_mut_ptr().add(cursor),
                        chunk,
                        &mut bytes_read,
                        &mut overlapped,
                    )
                };
                if ok == FALSE {
                    // SAFETY: Read thread-local Win32 error immediately after ReadFile failure.
                    let err = unsafe { GetLastError() };
                    if err != ERROR_IO_PENDING {
                        return Err(std::io::Error::from_raw_os_error(err as i32));
                    }
                    // SAFETY: Wait for overlapped I/O completion on `overlapped` (still live on stack).
                    let wait_ok =
                        unsafe { GetOverlappedResult(self.0, &overlapped, &mut bytes_read, 1) };
                    if wait_ok == FALSE {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                if bytes_read == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "overlapped .pgtx read hit unexpected EOF",
                    ));
                }
                cursor += bytes_read as usize;
            }
            Ok(())
        })();
        // SAFETY: Always close the event handle once overlapped I/O has finished.
        unsafe {
            CloseHandle(event);
        }
        result
    }
}

impl Drop for OverlappedFileHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: Owned Win32 file handle from `CreateFileW`.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

/// Fallback destination memory target for [`HyperionStreamEngine::stream_entry_to_memory`].
pub struct FallbackMemoryTarget {
    /// Destination write pointer (`len` bytes writable).
    pub write_ptr: *mut u8,
    /// Exact capacity in bytes (must be `>= entry.uncompressed_size`).
    pub capacity: usize,
    /// `true` when `write_ptr` maps ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` Write-Combined BAR memory.
    /// Enforces strictly sequential write-only copy + `_mm_sfence` flush!
    pub is_rebar_gpu_upload: bool,
}

// ---------------------------------------------------------------------------
// Unified Hyperion Runtime Streaming Engine
// ---------------------------------------------------------------------------

/// High-level optional `.pgtx` texture streaming engine combining `PackStore`,
/// native Windows PC `dstorage.dll` GPU queues, and the Win32 overlapped-I/O +
/// ReBAR `GPU_UPLOAD` fallback.
pub struct HyperionStreamEngine {
    backend: HyperionBackendKind,
    store: PackStore,
    dstorage: Option<DirectStorageRuntime>,
    overlapped_files: Mutex<HashMap<PathBuf, std::sync::Arc<OverlappedFileHandle>>>,
    rebar_gpu_upload_available: bool,
    counters: HyperionCounters,
}

impl HyperionStreamEngine {
    /// Returns a zero-overhead disabled engine (zero-bake instant play mode).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            backend: HyperionBackendKind::Disabled,
            store: PackStore::empty(),
            dstorage: None,
            overlapped_files: Mutex::new(HashMap::new()),
            rebar_gpu_upload_available: false,
            counters: HyperionCounters::default(),
        }
    }

    /// Initializes Hyperion optionally from `packs_dir` and host `device`.
    ///
    /// - If `packs_dir` is `None`, absent, or contains zero valid `.pgtx` files: returns
    ///   [`Self::disabled`] immediately (zero-bake instant play preserved with 0 overhead!).
    /// - If valid `.pgtx` packs exist: probes ReBAR `GPU_UPLOAD` support, tries dynamic
    ///   `dstorage.dll` (`32 MiB` staging buffer) when a `device` is supplied and fallback
    ///   is not forced, and otherwise activates [`HyperionBackendKind::OverlappedRebarFallback`].
    #[must_use]
    pub fn init_optional(packs_dir: Option<&Path>, device: Option<&ID3D12Device>) -> Self {
        let Some(dir) = packs_dir else {
            return Self::disabled();
        };
        let store = PackStore::open_optional(dir);
        if store.is_empty() {
            return Self::disabled();
        }

        let rebar_ok = device.is_some_and(bar_memory::probe_gpu_upload_heap);
        let force_fallback = pegasus_core::env::var("PEGASUS_HYPERION_FORCE_FALLBACK")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));

        let dstorage = if !force_fallback
            && let Some(dev) = device
        {
            match DirectStorageRuntime::try_create(
                dev,
                2048,
                DSTORAGE_STAGING_BUFFER_SIZE_32MB,
            ) {
                Ok(rt) => Some(rt),
                Err(err) => {
                    tracing::info!(
                        error = %err,
                        packs = store.pack_count(),
                        rebar = rebar_ok,
                        "hyperion: dstorage.dll unavailable; activating overlapped-I/O + ReBAR fallback"
                    );
                    None
                }
            }
        } else {
            None
        };

        let backend = if dstorage.is_some() {
            HyperionBackendKind::DirectStorageGpu
        } else {
            HyperionBackendKind::OverlappedRebarFallback
        };

        tracing::info!(
            backend = backend.as_str(),
            packs = store.pack_count(),
            entries = store.total_entries(),
            rebar_gpu_upload = rebar_ok,
            "hyperion: optional PC texture pack engine ready"
        );

        Self {
            backend,
            store,
            dstorage,
            overlapped_files: Mutex::new(HashMap::new()),
            rebar_gpu_upload_available: rebar_ok,
            counters: HyperionCounters::default(),
        }
    }

    /// Returns `true` when `.pgtx` packs are mounted and Hyperion is active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        !matches!(self.backend, HyperionBackendKind::Disabled)
    }

    /// Active streaming backend mode.
    #[must_use]
    pub const fn backend(&self) -> HyperionBackendKind {
        self.backend
    }

    /// Underlying verified `.pgtx` pack store.
    #[must_use]
    pub const fn store(&self) -> &PackStore {
        &self.store
    }

    /// Optional live DirectStorage COM runtime when `dstorage.dll` is loaded.
    #[must_use]
    pub const fn dstorage_runtime(&self) -> Option<&DirectStorageRuntime> {
        self.dstorage.as_ref()
    }

    /// O(1) lookup for a texture mip inside mounted `.pgtx` packs (zero-cost `None` when disabled).
    #[must_use]
    pub fn lookup(&self, key: PgtxKey) -> Option<(&PgtxPack, &PgtxEntry)> {
        if !self.is_active() {
            return None;
        }
        self.store.lookup(key)
    }

    /// Current runtime status and telemetry counters.
    #[must_use]
    pub fn status(&self) -> HyperionStatus {
        HyperionStatus {
            backend: self.backend,
            dstorage_dll_loaded: self.dstorage.is_some(),
            rebar_gpu_upload_available: self.rebar_gpu_upload_available,
            staging_buffer_bytes: self
                .dstorage
                .as_ref()
                .map_or(0, DirectStorageRuntime::staging_buffer_bytes),
            gdeflate: self
                .dstorage
                .as_ref()
                .map_or_else(GDeflateSupport::default, DirectStorageRuntime::gdeflate_support),
            pack_count: self.store.pack_count(),
            total_entries: self.store.total_entries(),
            requests_submitted: self.counters.requests_submitted.load(Ordering::Relaxed),
            bytes_streamed: self.counters.bytes_streamed.load(Ordering::Relaxed),
            dstorage_hits: self.counters.dstorage_hits.load(Ordering::Relaxed),
            fallback_hits: self.counters.fallback_hits.load(Ordering::Relaxed),
            errors: self.counters.errors.load(Ordering::Relaxed),
        }
    }

    /// Enqueues a DirectStorage GPU texture-region upload for `key` if `dstorage.dll` is active
    /// and the entry's codec is DirectStorage-native (`Uncompressed` or `GDeflate`).
    ///
    /// Returns `Ok(true)` if enqueued onto DirectStorage, `Ok(false)` if `key` is absent or
    /// requires the overlapped/ReBAR fallback path.
    pub fn try_enqueue_gpu_texture_region(
        &self,
        key: PgtxKey,
        target: &ID3D12Resource,
        subresource_index: u32,
        region: D3d12Box,
        cancellation_tag: u64,
    ) -> anyhow::Result<bool> {
        let Some(rt) = self.dstorage.as_ref() else {
            return Ok(false);
        };
        let Some((pack, entry)) = self.store.lookup(key) else {
            return Ok(false);
        };
        let codec = entry
            .codec_kind()
            .map_err(|e| anyhow::anyhow!("invalid entry codec: {e}"))?;
        if dstorage_compression_for_codec(codec).is_none() {
            return Ok(false);
        }
        match rt.enqueue_texture_region(
            pack.path(),
            entry,
            target,
            subresource_index,
            region,
            cancellation_tag,
        ) {
            Ok(()) => {
                self.counters.requests_submitted.fetch_add(1, Ordering::Relaxed);
                self.counters.dstorage_hits.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .bytes_streamed
                    .fetch_add(u64::from(entry.uncompressed_size), Ordering::Relaxed);
                Ok(true)
            }
            Err(err) => {
                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    /// Streams `key` using async Win32 overlapped I/O (`FILE_FLAG_OVERLAPPED`) directly from
    /// the `.pgtx` pack into `target` (ReBAR `GPU_UPLOAD` write-only BAR or standard `UPLOAD`
    /// staging memory), bypassing 100% of CPU BCPack decode and Xbox detiling.
    ///
    /// # Safety
    /// `target.write_ptr` must be valid for `target.capacity` writable bytes and non-overlapping
    /// with any internal staging buffer.
    pub unsafe fn stream_entry_overlapped_to_memory(
        &self,
        key: PgtxKey,
        target: &FallbackMemoryTarget,
    ) -> anyhow::Result<Option<usize>> {
        let Some((pack, entry)) = self.lookup(key) else {
            return Ok(None);
        };
        let out_len = entry.uncompressed_size as usize;
        if target.capacity < out_len || target.write_ptr.is_null() {
            self.counters.errors.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!(
                "destination buffer too small ({} B) for .pgtx mip ({} B)",
                target.capacity,
                out_len
            );
        }

        let handle = self.open_overlapped_handle(pack.path())?;
        let codec = entry
            .codec_kind()
            .map_err(|e| anyhow::anyhow!("invalid entry codec: {e}"))?;

        let read_res: anyhow::Result<()> = match codec {
            PgtxCodec::Uncompressed => {
                if target.is_rebar_gpu_upload {
                    // Strictly CPU write-only invariant: read NVMe -> RAM bounce -> sequential BAR copy + sfence
                    // so Windows I/O manager never performs reads/read-modify-writes against WC BAR memory.
                    let mut bounce = vec![0u8; out_len];
                    handle.read_exact_at(entry.payload_offset, &mut bounce)?;
                    // SAFETY: Caller guarantees `target.write_ptr` has `>= out_len` writable bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(bounce.as_ptr(), target.write_ptr, out_len);
                    }
                    bar_memory::flush_wc();
                } else {
                    // SAFETY: Standard system/upload RAM destination; write directly via overlapped ReadFile.
                    let dst_slice = unsafe { std::slice::from_raw_parts_mut(target.write_ptr, out_len) };
                    handle.read_exact_at(entry.payload_offset, dst_slice)?;
                }
                Ok(())
            }
            PgtxCodec::Zlib => {
                let mut compressed = vec![0u8; entry.compressed_size as usize];
                handle.read_exact_at(entry.payload_offset, &mut compressed)?;
                let decoded = pegasus_hyperion::format::decompress_zlib_exact(&compressed, out_len)
                    .map_err(|e| anyhow::anyhow!("zlib decode failed: {e}"))?;
                // SAFETY: Caller guarantees `target.write_ptr` has `>= out_len` writable bytes.
                unsafe {
                    ptr::copy_nonoverlapping(decoded.as_ptr(), target.write_ptr, out_len);
                }
                if target.is_rebar_gpu_upload {
                    bar_memory::flush_wc();
                }
                Ok(())
            }
            PgtxCodec::GDeflate => Err(anyhow::anyhow!(
                "GDeflate entry requires DirectStorage GPU queue; cannot decode on CPU fallback"
            )),
        };

        match read_res {
            Ok(()) => {
                self.counters.requests_submitted.fetch_add(1, Ordering::Relaxed);
                self.counters.fallback_hits.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .bytes_streamed
                    .fetch_add(out_len as u64, Ordering::Relaxed);
                Ok(Some(out_len))
            }
            Err(err) => {
                self.counters.errors.fetch_add(1, Ordering::Relaxed);
                Err(err)
            }
        }
    }

    fn open_overlapped_handle(
        &self,
        path: &Path,
    ) -> anyhow::Result<std::sync::Arc<OverlappedFileHandle>> {
        let mut guard = self
            .overlapped_files
            .lock()
            .expect("overlapped_files lock poisoned");
        if let Some(existing) = guard.get(path) {
            return Ok(std::sync::Arc::clone(existing));
        }
        let opened = std::sync::Arc::new(OverlappedFileHandle::open(path)?);
        guard.insert(path.to_path_buf(), std::sync::Arc::clone(&opened));
        Ok(opened)
    }
}

#[cfg(test)]
mod hyperion_dstorage_tests {
    use std::ffi::{c_char, c_void};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

    use pegasus_hyperion::{
        BakeControl, BakeTextureInput, PgtxCodec, PgtxKey, SourceEncoding, archive_id_from_name,
        bake_archive_from_inputs,
    };

    use windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION;

    use super::*;

    #[test]
    fn com_abi_struct_sizes_and_field_offsets_match_windows_dstorage_h() {
        assert_eq!(size_of::<DStorageQueueDesc>(), 32);
        assert_eq!(align_of::<DStorageQueueDesc>(), 8);
        assert_eq!(std::mem::offset_of!(DStorageQueueDesc, source_type), 0);
        assert_eq!(std::mem::offset_of!(DStorageQueueDesc, capacity), 8);
        assert_eq!(std::mem::offset_of!(DStorageQueueDesc, priority), 10);
        assert_eq!(std::mem::offset_of!(DStorageQueueDesc, name), 16);
        assert_eq!(std::mem::offset_of!(DStorageQueueDesc, device), 24);

        assert_eq!(size_of::<DStorageRequestOptions>(), 16);
        let opts = DStorageRequestOptions::new(
            DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
            DSTORAGE_REQUEST_SOURCE_FILE,
            DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
        );
        assert_eq!(opts.compression_format, 1);
        assert_eq!(opts.source_type(), DSTORAGE_REQUEST_SOURCE_FILE);
        assert_eq!(
            opts.destination_type(),
            DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION
        );
        assert_eq!(opts.source_and_dest, 0x04);

        assert_eq!(size_of::<DStorageSourceFile>(), 24);
        assert_eq!(std::mem::offset_of!(DStorageSourceFile, source), 0);
        assert_eq!(std::mem::offset_of!(DStorageSourceFile, offset), 8);
        assert_eq!(std::mem::offset_of!(DStorageSourceFile, size), 16);

        assert_eq!(size_of::<DStorageDestinationTextureRegion>(), 40);
        assert_eq!(
            std::mem::offset_of!(DStorageDestinationTextureRegion, resource),
            0
        );
        assert_eq!(
            std::mem::offset_of!(DStorageDestinationTextureRegion, subresource_index),
            8
        );
        assert_eq!(
            std::mem::offset_of!(DStorageDestinationTextureRegion, region),
            12
        );

        assert_eq!(size_of::<DStorageDestinationMultipleSubresources>(), 16);
        assert_eq!(size_of::<DStorageDestinationBuffer>(), 24);
        assert_eq!(size_of::<DStorageDestinationTiles>(), 40);

        assert_eq!(size_of::<DStorageRequest>(), 104);
        assert_eq!(std::mem::offset_of!(DStorageRequest, options), 0);
        assert_eq!(std::mem::offset_of!(DStorageRequest, source), 16);
        assert_eq!(std::mem::offset_of!(DStorageRequest, destination), 40);
        assert_eq!(std::mem::offset_of!(DStorageRequest, uncompressed_size), 80);
        assert_eq!(std::mem::offset_of!(DStorageRequest, cancellation_tag), 88);
        assert_eq!(std::mem::offset_of!(DStorageRequest, name), 96);
    }

    #[test]
    fn disabled_and_overlapped_rebar_fallback_roundtrip_without_dstorage_dll() {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-hyperion-gpu-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let absent_dir = root.join("missing_packs");

        // 1. Missing packs/ => zero-overhead Disabled mode!
        let disabled = HyperionStreamEngine::init_optional(Some(&absent_dir), None);
        assert!(!disabled.is_active());
        assert_eq!(disabled.backend(), HyperionBackendKind::Disabled);
        assert_eq!(disabled.status().pack_count, 0);

        // 2. Bake a synthetic pack (one Uncompressed BC1 + one Zlib RGBA8) and stream via fallback.
        let packs_dir = root.join("packs");
        fs::create_dir_all(&packs_dir).unwrap();
        let archive_id = archive_id_from_name("gpu_fallback.ptxs");
        let bc1_bytes: Vec<u8> = (0usize..(32 / 4) * (32 / 4) * 8)
            .map(|i| (i.wrapping_mul(29) ^ 0x5A) as u8)
            .collect();
        let rgba_bytes: Vec<u8> = (0usize..16 * 16 * 4)
            .map(|i| (i.wrapping_mul(13).wrapping_add(7)) as u8)
            .collect();

        let ctrl = BakeControl::new();
        let pack_uncomp = packs_dir.join("uncomp.pgtx");
        bake_archive_from_inputs(
            archive_id,
            [0x11; 32],
            &[BakeTextureInput {
                entry_hash: 0x1001,
                mip_level: 0,
                array_slice: 0,
                dxgi_format: 71, // BC1_UNORM
                width: 32,
                height: 32,
                depth: 1,
                src_row_pitch: 0,
                encoding: SourceEncoding::LinearRaw,
                raw_bytes: bc1_bytes.clone(),
            }],
            &pack_uncomp,
            PgtxCodec::Uncompressed,
            true,
            2,
            &ctrl,
        )
        .unwrap();

        let archive_id_z = archive_id_from_name("gpu_fallback_zlib.ptxs");
        let pack_zlib = packs_dir.join("zlib.pgtx");
        bake_archive_from_inputs(
            archive_id_z,
            [0x22; 32],
            &[BakeTextureInput {
                entry_hash: 0x2002,
                mip_level: 2,
                array_slice: 0,
                dxgi_format: 28, // R8G8B8A8_UNORM
                width: 16,
                height: 16,
                depth: 1,
                src_row_pitch: 64,
                encoding: SourceEncoding::LinearRaw,
                raw_bytes: rgba_bytes.clone(),
            }],
            &pack_zlib,
            PgtxCodec::Zlib,
            true,
            2,
            &ctrl,
        )
        .unwrap();

        // With device=None (simulating absent dstorage.dll), engine activates OverlappedRebarFallback.
        let engine = HyperionStreamEngine::init_optional(Some(&packs_dir), None);
        assert!(engine.is_active());
        assert_eq!(engine.backend(), HyperionBackendKind::OverlappedRebarFallback);
        assert_eq!(engine.status().pack_count, 2);
        assert_eq!(engine.status().total_entries, 2);

        // Stream Uncompressed entry through ReBAR write-only BAR path (bounce + sfence).
        let (_, entry_bc1) = engine.lookup(PgtxKey::new(archive_id, 0x1001, 0)).unwrap();
        let mut bar_sim_buf = vec![0u8; entry_bc1.uncompressed_size as usize];
        let target_bar = FallbackMemoryTarget {
            write_ptr: bar_sim_buf.as_mut_ptr(),
            capacity: bar_sim_buf.len(),
            is_rebar_gpu_upload: true,
        };
        // SAFETY: `bar_sim_buf` owns `capacity` writable bytes.
        let written = unsafe {
            engine
                .stream_entry_overlapped_to_memory(PgtxKey::new(archive_id, 0x1001, 0), &target_bar)
                .unwrap()
                .unwrap()
        };
        assert_eq!(written, 8 * 256); // 8 block rows * 256-byte row pitch
        for row in 0..8usize {
            assert_eq!(
                &bar_sim_buf[row * 256..row * 256 + 64],
                &bc1_bytes[row * 64..(row + 1) * 64]
            );
        }

        // Stream Zlib entry through standard staging path.
        let (_, entry_rgba) = engine
            .lookup(PgtxKey::new(archive_id_z, 0x2002, 2))
            .unwrap();
        let mut staging_buf = vec![0u8; entry_rgba.uncompressed_size as usize];
        let target_stage = FallbackMemoryTarget {
            write_ptr: staging_buf.as_mut_ptr(),
            capacity: staging_buf.len(),
            is_rebar_gpu_upload: false,
        };
        // SAFETY: `staging_buf` owns `capacity` writable bytes.
        let written_z = unsafe {
            engine
                .stream_entry_overlapped_to_memory(
                    PgtxKey::new(archive_id_z, 0x2002, 2),
                    &target_stage,
                )
                .unwrap()
                .unwrap()
        };
        assert_eq!(written_z, 16 * 256);
        for row in 0..16usize {
            assert_eq!(
                &staging_buf[row * 256..row * 256 + 64],
                &rgba_bytes[row * 64..(row + 1) * 64]
            );
        }

        let st = engine.status();
        assert_eq!(st.fallback_hits, 2);
        assert_eq!(st.requests_submitted, 2);
        assert_eq!(st.errors, 0);

        let _ = fs::remove_dir_all(&root);
    }

    // --- Mock COM vtable integration test verifying every DirectStorage vtable slot ---

    struct MockState {
        staging_size: AtomicU32,
        opened_files: AtomicU32,
        enqueued_requests: Mutex<Vec<(u8, u64, u64, u32)>>,
        signaled_fence: AtomicU64,
        submitted_count: AtomicU32,
        status_enqueued: AtomicBool,
        closed_queue: AtomicBool,
        closed_file: AtomicBool,
    }

    static MOCK_STATE: std::sync::LazyLock<MockState> = std::sync::LazyLock::new(|| MockState {
        staging_size: AtomicU32::new(0),
        opened_files: AtomicU32::new(0),
        enqueued_requests: Mutex::new(Vec::new()),
        signaled_fence: AtomicU64::new(0),
        submitted_count: AtomicU32::new(0),
        status_enqueued: AtomicBool::new(false),
        closed_queue: AtomicBool::new(false),
        closed_file: AtomicBool::new(false),
    });

    #[repr(C)]
    struct MockFactory {
        vtbl: *const IDStorageFactoryVtbl,
    }
    unsafe impl Sync for MockFactory {}
    #[repr(C)]
    struct MockFile {
        vtbl: *const IDStorageFileVtbl,
    }
    #[repr(C)]
    struct MockStatus {
        vtbl: *const IDStorageStatusArrayVtbl,
    }
    #[repr(C)]
    struct MockQueue2 {
        vtbl: *const IDStorageQueue2Vtbl,
    }

    unsafe extern "system" fn mock_factory_qi(
        this: *mut IDStorageFactory,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if unsafe { *riid } == IID_IDSTORAGE_FACTORY {
            unsafe { *ppv = this.cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn mock_factory_addref(_: *mut IDStorageFactory) -> u32 {
        1
    }
    unsafe extern "system" fn mock_factory_release(_: *mut IDStorageFactory) -> u32 {
        0
    }
    unsafe extern "system" fn mock_factory_create_queue(
        _: *mut IDStorageFactory,
        desc: *const DStorageQueueDesc,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        let d = unsafe { *desc };
        assert_eq!(d.source_type, DSTORAGE_REQUEST_SOURCE_FILE);
        assert!(d.capacity >= DSTORAGE_MIN_QUEUE_CAPACITY);
        if unsafe { *riid } == IID_IDSTORAGE_QUEUE1 {
            let boxed = Box::new(MockQueue2 {
                vtbl: &MOCK_QUEUE2_VTBL,
            });
            unsafe { *ppv = Box::into_raw(boxed).cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn mock_factory_open_file(
        _: *mut IDStorageFactory,
        _path: *const u16,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if unsafe { *riid } == IID_IDSTORAGE_FILE {
            MOCK_STATE.opened_files.fetch_add(1, Ordering::Relaxed);
            let boxed = Box::new(MockFile {
                vtbl: &MOCK_FILE_VTBL,
            });
            unsafe { *ppv = Box::into_raw(boxed).cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn mock_factory_create_status(
        _: *mut IDStorageFactory,
        _cap: u32,
        _name: *const c_char,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if unsafe { *riid } == IID_IDSTORAGE_STATUS_ARRAY {
            let boxed = Box::new(MockStatus {
                vtbl: &MOCK_STATUS_VTBL,
            });
            unsafe { *ppv = Box::into_raw(boxed).cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn mock_factory_debug(_: *mut IDStorageFactory, _: u32) {}
    unsafe extern "system" fn mock_factory_staging(
        _: *mut IDStorageFactory,
        size: u32,
    ) -> HRESULT {
        MOCK_STATE.staging_size.store(size, Ordering::Relaxed);
        S_OK
    }

    static MOCK_FACTORY_VTBL: IDStorageFactoryVtbl = IDStorageFactoryVtbl {
        query_interface: mock_factory_qi,
        add_ref: mock_factory_addref,
        release: mock_factory_release,
        create_queue: mock_factory_create_queue,
        open_file: mock_factory_open_file,
        create_status_array: mock_factory_create_status,
        set_debug_flags: mock_factory_debug,
        set_staging_buffer_size: mock_factory_staging,
    };

    unsafe extern "system" fn mock_file_qi(
        _: *mut IDStorageFile,
        _: *const Guid,
        _: *mut *mut c_void,
    ) -> HRESULT {
        E_NOINTERFACE
    }
    unsafe extern "system" fn mock_file_addref(_: *mut IDStorageFile) -> u32 {
        1
    }
    unsafe extern "system" fn mock_file_release(this: *mut IDStorageFile) -> u32 {
        drop(unsafe { Box::from_raw(this.cast::<MockFile>()) });
        0
    }
    unsafe extern "system" fn mock_file_close(_: *mut IDStorageFile) {
        MOCK_STATE.closed_file.store(true, Ordering::Relaxed);
    }
    unsafe extern "system" fn mock_file_info(
        _: *mut IDStorageFile,
        _: *mut BY_HANDLE_FILE_INFORMATION,
    ) -> HRESULT {
        S_OK
    }

    static MOCK_FILE_VTBL: IDStorageFileVtbl = IDStorageFileVtbl {
        query_interface: mock_file_qi,
        add_ref: mock_file_addref,
        release: mock_file_release,
        close: mock_file_close,
        get_file_information: mock_file_info,
    };

    unsafe extern "system" fn mock_status_qi(
        _: *mut IDStorageStatusArray,
        _: *const Guid,
        _: *mut *mut c_void,
    ) -> HRESULT {
        E_NOINTERFACE
    }
    unsafe extern "system" fn mock_status_addref(_: *mut IDStorageStatusArray) -> u32 {
        1
    }
    unsafe extern "system" fn mock_status_release(this: *mut IDStorageStatusArray) -> u32 {
        drop(unsafe { Box::from_raw(this.cast::<MockStatus>()) });
        0
    }
    unsafe extern "system" fn mock_status_complete(
        _: *mut IDStorageStatusArray,
        _index: u32,
    ) -> bool {
        MOCK_STATE.submitted_count.load(Ordering::Relaxed) > 0
    }
    unsafe extern "system" fn mock_status_hr(_: *mut IDStorageStatusArray, _index: u32) -> HRESULT {
        S_OK
    }

    static MOCK_STATUS_VTBL: IDStorageStatusArrayVtbl = IDStorageStatusArrayVtbl {
        query_interface: mock_status_qi,
        add_ref: mock_status_addref,
        release: mock_status_release,
        is_complete: mock_status_complete,
        get_hresult: mock_status_hr,
    };

    unsafe extern "system" fn mock_queue_qi(
        this: *mut IDStorageQueue1,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if unsafe { *riid } == IID_IDSTORAGE_QUEUE2 {
            // Allocate separate handle for Queue2 ref so Drop releases both cleanly.
            let boxed = Box::new(MockQueue2 {
                vtbl: &MOCK_QUEUE2_VTBL,
            });
            let _ = this;
            unsafe { *ppv = Box::into_raw(boxed).cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }
    unsafe extern "system" fn mock_queue_addref(_: *mut IDStorageQueue1) -> u32 {
        1
    }
    unsafe extern "system" fn mock_queue_release(this: *mut IDStorageQueue1) -> u32 {
        drop(unsafe { Box::from_raw(this.cast::<MockQueue2>()) });
        0
    }
    unsafe extern "system" fn mock_queue_enqueue_req(
        _: *mut IDStorageQueue1,
        req: *const DStorageRequest,
    ) {
        let r = unsafe { *req };
        MOCK_STATE.enqueued_requests.lock().unwrap().push((
            r.options.compression_format,
            r.options.destination_type(),
            unsafe { r.source.file.offset },
            r.uncompressed_size,
        ));
    }
    unsafe extern "system" fn mock_queue_enqueue_status(
        _: *mut IDStorageQueue1,
        _: *mut IDStorageStatusArray,
        _: u32,
    ) {
        MOCK_STATE.status_enqueued.store(true, Ordering::Relaxed);
    }
    unsafe extern "system" fn mock_queue_enqueue_signal(
        _: *mut IDStorageQueue1,
        _: *mut c_void,
        value: u64,
    ) {
        MOCK_STATE.signaled_fence.store(value, Ordering::Relaxed);
    }
    unsafe extern "system" fn mock_queue_submit(_: *mut IDStorageQueue1) {
        MOCK_STATE.submitted_count.fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn mock_queue_cancel(_: *mut IDStorageQueue1, _: u64, _: u64) {}
    unsafe extern "system" fn mock_queue_close(_: *mut IDStorageQueue1) {
        MOCK_STATE.closed_queue.store(true, Ordering::Relaxed);
    }
    unsafe extern "system" fn mock_queue_err_event(_: *mut IDStorageQueue1) -> HANDLE {
        ptr::null_mut()
    }
    unsafe extern "system" fn mock_queue_err_rec(_: *mut IDStorageQueue1, _: *mut c_void) {}
    unsafe extern "system" fn mock_queue_query(
        _: *mut IDStorageQueue1,
        info: *mut DStorageQueueInfo,
    ) {
        unsafe {
            (*info).empty_slot_count = 2047;
            (*info).request_count_until_auto_submit = 1024;
        }
    }
    unsafe extern "system" fn mock_queue_set_event(_: *mut IDStorageQueue1, _: HANDLE) {}
    unsafe extern "system" fn mock_queue2_comp_support(
        _: *mut IDStorageQueue2,
        format: u8,
    ) -> u32 {
        if format == DSTORAGE_COMPRESSION_FORMAT_GDEFLATE {
            DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED
                | DSTORAGE_COMPRESSION_SUPPORT_USES_COMPUTE_QUEUE
        } else {
            DSTORAGE_COMPRESSION_SUPPORT_NONE
        }
    }

    static MOCK_QUEUE2_VTBL: IDStorageQueue2Vtbl = IDStorageQueue2Vtbl {
        base: IDStorageQueue1Vtbl {
            query_interface: mock_queue_qi,
            add_ref: mock_queue_addref,
            release: mock_queue_release,
            enqueue_request: mock_queue_enqueue_req,
            enqueue_status: mock_queue_enqueue_status,
            enqueue_signal: mock_queue_enqueue_signal,
            submit: mock_queue_submit,
            cancel_requests_with_tag: mock_queue_cancel,
            close: mock_queue_close,
            get_error_event: mock_queue_err_event,
            retrieve_error_record: mock_queue_err_rec,
            query: mock_queue_query,
            enqueue_set_event: mock_queue_set_event,
        },
        get_compression_support: mock_queue2_comp_support,
    };

    unsafe extern "system" fn mock_get_factory(
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        static FACTORY: MockFactory = MockFactory {
            vtbl: &MOCK_FACTORY_VTBL,
        };
        if unsafe { *riid } == IID_IDSTORAGE_FACTORY {
            unsafe { *ppv = (&raw const FACTORY as *mut MockFactory).cast() };
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    #[test]
    fn directstorage_com_vtables_staging_gdeflate_and_batched_submit_work_end_to_end() {
        let rt = unsafe {
            DirectStorageRuntime::from_factory_fn(
                None,
                mock_get_factory,
                ptr::null_mut(),
                2048,
                DSTORAGE_STAGING_BUFFER_SIZE_32MB,
            )
            .expect("create mock DirectStorageRuntime")
        };

        assert_eq!(
            MOCK_STATE.staging_size.load(Ordering::Relaxed),
            DSTORAGE_STAGING_BUFFER_SIZE_32MB
        );
        assert!(rt.gdeflate_support().gpu_optimized);
        assert!(rt.gdeflate_support().uses_compute_queue);
        assert!(rt.gdeflate_support().has_gpu_acceleration());

        let entry = pegasus_hyperion::PgtxEntry {
            archive_id: 1,
            entry_hash: 2,
            payload_offset: 256,
            compressed_size: 4096,
            uncompressed_size: 8192,
            dxgi_format: 98,
            width: 64,
            height: 64,
            row_pitch: 256,
            slice_pitch: 8192,
            row_count: 16,
            mip_level: 0,
            array_slice: 0,
            depth: 1,
            codec: PgtxCodec::GDeflate as u8,
            layout_kind: 0,
        };
        let pack_path = PathBuf::from("synthetic_pack.pgtx");
        unsafe {
            rt.enqueue_texture_region_raw(
                &pack_path,
                &entry,
                0x1234 as *mut c_void,
                0,
                D3d12Box::full(64, 64, 1),
                0xCAFE,
                None,
            )
            .unwrap();
        }
        assert!(rt.enqueue_status(0));
        assert_eq!(rt.poll_status(0), None);
        assert_eq!(rt.query_info().empty_slot_count, 2047);

        unsafe {
            rt.signal_and_submit_raw(0x5678 as *mut c_void, 42);
        }
        assert_eq!(rt.poll_status(0), Some(S_OK));
        assert_eq!(MOCK_STATE.signaled_fence.load(Ordering::Relaxed), 42);
        assert_eq!(MOCK_STATE.opened_files.load(Ordering::Relaxed), 1);

        let reqs = MOCK_STATE.enqueued_requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0],
            (
                DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
                DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
                256,
                8192
            )
        );
        drop(reqs);
        drop(rt);
        assert!(MOCK_STATE.closed_file.load(Ordering::Relaxed));
        assert!(MOCK_STATE.closed_queue.load(Ordering::Relaxed));
    }
}
