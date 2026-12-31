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

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, OsStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use pegasus_hyperion::{
    DsCodecInstance, DsCodecModule, PackStore, PgtxCodec, PgtxEntry, PgtxKey, PgtxPack,
    archive_id_from_name,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, ID3D12Device, ID3D12Fence,
    ID3D12Resource,
};
use windows::core::Interface;
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_IO_PENDING, FALSE, FreeLibrary, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
    WAIT_OBJECT_0,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS,
    FILE_GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, ReadFile,
};
use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LoadLibraryExW, LoadLibraryW,
};
use windows_sys::Win32::System::Threading::{
    CreateEventW, INFINITE, ResetEvent, WaitForSingleObject,
};

use crate::bar_memory;
use crate::mips::{
    DrainStep, HyperionCheckPair, JobGateGuard, Piece, content_hash, copyable, layers,
};
use crate::texevents::{self, FirstNeed, LevelShape, RegistryTexture};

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
    /// `E_DSTORAGE_STAGING_BUFFER_LOCKED` (`0x8924_0010`).
    pub const E_DSTORAGE_STAGING_BUFFER_LOCKED: HRESULT = -0x76DB_FFF0;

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
    /// `IDStorageFactory1` IID (`1e0da17e-b6d9-4c17-91b0-e57ae9bda12e`, DirectStorage `1.4.0`).
    pub const IID_IDSTORAGE_FACTORY1: Guid = Guid::from_parts(
        0x1E0D_A17E,
        0xB6D9,
        0x4C17,
        [0x91, 0xB0, 0xE5, 0x7A, 0xE9, 0xBD, 0xA1, 0x2E],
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

    /// `DSTORAGE_QUEUE_DESC1` binary layout (`40` bytes on x64 Windows, DirectStorage `1.4.0`).
    #[derive(Debug, Clone, Copy)]
    #[repr(C)]
    pub struct DStorageQueueDesc1 {
        pub source_type: u64,
        pub capacity: u16,
        pub priority: i8,
        pub name: *const c_char,
        pub device: *mut c_void,
        pub compression_format: u8,
        pub uses_gacl_shuffle_transform: i32,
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

    /// Maximum Windows path length (`MAX_PATH = 260`) used by `DSTORAGE_ERROR_PARAMETERS_REQUEST`.
    pub const DSTORAGE_MAX_PATH: usize = 260;
    /// Maximum stored request name length (`DSTORAGE_REQUEST_MAX_NAME = 64`).
    pub const DSTORAGE_REQUEST_MAX_NAME: usize = 64;

    /// `DSTORAGE_COMMAND_TYPE` discriminants (`INT32`).
    pub const DSTORAGE_COMMAND_TYPE_NONE: i32 = -1;
    pub const DSTORAGE_COMMAND_TYPE_REQUEST: i32 = 0;
    pub const DSTORAGE_COMMAND_TYPE_STATUS: i32 = 1;
    pub const DSTORAGE_COMMAND_TYPE_SIGNAL: i32 = 2;
    pub const DSTORAGE_COMMAND_TYPE_EVENT: i32 = 3;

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

    /// `DSTORAGE_ERROR_PARAMETERS_REQUEST` binary layout (`688` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageErrorParametersRequest {
        pub filename: [u16; DSTORAGE_MAX_PATH],
        pub request_name: [c_char; DSTORAGE_REQUEST_MAX_NAME],
        pub request: DStorageRequest,
    }

    /// `DSTORAGE_ERROR_PARAMETERS_STATUS` binary layout (`16` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageErrorParametersStatus {
        pub status_array: *mut IDStorageStatusArray,
        pub index: u32,
    }

    /// `DSTORAGE_ERROR_PARAMETERS_SIGNAL` binary layout (`16` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageErrorParametersSignal {
        pub fence: *mut c_void,
        pub value: u64,
    }

    /// `DSTORAGE_ERROR_PARAMETERS_EVENT` binary layout (`8` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageErrorParametersEvent {
        pub handle: HANDLE,
    }

    /// Union payload inside `DSTORAGE_ERROR_FIRST_FAILURE` (`688` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub union DStorageErrorFirstFailurePayload {
        pub request: DStorageErrorParametersRequest,
        pub status: DStorageErrorParametersStatus,
        pub signal: DStorageErrorParametersSignal,
        pub event: DStorageErrorParametersEvent,
    }

    /// `DSTORAGE_ERROR_FIRST_FAILURE` binary layout (`696` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageErrorFirstFailure {
        pub hresult: HRESULT,
        pub command_type: i32,
        pub payload: DStorageErrorFirstFailurePayload,
    }

    /// `DSTORAGE_ERROR_RECORD` binary layout (`704` bytes on x64 Windows).
    #[derive(Clone, Copy)]
    #[repr(C)]
    pub struct DStorageErrorRecord {
        pub failure_count: u32,
        pub first_failure: DStorageErrorFirstFailure,
    }

    // Compile-time ABI size and field-offset locks against MSVC x64 `dstorage.h`.
    const _: () = {
        assert!(size_of::<DStorageQueueDesc>() == 32);
        assert!(std::mem::offset_of!(DStorageQueueDesc, source_type) == 0);
        assert!(std::mem::offset_of!(DStorageQueueDesc, capacity) == 8);
        assert!(std::mem::offset_of!(DStorageQueueDesc, priority) == 10);
        assert!(std::mem::offset_of!(DStorageQueueDesc, name) == 16);
        assert!(std::mem::offset_of!(DStorageQueueDesc, device) == 24);

        assert!(size_of::<DStorageQueueDesc1>() == 40);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, source_type) == 0);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, capacity) == 8);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, priority) == 10);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, name) == 16);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, device) == 24);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, compression_format) == 32);
        assert!(std::mem::offset_of!(DStorageQueueDesc1, uses_gacl_shuffle_transform) == 36);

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

        assert!(size_of::<DStorageErrorParametersRequest>() == 688);
        assert!(std::mem::offset_of!(DStorageErrorParametersRequest, filename) == 0);
        assert!(std::mem::offset_of!(DStorageErrorParametersRequest, request_name) == 520);
        assert!(std::mem::offset_of!(DStorageErrorParametersRequest, request) == 584);
        assert!(size_of::<DStorageErrorParametersStatus>() == 16);
        assert!(size_of::<DStorageErrorParametersSignal>() == 16);
        assert!(size_of::<DStorageErrorParametersEvent>() == 8);
        assert!(size_of::<DStorageErrorFirstFailurePayload>() == 688);
        assert!(size_of::<DStorageErrorFirstFailure>() == 696);
        assert!(std::mem::offset_of!(DStorageErrorFirstFailure, hresult) == 0);
        assert!(std::mem::offset_of!(DStorageErrorFirstFailure, command_type) == 4);
        assert!(std::mem::offset_of!(DStorageErrorFirstFailure, payload) == 8);
        assert!(size_of::<DStorageErrorRecord>() == 704);
        assert!(std::mem::offset_of!(DStorageErrorRecord, failure_count) == 0);
        assert!(std::mem::offset_of!(DStorageErrorRecord, first_failure) == 8);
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
        pub set_debug_flags: unsafe extern "system" fn(this: *mut IDStorageFactory, flags: u32),
        pub set_staging_buffer_size:
            unsafe extern "system" fn(this: *mut IDStorageFactory, size: u32) -> HRESULT,
    }

    #[repr(C)]
    pub struct IDStorageFactory1 {
        pub vtbl: *const IDStorageFactory1Vtbl,
    }

    #[repr(C)]
    pub struct IDStorageFactory1Vtbl {
        pub base: IDStorageFactoryVtbl,
        // IDStorageFactory1 (slot 8, DirectStorage 1.4.0)
        pub create_queue1: unsafe extern "system" fn(
            this: *mut IDStorageFactory1,
            desc: *const DStorageQueueDesc1,
            riid: *const Guid,
            ppv: *mut *mut c_void,
        ) -> HRESULT,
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
        pub enqueue_request:
            unsafe extern "system" fn(this: *mut IDStorageQueue1, request: *const DStorageRequest),
        pub enqueue_status: unsafe extern "system" fn(
            this: *mut IDStorageQueue1,
            status_array: *mut IDStorageStatusArray,
            index: u32,
        ),
        pub enqueue_signal:
            unsafe extern "system" fn(this: *mut IDStorageQueue1, fence: *mut c_void, value: u64),
        pub submit: unsafe extern "system" fn(this: *mut IDStorageQueue1),
        pub cancel_requests_with_tag:
            unsafe extern "system" fn(this: *mut IDStorageQueue1, mask: u64, value: u64),
        pub close: unsafe extern "system" fn(this: *mut IDStorageQueue1),
        pub get_error_event: unsafe extern "system" fn(this: *mut IDStorageQueue1) -> HANDLE,
        pub retrieve_error_record:
            unsafe extern "system" fn(this: *mut IDStorageQueue1, record: *mut DStorageErrorRecord),
        pub query:
            unsafe extern "system" fn(this: *mut IDStorageQueue1, info: *mut DStorageQueueInfo),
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
        pub get_compression_support:
            unsafe extern "system" fn(this: *mut IDStorageQueue2, format: u8) -> u32,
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
    pub zstd: GDeflateSupport,
    pub pack_count: usize,
    pub total_entries: u64,
    pub requests_submitted: u64,
    pub bytes_streamed: u64,
    pub dstorage_hits: u64,
    pub fallback_hits: u64,
    pub misses: u64,
    pub errors: u64,
    pub check_ok: u64,
    pub check_mismatches: u64,
}

#[derive(Default)]
struct HyperionCounters {
    requests_submitted: AtomicU64,
    bytes_streamed: AtomicU64,
    dstorage_hits: AtomicU64,
    fallback_hits: AtomicU64,
    misses: AtomicU64,
    errors: AtomicU64,
    check_ok: AtomicU64,
    check_mismatches: AtomicU64,
}

/// Maps a `.pgtx` entry codec to the Windows `DSTORAGE_COMPRESSION_FORMAT` discriminant.
/// Maps a `.pgpc` geometry piece codec to the Windows `DSTORAGE_COMPRESSION_FORMAT` discriminant.
#[must_use]
pub const fn dstorage_compression_for_pgpc_codec(codec: pegasus_hyperion::PgpcCodec) -> u8 {
    match codec {
        pegasus_hyperion::PgpcCodec::Raw => DSTORAGE_COMPRESSION_FORMAT_NONE,
        pegasus_hyperion::PgpcCodec::GDeflate => DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
        pegasus_hyperion::PgpcCodec::Zstd => DSTORAGE_COMPRESSION_FORMAT_ZSTD,
    }
}

/// Returns `None` for codecs (`Zlib`) that DirectStorage does not natively decompress.
#[must_use]
pub const fn dstorage_compression_for_codec(codec: PgtxCodec) -> Option<u8> {
    match codec {
        PgtxCodec::Uncompressed => Some(DSTORAGE_COMPRESSION_FORMAT_NONE),
        PgtxCodec::GDeflate => Some(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE),
        PgtxCodec::Zstd => Some(DSTORAGE_COMPRESSION_FORMAT_ZSTD),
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

/// Owned Win32 `HMODULE` for `dstorage.dll` (plus optional pre-loaded sibling `dstoragecore.dll`)
/// and resolved `DStorageGetFactory`.
struct DynamicDStorageModule {
    module: windows_sys::Win32::Foundation::HMODULE,
    core_module: Option<windows_sys::Win32::Foundation::HMODULE>,
    get_factory: FnDStorageGetFactory,
}

// SAFETY: Win32 module handles and resolved export pointers are process-wide immutable values.
unsafe impl Send for DynamicDStorageModule {}
unsafe impl Sync for DynamicDStorageModule {}

impl Drop for DynamicDStorageModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: Valid module handle returned by `LoadLibraryW` / `LoadLibraryExW`.
            unsafe {
                FreeLibrary(self.module);
            }
        }
        if let Some(core) = self.core_module
            && !core.is_null()
        {
            // SAFETY: Valid sibling `dstoragecore.dll` module handle.
            unsafe {
                FreeLibrary(core);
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
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(custom) = pegasus_core::env::var_os("PEGASUS_DSTORAGE_DLL")
        && !custom.is_empty()
    {
        candidates.push(PathBuf::from(custom));
    }
    if let Ok(bin_dir) = pegasus_core::runtime_bin_dir() {
        let local = bin_dir.join("dstorage.dll");
        if local.is_file() && !candidates.contains(&local) {
            candidates.push(local);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let local = dir.join("dstorage.dll");
        if local.is_file() && !candidates.contains(&local) {
            candidates.push(local);
        }
    }
    // Standard Windows DLL search path fallback.
    candidates.push(PathBuf::from("dstorage.dll"));

    for candidate in candidates {
        // Pre-load sibling `dstoragecore.dll` if present beside `dstorage.dll`, because
        // `dstorage.dll` loads `dstoragecore.dll` dynamically when creating factory/codecs.
        let core_module = candidate
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|dir| dir.join("dstoragecore.dll"))
            .filter(|p| p.is_file())
            .map(|p| {
                let core_wide = to_wide_nul(p.as_os_str());
                // SAFETY: `core_wide` is NUL-terminated UTF-16.
                unsafe {
                    LoadLibraryExW(
                        core_wide.as_ptr(),
                        ptr::null_mut(),
                        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                    )
                }
            })
            .filter(|h| !h.is_null());

        let wide = to_wide_nul(candidate.as_os_str());
        // Include DLL directory so sibling `dstoragecore.dll` resolves cleanly from custom paths.
        let module = if candidate.is_absolute() {
            // SAFETY: `wide` is NUL-terminated UTF-16.
            let h = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
                )
            };
            if !h.is_null() {
                h
            } else {
                // SAFETY: Fallback to standard LoadLibraryW.
                unsafe { LoadLibraryW(wide.as_ptr()) }
            }
        } else {
            // SAFETY: `wide` is NUL-terminated UTF-16.
            unsafe { LoadLibraryW(wide.as_ptr()) }
        };
        if module.is_null() {
            if let Some(core) = core_module {
                // SAFETY: Release pre-loaded sibling handle on failure.
                unsafe {
                    FreeLibrary(core);
                }
            }
            continue;
        }
        let proc_name = c"DStorageGetFactory";
        // SAFETY: `module` is a live HMODULE and `proc_name` is a static NUL-terminated ASCII name.
        let sym = unsafe { GetProcAddress(module, proc_name.as_ptr().cast::<u8>()) };
        let Some(func_ptr) = sym else {
            // SAFETY: Release library that does not export `DStorageGetFactory`.
            unsafe {
                FreeLibrary(module);
                if let Some(core) = core_module {
                    FreeLibrary(core);
                }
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
            core_module,
            get_factory,
        });
    }
    None
}

/// Process-wide cached `dstorage.dll` loader so texture streaming (`hyperion_dstorage`)
/// and optional geometry pieces (`hyperion_pieces`) share the exact same loaded DLL and
/// singleton `IDStorageFactory` without loading `dstorage.dll` twice.
static SHARED_DSTORAGE_MODULE: OnceLock<Option<Arc<DynamicDStorageModule>>> = OnceLock::new();
/// Tracks whether `IDStorageFactory::SetStagingBufferSize` has already been invoked on the
/// process-wide singleton `IDStorageFactory` (subsequent calls after queue creation return
/// `E_DSTORAGE_STAGING_BUFFER_LOCKED`).
static STAGING_BUFFER_CONFIGURED: AtomicBool = AtomicBool::new(false);

fn load_shared_dstorage_dll() -> Option<Arc<DynamicDStorageModule>> {
    // Allow explicit test override via `PEGASUS_DSTORAGE_DLL` even if an earlier test probed
    // without the env var set; otherwise cache the loaded module process-wide.
    if let Some(cached) = SHARED_DSTORAGE_MODULE.get()
        && let Some(module) = cached
    {
        return Some(Arc::clone(module));
    }
    if let Some(loaded) = load_dstorage_dll() {
        let arc = Arc::new(loaded);
        return match SHARED_DSTORAGE_MODULE.set(Some(Arc::clone(&arc))) {
            Ok(()) => Some(arc),
            Err(_) => SHARED_DSTORAGE_MODULE
                .get()
                .and_then(|o| o.as_ref().map(Arc::clone))
                .or(Some(arc)),
        };
    }
    None
}

/// Bookkeeping entry for an in-flight asynchronous DirectStorage batch carrying an
/// `IDStorageStatusArray` completion slot.
#[derive(Debug, Clone, Copy)]
struct PendingAsyncStatus {
    slot: u32,
    is_zstd: bool,
    fence_value: u64,
}

/// Probes whether `dstorage.dll` exporting `DStorageGetFactory` is loadable on this PC.
#[must_use]
pub fn probe_dstorage_dll_available() -> bool {
    load_shared_dstorage_dll().is_some()
}

/// Safe RAII wrapper around live Windows PC DirectStorage COM objects (1.0–1.4.0).
pub struct DirectStorageRuntime {
    _module: Option<Arc<DynamicDStorageModule>>,
    factory: *mut IDStorageFactory,
    queue: *mut IDStorageQueue1,
    queue2: *mut IDStorageQueue2,
    zstd_queue: *mut IDStorageQueue1,
    zstd_queue2: *mut IDStorageQueue2,
    status_array: *mut IDStorageStatusArray,
    status_capacity: u32,
    status_slot_mask: AtomicU64,
    pending_async_status: Mutex<Vec<PendingAsyncStatus>>,
    staging_buffer_bytes: u32,
    gdeflate: GDeflateSupport,
    zstd: GDeflateSupport,
    fence: Option<ID3D12Fence>,
    fence_seq: AtomicU64,
    zstd_fence: Option<ID3D12Fence>,
    zstd_fence_seq: AtomicU64,
    submit_lock: Mutex<()>,
    open_files: Mutex<HashMap<PathBuf, *mut IDStorageFile>>,
}

// SAFETY: DirectStorage COM interfaces (`IDStorageFactory`, `IDStorageFile`, `IDStorageQueue1/2`,
// `IDStorageStatusArray`) are free-threaded; mutable maps and queue submit sequences are mutex-guarded.
unsafe impl Send for DirectStorageRuntime {}
unsafe impl Sync for DirectStorageRuntime {}

impl DirectStorageRuntime {
    /// Initializes DirectStorage from `dstorage.dll` bound to `device` with a `32 MiB` staging buffer.
    pub fn try_create(
        device: &ID3D12Device,
        queue_capacity: u16,
        staging_bytes: u32,
    ) -> anyhow::Result<Self> {
        Self::try_create_named(
            device,
            queue_capacity,
            staging_bytes,
            c"PegasusVI-Hyperion-GPU",
            c"PegasusVI-Hyperion-Zstd",
        )
    }

    /// Initializes a dedicated DirectStorage runtime reusing the process-wide loaded
    /// `dstorage.dll` factory with custom debug queue labels (used by `hyperion_pieces`).
    pub(crate) fn try_create_named(
        device: &ID3D12Device,
        queue_capacity: u16,
        staging_bytes: u32,
        queue_name: &CStr,
        zstd_queue_name: &CStr,
    ) -> anyhow::Result<Self> {
        let module = load_shared_dstorage_dll()
            .ok_or_else(|| anyhow::anyhow!("dstorage.dll not found on system"))?;
        let get_factory = module.get_factory;
        // SAFETY: `device` is a live D3D12 device creating unsignaled fences (one per queue).
        let fence = unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
        let zstd_fence =
            unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
        // SAFETY: `device.as_raw()` is a live COM `ID3D12Device*` kept valid by host D3D12.
        unsafe {
            Self::from_factory_fn_named(
                Some(module),
                get_factory,
                device.as_raw(),
                fence,
                zstd_fence,
                queue_capacity,
                staging_bytes,
                queue_name,
                zstd_queue_name,
            )
        }
    }

    /// Constructs a [`DirectStorageRuntime`] from any `DStorageGetFactory` entry point.
    ///
    /// # Safety
    /// `get_factory` must return a valid COM `IDStorageFactory`, and `d3d12_device_raw`
    /// must be either a valid `ID3D12Device*` or a mock pointer accepted by a test factory.
    #[cfg_attr(not(test), allow(dead_code))]
    unsafe fn from_factory_fn(
        module: Option<Arc<DynamicDStorageModule>>,
        get_factory: FnDStorageGetFactory,
        d3d12_device_raw: *mut c_void,
        fence: Option<ID3D12Fence>,
        zstd_fence: Option<ID3D12Fence>,
        queue_capacity: u16,
        staging_bytes: u32,
    ) -> anyhow::Result<Self> {
        // SAFETY: Delegates directly to `from_factory_fn_named` with default labels.
        unsafe {
            Self::from_factory_fn_named(
                module,
                get_factory,
                d3d12_device_raw,
                fence,
                zstd_fence,
                queue_capacity,
                staging_bytes,
                c"PegasusVI-Hyperion-GPU",
                c"PegasusVI-Hyperion-Zstd",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn from_factory_fn_named(
        module: Option<Arc<DynamicDStorageModule>>,
        get_factory: FnDStorageGetFactory,
        d3d12_device_raw: *mut c_void,
        fence: Option<ID3D12Fence>,
        zstd_fence: Option<ID3D12Fence>,
        queue_capacity: u16,
        staging_bytes: u32,
        queue_name: &CStr,
        zstd_name: &CStr,
    ) -> anyhow::Result<Self> {
        let mut factory_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Caller promises valid `get_factory`.
        let hr = unsafe { get_factory(&IID_IDSTORAGE_FACTORY, &mut factory_raw) };
        if hr < 0 || factory_raw.is_null() {
            anyhow::bail!("DStorageGetFactory failed with HRESULT {hr:#010x}");
        }
        let factory = factory_raw.cast::<IDStorageFactory>();

        let clamped_staging = staging_bytes.max(1 << 20);
        // Real `dstorage.dll` shares one process-wide singleton `IDStorageFactory`; configure the
        // staging buffer size once so mounting both `.pgtx` and `.pgpc` never emits a spurious
        // `E_DSTORAGE_STAGING_BUFFER_LOCKED` warning. Mock unit-test factories (`module.is_none()`)
        // always receive the call so mock assertions stay deterministic.
        let should_configure_staging = module.is_none()
            || STAGING_BUFFER_CONFIGURED
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        if should_configure_staging {
            // SAFETY: Live `IDStorageFactory` pointer with valid vtable.
            let stage_hr =
                unsafe { ((*(*factory).vtbl).set_staging_buffer_size)(factory, clamped_staging) };
            if stage_hr < 0 {
                if stage_hr == E_DSTORAGE_STAGING_BUFFER_LOCKED {
                    tracing::debug!(
                        staging_mb = clamped_staging >> 20,
                        "hyperion: DirectStorage factory staging buffer already configured"
                    );
                } else {
                    if module.is_some() {
                        STAGING_BUFFER_CONFIGURED.store(false, Ordering::Release);
                    }
                    tracing::warn!(
                        hr = format_args!("{stage_hr:#010x}"),
                        staging_mb = clamped_staging >> 20,
                        "hyperion: IDStorageFactory::SetStagingBufferSize returned non-OK HRESULT"
                    );
                }
            }
        }

        let clamped_cap =
            queue_capacity.clamp(DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_MAX_QUEUE_CAPACITY);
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
        let (queue2, gdeflate, fallback_zstd) = if q2_hr >= 0 && !queue2_raw.is_null() {
            let q2 = queue2_raw.cast::<IDStorageQueue2>();
            // SAFETY: Live `IDStorageQueue2` interface.
            let gdef_bits = unsafe {
                ((*(*q2).vtbl).get_compression_support)(q2, DSTORAGE_COMPRESSION_FORMAT_GDEFLATE)
            };
            let zstd_bits = unsafe {
                ((*(*q2).vtbl).get_compression_support)(q2, DSTORAGE_COMPRESSION_FORMAT_ZSTD)
            };
            (
                q2,
                GDeflateSupport::from_flags(gdef_bits),
                GDeflateSupport::from_flags(zstd_bits),
            )
        } else {
            (
                ptr::null_mut(),
                GDeflateSupport::default(),
                GDeflateSupport::default(),
            )
        };

        // DirectStorage 1.4.0+: Zstd requests require a queue created via IDStorageFactory1::CreateQueue1.
        let mut zstd_queue: *mut IDStorageQueue1 = ptr::null_mut();
        let mut zstd_queue2: *mut IDStorageQueue2 = ptr::null_mut();
        let mut zstd = fallback_zstd;

        let mut factory1_raw: *mut c_void = ptr::null_mut();
        // SAFETY: QueryInterface for optional IDStorageFactory1 on live `factory`.
        let f1_hr = unsafe {
            ((*(*factory).vtbl).query_interface)(
                factory,
                &IID_IDSTORAGE_FACTORY1,
                &mut factory1_raw,
            )
        };
        if f1_hr >= 0 && !factory1_raw.is_null() {
            let factory1 = factory1_raw.cast::<IDStorageFactory1>();
            let qdesc1 = DStorageQueueDesc1 {
                source_type: DSTORAGE_REQUEST_SOURCE_FILE,
                capacity: clamped_cap,
                priority: DSTORAGE_PRIORITY_HIGH,
                name: zstd_name.as_ptr(),
                device: d3d12_device_raw,
                compression_format: DSTORAGE_COMPRESSION_FORMAT_ZSTD,
                uses_gacl_shuffle_transform: 0,
            };
            let mut zq_raw: *mut c_void = ptr::null_mut();
            // SAFETY: Live `factory1` and valid `DStorageQueueDesc1`.
            let zhr = unsafe {
                ((*(*factory1).vtbl).create_queue1)(
                    factory1,
                    &qdesc1,
                    &IID_IDSTORAGE_QUEUE1,
                    &mut zq_raw,
                )
            };
            if zhr >= 0 && !zq_raw.is_null() {
                zstd_queue = zq_raw.cast::<IDStorageQueue1>();
                let mut zq2_raw: *mut c_void = ptr::null_mut();
                // SAFETY: QueryInterface on live `zstd_queue`.
                let zq2_hr = unsafe {
                    ((*(*zstd_queue).vtbl).query_interface)(
                        zstd_queue,
                        &IID_IDSTORAGE_QUEUE2,
                        &mut zq2_raw,
                    )
                };
                if zq2_hr >= 0 && !zq2_raw.is_null() {
                    zstd_queue2 = zq2_raw.cast::<IDStorageQueue2>();
                    // SAFETY: Live `IDStorageQueue2` interface.
                    let zstd_bits = unsafe {
                        ((*(*zstd_queue2).vtbl).get_compression_support)(
                            zstd_queue2,
                            DSTORAGE_COMPRESSION_FORMAT_ZSTD,
                        )
                    };
                    zstd = GDeflateSupport::from_flags(zstd_bits);
                }
            }
            // SAFETY: Release temporary `IDStorageFactory1` reference.
            unsafe {
                ((*(*factory1).vtbl).base.release)(factory1.cast());
            }
        }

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
            zstd_queue,
            zstd_queue2,
            status_array,
            status_capacity,
            status_slot_mask: AtomicU64::new(0),
            pending_async_status: Mutex::new(Vec::new()),
            staging_buffer_bytes: clamped_staging,
            gdeflate,
            zstd,
            fence,
            fence_seq: AtomicU64::new(0),
            zstd_fence,
            zstd_fence_seq: AtomicU64::new(0),
            submit_lock: Mutex::new(()),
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

    /// Reported DirectStorage `1.4.0` Zstd support capability.
    #[must_use]
    pub const fn zstd_support(&self) -> GDeflateSupport {
        self.zstd
    }

    /// Whether a dedicated DirectStorage `1.4.0` Zstd queue (`CreateQueue1`) was created.
    #[must_use]
    pub fn has_zstd_queue(&self) -> bool {
        !self.zstd_queue.is_null()
    }

    /// Whether this runtime owns a live D3D12 completion fence for synchronous worker waits.
    #[must_use]
    pub const fn has_live_fence(&self) -> bool {
        self.fence.is_some()
    }

    /// Returns independent `(submitted, completed)` fence watermarks for both
    /// the primary and optional Zstd DirectStorage queues (never summed).
    pub(crate) fn fence_watermarks(&self) -> DirectStorageFenceWatermarks {
        let mut out = DirectStorageFenceWatermarks::default();
        if let Some(fence) = self.fence.as_ref() {
            out.primary_submitted = self.fence_seq.load(Ordering::Acquire);
            // SAFETY: Plain read of live primary DirectStorage completion fence.
            out.primary_completed = unsafe { fence.GetCompletedValue() };
        }
        if let Some(zfence) = self.zstd_fence.as_ref() {
            out.zstd_submitted = self.zstd_fence_seq.load(Ordering::Acquire);
            // SAFETY: Plain read of live Zstd DirectStorage completion fence.
            out.zstd_completed = unsafe { zfence.GetCompletedValue() };
        }
        out
    }

    /// Selects the DirectStorage queue handling `codec`, or `None` if unsupported on GPU queues.
    #[must_use]
    fn queue_for_codec(&self, codec: PgtxCodec) -> Option<*mut IDStorageQueue1> {
        match codec {
            PgtxCodec::Uncompressed | PgtxCodec::GDeflate => Some(self.queue),
            PgtxCodec::Zstd => {
                (!self.zstd_queue.is_null() && self.zstd_fence.is_some()).then_some(self.zstd_queue)
            }
            PgtxCodec::Zlib => None,
        }
    }

    /// Acquires an exclusive slot index (`0..status_capacity.min(64)`) in `self.status_array`.
    fn acquire_status_slot(&self) -> Option<u32> {
        if self.status_array.is_null() || self.status_capacity == 0 {
            return None;
        }
        let cap = self.status_capacity.min(64);
        let valid_mask = if cap == 64 {
            u64::MAX
        } else {
            (1u64 << cap) - 1
        };
        let mut cur = self.status_slot_mask.load(Ordering::Acquire);
        loop {
            let free = (!cur) & valid_mask;
            if free == 0 {
                return None;
            }
            let slot = free.trailing_zeros();
            let bit = 1u64 << slot;
            match self.status_slot_mask.compare_exchange_weak(
                cur,
                cur | bit,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(slot),
                Err(observed) => cur = observed,
            }
        }
    }

    /// Releases a previously acquired `self.status_array` slot back to the free bitmask.
    fn release_status_slot(&self, slot: u32) {
        if slot < 64 {
            self.status_slot_mask
                .fetch_and(!(1u64 << slot), Ordering::Release);
        }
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

    /// Enqueues a single raw `DSTORAGE_REQUEST` onto the appropriate GPU DirectStorage queue
    /// (`zstd_queue` for `DSTORAGE_COMPRESSION_FORMAT_ZSTD`, standard `queue` otherwise).
    ///
    /// # Safety
    /// Any pointers inside `request` (file handle, destination resource, optional name)
    /// must remain valid until the submitted batch completes.
    pub unsafe fn enqueue_request(&self, request: &DStorageRequest) {
        let target_queue = if request.options.compression_format == DSTORAGE_COMPRESSION_FORMAT_ZSTD
            && !self.zstd_queue.is_null()
        {
            self.zstd_queue
        } else {
            self.queue
        };
        // SAFETY: Live queue pointer and caller-validated `request`.
        unsafe {
            ((*(*target_queue).vtbl).enqueue_request)(target_queue, request);
        }
    }

    /// Submits a batch of `DSTORAGE_REQUEST`s onto `target_queue`, attaches an `IDStorageStatusArray`
    /// completion check and per-queue `ID3D12Fence` signal, and blocks until completion.
    ///
    /// # Safety
    /// All resource and file pointers in `requests` must remain live until this function returns.
    unsafe fn submit_requests_and_wait(
        &self,
        target_queue: *mut IDStorageQueue1,
        requests: &[DStorageRequest],
    ) -> anyhow::Result<()> {
        let is_zstd = !self.zstd_queue.is_null() && target_queue == self.zstd_queue;
        let (fence, fence_seq) = if is_zstd {
            (
                self.zstd_fence.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("DirectStorageRuntime has no Zstd D3D12 fence")
                })?,
                &self.zstd_fence_seq,
            )
        } else {
            (
                self.fence.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("DirectStorageRuntime has no D3D12 completion fence")
                })?,
                &self.fence_seq,
            )
        };

        let (fence_val, status_slot) = {
            let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
            for req in requests {
                // SAFETY: Live queue and caller-validated requests.
                unsafe {
                    ((*(*target_queue).vtbl).enqueue_request)(target_queue, req);
                }
            }
            let slot = if !self.status_array.is_null() {
                let acquired = self.acquire_status_slot();
                if let Some(idx) = acquired {
                    // SAFETY: Live queue, live status_array, and exclusively acquired slot `< status_capacity`.
                    unsafe {
                        ((*(*target_queue).vtbl).enqueue_status)(
                            target_queue,
                            self.status_array,
                            idx,
                        );
                    }
                }
                acquired
            } else {
                None
            };
            let val = fence_seq.fetch_add(1, Ordering::AcqRel) + 1;
            // SAFETY: Live queue and per-queue fence.
            unsafe {
                ((*(*target_queue).vtbl).enqueue_signal)(target_queue, fence.as_raw(), val);
                ((*(*target_queue).vtbl).submit)(target_queue);
            }
            (val, slot)
        };

        // SAFETY: Plain query on live D3D12 fence.
        if unsafe { fence.GetCompletedValue() } < fence_val {
            struct ThreadLocalFenceEvent(windows_sys::Win32::Foundation::HANDLE);
            impl Drop for ThreadLocalFenceEvent {
                fn drop(&mut self) {
                    if !self.0.is_null() {
                        // SAFETY: Owned Win32 auto-reset event handle closed once on thread exit.
                        unsafe { CloseHandle(self.0) };
                    }
                }
            }
            thread_local! {
                static DS_FENCE_EVENT: std::cell::RefCell<Option<ThreadLocalFenceEvent>> =
                    const { std::cell::RefCell::new(None) };
            }
            let event = DS_FENCE_EVENT.with(|cell| {
                let mut guard = cell.borrow_mut();
                if let Some(existing) = guard.as_ref() {
                    return existing.0;
                }
                // SAFETY: Create unnamed auto-reset Win32 event once per worker thread.
                let created = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
                if !created.is_null() {
                    *guard = Some(ThreadLocalFenceEvent(created));
                }
                created
            });
            if event.is_null() {
                anyhow::bail!("CreateEventW failed for DirectStorage fence wait");
            }
            let win_handle = windows::Win32::Foundation::HANDLE(event);
            // SAFETY: Live fence and valid reusable Win32 event handle.
            let set_res = unsafe { fence.SetEventOnCompletion(fence_val, win_handle) };
            if set_res.is_ok() {
                // SAFETY: Wait until GPU DirectStorage queue signals `fence_val`.
                unsafe {
                    WaitForSingleObject(event, INFINITE);
                }
            }
            set_res
                .map_err(|e| anyhow::anyhow!("ID3D12Fence::SetEventOnCompletion failed: {e}"))?;
        }

        if let Some(slot) = status_slot {
            // DirectStorage updates CPU-visible status entries right around GPU fence completion;
            // spin/yield briefly if `GetHResult` is transiently still `E_PENDING`.
            // SAFETY: Live `status_array` and exclusively owned `slot`.
            let mut hr =
                unsafe { ((*(*self.status_array).vtbl).get_hresult)(self.status_array, slot) };
            if hr == E_PENDING {
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
                let mut spins = 0u32;
                while hr == E_PENDING && std::time::Instant::now() < deadline {
                    if spins < 64 {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(100));
                    }
                    spins = spins.saturating_add(1);
                    // SAFETY: Live `status_array` and exclusively owned `slot`.
                    hr = unsafe {
                        ((*(*self.status_array).vtbl).get_hresult)(self.status_array, slot)
                    };
                }
            }
            if hr != E_PENDING {
                self.release_status_slot(slot);
            }

            if hr < 0 {
                let mut failure_count = 0u32;
                let mut command_type = DSTORAGE_COMMAND_TYPE_NONE;
                let mut first_hr = hr;
                {
                    let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
                    // SAFETY: Live queue.
                    let err_event =
                        unsafe { ((*(*target_queue).vtbl).get_error_event)(target_queue) };
                    // Per `dstorage.h`, call `RetrieveErrorRecord` only when `GetErrorEvent()` is signaled.
                    if !err_event.is_null()
                        && unsafe { WaitForSingleObject(err_event, 0) } == WAIT_OBJECT_0
                    {
                        let mut record = std::mem::MaybeUninit::<DStorageErrorRecord>::zeroed();
                        // SAFETY: Live queue and properly sized/aligned `DStorageErrorRecord`.
                        unsafe {
                            ((*(*target_queue).vtbl).retrieve_error_record)(
                                target_queue,
                                record.as_mut_ptr(),
                            );
                        }
                        // SAFETY: `RetrieveErrorRecord` populated the error record.
                        let rec = unsafe { record.assume_init() };
                        failure_count = rec.failure_count;
                        command_type = rec.first_failure.command_type;
                        first_hr = rec.first_failure.hresult;
                    }
                }
                tracing::warn!(
                    hr = format_args!("{hr:#010x}"),
                    first_hr = format_args!("{first_hr:#010x}"),
                    failure_count,
                    command_type,
                    requests = requests.len(),
                    "hyperion: DirectStorage status array reported failure"
                );
                anyhow::bail!(
                    "DirectStorage batch failed: hr={hr:#010x} (first_hr={first_hr:#010x}, failure_count={failure_count}, command_type={command_type})"
                );
            }
        }

        Ok(())
    }

    /// Submits a single `DSTORAGE_REQUEST_DESTINATION_BUFFER` request from `pack_path` into
    /// `(dest_buffer, dest_offset, raw_size)` on the appropriate queue (`primary` for `Raw`/`GDeflate`,
    /// `zstd_queue` for `Zstd`), waits for monotonic fence completion, checks `IDStorageStatusArray`,
    /// and returns the signaled fence value.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn submit_buffer_dma_and_wait(
        &self,
        pack_path: &Path,
        payload_offset: u64,
        stored_size: u32,
        raw_size: u32,
        codec: pegasus_hyperion::PgpcCodec,
        dest_buffer: &ID3D12Resource,
        dest_offset: u64,
        cancellation_tag: u64,
    ) -> anyhow::Result<u64> {
        let target_queue = match codec {
            pegasus_hyperion::PgpcCodec::Raw | pegasus_hyperion::PgpcCodec::GDeflate => {
                if self.fence.is_none() {
                    anyhow::bail!("DirectStorageRuntime has no primary D3D12 fence");
                }
                self.queue
            }
            pegasus_hyperion::PgpcCodec::Zstd => {
                if self.zstd_queue.is_null() || self.zstd_fence.is_none() {
                    anyhow::bail!("DirectStorageRuntime has no DirectStorage 1.4.0 Zstd queue");
                }
                self.zstd_queue
            }
        };
        let comp_fmt = dstorage_compression_for_pgpc_codec(codec);
        let file = self.open_pack_file(pack_path)?;
        let req = build_buffer_request(
            file,
            payload_offset,
            stored_size,
            raw_size,
            comp_fmt,
            dest_buffer.as_raw(),
            dest_offset,
            cancellation_tag,
            ptr::null(),
        );
        // SAFETY: `file` is cached inside `self.open_files` and `dest_buffer` stays live throughout
        // the synchronous fence wait inside `submit_requests_and_wait`.
        unsafe { self.submit_requests_and_wait(target_queue, &[req])? };
        let signaled = if !self.zstd_queue.is_null() && target_queue == self.zstd_queue {
            self.zstd_fence_seq.load(Ordering::Acquire)
        } else {
            self.fence_seq.load(Ordering::Acquire)
        };
        Ok(signaled)
    }

    /// Returns `true` when every queue/fence required by `(needs_primary, needs_zstd)` is live.
    #[must_use]
    pub(crate) fn can_submit_batch(&self, needs_primary: bool, needs_zstd: bool) -> bool {
        (!needs_primary || self.fence.is_some())
            && (!needs_zstd || (!self.zstd_queue.is_null() && self.zstd_fence.is_some()))
    }

    /// Reads and clears any signaled `DSTORAGE_ERROR_RECORD` on `target_queue`.
    /// Returns `Some((first_hr, failure_count, command_type))` when an error event was signaled.
    fn retrieve_signaled_error_locked(
        target_queue: *mut IDStorageQueue1,
    ) -> Option<(HRESULT, u32, i32)> {
        if target_queue.is_null() {
            return None;
        }
        // SAFETY: Live queue pointer guarded by caller's `submit_lock`.
        let err_event = unsafe { ((*(*target_queue).vtbl).get_error_event)(target_queue) };
        if err_event.is_null() || unsafe { WaitForSingleObject(err_event, 0) } != WAIT_OBJECT_0 {
            return None;
        }
        let mut record = std::mem::MaybeUninit::<DStorageErrorRecord>::zeroed();
        // SAFETY: Live queue and properly sized/aligned `DStorageErrorRecord`.
        unsafe {
            ((*(*target_queue).vtbl).retrieve_error_record)(target_queue, record.as_mut_ptr());
        }
        // SAFETY: `RetrieveErrorRecord` populated the error record.
        let rec = unsafe { record.assume_init() };
        Some((
            rec.first_failure.hresult,
            rec.failure_count,
            rec.first_failure.command_type,
        ))
    }

    /// Polls all completed asynchronous `IDStorageStatusArray` slots and queue error events,
    /// releasing completed slots back to the free bitmask and returning the number of observed
    /// DirectStorage batch/queue failures.
    pub(crate) fn poll_completed_status_errors(&self) -> u64 {
        let mut errors = 0u64;
        let completed_primary = self
            .fence
            .as_ref()
            .map_or(0, |f| unsafe { f.GetCompletedValue() });
        let completed_zstd = self
            .zstd_fence
            .as_ref()
            .map_or(0, |f| unsafe { f.GetCompletedValue() });

        let mut ready_slots = Vec::new();
        {
            let mut pending = self
                .pending_async_status
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < pending.len() {
                let entry = pending[i];
                let fence_done = if entry.is_zstd {
                    completed_zstd >= entry.fence_value
                } else {
                    completed_primary >= entry.fence_value
                };
                let status_done = !self.status_array.is_null()
                    && unsafe {
                        ((*(*self.status_array).vtbl).is_complete)(self.status_array, entry.slot)
                    };
                if fence_done && status_done {
                    ready_slots.push(pending.swap_remove(i));
                } else {
                    i += 1;
                }
            }
        }

        let mut inspect_primary_err = false;
        let mut inspect_zstd_err = false;
        for entry in ready_slots {
            // SAFETY: Live `status_array` and exclusively owned `entry.slot`.
            let hr = unsafe {
                ((*(*self.status_array).vtbl).get_hresult)(self.status_array, entry.slot)
            };
            self.release_status_slot(entry.slot);
            if hr < 0 {
                errors = errors.saturating_add(1);
                if entry.is_zstd {
                    inspect_zstd_err = true;
                } else {
                    inspect_primary_err = true;
                }
                tracing::warn!(
                    hr = format_args!("{hr:#010x}"),
                    slot = entry.slot,
                    is_zstd = entry.is_zstd,
                    fence_value = entry.fence_value,
                    "hyperion: async DirectStorage status array slot reported failure"
                );
            }
        }

        // Always inspect `GetErrorEvent()` on both queues so even slot-exhausted batches never
        // drop a DirectStorage failure silently.
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((first_hr, count, cmd_type)) = Self::retrieve_signaled_error_locked(self.queue)
        {
            if !inspect_primary_err {
                errors = errors.saturating_add(u64::from(count.max(1)));
            }
            tracing::warn!(
                first_hr = format_args!("{first_hr:#010x}"),
                failure_count = count,
                command_type = cmd_type,
                queue = "primary",
                "hyperion: DirectStorage queue error record retrieved"
            );
        }
        if !self.zstd_queue.is_null()
            && let Some((first_hr, count, cmd_type)) =
                Self::retrieve_signaled_error_locked(self.zstd_queue)
        {
            if !inspect_zstd_err {
                errors = errors.saturating_add(u64::from(count.max(1)));
            }
            tracing::warn!(
                first_hr = format_args!("{first_hr:#010x}"),
                failure_count = count,
                command_type = cmd_type,
                queue = "zstd",
                "hyperion: DirectStorage queue error record retrieved"
            );
        }

        errors
    }

    /// Submits a batch of `DSTORAGE_REQUEST_DESTINATION_BUFFER` requests asynchronously onto
    /// the primary and/or Zstd DirectStorage queues, attaches `IDStorageStatusArray` completion
    /// tracking, and signals their monotonic `ID3D12Fence`s, returning cloned fence handles +
    /// target values for GPU-side `ID3D12CommandQueue::Wait`.
    ///
    /// Validates BOTH queues and fences BEFORE calling `Submit()` on either queue so partial
    /// submits / double-routing can never occur.
    ///
    /// # Safety
    /// Every destination `ID3D12Resource` referenced by `requests` must remain live until
    /// the returned `(fence, value)` completes on the GPU.
    pub(crate) unsafe fn submit_buffer_batch_async(
        &self,
        primary_reqs: &[DStorageRequest],
        zstd_reqs: &[DStorageRequest],
    ) -> anyhow::Result<DirectStorageSubmittedBatch> {
        let mut out = DirectStorageSubmittedBatch::default();
        let _guard = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());

        // Pre-validate BOTH queues and fences BEFORE enqueueing or submitting anything!
        let primary_fence = if !primary_reqs.is_empty() {
            Some(
                self.fence
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DirectStorageRuntime has no primary fence"))?,
            )
        } else {
            None
        };
        let zstd_fence = if !zstd_reqs.is_empty() {
            if self.zstd_queue.is_null() {
                anyhow::bail!("DirectStorageRuntime has no Zstd queue");
            }
            Some(
                self.zstd_fence
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("DirectStorageRuntime has no Zstd fence"))?,
            )
        } else {
            None
        };

        let mut new_status = Vec::with_capacity(2);

        if let Some(fence) = primary_fence {
            for req in primary_reqs {
                // SAFETY: Live queue and caller-validated buffer requests.
                unsafe {
                    ((*(*self.queue).vtbl).enqueue_request)(self.queue, req);
                }
            }
            let slot = self.acquire_status_slot();
            if let Some(idx) = slot {
                // SAFETY: Live queue, live status_array, and exclusively acquired slot.
                unsafe {
                    ((*(*self.queue).vtbl).enqueue_status)(self.queue, self.status_array, idx);
                }
            }
            let val = self.fence_seq.fetch_add(1, Ordering::AcqRel) + 1;
            // SAFETY: Live queue and fence.
            unsafe {
                ((*(*self.queue).vtbl).enqueue_signal)(self.queue, fence.as_raw(), val);
                ((*(*self.queue).vtbl).submit)(self.queue);
            }
            if let Some(idx) = slot {
                new_status.push(PendingAsyncStatus {
                    slot: idx,
                    is_zstd: false,
                    fence_value: val,
                });
            }
            out.primary = Some((fence.clone(), val));
        }

        if let Some(zfence) = zstd_fence {
            for req in zstd_reqs {
                // SAFETY: Live Zstd queue and caller-validated buffer requests.
                unsafe {
                    ((*(*self.zstd_queue).vtbl).enqueue_request)(self.zstd_queue, req);
                }
            }
            let slot = self.acquire_status_slot();
            if let Some(idx) = slot {
                // SAFETY: Live Zstd queue, live status_array, and exclusively acquired slot.
                unsafe {
                    ((*(*self.zstd_queue).vtbl).enqueue_status)(
                        self.zstd_queue,
                        self.status_array,
                        idx,
                    );
                }
            }
            let val = self.zstd_fence_seq.fetch_add(1, Ordering::AcqRel) + 1;
            // SAFETY: Live Zstd queue and fence.
            unsafe {
                ((*(*self.zstd_queue).vtbl).enqueue_signal)(self.zstd_queue, zfence.as_raw(), val);
                ((*(*self.zstd_queue).vtbl).submit)(self.zstd_queue);
            }
            if let Some(idx) = slot {
                new_status.push(PendingAsyncStatus {
                    slot: idx,
                    is_zstd: true,
                    fence_value: val,
                });
            }
            out.zstd = Some((zfence.clone(), val));
        }

        if !new_status.is_empty() {
            self.pending_async_status
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(new_status);
        }

        Ok(out)
    }

    /// Returns `true` when this runtime can handle `codec` directly on a GPU DirectStorage queue.
    #[must_use]
    pub(crate) fn supports_pgpc_codec(&self, codec: pegasus_hyperion::PgpcCodec) -> bool {
        match codec {
            pegasus_hyperion::PgpcCodec::Raw | pegasus_hyperion::PgpcCodec::GDeflate => {
                self.fence.is_some()
            }
            pegasus_hyperion::PgpcCodec::Zstd => {
                !self.zstd_queue.is_null() && self.zstd_fence.is_some()
            }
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
        let complete =
            unsafe { ((*(*self.status_array).vtbl).is_complete)(self.status_array, slot_index) };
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
        if !self.zstd_queue2.is_null() {
            // SAFETY: Owned `IDStorageQueue2*` ref from QueryInterface on Zstd queue.
            unsafe {
                ((*(*self.zstd_queue2).vtbl).base.release)(self.zstd_queue2.cast());
            }
        }
        if !self.zstd_queue.is_null() {
            // SAFETY: Owned `IDStorageQueue1*` created via `CreateQueue1`.
            unsafe {
                ((*(*self.zstd_queue).vtbl).close)(self.zstd_queue);
                ((*(*self.zstd_queue).vtbl).release)(self.zstd_queue);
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

/// Fences and monotonic signal values produced by [`DirectStorageRuntime::submit_buffer_batch_async`].
#[derive(Default)]
pub(crate) struct DirectStorageSubmittedBatch {
    pub(crate) primary: Option<(ID3D12Fence, u64)>,
    pub(crate) zstd: Option<(ID3D12Fence, u64)>,
}

/// Owned Win32 file handle opened with `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`.
pub(crate) struct OverlappedFileHandle(HANDLE);

// SAFETY: Win32 overlapped file handles support concurrent positioned reads using distinct OVERLAPPED structs.
unsafe impl Send for OverlappedFileHandle {}
unsafe impl Sync for OverlappedFileHandle {}

impl OverlappedFileHandle {
    pub(crate) fn open(path: &Path) -> std::io::Result<Self> {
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
    pub(crate) fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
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
    ds_codec: Option<Arc<DsCodecModule>>,
    overlapped_files: Mutex<HashMap<PathBuf, Arc<OverlappedFileHandle>>>,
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
            ds_codec: None,
            overlapped_files: Mutex::new(HashMap::new()),
            rebar_gpu_upload_available: false,
            counters: HyperionCounters::default(),
        }
    }

    /// Initializes Hyperion optionally from `packs_dir` and host `device`.
    #[must_use]
    pub fn init_optional(packs_dir: Option<&Path>, device: Option<&ID3D12Device>) -> Self {
        Self::init_optional_filtered(packs_dir, device, &HashSet::new())
    }

    /// Like [`Self::init_optional`], skipping any `.pgtx` pack whose `archive_id` appears in
    /// `skip_archive_ids` (so modded VFS `.ttpf` files always take precedence over baked packs).
    #[must_use]
    pub fn init_optional_filtered(
        packs_dir: Option<&Path>,
        device: Option<&ID3D12Device>,
        skip_archive_ids: &HashSet<u64>,
    ) -> Self {
        let Some(dir) = packs_dir else {
            return Self::disabled();
        };
        let store = PackStore::open_optional_filtered(dir, skip_archive_ids);
        if store.is_empty() {
            return Self::disabled();
        }

        let rebar_ok = device.is_some_and(bar_memory::probe_gpu_upload_heap);
        let force_fallback = pegasus_core::env::var("PEGASUS_HYPERION_FORCE_FALLBACK")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes" | "on"));

        let dstorage = if !force_fallback && let Some(dev) = device {
            match DirectStorageRuntime::try_create(dev, 2048, DSTORAGE_STAGING_BUFFER_SIZE_32MB) {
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

        // Load `IDStorageCompressionCodec` module only if mounted packs actually contain
        // GDeflate or Zstd entries (so CPU fallback & `PEGASUS_HYPERION_CHECK=1` can decode them).
        let needs_ds_codec = store.packs().iter().any(|p| {
            (p.header().flags
                & (pegasus_hyperion::FLAG_HAS_GDEFLATE_ENTRIES
                    | pegasus_hyperion::FLAG_HAS_ZSTD_ENTRIES))
                != 0
        });
        let ds_codec = if needs_ds_codec {
            DsCodecModule::load().ok()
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
            ds_zstd_queue = dstorage
                .as_ref()
                .is_some_and(DirectStorageRuntime::has_zstd_queue),
            ds_codec_loaded = ds_codec.is_some(),
            "hyperion: optional PC texture pack engine ready"
        );

        Self {
            backend,
            store,
            dstorage,
            ds_codec,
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

    /// O(1) cross-pack lookup by global 64-bit `entry_hash` (`rt.texinfo_name_hash`).
    #[must_use]
    pub fn lookup_by_hash(
        &self,
        entry_hash: u64,
        mip_level: u16,
        array_slice: u16,
    ) -> Option<(&PgtxPack, &PgtxEntry)> {
        if !self.is_active() {
            return None;
        }
        self.store
            .lookup_by_hash(entry_hash, mip_level, array_slice)
    }

    /// Geometry-aware cross-pack lookup by `entry_hash` that disambiguates multi-pack
    /// collisions by `(dxgi_format, aligned_width, aligned_height, depth)` and refuses
    /// ambiguous collisions with differing pixel payloads.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn lookup_by_hash_matching(
        &self,
        entry_hash: u64,
        mip_level: u16,
        array_slice: u16,
        dxgi_format: u32,
        aligned_width: u32,
        aligned_height: u32,
        depth: u16,
        block: u32,
    ) -> Option<(&PgtxPack, &PgtxEntry)> {
        if !self.is_active() {
            return None;
        }
        self.store.lookup_by_hash_matching(
            entry_hash,
            mip_level,
            array_slice,
            dxgi_format,
            aligned_width,
            aligned_height,
            depth,
            block,
        )
    }

    /// Records a runtime texture miss against mounted `.pgtx` packs.
    #[inline]
    pub fn record_miss(&self) {
        self.counters.misses.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a `PEGASUS_HYPERION_CHECK=1` content-hash comparison outcome.
    #[inline]
    pub fn record_check(&self, matched: bool) {
        if matched {
            self.counters.check_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.counters
                .check_mismatches
                .fetch_add(1, Ordering::Relaxed);
        }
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
            gdeflate: self.dstorage.as_ref().map_or_else(
                GDeflateSupport::default,
                DirectStorageRuntime::gdeflate_support,
            ),
            zstd: self
                .dstorage
                .as_ref()
                .map_or_else(GDeflateSupport::default, DirectStorageRuntime::zstd_support),
            pack_count: self.store.pack_count(),
            total_entries: self.store.total_entries(),
            requests_submitted: self.counters.requests_submitted.load(Ordering::Relaxed),
            bytes_streamed: self.counters.bytes_streamed.load(Ordering::Relaxed),
            dstorage_hits: self.counters.dstorage_hits.load(Ordering::Relaxed),
            fallback_hits: self.counters.fallback_hits.load(Ordering::Relaxed),
            misses: self.counters.misses.load(Ordering::Relaxed),
            errors: self.counters.errors.load(Ordering::Relaxed),
            check_ok: self.counters.check_ok.load(Ordering::Relaxed),
            check_mismatches: self.counters.check_mismatches.load(Ordering::Relaxed),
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
                self.counters
                    .requests_submitted
                    .fetch_add(1, Ordering::Relaxed);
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
                    let dst_slice =
                        unsafe { std::slice::from_raw_parts_mut(target.write_ptr, out_len) };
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
            PgtxCodec::GDeflate | PgtxCodec::Zstd => {
                let module = self.ds_codec.as_ref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "{} entry requires DirectStorage dstorage.dll codec; cannot decode on CPU fallback",
                        codec.as_str()
                    )
                })?;
                let mut compressed = vec![0u8; entry.compressed_size as usize];
                handle.read_exact_at(entry.payload_offset, &mut compressed)?;
                let mut inst = module
                    .create_codec(codec, 1)
                    .map_err(|e| anyhow::anyhow!("create_codec({}) failed: {e}", codec.as_str()))?;
                let decoded = inst
                    .decompress_exact(&compressed, out_len)
                    .map_err(|e| anyhow::anyhow!("{} decode failed: {e}", codec.as_str()))?;
                // SAFETY: Caller guarantees `target.write_ptr` has `>= out_len` writable bytes.
                unsafe {
                    ptr::copy_nonoverlapping(decoded.as_ptr(), target.write_ptr, out_len);
                }
                if target.is_rebar_gpu_upload {
                    bar_memory::flush_wc();
                }
                Ok(())
            }
        };

        match read_res {
            Ok(()) => {
                self.counters
                    .requests_submitted
                    .fetch_add(1, Ordering::Relaxed);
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

    fn open_overlapped_handle(&self, path: &Path) -> anyhow::Result<Arc<OverlappedFileHandle>> {
        let mut guard = self
            .overlapped_files
            .lock()
            .expect("overlapped_files lock poisoned");
        if let Some(existing) = guard.get(path) {
            return Ok(Arc::clone(existing));
        }
        let opened = Arc::new(OverlappedFileHandle::open(path)?);
        guard.insert(path.to_path_buf(), Arc::clone(&opened));
        Ok(opened)
    }

    fn read_entry_to_host_vec(
        &self,
        pack_path: &Path,
        entry: &PgtxEntry,
        codec_cache: &mut HashMap<PgtxCodec, DsCodecInstance>,
    ) -> anyhow::Result<Vec<u8>> {
        let handle = self.open_overlapped_handle(pack_path)?;
        let codec = entry
            .codec_kind()
            .map_err(|e| anyhow::anyhow!("invalid entry codec: {e}"))?;
        let out_len = entry.uncompressed_size as usize;
        match codec {
            PgtxCodec::Uncompressed => {
                let mut buf = vec![0u8; out_len];
                handle.read_exact_at(entry.payload_offset, &mut buf)?;
                Ok(buf)
            }
            PgtxCodec::Zlib => {
                let mut compressed = vec![0u8; entry.compressed_size as usize];
                handle.read_exact_at(entry.payload_offset, &mut compressed)?;
                pegasus_hyperion::format::decompress_zlib_exact(&compressed, out_len)
                    .map_err(|e| anyhow::anyhow!("zlib decode failed: {e}"))
            }
            PgtxCodec::GDeflate | PgtxCodec::Zstd => {
                let mut compressed = vec![0u8; entry.compressed_size as usize];
                handle.read_exact_at(entry.payload_offset, &mut compressed)?;
                let inst = match codec_cache.entry(codec) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let module = self.ds_codec.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("dstorage.dll codec unavailable for {}", codec.as_str())
                        })?;
                        let created = module
                            .create_codec(codec, 1)
                            .map_err(|err| anyhow::anyhow!("create_codec failed: {err}"))?;
                        e.insert(created)
                    }
                };
                inst.decompress_exact(&compressed, out_len)
                    .map_err(|e| anyhow::anyhow!("{} decode failed: {e}", codec.as_str()))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Process-Wide Global Runtime & Async Mip Streaming Intercept
// ---------------------------------------------------------------------------

const HYPERION_WORKER_THREADS: usize = 3;
const D3D12_UPLOAD_PLACEMENT_ALIGN: u64 = 512;

/// Fast lock-free flag: `false` when unbaked (`packs/` absent or empty) = 0 overhead on stock!
static HYPERION_ACTIVE: AtomicBool = AtomicBool::new(false);

struct HyperionWorkItem {
    handle: u64,
    change_number: u64,
    hosted: Arc<RegistryTexture>,
    plan: HyperionChangePlan,
    check_pair: Option<Arc<Mutex<HyperionCheckPair>>>,
    gate_guard: Option<JobGateGuard>,
}

struct GlobalHyperion {
    engine: Arc<HyperionStreamEngine>,
    tx: mpsc::Sender<HyperionWorkItem>,
}

static GLOBAL_ENGINE: OnceLock<Option<GlobalHyperion>> = OnceLock::new();

/// Single relaxed atomic check indicating whether baked `.pgtx` packs are active.
#[inline]
#[must_use]
pub fn is_global_active() -> bool {
    HYPERION_ACTIVE.load(Ordering::Relaxed)
}

/// Independent submitted & completed fence watermarks for the primary and
/// Zstd DirectStorage queues (never summed, so primary advancement cannot mask
/// a lagging Zstd fence).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DirectStorageFenceWatermarks {
    pub primary_submitted: u64,
    pub primary_completed: u64,
    pub zstd_submitted: u64,
    pub zstd_completed: u64,
}

/// Returns independent primary & Zstd DirectStorage fence watermarks for the global
/// Hyperion runtime (all zeros with zero lock/overhead when unbaked or inactive).
#[inline]
#[must_use]
pub(crate) fn fence_watermarks() -> DirectStorageFenceWatermarks {
    if !is_global_active() {
        return DirectStorageFenceWatermarks::default();
    }
    GLOBAL_ENGINE
        .get()
        .and_then(Option::as_ref)
        .and_then(|g| g.engine.dstorage.as_ref())
        .map_or_else(
            DirectStorageFenceWatermarks::default,
            DirectStorageRuntime::fence_watermarks,
        )
}

/// Returns `true` when `PEGASUS_HYPERION_CHECK=1` is active (verifies BLAKE3 parity
/// against stock Xbox BCPack/detile reads on every Hyperion-served mip change).
#[must_use]
pub fn check_mode() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        pegasus_core::env::var("PEGASUS_HYPERION_CHECK")
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
    })
}

/// Returns `(check_ok, check_mismatches)` counters recorded under `PEGASUS_HYPERION_CHECK=1`.
#[must_use]
pub fn check_telemetry() -> (u64, u64) {
    let Some(Some(global)) = GLOBAL_ENGINE.get() else {
        return (0, 0);
    };
    let st = global.engine.status();
    (st.check_ok, st.check_mismatches)
}

/// Records a `PEGASUS_HYPERION_CHECK=1` comparison outcome on the global engine.
pub(crate) fn record_global_check(matched: bool) {
    if let Some(Some(global)) = GLOBAL_ENGINE.get() {
        global.engine.record_check(matched);
    }
}

/// Returns current status of the global Hyperion engine, or `None` if uninitialized / disabled.
#[must_use]
pub fn global_status() -> Option<HyperionStatus> {
    let global = GLOBAL_ENGINE.get()?.as_ref()?;
    Some(global.engine.status())
}

/// Optional F2 HUD telemetry row; returns `None` whenever zero `.pgtx` packs are mounted so
/// unbaked HUD output stays 100% unchanged.
#[must_use]
pub(crate) fn hud_line() -> Option<(String, bool)> {
    if !is_global_active() {
        return None;
    }
    let st = global_status()?;
    if st.pack_count == 0 {
        return None;
    }
    let tag = match st.backend {
        HyperionBackendKind::DirectStorageGpu => "DS1.4",
        HyperionBackendKind::OverlappedRebarFallback => "FB",
        HyperionBackendKind::Disabled => return None,
    };
    let mb = st.bytes_streamed as f64 / (1024.0 * 1024.0);
    let hits = st.dstorage_hits + st.fallback_hits;
    Some((
        format!("{tag} {}P {hits}h {mb:.0}M", st.pack_count),
        st.errors > 0 || st.check_mismatches > 0,
    ))
}

/// Scans `mods/vfs/data/ttdb/` and `mods/vfs/pack/*/data/ttdb/` under `runtime_root` and
/// returns the `archive_id` set of any modded `.ttpf` overlays so VFS mods always win over baked packs.
#[must_use]
pub fn scan_modded_ttpf_archive_ids(runtime_root: &Path) -> HashSet<u64> {
    let mut skip = HashSet::new();
    let vfs_root = runtime_root.join("mods").join("vfs");
    if !vfs_root.is_dir() {
        return skip;
    }
    let mut roots_to_walk = Vec::new();
    let base_ttdb = vfs_root.join("data").join("ttdb");
    if base_ttdb.is_dir() {
        roots_to_walk.push(base_ttdb);
    }
    let pack_dir = vfs_root.join("pack");
    if let Ok(entries) = std::fs::read_dir(&pack_dir) {
        for entry in entries.flatten() {
            let candidate = entry.path().join("data").join("ttdb");
            if candidate.is_dir() {
                roots_to_walk.push(candidate);
            }
        }
    }
    for root in roots_to_walk {
        collect_ttpf_ids_recursive(&vfs_root, &root, &mut skip);
    }
    skip
}

fn collect_ttpf_ids_recursive(vfs_root: &Path, dir: &Path, out: &mut HashSet<u64>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_ttpf_ids_recursive(vfs_root, &path, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ttpf"))
            && let Ok(rel) = path.strip_prefix(vfs_root)
        {
            let norm = rel.to_string_lossy().replace('\\', "/");
            out.insert(archive_id_from_name(&norm));
        }
    }
}

/// Initializes the process-wide Hyperion runtime right after D3D12 device creation.
///
/// Honors `PEGASUS_HYPERION=0` kill-switch and preserves the zero-bake instant-play invariant:
/// if `packs/` is absent or empty, spawns zero worker threads and leaves `HYPERION_ACTIVE = false`.
pub fn init_global(device: &ID3D12Device) {
    let _ = GLOBAL_ENGINE.get_or_init(|| {
        if let Ok(flag) = pegasus_core::env::var("PEGASUS_HYPERION")
            && matches!(
                flag.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        {
            tracing::info!("hyperion: disabled via PEGASUS_HYPERION=0");
            return None;
        }

        let packs_dir = if let Some(custom) =
            pegasus_core::env::var_os("PEGASUS_HYPERION_PACKS_DIR")
            && !custom.is_empty()
        {
            Some(PathBuf::from(custom))
        } else {
            pegasus_core::Config::load()
                .ok()
                .map(|cfg| cfg.cache_dir.join("hyperion").join("packs"))
        };

        // Zero-bake instant play fast exit before touching any mod tree or COM DLL.
        let dir = packs_dir.as_ref()?;
        if !dir.is_dir() {
            return None;
        }

        let skip_ids = pegasus_core::runtime_bin_dir()
            .ok()
            .map(|root| scan_modded_ttpf_archive_ids(&root))
            .unwrap_or_default();

        let engine = Arc::new(HyperionStreamEngine::init_optional_filtered(
            Some(dir),
            Some(device),
            &skip_ids,
        ));
        if !engine.is_active() {
            return None;
        }

        let (tx, rx) = mpsc::channel::<HyperionWorkItem>();
        let rx = Arc::new(Mutex::new(rx));
        for worker_idx in 0..HYPERION_WORKER_THREADS {
            let rx = Arc::clone(&rx);
            let engine = Arc::clone(&engine);
            let _ = std::thread::Builder::new()
                .name(format!("hyperion-stream-{worker_idx}"))
                .spawn(move || hyperion_worker_loop(&engine, &rx));
        }

        HYPERION_ACTIVE.store(true, Ordering::Release);
        Some(GlobalHyperion { engine, tx })
    });
}

/// One matched `.pgtx` subresource transfer inside a [`HyperionChangePlan`].
pub(crate) struct HyperionSubPlan {
    pub(crate) title_level: u32,
    pub(crate) slice: u32,
    pub(crate) subresource: u32,
    pub(crate) pack_path: PathBuf,
    pub(crate) entry: PgtxEntry,
    pub(crate) fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) row_count: u32,
    pub(crate) row_len: u64,
    pub(crate) fp_total_bytes: u64,
    pub(crate) depth: u32,
}

/// Verified streaming plan covering every subresource of a mip-handle change.
pub(crate) struct HyperionChangePlan {
    /// `true` when every subresource can be DMA-loaded directly into a `COMMON`-state
    /// `RegistryTexture` via DirectStorage `1.4.0` GPU queues (`Path A`).
    pub(crate) use_direct_gpu: bool,
    pub(crate) subs: Vec<HyperionSubPlan>,
    pub(crate) total_upload_bytes: u64,
}

/// Evaluates whether the global Hyperion engine can serve every subresource of
/// `(entry_hash, shape, levels)` with exact format & geometry parity.
///
/// Never performs disk I/O or takes `LAYER` / `DRAIN` locks.
pub(crate) fn can_serve_change(
    entry_hash: u64,
    shape: &LevelShape,
    levels: (u32, u32),
) -> Option<HyperionChangePlan> {
    if !is_global_active() || entry_hash == 0 || levels.0 >= levels.1 {
        return None;
    }
    let global = GLOBAL_ENGINE.get()?.as_ref()?;
    let engine = &global.engine;
    let host_desc = crate::resource::placed_host_desc(shape.host_title())?;
    let host_fmt = host_desc.Format.0 as u32;
    let fmt_info = pegasus_formats::texture::format(host_fmt)?;
    let block = fmt_info.block;

    let (top, first_held) = shape.top_and_first_read();
    let mip_levels = u32::from(host_desc.MipLevels).max(1);
    let layer_count = layers(&host_desc);
    let laid_mips = shape.layout().desc.mips;
    let end_level = levels.1.min(laid_mips);

    let check = check_mode();
    let rt = engine.dstorage_runtime();
    let mut all_direct_gpu = !check && rt.is_some_and(DirectStorageRuntime::has_live_fence);
    let mut common_ds_queue: Option<*mut IDStorageQueue1> = None;

    let mut subs = Vec::new();
    let mut upload_cursor = 0u64;

    for title_level in levels.0..end_level {
        if title_level < top.max(first_held) {
            continue;
        }
        let below_top = title_level - top;
        if below_top >= mip_levels {
            continue;
        }
        for slice in 0..layer_count {
            let subresource = below_top + mip_levels * slice;
            let Some((mut fp, row_count, row_len, fp_total_bytes)) =
                copyable(&host_desc, subresource)
            else {
                engine.record_miss();
                return None;
            };
            let Some((pack, entry)) = engine.lookup_by_hash_matching(
                entry_hash,
                title_level as u16,
                slice as u16,
                host_fmt,
                fp.Footprint.Width,
                fp.Footprint.Height,
                fp.Footprint.Depth as u16,
                block,
            ) else {
                engine.record_miss();
                return None;
            };
            let Ok(codec) = entry.codec_kind() else {
                engine.record_miss();
                return None;
            };

            // Verify exact DXGI format, aligned dimensions, depth, and row geometry.
            if entry.dxgi_format != host_fmt
                || entry.width.next_multiple_of(block) != fp.Footprint.Width
                || entry.height.next_multiple_of(block) != fp.Footprint.Height
                || u32::from(entry.depth) != fp.Footprint.Depth
                || entry.row_count != row_count
                || u64::from(entry.row_pitch) < row_len
            {
                engine.record_miss();
                return None;
            }

            // Check whether DirectStorage GPU direct texture-region DMA is legal for this sub.
            let sub_direct_ok = if let Some(rt) = rt {
                let target_q = rt.queue_for_codec(codec);
                let same_q = match (common_ds_queue, target_q) {
                    (_, None) => false,
                    (None, Some(q)) => {
                        common_ds_queue = Some(q);
                        true
                    }
                    (Some(prev), Some(q)) => prev == q,
                };
                same_q
                    && entry.row_pitch == fp.Footprint.RowPitch
                    && u64::from(entry.uncompressed_size) >= fp_total_bytes
                    && entry.uncompressed_size <= rt.staging_buffer_bytes()
                    && (codec != PgtxCodec::Uncompressed
                        || u64::from(entry.compressed_size) >= fp_total_bytes)
            } else {
                false
            };
            all_direct_gpu &= sub_direct_ok;

            // Ensure fallback CPU decode is possible whenever Path A cannot run.
            if !all_direct_gpu
                && matches!(codec, PgtxCodec::GDeflate | PgtxCodec::Zstd)
                && engine.ds_codec.is_none()
            {
                engine.record_miss();
                return None;
            }

            upload_cursor = upload_cursor.next_multiple_of(D3D12_UPLOAD_PLACEMENT_ALIGN);
            fp.Offset = upload_cursor;
            upload_cursor += fp_total_bytes;

            subs.push(HyperionSubPlan {
                title_level,
                slice,
                subresource,
                pack_path: pack.path().to_path_buf(),
                entry: *entry,
                fp,
                row_count,
                row_len,
                fp_total_bytes,
                depth: u32::from(entry.depth),
            });
        }
    }

    if subs.is_empty() {
        return None;
    }

    Some(HyperionChangePlan {
        use_direct_gpu: all_direct_gpu,
        subs,
        total_upload_bytes: upload_cursor,
    })
}

/// Dispatches an asynchronous Hyperion `.pgtx` load onto the bounded streaming worker pool.
/// Must be called **outside** the `mips::LAYER` lock.
///
/// Returns `Err(gate_guard)` if the global worker pool is unavailable so the caller can
/// release the job gate after completing the change with an empty fill.
pub(crate) fn enqueue_change_load(
    handle: u64,
    change_number: u64,
    hosted: Arc<RegistryTexture>,
    plan: HyperionChangePlan,
    check_pair: Option<Arc<Mutex<HyperionCheckPair>>>,
    gate_guard: Option<JobGateGuard>,
) -> Result<(), Option<JobGateGuard>> {
    let Some(Some(global)) = GLOBAL_ENGINE.get() else {
        return Err(gate_guard);
    };
    global
        .tx
        .send(HyperionWorkItem {
            handle,
            change_number,
            hosted,
            plan,
            check_pair,
            gate_guard,
        })
        .map_err(|err| err.0.gate_guard)
}

fn hyperion_worker_loop(
    engine: &Arc<HyperionStreamEngine>,
    rx: &Arc<Mutex<mpsc::Receiver<HyperionWorkItem>>>,
) {
    let mut codec_cache: HashMap<PgtxCodec, DsCodecInstance> = HashMap::new();
    loop {
        let item = {
            let guard = rx.lock().unwrap_or_else(|e| e.into_inner());
            guard.recv()
        };
        let Ok(work) = item else {
            break;
        };
        execute_work_item(engine, work, &mut codec_cache);
    }
}

fn execute_work_item(
    engine: &HyperionStreamEngine,
    work: HyperionWorkItem,
    codec_cache: &mut HashMap<PgtxCodec, DsCodecInstance>,
) {
    let HyperionWorkItem {
        handle,
        change_number,
        hosted,
        plan,
        check_pair,
        gate_guard,
    } = work;

    if plan.use_direct_gpu
        && let Some(rt) = engine.dstorage_runtime()
        && let Some(pieces) = try_direct_gpu_load(engine, rt, &hosted, &plan)
    {
        crate::mips::hyperion_filled(handle, change_number, None, pieces, Vec::new());
        drop(gate_guard);
        return;
    }

    // Path B: Overlapped NVMe read + optional Zlib/GDeflate/Zstd decode -> upload memory.
    let (upload, pieces, hashes) = fallback_upload_load(engine, &hosted, &plan, codec_cache);
    if let Some(ref pair_arc) = check_pair {
        let mut pair = pair_arc.lock().unwrap_or_else(|e| e.into_inner());
        pair.record_hyperion(handle, &hashes);
    }
    crate::mips::hyperion_filled(handle, change_number, upload, pieces, hashes);
    drop(gate_guard);
}

fn try_direct_gpu_load(
    engine: &HyperionStreamEngine,
    rt: &DirectStorageRuntime,
    hosted: &Arc<RegistryTexture>,
    plan: &HyperionChangePlan,
) -> Option<Vec<Piece>> {
    let resource = hosted.texture(FirstNeed::ReaderThread)?;
    let mut requests = Vec::with_capacity(plan.subs.len());
    let mut target_queue: Option<*mut IDStorageQueue1> = None;
    let mut total_bytes = 0u64;

    for sub in &plan.subs {
        let codec = sub.entry.codec_kind().ok()?;
        let comp_fmt = dstorage_compression_for_codec(codec)?;
        let q = rt.queue_for_codec(codec)?;
        if let Some(prev) = target_queue {
            if prev != q {
                return None;
            }
        } else {
            target_queue = Some(q);
        }
        let file = rt.open_pack_file(&sub.pack_path).ok()?;
        let (src_size, uncomp_size) = if codec == PgtxCodec::Uncompressed {
            (sub.fp_total_bytes as u32, sub.fp_total_bytes as u32)
        } else {
            (sub.entry.compressed_size, sub.entry.uncompressed_size)
        };
        let req = DStorageRequest {
            options: DStorageRequestOptions::new(
                comp_fmt,
                DSTORAGE_REQUEST_SOURCE_FILE,
                DSTORAGE_REQUEST_DESTINATION_TEXTURE_REGION,
            ),
            source: DStorageSource {
                file: DStorageSourceFile {
                    source: file,
                    offset: sub.entry.payload_offset,
                    size: src_size,
                },
            },
            destination: DStorageDestination {
                texture: DStorageDestinationTextureRegion {
                    resource: resource.as_raw(),
                    subresource_index: sub.subresource,
                    region: D3d12Box::full(
                        sub.fp.Footprint.Width,
                        sub.fp.Footprint.Height,
                        sub.depth,
                    ),
                },
            },
            uncompressed_size: uncomp_size,
            cancellation_tag: sub.entry.entry_hash,
            name: ptr::null(),
        };
        requests.push(req);
        total_bytes += sub.fp_total_bytes;
    }

    let queue = target_queue?;
    // SAFETY: `resource` (kept alive by `hosted`) and cached `IDStorageFile`s stay alive
    // throughout `submit_requests_and_wait`.
    if let Err(err) = unsafe { rt.submit_requests_and_wait(queue, &requests) } {
        engine.counters.errors.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(error = %err, "hyperion: DirectStorage GPU submit failed; falling back to upload path");
        return None;
    }

    let n = requests.len() as u64;
    engine
        .counters
        .requests_submitted
        .fetch_add(n, Ordering::Relaxed);
    engine
        .counters
        .dstorage_hits
        .fetch_add(n, Ordering::Relaxed);
    engine
        .counters
        .bytes_streamed
        .fetch_add(total_bytes, Ordering::Relaxed);

    Some(plan.subs.iter().map(|s| (s.title_level, s.slice)).collect())
}

fn fallback_upload_load(
    engine: &HyperionStreamEngine,
    hosted: &Arc<RegistryTexture>,
    plan: &HyperionChangePlan,
    codec_cache: &mut HashMap<PgtxCodec, DsCodecInstance>,
) -> (Option<DrainStep>, Vec<Piece>, Vec<(Piece, u64)>) {
    let Some((buffer, base_offset, mapped)) = texevents::upload_memory(plan.total_upload_bytes)
    else {
        engine.counters.errors.fetch_add(1, Ordering::Relaxed);
        return (None, Vec::new(), Vec::new());
    };

    let want_hashes = check_mode() || crate::mips::kept_check_active();
    let mut footprints = Vec::with_capacity(plan.subs.len());
    let mut pieces = Vec::with_capacity(plan.subs.len());
    let mut hashes = Vec::new();
    let mut total_bytes = 0u64;

    for sub in &plan.subs {
        let host_bytes =
            match engine.read_entry_to_host_vec(&sub.pack_path, &sub.entry, codec_cache) {
                Ok(b) => b,
                Err(err) => {
                    engine.counters.errors.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        pack = %sub.pack_path.display(),
                        entry_hash = format_args!("{:#018x}", sub.entry.entry_hash),
                        mip = sub.title_level,
                        error = %err,
                        "hyperion: failed to stream .pgtx entry in fallback upload"
                    );
                    continue;
                }
            };

        let dst_pitch = sub.fp.Footprint.RowPitch as usize;
        let src_pitch = sub.entry.row_pitch as usize;
        let row_len = sub.row_len as usize;
        let total_rows = (sub.row_count as usize) * (sub.depth as usize);
        let dst_base = unsafe { mapped.add(sub.fp.Offset as usize) };

        if src_pitch == dst_pitch && host_bytes.len() >= sub.fp_total_bytes as usize {
            // SAFETY: `mapped` owns `total_upload_bytes` bytes; `fp.Offset + fp_total_bytes <= total_upload_bytes`.
            unsafe {
                ptr::copy_nonoverlapping(
                    host_bytes.as_ptr(),
                    dst_base,
                    sub.fp_total_bytes as usize,
                );
            }
        } else {
            for row in 0..total_rows {
                let src_off = row * src_pitch;
                let dst_off = row * dst_pitch;
                if src_off + row_len > host_bytes.len() {
                    break;
                }
                // SAFETY: Row lies strictly inside mapped subresource footprint.
                unsafe {
                    ptr::copy_nonoverlapping(
                        host_bytes.as_ptr().add(src_off),
                        dst_base.add(dst_off),
                        row_len,
                    );
                }
            }
        }

        if want_hashes {
            // SAFETY: Subresource footprint was just written into `mapped`.
            let h = unsafe { content_hash(mapped, &sub.fp, sub.row_count, sub.row_len) };
            hashes.push(((sub.title_level, sub.slice), h));
        }

        let mut fp = sub.fp;
        fp.Offset += base_offset;
        footprints.push((sub.subresource, fp));
        pieces.push((sub.title_level, sub.slice));
        total_bytes += sub.fp_total_bytes;
    }

    if footprints.is_empty() {
        return (None, pieces, hashes);
    }

    let n = footprints.len() as u64;
    engine
        .counters
        .requests_submitted
        .fetch_add(n, Ordering::Relaxed);
    engine
        .counters
        .fallback_hits
        .fetch_add(n, Ordering::Relaxed);
    engine
        .counters
        .bytes_streamed
        .fetch_add(total_bytes, Ordering::Relaxed);

    let step = DrainStep::Upload {
        into: Arc::clone(hosted),
        buffer,
        footprints,
    };
    (Some(step), pieces, hashes)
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

        assert_eq!(size_of::<DStorageErrorParametersRequest>(), 688);
        assert_eq!(
            std::mem::offset_of!(DStorageErrorParametersRequest, filename),
            0
        );
        assert_eq!(
            std::mem::offset_of!(DStorageErrorParametersRequest, request_name),
            520
        );
        assert_eq!(
            std::mem::offset_of!(DStorageErrorParametersRequest, request),
            584
        );
        assert_eq!(size_of::<DStorageErrorFirstFailure>(), 696);
        assert_eq!(std::mem::offset_of!(DStorageErrorFirstFailure, hresult), 0);
        assert_eq!(
            std::mem::offset_of!(DStorageErrorFirstFailure, command_type),
            4
        );
        assert_eq!(std::mem::offset_of!(DStorageErrorFirstFailure, payload), 8);
        assert_eq!(size_of::<DStorageErrorRecord>(), 704);
        assert_eq!(std::mem::offset_of!(DStorageErrorRecord, failure_count), 0);
        assert_eq!(std::mem::offset_of!(DStorageErrorRecord, first_failure), 8);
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
        assert_eq!(
            engine.backend(),
            HyperionBackendKind::OverlappedRebarFallback
        );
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
    unsafe extern "system" fn mock_factory_staging(_: *mut IDStorageFactory, size: u32) -> HRESULT {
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
    unsafe extern "system" fn mock_queue_err_rec(
        _: *mut IDStorageQueue1,
        _: *mut DStorageErrorRecord,
    ) {
    }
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
    unsafe extern "system" fn mock_queue2_comp_support(_: *mut IDStorageQueue2, format: u8) -> u32 {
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
                None,
                None,
                2048,
                DSTORAGE_STAGING_BUFFER_SIZE_32MB,
            )
            .expect("create mock DirectStorageRuntime")
        };

        // Verify 64-slot lock-free status-slot bitmask acquisition and release.
        let mut acquired = Vec::with_capacity(64);
        for expected in 0..64u32 {
            assert_eq!(rt.acquire_status_slot(), Some(expected));
            acquired.push(expected);
        }
        assert_eq!(rt.acquire_status_slot(), None);
        rt.release_status_slot(17);
        assert_eq!(rt.acquire_status_slot(), Some(17));
        for slot in acquired {
            rt.release_status_slot(slot);
        }
        assert_eq!(rt.acquire_status_slot(), Some(0));
        rt.release_status_slot(0);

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

    #[test]
    fn zstd_compression_format_and_mod_shadow_scanner_work_cleanly() {
        assert_eq!(
            dstorage_compression_for_codec(PgtxCodec::Zstd),
            Some(DSTORAGE_COMPRESSION_FORMAT_ZSTD)
        );
        assert_eq!(
            dstorage_compression_for_codec(PgtxCodec::GDeflate),
            Some(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE)
        );
        assert_eq!(
            dstorage_compression_for_codec(PgtxCodec::Uncompressed),
            Some(DSTORAGE_COMPRESSION_FORMAT_NONE)
        );
        assert_eq!(dstorage_compression_for_codec(PgtxCodec::Zlib), None);

        assert_eq!(size_of::<DStorageQueueDesc1>(), 40);
        assert_eq!(
            std::mem::offset_of!(DStorageQueueDesc1, compression_format),
            32
        );
        assert_eq!(
            std::mem::offset_of!(DStorageQueueDesc1, uses_gacl_shuffle_transform),
            36
        );

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "pegasus-hyperion-modshadow-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mod_a = root
            .join("mods")
            .join("vfs")
            .join("data")
            .join("ttdb")
            .join("ui");
        let mod_b = root
            .join("mods")
            .join("vfs")
            .join("pack")
            .join("story000")
            .join("data")
            .join("ttdb")
            .join("maps");
        fs::create_dir_all(&mod_a).unwrap();
        fs::create_dir_all(&mod_b).unwrap();
        fs::write(mod_a.join("platform.ttpf"), b"mod").unwrap();
        fs::write(mod_b.join("ttdb_maps.ttpf"), b"mod").unwrap();

        let ids = scan_modded_ttpf_archive_ids(&root);
        assert!(ids.contains(&archive_id_from_name("data/ttdb/ui/platform.ttpf")));
        assert!(ids.contains(&archive_id_from_name(
            "pack/story000/data/ttdb/maps/ttdb_maps.ttpf"
        )));
        assert_eq!(ids.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }
}
