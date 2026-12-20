//! Emulated D3D12.X device singleton, COM interface routing, virtual-memory range
//! reporting, and `CheckFeatureSupport` queries.
//!
//! Title code accesses fields embedded immediately after the 16-byte COM header
//! (`null_cbv_va` and the out-of-line command-recording flag word) to decide whether
//! commands may be packet-inlined or must dispatch through the device vtable.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrder};

use crate::object::{self, HRESULT, Iid, Object, Table, This, guid, guid_text};
use crate::object::{E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, S_FALSE, S_OK};
use crate::{descriptor, resource, root, signature};
use crate::{dxgi, fence, frame, list, pipeline, query, queue};

/// `DXGI_ERROR_UNSUPPORTED` returned when no requested feature level is supported.
const DXGI_ERROR_UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

/// Highest D3D feature level reported by the virtual console device (`D3D_FEATURE_LEVEL_12_2`).
const MAX_FEATURE_LEVEL: u32 = 0xC200;

/// Verified D3D12.X interface layout version (`2.4`).
pub const CHECKED_VERSION: u32 = 0x0002_0004;

/// Parses a canonical 36-character lowercase/uppercase UUID string into Win32 little-endian [`Iid`] bytes.
pub(super) const fn parse_com_iid(spec: &str) -> Iid {
    const fn nibble(byte: u8) -> u8 {
        match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => panic!("invalid hex digit in COM IID"),
        }
    }
    const fn hex_byte(raw: &[u8], at: usize) -> u8 {
        (nibble(raw[at]) << 4) | nibble(raw[at + 1])
    }
    const fn hex_u16(raw: &[u8], at: usize) -> u16 {
        ((hex_byte(raw, at) as u16) << 8) | (hex_byte(raw, at + 2) as u16)
    }
    const fn hex_u32(raw: &[u8], at: usize) -> u32 {
        ((hex_u16(raw, at) as u32) << 16) | (hex_u16(raw, at + 4) as u32)
    }

    let raw = spec.as_bytes();
    assert!(raw.len() == 36, "COM IID string must be 36 ASCII bytes");
    assert!(
        raw[8] == b'-' && raw[13] == b'-' && raw[18] == b'-' && raw[23] == b'-',
        "COM IID string must use hyphenated 8-4-4-4-12 layout"
    );

    let d1 = hex_u32(raw, 0);
    let d2 = hex_u16(raw, 9);
    let d3 = hex_u16(raw, 14);
    let d4 = [
        hex_byte(raw, 19),
        hex_byte(raw, 21),
        hex_byte(raw, 24),
        hex_byte(raw, 26),
        hex_byte(raw, 28),
        hex_byte(raw, 30),
        hex_byte(raw, 32),
        hex_byte(raw, 34),
    ];
    guid(d1, d2, d3, d4)
}

/// Primary `ID3D12Device` interface identifier (also exported as data to titles).
pub static IID: Iid = parse_com_iid("189819f1-1db6-4b57-be54-1821339b85f7");

/// Extended device interfaces (`ID3D12Device1`..`ID3D12Device8` and `ID3D12Device11`).
const EXTENDED_DEVICE_IIDS: [Iid; 9] = [
    parse_com_iid("77acce80-638e-4e65-8895-c1f23386863e"), // ID3D12Device1
    parse_com_iid("30baa41e-b15b-475c-a0bb-1af5c5b64328"), // ID3D12Device2
    parse_com_iid("81dadc15-2bad-4392-93c5-101345c4aa98"), // ID3D12Device3
    parse_com_iid("e865df17-a9ee-46f9-a463-3098315aa2e5"), // ID3D12Device4
    parse_com_iid("8b4f173b-2fea-4b80-8f58-4307191ab95d"), // ID3D12Device5
    parse_com_iid("c70b221b-40e4-4a17-89af-025a0727a6dc"), // ID3D12Device6
    parse_com_iid("5c014b53-68a1-4b9b-8bd1-dd6046b9358b"), // ID3D12Device7
    parse_com_iid("728f1fa2-ea11-4a9f-9b52-9b42a484d5c9"), // ID3D12Device8
    parse_com_iid("5405c344-d457-444e-b4dd-2366e45aee39"), // ID3D12Device11
];

const DEVICE11_IID: Iid = EXTENDED_DEVICE_IIDS[8];

/// Records whether the title instantiated the device with `ID3D12Device11`, which
/// signals the newer command-list and command-queue vtable layouts.
static USE_NEWER_ABI: AtomicBool = AtomicBool::new(false);

/// Returns `true` when the title created the device using `ID3D12Device11`.
pub(crate) fn newer() -> bool {
    USE_NEWER_ABI.load(AtomicOrder::Relaxed)
}

/// Returns `true` if `iid` identifies `ID3D12Device` or any supported derived level.
pub(crate) fn is_device(iid: *const Iid) -> bool {
    object::is(iid, &[IID]) || object::is(iid, &EXTENDED_DEVICE_IIDS)
}

/// Shared COM interface resolver used by both the D3D12 and DXGI device views.
pub(super) fn device_interface(iid: *const Iid, d3d_view: This, dxgi_view: This) -> Option<This> {
    if is_device(iid) {
        return Some(d3d_view);
    }
    if object::is(iid, &dxgi::DEVICE_IIDS) {
        return Some(dxgi_view);
    }
    None
}

/// Console D3D12.X device object layout inspected directly by inlined title code.
#[repr(C)]
pub struct Device {
    header: Object,
    /// GPU virtual address of a null constant buffer (currently unset).
    null_cbv_gpu_va: u64,
    /// First word non-zero disables title command inlining so every call enters the vtable.
    inline_control: [u32; 16],
}

const _: () = assert!(size_of::<Device>() == 0x58);

/// Process-wide emulated D3D12.X device singleton.
pub(crate) static DEVICE: Device = Device {
    header: Object::new(&DEVICE_VTABLE),
    null_cbv_gpu_va: 0,
    inline_control: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

/// `d3d12_xs!D3D12CreateDeviceX` entry point.
pub extern "system" fn create(
    _adapter_ptr: *const c_void,
    init_params: *const u32,
    requested_iid: *const Iid,
    out_device: *mut This,
) -> HRESULT {
    // SAFETY: Caller supplies readable pointers or null.
    let (Some(&iface_ver), Some(req_iid)) =
        (unsafe { (init_params.as_ref(), requested_iid.as_ref()) })
    else {
        return E_INVALIDARG;
    };

    tracing::info!(
        iface_version = format_args!("{iface_ver:#x}"),
        "D3D12.X device creation requested"
    );
    if iface_ver != CHECKED_VERSION {
        tracing::warn!(
            iface_version = format_args!("{iface_ver:#x}"),
            expected = format_args!("{CHECKED_VERSION:#x}"),
            "D3D12.X interface version differs from verified layout"
        );
    }

    if !is_device(req_iid) {
        tracing::warn!(
            requested_iid = %guid_text(req_iid),
            "rejecting unsupported D3D12.X device IID"
        );
        return E_NOINTERFACE;
    }

    // Null output pointer is a capability probe; do not flip ABI state.
    if out_device.is_null() {
        return S_FALSE;
    }

    if *req_iid == DEVICE11_IID {
        USE_NEWER_ABI.store(true, AtomicOrder::Relaxed);
    }
    object::answer(object::DEVICE, req_iid, Some(device()), out_device)
}

/// Returns the COM pointer for the process-wide emulated D3D12.X device.
pub(crate) fn device() -> This {
    (&raw const DEVICE).cast()
}

/// Input/output parameter block for `D3D12ConfigureVirtualMemoryX`.
#[repr(C)]
pub struct VirtualMemory {
    vm_flags: u32,
    /// GPU page table reservation measured in 4 MiB pages.
    page_table_4mb_count: u32,
    /// Bytes preserved across process restarts for scanout.
    preserved_fb_bytes: u32,
    /// Output: lowest valid GPU/CPU unified address.
    min_gpu_va: u64,
    /// Output: highest valid GPU/CPU unified address.
    max_gpu_va: u64,
}

const _: () = assert!(size_of::<VirtualMemory>() == 0x20);

/// `d3d12_xs!D3D12ConfigureVirtualMemoryX`: reports the process's entire user-mode
/// virtual address range because unified console GPU addresses match CPU addresses.
pub extern "system" fn configure_virtual_memory(params: *mut VirtualMemory) -> HRESULT {
    if params.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Caller initializes input fields and provides writable output slots.
    unsafe {
        let vm_flags = (&raw const (*params).vm_flags).read();
        let page_table_4mb_count = (&raw const (*params).page_table_4mb_count).read();
        let preserved_fb_bytes = (&raw const (*params).preserved_fb_bytes).read();
        tracing::debug!(
            vm_flags,
            page_table_4mb_count,
            preserved_fb_bytes,
            "configuring console virtual memory window"
        );
        let (min_addr, max_addr) = query_user_va_bounds();
        (&raw mut (*params).min_gpu_va).write(min_addr);
        (&raw mut (*params).max_gpu_va).write(max_addr);
    }
    S_OK
}

fn query_user_va_bounds() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    // SAFETY: `SYSTEM_INFO` is POD and completely initialized by `GetSystemInfo`.
    let mut sys = unsafe { std::mem::zeroed::<SYSTEM_INFO>() };
    // SAFETY: Valid mutable pointer to `SYSTEM_INFO`.
    unsafe { GetSystemInfo(&mut sys) };
    (
        sys.lpMinimumApplicationAddress as u64,
        sys.lpMaximumApplicationAddress as u64,
    )
}

extern "system" fn device_query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let resolved = device_interface(iid, this, dxgi::device());
    object::answer(object::DEVICE, iid, resolved, out)
}

extern "system" fn device_node_count(_: This) -> u32 {
    1
}

/// Console `D3D12_FEATURE_DATA_D3D12_OPTIONS` layout (16 DWORDs, including console slot 11).
#[repr(C)]
#[derive(Clone, Copy)]
struct ConsoleOptionsData {
    double_precision_ops: u32,
    output_merger_logic_op: u32,
    min_precision_support: u32,
    tiled_resources_tier: u32,
    resource_binding_tier: u32,
    ps_stencil_ref: u32,
    typed_uav_load_additional: u32,
    rovs_supported: u32,
    conservative_raster_tier: u32,
    max_gpu_va_bits_per_resource: u32,
    standard_swizzle_64kb: u32,
    console_reserved: u32,
    cross_node_sharing_tier: u32,
    cross_adapter_row_major: u32,
    vp_rt_index_any_stage: u32,
    resource_heap_tier: u32,
}

const _: () = assert!(size_of::<ConsoleOptionsData>() == 64);

const CONSOLE_RDNA2_OPTIONS: ConsoleOptionsData = ConsoleOptionsData {
    double_precision_ops: 1,
    output_merger_logic_op: 1,
    min_precision_support: 2,
    tiled_resources_tier: 3,
    resource_binding_tier: 3,
    ps_stencil_ref: 1,
    typed_uav_load_additional: 1,
    rovs_supported: 1,
    conservative_raster_tier: 3,
    max_gpu_va_bits_per_resource: 40,
    standard_swizzle_64kb: 0,
    console_reserved: 0,
    cross_node_sharing_tier: 0,
    cross_adapter_row_major: 0,
    vp_rt_index_any_stage: 1,
    resource_heap_tier: 2,
};

/// `D3D12_FEATURE_DATA_FEATURE_LEVELS` payload for feature query 2.
#[repr(C)]
struct FeatureLevelRequest {
    count: u32,
    requested: *const u32,
    highest: u32,
}

#[derive(Clone, Copy)]
enum FeatureQueryKind {
    Options,
    Architecture,
    FeatureLevels,
    FormatSupport,
    MultisampleQuality,
}

impl FeatureQueryKind {
    fn decode(raw: u32) -> Option<(Self, usize)> {
        match raw {
            0 => Some((Self::Options, size_of::<ConsoleOptionsData>())),
            1 => Some((Self::Architecture, 16)),
            2 => Some((Self::FeatureLevels, size_of::<FeatureLevelRequest>())),
            3 => Some((Self::FormatSupport, 12)),
            4 => Some((Self::MultisampleQuality, 16)),
            _ => None,
        }
    }
}

unsafe fn answer_feature_levels(req: *mut FeatureLevelRequest) -> HRESULT {
    // SAFETY: Caller verified non-null `req` spanning `size_of::<FeatureLevelRequest>()`.
    let (levels_ptr, count) = unsafe {
        (
            (&raw const (*req).requested).read_unaligned(),
            (&raw const (*req).count).read_unaligned(),
        )
    };
    if levels_ptr.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: Non-null `levels_ptr` points to `count` readable `u32` feature levels.
    let candidates = unsafe { std::slice::from_raw_parts(levels_ptr, count as usize) };
    let chosen = candidates
        .iter()
        .copied()
        .filter(|&lvl| lvl <= MAX_FEATURE_LEVEL)
        .max();
    let Some(best_level) = chosen else {
        return DXGI_ERROR_UNSUPPORTED;
    };
    // SAFETY: Output field lies inside validated `req` storage.
    unsafe { (&raw mut (*req).highest).write_unaligned(best_level) };
    S_OK
}

extern "system" fn check_feature_support(
    _this: This,
    query_id: u32,
    out_buf: *mut c_void,
    buf_bytes: u32,
) -> HRESULT {
    let Some((kind, expected_bytes)) = FeatureQueryKind::decode(query_id) else {
        tracing::warn!(
            feature_id = query_id,
            byte_len = buf_bytes,
            "unsupported D3D12.X CheckFeatureSupport query"
        );
        return E_NOTIMPL;
    };

    if out_buf.is_null() || (buf_bytes as usize) != expected_bytes {
        return E_INVALIDARG;
    }

    let words = out_buf.cast::<u32>();
    // SAFETY: Each arm operates strictly within `expected_bytes` using unaligned accesses
    // and reads only caller-initialized input fields.
    unsafe {
        match kind {
            FeatureQueryKind::Options => {
                out_buf
                    .cast::<ConsoleOptionsData>()
                    .write_unaligned(CONSOLE_RDNA2_OPTIONS);
                S_OK
            }
            FeatureQueryKind::Architecture => {
                if words.read_unaligned() != 0 {
                    return E_INVALIDARG;
                }
                // Single coherent UMA node, non-tile-based renderer.
                words.add(1).cast::<[u32; 3]>().write_unaligned([0, 1, 1]);
                S_OK
            }
            FeatureQueryKind::FeatureLevels => answer_feature_levels(out_buf.cast()),
            FeatureQueryKind::FormatSupport => {
                words
                    .add(1)
                    .cast::<[u32; 2]>()
                    .write_unaligned([0x7FFF_FFFF, 0xFFFF]);
                S_OK
            }
            FeatureQueryKind::MultisampleQuality => {
                let sample_count = words.add(1).read_unaligned();
                let supported = u32::from(matches!(sample_count, 1 | 2 | 4 | 8));
                words.add(3).write_unaligned(supported);
                S_OK
            }
        }
    }
}

/// Precompiled pipeline-library lookup fallback (vtable offsets `0x1C8` and `0x218`).
/// Clears `out_pso` and returns `E_NOTIMPL` so the title takes standard PSO creation.
extern "system" fn pso_library_lookup_fallback<const VTABLE_OFFSET: usize>(
    _: This,
    _blob: *const u8,
    _iid: *const Iid,
    out_pso: *mut This,
) -> HRESULT {
    if !out_pso.is_null() {
        // SAFETY: Caller passed a writable pointer slot for the returned PSO.
        unsafe { out_pso.write(std::ptr::null()) };
    }
    E_NOTIMPL
}

/// Builds the 160-slot D3D12.X device vtable from declarative `(slot, fn_ptr)` bindings
/// while statically checking bounds and monotonic non-duplicate slot order.
const fn build_device_vtable() -> Table<160> {
    let bindings: &[(usize, *const ())] = &[
        (0, device_query_interface as *const ()), // 0x000 QueryInterface
        (7, device_node_count as *const ()),      // 0x038 GetNodeCount
        (8, queue::create as *const ()),          // 0x040 CreateCommandQueue
        (9, list::create_allocator as *const ()), // 0x048 CreateCommandAllocator
        (10, pipeline::create_graphics as *const ()), // 0x050 CreateGraphicsPipelineState
        (11, pipeline::create_compute as *const ()), // 0x058 CreateComputePipelineState
        (12, list::create_list as *const ()),     // 0x060 CreateCommandList
        (13, check_feature_support as *const ()), // 0x068 CheckFeatureSupport
        (14, descriptor::create_heap as *const ()), // 0x070 CreateDescriptorHeap
        (15, descriptor::increment_size as *const ()), // 0x078 GetDescriptorHandleIncrementSize
        (16, root::create as *const ()),          // 0x080 CreateRootSignature
        (17, descriptor::create_cbv as *const ()), // 0x088 CreateConstantBufferView
        (18, descriptor::create_srv as *const ()), // 0x090 CreateShaderResourceView
        (19, descriptor::create_uav as *const ()), // 0x098 CreateUnorderedAccessView
        (20, descriptor::create_rtv as *const ()), // 0x0A0 CreateRenderTargetView
        (21, descriptor::create_dsv as *const ()), // 0x0A8 CreateDepthStencilView
        (22, descriptor::create_sampler as *const ()), // 0x0B0 CreateSampler
        (23, descriptor::copy as *const ()),      // 0x0B8 CopyDescriptors
        (24, descriptor::copy_simple as *const ()), // 0x0C0 CopyDescriptorsSimple
        (25, resource::allocation_info as *const ()), // 0x0C8 GetResourceAllocationInfo
        (26, resource::custom_heap_properties as *const ()), // 0x0D0 GetCustomHeapProperties
        (27, resource::create_committed as *const ()), // 0x0D8 CreateCommittedResource
        (28, resource::create_heap as *const ()), // 0x0E0 CreateHeap
        (29, resource::create_placed as *const ()), // 0x0E8 CreatePlacedResource
        (36, fence::create as *const ()),         // 0x120 CreateFence
        (38, resource::copyable_footprints as *const ()), // 0x130 GetCopyableFootprints
        (39, query::create as *const ()),         // 0x138 CreateQueryHeap
        (41, signature::create as *const ()),     // 0x148 CreateCommandSignature
        (48, queue::create_x as *const ()),       // 0x180 CreateCommandQueueX
        (57, pso_library_lookup_fallback::<0x1C8> as *const ()), // 0x1C8
        (61, descriptor::create_sampler_x as *const ()), // 0x1E8 CreateSamplerX
        (62, pipeline::create_compute_x as *const ()), // 0x1F0 CreateComputePipelineStateX
        (67, pso_library_lookup_fallback::<0x218> as *const ()), // 0x218
        (69, object::ignore as *const ()),        // 0x228 Debug error filter no-op
        (70, descriptor::create_placed_srv as *const ()), // 0x230 CreatePlacedShaderResourceViewX
        (71, descriptor::create_placed_uav as *const ()), // 0x238 CreatePlacedUnorderedAccessViewX
        (73, list::create_list_x as *const ()),   // 0x248 CreateCommandListX
        // Slots 74/75 (0x250/0x258: RegisterPagePoolX / UnregisterPagePoolX) stay unhooked;
        // streaming runs outside the console pager (`crate::pager`).
        // Slot 76 (CreateCommittedResourceX) shares PC layout plus unused DCC options.
        (76, resource::create_committed as *const ()), // 0x260 CreateCommittedResourceX
        (78, frame::set_interval as *const ()),        // 0x270 SetFrameIntervalX
        (79, frame::schedule as *const ()),            // 0x278 ScheduleFrameEventX
        (80, frame::wait as *const ()),                // 0x280 WaitFrameEventX
        (81, frame::statistics as *const ()),          // 0x288 GetFrameStatisticsX
        (86, pipeline::create_stream as *const ()),    // 0x2B0 CreatePipelineState
        (108, resource::allocation_info2 as *const ()), // 0x360 GetResourceAllocationInfo2
        (127, resource::create_committed3 as *const ()), // 0x3F8 CreateCommittedResource3
        (133, resource::create_at_address as *const ()), // 0x428 CreatePlacedResourceAtAddressX
    ];

    let mut table = object::d3d12_object(object::missing_table::<{ object::DEVICE }, 160>());
    let mut i = 0;
    while i < bindings.len() {
        let (slot, func) = bindings[i];
        assert!(slot < 160, "device vtable slot out of range");
        if i > 0 {
            assert!(
                slot > bindings[i - 1].0,
                "device vtable bindings must be strictly sorted without duplicates"
            );
        }
        table[slot] = func;
        i += 1;
    }
    Table(table)
}

static DEVICE_VTABLE: Table<160> = build_device_vtable();

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    fn run_feature_query<T>(feature_id: u32, payload: &mut T) -> HRESULT {
        check_feature_support(
            null(),
            feature_id,
            std::ptr::from_mut(payload).cast(),
            size_of::<T>() as u32,
        )
    }

    #[test]
    fn com_iid_parser_matches_canonical_guids() {
        assert_eq!(guid_text(&IID), "189819f1-1db6-4b57-be54-1821339b85f7");
        let expected = [
            "77acce80-638e-4e65-8895-c1f23386863e",
            "30baa41e-b15b-475c-a0bb-1af5c5b64328",
            "81dadc15-2bad-4392-93c5-101345c4aa98",
            "e865df17-a9ee-46f9-a463-3098315aa2e5",
            "8b4f173b-2fea-4b80-8f58-4307191ab95d",
            "c70b221b-40e4-4a17-89af-025a0727a6dc",
            "5c014b53-68a1-4b9b-8bd1-dd6046b9358b",
            "728f1fa2-ea11-4a9f-9b52-9b42a484d5c9",
            "5405c344-d457-444e-b4dd-2366e45aee39",
        ];
        for (iid, text) in EXTENDED_DEVICE_IIDS.iter().zip(expected) {
            assert_eq!(guid_text(iid), text);
        }
    }

    #[test]
    fn feature_support_validates_sizes_and_preserves_input_fields() {
        for (id, expected_len) in [(0, 64), (1, 16), (2, 24), (3, 12), (4, 16)] {
            let mut sentinel = [u64::MAX; 9];
            assert_eq!(
                check_feature_support(null(), id, null_mut(), expected_len),
                E_INVALIDARG
            );
            for bad_len in [expected_len - 1, expected_len + 1] {
                assert_eq!(
                    check_feature_support(null(), id, sentinel.as_mut_ptr().cast(), bad_len),
                    E_INVALIDARG
                );
            }
            assert_eq!(sentinel, [u64::MAX; 9]);
        }
        assert_eq!(check_feature_support(null(), 5, null_mut(), 0), E_NOTIMPL);

        let mut opts = [0u32; 16];
        assert_eq!(run_feature_query(0, &mut opts), S_OK);
        assert_eq!(opts, [1, 1, 2, 3, 3, 1, 1, 1, 3, 40, 0, 0, 0, 0, 1, 2]);

        let mut arch = [1u32, 2, 3, 4];
        assert_eq!(run_feature_query(1, &mut arch), E_INVALIDARG);
        assert_eq!(arch, [1, 2, 3, 4]);
        arch[0] = 0;
        assert_eq!(run_feature_query(1, &mut arch), S_OK);
        assert_eq!(arch, [0, 0, 1, 1]);

        let mut fmt = [u32::MAX; 3];
        assert_eq!(run_feature_query(3, &mut fmt), S_OK);
        assert_eq!(fmt, [u32::MAX, 0x7FFF_FFFF, 0xFFFF]);

        for samples in 0u32..=16 {
            let mut ms = [87, samples, 99, 42];
            assert_eq!(run_feature_query(4, &mut ms), S_OK);
            let want = u32::from(matches!(samples, 1 | 2 | 4 | 8));
            assert_eq!(ms, [87, samples, 99, want]);
        }
    }

    #[test]
    fn feature_level_selection_keeps_output_unchanged_on_error() {
        let levels = [0xC201, 0, 0xC100, 0xB000, 0xC200];
        let mut req = FeatureLevelRequest {
            count: 0,
            requested: null(),
            highest: 42,
        };
        assert_eq!(run_feature_query(2, &mut req), E_INVALIDARG);
        req.requested = levels.as_ptr();
        for (count, hr, expect_highest) in [
            (0, DXGI_ERROR_UNSUPPORTED, 42),
            (1, DXGI_ERROR_UNSUPPORTED, 42),
            (2, S_OK, 0),
            (4, S_OK, 0xC100),
            (5, S_OK, 0xC200),
        ] {
            req.count = count;
            assert_eq!(run_feature_query(2, &mut req), hr);
            assert_eq!(req.highest, expect_highest);
        }
    }

    #[test]
    fn device_query_interface_routes_d3d12_and_dxgi_families() {
        let local_obj = Object::new(&DEVICE_VTABLE);
        let mut out = null();
        for id in std::iter::once(IID).chain(EXTENDED_DEVICE_IIDS) {
            assert_eq!(device_query_interface(&local_obj, &id, &mut out), S_OK);
            assert_eq!(out, &raw const local_obj);
            assert_eq!(object::release(out), 0);
        }
        for id in dxgi::DEVICE_IIDS {
            assert_eq!(device_query_interface(&local_obj, &id, &mut out), S_OK);
            assert_eq!(out, dxgi::device());
            object::release(out);
        }
        assert_eq!(
            device_query_interface(&local_obj, null(), &mut out),
            E_NOINTERFACE
        );
        assert!(out.is_null());
    }

    #[test]
    fn create_probe_and_invalid_arguments() {
        for id in [IID, DEVICE11_IID] {
            assert_eq!(create(null(), &CHECKED_VERSION, &id, null_mut()), S_FALSE);
        }
        let mut out = device();
        assert_eq!(create(null(), null(), &IID, &mut out), E_INVALIDARG);
        assert_eq!(
            create(null(), &CHECKED_VERSION, &[0; 16], &mut out),
            E_NOINTERFACE
        );
        assert_eq!(out, device());
    }

    #[test]
    fn configure_virtual_memory_writes_user_va_range() {
        assert_eq!(configure_virtual_memory(null_mut()), E_INVALIDARG);
        let mut vm = VirtualMemory {
            vm_flags: 1,
            page_table_4mb_count: 4,
            preserved_fb_bytes: 0,
            min_gpu_va: 0,
            max_gpu_va: 0,
        };
        assert_eq!(configure_virtual_memory(&mut vm), S_OK);
        assert!(vm.max_gpu_va > vm.min_gpu_va);
    }
}
