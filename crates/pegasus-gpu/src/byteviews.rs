//! 64-bit byte-offset buffer Shader Resource View creation via
//! `ID3D12Device15::TryCreateShaderResourceView`.
//!
//! Microsoft's D3D12 runtime rejects element-indexed buffer SRVs whose upper
//! bound crosses the 4 GiB mark (`DXGI_ERROR_INVALID_CALL` + device removal),
//! even when the underlying buffer is larger than 4 GiB. Agility SDK 1.620+
//! exposes `ID3D12Device15::TryCreateShaderResourceView` paired with
//! `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` (when `D3D12_OPTIONS22` reports
//! `CreateByteOffsetViewsSupported = TRUE`), accepting full 64-bit byte spans
//! and returning a normal `HRESULT` error instead of removing the device.
//!
//! On hosts or translation layers without `OPTIONS22` (such as `vkd3d-proton`,
//! which does not impose the 4 GiB element-view cap), creation falls back
//! seamlessly to `ID3D12Device::CreateShaderResourceView`.

use std::ffi::c_void;
use std::sync::{Once as InitOnce, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_SRV_FLAGS, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_FEATURE,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SRV_DIMENSION, ID3D12Device, ID3D12Device14_Vtbl,
    ID3D12Resource as HostResource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, IUnknown as ComUnknown, Interface};

/// COM interface GUID for `ID3D12Device15`.
const IID_ID3D12_DEVICE15: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);

/// Feature constant `D3D12_FEATURE_D3D12_OPTIONS22`.
const FEATURE_D3D12_OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);

/// View dimension constant `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`.
const SRV_DIM_BUFFER_BYTE_OFFSET: D3D12_SRV_DIMENSION = D3D12_SRV_DIMENSION(12);

/// ABI layout of `D3D12_FEATURE_DATA_D3D12_OPTIONS22`.
#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
struct Options22Data {
    ser_actually_reorders: i32,
    create_byte_offset_views_supported: i32,
    max_1d_dispatch_size: u32,
    max_1d_dispatch_mesh_size: u32,
}

/// ABI layout of `D3D12_SHADER_RESOURCE_VIEW_DESC` populated with the
/// `D3D12_BUFFER_SRV_BYTE_OFFSET` union variant.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ByteOffsetSrvDesc {
    format: DXGI_FORMAT,
    view_dimension: D3D12_SRV_DIMENSION,
    component_mapping: u32,
    byte_offset: u64,
    byte_size: u64,
    structure_stride: u32,
    srv_flags: D3D12_BUFFER_SRV_FLAGS,
}

const _: () = assert!(
    std::mem::size_of::<ByteOffsetSrvDesc>()
        == std::mem::size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
);

/// Function pointer signature for `ID3D12Device15::TryCreateShaderResourceView`.
type TryCreateSrvFn = unsafe extern "system" fn(
    this: *mut c_void,
    resource: *mut c_void,
    desc: *const ByteOffsetSrvDesc,
    dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> HRESULT;

/// Cached `ID3D12Device15` dispatch state resolved once per host device.
struct ByteOffsetSrvApi {
    device15: ComUnknown,
    try_create_srv: TryCreateSrvFn,
}

// SAFETY: `ID3D12Device` and derived interfaces are thread-safe by D3D12 contract.
unsafe impl Send for ByteOffsetSrvApi {}
// SAFETY: `ID3D12Device` and derived interfaces are thread-safe by D3D12 contract.
unsafe impl Sync for ByteOffsetSrvApi {}

impl ByteOffsetSrvApi {
    fn probe(device: &ID3D12Device) -> Option<Self> {
        let mut caps = Options22Data::default();
        // SAFETY: `caps` is valid writable storage matching `Options22Data` size.
        let cap_query = unsafe {
            device.CheckFeatureSupport(
                FEATURE_D3D12_OPTIONS22,
                (&raw mut caps).cast(),
                std::mem::size_of::<Options22Data>() as u32,
            )
        };
        let byte_views_ok = cap_query.is_ok() && caps.create_byte_offset_views_supported != 0;

        let mut raw_iface: *mut c_void = std::ptr::null_mut();
        // SAFETY: `device` is a live COM object; `query` increments refcount on success.
        let qi_result = unsafe { device.query(&IID_ID3D12_DEVICE15, &mut raw_iface) };
        let iface = if qi_result.is_ok() && !raw_iface.is_null() {
            // SAFETY: ownership of the refcount obtained from `query` transfers to `ComUnknown`.
            Some(unsafe { ComUnknown::from_raw(raw_iface) })
        } else {
            None
        };

        tracing::info!(
            has_device15 = iface.is_some(),
            options22_err = ?cap_query.as_ref().err(),
            byte_offset_supported = byte_views_ok,
            "byteviews: probed ID3D12Device15 / D3D12_OPTIONS22 byte-offset buffer SRV capability"
        );

        if !byte_views_ok {
            return None;
        }
        let device15 = iface?;

        // `ID3D12Device15` appends `RegisterTrimNotificationCallback` (+0),
        // `UnregisterTrimNotificationCallback` (+1), and
        // `TryCreateShaderResourceView` (+2) immediately after `ID3D12Device14`.
        let vtbl_slot =
            std::mem::size_of::<ID3D12Device14_Vtbl>() / std::mem::size_of::<usize>() + 2;
        // SAFETY: `device15` is a validated `ID3D12Device15` COM object whose vtable
        // contains at least `vtbl_slot + 1` function pointers.
        let try_create_srv = unsafe {
            let vtbl = *(device15.as_raw().cast::<*const TryCreateSrvFn>());
            *vtbl.add(vtbl_slot)
        };

        Some(Self {
            device15,
            try_create_srv,
        })
    }

    fn try_create(
        &self,
        resource: &HostResource,
        desc: &ByteOffsetSrvDesc,
        dest: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> HRESULT {
        // SAFETY: valid `ID3D12Device15`, live `ID3D12Resource`, valid descriptor pointer & handle.
        unsafe { (self.try_create_srv)(self.device15.as_raw(), resource.as_raw(), desc, dest) }
    }
}

fn cached_api(device: &ID3D12Device) -> Option<&'static ByteOffsetSrvApi> {
    static API: OnceLock<Option<ByteOffsetSrvApi>> = OnceLock::new();
    API.get_or_init(|| ByteOffsetSrvApi::probe(device)).as_ref()
}

/// Converts an element-addressed buffer SRV descriptor into its 64-bit
/// byte-offset equivalent using `element_bytes` per element.
fn build_byte_offset_desc(
    src: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element_bytes: u64,
) -> ByteOffsetSrvDesc {
    // SAFETY: Caller guarantees `src` describes a buffer SRV.
    let buf = unsafe { src.Anonymous.Buffer };
    ByteOffsetSrvDesc {
        format: src.Format,
        view_dimension: SRV_DIM_BUFFER_BYTE_OFFSET,
        component_mapping: src.Shader4ComponentMapping,
        byte_offset: buf.FirstElement.saturating_mul(element_bytes),
        byte_size: u64::from(buf.NumElements).saturating_mul(element_bytes),
        structure_stride: buf.StructureByteStride,
        srv_flags: buf.Flags,
    }
}

/// Name the descriptor paths write buffer views through (`byteviews::srv`).
pub(crate) use self::wide_offset_srv as srv;

/// Writes a buffer Shader Resource View described by `desc` into CPU slot `at`.
///
/// Uses `ID3D12Device15::TryCreateShaderResourceView` with 64-bit byte offsets
/// whenever supported and `element > 0`, preventing D3D12's 4 GiB element-view
/// device removal on large virtual-memory shadow buffers. Falls back to standard
/// `CreateShaderResourceView` when the capability is absent or `element == 0`.
pub(crate) fn wide_offset_srv(
    device: &ID3D12Device,
    buffer: &HostResource,
    srv_desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    elem_bytes: u64,
    dest_slot: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(api) = (elem_bytes > 0).then(|| cached_api(device)).flatten() else {
        // SAFETY: `buffer` is a live D3D12 resource and `dest_slot` belongs to a host descriptor heap.
        unsafe { device.CreateShaderResourceView(buffer, Some(srv_desc), dest_slot) };
        crate::shows::wrote(dest_slot, Some(buffer), "buffer SRV");
        return;
    };

    let byte_desc = build_byte_offset_desc(srv_desc, elem_bytes);
    let hr = api.try_create(buffer, &byte_desc, dest_slot);
    if hr.is_ok() {
        crate::shows::wrote(dest_slot, Some(buffer), "buffer SRV");
        return;
    }

    static LOG_REFUSED: InitOnce = InitOnce::new();
    LOG_REFUSED.call_once(|| {
        tracing::warn!(
            err = %windows::core::Error::from(hr),
            dxgi_format = byte_desc.format.0,
            byte_offset = format_args!("{:#x}", byte_desc.byte_offset),
            byte_size = format_args!("{:#x}", byte_desc.byte_size),
            stride = byte_desc.structure_stride,
            flags = byte_desc.srv_flags.0,
            "byteviews: TryCreateShaderResourceView rejected descriptor; leaving slot unchanged"
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_SHADER_RESOURCE_VIEW_DESC_0,
        D3D12_SRV_DIMENSION_BUFFER,
    };

    #[test]
    fn byte_offset_desc_translates_past_4gib_ranges_accurately() {
        let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT(39), // DXGI_FORMAT_R32_TYPELESS
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: 0x1688,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0x4000_0010, // > 4 GiB when multiplied by 4
                    NumElements: 256,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };

        let converted = build_byte_offset_desc(&raw_srv, 4);
        assert_eq!(converted.format.0, 39);
        assert_eq!(converted.view_dimension, SRV_DIM_BUFFER_BYTE_OFFSET);
        assert_eq!(converted.component_mapping, 0x1688);
        assert_eq!(converted.byte_offset, 0x1_0000_0040);
        assert_eq!(converted.byte_size, 1024);
        assert_eq!(converted.structure_stride, 0);
        assert_eq!(converted.srv_flags, D3D12_BUFFER_SRV_FLAG_RAW);
    }

    #[test]
    fn options22_struct_matches_d3d12_abi_width() {
        assert_eq!(std::mem::size_of::<Options22Data>(), 16);
    }
}
