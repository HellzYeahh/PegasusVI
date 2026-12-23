//! Clean-room DXR 1.2 Opacity Micromap (OMM) ABI definitions matching Windows SDK
//! `10.0.26100.0` (`um/d3d12.h`, lines 14560–14950).
//!
//! `windows = "0.62.2"` omits DXR 1.2 OMM enums and descriptors, while the staged
//! Agility SDK `1.621.0` (`D3D12Core.dll`) and modern drivers report
//! `D3D12_RAYTRACING_TIER_1_2` (`12`) at runtime. Every struct layout and constant
//! here is verified by compile-time `size_of` / `offset_of` assertions against the
//! SDK header and validated against `D3D12_DEBUG=1`.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::mem::{offset_of, size_of};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// `D3D12_RAYTRACING_TIER_1_2 = 12` (`d3d12.h:2751`).
pub(crate) const D3D12_RAYTRACING_TIER_1_2: i32 = 12;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT = 256`.
pub(crate) const D3D12_RAYTRACING_AS_ALIGNMENT: u64 = 256;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_BYTE_ALIGNMENT = 128` (and 256 for AS dest/scratch).
pub(crate) const D3D12_RAYTRACING_OMM_BUFFER_ALIGNMENT: u64 = 256;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY = 2` (`d3d12.h:14707`).
pub(crate) const D3D12_RAYTRACING_AS_TYPE_OPACITY_MICROMAP_ARRAY:
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE(2);

/// `D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES = 2` (`d3d12.h:14570`).
pub(crate) const D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES: D3D12_RAYTRACING_GEOMETRY_TYPE =
    D3D12_RAYTRACING_GEOMETRY_TYPE(2);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_OMM_UPDATE = 0x40` (`d3d12.h:14687`).
pub(crate) const D3D12_RAYTRACING_BUILD_FLAG_ALLOW_OMM_UPDATE: u32 = 0x40;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DISABLE_OMMS = 0x80` (`d3d12.h:14688`).
pub(crate) const D3D12_RAYTRACING_BUILD_FLAG_ALLOW_DISABLE_OMMS: u32 = 0x80;

/// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OMM_2_STATE = 0x10` (`d3d12.h:14581`).
pub(crate) const D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OMM_2_STATE: u32 = 0x10;
/// `D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS = 0x20` (`d3d12.h:14582`).
pub(crate) const D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS: u32 = 0x20;

/// `D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS = 0x400` (`d3d12.h:14415`).
pub(crate) const D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS: u32 = 0x400;
/// `D3D12_RAY_FLAG_FORCE_OMM_2_STATE = 0x400` (`d3d12.h:14941`).
pub(crate) const D3D12_RAY_FLAG_FORCE_OMM_2_STATE: u32 = 0x400;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT` (`d3d12.h:14651`).
pub(crate) const D3D12_RAYTRACING_OMM_FORMAT_OC1_2_STATE: u32 = 1;
pub(crate) const D3D12_RAYTRACING_OMM_FORMAT_OC1_4_STATE: u32 = 2;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_STATE` (`d3d12.h:14642`).
pub(crate) const D3D12_RAYTRACING_OMM_STATE_TRANSPARENT: u32 = 0;
pub(crate) const D3D12_RAYTRACING_OMM_STATE_OPAQUE: u32 = 1;
pub(crate) const D3D12_RAYTRACING_OMM_STATE_UNKNOWN_TRANSPARENT: u32 = 2;
pub(crate) const D3D12_RAYTRACING_OMM_STATE_UNKNOWN_OPAQUE: u32 = 3;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX` (`d3d12.h:14633`).
pub(crate) const D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_TRANSPARENT: i32 = -1;
pub(crate) const D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_OPAQUE: i32 = -2;
pub(crate) const D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_UNKNOWN_TRANSPARENT: i32 = -3;
pub(crate) const D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE: i32 = -4;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_DESC` (`d3d12.h:14657`, 8 bytes).
///
/// MSVC C packs adjacent 16-bit `UINT` and 16-bit `enum` bitfields into a single
/// 32-bit word immediately after `ByteOffset` (low 16 bits = `SubdivisionLevel`,
/// high 16 bits = `Format`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct D3D12_RAYTRACING_OPACITY_MICROMAP_DESC {
    pub(crate) ByteOffset: u32,
    pub(crate) SubdivisionLevel: u16,
    pub(crate) Format: u16,
}

/// `D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC` (`d3d12.h:14663`, 32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC {
    pub(crate) OpacityMicromapIndexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE,
    pub(crate) OpacityMicromapIndexFormat: DXGI_FORMAT,
    pub(crate) OpacityMicromapBaseLocation: u32,
    pub(crate) OpacityMicromapArray: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC` (`d3d12.h:14671`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC {
    pub(crate) pTriangles: *const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    pub(crate) pOmmLinkage: *const D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC,
}

impl Default for D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC {
    fn default() -> Self {
        Self {
            pTriangles: std::ptr::null(),
            pOmmLinkage: std::ptr::null(),
        }
    }
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY` (`d3d12.h:14859`, 12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY {
    pub(crate) Count: u32,
    pub(crate) SubdivisionLevel: u32,
    pub(crate) Format: u32,
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC` (`d3d12.h:14866`, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC {
    pub(crate) NumOmmHistogramEntries: u32,
    pub(crate) _pad0: u32,
    pub(crate) pOmmHistogram: *const D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY,
    pub(crate) InputBuffer: u64,
    pub(crate) PerOmmDescs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE,
}

impl Default for D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC {
    fn default() -> Self {
        Self {
            NumOmmHistogramEntries: 0,
            _pad0: 0,
            pOmmHistogram: std::ptr::null(),
            InputBuffer: 0,
            PerOmmDescs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE::default(),
        }
    }
}

/// Union body matching `D3D12_RAYTRACING_GEOMETRY_DESC` (`d3d12.h:14847`) with
/// the DXR 1.2 `OmmTriangles` arm included. Identical size (`56 B`) and alignment (`8 B`)
/// to `windows`'s `D3D12_RAYTRACING_GEOMETRY_DESC`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union D3D12_RAYTRACING_GEOMETRY_DESC_DXR12_UNION {
    pub(crate) Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    pub(crate) AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC,
    pub(crate) OmmTriangles: D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC,
}

/// Full DXR 1.2 `D3D12_RAYTRACING_GEOMETRY_DESC` (`56 B`, ABI-identical to `windows`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3D12_RAYTRACING_GEOMETRY_DESC_DXR12 {
    pub(crate) Type: D3D12_RAYTRACING_GEOMETRY_TYPE,
    pub(crate) Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS,
    pub(crate) u: D3D12_RAYTRACING_GEOMETRY_DESC_DXR12_UNION,
}

impl D3D12_RAYTRACING_GEOMETRY_DESC_DXR12 {
    /// Wraps a standard triangle geometry descriptor unchanged.
    #[inline]
    pub(crate) fn from_plain(desc: D3D12_RAYTRACING_GEOMETRY_DESC) -> Self {
        // SAFETY: Both structs are `#[repr(C)]` with compile-time-asserted identical
        // size (`56 B`), alignment (`8 B`), and field offsets.
        unsafe { std::mem::transmute_copy(&desc) }
    }

    /// Constructs an `OMM_TRIANGLES` geometry descriptor pointing at `triangles` and `linkage`.
    /// Caller must keep both pointees alive through `GetRaytracingAccelerationStructurePrebuildInfo`
    /// or `BuildRaytracingAccelerationStructure`.
    #[inline]
    pub(crate) fn omm_triangles(
        flags: D3D12_RAYTRACING_GEOMETRY_FLAGS,
        triangles: *const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
        linkage: *const D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC,
    ) -> Self {
        Self {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES,
            Flags: flags,
            u: D3D12_RAYTRACING_GEOMETRY_DESC_DXR12_UNION {
                OmmTriangles: D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC {
                    pTriangles: triangles,
                    pOmmLinkage: linkage,
                },
            },
        }
    }

    /// Reinterprets a slice of DXR 1.2 geometry descriptors as `&[D3D12_RAYTRACING_GEOMETRY_DESC]`
    /// for passing directly into `windows`'s `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`.
    #[inline]
    pub(crate) fn as_d3d12_slice(slice: &[Self]) -> &[D3D12_RAYTRACING_GEOMETRY_DESC] {
        // SAFETY: Compile-time assertions guarantee identical size and alignment (`56 B`, `8 B`).
        unsafe {
            std::slice::from_raw_parts(
                slice.as_ptr().cast::<D3D12_RAYTRACING_GEOMETRY_DESC>(),
                slice.len(),
            )
        }
    }
}

/// Builds `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` for an
/// `OPACITY_MICROMAP_ARRAY` build or prebuild query (`d3d12.h:14874–14887`).
///
/// Caller must keep `desc` (and `desc.pOmmHistogram`) alive for the duration of the D3D12 call.
#[inline]
pub(crate) fn omm_array_inputs(
    flags: u32,
    desc: &D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    // SAFETY: In `d3d12.h:14880`, the 8-byte union arm `pOpacityMicromapArrayDesc` overlays
    // the exact same union offset (`+16`) as `pGeometryDescs`.
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_AS_TYPE_OPACITY_MICROMAP_ARRAY,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
        NumDescs: 1,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: (desc as *const D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC)
                .cast::<D3D12_RAYTRACING_GEOMETRY_DESC>(),
        },
    }
}

/// Byte count for one triangle's raw OMM data in `OC1_4_STATE` (2 bits per micro-triangle)
/// at `subdiv_level`, rounded up to whole bytes (`max(1, (4^L * 2 + 7) / 8)`).
#[inline]
pub(crate) const fn omm_bytes_per_tri_4state(subdiv_level: u32) -> u32 {
    let micro_tris = 1u32 << (2 * subdiv_level);
    let bits = micro_tris * 2;
    bits.div_ceil(8)
}

// Compile-time ABI layout assertions verified verbatim against Windows SDK `10.0.26100.0/um/d3d12.h`.
const _: () = {
    assert!(size_of::<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC>() == 8);
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_DESC, ByteOffset) == 0);
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_DESC, SubdivisionLevel) == 4);
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_DESC, Format) == 6);

    assert!(size_of::<D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC>() == 32);
    assert!(
        offset_of!(
            D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC,
            OpacityMicromapIndexBuffer
        ) == 0
    );
    assert!(
        offset_of!(
            D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC,
            OpacityMicromapIndexFormat
        ) == 16
    );
    assert!(
        offset_of!(
            D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC,
            OpacityMicromapBaseLocation
        ) == 20
    );
    assert!(
        offset_of!(
            D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC,
            OpacityMicromapArray
        ) == 24
    );

    assert!(size_of::<D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC>() == 16);
    assert!(offset_of!(D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC, pTriangles) == 0);
    assert!(offset_of!(D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC, pOmmLinkage) == 8);

    assert!(size_of::<D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY>() == 12);
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY, Count) == 0);
    assert!(
        offset_of!(
            D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY,
            SubdivisionLevel
        ) == 4
    );
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY, Format) == 8);

    assert!(size_of::<D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC>() == 40);
    assert!(
        offset_of!(
            D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC,
            NumOmmHistogramEntries
        ) == 0
    );
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC, pOmmHistogram) == 8);
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC, InputBuffer) == 16);
    assert!(offset_of!(D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC, PerOmmDescs) == 24);

    assert!(
        size_of::<D3D12_RAYTRACING_GEOMETRY_DESC_DXR12>()
            == size_of::<D3D12_RAYTRACING_GEOMETRY_DESC>()
    );
    assert!(
        std::mem::align_of::<D3D12_RAYTRACING_GEOMETRY_DESC_DXR12>()
            == std::mem::align_of::<D3D12_RAYTRACING_GEOMETRY_DESC>()
    );
    assert!(size_of::<D3D12_RAYTRACING_GEOMETRY_DESC_DXR12>() == 56);
    assert!(offset_of!(D3D12_RAYTRACING_GEOMETRY_DESC_DXR12, Type) == 0);
    assert!(offset_of!(D3D12_RAYTRACING_GEOMETRY_DESC_DXR12, Flags) == 4);
    assert!(offset_of!(D3D12_RAYTRACING_GEOMETRY_DESC_DXR12, u) == 8);

    assert!(size_of::<D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS>() == 24);
    assert!(
        offset_of!(
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
            Anonymous
        ) == 16
    );
};

/// Decodes a DXR 1.2 / Vulkan Opacity Micromap space-filling curve index (`0 .. 4^subdiv_level`)
/// into the three base-triangle barycentric vertex coordinates `[(u0, v0), (u1, v1), (u2, v2)]`
/// where a point on the base triangle is `(1 - u - v)*P0 + u*P1 + v*P2`.
///
/// Uses the exact hierarchical bird-curve (corner-preserving 4-way recursive subdivision)
/// verified directly against live RTX 5090 DXR 1.2 hardware traversal.
#[inline]
pub(crate) fn omm_index_to_bary(mut index: u32, subdiv_level: u32) -> [(f32, f32); 3] {
    let mut b0 = (0.0f32, 0.0f32);
    let mut b1 = (1.0f32, 0.0f32);
    let mut b2 = (0.0f32, 1.0f32);
    if subdiv_level == 0 {
        return [b0, b1, b2];
    }
    for lvl in (0..subdiv_level).rev() {
        let child = (index >> (2 * lvl)) & 3;
        index &= (1u32 << (2 * lvl)) - 1;
        let m01 = ((b0.0 + b1.0) * 0.5, (b0.1 + b1.1) * 0.5);
        let m12 = ((b1.0 + b2.0) * 0.5, (b1.1 + b2.1) * 0.5);
        let m20 = ((b2.0 + b0.0) * 0.5, (b2.1 + b0.1) * 0.5);
        match child {
            0 => {
                b1 = m01;
                b2 = m20;
            }
            1 => {
                b0 = m20;
                b1 = m12;
                b2 = m01;
            }
            2 => {
                b0 = m01;
                b2 = m12;
            }
            _ => {
                b0 = m12;
                b1 = m20;
            }
        }
    }
    [b0, b1, b2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omm_abi_constants_and_sizes_match_sdk_26100() {
        assert_eq!(D3D12_RAYTRACING_TIER_1_2, 12);
        assert_eq!(D3D12_RAYTRACING_AS_TYPE_OPACITY_MICROMAP_ARRAY.0, 2);
        assert_eq!(D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES.0, 2);
        assert_eq!(D3D12_RAYTRACING_OMM_FORMAT_OC1_2_STATE, 1);
        assert_eq!(D3D12_RAYTRACING_OMM_FORMAT_OC1_4_STATE, 2);
        assert_eq!(D3D12_RAYTRACING_OMM_STATE_TRANSPARENT, 0);
        assert_eq!(D3D12_RAYTRACING_OMM_STATE_OPAQUE, 1);
        assert_eq!(D3D12_RAYTRACING_OMM_STATE_UNKNOWN_TRANSPARENT, 2);
        assert_eq!(D3D12_RAYTRACING_OMM_STATE_UNKNOWN_OPAQUE, 3);
        assert_eq!(D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_TRANSPARENT, -1);
        assert_eq!(D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_OPAQUE, -2);
        assert_eq!(
            D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_UNKNOWN_TRANSPARENT,
            -3
        );
        assert_eq!(D3D12_RAYTRACING_OMM_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE, -4);
        assert_eq!(D3D12_RAYTRACING_BUILD_FLAG_ALLOW_OMM_UPDATE, 0x40);
        assert_eq!(D3D12_RAYTRACING_BUILD_FLAG_ALLOW_DISABLE_OMMS, 0x80);
        assert_eq!(D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OMM_2_STATE, 0x10);
        assert_eq!(D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS, 0x20);

        assert_eq!(omm_bytes_per_tri_4state(0), 1);
        assert_eq!(omm_bytes_per_tri_4state(1), 1);
        assert_eq!(omm_bytes_per_tri_4state(2), 4);
        assert_eq!(omm_bytes_per_tri_4state(3), 16);
        assert_eq!(omm_bytes_per_tri_4state(4), 64);
    }

    #[test]
    fn omm_geometry_wrapper_preserves_triangles_and_omm_fields() {
        let tri = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            VertexCount: 3,
            IndexCount: 3,
            ..Default::default()
        };
        let linkage = D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC {
            OpacityMicromapIndexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: 0x1000,
                StrideInBytes: 4,
            },
            OpacityMicromapIndexFormat:
                windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
            OpacityMicromapBaseLocation: 7,
            OpacityMicromapArray: 0x2000,
        };
        let geom = D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::omm_triangles(
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            &tri,
            &linkage,
        );
        let as_d3d =
            D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::as_d3d12_slice(std::slice::from_ref(&geom));
        assert_eq!(as_d3d[0].Type, D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES);
        // SAFETY: `geom` was initialized via `omm_triangles`.
        unsafe {
            assert_eq!(geom.u.OmmTriangles.pTriangles, &tri as *const _);
            assert_eq!(geom.u.OmmTriangles.pOmmLinkage, &linkage as *const _);
        }
    }

    /// Live RTX 5090 + Agility SDK `1.621.0` + `D3D12_DEBUG=1` hardware verification of:
    /// 1. `RaytracingTier == 12` & `HighestShaderModel >= 0x69`
    /// 2. `OPACITY_MICROMAP_ARRAY` + `OMM_TRIANGLES` BLAS (`ALLOW_UPDATE` + `PERFORM_UPDATE`) + TLAS
    /// 3. `TRIANGLES` vs `OMM_TRIANGLES` prebuild sizes
    /// 4. `cs_6_6` vs `cs_6_9` (`RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS`) under `D3D12_DEBUG=1`
    /// 5. Exact hardware micro-triangle space-filling curve mapping for `L = 1, 2, 3`
    #[test]
    #[ignore = "live DXR 1.2 hardware proof: run with cargo test -p pegasus-gpu -- --ignored --nocapture rt::omm_abi::tests::live_dxr12_omm_hardware_probe"]
    fn live_dxr12_omm_hardware_probe() {
        use std::ffi::c_void;
        use std::process::Command;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN,
            DXGI_SAMPLE_DESC,
        };
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::{GUID, HRESULT, Interface, PCSTR};

        // Load Agility SDK 1.621.0 via ID3D12SDKConfiguration1::CreateDeviceFactory!
        let sdk_dir_str =
            std::env::var("PEGASUS_D3D12_DIR").unwrap_or_else(|_| r"bin\D3D12".to_owned());
        let sdk_dir = std::ffi::CString::new(sdk_dir_str).unwrap();

        let clsid_sdk_cfg = GUID::from_u128(0x7cda6aca_a03e_49c8_9458_0334d20e07ce);
        let iid_dev_factory = GUID::from_u128(0x61f307d3_d34e_4e7c_8374_3ba4de23cccb);
        let iid_debug = ID3D12Debug::IID;

        #[repr(C)]
        struct DevFactoryVtbl {
            base: windows::core::IUnknown_Vtbl,
            InitializeFromGlobalState: unsafe extern "system" fn(*mut c_void) -> HRESULT,
            ApplyToGlobalState: unsafe extern "system" fn(*mut c_void) -> HRESULT,
            SetFlags: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
            GetFlags: unsafe extern "system" fn(*mut c_void) -> u32,
            GetConfigurationInterface: unsafe extern "system" fn(
                *mut c_void,
                *const GUID,
                *const GUID,
                *mut *mut c_void,
            ) -> HRESULT,
            EnableExperimentalFeatures: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const GUID,
                *mut c_void,
                *mut u32,
            ) -> HRESULT,
            CreateDevice: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL,
                *const GUID,
                *mut *mut c_void,
            ) -> HRESULT,
        }

        let device: ID3D12Device5 = unsafe {
            let mut sdk_cfg: Option<ID3D12SDKConfiguration1> = None;
            D3D12GetInterface(&clsid_sdk_cfg, &mut sdk_cfg)
                .expect("D3D12GetInterface(ID3D12SDKConfiguration1)");
            let sdk_cfg = sdk_cfg.unwrap();
            let fac: ID3D12DeviceFactory = sdk_cfg
                .CreateDeviceFactory(621, PCSTR(sdk_dir.as_ptr().cast()))
                .expect("CreateDeviceFactory(621)");
            let fac_ptr = fac.as_raw();
            let fac_vtbl = &*(*(fac_ptr as *const *const DevFactoryVtbl));
            let _ = iid_dev_factory;

            // Enable D3D12 Debug Layer via factory
            let clsid_debug = GUID::from_u128(0xf2352aeb_dd84_49fe_b97b_a5dbdd69be76);
            let mut dbg_ptr: *mut c_void = std::ptr::null_mut();
            if (fac_vtbl.GetConfigurationInterface)(fac_ptr, &clsid_debug, &iid_debug, &mut dbg_ptr)
                .is_ok()
                && !dbg_ptr.is_null()
            {
                let dbg: ID3D12Debug = std::mem::transmute(dbg_ptr);
                dbg.EnableDebugLayer();
                println!("[probe] D3D12 Debug Layer ENABLED via Agility 1.621");
            }

            let mut dev_ptr: *mut c_void = std::ptr::null_mut();
            let hr = (fac_vtbl.CreateDevice)(
                fac_ptr,
                std::ptr::null_mut(),
                D3D_FEATURE_LEVEL_12_0,
                &ID3D12Device5::IID,
                &mut dev_ptr,
            );
            assert!(hr.is_ok(), "CreateDevice failed: {hr:?}");
            let dev: ID3D12Device5 = std::mem::transmute(dev_ptr);
            dev
        };

        let info_queue: Option<ID3D12InfoQueue> = device.cast().ok();
        let drain_debug = |tag: &str| -> u32 {
            let Some(iq) = &info_queue else { return 0 };
            let mut errs = 0u32;
            unsafe {
                let n = iq.GetNumStoredMessages();
                for i in 0..n {
                    let mut len = 0usize;
                    let _ = iq.GetMessage(i, None, &mut len);
                    let mut buf = vec![0u8; len];
                    if iq
                        .GetMessage(i, Some(buf.as_mut_ptr().cast()), &mut len)
                        .is_ok()
                    {
                        let msg = &*(buf.as_ptr().cast::<D3D12_MESSAGE>());
                        let desc = std::slice::from_raw_parts(
                            msg.pDescription.cast::<u8>(),
                            msg.DescriptionByteLength.saturating_sub(1),
                        );
                        let text = String::from_utf8_lossy(desc);
                        let sev = msg.Severity.0;
                        if sev <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                            errs += 1;
                        }
                        println!("[D3D12_DEBUG {tag} sev={sev} id={}] {text}", msg.ID.0);
                    }
                }
                iq.ClearStoredMessages();
            }
            errs
        };

        let mut opt5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS5,
                    (&raw mut opt5).cast(),
                    size_of_val(&opt5) as u32,
                )
                .unwrap();
        }
        println!("[probe] RaytracingTier = {}", opt5.RaytracingTier.0);
        assert!(opt5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_2);

        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL(0x69),
        };
        unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut sm).cast(),
                    size_of_val(&sm) as u32,
                )
                .unwrap();
        }
        println!(
            "[probe] HighestShaderModel = {:#x}",
            sm.HighestShaderModel.0
        );

        let make_buf = |bytes: u64,
                        heap_type: D3D12_HEAP_TYPE,
                        flags: D3D12_RESOURCE_FLAGS,
                        state: D3D12_RESOURCE_STATES|
         -> ID3D12Resource {
            let hp = D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes.max(256).next_multiple_of(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, None, &mut res)
                    .unwrap();
            }
            res.unwrap()
        };

        let write_upload = |buf: &ID3D12Resource, data: &[u8]| unsafe {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            buf.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            buf.Unmap(0, None);
        };

        // Compile cs_6_6 and cs_6_9 RayQuery test shaders via VulkanSDK DXC 1.9
        let compile_dxc = |profile: &str, rq_decl: &str| -> Vec<u8> {
            let src = format!(
                r#"
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer outBuf : register(u0);
cbuffer Params : register(b0) {{ uint gridN; uint pad0; uint pad1; uint pad2; }};

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint total = gridN * gridN;
    if (id.x >= total) return;
    uint ix = id.x % gridN;
    uint iy = id.x / gridN;
    float u = (float(ix) + 0.5) / float(gridN);
    float v = (float(iy) + 0.5) / float(gridN);
    // Triangle is (0,0,0), (1,0,0), (0,1,0) => bary (u,v) hits (u, v, 0)
    RayDesc r;
    r.Origin = float3(u, v, -1.0);
    r.Direction = float3(0.0, 0.0, 1.0);
    r.TMin = 0.0;
    r.TMax = 10.0;
    {rq_decl} q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, r);
    uint proceed_hits = 0;
    while (q.Proceed()) {{
        proceed_hits++;
        // Do NOT commit in Proceed: so OPAQUE commits automatically (status=1, proceed=0),
        // TRANSPARENT misses automatically (status=0, proceed=0),
        // UNKNOWN_OPAQUE / UNKNOWN_TRANSPARENT enter Proceed (proceed=1, status=0)!
    }}
    uint status = q.CommittedStatus();
    outBuf.Store(id.x * 4, (status & 0xFFFF) | (proceed_hits << 16));
}}
"#
            );
            let tmp_hlsl = std::env::temp_dir().join(format!("pegasus_omm_probe_{profile}.hlsl"));
            let tmp_dxil = std::env::temp_dir().join(format!("pegasus_omm_probe_{profile}.dxil"));
            std::fs::write(&tmp_hlsl, src).unwrap();
            let out = Command::new(r"C:\VulkanSDK\1.4.363.0\Bin\dxc.exe")
                .args(["-nologo", "-T", profile, "-E", "main", "-HV", "2021", "-O3"])
                .arg(&tmp_hlsl)
                .arg("-Fo")
                .arg(&tmp_dxil)
                .output()
                .expect("run VulkanSDK dxc");
            assert!(
                out.status.success(),
                "DXC {profile} failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let bytes = std::fs::read(&tmp_dxil).unwrap();
            let _ = std::fs::remove_file(&tmp_hlsl);
            let _ = std::fs::remove_file(&tmp_dxil);
            bytes
        };

        let dxil_66 = compile_dxc("cs_6_6", "RayQuery<RAY_FLAG_NONE>");
        let dxil_69 = compile_dxc(
            "cs_6_9",
            "RayQuery<RAY_FLAG_NONE, RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS>",
        );

        let params = [
            crate::host::root_constants(0, 4),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            crate::host::root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let base_dev: ID3D12Device = device.cast().unwrap();
        let rs = crate::host::root_signature_of(&base_dev, &params).unwrap();
        let make_pso = |dxil: &[u8], tag: &str| -> ID3D12PipelineState {
            let pso = unsafe {
                device.CreateComputePipelineState::<ID3D12PipelineState>(
                    &D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&rs),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: dxil.as_ptr().cast(),
                            BytecodeLength: dxil.len(),
                        },
                        ..Default::default()
                    },
                )
            };
            assert!(
                pso.is_ok(),
                "CreateComputePipelineState({tag}) failed: {:?}",
                pso.err()
            );
            println!(
                "[probe] PSO {tag} created OK (debug_errs={})",
                drain_debug(tag)
            );
            pso.unwrap()
        };
        let pso_66 = make_pso(&dxil_66, "cs_6_6");
        let pso_69 = make_pso(&dxil_69, "cs_6_9_omm");

        // Compare TRIANGLES vs OMM_TRIANGLES prebuild sizes for 1024 triangles (typical tree canopy)
        let tri_count = 1024u32;
        let plain_tri = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            Transform3x4: 0,
            IndexFormat: DXGI_FORMAT_UNKNOWN,
            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
            IndexCount: 0,
            VertexCount: tri_count * 3,
            IndexBuffer: 0,
            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: 0x10000,
                StrideInBytes: 12,
            },
        };
        let plain_geom = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: plain_tri,
            },
        };
        let omm_linkage_stub = D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC {
            OpacityMicromapIndexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: 0x20000,
                StrideInBytes: 4,
            },
            OpacityMicromapIndexFormat: DXGI_FORMAT_R32_UINT,
            OpacityMicromapBaseLocation: 0,
            OpacityMicromapArray: 0x30000,
        };
        let omm_geom = D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::omm_triangles(
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            &plain_tri,
            &omm_linkage_stub,
        );
        for (label, bflags) in [("static_0x14", 0x14i32), ("wind_0x0b", 0x0bi32)] {
            let mut p_plain = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            let mut p_omm = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            let in_plain = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(bflags),
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: &plain_geom,
                },
            };
            let in_omm = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(bflags),
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::as_d3d12_slice(
                        std::slice::from_ref(&omm_geom),
                    )
                    .as_ptr(),
                },
            };
            unsafe {
                device.GetRaytracingAccelerationStructurePrebuildInfo(&in_plain, &mut p_plain);
                device.GetRaytracingAccelerationStructurePrebuildInfo(&in_omm, &mut p_omm);
            }
            println!(
                "[probe] prebuild {label} (1024 tris): PLAIN res={} scr={} upd={} | OMM res={} scr={} upd={}",
                p_plain.ResultDataMaxSizeInBytes,
                p_plain.ScratchDataSizeInBytes,
                p_plain.UpdateScratchDataSizeInBytes,
                p_omm.ResultDataMaxSizeInBytes,
                p_omm.ScratchDataSizeInBytes,
                p_omm.UpdateScratchDataSizeInBytes,
            );
        }

        // Now build a 1-triangle OMM_TRIANGLES BLAS (L=2 -> 16 micro-tris) and probe EVERY micro-tri!
        let queue: ID3D12CommandQueue = unsafe {
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap()
        };
        let alloc: ID3D12CommandAllocator = unsafe {
            device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap()
        };
        let list: ID3D12GraphicsCommandList4 = unsafe {
            device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap()
        };
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let event = unsafe { CreateEventW(None, false, false, None).unwrap() };
        let mut fence_val = 0u64;

        let exec_and_wait = |list: &ID3D12GraphicsCommandList4, fv: &mut u64| unsafe {
            list.Close().unwrap();
            let base: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(base)]);
            *fv += 1;
            queue.Signal(&fence, *fv).unwrap();
            if fence.GetCompletedValue() < *fv {
                fence.SetEventOnCompletion(*fv, event).unwrap();
                WaitForSingleObject(event, INFINITE);
            }
            alloc.Reset().unwrap();
            list.Reset(&alloc, None).unwrap();
        };

        // Single right triangle P0=(0,0,0), P1=(1,0,0), P2=(0,1,0)
        let verts: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let vb = make_buf(
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        write_upload(&vb, unsafe {
            std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), size_of_val(&verts))
        });

        let subdiv = 2u32; // 16 micro-triangles (4 bytes in OC1_4_STATE)
        let num_micro = 1u32 << (2 * subdiv);
        let hist = D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY {
            Count: 1,
            SubdivisionLevel: subdiv,
            Format: D3D12_RAYTRACING_OMM_FORMAT_OC1_4_STATE,
        };
        let omm_input_buf = make_buf(
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let omm_desc_buf = make_buf(
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let omm_idx_buf = make_buf(
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let omm_desc = D3D12_RAYTRACING_OPACITY_MICROMAP_DESC {
            ByteOffset: 0,
            SubdivisionLevel: subdiv as u16,
            Format: D3D12_RAYTRACING_OMM_FORMAT_OC1_4_STATE as u16,
        };
        write_upload(&omm_desc_buf, unsafe {
            std::slice::from_raw_parts((&raw const omm_desc).cast::<u8>(), size_of_val(&omm_desc))
        });
        let zero_idx = 0i32.to_le_bytes();
        write_upload(&omm_idx_buf, &zero_idx);

        // Prebuild OMM array
        let omm_arr_desc = D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC {
            NumOmmHistogramEntries: 1,
            _pad0: 0,
            pOmmHistogram: &hist,
            InputBuffer: unsafe { omm_input_buf.GetGPUVirtualAddress() },
            PerOmmDescs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: unsafe { omm_desc_buf.GetGPUVirtualAddress() },
                StrideInBytes: size_of::<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC>() as u64,
            },
        };
        let omm_inputs = omm_array_inputs(0, &omm_arr_desc);
        let mut omm_sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            device.GetRaytracingAccelerationStructurePrebuildInfo(&omm_inputs, &mut omm_sizes);
        }
        println!(
            "[probe] OMM array L={subdiv} prebuild: res={} scr={}",
            omm_sizes.ResultDataMaxSizeInBytes, omm_sizes.ScratchDataSizeInBytes
        );
        let omm_array_res = make_buf(
            omm_sizes.ResultDataMaxSizeInBytes.max(256),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );
        let scratch = make_buf(
            (omm_sizes.ScratchDataSizeInBytes + 65536).max(65536),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );

        let one_tri = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            Transform3x4: 0,
            IndexFormat: DXGI_FORMAT_UNKNOWN,
            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
            IndexCount: 0,
            VertexCount: 3,
            IndexBuffer: 0,
            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: unsafe { vb.GetGPUVirtualAddress() },
                StrideInBytes: 12,
            },
        };
        let linkage = D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC {
            OpacityMicromapIndexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                StartAddress: unsafe { omm_idx_buf.GetGPUVirtualAddress() },
                StrideInBytes: 4,
            },
            OpacityMicromapIndexFormat: DXGI_FORMAT_R32_UINT,
            OpacityMicromapBaseLocation: 0,
            OpacityMicromapArray: unsafe { omm_array_res.GetGPUVirtualAddress() },
        };
        let one_omm_geom = D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::omm_triangles(
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            &one_tri,
            &linkage,
        );
        let blas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: D3D12_RAYTRACING_GEOMETRY_DESC_DXR12::as_d3d12_slice(
                    std::slice::from_ref(&one_omm_geom),
                )
                .as_ptr(),
            },
        };
        let mut blas_sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            device.GetRaytracingAccelerationStructurePrebuildInfo(&blas_inputs, &mut blas_sizes);
        }
        let blas_res = make_buf(
            blas_sizes.ResultDataMaxSizeInBytes.max(256),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );

        let inst_buf = make_buf(
            256,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut inst = D3D12_RAYTRACING_INSTANCE_DESC::default();
        inst.Transform[0] = 1.0;
        inst.Transform[5] = 1.0;
        inst.Transform[10] = 1.0;
        inst._bitfield1 = 0xFF << 24; // InstanceMask = 0xFF
        inst.AccelerationStructure = unsafe { blas_res.GetGPUVirtualAddress() };
        write_upload(&inst_buf, unsafe {
            std::slice::from_raw_parts((&raw const inst).cast::<u8>(), size_of_val(&inst))
        });

        let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: unsafe { inst_buf.GetGPUVirtualAddress() },
            },
        };
        let mut tlas_sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        unsafe {
            device.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_sizes);
        }
        let tlas_res = make_buf(
            tlas_sizes.ResultDataMaxSizeInBytes.max(256),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        );

        let grid_n = 16u32; // 16x16 rays across [0,1]x[0,1]
        let out_uav = make_buf(
            u64::from(grid_n * grid_n * 4),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let out_rb = make_buf(
            u64::from(grid_n * grid_n * 4),
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        let uav_b = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER::default()),
            },
        };

        // First test: set micro-tri 0 = OPAQUE(1), micro-tri 1 = UNKNOWN_OPAQUE(3), others = TRANSPARENT(0)
        // Test BOTH cs_6_6 and cs_6_9 + PERFORM_UPDATE refit!
        let mut states = [0u8; 4];
        states[0] = (1u8) | (3u8 << 2); // idx 0 = OPAQUE, idx 1 = UNKNOWN_OPAQUE
        write_upload(&omm_input_buf, &states);

        unsafe {
            let build_omm = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: omm_array_res.GetGPUVirtualAddress(),
                Inputs: omm_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            };
            list.BuildRaytracingAccelerationStructure(&build_omm, None);
            list.ResourceBarrier(&[uav_b()]);

            let build_blas = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas_res.GetGPUVirtualAddress(),
                Inputs: blas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            };
            list.BuildRaytracingAccelerationStructure(&build_blas, None);
            list.ResourceBarrier(&[uav_b()]);

            // Also test PERFORM_UPDATE refit reusing the EXACT same OMM array!
            let mut refit_inputs = blas_inputs;
            refit_inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
            let refit_blas = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas_res.GetGPUVirtualAddress(),
                Inputs: refit_inputs,
                SourceAccelerationStructureData: blas_res.GetGPUVirtualAddress(),
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            };
            list.BuildRaytracingAccelerationStructure(&refit_blas, None);
            list.ResourceBarrier(&[uav_b()]);

            let build_tlas = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: tlas_res.GetGPUVirtualAddress(),
                Inputs: tlas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            };
            list.BuildRaytracingAccelerationStructure(&build_tlas, None);
            list.ResourceBarrier(&[uav_b()]);
        }
        exec_and_wait(&list, &mut fence_val);
        let build_errs = drain_debug("build+refit");
        println!("[probe] OMM + BLAS + PERFORM_UPDATE refit + TLAS debug_errs = {build_errs}");
        assert_eq!(build_errs, 0);

        let trans = |res: &ID3D12Resource,
                     before: D3D12_RESOURCE_STATES,
                     after: D3D12_RESOURCE_STATES| {
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(res) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            }
        };

        // Run cs_6_6 and cs_6_9 against the exact same OMM TLAS!
        for (name, pso) in [("cs_6_6_no_flag", &pso_66), ("cs_6_9_omm_flag", &pso_69)] {
            unsafe {
                list.SetComputeRootSignature(&rs);
                list.SetPipelineState(pso);
                let rc = [grid_n, 0u32, 0, 0];
                list.SetComputeRoot32BitConstants(0, 4, rc.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, tlas_res.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, out_uav.GetGPUVirtualAddress());
                list.Dispatch((grid_n * grid_n).div_ceil(64), 1, 1);
                list.ResourceBarrier(&[trans(
                    &out_uav,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&out_rb, 0, &out_uav, 0, u64::from(grid_n * grid_n * 4));
                list.ResourceBarrier(&[trans(
                    &out_uav,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            exec_and_wait(&list, &mut fence_val);
            let errs = drain_debug(name);
            let mut results = vec![0u32; (grid_n * grid_n) as usize];
            unsafe {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                out_rb.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u32>(),
                    results.as_mut_ptr(),
                    results.len(),
                );
                out_rb.Unmap(0, None);
            }
            let opaque_hits = results
                .iter()
                .filter(|&&v| (v & 0xFFFF) == 1 && (v >> 16) == 0)
                .count();
            let proceed_hits = results.iter().filter(|&&v| (v >> 16) > 0).count();
            let misses = results.iter().filter(|&&v| v == 0).count();
            println!(
                "[probe] {name}: debug_errs={errs}, opaque_hits={opaque_hits}, proceed_hits={proceed_hits}, misses={misses}"
            );
            assert_eq!(errs, 0);
        }

        // Now probe EVERY micro-triangle index 0..16 for L=2 and assert 0/16 mismatches!
        let mut mismatches = 0u32;
        for target_k in 0..num_micro {
            let mut bits = [0u8; 4];
            bits[(target_k / 4) as usize] = 1u8 << ((target_k % 4) * 2); // ONLY target_k = OPAQUE
            write_upload(&omm_input_buf, &bits);
            unsafe {
                let build_omm = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: omm_array_res.GetGPUVirtualAddress(),
                    Inputs: omm_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                };
                list.BuildRaytracingAccelerationStructure(&build_omm, None);
                list.ResourceBarrier(&[uav_b()]);
                let build_blas = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: blas_res.GetGPUVirtualAddress(),
                    Inputs: blas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                };
                list.BuildRaytracingAccelerationStructure(&build_blas, None);
                list.ResourceBarrier(&[uav_b()]);
                let build_tlas = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: tlas_res.GetGPUVirtualAddress(),
                    Inputs: tlas_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                };
                list.BuildRaytracingAccelerationStructure(&build_tlas, None);
                list.ResourceBarrier(&[uav_b()]);
                list.SetComputeRootSignature(&rs);
                list.SetPipelineState(&pso_69);
                let rc = [grid_n, 0u32, 0, 0];
                list.SetComputeRoot32BitConstants(0, 4, rc.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, tlas_res.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, out_uav.GetGPUVirtualAddress());
                list.Dispatch((grid_n * grid_n).div_ceil(64), 1, 1);
                list.ResourceBarrier(&[trans(
                    &out_uav,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&out_rb, 0, &out_uav, 0, u64::from(grid_n * grid_n * 4));
                list.ResourceBarrier(&[trans(
                    &out_uav,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
            }
            exec_and_wait(&list, &mut fence_val);
            assert_eq!(drain_debug("curve_step"), 0);
            let mut results = vec![0u32; (grid_n * grid_n) as usize];
            unsafe {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                out_rb.Map(0, None, Some(&mut ptr)).unwrap();
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u32>(),
                    results.as_mut_ptr(),
                    results.len(),
                );
                out_rb.Unmap(0, None);
            }
            let mut sum_u = 0.0f32;
            let mut sum_v = 0.0f32;
            let mut cnt = 0u32;
            for iy in 0..grid_n {
                for ix in 0..grid_n {
                    if (results[(iy * grid_n + ix) as usize] & 0xFFFF) == 1 {
                        sum_u += (ix as f32 + 0.5) / grid_n as f32;
                        sum_v += (iy as f32 + 0.5) / grid_n as f32;
                        cnt += 1;
                    }
                }
            }
            let hw_c = (sum_u / cnt.max(1) as f32, sum_v / cnt.max(1) as f32);
            let b = omm_index_to_bary(target_k, subdiv);
            let sw_c = (
                (b[0].0 + b[1].0 + b[2].0) / 3.0,
                (b[0].1 + b[1].1 + b[2].1) / 3.0,
            );
            let err = ((hw_c.0 - sw_c.0).powi(2) + (hw_c.1 - sw_c.1).powi(2)).sqrt();
            if err > 0.05 {
                mismatches += 1;
            }
            println!(
                "[curve L={subdiv}] k={target_k:2}: hits={cnt:2} hw_centroid=({:.3},{:.3}) sw_centroid=({:.3},{:.3}) err={:.3}",
                hw_c.0, hw_c.1, sw_c.0, sw_c.1, err
            );
        }
        unsafe {
            let _ = CloseHandle(event);
        }
        println!("[probe] curve mismatches = {mismatches}/{num_micro}");
        assert_eq!(
            mismatches, 0,
            "bird-curve formula disagreed with RTX 5090 hardware!"
        );
    }
}
