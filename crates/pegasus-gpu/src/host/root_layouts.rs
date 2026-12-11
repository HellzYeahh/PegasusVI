//! Root signatures built in code for the layer's own compute shaders.
//!
//! The shaders do not carry a `[RootSignature(...)]` attribute because
//! Wine's vkd3d-shader drops it, so each layout is described here and
//! serialized with version 1.0. Every parameter is visible to all stages
//! and lives in register space 0.

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1, D3D12_ROOT_CONSTANTS, D3D12_ROOT_DESCRIPTOR,
    D3D12_ROOT_PARAMETER, D3D12_ROOT_PARAMETER_0, D3D12_ROOT_PARAMETER_TYPE,
    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_FLAG_NONE,
    D3D12_SHADER_VISIBILITY_ALL, D3D12SerializeRootSignature, ID3D12Device, ID3D12RootSignature,
};

/// A parameter of `count` 32-bit root constants at `b{register}`.
pub(crate) fn root_constants(register: u32, count: u32) -> D3D12_ROOT_PARAMETER {
    let constants = D3D12_ROOT_CONSTANTS {
        ShaderRegister: register,
        RegisterSpace: 0,
        Num32BitValues: count,
    };
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: constants,
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A root descriptor (`kind`: CBV, SRV or UAV) at register `register`.
pub(crate) fn root_view(kind: D3D12_ROOT_PARAMETER_TYPE, register: u32) -> D3D12_ROOT_PARAMETER {
    let descriptor = D3D12_ROOT_DESCRIPTOR {
        ShaderRegister: register,
        RegisterSpace: 0,
    };
    D3D12_ROOT_PARAMETER {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: descriptor,
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// The description of a root signature of `parameters`, no static
/// samplers, no flags. Borrows `parameters`.
fn described(parameters: &[D3D12_ROOT_PARAMETER]) -> D3D12_ROOT_SIGNATURE_DESC {
    D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: parameters.len() as u32,
        pParameters: parameters.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        ..Default::default()
    }
}

/// Serializes a root signature of `parameters` (version 1.0) and creates
/// it on `device`.
pub(crate) fn root_signature_of(
    device: &ID3D12Device,
    parameters: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = described(parameters);
    let mut serialized: Option<ID3DBlob> = None;
    // SAFETY: `desc` points into `parameters`, alive through the call.
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut serialized, None)?
    };
    let serialized = serialized.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own pointer and size; the bytes are read before
    // the blob goes.
    unsafe {
        let start = serialized.GetBufferPointer().cast::<u8>();
        device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(start, serialized.GetBufferSize()),
        )
    }
}

fn srv(register: u32) -> D3D12_ROOT_PARAMETER {
    root_view(D3D12_ROOT_PARAMETER_TYPE_SRV, register)
}

fn uav(register: u32) -> D3D12_ROOT_PARAMETER {
    root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, register)
}

/// The compare pass's layout (`CARD_COMPARE_WIDE`): 6 constants at b0,
/// the copy as SRV t0, the hashes and the results as UAVs u0 and u1.
pub(crate) fn compare_pass_layout(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    let layout = [root_constants(0, 6), srv(0), uav(0), uav(1)];
    root_signature_of(device, &layout)
}

/// The fetch pass's layout (`CARD_FETCH`): 8 constants at b0, the copy as
/// SRV t0, then the tickets' table, the slots and the compare's results as
/// UAVs u0 to u2.
pub(crate) fn fetch_pass_layout(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    let layout = [root_constants(0, 8), srv(0), uav(0), uav(1), uav(2)];
    root_signature_of(device, &layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_ROOT_PARAMETER_TYPE_CBV;

    #[test]
    fn constants_take_their_register_and_count_in_space_zero_for_all_stages() {
        let parameter = root_constants(3, 6);
        assert_eq!(
            parameter.ParameterType,
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
        );
        assert_eq!(parameter.ShaderVisibility, D3D12_SHADER_VISIBILITY_ALL);
        // SAFETY: the constants member is the one written.
        let constants = unsafe { parameter.Anonymous.Constants };
        assert_eq!(
            (
                constants.ShaderRegister,
                constants.RegisterSpace,
                constants.Num32BitValues
            ),
            (3, 0, 6)
        );
    }

    #[test]
    fn descriptors_take_their_kind_and_register_in_space_zero_for_all_stages() {
        for kind in [
            D3D12_ROOT_PARAMETER_TYPE_CBV,
            D3D12_ROOT_PARAMETER_TYPE_SRV,
            D3D12_ROOT_PARAMETER_TYPE_UAV,
        ] {
            let parameter = root_view(kind, 2);
            assert_eq!(parameter.ParameterType, kind);
            assert_eq!(parameter.ShaderVisibility, D3D12_SHADER_VISIBILITY_ALL);
            // SAFETY: the descriptor member is the one written.
            let descriptor = unsafe { parameter.Anonymous.Descriptor };
            assert_eq!(
                (descriptor.ShaderRegister, descriptor.RegisterSpace),
                (2, 0)
            );
        }
    }

    #[test]
    fn a_layout_has_no_samplers_and_no_flags() {
        let parameters = [
            root_constants(0, 8),
            root_view(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ];
        let desc = described(&parameters);
        assert_eq!(desc.NumParameters, 2);
        assert_eq!(desc.pParameters, parameters.as_ptr());
        assert_eq!(desc.NumStaticSamplers, 0);
        assert!(desc.pStaticSamplers.is_null());
        assert_eq!(desc.Flags, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    }
}
