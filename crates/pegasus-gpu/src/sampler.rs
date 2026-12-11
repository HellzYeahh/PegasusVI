//! Translates Xbox Series (`CreateSamplerX`) 27-dword hardware sampler descriptors
//! into host `D3D12_SAMPLER_DESC` structures.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPARISON_FUNC, D3D12_FILTER, D3D12_SAMPLER_DESC, D3D12_TEXTURE_ADDRESS_MODE,
};

/// Unpacked fields from a console 27-word `CreateSamplerX` descriptor block.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ConsoleSampler {
    mag_filter: u32,
    min_filter: u32,
    mip_filter: u32,
    filter_mode: u32,
    address_uvw: [u32; 3],
    max_aniso: u32,
    comparison: u32,
    lod_min: f32,
    lod_max: f32,
    lod_bias: f32,
    border_rgba: [f32; 4],
}

impl ConsoleSampler {
    fn from_words(raw: &[u32; 27]) -> Self {
        let as_f32 = |idx: usize| f32::from_bits(raw[idx]);
        Self {
            mag_filter: raw[1],
            min_filter: raw[2],
            mip_filter: raw[3],
            filter_mode: raw[5],
            address_uvw: [raw[6], raw[7], raw[8]],
            lod_min: as_f32(9),
            lod_max: as_f32(10),
            lod_bias: as_f32(11),
            max_aniso: raw[13],
            comparison: raw[16],
            border_rgba: [as_f32(17), as_f32(18), as_f32(19), as_f32(20)],
        }
    }

    fn uses_anisotropy(&self) -> bool {
        self.mag_filter >= 2 || self.min_filter >= 2
    }

    fn encoded_filter(&self) -> D3D12_FILTER {
        // Comparison functions 2..=7 map to LESS through GREATER_EQUAL in D3D12;
        // 0 (none), 1 (never), and 8 (always) behave as standard filtering.
        let active_compare = (2u32..=7u32).contains(&self.comparison);
        let reduction_bits = match self.filter_mode {
            1 => 2u32,
            2 => 3u32,
            _ => u32::from(active_compare),
        };
        let filter_bits = if self.uses_anisotropy() {
            0x55u32
        } else {
            let min_lin = u32::from(matches!(self.min_filter, 1 | 3));
            let mag_lin = u32::from(matches!(self.mag_filter, 1 | 3));
            let mip_lin = u32::from(self.mip_filter == 2);
            (min_lin << 4) | (mag_lin << 2) | mip_lin
        };
        D3D12_FILTER(((reduction_bits << 7) | filter_bits) as i32)
    }

    fn to_d3d12(&self) -> D3D12_SAMPLER_DESC {
        let aniso_clamped = if self.uses_anisotropy() {
            self.max_aniso.clamp(1, 16)
        } else {
            1
        };
        // Console disables mip sampling when mip_filter == 0 by clamping max LOD to min LOD.
        let effective_max_lod = if self.mip_filter == 0 {
            self.lod_min
        } else {
            self.lod_max
        };
        let mut desc = D3D12_SAMPLER_DESC::default();
        desc.Filter = self.encoded_filter();
        desc.AddressU = D3D12_TEXTURE_ADDRESS_MODE(self.address_uvw[0] as i32);
        desc.AddressV = D3D12_TEXTURE_ADDRESS_MODE(self.address_uvw[1] as i32);
        desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE(self.address_uvw[2] as i32);
        desc.MipLODBias = self.lod_bias;
        desc.MaxAnisotropy = aniso_clamped;
        desc.ComparisonFunc = D3D12_COMPARISON_FUNC(self.comparison.max(1) as i32);
        desc.BorderColor = self.border_rgba;
        desc.MinLOD = self.lod_min;
        desc.MaxLOD = effective_max_lod;
        desc
    }
}

/// Converts a 27-dword Xbox Series `CreateSamplerX` descriptor into a host `D3D12_SAMPLER_DESC`.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    ConsoleSampler::from_words(words).to_d3d12()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_anisotropic_comparison_and_no_mip_clamping() {
        let mut words = [0u32; 27];
        words[1] = 3; // aniso bilinear mag
        words[2] = 3; // aniso bilinear min
        words[3] = 0; // no mip -> clamp MaxLOD to MinLOD
        words[6] = 3; // clamp
        words[7] = 1; // wrap
        words[8] = 4; // border
        words[9] = 1.5f32.to_bits();
        words[10] = 12.0f32.to_bits();
        words[11] = (-0.5f32).to_bits();
        words[13] = 32; // clamped to 16
        words[16] = 4; // LESS_EQUAL -> comparison reduction
        words[17] = 1.0f32.to_bits();

        let d = console(&words);
        assert_eq!(d.Filter.0, ((1 << 7) | 0x55) as i32);
        assert_eq!(d.MaxAnisotropy, 16);
        assert_eq!(d.MinLOD, 1.5);
        assert_eq!(d.MaxLOD, 1.5);
        assert_eq!(d.MipLODBias, -0.5);
        assert_eq!(d.ComparisonFunc.0, 4);
        assert_eq!(d.BorderColor, [1.0, 0.0, 0.0, 0.0]);
    }
}
