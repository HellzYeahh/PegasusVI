//! Immediate samplers: the console's four sampler words (the GPU's public
//! `SQ_IMG_SAMP_WORD0-3` layout) as a D3D12 static sampler.
//!
//! Word 0: address modes x, y, z (bits 0-8, 3 each), log2 of the maximum
//! anisotropy (9-11), comparison function (12-14), reduction (29-30: 0
//! filtering, 1 minimum, 2 maximum). Word 1: minimum and maximum LOD
//! (0-11, 12-23, unsigned 4.8). Word 2: LOD bias (0-13, signed 5.8),
//! magnification and minification filters (20-21, 22-23: point, linear,
//! anisotropic point, anisotropic linear), mip filter (26-27: none, point,
//! linear). Word 3: border colour (30-31: transparent black, opaque black,
//! opaque white, custom).
//!
//! Comparison is the sampling instruction's, not the sampler's: the console
//! encodes a comparison function in every sampler (D3D's default, less or
//! equal, when unused).

/// A static sampler in D3D12 terms; the integers are the `D3D12_FILTER`,
/// `D3D12_TEXTURE_ADDRESS_MODE`, `D3D12_COMPARISON_FUNC` and
/// `D3D12_STATIC_BORDER_COLOR` values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    /// U, V, W.
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

// The floats come from fixed-point fields: never NaN.
impl Eq for StaticSampler {}

impl StaticSampler {
    /// Decodes the four sampler words.
    pub fn from_words(w: [u32; 4]) -> Self {
        let [mode, range, sampling, color] = w;
        let mip = (sampling >> 26) & 3;
        // Each XY mode has an anisotropic flag and a linear flag. Either
        // anisotropic flag selects the entire D3D anisotropic filter.
        let xy = (sampling >> 20) & 15;
        let filter = if xy & 0b1010 != 0 {
            0x55
        } else {
            ((xy & 0b0101) << 2) | u32::from(mip == 2)
        };
        let reduction = [0, 0x100, 0x180, 0][((mode >> 29) & 3) as usize];
        let lod = if mip == 0 { 0 } else { range };
        let fixed = |n: u32| (n & 0xfff) as f32 / 256.0;
        // Bias the signed 14-bit field into unsigned order before centering it.
        let bias = ((sampling & 0x3fff) ^ 0x2000) as i32 - 0x2000;
        Self {
            filter: filter | reduction,
            address: [0u32, 3, 6]
                .map(|shift| [1, 2, 3, 5, 3, 5, 4, 5][((mode >> shift) & 7) as usize]),
            mip_lod_bias: bias as f32 / 256.0,
            max_anisotropy: (1 << ((mode >> 9) & 7)).min(16),
            comparison: 1 + ((mode >> 12) & 7),
            // Custom table entries fall back to transparent black.
            border: [0, 1, 2, 0][(color >> 30) as usize],
            min_lod: fixed(lod),
            max_lod: fixed(lod >> 12),
        }
    }
}

/// Parses static samplers from a DXBC `RTS0` serialized root signature chunk,
/// returning `(shader_register, StaticSampler)` pairs in register space 0.
pub(crate) fn parse_rts0_static_samplers(rts0: &[u8]) -> Vec<(u32, StaticSampler)> {
    let read_u32 = |off: usize| -> Option<u32> {
        let bytes: [u8; 4] = rts0.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let read_f32 = |off: usize| -> Option<f32> { read_u32(off).map(f32::from_bits) };

    let Some(version) = read_u32(0) else {
        return Vec::new();
    };
    let stride = match version {
        1 | 2 => 52usize,
        3 => 56usize,
        _ => return Vec::new(),
    };
    let (Some(count), Some(offset)) = (read_u32(12), read_u32(16)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let count = (count as usize).min(64);
    for idx in 0..count {
        let Some(base) = (offset as usize).checked_add(idx * stride) else {
            break;
        };
        if base + stride > rts0.len() {
            break;
        }
        let (
            Some(filter),
            Some(addr_u),
            Some(addr_v),
            Some(addr_w),
            Some(mip_lod_bias),
            Some(max_anisotropy),
            Some(comparison),
            Some(border),
            Some(min_lod),
            Some(max_lod),
            Some(shader_register),
            Some(register_space),
        ) = (
            read_u32(base),
            read_u32(base + 4),
            read_u32(base + 8),
            read_u32(base + 12),
            read_f32(base + 16),
            read_u32(base + 20),
            read_u32(base + 24),
            read_u32(base + 28),
            read_f32(base + 32),
            read_f32(base + 36),
            read_u32(base + 40),
            read_u32(base + 44),
        )
        else {
            break;
        };
        if register_space != 0 {
            continue;
        }
        out.push((
            shader_register,
            StaticSampler {
                filter,
                address: [addr_u, addr_v, addr_w],
                mip_lod_bias: if mip_lod_bias.is_nan() {
                    0.0
                } else {
                    mip_lod_bias
                },
                max_anisotropy,
                comparison,
                border,
                min_lod: if min_lod.is_nan() { 0.0 } else { min_lod },
                max_lod: if max_lod.is_nan() { f32::MAX } else { max_lod },
            },
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_filters_and_fixed_point_boundaries() {
        for fields in 0..256u32 {
            let [mag, min, mip, reduce] = [0u32, 2, 4, 6].map(|n| fields >> n & 3);
            let modes = (reduce << 29) | 0x7fee;
            let sampling = (mag << 20) | (min << 22) | (mip << 26) | 0x2000;
            let s = StaticSampler::from_words([modes, 0xfff001, sampling, u32::MAX]);
            let basic = if mag.max(min) > 1 {
                0x55
            } else {
                16 * min + 4 * mag + u32::from(mip == 2)
            };
            assert_eq!(s.filter, basic + [0, 256, 384, 0][reduce as usize]);
            assert_eq!(s.address, [4, 5, 5]);
            assert_eq!((s.max_anisotropy, s.comparison, s.border), (16, 8, 0));
            let unit = if mip == 0 { 0.0 } else { 1.0 / 256.0 };
            assert_eq!((s.min_lod, s.max_lod), (unit, 4095.0 * unit));
            assert_eq!(s.mip_lod_bias, -32.0);
        }
    }

    #[test]
    fn parses_rts0_static_samplers_v11() {
        let mut rts = Vec::new();
        for w in [2u32, 0, 24, 1, 24, 0] {
            rts.extend_from_slice(&w.to_le_bytes());
        }
        let desc_words: [u32; 13] = [
            0x15,
            3,
            3,
            3,
            0.0f32.to_bits(),
            16,
            4,
            2,
            0.0f32.to_bits(),
            f32::MAX.to_bits(),
            0,
            0,
            0,
        ];
        for w in desc_words {
            rts.extend_from_slice(&w.to_le_bytes());
        }
        let parsed = parse_rts0_static_samplers(&rts);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, 0);
        assert_eq!(parsed[0].1.filter, 0x15);
        assert_eq!(parsed[0].1.address, [3, 3, 3]);
        assert_eq!(parsed[0].1.max_anisotropy, 16);
        assert_eq!(parsed[0].1.comparison, 4);
        assert_eq!(parsed[0].1.border, 2);
        assert_eq!(parsed[0].1.max_lod, f32::MAX);
    }
}
