//! CPU fallback expansion for console `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` draws.
//!
//! Each console rectangle specifies three vertices `(v0, v1, v2)` where `v1` lies
//! between `v0` and `v2`, and the hardware synthesizes a fourth corner `v3 = v0 + v2 - v1`.
//! Pipelines that cannot attach the GPU rect-list geometry shader fall back to expanding
//! every 3-vertex rectangle into two consistently wound triangles `(v0, v1, v2)` and
//! `(v0, v2, v3)` on the CPU from vertex-buffer inputs.

/// Channel numeric representation supported during CPU fourth-corner synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChannelEncoding {
    Float32,
    Float16,
    Unorm16,
    Unorm8,
}

/// Decoded vertex attribute channel count and numeric format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AttributeFormat {
    lanes: usize,
    encoding: ChannelEncoding,
}

impl AttributeFormat {
    /// Maps DXGI vertex attribute formats used by console rect-list draws.
    fn from_dxgi(format: u32) -> Option<Self> {
        const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
        const DXGI_FORMAT_R32G32B32_FLOAT: u32 = 6;
        const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
        const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
        const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
        const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
        const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
        const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
        const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
        const DXGI_FORMAT_R32_FLOAT: u32 = 41;
        const DXGI_FORMAT_R16_FLOAT: u32 = 54;
        const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
        const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: u32 = 91;

        let (lanes, encoding) = match format {
            DXGI_FORMAT_R32G32B32A32_FLOAT => (4, ChannelEncoding::Float32),
            DXGI_FORMAT_R32G32B32_FLOAT => (3, ChannelEncoding::Float32),
            DXGI_FORMAT_R32G32_FLOAT => (2, ChannelEncoding::Float32),
            DXGI_FORMAT_R32_FLOAT => (1, ChannelEncoding::Float32),
            DXGI_FORMAT_R16G16B16A16_FLOAT => (4, ChannelEncoding::Float16),
            DXGI_FORMAT_R16G16_FLOAT => (2, ChannelEncoding::Float16),
            DXGI_FORMAT_R16_FLOAT => (1, ChannelEncoding::Float16),
            DXGI_FORMAT_R16G16B16A16_UNORM => (4, ChannelEncoding::Unorm16),
            DXGI_FORMAT_R16G16_UNORM => (2, ChannelEncoding::Unorm16),
            DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => (4, ChannelEncoding::Unorm8),
            _ => return None,
        };
        Some(Self { lanes, encoding })
    }
}

/// Computes `v0 + v2 - v1`, preserving `v0`'s payload and sign bit when `v0` is NaN.
#[inline]
fn extrapolate_f32(v0: f32, v1: f32, v2: f32) -> f32 {
    let diag_sum = if v0.is_nan() { v0 } else { v0 + v2 };
    diag_sum - v1
}

/// Converts an IEEE-754 binary16 value into `f32`.
fn decode_f16(raw: u16) -> f32 {
    let sign_bit = u32::from(raw & 0x8000) << 16;
    let abs_bits = u32::from(raw & 0x7FFF);
    let body = if abs_bits < 0x0400 {
        // Subnormal binary16 values are exact multiples of 2^-24.
        (abs_bits as f32 * (1.0 / 16_777_216.0)).to_bits()
    } else if abs_bits < 0x7C00 {
        (abs_bits << 13) + ((127 - 15) << 23)
    } else {
        0x7F80_0000 | ((abs_bits & 0x03FF) << 13)
    };
    f32::from_bits(sign_bit | body)
}

/// Encodes an `f32` into binary16 following the CPU rect-list fallback rounding rules:
/// subnormals tie-to-even, normals round ties away from zero, and overflow/NaN saturate to +/-inf.
fn encode_f16(value: f32) -> u16 {
    let sign_bit = ((value.to_bits() >> 16) & 0x8000) as u16;
    let mag = value.abs();
    let payload = if mag < (1.0 / 16_384.0) {
        (mag * 16_777_216.0).round_ties_even() as u16
    } else if mag < 65_536.0 {
        let rebiased = mag.to_bits() - ((127 - 15) << 23);
        ((rebiased + 0x1000) >> 13) as u16
    } else {
        0x7C00
    };
    sign_bit | payload
}

/// Processes complete `W`-byte channel slots up to `max_lanes` or the vertex boundary,
/// leaving any partial trailing bytes copied from `v0` untouched.
fn synthesize_channels<const W: usize>(
    v0: &[u8],
    v1: &[u8],
    v2: &[u8],
    out: &mut [u8],
    max_lanes: usize,
    combine: impl Fn([u8; W], [u8; W], [u8; W]) -> [u8; W],
) {
    let count = max_lanes.min(out.len() / W);
    for lane in 0..count {
        let off = lane * W;
        let a: [u8; W] = v0[off..off + W].try_into().expect("bounded v0 lane");
        let b: [u8; W] = v1[off..off + W].try_into().expect("bounded v1 lane");
        let c: [u8; W] = v2[off..off + W].try_into().expect("bounded v2 lane");
        out[off..off + W].copy_from_slice(&combine(a, b, c));
    }
}

/// Synthesizes the fourth vertex `v3` in-place (already seeded from `v0`) for each known attribute.
fn build_fourth_corner(
    v0: &[u8],
    v1: &[u8],
    v2: &[u8],
    v3: &mut [u8],
    stride: usize,
    elements: &[(u32, u32)],
) {
    for &(byte_offset, dxgi_fmt) in elements {
        let start = byte_offset as usize;
        if start >= stride {
            continue;
        }
        let Some(attr) = AttributeFormat::from_dxgi(dxgi_fmt) else {
            continue;
        };
        let (s0, s1, s2, dst) = (&v0[start..], &v1[start..], &v2[start..], &mut v3[start..]);
        match attr.encoding {
            ChannelEncoding::Float32 => {
                synthesize_channels::<4>(s0, s1, s2, dst, attr.lanes, |a, b, c| {
                    let res = extrapolate_f32(
                        f32::from_le_bytes(a),
                        f32::from_le_bytes(b),
                        f32::from_le_bytes(c),
                    );
                    res.to_le_bytes()
                });
            }
            ChannelEncoding::Float16 => {
                synthesize_channels::<2>(s0, s1, s2, dst, attr.lanes, |a, b, c| {
                    let res = extrapolate_f32(
                        decode_f16(u16::from_le_bytes(a)),
                        decode_f16(u16::from_le_bytes(b)),
                        decode_f16(u16::from_le_bytes(c)),
                    );
                    encode_f16(res).to_le_bytes()
                });
            }
            ChannelEncoding::Unorm16 => {
                synthesize_channels::<2>(s0, s1, s2, dst, attr.lanes, |a, b, c| {
                    let va = i32::from(u16::from_le_bytes(a));
                    let vb = i32::from(u16::from_le_bytes(b));
                    let vc = i32::from(u16::from_le_bytes(c));
                    ((va + vc - vb).clamp(0, 65_535) as u16).to_le_bytes()
                });
            }
            ChannelEncoding::Unorm8 => {
                synthesize_channels::<1>(s0, s1, s2, dst, attr.lanes, |[a], [b], [c]| {
                    let sum = i16::from(a) + i16::from(c) - i16::from(b);
                    [sum.clamp(0, 255) as u8]
                });
            }
        }
    }
}

/// Expands 3-vertex rectangles from `src` into 6-vertex triangle pairs in `dst`:
/// `(v0, v1, v2)` followed by `(v0, v2, v3)`. Each `elements` entry is `(offset, dxgi_format)`.
pub(crate) fn expand_rects(src: &[u8], dst: &mut [u8], stride: usize, elements: &[(u32, u32)]) {
    if stride == 0 {
        return;
    }
    let rect_in_bytes = 3 * stride;
    let rect_out_bytes = 6 * stride;

    for (in_rect, out_pair) in src
        .chunks_exact(rect_in_bytes)
        .zip(dst.chunks_exact_mut(rect_out_bytes))
    {
        let v0 = &in_rect[..stride];
        let v1 = &in_rect[stride..2 * stride];
        let v2 = &in_rect[2 * stride..];

        // First triangle copies (v0, v1, v2) verbatim.
        out_pair[..rect_in_bytes].copy_from_slice(in_rect);
        // Second triangle starts with (v0, v2) and seeds v3 from v0 for unknown/padding bytes.
        out_pair[3 * stride..4 * stride].copy_from_slice(v0);
        out_pair[4 * stride..5 * stride].copy_from_slice(v2);
        let v3 = &mut out_pair[5 * stride..];
        v3.copy_from_slice(v0);

        build_fourth_corner(v0, v1, v2, v3, stride, elements);
    }
}

#[cfg(test)]
mod primitive_unit_tests {
    use super::{decode_f16, encode_f16, expand_rects};

    #[test]
    fn preserves_padding_unknown_formats_and_partial_trailing_lanes() {
        let src = [10u8, 200, 7, 31, 100, 1, 8, 32, 50, 100, 9, 33];
        let mut dst = [0xCCu8; 25];

        expand_rects(&src, &mut dst, 4, &[(0, 28), (2, 999), (u32::MAX, 2)]);
        assert_eq!(&dst[..12], &src);
        assert_eq!(&dst[12..16], &src[..4]);
        assert_eq!(&dst[16..20], &src[8..12]);
        assert_eq!(&dst[20..], &[0, 255, 8, 32, 0xCC]);

        // 2-lane UNORM16 at offset 1 in a 4-byte vertex fits only 1 full lane (bytes 1..3).
        expand_rects(&src, &mut dst, 4, &[(1, 35), (0, 999)]);
        assert_eq!(&dst[20..], &[10, 43, 9, 31, 0xCC]);
    }

    #[test]
    fn preserves_first_corner_sign_when_opposite_corners_are_nan() {
        let src = [0xFDE8u16, 0x10CF, 0x7ED0].map(u16::to_le_bytes);
        let mut dst = [0u8; 12];
        expand_rects(src.as_flattened(), &mut dst, 2, &[(0, 54)]);
        assert_eq!(&dst[10..12], &0xFC00u16.to_le_bytes());
    }

    #[test]
    fn f16_codec_roundtrips_all_non_nan_values_and_matches_rounding_rules() {
        assert_eq!(encode_f16(-0.0), 0x8000);
        assert_eq!(encode_f16(2.0f32.powi(-25)), 0);
        assert_eq!(encode_f16(3.0 * 2.0f32.powi(-25)), 2);
        assert_eq!(encode_f16(1.0 + 2.0f32.powi(-11)), 0x3C01);
        assert_eq!(encode_f16(65_520.0), 0x7C00);
        assert_eq!(encode_f16(f32::from_bits(0xFFC0_1234)), 0xFC00);
        let mut checked = 0u32;
        for bits in (0..=u16::MAX).filter(|&b| (b & 0x7FFF) <= 0x7C00) {
            assert_eq!(encode_f16(decode_f16(bits)), bits);
            checked += 1;
        }
        assert_eq!(checked, 2 * 0x7C01);
    }

    #[test]
    fn interpolates_f32_quad_position() {
        let verts: [[f32; 2]; 3] = [[0.0, 0.0], [0.0, 1.0], [2.0, 1.0]];
        let mut src = Vec::new();
        for [x, y] in verts {
            src.extend_from_slice(&x.to_le_bytes());
            src.extend_from_slice(&y.to_le_bytes());
        }
        let mut dst = vec![0u8; 6 * 8];
        expand_rects(&src, &mut dst, 8, &[(0, 16)]);
        let x3 = f32::from_le_bytes(dst[40..44].try_into().unwrap());
        let y3 = f32::from_le_bytes(dst[44..48].try_into().unwrap());
        assert_eq!((x3, y3), (2.0, 0.0));
    }
}
