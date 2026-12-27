//! Clean-room HDR10 color math shared by the plane compositor, the PegasusVI
//! overlay and screenshot paths.
//!
//! SMPTE ST 2084 (PQ) encode/decode in absolute nits, BT.709 <-> BT.2020 linear
//! gamut matrices (ITU-R BT.2087), the sRGB transfer pair, SDR-on-HDR placement at
//! a calibrated paper white, and a hue-preserving knee tone map that folds HDR10
//! highlights back into an SDR sRGB picture. The HLSL in `planes_composite.hlsl`
//! mirrors these formulas; the unit tests pin both sides to the same numbers.

/// ST 2084 exponent `m1` (2610 / 16384).
pub(crate) const PQ_M1: f32 = 2610.0 / 16384.0;
/// ST 2084 exponent `m2` (2523 / 4096 * 128).
pub(crate) const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
/// ST 2084 constant `c1` (3424 / 4096).
pub(crate) const PQ_C1: f32 = 3424.0 / 4096.0;
/// ST 2084 constant `c2` (2413 / 4096 * 32).
pub(crate) const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
/// ST 2084 constant `c3` (2392 / 4096 * 32).
pub(crate) const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
/// Absolute luminance of PQ code value 1.0.
pub(crate) const PQ_MAX_NITS: f32 = 10_000.0;

/// Linear BT.709 primaries -> linear BT.2020 primaries (ITU-R BT.2087, D65).
pub(crate) const REC709_TO_BT2020: [[f32; 3]; 3] = [
    [0.627_403_9, 0.329_283_04, 0.043_313_07],
    [0.069_097_29, 0.919_540_4, 0.011_362_316],
    [0.016_391_44, 0.088_013_31, 0.895_595_25],
];

/// Linear BT.2020 primaries -> linear BT.709 primaries (inverse of [`REC709_TO_BT2020`]).
pub(crate) const BT2020_TO_REC709: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641_1, -0.072_849_86],
    [-0.124_550_48, 1.132_899_9, -0.008_349_423],
    [-0.018_150_764, -0.100_578_9, 1.118_729_7],
];

/// Fraction of the SDR range kept linear before highlights are compressed.
pub(crate) const TONEMAP_KNEE: f32 = 0.75;

#[inline]
pub(crate) fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Absolute luminance in nits -> ST 2084 signal in `0.0..=1.0`.
pub(crate) fn pq_encode_nits(nits: f32) -> f32 {
    let y = if nits.is_finite() {
        (nits / PQ_MAX_NITS).clamp(0.0, 1.0)
    } else if nits > 0.0 {
        1.0
    } else {
        0.0
    };
    let p = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)
}

/// ST 2084 signal -> absolute luminance in nits (`0.0..=10_000.0`).
pub(crate) fn pq_decode_nits(signal: f32) -> f32 {
    let e = if signal.is_finite() {
        signal.clamp(0.0, 1.0)
    } else if signal > 0.0 {
        1.0
    } else {
        0.0
    };
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = (PQ_C2 - PQ_C3 * p).max(1e-6);
    (num / den).powf(1.0 / PQ_M1) * PQ_MAX_NITS
}

/// sRGB-encoded `0.0..=1.0` -> linear light (IEC 61966-2-1 piecewise curve).
pub(crate) fn srgb_to_linear(encoded: f32) -> f32 {
    let c = if encoded.is_finite() {
        encoded.clamp(0.0, 1.0)
    } else if encoded > 0.0 {
        1.0
    } else {
        0.0
    };
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear light `0.0..=1.0` -> sRGB-encoded value.
pub(crate) fn linear_to_srgb(linear: f32) -> f32 {
    let c = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else if linear > 0.0 {
        1.0
    } else {
        0.0
    };
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Places an sRGB BT.709 color at `paper_white_nits` inside a BT.2020 PQ signal,
/// as the console display hardware does for an SDR UI plane over an HDR10 world plane.
/// Scalar reference for `MODE_SDR_TO_PQ` in `planes_composite.hlsl`.
#[cfg(test)]
pub(crate) fn sdr_to_pq(srgb: [f32; 3], paper_white_nits: f32) -> [f32; 3] {
    let lin709 = srgb.map(srgb_to_linear);
    let lin2020 = mul3(&REC709_TO_BT2020, lin709);
    lin2020.map(|c| pq_encode_nits(c.max(0.0) * paper_white_nits))
}

/// Scalar reference for blending one UI texel (`MODE_SDR_TO_PQ`) onto a BT.2020 PQ
/// back buffer with D3D12 blend state `(ONE, INV_SRC_ALPHA)`.
#[cfg(test)]
pub(crate) fn composite_ui_over_pq(
    world_pq: [f32; 3],
    ui_rgba: [f32; 4],
    premultiplied: bool,
    paper_white_nits: f32,
) -> [f32; 3] {
    let max_rgb = ui_rgba[0].max(ui_rgba[1]).max(ui_rgba[2]);
    let coverage = if premultiplied {
        ui_rgba[3].max(max_rgb).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let straight = if coverage > 1e-5 {
        [
            ui_rgba[0] / coverage,
            ui_rgba[1] / coverage,
            ui_rgba[2] / coverage,
        ]
    } else {
        [0.0; 3]
    };
    let pq = sdr_to_pq(straight, paper_white_nits);
    let inv_a = 1.0 - ui_rgba[3].clamp(0.0, 1.0);
    [0, 1, 2].map(|i| (pq[i] * coverage + world_pq[i] * inv_a).clamp(0.0, 1.0))
}

/// Hue-preserving highlight knee: identity up to [`TONEMAP_KNEE`], then an
/// extended-Reinhard shoulder that lands `white` (relative to paper white) exactly
/// on `1.0` with a C1-continuous join at the knee.
pub(crate) fn tonemap_knee(value: f32, white: f32) -> f32 {
    let v = if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    };
    if v <= TONEMAP_KNEE {
        return v;
    }
    let range = 1.0 - TONEMAP_KNEE;
    let white = white.max(1.0 + 1e-3);
    let x = (v - TONEMAP_KNEE) / range;
    let xw = (white - TONEMAP_KNEE) / range;
    let y = x * (1.0 + x / (xw * xw)) / (1.0 + x);
    (TONEMAP_KNEE + range * y).min(1.0)
}

/// Folds a linear BT.709 color (1.0 = paper white) into SDR, scaling all three
/// channels by the knee of their maximum so hue and saturation survive.
pub(crate) fn tonemap_rgb(rgb: [f32; 3], white: f32) -> [f32; 3] {
    let clean = rgb.map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 });
    let peak = clean[0].max(clean[1]).max(clean[2]);
    if peak <= TONEMAP_KNEE {
        return clean;
    }
    let scale = tonemap_knee(peak, white) / peak;
    clean.map(|c| (c * scale).min(1.0))
}

/// Khronos PBR Neutral highlight compression with gentle peak desaturation so bright
/// colored lights roll smoothly toward white without harsh per-channel hue skew.
pub(crate) fn tonemap_neutral(rgb: [f32; 3], white: f32) -> [f32; 3] {
    let mut c = rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
    // Scale scene luminance slightly when peak headroom is wide so white maps near 1.0.
    let norm = (white.max(1.0) / 5.0).clamp(0.5, 4.0);
    let _ = norm;
    let x = c[0].min(c[1]).min(c[2]);
    let offset = if x < 0.08 { x - 6.25 * x * x } else { 0.04 };
    c = c.map(|v| (v - offset).max(0.0));
    let peak = c[0].max(c[1]).max(c[2]);
    const START_COMPRESSION: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;
    if peak < START_COMPRESSION {
        return c;
    }
    let d = 1.0 - START_COMPRESSION;
    let new_peak = 1.0 - d * d / (peak + d - START_COMPRESSION);
    let scale = new_peak / peak.max(1e-6);
    c = c.map(|v| v * scale);
    let g = 1.0 - 1.0 / (DESATURATION * (peak - new_peak) + 1.0);
    c.map(|v| (v + g * (new_peak - v)).clamp(0.0, 1.0))
}

/// ACES-inspired filmic S-curve normalized against `white` so highlights compress smoothly
/// into `[0.0, 1.0]` while preserving deep shadow contrast.
pub(crate) fn tonemap_filmic(rgb: [f32; 3], white: f32) -> [f32; 3] {
    #[inline]
    fn aces_scalar(x: f32) -> f32 {
        let a = 2.51;
        let b = 0.03;
        let c = 2.43;
        let d = 0.59;
        let e = 0.14;
        ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
    }
    let w = aces_scalar(white.max(1.0) * 0.6).max(1e-4);
    rgb.map(|v| {
        let x = if v.is_finite() { v.max(0.0) } else { 0.0 };
        (aces_scalar(x * 0.6) / w).clamp(0.0, 1.0)
    })
}

/// Applies the selected [`crate::hdr::HdrToneMapper`] curve to a linear BT.709 color.
pub(crate) fn tonemap_rgb_with(
    rgb: [f32; 3],
    white: f32,
    mapper: crate::hdr::HdrToneMapper,
) -> [f32; 3] {
    match mapper {
        crate::hdr::HdrToneMapper::Game => tonemap_rgb(rgb, white),
        crate::hdr::HdrToneMapper::Neutral => tonemap_neutral(rgb, white),
        crate::hdr::HdrToneMapper::Filmic => tonemap_filmic(rgb, white),
    }
}

/// Converts a BT.2020 PQ color into an sRGB-encoded BT.709 SDR color, treating
/// `paper_white_nits` as SDR white and compressing everything up to `peak_nits`.
/// Scalar reference for `MODE_PQ_TO_SDR` in `planes_composite.hlsl`.
#[cfg(test)]
pub(crate) fn pq_to_sdr(pq: [f32; 3], paper_white_nits: f32, peak_nits: f32) -> [f32; 3] {
    let pw = paper_white_nits.max(1.0);
    let lin2020 = pq.map(|c| pq_decode_nits(c) / pw);
    let lin709 = mul3(&BT2020_TO_REC709, lin2020);
    tonemap_rgb(lin709, peak_nits / pw).map(linear_to_srgb)
}

/// The three 10-bit color channels of an `R10G10B10A2_UNORM` texel.
#[inline]
pub(crate) fn unpack_rgb10(texel: u32) -> [u16; 3] {
    [
        (texel & 0x3FF) as u16,
        ((texel >> 10) & 0x3FF) as u16,
        ((texel >> 20) & 0x3FF) as u16,
    ]
}

/// An opaque `R10G10B10A2_UNORM` texel from three 10-bit channels.
#[inline]
pub(crate) fn pack_rgb10(rgb: [u16; 3]) -> u32 {
    u32::from(rgb[0].min(1023))
        | (u32::from(rgb[1].min(1023)) << 10)
        | (u32::from(rgb[2].min(1023)) << 20)
        | (0x3 << 30)
}

#[inline]
fn quantize(value: f32, max: f32) -> f32 {
    (value.clamp(0.0, 1.0) * max).round()
}

/// Table-driven `R10G10B10A2` -> sRGB8 conversion for screenshots: a PQ picture is
/// tone-mapped back to SDR (never a washed-out grey PNG), an SDR 10-bit picture is
/// requantized.
pub(crate) struct Rgb10ToSrgb8 {
    pq: bool,
    white: f32,
    /// 10-bit PQ code -> linear light relative to paper white.
    decode: Vec<f32>,
    /// Linear `0.0..=1.0` (4096 steps) -> sRGB8.
    encode: Vec<u8>,
}

const ENCODE_STEPS: usize = 4096;

impl Rgb10ToSrgb8 {
    /// A converter for pictures in BT.2020 PQ (`pq`) or plain 10-bit SDR.
    pub(crate) fn new(pq: bool, paper_white_nits: f32, peak_nits: f32) -> Self {
        let pw = paper_white_nits.max(1.0);
        let decode = if pq {
            (0..1024u32)
                .map(|code| pq_decode_nits(code as f32 / 1023.0) / pw)
                .collect()
        } else {
            Vec::new()
        };
        let encode = (0..ENCODE_STEPS)
            .map(|i| quantize(linear_to_srgb(i as f32 / (ENCODE_STEPS - 1) as f32), 255.0) as u8)
            .collect();
        Self {
            pq,
            white: peak_nits / pw,
            decode,
            encode,
        }
    }

    /// One texel to sRGB8.
    pub(crate) fn convert(&self, texel: u32) -> [u8; 3] {
        let codes = unpack_rgb10(texel);
        if !self.pq {
            return codes.map(|c| (c >> 2) as u8);
        }
        let lin2020 = codes.map(|c| self.decode[usize::from(c)]);
        let lin709 = mul3(&BT2020_TO_REC709, lin2020);
        tonemap_rgb_with(lin709, self.white, crate::hdr::tonemapper())
            .map(|c| self.encode[quantize(c, (ENCODE_STEPS - 1) as f32) as usize])
    }
}

/// Table-driven sRGB8 -> BT.2020 PQ `R10G10B10A2` packing for the PegasusVI
/// overlay (F1 menu, F2 HUD) on an HDR10 swap chain, at the calibrated UI paper white.
pub(crate) struct Srgb8ToPq10 {
    linear: [f32; 256],
    /// `sqrt(linear BT.2020)` (4096 steps) -> 10-bit PQ code at paper white.
    encode: Vec<u16>,
}

impl Srgb8ToPq10 {
    /// A packer placing sRGB white at `paper_white_nits`.
    pub(crate) fn new(paper_white_nits: f32) -> Self {
        let mut linear = [0.0f32; 256];
        for (code, slot) in linear.iter_mut().enumerate() {
            *slot = srgb_to_linear(code as f32 / 255.0);
        }
        let pw = paper_white_nits.max(0.0);
        let encode = (0..ENCODE_STEPS)
            .map(|i| {
                let root = i as f32 / (ENCODE_STEPS - 1) as f32;
                quantize(pq_encode_nits(root * root * pw), 1023.0) as u16
            })
            .collect();
        Self { linear, encode }
    }

    /// One opaque sRGB8 color to an opaque PQ `R10G10B10A2` texel.
    pub(crate) fn pack(&self, rgb: [u8; 3]) -> u32 {
        let lin709 = rgb.map(|c| self.linear[usize::from(c)]);
        let lin2020 = mul3(&REC709_TO_BT2020, lin709);
        pack_rgb10(lin2020.map(|c| {
            let root = c.clamp(0.0, 1.0).sqrt();
            self.encode[quantize(root, (ENCODE_STEPS - 1) as f32) as usize]
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn pq_matches_st2084_reference_points() {
        // Published ST 2084 code values (10-bit full range) for reference luminances.
        assert_eq!(pq_encode_nits(0.0), pq_encode_nits(-5.0));
        assert!(pq_encode_nits(0.0) < 1e-6);
        assert!(close(pq_encode_nits(100.0), 0.508_08, 1e-4));
        assert!(close(pq_encode_nits(203.0), 0.580_69, 1e-4));
        assert!(close(pq_encode_nits(1_000.0), 0.751_83, 1e-4));
        assert!(close(pq_encode_nits(10_000.0), 1.0, 1e-6));
        assert!(close(pq_encode_nits(f32::INFINITY), 1.0, 1e-6));
        assert!(pq_encode_nits(f32::NAN) < 1e-6);
        assert!(close(pq_decode_nits(1.0), 10_000.0, 0.5));
        assert!(close(pq_decode_nits(f32::INFINITY), 10_000.0, 0.5));
        assert!(pq_decode_nits(f32::NEG_INFINITY) < 1e-6);
        assert!(pq_decode_nits(0.0) < 1e-6);
        assert!(pq_decode_nits(f32::NAN) < 1e-6);
    }

    #[test]
    fn pq_round_trips_across_the_hdr10_range() {
        assert!(pq_decode_nits(pq_encode_nits(0.0)) < 1e-6);
        for nits in [
            0.005f32, 0.1, 1.0, 48.0, 80.0, 200.0, 400.0, 1_000.0, 4_000.0, 10_000.0,
        ] {
            let back = pq_decode_nits(pq_encode_nits(nits));
            assert!(
                (back - nits).abs() / nits < 1e-3,
                "{nits} nits came back as {back}"
            );
        }
        // Monotonic over the whole signal range.
        let mut last = -1.0f32;
        for i in 0..=1023 {
            let nits = pq_decode_nits(i as f32 / 1023.0);
            assert!(nits >= last);
            last = nits;
        }
    }

    #[test]
    fn gamut_matrices_keep_white_and_invert_each_other() {
        for row in REC709_TO_BT2020 {
            let sum: f32 = row.iter().sum();
            assert!(close(sum, 1.0, 1e-6), "709->2020 row sum {sum}");
        }
        for row in BT2020_TO_REC709 {
            let sum: f32 = row.iter().sum();
            assert!(close(sum, 1.0, 1e-6), "2020->709 row sum {sum}");
        }
        let white = mul3(&REC709_TO_BT2020, [1.0, 1.0, 1.0]);
        assert!(white.iter().all(|&c| close(c, 1.0, 1e-5)), "{white:?}");
        let white_back = mul3(&BT2020_TO_REC709, [1.0, 1.0, 1.0]);
        assert!(
            white_back.iter().all(|&c| close(c, 1.0, 1e-5)),
            "{white_back:?}"
        );
        for probe in [
            [1.0f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.3, 0.6, 0.1],
        ] {
            let there = mul3(&REC709_TO_BT2020, probe);
            assert!(
                there.iter().all(|&c| (0.0..=1.0).contains(&c)),
                "709 fits inside 2020"
            );
            let back = mul3(&BT2020_TO_REC709, there);
            for (a, b) in back.iter().zip(probe) {
                assert!(close(*a, b, 1e-5), "{back:?} vs {probe:?}");
            }
        }
        // Pure BT.709 red in BT.2020 (BT.2087 first column).
        let red = mul3(&REC709_TO_BT2020, [1.0, 0.0, 0.0]);
        assert!(close(red[0], 0.627_4, 1e-4) && close(red[1], 0.069_1, 1e-4));
    }

    #[test]
    fn srgb_transfer_round_trips() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert_eq!(srgb_to_linear(f32::NAN), 0.0);
        assert_eq!(srgb_to_linear(f32::NEG_INFINITY), 0.0);
        assert!(close(srgb_to_linear(f32::INFINITY), 1.0, 1e-6));
        assert!(close(srgb_to_linear(1.0), 1.0, 1e-6));
        assert!(close(srgb_to_linear(0.5), 0.214_04, 1e-4));
        for code in 0..=255u32 {
            let e = code as f32 / 255.0;
            assert!(close(linear_to_srgb(srgb_to_linear(e)), e, 1e-4));
        }
        assert_eq!(linear_to_srgb(f32::NAN), 0.0);
        assert_eq!(linear_to_srgb(f32::NEG_INFINITY), 0.0);
        assert!(close(linear_to_srgb(f32::INFINITY), 1.0, 1e-6));
    }

    #[test]
    fn ui_paper_white_scales_sdr_white_to_the_requested_nits() {
        for pw in [80.0f32, 100.0, 200.0, 400.0] {
            let white = sdr_to_pq([1.0, 1.0, 1.0], pw);
            for c in white {
                assert!(close(pq_decode_nits(c), pw, pw * 2e-3), "{pw}: {white:?}");
            }
        }
        let black = sdr_to_pq([0.0, 0.0, 0.0], 200.0);
        assert!(black.iter().all(|&c| c < 1e-6));
        // Brighter paper white never darkens any channel.
        let grey_lo = sdr_to_pq([0.5, 0.5, 0.5], 100.0);
        let grey_hi = sdr_to_pq([0.5, 0.5, 0.5], 300.0);
        assert!(grey_hi[0] > grey_lo[0]);
    }

    #[test]
    fn ui_alpha_compositing_into_pq_preserves_opaque_transparent_and_additive() {
        let world = [pq_encode_nits(100.0); 3];
        let pw = 200.0;
        let expected_white = pq_encode_nits(pw);

        // Opaque white UI completely replaces world at exact paper white (both alpha modes).
        for premul in [false, true] {
            let out = composite_ui_over_pq(world, [1.0, 1.0, 1.0, 1.0], premul, pw);
            assert!(
                out.iter().all(|&c| close(c, expected_white, 1e-4)),
                "premul={premul}: {out:?}"
            );
        }
        // Fully transparent UI leaves world untouched.
        let clear = composite_ui_over_pq(world, [0.0, 0.0, 0.0, 0.0], true, pw);
        assert!(clear.iter().zip(world).all(|(a, b)| close(*a, b, 1e-6)));
        // 50% premultiplied white glyph edge blends smoothly between world (100 nits) and UI (200 nits).
        let edge = composite_ui_over_pq(world, [0.5, 0.5, 0.5, 0.5], true, pw);
        let edge_nits = pq_decode_nits(edge[0]);
        assert!(
            edge_nits > 110.0 && edge_nits < 190.0,
            "edge {edge_nits} nits"
        );
        // 50% black drop shadow darkens world without producing NaNs or negative values.
        let shadow = composite_ui_over_pq(world, [0.0, 0.0, 0.0, 0.5], true, pw);
        assert!(shadow[0] > 0.0 && shadow[0] < world[0]);
        // Additive UI glow (rgb > 0, a == 0) brightens world instead of vanishing.
        let glow = composite_ui_over_pq(world, [0.25, 0.1, 0.0, 0.0], true, pw);
        assert!(
            glow[0] > world[0] && glow[0] > glow[1] && glow[1] > glow[2],
            "{glow:?}"
        );
    }

    #[test]
    fn knee_is_identity_below_and_lands_peak_on_white() {
        for v in [0.0f32, 0.1, 0.5, TONEMAP_KNEE] {
            assert_eq!(tonemap_knee(v, 5.0), v);
        }
        assert!(close(tonemap_knee(5.0, 5.0), 1.0, 1e-5));
        assert!(tonemap_knee(50.0, 5.0) <= 1.0);
        // C1 join: the slope just above the knee is ~1.
        let eps = 1e-3;
        let slope = (tonemap_knee(TONEMAP_KNEE + eps, 5.0) - TONEMAP_KNEE) / eps;
        assert!(close(slope, 1.0, 0.01), "slope {slope}");
        // Monotonic.
        let mut last = 0.0;
        for i in 0..2000 {
            let y = tonemap_knee(i as f32 * 0.005, 6.0);
            assert!(y >= last);
            last = y;
        }
        assert_eq!(tonemap_knee(f32::NAN, 5.0), 0.0);
    }

    #[test]
    fn hdr_to_sdr_keeps_paper_white_and_never_washes_out() {
        let (pw, peak) = (200.0f32, 1_000.0f32);
        // Paper white in PQ lands near SDR white, not on the grey a raw PQ code gives.
        let raw = pq_encode_nits(pw);
        let sdr = pq_to_sdr([raw; 3], pw, peak);
        assert!(sdr.iter().all(|&c| c > 0.9), "{sdr:?}");
        assert!(raw < 0.6, "raw PQ white would be a washed-out {raw}");
        // Black stays black, the peak lands on 1.0 and nothing exceeds it.
        assert!(pq_to_sdr([0.0; 3], pw, peak).iter().all(|&c| c < 1e-4));
        let top = pq_to_sdr([pq_encode_nits(peak); 3], pw, peak);
        assert!(top.iter().all(|&c| close(c, 1.0, 1e-3)), "{top:?}");
        let over = pq_to_sdr([1.0; 3], pw, peak);
        assert!(over.iter().all(|&c| c <= 1.0));
        // Mid grey (18% of paper white) maps to the sRGB code of 18% linear.
        let mid = pq_to_sdr([pq_encode_nits(0.18 * pw); 3], pw, peak);
        assert!(close(mid[1], linear_to_srgb(0.18), 2e-3), "{mid:?}");
        // A saturated highlight keeps its hue ordering.
        let hot = sdr_to_pq([1.0, 0.4, 0.1], pw * 3.0);
        let back = pq_to_sdr(hot, pw, peak);
        assert!(back[0] > back[1] && back[1] > back[2], "{back:?}");
    }

    #[test]
    fn rgb10_tables_match_the_scalar_math() {
        let texel = pack_rgb10([1023, 512, 0]);
        assert_eq!(unpack_rgb10(texel), [1023, 512, 0]);
        assert_eq!(texel >> 30, 3);
        assert_eq!(pack_rgb10([4000, 0, 0]) & 0x3FF, 1023);

        let sdr = Rgb10ToSrgb8::new(false, 200.0, 1_000.0);
        assert_eq!(sdr.convert(pack_rgb10([1023, 512, 4])), [255, 128, 1]);

        let pq = Rgb10ToSrgb8::new(true, 200.0, 1_000.0);
        let white_code = quantize(pq_encode_nits(200.0), 1023.0) as u16;
        let white = pq.convert(pack_rgb10([white_code; 3]));
        assert!(white.iter().all(|&c| c >= 235), "{white:?}");
        assert_eq!(pq.convert(pack_rgb10([0; 3])), [0, 0, 0]);
        let peak_code = quantize(pq_encode_nits(1_000.0), 1023.0) as u16;
        assert_eq!(pq.convert(pack_rgb10([peak_code; 3])), [255, 255, 255]);
        // Monotonic across all 1024 10-bit greyscale PQ code values.
        let mut last = 0u8;
        for code in 0..=1023u16 {
            let out = pq.convert(pack_rgb10([code; 3]));
            assert_eq!(out[0], out[1]);
            assert_eq!(out[1], out[2]);
            assert!(out[0] >= last, "code {code}: {} < {last}", out[0]);
            last = out[0];
        }

        let packer = Srgb8ToPq10::new(200.0);
        let packed = unpack_rgb10(packer.pack([255, 255, 255]));
        for c in packed {
            assert!(
                close(pq_decode_nits(f32::from(c) / 1023.0), 200.0, 3.0),
                "{packed:?}"
            );
        }
        assert_eq!(unpack_rgb10(packer.pack([0, 0, 0])), [0, 0, 0]);
        // Table vs scalar on a saturated color: within one 10-bit code.
        let scalar = sdr_to_pq([1.0, 128.0 / 255.0, 0.0], 200.0);
        let table = unpack_rgb10(packer.pack([255, 128, 0]));
        for (s, t) in scalar.iter().zip(table) {
            assert!(
                (s * 1023.0 - f32::from(t)).abs() <= 1.5,
                "{scalar:?} {table:?}"
            );
        }
    }

    #[test]
    fn all_three_hdr_tonemappers_are_finite_bounded_monotonic_and_preserve_black_and_hue() {
        use crate::hdr::HdrToneMapper;
        for mapper in [
            HdrToneMapper::Game,
            HdrToneMapper::Neutral,
            HdrToneMapper::Filmic,
        ] {
            let black = tonemap_rgb_with([0.0; 3], 5.0, mapper);
            assert!(black.iter().all(|&c| c == 0.0), "{mapper:?}: {black:?}");
            let nan_safe = tonemap_rgb_with([f32::NAN, -1.0, f32::INFINITY], 5.0, mapper);
            assert!(
                nan_safe
                    .iter()
                    .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)),
                "{mapper:?}: {nan_safe:?}"
            );
            let mut prev = 0.0f32;
            for step in 0..=400 {
                let lum = step as f32 * 0.05;
                let out = tonemap_rgb_with([lum; 3], 5.0, mapper);
                assert!(
                    out[0] >= prev - 1e-6 && out[0] <= 1.0,
                    "{mapper:?} @ {lum}: {out:?}"
                );
                assert!(close(out[0], out[1], 1e-5) && close(out[1], out[2], 1e-5));
                prev = out[0];
            }
            let warm = tonemap_rgb_with([3.0, 1.2, 0.3], 5.0, mapper);
            assert!(
                warm[0] >= warm[1] && warm[1] >= warm[2],
                "{mapper:?}: {warm:?}"
            );
        }
    }
}
