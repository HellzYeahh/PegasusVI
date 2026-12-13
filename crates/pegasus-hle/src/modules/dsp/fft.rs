//! Clean-room 2048-point real-to-complex and complex-to-real FFT engine built
//! on a 1024-point radix-4 decimation-in-time (DIT) complex kernel over
//! 64-byte-aligned split real/imaginary planes.
//!
//! Because `1024 = 4^5`, a radix-4 formulation completes the core complex
//! transform in 5 passes instead of 10 radix-2 passes, cutting both memory
//! traffic and twiddle multiplications while keeping all lookup tables inside
//! L1 data cache (~15 KiB total).
#![deny(unsafe_code)]

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

/// Length of the real-valued overlap-save transform (2 × 1024-sample block).
pub(super) const TRANSFORM_LEN: usize = 2048;
/// Number of retained non-negative frequency bins (`0..1024`, Nyquist omitted
/// to match the console title's pre-transformed IR partition layout).
pub(super) const SPECTRUM_BINS: usize = TRANSFORM_LEN / 2;
/// Length of the underlying complex FFT (`1024 = 4^5`).
const COMPLEX_LEN: usize = TRANSFORM_LEN / 2;
/// Half of the complex FFT length (`512`, matching packed even/odd sample pairs).
pub(super) const COMPLEX_HALF: usize = COMPLEX_LEN / 2;
/// Number of radix-4 butterfly stages (`log4(1024) = 5`).
const RADIX4_STAGES: usize = 5;
/// Number of stage-0 radix-4 groups (`1024 / 4 = 256`).
const STAGE0_GROUPS: usize = COMPLEX_LEN / 4;
/// Total twiddle entries across radix-4 stages `s = 1..5`: `4 + 16 + 64 + 256 = 340`.
const STAGE_TWIDDLE_COUNT: usize = 4 + 16 + 64 + 256;
/// Off-diagonal base-4 digit-reversal swap pairs on `4^5 = 1024` points:
/// `4^3 = 64` fixed points leave `(1024 - 64) / 2 = 480` distinct swap pairs.
const BASE4_SWAP_COUNT: usize = (COMPLEX_LEN - 64) / 2;
/// Console `chad.dll` inverse-transform normalization factor (`2 / 2048 = 1 / 1024`).
pub(super) const CONSOLE_IFFT_GAIN: f32 = 2.0 / (TRANSFORM_LEN as f32);

const _: () = assert!(COMPLEX_LEN == 1usize << (2 * RADIX4_STAGES));
const _: () = assert!(SPECTRUM_BINS == COMPLEX_LEN);
const _: () = assert!(super::BLOCK_SIZE == COMPLEX_LEN);

/// 64-byte (cacheline / ZMM) aligned split-planar spectrum holding 1024 complex
/// frequency bins (`0..SPECTRUM_BINS`), also reused as the 1024-point complex
/// FFT scratch buffer.
#[repr(C, align(64))]
#[derive(Clone)]
pub(super) struct HalfSpectrum {
    pub(super) re: [f32; SPECTRUM_BINS],
    pub(super) im: [f32; SPECTRUM_BINS],
}

impl HalfSpectrum {
    pub(super) const SILENT: Self = Self {
        re: [0.0; SPECTRUM_BINS],
        im: [0.0; SPECTRUM_BINS],
    };
}

/// Computes the `digits`-digit base-4 reversal of `value`.
const fn reverse_base4(mut value: usize, digits: usize) -> usize {
    let mut result: usize = 0;
    let mut step: usize = 0;
    while step < digits {
        result = (result << 2) | (value & 3);
        value >>= 2;
        step += 1;
    }
    result
}

/// Precomputed twiddle and permutation tables for the 2048-point real /
/// 1024-point radix-4 complex FFT.
///
/// Storing unsigned `(cos, sin)` pairs for `angle = 2*pi*m*k/L` lets both the
/// forward (`e^{-i*theta}`) and inverse (`e^{+i*theta}`) kernels share one
/// compact table set (~15 KiB, permanently L1-resident).
pub(super) struct RealFftTables {
    /// 4-digit base-4 reversal mapping `0..256` for fused zero-padded stage-0 packing.
    rev4_stage0: [u16; STAGE0_GROUPS],
    /// Off-diagonal 5-digit base-4 digit-reversal swap pairs for general 1024-pt FFT.
    rev4_swaps: [(u16, u16); BASE4_SWAP_COUNT],
    /// Contiguous per-stage `(cos, sin)` for `W_L^k`, `W_L^{2k}`, `W_L^{3k}`
    /// across stages `s = 1..5` (`q = 4, 16, 64, 256`).
    w1_cos: [f32; STAGE_TWIDDLE_COUNT],
    w1_sin: [f32; STAGE_TWIDDLE_COUNT],
    w2_cos: [f32; STAGE_TWIDDLE_COUNT],
    w2_sin: [f32; STAGE_TWIDDLE_COUNT],
    w3_cos: [f32; STAGE_TWIDDLE_COUNT],
    w3_sin: [f32; STAGE_TWIDDLE_COUNT],
    /// Half-circle rotations `cos(pi * k / 1024)` and `sin(pi * k / 1024)` for
    /// real-to-complex unpack and complex-to-real pack (`k in 0..512`).
    half_cos: [f32; COMPLEX_HALF],
    half_sin: [f32; COMPLEX_HALF],
}

static REAL_FFT_TABLES: OnceLock<RealFftTables> = OnceLock::new();

pub(super) fn tables() -> &'static RealFftTables {
    REAL_FFT_TABLES.get_or_init(RealFftTables::build)
}

impl RealFftTables {
    fn build() -> Self {
        let mut rev4_stage0 = [0u16; STAGE0_GROUPS];
        for (group, dst) in rev4_stage0.iter_mut().enumerate() {
            *dst = reverse_base4(group, RADIX4_STAGES - 1) as u16;
        }

        let mut rev4_swaps = [(0u16, 0u16); BASE4_SWAP_COUNT];
        let mut pair_count = 0usize;
        for idx in 0..COMPLEX_LEN {
            let partner = reverse_base4(idx, RADIX4_STAGES);
            if idx < partner {
                rev4_swaps[pair_count] = (idx as u16, partner as u16);
                pair_count += 1;
            }
        }
        assert_eq!(pair_count, BASE4_SWAP_COUNT);

        let mut w1_cos = [0.0f32; STAGE_TWIDDLE_COUNT];
        let mut w1_sin = [0.0f32; STAGE_TWIDDLE_COUNT];
        let mut w2_cos = [0.0f32; STAGE_TWIDDLE_COUNT];
        let mut w2_sin = [0.0f32; STAGE_TWIDDLE_COUNT];
        let mut w3_cos = [0.0f32; STAGE_TWIDDLE_COUNT];
        let mut w3_sin = [0.0f32; STAGE_TWIDDLE_COUNT];

        let mut base = 0usize;
        for stage in 1..RADIX4_STAGES {
            let quarter = 1usize << (2 * stage);
            let span = (quarter * 4) as f64;
            for offset in 0..quarter {
                let theta = TAU * (offset as f64) / span;
                let (s1, c1) = theta.sin_cos();
                let (s2, c2) = (2.0 * theta).sin_cos();
                let (s3, c3) = (3.0 * theta).sin_cos();
                w1_cos[base + offset] = c1 as f32;
                w1_sin[base + offset] = s1 as f32;
                w2_cos[base + offset] = c2 as f32;
                w2_sin[base + offset] = s2 as f32;
                w3_cos[base + offset] = c3 as f32;
                w3_sin[base + offset] = s3 as f32;
            }
            base += quarter;
        }
        assert_eq!(base, STAGE_TWIDDLE_COUNT);

        let mut half_cos = [0.0f32; COMPLEX_HALF];
        let mut half_sin = [0.0f32; COMPLEX_HALF];
        for bin in 0..COMPLEX_HALF {
            let phi = PI * (bin as f64) / (COMPLEX_LEN as f64);
            let (s, c) = phi.sin_cos();
            half_cos[bin] = c as f32;
            half_sin[bin] = s as f32;
        }

        Self {
            rev4_stage0,
            rev4_swaps,
            w1_cos,
            w1_sin,
            w2_cos,
            w2_sin,
            w3_cos,
            w3_sin,
            half_cos,
            half_sin,
        }
    }
}

/// Applies the 5-digit base-4 digit-reversal permutation in-place.
#[inline]
fn permute_base4_inplace(buf: &mut HalfSpectrum, tbl: &RealFftTables) {
    for &(lo, hi) in &tbl.rev4_swaps {
        let a = usize::from(lo);
        let b = usize::from(hi);
        buf.re.swap(a, b);
        buf.im.swap(a, b);
    }
}

/// Complex multiplication by unit phasor `e^{-i*theta}` (forward) or
/// `e^{+i*theta}` (inverse) given unsigned `(cos(theta), sin(theta))`.
#[inline]
fn rotate_phasor<const INVERSE: bool>(x_re: f32, x_im: f32, cos_t: f32, sin_t: f32) -> (f32, f32) {
    if INVERSE {
        (x_re * cos_t - x_im * sin_t, x_re * sin_t + x_im * cos_t)
    } else {
        (x_re * cos_t + x_im * sin_t, x_im * cos_t - x_re * sin_t)
    }
}

/// Borrowed per-stage `(cos, sin)` slices for `W_L^k`, `W_L^{2k}`, `W_L^{3k}`.
struct StageTwiddles<'a> {
    w1_c: &'a [f32],
    w1_s: &'a [f32],
    w2_c: &'a [f32],
    w2_s: &'a [f32],
    w3_c: &'a [f32],
    w3_s: &'a [f32],
}

/// Executes one radix-4 butterfly pass over four contiguous quarter-blocks of
/// length `quarter` (`q in {4, 16, 64, 256}`).
#[inline]
fn radix4_quarter_pass<const INVERSE: bool>(
    re_chunk: &mut [f32],
    im_chunk: &mut [f32],
    quarter: usize,
    tw: &StageTwiddles<'_>,
) {
    let (r01, r23) = re_chunk.split_at_mut(quarter * 2);
    let (r0, r1) = r01.split_at_mut(quarter);
    let (r2, r3) = r23.split_at_mut(quarter);

    let (i01, i23) = im_chunk.split_at_mut(quarter * 2);
    let (i0, i1) = i01.split_at_mut(quarter);
    let (i2, i3) = i23.split_at_mut(quarter);

    for idx in 0..quarter {
        let (t0r, t0i) = (r0[idx], i0[idx]);
        let (t1r, t1i) = rotate_phasor::<INVERSE>(r1[idx], i1[idx], tw.w1_c[idx], tw.w1_s[idx]);
        let (t2r, t2i) = rotate_phasor::<INVERSE>(r2[idx], i2[idx], tw.w2_c[idx], tw.w2_s[idx]);
        let (t3r, t3i) = rotate_phasor::<INVERSE>(r3[idx], i3[idx], tw.w3_c[idx], tw.w3_s[idx]);

        let (sum02_r, sum02_i) = (t0r + t2r, t0i + t2i);
        let (dif02_r, dif02_i) = (t0r - t2r, t0i - t2i);
        let (sum13_r, sum13_i) = (t1r + t3r, t1i + t3i);
        let (dif13_r, dif13_i) = (t1r - t3r, t1i - t3i);

        r0[idx] = sum02_r + sum13_r;
        i0[idx] = sum02_i + sum13_i;
        r2[idx] = sum02_r - sum13_r;
        i2[idx] = sum02_i - sum13_i;

        if INVERSE {
            // +i * (dif13_r + i * dif13_i) = -dif13_i + i * dif13_r
            r1[idx] = dif02_r - dif13_i;
            i1[idx] = dif02_i + dif13_r;
            r3[idx] = dif02_r + dif13_i;
            i3[idx] = dif02_i - dif13_r;
        } else {
            // -i * (dif13_r + i * dif13_i) = +dif13_i - i * dif13_r
            r1[idx] = dif02_r + dif13_i;
            i1[idx] = dif02_i - dif13_r;
            r3[idx] = dif02_r - dif13_i;
            i3[idx] = dif02_i + dif13_r;
        }
    }
}

/// Runs stage 0 (`quarter = 1`, all twiddles unity) of a 1024-point radix-4 DIT
/// complex transform on a base-4 digit-reversed buffer.
#[inline]
fn radix4_stage0<const INVERSE: bool>(buf: &mut HalfSpectrum) {
    for (re_grp, im_grp) in buf.re.chunks_exact_mut(4).zip(buf.im.chunks_exact_mut(4)) {
        let (a_r, a_i) = (re_grp[0], im_grp[0]);
        let (b_r, b_i) = (re_grp[1], im_grp[1]);
        let (c_r, c_i) = (re_grp[2], im_grp[2]);
        let (d_r, d_i) = (re_grp[3], im_grp[3]);

        let (sum_ac_r, sum_ac_i) = (a_r + c_r, a_i + c_i);
        let (dif_ac_r, dif_ac_i) = (a_r - c_r, a_i - c_i);
        let (sum_bd_r, sum_bd_i) = (b_r + d_r, b_i + d_i);
        let (dif_bd_r, dif_bd_i) = (b_r - d_r, b_i - d_i);

        re_grp[0] = sum_ac_r + sum_bd_r;
        im_grp[0] = sum_ac_i + sum_bd_i;
        re_grp[2] = sum_ac_r - sum_bd_r;
        im_grp[2] = sum_ac_i - sum_bd_i;

        if INVERSE {
            re_grp[1] = dif_ac_r - dif_bd_i;
            im_grp[1] = dif_ac_i + dif_bd_r;
            re_grp[3] = dif_ac_r + dif_bd_i;
            im_grp[3] = dif_ac_i - dif_bd_r;
        } else {
            re_grp[1] = dif_ac_r + dif_bd_i;
            im_grp[1] = dif_ac_i - dif_bd_r;
            re_grp[3] = dif_ac_r - dif_bd_i;
            im_grp[3] = dif_ac_i + dif_bd_r;
        }
    }
}

/// Executes stages `1..5` (`quarter = 4, 16, 64, 256`) of an in-place 1024-point
/// radix-4 DIT FFT.
#[inline]
fn radix4_upper_stages<const INVERSE: bool>(buf: &mut HalfSpectrum, tbl: &RealFftTables) {
    let mut base = 0usize;
    for stage in 1..RADIX4_STAGES {
        let quarter = 1usize << (2 * stage);
        let span = quarter * 4;
        let end = base + quarter;
        let tw = StageTwiddles {
            w1_c: &tbl.w1_cos[base..end],
            w1_s: &tbl.w1_sin[base..end],
            w2_c: &tbl.w2_cos[base..end],
            w2_s: &tbl.w2_sin[base..end],
            w3_c: &tbl.w3_cos[base..end],
            w3_s: &tbl.w3_sin[base..end],
        };

        for (re_span, im_span) in buf
            .re
            .chunks_exact_mut(span)
            .zip(buf.im.chunks_exact_mut(span))
        {
            radix4_quarter_pass::<INVERSE>(re_span, im_span, quarter, &tw);
        }
        base = end;
    }
}

/// In-place unnormalized 1024-point radix-4 DIT complex FFT (includes base-4
/// digit-reversal permutation).
fn complex_fft_1024<const INVERSE: bool>(buf: &mut HalfSpectrum, tbl: &RealFftTables) {
    permute_base4_inplace(buf, tbl);
    radix4_stage0::<INVERSE>(buf);
    radix4_upper_stages::<INVERSE>(buf, tbl);
}

/// Fuses even/odd real packing, zero-padding of samples `1024..2048`, 5-digit
/// base-4 reversal, and stage-0 radix-4 butterflies into a single 256-iteration
/// pass.
///
/// For `z[j] = x[2j] + i * x[2j + 1]`, the trailing half `z[512..1024]` is
/// identically zero, so each stage-0 butterfly `(a, b, 0, 0)` simplifies to:
/// `[a + b, a - i*b, a - b, a + i*b]`.
#[inline]
fn pack_zero_padded_stage0(
    samples: &[f32; super::BLOCK_SIZE],
    scratch: &mut HalfSpectrum,
    tbl: &RealFftTables,
) {
    for group in 0..STAGE0_GROUPS {
        let r = usize::from(tbl.rev4_stage0[group]);
        let a_re = samples[2 * r];
        let a_im = samples[2 * r + 1];
        let b_re = samples[2 * (r + STAGE0_GROUPS)];
        let b_im = samples[2 * (r + STAGE0_GROUPS) + 1];

        let out = group * 4;
        scratch.re[out] = a_re + b_re;
        scratch.im[out] = a_im + b_im;
        scratch.re[out + 1] = a_re + b_im;
        scratch.im[out + 1] = a_im - b_re;
        scratch.re[out + 2] = a_re - b_re;
        scratch.im[out + 2] = a_im - b_im;
        scratch.re[out + 3] = a_re - b_im;
        scratch.im[out + 3] = a_im + b_re;
    }
}

/// Separates the 1024-point complex DFT of `z[n] = x[2n] + i * x[2n + 1]` into
/// bins `0..1024` of the 2048-point real DFT (omitting Nyquist bin 1024).
fn unpack_real_spectrum(src: &HalfSpectrum, dst: &mut HalfSpectrum, tbl: &RealFftTables) {
    (dst.re[0], dst.im[0]) = (src.re[0] + src.im[0], 0.0);
    (dst.re[COMPLEX_HALF], dst.im[COMPLEX_HALF]) = (src.re[COMPLEX_HALF], -src.im[COMPLEX_HALF]);

    for bin in 1..COMPLEX_HALF {
        let mirror = COMPLEX_LEN - bin;
        let (lo_r, lo_i) = (src.re[bin], src.im[bin]);
        let (hi_r, hi_i) = (src.re[mirror], src.im[mirror]);

        // Even and odd half-length transforms recovered from conjugate symmetry.
        let even_r = 0.5 * (lo_r + hi_r);
        let even_i = 0.5 * (lo_i - hi_i);
        let odd_r = 0.5 * (lo_i + hi_i);
        let odd_i = 0.5 * (hi_r - lo_r);

        // Rotate odd transform by W_2048^bin = cos(phi) - i * sin(phi).
        let cos_phi = tbl.half_cos[bin];
        let sin_phi = tbl.half_sin[bin];
        let rot_r = cos_phi * odd_r + sin_phi * odd_i;
        let rot_i = cos_phi * odd_i - sin_phi * odd_r;

        dst.re[bin] = even_r + rot_r;
        dst.im[bin] = even_i + rot_i;
        dst.re[mirror] = even_r - rot_r;
        dst.im[mirror] = rot_i - even_i;
    }
}

/// Folds conjugate-symmetric bins `0..1024` (with Nyquist implicitly zero) into
/// a 1024-point complex spectrum `U[k]` whose unnormalized 1024-point inverse
/// DFT produces `y_unnorm[2n]` in `re[n]` and `y_unnorm[2n + 1]` in `im[n]`.
fn pack_conjugate_spectrum(buf: &mut HalfSpectrum, tbl: &RealFftTables) {
    let dc = buf.re[0];
    buf.re[0] = dc;
    buf.im[0] = dc;

    buf.re[COMPLEX_HALF] *= 2.0;
    buf.im[COMPLEX_HALF] *= -2.0;

    for bin in 1..COMPLEX_HALF {
        let mirror = COMPLEX_LEN - bin;
        let (lo_r, lo_i) = (buf.re[bin], buf.im[bin]);
        let (hi_r, hi_i) = (buf.re[mirror], buf.im[mirror]);

        let sum_r = lo_r + hi_r;
        let sum_i = lo_i - hi_i;
        let dif_r = lo_r - hi_r;
        let dif_i = lo_i + hi_i;

        // Multiply difference by i * e^{+i*phi} = -sin(phi) + i * cos(phi).
        let cos_phi = tbl.half_cos[bin];
        let sin_phi = tbl.half_sin[bin];
        let odd_term_r = -sin_phi * dif_r - cos_phi * dif_i;
        let odd_term_i = cos_phi * dif_r - sin_phi * dif_i;

        buf.re[bin] = sum_r + odd_term_r;
        buf.im[bin] = sum_i + odd_term_i;
        buf.re[mirror] = sum_r - odd_term_r;
        buf.im[mirror] = odd_term_i - sum_i;
    }
}

/// Computes the 2048-point real-to-complex forward DFT of `samples[0..1024]`
/// followed by 1024 implicit zeros, writing bins `0..1024` into `out_spectrum`.
pub(super) fn forward_real_zero_padded(
    samples: &[f32; super::BLOCK_SIZE],
    scratch: &mut HalfSpectrum,
    out_spectrum: &mut HalfSpectrum,
    tbl: &RealFftTables,
) {
    pack_zero_padded_stage0(samples, scratch, tbl);
    radix4_upper_stages::<false>(scratch, tbl);
    unpack_real_spectrum(scratch, out_spectrum, tbl);
}

/// Computes the unnormalized 2048-point complex-to-real inverse DFT in-place on
/// `spectrum` (bins `0..1024`, Nyquist implicitly zero). Upon return:
/// - `spectrum.re[j]` holds time sample `2 * j` (`0..1024`),
/// - `spectrum.im[j]` holds time sample `2 * j + 1` (`0..1024`),
/// and in particular indices `512..1024` carry the second half (`1024..2048`).
pub(super) fn inverse_real_inplace(spectrum: &mut HalfSpectrum, tbl: &RealFftTables) {
    pack_conjugate_spectrum(spectrum, tbl);
    complex_fft_1024::<true>(spectrum, tbl);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact double-precision DFT at a single bin `k` for a 2048-point real input.
    fn exact_real_dft_bin(signal: &[f32; super::super::BLOCK_SIZE], bin: usize) -> (f64, f64) {
        let mut sum_re = 0.0f64;
        let mut sum_im = 0.0f64;
        let omega = TAU * (bin as f64) / (TRANSFORM_LEN as f64);
        for (n, &sample) in signal.iter().enumerate() {
            let (s, c) = (omega * (n as f64)).sin_cos();
            let v = f64::from(sample);
            sum_re += v * c;
            sum_im -= v * s;
        }
        (sum_re, sum_im)
    }

    #[test]
    fn complex_radix4_roundtrip_and_parseval_energy() {
        let tbl = tables();
        let src_re: [f32; COMPLEX_LEN] =
            std::array::from_fn(|i| ((i as f32) * 0.173 + 0.4).sin() * 0.75);
        let src_im: [f32; COMPLEX_LEN] =
            std::array::from_fn(|i| ((i as f32) * 0.291 - 0.7).cos() * 0.5);

        let time_energy: f64 = src_re
            .iter()
            .zip(src_im.iter())
            .map(|(&r, &i)| f64::from(r) * f64::from(r) + f64::from(i) * f64::from(i))
            .sum();

        let mut work = Box::new(HalfSpectrum {
            re: src_re,
            im: src_im,
        });
        complex_fft_1024::<false>(&mut work, tbl);

        // Parseval's theorem: sum |X[k]|^2 == N * sum |x[n]|^2.
        let freq_energy: f64 = work
            .re
            .iter()
            .zip(work.im.iter())
            .map(|(&r, &i)| f64::from(r) * f64::from(r) + f64::from(i) * f64::from(i))
            .sum();
        let expected_freq_energy = time_energy * (COMPLEX_LEN as f64);
        let rel_energy_err = (freq_energy - expected_freq_energy).abs() / expected_freq_energy;
        assert!(
            rel_energy_err < 1e-5,
            "Parseval mismatch: freq={freq_energy}, expected={expected_freq_energy}"
        );

        complex_fft_1024::<true>(&mut work, tbl);
        let scale = 1.0 / (COMPLEX_LEN as f32);
        for idx in 0..COMPLEX_LEN {
            let dr = (work.re[idx] * scale - src_re[idx]).abs();
            let di = (work.im[idx] * scale - src_im[idx]).abs();
            assert!(
                dr < 1e-4 && di < 1e-4,
                "complex roundtrip error at {idx}: dr={dr}, di={di}"
            );
        }

        // The signal pair the pre-rewrite test used, through the same round trip.
        let wave_re: [f32; COMPLEX_LEN] = std::array::from_fn(|i| ((i * 17) as f32 * 0.031).sin());
        let wave_im: [f32; COMPLEX_LEN] =
            std::array::from_fn(|i| 0.5 * ((i * 11) as f32 * 0.019).cos());
        let mut trip = Box::new(HalfSpectrum {
            re: wave_re,
            im: wave_im,
        });
        complex_fft_1024::<false>(&mut trip, tbl);
        complex_fft_1024::<true>(&mut trip, tbl);
        for idx in 0..COMPLEX_LEN {
            let dr = (trip.re[idx] * scale - wave_re[idx]).abs();
            let di = (trip.im[idx] * scale - wave_im[idx]).abs();
            assert!(
                dr < 1e-4 && di < 1e-4,
                "second round trip off at {idx}: {dr}, {di}"
            );
        }
    }

    #[test]
    fn fused_zero_padded_stage0_matches_full_complex_fft() {
        let tbl = tables();
        let mixed: [f32; super::super::BLOCK_SIZE] =
            std::array::from_fn(|i| ((i as f32) * 0.041).cos() - 0.35 * ((i as f32) * 0.19).sin());
        let slow_sine: [f32; super::super::BLOCK_SIZE] =
            std::array::from_fn(|i| (0.013 * (i * 23) as f32).sin());

        for block in [mixed, slow_sine] {
            let mut fused = Box::new(HalfSpectrum::SILENT);
            pack_zero_padded_stage0(&block, &mut fused, tbl);
            radix4_upper_stages::<false>(&mut fused, tbl);

            let mut baseline = Box::new(HalfSpectrum::SILENT);
            for pair in 0..COMPLEX_HALF {
                baseline.re[pair] = block[2 * pair];
                baseline.im[pair] = block[2 * pair + 1];
            }
            complex_fft_1024::<false>(&mut baseline, tbl);

            // The fused first stage does the same arithmetic in the same order, so
            // the two spectra are exactly equal, not just within a tolerance.
            assert!(
                fused.re == baseline.re,
                "real parts differ after the fused stage 0"
            );
            assert!(
                fused.im == baseline.im,
                "imaginary parts differ after the fused stage 0"
            );
        }
    }

    #[test]
    fn forward_real_matches_exact_dft_and_impulse_response() {
        let tbl = tables();

        // Unit impulse at n = 0 must produce flat 1 + 0i across all bins.
        let impulse: [f32; super::super::BLOCK_SIZE] =
            std::array::from_fn(|i| if i == 0 { 1.0 } else { 0.0 });
        let mut scratch = Box::new(HalfSpectrum::SILENT);
        let mut spec = Box::new(HalfSpectrum::SILENT);
        forward_real_zero_padded(&impulse, &mut scratch, &mut spec, tbl);
        for bin in 0..SPECTRUM_BINS {
            assert!(
                (spec.re[bin] - 1.0).abs() < 1e-6 && spec.im[bin].abs() < 1e-6,
                "impulse bin {bin}: ({}, {})",
                spec.re[bin],
                spec.im[bin]
            );
        }

        // General real signal checked against direct double-precision DFT at probe bins.
        let signal: [f32; super::super::BLOCK_SIZE] = std::array::from_fn(|i| {
            let t = i as f32;
            0.4 + 0.6 * (t * 0.053).sin() - 0.3 * (t * 0.417).cos()
        });
        forward_real_zero_padded(&signal, &mut scratch, &mut spec, tbl);
        for &bin in &[0usize, 1, 2, 7, 63, 256, 511, 512, 513, 777, 1023] {
            let (exp_re, exp_im) = exact_real_dft_bin(&signal, bin);
            let err_re = (f64::from(spec.re[bin]) - exp_re).abs();
            let err_im = (f64::from(spec.im[bin]) - exp_im).abs();
            assert!(
                err_re < 1e-3 && err_im < 1e-3,
                "real DFT mismatch at bin {bin}: got ({}, {}), expected ({exp_re}, {exp_im})",
                spec.re[bin],
                spec.im[bin]
            );
        }
    }

    #[test]
    fn real_forward_then_inverse_reconstructs_zero_nyquist_block() {
        let tbl = tables();
        // Construct a block with zero alternating sum (zero Nyquist energy) so
        // discarding bin 1024 causes zero reconstruction loss.
        let mut block: [f32; super::super::BLOCK_SIZE] = std::array::from_fn(|i| {
            ((i as f32) * 0.037).sin() * 0.8 + ((i as f32) * 0.11).cos() * 0.3
        });
        let alt_sum: f32 = block
            .iter()
            .enumerate()
            .map(|(i, &x)| if i.is_multiple_of(2) { x } else { -x })
            .sum();
        let correction = alt_sum / (super::super::BLOCK_SIZE as f32);
        for (i, sample) in block.iter_mut().enumerate() {
            *sample -= if i.is_multiple_of(2) {
                correction
            } else {
                -correction
            };
        }

        let mut scratch = Box::new(HalfSpectrum::SILENT);
        let mut spec = Box::new(HalfSpectrum::SILENT);
        forward_real_zero_padded(&block, &mut scratch, &mut spec, tbl);
        inverse_real_inplace(&mut spec, tbl);

        let inv_n = 1.0 / (TRANSFORM_LEN as f32);
        for pair in 0..COMPLEX_HALF {
            let got_even = spec.re[pair] * inv_n;
            let got_odd = spec.im[pair] * inv_n;
            assert!(
                (got_even - block[2 * pair]).abs() < 1e-4,
                "even sample {} mismatch: {got_even} vs {}",
                2 * pair,
                block[2 * pair]
            );
            assert!(
                (got_odd - block[2 * pair + 1]).abs() < 1e-4,
                "odd sample {} mismatch: {got_odd} vs {}",
                2 * pair + 1,
                block[2 * pair + 1]
            );
            // Trailing padded half (samples 1024..2048) must vanish.
            let pad_even = spec.re[COMPLEX_HALF + pair] * inv_n;
            let pad_odd = spec.im[COMPLEX_HALF + pair] * inv_n;
            assert!(
                pad_even.abs() < 1e-4 && pad_odd.abs() < 1e-4,
                "padded tail non-zero at pair {pair}: ({pad_even}, {pad_odd})"
            );
        }
    }
}
