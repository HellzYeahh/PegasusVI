//! Precomputed Stockham radix-4/radix-2 inverse MDCT, dequantization lookup,
//! and sine-window overlap-add synthesis.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::SIZE_TIERS;
use super::huffman::floor_log2;

enum StockhamStage {
    Radix4 {
        sub_len: usize,
        next_stride: usize,
        tw_offset: usize,
    },
    Radix2 {
        sub_len: usize,
        tw_offset: usize,
    },
}

/// Precomputed complex rotations and Stockham FFT stage twiddles for half-
/// length inverse MDCT of size `n` (zero bit-reversal).
pub(super) struct ImdctPlan {
    pub(super) size: usize,
    pub(super) pre_rot: Vec<(f64, f64)>,
    pub(super) post_rot: Vec<(f64, f64)>,
    stages: Vec<StockhamStage>,
    pub(super) stage_twiddles: Vec<(f64, f64)>,
}

impl ImdctPlan {
    pub(super) fn build(size: usize) -> Self {
        debug_assert!(size >= 2 && size.is_power_of_two());
        let half = size >> 1;

        let mut pre_rot = Vec::with_capacity(half);
        let mut post_rot = Vec::with_capacity(half);
        let inv_n = -PI / (size as f64);
        let inv_4n = -PI / ((4 * size) as f64);
        for idx in 0..half {
            let (ps, pc) = (inv_n * (idx as f64)).sin_cos();
            pre_rot.push((pc, ps));
            let (qs, qc) = (inv_4n * ((4 * idx + 1) as f64)).sin_cos();
            post_rot.push((qc, qs));
        }

        let mut stages = Vec::new();
        let mut stage_twiddles = Vec::new();
        let mut sub_len = 1usize;
        let mut stride = half;

        while stride >= 4 {
            let next_stride = stride >> 2;
            let tw_offset = stage_twiddles.len();
            if sub_len > 1 {
                let base_angle = -2.0 * PI / ((4 * sub_len) as f64);
                for j in 0..sub_len {
                    let a1 = base_angle * (j as f64);
                    let (s1, c1) = a1.sin_cos();
                    let (s2, c2) = (2.0 * a1).sin_cos();
                    let (s3, c3) = (3.0 * a1).sin_cos();
                    stage_twiddles.extend_from_slice(&[(c1, s1), (c2, s2), (c3, s3)]);
                }
            }
            stages.push(StockhamStage::Radix4 {
                sub_len,
                next_stride,
                tw_offset,
            });
            sub_len <<= 2;
            stride = next_stride;
        }

        if stride == 2 {
            let tw_offset = stage_twiddles.len();
            let base_angle = -PI / (sub_len as f64);
            for j in 0..sub_len {
                let (s, c) = (base_angle * (j as f64)).sin_cos();
                stage_twiddles.push((c, s));
            }
            stages.push(StockhamStage::Radix2 { sub_len, tw_offset });
        }

        Self {
            size,
            pre_rot,
            post_rot,
            stages,
            stage_twiddles,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_into(
        &self,
        coeffs: &[f32],
        output: &mut [f32],
        scale: f32,
        a_re: &mut [f64],
        a_im: &mut [f64],
        b_re: &mut [f64],
        b_im: &mut [f64],
    ) {
        let n = self.size;
        let m = n >> 1;
        let in_slice = &coeffs[..n];
        let out_slice = &mut output[..n];

        for k in 0..m {
            let even = f64::from(in_slice[2 * k]);
            let odd = f64::from(in_slice[n - 1 - 2 * k]);
            let (cr, ci) = self.pre_rot[k];
            a_re[k] = even * cr - odd * ci;
            a_im[k] = even * ci + odd * cr;
        }

        let mut src_is_a = true;
        for stage in &self.stages {
            let (sr, si, dr, di): (&[f64], &[f64], &mut [f64], &mut [f64]) = if src_is_a {
                (&a_re[..m], &a_im[..m], &mut b_re[..m], &mut b_im[..m])
            } else {
                (&b_re[..m], &b_im[..m], &mut a_re[..m], &mut a_im[..m])
            };
            match *stage {
                StockhamStage::Radix4 {
                    sub_len,
                    next_stride,
                    tw_offset,
                } => {
                    let old_stride = next_stride << 2;
                    if sub_len == 1 {
                        for k in 0..next_stride {
                            let x0r = sr[k];
                            let x0i = si[k];
                            let x1r = sr[k + next_stride];
                            let x1i = si[k + next_stride];
                            let x2r = sr[k + 2 * next_stride];
                            let x2i = si[k + 2 * next_stride];
                            let x3r = sr[k + 3 * next_stride];
                            let x3i = si[k + 3 * next_stride];

                            let p0r = x0r + x2r;
                            let p0i = x0i + x2i;
                            let p1r = x0r - x2r;
                            let p1i = x0i - x2i;
                            let q0r = x1r + x3r;
                            let q0i = x1i + x3i;
                            let q1r = x1r - x3r;
                            let q1i = x1i - x3i;

                            dr[k] = p0r + q0r;
                            di[k] = p0i + q0i;
                            dr[next_stride + k] = p1r + q1i;
                            di[next_stride + k] = p1i - q1r;
                            dr[2 * next_stride + k] = p0r - q0r;
                            di[2 * next_stride + k] = p0i - q0i;
                            dr[3 * next_stride + k] = p1r - q1i;
                            di[3 * next_stride + k] = p1i + q1r;
                        }
                    } else {
                        for j in 0..sub_len {
                            let ti = tw_offset + j * 3;
                            let (w1r, w1i) = self.stage_twiddles[ti];
                            let (w2r, w2i) = self.stage_twiddles[ti + 1];
                            let (w3r, w3i) = self.stage_twiddles[ti + 2];
                            let src_base = j * old_stride;
                            let dst0 = j * next_stride;
                            let dst1 = (j + sub_len) * next_stride;
                            let dst2 = (j + 2 * sub_len) * next_stride;
                            let dst3 = (j + 3 * sub_len) * next_stride;

                            for k in 0..next_stride {
                                let i0 = src_base + k;
                                let i1 = i0 + next_stride;
                                let i2 = i1 + next_stride;
                                let i3 = i2 + next_stride;

                                let a0r = sr[i0];
                                let a0i = si[i0];
                                let a1r = sr[i1] * w1r - si[i1] * w1i;
                                let a1i = sr[i1] * w1i + si[i1] * w1r;
                                let a2r = sr[i2] * w2r - si[i2] * w2i;
                                let a2i = sr[i2] * w2i + si[i2] * w2r;
                                let a3r = sr[i3] * w3r - si[i3] * w3i;
                                let a3i = sr[i3] * w3i + si[i3] * w3r;

                                let p0r = a0r + a2r;
                                let p0i = a0i + a2i;
                                let p1r = a0r - a2r;
                                let p1i = a0i - a2i;
                                let q0r = a1r + a3r;
                                let q0i = a1i + a3i;
                                let q1r = a1r - a3r;
                                let q1i = a1i - a3i;

                                dr[dst0 + k] = p0r + q0r;
                                di[dst0 + k] = p0i + q0i;
                                dr[dst1 + k] = p1r + q1i;
                                di[dst1 + k] = p1i - q1r;
                                dr[dst2 + k] = p0r - q0r;
                                di[dst2 + k] = p0i - q0i;
                                dr[dst3 + k] = p1r - q1i;
                                di[dst3 + k] = p1i + q1r;
                            }
                        }
                    }
                }
                StockhamStage::Radix2 { sub_len, tw_offset } => {
                    for j in 0..sub_len {
                        let (wr, wi) = self.stage_twiddles[tw_offset + j];
                        let s0 = 2 * j;
                        let s1 = s0 + 1;
                        let er = sr[s0];
                        let ei = si[s0];
                        let tr = sr[s1] * wr - si[s1] * wi;
                        let ti = sr[s1] * wi + si[s1] * wr;
                        dr[j] = er + tr;
                        di[j] = ei + ti;
                        dr[j + sub_len] = er - tr;
                        di[j + sub_len] = ei - ti;
                    }
                }
            }
            src_is_a = !src_is_a;
        }

        let (final_re, final_im): (&[f64], &[f64]) = if src_is_a {
            (&a_re[..m], &a_im[..m])
        } else {
            (&b_re[..m], &b_im[..m])
        };
        for k in 0..m {
            let xr = final_re[k];
            let xi = final_im[k];
            let (pr, pi) = self.post_rot[k];
            let rot_r = xr * pr - xi * pi;
            let rot_i = xr * pi + xi * pr;
            out_slice[n - 1 - 2 * k] = (rot_r as f32) * scale;
            out_slice[2 * k] = -(rot_i as f32) * scale;
        }
    }
}

pub(super) fn cached_imdct_plans() -> &'static [ImdctPlan; SIZE_TIERS] {
    static PLANS: OnceLock<[ImdctPlan; SIZE_TIERS]> = OnceLock::new();
    PLANS.get_or_init(|| {
        [
            ImdctPlan::build(128),
            ImdctPlan::build(256),
            ImdctPlan::build(512),
        ]
    })
}

/// Negated half-length inverse MDCT mapping `n` coefficients to the middle `n`
/// samples of the `2n`-sample transform, scaled by `scale`.
pub(super) fn imdct_half(input: &[f32], output: &mut [f32], scale: f32) {
    let n = input.len();
    if n < 2 {
        return;
    }
    let m = n >> 1;
    let fallback;
    let plan = match cached_imdct_plans().get(floor_log2(n).wrapping_sub(7) as usize) {
        Some(p) if p.size == n => p,
        _ => {
            fallback = ImdctPlan::build(n);
            &fallback
        }
    };

    if m <= 256 {
        let mut a_re = [0.0f64; 256];
        let mut a_im = [0.0f64; 256];
        let mut b_re = [0.0f64; 256];
        let mut b_im = [0.0f64; 256];
        plan.execute_into(
            input,
            output,
            scale,
            &mut a_re[..m],
            &mut a_im[..m],
            &mut b_re[..m],
            &mut b_im[..m],
        );
    } else {
        run_imdct_heap(plan, input, output, scale, m);
    }
}

/// Cold heap-allocated IMDCT path for non-XMA transform sizes (`n > 512`).
#[cold]
#[inline(never)]
fn run_imdct_heap(plan: &ImdctPlan, input: &[f32], output: &mut [f32], scale: f32, half: usize) {
    let mut a_re = vec![0.0f64; half];
    let mut a_im = vec![0.0f64; half];
    let mut b_re = vec![0.0f64; half];
    let mut b_im = vec![0.0f64; half];
    plan.execute_into(
        input, output, scale, &mut a_re, &mut a_im, &mut b_re, &mut b_im,
    );
}

const DEQUANT_EXP_MIN: i32 = -64;
const DEQUANT_TABLE_LEN: usize = 320;

pub(super) fn dequant_gain(exp: i32) -> f32 {
    static TABLE: OnceLock<[f32; DEQUANT_TABLE_LEN]> = OnceLock::new();
    let tbl = TABLE.get_or_init(|| {
        std::array::from_fn(|idx| 10.0f32.powf((idx as i32 + DEQUANT_EXP_MIN) as f32 / 20.0))
    });
    match usize::try_from(exp - DEQUANT_EXP_MIN) {
        Ok(i) if i < DEQUANT_TABLE_LEN => tbl[i],
        _ => 10.0f32.powf(exp as f32 / 20.0),
    }
}

pub(super) fn build_sine_half_window(len: usize) -> Vec<f32> {
    let scale = PI / ((2 * len) as f64);
    (0..len)
        .map(|i| (((i as f64) + 0.5) * scale).sin() as f32)
        .collect()
}

pub(super) fn sine_windows() -> &'static [Vec<f32>; SIZE_TIERS] {
    static WINS: OnceLock<[Vec<f32>; SIZE_TIERS]> = OnceLock::new();
    WINS.get_or_init(|| {
        [
            build_sine_half_window(128),
            build_sine_half_window(256),
            build_sine_half_window(512),
        ]
    })
}

/// Applies in-place sine-window overlap-add between the previous block's tail
/// (first half of `segment`) and the current block's head (second half).
pub(super) fn fold_sine_overlap(segment: &mut [f32], win: &[f32]) {
    let half = segment.len() >> 1;
    let total = half << 1;
    for i in 0..half {
        let j = total - 1 - i;
        let prev = segment[i];
        let curr = segment[j];
        let w_lo = win[i];
        let w_hi = win[j];
        segment[i] = prev * w_hi - curr * w_lo;
        segment[j] = prev * w_lo + curr * w_hi;
    }
}

#[inline]
pub(super) fn f32_to_pcm16(sample: f32) -> i16 {
    (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}
