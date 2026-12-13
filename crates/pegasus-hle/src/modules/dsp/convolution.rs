//! Clean-room partitioned frequency-domain overlap-save convolution reverb for
//! mono 1024-sample `chad.dll` audio DSP streams.
//!
//! Each block transforms 1024 real input samples (zero-padded to 2048) via the
//! radix-4 real FFT engine in [`super::fft`], stores the resulting 1024-bin
//! spectrum in a circular frequency-domain delay line (FDL), performs complex
//! multiply-accumulate across all IR partitions using the best runtime-probed
//! ISA backend (Zen 4/5 AVX-512F+FMA, AVX2+FMA, or portable scalar), and
//! synthesizes the valid second half (`1024..2048`) with linear per-sample gain
//! interpolation.

use super::fft;
use super::fft::{HalfSpectrum, SPECTRUM_BINS, TRANSFORM_LEN};
use super::{BLOCK_SIZE, StreamDesc};

/// Bit pattern placed in float 0 of a trailing sentinel partition by the title.
const TRAILING_IR_MARKER: u32 = 0xFFFF_ACE1;

/// Returns the circular delay-line slot `lag` blocks behind `cursor`.
#[inline]
fn fdl_index(cursor: usize, count: usize, lag: usize) -> usize {
    debug_assert!(cursor < count && lag < count);
    match cursor.checked_sub(lag) {
        Some(idx) => idx,
        None => cursor + count - lag,
    }
}

/// Advances the circular delay-line cursor by one partition with wrap-around.
#[inline]
fn advance_cursor(cursor: usize, count: usize) -> usize {
    debug_assert!(cursor < count);
    let next = cursor + 1;
    if next == count { 0 } else { next }
}

/// Runtime-selected complex multiply-accumulate backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MacBackend {
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    Avx512,
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    Avx2,
    PortableScalar,
}

impl MacBackend {
    fn probe() -> Self {
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
                return Self::Avx512;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Self::Avx2;
            }
        }
        Self::PortableScalar
    }
}

/// Register-tiled Zen 4/5 AVX-512F + FMA complex multiply-accumulate across all
/// `n` frequency-domain partitions (`SPECTRUM_BINS == 1024`, 16 complex bins
/// per ZMM tile). Holds `acc_re` and `acc_im` live in ZMM registers across all
/// partitions, avoiding `2 * (n - 1)` redundant output buffer reloads/stores.
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx512f,fma")]
unsafe fn accumulate_partitions_avx512(
    ring: &[HalfSpectrum],
    ir_partitions: &[HalfSpectrum],
    ring_pos: usize,
    out: &mut HalfSpectrum,
) {
    use std::arch::x86_64::*;

    let n = ir_partitions.len();
    debug_assert!(n > 0 && ring.len() == n && ring_pos < n);
    let x0_re = ring[ring_pos].re.as_ptr();
    let x0_im = ring[ring_pos].im.as_ptr();
    let h0_re = ir_partitions[0].re.as_ptr();
    let h0_im = ir_partitions[0].im.as_ptr();
    let out_re = out.re.as_mut_ptr();
    let out_im = out.im.as_mut_ptr();

    let mut b = 0usize;
    while b < SPECTRUM_BINS {
        // SAFETY: `SPECTRUM_BINS == 1024` is a multiple of 16; `b + 16 <= SPECTRUM_BINS`.
        let (mut acc_re, mut acc_im) = unsafe {
            let xr = _mm512_loadu_ps(x0_re.add(b));
            let xi = _mm512_loadu_ps(x0_im.add(b));
            let hr = _mm512_loadu_ps(h0_re.add(b));
            let hi = _mm512_loadu_ps(h0_im.add(b));
            (
                _mm512_fnmadd_ps(xi, hi, _mm512_mul_ps(xr, hr)),
                _mm512_fmadd_ps(xi, hr, _mm512_mul_ps(xr, hi)),
            )
        };
        for lag in 1..n {
            let slot = fdl_index(ring_pos, n, lag);
            // SAFETY: `slot < n`, `lag < n`, `b + 16 <= SPECTRUM_BINS`.
            unsafe {
                let xr = _mm512_loadu_ps(ring.get_unchecked(slot).re.as_ptr().add(b));
                let xi = _mm512_loadu_ps(ring.get_unchecked(slot).im.as_ptr().add(b));
                let hr = _mm512_loadu_ps(ir_partitions.get_unchecked(lag).re.as_ptr().add(b));
                let hi = _mm512_loadu_ps(ir_partitions.get_unchecked(lag).im.as_ptr().add(b));
                acc_re = _mm512_fnmadd_ps(xi, hi, _mm512_fmadd_ps(xr, hr, acc_re));
                acc_im = _mm512_fmadd_ps(xi, hr, _mm512_fmadd_ps(xr, hi, acc_im));
            }
        }
        // SAFETY: `b + 16 <= SPECTRUM_BINS`.
        unsafe {
            _mm512_storeu_ps(out_re.add(b), acc_re);
            _mm512_storeu_ps(out_im.add(b), acc_im);
        }
        b += 16;
    }
}

/// Register-tiled AVX2 + FMA complex multiply-accumulate across all `n`
/// frequency-domain partitions (8 complex bins per YMM tile) for non-AVX-512
/// x86_64 CPUs (Zen 1–3, Intel Core, Steam Deck).
#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_partitions_avx2(
    ring: &[HalfSpectrum],
    ir_partitions: &[HalfSpectrum],
    ring_pos: usize,
    out: &mut HalfSpectrum,
) {
    use std::arch::x86_64::*;

    let n = ir_partitions.len();
    debug_assert!(n > 0 && ring.len() == n && ring_pos < n);
    let x0_re = ring[ring_pos].re.as_ptr();
    let x0_im = ring[ring_pos].im.as_ptr();
    let h0_re = ir_partitions[0].re.as_ptr();
    let h0_im = ir_partitions[0].im.as_ptr();
    let out_re = out.re.as_mut_ptr();
    let out_im = out.im.as_mut_ptr();

    let mut bin = 0usize;
    while bin < SPECTRUM_BINS {
        // SAFETY: `SPECTRUM_BINS == 1024` is a multiple of 8; `bin + 8 <= SPECTRUM_BINS`.
        let (mut sum_re, mut sum_im) = unsafe {
            let xr = _mm256_loadu_ps(x0_re.add(bin));
            let xi = _mm256_loadu_ps(x0_im.add(bin));
            let hr = _mm256_loadu_ps(h0_re.add(bin));
            let hi = _mm256_loadu_ps(h0_im.add(bin));
            (
                _mm256_fnmadd_ps(xi, hi, _mm256_mul_ps(xr, hr)),
                _mm256_fmadd_ps(xi, hr, _mm256_mul_ps(xr, hi)),
            )
        };
        for lag in 1..n {
            let slot = fdl_index(ring_pos, n, lag);
            // SAFETY: `slot < n`, `lag < n`, `bin + 8 <= SPECTRUM_BINS`.
            unsafe {
                let xr = _mm256_loadu_ps(ring.get_unchecked(slot).re.as_ptr().add(bin));
                let xi = _mm256_loadu_ps(ring.get_unchecked(slot).im.as_ptr().add(bin));
                let hr = _mm256_loadu_ps(ir_partitions.get_unchecked(lag).re.as_ptr().add(bin));
                let hi = _mm256_loadu_ps(ir_partitions.get_unchecked(lag).im.as_ptr().add(bin));
                sum_re = _mm256_fnmadd_ps(xi, hi, _mm256_fmadd_ps(xr, hr, sum_re));
                sum_im = _mm256_fmadd_ps(xi, hr, _mm256_fmadd_ps(xr, hi, sum_im));
            }
        }
        // SAFETY: `bin + 8 <= SPECTRUM_BINS`.
        unsafe {
            _mm256_storeu_ps(out_re.add(bin), sum_re);
            _mm256_storeu_ps(out_im.add(bin), sum_im);
        }
        bin += 8;
    }
}

/// Portable scalar fallback for complex partition accumulation (used on CPUs
/// without AVX-512F/AVX2+FMA and on non-x86_64 architectures).
fn accumulate_partitions_scalar(
    ring: &[HalfSpectrum],
    ir_partitions: &[HalfSpectrum],
    ring_pos: usize,
    out: &mut HalfSpectrum,
) {
    let n = ir_partitions.len();
    debug_assert!(n > 0 && ring.len() == n && ring_pos < n);
    let x0 = &ring[ring_pos];
    let h0 = &ir_partitions[0];
    for bin in 0..SPECTRUM_BINS {
        out.re[bin] = x0.re[bin] * h0.re[bin] - x0.im[bin] * h0.im[bin];
        out.im[bin] = x0.re[bin] * h0.im[bin] + x0.im[bin] * h0.re[bin];
    }
    for lag in 1..n {
        let x_part = &ring[fdl_index(ring_pos, n, lag)];
        let h_part = &ir_partitions[lag];
        for bin in 0..SPECTRUM_BINS {
            out.re[bin] += x_part.re[bin] * h_part.re[bin] - x_part.im[bin] * h_part.im[bin];
            out.im[bin] += x_part.re[bin] * h_part.im[bin] + x_part.im[bin] * h_part.re[bin];
        }
    }
}

/// Uniformly partitioned frequency-domain convolver for one mono 1024-sample
/// `chad.dll` reverb stream.
pub(super) struct PartitionedReverb {
    ir_spectra: Vec<HalfSpectrum>,
    fdl: Vec<HalfSpectrum>,
    ring_pos: usize,
    scratch: Box<HalfSpectrum>,
    backend: MacBackend,
}

impl PartitionedReverb {
    /// Parses the title's pre-transformed interleaved frequency-domain IR
    /// partitions from `desc`, stripping any trailing `0xFFFF_ACE1` sentinel
    /// partition. Returns `None` for unsupported stream shapes or empty IRs.
    pub(super) fn try_from_desc(desc: &StreamDesc) -> Option<Self> {
        let kind = desc.kind;
        let frames = desc.frames;
        let channels = desc.channels;
        let ir_floats = desc.ir_floats;
        let ir_ptr = desc.ir;

        if kind != super::CONVOLUTION
            || channels != 1
            || frames != BLOCK_SIZE as u32
            || ir_ptr.is_null()
        {
            return None;
        }
        let mut partition_count = (ir_floats as usize) / TRANSFORM_LEN;
        if partition_count == 0 {
            return None;
        }

        // Helper reading one float from the title's IR buffer without UB even
        // if a caller supplies an unaligned address.
        let read_ir_f32 = |index: usize| -> f32 {
            // SAFETY: `index < partition_count * TRANSFORM_LEN <= ir_floats`,
            // within the IR buffer described by `StreamDesc`.
            unsafe { ir_ptr.add(index).read_unaligned() }
        };

        let last_start = (partition_count - 1) * TRANSFORM_LEN;
        if read_ir_f32(last_start).to_bits() == TRAILING_IR_MARKER {
            partition_count -= 1;
        }
        if partition_count == 0 {
            return None;
        }

        let mut ir_spectra = Vec::with_capacity(partition_count);
        for part_idx in 0..partition_count {
            let base = part_idx * TRANSFORM_LEN;
            let mut spec = HalfSpectrum::SILENT;
            for bin in 0..SPECTRUM_BINS {
                spec.re[bin] = read_ir_f32(base + 2 * bin);
                spec.im[bin] = read_ir_f32(base + 2 * bin + 1);
            }
            ir_spectra.push(spec);
        }

        Some(Self {
            ir_spectra,
            fdl: vec![HalfSpectrum::SILENT; partition_count],
            ring_pos: 0,
            scratch: Box::new(HalfSpectrum::SILENT),
            backend: MacBackend::probe(),
        })
    }

    /// Stage 1 of block processing: transforms `input` into the FDL and
    /// accumulates all IR partitions into `self.scratch`. Kept separate from
    /// [`Self::synthesize_output`] so in-place DSP commands (`input == output`)
    /// never create overlapping `&` and `&mut` slices simultaneously.
    pub(super) fn ingest_and_convolve(&mut self, input: &[f32; BLOCK_SIZE]) {
        let tbl = fft::tables();
        let cur = self.ring_pos;
        fft::forward_real_zero_padded(input, &mut self.scratch, &mut self.fdl[cur], tbl);

        match self.backend {
            #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
            MacBackend::Avx512 => {
                // SAFETY: `MacBackend::probe` verified runtime AVX-512F + FMA support.
                unsafe {
                    accumulate_partitions_avx512(
                        &self.fdl,
                        &self.ir_spectra,
                        cur,
                        &mut self.scratch,
                    );
                }
            }
            #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
            MacBackend::Avx2 => {
                // SAFETY: `MacBackend::probe` verified runtime AVX2 + FMA support.
                unsafe {
                    accumulate_partitions_avx2(&self.fdl, &self.ir_spectra, cur, &mut self.scratch);
                }
            }
            MacBackend::PortableScalar => {
                accumulate_partitions_scalar(&self.fdl, &self.ir_spectra, cur, &mut self.scratch);
            }
        }
        self.ring_pos = advance_cursor(cur, self.ir_spectra.len());
    }

    /// Stage 2 of block processing: runs the inverse complex-to-real transform
    /// on `self.scratch` and writes the valid second half (`1024..2048`) to
    /// `output` with linear per-sample gain ramping from `gains[0]` to `gains[1]`.
    pub(super) fn synthesize_output(&mut self, output: &mut [f32; BLOCK_SIZE], gains: [f32; 2]) {
        let tbl = fft::tables();
        fft::inverse_real_inplace(&mut self.scratch, tbl);

        let g_start = gains[0];
        let g_delta = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        for pair in 0..fft::COMPLEX_HALF {
            let even_idx = pair * 2;
            let odd_idx = even_idx + 1;
            let scale_even = fft::CONSOLE_IFFT_GAIN * (g_start + g_delta * (even_idx as f32));
            let scale_odd = fft::CONSOLE_IFFT_GAIN * (g_start + g_delta * (odd_idx as f32));
            output[even_idx] = self.scratch.re[fft::COMPLEX_HALF + pair] * scale_even;
            output[odd_idx] = self.scratch.im[fft::COMPLEX_HALF + pair] * scale_odd;
        }
    }

    /// Convenience helper processing disjoint `input` and `output` blocks.
    #[cfg(test)]
    pub(super) fn process_block(
        &mut self,
        input: &[f32; BLOCK_SIZE],
        output: &mut [f32; BLOCK_SIZE],
        gains: [f32; 2],
    ) {
        self.ingest_and_convolve(input);
        self.synthesize_output(output, gains);
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;
    use crate::modules::dsp::{CONVOLUTION, make_stream_desc};

    /// Deterministic SplitMix64 PRNG producing values in `[-1.0, 1.0)`.
    struct SplitMix(u64);

    impl SplitMix {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_sample(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as f32;
            bits * (2.0 / 16_777_216.0) - 1.0
        }
    }

    fn synthesize_random_ir(partitions: usize, seed: u64) -> Vec<f32> {
        let mut prng = SplitMix(seed);
        let gain = 1.0 / (partitions as f32).sqrt();
        let mut data: Vec<f32> = (0..partitions * TRANSFORM_LEN)
            .map(|_| prng.next_sample() * gain)
            .collect();
        let sentinel_idx = (partitions - 1) * TRANSFORM_LEN;
        if data[sentinel_idx].to_bits() == TRAILING_IR_MARKER {
            data[sentinel_idx] = 0.0;
        }
        data
    }

    /// Clean-room double-precision 2048-point radix-2 complex FFT oracle used
    /// strictly in tests to verify numerical accuracy independently of the
    /// production radix-4 real FFT and SIMD kernels.
    fn oracle_fft_2048_f64(
        re: &mut [f64; TRANSFORM_LEN],
        im: &mut [f64; TRANSFORM_LEN],
        inv: bool,
    ) {
        let log2 = TRANSFORM_LEN.trailing_zeros();
        for idx in 0..TRANSFORM_LEN {
            let rev = idx.reverse_bits() >> (usize::BITS - log2);
            if idx < rev {
                re.swap(idx, rev);
                im.swap(idx, rev);
            }
        }
        let dir = if inv { 1.0 } else { -1.0 };
        let mut half = 1usize;
        while half < TRANSFORM_LEN {
            let span = half * 2;
            let step_angle = dir * TAU / (span as f64);
            let (ws, wc) = step_angle.sin_cos();
            for group in (0..TRANSFORM_LEN).step_by(span) {
                let (mut wr, mut wi) = (1.0f64, 0.0f64);
                for offset in 0..half {
                    let lo = group + offset;
                    let hi = lo + half;
                    let tr = re[hi] * wr - im[hi] * wi;
                    let ti = re[hi] * wi + im[hi] * wr;
                    re[hi] = re[lo] - tr;
                    im[hi] = im[lo] - ti;
                    re[lo] += tr;
                    im[lo] += ti;
                    let next_wr = wr * wc - wi * ws;
                    wi = wr * ws + wi * wc;
                    wr = next_wr;
                }
            }
            half = span;
        }
    }

    /// Double-precision partitioned convolution oracle.
    struct OracleConvolver {
        ir_parts: Vec<([f64; SPECTRUM_BINS], [f64; SPECTRUM_BINS])>,
        history: Vec<([f64; SPECTRUM_BINS], [f64; SPECTRUM_BINS])>,
        pos: usize,
    }

    impl OracleConvolver {
        fn new(ir_interleaved: &[f32]) -> Self {
            let count = ir_interleaved.len() / TRANSFORM_LEN;
            let mut ir_parts = Vec::with_capacity(count);
            for p in 0..count {
                let mut r = [0.0f64; SPECTRUM_BINS];
                let mut i = [0.0f64; SPECTRUM_BINS];
                let base = p * TRANSFORM_LEN;
                for bin in 0..SPECTRUM_BINS {
                    r[bin] = f64::from(ir_interleaved[base + 2 * bin]);
                    i[bin] = f64::from(ir_interleaved[base + 2 * bin + 1]);
                }
                ir_parts.push((r, i));
            }
            let history = vec![([0.0f64; SPECTRUM_BINS], [0.0f64; SPECTRUM_BINS]); count];
            Self {
                ir_parts,
                history,
                pos: 0,
            }
        }

        fn process(&mut self, input: &[f32; BLOCK_SIZE], gains: [f32; 2]) -> [f32; BLOCK_SIZE] {
            let mut re = [0.0f64; TRANSFORM_LEN];
            let mut im = [0.0f64; TRANSFORM_LEN];
            for idx in 0..BLOCK_SIZE {
                re[idx] = f64::from(input[idx]);
            }
            oracle_fft_2048_f64(&mut re, &mut im, false);
            self.history[self.pos]
                .0
                .copy_from_slice(&re[..SPECTRUM_BINS]);
            self.history[self.pos]
                .1
                .copy_from_slice(&im[..SPECTRUM_BINS]);

            re.fill(0.0);
            im.fill(0.0);
            let n = self.ir_parts.len();
            for lag in 0..n {
                // Its own ring arithmetic, so a fault in `fdl_index` cannot hide here.
                let slot = (self.pos + n - lag) % n;
                let (xr, xi) = &self.history[slot];
                let (hr, hi) = &self.ir_parts[lag];
                for bin in 0..SPECTRUM_BINS {
                    re[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
                    im[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
                }
            }
            self.pos = (self.pos + 1) % n;

            // Enforce Hermitian symmetry with Nyquist = 0.
            re[SPECTRUM_BINS] = 0.0;
            im[SPECTRUM_BINS] = 0.0;
            for bin in 1..SPECTRUM_BINS {
                re[TRANSFORM_LEN - bin] = re[bin];
                im[TRANSFORM_LEN - bin] = -im[bin];
            }
            oracle_fft_2048_f64(&mut re, &mut im, true);

            let mut rendered = [0.0f32; BLOCK_SIZE];
            let g0 = f64::from(gains[0]);
            let dg = (f64::from(gains[1]) - g0) / (BLOCK_SIZE as f64);
            let scale = 2.0 / (TRANSFORM_LEN as f64);
            for (idx, dst) in rendered.iter_mut().enumerate() {
                let g = g0 + dg * (idx as f64);
                *dst = (re[BLOCK_SIZE + idx] * scale * g) as f32;
            }
            rendered
        }
    }

    fn unit_impulse_block() -> [f32; BLOCK_SIZE] {
        std::array::from_fn(|i| if i == 0 { 1.0 } else { 0.0 })
    }

    fn max_abs_delta(lhs: &[f32], rhs: &[f32]) -> f32 {
        let mut worst = 0.0f32;
        for (&x, &y) in lhs.iter().zip(rhs.iter()) {
            worst = worst.max((x - y).abs());
        }
        worst
    }

    #[test]
    fn single_bin_tone_and_linear_gain_ramp() {
        let mut ir = vec![0.0f32; TRANSFORM_LEN];
        ir[8] = 1.0;

        let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut reverb = PartitionedReverb::try_from_desc(&desc).expect("valid mono reverb");

        let impulse = unit_impulse_block();
        let mut rendered = [0.0f32; BLOCK_SIZE];
        reverb.process_block(&impulse, &mut rendered, [0.25, 0.75]);

        for (idx, &got) in rendered.iter().enumerate() {
            let n = (BLOCK_SIZE + idx) as f64;
            let gain = 0.25 + 0.5 * (idx as f64 / BLOCK_SIZE as f64);
            let tone = (TAU * 4.0 * n / TRANSFORM_LEN as f64).cos();
            let want = (2.0 * tone * f64::from(fft::CONSOLE_IFFT_GAIN) * gain) as f32;
            assert!(
                (got - want).abs() < 1e-5,
                "bin 4 sample {idx}: got {got}, expected {want}"
            );
        }
    }

    #[test]
    fn trailing_sentinel_partition_is_stripped() {
        let mut ir = vec![0.0f32; 2 * TRANSFORM_LEN];
        ir[TRANSFORM_LEN] = f32::from_bits(TRAILING_IR_MARKER);
        ir[TRANSFORM_LEN + 8] = 1.0;

        let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut reverb = PartitionedReverb::try_from_desc(&desc).expect("one partition remains");
        assert_eq!(reverb.ir_spectra.len(), 1);

        let impulse = unit_impulse_block();
        let silence = [0.0f32; BLOCK_SIZE];
        let mut rendered = [1.0f32; BLOCK_SIZE];

        reverb.process_block(&impulse, &mut rendered, [1.0, 1.0]);
        assert!(rendered.iter().all(|&v| v.abs() < 1e-6));
        reverb.process_block(&silence, &mut rendered, [1.0, 1.0]);
        assert!(rendered.iter().all(|&v| v.abs() < 1e-6));

        let mut sentinel_only = vec![0.0f32; TRANSFORM_LEN];
        sentinel_only[0] = f32::from_bits(TRAILING_IR_MARKER);
        let empty = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &sentinel_only);
        assert!(PartitionedReverb::try_from_desc(&empty).is_none());
    }

    #[test]
    fn fdl_delays_response_to_matching_partition() {
        let mut ir = vec![0.0f32; 2 * TRANSFORM_LEN];
        ir[TRANSFORM_LEN + 14] = 1.0;

        let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut reverb = PartitionedReverb::try_from_desc(&desc).expect("2-partition reverb");

        let impulse = unit_impulse_block();
        let silence = [0.0f32; BLOCK_SIZE];
        let mut rendered = [0.0f32; BLOCK_SIZE];

        // Block 0: IR[0] is silent.
        reverb.process_block(&impulse, &mut rendered, [1.0, 1.0]);
        assert!(rendered.iter().all(|&v| v.abs() < 1e-6));

        // Block 1: impulse reaches IR[1].
        reverb.process_block(&silence, &mut rendered, [1.0, 1.0]);
        for (idx, &got) in rendered.iter().enumerate() {
            let n = (BLOCK_SIZE + idx) as f64;
            let tone = (TAU * 7.0 * n / TRANSFORM_LEN as f64).cos();
            let want = (2.0 * tone * f64::from(fft::CONSOLE_IFFT_GAIN)) as f32;
            assert!(
                (got - want).abs() < 1e-5,
                "delayed bin 7 sample {idx}: got {got}, expected {want}"
            );
        }

        // Block 2: impulse shifted past the 2-partition FDL.
        reverb.process_block(&silence, &mut rendered, [1.0, 1.0]);
        assert!(rendered.iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn multi_partition_matches_f64_oracle_and_scalar_backend() {
        let ramps: [[f32; 2]; 5] = [
            [1.0, 1.0],
            [0.2, 0.8],
            [0.95, 0.05],
            [0.05, 0.95],
            [-0.4, 1.1],
        ];
        let mut prng = SplitMix(0xD1B5_4A32_D192_ED03);

        for &partitions in &[1usize, 2, 3, 5, 13, 33] {
            let ir = synthesize_random_ir(partitions, 0x517C_C1B7 + partitions as u64);
            let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);

            let mut oracle = OracleConvolver::new(&ir);
            let mut auto_reverb = PartitionedReverb::try_from_desc(&desc).expect("auto reverb");
            let mut scalar_reverb = PartitionedReverb::try_from_desc(&desc).expect("scalar reverb");
            scalar_reverb.backend = MacBackend::PortableScalar;

            let total_blocks = partitions * 2 + 5;
            let mut signal_blk = [0.0f32; BLOCK_SIZE];
            let mut out_auto = [0.0f32; BLOCK_SIZE];
            let mut out_scalar = [0.0f32; BLOCK_SIZE];

            for blk in 0..total_blocks {
                match blk {
                    0 => signal_blk = unit_impulse_block(),
                    1 => signal_blk.fill(1.0),
                    2 => {
                        for (i, slot) in signal_blk.iter_mut().enumerate() {
                            *slot = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                        }
                    }
                    _ => {
                        for slot in &mut signal_blk {
                            *slot = prng.next_sample();
                        }
                    }
                }

                let gains = ramps[blk % ramps.len()];
                let expected = oracle.process(&signal_blk, gains);
                auto_reverb.process_block(&signal_blk, &mut out_auto, gains);
                scalar_reverb.process_block(&signal_blk, &mut out_scalar, gains);

                let peak = expected
                    .iter()
                    .fold(0.0f32, |m, &v| m.max(v.abs()))
                    .max(1e-6);
                let err_auto = max_abs_delta(&expected, &out_auto);
                let err_backend = max_abs_delta(&out_auto, &out_scalar);
                assert!(
                    err_auto / peak < 1e-4,
                    "oracle mismatch (parts={partitions}, blk={blk}): {err_auto} / {peak}"
                );
                assert!(
                    err_backend / peak < 1e-5,
                    "SIMD vs scalar mismatch (parts={partitions}, blk={blk}): {err_backend} / {peak}"
                );
            }
        }
    }

    /// Xorshift source the pre-rewrite tests drew their random IRs and inputs from.
    struct Xorshift(u64);

    impl Xorshift {
        fn sample(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        }
    }

    fn xorshift_ir(partitions: usize, seed: u64) -> Vec<f32> {
        let mut source = Xorshift(seed);
        let level = 1.0 / (partitions as f32).sqrt();
        let mut ir: Vec<f32> = (0..partitions * TRANSFORM_LEN)
            .map(|_| source.sample() * level)
            .collect();
        let last = (partitions - 1) * TRANSFORM_LEN;
        if ir[last].to_bits() == TRAILING_IR_MARKER {
            ir[last] = 0.0;
        }
        ir
    }

    /// The pre-rewrite case table: 1 to 257 partitions, an impulse, DC, Nyquist,
    /// a tone at bin 512 and one at bin 1023 before random blocks, its gain ramps
    /// and block counts, against the f64 oracle at 1e-4 of the block's peak.
    #[test]
    fn old_case_table_matches_f64_oracle_up_to_257_partitions() {
        // Gain ramps, block by block in turn: (start, end).
        let ramp_from = [1.0f32, 0.25, 1.0, 0.0, -0.5];
        let ramp_to = [1.0f32, 0.75, 0.0, 1.0, 1.25];
        let mut noise = Xorshift(0x1234_5678_9ABC_DEF0);
        // Single-precision tones, computed as the pre-rewrite test computed them.
        let tone = |bin: f32| -> [f32; BLOCK_SIZE] {
            let step = std::f32::consts::TAU * bin;
            std::array::from_fn(|n| (step * n as f32 / TRANSFORM_LEN as f32).cos())
        };

        for partitions in [1usize, 2, 3, 5, 8, 13, 64, 257] {
            let ir = xorshift_ir(partitions, 0xA5A5_0000 + partitions as u64);
            let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut oracle = OracleConvolver::new(&ir);
            let mut reverb = PartitionedReverb::try_from_desc(&desc).expect("reverb");
            let blocks = if partitions <= 13 {
                partitions * 3 + 3
            } else {
                partitions + 8
            };

            let mut block_in = [0.0f32; BLOCK_SIZE];
            let mut block_out = [0.0f32; BLOCK_SIZE];
            for blk in 0..blocks {
                block_in = match blk {
                    0 => unit_impulse_block(),
                    1 => [1.0; BLOCK_SIZE],
                    2 => std::array::from_fn(|i| if i % 2 == 0 { 1.0 } else { -1.0 }),
                    3 => tone(512.0),
                    4 => tone(1023.0),
                    _ => {
                        block_in.iter_mut().for_each(|v| *v = noise.sample());
                        block_in
                    }
                };
                let turn = blk % ramp_from.len();
                let gains = [ramp_from[turn], ramp_to[turn]];
                let want = oracle.process(&block_in, gains);
                reverb.process_block(&block_in, &mut block_out, gains);
                let peak = want.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
                let miss = max_abs_delta(&want, &block_out);
                assert!(
                    miss / peak < 1e-4,
                    "{partitions} partitions, block {blk}: {miss} of {peak}"
                );
            }
        }
    }

    /// Three partitions over five blocks, so the delay line wraps; the expected
    /// output is built by hand with the newest block at `step % 3` and partition
    /// `k` read `k` slots behind it, each sample within 1e-4.
    #[test]
    fn delay_line_wrap_matches_a_hand_built_ring() {
        // The f64 transform used below first proves it round-trips.
        let mut fwd_re: [f64; TRANSFORM_LEN] =
            std::array::from_fn(|i| f64::from(((i * 17) as f32 * 0.031).sin()));
        let mut fwd_im: [f64; TRANSFORM_LEN] =
            std::array::from_fn(|i| f64::from(((i * 11) as f32 * 0.019).cos() * 0.5));
        let (keep_re, keep_im) = (fwd_re, fwd_im);
        oracle_fft_2048_f64(&mut fwd_re, &mut fwd_im, false);
        oracle_fft_2048_f64(&mut fwd_re, &mut fwd_im, true);
        for i in 0..TRANSFORM_LEN {
            let back_re = fwd_re[i] / TRANSFORM_LEN as f64;
            let back_im = fwd_im[i] / TRANSFORM_LEN as f64;
            assert!(
                (back_re - keep_re[i]).abs() < 1e-4 && (back_im - keep_im[i]).abs() < 1e-4,
                "at {i}"
            );
        }

        const PARTS: usize = 3;
        let ir: Vec<f32> = (0..PARTS * TRANSFORM_LEN)
            .map(|i| 0.002 * ((i % 97) as f32 - 48.0))
            .collect();
        let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut reverb = PartitionedReverb::try_from_desc(&desc).expect("3-partition reverb");

        let mut ring = vec![[[0.0f64; SPECTRUM_BINS]; 2]; PARTS];
        for step in 0usize..5 {
            let input: [f32; BLOCK_SIZE] =
                std::array::from_fn(|i| (((step * BLOCK_SIZE + i) as f32) * 0.07).sin() * 0.5);
            let mut got = [0.0f32; BLOCK_SIZE];
            reverb.process_block(&input, &mut got, [0.5, 1.0]);

            let mut acc_re = [0.0f64; TRANSFORM_LEN];
            let mut acc_im = [0.0f64; TRANSFORM_LEN];
            for (dst, &x) in acc_re.iter_mut().zip(input.iter()) {
                *dst = f64::from(x);
            }
            oracle_fft_2048_f64(&mut acc_re, &mut acc_im, false);
            let newest = step % PARTS;
            ring[newest][0].copy_from_slice(&acc_re[..SPECTRUM_BINS]);
            ring[newest][1].copy_from_slice(&acc_im[..SPECTRUM_BINS]);

            acc_re = [0.0; TRANSFORM_LEN];
            acc_im = [0.0; TRANSFORM_LEN];
            for k in 0..PARTS {
                let [held_re, held_im] = &ring[(newest + PARTS - k) % PARTS];
                for b in 0..SPECTRUM_BINS {
                    let h_re = f64::from(ir[k * TRANSFORM_LEN + 2 * b]);
                    let h_im = f64::from(ir[k * TRANSFORM_LEN + 2 * b + 1]);
                    acc_re[b] += held_re[b] * h_re - held_im[b] * h_im;
                    acc_im[b] += held_re[b] * h_im + held_im[b] * h_re;
                }
            }
            for b in 1..SPECTRUM_BINS {
                acc_re[TRANSFORM_LEN - b] = acc_re[b];
                acc_im[TRANSFORM_LEN - b] = -acc_im[b];
            }
            oracle_fft_2048_f64(&mut acc_re, &mut acc_im, true);
            for (at, &sample) in got.iter().enumerate() {
                let ramp = 0.5 + 0.5 * (at as f64 / BLOCK_SIZE as f64);
                let want = acc_re[BLOCK_SIZE + at] * f64::from(fft::CONSOLE_IFFT_GAIN) * ramp;
                assert!(
                    (f64::from(sample) - want).abs() < 1e-4,
                    "step {step} sample {at}: got {sample}, expected {want}"
                );
            }
        }
    }

    #[test]
    fn transient_nan_flushes_after_fdl_rotates() {
        let mut prng = SplitMix(0x8811_2233_4455_6677);
        for &partitions in &[1usize, 3, 6] {
            let ir = synthesize_random_ir(partitions, 0x9999_0000 + partitions as u64);
            let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
            let mut oracle = OracleConvolver::new(&ir);
            let mut reverb = PartitionedReverb::try_from_desc(&desc).expect("reverb");

            let mut block = [0.0f32; BLOCK_SIZE];
            for s in &mut block {
                *s = prng.next_sample();
            }
            let silence = [0.0f32; BLOCK_SIZE];
            let mut got = [0.0f32; BLOCK_SIZE];

            let _ = oracle.process(&block, [1.0, 1.0]);
            reverb.process_block(&block, &mut got, [1.0, 1.0]);

            // Inject a NaN-tainted block into the convolver.
            let mut poisoned = block;
            poisoned[0] = f32::NAN;
            poisoned[512] = f32::NAN;
            poisoned[1023] = f32::NAN;
            let _ = oracle.process(&silence, [0.5, 0.75]);
            reverb.process_block(&poisoned, &mut got, [0.5, 0.75]);

            // Feed `partitions` clean blocks to evict the poisoned FDL slot completely.
            let mut expected = [0.0f32; BLOCK_SIZE];
            for _ in 0..partitions {
                for s in &mut block {
                    *s = prng.next_sample();
                }
                expected = oracle.process(&block, [0.3, 0.9]);
                reverb.process_block(&block, &mut got, [0.3, 0.9]);
            }

            assert!(got.iter().all(|v| v.is_finite()));
            for slot in &reverb.fdl {
                assert!(slot.re.iter().all(|v| v.is_finite()));
                assert!(slot.im.iter().all(|v| v.is_finite()));
            }
            let peak = expected
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(1e-6);
            let err = max_abs_delta(&expected, &got);
            assert!(
                err / peak < 1e-4,
                "NaN flush diverged (parts={partitions}): {err} / {peak}"
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    #[test]
    fn avx512_partition_accumulate_matches_scalar() {
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma")) {
            return;
        }
        for &(n, cursor) in &[(1usize, 0usize), (2, 1), (16, 7), (32, 31)] {
            let mut ring = vec![HalfSpectrum::SILENT; n];
            let mut ir = vec![HalfSpectrum::SILENT; n];
            for p in 0..n {
                for bin in 0..SPECTRUM_BINS {
                    let s = ((p * 131 + bin * 17) as f32) * 0.001;
                    ring[p].re[bin] = s.sin();
                    ring[p].im[bin] = (s * 1.3).cos();
                    ir[p].re[bin] = (s * 0.7).cos() * 0.25;
                    ir[p].im[bin] = (s * 1.9).sin() * 0.25;
                }
            }
            let mut scalar_out = HalfSpectrum::SILENT;
            let mut simd_out = HalfSpectrum::SILENT;
            accumulate_partitions_scalar(&ring, &ir, cursor, &mut scalar_out);
            // SAFETY: runtime AVX-512F + FMA availability checked at top of test.
            unsafe { accumulate_partitions_avx512(&ring, &ir, cursor, &mut simd_out) };
            for bin in 0..SPECTRUM_BINS {
                assert!(
                    (simd_out.re[bin] - scalar_out.re[bin]).abs() < 1e-5,
                    "re mismatch n={n} cursor={cursor} bin={bin}: simd={} scalar={}",
                    simd_out.re[bin],
                    scalar_out.re[bin]
                );
                assert!(
                    (simd_out.im[bin] - scalar_out.im[bin]).abs() < 1e-5,
                    "im mismatch n={n} cursor={cursor} bin={bin}: simd={} scalar={}",
                    simd_out.im[bin],
                    scalar_out.im[bin]
                );
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    #[test]
    fn avx2_partition_accumulate_matches_scalar() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        for &(n, cursor) in &[(1usize, 0usize), (2, 1), (9, 4), (24, 23)] {
            let mut ring = vec![HalfSpectrum::SILENT; n];
            let mut ir = vec![HalfSpectrum::SILENT; n];
            for p in 0..n {
                for bin in 0..SPECTRUM_BINS {
                    let s = ((p * 97 + bin * 29) as f32) * 0.001;
                    ring[p].re[bin] = s.cos();
                    ring[p].im[bin] = (s * 1.1).sin();
                    ir[p].re[bin] = (s * 0.5).sin() * 0.3;
                    ir[p].im[bin] = (s * 1.7).cos() * 0.3;
                }
            }
            let mut scalar_out = HalfSpectrum::SILENT;
            let mut simd_out = HalfSpectrum::SILENT;
            accumulate_partitions_scalar(&ring, &ir, cursor, &mut scalar_out);
            // SAFETY: runtime AVX2 + FMA availability checked at top of test.
            unsafe { accumulate_partitions_avx2(&ring, &ir, cursor, &mut simd_out) };
            for bin in 0..SPECTRUM_BINS {
                assert!(
                    (simd_out.re[bin] - scalar_out.re[bin]).abs() < 1e-5,
                    "AVX2 re mismatch n={n} cursor={cursor} bin={bin}: simd={} scalar={}",
                    simd_out.re[bin],
                    scalar_out.re[bin]
                );
                assert!(
                    (simd_out.im[bin] - scalar_out.im[bin]).abs() < 1e-5,
                    "AVX2 im mismatch n={n} cursor={cursor} bin={bin}: simd={} scalar={}",
                    simd_out.im[bin],
                    scalar_out.im[bin]
                );
            }
        }
    }
}
