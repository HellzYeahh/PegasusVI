//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::sync::OnceLock;

use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

// Packets.

/// A packet's header fields.
#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// Slice-free metadata produced by [`read_frame_into`].
#[derive(Clone, Copy, Debug)]
pub struct FrameInfo {
    pub bits: usize,
    /// Bit offset in the stream buffer where this frame begins, and where the
    /// following frame begins (`None` at end of stream).
    pub start: usize,
    pub next: Option<usize>,
}

/// Public alias kept for compatibility with existing callers.
pub type FrameMeta = FrameInfo;

/// One frame's bits gathered out of its packets.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The frame from its length field on, MSB first.
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = (previous + skip) * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline]
    fn bits(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return Some(0u32);
        }
        let offset_in_pkt = self.pos % PACKET_BITS;
        let byte_idx = self.pos >> 3;
        if count <= 24
            && offset_in_pkt != 0
            && offset_in_pkt + count as usize <= PACKET_BITS
            && let Some(window) = self.data.get(byte_idx..byte_idx + 4)
        {
            let bit_shift = self.pos & 7;
            let word = u32::from_be_bytes([window[0], window[1], window[2], window[3]]);
            self.pos += count as usize;
            return Some((word << bit_shift) >> (32 - count));
        }
        (0..count).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    /// A payload byte, MSB first. At a packet edge the individual bits
    /// may be separated by a header and other streams' packets.
    #[cfg(test)]
    fn byte(&mut self) -> Option<u8> {
        let offset_in_pkt = self.pos % PACKET_BITS;
        if offset_in_pkt == 0 || offset_in_pkt > PACKET_BITS - 8 {
            return self.bits(8).map(|v| v as u8);
        }
        let at = self.pos / 8;
        let shift = self.pos % 8;
        let first = *self.data.get(at)?;
        let byte = if shift == 0 {
            first
        } else {
            (first << shift) | (self.data.get(at + 1)? >> (8 - shift))
        };
        self.pos += 8;
        Some(byte)
    }
}

/// Extracts the XMA frame at bit offset `start` into reusable buffer `out`,
/// returning frame length and next-frame offset metadata.
pub fn read_frame_into(stream: &[u8], bit_start: usize, dst: &mut Vec<u8>) -> Option<FrameMeta> {
    dst.clear();
    let mut probe = Cursor {
        data: stream,
        pos: bit_start,
    };
    let bit_len = probe.bits(LENGTH_BITS)? as usize;
    if bit_len <= LENGTH_BITS as usize || bit_len == 0x7fff {
        return None;
    }
    let byte_cap = bit_len.div_ceil(8);
    dst.reserve(byte_cap);

    let mut reader = Cursor {
        data: stream,
        pos: bit_start,
    };
    let mut full_bytes_left = bit_len / 8;
    while full_bytes_left > 0 {
        let pkt_bit = reader.pos % PACKET_BITS;
        if pkt_bit == 0 {
            let pkt_idx = reader.pos / PACKET_BITS;
            if pkt_idx > 0 {
                let jump = packet(stream, pkt_idx - 1)?.skip as usize;
                reader.pos = (pkt_idx + jump) * PACKET_BITS;
            }
            reader.pos += HEADER_BITS;
        }
        let pkt_bit = reader.pos % PACKET_BITS;
        let contiguous_bytes = (PACKET_BITS - pkt_bit) / 8;
        if contiguous_bytes == 0 {
            dst.push(reader.bits(8)? as u8);
            full_bytes_left -= 1;
            continue;
        }
        let take = full_bytes_left.min(contiguous_bytes);
        let byte_pos = reader.pos >> 3;
        let bit_rem = reader.pos & 7;
        if bit_rem == 0 {
            dst.extend_from_slice(stream.get(byte_pos..byte_pos + take)?);
        } else {
            let span = stream.get(byte_pos..byte_pos + take + 1)?;
            let inv_shift = 8 - bit_rem;
            for pair in span.windows(2) {
                dst.push((pair[0] << bit_rem) | (pair[1] >> inv_shift));
            }
        }
        reader.pos += take * 8;
        full_bytes_left -= take;
    }
    let rem_bits = (bit_len % 8) as u32;
    if rem_bits != 0 {
        dst.push((reader.bits(rem_bits)? << (8 - rem_bits)) as u8);
    }
    let next_pos = next_frame(stream, bit_start, reader.pos);
    Some(FrameInfo {
        bits: bit_len,
        start: bit_start,
        next: next_pos,
    })
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream.
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut buf = Vec::new();
    let info = read_frame_into(data, start, &mut buf)?;
    Some(Frame {
        data: buf,
        bits: info.bits,
        start: info.start,
        next: info.next,
    })
}

/// Computes the bit offset of the frame following `start..end`, advancing into
/// subsequent packets when `start..end` ends the current packet's frame chain.
fn next_frame(data: &[u8], start: usize, end: usize) -> Option<usize> {
    let pkt_idx = start / PACKET_BITS;
    let hdr = packet(data, pkt_idx)?;
    let mut scan_bit = pkt_idx * PACKET_BITS + HEADER_BITS + hdr.first_frame_bit as usize;
    let mut seen_frames = 0u32;
    let pkt_limit = (pkt_idx + 1) * PACKET_BITS;
    while scan_bit < start {
        let len_bits = if scan_bit + LENGTH_BITS as usize <= pkt_limit
            && let Some(bytes) = data.get((scan_bit >> 3)..(scan_bit >> 3) + 4)
        {
            let be_word = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            ((be_word << (scan_bit & 7)) >> (32 - LENGTH_BITS)) as usize
        } else {
            let mut cur = Cursor {
                data,
                pos: scan_bit,
            };
            cur.bits(LENGTH_BITS)? as usize
        };
        // Reject lengths that cannot cover the 15-bit length field itself or match
        // the 0x7fff end-of-packet marker so malformed packets cannot stall traversal.
        if len_bits <= LENGTH_BITS as usize || len_bits == 0x7fff {
            return None;
        }
        scan_bit += len_bits;
        seen_frames += 1;
    }
    let was_final_in_pkt = seen_frames + 1 >= hdr.frames;
    let mut candidate_end = end;
    let finish_pkt = candidate_end / PACKET_BITS;
    let landed_in_continuation_pkt = finish_pkt != pkt_idx
        && !candidate_end.is_multiple_of(PACKET_BITS)
        && packet(data, finish_pkt)?.frames == 0;
    if candidate_end.is_multiple_of(PACKET_BITS)
        || (was_final_in_pkt && finish_pkt == pkt_idx)
        || landed_in_continuation_pkt
    {
        let tail_pkt = (candidate_end - 1) / PACKET_BITS;
        let skip_pkts = if tail_pkt == pkt_idx {
            hdr.skip as usize
        } else {
            packet(data, tail_pkt)?.skip as usize
        };
        let mut next_pkt = tail_pkt + 1 + skip_pkts;
        let mut next_hdr = packet(data, next_pkt)?;
        while next_hdr.frames == 0 {
            next_pkt += 1 + next_hdr.skip as usize;
            next_hdr = packet(data, next_pkt)?;
        }
        candidate_end = next_pkt * PACKET_BITS + HEADER_BITS + next_hdr.first_frame_bit as usize;
    }
    (candidate_end / 8 < data.len()).then_some(candidate_end)
}

// Bitstream reading inside a frame.

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl Bits<'_> {
    #[inline]
    fn peek32(&self) -> u32 {
        let byte_idx = self.pos >> 3;
        let bit_rem = self.pos & 7;
        if let Some(chunk) = self.data.get(byte_idx..byte_idx + 8) {
            let raw = u64::from_be_bytes(chunk.try_into().unwrap());
            ((raw << bit_rem) >> 32) as u32
        } else {
            self.peek32_tail(byte_idx, bit_rem)
        }
    }

    #[inline(never)]
    fn peek32_tail(&self, byte: usize, shift: usize) -> u32 {
        let mut buf = [0u8; 8];
        if let Some(tail) = self.data.get(byte..) {
            let n = tail.len().min(8);
            buf[..n].copy_from_slice(&tail[..n]);
        }
        let raw = u64::from_be_bytes(buf);
        ((raw << shift) >> 32) as u32
    }

    #[inline]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }

    #[inline]
    fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    #[inline]
    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    fn consumed(&self) -> usize {
        self.pos
    }

    fn overread(&self) -> bool {
        self.pos > self.end
    }
}

/// First-level VLC lookup width in bits (2048 entries x 4 bytes = 8 KiB/table).
const VLC_PRIMARY_BITS: usize = 11;
const VLC_SUBTABLE_FLAG: u32 = 0x8000_0000;
const VLC_SYM_BIAS: i32 = 128;

/// A two-level O(1) prefix code table built like FFmpeg's `ff_vlc_init_from_lengths`:
/// codes are handed out in table order, each the next free one of its length.
struct Vlc {
    /// Packed primary entries: leaf `(len << 24) | ((sym + VLC_SYM_BIAS) & 0x00ff_ffff)`,
    /// or subtable `VLC_SUBTABLE_FLAG | (sub_bits << 24) | (base & 0x00ff_ffff)`.
    primary: [u32; 1 << VLC_PRIMARY_BITS],
    sub: Vec<u32>,
    #[cfg(test)]
    codes: Vec<(u32, u8, i32)>,
}

impl Vlc {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Vlc {
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        let mut primary = [0u32; 1 << VLC_PRIMARY_BITS];
        let mut sub = Vec::new();
        let pack_leaf = |sym: i32, len: u8| -> u32 {
            debug_assert!(len > 0 && len < 64);
            let biased = sym + VLC_SYM_BIAS;
            debug_assert!((0..0x0100_0000).contains(&biased));
            (u32::from(len) << 24) | (biased as u32)
        };
        let n = codes.len();
        let bucket_shift = 32 - VLC_PRIMARY_BITS;
        let mut idx = 0usize;
        for (p, slot) in primary.iter_mut().enumerate() {
            let lo = (p as u64) << bucket_shift;
            let hi = ((p + 1) as u64) << bucket_shift;
            while idx + 1 < n && u64::from(codes[idx + 1].0) <= lo {
                idx = idx.wrapping_add(1);
            }
            let next_start = if idx + 1 < n {
                u64::from(codes[idx + 1].0)
            } else {
                1u64 << 32
            };
            if next_start >= hi {
                *slot = pack_leaf(codes[idx].2, codes[idx].1);
                continue;
            }
            let mut j = idx;
            let mut max_len = 0u8;
            while j < n && u64::from(codes[j].0) < hi {
                max_len = max_len.max(codes[j].1);
                j += 1;
            }
            let sub_bits = usize::from(max_len) - VLC_PRIMARY_BITS;
            let sub_len = 1usize << sub_bits;
            let base = sub.len();
            sub.resize(base + sub_len, 0);
            let sub_shift = 32 - usize::from(max_len);
            let mut k = idx;
            while k < j {
                let start = u64::from(codes[k].0).max(lo);
                let end = if k + 1 < n {
                    u64::from(codes[k + 1].0)
                } else {
                    1u64 << 32
                }
                .min(hi);
                let a = ((start - lo) >> sub_shift) as usize;
                let b = ((end - lo) >> sub_shift) as usize;
                let entry = pack_leaf(codes[k].2, codes[k].1);
                sub[base + a..base + b].fill(entry);
                k += 1;
            }
            *slot = VLC_SUBTABLE_FLAG | ((sub_bits as u32) << 24) | (base as u32);
        }
        Vlc {
            primary,
            sub,
            #[cfg(test)]
            codes,
        }
    }

    #[inline]
    fn read(&self, bits: &mut Bits) -> i32 {
        let v = bits.peek32();
        let p = (v >> (32 - VLC_PRIMARY_BITS)) as usize;
        let mut e = self.primary[p];
        if e & VLC_SUBTABLE_FLAG != 0 {
            let sub_bits = (e >> 24) & 0x7f;
            let base = (e & 0x00ff_ffff) as usize;
            let idx = ((v << VLC_PRIMARY_BITS) >> (32 - sub_bits)) as usize;
            e = self.sub[base + idx];
        }
        bits.pos += (e >> 24) as usize;
        (e & 0x00ff_ffff) as i32 - VLC_SYM_BIAS
    }
}

struct Codes {
    scale: Vlc,
    scale_rl: Vlc,
    coef: [Vlc; 2],
    vec4: Vlc,
    vec2: Vlc,
    vec1: Vlc,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (s as i32, l)),
                ),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(
                VEC4_SYMS
                    .iter()
                    .zip(VEC4_LENS)
                    .map(|(&s, l)| (s as i32 - 1, l)),
            ),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

/// `ff_wma_get_large_val`.
fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation.
fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) {
    let len = input.len();
    if len <= 1 {
        return;
    }
    let half_n = len >> 1;
    let fallback_plan;
    let plan = match rotations().get(log2(len).wrapping_sub(7) as usize) {
        Some(cached) if cached.pre_re.len() == half_n => cached,
        _ => {
            fallback_plan = Rotations::new(len);
            &fallback_plan
        }
    };
    if half_n == 64 {
        let mut work_re = [0.0f64; 64];
        let mut work_im = [0.0f64; 64];
        run_imdct_kernel(input, out, scale, plan, &mut work_re, &mut work_im);
    } else if half_n == 128 {
        let mut work_re = [0.0f64; 128];
        let mut work_im = [0.0f64; 128];
        run_imdct_kernel(input, out, scale, plan, &mut work_re, &mut work_im);
    } else if half_n == 256 {
        let mut work_re = [0.0f64; 256];
        let mut work_im = [0.0f64; 256];
        run_imdct_kernel(input, out, scale, plan, &mut work_re, &mut work_im);
    } else {
        run_imdct_alloc(input, out, scale, plan, half_n);
    }
}

#[inline(never)]
fn run_imdct_alloc(
    coeffs: &[f32],
    samples: &mut [f32],
    gain: f32,
    plan: &Rotations,
    half_n: usize,
) {
    let mut work_re = vec![0.0f64; half_n];
    let mut work_im = vec![0.0f64; half_n];
    run_imdct_kernel(coeffs, samples, gain, plan, &mut work_re, &mut work_im);
}

#[inline]
fn run_imdct_kernel(
    coeffs: &[f32],
    samples: &mut [f32],
    gain: f32,
    plan: &Rotations,
    work_re: &mut [f64],
    work_im: &mut [f64],
) {
    let half_n = work_re.len();
    let full_n = half_n << 1;
    let coeffs_slice = &coeffs[..full_n];
    let out_slice = &mut samples[..full_n];
    let im_slice = &mut work_im[..half_n];

    // Pre-twiddle pairs (X[2k], X[N-1-2k]) directly into bit-reversed FFT slots.
    for k in 0..half_n {
        let even = f64::from(coeffs_slice[2 * k]);
        let odd_rev = f64::from(coeffs_slice[full_n - 1 - 2 * k]);
        let cos_k = plan.pre_re[k];
        let sin_k = plan.pre_im[k];
        let dst_idx = usize::from(plan.reversed[k]);
        work_re[dst_idx] = even * cos_k - odd_rev * sin_k;
        im_slice[dst_idx] = even * sin_k + odd_rev * cos_k;
    }

    plan.butterflies(work_re, im_slice);

    // Post-twiddle and scatter DCT-IV outputs (reversed and negated by `gain`).
    if half_n & 1 == 0 {
        let quarter_n = half_n >> 1;
        let (lower_half, upper_half) = out_slice.split_at_mut(half_n);
        for k in 0..quarter_n {
            let (xr, xi) = (work_re[k], im_slice[k]);
            let (pr, pi) = (plan.post_re[k], plan.post_im[k]);
            let rot_r = xr * pr - xi * pi;
            let rot_i = xr * pi + xi * pr;
            upper_half[half_n - 1 - 2 * k] = (rot_r as f32) * gain;
            lower_half[2 * k] = -(rot_i as f32) * gain;
        }
        for k in 0..quarter_n {
            let src_k = quarter_n + k;
            let (xr, xi) = (work_re[src_k], im_slice[src_k]);
            let (pr, pi) = (plan.post_re[src_k], plan.post_im[src_k]);
            let rot_r = xr * pr - xi * pi;
            let rot_i = xr * pi + xi * pr;
            lower_half[half_n - 1 - 2 * k] = (rot_r as f32) * gain;
            upper_half[2 * k] = -(rot_i as f32) * gain;
        }
    } else {
        for k in 0..half_n {
            let (xr, xi) = (work_re[k], im_slice[k]);
            let (pr, pi) = (plan.post_re[k], plan.post_im[k]);
            let rot_r = xr * pr - xi * pi;
            let rot_i = xr * pi + xi * pr;
            out_slice[full_n - 1 - 2 * k] = (rot_r as f32) * gain;
            out_slice[2 * k] = -(rot_i as f32) * gain;
        }
    }
}

/// Everything [`imdct_half`] needs for one size `n` that does not depend on
/// the coefficients: the pre-rotation `exp(-iπk/n)` and post-rotation
/// `exp(-iπ(4k+1)/4n)` of each of the n/2 FFT points, the FFT's bit-reversed
/// order and its butterfly rotations. Each value is computed with the same
/// expression (for the butterflies the same running product) the transform
/// used to work out on every call, so it gives the same bits.
struct Rotations {
    pre_re: Vec<f64>,
    pre_im: Vec<f64>,
    post_re: Vec<f64>,
    post_im: Vec<f64>,
    /// Where the bit-reversal permutation puts each point.
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    /// Executes radix-2 decimation-in-time butterfly stages on bit-reversed bins.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let count = re.len().min(im.len());
        if count <= 1 {
            return;
        }
        let re_buf = &mut re[..count];
        let im_buf = &mut im[..count];

        // Radix-2 pass 1 (span = 2): unit twiddle (1, 0).
        let mut base = 0;
        while base + 2 <= count {
            let (r0, r1) = (re_buf[base], re_buf[base + 1]);
            let (i0, i1) = (im_buf[base], im_buf[base + 1]);
            re_buf[base] = r0 + r1;
            re_buf[base + 1] = r0 - r1;
            im_buf[base] = i0 + i1;
            im_buf[base + 1] = i0 - i1;
            base += 2;
        }

        // Radix-2 pass 2 (span = 4): two unrolled butterfly pairs per quad.
        let mut span = 4usize;
        if span <= count {
            let (w0r, w0i) = (self.twiddle_re[1], self.twiddle_im[1]);
            let (w1r, w1i) = (self.twiddle_re[2], self.twiddle_im[2]);
            let mut pos = 0;
            while pos + 4 <= count {
                let p0r = re_buf[pos + 2] * w0r - im_buf[pos + 2] * w0i;
                let p0i = re_buf[pos + 2] * w0i + im_buf[pos + 2] * w0r;
                let p1r = re_buf[pos + 3] * w1r - im_buf[pos + 3] * w1i;
                let p1i = re_buf[pos + 3] * w1i + im_buf[pos + 3] * w1r;
                let (a0r, a0i) = (re_buf[pos], im_buf[pos]);
                let (a1r, a1i) = (re_buf[pos + 1], im_buf[pos + 1]);
                re_buf[pos] = a0r + p0r;
                im_buf[pos] = a0i + p0i;
                re_buf[pos + 2] = a0r - p0r;
                im_buf[pos + 2] = a0i - p0i;
                re_buf[pos + 1] = a1r + p1r;
                im_buf[pos + 1] = a1i + p1i;
                re_buf[pos + 3] = a1r - p1r;
                im_buf[pos + 3] = a1i - p1i;
                pos = pos + 4;
            }
            span = 8;
        }

        while span <= count {
            let half = span >> 1;
            let wr = &self.twiddle_re[half - 1..half - 1 + half];
            let wi = &self.twiddle_im[half - 1..half - 1 + half];
            let mut blk = 0;
            while blk + span <= count {
                let (lo_r, hi_r) = re_buf[blk..blk + span].split_at_mut(half);
                let (lo_i, hi_i) = im_buf[blk..blk + span].split_at_mut(half);
                apply_radix2_stage(lo_r, lo_i, hi_r, hi_i, wr, wi);
                blk += span;
            }
            span <<= 1;
        }
    }
}

#[inline]
fn apply_radix2_stage(
    lo_r: &mut [f64],
    lo_i: &mut [f64],
    hi_r: &mut [f64],
    hi_i: &mut [f64],
    tw_r: &[f64],
    tw_i: &[f64],
) {
    // Only the part every slice covers is processed.
    let halves = lo_r.len().min(lo_i.len()).min(hi_r.len()).min(hi_i.len());
    let width = halves.min(tw_r.len()).min(tw_i.len());
    for i in 0..width {
        let (ur, ui) = (lo_r[i], lo_i[i]);
        let (vr, vi) = (hi_r[i], hi_i[i]);
        let (cr, ci) = (tw_r[i], tw_i[i]);
        let pr = vr * cr - vi * ci;
        let pi = vr * ci + vi * cr;
        lo_r[i] = ur + pr;
        lo_i[i] = ui + pi;
        hi_r[i] = ur - pr;
        hi_i[i] = ui - pi;
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}

const QUANT_MIN: i32 = -64;
const QUANT_LEN: usize = 320;

fn quant_table() -> &'static [f32; QUANT_LEN] {
    static QUANT: OnceLock<[f32; QUANT_LEN]> = OnceLock::new();
    QUANT.get_or_init(|| std::array::from_fn(|i| 10f32.powf((i as i32 + QUANT_MIN) as f32 / 20.0)))
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

#[derive(Clone)]
struct Channel {
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// What a [`Decoder`] carries from one frame into the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carry {
    /// Each channel's last block length (unused channels as new).
    pub block_len: [u16; 2],
    /// Half a frame per channel, interleaved.
    pub samples: Vec<i16>,
}

/// Decodes the frames of one mono or stereo stream.
#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
    ch: [Channel; 2],
    // Per subframe.
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
}

/// What the decoder needs from the stream format: the channel count and
/// the sample rate, which sets the scale factor band layout.
impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        let channels = channels.clamp(1, 2);
        let rate = match sample_rate {
            r if r > 44_100 => 48_000,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            for b in 0..num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                }
            }
        }
        Decoder {
            channels,
            num_sfb,
            sfb_offsets,
            sf_offsets,
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) and appends
    /// `FRAME_SAMPLES` interleaved samples per channel to `out`.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        let mut b = Bits {
            data,
            pos: 0,
            // Past the data there are only zeros to read. A count beyond it
            // would never let a stereo tile header overread, and its loop
            // takes no subframe on zero bits, so it would spin for good.
            end: bits.min(data.len().saturating_mul(8)),
        };
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            // Whatever the frame held is lost; keep the stream's timing.
            for c in 0..self.channels {
                self.ch[c].out = [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2];
            }
        }
        out.reserve(FRAME_SAMPLES * self.channels);
        if self.channels == 2 {
            for (&l, &r) in self.ch[0].out[..FRAME_SAMPLES]
                .iter()
                .zip(&self.ch[1].out[..FRAME_SAMPLES])
            {
                out.push(to_i16(l));
                out.push(to_i16(r));
            }
        } else {
            for &s in &self.ch[0].out[..FRAME_SAMPLES] {
                out.push(to_i16(s));
            }
        }
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result
    }

    /// What this decoder carries into its next frame, for a stream that
    /// goes on in another decoder (the console's XMA contexts of one voice
    /// chain through an overlap buffer): each channel's last block length
    /// and the half frame of overlap still to be added to.
    pub fn carry(&self) -> Carry {
        let mut carried = Vec::with_capacity(FRAME_SAMPLES / 2 * self.channels);
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                carried.push(to_i16(self.ch[c].out[i]));
            }
        }
        Carry {
            block_len: [0, 1].map(|c| self.ch[c].prev_block_len as u16),
            samples: carried,
        }
    }

    /// Goes on from what another decoder of the same channels carried
    /// ([`Decoder::carry`]); one of other channels is not taken.
    pub fn resume(&mut self, carry: &Carry) -> bool {
        let expected_samples = (FRAME_SAMPLES >> 1) * self.channels;
        if carry.samples.len() != expected_samples {
            return false;
        }
        for ch_idx in 0..self.channels {
            let blen = usize::from(carry.block_len[ch_idx]);
            if blen < MIN_SUBFRAME || blen > FRAME_SAMPLES || !blen.is_power_of_two() {
                return false;
            }
        }
        self.reset();
        for ch_idx in 0..self.channels {
            self.ch[ch_idx].prev_block_len = usize::from(carry.block_len[ch_idx]);
            for i in 0..FRAME_SAMPLES / 2 {
                self.ch[ch_idx].out[i] =
                    f32::from(carry.samples[i * self.channels + ch_idx]) / 32768.0;
            }
        }
        true
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                out.push(to_i16(self.ch[c].out[i]));
            }
        }
        self.reset();
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        // Post-processing transform.
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        // Dynamic range compression gain, unused.
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    fn coefficients(&mut self, b: &mut Bits, c: usize) -> Result<(), Error> {
        let codes = codes();
        let table = b.bit() as usize;
        let (run, level): (&[u16], &[f32]) = if table == 1 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let subframe_len = self.subframe_len;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let mut vals = [0u32; 4];
            let idx = codes.vec4.read(b);
            if idx < 0 {
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
            } else {
                vals = [
                    (idx >> 12) as u32,
                    ((idx >> 8) & 0xf) as u32,
                    ((idx >> 4) & 0xf) as u32,
                    (idx & 0xf) as u32,
                ];
            }
            for v in vals {
                if v != 0 {
                    let negative = !b.bit();
                    ch.coeffs[cur] = if negative { -(v as f32) } else { v as f32 };
                    num_zeros = 0;
                } else {
                    ch.coeffs[cur] = 0.0;
                    num_zeros += 1;
                    rl_mode |= num_zeros > subframe_len >> 8;
                }
                cur += 1;
            }
            if b.overread() {
                return Err(Error("vector coefficients"));
            }
        }
        if cur < subframe_len {
            ch.coeffs[cur..subframe_len].fill(0.0);
            // `ff_wma_run_level_decode`, version 1.
            let mask = subframe_len - 1;
            let mut offset = cur;
            while offset < subframe_len {
                let code = codes.coef[table].read(b);
                if code > 1 {
                    offset += run[code as usize] as usize;
                    let negative = !b.bit();
                    let v = level[code as usize];
                    ch.coeffs[offset & mask] = if negative { -v } else { v };
                } else if code == 1 {
                    break;
                } else {
                    let value = large_value(b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    ch.coeffs[offset & mask] = if negative { -value } else { value } as f32;
                }
                if b.overread() {
                    return Err(Error("run level coefficients"));
                }
                offset += 1;
            }
        }
        Ok(())
    }

    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let sf_offsets = self.sf_offsets[self.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                for (sf, &offset) in ch.saved_scale_factors[target]
                    .iter_mut()
                    .zip(&sf_offsets)
                    .take(self.num_bands)
                {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for band in 0..self.num_bands {
                        val += codes.scale.read(b);
                        ch.saved_scale_factors[target][band] = val;
                    }
                } else {
                    let mut band = 0;
                    while band < self.num_bands {
                        let idx = codes.scale_rl.read(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => (
                                SCALE_RL_RUN[idx as usize] as u32,
                                SCALE_RL_LEVEL[idx as usize] as i32,
                                !b.bit(),
                            ),
                        };
                        band += skip as usize;
                        if band >= self.num_bands {
                            return Err(Error("scale factor run"));
                        }
                        ch.saved_scale_factors[target][band] += if negative { -val } else { val };
                        band += 1;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = self.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..self.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for c in 0..self.channels {
            let ch = &self.ch[c];
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        self.num_bands = self.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = log2(subframe_len - 1) + 1;

        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.pos += fill;
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = log2(subframe_len.div_ceil(4)) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            // Quantisation step (16-bit samples: 90 * 16 >> 4).
            let mut quant_step = 90;
            let mut step = b.signed(6);
            quant_step += step;
            if step == -32 || step == 31 {
                let negative = step == -32;
                let mut quant = 0;
                while b.pos + 5 < b.end {
                    step = b.read(5) as i32;
                    if step != 31 {
                        break;
                    }
                    quant += 31;
                }
                quant_step += if negative {
                    -(quant + step)
                } else {
                    quant + step
                };
            }
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        self.ch[c].quant_step += if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                    }
                }
            }
            self.scale_factors(b)?;
        }

        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.pos < b.end {
                self.coefficients(b, c)?;
            } else {
                self.ch[c].coeffs[..subframe_len].fill(0.0);
            }
        }

        // Where this subframe's samples go in the channel output.
        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            self.inverse_channel_transform();
            // Output in [-1, 1] for 16-bit streams.
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = self.sfb_offsets[self.table_idx];
            let mut tmp = [0f32; FRAME_SAMPLES];
            let quants = quant_table();
            for i in 0..self.channels_for_cur_subframe {
                let ch = &mut self.ch[self.channel_indexes[i]];
                let sf = ch.saved_scale_factors[ch.scale_factors];
                for band in 0..self.num_bands {
                    let end = sfb[band + 1].min(subframe_len);
                    let exp =
                        ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                    let quant = quants
                        .get((exp - QUANT_MIN) as usize)
                        .copied()
                        .unwrap_or_else(|| 10f32.powf(exp as f32 / 20.0));
                    for (t, &c) in tmp[sfb[band]..end]
                        .iter_mut()
                        .zip(&ch.coeffs[sfb[band]..end])
                    {
                        *t = c * quant;
                    }
                }
                imdct_half(
                    &tmp[..subframe_len],
                    &mut ch.out[at..at + subframe_len],
                    scale,
                );
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                self.ch[self.channel_indexes[i]].out[at..at + subframe_len].fill(0.0);
            }
        }

        // Window and overlap-add with the previous block.
        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            window_overlap(
                &mut ch.out[start..start + winlen],
                &windows()[log2(winlen) as usize - 7],
            );
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self) {
        if !self.transform || self.channels_for_cur_subframe != 2 {
            return;
        }
        let sfb = self.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let range = sfb[band]..sfb[band + 1].min(self.subframe_len);
            if self.transform_band[band] {
                for y in range {
                    let (l, r) = (a.coeffs[y], b.coeffs[y]);
                    (a.coeffs[y], b.coeffs[y]) = (l - r, l + r);
                }
            } else {
                for y in range {
                    a.coeffs[y] *= 181.0 / 128.0;
                    b.coeffs[y] *= 181.0 / 128.0;
                }
            }
        }
    }
}

/// Sine windows for blocks of 128, 256 and 512 samples.
fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [sine_window(128), sine_window(256), sine_window(512)])
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
fn window_overlap(block: &mut [f32], window: &[f32]) {
    let half = block.len() >> 1;
    let total = half << 1;
    for i in 0..half {
        let rev = total - 1 - i;
        let prev = block[i];
        let curr = block[rev];
        let win_lo = window[i];
        let win_hi = window[rev];
        block[i] = prev * win_hi - curr * win_lo;
        block[rev] = prev * win_lo + curr * win_hi;
    }
}

fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decoder resumed from another's carry goes on as that one would:
    /// the same overlap (to one 16-bit step) and block lengths, so the same
    /// tail; other channel counts and bad block lengths are refused.
    #[test]
    fn a_carried_stream_goes_on_in_another_decoder() {
        let mut first = Decoder::new(2, 48_000);
        for c in 0..2 {
            first.ch[c].prev_block_len = 256 >> c;
            for i in 0..FRAME_SAMPLES / 2 {
                first.ch[c].out[i] =
                    ((i as f32 / 40.0).sin() * 0.5) * if c == 0 { 1.0 } else { -0.25 };
            }
        }
        let carry = first.carry();
        assert_eq!(
            (carry.block_len, carry.samples.len()),
            ([256, 128], FRAME_SAMPLES)
        );
        let mut next = Decoder::new(2, 48_000);
        assert!(next.resume(&carry));
        assert_eq!(
            (next.ch[0].prev_block_len, next.ch[1].prev_block_len),
            (256, 128)
        );
        let (mut a, mut b) = (Vec::new(), Vec::new());
        first.flush(&mut a);
        next.flush(&mut b);
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 1),
            "the same tail"
        );
        assert!(a.iter().any(|&s| s != 0));

        assert!(
            !Decoder::new(1, 48_000).resume(&carry),
            "another channel count"
        );
        let odd_block = Carry {
            block_len: [100, 256],
            ..carry
        };
        assert!(
            !Decoder::new(2, 48_000).resume(&odd_block),
            "not a block length"
        );
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`.
    fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            if value >> (n as usize - 1 - i) & 1 == 1 {
                data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
            }
        }
    }

    /// A damaged packet whose first frame says it is 0 bits long: finding
    /// the frame after a later one must give up, not walk in place forever
    /// (found by random-input testing).
    #[test]
    fn a_zero_length_frame_before_the_start_ends_the_search() {
        let mut data = vec![0u8; PACKET_BYTES];
        // Two frames, the first at payload bit 0; its 15-bit length stays 0.
        put_bits(&mut data, 0, 32, 2 << 26);
        let start = HEADER_BITS + 100;
        put_bits(&mut data, start, LENGTH_BITS, 200);
        let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
        assert_eq!(frame.bits, 200);
        assert_eq!(frame.next, None);
    }

    /// A frame that crosses a packet where no frame begins (a full
    /// continuation) and ends in another such packet, followed by padding: the
    /// next frame is the first one of the next packet that has frames, not the
    /// padding the frame ended in.
    #[test]
    fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
        let mut data = vec![0u8; 4 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        put_bits(&mut data, 0, 32, header(2, 0));
        // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
        put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
        put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
        put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
        // A first frame of 16000 bits, then one from the end of its payload
        // through packets 1 and 2.
        let second = HEADER_BITS + 16000;
        put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
        let tail = PACKET_BITS - second;
        let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
        put_bits(&mut data, second, LENGTH_BITS, bits as u32);
        put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
        let first = read_frame(&data, HEADER_BITS).unwrap();
        assert_eq!(first.next, Some(second));
        let frame = read_frame(&data, second).unwrap();
        assert_eq!(frame.bits, bits);
        assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
        assert_eq!(
            read_frame(&data, 3 * PACKET_BITS + HEADER_BITS)
                .unwrap()
                .next,
            None
        );
    }

    /// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
    /// the standard formula, negated).
    fn imdct_reference(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|j| {
                let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
                -(input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                    })
                    .sum::<f64>() as f32)
            })
            .collect()
    }

    #[test]
    fn fast_imdct_matches_the_direct_sum() {
        for n in [128usize, 256, 512] {
            let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
            let mut fast = vec![0f32; n];
            imdct_half(&input, &mut fast, 1.0);
            let reference = imdct_reference(&input);
            for (a, b) in fast.iter().zip(&reference) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
            }
        }
    }

    /// The transform as it was before [`Rotations`]: every rotation worked
    /// out again on each call, the FFT on two fresh buffers.
    fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
        let n = input.len();
        let m = n / 2;
        let mut re = vec![0f64; m];
        let mut im = vec![0f64; m];
        for k in 0..m {
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
            (re[k], im[k]) = (a * c - b * s, a * s + b * c);
        }
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            for start in (0..m).step_by(len) {
                let (mut cr, mut ci) = (1.0, 0.0);
                for k in 0..len / 2 {
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                    (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
                }
            }
            len <<= 1;
        }
        for k in 0..m {
            let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
            let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }

    /// Pseudo-random coefficients spread over many magnitudes, as dequantised
    /// subframes are.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                mantissa * 2f32.powi((state % 24) as i32 - 4)
            })
            .collect()
    }

    /// The tables change nothing: every subframe size (and sizes the decoder
    /// never uses, which build their tables on the spot) gives the bits the
    /// untabled transform gives.
    #[test]
    fn tabled_imdct_gives_the_same_bits() {
        for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            for seed in 0..16 {
                let input = noise(n, seed * 7919 + n as u64);
                let scale = 2.0 / n as f32 / 32768.0;
                let mut tabled = vec![0f32; n];
                let mut untabled = vec![0f32; n];
                imdct_half(&input, &mut tabled, scale);
                imdct_half_untabled(&input, &mut untabled, scale);
                let tabled: Vec<u32> = tabled.iter().map(|v| v.to_bits()).collect();
                let untabled: Vec<u32> = untabled.iter().map(|v| v.to_bits()).collect();
                assert_eq!(tabled, untabled, "n {n}, seed {seed}");
            }
        }
        let mut out = [0f32; 0];
        imdct_half(&[], &mut out, 1.0);
    }

    /// The cached tables are the ones the sizes ask for.
    #[test]
    fn cached_rotations_match_their_sizes() {
        for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
            let fresh = Rotations::new(n);
            assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
            assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
            assert_eq!(r.reversed, fresh.reversed);
            assert_eq!(
                (&r.twiddle_re, &r.twiddle_im),
                (&fresh.twiddle_re, &fresh.twiddle_im)
            );
            assert_eq!(r.pre_re.len(), n / 2);
            assert_eq!(r.twiddle_re.len(), n / 2 - 1);
            // The order is a permutation that undoes itself.
            for (i, &to) in r.reversed.iter().enumerate() {
                assert_eq!(r.reversed[to as usize] as usize, i);
            }
        }
    }

    /// Release benchmark of one inverse transform per subframe size, tabled
    /// against untabled:
    /// `cargo test --release -p pegasus-formats imdct_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn imdct_throughput() {
        for n in [128usize, 256, 512] {
            let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
            let mut out = vec![0f32; n];
            let rounds = 20_000;
            let mut time = |f: fn(&[f32], &mut [f32], f32)| {
                let mut fastest = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for i in 0..rounds {
                        f(
                            std::hint::black_box(&inputs[i % inputs.len()]),
                            &mut out,
                            1.0,
                        );
                        std::hint::black_box(&out);
                    }
                    fastest = fastest.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
                }
                fastest
            };
            let before = time(imdct_half_untabled);
            let after = time(imdct_half);
            println!(
                "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
                before / after
            );
        }
    }

    /// Every 2-level O(1) VLC table gives the exact same symbol and bit length
    /// as prefix binary search on every code boundary and across random inputs.
    #[test]
    fn vlc_tables_match_prefix_binary_search() {
        let vlc_set = codes();
        let tables = [
            &vlc_set.scale,
            &vlc_set.scale_rl,
            &vlc_set.coef[0],
            &vlc_set.coef[1],
            &vlc_set.vec4,
            &vlc_set.vec2,
            &vlc_set.vec1,
        ];
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for t in tables {
            let mut probes = Vec::with_capacity(t.codes.len() * 3 + 4096);
            for &(code, _, _) in &t.codes {
                probes.push(code.wrapping_sub(1));
                probes.push(code);
                probes.push(code.wrapping_add(1));
            }
            for _ in 0..4096 {
                probes.push(noise.step() as u32);
            }
            for v in probes {
                let i = t.codes.partition_point(|entry| entry.0 <= v) - 1;
                let (_, exp_len, exp_sym) = t.codes[i];
                let data = v.to_be_bytes();
                let mut bits = Bits {
                    data: &data,
                    pos: 0,
                    end: 32,
                };
                let got_sym = t.read(&mut bits);
                assert_eq!(
                    (got_sym, bits.pos),
                    (exp_sym, exp_len as usize),
                    "v={v:#010x}"
                );
            }
        }
    }

    /// A valid 512-sample stereo frame exercising the tile header, scale
    /// factors, vec4 and coefficient codes, the stereo transform and the
    /// IMDCT: the decoder for it, the frame and its bits.
    struct BitAppend<'a> {
        buf: &'a mut [u8],
        bit_pos: usize,
    }

    impl BitAppend<'_> {
        fn push(&mut self, value: u32, width: u32) {
            set_bits(self.buf, self.bit_pos, width, value);
            self.bit_pos += width as usize;
        }
    }

    fn stereo_frame() -> (Decoder, Vec<u8>, usize) {
        let vlc_set = codes();
        let mut frame = vec![0u8; 512];
        let mut w = BitAppend {
            buf: &mut frame,
            bit_pos: 0,
        };
        w.push(0, LENGTH_BITS);
        w.push(1, 1); // fixed frame length
        w.push(0, 1); // 512 samples
        w.push(0, 1); // post_proc_transform=false
        w.push(0, 8); // drc
        w.push(0, 1); // trim
        w.push(0, 1); // ext fill
        w.push(0, 1); // reserved
        w.push(0, 1); // chan_xform outer
        w.push(0, 1); // transform=true
        w.push(1, 1); // transform_band all true
        w.push(1, 1); // ch0 transmit_coefs
        w.push(1, 1); // ch1 transmit_coefs
        w.push(1, 1); // transmit_num_vec_coeffs=true
        w.push(16, 8); // ch0 num_vec_coeffs = 64
        w.push(16, 8); // ch1 num_vec_coeffs = 64
        w.push(0, 6); // quant_step delta=0
        w.push(0, 3); // modifier_len=0
        w.push(0, 1); // ch0 mod=false
        w.push(0, 1); // ch1 mod=false
        let decoder = Decoder::new(2, 48_000);
        let bands = decoder.num_sfb[0];
        w.push(0, 2); // ch0 sf step=1
        w.push(0xffff_ffff, bands as u32);
        w.push(0, 2); // ch1 sf step=1
        w.push(0xffff_ffff, bands as u32);
        let &(end_code, end_len, _) = vlc_set.coef[0]
            .codes
            .iter()
            .find(|entry| entry.2 == 1)
            .unwrap();
        let &(nz_code, nz_len, _) = vlc_set.coef[0]
            .codes
            .iter()
            .find(|entry| entry.2 > 1)
            .unwrap();
        let &(v4_nz, v4_nz_len, v4_sym) =
            vlc_set.vec4.codes.iter().find(|entry| entry.2 > 0).unwrap();
        let nz_v4: u32 = [0, 4, 8, 12]
            .into_iter()
            .filter(|sh| (v4_sym >> sh) & 0xf != 0)
            .count() as u32;
        for _ in 0..2 {
            w.push(0, 1); // table=0
            for _ in 0..16 {
                w.push(v4_nz >> (32 - v4_nz_len), v4_nz_len as u32);
                w.push(0xA & ((1 << nz_v4) - 1), nz_v4);
            }
            for _ in 0..16 {
                w.push(nz_code >> (32 - nz_len), u32::from(nz_len));
                w.push(1, 1);
            }
            w.push(end_code >> (32 - end_len), u32::from(end_len));
        }
        let bit_count = w.bit_pos + 8;
        set_bits(&mut frame, 0, LENGTH_BITS, bit_count as u32);
        (decoder, frame, bit_count)
    }

    /// What a hand-built stereo frame decodes to, pinned in source: the
    /// other decode tests check sizes and that noise does not panic, so a
    /// wrong scale, quantiser step or stereo transform still passed them.
    /// The second decode of the frame is a whole one (the first overlaps
    /// silence). Its channels are compared by their energy and a few
    /// samples, with room for float rounding.
    #[test]
    fn a_stereo_frame_decodes_to_its_pinned_samples() {
        let (mut decoder, frame, bits) = stereo_frame();
        let mut pcm = Vec::new();
        decoder.decode(&frame, bits, &mut pcm).unwrap();
        pcm.clear();
        decoder.decode(&frame, bits, &mut pcm).unwrap();
        assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
        let energy = |ch: usize| {
            pcm.iter()
                .skip(ch)
                .step_by(2)
                .map(|&s| i64::from(s).pow(2))
                .sum::<i64>()
        };
        // The two channels carry the same coefficients: the stereo transform
        // (`(l - r, l + r)`) leaves the first silent and doubles the second.
        assert_eq!(energy(0), 0);
        let (got, want) = (energy(1), 1_250_019_378i64);
        assert!(
            (got - want).abs() <= want / 1000,
            "energy {got}, pinned {want}"
        );
        for (i, want) in [
            (0, -5),
            (1, 9),
            (64, -10),
            (255, 1645),
            (256, 3816),
            (511, 12),
        ] {
            let got = pcm[2 * i + 1];
            assert!(
                (i32::from(got) - want).abs() <= 2,
                "sample {i}: {got}, pinned {want}"
            );
        }
    }

    /// Baseline/comparison benchmark for XMA frame extraction, VLC lookups,
    /// and valid stereo frame decoding:
    /// `cargo test --release -p pegasus-formats xma_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn xma_throughput() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let (stream, written) = noise_stream(&mut noise, 64, 0);
        let first_at = HEADER_BITS + packet(&stream, 0).unwrap().first_frame_bit as usize;
        let walk_rounds = 400;
        let mut best_walk = f64::MAX;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            for _r in 0..walk_rounds {
                let mut at = Some(first_at);
                let mut n = 0;
                while let Some(frame) = at.and_then(|bit| read_frame(&stream, bit)) {
                    std::hint::black_box(frame.data.len());
                    n += 1;
                    at = frame.next;
                }
                assert_eq!(n, written);
            }
            best_walk = best_walk
                .min(started.elapsed().as_secs_f64() * 1e9 / (walk_rounds * written) as f64);
        }

        // VLC hot loop benchmark over pseudo-random 32-bit prefixes across all 7 tables.
        let vlc_set = codes();
        let tables = [
            &vlc_set.scale,
            &vlc_set.scale_rl,
            &vlc_set.coef[0],
            &vlc_set.coef[1],
            &vlc_set.vec4,
            &vlc_set.vec2,
            &vlc_set.vec1,
        ];
        let vlc_buf = noise.bytes(4096, 0);
        let vlc_iters = 50_000;
        let mut best_vlc = f64::MAX;
        for _ in 0..5 {
            let mut sum = 0i64;
            let started = std::time::Instant::now();
            for step in 0..vlc_iters {
                let mut b = Bits {
                    data: &vlc_buf,
                    pos: (step * 17) % ((vlc_buf.len() - 8) * 8),
                    end: vlc_buf.len() * 8,
                };
                for t in tables {
                    sum = sum.wrapping_add(i64::from(t.read(&mut b)));
                }
            }
            std::hint::black_box(sum);
            best_vlc = best_vlc
                .min(started.elapsed().as_secs_f64() * 1e9 / (vlc_iters * tables.len()) as f64);
        }

        let (mut decoder, frame, total_bits) = stereo_frame();
        let mut pcm = Vec::with_capacity(FRAME_SAMPLES * 2);
        decoder.decode(&frame, total_bits, &mut pcm).unwrap();

        let decode_rounds = 10_000;
        let mut best_dec = f64::MAX;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            for _ in 0..decode_rounds {
                pcm.clear();
                let _ = decoder.decode(std::hint::black_box(&frame), total_bits, &mut pcm);
                std::hint::black_box(&pcm);
            }
            best_dec = best_dec.min(started.elapsed().as_secs_f64() * 1e9 / decode_rounds as f64);
        }
        println!(
            "xma: read_frame {best_walk:.1} ns/frame | vlc {best_vlc:.2} ns/sym | decode {best_dec:.0} ns/frame"
        );
    }

    /// Windowed MDCT blocks of a signal, put back together the way the
    /// decoder does (half IMDCT, then window and overlap), give the signal.
    #[test]
    fn imdct_and_window_reconstruct_a_signal() {
        let n = 256;
        let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        // The 2n-sample sine window; its rising half is `sine_window(n)`.
        let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
        let mut out = vec![0f32; n * 7];
        for block in 0..5 {
            let base = block * n;
            let coeffs: Vec<f32> = (0..n)
                .map(|k| {
                    (0..2 * n)
                        .map(|i| {
                            let t = i as f64 + 0.5 + n as f64 / 2.0;
                            // FFmpeg's forward MDCT pairs with its inverse
                            // by sign.
                            -signal[base + i] as f64
                                * window(i)
                                * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            // The half output is the middle of the 2n window.
            let at = base + n / 2;
            imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
            if block > 0 {
                window_overlap(&mut out[at - n / 2..at + n / 2], &sine_window(n));
            }
        }
        for i in n..5 * n {
            assert!(
                (out[i] - signal[i]).abs() < 1e-3,
                "{i}: {} vs {}",
                out[i],
                signal[i]
            );
        }
    }

    #[test]
    fn packet_rejects_out_of_range_indices_and_partial_headers() {
        assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
        assert!(packet(&[0; 3], 0).is_none());
    }

    #[test]
    fn payload_bytes_match_bit_reads_at_packet_edges() {
        let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
        data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
        data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
        for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
            for pos in edge - 8..=edge {
                let mut bytes = Cursor { data: &data, pos };
                let mut bits = Cursor { data: &data, pos };
                let expected = bits.bits(8).map(|v| v as u8);
                assert_eq!(bytes.byte(), expected, "bit {pos}");
                if expected.is_some() {
                    assert_eq!(bytes.pos, bits.pos);
                }
            }
        }
    }

    #[test]
    fn packet_headers_and_frame_walk() {
        // Two packets: frame A (100 bits) and B (16300 bits, crossing into
        // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
        // padding.
        let mut data = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
        let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
            for i in 0..width as usize {
                let bit = (value >> (width as usize - 1 - i)) & 1;
                let p = at + i;
                data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for &(at, v, w) in &bits {
            put(&mut data, at, v, w);
        }
        put(&mut data, 32, 100, 15);
        put(&mut data, 132, 16300, 15);
        let c_start = PACKET_BITS + 32 + 48;
        put(&mut data, c_start, 60, 15);
        let a = read_frame(&data, 32).unwrap();
        assert_eq!((a.bits, a.next), (100, Some(132)));
        let b = read_frame(&data, 132).unwrap();
        assert_eq!((b.bits, b.next), (16300, Some(c_start)));
        // Its last bits come from after packet 1's header.
        assert_eq!(b.data.len(), 16300usize.div_ceil(8));
        assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
        let c = read_frame(&data, c_start).unwrap();
        assert_eq!(c.bits, 60);
        // C was packet 1's only frame: the next would be in packet 2.
        assert_eq!(c.next, None);
    }

    /// Deterministic noise: xorshift64, as in BCPack's noise test.
    struct Noise(u64);

    impl Noise {
        fn step(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number below `n`.
        fn below(&mut self, n: usize) -> usize {
            (self.step() % n as u64) as usize
        }

        /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
        /// mostly ones (2), which take other paths through a frame.
        fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
            (0..len)
                .map(|_| {
                    let r = self.step();
                    let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                    match density {
                        0 => a,
                        1 => a & b & c,
                        _ => a | b | c,
                    }
                })
                .collect()
        }
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
    fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    }

    /// `packets` packets of one stream: back-to-back frames of noise after
    /// their length fields, 300 to 4299 bits long (so every packet but the
    /// last has a frame start, and at most 55 do), then padding of ones.
    /// The headers count the frames that begin in each packet. Also gives
    /// the number of frames.
    fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
        const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
        let mut data = noise.bytes(packets * PACKET_BYTES, density);
        // Where payload bit `q` of the stream is in the buffer.
        let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
        let mut headers = vec![(0u32, 0u32); packets];
        let (mut q, mut frames) = (0, 0);
        loop {
            let len = 300 + noise.below(4000);
            if q + len > packets * PAYLOAD {
                break;
            }
            let header = &mut headers[q / PAYLOAD];
            if header.0 == 0 {
                header.1 = (q % PAYLOAD) as u32;
            }
            header.0 += 1;
            for i in 0..LENGTH_BITS {
                let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
                set_bits(&mut data, at(q + i as usize), 1, bit);
            }
            q += len;
            frames += 1;
        }
        for padding in q..packets * PAYLOAD {
            set_bits(&mut data, at(padding), 1, 1);
        }
        for (p, &(count, first)) in headers.iter().enumerate() {
            set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
        }
        (data, frames)
    }

    /// Packets of noise, streams of frames of noise, and such streams with
    /// headers and bits damaged: walking the frames from the first packet
    /// and decoding each, mono and stereo, gives a frame of samples per
    /// frame and ends within the frames the buffer can hold (each is over
    /// 15 bits and the walk only moves on).
    #[test]
    fn noise_packets_walk_and_decode() {
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        for round in 0..60 {
            let packets = 1 + round % 4;
            let density = [0, 0, 1, 2][round / 3 % 4];
            let (mut data, written) = match round % 3 {
                0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
                _ => noise_stream(&mut noise, packets, density),
            };
            if round % 3 == 2 {
                for _ in 0..1 + noise.below(3) {
                    let p = noise.below(packets);
                    set_bits(&mut data, p * PACKET_BITS, 32, noise.step() as u32);
                }
                for _ in 0..noise.below(16) {
                    let bit = noise.below(data.len() * 8);
                    data[bit / 8] ^= 0x80 >> (bit % 8);
                }
            }
            let budget = data.len() * 8 / 16;
            for channels in [1, 2] {
                let mut decoder = Decoder::new(channels, 48_000);
                let per_frame = FRAME_SAMPLES * channels;
                let (mut pcm, mut frames) = (Vec::new(), 0);
                let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
                while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                    frames += 1;
                    let moves_on = frame.next.is_none_or(|next| next > frame.start);
                    assert!(frames <= budget && moves_on, "round {round}");
                    let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                    assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                    at = frame.next;
                }
                if round % 3 == 1 {
                    // A clean stream: every frame is walked.
                    assert_eq!(frames, written, "round {round}");
                }
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
            }
        }
    }

    /// Frames of noise, mono and stereo at each sample rate, with bit
    /// counts up to the end of the data: every decode gives one frame of
    /// samples, whether the frame decodes or not.
    #[test]
    fn noise_frames_decode_to_a_frame_of_samples() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 2] {
            for rate in [24_000, 32_000, 44_100, 48_000] {
                let mut decoder = Decoder::new(channels, rate);
                let mut pcm = Vec::new();
                for round in 0..48 {
                    let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                    let bits = match round % 2 {
                        0 => data.len() * 8,
                        _ => noise.below(data.len() * 8 + 1),
                    };
                    pcm.clear();
                    let _ = decoder.decode(&data, bits, &mut pcm);
                    assert_eq!(
                        pcm.len(),
                        FRAME_SAMPLES * channels,
                        "{channels} channels, {rate} Hz, round {round}"
                    );
                    if round % 16 == 15 {
                        decoder.reset();
                    }
                }
                pcm.clear();
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
            }
        }
    }

    /// Bit counts past the end of a frame's data, up to `usize::MAX`: the
    /// decoding ends, with a frame of samples. A stereo tile header that ran
    /// out of data used to loop on the zeros past it for good (found by
    /// this test).
    #[test]
    fn noise_frames_with_bit_counts_past_the_data() {
        let mut noise = Noise(0xd1b5_4a32_d192_ed03);
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
                let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
                let bits = match round % 3 {
                    0 => data.len() * 8 + 1 + noise.below(1 << 16),
                    1 => usize::MAX / 2 + noise.below(1 << 20),
                    _ => usize::MAX,
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, round {round}"
                );
            }
        }
    }

    /// `read_frame` from any bit of a buffer of noise and past it, and
    /// `packet` at any index: a frame read stays inside its limits.
    #[test]
    fn noise_offsets_read_a_frame_or_nothing() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        for round in 0..24 {
            let packets = 1 + round % 3;
            let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
            let all = data.len() * 8;
            let edges = [
                0,
                1,
                HEADER_BITS - 1,
                HEADER_BITS,
                PACKET_BITS - LENGTH_BITS as usize,
                PACKET_BITS - 1,
                PACKET_BITS,
                all - 1,
                all,
                all + 1,
                usize::MAX / 2,
                usize::MAX - PACKET_BITS + 1,
                usize::MAX,
            ];
            let mut starts = edges.to_vec();
            starts.extend((0..32).map(|_| noise.below(all)));
            for start in starts {
                if let Some(frame) = read_frame(&data, start) {
                    let lengths = LENGTH_BITS as usize + 1..0x7fff;
                    assert!(lengths.contains(&frame.bits), "start {start}");
                    assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                    if let Some(next) = frame.next {
                        assert!(next > start && next / 8 < data.len(), "start {start}");
                    }
                }
            }
            let far = usize::MAX / PACKET_BYTES;
            for index in [0, packets - 1, packets, far, usize::MAX] {
                assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
            }
        }
    }

    /// Walks and decodes saved input buffers (`PEGASUS_XMA_STREAMS=<dir>` of
    /// `*.xma` files with their `*.ctx` context words, made outside the
    /// repository): the frames walked from the first packet must be the
    /// frames the packet headers count, and every frame must decode.
    #[test]
    #[ignore = "needs streams outside the repository"]
    fn walks_saved_streams() {
        let dir = std::env::var("PEGASUS_XMA_STREAMS").unwrap();
        let mut bad = 0;
        let mut streams = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "xma") {
                continue;
            }
            streams += 1;
            let data = std::fs::read(&path).unwrap();
            let counted: u32 = (0..data.len() / PACKET_BYTES)
                .map(|i| packet(&data, i).unwrap().frames)
                .sum();
            // Context word 1: sample rate in bits 27-28, stereo in bit 29.
            let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
            let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
            let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
            let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
            let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                pcm.clear();
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
                peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
                walked += 1;
                at = frame.next;
            }
            println!(
                "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
                path.display(),
                data.len() / PACKET_BYTES
            );
            bad += u32::from(walked != counted || errors > 0);
        }
        assert!(streams > 0, "PEGASUS_XMA_STREAMS contains no .xma files");
        assert_eq!(bad, 0);
    }

    /// Decodes a stream's packets and compares with a reference decode of
    /// the same file (16-bit PCM): `PEGASUS_XMA_REFERENCE=<dir>` holding
    /// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
    /// outside the repository).
    #[test]
    #[ignore = "needs reference files outside the repository"]
    fn matches_a_reference_decoder() {
        let dir = std::path::PathBuf::from(std::env::var("PEGASUS_XMA_REFERENCE").unwrap());
        for (name, channels) in [("mono", 1), ("stereo", 2)] {
            let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
            let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect();
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            let mut errors = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
                at = frame.next;
            }
            // Find the decoder delay, then measure the error.
            let best = (0..2048 / channels)
                .map(|d| {
                    let n = reference.len().min(pcm.len() - d * channels);
                    let e: f64 = (0..n)
                        .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                        .sum();
                    (e, d, n)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
            let snr = 10.0 * (signal / best.0.max(1.0)).log10();
            println!(
                "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
                pcm.len() / channels,
                best.1
            );
            assert!(errors == 0 && snr > 40.0);
        }
    }

    #[test]
    fn frame_into_reuses_capacity_and_matches_allocating_reader() {
        let mut pkt_buf = vec![0u8; PACKET_BYTES * 2];
        put_bits(&mut pkt_buf, 0, 32, 2 << 26);
        put_bits(&mut pkt_buf, PACKET_BITS, 32, 1 << 26);
        put_bits(&mut pkt_buf, HEADER_BITS, LENGTH_BITS, 40);
        pkt_buf[6] = 0xAB;
        put_bits(&mut pkt_buf, HEADER_BITS + 40, LENGTH_BITS, 48);
        pkt_buf[12] = 0xCD;

        let mut reuse_buf = Vec::new();
        let meta0 = read_frame_into(&pkt_buf, HEADER_BITS, &mut reuse_buf).unwrap();
        let owned0 = read_frame(&pkt_buf, HEADER_BITS).unwrap();
        assert_eq!(
            (meta0.bits, meta0.start, meta0.next),
            (owned0.bits, owned0.start, owned0.next)
        );
        assert_eq!(reuse_buf, owned0.data);

        let saved_cap = reuse_buf.capacity();
        let meta1 = read_frame_into(&pkt_buf, meta0.next.unwrap(), &mut reuse_buf).unwrap();
        let owned1 = read_frame(&pkt_buf, owned0.next.unwrap()).unwrap();
        assert_eq!(
            (meta1.bits, meta1.start, meta1.next),
            (owned1.bits, owned1.start, owned1.next)
        );
        assert_eq!(reuse_buf, owned1.data);
        assert_eq!(reuse_buf.capacity(), saved_cap);
    }

    #[test]
    fn frame_into_preallocates_full_frame_bytes() {
        let mut short_pkt = vec![0u8; 8];
        put_bits(&mut short_pkt, HEADER_BITS, LENGTH_BITS, 512);
        let required_bytes = 512usize.div_ceil(8);
        // The buffer must start too small for the frame, yet large enough
        // that reserving only the shortfall (`required - capacity`) would not
        // grow it. Then a capacity of `required_bytes` after the call can only
        // come from reserving the whole frame up front.
        let starts_ready_for_proof = |capacity: usize| {
            capacity != 0 && capacity < required_bytes && required_bytes - capacity < capacity
        };
        let mut reuse_buf = vec![0x77u8; 40];
        assert!(starts_ready_for_proof(reuse_buf.capacity()));
        assert!(read_frame_into(&short_pkt, HEADER_BITS, &mut reuse_buf).is_none());
        assert!(reuse_buf.is_empty());
        assert!(reuse_buf.capacity() >= required_bytes);

        let mut full_pkt = vec![0u8; PACKET_BYTES];
        put_bits(&mut full_pkt, 0, 32, 1 << 26);
        put_bits(&mut full_pkt, HEADER_BITS, LENGTH_BITS, 512);
        full_pkt[6..68].fill(0x77);
        let mut small_buf = Vec::with_capacity(40);
        assert!(starts_ready_for_proof(small_buf.capacity()));
        let meta = read_frame_into(&full_pkt, HEADER_BITS, &mut small_buf).unwrap();
        let owned = read_frame(&full_pkt, HEADER_BITS).unwrap();
        assert_eq!(
            (meta.bits, meta.start, meta.next),
            (owned.bits, owned.start, owned.next)
        );
        assert_eq!(small_buf, owned.data);
        assert!(small_buf.capacity() >= required_bytes);
    }

    #[test]
    fn error_on_second_subframe_zeroes_frame_and_overlap() {
        let vlc_set = codes();
        let mut bitstream = vec![0u8; 64];
        let mut w = BitAppend {
            buf: &mut bitstream,
            bit_pos: 0,
        };
        w.push(0, LENGTH_BITS);
        w.push(1, 1); // fixed frame
        w.push(1, 1);
        w.push(0, 1); // subframe 0 = 256
        w.push(1, 1);
        w.push(0, 1); // subframe 1 = 256
        w.push(0, 8); // drc
        w.push(0, 1); // trim
        w.push(0, 1); // ext fill
        w.push(0, 1); // reserved = 0
        w.push(1, 1); // transmit_coefs
        w.push(1, 1); // transmit_num_vec_coeffs
        w.push(0, log2(256usize.div_ceil(4)) + 1); // num_vec_coeffs = 0
        w.push(20, 6); // quant_step delta = +20
        let mut decoder = Decoder::new(1, 48_000);
        let band_cnt = decoder.num_sfb[1] as u32;
        w.push(0, 2); // sf step = 1
        w.push(0xffff_ffff, band_cnt);
        let &(nz_code, nz_len, _) = vlc_set.coef[0].codes.iter().find(|e| e.2 == 2).unwrap();
        let &(end_code, end_len, _) = vlc_set.coef[0].codes.iter().find(|e| e.2 == 1).unwrap();
        w.push(0, 1); // coef table 0
        w.push(nz_code >> (32 - nz_len), u32::from(nz_len));
        w.push(1, 1); // positive sign
        w.push(end_code >> (32 - end_len), u32::from(end_len));
        // Subframe 1 triggers reserved-bit failure after subframe 0 already wrote overlap.
        w.push(0, 1); // ext fill
        w.push(1, 1); // reserved = 1
        let frame_bits = w.bit_pos + 8;
        set_bits(&mut bitstream, 0, LENGTH_BITS, frame_bits as u32);

        let mut pcm_out = Vec::new();
        assert!(
            decoder
                .decode(&bitstream, frame_bits, &mut pcm_out)
                .is_err()
        );
        assert_eq!(decoder.ch[0].cur_subframe, 1);
        assert_eq!(decoder.ch[0].prev_block_len, 256);
        assert_eq!(pcm_out.len(), FRAME_SAMPLES);
        assert!(pcm_out.iter().all(|&sample| sample == 0));

        pcm_out.clear();
        decoder.flush(&mut pcm_out);
        assert_eq!(pcm_out.len(), FRAME_SAMPLES / 2);
        assert!(pcm_out.iter().all(|&sample| sample == 0));

        let mut primed = Decoder::new(1, 48_000);
        primed.ch[0].out[..FRAME_SAMPLES / 2].fill(0.5);
        pcm_out.clear();
        assert!(primed.decode(&bitstream, frame_bits, &mut pcm_out).is_err());
        assert_eq!(pcm_out.len(), FRAME_SAMPLES);
        assert!(pcm_out.iter().all(|&sample| sample == 0));
    }

    #[test]
    fn invalid_carry_block_length_preserves_decoder_state() {
        let mut decoder = Decoder::new(2, 48_000);
        let valid_state = Carry {
            block_len: [128u16, 256u16],
            samples: (0..FRAME_SAMPLES)
                .map(|idx| ((idx % 97) as i16) * 80)
                .collect(),
        };
        assert!(decoder.resume(&valid_state));
        let snapshot = decoder.carry();

        let malformed_state = Carry {
            block_len: [256, 96],
            samples: vec![2048; FRAME_SAMPLES],
        };
        assert!(!decoder.resume(&malformed_state));
        assert_eq!(decoder.carry(), snapshot);
    }

    #[test]
    fn sentinel_length_before_start_terminates_next_frame_walk() {
        let mut pkt_buf = vec![0u8; PACKET_BYTES * 2];
        put_bits(&mut pkt_buf, 0, 32, 3 << 26);
        put_bits(&mut pkt_buf, PACKET_BITS, 32, 1 << 26);
        put_bits(&mut pkt_buf, HEADER_BITS, LENGTH_BITS, 0x7fff);
        put_bits(&mut pkt_buf, HEADER_BITS + 64, LENGTH_BITS, 40);

        assert!(next_frame(&pkt_buf, HEADER_BITS + 64, HEADER_BITS + 104).is_none());
        assert!(
            read_frame(&pkt_buf, HEADER_BITS + 64)
                .unwrap()
                .next
                .is_none()
        );
    }
}
