//! Unit tests and manual benchmarks for the XMA2 packet demuxer and decoder.

use std::f64::consts::PI;
use std::hint;
use std::time::Instant;

use super::huffman::{BitReader, floor_log2, huffman_bank};
use super::imdct::{
    ImdctPlan, build_sine_half_window, cached_imdct_plans, fold_sine_overlap, imdct_half,
};
use super::packet::{PacketWalker, locate_successor_frame};
use super::*;

struct Prng(u64);

impl Prng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_range(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }

    fn gen_bytes(&mut self, len: usize, skew: u8) -> Vec<u8> {
        (0..len)
            .map(|_| {
                let w = self.next_u64();
                let (b0, b1, b2) = (w as u8, (w >> 8) as u8, (w >> 16) as u8);
                match skew {
                    0 => b0,
                    1 => b0 & b1 & b2,
                    _ => b0 | b1 | b2,
                }
            })
            .collect()
    }

    fn gen_coeffs(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let w = self.next_u64();
                let frac = (w >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                frac * 2.0f32.powi((w % 24) as i32 - 4)
            })
            .collect()
    }
}

fn write_msb_bits(buf: &mut [u8], bit_pos: usize, width: u32, val: u32) {
    for idx in 0..width as usize {
        let bit = ((val >> (width as usize - 1 - idx)) & 1) as u8;
        let p = bit_pos + idx;
        let mask = 0x80u8 >> (p & 7);
        buf[p >> 3] = (buf[p >> 3] & !mask) | (bit << (7 - (p & 7)));
    }
}

struct BitWriter<'a> {
    dst: &'a mut [u8],
    cursor: usize,
}

impl BitWriter<'_> {
    fn emit(&mut self, value: u32, width: u32) {
        write_msb_bits(self.dst, self.cursor, width, value);
        self.cursor += width as usize;
    }
}

fn pack_pkt_header(frames: u32, first_frame_bit: u32, skip: u32) -> u32 {
    (frames << 26) | ((first_frame_bit & 0x7FFF) << 11) | (skip & 0xFF)
}

fn synth_packet_stream(rng: &mut Prng, pkt_count: usize, skew: u8) -> (Vec<u8>, usize) {
    const PAYLOAD_BITS: usize = PACKET_BITS - PKT_HEADER_BITS;
    let mut raw = rng.gen_bytes(pkt_count * PACKET_BYTES, skew);
    let payload_to_abs =
        |q: usize| (q / PAYLOAD_BITS) * PACKET_BITS + PKT_HEADER_BITS + (q % PAYLOAD_BITS);
    let mut pkt_meta = vec![(0u32, 0u32); pkt_count];
    let mut payload_cursor = 0usize;
    let mut total_frames = 0usize;

    loop {
        let flen = 300 + rng.next_range(4000);
        if payload_cursor + flen > pkt_count * PAYLOAD_BITS {
            break;
        }
        let meta = &mut pkt_meta[payload_cursor / PAYLOAD_BITS];
        if meta.0 == 0 {
            meta.1 = (payload_cursor % PAYLOAD_BITS) as u32;
        }
        meta.0 += 1;
        for bit_i in 0..FRAME_LEN_FIELD_BITS {
            let bit = ((flen >> (FRAME_LEN_FIELD_BITS - 1 - bit_i)) as u32) & 1;
            write_msb_bits(
                &mut raw,
                payload_to_abs(payload_cursor + bit_i as usize),
                1,
                bit,
            );
        }
        payload_cursor += flen;
        total_frames += 1;
    }

    for pad in payload_cursor..pkt_count * PAYLOAD_BITS {
        write_msb_bits(&mut raw, payload_to_abs(pad), 1, 1);
    }
    for (p, &(count, first)) in pkt_meta.iter().enumerate() {
        write_msb_bits(
            &mut raw,
            p * PACKET_BITS,
            32,
            pack_pkt_header(count, first, 0),
        );
    }
    (raw, total_frames)
}

fn reference_imdct_half(coeffs: &[f32], scale: f32) -> Vec<f32> {
    let n = coeffs.len();
    let half = (n as f64) * 0.5;
    (0..n)
        .map(|j| {
            let phase_t = (j as f64) + half + 0.5 + half;
            let sum: f64 = coeffs
                .iter()
                .enumerate()
                .map(|(k, &x)| {
                    f64::from(x) * (PI / (n as f64) * phase_t * ((k as f64) + 0.5)).cos()
                })
                .sum();
            (-sum as f32) * scale
        })
        .collect()
}

fn build_pinned_stereo_frame() -> (Decoder, Vec<u8>, usize) {
    let bank = huffman_bank();
    let mut payload = vec![0u8; 512];
    let mut bw = BitWriter {
        dst: &mut payload,
        cursor: 0,
    };
    bw.emit(0, FRAME_LEN_FIELD_BITS);
    bw.emit(1, 1);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(0, 8);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(1, 1);
    bw.emit(1, 1);
    bw.emit(1, 1);
    bw.emit(1, 1);
    bw.emit(16, 8);
    bw.emit(16, 8);
    bw.emit(0, 6);
    bw.emit(0, 3);
    bw.emit(0, 1);
    bw.emit(0, 1);

    let dec = Decoder::new(2, 48_000);
    let nb = dec.bands.band_counts[0] as u32;
    bw.emit(0, 2);
    bw.emit(u32::MAX, nb);
    bw.emit(0, 2);
    bw.emit(u32::MAX, nb);

    let &(end_code, end_len, _) = bank.coeff_rl[0]
        .canonical
        .iter()
        .find(|e| e.2 == 1)
        .unwrap();
    let &(nz_code, nz_len, _) = bank.coeff_rl[0].canonical.iter().find(|e| e.2 > 1).unwrap();
    let &(v4_code, v4_len, v4_sym) = bank.vec4.canonical.iter().find(|e| e.2 > 0).unwrap();
    let nonzero_lanes = [0, 4, 8, 12]
        .into_iter()
        .filter(|sh| ((v4_sym >> sh) & 0xF) != 0)
        .count() as u32;

    for _ in 0..2 {
        bw.emit(0, 1);
        for _ in 0..16 {
            bw.emit(v4_code >> (32 - v4_len), u32::from(v4_len));
            bw.emit(0xA & ((1 << nonzero_lanes) - 1), nonzero_lanes);
        }
        for _ in 0..16 {
            bw.emit(nz_code >> (32 - nz_len), u32::from(nz_len));
            bw.emit(1, 1);
        }
        bw.emit(end_code >> (32 - end_len), u32::from(end_len));
    }

    let bit_len = bw.cursor + 8;
    write_msb_bits(&mut payload, 0, FRAME_LEN_FIELD_BITS, bit_len as u32);
    (dec, payload, bit_len)
}

/// Verifies that overlap carry preserves channel window lengths and tail samples.
#[test]
fn carry_transfers_overlap_and_rejects_mismatched_or_invalid_state() {
    let mut src = Decoder::new(2, 48_000);
    for c in 0..2 {
        src.channels[c].last_block_len = 256 >> c;
        for i in 0..FRAME_SAMPLES / 2 {
            let amp = if c == 0 { 0.5 } else { -0.125 };
            src.channels[c].ring[i] = (i as f32 / 40.0).sin() * amp;
        }
    }
    let saved = src.carry();
    assert_eq!(saved.window_len, [256, 128]);
    assert_eq!(saved.tail_pcm.len(), FRAME_SAMPLES);

    let mut dst = Decoder::new(2, 48_000);
    assert!(dst.resume(&saved));
    assert_eq!(
        (
            dst.channels[0].last_block_len,
            dst.channels[1].last_block_len
        ),
        (256, 128)
    );
    let (mut tail_a, mut tail_b) = (Vec::new(), Vec::new());
    src.flush(&mut tail_a);
    dst.flush(&mut tail_b);
    assert!(tail_a.iter().any(|&s| s != 0));
    assert!(tail_a.iter().zip(&tail_b).all(|(x, y)| x.abs_diff(*y) <= 1));

    assert!(!Decoder::new(1, 48_000).resume(&saved));
    let bad_block = OverlapState {
        window_len: [100, 256],
        ..saved
    };
    assert!(!Decoder::new(2, 48_000).resume(&bad_block));
}

/// Verifies rejected carry leaves existing decoder overlap untouched.
#[test]
fn invalid_carry_block_length_leaves_existing_decoder_untouched() {
    let mut dec = Decoder::new(2, 48_000);
    let good = OverlapState {
        window_len: [128, 256],
        tail_pcm: (0..FRAME_SAMPLES)
            .map(|idx| ((idx % 97) as i16) * 80)
            .collect(),
    };
    assert!(dec.resume(&good));
    let before = dec.carry();

    let malformed = OverlapState {
        window_len: [256, 96],
        tail_pcm: vec![2048; FRAME_SAMPLES],
    };
    assert!(!dec.resume(&malformed));
    assert_eq!(dec.carry(), before);
}

/// Verifies zero-length preceding frame stops successor scan.
#[test]
fn zero_length_frame_before_start_halts_successor_scan() {
    let mut zero_pkt = vec![0u8; PACKET_BYTES];
    write_msb_bits(&mut zero_pkt, 0, 32, pack_pkt_header(2, 0, 0));
    let start = PKT_HEADER_BITS + 100;
    write_msb_bits(&mut zero_pkt, start, FRAME_LEN_FIELD_BITS, 200);
    let f = read_frame(&zero_pkt, start).expect("valid frame at start");
    assert_eq!((f.bits, f.next), (200, None));
}

/// Verifies `0x7FFF` sentinel frame before start halts successor scan.
#[test]
fn sentinel_length_before_start_halts_successor_scan() {
    let mut sent_pkt = vec![0u8; PACKET_BYTES * 2];
    write_msb_bits(&mut sent_pkt, 0, 32, pack_pkt_header(3, 0, 0));
    write_msb_bits(&mut sent_pkt, PACKET_BITS, 32, pack_pkt_header(1, 0, 0));
    write_msb_bits(
        &mut sent_pkt,
        PKT_HEADER_BITS,
        FRAME_LEN_FIELD_BITS,
        FRAME_END_SENTINEL as u32,
    );
    write_msb_bits(
        &mut sent_pkt,
        PKT_HEADER_BITS + 64,
        FRAME_LEN_FIELD_BITS,
        40,
    );
    assert!(
        locate_successor_frame(&sent_pkt, PKT_HEADER_BITS + 64, PKT_HEADER_BITS + 104).is_none()
    );
    assert!(
        read_frame(&sent_pkt, PKT_HEADER_BITS + 64)
            .unwrap()
            .next
            .is_none()
    );
}

/// Verifies continuation packets with `frames == 0` are skipped when locating next frame.
#[test]
fn frame_crossing_continuation_packets_advances_to_next_nonempty_packet() {
    let mut buf = vec![0u8; 4 * PACKET_BYTES];
    write_msb_bits(&mut buf, 0, 32, pack_pkt_header(2, 0, 0));
    write_msb_bits(&mut buf, PACKET_BITS, 32, pack_pkt_header(0, 0x7FFF, 0));
    write_msb_bits(&mut buf, 2 * PACKET_BITS, 32, pack_pkt_header(0, 64, 0));
    write_msb_bits(&mut buf, 3 * PACKET_BITS, 32, pack_pkt_header(1, 0, 0));

    let second = PKT_HEADER_BITS + 16_000;
    write_msb_bits(&mut buf, PKT_HEADER_BITS, FRAME_LEN_FIELD_BITS, 16_000);
    let tail_bits = PACKET_BITS - second;
    let span_bits = tail_bits + (PACKET_BITS - PKT_HEADER_BITS) + 64;
    write_msb_bits(&mut buf, second, FRAME_LEN_FIELD_BITS, span_bits as u32);
    write_msb_bits(
        &mut buf,
        3 * PACKET_BITS + PKT_HEADER_BITS,
        FRAME_LEN_FIELD_BITS,
        100,
    );

    let f0 = read_frame(&buf, PKT_HEADER_BITS).unwrap();
    assert_eq!(f0.next, Some(second));
    let f1 = read_frame(&buf, second).unwrap();
    assert_eq!(f1.bits, span_bits);
    assert_eq!(f1.next, Some(3 * PACKET_BITS + PKT_HEADER_BITS));
    let final_next = read_frame(&buf, 3 * PACKET_BITS + PKT_HEADER_BITS)
        .unwrap()
        .next;
    assert!(final_next.is_none());
}

/// Verifies Stockham IMDCT matches direct cosine sum across standard subframe sizes.
#[test]
fn stockham_imdct_matches_direct_sum_on_subframe_sizes() {
    for len in [128usize, 256usize, 512usize] {
        let coeffs: Vec<f32> = (0..len).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
        let mut fast = vec![0.0f32; len];
        imdct_half(&coeffs, &mut fast, 1.0);
        let direct = reference_imdct_half(&coeffs, 1.0);
        for (got, want) in fast.iter().zip(&direct) {
            assert!(
                (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "len={len}: got {got}, direct {want}"
            );
        }
    }
}

/// Verifies Stockham IMDCT across non-cached power-of-two sizes (`2..=1024`) and empty slice.
#[test]
fn stockham_imdct_matches_direct_cosine_sum_across_all_power_of_two_sizes() {
    let mut rng = Prng(0x736F_6D65_7073_6575);
    for len in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        for _ in 0..4 {
            let input = rng.gen_coeffs(len);
            let scale = 2.0 / (len as f32) / 32768.0;
            let mut fast = vec![0.0f32; len];
            imdct_half(&input, &mut fast, scale);
            let direct = reference_imdct_half(&input, scale);
            for (got, want) in fast.iter().zip(&direct) {
                assert!(
                    (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                    "len={len}: got {got}, direct {want}"
                );
            }
        }
    }
    let mut empty = [];
    imdct_half(&[], &mut empty, 1.0);
}

/// Verifies cached Stockham plans match freshly constructed ones.
#[test]
fn cached_imdct_plans_match_freshly_built_tables() {
    for (cached, len) in cached_imdct_plans().iter().zip([128usize, 256, 512]) {
        let fresh = ImdctPlan::build(len);
        assert_eq!(cached.size, len);
        assert_eq!(cached.pre_rot, fresh.pre_rot);
        assert_eq!(cached.post_rot, fresh.post_rot);
        assert_eq!(cached.stage_twiddles, fresh.stage_twiddles);
    }
}

/// Verifies forward MDCT + half-IMDCT + sine-window overlap-add reconstructs the waveform.
#[test]
fn imdct_and_sine_overlap_perfectly_reconstruct_waveform() {
    let blk_n = 256usize;
    let waveform: Vec<f32> = (0..blk_n * 6)
        .map(|k| ((k as f32) * 0.05).sin() * 0.3)
        .collect();
    let win_val = |i: usize| (((i as f64) + 0.5) * PI / ((2 * blk_n) as f64)).sin();
    let half_win = build_sine_half_window(blk_n);
    let mut recon = vec![0.0f32; blk_n * 7];

    for blk in 0..5 {
        let base = blk * blk_n;
        let mdct_bins: Vec<f32> = (0..blk_n)
            .map(|k| {
                let acc: f64 = (0..2 * blk_n)
                    .map(|i| {
                        let t = (i as f64) + 0.5 + (blk_n as f64) * 0.5;
                        -f64::from(waveform[base + i])
                            * win_val(i)
                            * (PI / (blk_n as f64) * t * ((k as f64) + 0.5)).cos()
                    })
                    .sum();
                acc as f32
            })
            .collect();
        let dst = base + blk_n / 2;
        imdct_half(
            &mdct_bins,
            &mut recon[dst..dst + blk_n],
            2.0 / (blk_n as f32),
        );
        if blk > 0 {
            fold_sine_overlap(&mut recon[dst - blk_n / 2..dst + blk_n / 2], &half_win);
        }
    }

    for idx in blk_n..(5 * blk_n) {
        let diff = (recon[idx] - waveform[idx]).abs();
        assert!(
            diff < 1e-3,
            "idx={idx}: got {}, want {}",
            recon[idx],
            waveform[idx]
        );
    }
}

/// Verifies every two-level O(1) prefix table matches canonical binary search.
#[test]
fn two_level_huffman_tables_match_canonical_binary_search() {
    let bank = huffman_bank();
    let tables = [
        &bank.sf_delta,
        &bank.sf_run_level,
        &bank.coeff_rl[0],
        &bank.coeff_rl[1],
        &bank.vec4,
        &bank.vec2,
        &bank.vec1,
    ];
    let mut rng = Prng(0x9E37_79B9_7F4A_7C15);
    for tbl in tables {
        let mut queries = Vec::with_capacity(tbl.canonical.len() * 3 + 4096);
        for &(code, _, _) in &tbl.canonical {
            queries.push(code.wrapping_sub(1));
            queries.push(code);
            queries.push(code.wrapping_add(1));
        }
        for _ in 0usize..4096 {
            queries.push(rng.next_u64() as u32);
        }
        for q in queries {
            let idx = tbl.canonical.partition_point(|e| e.0 <= q) - 1;
            let (_, exp_len, exp_sym) = tbl.canonical[idx];
            let raw = q.to_be_bytes();
            let mut br = BitReader::new(&raw, 32);
            let sym = tbl.decode(&mut br);
            assert_eq!(
                (sym, br.position()),
                (exp_sym, usize::from(exp_len)),
                "q={q:#010x}"
            );
        }
    }
}

/// Verifies hand-assembled stereo frame matches pinned channel energy and sample checkpoints.
#[test]
fn pinned_stereo_frame_reproduces_exact_channel_energy_and_samples() {
    let (mut dec, frame, bits) = build_pinned_stereo_frame();
    let mut rendered = Vec::new();
    dec.decode(&frame, bits, &mut rendered).unwrap();
    rendered.clear();
    dec.decode(&frame, bits, &mut rendered).unwrap();
    assert_eq!(rendered.len(), 2 * FRAME_SAMPLES);

    let chan_energy = |ch: usize| -> i64 {
        rendered
            .iter()
            .skip(ch)
            .step_by(2)
            .map(|&s| i64::from(s).pow(2))
            .sum()
    };
    assert_eq!(chan_energy(0), 0);
    let want_energy = 1_250_019_378i64;
    let got_energy = chan_energy(1);
    assert!(
        (got_energy - want_energy).abs() <= want_energy / 1000,
        "got energy {got_energy}, pinned {want_energy}"
    );
    for (idx, want) in [
        (0, -5),
        (1, 9),
        (64, -10),
        (255, 1645),
        (256, 3816),
        (511, 12),
    ] {
        let got = rendered[2 * idx + 1];
        assert!(
            (i32::from(got) - want).abs() <= 2,
            "sample {idx}: got {got}, pinned {want}"
        );
    }
}

/// Verifies `packet()` rejects overflow indices and truncated headers.
#[test]
fn packet_header_rejects_overflow_and_short_slice() {
    let overflow_idx = (usize::MAX / PACKET_BYTES) + 1;
    assert!(packet(&[0u8; 4], overflow_idx).is_none());
    assert!(packet(&[0u8; 3], 0usize).is_none());
}

/// Verifies bulk byte copying matches bit-by-bit traversal across packet skip boundaries.
#[test]
fn bulk_copy_matches_bit_walker_across_interleaved_packet_edges() {
    let mut buf: Vec<u8> = (0..3 * PACKET_BYTES)
        .map(|i| (i.wrapping_mul(37).wrapping_add(11)) as u8)
        .collect();
    buf[..4].copy_from_slice(&pack_pkt_header(0, 0, 1).to_be_bytes());
    buf[PACKET_BYTES..2 * PACKET_BYTES].fill(0xEE);

    for boundary in [PKT_HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
        for bit_at in (boundary - 8)..=boundary {
            let mut bulk = PacketWalker::new(&buf, bit_at);
            let mut bits = PacketWalker::new(&buf, bit_at);
            let mut out = Vec::new();
            let bulk_ok = bulk.copy_bits_into(8, &mut out).is_some();
            let bit_val = bits.pull_bits(8).map(|v| v as u8);
            assert_eq!(bulk_ok.then(|| out[0]), bit_val, "bit_at={bit_at}");
            if bit_val.is_some() {
                assert_eq!(bulk.bit_pos, bits.bit_pos);
            }
        }
    }
}

/// Verifies multi-packet frame traversal, alignment, and trailing zero-padding.
#[test]
fn multi_packet_frame_walk_preserves_alignment_and_zero_tail_padding() {
    let mut buf = vec![0xFFu8; 2 * PACKET_BYTES];
    write_msb_bits(&mut buf, 0, 32, pack_pkt_header(2, 0, 0));
    write_msb_bits(&mut buf, PACKET_BITS, 32, pack_pkt_header(1, 48, 0));
    write_msb_bits(&mut buf, 32, 15, 100);
    write_msb_bits(&mut buf, 132, 15, 16_300);
    let third_pos = PACKET_BITS + 32 + 48;
    write_msb_bits(&mut buf, third_pos, 15, 60);

    let first = read_frame(&buf, 32).unwrap();
    assert_eq!(first.bits, 100);
    assert_eq!(first.next, Some(132));
    let second = read_frame(&buf, 132).unwrap();
    assert_eq!((second.bits, second.next), (16_300, Some(third_pos)));
    assert_eq!(second.data.len(), 16_300usize.div_ceil(8));
    assert_eq!(second.data.last(), Some(&0xF0));
    let third = read_frame(&buf, third_pos).unwrap();
    assert_eq!((third.bits, third.next), (60, None));
}

/// Verifies `read_frame_into` reuses buffer capacity and matches allocating `read_frame`.
#[test]
fn read_frame_into_reuses_capacity_and_matches_read_frame() {
    let mut two_pkts = vec![0u8; PACKET_BYTES * 2];
    write_msb_bits(&mut two_pkts, 0, 32, pack_pkt_header(2, 0, 0));
    write_msb_bits(&mut two_pkts, PACKET_BITS, 32, pack_pkt_header(1, 0, 0));
    write_msb_bits(&mut two_pkts, PKT_HEADER_BITS, FRAME_LEN_FIELD_BITS, 40);
    two_pkts[6] = 0xAB;
    write_msb_bits(
        &mut two_pkts,
        PKT_HEADER_BITS + 40,
        FRAME_LEN_FIELD_BITS,
        48,
    );
    two_pkts[12] = 0xCD;

    let mut reuse_buf = Vec::new();
    let m0 = read_frame_into(&two_pkts, PKT_HEADER_BITS, &mut reuse_buf).unwrap();
    let f0 = read_frame(&two_pkts, PKT_HEADER_BITS).unwrap();
    assert_eq!((m0.bits, m0.start, m0.next), (f0.bits, f0.start, f0.next));
    assert_eq!(reuse_buf, f0.data);

    let cap = reuse_buf.capacity();
    let m1 = read_frame_into(&two_pkts, m0.next.unwrap(), &mut reuse_buf).unwrap();
    let f1 = read_frame(&two_pkts, f0.next.unwrap()).unwrap();
    assert_eq!((m1.bits, m1.start, m1.next), (f1.bits, f1.start, f1.next));
    assert_eq!(reuse_buf, f1.data);
    assert_eq!(reuse_buf.capacity(), cap);
}

/// Verifies `read_frame_into` preallocates full frame capacity upfront and clears on truncation.
#[test]
fn read_frame_into_preallocates_upfront_even_on_truncation() {
    let mut truncated = vec![0u8; 8];
    write_msb_bits(&mut truncated, PKT_HEADER_BITS, FRAME_LEN_FIELD_BITS, 512);
    let req_bytes = 512usize.div_ceil(8);
    let mut small = vec![0x77u8; 40];
    assert!(small.capacity() < req_bytes && req_bytes - small.capacity() < small.capacity());
    assert!(read_frame_into(&truncated, PKT_HEADER_BITS, &mut small).is_none());
    assert!(small.is_empty());
    assert!(small.capacity() >= req_bytes);
}

/// Verifies an error in subframe 1 zeroes both current frame output and overlap tail.
#[test]
fn second_subframe_error_clears_frame_output_and_overlap_tail() {
    let bank = huffman_bank();
    let mut raw = vec![0u8; 64];
    let mut bw = BitWriter {
        dst: &mut raw,
        cursor: 0,
    };
    bw.emit(0, FRAME_LEN_FIELD_BITS);
    bw.emit(1, 1);
    bw.emit(1, 1);
    bw.emit(0, 1);
    bw.emit(1, 1);
    bw.emit(0, 1);
    bw.emit(0, 8);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(0, 1);
    bw.emit(1, 1);
    bw.emit(1, 1);
    bw.emit(0, floor_log2(256usize.div_ceil(4)) + 1);
    bw.emit(20, 6);

    let mut dec = Decoder::new(1, 48_000);
    let band_cnt = dec.bands.band_counts[1] as u32;
    bw.emit(0, 2);
    bw.emit(u32::MAX, band_cnt);
    let &(nz_code, nz_len, _) = bank.coeff_rl[0]
        .canonical
        .iter()
        .find(|e| e.2 == 2)
        .unwrap();
    let &(end_code, end_len, _) = bank.coeff_rl[0]
        .canonical
        .iter()
        .find(|e| e.2 == 1)
        .unwrap();
    bw.emit(0, 1);
    bw.emit(nz_code >> (32 - nz_len), u32::from(nz_len));
    bw.emit(1, 1);
    bw.emit(end_code >> (32 - end_len), u32::from(end_len));
    bw.emit(0, 1);
    bw.emit(1, 1);
    let bit_len = bw.cursor + 8;
    write_msb_bits(&mut raw, 0, FRAME_LEN_FIELD_BITS, bit_len as u32);

    let mut decoded = Vec::new();
    assert!(dec.decode(&raw, bit_len, &mut decoded).is_err());
    assert_eq!(dec.channels[0].sf_cursor, 1);
    assert_eq!(dec.channels[0].last_block_len, 256);
    assert_eq!(decoded.len(), FRAME_SAMPLES);
    assert!(decoded.iter().all(|&s| s == 0));

    decoded.clear();
    dec.flush(&mut decoded);
    assert_eq!(decoded.len(), FRAME_SAMPLES / 2);
    assert!(decoded.iter().all(|&s| s == 0));

    let mut primed = Decoder::new(1, 48_000);
    primed.channels[0].ring[..FRAME_SAMPLES / 2].fill(0.5);
    decoded.clear();
    assert!(primed.decode(&raw, bit_len, &mut decoded).is_err());
    assert!(decoded.iter().all(|&s| s == 0));
}

/// Verifies fuzzed and bit-flipped packet streams terminate cleanly with bounded frame walks.
#[test]
fn fuzzed_packets_and_corrupted_streams_terminate_with_exact_frame_counts() {
    let mut rng = Prng(0x2545_F491_4F6C_DD1D);
    for case in 0..60 {
        let pkts = 1 + (case % 4);
        let skew = [0u8, 0, 1, 2][(case / 3) % 4];
        let (mut stream, expected_frames) = match case % 3 {
            0 => (rng.gen_bytes(pkts * PACKET_BYTES, skew), 0),
            _ => synth_packet_stream(&mut rng, pkts, skew),
        };
        if case % 3 == 2 {
            for _ in 0..1 + rng.next_range(3) {
                let p = rng.next_range(pkts);
                write_msb_bits(&mut stream, p * PACKET_BITS, 32, rng.next_u64() as u32);
            }
            for _ in 0..rng.next_range(16) {
                let bit = rng.next_range(stream.len() * 8);
                stream[bit >> 3] ^= 0x80 >> (bit & 7);
            }
        }
        let max_frames = stream.len() * 8 / 16;
        for ch in [1usize, 2] {
            let mut dec = Decoder::new(ch, 48_000);
            let frame_stride = FRAME_SAMPLES * ch;
            let mut samples = Vec::new();
            let mut seen = 0usize;
            let mut cursor =
                packet(&stream, 0).map(|h| PKT_HEADER_BITS + h.first_frame_bit as usize);
            while let Some(frame) = cursor.and_then(|pos| read_frame(&stream, pos)) {
                seen += 1;
                assert!(
                    seen <= max_frames && frame.next.is_none_or(|nxt| nxt > frame.start),
                    "case={case}"
                );
                let _ = dec.decode(&frame.data, frame.bits, &mut samples);
                assert_eq!(samples.len(), seen * frame_stride, "case={case}");
                cursor = frame.next;
            }
            if case % 3 == 1 {
                assert_eq!(seen, expected_frames, "case={case}");
            }
            dec.flush(&mut samples);
            assert_eq!(samples.len(), seen * frame_stride + frame_stride / 2);
        }
    }
}

/// Verifies random frames at all supported sample rates emit exact frame lengths.
#[test]
fn random_frames_across_all_rates_emit_full_frame() {
    let mut rng = Prng(0x9E37_79B9_7F4A_7C15);
    for ch in [1usize, 2] {
        for rate in [24_000u32, 32_000, 44_100, 48_000] {
            let mut dec = Decoder::new(ch, rate);
            let mut samples = Vec::new();
            for iter in 0usize..48 {
                let data = rng.gen_bytes((iter * 89) % 4096, [0, 0, 1, 2][iter % 4]);
                let bits = if iter % 2 == 0 {
                    data.len() * 8
                } else {
                    rng.next_range(data.len() * 8 + 1)
                };
                samples.clear();
                let _ = dec.decode(&data, bits, &mut samples);
                assert_eq!(samples.len(), FRAME_SAMPLES * ch);
                if (iter & 15) == 15 {
                    dec.reset();
                }
            }
            samples.clear();
            dec.flush(&mut samples);
            assert_eq!(samples.len(), FRAME_SAMPLES / 2 * ch);
        }
    }
}

/// Verifies oversized bit limits up to `usize::MAX` terminate without spinning.
#[test]
fn oversized_bit_limits_terminate_cleanly_without_spinning() {
    let mut rng = Prng(0xD1B5_4A32_D192_ED03);
    for ch in [1usize, 2] {
        let mut dec = Decoder::new(ch, 48_000);
        let mut samples = Vec::new();
        for iter in 0usize..48 {
            let len = [0usize, 1, 2, 3, 5, 8, 40, 300][iter % 8];
            let data = rng.gen_bytes(len, [0, 0, 1, 2][(iter / 8) % 4]);
            let huge_bits = match iter % 3 {
                0 => data.len() * 8 + 1 + rng.next_range(1 << 16),
                1 => usize::MAX / 2 + rng.next_range(1 << 20),
                2 => usize::MAX,
                _ => unreachable!(),
            };
            samples.clear();
            let _ = dec.decode(&data, huge_bits, &mut samples);
            assert_eq!(samples.len(), FRAME_SAMPLES * ch);
        }
    }
}

/// Verifies extreme bit offsets and packet indices never panic or overflow.
#[test]
fn extreme_bit_offsets_and_packet_indices_stay_within_bounds() {
    let mut rng = Prng(0x6A09_E667_F3BC_C908);
    for iter in 0usize..24 {
        let pkts = 1 + (iter % 3);
        let stream = rng.gen_bytes(pkts * PACKET_BYTES, [0, 0, 1, 2][iter % 4]);
        let total_bits = stream.len() * 8;
        let near_max = usize::MAX - (PACKET_BITS - 1);
        let mut probes = vec![
            0usize,
            1,
            PKT_HEADER_BITS - 1,
            PKT_HEADER_BITS,
            PACKET_BITS - FRAME_LEN_FIELD_BITS as usize,
            PACKET_BITS.saturating_sub(1),
            PACKET_BITS,
            total_bits - 1,
            total_bits,
            total_bits + 1,
            usize::MAX >> 1,
            near_max,
            usize::MAX,
        ];
        probes.extend((0..32).map(|_| rng.next_range(total_bits)));
        for start in probes {
            if let Some(frame) = read_frame(&stream, start) {
                let valid_range = (FRAME_LEN_FIELD_BITS as usize + 1)..FRAME_END_SENTINEL;
                assert!(valid_range.contains(&frame.bits));
                assert_eq!(frame.data.len(), (frame.bits + 7) >> 3);
                if let Some(nxt) = frame.next {
                    assert!(nxt > start && (nxt >> 3) < stream.len());
                }
            }
        }
        for idx in [0, pkts - 1, pkts, usize::MAX / PACKET_BYTES, usize::MAX] {
            assert_eq!(packet(&stream, idx).is_some(), idx < pkts);
        }
    }
}

/// Release benchmark for Stockham IMDCT across all 3 XMA subframe sizes.
#[test]
#[ignore = "manual benchmark"]
fn bench_stockham_imdct() {
    let mut rng = Prng(0x1234_5678_9ABC_DEF0);
    for size in [128usize, 256usize, 512usize] {
        let corpus: Vec<Vec<f32>> = (0..64).map(|_| rng.gen_coeffs(size)).collect();
        let mut dst = vec![0.0f32; size];
        let rounds = 20_000usize;
        let mut best_ns = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            for step in 0..rounds {
                imdct_half(hint::black_box(&corpus[step & 63]), &mut dst, 1.0f32);
                hint::black_box(&dst);
            }
            best_ns = best_ns.min(started.elapsed().as_secs_f64() * 1e9 / (rounds as f64));
        }
        println!("xma stockham imdct size={size}: {best_ns:.0} ns/call");
    }
}

/// Release benchmark for packet extraction and full stereo XMA frame decoding.
#[test]
#[ignore = "manual benchmark"]
fn bench_xma_pipeline() {
    let mut rng = Prng(0x9E37_79B9_7F4A_7C15);
    let (stream, total) = synth_packet_stream(&mut rng, 64, 0);
    let start = PKT_HEADER_BITS + packet(&stream, 0).unwrap().first_frame_bit as usize;
    let mut frame_buf = Vec::with_capacity(PACKET_BYTES);
    let walk_iters = 400usize;
    let mut min_walk_ns = f64::MAX;
    for _ in 0..5 {
        let started = Instant::now();
        for _ in 0..walk_iters {
            let mut pos = Some(start);
            let mut cnt = 0usize;
            while let Some(meta) = pos.and_then(|p| read_frame_into(&stream, p, &mut frame_buf)) {
                hint::black_box(frame_buf.len());
                cnt += 1;
                pos = meta.next;
            }
            assert_eq!(cnt, total);
        }
        min_walk_ns =
            min_walk_ns.min(started.elapsed().as_secs_f64() * 1e9 / ((walk_iters * total) as f64));
    }

    let (mut dec, frame, bits) = build_pinned_stereo_frame();
    let mut decoded = Vec::with_capacity(2 * FRAME_SAMPLES);
    dec.decode(&frame, bits, &mut decoded).unwrap();
    let dec_iters = 10_000usize;
    let mut min_dec_ns = f64::MAX;
    for _ in 0..5 {
        let started = Instant::now();
        for _ in 0..dec_iters {
            decoded.clear();
            let _ = dec.decode(hint::black_box(&frame), bits, &mut decoded);
            hint::black_box(&decoded);
        }
        min_dec_ns = min_dec_ns.min(started.elapsed().as_secs_f64() * 1e9 / (dec_iters as f64));
    }
    println!("xma: read_frame_into {min_walk_ns:.1} ns/frame | decode {min_dec_ns:.0} ns/frame");
}

/// External stream verification driven by `PEGASUS_XMA_STREAMS=<dir>`.
#[test]
#[ignore = "requires external stream dumps"]
fn verify_external_xma_dumps() {
    let root = std::env::var("PEGASUS_XMA_STREAMS").expect("PEGASUS_XMA_STREAMS");
    let mut failures = 0u32;
    let mut checked = 0u32;
    for item in std::fs::read_dir(root).unwrap() {
        let file_path = item.unwrap().path();
        if file_path.extension().is_none_or(|ext| ext != "xma") {
            continue;
        }
        checked += 1;
        let raw = std::fs::read(&file_path).unwrap();
        let header_total: u32 = (0..raw.len() / PACKET_BYTES)
            .map(|idx| packet(&raw, idx).unwrap().frames)
            .sum();
        let ctx_bytes = std::fs::read(file_path.with_extension("ctx")).unwrap();
        let word1 = u32::from_le_bytes(ctx_bytes[4..8].try_into().unwrap());
        let rate = [24_000, 32_000, 44_100, 48_000][((word1 >> 27) & 3) as usize];
        let ch = 1 + ((word1 >> 29) & 1) as usize;
        let mut dec = Decoder::new(ch, rate);
        let mut decoded = Vec::new();
        let mut scratch = Vec::with_capacity(PACKET_BYTES);
        let mut walked = 0u32;
        let mut errors = 0u32;
        let mut peak = 0i16;
        let mut pos = Some(PKT_HEADER_BITS + packet(&raw, 0).unwrap().first_frame_bit as usize);
        while let Some(meta) = pos.and_then(|bit| read_frame_into(&raw, bit, &mut scratch)) {
            decoded.clear();
            errors += u32::from(dec.decode(&scratch, meta.bits, &mut decoded).is_err());
            for &s in &decoded {
                peak = peak.max(s.saturating_abs());
            }
            walked += 1;
            pos = meta.next;
        }
        println!(
            "{}: {} pkts, header={header_total}, walked={walked}, err={errors}, peak={peak}",
            file_path.display(),
            raw.len() / PACKET_BYTES
        );
        if walked != header_total || errors > 0 {
            failures += 1;
        }
    }
    assert!(checked > 0);
    assert_eq!(failures, 0);
}

/// External reference-decoder SNR check driven by `PEGASUS_XMA_REFERENCE=<dir>`.
#[test]
#[ignore = "requires external reference PCM files"]
fn verify_external_reference_snr() {
    let dir = std::path::PathBuf::from(
        std::env::var("PEGASUS_XMA_REFERENCE").expect("PEGASUS_XMA_REFERENCE"),
    );
    for (stem, ch) in [("mono", 1usize), ("stereo", 2)] {
        let raw = std::fs::read(dir.join(format!("{stem}.xmadata"))).unwrap();
        let ref_bytes = std::fs::read(dir.join(format!("{stem}.ref"))).unwrap();
        let ref_pcm: Vec<i16> = ref_bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        let mut dec = Decoder::new(ch, 48_000);
        let mut decoded = Vec::new();
        let mut scratch = Vec::with_capacity(PACKET_BYTES);
        let mut bad_frames = 0usize;
        let mut pos = Some(PKT_HEADER_BITS + packet(&raw, 0).unwrap().first_frame_bit as usize);
        while let Some(meta) = pos.and_then(|bit| read_frame_into(&raw, bit, &mut scratch)) {
            bad_frames += usize::from(dec.decode(&scratch, meta.bits, &mut decoded).is_err());
            pos = meta.next;
        }
        let mut best_sq = f64::INFINITY;
        let mut best_lag = 0usize;
        for d in 0..(2048 / ch) {
            let count = ref_pcm.len().min(decoded.len().saturating_sub(d * ch));
            let sq: f64 = (0..count)
                .map(|i| (f64::from(decoded[d * ch + i]) - f64::from(ref_pcm[i])).powi(2))
                .sum();
            if sq < best_sq {
                best_sq = sq;
                best_lag = d;
            }
        }
        let sig_energy: f64 = ref_pcm.iter().map(|&s| f64::from(s).powi(2)).sum();
        let snr_db = 10.0 * (sig_energy / best_sq.max(1.0)).log10();
        println!(
            "{stem}: {} samples, err={bad_frames}, lag={best_lag}, snr={snr_db:.1} dB",
            decoded.len() / ch
        );
        assert_eq!(bad_frames, 0);
        assert!(snr_db > 40.0);
    }
}
