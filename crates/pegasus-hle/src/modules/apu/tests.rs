//! Unit tests covering `xapu.dll` Opus decode, rate conversion, unaligned I/O,
//! async worker sharding, and `xapu.h` console ABI struct layouts.

use core::ptr::{null, null_mut};
use std::f32::consts::TAU;
use std::thread;
use std::time::{Duration, Instant};

use opus_pure::{Application as OpusApp, OpusDecoder, OpusEncoder as TestEncoder};

use super::resampler::{MAX_OPUS_FRAMES, OpusScratch, PITCH_MAX, PITCH_MIN, RateConverter};
use super::*;

fn cmd_hdr(kind: u32, stream: u32) -> CommandId {
    CommandId {
        context: 0xABCD_1234,
        options: 0,
        sequence: 11,
        stream,
        kind,
    }
}

fn make_activate(stream: u32, channels: u32, start_pitch: f32) -> Activate {
    Activate {
        processing: null_mut(),
        processing_length: 0,
        start_pitch,
        init: null(),
        init_length: 0,
        channels,
        id: cmd_hdr(OP_ACTIVATE, stream),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_process(
    id: CommandId,
    target_pitch: f32,
    frame_count: u32,
    input: *const u8,
    input_length: u32,
    output: *mut u8,
    output_length: u32,
) -> Process {
    Process {
        output,
        output_length,
        input,
        input_length,
        frame_count,
        first_frame: 0,
        target_pitch,
        pitch_ramp: 0.0f32,
        id,
    }
}

fn empty_connect_out() -> ConnectOutput {
    ConnectOutput {
        result_event: null_mut(),
        memory: null_mut(),
    }
}

fn make_connect_cfg(
    mode: u32,
    streams: u32,
    per_stream: u32,
    slab_bytes: u32,
    block_frames: u32,
    options: u32,
) -> ConnectInput {
    ConnectInput {
        options,
        frames_per_output: block_frames,
        memory: slab_bytes,
        commands_per_stream: per_stream,
        streams,
        process: mode,
    }
}

fn open_test_conn(mode: u32, block_frames: u32, options: u32) -> (*mut Connection, *mut u8) {
    let cfg = make_connect_cfg(mode, 2, 4, 256 * 1024, block_frames, options);
    let mut out = empty_connect_out();
    let mut conn = null_mut();
    assert_eq!(XApuConnect(&cfg, &mut out, &mut conn), S_OK);
    (conn, out.memory.cast())
}

fn dequeue_blocking(handle: *mut Connection) -> ApuResult {
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut slot = std::mem::MaybeUninit::<ApuResult>::zeroed();
    loop {
        let hr = XApuDequeueResult(handle, slot.as_mut_ptr());
        if hr == S_OK {
            // SAFETY: `XApuDequeueResult` wrote a complete `ApuResult`.
            return unsafe { slot.assume_init() };
        }
        assert_eq!(hr, PENDING_RESULTS, "unexpected dequeue error {hr:#x}");
        assert!(Instant::now() < deadline, "timed out awaiting APU result");
        thread::yield_now();
    }
}

fn wait_for_ready_results(handle: *mut Connection, expected: u32) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while XApuGetResultCount(handle, null_mut()) < expected {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {expected} results"
        );
        thread::yield_now();
    }
}

fn submit_and_wait(handle: *mut Connection, cmd: *const CommandId) -> ApuResult {
    assert_eq!(XApuEnqueueCommand(handle, cmd, null_mut()), S_OK);
    dequeue_blocking(handle)
}

fn encode_sine_opus(channels: usize, freq_l: f32, freq_r: f32) -> Vec<u8> {
    let pcm: Vec<f32> = if channels == 1 {
        (0..960)
            .map(|i| ((i as f32) * freq_l * TAU / 48_000.0).sin() * 0.45)
            .collect()
    } else {
        (0..960)
            .flat_map(|i| {
                let t = (i as f32) * TAU / 48_000.0;
                [(t * freq_l).sin() * 0.5, (t * freq_r).sin() * 0.25]
            })
            .collect()
    };
    let mut enc = TestEncoder::new(48_000, channels, OpusApp::Audio).unwrap();
    let mut encoded = [0u8; 1500];
    let n = enc.encode(&pcm, 960, &mut encoded).unwrap();
    encoded[..n].to_vec()
}

/// Verifies linear pitch converter ratios, ramping, and pitch clamping.
#[test]
fn rate_converter_handles_unity_decimation_interpolation_ramps_and_clamps() {
    let mut rc = RateConverter::new(1, 1.0);
    rc.input.data.extend((0..100).map(|i| i as f32));
    assert_eq!(rc.convert(1.0, 0.0), 99);
    assert_eq!(
        rc.ready_out.iter().copied().collect::<Vec<_>>(),
        (0..99).map(|i| i as f32).collect::<Vec<_>>()
    );

    let mut rc2 = RateConverter::new(2, 2.0);
    rc2.input
        .data
        .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
    rc2.convert(2.0, 0.0);
    assert_eq!(rc2.ready_out.len() / 2, 100);
    assert_eq!((rc2.ready_out[2], rc2.ready_out[3]), (2.0, -2.0));

    let mut rc_half = RateConverter::new(1, 0.5);
    rc_half.input.data.extend([0.0, 1.0, 2.0]);
    rc_half.convert(0.5, 0.0);
    assert_eq!(
        rc_half.ready_out.iter().copied().collect::<Vec<_>>(),
        [0.0, 0.5, 1.0, 1.5]
    );

    let mut rc_ramp = RateConverter::new(1, 1.0);
    rc_ramp.input.data.extend(std::iter::repeat_n(0.0, 50));
    rc_ramp.convert(1.5, 0.01);
    assert!((rc_ramp.pitch - 1.4).abs() < 0.02 || rc_ramp.pitch == 1.5);
    rc_ramp.input.data.extend(std::iter::repeat_n(0.0, 500));
    rc_ramp.convert(1.5, 0.01);
    assert_eq!(rc_ramp.pitch, 1.5);

    assert_eq!(RateConverter::new(1, 20.0).pitch, PITCH_MAX);
    assert_eq!(RateConverter::new(1, 0.01).pitch, PITCH_MIN);
    assert_eq!(RateConverter::new(1, f32::NAN).pitch, 1.0);
}

/// Verifies `SampleFifo` compacts prefix lazily without reallocating.
#[test]
fn sample_fifo_compacts_prefix_lazily_without_reallocating() {
    let mut rc = RateConverter::new(2, 1.0);
    for i in 0..8 {
        rc.input.append_interleaved(&[i as f32, -(i as f32)]);
    }
    let orig_cap = rc.input.data.capacity();
    assert_eq!(rc.convert(1.0, 0.0), 7);
    assert_eq!(rc.input.head, 0);
    assert_eq!(rc.input.queued_frames(2), 1);
    assert_eq!(rc.input.readable(), &[7.0, -7.0]);
    assert_eq!(rc.input.data.capacity(), orig_cap);

    for i in 8..20 {
        rc.input.append_interleaved(&[i as f32, -(i as f32)]);
    }
    rc.input.advance_frames(2, 2);
    assert_eq!(rc.input.head, 4);
    assert_eq!(rc.input.queued_frames(2), 11);
    rc.input.maybe_compact();
    assert_eq!(rc.input.head, 4);

    rc.reset_state();
    assert_eq!((rc.input.head, rc.input.queued_frames(2)), (0, 0));
    assert!(rc.ready_out.is_empty());
}

/// Verifies `OpusScratch` keeps its buffer allocation stable across packets.
#[test]
fn opus_scratch_retains_allocation_across_packets() {
    let pkt = encode_sine_opus(1, 330.0, 330.0);
    let mut dec = OpusDecoder::new(48_000, 1).unwrap();
    let mut scratch = OpusScratch::new();
    assert_eq!(
        scratch.decode_slice(&mut dec, &pkt, 0, 960).unwrap().len(),
        960
    );
    let (cap0, ptr0) = (scratch.pcm.capacity(), scratch.pcm.as_ptr());
    assert!(cap0 >= MAX_OPUS_FRAMES);
    assert_eq!(
        scratch.decode_slice(&mut dec, &pkt, 16, 128).unwrap().len(),
        128
    );
    assert_eq!((scratch.pcm.capacity(), scratch.pcm.as_ptr()), (cap0, ptr0));
}

/// Verifies float PCM conversion emits fixed blocks and flushes partial tails.
#[test]
fn pcm_resampling_chunks_and_flushes_both_interleaved_and_planar_outputs() {
    let bad_cfg = make_connect_cfg(MODE_PCM_SRC, 1, 1, 0x1000, 300, 0);
    let mut out_cfg = empty_connect_out();
    let mut bad_conn = null_mut();
    assert_eq!(
        XApuConnect(&bad_cfg, &mut out_cfg, &mut bad_conn),
        E_INVALIDARG
    );

    for planar in [false, true] {
        for out_off in [0x1_0000usize, 0x1_2000] {
            let opts = if planar { CONN_OPT_PLANAR_OUT } else { 0 };
            let (conn, slab) = open_test_conn(MODE_PCM_SRC, 256, opts);
            let act = make_activate(0, 2, 1.0);
            assert_eq!(
                { submit_and_wait(conn, (&raw const act).cast()).error },
                S_OK
            );

            let in_frames = 200usize;
            let stereo: Vec<f32> = (0..in_frames)
                .flat_map(|i| [i as f32, -(i as f32)])
                .collect();
            // SAFETY: inside allocated 256 KiB slab.
            unsafe {
                std::ptr::copy_nonoverlapping(stereo.as_ptr().cast::<u8>(), slab, stereo.len() * 4);
            }
            let out_ptr = slab.wrapping_add(out_off);
            let req = make_process(
                cmd_hdr(OP_PROCESS, 0),
                1.0,
                in_frames as u32,
                slab,
                (stereo.len() * 4) as u32,
                out_ptr,
                2048,
            );

            let r1 = submit_and_wait(conn, (&raw const req).cast());
            assert_eq!(
                {
                    (
                        r1.error,
                        r1.frames,
                        r1.state & STATE_NEED_INPUT,
                        r1.state_data & 0xFFFF,
                    )
                },
                (S_OK, 0, STATE_NEED_INPUT, 199)
            );

            let r2 = submit_and_wait(conn, (&raw const req).cast());
            assert_eq!(
                {
                    (
                        r2.frames,
                        r2.state & STATE_OUTPUT_READY,
                        r2.state_data & 0xFFFF,
                    )
                },
                (256, STATE_OUTPUT_READY, 143)
            );
            // SAFETY: 512 f32s written at `out_ptr`.
            let out_floats = unsafe { std::slice::from_raw_parts(out_ptr.cast::<f32>(), 512) };
            for idx in [0usize, 1, 199, 200, 255] {
                let pair = if planar {
                    (out_floats[idx], out_floats[256 + idx])
                } else {
                    (out_floats[2 * idx], out_floats[2 * idx + 1])
                };
                let v = (idx % 200) as f32;
                assert_eq!(pair, (v, -v));
            }

            let mut flush_req = req;
            flush_req.id.options = CMD_OPT_FLUSH;
            flush_req.input_length = 0;
            let r3 = submit_and_wait(conn, (&raw const flush_req).cast());
            assert_eq!({ r3.frames }, 143);
            assert_eq!(XApuDisconnect(conn), S_OK);
        }
    }
}

/// Verifies `DECODE_CONVERT_OPUS` at 2.0x pitch produces one 480-frame block.
#[test]
fn opus_src_double_pitch_emits_full_output_block() {
    let pkt = encode_sine_opus(1, 440.0, 440.0);
    for max_frames in [960u32, u32::MAX] {
        let (conn, slab) = open_test_conn(MODE_OPUS_SRC, 480, 0);
        let act = make_activate(1, 1, 2.0);
        assert_eq!(
            { submit_and_wait(conn, (&raw const act).cast()).error },
            S_OK
        );
        // SAFETY: inside slab.
        unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), slab, pkt.len()) };
        let req = make_process(
            cmd_hdr(OP_PROCESS, 1),
            2.0,
            max_frames,
            slab,
            pkt.len() as u32,
            slab.wrapping_add(0x1_2000),
            1920,
        );
        let res = submit_and_wait(conn, (&raw const req).cast());
        assert_eq!({ (res.error, res.frames, res.pitch) }, (S_OK, 480, 2.0));
        assert_eq!(XApuDisconnect(conn), S_OK);
    }
}

/// Verifies zero-length drain/flush commands never synthesize Opus PLC frames.
#[test]
fn opus_src_empty_input_drains_and_flushes_without_plc() {
    let pkt = encode_sine_opus(1, 520.0, 520.0);
    let (conn, slab) = open_test_conn(MODE_OPUS_SRC, 256, 0);
    let act = make_activate(0, 1, 1.0);
    assert_eq!(
        { submit_and_wait(conn, (&raw const act).cast()).error },
        S_OK
    );
    // SAFETY: inside slab.
    unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), slab, pkt.len()) };

    let mut req = make_process(
        cmd_hdr(OP_PROCESS, 0),
        1.0,
        4096,
        slab,
        pkt.len() as u32,
        slab.wrapping_add(0x1_4000),
        1024,
    );
    let r0 = submit_and_wait(conn, (&raw const req).cast());
    let rem0 = ({ r0.state_data } & 0xFFFF) as u32;
    assert_eq!({ (r0.error, r0.frames) }, (S_OK, 256));
    assert_ne!({ r0.state } & STATE_MORE_OUTPUT, 0);
    assert!(rem0 >= 512);

    let mut drain = req;
    drain.input = null();
    drain.input_length = 0;
    let r1 = submit_and_wait(conn, (&raw const drain).cast());
    let rem1 = ({ r1.state_data } & 0xFFFF) as u32;
    assert_eq!({ (r1.error, r1.frames, rem1) }, (S_OK, 256, rem0 - 256));

    drain.input = slab;
    let r2 = submit_and_wait(conn, (&raw const drain).cast());
    let rem2 = ({ r2.state_data } & 0xFFFF) as u32;
    assert_eq!({ (r2.error, r2.frames, rem2) }, (S_OK, 256, rem1 - 256));

    drain.id.options = CMD_OPT_FLUSH;
    drain.input = null();
    let r3 = submit_and_wait(conn, (&raw const drain).cast());
    assert_eq!(
        { (r3.error, r3.frames, r3.state_data & 0xFFFF) },
        (S_OK, rem2, 0)
    );

    req.input = null();
    req.input_length = 8;
    assert_eq!(
        { submit_and_wait(conn, (&raw const req).cast()).error },
        E_INVALIDARG
    );
    assert_eq!(XApuDisconnect(conn), S_OK);
}

/// Verifies `OP_RESET` honors `CMD_OPT_DECODER_ONLY` versus full resampler reset.
#[test]
fn reset_command_preserves_or_clears_resampler_per_option_flag() {
    let pkt = encode_sine_opus(1, 440.0, 440.0);
    let (conn, slab) = open_test_conn(MODE_OPUS_SRC, 256, 0);
    let act = make_activate(0, 1, 1.0);
    assert_eq!(
        { submit_and_wait(conn, (&raw const act).cast()).error },
        S_OK
    );
    // SAFETY: inside slab.
    unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), slab, pkt.len()) };

    let req = make_process(
        cmd_hdr(OP_PROCESS, 0),
        1.5,
        4096,
        slab,
        pkt.len() as u32,
        slab.wrapping_add(0x1_0000),
        1024,
    );
    let r0 = submit_and_wait(conn, (&raw const req).cast());
    assert_eq!({ r0.pitch }, 1.5);

    let mut dec_only = cmd_hdr(OP_RESET, 0);
    dec_only.options = CMD_OPT_DECODER_ONLY;
    assert_eq!({ submit_and_wait(conn, &dec_only).error }, S_OK);

    let mut drain = req;
    drain.input = null();
    drain.input_length = 0;
    let r_after_dec_only = submit_and_wait(conn, (&raw const drain).cast());
    assert_eq!({ r_after_dec_only.pitch }, 1.5);

    let full_reset = cmd_hdr(OP_RESET, 0);
    assert_eq!({ submit_and_wait(conn, &full_reset).error }, S_OK);
    let r_after_full = submit_and_wait(conn, (&raw const drain).cast());
    assert_eq!({ (r_after_full.frames, r_after_full.pitch) }, (0, 1.0));
    assert_eq!(XApuDisconnect(conn), S_OK);
}

/// Verifies full title-style `DECODE_OPUS` queue lifecycle and stream validation.
#[test]
fn title_opus_queue_limits_and_stream_lifecycle() {
    assert_eq!(size_of::<ApuResult>(), 80);
    let cfg = make_connect_cfg(MODE_OPUS_DECODE, 256, 2, 0x10_4000, 0, 1);
    let mut out_cfg = empty_connect_out();
    let mut conn = null_mut();
    assert_eq!(XApuConnect(&cfg, &mut out_cfg, &mut conn), S_OK);
    let slab = out_cfg.memory.cast::<u8>();

    let act = make_activate(3, 2, 1.0);
    assert_eq!(
        XApuEnqueueCommand(conn, (&raw const act).cast(), null_mut()),
        S_OK
    );

    let pkt = encode_sine_opus(2, 440.0, 440.0);
    // SAFETY: inside slab.
    unsafe { std::ptr::copy_nonoverlapping(pkt.as_ptr(), slab, pkt.len()) };
    let proc_req = make_process(
        cmd_hdr(OP_PROCESS, 3),
        1.0,
        960,
        slab,
        pkt.len() as u32,
        slab.wrapping_add(0x1_4000),
        0xF00 * 2,
    );
    let mut enqueued = 0u32;
    assert_eq!(
        XApuEnqueueCommand(conn, (&raw const proc_req).cast(), &mut enqueued),
        S_OK
    );
    assert_eq!(enqueued, 2);
    assert_eq!(
        XApuEnqueueCommand(conn, (&raw const proc_req).cast(), &mut enqueued),
        APU_E_QUEUE_FULL
    );
    wait_for_ready_results(conn, 2);
    assert_eq!(XApuGetResultCount(conn, null_mut()), 2);

    let r_act = dequeue_blocking(conn);
    assert_eq!(
        { (r_act.id.kind, r_act.error, r_act.id.context) },
        (OP_ACTIVATE, S_OK, 0xABCD_1234)
    );
    let r_dec = dequeue_blocking(conn);
    assert_eq!(
        {
            (
                r_dec.id.kind,
                r_dec.error,
                r_dec.frames,
                r_dec.output_length,
            )
        },
        (OP_PROCESS, S_OK, 960, 960 * 8)
    );
    // SAFETY: 960 stereo f32 frames written at `slab + 0x14000`.
    let pcm =
        unsafe { std::slice::from_raw_parts(slab.wrapping_add(0x1_4000).cast::<f32>(), 1920) };
    let power: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
    assert!(power > 0.01);

    let mut empty_slot = std::mem::MaybeUninit::<ApuResult>::zeroed();
    assert_eq!(
        XApuDequeueResult(conn, empty_slot.as_mut_ptr()),
        PENDING_RESULTS
    );
    let mut completed = 0u32;
    assert_eq!(XApuGetResultCount(conn, &mut completed), 0);
    assert_eq!(completed, 2);

    let mut inactive = proc_req;
    inactive.id.stream = 4;
    assert_eq!(
        { submit_and_wait(conn, (&raw const inactive).cast()).error },
        APU_E_INVALID_STREAM
    );
    assert_eq!(XApuDisconnect(conn), S_OK);
}

/// Verifies unaligned interleaved and planar outputs match aligned output bit-for-bit.
#[test]
fn unaligned_interleaved_and_planar_outputs_match_aligned_bit_for_bit() {
    let stereo_pkt = encode_sine_opus(2, 440.0, 880.0);
    for opts in [0u32, CONN_OPT_PLANAR_OUT] {
        let (h, mem) = open_test_conn(MODE_OPUS_DECODE, 0, opts);
        for bad_ch in [0u32, 3, u32::MAX] {
            let bad_act = make_activate(0, bad_ch, 1.0);
            assert_eq!(
                { submit_and_wait(h, (&raw const bad_act).cast()).error },
                E_INVALIDARG
            );
        }
        for st in [0u32, 1] {
            let good_act = make_activate(st, 2, 1.0);
            assert_eq!(
                { submit_and_wait(h, (&raw const good_act).cast()).error },
                S_OK
            );
        }
        // SAFETY: inside slab.
        unsafe { std::ptr::copy_nonoverlapping(stereo_pkt.as_ptr(), mem, stereo_pkt.len()) };
        let aligned = mem.wrapping_add(0x1_0000);
        let misaligned = mem.wrapping_add(0x2_0001);
        for (st, dst, count) in [
            (0u32, aligned, 960u32),
            (1, misaligned, 960),
            (1, mem.wrapping_add(0x3_0003), 0),
        ] {
            let req = make_process(
                cmd_hdr(OP_PROCESS, st),
                1.0,
                count,
                mem,
                stereo_pkt.len() as u32,
                dst,
                7680,
            );
            let r = submit_and_wait(h, (&raw const req).cast());
            assert_eq!(
                { (r.error, r.frames, r.output_length) },
                (S_OK, count, count * 8)
            );
        }
        // SAFETY: both buffers hold 960 * 8 bytes.
        let (b0, b1) = unsafe {
            (
                std::slice::from_raw_parts(aligned, 960 * 8),
                std::slice::from_raw_parts(misaligned, 960 * 8),
            )
        };
        assert_eq!(b0, b1);
        assert_eq!(XApuDisconnect(h), S_OK);
    }
}

/// Verifies sharded async worker pool matches synchronous inline decode bit-for-bit.
#[test]
fn sharded_async_worker_pool_matches_inline_decoding_bit_for_bit() {
    const STREAM_COUNT: usize = 12;
    const PKT_COUNT: usize = 4;
    const FRAMES: usize = 960;
    const STRIDE: usize = FRAMES * 8;

    let mut corpus = Vec::with_capacity(STREAM_COUNT);
    for s in 0..STREAM_COUNT {
        let mut enc = TestEncoder::new(48_000, 2, OpusApp::Audio).unwrap();
        let hz = 220.0 + (s as f32) * 55.0;
        let mut pkts = Vec::with_capacity(PKT_COUNT);
        for p in 0..PKT_COUNT {
            let pcm: Vec<f32> = (0..FRAMES * 2)
                .map(|i| {
                    let t = ((p * FRAMES + i / 2) as f32) * hz * TAU / 48_000.0;
                    if i % 2 == 0 {
                        t.sin() * 0.4
                    } else {
                        (t * 1.5).cos() * 0.3
                    }
                })
                .collect();
            let mut wire = [0u8; 1500];
            let n = enc.encode(&pcm, FRAMES, &mut wire).unwrap();
            pkts.push(wire[..n].to_vec());
        }
        corpus.push(pkts);
    }

    let execute = |use_async: bool| -> Vec<(u32, u32, Vec<u8>)> {
        let slab_bytes = 0x4_0000 + STREAM_COUNT * PKT_COUNT * STRIDE;
        let cfg = make_connect_cfg(
            MODE_OPUS_DECODE,
            STREAM_COUNT as u32,
            (PKT_COUNT + 2) as u32,
            slab_bytes as u32,
            0,
            CONN_OPT_EVENT,
        );
        let mut out_cfg = empty_connect_out();
        let mut conn = null_mut();
        assert_eq!(
            open_connection(&cfg, &mut out_cfg, &mut conn, use_async),
            S_OK
        );
        let slab = out_cfg.memory.cast::<u8>();

        let mut pkt_locs = vec![vec![(null::<u8>(), 0u32); PKT_COUNT]; STREAM_COUNT];
        let mut offset = 0usize;
        for s in 0..STREAM_COUNT {
            for p in 0..PKT_COUNT {
                let bytes = &corpus[s][p];
                let dst = slab.wrapping_add(offset);
                // SAFETY: fits inside front 256 KiB of slab.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
                pkt_locs[s][p] = (dst.cast_const(), bytes.len() as u32);
                offset += bytes.len().next_multiple_of(16);
            }
        }

        for s in 0..STREAM_COUNT {
            let mut act = make_activate(s as u32, 2, 1.0);
            act.id.sequence = 0;
            act.id.options = CMD_OPT_SIGNAL;
            assert_eq!(
                XApuEnqueueCommand(conn, (&raw const act).cast(), null_mut()),
                S_OK
            );
        }
        for p in 0..PKT_COUNT {
            for s in 0..STREAM_COUNT {
                let (in_ptr, in_len) = pkt_locs[s][p];
                let dst_buf = slab.wrapping_add(0x4_0000 + (s * PKT_COUNT + p) * STRIDE);
                let id = CommandId {
                    context: ((s as u64) << 16) | (p as u64),
                    options: CMD_OPT_SIGNAL,
                    sequence: (p + 1) as u32,
                    stream: s as u32,
                    kind: OP_PROCESS,
                };
                let req = make_process(
                    id,
                    1.0,
                    FRAMES as u32,
                    in_ptr,
                    in_len,
                    dst_buf,
                    STRIDE as u32,
                );
                assert_eq!(
                    XApuEnqueueCommand(conn, (&raw const req).cast(), null_mut()),
                    S_OK
                );
            }
        }

        let expected = (STREAM_COUNT * (1 + PKT_COUNT)) as u32;
        wait_for_ready_results(conn, expected);
        let mut results = Vec::with_capacity(STREAM_COUNT * PKT_COUNT);
        for _ in 0..expected {
            let r = dequeue_blocking(conn);
            assert_eq!({ r.error }, S_OK);
            if { r.id.kind } == OP_PROCESS {
                assert_eq!(
                    { (r.frames, r.output_length) },
                    (FRAMES as u32, STRIDE as u32)
                );
                // SAFETY: output slice resides inside slab.
                let raw = unsafe { std::slice::from_raw_parts(r.output, r.output_length as usize) };
                results.push((r.id.stream, r.id.sequence, raw.to_vec()));
            }
        }
        assert_eq!(XApuDisconnect(conn), S_OK);
        results.sort_by_key(|(s, seq, _)| (*s, *seq));
        results
    };

    let inline_res = execute(false);
    let async_res = execute(true);
    assert_eq!(inline_res.len(), STREAM_COUNT * PKT_COUNT);
    assert_eq!(async_res, inline_res);
}

/// Verifies `xapu.h` console ABI struct layouts.
#[test]
fn verify_console_apu_struct_layouts() {
    assert_layout!(ConnectInput, 0x18, {
        process: 0,
        streams: 4,
        commands_per_stream: 8,
        memory: 12,
        frames_per_output: 16,
        options: 20,
    });
    assert_layout!(ConnectOutput, 0x10, { memory: 0, result_event: 8 });
    assert_layout!(CommandId, 0x18, {
        kind: 0,
        stream: 4,
        sequence: 8,
        options: 12,
        context: 16,
    });
    assert_layout!(Activate, 0x38, {
        id: 0,
        channels: 24,
        init_length: 28,
        init: 32,
        start_pitch: 40,
        processing_length: 44,
        processing: 48,
    });
    assert_layout!(Process, 0x40, {
        id: 0,
        pitch_ramp: 24,
        target_pitch: 28,
        first_frame: 32,
        frame_count: 36,
        input_length: 40,
        input: 44,
        output_length: 52,
        output: 56,
    });
    assert_layout!(ApuResult, 0x50, {
        id: 0,
        state: 24,
        state_data: 28,
        usec: 36,
        error: 44,
        frames: 48,
        output_length: 52,
        output: 56,
        pitch: 64,
        input_length: 68,
        input: 72,
    });
}
