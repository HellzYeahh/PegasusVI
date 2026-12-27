//! Unit tests and console ABI layout assertions for `chad.dll` (`dsp`).

use core::ptr::{null, null_mut};
use std::f64::consts::TAU;

use super::fft::{CONSOLE_IFFT_GAIN, TRANSFORM_LEN};
use super::*;

struct TestDspGuard {
    handle: *mut Dsp,
    _slab: Vec<u8>,
}

impl TestDspGuard {
    fn open(slab_bytes: usize, stream_cap: u32, ir_secs: u32) -> Self {
        let mut slab = vec![0u8; slab_bytes];
        let mut raw = null_mut();
        let code = XDspConnectWithMaximumStreamLimit(
            slab.as_mut_ptr().cast(),
            slab.len() as u32,
            ir_secs,
            stream_cap,
            2,
            &mut raw,
        );
        assert_eq!(code, S_OK, "connect failed for slab {slab_bytes:#x}");
        assert!(!raw.is_null());
        Self {
            handle: raw,
            _slab: slab,
        }
    }
}

impl Drop for TestDspGuard {
    fn drop(&mut self) {
        assert_eq!(XDspDisconnect(self.handle), S_OK);
    }
}

struct TestStreamGuard {
    handle: *mut Stream,
    status: *const Status,
}

impl TestStreamGuard {
    fn activate(dsp: &TestDspGuard, desc: &StreamDesc) -> Self {
        let mut status_out = null();
        let mut stream_out = null_mut();
        assert_eq!(
            XDspActivate(dsp.handle, desc, &mut status_out, &mut stream_out),
            S_OK
        );
        assert!(!status_out.is_null() && !stream_out.is_null());
        Self {
            handle: stream_out,
            status: status_out,
        }
    }

    fn submit(&self, gains: [f32; 2], input: *const f32, output: *mut f32) -> u32 {
        let work = Command {
            reserved_tail: 0,
            output,
            input,
            gains,
        };
        let mut seq_out = 0u32;
        assert_eq!(XDspSubmitCommand(self.handle, &work, &mut seq_out), S_OK);
        seq_out
    }

    fn poll_status(&self) -> (u32, u32, HRESULT) {
        // SAFETY: `self.status` stays valid while `self.handle` is active.
        let base = self.status.cast_mut();
        unsafe {
            let completed = AtomicU32::from_ptr(&raw mut (*base).completed).load(Ordering::Acquire);
            let submitted = AtomicU32::from_ptr(&raw mut (*base).submitted).load(Ordering::Acquire);
            let result = std::ptr::read_volatile(&raw const (*base).result);
            (submitted, completed, result)
        }
    }

    fn wait_completed(&self, ticket: u32) -> (u32, u32, HRESULT) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let st = self.poll_status();
            if st.1.wrapping_sub(ticket) < 0x8000_0000 {
                return st;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for async_dsp ticket {ticket} (status={st:?})"
            );
            std::thread::yield_now();
        }
    }

    fn last_worker_thread(&self) -> Option<std::thread::ThreadId> {
        // SAFETY: `self.handle` is live until `Drop`.
        let stream = unsafe { &*self.handle };
        stream
            .core
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_worker_thread
    }
}

impl Drop for TestStreamGuard {
    fn drop(&mut self) {
        assert_eq!(XDspDeactivate(self.handle), S_OK);
    }
}

/// Verifies connection bounds, option-flag rejection, and atomic stream slot caps.
#[test]
fn connection_bounds_option_flags_and_stream_cap_enforced() {
    let mut slab = vec![0u8; 0x2_0000];
    let mut raw_out = null_mut();

    assert_eq!(
        XDspConnectWithMaximumStreamLimit(
            slab.as_mut_ptr().cast(),
            slab.len() as u32,
            1,
            2,
            2,
            null_mut(),
        ),
        HR_E_POINTER
    );
    assert_eq!(
        XDspConnectWithMaximumStreamLimit(slab.as_mut_ptr().cast(), 0x8000, 1, 2, 2, &mut raw_out,),
        E_INVALIDARG
    );
    assert_eq!(XDspDisconnect(null_mut()), E_INVALIDARG);
    assert_eq!(XDspDeactivate(null_mut()), E_INVALIDARG);

    let dsp = TestDspGuard::open(0x2_0000, 1, 2);
    let rejected_opt = StreamDesc {
        ir: null(),
        ir_floats: 0,
        channels: 1,
        frames: BLOCK_SIZE as u32,
        options: OPT_DISALLOWED_ON_CONVOLUTION,
        kind: CONVOLUTION,
    };
    let mut st = null();
    let mut first = null_mut();
    assert_eq!(
        XDspActivate(dsp.handle, &rejected_opt, &mut st, &mut first),
        E_INVALIDARG
    );

    let stereo_opt_on_mono = StreamDesc {
        ir: null(),
        ir_floats: 0,
        channels: 1,
        frames: BLOCK_SIZE as u32,
        options: 2,
        kind: CONVOLUTION,
    };
    assert_eq!(
        XDspActivate(dsp.handle, &stereo_opt_on_mono, &mut st, &mut first),
        E_INVALIDARG
    );

    let valid_cfg = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &[]);
    let _active = TestStreamGuard::activate(&dsp, &valid_cfg);

    let mut overflow = null_mut();
    assert_eq!(
        XDspActivate(dsp.handle, &valid_cfg, &mut st, &mut overflow),
        HR_E_OUTOFMEMORY
    );
}

/// Verifies unsupported stream shapes write exact silence spans leaving guard bytes untouched.
#[test]
fn fallback_stream_shapes_zero_exact_output_span_without_overrun() {
    let backing_cases = [
        (0x1_0000usize, 1u32, 1.0f32, 1.0f32),
        (0x2_0000, 2, 0.75, 0.5),
    ];
    let dummy_ir = vec![1.0f32; TRANSFORM_LEN];
    let shape_cases = [
        (CONVOLUTION, BLOCK_SIZE as u32, 2u32, &[][..]),
        (CONVOLUTION, 512u32, 1u32, dummy_ir.as_slice()),
        (2u32, BLOCK_SIZE as u32, 1u32, &[][..]),
    ];

    for (slab_len, ir_secs, in_val, sentinel_val) in backing_cases {
        let dsp = TestDspGuard::open(slab_len, 4, ir_secs);
        for (mode, frames, ch, ir) in shape_cases {
            let desc = make_stream_desc(mode, frames, ch, ir);
            let stream = TestStreamGuard::activate(&dsp, &desc);

            let active_len = (frames * ch) as usize;
            let input_buf = vec![in_val; active_len];
            let mut output_buf = vec![sentinel_val; active_len + 32];
            let seq = stream.submit(
                [1.0f32, 1.0f32],
                input_buf.as_ptr(),
                output_buf.as_mut_ptr(),
            );
            assert_eq!(seq, 1);
            assert_eq!(stream.wait_completed(seq), (1, 1, S_OK));
            assert!(output_buf[..active_len].iter().all(|&s| s == 0.0));
            assert!(output_buf[active_len..].iter().all(|&s| s == sentinel_val));
        }
    }
}

/// Verifies mono 1024-sample convolution matches exact cosine output both out-of-place and in-place.
#[test]
fn mono_reverb_matches_analytical_tone_both_in_place_and_separate() {
    let dsp = TestDspGuard::open(0x2_0000, 4, 2);

    let mut single_bin_ir = vec![0.0f32; TRANSFORM_LEN];
    single_bin_ir[8] = 1.0; // bin 4 = 1 + 0i
    let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &single_bin_ir);
    let gain_ramp = [0.25f32, 0.75f32];

    for alias_buffers in [false, true] {
        let stream = TestStreamGuard::activate(&dsp, &desc);

        let mut primary = vec![0.0f32; BLOCK_SIZE];
        primary[0] = 1.0;
        let mut secondary = vec![0.0f32; BLOCK_SIZE];
        let dst_ptr = if alias_buffers {
            primary.as_mut_ptr()
        } else {
            secondary.as_mut_ptr()
        };
        let seq = stream.submit(gain_ramp, primary.as_ptr(), dst_ptr);
        assert_eq!(seq, 1);
        assert_eq!(stream.wait_completed(seq), (1, 1, S_OK));

        let rendered = if alias_buffers { &primary } else { &secondary };
        for (k, &got) in rendered.iter().enumerate() {
            let t = (BLOCK_SIZE + k) as f64;
            let g = f64::from(gain_ramp[0])
                + f64::from(gain_ramp[1] - gain_ramp[0]) * (k as f64 / BLOCK_SIZE as f64);
            let want = (2.0
                * (TAU * 4.0 * t / TRANSFORM_LEN as f64).cos()
                * f64::from(CONSOLE_IFFT_GAIN)
                * g) as f32;
            assert!(
                (got - want).abs() <= 1e-5,
                "alias={alias_buffers} idx={k}: got {got}, want {want}"
            );
        }
    }
}

/// Verifies `xdspaudio.h` console ABI struct sizes and field offsets.
#[test]
fn verify_console_dsp_struct_layouts() {
    assert_layout!(
        StreamDesc,
        0x1C,
        { kind: 0, options: 4, frames: 8, channels: 12, ir_floats: 16, ir: 20 }
    );
    assert_layout!(
        Status,
        0x10,
        { submitted: 0, completed: 4, reserved: 8, result: 12 }
    );
    assert_layout!(
        Command,
        0x20,
        { gains: 0, input: 8, output: 16, reserved_tail: 24 }
    );
}

/// Verifies `async_dsp` runs convolution off the caller thread, preserves strict
/// per-stream FIFO ordering across pipelined blocks, handles concurrent streams,
/// and drains cleanly on `XDspDeactivate`.
#[test]
fn async_dsp_offloads_off_caller_thread_and_matches_sync_fifo_bit_for_bit() {
    use std::ffi::OsStr;

    assert!(parse_async_dsp_env(None));
    assert!(parse_async_dsp_env(Some(OsStr::new("1"))));
    assert!(!parse_async_dsp_env(Some(OsStr::new("0"))));
    assert!(!parse_async_dsp_env(Some(OsStr::new("off"))));

    let dsp = TestDspGuard::open(0x4_0000, 8, 4);
    let mut ir = vec![0.0f32; 4 * TRANSFORM_LEN];
    for (i, slot) in ir.iter_mut().enumerate() {
        *slot = ((i % 31) as f32 - 15.0) * 0.01;
    }
    let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);

    // Build 12 distinct input blocks and compute synchronous reference outputs.
    const BLOCKS: usize = 12;
    let inputs: Vec<[f32; BLOCK_SIZE]> = (0..BLOCKS)
        .map(|b| std::array::from_fn(|i| (((b * BLOCK_SIZE + i) as f32) * 0.05).sin()))
        .collect();
    let mut ref_reverb = PartitionedReverb::try_from_desc(&desc).expect("reference reverb");
    let mut expected_outputs = vec![[0.0f32; BLOCK_SIZE]; BLOCKS];
    for b in 0..BLOCKS {
        let g = [0.25 + 0.05 * (b as f32), 0.30 + 0.05 * (b as f32)];
        ref_reverb.process_block(&inputs[b], &mut expected_outputs[b], g);
    }

    // Pipeline all 12 blocks asynchronously onto one stream without waiting between submits!
    let async_stream = TestStreamGuard::activate(&dsp, &desc);
    let mut async_outputs = vec![[0.0f32; BLOCK_SIZE]; BLOCKS];
    let mut last_ticket = 0u32;
    for b in 0..BLOCKS {
        let g = [0.25 + 0.05 * (b as f32), 0.30 + 0.05 * (b as f32)];
        last_ticket = async_stream.submit(g, inputs[b].as_ptr(), async_outputs[b].as_mut_ptr());
        assert_eq!(last_ticket, (b + 1) as u32);
    }
    assert_eq!(
        async_stream.wait_completed(last_ticket),
        (BLOCKS as u32, BLOCKS as u32, S_OK)
    );
    assert_ne!(
        async_stream.last_worker_thread(),
        Some(std::thread::current().id()),
        "async_dsp must execute convolution off the title caller thread"
    );
    for b in 0..BLOCKS {
        assert_eq!(
            async_outputs[b], expected_outputs[b],
            "pipelined async_dsp block {b} diverged from sequential FIFO reference"
        );
    }

    // Concurrent multi-stream dispatch + immediate deactivate drain safety.
    let mut multi_outputs = vec![[0.0f32; BLOCK_SIZE]; 4];
    {
        let streams: Vec<TestStreamGuard> = (0..4)
            .map(|_| TestStreamGuard::activate(&dsp, &desc))
            .collect();
        for (idx, s) in streams.iter().enumerate() {
            let _ = s.submit(
                [0.25, 0.30],
                inputs[0].as_ptr(),
                multi_outputs[idx].as_mut_ptr(),
            );
        }
        // Dropping `streams` calls `XDspDeactivate`, which must synchronously drain every
        // in-flight job before freeing `Stream` & `Status`.
    }
    for (idx, rendered) in multi_outputs.iter().enumerate() {
        assert_eq!(
            *rendered, expected_outputs[0],
            "stream {idx} did not finish draining cleanly during XDspDeactivate"
        );
    }

    let (submitted, completed) = async_dsp_stats();
    assert!(submitted >= (BLOCKS + 4) as u64 && completed >= (BLOCKS + 4) as u64);
}
