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
        let st = unsafe { &*self.status };
        (st.submitted, st.completed, st.result)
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
            assert!(output_buf[..active_len].iter().all(|&s| s == 0.0));
            assert!(output_buf[active_len..].iter().all(|&s| s == sentinel_val));
            assert_eq!(stream.poll_status(), (1, 1, S_OK));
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
        assert_eq!(stream.poll_status(), (1, 1, S_OK));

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
