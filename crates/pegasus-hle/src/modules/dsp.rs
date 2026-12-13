//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono 1024-sample convolution streams run on the CPU through our radix-4
//! real FFT ([`fft`]) and runtime-dispatched AVX-512/AVX2/scalar partitioned
//! convolver ([`convolution`]). Other modes write silence and publish completion.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

mod convolution; // partitioned overlap-save reverb
mod fft; // 2048-point real / 1024-point radix-4 FFT

use self::convolution::PartitionedReverb;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    reverb: Option<PartitionedReverb>,
}

/// Single DSP block submission descriptor (`XDspCommand`).
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved_tail: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "chad DSP instance connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(kind, options, frames, channels, "chad DSP stream activated");
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        reverb: PartitionedReverb::try_from_desc(desc),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Runs one DSP command synchronously and publishes the completion ticket.
/// Mono 1024-sample convolution runs via [`PartitionedReverb`] in two phases
/// so in-place submissions (`input == output`) never violate Rust aliasing;
/// unsupported stream configurations emit zeroed silence.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    if !command.output.is_null() {
        if let Some(reverb) = stream.reverb.as_mut()
            && !command.input.is_null()
        {
            let _mxcsr = crate::audio_rt::MxcsrGuard::enter();
            // Phase 1: ingest input into the FDL and convolve before creating
            // any `&mut` reference to `output` (safe even when `input == output`).
            {
                // SAFETY: mono 1024-sample convolution; title supplies `BLOCK_SIZE` floats.
                let in_blk = unsafe { &*command.input.cast::<[f32; BLOCK_SIZE]>() };
                reverb.ingest_and_convolve(in_blk);
            }
            // Phase 2: inverse FFT and linear gain ramp directly into `output`.
            {
                // SAFETY: `input` borrow has ended; title supplies `BLOCK_SIZE` output floats.
                let out_blk = unsafe { &mut *command.output.cast::<[f32; BLOCK_SIZE]>() };
                reverb.synthesize_output(out_blk, command.gains);
            }
        } else {
            let samples = (stream.frames * stream.channels) as usize;
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
    }
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: `status` is `#[repr(C)]` and polled by title threads; writing
    // `submitted`/`result` before a Release atomic store to `completed` makes
    // all output PCM samples visible before the title observes completion.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, S_OK);
        AtomicU32::from_ptr(&raw mut status.completed).store(next, Ordering::Release);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
pub(super) fn make_stream_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    // An empty response is passed as a null pointer, not a dangling one.
    let ir_ptr = (!ir.is_empty())
        .then(|| ir.as_ptr())
        .unwrap_or(std::ptr::null());
    let ir_len = ir.len() as u32;
    let desc = StreamDesc {
        kind,
        options: 0,
        frames,
        channels,
        ir_floats: ir_len,
        ir: ir_ptr,
    };
    desc
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::fft::{CONSOLE_IFFT_GAIN, TRANSFORM_LEN};
    use super::*;

    fn connect_test_dsp(backing: &mut [u8], max_streams: u32) -> *mut Dsp {
        let mut dsp_handle = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            backing.as_mut_ptr().cast(),
            backing.len() as u32,
            2,
            max_streams,
            2,
            &mut dsp_handle,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp_handle.is_null());
        dsp_handle
    }

    #[test]
    fn connect_and_activate_validate_limits_and_shapes() {
        let mut backing = vec![0u8; 0x2_0000];
        let mut handle = std::ptr::null_mut();
        // Null output pointer rejected with E_POINTER.
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                backing.as_mut_ptr().cast(),
                backing.len() as u32,
                1,
                2,
                2,
                std::ptr::null_mut(),
            ),
            E_POINTER
        );
        // Too-small memory region rejected with E_INVALIDARG.
        let too_small: u32 = 0x8000;
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                backing.as_mut_ptr().cast(),
                too_small,
                1,
                2,
                2,
                &mut handle
            ),
            E_INVALIDARG
        );

        let dsp = connect_test_dsp(&mut backing, 1);
        // Option bit 4 (`NOT_FOR_CONVOLUTION`) rejected on convolution stream.
        let bad_desc = StreamDesc {
            kind: CONVOLUTION,
            options: NOT_FOR_CONVOLUTION,
            frames: BLOCK_SIZE as u32,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
        };
        let mut st_ptr = std::ptr::null();
        let mut stream_a = std::ptr::null_mut();
        assert_eq!(
            XDspActivate(dsp, &bad_desc, &mut st_ptr, &mut stream_a),
            E_INVALIDARG
        );

        // First valid stream occupies the single slot; second hits E_OUTOFMEMORY.
        let ok_desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &[]);
        assert_eq!(
            XDspActivate(dsp, &ok_desc, &mut st_ptr, &mut stream_a),
            S_OK
        );
        let mut stream_b = std::ptr::null_mut();
        assert_eq!(
            XDspActivate(dsp, &ok_desc, &mut st_ptr, &mut stream_b),
            E_OUTOFMEMORY
        );

        assert_eq!(XDspDeactivate(stream_a), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn non_mono_or_non_1024_modes_emit_silence_with_guard_intact() {
        // The smallest memory the connection accepts with the pre-rewrite arguments
        // and values, then a larger connection with other fill values.
        let setups = [
            (0x1_0000usize, 1u32, 1.0f32, 1.0f32),
            (0x2_0000, 2, 0.75, 0.5),
        ];
        for (mem_len, third_arg, fill_in, fill_out) in setups {
            let mut backing = vec![0u8; mem_len];
            let mut dsp = std::ptr::null_mut();
            let base = backing.as_mut_ptr().cast();
            let hr =
                XDspConnectWithMaximumStreamLimit(base, mem_len as u32, third_arg, 4, 2, &mut dsp);
            assert_eq!(hr, S_OK, "memory {mem_len:#x}");
            assert!(!dsp.is_null());

            let ir_placeholder = vec![1.0f32; TRANSFORM_LEN];
            let configs = [
                (CONVOLUTION, BLOCK_SIZE as u32, 2u32, &[][..]),
                (CONVOLUTION, 512u32, 1u32, ir_placeholder.as_slice()),
                (2u32, BLOCK_SIZE as u32, 1u32, &[][..]),
            ];
            for (kind, frames, channels, ir) in configs {
                let desc = make_stream_desc(kind, frames, channels, ir);
                let mut st_ptr = std::ptr::null();
                let mut stream_handle = std::ptr::null_mut();
                assert_eq!(
                    XDspActivate(dsp, &desc, &mut st_ptr, &mut stream_handle),
                    S_OK
                );
                assert!(!st_ptr.is_null(), "activation handed back no status block");
                assert!(!stream_handle.is_null(), "activation handed back no stream");

                let count = (frames * channels) as usize;
                let src = vec![fill_in; count];
                let mut dst = vec![fill_out; count + 32];
                let submission = Command {
                    gains: [1.0, 1.0],
                    input: src.as_ptr(),
                    output: dst.as_mut_ptr(),
                    reserved_tail: 0,
                };
                let mut seq = 0u32;
                assert_eq!(
                    XDspSubmitCommand(stream_handle, &submission, &mut seq),
                    S_OK
                );
                assert_eq!(seq, 1);
                assert!(dst[..count].iter().all(|&v| v == 0.0));
                assert!(dst[count..].iter().all(|&v| v == fill_out));

                // SAFETY: `st_ptr` remains valid while `stream_handle` is active.
                let st = unsafe { &*st_ptr };
                assert_eq!((st.submitted, st.completed, st.result), (1, 1, S_OK));
                assert_eq!(XDspDeactivate(stream_handle), S_OK);
            }
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn mono_convolution_supports_out_of_place_and_in_place_commands() {
        let mut backing = vec![0u8; 0x2_0000];
        let dsp = connect_test_dsp(&mut backing, 4);

        let mut ir = vec![0.0f32; TRANSFORM_LEN];
        ir[8] = 1.0; // bin 4 = 1 + 0i
        let desc = make_stream_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);

        let ramp = [0.25f32, 0.75f32];
        for in_place in [false, true] {
            let mut st_ptr = std::ptr::null();
            let mut stream_handle = std::ptr::null_mut();
            assert_eq!(
                XDspActivate(dsp, &desc, &mut st_ptr, &mut stream_handle),
                S_OK
            );

            let mut buf_a = vec![0.0f32; BLOCK_SIZE];
            buf_a[0] = 1.0;
            let mut buf_b = vec![0.0f32; BLOCK_SIZE];
            let a_ptr = buf_a.as_mut_ptr();
            let out_ptr = if in_place { a_ptr } else { buf_b.as_mut_ptr() };
            let submission = Command {
                gains: ramp,
                input: a_ptr.cast_const(),
                output: out_ptr,
                reserved_tail: 0,
            };
            let mut seq = 0u32;
            assert_eq!(
                XDspSubmitCommand(stream_handle, &submission, &mut seq),
                S_OK
            );
            assert_eq!(seq, 1);

            // SAFETY: `st_ptr` remains live until `XDspDeactivate`.
            let st = unsafe { &*st_ptr };
            assert_eq!((st.submitted, st.completed, st.result), (1, 1, S_OK));

            let rendered = if in_place { &buf_a } else { &buf_b };
            for (idx, &got) in rendered.iter().enumerate() {
                let n = (BLOCK_SIZE + idx) as f64;
                let gain = f64::from(ramp[0])
                    + f64::from(ramp[1] - ramp[0]) * (idx as f64 / BLOCK_SIZE as f64);
                let tone = (TAU * 4.0 * n / TRANSFORM_LEN as f64).cos();
                let want = (2.0 * tone * f64::from(CONSOLE_IFFT_GAIN) * gain) as f32;
                assert!(
                    (got - want).abs() < 1e-5,
                    "in_place={in_place} sample {idx}: got {got}, expected {want}"
                );
            }
            assert_eq!(XDspDeactivate(stream_handle), S_OK);
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}

/// Verifies GDK `xdspaudio.h` binary structure layouts.
#[cfg(test)]
mod console_abi {
    use super::*;

    #[test]
    fn verify_console_dsp_struct_layouts() {
        assert_layout!(
            StreamDesc,
            28,
            { kind: 0, options: 4, frames: 8, channels: 12, ir_floats: 16, ir: 20 }
        );
        assert_layout!(
            Status,
            16,
            { submitted: 0, completed: 4, reserved: 8, result: 12 }
        );
        assert_layout!(
            Command,
            32,
            { gains: 0, input: 8, output: 16, reserved_tail: 24 }
        );
    }
}
