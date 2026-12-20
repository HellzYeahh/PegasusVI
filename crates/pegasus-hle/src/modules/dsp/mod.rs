//! Xbox audio DSP runtime (`chad.dll`): partitioned overlap-save convolution
//! reverb and synchronous block command dispatch.
//!
//! Titles establish a DSP session over a backing buffer, activate individual
//! processing streams (receiving a polled completion status header), and submit
//! fixed-size float blocks paired with linear start/end gain ramps. Mono
//! 1024-sample convolution streams execute through our radix-4 real FFT
//! ([`fft`]) and runtime-dispatched partitioned convolver ([`convolution`]);
//! unimplemented transform modes emit silence while publishing normal command
//! completion tickets.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicU32, Ordering};

mod convolution;
mod fft;
#[cfg(test)]
mod tests;

use self::convolution::PartitionedReverb;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const HR_E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const HR_E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const MIN_BACKING_BYTES: u32 = 0x1_0000;
const MAX_BACKING_BYTES: u32 = 0x1F40_0000;
const MAX_IR_SECONDS: u32 = 0x80;
const MAX_STREAM_CAP: u32 = 0x100;
const MAX_CHANNEL_CAP: u32 = 2;

const CONVOLUTION: u32 = 1;
const OPT_REQUIRES_STEREO_MASK: u32 = 0x2 | 0x8;
const OPT_DISALLOWED_ON_CONVOLUTION: u32 = 0x4;

/// Number of mono samples processed per 2048-point overlap-save FFT block.
const BLOCK_SIZE: usize = 1 << 10;

/// Live `chad.dll` connection tracking the stream slot ceiling atomically.
pub struct Dsp {
    stream_limit: u32,
    live_streams: AtomicU32,
}

impl Dsp {
    fn try_reserve_stream(&self) -> bool {
        let mut used = self.live_streams.load(Ordering::Acquire);
        loop {
            if used >= self.stream_limit {
                return false;
            }
            match self.live_streams.compare_exchange_weak(
                used,
                used + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => used = actual,
            }
        }
    }

    fn release_stream(&self) {
        self.live_streams.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Packed stream activation parameters (`XDspStreamDescription`).
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// Polled per-stream completion block shared with title audio threads.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

/// Active DSP stream binding its status header and optional convolver state.
pub struct Stream {
    owner: *mut Dsp,
    block_frames: u32,
    channel_count: u32,
    status_block: Box<Status>,
    convolver: Option<PartitionedReverb>,
}

/// Single submitted DSP work item (`XDspCommand`).
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved_tail: u64,
}

fn validate_stream_desc(desc: &StreamDesc) -> bool {
    let mode = desc.kind;
    let flags = desc.options;
    let block_len = desc.frames;
    let ch = desc.channels;

    let geometry_valid = if mode == CONVOLUTION {
        let valid_ch = ch == 1 || ch == 2;
        let valid_len = block_len == 512 || block_len == 1024;
        valid_ch && valid_len && (flags & OPT_DISALLOWED_ON_CONVOLUTION) == 0
    } else {
        ch == 1 && matches!(block_len, 512 | 1024 | 2048)
    };
    if !geometry_valid {
        return false;
    }
    if (flags & OPT_REQUIRES_STEREO_MASK) != 0 && ch != 2 {
        return false;
    }
    true
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    let invalid_backing =
        base.is_null() || !(MIN_BACKING_BYTES..=MAX_BACKING_BYTES).contains(&base_length);
    let invalid_caps = ir_seconds > MAX_IR_SECONDS
        || max_streams > MAX_STREAM_CAP
        || max_channels > MAX_CHANNEL_CAP;
    if invalid_backing || invalid_caps {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return HR_E_POINTER;
    }

    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "dsp: connected chad.dll instance"
    );
    let instance = Box::new(Dsp {
        stream_limit: max_streams,
        live_streams: AtomicU32::new(0),
    });
    // SAFETY: `out` was checked non-null above.
    unsafe { out.write(Box::into_raw(instance)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller surrenders ownership of a handle produced by connect.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return HR_E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `desc` is non-null and references the caller's stream descriptor.
    let cfg = unsafe { &*desc };
    if !validate_stream_desc(cfg) {
        return E_INVALIDARG;
    }

    let (mode, flags, block_frames, channel_count) =
        (cfg.kind, cfg.options, cfg.frames, cfg.channels);
    tracing::trace!(
        mode,
        flags,
        block_frames,
        channel_count,
        "dsp: activating stream"
    );

    // SAFETY: `dsp` is a live instance created by connect.
    if !unsafe { &*dsp }.try_reserve_stream() {
        return HR_E_OUTOFMEMORY;
    }

    let activated = Box::new(Stream {
        owner: dsp,
        block_frames,
        channel_count,
        status_block: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        convolver: PartitionedReverb::try_from_desc(cfg),
    });
    let status_ptr: *const Status = &*activated.status_block;
    // SAFETY: both output slots were validated non-null on entry.
    unsafe {
        status.write(status_ptr);
        stream.write(Box::into_raw(activated));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller transfers ownership of an activated stream back to us.
    let owned = unsafe { Box::from_raw(stream) };
    // SAFETY: the owning `Dsp` connection outlives every active stream.
    unsafe { &*owned.owner }.release_stream();
    S_OK
}

/// Processes a single submitted DSP block synchronously and publishes the
/// completion ticket with Release semantics so title polling threads observe
/// all written PCM floats before seeing `completed == ticket`.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: validated non-null handles from `XDspActivate` and caller command.
    let (active, req) = unsafe { (&mut *stream, &*command) };

    if !req.output.is_null() {
        let ran_convolver = match active.convolver.as_mut() {
            Some(engine) if !req.input.is_null() => {
                let _ftz = crate::audio_rt::MxcsrGuard::enter();
                // Separate read and write scopes so in-place commands (`input == output`)
                // never form simultaneous shared and mutable references.
                {
                    // SAFETY: mono 1024-sample convolution stream provides `BLOCK_SIZE` f32s.
                    let input_block = unsafe { &*req.input.cast::<[f32; BLOCK_SIZE]>() };
                    engine.ingest_and_convolve(input_block);
                }
                {
                    // SAFETY: input borrow ended; output buffer holds `BLOCK_SIZE` f32s.
                    let output_block = unsafe { &mut *req.output.cast::<[f32; BLOCK_SIZE]>() };
                    engine.synthesize_output(output_block, req.gains);
                }
                true
            }
            _ => false,
        };
        if !ran_convolver {
            let total_floats = (active.block_frames as usize) * (active.channel_count as usize);
            let total_bytes = total_floats * size_of::<f32>();
            // SAFETY: caller's output buffer spans one block for this stream configuration.
            unsafe { std::ptr::write_bytes(req.output.cast::<u8>(), 0, total_bytes) };
        }
    }

    let hdr = &mut *active.status_block;
    let seq = hdr.submitted.wrapping_add(1);
    // SAFETY: `Status` is `#[repr(C)]`; publishing `completed` with `Release`
    // orders output PCM writes ahead of title-side completion polling.
    unsafe {
        std::ptr::write_volatile(&raw mut hdr.submitted, seq);
        std::ptr::write_volatile(&raw mut hdr.result, S_OK);
        AtomicU32::from_ptr(&raw mut hdr.completed).store(seq, Ordering::Release);
    }
    if !ticket.is_null() {
        // SAFETY: optional output ticket parameter verified non-null.
        unsafe { ticket.write(seq) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    let exports = vec![
        hle_export!(XDspConnectWithMaximumStreamLimit),
        hle_export!(XDspDisconnect),
        hle_export!(XDspActivate),
        hle_export!(XDspDeactivate),
        hle_export!(XDspSubmitCommand),
    ];
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports,
    }
}

/// Builds a default-options `StreamDesc` for unit tests in `dsp` and `convolution`.
#[cfg(test)]
pub(super) fn make_stream_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
    let ir_ptr = if ir.is_empty() {
        core::ptr::null()
    } else {
        ir.as_ptr()
    };
    let ir_count = ir.len() as u32;
    StreamDesc {
        ir: ir_ptr,
        ir_floats: ir_count,
        channels,
        frames,
        options: 0,
        kind,
    }
}
