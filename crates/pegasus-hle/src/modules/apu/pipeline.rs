//! Per-stream Opus decode / rate-conversion pipeline and unaligned PCM output serialization.

use opus_pure::OpusDecoder;

use super::resampler::{OpusScratch, RateConverter};
use super::{
    APU_E_BAD_PACKET, ApuResult, CMD_OPT_FLUSH, CONN_OPT_PLANAR_IN, CONN_OPT_PLANAR_OUT,
    E_INVALIDARG, MODE_OPUS_DECODE, MODE_OPUS_SRC, MODE_PCM_SRC, Process, STATE_MORE_OUTPUT,
    STATE_NEED_INPUT, STATE_OUTPUT_READY,
};

#[inline]
unsafe fn store_f32_le(dst: *mut u8, slot: usize, sample: f32) {
    let raw = sample.to_le_bytes();
    // SAFETY: caller verified `slot * 4 + 4 <= output_length`.
    unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), dst.add(slot * 4), 4) };
}

unsafe fn write_pcm_buffer(
    dst: *mut u8,
    interleaved: &[f32],
    planar_stereo: bool,
    plane_stride_frames: usize,
) {
    if planar_stereo {
        for (f, pair) in interleaved.chunks_exact(2).enumerate() {
            // SAFETY: caller bounded frame count against output buffer bytes.
            unsafe {
                store_f32_le(dst, f, pair[0]);
                store_f32_le(dst, plane_stride_frames + f, pair[1]);
            }
        }
    } else {
        for (i, &val) in interleaved.iter().enumerate() {
            // SAFETY: caller bounded sample count against output buffer bytes.
            unsafe { store_f32_le(dst, i, val) };
        }
    }
}

pub(super) enum StreamProcessor {
    OpusDirect(OpusDecoder),
    OpusResampled {
        opus: OpusDecoder,
        src: RateConverter,
    },
    PcmResampled(RateConverter),
}

impl StreamProcessor {
    pub(super) fn open(mode: u32, channels: u32, start_pitch: f32) -> Option<Self> {
        if channels != 1 && channels != 2 {
            return None;
        }
        let ch = channels as usize;
        match mode {
            MODE_OPUS_DECODE => Some(Self::OpusDirect(OpusDecoder::new(48_000, ch).ok()?)),
            MODE_OPUS_SRC => Some(Self::OpusResampled {
                opus: OpusDecoder::new(48_000, ch).ok()?,
                src: RateConverter::new(ch, start_pitch),
            }),
            MODE_PCM_SRC => Some(Self::PcmResampled(RateConverter::new(ch, start_pitch))),
            _ => None,
        }
    }

    pub(super) fn reset_pipeline(&mut self, keep_resampler: bool) {
        match self {
            Self::OpusDirect(dec) => {
                let _ = dec.reset_state();
            }
            Self::OpusResampled { opus, src } => {
                let _ = opus.reset_state();
                if !keep_resampler {
                    src.reset_state();
                }
            }
            Self::PcmResampled(src) => {
                if !keep_resampler {
                    src.reset_state();
                }
            }
        }
    }

    pub(super) fn process_command(
        &mut self,
        conn_opts: u32,
        block_frames: usize,
        req: &Process,
        scratch: &mut OpusScratch,
        out: &mut ApuResult,
    ) {
        let _ftz = crate::audio_rt::MxcsrGuard::enter();
        match self {
            Self::OpusDirect(dec) => exec_opus_direct(dec, conn_opts, req, scratch, out),
            Self::OpusResampled { opus, src } => {
                exec_rate_converted(Some(opus), src, conn_opts, block_frames, req, scratch, out);
            }
            Self::PcmResampled(src) => {
                exec_rate_converted(None, src, conn_opts, block_frames, req, scratch, out);
            }
        }
    }
}

fn exec_opus_direct(
    opus: &mut OpusDecoder,
    conn_opts: u32,
    req: &Process,
    scratch: &mut OpusScratch,
    out: &mut ApuResult,
) {
    let ch = opus.channels();
    let (in_ptr, in_len) = (req.input, req.input_length);
    let (out_ptr, out_len) = (req.output, req.output_length);
    out.input = in_ptr;
    out.input_length = in_len;
    out.output = out_ptr;

    if in_ptr.is_null() || out_ptr.is_null() || in_len == 0 {
        out.error = E_INVALIDARG;
        return;
    }

    // SAFETY: validated non-null input slice inside connection slab.
    let encoded = unsafe { std::slice::from_raw_parts(in_ptr, in_len as usize) };
    let cap_frames = (req.frame_count as usize).min((out_len as usize) / (4 * ch));
    let Some(pcm) = scratch.decode_slice(opus, encoded, req.first_frame, cap_frames) else {
        out.error = APU_E_BAD_PACKET;
        return;
    };
    let frames = pcm.len() / ch;
    let byte_len = pcm.len() * 4;
    if byte_len > 0 {
        let planar = (conn_opts & CONN_OPT_PLANAR_OUT != 0) && ch == 2;
        // SAFETY: `byte_len <= out_len` enforced via `cap_frames`.
        unsafe { write_pcm_buffer(out_ptr, pcm, planar, frames) };
    }
    out.frames = frames as u32;
    out.output_length = byte_len as u32;
}

fn exec_rate_converted(
    opus: Option<&mut OpusDecoder>,
    src: &mut RateConverter,
    conn_opts: u32,
    block_frames: usize,
    req: &Process,
    scratch: &mut OpusScratch,
    out: &mut ApuResult,
) {
    let ch = src.channels;
    let (in_ptr, in_len) = (req.input, req.input_length);
    let (out_ptr, out_len) = (req.output, req.output_length);
    out.input = in_ptr;
    out.input_length = in_len;
    out.output = out_ptr;

    if out_ptr.is_null() || (in_len != 0 && in_ptr.is_null()) {
        out.error = E_INVALIDARG;
        return;
    }

    if in_len != 0 {
        // SAFETY: validated non-null input slice inside connection slab.
        let bytes = unsafe { std::slice::from_raw_parts(in_ptr, in_len as usize) };
        if let Some(dec) = opus {
            let Some(window) =
                scratch.decode_slice(dec, bytes, req.first_frame, req.frame_count as usize)
            else {
                out.error = APU_E_BAD_PACKET;
                return;
            };
            src.input.append_interleaved(window);
        } else {
            let planar_in = (conn_opts & CONN_OPT_PLANAR_IN != 0) && ch == 2;
            src.input.append_le_bytes(bytes, ch, planar_in);
        }
    }

    let queued_before = src.input.queued_frames(ch);
    let consumed = src
        .convert(req.target_pitch, req.pitch_ramp)
        .min(queued_before);

    let planar_out = (conn_opts & CONN_OPT_PLANAR_OUT != 0) && ch == 2;
    let ready_frames = src.ready_out.len() / ch;
    let flush = (req.id.options & CMD_OPT_FLUSH) != 0;
    let desired = if ready_frames >= block_frames {
        block_frames
    } else if flush {
        ready_frames
    } else {
        0
    };

    let out_f32_cap = (out_len as usize) / 4;
    let fit_frames = if planar_out {
        out_f32_cap.saturating_sub(block_frames).min(block_frames)
    } else {
        out_f32_cap / ch
    };
    let emit = desired.min(fit_frames);

    if emit > 0 {
        let mut iter = src.ready_out.drain(..emit * ch);
        if planar_out {
            for f in 0..emit {
                if let (Some(l), Some(r)) = (iter.next(), iter.next()) {
                    // SAFETY: `block_frames + f < out_f32_cap` verified by `fit_frames`.
                    unsafe {
                        store_f32_le(out_ptr, f, l);
                        store_f32_le(out_ptr, block_frames + f, r);
                    }
                }
            }
        } else {
            for (i, sample) in iter.enumerate() {
                // SAFETY: `i < out_f32_cap` verified by `fit_frames`.
                unsafe { store_f32_le(out_ptr, i, sample) };
            }
        }
    }

    let rem_out = src.ready_out.len() / ch;
    let rem_in = src.input.queued_frames(ch);
    out.frames = emit as u32;
    out.output_length = if emit == 0 {
        0
    } else if planar_out {
        ((block_frames + emit) * 4) as u32
    } else {
        (emit * ch * 4) as u32
    };
    out.pitch = src.pitch;
    out.state = (if emit > 0 { STATE_OUTPUT_READY } else { 0 })
        | if rem_out >= block_frames {
            STATE_MORE_OUTPUT
        } else {
            STATE_NEED_INPUT
        };
    out.state_data = (rem_out as u64).min(0xFFFF)
        | (((consumed as u64).min(0xFFFF)) << 16)
        | (((rem_in as u64).min(0xFFFF)) << 48);
}
