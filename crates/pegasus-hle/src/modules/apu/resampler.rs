//! Reusable Opus decode scratch buffer, lazy-compacting PCM staging FIFO,
//! and linear-interpolating variable-pitch sample-rate converter.

use std::collections::VecDeque;

use opus_pure::OpusDecoder;

/// Maximum Opus frame duration at 48 kHz (120 ms = 5760 frames/channel).
pub(super) const MAX_OPUS_FRAMES: usize = 5760;
pub(super) const PITCH_MIN: f32 = 0.125;
pub(super) const PITCH_MAX: f32 = 8.0;

pub(super) struct OpusScratch {
    pub(super) pcm: Vec<f32>,
}

impl OpusScratch {
    pub(super) fn new() -> Self {
        Self { pcm: Vec::new() }
    }

    pub(super) fn decode_slice(
        &mut self,
        decoder: &mut OpusDecoder,
        packet: &[u8],
        start_frame: u32,
        max_frames: usize,
    ) -> Option<&[f32]> {
        let ch = decoder.channels();
        let needed = MAX_OPUS_FRAMES * ch;
        if self.pcm.len() < needed {
            self.pcm.resize(needed, 0.0);
        }
        let decoded = decoder
            .decode(packet, MAX_OPUS_FRAMES, &mut self.pcm[..needed])
            .ok()?;
        let skip = (start_frame as usize).min(decoded);
        let take = (decoded - skip).min(max_frames);
        Some(&self.pcm[skip * ch..(skip + take) * ch])
    }
}

/// Interleaved float staging FIFO with lazy prefix compaction to keep heap
/// capacity stable across streaming packets.
pub(super) struct SampleFifo {
    pub(super) data: Vec<f32>,
    pub(super) head: usize,
}

impl SampleFifo {
    pub(super) fn new() -> Self {
        Self {
            data: Vec::new(),
            head: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.data.clear();
        self.head = 0;
    }

    pub(super) fn queued_frames(&self, ch: usize) -> usize {
        (self.data.len() - self.head) / ch
    }

    pub(super) fn readable(&self) -> &[f32] {
        &self.data[self.head..]
    }

    pub(super) fn append_interleaved(&mut self, samples: &[f32]) {
        self.data.extend_from_slice(samples);
    }

    pub(super) fn append_le_bytes(&mut self, raw: &[u8], ch: usize, planar_stereo: bool) {
        let chunks = raw.as_chunks::<4>().0;
        let frames = chunks.len() / ch;
        self.data.reserve(frames * ch);
        if planar_stereo && ch == 2 {
            for f in 0..frames {
                self.data.push(f32::from_le_bytes(chunks[f]));
                self.data.push(f32::from_le_bytes(chunks[frames + f]));
            }
        } else {
            for word in &chunks[..frames * ch] {
                self.data.push(f32::from_le_bytes(*word));
            }
        }
    }

    pub(super) fn advance_frames(&mut self, frames: usize, ch: usize) {
        self.head += frames * ch;
        self.maybe_compact();
    }

    pub(super) fn maybe_compact(&mut self) {
        if self.head == 0 {
            return;
        }
        let live = self.data.len() - self.head;
        if live == 0 {
            self.data.clear();
            self.head = 0;
        } else if self.head >= live {
            self.data.copy_within(self.head.., 0);
            self.data.truncate(live);
            self.head = 0;
        }
    }
}

/// Linear-interpolating variable-pitch resampler (`0.125..=8.0` input frames
/// per output frame) with per-output-frame linear pitch ramping.
pub(super) struct RateConverter {
    pub(super) channels: usize,
    start_pitch: f32,
    pub(super) pitch: f32,
    pub(super) input: SampleFifo,
    phase: f64,
    pub(super) ready_out: VecDeque<f32>,
}

impl RateConverter {
    fn clamp_pitch(val: f32, fallback: f32) -> f32 {
        if val.is_finite() {
            val.clamp(PITCH_MIN, PITCH_MAX)
        } else {
            fallback
        }
    }

    pub(super) fn new(channels: usize, init_pitch: f32) -> Self {
        let p = Self::clamp_pitch(init_pitch, 1.0);
        Self {
            channels,
            start_pitch: p,
            pitch: p,
            input: SampleFifo::new(),
            phase: 0.0,
            ready_out: VecDeque::new(),
        }
    }

    pub(super) fn reset_state(&mut self) {
        self.pitch = self.start_pitch;
        self.input.clear();
        self.phase = 0.0;
        self.ready_out.clear();
    }

    pub(super) fn convert(&mut self, target_pitch: f32, pitch_ramp: f32) -> usize {
        let ch = self.channels;
        let src = self.input.readable();
        let avail = src.len() / ch;
        let goal = Self::clamp_pitch(target_pitch, self.pitch);
        let delta = pitch_ramp.abs();

        while (self.phase as usize) + 1 < avail {
            let idx = self.phase as usize;
            let frac = (self.phase - (idx as f64)) as f32;
            let off0 = idx * ch;
            let off1 = off0 + ch;
            for c in 0..ch {
                let a = src[off0 + c];
                let b = src[off1 + c];
                self.ready_out.push_back(a + (b - a) * frac);
            }
            self.phase += f64::from(self.pitch);
            self.pitch = if delta == 0.0 {
                goal
            } else if self.pitch < goal {
                (self.pitch + delta).min(goal)
            } else {
                (self.pitch - delta).max(goal)
            };
        }

        let consumed = (self.phase as usize).min(avail);
        self.phase -= consumed as f64;
        self.input.advance_frames(consumed, ch);
        consumed
    }
}
