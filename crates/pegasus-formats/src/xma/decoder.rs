//! Stateful mono/stereo XMA2 (WMA Pro subset) frame decoder and overlap carry.

use super::huffman::{BitReader, floor_log2, huffman_bank, read_escape_uint};
use super::imdct::{dequant_gain, f32_to_pcm16, fold_sine_overlap, imdct_half, sine_windows};
use super::tables::*;
use super::{
    Error, FRAME_LEN_FIELD_BITS, FRAME_SAMPLES, MAX_SF_BANDS, MAX_TILE_SUBFRAMES, SIZE_TIERS,
    SUBFRAME_SAMPLES,
};

#[derive(Clone)]
pub(super) struct BandGeometry {
    pub(super) band_counts: [usize; SIZE_TIERS],
    band_edges: [[usize; MAX_SF_BANDS + 1]; SIZE_TIERS],
    sf_remap: [[[usize; MAX_SF_BANDS]; SIZE_TIERS]; SIZE_TIERS],
}

impl BandGeometry {
    fn build(sample_rate: u32) -> Self {
        let rate_hz = match sample_rate {
            r if r > 44_100 => 48_000usize,
            r if r > 32_000 => 44_100,
            r if r > 24_000 => 32_000,
            _ => 24_000,
        };

        let mut band_edges = [[0usize; MAX_SF_BANDS + 1]; SIZE_TIERS];
        let mut band_counts = [0usize; SIZE_TIERS];

        for tier in 0..SIZE_TIERS {
            let block_len = FRAME_SAMPLES >> tier;
            let edges = &mut band_edges[tier];
            let mut next_idx = 1usize;
            for &hz in CRITICAL_FREQ.iter().take(MAX_SF_BANDS - 1) {
                if edges[next_idx - 1] >= block_len {
                    break;
                }
                let cut = ((block_len * 2 * usize::from(hz)) / rate_hz + 2) & !3;
                if cut > edges[next_idx - 1] {
                    edges[next_idx] = cut;
                    next_idx += 1;
                }
                if cut >= block_len {
                    break;
                }
            }
            edges[next_idx - 1] = block_len;
            band_counts[tier] = next_idx - 1;
        }

        let mut sf_remap = [[[0usize; MAX_SF_BANDS]; SIZE_TIERS]; SIZE_TIERS];
        for dst_tier in 0..SIZE_TIERS {
            for band in 0..band_counts[dst_tier] {
                let midpoint = ((band_edges[dst_tier][band] + band_edges[dst_tier][band + 1] - 1)
                    << dst_tier)
                    >> 1;
                for src_tier in 0..SIZE_TIERS {
                    let mut mapped = 0usize;
                    while mapped + 1 < MAX_SF_BANDS
                        && (band_edges[src_tier][mapped + 1] << src_tier) < midpoint
                    {
                        mapped += 1;
                    }
                    sf_remap[dst_tier][src_tier][band] = mapped;
                }
            }
        }

        Self {
            band_counts,
            band_edges,
            sf_remap,
        }
    }
}

#[derive(Clone)]
pub(super) struct ChannelState {
    pub(super) last_block_len: usize,
    has_coeffs: bool,
    sf_count: usize,
    sf_lens: [usize; MAX_TILE_SUBFRAMES],
    pub(super) sf_cursor: usize,
    samples_done: usize,
    quant_step: i32,
    can_reuse_sf: bool,
    sf_step: i32,
    sf_peak: i32,
    sf_banks: [[i32; MAX_SF_BANDS]; 2],
    saved_sf_bank: usize,
    active_sf_bank: usize,
    saved_tier: usize,
    vec_coeff_limit: usize,
    coeffs: [f32; FRAME_SAMPLES],
    pub(super) ring: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl ChannelState {
    fn fresh() -> Self {
        Self {
            last_block_len: FRAME_SAMPLES,
            has_coeffs: false,
            sf_count: 0,
            sf_lens: [0; MAX_TILE_SUBFRAMES],
            sf_cursor: 0,
            samples_done: 0,
            quant_step: 0,
            can_reuse_sf: false,
            sf_step: 1,
            sf_peak: 0,
            sf_banks: [[0; MAX_SF_BANDS]; 2],
            saved_sf_bank: 0,
            active_sf_bank: 0,
            saved_tier: 0,
            vec_coeff_limit: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            ring: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }

    fn reset_frame_progress(&mut self) {
        self.samples_done = 0;
        self.sf_cursor = 0;
        self.can_reuse_sf = false;
    }
}

/// Serializable inter-context overlap state transferred across chained XMA voices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlapState {
    /// Previous subframe window length per channel (`128`, `256`, or `512`).
    pub window_len: [u16; 2],
    /// Interleaved half-frame (`256 * channels`) pending overlap samples.
    pub tail_pcm: Vec<i16>,
}

/// Compatibility alias for callers naming the overlap carry type `Carry`.
pub type Carry = OverlapState;

/// Stateful mono or stereo XMA2 frame decoder.
#[derive(Clone)]
pub struct Decoder {
    channel_count: usize,
    pub(super) bands: BandGeometry,
    pub(super) channels: [ChannelState; 2],
}

impl Decoder {
    /// Creates a new mono (`1`) or stereo (`2`) decoder for `sample_rate` Hz.
    pub fn new(channels: usize, sample_rate: u32) -> Self {
        let clamped = channels.clamp(1, 2);
        Self {
            channel_count: clamped,
            bands: BandGeometry::build(sample_rate),
            channels: [ChannelState::fresh(), ChannelState::fresh()],
        }
    }

    pub fn channels(&self) -> usize {
        self.channel_count
    }

    /// Clears overlap buffers and channel history (used on stream seek or restart).
    pub fn reset(&mut self) {
        self.channels = [ChannelState::fresh(), ChannelState::fresh()];
    }

    /// Decodes one frame (`data`, `bits`) and appends `FRAME_SAMPLES * channels`
    /// interleaved 16-bit PCM samples to `out`. On bitstream error, clears the
    /// current frame and overlap tail to silence while preserving frame timing.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        let mut reader = BitReader::new(data, bits);
        let declared_bits = reader.take_bits(FRAME_LEN_FIELD_BITS) as usize;
        let status = self.decode_frame_body(&mut reader, declared_bits);
        if status.is_err() {
            for c in 0..self.channel_count {
                self.channels[c].ring.fill(0.0);
            }
        }

        out.reserve(FRAME_SAMPLES * self.channel_count);
        if self.channel_count == 2 {
            for (&l, &r) in self.channels[0].ring[..FRAME_SAMPLES]
                .iter()
                .zip(&self.channels[1].ring[..FRAME_SAMPLES])
            {
                out.push(f32_to_pcm16(l));
                out.push(f32_to_pcm16(r));
            }
        } else {
            for &s in &self.channels[0].ring[..FRAME_SAMPLES] {
                out.push(f32_to_pcm16(s));
            }
        }

        for c in 0..self.channel_count {
            self.channels[c].ring.copy_within(FRAME_SAMPLES.., 0);
        }
        status
    }

    /// Snapshots each channel's block length and pending half-frame overlap so a
    /// successor XMA context can continue decoding without a seam click.
    pub fn carry(&self) -> OverlapState {
        let half = FRAME_SAMPLES / 2;
        let mut tail_pcm = Vec::with_capacity(half * self.channel_count);
        for i in 0..half {
            for c in 0..self.channel_count {
                tail_pcm.push(f32_to_pcm16(self.channels[c].ring[i]));
            }
        }
        OverlapState {
            window_len: [
                self.channels[0].last_block_len as u16,
                self.channels[1].last_block_len as u16,
            ],
            tail_pcm,
        }
    }

    /// Restores overlap state produced by [`Decoder::carry`]. Returns `false`
    /// without mutating this decoder if the carry does not match channel count
    /// or valid subframe sizes.
    pub fn resume(&mut self, saved: &OverlapState) -> bool {
        let expected_len = (FRAME_SAMPLES / 2) * self.channel_count;
        if saved.tail_pcm.len() != expected_len {
            return false;
        }
        for c in 0..self.channel_count {
            let win_len = usize::from(saved.window_len[c]);
            if !(SUBFRAME_SAMPLES..=FRAME_SAMPLES).contains(&win_len) || !win_len.is_power_of_two()
            {
                return false;
            }
        }

        self.reset();
        let half = FRAME_SAMPLES / 2;
        for c in 0..self.channel_count {
            self.channels[c].last_block_len = usize::from(saved.window_len[c]);
            for i in 0..half {
                let sample = saved.tail_pcm[i * self.channel_count + c];
                self.channels[c].ring[i] = f32::from(sample) / 32768.0;
            }
        }
        true
    }

    /// Emits the trailing half-frame overlap (`256 * channels` samples) and
    /// resets the decoder state.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        let half = FRAME_SAMPLES / 2;
        out.reserve(half * self.channel_count);
        for i in 0..half {
            for c in 0..self.channel_count {
                out.push(f32_to_pcm16(self.channels[c].ring[i]));
            }
        }
        self.reset();
    }

    fn decode_frame_body(
        &mut self,
        reader: &mut BitReader<'_>,
        declared_bits: usize,
    ) -> Result<(), Error> {
        self.parse_tile_layout(reader)?;

        if self.channel_count > 1 && reader.take_flag() && reader.take_flag() {
            let bits = (self.channel_count * self.channel_count * 4) as u32;
            reader.take_bits(bits);
        }
        reader.take_bits(8);
        if reader.take_flag() {
            let trim_width = floor_log2(FRAME_SAMPLES * 2);
            if reader.take_flag() {
                reader.take_bits(trim_width);
            }
            if reader.take_flag() {
                reader.take_bits(trim_width);
            }
        }

        for c in 0..self.channel_count {
            self.channels[c].reset_frame_progress();
        }

        while !self.decode_subframe(reader)? {}

        if reader.is_past_end() || reader.position() > declared_bits {
            return Err(Error("frame bit budget exceeded"));
        }
        Ok(())
    }

    fn parse_subframe_size(reader: &mut BitReader<'_>, cursor: usize) -> Result<usize, Error> {
        if cursor == FRAME_SAMPLES - SUBFRAME_SAMPLES {
            return Ok(SUBFRAME_SAMPLES);
        }
        let shift = if reader.take_flag() {
            1 + reader.take_bits(1)
        } else {
            0
        };
        let len = FRAME_SAMPLES >> shift;
        if len < SUBFRAME_SAMPLES {
            return Err(Error("invalid subframe size"));
        }
        Ok(len)
    }

    fn parse_tile_layout(&mut self, reader: &mut BitReader<'_>) -> Result<(), Error> {
        for c in 0..self.channel_count {
            self.channels[c].sf_count = 0;
        }
        let uniform = reader.take_flag();
        let mut filled = [0usize; 2];
        let mut cursor = 0usize;
        let mut ready_channels = self.channel_count;

        while cursor < FRAME_SAMPLES && !reader.is_past_end() {
            let mut active = [false; 2];
            for c in 0..self.channel_count {
                active[c] = filled[c] == cursor
                    && (uniform
                        || ready_channels == 1
                        || cursor == FRAME_SAMPLES - SUBFRAME_SAMPLES
                        || reader.take_flag());
            }
            let sf_len = Self::parse_subframe_size(reader, cursor)?;
            cursor += sf_len;

            for c in 0..self.channel_count {
                if active[c] {
                    let ch = &mut self.channels[c];
                    if ch.sf_count >= MAX_TILE_SUBFRAMES {
                        return Err(Error("subframe table overflow"));
                    }
                    ch.sf_lens[ch.sf_count] = sf_len;
                    ch.sf_count += 1;
                    filled[c] += sf_len;
                    if filled[c] > FRAME_SAMPLES {
                        return Err(Error("tile exceeds frame length"));
                    }
                } else if filled[c] <= cursor {
                    if filled[c] < cursor {
                        cursor = filled[c];
                        ready_channels = 0;
                    }
                    ready_channels += 1;
                }
            }
        }

        if reader.is_past_end() {
            return Err(Error("truncated tile header"));
        }
        Ok(())
    }

    fn decode_subframe(&mut self, reader: &mut BitReader<'_>) -> Result<bool, Error> {
        let mut min_offset = FRAME_SAMPLES;
        let mut sf_len = FRAME_SAMPLES;
        for c in 0..self.channel_count {
            let ch = &self.channels[c];
            if ch.samples_done < min_offset {
                min_offset = ch.samples_done;
                sf_len = ch.sf_lens[ch.sf_cursor.min(MAX_TILE_SUBFRAMES - 1)];
            }
        }

        let mut remaining_total = FRAME_SAMPLES * self.channel_count;
        let mut group = [0usize; 2];
        let mut group_len = 0usize;
        for c in 0..self.channel_count {
            let ch = &mut self.channels[c];
            remaining_total -= ch.samples_done;
            if ch.samples_done == min_offset
                && ch.sf_cursor < ch.sf_count
                && ch.sf_lens[ch.sf_cursor] == sf_len
            {
                remaining_total -= sf_len;
                ch.samples_done += sf_len;
                group[group_len] = c;
                group_len += 1;
            }
        }
        if group_len == 0 {
            return Err(Error("empty subframe channel group"));
        }

        let tier = floor_log2(FRAME_SAMPLES / sf_len) as usize;
        let num_bands = self.bands.band_counts[tier];
        let esc_run_bits = floor_log2(sf_len - 1) + 1;

        if reader.take_flag() {
            let mut pad = reader.take_bits(2) as usize;
            if pad == 0 {
                let len_w = reader.take_bits(4);
                pad = reader.take_bits(len_w) as usize + 1;
            }
            reader.skip_bits(pad);
        }
        if reader.take_flag() {
            return Err(Error("nonzero reserved subframe bit"));
        }

        let mut decorr_on = false;
        let mut decorr_bands = [false; MAX_SF_BANDS];
        if self.channel_count > 1 {
            if reader.take_flag() {
                return Err(Error("unexpected channel grouping bit"));
            }
            if group_len == 2 {
                if !reader.take_flag() {
                    decorr_on = true;
                } else if reader.take_flag() {
                    return Err(Error("unsupported stereo transform"));
                }
            }
            if decorr_on {
                if reader.take_flag() {
                    decorr_bands.fill(true);
                } else {
                    for band in &mut decorr_bands[..num_bands] {
                        *band = reader.take_flag();
                    }
                }
            }
        }

        let active_chs = &group[..group_len];
        let mut any_transmitted = false;
        for &c in active_chs {
            let flag = reader.take_flag();
            self.channels[c].has_coeffs = flag;
            any_transmitted |= flag;
        }

        let mut explicit_vec_count = false;
        if any_transmitted {
            explicit_vec_count = reader.take_flag();
            if explicit_vec_count {
                let count_bits = floor_log2(sf_len.div_ceil(4)) + 1;
                for &c in active_chs {
                    let count = (reader.take_bits(count_bits) as usize) << 2;
                    if count > sf_len {
                        return Err(Error("vector coefficient count out of range"));
                    }
                    self.channels[c].vec_coeff_limit = count;
                }
            } else {
                for &c in active_chs {
                    self.channels[c].vec_coeff_limit = sf_len;
                }
            }

            let mut base_q = 90i32;
            let mut delta = reader.take_signed(6);
            base_q += delta;
            if delta == -32 || delta == 31 {
                let neg = delta == -32;
                let mut extra = 0i32;
                while reader.position() + 5 < reader.limit {
                    delta = reader.take_bits(5) as i32;
                    if delta != 31 {
                        break;
                    }
                    extra += 31;
                }
                base_q += if neg { -(extra + delta) } else { extra + delta };
            }

            if active_chs.len() == 1 {
                self.channels[active_chs[0]].quant_step = base_q;
            } else {
                let mod_bits = reader.take_bits(3);
                for &c in active_chs {
                    let mut q = base_q;
                    if reader.take_flag() {
                        q += if mod_bits > 0 {
                            reader.take_bits(mod_bits) as i32 + 1
                        } else {
                            1
                        };
                    }
                    self.channels[c].quant_step = q;
                }
            }

            self.decode_scale_factors(reader, active_chs, tier, num_bands)?;
        }

        for &c in active_chs {
            if self.channels[c].has_coeffs && reader.has_bits_left() {
                decode_channel_coeffs(
                    reader,
                    &mut self.channels[c],
                    sf_len,
                    explicit_vec_count,
                    esc_run_bits,
                )?;
            } else {
                self.channels[c].coeffs[..sf_len].fill(0.0);
            }
        }

        let dst_pos = min_offset + FRAME_SAMPLES / 2;
        if any_transmitted {
            if decorr_on && active_chs.len() == 2 {
                apply_stereo_decorr(
                    &mut self.channels,
                    &self.bands.band_edges[tier],
                    &decorr_bands[..num_bands],
                    sf_len,
                );
            }

            let edges = &self.bands.band_edges[tier];
            let imdct_scale = 2.0 / (sf_len as f32) / 32768.0;
            let mut scaled = [0.0f32; FRAME_SAMPLES];
            for &c in active_chs {
                let ch = &mut self.channels[c];
                let sf = &ch.sf_banks[ch.active_sf_bank];
                for band in 0..num_bands {
                    let lo = edges[band];
                    let hi = edges[band + 1].min(sf_len);
                    let exp = ch.quant_step - (ch.sf_peak - sf[band]) * ch.sf_step;
                    let gain = dequant_gain(exp);
                    for (dst, &raw) in scaled[lo..hi].iter_mut().zip(&ch.coeffs[lo..hi]) {
                        *dst = raw * gain;
                    }
                }
                imdct_half(
                    &scaled[..sf_len],
                    &mut ch.ring[dst_pos..dst_pos + sf_len],
                    imdct_scale,
                );
            }
        } else {
            for &c in active_chs {
                self.channels[c].ring[dst_pos..dst_pos + sf_len].fill(0.0);
            }
        }

        let wins = sine_windows();
        for &c in active_chs {
            let ch = &mut self.channels[c];
            let mut w_len = ch.last_block_len;
            let mut w_start = dst_pos - w_len / 2;
            if sf_len < w_len {
                w_start += (w_len - sf_len) / 2;
                w_len = sf_len;
            }
            let win_idx = floor_log2(w_len) as usize - 7;
            fold_sine_overlap(&mut ch.ring[w_start..w_start + w_len], &wins[win_idx]);
            ch.last_block_len = sf_len;
        }

        for &c in active_chs {
            let ch = &mut self.channels[c];
            if ch.sf_cursor >= ch.sf_count {
                return Err(Error("subframe index overrun"));
            }
            ch.sf_cursor += 1;
        }
        if reader.is_past_end() {
            return Err(Error("subframe bitstream overread"));
        }
        Ok(remaining_total == 0)
    }

    fn decode_scale_factors(
        &mut self,
        reader: &mut BitReader<'_>,
        active_chs: &[usize],
        tier: usize,
        num_bands: usize,
    ) -> Result<(), Error> {
        let bank = huffman_bank();
        for &c in active_chs {
            let remap = self.bands.sf_remap[tier][self.channels[c].saved_tier];
            let ch = &mut self.channels[c];
            let write_slot = 1 - ch.saved_sf_bank;
            ch.active_sf_bank = write_slot;

            if ch.can_reuse_sf {
                let prev = ch.sf_banks[ch.saved_sf_bank];
                for band in 0..num_bands {
                    ch.sf_banks[write_slot][band] = prev[remap[band]];
                }
            }

            if ch.sf_cursor == 0 || reader.take_flag() {
                if !ch.can_reuse_sf {
                    ch.sf_step = reader.take_bits(2) as i32 + 1;
                    let mut val = 45 / ch.sf_step;
                    for band in 0..num_bands {
                        val += bank.sf_delta.decode(reader);
                        ch.sf_banks[write_slot][band] = val;
                    }
                } else {
                    let mut band = 0usize;
                    while band < num_bands {
                        let sym = bank.sf_run_level.decode(reader);
                        let (skip, mag, is_neg) = match sym {
                            1 => break,
                            0 => {
                                let raw = reader.take_bits(14);
                                (
                                    ((raw & 0x3F) >> 1) as usize,
                                    (raw >> 6) as i32,
                                    (raw & 1) == 0,
                                )
                            }
                            idx => (
                                usize::from(SCALE_RL_RUN[idx as usize]),
                                i32::from(SCALE_RL_LEVEL[idx as usize]),
                                !reader.take_flag(),
                            ),
                        };
                        band += skip;
                        if band >= num_bands {
                            return Err(Error("scale factor run overflow"));
                        }
                        ch.sf_banks[write_slot][band] += if is_neg { -mag } else { mag };
                        band += 1;
                    }
                }
                ch.saved_sf_bank = write_slot;
                ch.saved_tier = tier;
                ch.can_reuse_sf = true;
            }

            let active = &ch.sf_banks[ch.active_sf_bank][..num_bands];
            ch.sf_peak = active.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }
}

fn decode_channel_coeffs(
    reader: &mut BitReader<'_>,
    ch: &mut ChannelState,
    sf_len: usize,
    explicit_vec_count: bool,
    esc_run_bits: u32,
) -> Result<(), Error> {
    let bank = huffman_bank();
    let rl_table = usize::from(reader.take_flag());
    let (runs, levels): (&[u16], &[f32]) = if rl_table == 1 {
        (&COEF1_RUN, &COEF1_LEVEL)
    } else {
        (&COEF0_RUN, &COEF0_LEVEL)
    };

    let mut pos = 0usize;
    let mut zero_streak = 0usize;
    let mut switch_to_rl = false;
    let zero_limit = sf_len >> 8;

    while (explicit_vec_count || !switch_to_rl) && pos + 3 < ch.vec_coeff_limit {
        let mut quad = [0u32; 4];
        let v4 = bank.vec4.decode(reader);
        if v4 >= 0 {
            let bits = v4 as u32;
            quad = [
                (bits >> 12) & 0xF,
                (bits >> 8) & 0xF,
                (bits >> 4) & 0xF,
                bits & 0xF,
            ];
        } else {
            for pair_off in [0usize, 2] {
                let v2 = bank.vec2.decode(reader);
                if v2 >= 0 {
                    let bits = v2 as u32;
                    quad[pair_off] = bits >> 4;
                    quad[pair_off + 1] = bits & 0xF;
                } else {
                    for slot in &mut quad[pair_off..pair_off + 2] {
                        let mut mag = bank.vec1.decode(reader) as u32;
                        if mag as usize == VEC1.len() - 1 {
                            mag += read_escape_uint(reader);
                        }
                        *slot = mag;
                    }
                }
            }
        }

        for mag in quad {
            if mag != 0 {
                let positive = reader.take_flag();
                ch.coeffs[pos] = if positive { mag as f32 } else { -(mag as f32) };
                zero_streak = 0;
            } else {
                ch.coeffs[pos] = 0.0;
                zero_streak += 1;
                if zero_streak > zero_limit {
                    switch_to_rl = true;
                }
            }
            pos += 1;
        }
        if reader.is_past_end() {
            return Err(Error("vector coefficient overread"));
        }
    }

    if pos < sf_len {
        ch.coeffs[pos..sf_len].fill(0.0);
        let wrap_mask = sf_len - 1;
        while pos < sf_len {
            let sym = bank.coeff_rl[rl_table].decode(reader);
            if sym > 1 {
                pos += usize::from(runs[sym as usize]);
                let positive = reader.take_flag();
                let lv = levels[sym as usize];
                ch.coeffs[pos & wrap_mask] = if positive { lv } else { -lv };
            } else if sym == 1 {
                break;
            } else {
                let mag = read_escape_uint(reader) as i32;
                if reader.take_flag() {
                    if reader.take_flag() {
                        if reader.take_flag() {
                            break;
                        }
                        pos += reader.take_bits(esc_run_bits) as usize + 4;
                    } else {
                        pos += reader.take_bits(2) as usize + 1;
                    }
                }
                let positive = reader.take_flag();
                ch.coeffs[pos & wrap_mask] = if positive { mag as f32 } else { -(mag as f32) };
            }
            if reader.is_past_end() {
                return Err(Error("run-level coefficient overread"));
            }
            pos += 1;
        }
    }
    Ok(())
}

fn apply_stereo_decorr(
    channels: &mut [ChannelState; 2],
    edges: &[usize; MAX_SF_BANDS + 1],
    decorr_bands: &[bool],
    sf_len: usize,
) {
    const SQRT2_APPROX: f32 = 181.0 / 128.0;
    let [left, right] = channels;
    for (band, &use_ms) in decorr_bands.iter().enumerate() {
        let lo = edges[band];
        let hi = edges[band + 1].min(sf_len);
        if use_ms {
            for k in lo..hi {
                let (m, s) = (left.coeffs[k], right.coeffs[k]);
                left.coeffs[k] = m - s;
                right.coeffs[k] = m + s;
            }
        } else {
            for k in lo..hi {
                left.coeffs[k] *= SQRT2_APPROX;
                right.coeffs[k] *= SQRT2_APPROX;
            }
        }
    }
}
