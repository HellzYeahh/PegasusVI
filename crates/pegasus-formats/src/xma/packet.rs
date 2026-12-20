//! XMA2 2048-byte packet header decoding and cross-packet frame extraction.

use super::{FRAME_END_SENTINEL, FRAME_LEN_FIELD_BITS, PACKET_BITS, PACKET_BYTES, PKT_HEADER_BITS};

/// Decoded fields of a 32-bit XMA2 packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

/// Parses the 32-bit big-endian header of packet `index` inside `data`.
pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let byte_off = index.checked_mul(PACKET_BYTES)?;
    let hdr_bytes: [u8; 4] = data
        .get(byte_off..byte_off.checked_add(4)?)?
        .try_into()
        .ok()?;
    let raw = u32::from_be_bytes(hdr_bytes);
    Some(Packet {
        frames: raw >> 26,
        first_frame_bit: (raw >> 11) & 0x7FFF,
        skip: raw & 0xFF,
    })
}

/// Extracted frame bit length and stream traversal offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInfo {
    pub bits: usize,
    pub start: usize,
    pub next: Option<usize>,
}

/// Compatibility alias for callers referencing `FrameMeta`.
pub type FrameMeta = FrameInfo;

/// Owned frame payload gathered across one or more XMA2 packets.
#[derive(Debug, Clone)]
pub struct Frame {
    pub data: Vec<u8>,
    pub bits: usize,
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit-level cursor traversing packet payloads while automatically skipping
/// 32-bit packet headers and interleaved sibling-stream packets.
pub(super) struct PacketWalker<'a> {
    stream: &'a [u8],
    pub(super) bit_pos: usize,
}

impl<'a> PacketWalker<'a> {
    #[inline]
    pub(super) fn new(stream: &'a [u8], bit_pos: usize) -> Self {
        Self { stream, bit_pos }
    }

    #[inline]
    fn skip_header_if_at_boundary(&mut self) -> Option<()> {
        if !self.bit_pos.is_multiple_of(PACKET_BITS) {
            return Some(());
        }
        let pkt_idx = self.bit_pos / PACKET_BITS;
        let target_pkt = if pkt_idx == 0 {
            0
        } else {
            let prev_skip = packet(self.stream, pkt_idx - 1)?.skip as usize;
            pkt_idx.checked_add(prev_skip)?
        };
        self.bit_pos = target_pkt
            .checked_mul(PACKET_BITS)?
            .checked_add(PKT_HEADER_BITS)?;
        Some(())
    }

    #[inline]
    fn pull_one_bit(&mut self) -> Option<u32> {
        self.skip_header_if_at_boundary()?;
        let byte = *self.stream.get(self.bit_pos >> 3)?;
        let val = u32::from((byte >> (7 - (self.bit_pos & 7))) & 1);
        self.bit_pos = self.bit_pos.checked_add(1)?;
        Some(val)
    }

    #[inline]
    pub(super) fn pull_bits(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        let in_pkt = self.bit_pos % PACKET_BITS;
        if count <= 24 && in_pkt != 0 && in_pkt + count as usize <= PACKET_BITS {
            let byte_off = self.bit_pos >> 3;
            if let Some(win) = self.stream.get(byte_off..byte_off.checked_add(4)?) {
                let raw = u32::from_be_bytes([win[0], win[1], win[2], win[3]]);
                let shift = self.bit_pos & 7;
                self.bit_pos += count as usize;
                return Some((raw << shift) >> (32 - count));
            }
        }
        let mut acc = 0u32;
        for _ in 0..count {
            acc = (acc << 1) | self.pull_one_bit()?;
        }
        Some(acc)
    }

    pub(super) fn copy_bits_into(&mut self, total_bits: usize, dst: &mut Vec<u8>) -> Option<()> {
        let mut full_bytes = total_bits >> 3;
        while full_bytes > 0 {
            self.skip_header_if_at_boundary()?;
            let in_pkt = self.bit_pos % PACKET_BITS;
            let bytes_before_edge = (PACKET_BITS - in_pkt) >> 3;
            if bytes_before_edge == 0 {
                let bridged = self.pull_bits(8)? as u8;
                dst.push(bridged);
                full_bytes -= 1;
                continue;
            }
            let span_bytes = full_bytes.min(bytes_before_edge);
            let src_byte = self.bit_pos >> 3;
            let bit_shift = self.bit_pos & 7;
            if bit_shift == 0 {
                let end_byte = src_byte.checked_add(span_bytes)?;
                dst.extend_from_slice(self.stream.get(src_byte..end_byte)?);
            } else {
                let end_byte = src_byte.checked_add(span_bytes)?.checked_add(1)?;
                let slice = self.stream.get(src_byte..end_byte)?;
                let right_shift = 8 - bit_shift;
                let mut i = 0;
                while i + 8 <= span_bytes {
                    let hi = u64::from_be_bytes(slice[i..i + 8].try_into().unwrap());
                    let lo = u64::from(slice[i + 8]);
                    let shifted = (hi << bit_shift) | (lo >> right_shift);
                    dst.extend_from_slice(&shifted.to_be_bytes());
                    i += 8;
                }
                while i < span_bytes {
                    dst.push((slice[i] << bit_shift) | (slice[i + 1] >> right_shift));
                    i += 1;
                }
            }
            self.bit_pos += span_bytes * 8;
            full_bytes -= span_bytes;
        }

        let rem = (total_bits & 7) as u32;
        if rem != 0 {
            let tail = self.pull_bits(rem)?;
            dst.push((tail << (8 - rem)) as u8);
        }
        Some(())
    }
}

/// Extracts the XMA2 frame beginning at `bit_start` into reusable buffer `dst`
/// and resolves the bit offset of the following frame in the stream.
pub fn read_frame_into(stream: &[u8], bit_start: usize, dst: &mut Vec<u8>) -> Option<FrameMeta> {
    dst.clear();
    let frame_bits = PacketWalker::new(stream, bit_start).pull_bits(FRAME_LEN_FIELD_BITS)? as usize;
    if frame_bits <= FRAME_LEN_FIELD_BITS as usize || frame_bits == FRAME_END_SENTINEL {
        return None;
    }

    dst.reserve(frame_bits.div_ceil(8));
    let mut walker = PacketWalker::new(stream, bit_start);
    if walker.copy_bits_into(frame_bits, dst).is_none() {
        dst.clear();
        return None;
    }

    let next = locate_successor_frame(stream, bit_start, walker.bit_pos);
    Some(FrameInfo {
        bits: frame_bits,
        start: bit_start,
        next,
    })
}

/// Extracts one XMA2 frame at `start` into a freshly allocated [`Frame`].
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut payload = Vec::new();
    let meta = read_frame_into(data, start, &mut payload)?;
    Some(Frame {
        data: payload,
        bits: meta.bits,
        start: meta.start,
        next: meta.next,
    })
}

/// Determines the bit offset where the next frame starts after `[start_bit, end_bit)`.
pub(super) fn locate_successor_frame(
    stream: &[u8],
    start_bit: usize,
    end_bit: usize,
) -> Option<usize> {
    let origin_pkt = start_bit / PACKET_BITS;
    let origin_hdr = packet(stream, origin_pkt)?;
    let pkt_end_bit = origin_pkt.checked_add(1)?.checked_mul(PACKET_BITS)?;
    let mut cursor = origin_pkt
        .checked_mul(PACKET_BITS)?
        .checked_add(PKT_HEADER_BITS)?
        .checked_add(origin_hdr.first_frame_bit as usize)?;
    let mut earlier_frames = 0u32;

    while cursor < start_bit {
        let len_bits = if cursor.checked_add(FRAME_LEN_FIELD_BITS as usize)? <= pkt_end_bit
            && let Some(win) = stream.get((cursor >> 3)..(cursor >> 3).checked_add(4)?)
        {
            let word = u32::from_be_bytes([win[0], win[1], win[2], win[3]]);
            ((word << (cursor & 7)) >> (32 - FRAME_LEN_FIELD_BITS)) as usize
        } else {
            PacketWalker::new(stream, cursor).pull_bits(FRAME_LEN_FIELD_BITS)? as usize
        };
        if len_bits <= FRAME_LEN_FIELD_BITS as usize || len_bits == FRAME_END_SENTINEL {
            return None;
        }
        cursor = cursor.checked_add(len_bits)?;
        earlier_frames = earlier_frames.checked_add(1)?;
    }

    let final_in_origin = earlier_frames.saturating_add(1) >= origin_hdr.frames;
    let finish_pkt = end_bit / PACKET_BITS;
    let ended_at_edge = end_bit.is_multiple_of(PACKET_BITS);
    let ended_in_continuation =
        finish_pkt != origin_pkt && !ended_at_edge && packet(stream, finish_pkt)?.frames == 0;

    let candidate = if ended_at_edge
        || (final_in_origin && finish_pkt == origin_pkt)
        || ended_in_continuation
    {
        let tail_pkt = end_bit.checked_sub(1)? / PACKET_BITS;
        let skip = if tail_pkt == origin_pkt {
            origin_hdr.skip as usize
        } else {
            packet(stream, tail_pkt)?.skip as usize
        };
        let mut next_pkt = tail_pkt.checked_add(1)?.checked_add(skip)?;
        let mut next_hdr = packet(stream, next_pkt)?;
        while next_hdr.frames == 0 {
            next_pkt = next_pkt
                .checked_add(1)?
                .checked_add(next_hdr.skip as usize)?;
            next_hdr = packet(stream, next_pkt)?;
        }
        next_pkt
            .checked_mul(PACKET_BITS)?
            .checked_add(PKT_HEADER_BITS)?
            .checked_add(next_hdr.first_frame_bit as usize)?
    } else {
        end_bit
    };

    (candidate > start_bit && (candidate >> 3) < stream.len()).then_some(candidate)
}
