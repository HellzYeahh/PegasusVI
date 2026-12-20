//! Xbox XMA2 packet demuxer and WMA Pro audio frame decoder.
//!
//! XMA2 streams encapsulate mono or stereo 512-sample WMA Pro frames inside
//! fixed 2048-byte packets. The implementation is split across focused
//! submodules:
//! - [`packet`]: 32-bit big-endian packet header parsing & cross-packet frame extraction
//! - [`huffman`]: MSB-first frame bitstream reader & two-level O(1) prefix code tables
//! - [`imdct`]: precomputed Stockham radix-4/radix-2 inverse MDCT & sine overlap windows
//! - [`decoder`]: WMA Pro tile layout, scale factors, vector/run-level coefficients, and overlap carry

mod decoder;
mod huffman;
mod imdct;
mod packet;
mod tables;
#[cfg(test)]
mod tests;

use std::fmt;

pub use self::decoder::{Carry, Decoder, OverlapState};
pub use self::packet::{Frame, FrameInfo, FrameMeta, Packet, packet, read_frame, read_frame_into};

/// Fixed XMA2 packet size in bytes.
pub const PACKET_BYTES: usize = 2048;
pub(self) const PACKET_BITS: usize = PACKET_BYTES * 8;
pub(self) const PKT_HEADER_BITS: usize = 32;

/// Decoded samples per channel emitted by a single XMA2 frame.
pub const FRAME_SAMPLES: usize = 512;
/// Smallest XMA2 subframe granularity in samples per channel.
pub const SUBFRAME_SAMPLES: usize = 128;

pub(self) const FRAME_LEN_FIELD_BITS: u32 = 15;
pub(self) const FRAME_END_SENTINEL: usize = 0x7FFF;
pub(self) const SIZE_TIERS: usize = 3;
pub(self) const MAX_SF_BANDS: usize = 29;
pub(self) const MAX_TILE_SUBFRAMES: usize = 32;

/// Error returned when an XMA2 frame bitstream is malformed or truncated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "XMA2 decode error: {}", self.0)
    }
}

impl std::error::Error for Error {}
