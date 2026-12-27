//! Zero-copy DXBC binary container parser and single-pass FourCC section index.
//!
//! Binary layout:
//! - `0x00..0x04`: ASCII magic `"DXBC"`
//! - `0x04..0x14`: 16-byte container digest
//! - `0x14..0x18`: `(major: u16, minor: u16)` little-endian version
//! - `0x18..0x1C`: declared container byte length (`u32`)
//! - `0x1C..0x20`: part directory entry count (`u32`)
//! - `0x20..`: `count` little-endian `u32` byte offsets into the container;
//!   each part starts with `fourcc[4]`, `payload_len: u32`, `payload[payload_len]`.

use std::fmt;

use crate::ShaderError;

const DXBC_MAGIC: &[u8; 4] = b"DXBC";
const HEADER_LEN: usize = 0x20;
const MAX_PART_COUNT: usize = 256;
const ABSENT_SLOT: u16 = u16::MAX;
const KNOWN_SLOT_COUNT: usize = 12;

/// Four-byte ASCII section tag inside a DXBC container.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct FourCC(pub [u8; 4]);

impl FourCC {
    pub const DXIL: FourCC = FourCC(*b"DXIL");
    pub const STAT: FourCC = FourCC(*b"STAT");
    pub const RTS0: FourCC = FourCC(*b"RTS0");
    pub const PSV0: FourCC = FourCC(*b"PSV0");
    pub const ISG1: FourCC = FourCC(*b"ISG1");
    pub const OSG1: FourCC = FourCC(*b"OSG1");
    /// Per-primitive outputs of a mesh shader.
    pub const PSG1: FourCC = FourCC(*b"PSG1");
    pub const SFI0: FourCC = FourCC(*b"SFI0");
    pub const HASH: FourCC = FourCC(*b"HASH");
    pub const ILDB: FourCC = FourCC(*b"ILDB");
    pub const ILDN: FourCC = FourCC(*b"ILDN");
    /// Xbox precompiled GFX10 (`FSPX`) compute shader payload (e.g. FidelityFX).
    pub const ACCC: FourCC = FourCC(*b"ACCC");

    #[inline]
    const fn known_slot(self) -> Option<usize> {
        match &self.0 {
            b"DXIL" => Some(0),
            b"STAT" => Some(1),
            b"RTS0" => Some(2),
            b"PSV0" => Some(3),
            b"ISG1" => Some(4),
            b"OSG1" => Some(5),
            b"PSG1" => Some(6),
            b"SFI0" => Some(7),
            b"HASH" => Some(8),
            b"ILDB" => Some(9),
            b"ILDN" => Some(10),
            b"ACCC" => Some(11),
            _ => None,
        }
    }
}

impl fmt::Display for FourCC {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut printable = [b'.'; 4];
        for (dst, &byte) in printable.iter_mut().zip(&self.0) {
            if byte.is_ascii_graphic() {
                *dst = byte;
            }
        }
        // SAFETY: every byte in `printable` is guaranteed printable ASCII (`0x21..=0x7E` or `b'.'`).
        let text = std::str::from_utf8(&printable).expect("printable ASCII FourCC");
        f.write_str(text)
    }
}

impl fmt::Debug for FourCC {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Zero-copy binary reader over a borrowed byte slice.
#[derive(Clone, Copy)]
pub(crate) struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    #[inline]
    pub(crate) const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub(crate) fn remaining(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    #[inline]
    pub(crate) fn take_bytes<const N: usize>(&mut self) -> Result<[u8; N], ShaderError> {
        let tail = self.remaining();
        let (head, _) = tail
            .split_first_chunk::<N>()
            .ok_or(ShaderError::Malformed("truncated"))?;
        self.pos += N;
        Ok(*head)
    }

    #[inline]
    pub(crate) fn take_u16(&mut self) -> Result<u16, ShaderError> {
        self.take_bytes::<2>().map(u16::from_le_bytes)
    }

    #[inline]
    pub(crate) fn take_u32(&mut self) -> Result<u32, ShaderError> {
        self.take_bytes::<4>().map(u32::from_le_bytes)
    }
}

/// Borrowed FourCC-tagged chunk inside a [`Container`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part<'a> {
    pub fourcc: FourCC,
    /// Byte offset of the part header within the container.
    pub offset: usize,
    /// Borrowed part payload slice.
    pub data: &'a [u8],
}

/// Validated DXBC header metadata produced without allocating a part list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header<'a> {
    pub digest: [u8; 16],
    pub version: (u16, u16),
    pub size: usize,
    pub part_count: usize,
    pub raw: &'a [u8],
}

impl<'a> Header<'a> {
    /// Parses and validates the 32-byte DXBC header without scanning parts.
    pub fn parse(data: &'a [u8]) -> Result<Self, ShaderError> {
        if data.len() < HEADER_LEN || &data[..4] != DXBC_MAGIC {
            return Err(ShaderError::NotDxbc);
        }
        let mut cursor = ByteCursor::new(&data[4..HEADER_LEN]);
        let digest = cursor.take_bytes::<16>()?;
        let major = cursor.take_u16()?;
        let minor = cursor.take_u16()?;
        let size = cursor.take_u32()? as usize;
        let part_count = cursor.take_u32()? as usize;

        if size < HEADER_LEN || size > data.len() {
            return Err(ShaderError::Malformed("container size disagrees with data"));
        }
        if part_count > MAX_PART_COUNT {
            return Err(ShaderError::Malformed("implausible part count"));
        }
        Ok(Self {
            digest,
            version: (major, minor),
            size,
            part_count,
            raw: &data[..size],
        })
    }

    #[inline]
    fn decode_part_at(&self, offset: usize) -> Result<Part<'a>, ShaderError> {
        let (tag, after_tag) = self
            .raw
            .get(offset..)
            .and_then(<[u8]>::split_first_chunk::<4>)
            .ok_or(ShaderError::Malformed("part header out of bounds"))?;
        let mut cursor = ByteCursor::new(after_tag);
        let payload_len = cursor.take_u32()? as usize;
        let payload = cursor
            .remaining()
            .get(..payload_len)
            .ok_or(ShaderError::Malformed("part data out of bounds"))?;
        Ok(Part {
            fourcc: FourCC(*tag),
            offset,
            data: payload,
        })
    }
}

/// Compact O(1) first-occurrence directory index for well-known DXBC section tags.
#[derive(Debug, Clone, Copy)]
struct SectionIndex {
    slots: [u16; KNOWN_SLOT_COUNT],
}

impl SectionIndex {
    const EMPTY: Self = Self {
        slots: [ABSENT_SLOT; KNOWN_SLOT_COUNT],
    };

    #[inline]
    fn record_first(&mut self, tag: FourCC, part_idx: usize) {
        if let Some(slot) = tag.known_slot()
            && self.slots[slot] == ABSENT_SLOT
        {
            self.slots[slot] = part_idx as u16;
        }
    }

    #[inline]
    fn lookup(&self, tag: FourCC) -> Option<usize> {
        let slot = tag.known_slot()?;
        let idx = self.slots[slot];
        (idx != ABSENT_SLOT).then_some(idx as usize)
    }
}

/// Parsed DXBC container with borrowed slices and an O(1) well-known section index.
#[derive(Debug, Clone)]
pub struct Container<'a> {
    pub digest: [u8; 16],
    pub version: (u16, u16),
    /// Validated byte length declared in the DXBC header.
    pub size: usize,
    pub parts: Vec<Part<'a>>,
    /// Exact container byte slice (`&input[..size]`) used for shader hashing.
    pub raw: &'a [u8],
    index: SectionIndex,
}

impl<'a> Container<'a> {
    /// Parses a DXBC container in a single pass, building its part table and section index.
    pub fn parse(data: &'a [u8]) -> Result<Self, ShaderError> {
        let hdr = Header::parse(data)?;
        let mut dir = ByteCursor::new(&hdr.raw[HEADER_LEN..]);
        let max_entries = dir.remaining().len() / 4;
        let mut parts = Vec::with_capacity(hdr.part_count.min(max_entries));
        let mut index = SectionIndex::EMPTY;

        // Decode directory entries lazily so an invalid earlier part offset is
        // reported before a truncated trailing offset table.
        for slot in 0..hdr.part_count {
            let offset = dir.take_u32()? as usize;
            let part = hdr.decode_part_at(offset)?;
            index.record_first(part.fourcc, slot);
            parts.push(part);
        }

        Ok(Self {
            digest: hdr.digest,
            version: hdr.version,
            size: hdr.size,
            parts,
            raw: hdr.raw,
            index,
        })
    }

    /// Zero-allocation lookup for a single FourCC part directly from raw container bytes.
    pub fn find_part_in(data: &'a [u8], target: FourCC) -> Result<Option<Part<'a>>, ShaderError> {
        let hdr = Header::parse(data)?;
        let mut dir = ByteCursor::new(&hdr.raw[HEADER_LEN..]);
        for _ in 0..hdr.part_count {
            let offset = dir.take_u32()? as usize;
            let part = hdr.decode_part_at(offset)?;
            if part.fourcc == target {
                return Ok(Some(part));
            }
        }
        Ok(None)
    }

    /// Returns the first part matching `fourcc` in directory order.
    #[inline]
    pub fn part(&self, fourcc: FourCC) -> Option<&Part<'a>> {
        if fourcc.known_slot().is_some() {
            return self
                .index
                .lookup(fourcc)
                .and_then(|idx| self.parts.get(idx));
        }
        self.parts.iter().find(|entry| entry.fourcc == fourcc)
    }

    /// Convenience helper returning the borrowed payload bytes of the first matching part.
    #[inline]
    pub fn part_data(&self, fourcc: FourCC) -> Option<&'a [u8]> {
        self.part(fourcc).map(|p| p.data)
    }
}

#[inline]
fn read_fixed<const N: usize>(data: &[u8], at: usize) -> Result<[u8; N], ShaderError> {
    let tail = data.get(at..).ok_or(ShaderError::Malformed("truncated"))?;
    tail.first_chunk::<N>()
        .copied()
        .ok_or(ShaderError::Malformed("truncated"))
}

#[inline]
pub(crate) fn u32_at(data: &[u8], at: usize) -> Result<u32, ShaderError> {
    read_fixed::<4>(data, at).map(u32::from_le_bytes)
}

#[inline]
pub(crate) fn u64_at(data: &[u8], at: usize) -> Result<u64, ShaderError> {
    read_fixed::<8>(data, at).map(u64::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_dxbc(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
        let dir_end = HEADER_LEN + parts.len() * 4;
        let mut blob = vec![0u8; dir_end];
        blob[..4].copy_from_slice(DXBC_MAGIC);
        blob[20..22].copy_from_slice(&1u16.to_le_bytes());
        blob[22..24].copy_from_slice(&0u16.to_le_bytes());
        blob[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
        for (i, &(tag, payload)) in parts.iter().enumerate() {
            let off = blob.len() as u32;
            blob[HEADER_LEN + i * 4..HEADER_LEN + (i + 1) * 4].copy_from_slice(&off.to_le_bytes());
            blob.extend_from_slice(&tag.0);
            blob.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            blob.extend_from_slice(payload);
        }
        let total = blob.len() as u32;
        blob[24..28].copy_from_slice(&total.to_le_bytes());
        blob
    }

    #[test]
    fn bounds_and_error_order() {
        use ShaderError::Malformed;
        assert_eq!(u64_at(&[0; 8], usize::MAX), Err(Malformed("truncated")));
        let mut bytes = [0u8; 48];
        bytes[..4].copy_from_slice(b"DXBC");
        bytes[24] = 36;
        bytes[28] = 2;
        bytes[32] = 40;
        let error = |data: &[u8]| Container::parse(data).unwrap_err();
        assert_eq!(error(&bytes), Malformed("part header out of bounds"));
        bytes[32] = 32;
        assert_eq!(error(&bytes), Malformed("truncated"));
        bytes[24] = 48;
        bytes[32] = 40;
        bytes[36] = 40;
        bytes[44] = 1;
        assert_eq!(error(&bytes), Malformed("part data out of bounds"));
        bytes[44] = 0;
        assert_eq!(Container::parse(&bytes).unwrap().parts.len(), 2);
    }

    #[test]
    fn display_and_duplicate_tags() {
        let tag = FourCC([b'!', b' ', 0x7f, 0xff]);
        assert_eq!(format!("{tag:?}"), "!...");
        let mut bytes = [0u8; 56];
        bytes[..4].copy_from_slice(b"DXBC");
        bytes[24] = 56;
        bytes[28] = 2;
        bytes[32] = 48;
        bytes[36] = 40;
        bytes[40..44].copy_from_slice(&tag.0);
        bytes[48..52].copy_from_slice(&tag.0);
        let container = Container::parse(&bytes).unwrap();
        assert_eq!(container.part(tag).unwrap().offset, 48);
        assert!(container.part(FourCC::DXIL).is_none());
    }

    #[test]
    fn section_index_and_zero_copy_lookup_agree() {
        let blob = build_dxbc(&[
            (FourCC::RTS0, b"root"),
            (FourCC::DXIL, b"first_dxil"),
            (FourCC::DXIL, b"second_dxil"),
            (FourCC(*b"CUST"), b"custom"),
        ]);
        let container = Container::parse(&blob).unwrap();
        assert_eq!(container.version, (1, 0));
        assert_eq!(container.size, blob.len());
        assert_eq!(container.raw, blob.as_slice());
        assert_eq!(container.part_data(FourCC::RTS0), Some(b"root".as_slice()));
        assert_eq!(
            container.part_data(FourCC::DXIL),
            Some(b"first_dxil".as_slice())
        );
        assert_eq!(
            container.part_data(FourCC(*b"CUST")),
            Some(b"custom".as_slice())
        );
        assert_eq!(container.part(FourCC::PSV0), None);
        assert_eq!(
            Container::find_part_in(&blob, FourCC::DXIL)
                .unwrap()
                .map(|p| p.data),
            Some(b"first_dxil".as_slice())
        );
        assert_eq!(Container::find_part_in(&blob, FourCC::HASH).unwrap(), None);
    }
}
