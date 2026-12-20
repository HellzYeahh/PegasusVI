//! The DXBC container: a header, then a table of FourCC-tagged parts.
//!
//! ```text
//! 0x00  "DXBC"
//! 0x04  digest[16]
//! 0x14  version major u16, minor u16
//! 0x18  total size u32
//! 0x1C  part count u32
//! 0x20  part offsets u32[count]
//! part: fourcc[4], size u32, data[size]
//! ```

use crate::ShaderError;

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
}

impl std::fmt::Debug for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self)
    }
}

impl std::fmt::Display for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for &b in &self.0 {
            let c = if b.is_ascii_graphic() { b as char } else { '.' };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Part<'a> {
    pub fourcc: FourCC,
    /// Offset of the part header within the container.
    pub offset: usize,
    pub data: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct Container<'a> {
    pub digest: [u8; 16],
    pub version: (u16, u16),
    /// Validated byte length declared in the DXBC header.
    pub size: usize, // exact container span in bytes
    pub parts: Vec<Part<'a>>,
    /// Exact container byte slice (`&input[..size]`) used for shader hashing.
    pub raw: &'a [u8], // header-bounded DXBC slice
}

const HEADER_SIZE: usize = 0x20;
const MAX_PARTS: usize = 256;

impl<'a> Container<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, ShaderError> {
        let header = data
            .first_chunk::<HEADER_SIZE>()
            .filter(|h| h.starts_with(b"DXBC"))
            .ok_or(ShaderError::NotDxbc)?;
        let digest = bytes_at(header, 4)?;
        let version = (u16_at(header, 20)?, u16_at(header, 22)?);
        let size = u32_at(data, 0x18)? as usize;
        if size > data.len() || size < HEADER_SIZE {
            return Err(ShaderError::Malformed("container size disagrees with data"));
        }
        let raw = &data[..size];
        let count = u32_at(raw, 0x1C)? as usize;
        if count > MAX_PARTS {
            return Err(ShaderError::Malformed("implausible part count"));
        }
        // Read in table order, including aliases. A bad earlier part takes
        // precedence over a missing later offset.
        let capacity = count.min((size - HEADER_SIZE) / 4);
        let mut parts = Vec::with_capacity(capacity);
        for i in 0..count {
            let offset = u32_at(raw, HEADER_SIZE + 4 * i)? as usize;
            // Bound each untrusted integer before adding it to a slice index.
            let tag = if offset <= size {
                raw.get(offset..offset + 4)
            } else {
                None
            };
            let fourcc = tag
                .and_then(|bytes| bytes.try_into().ok())
                .map(FourCC)
                .ok_or(ShaderError::Malformed("part header out of bounds"))?;
            let part_len = u32_at(raw, offset + 4)? as usize;
            let part_data_out_of_bounds = ShaderError::Malformed("part data out of bounds");
            if part_len > size {
                return Err(part_data_out_of_bounds);
            }
            let body = raw
                .get(offset + 8..offset + 8 + part_len)
                .ok_or(part_data_out_of_bounds)?;
            parts.push(Part {
                fourcc,
                offset,
                data: body,
            });
        }
        Ok(Container {
            digest,
            version,
            size,
            parts,
            raw,
        })
    }

    pub fn part(&self, fourcc: FourCC) -> Option<&Part<'a>> {
        self.parts.iter().find(|p| p.fourcc == fourcc)
    }
}

fn bytes_at<const N: usize>(data: &[u8], at: usize) -> Result<[u8; N], ShaderError> {
    data.get(at..)
        .and_then(<[u8]>::first_chunk)
        .copied()
        .ok_or(ShaderError::Malformed("truncated"))
}

pub(crate) fn u16_at(data: &[u8], at: usize) -> Result<u16, ShaderError> {
    bytes_at(data, at).map(u16::from_le_bytes)
}

pub(crate) fn u32_at(data: &[u8], at: usize) -> Result<u32, ShaderError> {
    bytes_at(data, at).map(u32::from_le_bytes)
}

pub(crate) fn u64_at(data: &[u8], at: usize) -> Result<u64, ShaderError> {
    bytes_at(data, at).map(u64::from_le_bytes)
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
