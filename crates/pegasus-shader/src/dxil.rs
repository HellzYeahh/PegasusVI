//! Zero-copy DXIL program chunk parser for `DXIL` and `STAT` container parts.
//!
//! Layout relative to the part start:
//! - `0x00..0x04`: `program_version` (`(kind << 16) | (major << 4) | minor`)
//! - `0x04..0x08`: `program_dwords` (total program length in 32-bit words)
//! - `0x08..0x0C`: `"DXIL"` bitcode header magic (`bitcode_offset` origin)
//! - `0x0C..0x10`: `dxil_version`
//! - `0x10..0x14`: `bitcode_offset` relative to `0x08` (`16` on PC DXIL)
//! - `0x14..0x18`: `bitcode_size` in bytes

use crate::ShaderError;
use crate::dxbc::ByteCursor;

const PROGRAM_HEADER_LEN: usize = 8;
const BITCODE_HEADER_LEN: usize = 16;
const MIN_PROGRAM_BYTES: usize = PROGRAM_HEADER_LEN + BITCODE_HEADER_LEN;
const DXIL_HEADER_MAGIC: &[u8; 4] = b"DXIL";
const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

/// Direct3D shader stage encoded in the upper 16 bits of the DXIL program header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderKind {
    Pixel,
    Vertex,
    Geometry,
    Hull,
    Domain,
    Compute,
    Library,
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
    Mesh,
    Amplification,
    Node,
    Unknown(u16),
}

impl ShaderKind {
    #[inline]
    pub const fn from_raw(code: u16) -> Self {
        match code {
            0 => Self::Pixel,
            1 => Self::Vertex,
            2 => Self::Geometry,
            3 => Self::Hull,
            4 => Self::Domain,
            5 => Self::Compute,
            6 => Self::Library,
            7 => Self::RayGeneration,
            8 => Self::Intersection,
            9 => Self::AnyHit,
            10 => Self::ClosestHit,
            11 => Self::Miss,
            12 => Self::Callable,
            13 => Self::Mesh,
            14 => Self::Amplification,
            15 => Self::Node,
            other => Self::Unknown(other),
        }
    }

    #[inline]
    pub const fn as_raw(self) -> u16 {
        match self {
            Self::Pixel => 0,
            Self::Vertex => 1,
            Self::Geometry => 2,
            Self::Hull => 3,
            Self::Domain => 4,
            Self::Compute => 5,
            Self::Library => 6,
            Self::RayGeneration => 7,
            Self::Intersection => 8,
            Self::AnyHit => 9,
            Self::ClosestHit => 10,
            Self::Miss => 11,
            Self::Callable => 12,
            Self::Mesh => 13,
            Self::Amplification => 14,
            Self::Node => 15,
            Self::Unknown(v) => v,
        }
    }
}

/// Zero-copy view of a validated DXIL program chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DxilProgram<'a> {
    pub kind: ShaderKind,
    pub shader_model: (u8, u8),
    pub dxil_version: u32,
    /// Borrowed LLVM bitcode stream starting with `42 43 C0 DE`.
    pub bitcode: &'a [u8],
    /// Console prefix bytes between the bitcode header and bitcode (empty on PC).
    pub prefix: &'a [u8],
    /// Trailing bytes between the bitcode end and the declared program end (empty on PC).
    pub trailer: &'a [u8],
}

/// Xbox Series console extensions carried around the DXIL bitcode payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XboxExtras {
    /// Prefix begins with an `XDAT` native-shader metadata table.
    pub xdat: bool,
    /// Trailer contains an `xbop` compiler-options blob marker.
    pub xbop: bool,
}

impl<'a> DxilProgram<'a> {
    /// Parses a DXIL/STAT part into borrowed bitcode, prefix, and trailer slices.
    pub fn parse(part: &'a [u8]) -> Result<Self, ShaderError> {
        let mut outer = ByteCursor::new(part);
        let version_word = outer.take_u32()?;
        let dword_count = outer.take_u32()? as usize;

        let program_bytes = dword_count
            .checked_mul(4)
            .filter(|&n| n >= MIN_PROGRAM_BYTES)
            .and_then(|n| part.get(..n))
            .ok_or(ShaderError::Malformed(
                "program size disagrees with part size",
            ))?;

        let dxil_region = &program_bytes[PROGRAM_HEADER_LEN..];
        let mut hdr = ByteCursor::new(dxil_region);
        if &hdr.take_bytes::<4>()? != DXIL_HEADER_MAGIC {
            return Err(ShaderError::Malformed("missing DXIL magic"));
        }
        let dxil_version = hdr.take_u32()?;
        let bitcode_offset = hdr.take_u32()? as usize;
        let bitcode_len = hdr.take_u32()? as usize;

        let (before_bc, from_bc) = dxil_region
            .split_at_checked(bitcode_offset)
            .ok_or(ShaderError::Malformed("bitcode out of bounds"))?;
        let (bitcode, trailer) = from_bc
            .split_at_checked(bitcode_len)
            .ok_or(ShaderError::Malformed("bitcode out of bounds"))?;
        if !bitcode.starts_with(&LLVM_BITCODE_MAGIC) {
            return Err(ShaderError::Malformed("bitcode lacks LLVM magic"));
        }
        let prefix = before_bc
            .get(BITCODE_HEADER_LEN..)
            .ok_or(ShaderError::Malformed("bitcode offset too small"))?;

        let sm_byte = (version_word & 0xFF) as u8;
        let kind_raw = (version_word >> 16) as u16;
        Ok(Self {
            kind: ShaderKind::from_raw(kind_raw),
            shader_model: (sm_byte >> 4, sm_byte & 0x0F),
            dxil_version,
            bitcode,
            prefix,
            trailer,
        })
    }

    /// Returns `true` when the program has standard PC DXIL framing (empty prefix and trailer).
    #[inline]
    pub const fn is_standard_layout(&self) -> bool {
        self.prefix.is_empty() && self.trailer.is_empty()
    }

    /// Probes prefix and trailer regions for Xbox `XDAT` and `xbop` markers.
    #[inline]
    pub fn xbox_extras(&self) -> XboxExtras {
        XboxExtras {
            xdat: self.prefix.starts_with(b"XDAT"),
            xbop: self.trailer.windows(4).any(|tag| tag == b"xbop"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_relative_ranges() {
        use ShaderError::Malformed;
        let mut data =
            *b"\x65\0\x0d\0\x09\0\0\0DXIL\x06\0\x01\0\x14\0\0\0\x04\0\0\0XDATBC\xc0\xdexbopTAIL";
        let xbox = DxilProgram::parse(&data).unwrap();
        assert_eq!(xbox.kind, ShaderKind::Mesh);
        assert_eq!(xbox.kind.as_raw(), 13);
        assert_eq!(xbox.shader_model, (6, 5));
        assert_eq!(xbox.dxil_version, 0x10006);
        assert_eq!(
            xbox.xbox_extras(),
            XboxExtras {
                xdat: true,
                xbop: true
            }
        );
        assert_eq!(xbox.trailer, b"xbop");
        for (trailer, found) in [(b"xxbop".as_slice(), true), (b"bopxbo", false)] {
            let embedded = DxilProgram { trailer, ..xbox };
            assert_eq!(embedded.xbox_extras().xbop, found);
        }
        for end in 0..36 {
            assert!(DxilProgram::parse(&data[..end]).is_err());
        }
        data[20] = 9;
        assert_eq!(
            DxilProgram::parse(&data).unwrap_err(),
            Malformed("bitcode out of bounds")
        );
        data[20] = 4;
        data[4] = 7;
        data[16] = 16;
        data[24..28].copy_from_slice(&LLVM_BITCODE_MAGIC);
        assert!(DxilProgram::parse(&data).unwrap().is_standard_layout());
        data[16] = 4;
        assert_eq!(
            DxilProgram::parse(&data).unwrap_err(),
            Malformed("bitcode lacks LLVM magic")
        );
        data[12..16].copy_from_slice(&LLVM_BITCODE_MAGIC);
        assert_eq!(
            DxilProgram::parse(&data).unwrap_err(),
            Malformed("bitcode offset too small")
        );
        data[16..20].fill(0xff);
        assert_eq!(
            DxilProgram::parse(&data).unwrap_err(),
            Malformed("bitcode out of bounds")
        );
    }

    #[test]
    fn shader_kind_roundtrip() {
        for raw in 0..=20u16 {
            assert_eq!(ShaderKind::from_raw(raw).as_raw(), raw);
        }
    }
}
