//! The DXIL program inside a container's `DXIL` (or `STAT`) part.
//!
//! ```text
//! 0x00  program version u32   (kind << 16 | major << 4 | minor)
//! 0x04  size in dwords u32
//! 0x08  "DXIL"                <- bitcode offset is relative to here
//! 0x0C  dxil version u32
//! 0x10  bitcode offset u32    (16 in standard PC DXIL)
//! 0x14  bitcode size u32
//! ```

use crate::ShaderError;
use crate::dxbc::u32_at;

const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    fn from_raw(v: u16) -> Self {
        use ShaderKind::*;
        match v {
            0 => Pixel,
            1 => Vertex,
            2 => Geometry,
            3 => Hull,
            4 => Domain,
            5 => Compute,
            6 => Library,
            7 => RayGeneration,
            8 => Intersection,
            9 => AnyHit,
            10 => ClosestHit,
            11 => Miss,
            12 => Callable,
            13 => Mesh,
            14 => Amplification,
            15 => Node,
            other => Unknown(other),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DxilProgram<'a> {
    pub kind: ShaderKind,
    pub shader_model: (u8, u8),
    pub dxil_version: u32,
    /// LLVM bitcode (starts with `BC C0 DE`).
    pub bitcode: &'a [u8],
    /// Bytes between the bitcode header and the bitcode. Empty on PC.
    pub prefix: &'a [u8],
    /// Bytes after the bitcode, up to the program size. Empty on PC.
    pub trailer: &'a [u8],
}

/// Xbox additions recognised around the bitcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XboxExtras {
    /// The prefix starts with an `XDAT` table.
    pub xdat: bool,
    /// The trailer contains an `xbop` blob (compiler options).
    pub xbop: bool,
}

impl<'a> DxilProgram<'a> {
    pub fn parse(part: &'a [u8]) -> Result<Self, ShaderError> {
        use ShaderError::Malformed;

        // The part can include bytes beyond the declared program. Work
        // relative to its DXIL header so no offset + length can wrap.
        let words = u32_at(part, 4)? as usize;
        let program = words
            .checked_mul(4)
            .filter(|&size| size >= 24)
            .and_then(|size| part.get(..size))
            .ok_or(Malformed("program size disagrees with part size"))?;
        let (version, dxil) = program.split_at(8);
        if !dxil.starts_with(b"DXIL") {
            return Err(Malformed("missing DXIL magic"));
        }
        let offset = u32_at(dxil, 8)? as usize;
        let len = u32_at(dxil, 12)? as usize;
        let bounds = || Malformed("bitcode out of bounds");
        let (before, payload) = dxil.split_at_checked(offset).ok_or_else(bounds)?;
        let (bitcode, trailer) = payload.split_at_checked(len).ok_or_else(bounds)?;
        if !bitcode.starts_with(&LLVM_BITCODE_MAGIC) {
            return Err(Malformed("bitcode lacks LLVM magic"));
        }
        let prefix = before
            .get(16..)
            .ok_or(Malformed("bitcode offset too small"))?;
        Ok(Self {
            kind: ShaderKind::from_raw(u16::from_le_bytes([version[2], version[3]])),
            shader_model: (version[0] >> 4, version[0] & 15),
            dxil_version: u32_at(dxil, 4)?,
            bitcode,
            prefix,
            trailer,
        })
    }

    /// True for a program laid out exactly like PC DXIL.
    pub fn is_standard_layout(&self) -> bool {
        self.prefix.is_empty() && self.trailer.is_empty()
    }

    pub fn xbox_extras(&self) -> XboxExtras {
        XboxExtras {
            xdat: self.prefix.starts_with(b"XDAT"),
            // The options marker may be unaligned, including after another 'x'.
            xbop: self
                .trailer
                .split(|&byte| byte == b'x')
                .skip(1)
                .any(|suffix| suffix.starts_with(b"bop")),
        }
    }
}

#[test]
fn program_relative_ranges() {
    use ShaderError::Malformed;
    let mut data =
        *b"\x65\0\x0d\0\x09\0\0\0DXIL\x06\0\x01\0\x14\0\0\0\x04\0\0\0XDATBC\xc0\xdexbopTAIL";
    let xbox = DxilProgram::parse(&data).unwrap();
    assert_eq!(xbox.kind, ShaderKind::Mesh);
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
