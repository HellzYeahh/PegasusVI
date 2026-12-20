//! Published PE/COFF (PE32+) field offsets, header flags, and safe raw-byte locators.
//!
//! Consumers such as `pegasus-loader` rely on these offsets to locate and patch
//! fields inside an already-validated PE32+ image buffer.

/// Offset of the 32-bit PE header pointer (`e_lfanew`) inside `IMAGE_DOS_HEADER`.
pub const DOS_E_LFANEW: usize = 0x3C;

/// Byte width of the leading `"PE\0\0"` NT signature.
pub const NT_SIGNATURE_SIZE: usize = 0x04;

/// Byte width of `IMAGE_FILE_HEADER` (COFF header).
pub const FILE_HEADER_SIZE: usize = 0x14;

/// Offset of `SizeOfOptionalHeader` (u16) inside `IMAGE_FILE_HEADER`.
const COFF_OPT_HEADER_SIZE_OFFSET: usize = 0x10;

/// Offset of `Characteristics` (u16) inside `IMAGE_FILE_HEADER`.
pub const FILE_HEADER_CHARACTERISTICS: usize = 0x12;

/// Offset of `AddressOfEntryPoint` (u32) inside `IMAGE_OPTIONAL_HEADER64`.
pub const OPT_ADDRESS_OF_ENTRY_POINT: usize = 0x10;

/// Offset of `CheckSum` (u32) inside `IMAGE_OPTIONAL_HEADER64`.
pub const OPT_CHECKSUM: usize = 0x40;

/// Offset of `DllCharacteristics` (u16) inside `IMAGE_OPTIONAL_HEADER64`.
pub const OPT_DLL_CHARACTERISTICS: usize = 0x46;

/// Offset of `NumberOfRvaAndSizes` (u32) inside `IMAGE_OPTIONAL_HEADER64`.
pub const OPT_NUMBER_OF_RVA_AND_SIZES: usize = 0x6C;

/// Offset of `DataDirectory[0]` inside `IMAGE_OPTIONAL_HEADER64`.
pub const OPT_DATA_DIRECTORY: usize = 0x70;

/// Byte width of a single `IMAGE_DATA_DIRECTORY` `{ VirtualAddress: u32, Size: u32 }`.
pub const DATA_DIRECTORY_SIZE: usize = 0x08;

/// Offset of `AddressOfCallBacks` (u64 VA) inside `IMAGE_TLS_DIRECTORY64`.
pub const TLS64_ADDRESS_OF_CALLBACKS: usize = 0x18;

const NT_MAGIC: &[u8; NT_SIGNATURE_SIZE] = b"PE\0\0";

/// Standard PE data directory indices (`IMAGE_DIRECTORY_ENTRY_*`).
pub mod dir {
    pub const IMPORT: usize = 0x01;
    pub const EXCEPTION: usize = 0x03;
    pub const BASERELOC: usize = 0x05;
    pub const LOAD_CONFIG: usize = 0x0A;
    pub const BOUND_IMPORT: usize = 0x0B;
    pub const IAT: usize = 0x0C;
}

/// Bitmasks for `IMAGE_FILE_HEADER::Characteristics`.
pub mod file_flags {
    pub const RELOCS_STRIPPED: u16 = 1 << 0;
    pub const DLL: u16 = 1 << 13;
}

/// Bitmasks for `IMAGE_OPTIONAL_HEADER64::DllCharacteristics`.
pub mod dll_flags {
    pub const HIGH_ENTROPY_VA: u16 = 1 << 5;
    pub const DYNAMIC_BASE: u16 = 1 << 6;
    pub const FORCE_INTEGRITY: u16 = 1 << 7;
    pub const NX_COMPAT: u16 = 1 << 8;
    pub const APPCONTAINER: u16 = 1 << 12;
    pub const GUARD_CF: u16 = 1 << 14;
}

/// Known `IMAGE_OPTIONAL_HEADER64::Subsystem` identifiers.
pub mod subsystem {
    pub const WINDOWS_GUI: u16 = 0x02;
    pub const WINDOWS_CUI: u16 = 0x03;
    pub const XBOX: u16 = 0x0E;
    pub const XBOX_CODE_CATALOG: u16 = 0x11;
}

/// Bounds-checked view over raw PE bytes for resolving header file offsets.
struct RawPeView<'a> {
    bytes: &'a [u8],
}

impl<'a> RawPeView<'a> {
    #[inline]
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    #[inline]
    fn read_array<const N: usize>(&self, offset: usize) -> Option<[u8; N]> {
        let end = offset.checked_add(N)?;
        let slice = self.bytes.get(offset..end)?;
        slice.try_into().ok()
    }

    #[inline]
    fn le_u16(&self, offset: usize) -> Option<u16> {
        self.read_array::<2>(offset).map(u16::from_le_bytes)
    }

    #[inline]
    fn le_u32(&self, offset: usize) -> Option<u32> {
        self.read_array::<4>(offset).map(u32::from_le_bytes)
    }

    #[inline]
    fn le_u64(&self, offset: usize) -> Option<u64> {
        self.read_array::<8>(offset).map(u64::from_le_bytes)
    }

    fn coff_offset(&self) -> Option<usize> {
        let pe_off = self.le_u32(DOS_E_LFANEW)? as usize;
        let magic = self.read_array::<NT_SIGNATURE_SIZE>(pe_off)?;
        if &magic != NT_MAGIC {
            return None;
        }
        let coff = pe_off.checked_add(NT_SIGNATURE_SIZE)?;
        let coff_end = coff.checked_add(FILE_HEADER_SIZE)?;
        (coff_end <= self.bytes.len()).then_some(coff)
    }

    /// Returns `(offset, slice)` of the optional header bounded by `SizeOfOptionalHeader`,
    /// rejecting headers too short to reach the data directory array.
    fn optional_header_span(&self) -> Option<(usize, &'a [u8])> {
        let coff = self.coff_offset()?;
        let opt_size = usize::from(self.le_u16(coff.checked_add(COFF_OPT_HEADER_SIZE_OFFSET)?)?);
        if opt_size < OPT_DATA_DIRECTORY {
            return None;
        }
        let opt_start = coff.checked_add(FILE_HEADER_SIZE)?;
        let opt_end = opt_start.checked_add(opt_size)?;
        let opt_slice = self.bytes.get(opt_start..opt_end)?;
        Some((opt_start, opt_slice))
    }

    fn directory_offset(&self, index: usize) -> Option<usize> {
        let (opt_start, opt_slice) = self.optional_header_span()?;
        let declared_dirs = RawPeView::new(opt_slice).le_u32(OPT_NUMBER_OF_RVA_AND_SIZES)? as usize;
        let dir_table_bytes = opt_slice.len() - OPT_DATA_DIRECTORY;
        let max_dirs = dir_table_bytes / DATA_DIRECTORY_SIZE;
        if declared_dirs > max_dirs || index >= declared_dirs {
            return None;
        }
        let rel = OPT_DATA_DIRECTORY.checked_add(index.checked_mul(DATA_DIRECTORY_SIZE)?)?;
        opt_start.checked_add(rel)
    }
}

/// Returns the byte offset of `IMAGE_FILE_HEADER` (immediately after `"PE\0\0"`).
pub fn file_header_offset(data: &[u8]) -> Option<usize> {
    RawPeView::new(data).coff_offset()
}

/// Returns the byte offset of `IMAGE_OPTIONAL_HEADER64` from the start of `data`.
pub fn optional_header_offset(data: &[u8]) -> Option<usize> {
    RawPeView::new(data)
        .optional_header_span()
        .map(|(off, _)| off)
}

/// Returns the byte offset of `DataDirectory[index]` if it lies completely within
/// both `NumberOfRvaAndSizes` and `SizeOfOptionalHeader`.
pub fn data_directory_offset(data: &[u8], index: usize) -> Option<usize> {
    RawPeView::new(data).directory_offset(index)
}

/// Reads an unaligned little-endian `u32` at byte offset `at`, returning `None` if out of bounds.
pub fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    RawPeView::new(data).le_u32(at)
}

/// Reads an unaligned little-endian `u64` at byte offset `at`, returning `None` if out of bounds.
pub fn read_u64(data: &[u8], at: usize) -> Option<u64> {
    RawPeView::new(data).le_u64(at)
}

#[cfg(test)]
mod layout_tests {
    use super::{
        DATA_DIRECTORY_SIZE, DOS_E_LFANEW, FILE_HEADER_CHARACTERISTICS, FILE_HEADER_SIZE,
        NT_SIGNATURE_SIZE, OPT_ADDRESS_OF_ENTRY_POINT, OPT_CHECKSUM, OPT_DATA_DIRECTORY,
        OPT_DLL_CHARACTERISTICS, OPT_NUMBER_OF_RVA_AND_SIZES, TLS64_ADDRESS_OF_CALLBACKS,
        data_directory_offset, dll_flags, file_flags, file_header_offset, optional_header_offset,
        read_u32, read_u64, subsystem,
    };

    #[test]
    fn spec_constants_match_pe32plus_abi() {
        assert_eq!(DOS_E_LFANEW, 0x3C);
        assert_eq!(NT_SIGNATURE_SIZE, 4);
        assert_eq!(FILE_HEADER_SIZE, 20);
        assert_eq!(FILE_HEADER_CHARACTERISTICS, 18);
        assert_eq!(OPT_ADDRESS_OF_ENTRY_POINT, 16);
        assert_eq!(OPT_CHECKSUM, 64);
        assert_eq!(OPT_DLL_CHARACTERISTICS, 70);
        assert_eq!(OPT_NUMBER_OF_RVA_AND_SIZES, 108);
        assert_eq!(OPT_DATA_DIRECTORY, 112);
        assert_eq!(DATA_DIRECTORY_SIZE, 8);
        assert_eq!(TLS64_ADDRESS_OF_CALLBACKS, 24);
        assert_eq!(file_flags::RELOCS_STRIPPED, 0x0001);
        assert_eq!(file_flags::DLL, 0x2000);
        assert_eq!(dll_flags::HIGH_ENTROPY_VA, 0x0020);
        assert_eq!(dll_flags::DYNAMIC_BASE, 0x0040);
        assert_eq!(dll_flags::FORCE_INTEGRITY, 0x0080);
        assert_eq!(dll_flags::NX_COMPAT, 0x0100);
        assert_eq!(dll_flags::APPCONTAINER, 0x1000);
        assert_eq!(dll_flags::GUARD_CF, 0x4000);
        assert_eq!(subsystem::WINDOWS_GUI, 2);
        assert_eq!(subsystem::WINDOWS_CUI, 3);
        assert_eq!(subsystem::XBOX, 14);
        assert_eq!(subsystem::XBOX_CODE_CATALOG, 17);
    }

    #[test]
    fn rejects_invalid_magic_and_overflowing_offsets() {
        let mut buf = vec![0u8; 0x100];
        buf[DOS_E_LFANEW..DOS_E_LFANEW + 4].copy_from_slice(&0x40u32.to_le_bytes());
        buf[0x40..0x44].copy_from_slice(b"NE\0\0");
        assert_eq!(file_header_offset(&buf), None);
        assert_eq!(optional_header_offset(&buf), None);
        assert_eq!(data_directory_offset(&buf, 0), None);
        assert_eq!(read_u32(&buf, usize::MAX - 1), None);
        assert_eq!(read_u64(&buf, usize::MAX - 3), None);
    }
}
