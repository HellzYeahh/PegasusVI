//! Read-only parser for PE32+ (AMD64) executables/DLLs and COFF import archives.
//!
//! Xbox Series titles and console system modules use standard x86-64 PE32+ images.
//! This crate performs strictly read-only inspection; binary patching happens in
//! `pegasus-loader` using the header offset helpers exported from [`layout`].

mod image;
pub mod implib;
pub mod layout;

pub use crate::image::{
    CodeViewInfo, ExportInfo, ImageInfo, ImportEntry, ImportModule, ImportSymbol, SectionInfo,
    TlsInfo,
};

/// COFF machine identifier for x86-64 (`IMAGE_FILE_MACHINE_AMD64`).
pub const MACHINE_AMD64: u16 = 0x8664;

/// Failure returned when inspecting a PE32+ image or COFF archive.
#[derive(thiserror::Error, Debug)]
pub enum PeError {
    /// Truncated, out-of-bounds, misaligned, or structurally inconsistent image data.
    #[error("malformed image: {0}")]
    Malformed(String),
    /// Well-formed image targeting an architecture or PE variant we do not load.
    #[error("unsupported image: {0}")]
    Unsupported(String),
}

pub(crate) type PeResult<T> = std::result::Result<T, PeError>;

impl PeError {
    pub(crate) fn malformed(detail: impl Into<String>) -> Self {
        Self::Malformed(detail.into())
    }

    pub(crate) fn unsupported(detail: impl Into<String>) -> Self {
        Self::Unsupported(detail.into())
    }
}

impl From<object::read::Error> for PeError {
    fn from(err: object::read::Error) -> Self {
        Self::Malformed(err.to_string())
    }
}

#[cfg(test)]
mod pe_unit_tests {
    use crate::{ImageInfo, ImportSymbol, MACHINE_AMD64, PeError, layout};

    const PE_OFFSET: usize = 0x80;
    const OPT_OFFSET: usize = PE_OFFSET + 4 + 20;
    const DIR_OFFSET: usize = OPT_OFFSET + layout::OPT_DATA_DIRECTORY;
    const SEC_TABLE_OFFSET: usize = OPT_OFFSET + 240;
    const PREFERRED_BASE: u64 = 0x1_4000_0000;

    /// Minimal PE32+ synthetic builder for boundary and invariant unit tests.
    struct SyntheticPe {
        buf: Vec<u8>,
    }

    impl SyntheticPe {
        /// Builds a 0x600-byte PE32+ DLL targeting Xbox with two sections:
        /// - `.rdata`: RVA `0x1000`, virtual `0x380`, raw `0x400` at file `0x200` (includes raw padding)
        /// - `.bss`:   RVA `0x2000`, virtual `0x100`, raw `0` (pure zero-fill storage for IATs)
        fn new_xbox_dll() -> Self {
            let mut pe = Self {
                buf: vec![0u8; 0x600],
            };
            pe.put_bytes(0, b"MZ");
            pe.put_u32(layout::DOS_E_LFANEW, PE_OFFSET as u32);
            pe.put_bytes(PE_OFFSET, b"PE\0\0");
            // COFF header: AMD64, 2 sections, timestamp 123, opt size 240, DLL + EXECUTABLE_IMAGE.
            pe.put_u16(PE_OFFSET + 4, MACHINE_AMD64);
            pe.put_u16(PE_OFFSET + 6, 2);
            pe.put_u32(PE_OFFSET + 8, 123);
            pe.put_u16(PE_OFFSET + 20, 240);
            pe.put_u16(PE_OFFSET + 22, 0x2002);

            // Optional header (PE32+ magic 0x20B).
            pe.put_u16(OPT_OFFSET, 0x020B);
            pe.put_u32(OPT_OFFSET + layout::OPT_ADDRESS_OF_ENTRY_POINT, 0x1000);
            pe.put_u32(OPT_OFFSET + 20, 0x1000);
            pe.put_u64(OPT_OFFSET + 24, PREFERRED_BASE);
            pe.put_u32(OPT_OFFSET + 32, 0x1000);
            pe.put_u32(OPT_OFFSET + 36, 0x200);
            pe.put_u32(OPT_OFFSET + 56, 0x3000);
            pe.put_u32(OPT_OFFSET + 60, 0x200);
            pe.put_u16(OPT_OFFSET + 68, layout::subsystem::XBOX);
            pe.put_u16(OPT_OFFSET + layout::OPT_DLL_CHARACTERISTICS, 0x0100);
            pe.put_u32(OPT_OFFSET + layout::OPT_NUMBER_OF_RVA_AND_SIZES, 16);

            // Section 0: .rdata
            pe.put_bytes(SEC_TABLE_OFFSET, b".rdata");
            pe.put_u32s(SEC_TABLE_OFFSET + 8, &[0x380, 0x1000, 0x400, 0x200]);

            // Section 1: .bss
            pe.put_bytes(SEC_TABLE_OFFSET + 40, b".bss");
            pe.put_u32s(SEC_TABLE_OFFSET + 48, &[0x100, 0x2000, 0, 0]);
            pe
        }

        fn with_sample_imports() -> Self {
            let mut pe = Self::new_xbox_dll();
            // Import directory size intentionally omits trailing null descriptor.
            pe.set_dir(layout::dir::IMPORT, 0x1000, 20);
            pe.put_u32s(0x200, &[0x1060, 0, 0, 0x1050, 0x2000]);
            pe.put_bytes(0x250, b"Test.Dll\0");
            pe.put_u64(0x260, 0x1080);
            pe.put_u64(0x268, (1u64 << 63) | 7);
            pe.put_bytes(0x280, b"\x03\0Open\0");
            // Delay-load import directory at index 13.
            pe.set_dir(13, 0x1090, 64);
            pe.put_u32s(0x290, &[1, 0x1050, 0, 0x2010, 0x1060]);
            pe
        }

        fn set_dir(&mut self, index: usize, rva: u32, size: u32) {
            let off = DIR_OFFSET + index * layout::DATA_DIRECTORY_SIZE;
            self.put_u32s(off, &[rva, size]);
        }

        fn put_bytes(&mut self, at: usize, src: &[u8]) {
            self.buf[at..at + src.len()].copy_from_slice(src);
        }

        fn put_u16(&mut self, at: usize, val: u16) {
            self.put_bytes(at, &val.to_le_bytes());
        }

        fn put_u32(&mut self, at: usize, val: u32) {
            self.put_bytes(at, &val.to_le_bytes());
        }

        fn put_u64(&mut self, at: usize, val: u64) {
            self.put_bytes(at, &val.to_le_bytes());
        }

        fn put_u32s(&mut self, at: usize, vals: &[u32]) {
            for (i, &v) in vals.iter().enumerate() {
                self.put_u32(at + i * 4, v);
            }
        }

        fn into_bytes(self) -> Vec<u8> {
            self.buf
        }
    }

    fn expect_malformed(bytes: &[u8], context: &str) {
        match ImageInfo::parse(bytes) {
            Err(PeError::Malformed(_)) => {}
            other => panic!("expected Malformed ({context}), got {other:?}"),
        }
    }

    fn expect_unsupported(bytes: &[u8], context: &str) {
        match ImageInfo::parse(bytes) {
            Err(PeError::Unsupported(_)) => {}
            other => panic!("expected Unsupported ({context}), got {other:?}"),
        }
    }

    #[test]
    fn rva_mapping_respects_common_raw_and_virtual_prefix() {
        let mut pe = SyntheticPe::new_xbox_dll();
        let parsed = ImageInfo::parse(&pe.buf).expect("valid synthetic image");
        assert!(parsed.is_dll());
        assert_eq!(parsed.subsystem_name(), "xbox");
        assert_eq!(parsed.image_base, PREFERRED_BASE);
        assert_eq!(parsed.entry_rva, 0x1000);
        assert_eq!(parsed.timestamp, 123);
        assert_eq!(
            layout::data_directory_offset(&pe.buf, 15),
            Some(DIR_OFFSET + 15 * 8)
        );
        assert_eq!(layout::data_directory_offset(&pe.buf, 16), None);

        let probes = [
            (0x0FFF, None),
            (0x1000, Some(0x200)),
            (0x137F, Some(0x57F)),
            (0x1380, None),
            (0x2000, None),
            (u32::MAX, None),
        ];
        for (rva, expect) in probes {
            assert_eq!(parsed.rva_to_file_offset(rva), expect, "rva={rva:#x}");
        }

        // VirtualSize == 0 or VirtualSize > RawSize both clamp raw mapping at RawSize (0x400).
        for vsize in [0u32, 0x500] {
            pe.put_u32(SEC_TABLE_OFFSET + 8, vsize);
            let updated = ImageInfo::parse(&pe.buf).expect("valid modified vsize");
            assert_eq!(updated.rva_to_file_offset(0x13FF), Some(0x5FF));
            assert_eq!(updated.rva_to_file_offset(0x1400), None);
        }
    }

    #[test]
    fn directory_count_bounds_match_between_layout_and_parser() {
        for dir_count in 0..=16usize {
            let mut pe = SyntheticPe::with_sample_imports();
            let opt_bytes = layout::OPT_DATA_DIRECTORY + dir_count * layout::DATA_DIRECTORY_SIZE;
            pe.put_u16(PE_OFFSET + 20, opt_bytes as u16);
            pe.buf.copy_within(
                SEC_TABLE_OFFSET..SEC_TABLE_OFFSET + 80,
                OPT_OFFSET + opt_bytes,
            );
            pe.put_u32(
                OPT_OFFSET + layout::OPT_NUMBER_OF_RVA_AND_SIZES,
                dir_count as u32,
            );

            let parsed = ImageInfo::parse(&pe.buf).expect("exact directory count fits");
            assert_eq!(parsed.import_count(), if dir_count > 1 { 2 } else { 0 });
            for idx in 0..=16 {
                let want = (idx < dir_count).then_some(DIR_OFFSET + idx * 8);
                assert_eq!(layout::data_directory_offset(&pe.buf, idx), want);
            }

            // Exceeding SizeOfOptionalHeader by one entry must fail parsing and yield None offsets.
            pe.put_u32(
                OPT_OFFSET + layout::OPT_NUMBER_OF_RVA_AND_SIZES,
                (dir_count + 1) as u32,
            );
            expect_malformed(&pe.buf, "overflowing NumberOfRvaAndSizes");
            for idx in [
                layout::dir::IMPORT,
                layout::dir::BOUND_IMPORT,
                layout::dir::BASERELOC,
            ] {
                assert_eq!(layout::data_directory_offset(&pe.buf, idx), None);
            }
        }
        assert_eq!(layout::data_directory_offset(&[], 0), None);
    }

    #[test]
    fn parses_standard_delay_and_iat_fallback_imports() {
        let mut pe = SyntheticPe::with_sample_imports();
        for use_fallback in [false, true] {
            let expected_iat = if use_fallback { 0x1060 } else { 0x2000 };
            if use_fallback {
                pe.put_u32s(0x200, &[0, 0, 0, 0x1050, expected_iat]);
            }
            let parsed = ImageInfo::parse(&pe.buf).expect("valid imports");
            assert_eq!(parsed.import_count(), 2);

            for (list, first_slot) in [
                (&parsed.imports, expected_iat),
                (&parsed.delay_imports, 0x2010),
            ] {
                assert_eq!(list.len(), 1);
                assert_eq!(list[0].dll, "Test.Dll");
                assert_eq!(list[0].entries.len(), 2);
                assert_eq!(
                    list[0].entries[0].symbol,
                    ImportSymbol::Name {
                        hint: 3,
                        name: String::from("Open"),
                    }
                );
                assert_eq!(list[0].entries[1].symbol, ImportSymbol::Ordinal(7));
                assert_eq!(list[0].entries[0].iat_slot_rva, first_slot);
                assert_eq!(list[0].entries[1].iat_slot_rva, first_slot + 8);
            }
        }
        assert_eq!(pe.into_bytes().len(), 0x600);
    }

    #[test]
    fn rejects_misaligned_iat_slots_for_ordinary_and_delay_imports() {
        for (field_off, label) in [(0x210usize, "ordinary"), (0x29Cusize, "delay")] {
            for delta in 1u32..8 {
                let mut pe = SyntheticPe::with_sample_imports();
                pe.put_u32(field_off, 0x2000 + delta);
                let result = ImageInfo::parse(&pe.buf);
                assert!(
                    matches!(result, Err(PeError::Malformed(_))),
                    "{label} misaligned IAT delta={delta} must fail"
                );
            }
        }
        assert!(ImageInfo::parse(&SyntheticPe::with_sample_imports().buf).is_ok());
    }

    #[test]
    fn rejects_every_truncation_bad_extent_and_non_amd64_machine() {
        let mut pe = SyntheticPe::new_xbox_dll();
        for truncated_len in 0..pe.buf.len() {
            assert!(
                matches!(
                    ImageInfo::parse(&pe.buf[..truncated_len]),
                    Err(PeError::Malformed(_))
                ),
                "truncation at {truncated_len} should fail"
            );
        }
        let critical_dwords = [
            layout::DOS_E_LFANEW,
            OPT_OFFSET + layout::OPT_ADDRESS_OF_ENTRY_POINT,
            OPT_OFFSET + layout::OPT_NUMBER_OF_RVA_AND_SIZES,
            SEC_TABLE_OFFSET + 8,
            SEC_TABLE_OFFSET + 12,
            SEC_TABLE_OFFSET + 16,
            SEC_TABLE_OFFSET + 20,
        ];
        for offset in critical_dwords {
            let mut corrupted = pe.buf.clone();
            corrupted[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(
                matches!(ImageInfo::parse(&corrupted), Err(PeError::Malformed(_))),
                "corrupted u32 at {offset:#x} should fail"
            );
        }
        assert_eq!(layout::read_u32(&pe.buf, usize::MAX), None);
        assert_eq!(layout::read_u64(&pe.buf, pe.buf.len() - 7), None);
        assert_eq!(layout::data_directory_offset(&pe.buf, usize::MAX), None);
        assert_eq!(
            layout::data_directory_offset(&pe.buf[..SEC_TABLE_OFFSET - 1], 0),
            None
        );

        // ARM64 machine identifier must return Unsupported.
        pe.put_u16(PE_OFFSET + 4, 0xAA64);
        expect_unsupported(&pe.buf, "ARM64 machine");
    }

    #[test]
    fn resolves_import_names_stored_in_separate_section() {
        let mut pe = SyntheticPe::with_sample_imports();
        // Give section 1 a raw slice where the NUL terminator sits at the final virtual byte.
        pe.put_u32s(SEC_TABLE_OFFSET + 48, &[0x60, 0x2000, 0x80, 0x580]);
        pe.put_u64(0x260, 0x2059);
        pe.buf.copy_within(0x280..0x287, 0x5D9);

        let parsed = ImageInfo::parse(&pe.buf).expect("cross-section import name");
        assert_eq!(
            parsed.delay_imports[0].entries[0].symbol.to_string(),
            "Open"
        );
        // Overwriting the virtual NUL byte must fail even though raw padding has a zero.
        pe.buf[0x5DF] = b'!';
        expect_malformed(&pe.buf, "missing NUL inside virtual section limit");
    }

    #[test]
    fn rejects_import_tables_crossing_section_limits() {
        let cases = [
            (0x210usize, 0x20F8u32),  // second IAT slot spills past .bss end
            (0x29C, u32::MAX - 7),    // overflowing delay IAT RVA
            (0x264, 1),               // upper 32 bits nonzero on by-name thunk
            (0x260, 0x137F),          // only 1 byte left for 2-byte hint
            (0x200, 0x1378),          // thunk table ends without null terminator
            (DIR_OFFSET + 8, 0x1370), // incomplete 20-byte import descriptor
        ];
        for (patch_at, patch_val) in cases {
            let mut pe = SyntheticPe::with_sample_imports();
            pe.put_u64(0x578, (1u64 << 63) | 1);
            pe.put_u32(patch_at, patch_val);
            let outcome = ImageInfo::parse(&pe.buf);
            assert!(
                matches!(outcome, Err(PeError::Malformed(_))),
                "case at {patch_at:#x} should be malformed"
            );
        }
        assert_eq!(cases.len(), 6);
    }

    #[test]
    fn rejects_invalid_tls_vas_and_missing_terminators() {
        let mut pe = SyntheticPe::new_xbox_dll();
        pe.set_dir(9, 0x10E0, 40);
        pe.put_u64(0x2F8, PREFERRED_BASE + 0x1110);

        for bad_va in [
            PREFERRED_BASE - 1,
            PREFERRED_BASE + 0x1800,
            PREFERRED_BASE + 0x3000,
            PREFERRED_BASE + (1u64 << 32),
        ] {
            pe.put_u64(0x310, bad_va);
            expect_malformed(&pe.buf, "invalid TLS callback VA");
        }

        // Unterminated callback list at end of .rdata.
        pe.put_u64(0x2F8, PREFERRED_BASE + 0x1378);
        pe.put_u64(0x578, PREFERRED_BASE + 0x1000);
        expect_malformed(&pe.buf, "unterminated TLS callbacks");

        // Truncated IMAGE_TLS_DIRECTORY64 (40 bytes required).
        pe.set_dir(9, 0x1360, 40);
        pe.put_u64(0x578, 0);
        expect_malformed(&pe.buf, "truncated TLS directory");
    }

    #[test]
    fn virtual_zero_terminator_requires_complete_eight_byte_slot() {
        let mut pe = SyntheticPe::with_sample_imports();
        pe.put_u32(0x200, 0x13F8);
        pe.put_u64(0x5F8, (1u64 << 63) | 5);
        // 7 virtual zero bytes after raw end are not enough for an 8-byte null thunk.
        pe.put_u32(SEC_TABLE_OFFSET + 8, 0x407);
        expect_malformed(&pe.buf, "7-byte partial virtual null slot");
        // 8 virtual zero bytes form one valid implicit null terminator.
        pe.put_u32(SEC_TABLE_OFFSET + 8, 0x408);
        let parsed = ImageInfo::parse(&pe.buf).expect("full 8-byte virtual null slot");
        assert_eq!(parsed.import_count(), 1);
        assert_eq!(parsed.rva_to_file_offset(0x1400), None);
    }

    #[test]
    fn parses_tls_callbacks_and_directory_presence_flags() {
        let mut pe = SyntheticPe::new_xbox_dll();
        for dir_idx in [
            layout::dir::EXCEPTION,
            layout::dir::BASERELOC,
            layout::dir::LOAD_CONFIG,
        ] {
            pe.set_dir(dir_idx, 0x1000, 12);
        }
        pe.set_dir(9, 0x10E0, 40);
        pe.put_u64(0x2F8, PREFERRED_BASE + 0x1110);
        pe.put_u64(0x310, PREFERRED_BASE + 0x1120);
        pe.put_u64(0x318, PREFERRED_BASE + 0x1000);

        let parsed = ImageInfo::parse(&pe.buf).expect("valid tls and directories");
        assert!(parsed.has_exception_table);
        assert!(parsed.has_relocations);
        assert!(parsed.has_load_config);
        let tls = parsed.tls.expect("tls present");
        assert_eq!(tls.directory_rva, 0x10E0);
        assert_eq!(tls.callbacks_va, PREFERRED_BASE + 0x1110);
        assert_eq!(tls.callback_rvas, vec![0x1120, 0x1000]);

        // Setting IMAGE_FILE_RELOCS_STRIPPED clears has_relocations.
        pe.buf[PE_OFFSET + 4 + layout::FILE_HEADER_CHARACTERISTICS] |=
            layout::file_flags::RELOCS_STRIPPED as u8;
        assert!(!ImageInfo::parse(&pe.buf).unwrap().has_relocations);
    }

    #[test]
    fn parses_exports_ignoring_empty_ordinal_slots_and_preserving_forwarders() {
        let mut pe = SyntheticPe::new_xbox_dll();
        pe.set_dir(0, 0x1140, 0x80);
        // OrdinalBase=5, NumberOfFunctions=4, NumberOfNames=1, AddrTable=0x1168, NameTable=0x1178, OrdTable=0x117C.
        pe.put_u32s(0x350, &[5, 4, 1, 0x1168, 0x1178, 0x117C]);
        pe.put_u32s(0x368, &[0x1000, 0, 0x1190, 0x11A0, 0x1180]);
        pe.put_bytes(0x380, b"Read\0");
        pe.put_bytes(0x390, b"Lib.#2\0");
        pe.put_bytes(0x3A0, b"Lib.Test\0");

        let exports = ImageInfo::parse(&pe.buf).expect("valid exports").exports;
        assert_eq!(exports.len(), 3);
        assert_eq!(exports[0].name.as_deref(), Some("Read"));
        assert_eq!(exports[0].rva, Some(0x1000));
        assert_eq!(exports[1].ordinal, 7);
        assert_eq!(exports[1].forward.as_deref(), Some("Lib.#2"));
        assert_eq!(exports[2].forward.as_deref(), Some("Lib.Test"));
    }

    #[test]
    fn formats_codeview_symbol_key_with_windows_guid_order() {
        let mut pe = SyntheticPe::new_xbox_dll();
        pe.set_dir(6, 0x1200, 28);
        pe.put_u32s(0x40C, &[2, 33, 0x1220, 0x420]);
        pe.put_bytes(0x420, b"RSDS");
        pe.put_bytes(
            0x424,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        );
        pe.put_u32(0x434, 0xAB);
        pe.put_bytes(0x438, b"test.pdb\0");

        let cv = ImageInfo::parse(&pe.buf)
            .expect("valid codeview")
            .codeview
            .expect("codeview record");
        assert_eq!(cv.pdb_path, "test.pdb");
        assert_eq!(cv.symbol_key(), "030201000504070608090A0B0C0D0E0FAB");
    }
}
