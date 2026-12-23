//! Parser for COFF short-format import archives (`.lib`).
//!
//! Umbrella SDK import libraries record which console DLL exports each API symbol,
//! letting tooling and runtime inspection classify every title import cleanly.

use std::collections::BTreeSet;

use object::read::archive::ArchiveFile;
use object::read::coff::{ImportFile, ImportName, ImportType};

use crate::{ImportSymbol, PeError, PeResult};

/// Classification of a short-format COFF import symbol.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum LibImportKind {
    Code,
    Data,
    Const,
}

impl From<ImportType> for LibImportKind {
    fn from(raw: ImportType) -> Self {
        match raw {
            ImportType::Code => Self::Code,
            ImportType::Data => Self::Data,
            ImportType::Const => Self::Const,
        }
    }
}

/// Single `dll!symbol` binding extracted from an import library member.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct LibImport {
    pub dll: String,
    pub export: ImportSymbol,
    pub kind: LibImportKind,
}

/// Deduplicated, sorted summary of a COFF `.lib` archive.
#[derive(Debug, Default)]
pub struct ImportLibrary {
    pub imports: Vec<LibImport>,
    /// Count of archive members that are not valid short-format import objects
    /// (such as regular COFF objects, long-format descriptors, or truncated payloads).
    pub other_members: usize,
}

fn convert_short_import(member_bytes: &[u8]) -> Option<LibImport> {
    let parsed = ImportFile::parse(member_bytes).ok()?;
    let dll = String::from_utf8_lossy(parsed.dll()).into_owned();
    let export = match parsed.import() {
        ImportName::Name(raw_name) => ImportSymbol::Name {
            hint: 0,
            name: String::from_utf8_lossy(raw_name).into_owned(),
        },
        ImportName::Ordinal(ord) => ImportSymbol::Ordinal(ord),
    };
    Some(LibImport {
        dll,
        export,
        kind: LibImportKind::from(parsed.import_type()),
    })
}

impl ImportLibrary {
    /// Parses all short-format COFF import objects contained in `data`.
    ///
    /// Returns `Err(PeError::Malformed(_))` if the outer archive framing itself is
    /// corrupt; individual non-import or unreadable member payloads are tallied in
    /// [`Self::other_members`].
    pub fn parse(data: &[u8]) -> PeResult<Self> {
        let archive = ArchiveFile::parse(data).map_err(PeError::from)?;
        let mut unique_imports = BTreeSet::new();
        let mut other_members = 0usize;

        for entry in archive.members() {
            let member = entry.map_err(PeError::from)?;
            match member.data(data).ok().and_then(convert_short_import) {
                Some(binding) => {
                    unique_imports.insert(binding);
                }
                None => {
                    other_members += 1;
                }
            }
        }

        Ok(Self {
            imports: unique_imports.into_iter().collect(),
            other_members,
        })
    }
}

#[cfg(test)]
mod implib_tests {
    use super::{ImportLibrary, LibImportKind};
    use crate::{ImportSymbol, PeError};

    fn make_ar_member_header(payload_len: usize) -> [u8; 60] {
        let mut header = [b' '; 60];
        let size_ascii = format!("{payload_len:<10}");
        header[48..58].copy_from_slice(&size_ascii.as_bytes()[..10]);
        header[58..60].copy_from_slice(b"`\n");
        header
    }

    fn pack_archive(entries: &[(usize, &[u8])]) -> Vec<u8> {
        let mut out = b"!<arch>\n".to_vec();
        for &(declared_size, payload) in entries {
            out.extend_from_slice(&make_ar_member_header(declared_size));
            out.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                out.push(b'\n');
            }
        }
        out
    }

    fn build_short_import_obj(
        type_and_name_flags: u16,
        ordinal_or_hint: u16,
        sym: &[u8],
        dll: &[u8],
    ) -> Vec<u8> {
        let string_bytes = (sym.len() + 1 + dll.len() + 1) as u32;
        let mut obj = Vec::with_capacity(20 + string_bytes as usize);
        obj.extend_from_slice(&0u16.to_le_bytes()); // Sig1 = IMAGE_FILE_MACHINE_UNKNOWN
        obj.extend_from_slice(&0xFFFFu16.to_le_bytes()); // Sig2 = IMPORT_OBJECT_HDR_SIG2
        obj.extend_from_slice(&0u16.to_le_bytes()); // Version
        obj.extend_from_slice(&crate::MACHINE_AMD64.to_le_bytes()); // Machine
        obj.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
        obj.extend_from_slice(&string_bytes.to_le_bytes()); // SizeOfData
        obj.extend_from_slice(&ordinal_or_hint.to_le_bytes());
        obj.extend_from_slice(&type_and_name_flags.to_le_bytes());
        obj.extend_from_slice(sym);
        obj.push(0);
        obj.extend_from_slice(dll);
        obj.push(0);
        obj
    }

    #[test]
    fn ignores_regular_object_and_truncated_member_payloads() {
        let raw = pack_archive(&[(4, b"COFF"), (256, b"short")]);
        let lib = ImportLibrary::parse(&raw).expect("valid ar framing");
        assert!(lib.imports.is_empty());
        assert_eq!(lib.other_members, 2);
    }

    #[test]
    fn rejects_non_archive_input() {
        assert!(matches!(
            ImportLibrary::parse(b"not-an-archive"),
            Err(PeError::Malformed(_))
        ));
    }

    #[test]
    fn extracts_deduplicates_and_sorts_short_import_kinds() {
        // bits 0..2: 0=Code, 1=Data, 2=Const; bits 2..5: 0=Ordinal, 1=Name
        #[allow(clippy::unusual_byte_groupings)]
        let by_name_code = build_short_import_obj(0b001_00, 9, b"Run", b"Api.dll");
        #[allow(clippy::unusual_byte_groupings)]
        let by_name_data = build_short_import_obj(0b001_01, 9, b"Run", b"Api.dll");
        #[allow(clippy::unusual_byte_groupings)]
        let by_ord_const = build_short_import_obj(0b000_10, 9, b"Run", b"Api.dll");

        let archive = pack_archive(&[
            (by_ord_const.len(), &by_ord_const),
            (by_name_data.len(), &by_name_data),
            (by_name_code.len(), &by_name_code),
            (by_name_code.len(), &by_name_code),
        ]);
        let parsed = ImportLibrary::parse(&archive).expect("valid import library");
        assert_eq!(parsed.other_members, 0);
        assert_eq!(parsed.imports.len(), 3);
        assert_eq!(parsed.imports[0].dll, "Api.dll");
        assert_eq!(
            parsed.imports[0].export,
            ImportSymbol::Name {
                hint: 0,
                name: String::from("Run"),
            }
        );
        assert_eq!(parsed.imports[0].kind, LibImportKind::Code);
        assert_eq!(parsed.imports[1].kind, LibImportKind::Data);
        assert_eq!(parsed.imports[2].kind, LibImportKind::Const);
        assert_eq!(parsed.imports[2].export, ImportSymbol::Ordinal(9));
    }
}
