//! COFF import libraries (`.lib`).
//!
//! An umbrella import library tells us which DLL provides each API that a
//! console title may link against. That is the map the runtime needs to
//! decide which of our implementations answers which import.

use object::read::archive::ArchiveFile;
use object::read::coff::{ImportFile, ImportName, ImportType};

use crate::{ImportSymbol, PeError};

/// One `dll!export` pair described by an import library.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LibImport {
    pub dll: String,
    pub export: ImportSymbol,
    pub kind: LibImportKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LibImportKind {
    Code,
    Data,
    Const,
}

/// Result of reading an import library.
#[derive(Debug, Default)]
pub struct ImportLibrary {
    pub imports: Vec<LibImport>,
    /// Members that are not short-format import objects (regular objects,
    /// long-format import descriptors). Reported so nothing is silently lost.
    pub other_members: usize,
}

impl ImportLibrary {
    pub fn parse(data: &[u8]) -> Result<Self, PeError> {
        let archive = ArchiveFile::parse(data)?;
        let mut lib = ImportLibrary::default();
        for member in archive.members() {
            let member = member?;
            // Skip unreadable or truncated archive payloads instead of aborting
            // the entire library scan; count them as non-import members.
            let Ok(payload) = member.data(data) else {
                lib.other_members += 1;
                continue;
            };
            match ImportFile::parse(payload) {
                Ok(import) => lib.imports.push(LibImport {
                    dll: String::from_utf8_lossy(import.dll()).into_owned(),
                    export: match import.import() {
                        ImportName::Name(name) => ImportSymbol::Name {
                            hint: 0,
                            name: String::from_utf8_lossy(name).into_owned(),
                        },
                        ImportName::Ordinal(o) => ImportSymbol::Ordinal(o),
                    },
                    kind: match import.import_type() {
                        ImportType::Code => LibImportKind::Code,
                        ImportType::Data => LibImportKind::Data,
                        ImportType::Const => LibImportKind::Const,
                    },
                }),
                Err(_) => lib.other_members += 1,
            }
        }
        lib.imports.sort();
        lib.imports.dedup();
        Ok(lib)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes a 60-byte GNU/COFF ar member header with decimal byte length and trailer.
    fn encode_ar_header(byte_len: usize) -> [u8; 60] {
        let mut hdr = [b' '; 60];
        let digits = format!("{byte_len:<10}");
        hdr[48..58].copy_from_slice(&digits.as_bytes()[..10]);
        hdr[58..60].copy_from_slice(b"`\n");
        hdr
    }

    fn build_synthetic_archive(members: &[(usize, &[u8])]) -> Vec<u8> {
        let mut buf = b"!<arch>\n".to_vec();
        for &(declared_len, body) in members {
            buf.extend_from_slice(&encode_ar_header(declared_len));
            buf.extend_from_slice(body);
        }
        buf
    }

    #[test]
    fn skips_non_import_member_without_error() {
        let raw = build_synthetic_archive(&[(4, b"OBJ!")]);
        let parsed = ImportLibrary::parse(&raw).expect("valid ar wrapper with non-import entry");
        assert_eq!(parsed.imports.len(), 0);
        assert_eq!(parsed.other_members, 1);
    }

    #[test]
    fn truncated_member_payload_counts_as_other_member() {
        let raw = build_synthetic_archive(&[(4, b"OBJ!"), (512, b"shortbuf")]);
        let parsed = ImportLibrary::parse(&raw).expect("truncated member should not abort parse");
        assert_eq!(parsed.imports.len(), 0);
        assert_eq!(parsed.other_members, 2);
    }
}
