//! Single-pass PE32+ image parser with bounded section, import, export, TLS, and CodeView extraction.

use std::ffi::CStr;
use std::fmt;

use object::pe::{self, ImageTlsDirectory64};
use object::read::pe::{ExportTarget, ImageNtHeaders, ImageOptionalHeader, PeFile64};
use object::{FileKind, LittleEndian as LE, Object};

use crate::layout::{self, dir};
use crate::{MACHINE_AMD64, PeError, PeResult};

/// Maximum number of TLS callbacks accepted before treating the array as corrupt/unterminated.
const TLS_CALLBACK_LIMIT: usize = 1024;

/// High-bit flag marking an ordinal import inside a 64-bit PE32+ thunk entry.
const ORDINAL_THUNK_FLAG: u64 = 1u64 << 63;

/// Complete read-only structural summary of a PE32+ (AMD64) binary.
#[derive(Clone, Debug)]
pub struct ImageInfo {
    pub image_base: u64,
    pub size_of_image: u32,
    pub entry_rva: u32,
    pub machine: u16,
    /// `IMAGE_FILE_HEADER::Characteristics`.
    pub characteristics: u16,
    /// `IMAGE_OPTIONAL_HEADER64::DllCharacteristics`.
    pub dll_characteristics: u16,
    pub subsystem: u16,
    pub timestamp: u32,
    pub stack_reserve: u64,
    pub stack_commit: u64,
    pub has_relocations: bool,
    pub has_exception_table: bool,
    pub has_load_config: bool,
    pub codeview: Option<CodeViewInfo>,
    pub delay_imports: Vec<ImportModule>,
    pub exports: Vec<ExportInfo>,
    pub imports: Vec<ImportModule>,
    pub sections: Vec<SectionInfo>,
    pub tls: Option<TlsInfo>,
}

/// Metadata describing a single PE section's virtual and raw file extents.
#[derive(Clone, Debug)]
pub struct SectionInfo {
    pub name: String,
    pub characteristics: u32,
    pub rva: u32,
    pub virtual_size: u32,
    pub file_offset: u32,
    pub file_size: u32,
}

impl SectionInfo {
    #[inline]
    fn virtual_extent(&self) -> u32 {
        if self.virtual_size != 0 {
            self.virtual_size
        } else {
            self.file_size
        }
    }

    #[inline]
    fn virtual_end(&self) -> Option<u32> {
        self.rva.checked_add(self.virtual_extent())
    }

    /// Maps `rva` into `(file_offset, remaining_common_len)` strictly inside the
    /// overlap of raw file data and virtual section size.
    fn raw_backed_span(&self, rva: u32) -> Option<(u32, u32)> {
        let rel = rva.checked_sub(self.rva)?;
        let backed_limit = self.file_size.min(self.virtual_extent());
        let avail = backed_limit.checked_sub(rel)?;
        if avail == 0 {
            return None;
        }
        let disk_off = self.file_offset.checked_add(rel)?;
        Some((disk_off, avail))
    }
}

/// Imported DLL descriptor paired with its ordered IAT bindings.
#[derive(Clone, Debug)]
pub struct ImportModule {
    pub entries: Vec<ImportEntry>,
    /// Original DLL name string from the image (preserving case).
    pub dll: String,
}

/// Single imported symbol and its 8-byte aligned IAT slot RVA.
#[derive(Clone, Debug)]
pub struct ImportEntry {
    /// RVA of the 64-bit IAT slot populated at bind time.
    pub iat_slot_rva: u32,
    pub symbol: ImportSymbol,
}

/// Imported function or data symbol identified either by hint+name or by ordinal.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ImportSymbol {
    Name { hint: u16, name: String },
    Ordinal(u16),
}

impl fmt::Display for ImportSymbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ordinal(ord) => write!(f, "#{ord}"),
            Self::Name { name, .. } => f.write_str(name),
        }
    }
}

/// Exported symbol entry, representing either a local RVA or a DLL forwarder string.
#[derive(Clone, Debug)]
pub struct ExportInfo {
    pub ordinal: u16,
    pub name: Option<String>,
    /// Forwarder string (`"dll.symbol"` or `"dll.#ordinal"`), or `None` when local.
    pub forward: Option<String>,
    /// Local target RVA, or `None` when forwarded.
    pub rva: Option<u32>,
}

/// Parsed `IMAGE_TLS_DIRECTORY64` callback metadata.
#[derive(Clone, Debug)]
pub struct TlsInfo {
    /// Ordered callback RVAs relative to `image_base`.
    pub callback_rvas: Vec<u32>,
    /// Preferred-base VA of the null-terminated callback array (0 when absent).
    pub callbacks_va: u64,
    /// RVA of `IMAGE_TLS_DIRECTORY64`.
    pub directory_rva: u32,
}

/// CodeView `RSDS` PDB identity record embedded in the debug directory.
#[derive(Clone, Debug)]
pub struct CodeViewInfo {
    pub guid: [u8; 16],
    pub age: u32,
    pub pdb_path: String,
}

impl CodeViewInfo {
    /// Formats the canonical Windows symbol-server lookup key: mixed-endian GUID
    /// hex digits followed immediately by the unpadded uppercase hexadecimal age.
    pub fn symbol_key(&self) -> String {
        let d1 = u32::from_le_bytes([self.guid[0], self.guid[1], self.guid[2], self.guid[3]]);
        let d2 = u16::from_le_bytes([self.guid[4], self.guid[5]]);
        let d3 = u16::from_le_bytes([self.guid[6], self.guid[7]]);
        let tail = &self.guid[8..16];
        format!(
            "{d1:08X}{d2:04X}{d3:04X}{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}{:X}",
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7], self.age
        )
    }
}

#[inline]
fn decode_lossy(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw).into_owned()
}

fn read_nul_terminated_string(slice: &[u8]) -> PeResult<String> {
    CStr::from_bytes_until_nul(slice)
        .map(|cstr| decode_lossy(cstr.to_bytes()))
        .map_err(|_| PeError::malformed("unterminated NUL-delimited string in import table"))
}

/// Layout of DWORD fields inside standard vs delay-load import descriptors.
#[derive(Clone, Copy)]
struct ImportDescriptorLayout {
    dwords_per_entry: usize,
    dll_name_field: usize,
    lookup_table_field: usize,
    iat_field: usize,
    allow_iat_lookup_fallback: bool,
}

impl ImportDescriptorLayout {
    const STANDARD: Self = Self {
        dwords_per_entry: 5,
        dll_name_field: 3,
        lookup_table_field: 0,
        iat_field: 4,
        allow_iat_lookup_fallback: true,
    };

    const DELAY_LOAD: Self = Self {
        dwords_per_entry: 8,
        dll_name_field: 1,
        lookup_table_field: 4,
        iat_field: 3,
        allow_iat_lookup_fallback: false,
    };
}

/// Iterator over a null-terminated 64-bit pointer table that honors virtual zero-fill
/// only when a complete 8-byte slot fits within the section's virtual extent.
struct PointerTableIter<'a> {
    raw_slots: std::slice::ChunksExact<'a, u8>,
    implicit_zero_pending: bool,
}

impl Iterator for PointerTableIter<'_> {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(chunk) = self.raw_slots.next() {
            let bytes: [u8; 8] = chunk.try_into().expect("8-byte chunk");
            return Some(u64::from_le_bytes(bytes));
        }
        if self.implicit_zero_pending {
            self.implicit_zero_pending = false;
            return Some(0);
        }
        None
    }
}

/// Unexpanded PE address space resolver backed directly by the original file slice.
struct AddressSpace<'a> {
    file_bytes: &'a [u8],
    sections: &'a [SectionInfo],
    preferred_base: u64,
}

impl<'a> AddressSpace<'a> {
    fn slice_at_rva(&self, rva: u32) -> PeResult<&'a [u8]> {
        for sec in self.sections {
            if let Some((disk_off, avail)) = sec.raw_backed_span(rva) {
                let start = disk_off as usize;
                let end = start.checked_add(avail as usize);
                if let Some(slice) = end.and_then(|e| self.file_bytes.get(start..e)) {
                    return Ok(slice);
                }
            }
        }
        Err(PeError::malformed(format!(
            "RVA {rva:#x} does not map to file-backed section data"
        )))
    }

    fn mapped_section_end(&self, rva: u32) -> Option<u32> {
        self.sections.iter().find_map(|sec| {
            let end = sec.virtual_end()?;
            (rva >= sec.rva && rva < end).then_some(end)
        })
    }

    fn va_to_mapped_rva(&self, va: u64) -> PeResult<u32> {
        let delta = va
            .checked_sub(self.preferred_base)
            .and_then(|off| u32::try_from(off).ok());
        match delta {
            Some(rva) if self.mapped_section_end(rva).is_some() => Ok(rva),
            _ => Err(PeError::malformed(format!(
                "virtual address 0x{va:x} lies outside mapped image sections"
            ))),
        }
    }

    fn pointer_table(&self, rva: u32) -> PeResult<PointerTableIter<'a>> {
        let bytes = self.slice_at_rva(rva)?;
        let raw_slots = bytes.chunks_exact(8);
        let tail = raw_slots.remainder();
        let full_slots = raw_slots.len();
        let implicit_zero_pending = self.mapped_section_end(rva).is_some_and(|sec_end| {
            let virtual_slots = ((sec_end - rva) as usize) / 8;
            virtual_slots > full_slots && tail.iter().all(|&b| b == 0)
        });
        Ok(PointerTableIter {
            raw_slots,
            implicit_zero_pending,
        })
    }

    fn parse_import_directory(
        &self,
        dir_rva: Option<u32>,
        desc_layout: ImportDescriptorLayout,
    ) -> PeResult<Vec<ImportModule>> {
        let Some(start_rva) = dir_rva else {
            return Ok(Vec::new());
        };
        let bytes = self.slice_at_rva(start_rva)?;
        let entry_bytes = desc_layout.dwords_per_entry * 4;
        let mut modules = Vec::new();

        for raw_entry in bytes.chunks_exact(entry_bytes) {
            if raw_entry.iter().all(|&b| b == 0) {
                return Ok(modules);
            }
            let dword = |idx: usize| -> u32 {
                let at = idx * 4;
                u32::from_le_bytes(raw_entry[at..at + 4].try_into().expect("4-byte dword"))
            };

            let dll_name_rva = dword(desc_layout.dll_name_field);
            let iat_rva = dword(desc_layout.iat_field);
            let raw_lookup_rva = dword(desc_layout.lookup_table_field);
            let lookup_rva = if raw_lookup_rva == 0 && desc_layout.allow_iat_lookup_fallback {
                iat_rva
            } else {
                raw_lookup_rva
            };

            let dll = read_nul_terminated_string(self.slice_at_rva(dll_name_rva)?)?;
            let entries = self.parse_thunk_chain(lookup_rva, iat_rva)?;
            modules.push(ImportModule { dll, entries });
        }

        Err(PeError::malformed(format!(
            "missing null terminator for import descriptor table at {start_rva:#x}"
        )))
    }

    fn parse_thunk_chain(&self, lookup_rva: u32, iat_rva: u32) -> PeResult<Vec<ImportEntry>> {
        let iat_section_end = self.mapped_section_end(iat_rva).unwrap_or(0);
        let mut cur_slot = iat_rva;
        let mut entries = Vec::new();

        for thunk in self.pointer_table(lookup_rva)? {
            if thunk == 0 {
                return Ok(entries);
            }
            if !cur_slot.is_multiple_of(8) {
                return Err(PeError::malformed(format!(
                    "misaligned 64-bit IAT slot RVA {cur_slot:#x}"
                )));
            }
            let next_slot = cur_slot
                .checked_add(8)
                .filter(|&end| end <= iat_section_end)
                .ok_or_else(|| {
                    PeError::malformed(format!(
                        "IAT slot {cur_slot:#x} exceeds mapped section bounds"
                    ))
                })?;

            let symbol = if (thunk & ORDINAL_THUNK_FLAG) != 0 {
                ImportSymbol::Ordinal(thunk as u16)
            } else {
                let name_rva = u32::try_from(thunk).map_err(|_| {
                    PeError::malformed(format!(
                        "import-by-name thunk {thunk:#x} overflows 32-bit RVA"
                    ))
                })?;
                let hint_and_name = self.slice_at_rva(name_rva)?;
                if hint_and_name.len() < 2 {
                    return Err(PeError::malformed(format!(
                        "truncated import hint at {name_rva:#x}"
                    )));
                }
                let hint = u16::from_le_bytes([hint_and_name[0], hint_and_name[1]]);
                let name = read_nul_terminated_string(&hint_and_name[2..])?;
                ImportSymbol::Name { hint, name }
            };

            entries.push(ImportEntry {
                symbol,
                iat_slot_rva: cur_slot,
            });
            cur_slot = next_slot;
        }

        Err(PeError::malformed(format!(
            "missing null terminator for import thunks at {lookup_rva:#x}"
        )))
    }

    fn parse_tls_directory(&self, directory_rva: u32) -> PeResult<TlsInfo> {
        let dir_bytes = self.slice_at_rva(directory_rva)?;
        if dir_bytes.len() < size_of::<ImageTlsDirectory64>() {
            return Err(PeError::malformed("truncated IMAGE_TLS_DIRECTORY64 record"));
        }
        let callbacks_va = layout::read_u64(dir_bytes, layout::TLS64_ADDRESS_OF_CALLBACKS)
            .ok_or_else(|| PeError::malformed("unable to read TLS callback array VA"))?;
        let mut callback_rvas = Vec::new();
        if callbacks_va == 0 {
            return Ok(TlsInfo {
                directory_rva,
                callbacks_va,
                callback_rvas,
            });
        }

        let array_rva = self.va_to_mapped_rva(callbacks_va)?;
        for entry_va in self.pointer_table(array_rva)?.take(TLS_CALLBACK_LIMIT + 1) {
            if entry_va == 0 {
                return Ok(TlsInfo {
                    directory_rva,
                    callbacks_va,
                    callback_rvas,
                });
            }
            callback_rvas.push(self.va_to_mapped_rva(entry_va)?);
        }

        Err(PeError::malformed(
            "TLS callback table is missing a null terminator or exceeds limit",
        ))
    }
}

fn validate_and_collect_sections(
    pe_file: &PeFile64<'_>,
    file_len: usize,
    image_size: u32,
) -> PeResult<Vec<SectionInfo>> {
    let table = pe_file.section_table();
    let mut out = Vec::with_capacity(table.len());

    for raw in table.iter() {
        let info = SectionInfo {
            name: decode_lossy(raw.raw_name()),
            rva: raw.virtual_address.get(LE),
            virtual_size: raw.virtual_size.get(LE),
            file_offset: raw.pointer_to_raw_data.get(LE),
            file_size: raw.size_of_raw_data.get(LE),
            characteristics: raw.characteristics.get(LE).0,
        };
        let fits_image = info.virtual_end().is_some_and(|end| end <= image_size);
        if !fits_image {
            return Err(PeError::malformed(format!(
                "section {} extends past SizeOfImage",
                info.name
            )));
        }
        if info.file_size != 0 {
            let fits_file = info
                .file_offset
                .checked_add(info.file_size)
                .is_some_and(|end| (end as usize) <= file_len);
            if !fits_file {
                return Err(PeError::malformed(format!(
                    "section {} raw payload extends past EOF",
                    info.name
                )));
            }
        }
        out.push(info);
    }

    Ok(out)
}

fn collect_exports(pe_file: &PeFile64<'_>) -> PeResult<Vec<ExportInfo>> {
    let Some(export_dir) = pe_file.export_table()? else {
        return Ok(Vec::new());
    };
    let entries = export_dir.exports()?;
    let mut exports = Vec::with_capacity(entries.len());

    for item in entries {
        let (rva, forward) = match item.target {
            ExportTarget::Address(0) => continue,
            ExportTarget::Address(addr) => (Some(addr), None),
            ExportTarget::ForwardByName(dll, sym) => (
                None,
                Some(format!("{}.{}", decode_lossy(dll), decode_lossy(sym))),
            ),
            ExportTarget::ForwardByOrdinal(dll, ord) => {
                (None, Some(format!("{}.#{}", decode_lossy(dll), ord.0)))
            }
        };
        exports.push(ExportInfo {
            name: item.name.map(decode_lossy),
            ordinal: item.ordinal.0,
            rva,
            forward,
        });
    }

    Ok(exports)
}

impl ImageInfo {
    /// Parses and validates an AMD64 PE32+ image from its on-disk byte representation.
    pub fn parse(data: &[u8]) -> PeResult<Self> {
        match FileKind::parse(data)? {
            FileKind::Pe64 => {}
            other => {
                return Err(PeError::unsupported(format!(
                    "expected PE32+ image, found {other:?}"
                )));
            }
        }

        let pe_file = PeFile64::parse(data)?;
        let nt_headers = pe_file.nt_headers();
        let coff = nt_headers.file_header();
        let machine = coff.machine.get(LE).0;
        if machine != MACHINE_AMD64 {
            return Err(PeError::unsupported(format!(
                "COFF machine 0x{machine:04x} is not AMD64"
            )));
        }

        let opt = nt_headers.optional_header();
        let image_base = opt.image_base();
        let size_of_image = opt.size_of_image();
        let size_of_headers = opt.size_of_headers();
        let entry_rva = opt.address_of_entry_point();

        let extent_ok = image_base.checked_add(u64::from(size_of_image)).is_some()
            && size_of_headers <= size_of_image
            && (size_of_headers as usize) <= data.len()
            && entry_rva < size_of_image;
        if !extent_ok {
            return Err(PeError::malformed(
                "optional header declares invalid image bounds or entry point",
            ));
        }

        let characteristics = coff.characteristics.get(LE).0;
        let sections = validate_and_collect_sections(&pe_file, data.len(), size_of_image)?;
        let space = AddressSpace {
            file_bytes: data,
            sections: &sections,
            preferred_base: image_base,
        };

        let nonzero_dir_rva = |idx: usize| -> Option<u32> {
            let entry = pe_file.data_directory(idx)?;
            let rva = entry.virtual_address.get(LE);
            (rva != 0).then_some(rva)
        };
        let has_nonempty_dir = |idx: usize| -> bool {
            pe_file
                .data_directory(idx)
                .is_some_and(|entry| entry.virtual_address.get(LE) != 0 && entry.size.get(LE) != 0)
        };

        let imports = space.parse_import_directory(
            nonzero_dir_rva(dir::IMPORT),
            ImportDescriptorLayout::STANDARD,
        )?;
        let delay_imports = space.parse_import_directory(
            nonzero_dir_rva(pe::IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT),
            ImportDescriptorLayout::DELAY_LOAD,
        )?;
        let tls = match nonzero_dir_rva(pe::IMAGE_DIRECTORY_ENTRY_TLS) {
            Some(rva) => Some(space.parse_tls_directory(rva)?),
            None => None,
        };
        let exports = collect_exports(&pe_file)?;
        let codeview = pe_file.pdb_info()?.map(|info| CodeViewInfo {
            pdb_path: decode_lossy(info.path()),
            guid: info.guid(),
            age: info.age(),
        });

        let relocs_stripped = (characteristics & layout::file_flags::RELOCS_STRIPPED) != 0;

        Ok(Self {
            image_base,
            size_of_image,
            entry_rva,
            machine,
            characteristics,
            dll_characteristics: opt.dll_characteristics().0,
            subsystem: opt.subsystem().0,
            timestamp: coff.time_date_stamp.get(LE),
            stack_reserve: opt.size_of_stack_reserve(),
            stack_commit: opt.size_of_stack_commit(),
            has_relocations: !relocs_stripped && has_nonempty_dir(dir::BASERELOC),
            has_exception_table: has_nonempty_dir(dir::EXCEPTION),
            has_load_config: has_nonempty_dir(dir::LOAD_CONFIG),
            codeview,
            delay_imports,
            exports,
            imports,
            sections,
            tls,
        })
    }

    /// Returns `true` when `IMAGE_FILE_DLL` is set in the COFF header characteristics.
    pub fn is_dll(&self) -> bool {
        (self.characteristics & layout::file_flags::DLL) != 0
    }

    /// Translates `rva` to an on-disk byte offset if the byte is backed by raw section data.
    pub fn rva_to_file_offset(&self, rva: u32) -> Option<u32> {
        for sec in &self.sections {
            if let Some((offset, _)) = sec.raw_backed_span(rva) {
                return Some(offset);
            }
        }
        None
    }

    /// Counts all non-delay-load imported symbols across every imported DLL.
    pub fn import_count(&self) -> usize {
        self.imports.iter().map(|m| m.entries.len()).sum()
    }

    /// Human-readable label for the PE optional header's subsystem identifier.
    pub fn subsystem_name(&self) -> &'static str {
        match self.subsystem {
            layout::subsystem::WINDOWS_GUI => "windows-gui",
            layout::subsystem::WINDOWS_CUI => "windows-cui",
            layout::subsystem::XBOX => "xbox",
            layout::subsystem::XBOX_CODE_CATALOG => "xbox-code-catalog",
            _ => "other",
        }
    }
}
