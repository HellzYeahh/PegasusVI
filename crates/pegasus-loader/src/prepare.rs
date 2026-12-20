//! Pure in-memory PE32+ image preparation for passive OS mapping.
//!
//! Before handing an Xbox Series title executable or companion DLL to Windows'
//! `LoadLibraryExW`, [`prepare`] produces a sanitized copy that the OS loader
//! will map, relocate, register `.pdata` unwind tables for, and allocate static
//! TLS for—without running any title imports, TLS callbacks, or entry points.

use pegasus_pe::layout::{self, dir, dll_flags, file_flags};
use pegasus_pe::{ImageInfo, PeError};

/// Byte width of one `IMAGE_IMPORT_DESCRIPTOR` record in a PE import table.
const IMPORT_DESCRIPTOR_BYTES: u32 = 20;
/// `IMAGE_REL_BASED_DIR64` relocation tag (64-bit address fixup).
const RELOC_TAG_DIR64: u16 = 10;
/// `IMAGE_REL_BASED_ABSOLUTE` relocation tag (padding / no-op).
const RELOC_TAG_ABSOLUTE: u16 = 0;

/// Failure returned when parsing or rewriting a PE image during preparation.
#[derive(thiserror::Error, Debug)]
pub enum PrepareError {
    #[error("image patching failed: {0}")]
    Patch(&'static str),
    #[error(transparent)]
    Pe(#[from] PeError),
}

/// Sanitized PE copy paired with metadata extracted from the unmodified source.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// BLAKE3 digest over the unmodified input image identifying the exact build.
    pub original_hash: blake3::Hash,
    /// Patched PE bytes ready to be written to cache and mapped by Windows.
    pub bytes: Vec<u8>,
    /// Structure parsed from the *unmodified* binary (imports, entry RVA, TLS callbacks).
    pub info: ImageInfo,
}

/// Rewrites an unmodified PE32+ binary into a passively mappable DLL image.
///
/// Applied mutations:
/// 1. Marks `IMAGE_FILE_DLL`, clears `AddressOfEntryPoint` and `CheckSum`, and
///    strips `IMAGE_DLLCHARACTERISTICS_FORCE_INTEGRITY`.
/// 2. Advances the import directory to point directly at its 20-byte null
///    terminator (retaining an empty directory so Windows 10 still assigns
///    static TLS) and clears the bound-import directory.
/// 3. Zeroes `IMAGE_TLS_DIRECTORY64::AddressOfCallBacks` and converts any
///    `IMAGE_REL_BASED_DIR64` base relocation targeting that field into a
///    no-op so OS rebasing cannot resurrect a non-zero callback array pointer.
pub fn prepare(original: &[u8]) -> Result<PreparedImage, PrepareError> {
    let info = ImageInfo::parse(original)?;
    let original_hash = blake3::hash(original);
    let mut patched = original.to_vec();

    let mut editor = PeByteEditor { buf: &mut patched };
    rewrite_pe_headers(&mut editor, &info)?;
    neutralize_imports(&mut editor, &info)?;
    suppress_tls_callbacks(&mut editor, &info)?;

    Ok(PreparedImage {
        original_hash,
        bytes: patched,
        info,
    })
}

impl PreparedImage {
    /// Deterministic cache filename derived from the original binary's digest.
    pub fn file_name(&self) -> String {
        let hex = self.original_hash.to_hex();
        format!("pegasus-image-{}.dll", &hex[..16])
    }
}

struct PeByteEditor<'a> {
    buf: &'a mut [u8],
}

impl PeByteEditor<'_> {
    fn slice_mut(&mut self, offset: usize, len: usize) -> Result<&mut [u8], PrepareError> {
        let end = offset
            .checked_add(len)
            .ok_or(PrepareError::Patch("file offset arithmetic overflow"))?;
        self.buf.get_mut(offset..end).ok_or(PrepareError::Patch(
            "patched header field exceeds file bounds",
        ))
    }

    fn put_u16(&mut self, offset: usize, value: u16) -> Result<(), PrepareError> {
        self.slice_mut(offset, 2)?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn put_u32(&mut self, offset: usize, value: u32) -> Result<(), PrepareError> {
        self.slice_mut(offset, 4)?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn put_u64(&mut self, offset: usize, value: u64) -> Result<(), PrepareError> {
        self.slice_mut(offset, 8)?
            .copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn zero_bytes(&mut self, offset: usize, len: usize) -> Result<(), PrepareError> {
        self.slice_mut(offset, len)?.fill(0);
        Ok(())
    }
}

fn rewrite_pe_headers(editor: &mut PeByteEditor<'_>, info: &ImageInfo) -> Result<(), PrepareError> {
    let coff_off =
        layout::file_header_offset(editor.buf).ok_or(PrepareError::Patch("missing COFF header"))?;
    let opt_off = layout::optional_header_offset(editor.buf)
        .ok_or(PrepareError::Patch("missing optional header"))?;

    let patched_chars = info.characteristics | file_flags::DLL;
    let patched_dll_chars = info.dll_characteristics & !dll_flags::FORCE_INTEGRITY;

    editor.put_u16(
        coff_off + layout::FILE_HEADER_CHARACTERISTICS,
        patched_chars,
    )?;
    editor.put_u32(opt_off + layout::OPT_ADDRESS_OF_ENTRY_POINT, 0)?;
    editor.put_u32(opt_off + layout::OPT_CHECKSUM, 0)?;
    editor.put_u16(opt_off + layout::OPT_DLL_CHARACTERISTICS, patched_dll_chars)?;
    Ok(())
}

fn neutralize_imports(editor: &mut PeByteEditor<'_>, info: &ImageInfo) -> Result<(), PrepareError> {
    if let Some(import_dir_off) = layout::data_directory_offset(editor.buf, dir::IMPORT) {
        let import_rva = layout::read_u32(editor.buf, import_dir_off)
            .ok_or(PrepareError::Patch("truncated import data directory"))?;
        if import_rva != 0 {
            let desc_count = u32::try_from(info.imports.len())
                .map_err(|_| PrepareError::Patch("import descriptor count overflow"))?;
            let terminator_rva = desc_count
                .checked_mul(IMPORT_DESCRIPTOR_BYTES)
                .and_then(|span| import_rva.checked_add(span))
                .ok_or(PrepareError::Patch("import terminator RVA overflow"))?;
            editor.put_u32(import_dir_off, terminator_rva)?;
            editor.put_u32(import_dir_off + 4, IMPORT_DESCRIPTOR_BYTES)?;
        }
    }

    if let Some(bound_dir_off) = layout::data_directory_offset(editor.buf, dir::BOUND_IMPORT) {
        editor.zero_bytes(bound_dir_off, layout::DATA_DIRECTORY_SIZE)?;
    }
    Ok(())
}

fn suppress_tls_callbacks(
    editor: &mut PeByteEditor<'_>,
    info: &ImageInfo,
) -> Result<(), PrepareError> {
    let Some(tls_info) = &info.tls else {
        return Ok(());
    };
    if tls_info.callbacks_va == 0 {
        return Ok(());
    }

    let tls_file_off =
        info.rva_to_file_offset(tls_info.directory_rva)
            .ok_or(PrepareError::Patch("TLS directory is not file-backed"))? as usize;
    let cb_file_off = tls_file_off
        .checked_add(layout::TLS64_ADDRESS_OF_CALLBACKS)
        .ok_or(PrepareError::Patch("TLS callback field offset overflow"))?;
    editor.put_u64(cb_file_off, 0)?;

    let cb_field_rva = tls_info
        .directory_rva
        .checked_add(layout::TLS64_ADDRESS_OF_CALLBACKS as u32)
        .ok_or(PrepareError::Patch("TLS callback RVA overflow"))?;

    let matching_relocs = collect_dir64_reloc_offsets(editor.buf, info, cb_field_rva);
    for entry_offset in matching_relocs {
        editor.put_u16(entry_offset, RELOC_TAG_ABSOLUTE)?;
    }
    Ok(())
}

/// Scans the PE `.reloc` directory and returns file offsets of every
/// `IMAGE_REL_BASED_DIR64` slot whose relocated target equals `wanted_rva`.
fn collect_dir64_reloc_offsets(bytes: &[u8], info: &ImageInfo, wanted_rva: u32) -> Vec<usize> {
    let mut hits = Vec::new();
    let Some(dir_off) = layout::data_directory_offset(bytes, dir::BASERELOC) else {
        return hits;
    };
    let (Some(table_rva), Some(table_len)) = (
        layout::read_u32(bytes, dir_off),
        layout::read_u32(bytes, dir_off + 4),
    ) else {
        return hits;
    };
    if table_len == 0 {
        return hits;
    }
    let Some(start_off) = info.rva_to_file_offset(table_rva).map(|off| off as usize) else {
        return hits;
    };
    let Some(limit_off) = start_off.checked_add(table_len as usize) else {
        return hits;
    };
    let limit_off = limit_off.min(bytes.len());

    let mut block_pos = start_off;
    while let Some(header_end) = block_pos.checked_add(8) {
        if header_end > limit_off {
            break;
        }
        let (Some(page_rva), Some(block_size_u32)) = (
            layout::read_u32(bytes, block_pos),
            layout::read_u32(bytes, block_pos + 4),
        ) else {
            break;
        };
        let block_size = block_size_u32 as usize;
        let Some(block_end) = block_pos.checked_add(block_size) else {
            break;
        };
        if block_size < 8 || block_end > limit_off {
            break;
        }

        let mut slot_pos = header_end;
        while slot_pos + 2 <= block_end {
            let raw = u16::from_le_bytes([bytes[slot_pos], bytes[slot_pos + 1]]);
            let tag = raw >> 12;
            let page_off = u32::from(raw & 0x0FFF);
            if tag == RELOC_TAG_DIR64 && page_rva.wrapping_add(page_off) == wanted_rva {
                hits.push(slot_pos);
            }
            slot_pos += 2;
        }
        block_pos = block_end;
    }
    hits
}

#[cfg(test)]
mod prepare_unit_tests {
    use super::{ImageInfo, RELOC_TAG_ABSOLUTE, RELOC_TAG_DIR64, dir, dll_flags, layout, prepare};

    /// Constructs a minimal parseable PE32+ executable with:
    /// - non-zero entry point, checksum, and `FORCE_INTEGRITY`
    /// - 1 imported DLL descriptor + 20-byte null terminator + bound-import entry
    /// - static TLS directory with 1 callback and a matching `DIR64` base relocation
    /// - an unrelated `DIR64` base relocation that must stay intact
    fn build_synthetic_pe64() -> Vec<u8> {
        const FILE_ALIGN: usize = 0x200;
        const RDATA_RVA: u32 = 0x2000;
        const RDATA_OFF: usize = 0x400;
        const RELOC_RVA: u32 = 0x3000;
        const RELOC_OFF: usize = 0x600;
        const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;

        let mut img = vec![0u8; 0x800];
        // DOS header
        img[0..2].copy_from_slice(b"MZ");
        let pe_off: usize = 0x80;
        img[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());

        // PE\0\0 + COFF header (20 bytes)
        img[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        let coff = pe_off + 4;
        img[coff..coff + 2].copy_from_slice(&pegasus_pe::MACHINE_AMD64.to_le_bytes());
        img[coff + 2..coff + 4].copy_from_slice(&3u16.to_le_bytes()); // 3 sections
        let opt_size: u16 = 240; // PE32+ optional header with 16 data directories
        img[coff + 16..coff + 18].copy_from_slice(&opt_size.to_le_bytes());
        img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE | LARGE_ADDRESS

        // Optional header (PE32+)
        let opt = coff + 20;
        img[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+ magic
        img[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // EntryPoint
        img[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
        img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        img[opt + 36..opt + 40].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&0x4000u32.to_le_bytes()); // SizeOfImage
        img[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
        img[opt + 64..opt + 68].copy_from_slice(&0xABCD_1234u32.to_le_bytes()); // CheckSum
        img[opt + 68..opt + 70].copy_from_slice(&14u16.to_le_bytes()); // Xbox subsystem
        let dll_chars = dll_flags::DYNAMIC_BASE | dll_flags::FORCE_INTEGRITY | dll_flags::NX_COMPAT;
        img[opt + 70..opt + 72].copy_from_slice(&dll_chars.to_le_bytes());
        img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        let put_dir = |buf: &mut [u8], idx: usize, rva: u32, size: u32| {
            let at = opt + 112 + idx * 8;
            buf[at..at + 4].copy_from_slice(&rva.to_le_bytes());
            buf[at + 4..at + 8].copy_from_slice(&size.to_le_bytes());
        };
        put_dir(&mut img, dir::IMPORT, RDATA_RVA, 40);
        put_dir(&mut img, dir::BASERELOC, RELOC_RVA, 12);
        put_dir(&mut img, 9, RDATA_RVA + 0x100, 40);
        put_dir(&mut img, dir::BOUND_IMPORT, 0x0180, 0x20);

        let write_sec =
            |buf: &mut [u8], idx: usize, name: &[u8; 8], rva: u32, off: u32, ch: u32| {
                let s = opt + usize::from(opt_size) + idx * 40;
                buf[s..s + 8].copy_from_slice(name);
                buf[s + 8..s + 12].copy_from_slice(&0x200u32.to_le_bytes());
                buf[s + 12..s + 16].copy_from_slice(&rva.to_le_bytes());
                buf[s + 16..s + 20].copy_from_slice(&0x200u32.to_le_bytes());
                buf[s + 20..s + 24].copy_from_slice(&off.to_le_bytes());
                buf[s + 36..s + 40].copy_from_slice(&ch.to_le_bytes());
            };
        write_sec(&mut img, 0, b".text\0\0\0", 0x1000, 0x200, 0x6000_0020);
        write_sec(
            &mut img,
            1,
            b".rdata\0\0",
            RDATA_RVA,
            RDATA_OFF as u32,
            0x4000_0040,
        );
        write_sec(
            &mut img,
            2,
            b".reloc\0\0",
            RELOC_RVA,
            RELOC_OFF as u32,
            0x4200_0040,
        );

        let name_rva = RDATA_RVA + 0x60;
        let ilt_rva = RDATA_RVA + 0x80;
        let iat_rva = RDATA_RVA + 0x90;
        let hint_name_rva = RDATA_RVA + 0xA0;
        img[RDATA_OFF..RDATA_OFF + 4].copy_from_slice(&ilt_rva.to_le_bytes());
        img[RDATA_OFF + 12..RDATA_OFF + 16].copy_from_slice(&name_rva.to_le_bytes());
        img[RDATA_OFF + 16..RDATA_OFF + 20].copy_from_slice(&iat_rva.to_le_bytes());
        img[RDATA_OFF + 0x60..RDATA_OFF + 0x69].copy_from_slice(b"demo.dll\0");
        img[RDATA_OFF + 0x80..RDATA_OFF + 0x88]
            .copy_from_slice(&u64::from(hint_name_rva).to_le_bytes());
        img[RDATA_OFF + 0x90..RDATA_OFF + 0x98]
            .copy_from_slice(&u64::from(hint_name_rva).to_le_bytes());
        img[RDATA_OFF + 0xA2..RDATA_OFF + 0xA8].copy_from_slice(b"Hello\0");

        let tls_off = RDATA_OFF + 0x100;
        let cb_array_va = IMAGE_BASE + u64::from(RDATA_RVA + 0x140);
        img[tls_off + 24..tls_off + 32].copy_from_slice(&cb_array_va.to_le_bytes());
        let cb_fn_va = IMAGE_BASE + 0x1010;
        img[RDATA_OFF + 0x140..RDATA_OFF + 0x148].copy_from_slice(&cb_fn_va.to_le_bytes());

        img[RELOC_OFF..RELOC_OFF + 4].copy_from_slice(&RDATA_RVA.to_le_bytes());
        img[RELOC_OFF + 4..RELOC_OFF + 8].copy_from_slice(&12u32.to_le_bytes());
        let tls_cb_reloc = (RELOC_TAG_DIR64 << 12) | 0x118;
        let other_reloc = (RELOC_TAG_DIR64 << 12) | 0x140;
        img[RELOC_OFF + 8..RELOC_OFF + 10].copy_from_slice(&tls_cb_reloc.to_le_bytes());
        img[RELOC_OFF + 10..RELOC_OFF + 12].copy_from_slice(&other_reloc.to_le_bytes());

        img
    }

    #[test]
    fn prepare_sanitizes_headers_imports_tls_and_relocation() {
        let raw = build_synthetic_pe64();
        let prepped = prepare(&raw).expect("prepare synthetic PE64");

        assert_eq!(prepped.info.entry_rva, 0x1000);
        assert_eq!(prepped.info.imports.len(), 1);
        assert_eq!(
            prepped.info.tls.as_ref().expect("tls").callback_rvas,
            vec![0x1010]
        );
        assert_eq!(prepped.original_hash, blake3::hash(&raw));
        assert!(prepped.file_name().starts_with("pegasus-image-"));
        assert!(prepped.file_name().ends_with(".dll"));

        let reparsed = ImageInfo::parse(&prepped.bytes).expect("reparse patched image");
        assert!(reparsed.is_dll());
        assert_eq!(reparsed.entry_rva, 0);
        assert_eq!(reparsed.dll_characteristics & dll_flags::FORCE_INTEGRITY, 0);
        assert!(reparsed.imports.is_empty());
        assert_eq!(reparsed.tls.as_ref().expect("tls kept").callbacks_va, 0);

        let imp_dir = layout::data_directory_offset(&prepped.bytes, dir::IMPORT).unwrap();
        assert_eq!(layout::read_u32(&prepped.bytes, imp_dir), Some(0x2000 + 20));
        assert_eq!(layout::read_u32(&prepped.bytes, imp_dir + 4), Some(20));

        let bound_dir = layout::data_directory_offset(&prepped.bytes, dir::BOUND_IMPORT).unwrap();
        assert_eq!(&prepped.bytes[bound_dir..bound_dir + 8], &[0u8; 8]);

        let r0 = u16::from_le_bytes([prepped.bytes[0x608], prepped.bytes[0x609]]);
        let r1 = u16::from_le_bytes([prepped.bytes[0x60A], prepped.bytes[0x60B]]);
        assert_eq!(r0, RELOC_TAG_ABSOLUTE);
        assert_eq!(r1, (RELOC_TAG_DIR64 << 12) | 0x140);
    }
}
