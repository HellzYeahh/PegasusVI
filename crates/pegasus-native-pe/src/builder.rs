//! Clean-room non-destructive PE32+ builder transforming a read-only Xbox Series
//! executable into a directly bootable Windows x64 executable with native OS TLS
//! slot 0 and native `.pdata` SEH.
//!
//! Layout invariants:
//! - All existing PE sections (`0..N-1`) remain at their exact original RVAs and
//!   raw file offsets, preserving every RIP-relative instruction, `.pdata` unwind
//!   entry, `.tls` template, and base relocation in the retail binary.
//! - Two sections are appended using existing header slack (`SizeOfHeaders`):
//!   - `.pgdata` (`RW | CNT_INITIALIZED_DATA`): Agility SDK `1.621.0` exports
//!     (`D3D12SDKVersion = 621`, `D3D12SDKPath = ".\\D3D12\\"`), `PhoenixHeader`,
//!     rewritten `IMPORT` directory (`56` Win32/CRT, `8` Xbox redirected to
//!     `pegasus_runtime.dll`, `1` `pegasus_runtime_bootstrap`, `4` companion DLLs
//!     deferred), `GameInput.dll` ordinal `#1` -> named `GameInputCreate` ILT
//!     rewrite, and rebuilt ASCII-sorted `EXPORT` directory preserving retail
//!     `__XMemAllocationHooks__`.
//!   - `.pgtext` (`RX | CNT_CODE`): 31-byte ASLR-safe entry stub that invokes
//!     `pegasus_runtime.dll!pegasus_runtime_bootstrap(live_image_base, orig_entry_rva)`
//!     and tail-jumps to the original retail `AddressOfEntryPoint`.
//! - A single 12-byte `IMAGE_REL_BASED_DIR64` base-relocation block for
//!   `D3D12SDKPath` is appended into `.reloc`'s raw tail slack so ASLR always
//!   relocates the Agility SDK path pointer accurately.

use std::ffi::CStr;

use pegasus_pe::layout::{self, dir, dll_flags};
use pegasus_pe::{ImageInfo, PeError};

use crate::sha256;

/// Schema version baked into sidecar cache metadata; increment on any PE layout change.
pub const BUILDER_SCHEMA_VERSION: u32 = 1;

/// Agility SDK ABI version exported by the native `.exe` (`Microsoft.Direct3D.D3D12 1.621.0`).
pub const AGILITY_SDK_VERSION: u32 = 621;

/// Relative Agility SDK directory path exported via `D3D12SDKPath`.
pub const AGILITY_SDK_PATH: &[u8] = b".\\D3D12\\\0";

/// Companion runtime DLL imported statically by the native `.exe`.
pub const RUNTIME_DLL_NAME: &str = "pegasus_runtime.dll";

/// Bootstrap entrypoint exported by `pegasus_runtime.dll` and invoked by `.pgtext`.
pub const BOOTSTRAP_SYMBOL: &str = "pegasus_runtime_bootstrap";

/// Named symbol replacing `GameInput.dll` ordinal `#1` to prevent Win11 `System32\GameInput.dll` hijack.
pub const GAMEINPUT_NAMED_SYMBOL: &str = "GameInputCreate";

/// All 8 Xbox/GDKX-only DLLs statically redirected to `pegasus_runtime.dll`.
pub const XBOX_REDIRECT_DLLS: &[&str] = &[
    "xmem.dll",
    "acphal.dll",
    "chad.dll",
    "xapu.dll",
    "d3d12_xs.dll",
    "xg_xs.dll",
    "xcrdapi.dll",
    "gameinput.dll",
];

/// All 4 title companion DLLs omitted from static OS imports and bound during bootstrap
/// (preserving network-egress isolation and resolving transitive Xbox DLL dependencies).
pub const DEFERRED_COMPANION_DLLS: &[&str] = &[
    "libhttpclient.gdk.dll",
    "bink2scarlett.dll",
    "xboxbvhbuilder.dll",
    "amd_fidelityfx_loader_xbox.dll",
];

const DIR_EXPORT: usize = 0;
const SECTION_HEADER_BYTES: usize = 40;
const IMPORT_DESCRIPTOR_BYTES: usize = 20;
const RELOC_TAG_DIR64: u16 = 10;
const RELOC_BLOCK_SIZE_ONE_DIR64: u32 = 12;

const OPT_SECTION_ALIGNMENT: usize = 0x20;
const OPT_FILE_ALIGNMENT: usize = 0x24;
const OPT_SIZE_OF_IMAGE: usize = 0x38;
const OPT_SIZE_OF_HEADERS: usize = 0x3C;
const COFF_NUMBER_OF_SECTIONS: usize = 0x02;
const COFF_SIZE_OF_OPT_HEADER: usize = 0x10;

const SEC_PGDATA_FLAGS: u32 = 0xC000_0040; // CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE
const SEC_PGTEXT_FLAGS: u32 = 0x6000_0020; // CNT_CODE | MEM_EXECUTE | MEM_READ

/// Metadata header emitted inside `.pgdata` for runtime verification and diagnostics.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhoenixHeader {
    pub magic: [u8; 8],
    pub schema_version: u32,
    pub agility_sdk_version: u32,
    pub orig_entry_rva: u32,
    pub orig_import_dir_rva: u32,
    pub orig_import_dir_size: u32,
    pub xbox_redirect_count: u32,
    pub deferred_companion_count: u32,
    pub win32_native_count: u32,
    pub source_sha256: [u8; 32],
    pub source_blake3: [u8; 32],
}

impl PhoenixHeader {
    pub const MAGIC: [u8; 8] = *b"PHNXPE01";

    fn to_le_bytes(self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(size_of::<Self>());
        buf.extend_from_slice(&self.magic);
        buf.extend_from_slice(&self.schema_version.to_le_bytes());
        buf.extend_from_slice(&self.agility_sdk_version.to_le_bytes());
        buf.extend_from_slice(&self.orig_entry_rva.to_le_bytes());
        buf.extend_from_slice(&self.orig_import_dir_rva.to_le_bytes());
        buf.extend_from_slice(&self.orig_import_dir_size.to_le_bytes());
        buf.extend_from_slice(&self.xbox_redirect_count.to_le_bytes());
        buf.extend_from_slice(&self.deferred_companion_count.to_le_bytes());
        buf.extend_from_slice(&self.win32_native_count.to_le_bytes());
        buf.extend_from_slice(&self.source_sha256);
        buf.extend_from_slice(&self.source_blake3);
        buf
    }
}

/// Errors produced when validating or transforming an Xbox PE32+ executable.
#[derive(thiserror::Error, Debug)]
pub enum NativePeError {
    #[error("PE parse error: {0}")]
    Pe(#[from] PeError),
    #[error("unsupported native PE input: {0}")]
    Unsupported(&'static str),
    #[error("native PE layout error: {0}")]
    Layout(String),
}

/// Summary of the built native PE32+ image and its key virtual addresses.
#[derive(Clone, Debug)]
pub struct BuiltNativePe {
    pub bytes: Vec<u8>,
    pub source_sha256: [u8; 32],
    pub source_blake3: blake3::Hash,
    pub orig_entry_rva: u32,
    pub pgdata_rva: u32,
    pub pgtext_rva: u32,
    pub boot_iat_rva: u32,
    pub sdk_version_rva: u32,
    pub sdk_path_ptr_rva: u32,
    pub sdk_path_str_rva: u32,
    pub reloc_appended_rva: u32,
    pub xbox_redirect_count: u32,
    pub deferred_companion_count: u32,
    pub win32_native_count: u32,
}

impl BuiltNativePe {
    /// Deterministic cached filename `game_scarlett_native_<sha256_16>.exe`.
    pub fn cache_file_name(&self) -> String {
        let hex = sha256::to_hex(&self.source_sha256);
        format!("game_scarlett_native_{}.exe", &hex[..16])
    }

    pub fn source_sha256_hex(&self) -> String {
        sha256::to_hex(&self.source_sha256)
    }
}

#[derive(Clone, Copy)]
struct RawImportDesc {
    original_first_thunk: u32,
    time_date_stamp: u32,
    forwarder_chain: u32,
    name_rva: u32,
    first_thunk: u32,
}

impl RawImportDesc {
    fn from_bytes(raw: &[u8]) -> Self {
        let rd = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        Self {
            original_first_thunk: rd(0),
            time_date_stamp: rd(4),
            forwarder_chain: rd(8),
            name_rva: rd(12),
            first_thunk: rd(16),
        }
    }

    fn is_null(&self) -> bool {
        self.original_first_thunk == 0
            && self.time_date_stamp == 0
            && self.forwarder_chain == 0
            && self.name_rva == 0
            && self.first_thunk == 0
    }

    fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.original_first_thunk.to_le_bytes());
        out.extend_from_slice(&self.time_date_stamp.to_le_bytes());
        out.extend_from_slice(&self.forwarder_chain.to_le_bytes());
        out.extend_from_slice(&self.name_rva.to_le_bytes());
        out.extend_from_slice(&self.first_thunk.to_le_bytes());
    }
}

struct PgDataBuilder {
    base_rva: u32,
    buf: Vec<u8>,
}

impl PgDataBuilder {
    fn new(base_rva: u32) -> Self {
        Self {
            base_rva,
            buf: Vec::with_capacity(8192),
        }
    }

    fn align(&mut self, alignment: usize) {
        debug_assert!(alignment.is_power_of_two());
        let rem = self.buf.len() & (alignment - 1);
        if rem != 0 {
            self.buf.resize(self.buf.len() + (alignment - rem), 0);
        }
    }

    fn current_rva(&self) -> u32 {
        self.base_rva + self.buf.len() as u32
    }

    fn push_bytes(&mut self, bytes: &[u8]) -> u32 {
        let rva = self.current_rva();
        self.buf.extend_from_slice(bytes);
        rva
    }

    fn push_cstr(&mut self, text: &str) -> u32 {
        let rva = self.current_rva();
        self.buf.extend_from_slice(text.as_bytes());
        self.buf.push(0);
        rva
    }

    fn push_u32(&mut self, val: u32) -> u32 {
        self.align(4);
        self.push_bytes(&val.to_le_bytes())
    }

    fn push_u64(&mut self, val: u64) -> u32 {
        self.align(8);
        self.push_bytes(&val.to_le_bytes())
    }

    fn push_hint_name(&mut self, hint: u16, name: &str) -> u32 {
        self.align(2);
        let rva = self.current_rva();
        self.buf.extend_from_slice(&hint.to_le_bytes());
        self.buf.extend_from_slice(name.as_bytes());
        self.buf.push(0);
        self.align(2);
        rva
    }
}

#[inline]
fn align_up_u32(val: u32, align: u32) -> Result<u32, NativePeError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(NativePeError::Layout(format!(
            "invalid PE alignment {align:#x}"
        )));
    }
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| NativePeError::Layout("alignment overflow".into()))
}

#[inline]
fn is_in_list(dll: &str, list: &[&str]) -> bool {
    list.iter().any(|item| item.eq_ignore_ascii_case(dll))
}

fn read_cstr_at_rva(original: &[u8], info: &ImageInfo, rva: u32) -> Result<String, NativePeError> {
    let off = info
        .rva_to_file_offset(rva)
        .ok_or_else(|| NativePeError::Layout(format!("RVA {rva:#x} is not file-backed")))?
        as usize;
    let slice = original
        .get(off..)
        .ok_or_else(|| NativePeError::Layout(format!("file offset {off:#x} out of bounds")))?;
    let cstr = CStr::from_bytes_until_nul(slice)
        .map_err(|_| NativePeError::Layout(format!("unterminated C string at RVA {rva:#x}")))?;
    Ok(String::from_utf8_lossy(cstr.to_bytes()).into_owned())
}

fn read_original_export_module_name(original: &[u8], info: &ImageInfo) -> String {
    let Some(exp_dir_off) = layout::data_directory_offset(original, DIR_EXPORT) else {
        return "game_scarlett_master.exe".to_owned();
    };
    let Some(exp_rva) = layout::read_u32(original, exp_dir_off) else {
        return "game_scarlett_master.exe".to_owned();
    };
    if exp_rva == 0 {
        return "game_scarlett_master.exe".to_owned();
    }
    let Some(exp_file_off) = info.rva_to_file_offset(exp_rva).map(|v| v as usize) else {
        return "game_scarlett_master.exe".to_owned();
    };
    let Some(name_rva) = layout::read_u32(original, exp_file_off + 12) else {
        return "game_scarlett_master.exe".to_owned();
    };
    read_cstr_at_rva(original, info, name_rva)
        .unwrap_or_else(|_| "game_scarlett_master.exe".to_owned())
}

/// Encodes the 31-byte ASLR-safe `.pgtext` entry stub:
/// ```text
/// sub rsp, 0x28                         ; align stack (16n+8 -> 16n) + 32B shadow space
/// lea rcx, [rip - (pgtext_rva + 11)]    ; rcx = live image_base (ASLR-safe)
/// mov edx, orig_entry_rva               ; edx = original AddressOfEntryPoint RVA
/// call qword ptr [rip + disp_boot_iat]  ; pegasus_runtime.dll!pegasus_runtime_bootstrap(base, rva)
/// add rsp, 0x28                         ; restore exact Win64 entry RSP
/// jmp orig_entry_rva                    ; tail-jump to retail WinMainCRTStartup
/// ```
fn encode_pgtext_entry_stub(
    pgtext_rva: u32,
    boot_iat_rva: u32,
    orig_entry_rva: u32,
) -> Result<Vec<u8>, NativePeError> {
    let mut code = Vec::with_capacity(64);

    // 0x00 (4 B): sub rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);

    // 0x04 (7 B): lea rcx, [rip + disp32] -> target RVA 0 (image_base)
    let lea_next_ip = i64::from(pgtext_rva) + 11;
    let lea_disp = i32::try_from(-lea_next_ip).map_err(|_| {
        NativePeError::Layout(format!(
            "pgtext RVA {pgtext_rva:#x} exceeds signed rel32 reach to ImageBase"
        ))
    })?;
    code.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    code.extend_from_slice(&lea_disp.to_le_bytes());

    // 0x0B (5 B): mov edx, imm32 (orig_entry_rva)
    code.push(0xBA);
    code.extend_from_slice(&orig_entry_rva.to_le_bytes());

    // 0x10 (6 B): call qword ptr [rip + disp32] -> boot_iat_rva
    let call_next_ip = i64::from(pgtext_rva) + 22;
    let call_disp = i32::try_from(i64::from(boot_iat_rva) - call_next_ip).map_err(|_| {
        NativePeError::Layout(format!(
            "boot IAT RVA {boot_iat_rva:#x} exceeds signed rel32 reach from {pgtext_rva:#x}"
        ))
    })?;
    code.extend_from_slice(&[0xFF, 0x15]);
    code.extend_from_slice(&call_disp.to_le_bytes());

    // 0x16 (4 B): add rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]);

    // 0x1A (5 B): jmp rel32 -> orig_entry_rva
    let jmp_next_ip = i64::from(pgtext_rva) + 31;
    let jmp_disp = i32::try_from(i64::from(orig_entry_rva) - jmp_next_ip).map_err(|_| {
        NativePeError::Layout(format!(
            "original entry RVA {orig_entry_rva:#x} exceeds signed rel32 reach from {pgtext_rva:#x}"
        ))
    })?;
    code.push(0xE9);
    code.extend_from_slice(&jmp_disp.to_le_bytes());

    debug_assert_eq!(code.len(), 31);
    Ok(code)
}

fn write_section_header(
    dst: &mut [u8],
    name: &[u8; 8],
    virtual_size: u32,
    virtual_address: u32,
    raw_size: u32,
    raw_offset: u32,
    characteristics: u32,
) {
    dst.fill(0);
    dst[0..8].copy_from_slice(name);
    dst[8..12].copy_from_slice(&virtual_size.to_le_bytes());
    dst[12..16].copy_from_slice(&virtual_address.to_le_bytes());
    dst[16..20].copy_from_slice(&raw_size.to_le_bytes());
    dst[20..24].copy_from_slice(&raw_offset.to_le_bytes());
    dst[36..40].copy_from_slice(&characteristics.to_le_bytes());
}

fn read_u16_le(data: &[u8], off: usize) -> Option<u16> {
    let slice = data.get(off..off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

/// Builds a non-destructive native Win64 PE32+ executable in memory from read-only
/// retail executable bytes without shifting any existing section RVAs or raw offsets.
pub fn build_native_pe(original: &[u8]) -> Result<BuiltNativePe, NativePeError> {
    let info = ImageInfo::parse(original)?;
    if info.is_dll() {
        return Err(NativePeError::Unsupported(
            "input image is a DLL; native PE builder expects a primary executable",
        ));
    }
    if info.entry_rva == 0 {
        return Err(NativePeError::Unsupported(
            "input executable has zero AddressOfEntryPoint",
        ));
    }
    if !info.has_relocations {
        return Err(NativePeError::Unsupported(
            "input executable lacks base relocations required for Agility SDK ASLR",
        ));
    }

    let source_sha256 = sha256::digest(original);
    let source_blake3 = blake3::hash(original);

    let coff_off = layout::file_header_offset(original)
        .ok_or(NativePeError::Unsupported("missing COFF header"))?;
    let opt_off = layout::optional_header_offset(original)
        .ok_or(NativePeError::Unsupported("missing PE32+ optional header"))?;
    let num_sections = read_u16_le(original, coff_off + COFF_NUMBER_OF_SECTIONS)
        .ok_or(NativePeError::Unsupported("truncated NumberOfSections"))?;
    let opt_size = read_u16_le(original, coff_off + COFF_SIZE_OF_OPT_HEADER)
        .ok_or(NativePeError::Unsupported("truncated SizeOfOptionalHeader"))?;
    let section_align = layout::read_u32(original, opt_off + OPT_SECTION_ALIGNMENT)
        .ok_or(NativePeError::Unsupported("truncated SectionAlignment"))?;
    let file_align = layout::read_u32(original, opt_off + OPT_FILE_ALIGNMENT)
        .ok_or(NativePeError::Unsupported("truncated FileAlignment"))?;
    let size_of_headers = layout::read_u32(original, opt_off + OPT_SIZE_OF_HEADERS)
        .ok_or(NativePeError::Unsupported("truncated SizeOfHeaders"))?;

    let sec_table_off = opt_off + usize::from(opt_size);
    let existing_sec_end = sec_table_off + usize::from(num_sections) * SECTION_HEADER_BYTES;
    let new_sec_end = existing_sec_end + 2 * SECTION_HEADER_BYTES;
    if new_sec_end > size_of_headers as usize {
        return Err(NativePeError::Layout(format!(
            "insufficient PE header slack for 2 appended sections: need {new_sec_end:#x}, SizeOfHeaders={size_of_headers:#x}"
        )));
    }
    // Verify the header slack bytes we are about to occupy are clean zeros.
    if !original[existing_sec_end..new_sec_end]
        .iter()
        .all(|&b| b == 0)
    {
        return Err(NativePeError::Layout(
            "PE header slack after section table is non-zero".into(),
        ));
    }

    let import_dir_off = layout::data_directory_offset(original, dir::IMPORT)
        .ok_or(NativePeError::Unsupported("missing IMPORT data directory"))?;
    let orig_import_dir_rva = layout::read_u32(original, import_dir_off).unwrap_or(0);
    let orig_import_dir_size = layout::read_u32(original, import_dir_off + 4).unwrap_or(0);
    if orig_import_dir_rva == 0 {
        return Err(NativePeError::Unsupported(
            "input executable has no standard IMPORT directory",
        ));
    }

    let export_dir_off = layout::data_directory_offset(original, DIR_EXPORT)
        .ok_or(NativePeError::Unsupported("missing EXPORT data directory"))?;
    let reloc_dir_off = layout::data_directory_offset(original, dir::BASERELOC).ok_or(
        NativePeError::Unsupported("missing BASERELOC data directory"),
    )?;
    let reloc_dir_rva = layout::read_u32(original, reloc_dir_off).unwrap_or(0);
    let reloc_dir_size = layout::read_u32(original, reloc_dir_off + 4).unwrap_or(0);
    if reloc_dir_rva == 0 || reloc_dir_size == 0 {
        return Err(NativePeError::Unsupported("empty BASERELOC directory"));
    }

    // Locate the section holding BASERELOC and confirm >= 12 bytes of clean raw tail slack.
    let (reloc_sec_idx, reloc_sec) = info
        .sections
        .iter()
        .enumerate()
        .find(|(_, sec)| {
            reloc_dir_rva >= sec.rva
                && reloc_dir_rva < sec.rva.saturating_add(sec.virtual_size.max(sec.file_size))
        })
        .ok_or_else(|| {
            NativePeError::Layout(format!(
                "BASERELOC RVA {reloc_dir_rva:#x} does not lie in any PE section"
            ))
        })?;
    let reloc_rel_off = reloc_dir_rva - reloc_sec.rva;
    let reloc_tail_rel = reloc_rel_off
        .checked_add(reloc_dir_size)
        .ok_or_else(|| NativePeError::Layout("BASERELOC tail offset overflow".into()))?;
    if !reloc_tail_rel.is_multiple_of(4) {
        return Err(NativePeError::Layout(format!(
            "BASERELOC directory end {reloc_tail_rel:#x} is not 4-byte aligned"
        )));
    }
    let reloc_new_end_rel = reloc_tail_rel
        .checked_add(RELOC_BLOCK_SIZE_ONE_DIR64)
        .ok_or_else(|| NativePeError::Layout("BASERELOC extended end overflow".into()))?;
    if reloc_new_end_rel > reloc_sec.file_size {
        return Err(NativePeError::Layout(format!(
            "insufficient .reloc raw tail slack: need {reloc_new_end_rel:#x}, RawSize={:#x}",
            reloc_sec.file_size
        )));
    }
    let reloc_append_file_off = (reloc_sec.file_offset + reloc_tail_rel) as usize;
    if !original[reloc_append_file_off..reloc_append_file_off + RELOC_BLOCK_SIZE_ONE_DIR64 as usize]
        .iter()
        .all(|&b| b == 0)
    {
        return Err(NativePeError::Layout(
            ".reloc tail slack is non-zero; refusing to overwrite unknown data".into(),
        ));
    }

    // Read all raw IMAGE_IMPORT_DESCRIPTOR entries from the untouched original .rdata.
    let orig_imp_file_off = info
        .rva_to_file_offset(orig_import_dir_rva)
        .ok_or_else(|| {
            NativePeError::Layout("original IMPORT directory is not file-backed".into())
        })? as usize;
    let mut raw_descs: Vec<(RawImportDesc, String)> = Vec::new();
    let mut cursor = orig_imp_file_off;
    loop {
        let slice = original
            .get(cursor..cursor + IMPORT_DESCRIPTOR_BYTES)
            .ok_or_else(|| NativePeError::Layout("unterminated original IMPORT table".into()))?;
        let desc = RawImportDesc::from_bytes(slice);
        if desc.is_null() {
            break;
        }
        let dll_name = read_cstr_at_rva(original, &info, desc.name_rva)?;
        raw_descs.push((desc, dll_name));
        cursor += IMPORT_DESCRIPTOR_BYTES;
    }

    // Compute aligned virtual & file placements for appended .pgdata.
    let pgdata_rva = align_up_u32(info.size_of_image, section_align)?;
    let orig_len_u32 = u32::try_from(original.len())
        .map_err(|_| NativePeError::Layout("input PE exceeds 4 GiB".into()))?;
    let pgdata_raw_off = align_up_u32(orig_len_u32, file_align)?;

    let mut pg = PgDataBuilder::new(pgdata_rva);

    // 1. Agility SDK exports at fixed low offsets in .pgdata page 0 so DIR64 reloc page offset is tiny.
    let sdk_version_rva = pg.push_u32(AGILITY_SDK_VERSION);
    let sdk_path_ptr_rva = pg.push_u64(0); // patched once sdk_path_str_rva is placed
    let sdk_path_str_rva = pg.push_bytes(AGILITY_SDK_PATH);
    let sdk_path_ptr_off = (sdk_path_ptr_rva - pgdata_rva) as usize;
    let sdk_path_preferred_va = info
        .image_base
        .checked_add(u64::from(sdk_path_str_rva))
        .ok_or_else(|| NativePeError::Layout("D3D12SDKPath preferred VA overflow".into()))?;
    pg.buf[sdk_path_ptr_off..sdk_path_ptr_off + 8]
        .copy_from_slice(&sdk_path_preferred_va.to_le_bytes());

    // Verify sdk_path_ptr_rva lies inside page 0 of .pgdata for our 12-byte DIR64 relocation block.
    let reloc_page_rva = sdk_path_ptr_rva & !0x0FFF;
    let reloc_page_off = (sdk_path_ptr_rva & 0x0FFF) as u16;

    // 2. Strings and rewritten ILTs for runtime bootstrap & GameInputCreate.
    pg.align(8);
    let runtime_dll_name_rva = pg.push_cstr(RUNTIME_DLL_NAME);
    let boot_hint_name_rva = pg.push_hint_name(0, BOOTSTRAP_SYMBOL);
    let gameinput_hint_name_rva = pg.push_hint_name(0, GAMEINPUT_NAMED_SYMBOL);

    pg.align(8);
    let boot_ilt_rva = pg.push_u64(u64::from(boot_hint_name_rva));
    pg.push_u64(0);
    let boot_iat_rva = pg.push_u64(u64::from(boot_hint_name_rva));
    pg.push_u64(0);

    let gameinput_ilt_rva = pg.push_u64(u64::from(gameinput_hint_name_rva));
    pg.push_u64(0);

    // 3. Rebuilt IMAGE_IMPORT_DIRECTORY.
    let mut xbox_redirect_count = 0u32;
    let mut deferred_companion_count = 0u32;
    let mut win32_native_count = 0u32;

    pg.align(4);
    let new_import_dir_rva = pg.current_rva();
    for (orig_desc, dll_name) in &raw_descs {
        if is_in_list(dll_name, DEFERRED_COMPANION_DLLS) {
            deferred_companion_count += 1;
            continue;
        }
        if is_in_list(dll_name, XBOX_REDIRECT_DLLS) {
            xbox_redirect_count += 1;
            let rewritten_ilt = if dll_name.eq_ignore_ascii_case("gameinput.dll") {
                gameinput_ilt_rva
            } else {
                orig_desc.original_first_thunk
            };
            let redirected = RawImportDesc {
                original_first_thunk: rewritten_ilt,
                time_date_stamp: 0,
                forwarder_chain: 0,
                name_rva: runtime_dll_name_rva,
                first_thunk: orig_desc.first_thunk,
            };
            redirected.write_to(&mut pg.buf);
            continue;
        }
        win32_native_count += 1;
        let native_desc = RawImportDesc {
            original_first_thunk: orig_desc.original_first_thunk,
            time_date_stamp: 0,
            forwarder_chain: 0,
            name_rva: orig_desc.name_rva,
            first_thunk: orig_desc.first_thunk,
        };
        native_desc.write_to(&mut pg.buf);
    }

    // Append static bootstrap descriptor (`pegasus_runtime.dll!pegasus_runtime_bootstrap`).
    let boot_desc = RawImportDesc {
        original_first_thunk: boot_ilt_rva,
        time_date_stamp: 0,
        forwarder_chain: 0,
        name_rva: runtime_dll_name_rva,
        first_thunk: boot_iat_rva,
    };
    boot_desc.write_to(&mut pg.buf);

    // Null terminator descriptor (20 zero bytes).
    RawImportDesc {
        original_first_thunk: 0,
        time_date_stamp: 0,
        forwarder_chain: 0,
        name_rva: 0,
        first_thunk: 0,
    }
    .write_to(&mut pg.buf);
    let new_import_dir_size = pg.current_rva() - new_import_dir_rva;

    // 4. Rebuilt strictly ASCII-sorted IMAGE_EXPORT_DIRECTORY.
    // Preserves existing local exports (including retail `__XMemAllocationHooks__` at ordinal 1)
    // and adds `D3D12SDKPath` + `D3D12SDKVersion`.
    let mut function_rvas: Vec<u32> = Vec::new();
    let mut named_exports: Vec<(String, u16)> = Vec::new();

    for exp in &info.exports {
        let Some(rva) = exp.rva else {
            continue;
        };
        let Some(ref name) = exp.name else {
            continue;
        };
        if name == "D3D12SDKPath" || name == "D3D12SDKVersion" {
            continue;
        }
        let ord_idx = u16::try_from(function_rvas.len())
            .map_err(|_| NativePeError::Layout("export ordinal overflow".into()))?;
        function_rvas.push(rva);
        named_exports.push((name.clone(), ord_idx));
    }

    let sdk_path_ord = u16::try_from(function_rvas.len())
        .map_err(|_| NativePeError::Layout("export ordinal overflow".into()))?;
    function_rvas.push(sdk_path_ptr_rva);
    named_exports.push(("D3D12SDKPath".to_owned(), sdk_path_ord));

    let sdk_ver_ord = u16::try_from(function_rvas.len())
        .map_err(|_| NativePeError::Layout("export ordinal overflow".into()))?;
    function_rvas.push(sdk_version_rva);
    named_exports.push(("D3D12SDKVersion".to_owned(), sdk_ver_ord));

    // Windows GetProcAddress requires strictly ascending ASCII order on AddressOfNames.
    named_exports.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    pg.align(4);
    let new_export_dir_rva = pg.current_rva();
    let export_dir_buf_off = pg.buf.len();
    pg.buf.resize(pg.buf.len() + 40, 0); // Reserve 40-byte IMAGE_EXPORT_DIRECTORY.

    let export_mod_name = read_original_export_module_name(original, &info);
    let export_mod_name_rva = pg.push_cstr(&export_mod_name);

    pg.align(4);
    let addr_of_functions_rva = pg.current_rva();
    for &fn_rva in &function_rvas {
        pg.push_bytes(&fn_rva.to_le_bytes());
    }

    let mut name_rvas = Vec::with_capacity(named_exports.len());
    for (name, _) in &named_exports {
        name_rvas.push(pg.push_cstr(name));
    }

    pg.align(4);
    let addr_of_names_rva = pg.current_rva();
    for &n_rva in &name_rvas {
        pg.push_bytes(&n_rva.to_le_bytes());
    }

    pg.align(2);
    let addr_of_ordinals_rva = pg.current_rva();
    for &(_, ord_idx) in &named_exports {
        pg.push_bytes(&ord_idx.to_le_bytes());
    }
    let new_export_dir_size = pg.current_rva() - new_export_dir_rva;

    // Fill the reserved 40-byte IMAGE_EXPORT_DIRECTORY.
    let exp_hdr = &mut pg.buf[export_dir_buf_off..export_dir_buf_off + 40];
    exp_hdr[12..16].copy_from_slice(&export_mod_name_rva.to_le_bytes());
    exp_hdr[16..20].copy_from_slice(&1u32.to_le_bytes()); // Base = 1
    exp_hdr[20..24].copy_from_slice(&(function_rvas.len() as u32).to_le_bytes());
    exp_hdr[24..28].copy_from_slice(&(named_exports.len() as u32).to_le_bytes());
    exp_hdr[28..32].copy_from_slice(&addr_of_functions_rva.to_le_bytes());
    exp_hdr[32..36].copy_from_slice(&addr_of_names_rva.to_le_bytes());
    exp_hdr[36..40].copy_from_slice(&addr_of_ordinals_rva.to_le_bytes());

    // 5. Append PhoenixHeader diagnostics record.
    pg.align(16);
    let phoenix_hdr = PhoenixHeader {
        magic: PhoenixHeader::MAGIC,
        schema_version: BUILDER_SCHEMA_VERSION,
        agility_sdk_version: AGILITY_SDK_VERSION,
        orig_entry_rva: info.entry_rva,
        orig_import_dir_rva,
        orig_import_dir_size,
        xbox_redirect_count,
        deferred_companion_count,
        win32_native_count,
        source_sha256,
        source_blake3: *source_blake3.as_bytes(),
    };
    pg.push_bytes(&phoenix_hdr.to_le_bytes());

    let pgdata_vsize = u32::try_from(pg.buf.len())
        .map_err(|_| NativePeError::Layout(".pgdata size overflow".into()))?;
    let pgdata_raw_size = align_up_u32(pgdata_vsize, file_align)?;
    pg.buf.resize(pgdata_raw_size as usize, 0);

    // 6. Build .pgtext ASLR-safe entry stub.
    let pgtext_rva = align_up_u32(pgdata_rva + pgdata_vsize, section_align)?;
    let pgtext_raw_off = pgdata_raw_off + pgdata_raw_size;
    let mut pgtext_bytes = encode_pgtext_entry_stub(pgtext_rva, boot_iat_rva, info.entry_rva)?;
    let pgtext_vsize = pgtext_bytes.len() as u32;
    let pgtext_raw_size = align_up_u32(pgtext_vsize, file_align)?;
    pgtext_bytes.resize(pgtext_raw_size as usize, 0xCC); // int3 pad

    let new_size_of_image = align_up_u32(pgtext_rva + pgtext_vsize, section_align)?;

    // 7. Assemble final output buffer without modifying `original`.
    let total_file_len = (pgtext_raw_off + pgtext_raw_size) as usize;
    let mut out = Vec::with_capacity(total_file_len);
    out.extend_from_slice(original);
    out.resize(pgdata_raw_off as usize, 0);
    out.extend_from_slice(&pg.buf);
    out.extend_from_slice(&pgtext_bytes);
    debug_assert_eq!(out.len(), total_file_len);

    // Patch COFF + Optional Header fields.
    let new_num_sections = num_sections + 2;
    out[coff_off + COFF_NUMBER_OF_SECTIONS..coff_off + COFF_NUMBER_OF_SECTIONS + 2]
        .copy_from_slice(&new_num_sections.to_le_bytes());
    out[opt_off + layout::OPT_ADDRESS_OF_ENTRY_POINT
        ..opt_off + layout::OPT_ADDRESS_OF_ENTRY_POINT + 4]
        .copy_from_slice(&pgtext_rva.to_le_bytes());
    out[opt_off + OPT_SIZE_OF_IMAGE..opt_off + OPT_SIZE_OF_IMAGE + 4]
        .copy_from_slice(&new_size_of_image.to_le_bytes());
    out[opt_off + layout::OPT_CHECKSUM..opt_off + layout::OPT_CHECKSUM + 4]
        .copy_from_slice(&0u32.to_le_bytes());
    let clean_dll_chars = info.dll_characteristics & !dll_flags::FORCE_INTEGRITY;
    out[opt_off + layout::OPT_DLL_CHARACTERISTICS..opt_off + layout::OPT_DLL_CHARACTERISTICS + 2]
        .copy_from_slice(&clean_dll_chars.to_le_bytes());

    // Update EXPORT, IMPORT, BOUND_IMPORT, and BASERELOC data directories.
    out[export_dir_off..export_dir_off + 4].copy_from_slice(&new_export_dir_rva.to_le_bytes());
    out[export_dir_off + 4..export_dir_off + 8].copy_from_slice(&new_export_dir_size.to_le_bytes());

    out[import_dir_off..import_dir_off + 4].copy_from_slice(&new_import_dir_rva.to_le_bytes());
    out[import_dir_off + 4..import_dir_off + 8].copy_from_slice(&new_import_dir_size.to_le_bytes());

    if let Some(bound_off) = layout::data_directory_offset(&out, dir::BOUND_IMPORT) {
        out[bound_off..bound_off + layout::DATA_DIRECTORY_SIZE].fill(0);
    }

    // Append 12-byte IMAGE_REL_BASED_DIR64 relocation block into .reloc tail slack.
    let reloc_entry: u16 = (RELOC_TAG_DIR64 << 12) | reloc_page_off;
    out[reloc_append_file_off..reloc_append_file_off + 4]
        .copy_from_slice(&reloc_page_rva.to_le_bytes());
    out[reloc_append_file_off + 4..reloc_append_file_off + 8]
        .copy_from_slice(&RELOC_BLOCK_SIZE_ONE_DIR64.to_le_bytes());
    out[reloc_append_file_off + 8..reloc_append_file_off + 10]
        .copy_from_slice(&reloc_entry.to_le_bytes());
    out[reloc_append_file_off + 10..reloc_append_file_off + 12]
        .copy_from_slice(&0u16.to_le_bytes()); // IMAGE_REL_BASED_ABSOLUTE pad

    let new_reloc_dir_size = reloc_dir_size + RELOC_BLOCK_SIZE_ONE_DIR64;
    out[reloc_dir_off + 4..reloc_dir_off + 8].copy_from_slice(&new_reloc_dir_size.to_le_bytes());

    // Extend .reloc section VirtualSize if needed to cover the appended 12-byte block.
    if reloc_new_end_rel > reloc_sec.virtual_size {
        let reloc_sec_hdr_off = sec_table_off + reloc_sec_idx * SECTION_HEADER_BYTES;
        out[reloc_sec_hdr_off + 8..reloc_sec_hdr_off + 12]
            .copy_from_slice(&reloc_new_end_rel.to_le_bytes());
    }

    // Write appended .pgdata and .pgtext section headers into header slack.
    write_section_header(
        &mut out[existing_sec_end..existing_sec_end + SECTION_HEADER_BYTES],
        b".pgdata\0",
        pgdata_vsize,
        pgdata_rva,
        pgdata_raw_size,
        pgdata_raw_off,
        SEC_PGDATA_FLAGS,
    );
    write_section_header(
        &mut out[existing_sec_end + SECTION_HEADER_BYTES..new_sec_end],
        b".pgtext\0",
        pgtext_vsize,
        pgtext_rva,
        pgtext_raw_size,
        pgtext_raw_off,
        SEC_PGTEXT_FLAGS,
    );

    // Self-verify the emitted PE parses cleanly through `pegasus_pe::ImageInfo`.
    let _reparsed = ImageInfo::parse(&out)?;

    Ok(BuiltNativePe {
        bytes: out,
        source_sha256,
        source_blake3,
        orig_entry_rva: info.entry_rva,
        pgdata_rva,
        pgtext_rva,
        boot_iat_rva,
        sdk_version_rva,
        sdk_path_ptr_rva,
        sdk_path_str_rva,
        reloc_appended_rva: reloc_dir_rva + reloc_dir_size,
        xbox_redirect_count,
        deferred_companion_count,
        win32_native_count,
    })
}
