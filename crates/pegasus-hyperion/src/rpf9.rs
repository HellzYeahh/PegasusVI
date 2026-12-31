//! Clean-room read-only offline RPF9 archive reader, BLAKE3-verified retail PE
//! runtime key extractor, and BVH4 header-facts extractor.
//!
//! # Zero-Key-in-Repo Law
//! ZERO RPF9 encryption keys, IVs, S-boxes, or TFIT2 white-box tables exist in
//! this source tree or its tests. When opening an encrypted retail `.rpf` archive,
//! [`RetailPeKeyStore::load_from_retail_exe`] opens the user's own
//! `game_scarlett_master.exe` strictly read-only, verifies its exact cryptographic
//! BLAKE3-256 digest (failing closed on any mismatch or missing file), and parses
//! the PE section table to extract TFIT2 tables strictly in memory at runtime.
//!
//! Synthetic unencrypted (`encryption_mode == 0`) RPF9 fixtures are supported with
//! `keys = None` for deterministic unit tests without needing retail game assets.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use walkdir::WalkDir;

use crate::error::{HyperionError, Result};
use crate::format::{decompress_zlib_exact, decompress_zlib_prefix, decompress_zlib_stream_one};

/// 4-byte little-endian magic (`b"9FPR"`) at offset `0x00` of every RPF9 archive header.
pub const RPF9_MAGIC: u32 = 0x5250_4639;

/// Exact RPF9 fixed file header byte size (`64` bytes).
pub const RPF9_HEADER_SIZE: usize = 0x40;

/// Expected retail `game_scarlett_master.exe` filename inside `game_dir`.
pub const RETAIL_EXE_FILENAME: &str = "game_scarlett_master.exe";

/// Expected cryptographic BLAKE3-256 digest of the retail `1.0.2.1` `game_scarlett_master.exe`.
///
/// This is a one-way integrity hash (never a decryption key) used strictly to
/// gate runtime table extraction against the verified retail PE layout.
pub const RETAIL_EXE_BLAKE3_HEX: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Retail PE image base (`0x140000000`) used to convert key directory VAs to RVAs.
const RETAIL_IMAGE_BASE: u64 = 0x0001_4000_0000;

/// Runtime `.rdata` RVAs inside BLAKE3-verified retail `game_scarlett_master.exe`.
const RVA_TFIT2_INIT_BOX: u32 = 0x0603_6F30;
const RVA_TFIT2_TBOX: u32 = 0x0603_7F30;
const RVA_STAGE1_IV_SLOT1: u32 = 0x062F_D460;
const RVA_STAGE1_IV_SLOT4: u32 = 0x062F_D470;
const RVA_KEY_DIRECTORY: u32 = 0x066E_5900;
const KEY_DIRECTORY_SLOTS: usize = 24;
const TFIT2_KEY_BLOB_SIZE: usize = 0x10F4;
const TFIT2_KEY_MAGIC: u32 = 0x4E3B_9B8E;

/// Column hashes inside RPF9 SoA columnar TOCs (verified directly from retail `.rpf` archives).
pub const COL_FILE_ENTRY: u64 = 0x33F7_0DFA_F2C5_0989;
pub const COL_RESOURCE_ENTRY: u64 = 0xBA18_0AFB_232D_1B4B;
pub const COL_ENTRY_HASH: u64 = 0xB6F5_BDB2_C66D_A2E9;
pub const COL_AUX_META: u64 = 0xE0C1_2D7A_5D48_84C5;
pub const COL_ENTRY_CIPHER: u64 = 0x2860_30A3_58A7_89FB;

/// Resource versions identifying console-prebuilt Xbox BVH4 chunks inside RPF9 archives.
const BVH_RESOURCE_CPU_HEADER_BYTES: u32 = 0xD0;
const BVH_GPU_HEADER_PREFIX_BYTES: usize = 0x140;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + (align - 1)) & !(align - 1)
}

#[derive(Debug, Clone, Copy)]
struct PeSection {
    virtual_address: u32,
    raw_offset: u32,
    raw_size: u32,
}

#[derive(Debug, Clone)]
struct Tfit2DecryptKey {
    round_keys: [u32; 60],
    end_box: Box<[[u8; 256]; 16]>,
}

/// Runtime-only TFIT2 decryption tables and key schedule loaded strictly from a
/// BLAKE3-verified retail `game_scarlett_master.exe` (zero keys stored in code).
#[derive(Debug, Clone)]
pub struct RetailPeKeyStore {
    init_box: Box<[[u8; 256]; 16]>,
    tbox: Box<[[u32; 256]; 16]>,
    iv_slot1: [u8; 16],
    iv_slot4: [u8; 16],
    decrypt_keys: HashMap<u32, Tfit2DecryptKey>,
    verified_blake3: [u8; 32],
}

impl RetailPeKeyStore {
    /// Opens `exe_path` strictly read-only, verifies its exact BLAKE3-256 digest
    /// against [`RETAIL_EXE_BLAKE3_HEX`], parses the PE64 section table, and loads
    /// TFIT2 TOC decryption tables strictly in memory.
    ///
    /// Fails closed with [`HyperionError::InvalidRetailPe`] if the file is missing,
    /// truncated, malformed, or does not match the retail BLAKE3 digest.
    pub fn load_from_retail_exe(exe_path: &Path) -> Result<Self> {
        let expected_digest = decode_hex_32(RETAIL_EXE_BLAKE3_HEX).expect("valid 64-hex digest");
        let mut file = File::open(exe_path).map_err(|err| HyperionError::InvalidRetailPe {
            path: exe_path.to_path_buf(),
            reason: format!("cannot open retail executable read-only: {err}"),
        })?;

        // 1. Stream full file through BLAKE3 in 1 MiB chunks (zero large allocations).
        let mut hasher = blake3::Hasher::new();
        let mut io_buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut io_buf).map_err(|source| HyperionError::Io {
                path: exe_path.to_path_buf(),
                source,
            })?;
            if n == 0 {
                break;
            }
            hasher.update(&io_buf[..n]);
        }
        let actual_digest = *hasher.finalize().as_bytes();
        if actual_digest != expected_digest {
            return Err(HyperionError::InvalidRetailPe {
                path: exe_path.to_path_buf(),
                reason: "retail executable BLAKE3 digest mismatch (fail-closed gate)".into(),
            });
        }

        // 2. Parse PE64 section headers to map RVAs -> file offsets safely.
        let sections = parse_pe_sections(&mut file, exe_path)?;

        let read_rva = |file: &mut File, rva: u32, len: usize| -> Result<Vec<u8>> {
            let raw_off = rva_to_file_offset(&sections, rva, len).ok_or_else(|| {
                HyperionError::InvalidRetailPe {
                    path: exe_path.to_path_buf(),
                    reason: format!("PE RVA {rva:#010x} (+{len:#x}) outside valid section bounds"),
                }
            })?;
            file.seek(SeekFrom::Start(raw_off))
                .map_err(|source| HyperionError::Io {
                    path: exe_path.to_path_buf(),
                    source,
                })?;
            let mut buf = vec![0u8; len];
            file.read_exact(&mut buf)
                .map_err(|source| HyperionError::Io {
                    path: exe_path.to_path_buf(),
                    source,
                })?;
            Ok(buf)
        };

        // 3. Extract static TFIT2 init_box (4 KiB), tbox (16 KiB), and Stage-1 IVs.
        let init_raw = read_rva(&mut file, RVA_TFIT2_INIT_BOX, 16 * 256)?;
        let mut init_box = Box::new([[0u8; 256]; 16]);
        for (i, table) in init_box.iter_mut().enumerate() {
            table.copy_from_slice(&init_raw[i * 256..(i + 1) * 256]);
        }

        let tbox_raw = read_rva(&mut file, RVA_TFIT2_TBOX, 16 * 256 * 4)?;
        let mut tbox = Box::new([[0u32; 256]; 16]);
        for (i, table) in tbox.iter_mut().enumerate() {
            let base = i * 1024;
            for (j, word) in table.iter_mut().enumerate() {
                let off = base + j * 4;
                *word = u32::from_le_bytes([
                    tbox_raw[off],
                    tbox_raw[off + 1],
                    tbox_raw[off + 2],
                    tbox_raw[off + 3],
                ]);
            }
        }

        let iv1_raw = read_rva(&mut file, RVA_STAGE1_IV_SLOT1, 16)?;
        let iv4_raw = read_rva(&mut file, RVA_STAGE1_IV_SLOT4, 16)?;
        let mut iv_slot1 = [0u8; 16];
        let mut iv_slot4 = [0u8; 16];
        iv_slot1.copy_from_slice(&iv1_raw);
        iv_slot4.copy_from_slice(&iv4_raw);

        // 4. Parse 24-entry key directory and load all TFIT2 decrypt key blobs (`sub == 2`).
        let kdir_raw = read_rva(&mut file, RVA_KEY_DIRECTORY, KEY_DIRECTORY_SLOTS * 24)?;
        let mut decrypt_keys = HashMap::with_capacity(KEY_DIRECTORY_SLOTS);
        for slot in 0..KEY_DIRECTORY_SLOTS {
            let off = slot * 24;
            let tag = u64::from_le_bytes(kdir_raw[off..off + 8].try_into().expect("8 B"));
            let va = u64::from_le_bytes(kdir_raw[off + 8..off + 16].try_into().expect("8 B"));
            let size = u64::from_le_bytes(kdir_raw[off + 16..off + 24].try_into().expect("8 B"));
            if tag == 0 && va == 0 {
                continue;
            }
            let key_id = (tag >> 32) as u32;
            let sub = ((tag >> 24) & 0xFF) as u8;
            if sub != 2 || size as usize != TFIT2_KEY_BLOB_SIZE {
                continue;
            }
            let Some(rva_u64) = va.checked_sub(RETAIL_IMAGE_BASE) else {
                continue;
            };
            let Ok(rva) = u32::try_from(rva_u64) else {
                continue;
            };
            let blob = read_rva(&mut file, rva, TFIT2_KEY_BLOB_SIZE)?;
            let magic = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
            if magic != TFIT2_KEY_MAGIC {
                // Skip non-TFIT2 slots in the shared key directory cleanly.
                continue;
            }
            let mut round_keys = [0u32; 60];
            for (k, rk) in round_keys.iter_mut().enumerate() {
                let p = 4 + k * 4;
                *rk = u32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]]);
            }
            let mut end_box = Box::new([[0u8; 256]; 16]);
            for (t, table) in end_box.iter_mut().enumerate() {
                let p = 244 + t * 256;
                table.copy_from_slice(&blob[p..p + 256]);
            }
            decrypt_keys.insert(
                key_id,
                Tfit2DecryptKey {
                    round_keys,
                    end_box,
                },
            );
        }

        if decrypt_keys.is_empty() {
            return Err(HyperionError::InvalidRetailPe {
                path: exe_path.to_path_buf(),
                reason: "no TFIT2 decrypt keys found in verified retail executable".into(),
            });
        }

        Ok(Self {
            init_box,
            tbox,
            iv_slot1,
            iv_slot4,
            decrypt_keys,
            verified_blake3: actual_digest,
        })
    }

    /// Returns the number of TFIT2 decrypt key schedules loaded from the verified PE.
    #[must_use]
    pub fn key_count(&self) -> usize {
        self.decrypt_keys.len()
    }

    /// Returns the verified BLAKE3-256 digest of the retail executable.
    #[must_use]
    pub const fn verified_blake3(&self) -> [u8; 32] {
        self.verified_blake3
    }

    /// Decrypts a single 16-byte block under `key` using 14-round TFIT2 white-box AES-256.
    #[inline]
    fn decrypt_block(&self, key: &Tfit2DecryptKey, block: &[u8; 16]) -> [u8; 16] {
        let init = &self.init_box;
        let tb = &self.tbox;
        let rk = &key.round_keys;
        let eb = &key.end_box;

        let mut w0 = ((u32::from(init[0][usize::from(block[0])]) << 24)
            | (u32::from(init[1][usize::from(block[1])]) << 16)
            | (u32::from(init[2][usize::from(block[2])]) << 8)
            | u32::from(init[3][usize::from(block[3])]))
            ^ rk[0];
        let mut w1 = ((u32::from(init[4][usize::from(block[4])]) << 24)
            | (u32::from(init[5][usize::from(block[5])]) << 16)
            | (u32::from(init[6][usize::from(block[6])]) << 8)
            | u32::from(init[7][usize::from(block[7])]))
            ^ rk[1];
        let mut w2 = ((u32::from(init[8][usize::from(block[8])]) << 24)
            | (u32::from(init[9][usize::from(block[9])]) << 16)
            | (u32::from(init[10][usize::from(block[10])]) << 8)
            | u32::from(init[11][usize::from(block[11])]))
            ^ rk[2];
        let mut w3 = ((u32::from(init[12][usize::from(block[12])]) << 24)
            | (u32::from(init[13][usize::from(block[13])]) << 16)
            | (u32::from(init[14][usize::from(block[14])]) << 8)
            | u32::from(init[15][usize::from(block[15])]))
            ^ rk[3];

        for r in 0..13 {
            let base = 4 * (r + 1);
            let nw0 = tb[0][(w0 >> 24) as usize & 0xFF]
                ^ tb[13][(w3 >> 16) as usize & 0xFF]
                ^ tb[10][(w2 >> 8) as usize & 0xFF]
                ^ tb[7][w1 as usize & 0xFF]
                ^ rk[base];
            let nw1 = tb[4][(w1 >> 24) as usize & 0xFF]
                ^ tb[1][(w0 >> 16) as usize & 0xFF]
                ^ tb[14][(w3 >> 8) as usize & 0xFF]
                ^ tb[11][w2 as usize & 0xFF]
                ^ rk[base + 1];
            let nw2 = tb[8][(w2 >> 24) as usize & 0xFF]
                ^ tb[5][(w1 >> 16) as usize & 0xFF]
                ^ tb[2][(w0 >> 8) as usize & 0xFF]
                ^ tb[15][w3 as usize & 0xFF]
                ^ rk[base + 2];
            let nw3 = tb[12][(w3 >> 24) as usize & 0xFF]
                ^ tb[9][(w2 >> 16) as usize & 0xFF]
                ^ tb[6][(w1 >> 8) as usize & 0xFF]
                ^ tb[3][w0 as usize & 0xFF]
                ^ rk[base + 3];
            w0 = nw0;
            w1 = nw1;
            w2 = nw2;
            w3 = nw3;
        }

        [
            eb[0][(w0 >> 24) as usize & 0xFF],
            eb[1][(w3 >> 16) as usize & 0xFF],
            eb[2][(w2 >> 8) as usize & 0xFF],
            eb[3][w1 as usize & 0xFF],
            eb[4][(w1 >> 24) as usize & 0xFF],
            eb[5][(w0 >> 16) as usize & 0xFF],
            eb[6][(w3 >> 8) as usize & 0xFF],
            eb[7][w2 as usize & 0xFF],
            eb[8][(w2 >> 24) as usize & 0xFF],
            eb[9][(w1 >> 16) as usize & 0xFF],
            eb[10][(w0 >> 8) as usize & 0xFF],
            eb[11][w3 as usize & 0xFF],
            eb[12][(w3 >> 24) as usize & 0xFF],
            eb[13][(w2 >> 16) as usize & 0xFF],
            eb[14][(w1 >> 8) as usize & 0xFF],
            eb[15][w0 as usize & 0xFF],
        ]
    }

    /// Decrypts `data` in-place using TFIT2-CBC under `(key_id, iv)`, returning the
    /// final ciphertext block (`next_iv`) for chained multi-span TOC decryption.
    pub fn decrypt_cbc_in_place(
        &self,
        key_id: u32,
        iv: &[u8; 16],
        data: &mut [u8],
        context_path: &Path,
    ) -> Result<[u8; 16]> {
        let key = self
            .decrypt_keys
            .get(&key_id)
            .ok_or_else(|| HyperionError::InvalidRpf9 {
                path: context_path.to_path_buf(),
                reason: format!("missing TFIT2 decrypt key {key_id:#010x}"),
            })?;
        let mut prev = *iv;
        for chunk in data.chunks_exact_mut(16) {
            let mut cipher = [0u8; 16];
            cipher.copy_from_slice(chunk);
            let dec = self.decrypt_block(key, &cipher);
            for (dst, (d, p)) in chunk.iter_mut().zip(dec.iter().zip(prev.iter())) {
                *dst = d ^ p;
            }
            prev = cipher;
        }
        Ok(prev)
    }
}

fn decode_hex_32(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let hex_val = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_val(bytes[i * 2])?;
        let lo = hex_val(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn parse_pe_sections(file: &mut File, path: &Path) -> Result<Vec<PeSection>> {
    file.seek(SeekFrom::Start(0))
        .map_err(|source| HyperionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut dos = [0u8; 0x40];
    file.read_exact(&mut dos)
        .map_err(|err| HyperionError::InvalidRetailPe {
            path: path.to_path_buf(),
            reason: format!("truncated DOS header: {err}"),
        })?;
    if &dos[0..2] != b"MZ" {
        return Err(HyperionError::InvalidRetailPe {
            path: path.to_path_buf(),
            reason: "missing PE MZ signature".into(),
        });
    }
    let pe_off = u32::from_le_bytes([dos[0x3C], dos[0x3D], dos[0x3E], dos[0x3F]]);
    file.seek(SeekFrom::Start(u64::from(pe_off)))
        .map_err(|source| HyperionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut pe_hdr = [0u8; 24];
    file.read_exact(&mut pe_hdr)
        .map_err(|err| HyperionError::InvalidRetailPe {
            path: path.to_path_buf(),
            reason: format!("truncated PE COFF header: {err}"),
        })?;
    if &pe_hdr[0..4] != b"PE\0\0" {
        return Err(HyperionError::InvalidRetailPe {
            path: path.to_path_buf(),
            reason: "missing PE\\0\\0 signature".into(),
        });
    }
    let num_sections = usize::from(u16::from_le_bytes([pe_hdr[6], pe_hdr[7]]));
    let opt_hdr_size = u64::from(u16::from_le_bytes([pe_hdr[20], pe_hdr[21]]));
    if num_sections == 0 || num_sections > 128 {
        return Err(HyperionError::InvalidRetailPe {
            path: path.to_path_buf(),
            reason: format!("implausible PE section count {num_sections}"),
        });
    }

    let sec_table_off = u64::from(pe_off) + 24 + opt_hdr_size;
    file.seek(SeekFrom::Start(sec_table_off))
        .map_err(|source| HyperionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut sec_bytes = vec![0u8; num_sections * 40];
    file.read_exact(&mut sec_bytes)
        .map_err(|err| HyperionError::InvalidRetailPe {
            path: path.to_path_buf(),
            reason: format!("truncated PE section headers: {err}"),
        })?;

    let mut sections = Vec::with_capacity(num_sections);
    for chunk in sec_bytes.chunks_exact(40) {
        let virtual_address = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let raw_size = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
        let raw_offset = u32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
        sections.push(PeSection {
            virtual_address,
            raw_offset,
            raw_size,
        });
    }
    Ok(sections)
}

fn rva_to_file_offset(sections: &[PeSection], rva: u32, len: usize) -> Option<u64> {
    let len_u64 = u64::try_from(len).ok()?;
    let rva_u64 = u64::from(rva);
    for sec in sections {
        let sec_start = u64::from(sec.virtual_address);
        let sec_end = sec_start.checked_add(u64::from(sec.raw_size))?;
        let req_end = rva_u64.checked_add(len_u64)?;
        if rva_u64 >= sec_start && req_end <= sec_end {
            return u64::from(sec.raw_offset).checked_add(rva_u64 - sec_start);
        }
    }
    None
}

/// Parsed 64-byte RPF9 archive header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rpf9Header {
    pub magic: u32,
    pub total_header_size: u32,
    pub toc_end_offset: u32,
    pub ext_count: u16,
    pub ext_data_size: u32,
    pub col_count: u16,
    pub pool1_col_count: u16,
    pub item_count: u32,
    pub elem_size: u8,
    pub align_flags: u8,
    pub encryption_mode: u8,
    pub ext_tail: u32,
}

impl Rpf9Header {
    /// Parses a 64-byte little-endian RPF9 header buffer.
    pub fn from_bytes(raw: &[u8; RPF9_HEADER_SIZE], path: &Path) -> Result<Self> {
        let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if magic != RPF9_MAGIC {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: format!("invalid RPF9 magic {magic:#010x} (expected {RPF9_MAGIC:#010x})"),
            });
        }
        let total_header_size = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let toc_end_offset = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let ext_count = u16::from_le_bytes([raw[0x1A], raw[0x1B]]);
        let ext_data_size = u32::from_le_bytes([raw[0x1C], raw[0x1D], raw[0x1E], raw[0x1F]]);
        let col_count = u16::from_le_bytes([raw[0x20], raw[0x21]]);
        let pool1_col_count = u16::from_le_bytes([raw[0x22], raw[0x23]]);
        let item_count = u32::from_le_bytes([raw[0x24], raw[0x25], raw[0x26], raw[0x27]]);
        let elem_size = raw[0x2C];
        let align_flags = raw[0x2D];
        let encryption_mode = raw[0x2E];
        let ext_tail = u32::from_le_bytes([raw[0x30], raw[0x31], raw[0x32], raw[0x33]]);

        if (total_header_size as usize) < RPF9_HEADER_SIZE
            || toc_end_offset > total_header_size
            || pool1_col_count > col_count
            || !matches!(elem_size, 1 | 2 | 4)
        {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 header sizes or column layout out of bounds".into(),
            });
        }
        Ok(Self {
            magic,
            total_header_size,
            toc_end_offset,
            ext_count,
            ext_data_size,
            col_count,
            pool1_col_count,
            item_count,
            elem_size,
            align_flags,
            encryption_mode,
            ext_tail,
        })
    }
}

/// Column descriptor parsed from an RPF9 SoA TOC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rpf9Column {
    hash: u64,
    row_count: u32,
    data_offset: u32,
    elem_size: u16,
    pool_flags: u16,
    /// Dense column index within its pool (`0..pool0_cols` or `0..pool1_cols`) for SoA indirection.
    pool_col_idx: usize,
}

#[inline]
fn read_soa_index(
    buf: &[u8],
    idx_base: usize,
    item: usize,
    pool_cols: usize,
    col_in_pool: usize,
    elem_sz: usize,
) -> Option<usize> {
    let slot = item.checked_mul(pool_cols)?.checked_add(col_in_pool)?;
    let off = idx_base.checked_add(slot.checked_mul(elem_sz)?)?;
    match elem_sz {
        1 => {
            let v = *buf.get(off)?;
            (v != u8::MAX).then_some(usize::from(v))
        }
        2 => {
            let s = buf.get(off..off + 2)?;
            let v = u16::from_le_bytes([s[0], s[1]]);
            (v != u16::MAX).then_some(usize::from(v))
        }
        4 => {
            let s = buf.get(off..off + 4)?;
            let v = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            (v != u32::MAX).then_some(v as usize)
        }
        _ => None,
    }
}

#[inline]
fn write_soa_index(
    buf: &mut [u8],
    idx_base: usize,
    item: usize,
    pool_cols: usize,
    col_in_pool: usize,
    elem_sz: usize,
    row: Option<usize>,
) {
    let off = idx_base + (item * pool_cols + col_in_pool) * elem_sz;
    match elem_sz {
        1 => buf[off] = row.map_or(u8::MAX, |r| r as u8),
        2 => {
            let v = row.map_or(u16::MAX, |r| r as u16);
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
        4 => {
            let v = row.map_or(u32::MAX, |r| r as u32);
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        _ => unreachable!("validated elem_sz in {{1,2,4}}"),
    }
}

/// Compact 3-word console BVH4 header facts extracted offline so gigabytes of
/// unusable console BVH bytes can be skipped cleanly (`packed-bvh-facts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BvhHeaderFacts {
    /// Entry hash from RPF9 `COL_ENTRY_HASH` (or deterministic fallback hash).
    pub entry_hash: u64,
    /// RAGE resource version (`0x0F` / `0x11` for Xbox BVH4 chunks).
    pub resource_version: u32,
    /// Byte length of the skipped console BVH GPU buffer (`gpu_size`).
    pub skipped_bvh_bytes: u32,
    /// Essential 3 header words `[hdr0_flags, hdr3_leaves, hdr13_arrays]` extracted from
    /// the Xbox BVH4 GPU header at `+0x100`, `+0x10C`, `+0x134` (matching `rt/build.rs`).
    pub header_words: [u32; 3],
}

/// Classification of one enumerated RPF9 archive entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rpf9EntryKind {
    /// Nested RPF9 archive embedded inside this parent archive.
    NestedArchive,
    /// Plain binary file entry (XML/script/data).
    BinaryFile,
    /// Paged resource carrying Class-A CPU chunk(s) only (`gpu_size == 0`).
    CpuResource,
    /// Paged resource carrying Class-A CPU chunk(s) and Class-B GPU geometry chunk(s).
    GeometryResource,
    /// Paged console BVH4 resource (tiny CPU header + multi-KB/MB console BVH GPU chunk).
    BvhResource,
}

/// One enumerated entry from an RPF9 archive TOC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rpf9Entry {
    /// Entry hash from RPF9 `COL_ENTRY_HASH` (or row index when absent).
    pub entry_hash: u64,
    /// Entry classification (`NestedArchive`, `CpuResource`, `GeometryResource`, `BvhResource`, `BinaryFile`).
    pub kind: Rpf9EntryKind,
    /// Absolute byte offset within the physical `.rpf` file on disk.
    pub file_offset: u64,
    /// Stored byte length in the physical `.rpf` file on disk.
    pub stored_size: u64,
    /// Expected uncompressed Class-A CPU payload size (`0` for non-resources).
    pub cpu_size: u32,
    /// Expected uncompressed Class-B GPU payload size (`0` for CPU-only / non-resources).
    pub gpu_size: u32,
    /// RAGE resource version (`0` for plain binary / nested archive entries).
    pub resource_version: u32,
    /// Raw uncompressed file size for `BinaryFile` entries.
    pub raw_file_size: u64,
}

/// Decoded Class-A CPU + Class-B GPU chunks (or compact BVH header facts) for one resource entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodedRpf9Resource {
    /// Class-A CPU payload + optional Class-B GPU geometry payload.
    Standard {
        entry_hash: u64,
        resource_version: u32,
        cpu_chunks: Vec<Vec<u8>>,
        gpu_chunks: Vec<Vec<u8>>,
    },
    /// Console BVH4 resource reduced to its Class-A CPU header + 3-word BVH header facts.
    Bvh {
        entry_hash: u64,
        cpu_header: Vec<u8>,
        facts: BvhHeaderFacts,
    },
}

/// Read-only handle to a parsed RPF9 archive (top-level or nested inside a parent `.rpf`).
#[derive(Debug, Clone)]
pub struct Rpf9Archive {
    path: PathBuf,
    base_offset: u64,
    header: Rpf9Header,
    entries: Vec<Rpf9Entry>,
    is_bvh_archive: bool,
}

impl Rpf9Archive {
    /// Opens a top-level `.rpf` file strictly read-only and parses its TOC.
    pub fn open(path: impl AsRef<Path>, keys: Option<&RetailPeKeyStore>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|source| HyperionError::Io {
            path: path.clone(),
            source,
        })?;
        let file_len = file
            .metadata()
            .map_err(|source| HyperionError::Io {
                path: path.clone(),
                source,
            })?
            .len();
        let is_bvh = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().contains("bvh"));
        Self::open_at(&mut file, &path, 0, file_len, is_bvh, keys)
    }

    /// Parses an RPF9 archive starting at `base_offset` within an already-open read-only file.
    pub fn open_at(
        file: &mut File,
        path: &Path,
        base_offset: u64,
        container_limit: u64,
        parent_is_bvh: bool,
        keys: Option<&RetailPeKeyStore>,
    ) -> Result<Self> {
        let end_of_hdr = base_offset
            .checked_add(RPF9_HEADER_SIZE as u64)
            .ok_or_else(|| HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 base_offset overflow".into(),
            })?;
        if end_of_hdr > container_limit {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "truncated RPF9 header".into(),
            });
        }
        file.seek(SeekFrom::Start(base_offset))
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut hdr_raw = [0u8; RPF9_HEADER_SIZE];
        file.read_exact(&mut hdr_raw)
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let header = Rpf9Header::from_bytes(&hdr_raw, path)?;

        let total_sz = header.total_header_size as usize;
        let hdr_end =
            base_offset
                .checked_add(total_sz as u64)
                .ok_or_else(|| HyperionError::InvalidRpf9 {
                    path: path.to_path_buf(),
                    reason: "RPF9 total_header_size overflow".into(),
                })?;
        if hdr_end > container_limit {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 TOC extends past container end".into(),
            });
        }

        let mut buf = vec![0u8; total_sz];
        file.seek(SeekFrom::Start(base_offset))
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        file.read_exact(&mut buf)
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;

        let ext_tbl_off = RPF9_HEADER_SIZE;
        let ext_tbl_len = align_up(usize::from(header.ext_count) * 8, 16);
        let ext_data_off = ext_tbl_off + ext_tbl_len;
        let ext_data_sz = header.ext_data_size as usize;
        let ext_data_aligned = align_up(ext_data_sz, 16);
        let toc_end = header.toc_end_offset as usize;

        if ext_data_off + ext_data_aligned > toc_end || (header.ext_tail as usize) > ext_data_sz {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 extension table bounds exceed TOC".into(),
            });
        }

        // Two-stage TFIT2-CBC TOC decryption when archive is encrypted (`encryption_mode != 0`).
        if header.encryption_mode != 0 {
            let ks = keys.ok_or_else(|| HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "encrypted RPF9 archive requires BLAKE3-verified retail PE keys".into(),
            })?;
            let key_slot = header.encryption_mode >> 1;
            let (s1_key_id, s1_iv) = match key_slot {
                4 => (0x1000_0001u32, ks.iv_slot4),
                1 => (0x0000_0001u32, ks.iv_slot1),
                other => {
                    return Err(HyperionError::InvalidRpf9 {
                        path: path.to_path_buf(),
                        reason: format!("unsupported RPF9 stage-1 key slot {other}"),
                    });
                }
            };
            let span1_len = ext_data_sz - (header.ext_tail as usize);
            let next_iv = ks.decrypt_cbc_in_place(
                s1_key_id,
                &s1_iv,
                &mut buf[ext_tbl_off..ext_tbl_off + ext_tbl_len],
                path,
            )?;
            let _ = ks.decrypt_cbc_in_place(
                s1_key_id,
                &next_iv,
                &mut buf[ext_data_off..ext_data_off + span1_len],
                path,
            )?;

            // Locate Stage-2 CipherDesc (`etype == 1`) inside decrypted ext_table.
            let mut stage2: Option<(u32, [u8; 16])> = None;
            for i in 0..usize::from(header.ext_count) {
                let p = ext_tbl_off + i * 8;
                let etype = u16::from_le_bytes([buf[p], buf[p + 1]]);
                let eoff =
                    u32::from_le_bytes([buf[p + 4], buf[p + 5], buf[p + 6], buf[p + 7]]) as usize;
                if etype == 1 {
                    let cd_off = ext_data_off + eoff;
                    if cd_off + 22 > ext_data_off + ext_data_sz {
                        return Err(HyperionError::InvalidRpf9 {
                            path: path.to_path_buf(),
                            reason: "RPF9 CipherDesc out of ext_data bounds".into(),
                        });
                    }
                    let kid = u32::from_le_bytes([
                        buf[cd_off],
                        buf[cd_off + 1],
                        buf[cd_off + 2],
                        buf[cd_off + 3],
                    ]);
                    let mut civ = [0u8; 16];
                    civ.copy_from_slice(&buf[cd_off + 6..cd_off + 22]);
                    stage2 = Some((kid, civ));
                    break;
                }
            }
            let (s2_key_id, s2_iv) = stage2.ok_or_else(|| HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "missing Stage-2 CipherDesc extension (type 1)".into(),
            })?;

            let s2_start = ext_data_off + span1_len;
            let _ =
                ks.decrypt_cbc_in_place(s2_key_id, &s2_iv, &mut buf[s2_start..toc_end], path)?;
            let _ =
                ks.decrypt_cbc_in_place(s2_key_id, &s2_iv, &mut buf[toc_end..total_sz], path)?;
        }

        // Parse SoA column descriptors and exact pool0 / pool1 bases (`0x14087b060`).
        let col_off = ext_data_off + ext_data_aligned;
        let col_bytes = usize::from(header.col_count) * 24;
        if col_off + col_bytes > toc_end {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 column table exceeds TOC end".into(),
            });
        }

        let mut cols = HashMap::with_capacity(usize::from(header.col_count));
        let mut next_p0_idx = 0usize;
        let mut next_p1_idx = 0usize;
        for i in 0..usize::from(header.col_count) {
            let p = col_off + i * 24;
            let pool_flags = u16::from_le_bytes([buf[p + 18], buf[p + 19]]);
            let pool_col_idx = if (pool_flags & 1) != 0 {
                let idx = next_p1_idx;
                next_p1_idx += 1;
                idx
            } else {
                let idx = next_p0_idx;
                next_p0_idx += 1;
                idx
            };
            let col = Rpf9Column {
                hash: u64::from_le_bytes(buf[p..p + 8].try_into().expect("8 B")),
                row_count: u32::from_le_bytes(buf[p + 8..p + 12].try_into().expect("4 B")),
                data_offset: u32::from_le_bytes(buf[p + 12..p + 16].try_into().expect("4 B")),
                elem_size: u16::from_le_bytes([buf[p + 16], buf[p + 17]]),
                pool_flags,
                pool_col_idx,
            };
            cols.insert(col.hash, col);
        }

        let elem_sz = usize::from(header.elem_size);
        let pool0_cols = usize::from(header.col_count - header.pool1_col_count);
        let pool1_cols = usize::from(header.pool1_col_count);
        let item_cnt = header.item_count as usize;
        if next_p0_idx != pool0_cols || next_p1_idx != pool1_cols {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 pool column counts mismatch header".into(),
            });
        }

        let p0_idx_off = align_up(col_off + col_bytes, elem_sz);
        let p0_idx_len = pool0_cols
            .checked_mul(item_cnt)
            .and_then(|v| v.checked_mul(elem_sz))
            .ok_or_else(|| HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 pool0 index length overflow".into(),
            })?;
        let pool0_base = align_up(p0_idx_off + p0_idx_len, 8);
        if pool0_base > toc_end {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 pool0 SoA index matrix exceeds TOC end".into(),
            });
        }

        let p1_idx_off = align_up(toc_end, elem_sz);
        let p1_idx_len = pool1_cols
            .checked_mul(item_cnt)
            .and_then(|v| v.checked_mul(elem_sz))
            .ok_or_else(|| HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 pool1 index length overflow".into(),
            })?;
        let pool1_base = align_up(p1_idx_off + p1_idx_len, 8);
        if pool1_base > total_sz {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "RPF9 pool1 SoA index matrix exceeds header size".into(),
            });
        }

        let col_slice = |col: &Rpf9Column| -> Result<&[u8]> {
            let base = if (col.pool_flags & 1) != 0 {
                pool1_base
            } else {
                pool0_base
            };
            let limit = if (col.pool_flags & 1) != 0 {
                total_sz
            } else {
                toc_end
            };
            let start = base.checked_add(col.data_offset as usize).ok_or_else(|| {
                HyperionError::InvalidRpf9 {
                    path: path.to_path_buf(),
                    reason: "RPF9 column data offset overflow".into(),
                }
            })?;
            let byte_len = (col.row_count as usize)
                .checked_mul(usize::from(col.elem_size))
                .ok_or_else(|| HyperionError::InvalidRpf9 {
                    path: path.to_path_buf(),
                    reason: "RPF9 column byte length overflow".into(),
                })?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| HyperionError::InvalidRpf9 {
                    path: path.to_path_buf(),
                    reason: "RPF9 column end overflow".into(),
                })?;
            if end > limit {
                return Err(HyperionError::InvalidRpf9 {
                    path: path.to_path_buf(),
                    reason: format!("RPF9 column {:#018x} extends past TOC section", col.hash),
                });
            }
            Ok(&buf[start..end])
        };

        let col_row_for_item = |col: &Rpf9Column, item: usize| -> Option<usize> {
            let (idx_base, pool_cols) = if (col.pool_flags & 1) != 0 {
                (p1_idx_off, pool1_cols)
            } else {
                (p0_idx_off, pool0_cols)
            };
            let row = read_soa_index(&buf, idx_base, item, pool_cols, col.pool_col_idx, elem_sz)?;
            (row < col.row_count as usize).then_some(row)
        };

        let hash_col = cols.get(&COL_ENTRY_HASH).filter(|c| c.elem_size == 8);
        let hash_bytes: Option<&[u8]> = hash_col.map(col_slice).transpose()?;
        let res_col = cols.get(&COL_RESOURCE_ENTRY).filter(|c| c.elem_size == 20);
        let res_bytes: Option<&[u8]> = res_col.map(col_slice).transpose()?;
        let file_col = cols.get(&COL_FILE_ENTRY).filter(|c| c.elem_size == 24);
        let file_bytes: Option<&[u8]> = file_col.map(col_slice).transpose()?;

        let mut entries = Vec::with_capacity(item_cnt);

        // Walk items through the authoritative RPF9 row-major SoA indirection matrices
        // (`p0_idx` and `p1_idx`) so every item's resource/file row pairs with its exact `COL_ENTRY_HASH`.
        for item in 0..item_cnt {
            let entry_hash = if let (Some(hc), Some(hb)) = (hash_col, hash_bytes)
                && let Some(hrow) = col_row_for_item(hc, item)
                && (hrow + 1) * 8 <= hb.len()
            {
                u64::from_le_bytes(hb[hrow * 8..(hrow + 1) * 8].try_into().expect("8 B"))
            } else {
                item as u64
            };

            if let (Some(rc), Some(rb)) = (res_col, res_bytes)
                && let Some(row) = col_row_for_item(rc, item)
            {
                let chunk = &rb[row * 20..(row + 1) * 20];
                let u0 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let u1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                let stored_blocks = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                let off_blocks = u32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                let resource_version =
                    u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);

                let cpu_size = u0 & !0x0F;
                let gpu_size = u1 & !0x0F;
                let rel_offset = u64::from(off_blocks) << 4;
                let stored_size = u64::from(stored_blocks) << 4;
                let Some(abs_offset) = base_offset.checked_add(rel_offset) else {
                    continue;
                };
                if abs_offset.saturating_add(stored_size) > container_limit {
                    continue;
                }

                let is_bvh = gpu_size >= 0x400
                    && (parent_is_bvh
                        || (cpu_size == BVH_RESOURCE_CPU_HEADER_BYTES
                            && matches!(resource_version, 0x0F | 0x11)));
                let kind = if is_bvh {
                    Rpf9EntryKind::BvhResource
                } else if gpu_size > 0 {
                    Rpf9EntryKind::GeometryResource
                } else {
                    Rpf9EntryKind::CpuResource
                };

                entries.push(Rpf9Entry {
                    entry_hash,
                    kind,
                    file_offset: abs_offset,
                    stored_size,
                    cpu_size,
                    gpu_size,
                    resource_version,
                    raw_file_size: u64::from(cpu_size) + u64::from(gpu_size),
                });
                continue;
            }

            if let (Some(fc), Some(fb)) = (file_col, file_bytes)
                && let Some(row) = col_row_for_item(fc, item)
            {
                let chunk = &fb[row * 24..(row + 1) * 24];
                let q0 = u64::from_le_bytes(chunk[0..8].try_into().expect("8 B"));
                let q1 = u64::from_le_bytes(chunk[8..16].try_into().expect("8 B"));
                let q2 = u64::from_le_bytes(chunk[16..24].try_into().expect("8 B"));

                let rel_offset = (q0 & 0xFFFF_FFFF) << 4;
                let stored_size = q1 << 4;
                let Some(abs_offset) = base_offset.checked_add(rel_offset) else {
                    continue;
                };
                if stored_size == 0 || abs_offset.saturating_add(stored_size) > container_limit {
                    continue;
                }

                // Peek 4 magic bytes strictly read-only to classify nested RPF9 archives.
                let mut magic_peek = [0u8; 4];
                let is_nested = stored_size >= RPF9_HEADER_SIZE as u64
                    && file.seek(SeekFrom::Start(abs_offset)).is_ok()
                    && file.read_exact(&mut magic_peek).is_ok()
                    && u32::from_le_bytes(magic_peek) == RPF9_MAGIC;

                entries.push(Rpf9Entry {
                    entry_hash,
                    kind: if is_nested {
                        Rpf9EntryKind::NestedArchive
                    } else {
                        Rpf9EntryKind::BinaryFile
                    },
                    file_offset: abs_offset,
                    stored_size,
                    cpu_size: 0,
                    gpu_size: 0,
                    resource_version: 0,
                    raw_file_size: q2,
                });
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            base_offset,
            header,
            entries,
            is_bvh_archive: parent_is_bvh,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub const fn base_offset(&self) -> u64 {
        self.base_offset
    }

    #[must_use]
    pub const fn header(&self) -> &Rpf9Header {
        &self.header
    }

    #[must_use]
    pub fn entries(&self) -> &[Rpf9Entry] {
        &self.entries
    }

    #[must_use]
    pub const fn is_bvh_archive(&self) -> bool {
        self.is_bvh_archive
    }

    /// Recursively walks this archive and any nested RPF9 archives (strictly read-only),
    /// yielding every resource entry (`CpuResource`, `GeometryResource`, `BvhResource`).
    pub fn walk_resources(&self, keys: Option<&RetailPeKeyStore>) -> Result<Vec<Rpf9Entry>> {
        let mut file = File::open(&self.path).map_err(|source| HyperionError::Io {
            path: self.path.clone(),
            source,
        })?;
        let mut out = Vec::new();
        self.collect_resources_recursive(&mut file, keys, 0, &mut out)?;
        Ok(out)
    }

    fn collect_resources_recursive(
        &self,
        file: &mut File,
        keys: Option<&RetailPeKeyStore>,
        depth: usize,
        out: &mut Vec<Rpf9Entry>,
    ) -> Result<()> {
        if depth > 4 {
            return Ok(());
        }
        for &entry in &self.entries {
            match entry.kind {
                Rpf9EntryKind::NestedArchive => {
                    let limit = entry.file_offset.saturating_add(entry.stored_size);
                    if let Ok(nested) = Self::open_at(
                        file,
                        &self.path,
                        entry.file_offset,
                        limit,
                        self.is_bvh_archive,
                        keys,
                    ) {
                        nested.collect_resources_recursive(file, keys, depth + 1, out)?;
                    }
                }
                Rpf9EntryKind::CpuResource
                | Rpf9EntryKind::GeometryResource
                | Rpf9EntryKind::BvhResource => out.push(entry),
                Rpf9EntryKind::BinaryFile => {}
            }
        }
        Ok(())
    }

    /// Reads and decodes one resource entry from an already-open read-only file handle:
    /// - For `BvhResource`: inflates ONLY the tiny CPU header + first `0x140` bytes of the
    ///   console BVH GPU stream to extract the compact 3-word [`BvhHeaderFacts`], skipping
    ///   gigabytes of unusable console BVH bytes!
    /// - For `CpuResource` / `GeometryResource`: splits 16-byte-aligned concatenated RFC 1950
    ///   zlib streams cleanly into Class-A CPU chunks (totaling `cpu_size`) and Class-B GPU
    ///   geometry chunks (totaling `gpu_size`).
    pub fn decode_resource_entry(
        file: &mut File,
        path: &Path,
        entry: &Rpf9Entry,
    ) -> Result<DecodedRpf9Resource> {
        let stored_len =
            usize::try_from(entry.stored_size).map_err(|_| HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "resource stored_size exceeds platform usize".into(),
            })?;
        if stored_len <= 16 {
            return Err(HyperionError::InvalidRpf9 {
                path: path.to_path_buf(),
                reason: "resource entry shorter than 16-byte chunk prefix".into(),
            });
        }
        file.seek(SeekFrom::Start(entry.file_offset))
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut raw = vec![0u8; stored_len];
        file.read_exact(&mut raw)
            .map_err(|source| HyperionError::Io {
                path: path.to_path_buf(),
                source,
            })?;

        decode_resource_payload(path, entry, &raw)
    }
}

/// Decodes an in-memory RPF9 resource payload (`+16` byte resource header followed by
/// 16-byte-aligned RFC 1950 zlib streams) into Class-A CPU chunks, Class-B GPU chunks,
/// or compact 3-word [`BvhHeaderFacts`].
pub fn decode_resource_payload(
    path: &Path,
    entry: &Rpf9Entry,
    raw: &[u8],
) -> Result<DecodedRpf9Resource> {
    if raw.len() <= 16 {
        return Err(HyperionError::InvalidRpf9 {
            path: path.to_path_buf(),
            reason: "resource payload shorter than 16-byte prefix".into(),
        });
    }

    let cpu_target = entry.cpu_size as usize;
    let gpu_target = entry.gpu_size as usize;

    // Fast path for console BVH4 resources: decode ONLY the CPU header + 0x140 B GPU prefix!
    if entry.kind == Rpf9EntryKind::BvhResource {
        let mut pos = 16usize;
        let mut cpu_header = Vec::with_capacity(cpu_target);
        while cpu_header.len() < cpu_target && pos < raw.len() {
            let need = cpu_target - cpu_header.len();
            let (chunk, consumed) = decompress_zlib_stream_one(&raw[pos..], need)?;
            cpu_header.extend_from_slice(&chunk);
            pos = align_up(pos + consumed, 16);
        }
        let mut gpu_prefix = [0u8; BVH_GPU_HEADER_PREFIX_BYTES];
        let gpu_got = if pos < raw.len() && is_zlib_header(&raw[pos..]) {
            decompress_zlib_prefix(&raw[pos..], &mut gpu_prefix)?
        } else {
            0
        };
        let header_words = extract_bvh_header_words(&cpu_header, &gpu_prefix[..gpu_got]);
        return Ok(DecodedRpf9Resource::Bvh {
            entry_hash: entry.entry_hash,
            cpu_header,
            facts: BvhHeaderFacts {
                entry_hash: entry.entry_hash,
                resource_version: entry.resource_version,
                skipped_bvh_bytes: entry.gpu_size,
                header_words,
            },
        });
    }

    // Standard resource: decode Class-A CPU chunks (`cpu_target` bytes) then Class-B GPU chunks.
    let mut pos = 16usize;
    let mut cpu_chunks = Vec::new();
    let mut cpu_got = 0usize;
    while cpu_got < cpu_target && pos < raw.len() {
        let remaining = cpu_target - cpu_got;
        // Single-chunk fast path uses single-shot `decompress_zlib_exact` (zero streaming alloc)
        // when there is no GPU chunk following!
        if gpu_target == 0
            && cpu_got == 0
            && is_zlib_header(&raw[pos..])
            && let Ok(whole) = decompress_zlib_exact(&raw[pos..], remaining)
        {
            cpu_got += whole.len();
            cpu_chunks.push(whole);
            pos = raw.len();
            break;
        }
        let (chunk, consumed) = decompress_zlib_stream_one(&raw[pos..], remaining)?;
        cpu_got += chunk.len();
        cpu_chunks.push(chunk);
        pos = align_up(pos + consumed, 16);
    }

    let mut gpu_chunks = Vec::new();
    let mut gpu_got = 0usize;
    while gpu_got < gpu_target && pos < raw.len() {
        if !is_zlib_header(&raw[pos..]) {
            break;
        }
        let remaining = gpu_target - gpu_got;
        if gpu_got == 0
            && let Ok(whole) = decompress_zlib_exact(&raw[pos..], remaining)
        {
            gpu_got += whole.len();
            gpu_chunks.push(whole);
            break;
        }
        let (chunk, consumed) = decompress_zlib_stream_one(&raw[pos..], remaining)?;
        gpu_got += chunk.len();
        gpu_chunks.push(chunk);
        pos = align_up(pos + consumed, 16);
    }

    if cpu_got != cpu_target || (gpu_target > 0 && gpu_got != gpu_target) {
        return Err(HyperionError::InvalidRpf9 {
            path: path.to_path_buf(),
            reason: format!(
                "resource chunk size mismatch (cpu {cpu_got}/{cpu_target}, gpu {gpu_got}/{gpu_target})"
            ),
        });
    }

    Ok(DecodedRpf9Resource::Standard {
        entry_hash: entry.entry_hash,
        resource_version: entry.resource_version,
        cpu_chunks,
        gpu_chunks,
    })
}

#[inline]
fn is_zlib_header(slice: &[u8]) -> bool {
    slice.len() >= 2
        && (slice[0] & 0x0F) == 8
        && (((u16::from(slice[0]) << 8) | u16::from(slice[1])) % 31 == 0)
}

#[inline]
fn read_le_u32_opt(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off + 4)
        .map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Extracts the 3 essential console BVH4 header words `[hdr0_flags, hdr3_leaves, hdr13_arrays]`
/// at Xbox BVH4 GPU offsets `+0x100`, `+0x10C`, `+0x134` (matching `rt/build.rs`), falling
/// back cleanly to `[gpu+0x20, gpu+0x28, cpu+0xA0]` on compact synthetic fixtures.
#[must_use]
pub fn extract_bvh_header_words(cpu_header: &[u8], gpu_prefix: &[u8]) -> [u32; 3] {
    if gpu_prefix.len() >= 0x138 {
        let w0 = read_le_u32_opt(gpu_prefix, 0x100);
        let w3 = read_le_u32_opt(gpu_prefix, 0x10C);
        let w13 = read_le_u32_opt(gpu_prefix, 0x134);
        if (w0 | w3 | w13) != 0 {
            return [w0, w3, w13];
        }
    }
    [
        read_le_u32_opt(gpu_prefix, 0x20),
        read_le_u32_opt(gpu_prefix, 0x28),
        read_le_u32_opt(cpu_header, 0xA0),
    ]
}

/// Fast metadata-only scan result for retail RPF9 archives in a game directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rpf9CorpusSummary {
    pub retail_exe_path: Option<PathBuf>,
    pub archive_paths: Vec<PathBuf>,
    pub total_bytes: u64,
}

/// Discovers retail `game_scarlett_master.exe` and `*.rpf` archives inside `game_dir`
/// strictly read-only (metadata-only, zero decryption or payload reads).
#[must_use]
pub fn discover_rpf9_archives(game_dir: &Path) -> Rpf9CorpusSummary {
    let mut summary = Rpf9CorpusSummary::default();
    if !game_dir.is_dir() {
        return summary;
    }
    let exe = game_dir.join(RETAIL_EXE_FILENAME);
    if exe.is_file() {
        summary.retail_exe_path = Some(exe);
    }
    for entry in WalkDir::new(game_dir)
        .max_depth(4)
        .follow_links(false)
        .into_iter()
        .flatten()
    {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("rpf"))
            && let Ok(meta) = fs::symlink_metadata(path)
            && !meta.file_type().is_symlink()
        {
            summary.total_bytes = summary.total_bytes.saturating_add(meta.len());
            summary.archive_paths.push(path.to_path_buf());
        }
    }
    summary.archive_paths.sort();
    summary
}

/// Synthetic unencrypted (`encryption_mode == 0`) RPF9 resource descriptor used by
/// unit tests to construct deterministic RPF9 fixtures with zero retail keys.
#[derive(Debug, Clone)]
pub struct SyntheticRpf9Resource {
    pub entry_hash: u64,
    pub resource_version: u32,
    pub cpu_chunks: Vec<Vec<u8>>,
    pub gpu_chunks: Vec<Vec<u8>>,
}

/// Writes an unencrypted (`encryption_mode == 0`) synthetic RPF9 archive containing
/// `resources` (each encoded with standard 16-byte-aligned RFC 1950 zlib streams) so
/// offline RPF9 parser and baker pipelines can be verified deterministically without
/// any retail files or encryption keys.
pub fn write_synthetic_rpf9(path: &Path, resources: &[SyntheticRpf9Resource]) -> Result<()> {
    use crate::format::compress_zlib;

    let count = resources.len();
    let elem_sz = if count >= 255 { 2usize } else { 1usize };
    let col_count = 2usize; // COL_RESOURCE_ENTRY (pool 0) + COL_ENTRY_HASH (pool 1)
    let pool1_col_count = 1usize;

    let ext_tbl_off = RPF9_HEADER_SIZE;
    let col_off = ext_tbl_off; // ext_count = 0, ext_data_size = 0
    let p0_idx_off = align_up(col_off + col_count * 24, elem_sz);
    let p0_idx_len = (col_count - pool1_col_count) * count * elem_sz;
    let pool0_base = align_up(p0_idx_off + p0_idx_len, 8);
    let res_col_bytes = count * 20;
    let toc_end = align_up(pool0_base + res_col_bytes, 16);

    let p1_idx_off = align_up(toc_end, elem_sz);
    let p1_idx_len = pool1_col_count * count * elem_sz;
    let pool1_base = align_up(p1_idx_off + p1_idx_len, 8);
    let hash_col_bytes = count * 8;
    let total_header_size = align_up(pool1_base + hash_col_bytes, 16);

    let mut out = vec![0u8; total_header_size];
    let mut res_rows = Vec::with_capacity(res_col_bytes);
    let mut hash_rows = Vec::with_capacity(hash_col_bytes);

    for res in resources {
        let cpu_len: usize = res.cpu_chunks.iter().map(Vec::len).sum();
        let gpu_len: usize = res.gpu_chunks.iter().map(Vec::len).sum();
        assert!(
            cpu_len.is_multiple_of(16),
            "synthetic RPF9 cpu_len must be 16B aligned"
        );
        assert!(
            gpu_len.is_multiple_of(16),
            "synthetic RPF9 gpu_len must be 16B aligned"
        );

        let entry_off = align_up(out.len(), 16);
        out.resize(entry_off, 0);

        // 16-byte resource prefix + 16-byte-aligned RFC 1950 zlib streams.
        let mut payload = vec![0u8; 16];
        for chunk in res.cpu_chunks.iter().chain(res.gpu_chunks.iter()) {
            let z = compress_zlib(chunk)?;
            payload.extend_from_slice(&z);
            let aligned = align_up(payload.len(), 16);
            payload.resize(aligned, 0);
        }
        let stored_blocks = (payload.len() / 16) as u32;
        let off_blocks = (entry_off / 16) as u32;
        out.extend_from_slice(&payload);

        let u0 = cpu_len as u32;
        let u1 = gpu_len as u32;
        res_rows.extend_from_slice(&u0.to_le_bytes());
        res_rows.extend_from_slice(&u1.to_le_bytes());
        res_rows.extend_from_slice(&stored_blocks.to_le_bytes());
        res_rows.extend_from_slice(&off_blocks.to_le_bytes());
        res_rows.extend_from_slice(&res.resource_version.to_le_bytes());
        hash_rows.extend_from_slice(&res.entry_hash.to_le_bytes());
    }

    // Write 64-byte header.
    out[0..4].copy_from_slice(&RPF9_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&(total_header_size as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(toc_end as u32).to_le_bytes());
    out[0x20..0x22].copy_from_slice(&(col_count as u16).to_le_bytes());
    out[0x22..0x24].copy_from_slice(&(pool1_col_count as u16).to_le_bytes());
    out[0x24..0x28].copy_from_slice(&(count as u32).to_le_bytes());
    out[0x2C] = elem_sz as u8;
    out[0x2D] = 0x0F;
    out[0x2E] = 0x00; // unencrypted synthetic fixture

    // Column 0: COL_RESOURCE_ENTRY in pool 0 (20 B/row).
    out[col_off..col_off + 8].copy_from_slice(&COL_RESOURCE_ENTRY.to_le_bytes());
    out[col_off + 8..col_off + 12].copy_from_slice(&(count as u32).to_le_bytes());
    out[col_off + 12..col_off + 16].copy_from_slice(&0u32.to_le_bytes());
    out[col_off + 16..col_off + 18].copy_from_slice(&20u16.to_le_bytes());
    out[col_off + 18..col_off + 20].copy_from_slice(&0u16.to_le_bytes());

    // Column 1: COL_ENTRY_HASH in pool 1 (8 B/row, flags = 1).
    let c1 = col_off + 24;
    out[c1..c1 + 8].copy_from_slice(&COL_ENTRY_HASH.to_le_bytes());
    out[c1 + 8..c1 + 12].copy_from_slice(&(count as u32).to_le_bytes());
    out[c1 + 12..c1 + 16].copy_from_slice(&0u32.to_le_bytes());
    out[c1 + 16..c1 + 18].copy_from_slice(&8u16.to_le_bytes());
    out[c1 + 18..c1 + 20].copy_from_slice(&1u16.to_le_bytes());

    // Populate row-major SoA index matrices for pool 0 (`COL_RESOURCE_ENTRY`) and pool 1 (`COL_ENTRY_HASH`).
    for item in 0..count {
        write_soa_index(&mut out, p0_idx_off, item, 1, 0, elem_sz, Some(item));
        write_soa_index(&mut out, p1_idx_off, item, 1, 0, elem_sz, Some(item));
    }

    // Copy column data into pool0 and pool1.
    out[pool0_base..pool0_base + res_rows.len()].copy_from_slice(&res_rows);
    out[pool1_base..pool1_base + hash_rows.len()].copy_from_slice(&hash_rows);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    fs::write(path, &out).map_err(|source| HyperionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

/// Synthetic plain binary file descriptor for mixed-column RPF9 test fixtures.
#[derive(Debug, Clone)]
pub struct SyntheticRpf9BinaryFile {
    pub entry_hash: u64,
    pub payload: Vec<u8>,
}

/// Writes an unencrypted (`encryption_mode == 0`) synthetic mixed RPF9 archive containing
/// BOTH `COL_FILE_ENTRY` binary files AND `COL_RESOURCE_ENTRY` paged resources, using
/// non-trivial SoA indirection tables with absent-column sentinels (`0xFF`/`0xFFFF`) and
/// permuted `COL_ENTRY_HASH` row order so SoA indirection correctness is strictly verified.
pub fn write_synthetic_mixed_rpf9(
    path: &Path,
    files: &[SyntheticRpf9BinaryFile],
    resources: &[SyntheticRpf9Resource],
) -> Result<()> {
    use crate::format::compress_zlib;

    let item_count = files.len() + resources.len();
    let elem_sz = if item_count >= 255 { 2usize } else { 1usize };
    let col_count = 3usize; // COL_FILE_ENTRY (p0:0), COL_RESOURCE_ENTRY (p0:1), COL_ENTRY_HASH (p1:0)
    let pool0_cols = 2usize;
    let pool1_cols = 1usize;

    let col_off = RPF9_HEADER_SIZE;
    let p0_idx_off = align_up(col_off + col_count * 24, elem_sz);
    let p0_idx_len = pool0_cols * item_count * elem_sz;
    let pool0_base = align_up(p0_idx_off + p0_idx_len, 8);
    let file_col_bytes = files.len() * 24;
    let res_col_doff = align_up(file_col_bytes, 8);
    let res_col_bytes = resources.len() * 20;
    let toc_end = align_up(pool0_base + res_col_doff + res_col_bytes, 16);

    let p1_idx_off = align_up(toc_end, elem_sz);
    let p1_idx_len = pool1_cols * item_count * elem_sz;
    let pool1_base = align_up(p1_idx_off + p1_idx_len, 8);
    let hash_col_bytes = item_count * 8;
    let total_header_size = align_up(pool1_base + hash_col_bytes, 16);

    let mut out = vec![0u8; total_header_size];
    let mut file_rows = Vec::with_capacity(file_col_bytes);
    let mut res_rows = Vec::with_capacity(res_col_bytes);
    // Intentionally store hashes in REVERSED row order (`hash_row = item_count - 1 - item`)
    // so any bug that indexes `COL_ENTRY_HASH` directly by dense row fails immediately!
    let mut hash_slots = vec![0u64; item_count];

    for bf in files {
        let entry_off = align_up(out.len(), 16);
        out.resize(entry_off, 0);
        let mut padded = bf.payload.clone();
        let aligned = align_up(padded.len().max(16), 16);
        padded.resize(aligned, 0);
        let stored_blocks = (padded.len() / 16) as u64;
        let off_blocks = (entry_off / 16) as u64;
        out.extend_from_slice(&padded);
        file_rows.extend_from_slice(&off_blocks.to_le_bytes());
        file_rows.extend_from_slice(&stored_blocks.to_le_bytes());
        file_rows.extend_from_slice(&(bf.payload.len() as u64).to_le_bytes());
    }

    for res in resources {
        let cpu_len: usize = res.cpu_chunks.iter().map(Vec::len).sum();
        let gpu_len: usize = res.gpu_chunks.iter().map(Vec::len).sum();
        let entry_off = align_up(out.len(), 16);
        out.resize(entry_off, 0);
        let mut payload = vec![0u8; 16];
        for chunk in res.cpu_chunks.iter().chain(res.gpu_chunks.iter()) {
            let z = compress_zlib(chunk)?;
            payload.extend_from_slice(&z);
            let aligned = align_up(payload.len(), 16);
            payload.resize(aligned, 0);
        }
        let stored_blocks = (payload.len() / 16) as u32;
        let off_blocks = (entry_off / 16) as u32;
        out.extend_from_slice(&payload);
        res_rows.extend_from_slice(&(cpu_len as u32).to_le_bytes());
        res_rows.extend_from_slice(&(gpu_len as u32).to_le_bytes());
        res_rows.extend_from_slice(&stored_blocks.to_le_bytes());
        res_rows.extend_from_slice(&off_blocks.to_le_bytes());
        res_rows.extend_from_slice(&res.resource_version.to_le_bytes());
    }

    // Interleave file items and resource items with permuted hash rows.
    let mut fi = 0usize;
    let mut ri = 0usize;
    let mut item = 0usize;
    while fi < files.len() || ri < resources.len() {
        if fi < files.len() {
            let hrow = item_count - 1 - item;
            hash_slots[hrow] = files[fi].entry_hash;
            write_soa_index(&mut out, p0_idx_off, item, pool0_cols, 0, elem_sz, Some(fi));
            write_soa_index(&mut out, p0_idx_off, item, pool0_cols, 1, elem_sz, None);
            write_soa_index(
                &mut out,
                p1_idx_off,
                item,
                pool1_cols,
                0,
                elem_sz,
                Some(hrow),
            );
            fi += 1;
            item += 1;
        }
        if ri < resources.len() {
            let hrow = item_count - 1 - item;
            hash_slots[hrow] = resources[ri].entry_hash;
            write_soa_index(&mut out, p0_idx_off, item, pool0_cols, 0, elem_sz, None);
            write_soa_index(&mut out, p0_idx_off, item, pool0_cols, 1, elem_sz, Some(ri));
            write_soa_index(
                &mut out,
                p1_idx_off,
                item,
                pool1_cols,
                0,
                elem_sz,
                Some(hrow),
            );
            ri += 1;
            item += 1;
        }
    }

    // Write 64-byte header.
    out[0..4].copy_from_slice(&RPF9_MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&(total_header_size as u32).to_le_bytes());
    out[8..12].copy_from_slice(&(toc_end as u32).to_le_bytes());
    out[0x20..0x22].copy_from_slice(&(col_count as u16).to_le_bytes());
    out[0x22..0x24].copy_from_slice(&(pool1_cols as u16).to_le_bytes());
    out[0x24..0x28].copy_from_slice(&(item_count as u32).to_le_bytes());
    out[0x2C] = elem_sz as u8;
    out[0x2D] = 0x0F;
    out[0x2E] = 0x00;

    // Column 0: COL_FILE_ENTRY (pool 0, 24 B/row).
    out[col_off..col_off + 8].copy_from_slice(&COL_FILE_ENTRY.to_le_bytes());
    out[col_off + 8..col_off + 12].copy_from_slice(&(files.len() as u32).to_le_bytes());
    out[col_off + 12..col_off + 16].copy_from_slice(&0u32.to_le_bytes());
    out[col_off + 16..col_off + 18].copy_from_slice(&24u16.to_le_bytes());
    out[col_off + 18..col_off + 20].copy_from_slice(&0u16.to_le_bytes());

    // Column 1: COL_RESOURCE_ENTRY (pool 0, 20 B/row).
    let c1 = col_off + 24;
    out[c1..c1 + 8].copy_from_slice(&COL_RESOURCE_ENTRY.to_le_bytes());
    out[c1 + 8..c1 + 12].copy_from_slice(&(resources.len() as u32).to_le_bytes());
    out[c1 + 12..c1 + 16].copy_from_slice(&(res_col_doff as u32).to_le_bytes());
    out[c1 + 16..c1 + 18].copy_from_slice(&20u16.to_le_bytes());
    out[c1 + 18..c1 + 20].copy_from_slice(&0u16.to_le_bytes());

    // Column 2: COL_ENTRY_HASH (pool 1, 8 B/row).
    let c2 = col_off + 48;
    out[c2..c2 + 8].copy_from_slice(&COL_ENTRY_HASH.to_le_bytes());
    out[c2 + 8..c2 + 12].copy_from_slice(&(item_count as u32).to_le_bytes());
    out[c2 + 12..c2 + 16].copy_from_slice(&0u32.to_le_bytes());
    out[c2 + 16..c2 + 18].copy_from_slice(&8u16.to_le_bytes());
    out[c2 + 18..c2 + 20].copy_from_slice(&1u16.to_le_bytes());

    out[pool0_base..pool0_base + file_rows.len()].copy_from_slice(&file_rows);
    out[pool0_base + res_col_doff..pool0_base + res_col_doff + res_rows.len()]
        .copy_from_slice(&res_rows);
    for (idx, h) in hash_slots.iter().enumerate() {
        let off = pool1_base + idx * 8;
        out[off..off + 8].copy_from_slice(&h.to_le_bytes());
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| HyperionError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    fs::write(path, &out).map_err(|source| HyperionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod rpf9_tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("pegasus-rpf9-{tag}-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn retail_pe_gate_fails_closed_on_missing_or_mismatched_exe() {
        let dir = TempDir::new("pe-gate");
        // Missing PE fails closed.
        let missing = dir.0.join("missing.exe");
        assert!(matches!(
            RetailPeKeyStore::load_from_retail_exe(&missing),
            Err(HyperionError::InvalidRetailPe { .. })
        ));

        // Fake / tampered PE fails closed on BLAKE3 mismatch.
        let fake_exe = dir.0.join(RETAIL_EXE_FILENAME);
        fs::write(&fake_exe, b"MZ\x90\x00not-the-retail-binary").unwrap();
        let err = RetailPeKeyStore::load_from_retail_exe(&fake_exe).unwrap_err();
        assert!(
            matches!(err, HyperionError::InvalidRetailPe { ref reason, .. } if reason.contains("BLAKE3")),
            "expected BLAKE3 fail-closed error, got {err:?}"
        );
    }

    #[test]
    fn synthetic_rpf9_parses_cpu_geometry_and_bvh_header_facts() {
        let dir = TempDir::new("synthetic-toc");
        let rpf_path = dir.0.join("world_geo.rpf");

        let cpu_only = vec![0x3Au8; 4096];
        let geom_cpu = vec![0x11u8; 2048];
        let geom_gpu: Vec<u8> = (0..16_384).map(|i| ((i * 19) & 0xFF) as u8).collect();

        // Synthetic BVH4 resource: 0xD0 CPU header + 16 KiB console BVH GPU blob with 3 known words.
        let bvh_cpu = vec![0x00u8; 0xD0];
        let mut bvh_gpu = vec![0x55u8; 16_384];
        bvh_gpu[0x100..0x104].copy_from_slice(&0x8102_0006u32.to_le_bytes());
        bvh_gpu[0x10C..0x110].copy_from_slice(&0x0000_76FCu32.to_le_bytes());
        bvh_gpu[0x134..0x138].copy_from_slice(&0x0001_6C80u32.to_le_bytes());

        write_synthetic_rpf9(
            &rpf_path,
            &[
                SyntheticRpf9Resource {
                    entry_hash: 0x1111_2222_3333_4444,
                    resource_version: 0x43,
                    cpu_chunks: vec![cpu_only.clone()],
                    gpu_chunks: Vec::new(),
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x5555_6666_7777_8888,
                    resource_version: 0x02,
                    cpu_chunks: vec![geom_cpu.clone()],
                    gpu_chunks: vec![geom_gpu.clone()],
                },
                SyntheticRpf9Resource {
                    entry_hash: 0x9999_AAAA_BBBB_CCCC,
                    resource_version: 0x0F,
                    cpu_chunks: vec![bvh_cpu.clone()],
                    gpu_chunks: vec![bvh_gpu],
                },
            ],
        )
        .expect("write synthetic rpf9");

        let archive = Rpf9Archive::open(&rpf_path, None).expect("open synthetic rpf9");
        assert_eq!(archive.entries().len(), 3);
        assert_eq!(archive.entries()[0].kind, Rpf9EntryKind::CpuResource);
        assert_eq!(archive.entries()[1].kind, Rpf9EntryKind::GeometryResource);
        assert_eq!(archive.entries()[2].kind, Rpf9EntryKind::BvhResource);

        let mut rf = File::open(&rpf_path).unwrap();
        match Rpf9Archive::decode_resource_entry(&mut rf, &rpf_path, &archive.entries()[0]).unwrap()
        {
            DecodedRpf9Resource::Standard {
                cpu_chunks,
                gpu_chunks,
                ..
            } => {
                assert_eq!(cpu_chunks, vec![cpu_only]);
                assert!(gpu_chunks.is_empty());
            }
            other => panic!("expected Standard CPU resource, got {other:?}"),
        }

        match Rpf9Archive::decode_resource_entry(&mut rf, &rpf_path, &archive.entries()[1]).unwrap()
        {
            DecodedRpf9Resource::Standard {
                cpu_chunks,
                gpu_chunks,
                ..
            } => {
                assert_eq!(cpu_chunks, vec![geom_cpu]);
                assert_eq!(gpu_chunks, vec![geom_gpu]);
            }
            other => panic!("expected Standard Geometry resource, got {other:?}"),
        }

        match Rpf9Archive::decode_resource_entry(&mut rf, &rpf_path, &archive.entries()[2]).unwrap()
        {
            DecodedRpf9Resource::Bvh {
                cpu_header, facts, ..
            } => {
                assert_eq!(cpu_header, bvh_cpu);
                assert_eq!(facts.entry_hash, 0x9999_AAAA_BBBB_CCCC);
                assert_eq!(facts.resource_version, 0x0F);
                assert_eq!(facts.skipped_bvh_bytes, 16_384);
                assert_eq!(facts.header_words, [0x8102_0006, 0x0000_76FC, 0x0001_6C80]);
            }
            other => panic!("expected Bvh resource, got {other:?}"),
        }
    }

    #[test]
    fn encrypted_rpf9_without_keys_fails_closed() {
        let dir = TempDir::new("enc-no-keys");
        let rpf_path = dir.0.join("enc.rpf");
        write_synthetic_rpf9(&rpf_path, &[]).unwrap();
        let mut bytes = fs::read(&rpf_path).unwrap();
        bytes[0x2E] = 0x09; // mark encrypted
        fs::write(&rpf_path, &bytes).unwrap();
        assert!(matches!(
            Rpf9Archive::open(&rpf_path, None),
            Err(HyperionError::InvalidRpf9 { .. })
        ));
    }

    #[test]
    fn mixed_archive_soa_indirection_pairs_exact_entry_hashes_across_files_and_resources() {
        let dir = TempDir::new("mixed-soa");
        let rpf_path = dir.0.join("mixed_soa.rpf");

        let files = vec![
            SyntheticRpf9BinaryFile {
                entry_hash: 0xF000_0000_0000_0001,
                payload: b"xml-file-alpha-payload".to_vec(),
            },
            SyntheticRpf9BinaryFile {
                entry_hash: 0xF000_0000_0000_0002,
                payload: b"xml-file-beta-payload".to_vec(),
            },
        ];
        let resources = vec![
            SyntheticRpf9Resource {
                entry_hash: 0xA000_0000_0000_0001,
                resource_version: 0x02,
                cpu_chunks: vec![vec![0x11u8; 256]],
                gpu_chunks: vec![vec![0x22u8; 8192]],
            },
            SyntheticRpf9Resource {
                entry_hash: 0xA000_0000_0000_0002,
                resource_version: 0x43,
                cpu_chunks: vec![vec![0x33u8; 512]],
                gpu_chunks: Vec::new(),
            },
        ];

        write_synthetic_mixed_rpf9(&rpf_path, &files, &resources).expect("write mixed rpf9");
        let arch = Rpf9Archive::open(&rpf_path, None).expect("open mixed rpf9");
        assert_eq!(arch.entries().len(), 4);

        // Interleaved order with reversed hash-row indirection must match EVERY item's exact hash!
        assert_eq!(arch.entries()[0].kind, Rpf9EntryKind::BinaryFile);
        assert_eq!(arch.entries()[0].entry_hash, 0xF000_0000_0000_0001);
        assert_eq!(arch.entries()[1].kind, Rpf9EntryKind::GeometryResource);
        assert_eq!(arch.entries()[1].entry_hash, 0xA000_0000_0000_0001);
        assert_eq!(arch.entries()[2].kind, Rpf9EntryKind::BinaryFile);
        assert_eq!(arch.entries()[2].entry_hash, 0xF000_0000_0000_0002);
        assert_eq!(arch.entries()[3].kind, Rpf9EntryKind::CpuResource);
        assert_eq!(arch.entries()[3].entry_hash, 0xA000_0000_0000_0002);
    }

    #[test]
    fn optional_readonly_retail_pe_and_rpf9_smoke_test() {
        // Strictly read-only smoke test gated on `PEGASUS_RETAIL_EXE` (or `PEGASUS_GAME_DIR`),
        // keeping tracked source free of local filesystem paths and gracefully no-oping when unset.
        let retail_exe = std::env::var_os("PEGASUS_RETAIL_EXE")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("PEGASUS_GAME_DIR")
                    .map(|dir| PathBuf::from(dir).join(RETAIL_EXE_FILENAME))
            });
        let Some(retail_exe) = retail_exe.filter(|p| p.is_file()) else {
            return;
        };
        let ks = RetailPeKeyStore::load_from_retail_exe(&retail_exe)
            .expect("retail PE BLAKE3 and TFIT2 table extraction");
        assert!(
            ks.key_count() >= 10,
            "expected >= 10 TFIT2 TOC keys, got {}",
            ks.key_count()
        );

        let game_dir = retail_exe.parent().unwrap();
        let small_bvh = game_dir.join(r"pack\story000_bvh4\story000_bvh4.rpf");
        if small_bvh.is_file() {
            let arch =
                Rpf9Archive::open(&small_bvh, Some(&ks)).expect("open retail story000_bvh4.rpf");
            assert_eq!(arch.entries().len(), 4);
        }
        // Verify read-only nested BVH4 resource header-facts extraction on retail core_bvh4.rpf
        // (reads ONLY nested[1][0] without walking all 1,286 sub-archives, taking < 10 ms!).
        let core_bvh = game_dir.join(r"pack\core_bvh4\core_bvh4.rpf");
        if core_bvh.is_file() {
            let arch = Rpf9Archive::open(&core_bvh, Some(&ks)).expect("open retail core_bvh4.rpf");
            assert!(arch.entries().len() > 100);
            let nested_entry = arch.entries()[1];
            assert_eq!(nested_entry.kind, Rpf9EntryKind::NestedArchive);
            let mut rf = File::open(&core_bvh).unwrap();
            let nested = Rpf9Archive::open_at(
                &mut rf,
                &core_bvh,
                nested_entry.file_offset,
                nested_entry.file_offset + nested_entry.stored_size,
                true,
                Some(&ks),
            )
            .expect("open nested retail BVH4 RPF9");
            assert!(!nested.entries().is_empty());
            let bvh_entry = nested.entries()[0];
            assert_eq!(bvh_entry.kind, Rpf9EntryKind::BvhResource);
            match Rpf9Archive::decode_resource_entry(&mut rf, &core_bvh, &bvh_entry).unwrap() {
                DecodedRpf9Resource::Bvh {
                    cpu_header, facts, ..
                } => {
                    assert_eq!(cpu_header.len(), 0xD0);
                    assert!(facts.skipped_bvh_bytes >= 0x10_000);
                    assert_eq!(facts.header_words[0], 0x8102_0006);
                    assert!(facts.header_words[1] > 0);
                    assert!(facts.header_words[2] > 0);
                }
                other => panic!("expected Bvh resource, got {other:?}"),
            }
        }
        // Verify read-only real retail geometry resource decode + LZ4 HC4 round-trip on levels.rpf.
        let levels = game_dir.join("levels.rpf");
        if levels.is_file() {
            let arch = Rpf9Archive::open(&levels, Some(&ks)).expect("open retail levels.rpf");
            let mut rf = File::open(&levels).unwrap();
            let mut found_geom = false;
            for nested_entry in arch
                .entries()
                .iter()
                .filter(|e| e.kind == Rpf9EntryKind::NestedArchive)
                .take(32)
            {
                let Ok(nested) = Rpf9Archive::open_at(
                    &mut rf,
                    &levels,
                    nested_entry.file_offset,
                    nested_entry.file_offset + nested_entry.stored_size,
                    false,
                    Some(&ks),
                ) else {
                    continue;
                };
                if let Some(&geom_entry) = nested
                    .entries()
                    .iter()
                    .find(|e| e.kind == Rpf9EntryKind::GeometryResource)
                {
                    match Rpf9Archive::decode_resource_entry(&mut rf, &levels, &geom_entry).unwrap()
                    {
                        DecodedRpf9Resource::Standard {
                            cpu_chunks,
                            gpu_chunks,
                            ..
                        } => {
                            assert!(!cpu_chunks.is_empty());
                            assert!(!gpu_chunks.is_empty());
                            let lz4 = crate::lz4_hc4::compress_hc4(&cpu_chunks[0]);
                            let dec = crate::lz4_hc4::decompress_block(&lz4, cpu_chunks[0].len())
                                .unwrap();
                            assert_eq!(dec, cpu_chunks[0]);
                            found_geom = true;
                            break;
                        }
                        other => panic!("expected Standard geometry resource, got {other:?}"),
                    }
                }
            }
            assert!(
                found_geom,
                "expected a GeometryResource within first 32 nested archives of levels.rpf"
            );
        }
    }
}
