//! Static TLS array redirection and +/-2 GiB proximity allocator for mapped title images.
//!
//! Because Xbox executables assume they occupy static TLS slot 0, compiled title
//! code directly loads `gs:[0x58]` (the per-thread TLS pointer array) and
//! dereferences index 0 without consulting `_tls_index`. When mapped inside our
//! host process as a DLL, Windows assigns the title a non-zero slot index.
//! [`redirect`] generates 16 register-specific trampolines adjacent to the image
//! that shift the loaded TLS array pointer by `slot * 8`, rewrites every
//! `mov r64, gs:[0x58]` instruction to call its corresponding trampoline, and
//! zeroes the title's `_tls_index` variable so CRT helpers indexing off that
//! shifted base also land on the title's slot.

use std::ffi::c_void;
use std::sync::atomic as atom;

use anyhow::{Result, bail};
use pegasus_pe::ImageInfo;
use windows_sys::Win32::System::{
    Diagnostics::Debug as win_dbg, Memory as win_mem, Threading as win_thr,
};

const EXEC_SECTION_FLAG: u32 = 0x2000_0000;
const TLS_DIR_INDEX_PTR_OFF: usize = 16;
const GS_TLS_LOAD_BYTES: usize = 9;
const THUNK_STRIDE: usize = 32;
const PAGE_BYTES: usize = 4096;
const ALLOC_GRANULE: usize = 0x1_0000;
const MAX_REL32_SPAN: usize = 1 << 30;
const SEARCH_STEP_LIMIT: usize = 1 << 14;
const UNSET_TLS_SLOT: u32 = u32::MAX;
const NOP4_CANONICAL: [u8; 4] = [0x0F, 0x1F, 0x40, 0x00];

/// Host Windows static TLS array index assigned to the mapped title binary.
static TITLE_TLS_SLOT: atom::AtomicU32 = atom::AtomicU32::new(UNSET_TLS_SLOT);

/// Returns the static TLS array slot index assigned by Windows to the mapped
/// title (`gs:[0x58][slot]`), or `None` before redirection or if the image has
/// no static TLS directory.
pub fn active_tls_slot() -> Option<u32> {
    let raw = TITLE_TLS_SLOT.load(atom::Ordering::Relaxed);
    (raw != UNSET_TLS_SLOT).then_some(raw)
}

/// Reads and records the static TLS slot assigned by the Windows OS loader to a
/// natively executed primary `.exe` image without rewriting any `.text` sites.
///
/// # Safety
/// `base` must be the live base of the natively mapped executable described by `info`.
pub unsafe fn record_native_tls_slot(base: usize, info: &ImageInfo) -> Result<u32> {
    let Some(tls_dir) = &info.tls else {
        TITLE_TLS_SLOT.store(0, atom::Ordering::Relaxed);
        return Ok(0);
    };
    let index_ptr_va = base
        .wrapping_add(tls_dir.directory_rva as usize)
        .wrapping_add(TLS_DIR_INDEX_PTR_OFF);
    // SAFETY: `tls_dir.directory_rva` is inside the mapped PE image and relocated by Windows.
    let index_cell = unsafe { (index_ptr_va as *const usize).read() } as *const u32;
    if index_cell.is_null() {
        bail!("native PE TLS directory has null AddressOfIndex");
    }
    // SAFETY: `index_cell` points to the native executable's `_tls_index` global.
    let slot_index = unsafe { index_cell.read() };
    TITLE_TLS_SLOT.store(slot_index, atom::Ordering::Relaxed);
    Ok(slot_index)
}

/// Redirects static TLS pointer-array loads in executable sections of `info`
/// mapped at `base` when the OS assigns a non-zero TLS slot. Returns the count
/// of rewritten sites.
///
/// # Safety
/// `base` must be the live mapping described by `info`, and no thread may be
/// executing code inside the image while patching occurs.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls_dir) = &info.tls else {
        return Ok(0);
    };

    // Read the OS-relocated `AddressOfIndex` pointer and the slot written there.
    let index_ptr_va = base
        .wrapping_add(tls_dir.directory_rva as usize)
        .wrapping_add(TLS_DIR_INDEX_PTR_OFF);
    // SAFETY: `tls_dir.directory_rva` is inside the mapped image and relocated by Windows.
    let index_cell = unsafe { (index_ptr_va as *const usize).read() } as *mut u32;
    // SAFETY: `index_cell` points to the image's writable `_tls_index` global.
    let slot_index = unsafe { index_cell.read() };
    TITLE_TLS_SLOT.store(slot_index, atom::Ordering::Relaxed);

    if slot_index == 0 {
        return Ok(0);
    }

    let thunk_page = near(base, info.size_of_image as usize)?;
    let thunk_table_va = emit_tls_thunk_page(thunk_page, slot_index)?;

    let mut total_rewritten = 0usize;
    for sec in &info.sections {
        if sec.characteristics & EXEC_SECTION_FLAG == 0 || sec.virtual_size == 0 {
            continue;
        }
        let sec_va = base.wrapping_add(sec.rva as usize);
        let sec_len = sec.virtual_size as usize;
        let mut prev_prot = 0u32;
        // SAFETY: section range belongs to the mapped PE image.
        if unsafe {
            win_mem::VirtualProtect(
                sec_va as *const c_void,
                sec_len,
                win_mem::PAGE_EXECUTE_READWRITE,
                &mut prev_prot,
            )
        } == 0
        {
            bail!(
                "VirtualProtect(RWX) on executable section {} failed: {}",
                sec.name,
                std::io::Error::last_os_error()
            );
        }

        // SAFETY: section is temporarily writable and single-threaded before title launch.
        let code_slice = unsafe { std::slice::from_raw_parts_mut(sec_va as *mut u8, sec_len) };
        let rewrite_res = rewrite_tls_loads(code_slice, sec_va, thunk_table_va);

        let mut discard_prot = 0u32;
        // SAFETY: restore original section protection and flush CPU instruction cache.
        unsafe {
            win_mem::VirtualProtect(
                sec_va as *const c_void,
                sec_len,
                prev_prot,
                &mut discard_prot,
            );
            win_dbg::FlushInstructionCache(
                win_thr::GetCurrentProcess(),
                sec_va as *const c_void,
                sec_len,
            );
        }
        total_rewritten += rewrite_res?;
    }

    // Zero `_tls_index` so CRT paths adding `_tls_index * 8` to the already-shifted
    // TLS array base still resolve to `gs:[0x58][slot_index]`.
    // SAFETY: `_tls_index` lives in writable image data and no title threads are running.
    unsafe { index_cell.write(0) };

    tracing::debug!(
        tls_slot = slot_index,
        rewritten_sites = total_rewritten,
        "redirected static TLS pointer-array loads"
    );
    Ok(total_rewritten)
}

/// Decodes a 9-byte `mov r64, gs:[0x58]` encoding (`65 (48|4C) 8B ModRM 25 58 00 00 00`),
/// returning the destination register number (`0..16`, excluding `RSP` = 4).
fn match_gs_tls_load(window: &[u8]) -> Option<usize> {
    if window.len() < GS_TLS_LOAD_BYTES {
        return None;
    }
    if window[0] != 0x65 || window[2] != 0x8B {
        return None;
    }
    let rex = window[1];
    if rex != 0x48 && rex != 0x4C {
        return None;
    }
    let modrm = window[3];
    // Require mod=00 and rm=100 (SIB), followed by SIB=0x25 and disp32=0x00000058.
    if (modrm & 0xC7) != 0x04 || window[4..9] != [0x25, 0x58, 0x00, 0x00, 0x00] {
        return None;
    }
    let reg_low = usize::from((modrm >> 3) & 0x07);
    let reg_hi = usize::from((rex & 0x04) != 0) << 3;
    let reg = reg_low | reg_hi;
    (reg != 4).then_some(reg)
}

/// Rewrites every `mov r64, gs:[0x58]` in `code` (mapped at `section_va`) into
/// `call rel32; nop4`. Validates all displacements before mutating any byte so
/// an out-of-range thunk leaves `code` completely untouched.
fn rewrite_tls_loads(code: &mut [u8], section_va: usize, thunk_table_va: usize) -> Result<usize> {
    let mut plan: Vec<(usize, i32)> = Vec::new();
    let mut offset = 0usize;
    while offset + GS_TLS_LOAD_BYTES <= code.len() {
        if let Some(reg) = match_gs_tls_load(&code[offset..offset + GS_TLS_LOAD_BYTES]) {
            let target_va = thunk_table_va.wrapping_add(reg * THUNK_STRIDE);
            let next_ip = section_va.wrapping_add(offset + 5);
            let delta = (target_va as i128) - (next_ip as i128);
            let rel32 = i32::try_from(delta).map_err(|_| {
                anyhow::anyhow!(
                    "TLS thunk at {target_va:#x} exceeds signed rel32 reach from {next_ip:#x}"
                )
            })?;
            plan.push((offset, rel32));
            offset += GS_TLS_LOAD_BYTES;
        } else {
            offset += 1;
        }
    }

    for &(site_off, rel32) in &plan {
        code[site_off] = 0xE8;
        code[site_off + 1..site_off + 5].copy_from_slice(&rel32.to_le_bytes());
        code[site_off + 5..site_off + 9].copy_from_slice(&NOP4_CANONICAL);
    }
    Ok(plan.len())
}

/// Encodes one 32-byte register-specific TLS redirect thunk:
/// `mov r64, gs:[0x58]; lea r64, [r64 + byte_offset]; ret` (RFLAGS preserved).
fn encode_tls_thunk(gpr: u8, byte_offset: u32) -> [u8; THUNK_STRIDE] {
    let mut slot = [0xCCu8; THUNK_STRIDE];
    let hi = (gpr >> 3) & 1;
    let lo = gpr & 7;

    // 1. mov r64, gs:[0x58] (9 bytes)
    let mut pos = 0usize;
    let mov_bytes = [
        0x65,
        0x48 | (hi << 2),
        0x8B,
        (lo << 3) | 0x04,
        0x25,
        0x58,
        0x00,
        0x00,
        0x00,
    ];
    slot[pos..pos + mov_bytes.len()].copy_from_slice(&mov_bytes);
    pos += mov_bytes.len();

    // 2. lea r64, [r64 + disp32] (flags untouched; R12/RSP low==4 needs SIB 0x24)
    slot[pos] = 0x48 | (hi << 2) | hi;
    slot[pos + 1] = 0x8D;
    slot[pos + 2] = 0x80 | (lo << 3) | lo;
    pos += 3;
    if lo == 4 {
        slot[pos] = 0x24;
        pos += 1;
    }
    slot[pos..pos + 4].copy_from_slice(&byte_offset.to_le_bytes());
    pos += 4;

    // 3. ret
    slot[pos] = 0xC3;
    slot
}

/// Populates a freshly allocated 4 KiB page with all 16 GPR TLS thunks and seals it RX.
fn emit_tls_thunk_page(page_ptr: *mut u8, slot_index: u32) -> Result<usize> {
    let byte_offset = slot_index
        .checked_mul(8)
        .ok_or_else(|| anyhow::anyhow!("TLS slot byte offset overflow"))?;
    for gpr in 0..16u8 {
        let encoded = encode_tls_thunk(gpr, byte_offset);
        // SAFETY: `page_ptr` is a writable 4 KiB page; `16 * 32 = 512 <= 4096`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                encoded.as_ptr(),
                page_ptr.add(usize::from(gpr) * THUNK_STRIDE),
                THUNK_STRIDE,
            );
        }
    }

    let mut old_prot = 0u32;
    // SAFETY: `page_ptr` is a 4 KiB page owned by this process.
    if unsafe {
        win_mem::VirtualProtect(
            page_ptr.cast::<c_void>(),
            PAGE_BYTES,
            win_mem::PAGE_EXECUTE_READ,
            &mut old_prot,
        )
    } == 0
    {
        bail!(
            "VirtualProtect(RX) for TLS redirect thunks failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: flushing our process's instruction cache for newly emitted thunks.
    unsafe {
        win_dbg::FlushInstructionCache(
            win_thr::GetCurrentProcess(),
            page_ptr.cast::<c_void>(),
            PAGE_BYTES,
        );
    }
    Ok(page_ptr as usize)
}

/// Allocates a leaked 4 KiB read-write page within signed `rel32` reach of `[anchor_va, anchor_va + span)`.
pub(crate) fn near(anchor_va: usize, span: usize) -> Result<*mut u8> {
    alloc_near_region(anchor_va, span, PAGE_BYTES)
}

/// Allocates a leaked zero-initialized region of `byte_len` bytes within +/-2 GiB
/// of `[base, base + size)` by probing 64 KiB-aligned addresses outward from both ends.
pub(crate) fn alloc_near_region(
    base: usize,
    span_bytes: usize,
    byte_len: usize,
) -> Result<*mut u8> {
    if span_bytes >= MAX_REL32_SPAN {
        bail!("image span {span_bytes:#x} exceeds 1 GiB proximity budget for rel32 allocations");
    }
    let probe_len = byte_len.max(1).next_multiple_of(ALLOC_GRANULE);
    let upper_start = base
        .checked_add(span_bytes)
        .ok_or_else(|| anyhow::anyhow!("near-allocation range upper bound overflow"))?
        .next_multiple_of(ALLOC_GRANULE);

    for step in 0..SEARCH_STEP_LIMIT {
        let step_bytes = step * ALLOC_GRANULE;
        let below = probe_len
            .checked_add(step_bytes)
            .and_then(|delta| base.checked_sub(delta))
            .filter(|&addr| addr >= ALLOC_GRANULE);
        let above = upper_start.checked_add(step_bytes);

        for candidate in [below, above].into_iter().flatten() {
            // SAFETY: probes an aligned virtual address hint for a fresh anonymous RW mapping.
            let mapped = unsafe {
                win_mem::VirtualAlloc(
                    candidate as *const c_void,
                    byte_len,
                    win_mem::MEM_RESERVE | win_mem::MEM_COMMIT,
                    win_mem::PAGE_READWRITE,
                )
            };
            if !mapped.is_null() {
                return Ok(mapped.cast::<u8>());
            }
        }
    }

    bail!("failed to allocate {byte_len} bytes within rel32 reach of {base:#x}..+{span_bytes:#x}")
}

#[cfg(test)]
mod tls_redirect_tests {
    use iced_x86::{Decoder, DecoderOptions, Mnemonic, Register};

    use super::{
        GS_TLS_LOAD_BYTES, MAX_REL32_SPAN, NOP4_CANONICAL, PAGE_BYTES, THUNK_STRIDE,
        alloc_near_region, encode_tls_thunk, near, rewrite_tls_loads,
    };

    const MOV_RAX_GS58: [u8; GS_TLS_LOAD_BYTES] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0];
    const MOV_R12_GS58: [u8; GS_TLS_LOAD_BYTES] = [0x65, 0x4C, 0x8B, 0x24, 0x25, 0x58, 0, 0, 0];
    const MOV_RSP_GS58: [u8; GS_TLS_LOAD_BYTES] = [0x65, 0x48, 0x8B, 0x24, 0x25, 0x58, 0, 0, 0];

    #[test]
    fn rewrites_rax_and_r12_loads_but_skips_rsp() {
        let mut buf = vec![0x90u8; 32];
        buf[0..9].copy_from_slice(&MOV_RAX_GS58);
        buf[10..19].copy_from_slice(&MOV_RSP_GS58);
        buf[20..29].copy_from_slice(&MOV_R12_GS58);

        let sec_va = 0x0000_7FF7_4000_0000usize;
        let tbl_va = 0x0000_7FF7_4800_0000usize;
        let count = rewrite_tls_loads(&mut buf, sec_va, tbl_va).expect("in-range rewrite");
        assert_eq!(count, 2);

        assert_eq!(buf[0], 0xE8);
        let disp0 = i32::try_from(tbl_va as i64 - (sec_va + 5) as i64).unwrap();
        assert_eq!(&buf[1..5], &disp0.to_le_bytes());
        assert_eq!(&buf[5..9], &NOP4_CANONICAL);

        assert_eq!(&buf[10..19], &MOV_RSP_GS58);

        assert_eq!(buf[20], 0xE8);
        let target12 = tbl_va + 12 * THUNK_STRIDE;
        let disp12 = i32::try_from(target12 as i64 - (sec_va + 25) as i64).unwrap();
        assert_eq!(&buf[21..25], &disp12.to_le_bytes());
        assert_eq!(&buf[25..29], &NOP4_CANONICAL);
    }

    #[test]
    fn rejects_out_of_range_thunk_without_mutating_section() {
        let mut buf = vec![0x90u8; 16];
        buf[0..9].copy_from_slice(&MOV_RAX_GS58);
        let original = buf.clone();

        let err = rewrite_tls_loads(&mut buf, 0x0000_7FF7_4000_0000, 0x0000_0100_0000_0000)
            .expect_err("must reject far thunk");
        assert!(err.to_string().contains("rel32"), "unexpected error: {err}");
        assert_eq!(buf, original);
    }

    #[test]
    fn generated_thunks_decode_cleanly_for_all_registers_including_r12() {
        let expected_regs = [
            Register::RAX,
            Register::RCX,
            Register::RDX,
            Register::RBX,
            Register::RSP,
            Register::RBP,
            Register::RSI,
            Register::RDI,
            Register::R8,
            Register::R9,
            Register::R10,
            Register::R11,
            Register::R12,
            Register::R13,
            Register::R14,
            Register::R15,
        ];
        let byte_off = 5 * 8u32;
        for (idx, &reg) in expected_regs.iter().enumerate() {
            let bytes = encode_tls_thunk(idx as u8, byte_off);
            let mut dec = Decoder::with_ip(64, &bytes, 0x2000_0000, DecoderOptions::NONE);

            let insn_mov = dec.decode();
            assert_eq!(insn_mov.mnemonic(), Mnemonic::Mov);
            assert_eq!(insn_mov.op0_register(), reg);
            assert_eq!(insn_mov.segment_prefix(), Register::GS);
            assert_eq!(insn_mov.memory_displacement64(), 0x58);

            let insn_lea = dec.decode();
            assert_eq!(insn_lea.mnemonic(), Mnemonic::Lea);
            assert_eq!(insn_lea.op0_register(), reg);
            assert_eq!(insn_lea.memory_base(), reg);
            assert_eq!(insn_lea.memory_displacement64(), u64::from(byte_off));

            let insn_ret = dec.decode();
            assert_eq!(insn_ret.mnemonic(), Mnemonic::Ret);
        }
    }

    #[test]
    fn near_allocation_rejects_oversized_span_and_respects_rel32() {
        let anchor = near as *const () as usize;
        assert!(alloc_near_region(anchor, MAX_REL32_SPAN, PAGE_BYTES).is_err());

        let ptr = alloc_near_region(anchor, PAGE_BYTES, PAGE_BYTES).expect("near alloc succeeds");
        let delta = (ptr as usize as i128) - (anchor as i128);
        assert!(
            i32::try_from(delta).is_ok(),
            "delta {delta:#x} out of rel32"
        );
    }
}
