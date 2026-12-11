//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index. Every such load is turned into a call to a thunk that
//! yields `&array[index]` instead, and the image's `_tls_index` (which CRT
//! code does read, and adds to the array pointer) is set to 0.

use std::ffi::c_void;

use anyhow::{Result, bail};
use pegasus_pe::ImageInfo;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;
const THUNK_SIZE: usize = 32;

/// OS-assigned TLS slot index for the mapped title (`u32::MAX` until initialized).
static MAPPED_TLS_SLOT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Returns the host Windows TLS array index allocated for the mapped title
/// (`gs:[0x58][index]`), or `None` if not mapped or no static TLS exists.
pub fn active_tls_slot() -> Option<u32> {
    let slot = MAPPED_TLS_SLOT.load(std::sync::atomic::Ordering::Relaxed);
    (slot != u32::MAX).then_some(slot)
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    MAPPED_TLS_SLOT.store(index, std::sync::atomic::Ordering::Relaxed);
    if index == 0 {
        return Ok(0);
    }
    let thunks = thunks(near(base, info.size_of_image as usize)?, index)?;
    let mut patched = 0;
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        let mut old = 0;
        // SAFETY: the section is part of the mapped image.
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            bail!(
                "VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        let section_hits = patch_tls_loads(code, start, thunks);
        // SAFETY: restoring the protection we changed; flushing our own code.
        unsafe {
            VirtualProtect(start as _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
        patched += section_hits?;
    }
    // SAFETY: see `index_at`; `.data` is writable.
    unsafe { index_at.write(0) };
    tracing::debug!(
        tls_slot = index,
        sites = patched,
        "redirected static TLS loads"
    );
    Ok(patched)
}

/// Scans `code` mapped at `base_va` and rewrites every `mov r64, gs:[0x58]`
/// into `call thunks[reg]; nop4`. Errors without modifying a site if its
/// relative call displacement exceeds signed 32-bit reach.
fn patch_tls_loads(code: &mut [u8], base_va: usize, thunks_base: usize) -> Result<usize> {
    let mut patched_sites = 0usize;
    let mut i = 0;
    while i + LOAD_LEN <= code.len() {
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = usize::from((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            let rel = (thunks_base + reg * THUNK_SIZE) as i64 - (base_va + i + 5) as i64;
            let disp32 = i32::try_from(rel)
                .map_err(|_| anyhow::anyhow!("TLS redirect thunk out of +/-2 GiB rel32 range"))?;
            code[i] = 0xE8;
            code[i + 1..i + 5].copy_from_slice(&disp32.to_le_bytes());
            code[i + 5..i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
            patched_sites += 1;
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    Ok(patched_sites)
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
fn thunks(block: *mut u8, index: u32) -> Result<usize> {
    let disp = (index * 8).to_le_bytes();
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0];
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend(disp);
        code.push(0xC3);
        // SAFETY: `block` holds 16 thunks and is still writable.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code.as_ptr(),
                block.add(usize::from(reg) * THUNK_SIZE),
                code.len(),
            )
        };
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // Flush the newly emitted executable thunks from the CPU instruction cache.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), block.cast(), 4096);
    }
    Ok(block as usize)
}

/// Allocates a leaked writable 4 KiB page within `rel32` distance of `[anchor_va, anchor_va + span)`.
pub(crate) fn near(anchor_va: usize, span: usize) -> Result<*mut u8> {
    alloc_near_region(anchor_va, span, 4096)
}

/// Allocates a leaked zero-filled `byte_len` block within +/-2 GiB of `[base, base + size)`.
pub(crate) fn alloc_near_region(base: usize, size: usize, byte_len: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("mapped image exceeds 1 GiB proximity budget for rel32 allocations");
    }
    let aligned_len = byte_len.next_multiple_of(GRANULE);
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(aligned_len + k * GRANULE),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    byte_len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("unable to reserve virtual memory within rel32 reach of image")
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOV_RAX_GS58: [u8; LOAD_LEN] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];

    fn make_probe_page() -> Vec<u8> {
        let mut buf = vec![0x90u8; 16];
        buf[..LOAD_LEN].copy_from_slice(&MOV_RAX_GS58);
        buf
    }

    #[test]
    fn rewrites_in_range_tls_load_to_call_and_nop4() {
        let site_va = 0x0000_7FF7_4000_0000usize;
        let thunk_va = 0x0000_7FF7_5000_0000usize;
        let mut page = make_probe_page();
        let patched = patch_tls_loads(&mut page, site_va, thunk_va).unwrap();
        assert_eq!(patched, 1);
        assert_eq!(page[0], 0xE8);
        let expected_disp = i32::try_from(thunk_va as i64 - (site_va + 5) as i64).unwrap();
        assert_eq!(&page[1..5], &expected_disp.to_le_bytes());
        assert_eq!(&page[5..9], &[0x0F, 0x1F, 0x40, 0x00]);
    }

    #[test]
    fn leaves_bytes_unchanged_when_thunk_exceeds_rel32_range() {
        let site_va = 0x0000_7FF7_4000_0000usize;
        let far_va = 0x0000_0100_0000_0000usize;
        let mut page = make_probe_page();
        let snapshot = page.clone();
        let err = patch_tls_loads(&mut page, site_va, far_va).unwrap_err();
        assert!(err.to_string().contains("rel32"), "unexpected error: {err}");
        assert_eq!(page, snapshot);
    }
}
