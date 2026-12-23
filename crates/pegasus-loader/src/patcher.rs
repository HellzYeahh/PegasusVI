//! Runtime x86-64 code patching, function detours, replacements, and call-site hooks.
//!
//! Uses a shared pool of executable relay pages allocated within +/-1.5 GiB of
//! target code so 5-byte `E9 rel32` / `E8 rel32` patches can jump to arbitrary
//! 64-bit Rust hook addresses via an indirect `FF 25 00 00 00 00 <imm64>` relay.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory as win_mem;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const JMP_RIP_IND: [u8; 6] = [0xFF, 0x25, 0x00, 0x00, 0x00, 0x00];
const ABS_JMP_BYTES: usize = JMP_RIP_IND.len() + 8;
const MAX_PROLOGUE_BYTES: usize = 19;
const RELAY_SLOT_BYTES: usize =
    (ABS_JMP_BYTES + MAX_PROLOGUE_BYTES + ABS_JMP_BYTES).next_multiple_of(16);
const PAGE_BYTES: usize = 0x1000;
/// Maximum distance from a target function to reuse an existing relay page
/// (leaves ample headroom inside signed 32-bit displacement for RIP-relative operands).
const POOL_MAX_DIST: usize = 0x6000_0000;

struct RelayPage {
    base_va: usize,
    offset: usize,
}

static RELAY_POOL: Mutex<Vec<RelayPage>> = Mutex::new(Vec::new());

type ByteCount = usize;
type CodeAddr = usize;

/// Errors returned while validating, allocating, or applying runtime code patches.
#[derive(Debug, thiserror::Error)]
pub enum PatchError {
    #[error(
        "invalid patch or prologue length {0} (detours require 5..={MAX_PROLOGUE_BYTES} bytes)"
    )]
    Length(ByteCount),
    #[error("RIP-relative displacement offset {0} extends past displaced prologue")]
    Displacement(ByteCount),
    #[error("unexpected machine code at {0:#x}; build signature mismatch")]
    OtherCode(CodeAddr),
    #[error("failed to reserve near relay memory around {0:#x}")]
    NoRoom(CodeAddr),
    #[error("target address {0:#x} exceeds signed 32-bit relative reach")]
    Reach(CodeAddr),
    #[error("VirtualProtect failed for code range at {0:#x}")]
    Protect(CodeAddr),
}

/// Public alias preserving the legacy error enum name for downstream crates.
pub use PatchError as DetourError;

/// Temporarily switches a memory span to RWX and restores its original protection + flushes icache on drop.
struct WritableCodeSpan {
    addr: usize,
    len: usize,
    prev_prot: u32,
    restore_prot: u32,
    flush_len: usize,
}

impl WritableCodeSpan {
    unsafe fn acquire(
        addr: usize,
        len: usize,
        final_prot: Option<u32>,
        flush_len: usize,
    ) -> Result<Self, DetourError> {
        let mut prev_prot = 0u32;
        // SAFETY: caller guarantees `addr..addr+len` is mapped memory.
        if unsafe {
            win_mem::VirtualProtect(
                addr as *const _,
                len,
                win_mem::PAGE_EXECUTE_READWRITE,
                &mut prev_prot,
            )
        } == 0
        {
            return Err(PatchError::Protect(addr));
        }
        let span = Self {
            restore_prot: final_prot.unwrap_or(prev_prot),
            addr,
            len,
            prev_prot,
            flush_len,
        };
        Ok(span)
    }
}

impl Drop for WritableCodeSpan {
    fn drop(&mut self) {
        let mut ignored = 0u32;
        // SAFETY: restores protection on the span acquired above and flushes icache.
        unsafe {
            let _ = self.prev_prot;
            let start = self.addr as *const _;
            win_mem::VirtualProtect(start, self.len, self.restore_prot, &mut ignored);
            if self.flush_len > 0 {
                FlushInstructionCache(GetCurrentProcess(), self.addr as *const _, self.flush_len);
            }
        }
    }
}

fn calc_rel32(next_ip: usize, dest: usize) -> Result<i32, DetourError> {
    let delta = dest as i64 - next_ip as i64;
    i32::try_from(delta).map_err(|_| DetourError::Reach(dest))
}

fn push_abs_jmp64(out: &mut Vec<u8>, dest: usize) {
    out.extend_from_slice(&JMP_RIP_IND);
    out.extend_from_slice(&(dest as u64).to_le_bytes());
}

fn find_or_alloc_relay_page(
    pool: &mut Vec<RelayPage>,
    near_va: usize,
) -> Result<usize, DetourError> {
    if let Some(idx) = pool.iter().position(|p| {
        p.base_va.abs_diff(near_va) <= POOL_MAX_DIST && p.offset + RELAY_SLOT_BYTES <= PAGE_BYTES
    }) {
        return Ok(idx);
    }
    let raw_page = crate::tls::near(near_va, 0).map_err(|_| DetourError::NoRoom(near_va))?;
    pool.push(RelayPage {
        base_va: raw_page as usize,
        offset: 0,
    });
    Ok(pool.len() - 1)
}

/// Installs a reversible detour at `site_va`, verifying `expected_prologue` bytes first,
/// relocating any RIP-relative 32-bit displacements at offsets `rel_offsets`,
/// publishing the trampoline pointer into `orig_slot`, and routing `site_va` to `hook_va`.
///
/// # Safety
/// `site_va` must point to mapped function entry bytes matching `expected_prologue` with
/// no concurrent execution while patching; `hook_va` must match the target ABI and
/// live for the process duration.
pub unsafe fn install_detour(
    site_va: usize,
    expected_prologue: &[u8],
    rel_offsets: &[usize],
    hook_va: usize,
    orig_slot: &AtomicUsize,
) -> Result<(), PatchError> {
    // SAFETY: forwarded from caller contract.
    unsafe {
        install_detour_in_pool(
            &RELAY_POOL,
            site_va,
            expected_prologue,
            rel_offsets,
            hook_va,
            orig_slot,
        )
    }
}

unsafe fn install_detour_in_pool(
    pool_mutex: &Mutex<Vec<RelayPage>>,
    site_va: usize,
    expected_prologue: &[u8],
    rel_offsets: &[usize],
    hook_va: usize,
    orig_slot: &AtomicUsize,
) -> Result<(), PatchError> {
    let pro_len = expected_prologue.len();
    if !(5..=MAX_PROLOGUE_BYTES).contains(&pro_len) {
        return Err(PatchError::Length(pro_len));
    }
    if let Some(&bad_off) = rel_offsets.iter().find(|&&off| off + 4 > pro_len) {
        return Err(PatchError::Displacement(bad_off));
    }
    // SAFETY: site_va points to mapped code of at least `pro_len` bytes.
    let live_bytes = unsafe { std::slice::from_raw_parts(site_va as *const u8, pro_len) };
    if live_bytes != expected_prologue {
        return Err(PatchError::OtherCode(site_va));
    }

    let mut pool = pool_mutex.lock().unwrap_or_else(|p| p.into_inner());
    let page_idx = find_or_alloc_relay_page(&mut pool, site_va)?;
    let page_va = pool[page_idx].base_va;
    let slot_off = pool[page_idx].offset;
    let relay_va = page_va + slot_off;
    let tramp_va = relay_va + ABS_JMP_BYTES;

    let mut payload = Vec::with_capacity(RELAY_SLOT_BYTES);
    push_abs_jmp64(&mut payload, hook_va);
    payload.extend_from_slice(expected_prologue);
    for &disp_off in rel_offsets {
        let field_pos = ABS_JMP_BYTES + disp_off;
        let orig_disp = i32::from_le_bytes(payload[field_pos..field_pos + 4].try_into().unwrap());
        let abs_operand = (site_va + disp_off + 4).wrapping_add_signed(orig_disp as isize);
        let new_disp = calc_rel32(tramp_va + disp_off + 4, abs_operand)?;
        payload[field_pos..field_pos + 4].copy_from_slice(&new_disp.to_le_bytes());
    }
    push_abs_jmp64(&mut payload, site_va + pro_len);

    let entry_disp = calc_rel32(site_va + 5, relay_va)?;

    // Acquire write access to BOTH target and relay page before modifying either,
    // ensuring any VirtualProtect failure leaves `orig_slot` and pool cursor untouched.
    // SAFETY: target and relay page are valid mapped memory ranges.
    unsafe {
        let target_guard = WritableCodeSpan::acquire(site_va, pro_len, None, pro_len)?;
        {
            let _relay_guard = WritableCodeSpan::acquire(
                page_va,
                PAGE_BYTES,
                Some(win_mem::PAGE_EXECUTE_READ),
                0,
            )?;
            std::ptr::copy_nonoverlapping(payload.as_ptr(), relay_va as *mut u8, payload.len());
            FlushInstructionCache(GetCurrentProcess(), relay_va as *const _, payload.len());
        }

        pool[page_idx].offset = slot_off + RELAY_SLOT_BYTES;
        orig_slot.store(tramp_va, Ordering::Release);

        let dst = std::slice::from_raw_parts_mut(site_va as *mut u8, pro_len);
        dst[0] = 0xE9;
        dst[1..5].copy_from_slice(&entry_disp.to_le_bytes());
        dst[5..].fill(0xCC);
        drop(target_guard);
    }

    tracing::trace!(
        site = format_args!("{site_va:#x}"),
        relay = format_args!("{relay_va:#x}"),
        dest = format_args!("{hook_va:#x}"),
        "installed function detour"
    );
    Ok(())
}

/// Computes a 32-bit relative displacement from `origin + 5` to `dest`, allocating
/// an indirect 64-bit jump relay near `origin` if `dest` is outside +/-2 GiB.
fn encode_rel32_or_relay(origin: usize, dest: usize) -> Result<i32, PatchError> {
    if let Ok(direct) = calc_rel32(origin + 5, dest) {
        return Ok(direct);
    }
    let mut pool = RELAY_POOL.lock().unwrap_or_else(|p| p.into_inner());
    let page_idx = find_or_alloc_relay_page(&mut pool, origin)?;
    let page_va = pool[page_idx].base_va;
    let slot_off = pool[page_idx].offset;
    let relay_va = page_va + slot_off;
    let rel = calc_rel32(origin + 5, relay_va)?;

    let mut relay_code = Vec::with_capacity(ABS_JMP_BYTES);
    push_abs_jmp64(&mut relay_code, dest);

    // SAFETY: relay page is a valid loader-owned executable page.
    unsafe {
        let _guard =
            WritableCodeSpan::acquire(page_va, PAGE_BYTES, Some(win_mem::PAGE_EXECUTE_READ), 0)?;
        std::ptr::copy_nonoverlapping(relay_code.as_ptr(), relay_va as *mut u8, relay_code.len());
        FlushInstructionCache(GetCurrentProcess(), relay_va as *const _, relay_code.len());
    }
    pool[page_idx].offset = slot_off + RELAY_SLOT_BYTES;
    Ok(rel)
}

/// Permanently redirects function entry `site_va` (verified against `expected_entry`) to `hook_va`
/// without preserving a trampoline to the original prologue.
///
/// # Safety
/// Same execution and ABI preconditions as [`detour`].
pub unsafe fn replace(
    site_va: usize,
    expected_entry: &[u8],
    hook_va: usize,
) -> Result<(), PatchError> {
    let pro_len = expected_entry.len();
    if !(5..=MAX_PROLOGUE_BYTES).contains(&pro_len) {
        return Err(PatchError::Length(pro_len));
    }
    // SAFETY: site_va points to mapped code of at least `pro_len` bytes.
    if unsafe { std::slice::from_raw_parts(site_va as *const u8, pro_len) } != expected_entry {
        return Err(PatchError::OtherCode(site_va));
    }
    let disp = encode_rel32_or_relay(site_va, hook_va)?;
    // SAFETY: site_va is mapped code not concurrently executing.
    unsafe {
        let _guard = WritableCodeSpan::acquire(site_va, pro_len, None, pro_len)?;
        let dst = std::slice::from_raw_parts_mut(site_va as *mut u8, pro_len);
        dst[0] = 0xE9;
        dst[1..5].copy_from_slice(&disp.to_le_bytes());
        dst[5..].fill(0xCC);
    }
    tracing::trace!(
        site = format_args!("{site_va:#x}"),
        dest = format_args!("{hook_va:#x}"),
        "installed permanent function replacement"
    );
    Ok(())
}

/// Rewrites a verified 5-byte `call rel32` (`E8 xx xx xx xx`) at `site_va` to invoke `hook_va`.
///
/// # Safety
/// `site_va` must be a mapped 5-byte direct call instruction matching `expected_call` with no active callers.
pub unsafe fn call_site(
    site_va: usize,
    expected_call: &[u8; 5],
    hook_va: usize,
) -> Result<(), PatchError> {
    if expected_call[0] != 0xE8 {
        return Err(PatchError::OtherCode(site_va));
    }
    // SAFETY: site_va points to mapped 5-byte instruction.
    if unsafe { std::slice::from_raw_parts(site_va as *const u8, 5) } != expected_call.as_slice() {
        return Err(PatchError::OtherCode(site_va));
    }
    let disp = encode_rel32_or_relay(site_va, hook_va)?;
    let mut patched = [0xE8u8; 5];
    patched[1..5].copy_from_slice(&disp.to_le_bytes());
    // SAFETY: forwards caller contract to `patch`.
    unsafe { patch(site_va, expected_call, &patched) }
}

/// Reserves `byte_len` zeroed writable bytes within +/-2 GiB of `near_va` (never freed).
pub fn near_data(near_va: usize, byte_len: usize) -> Result<usize, PatchError> {
    crate::tls::alloc_near_region(near_va, 0, byte_len)
        .map(|ptr| ptr as usize)
        .map_err(|_| PatchError::NoRoom(near_va))
}

/// Overwrites `expected` bytes at `site_va` with equal-length `replacement` machine code after verification.
///
/// # Safety
/// `site_va..site_va+expected.len()` must be mapped code not concurrently executing.
pub unsafe fn patch(site_va: usize, expected: &[u8], replacement: &[u8]) -> Result<(), PatchError> {
    let byte_len = expected.len();
    if byte_len == 0 || replacement.len() != byte_len {
        return Err(PatchError::Length(replacement.len()));
    }
    // SAFETY: caller guarantees mapped memory and exclusive patch timing.
    unsafe {
        if std::slice::from_raw_parts(site_va as *const u8, byte_len) != expected {
            return Err(PatchError::OtherCode(site_va));
        }
        let _guard = WritableCodeSpan::acquire(site_va, byte_len, None, byte_len)?;
        std::ptr::copy_nonoverlapping(replacement.as_ptr(), site_va as *mut u8, byte_len);
    }
    Ok(())
}

/// Copies a small position-independent `stub_code` (ending in `ret`) into a near relay slot
/// and replaces `expected` instructions at `site_va` with `call stub` followed by `NOP` padding.
///
/// # Safety
/// `site_va` must hold `expected` whole instructions not concurrently executing; `stub_code` must
/// preserve any live registers expected by code following `site_va + expected.len()`.
pub unsafe fn call_stub(
    site_va: usize,
    expected: &[u8],
    stub_code: &[u8],
) -> Result<(), PatchError> {
    if expected.len() < 5 || expected.len() > MAX_PROLOGUE_BYTES {
        return Err(PatchError::Length(expected.len()));
    }
    if stub_code.len() > RELAY_SLOT_BYTES {
        return Err(PatchError::Length(stub_code.len()));
    }
    let stub_va = {
        let mut pool = RELAY_POOL.lock().unwrap_or_else(|p| p.into_inner());
        let page_idx = find_or_alloc_relay_page(&mut pool, site_va)?;
        let page_va = pool[page_idx].base_va;
        let slot_off = pool[page_idx].offset;
        let dest_va = page_va + slot_off;
        // SAFETY: loader-owned executable relay page.
        unsafe {
            let _guard = WritableCodeSpan::acquire(
                page_va,
                PAGE_BYTES,
                Some(win_mem::PAGE_EXECUTE_READ),
                0,
            )?;
            std::ptr::copy_nonoverlapping(stub_code.as_ptr(), dest_va as *mut u8, stub_code.len());
            FlushInstructionCache(GetCurrentProcess(), dest_va as *const _, stub_code.len());
        }
        pool[page_idx].offset = slot_off + RELAY_SLOT_BYTES;
        dest_va
    };
    let disp = calc_rel32(site_va + 5, stub_va)?;
    let mut call_bytes = vec![0x90u8; expected.len()];
    call_bytes[0] = 0xE8;
    call_bytes[1..5].copy_from_slice(&disp.to_le_bytes());
    // SAFETY: forwards caller contract to `patch`.
    unsafe { patch(site_va, expected, &call_bytes) }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};

    #[test]
    fn failed_target_virtual_protect_leaves_pool_and_original_clean() {
        extern "system" fn noop_hook() {}
        let nops = [0x90u8; 5];

        // SAFETY: exercises Win32 pagefile mapping with read-only view to trigger VirtualProtect failure.
        unsafe {
            let section = win_mem::CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                win_mem::PAGE_READWRITE,
                0,
                PAGE_BYTES as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());

            let rw_view =
                win_mem::MapViewOfFile(section, win_mem::FILE_MAP_WRITE, 0, 0, PAGE_BYTES);
            assert!(!rw_view.Value.is_null());
            std::ptr::copy_nonoverlapping(nops.as_ptr(), rw_view.Value.cast::<u8>(), nops.len());
            assert_ne!(win_mem::UnmapViewOfFile(rw_view), 0);

            let ro_view = win_mem::MapViewOfFile(section, win_mem::FILE_MAP_READ, 0, 0, PAGE_BYTES);
            assert!(!ro_view.Value.is_null());

            let target_va = ro_view.Value as usize;
            let orig_slot = AtomicUsize::new(0);
            let isolated_pool: Mutex<Vec<RelayPage>> = Mutex::new(Vec::new());

            let err = install_detour_in_pool(
                &isolated_pool,
                target_va,
                &nops,
                &[],
                noop_hook as *const () as usize,
                &orig_slot,
            )
            .expect_err("read-only mapped view must reject PAGE_EXECUTE_READWRITE");

            assert!(matches!(err, PatchError::Protect(va) if va == target_va));
            assert_eq!(orig_slot.load(Ordering::Acquire), 0);

            let consumed: usize = isolated_pool.lock().unwrap().iter().map(|p| p.offset).sum();
            assert_eq!(consumed, 0);

            for pg in isolated_pool.into_inner().unwrap() {
                assert_ne!(
                    win_mem::VirtualFree(pg.base_va as *mut _, 0, win_mem::MEM_RELEASE),
                    0
                );
            }
            assert_ne!(win_mem::UnmapViewOfFile(ro_view), 0);
            assert_ne!(CloseHandle(section), 0);
        }
    }

    #[test]
    fn rip_relative_prologue_relocates_and_executes_trampoline() {
        static SAVED_ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn add_bias_hook(arg: u32) -> u32 {
            type TargetSig = extern "system" fn(u32) -> u32;
            // SAFETY: SAVED_ORIG holds the trampoline for `TargetSig`.
            let orig_fn: TargetSig =
                unsafe { std::mem::transmute(SAVED_ORIG.load(Ordering::Acquire)) };
            orig_fn(arg) + 200
        }

        // 0x00: mov eax, dword ptr [rip + 10] (loads u32 at 0x10 = 77)
        // 0x06: add eax, ecx
        // 0x08: ret
        let prologue = [0x8B, 0x05, 0x0A, 0x00, 0x00, 0x00];
        let mut raw_fn = [0u8; 20];
        raw_fn[0..6].copy_from_slice(&prologue);
        raw_fn[6..9].copy_from_slice(&[0x01, 0xC8, 0xC3]);
        raw_fn[16..20].copy_from_slice(&77u32.to_le_bytes());

        // SAFETY: allocates private executable code page, tests baseline and detoured execution, then frees.
        unsafe {
            let code_mem = win_mem::VirtualAlloc(
                std::ptr::null(),
                PAGE_BYTES,
                win_mem::MEM_COMMIT | win_mem::MEM_RESERVE,
                win_mem::PAGE_READWRITE,
            );
            assert!(!code_mem.is_null(), "test code page allocation failed");
            std::ptr::copy_nonoverlapping(raw_fn.as_ptr(), code_mem.cast::<u8>(), raw_fn.len());
            let mut prev = 0u32;
            assert_ne!(
                win_mem::VirtualProtect(
                    code_mem,
                    PAGE_BYTES,
                    win_mem::PAGE_EXECUTE_READ,
                    &mut prev
                ),
                0
            );
            FlushInstructionCache(GetCurrentProcess(), code_mem, raw_fn.len());

            let callable: extern "system" fn(u32) -> u32 = std::mem::transmute(code_mem);
            assert_eq!(callable(13), 90);

            SAVED_ORIG.store(0, Ordering::Release);
            install_detour(
                code_mem as usize,
                &prologue,
                &[2],
                add_bias_hook as *const () as usize,
                &SAVED_ORIG,
            )
            .expect("detour install should succeed");
            assert_ne!(SAVED_ORIG.load(Ordering::Acquire), 0);
            assert_eq!(callable(13), 290);

            assert_ne!(win_mem::VirtualFree(code_mem, 0, win_mem::MEM_RELEASE), 0);
        }
    }
}
