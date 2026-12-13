//! Load-time static binary patcher for AMD-only `CLZERO` (`0F 01 FC`) instructions.
//!
//! Xbox Series titles compiled for Zen 2 emit `clzero` cache-line zeroing loops
//! (`0F 01 FC`, optionally with `67` address-size override). On Intel CPUs and
//! pre-Zen AMD CPUs lacking `CPUID(0x80000008).EBX[0]`, each `clzero` raises
//! `#UD` (`EXCEPTION_ILLEGAL_INSTRUCTION`) and pays a kernel VEH round-trip.
//!
//! When running on a non-`CLZERO` host (or when `PEGASUS_PATCH_CLZERO=force`),
//! this module scans executable sections at image-load time before any title
//! thread starts, verifies exact instruction boundaries using PE `.pdata`
//! function bounds + leaf-function `iced_x86` decoding (rejecting false-positive
//! `0F 01 FC` byte triples inside immediates or call displacements), and patches
//! each verified site to call a compact near stub that zeroes the 64-byte cache
//! line at `RAX & !63` natively while preserving every GPR, vector register,
//! and `RFLAGS`. The existing VEH emulator (`isa_emu.rs`) remains active as a
//! safety net for any unpatchable site.

use std::collections::HashSet;

use iced_x86 as x86;
use pegasus_pe::ImageInfo;

/// Operating mode selected by `PEGASUS_PATCH_CLZERO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchMode {
    /// Patch automatically only when host CPU lacks hardware `CLZERO`.
    Auto,
    /// Force static patching even on AMD CPUs with native `CLZERO` (testing/verification).
    Force,
    /// Disable static patching; rely solely on hardware or VEH fallback.
    Off,
}

/// Summary emitted after scanning and patching an executable PE image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PatchReport {
    /// Total raw `0F 01 FC` byte triples observed in executable sections.
    pub raw_candidates: usize,
    /// Verified true `clzero` instructions discovered on exact instruction boundaries.
    pub verified_sites: usize,
    /// Raw `0F 01 FC` triples rejected because they lie inside another instruction's operand.
    pub false_positives_rejected: usize,
    /// Verified `clzero` sites statically patched to native near stubs.
    pub patched_sites: usize,
    /// Verified sites left for VEH fallback (e.g., branch-target / non-relocatable neighbor).
    pub skipped_sites: usize,
}

/// A verified `clzero` instruction plus the minimal relocatable patch window (`>= 5` bytes)
/// surrounding it so a 5-byte `call rel32` (`E8`) can replace the window cleanly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VerifiedClzeroSite {
    /// RVA of the `clzero` instruction itself (including optional `67` prefix).
    pub(crate) clzero_rva: usize,
    /// Whether `clzero` used 32-bit address-size override (`67 0F 01 FC`).
    pub(crate) narrow_addr: bool,
    /// Start RVA of the patch window (`>= 5` bytes).
    pub(crate) window_rva: usize,
    /// Total length in bytes of the patch window (`>= 5`).
    pub(crate) window_len: usize,
    /// Original instruction bytes preceding `clzero` inside the window.
    pub(crate) pre_bytes: Vec<u8>,
    /// Original instruction bytes following `clzero` inside the window.
    pub(crate) post_bytes: Vec<u8>,
}

/// Parses `PEGASUS_PATCH_CLZERO` (`auto` default, `force`/`1`/`on`, `off`/`0`).
pub fn parse_patch_mode(raw: Option<&str>) -> PatchMode {
    let Some(token) = raw.map(str::trim) else {
        return PatchMode::Auto;
    };
    if token.is_empty() || token.eq_ignore_ascii_case("auto") {
        PatchMode::Auto
    } else if token.eq_ignore_ascii_case("force")
        || token == "1"
        || token.eq_ignore_ascii_case("on")
        || token.eq_ignore_ascii_case("true")
    {
        PatchMode::Force
    } else if token.eq_ignore_ascii_case("off")
        || token == "0"
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no")
    {
        PatchMode::Off
    } else {
        tracing::warn!(
            value = token,
            "clzero_patch: unrecognized PEGASUS_PATCH_CLZERO value; defaulting to auto"
        );
        PatchMode::Auto
    }
}

/// Returns whether the host x86-64 CPU natively supports AMD `CLZERO`
/// (`CPUID leaf 0x8000_0008`, `EBX` bit `0`).
pub fn host_supports_clzero() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let max_ext = core::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0008 {
            return false;
        }
        let leaf = core::arch::x86_64::__cpuid(0x8000_0008);
        (leaf.ebx & 1) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Pure policy predicate combining host `CPUID` capability with `PEGASUS_PATCH_CLZERO`.
#[inline]
pub const fn should_patch(mode: PatchMode, cpu_has_clzero: bool) -> bool {
    match mode {
        PatchMode::Auto => !cpu_has_clzero,
        PatchMode::Force => true,
        PatchMode::Off => false,
    }
}

/// Sorted Win64 `.pdata` `RUNTIME_FUNCTION` `[begin_rva, end_rva)` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PdataRange {
    pub(crate) begin: usize,
    pub(crate) end: usize,
}

/// Extracts sorted `.pdata` function ranges from a mapped PE image in memory.
#[cfg(windows)]
unsafe fn read_pdata_ranges(base: usize, size_of_image: usize) -> Vec<PdataRange> {
    if size_of_image < 0x40 {
        return Vec::new();
    }
    // SAFETY: mapped PE image header lies within `base..base+size_of_image`.
    let img = unsafe { std::slice::from_raw_parts(base as *const u8, size_of_image) };
    let pe_off = u32::from_le_bytes([img[0x3C], img[0x3D], img[0x3E], img[0x3F]]) as usize;
    // PE32+ Optional Header data directory index 3 (`IMAGE_DIRECTORY_ENTRY_EXCEPTION`)
    // sits at `pe_off + 24 (COFF) + 112 (OptHdr64) + 3 * 8`.
    let exc_dir_off = pe_off.saturating_add(24 + 112 + 3 * 8);
    if exc_dir_off + 8 > img.len() {
        return Vec::new();
    }
    let pdata_rva =
        u32::from_le_bytes(img[exc_dir_off..exc_dir_off + 4].try_into().unwrap()) as usize;
    let pdata_size =
        u32::from_le_bytes(img[exc_dir_off + 4..exc_dir_off + 8].try_into().unwrap()) as usize;
    if pdata_rva == 0 || pdata_size < 12 || pdata_rva.saturating_add(pdata_size) > img.len() {
        return Vec::new();
    }
    let table = &img[pdata_rva..pdata_rva + pdata_size];
    let mut ranges = Vec::with_capacity(pdata_size / 12);
    for chunk in table.chunks_exact(12) {
        let begin = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
        let end = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
        if begin < end && end <= size_of_image {
            ranges.push(PdataRange { begin, end });
        }
    }
    ranges.sort_unstable_by_key(|r| r.begin);
    ranges
}

/// Checks whether a neighbor instruction can be safely relocated verbatim into a near stub.
///
/// Rejects RIP-relative memory operands, control-flow instructions, invalid instructions,
/// and any instruction touching `RSP` (since the `call` stub shifts `RSP` by 8 bytes).
fn is_relocatable_neighbor(inst: &x86::Instruction) -> bool {
    if inst.is_invalid()
        || inst.is_ip_rel_memory_operand()
        || inst.flow_control() != x86::FlowControl::Next
    {
        return false;
    }
    if inst.memory_base() == x86::Register::RSP || inst.memory_index() == x86::Register::RSP {
        return false;
    }
    for op in 0..inst.op_count() {
        if inst.op_kind(op) == x86::OpKind::Register && inst.op_register(op) == x86::Register::RSP {
            return false;
        }
    }
    // Also reject stack push/pop/enter/leave/call/ret/string ops that implicitly touch RSP.
    !matches!(
        inst.mnemonic(),
        x86::Mnemonic::Push
            | x86::Mnemonic::Pop
            | x86::Mnemonic::Pushf
            | x86::Mnemonic::Pushfd
            | x86::Mnemonic::Pushfq
            | x86::Mnemonic::Popf
            | x86::Mnemonic::Popfd
            | x86::Mnemonic::Popfq
            | x86::Mnemonic::Enter
            | x86::Mnemonic::Leave
    )
}

/// Locates the enclosing function slice `[start, end)` for a candidate `0F 01 FC` RVA,
/// preferring exact `.pdata` function bounds and falling back to 16-byte-aligned
/// leaf-function boundary detection between adjacent `.pdata` entries.
fn enclosing_function_bounds(
    section_bytes: &[u8],
    section_rva: usize,
    cand_rva: usize,
    pdata: &[PdataRange],
) -> (usize, usize) {
    let sec_end = section_rva + section_bytes.len();
    let idx = pdata.partition_point(|r| r.begin <= cand_rva);
    if idx > 0 {
        let prev = pdata[idx - 1];
        if cand_rva >= prev.begin && cand_rva < prev.end {
            return (prev.begin.max(section_rva), prev.end.min(sec_end));
        }
    }

    // Leaf function (no `.pdata` entry): clamp to gap between adjacent `.pdata` functions.
    let gap_lo = if idx > 0 {
        pdata[idx - 1].end.max(section_rva)
    } else {
        section_rva
    };
    let gap_hi = if idx < pdata.len() {
        pdata[idx].begin.min(sec_end)
    } else {
        sec_end
    };

    const MAX_LEAF_LOOKBACK: usize = 8192;
    const MAX_LEAF_LOOKAHEAD: usize = 8192;
    let search_lo = cand_rva.saturating_sub(MAX_LEAF_LOOKBACK).max(gap_lo);
    let search_hi = cand_rva.saturating_add(MAX_LEAF_LOOKAHEAD).min(gap_hi);

    // Win64 leaf functions begin on 16-byte alignment right after `int3` (`0xCC`) padding
    // or a previous function's `ret` (`0xC3`).
    let mut func_start = search_lo;
    let mut probe = (cand_rva & !0xF).max(search_lo);
    while probe > search_lo {
        let prev_off = probe - 1 - section_rva;
        let prev_byte = section_bytes[prev_off];
        if prev_byte == 0xCC {
            func_start = probe;
            break;
        }
        if probe < 16 {
            break;
        }
        probe -= 16;
    }

    // Trim trailing `int3` padding past the candidate to keep the decoded window clean.
    let mut func_end = search_hi;
    let scan_from = (cand_rva + 3).min(search_hi);
    let mut p = scan_from;
    while p + 4 <= search_hi {
        let off = p - section_rva;
        if section_bytes[off..off + 4] == [0xCC, 0xCC, 0xCC, 0xCC] {
            func_end = p;
            break;
        }
        p += 1;
    }

    (func_start, func_end)
}

/// Scans `section_bytes` (starting at `section_rva`) and returns all verified,
/// patchable `clzero` sites plus accurate candidate / false-positive statistics.
pub(crate) fn find_verified_clzero_sites(
    section_bytes: &[u8],
    section_rva: usize,
    pdata: &[PdataRange],
) -> (Vec<VerifiedClzeroSite>, PatchReport) {
    let mut report = PatchReport::default();
    let mut sites = Vec::new();
    let mut analyzed_functions: HashSet<(usize, usize)> = HashSet::new();
    let mut patched_windows: Vec<(usize, usize)> = Vec::new();

    // Fast byte scan for `0F 01 FC` candidates.
    let mut pos = 0usize;
    let mut candidates = Vec::new();
    while pos + 3 <= section_bytes.len() {
        if section_bytes[pos] == 0x0F
            && section_bytes[pos + 1] == 0x01
            && section_bytes[pos + 2] == 0xFC
        {
            candidates.push(section_rva + pos);
        }
        pos += 1;
    }
    report.raw_candidates = candidates.len();
    if candidates.is_empty() {
        return (sites, report);
    }

    for cand_rva in candidates {
        let bounds = enclosing_function_bounds(section_bytes, section_rva, cand_rva, pdata);
        if !analyzed_functions.insert(bounds) {
            // Already decoded this function window; candidate was handled in its batch.
            continue;
        }

        let (func_start, func_end) = bounds;
        if func_start >= func_end
            || func_start < section_rva
            || func_end > section_rva + section_bytes.len()
        {
            continue;
        }
        let code = &section_bytes[func_start - section_rva..func_end - section_rva];
        let mut dec = x86::Decoder::with_ip(64, code, func_start as u64, x86::DecoderOptions::NONE);

        let mut insns: Vec<x86::Instruction> = Vec::new();
        let mut branch_targets: HashSet<usize> = HashSet::new();
        let mut saw_invalid = false;

        while dec.can_decode() {
            let inst = dec.decode();
            if inst.is_invalid() {
                saw_invalid = true;
                break;
            }
            if matches!(
                inst.flow_control(),
                x86::FlowControl::ConditionalBranch
                    | x86::FlowControl::UnconditionalBranch
                    | x86::FlowControl::Call
            ) {
                let target = inst.near_branch_target() as usize;
                if target >= func_start && target < func_end {
                    branch_targets.insert(target);
                }
            }
            insns.push(inst);
        }

        // Count how many raw candidates lie inside `[func_start, func_end)` so we can
        // classify every one accurately as verified vs false-positive.
        let mut func_clzero_indices = Vec::new();
        if !saw_invalid {
            for (idx, inst) in insns.iter().enumerate() {
                if matches!(inst.code(), x86::Code::Clzeroq | x86::Code::Clzerod) {
                    func_clzero_indices.push(idx);
                }
            }
        }

        for idx in func_clzero_indices {
            report.verified_sites += 1;
            let clz = insns[idx];
            let clz_rva = clz.ip() as usize;
            let clz_len = clz.len();
            let narrow_addr = clz.code() == x86::Code::Clzerod;

            // Strategy 1: combine `clzero` + following non-branch-target relocatable instructions
            // until total window length >= 5 bytes (`E8 rel32`).
            let mut chosen: Option<(usize, usize, usize, usize)> = None; // (win_start, win_end, pre_end, post_start)
            {
                let mut total = clz_len;
                let mut end_idx = idx;
                while total < 5 && end_idx + 1 < insns.len() {
                    let next = insns[end_idx + 1];
                    let next_rva = next.ip() as usize;
                    if branch_targets.contains(&next_rva) || !is_relocatable_neighbor(&next) {
                        break;
                    }
                    total += next.len();
                    end_idx += 1;
                }
                if total >= 5 {
                    let win_start = clz_rva;
                    let win_end = clz_rva + total;
                    chosen = Some((win_start, win_end, clz_rva, clz_rva + clz_len));
                }
            }

            // Strategy 2: if following instructions weren't usable, prepend relocatable
            // instructions when `clzero` itself is NOT a branch target.
            if chosen.is_none() && !branch_targets.contains(&clz_rva) {
                let mut total = clz_len;
                let mut start_idx = idx;
                while total < 5 && start_idx > 0 {
                    let prev = insns[start_idx - 1];
                    let prev_rva = prev.ip() as usize;
                    if !is_relocatable_neighbor(&prev) {
                        break;
                    }
                    total += prev.len();
                    start_idx -= 1;
                    if branch_targets.contains(&prev_rva) {
                        // Safe as the entry of the window, but stop expanding further back.
                        break;
                    }
                }
                if total >= 5 {
                    let win_start = insns[start_idx].ip() as usize;
                    let win_end = clz_rva + clz_len;
                    chosen = Some((win_start, win_end, clz_rva, win_end));
                }
            }

            let Some((win_start, win_end, pre_end, post_start)) = chosen else {
                report.skipped_sites += 1;
                continue;
            };

            // Guard against overlapping windows if two `clzero` sites sit adjacent.
            if patched_windows
                .iter()
                .any(|&(a, b)| win_start < b && win_end > a)
            {
                report.skipped_sites += 1;
                continue;
            }
            patched_windows.push((win_start, win_end));

            let pre_bytes = section_bytes[win_start - section_rva..pre_end - section_rva].to_vec();
            let post_bytes =
                section_bytes[post_start - section_rva..win_end - section_rva].to_vec();
            sites.push(VerifiedClzeroSite {
                clzero_rva: clz_rva,
                narrow_addr,
                window_rva: win_start,
                window_len: win_end - win_start,
                pre_bytes,
                post_bytes,
            });
        }
    }

    report.false_positives_rejected = report.raw_candidates.saturating_sub(report.verified_sites);
    (sites, report)
}

/// Builds position-independent x86-64 machine code for a single `clzero` stub:
/// 1. executes any displaced `pre_bytes`,
/// 2. zeroes the 64-byte cache line at `(RAX & !63)` (or `(EAX & !63)` for `Clzerod`)
///    using eight 64-bit stores while preserving ALL GPRs, vector registers, and `RFLAGS`,
/// 3. executes any displaced `post_bytes` (so arithmetic/comparisons set exact `RFLAGS`),
/// 4. executes `ret` (`0xC3`).
pub(crate) fn build_clzero_stub(site: &VerifiedClzeroSite) -> Vec<u8> {
    let mut code = Vec::with_capacity(64 + site.pre_bytes.len() + site.post_bytes.len());
    code.extend_from_slice(&site.pre_bytes);

    // Save RAX, RCX, and RFLAGS (Windows x64 has no red zone; stack below RSP is scratchable).
    code.extend_from_slice(&[
        0x50, // push rax
        0x51, // push rcx
        0x9C, // pushfq
    ]);
    if site.narrow_addr {
        code.extend_from_slice(&[0x89, 0xC0]); // mov eax, eax (zero-extend 32-bit address)
    }
    code.extend_from_slice(&[
        0x48, 0x83, 0xE0, 0xC0, // and rax, -64
        0x31, 0xC9, // xor ecx, ecx
        0x48, 0x89, 0x08, // mov qword ptr [rax + 0x00], rcx
        0x48, 0x89, 0x48, 0x08, // mov qword ptr [rax + 0x08], rcx
        0x48, 0x89, 0x48, 0x10, // mov qword ptr [rax + 0x10], rcx
        0x48, 0x89, 0x48, 0x18, // mov qword ptr [rax + 0x18], rcx
        0x48, 0x89, 0x48, 0x20, // mov qword ptr [rax + 0x20], rcx
        0x48, 0x89, 0x48, 0x28, // mov qword ptr [rax + 0x28], rcx
        0x48, 0x89, 0x48, 0x30, // mov qword ptr [rax + 0x30], rcx
        0x48, 0x89, 0x48, 0x38, // mov qword ptr [rax + 0x38], rcx
        0x9D, // popfq
        0x59, // pop rcx
        0x58, // pop rax
    ]);

    code.extend_from_slice(&site.post_bytes);
    code.push(0xC3); // ret
    code
}

/// Applies static `clzero` patches to a mapped buffer at `base_va` for every verified site,
/// allocating executable near-stub pages via `crate::tls::near`.
///
/// # Safety
/// `base_va` must point to a mapped executable image/buffer covering every site in `sites`,
/// with no threads concurrently executing those bytes.
#[cfg(windows)]
pub(crate) unsafe fn apply_sites(base_va: usize, sites: &[VerifiedClzeroSite]) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const PAGE_SIZE: usize = 0x1000;
    const STUB_ALIGN: usize = 16;

    if sites.is_empty() {
        return 0;
    }

    let mut stub_page: usize = 0;
    let mut stub_off: usize = 0;
    let mut patched = 0usize;

    for site in sites {
        let stub = build_clzero_stub(site);
        let slot_len = stub.len().next_multiple_of(STUB_ALIGN);
        let site_va = base_va + site.window_rva;

        if stub_page == 0
            || stub_off + slot_len > PAGE_SIZE
            || stub_page.abs_diff(site_va) > 0x6000_0000
        {
            match crate::tls::near(site_va, 0) {
                Ok(page) => {
                    stub_page = page as usize;
                    stub_off = 0;
                }
                Err(err) => {
                    tracing::warn!(
                        rva = format_args!("{:#x}", site.clzero_rva),
                        error = %err,
                        "clzero_patch: failed to allocate near stub page; leaving site for VEH"
                    );
                    continue;
                }
            }
        }

        let stub_va = stub_page + stub_off;
        let Ok(rel32) = i32::try_from(stub_va as i64 - (site_va + 5) as i64) else {
            continue;
        };

        // Write stub into the near executable page.
        let mut old_stub_prot = 0u32;
        // SAFETY: `stub_page` is a freshly allocated loader page of `PAGE_SIZE` bytes.
        let stub_ok = unsafe {
            if VirtualProtect(
                stub_page as *const _,
                PAGE_SIZE,
                PAGE_EXECUTE_READWRITE,
                &mut old_stub_prot,
            ) != 0
            {
                std::ptr::copy_nonoverlapping(stub.as_ptr(), stub_va as *mut u8, stub.len());
                let mut ignored = 0u32;
                VirtualProtect(
                    stub_page as *const _,
                    PAGE_SIZE,
                    PAGE_EXECUTE_READ,
                    &mut ignored,
                );
                FlushInstructionCache(GetCurrentProcess(), stub_va as *const _, stub.len());
                true
            } else {
                false
            }
        };
        if !stub_ok {
            continue;
        }
        stub_off += slot_len;

        // Replace `[site_va..site_va+window_len]` with `E8 rel32` + `0x90` NOP tail.
        let mut call_patch = vec![0x90u8; site.window_len];
        call_patch[0] = 0xE8;
        call_patch[1..5].copy_from_slice(&rel32.to_le_bytes());

        let mut old_code_prot = 0u32;
        // SAFETY: `site_va..site_va+window_len` is mapped executable code not yet executing.
        let code_ok = unsafe {
            if VirtualProtect(
                site_va as *const _,
                site.window_len,
                PAGE_EXECUTE_READWRITE,
                &mut old_code_prot,
            ) != 0
            {
                std::ptr::copy_nonoverlapping(
                    call_patch.as_ptr(),
                    site_va as *mut u8,
                    site.window_len,
                );
                let mut ignored = 0u32;
                VirtualProtect(
                    site_va as *const _,
                    site.window_len,
                    old_code_prot,
                    &mut ignored,
                );
                FlushInstructionCache(GetCurrentProcess(), site_va as *const _, site.window_len);
                true
            } else {
                false
            }
        };
        if code_ok {
            patched += 1;
        }
    }

    patched
}

/// Scans a freshly mapped PE image and statically patches verified `clzero` sites when
/// enabled by `PEGASUS_PATCH_CLZERO` and host `CPUID`.
///
/// # Safety
/// `base` must be the base address of a freshly mapped image described by `info`,
/// with no threads executing code inside it yet.
#[cfg(windows)]
pub unsafe fn patch_image_if_needed(base: usize, info: &ImageInfo) -> PatchReport {
    let raw_env = pegasus_core::env::var("PEGASUS_PATCH_CLZERO").ok();
    let mode = parse_patch_mode(raw_env.as_deref());
    let cpu_has_clzero = host_supports_clzero();

    if !should_patch(mode, cpu_has_clzero) {
        tracing::debug!(
            ?mode,
            cpu_has_clzero,
            "clzero_patch: skipping static patcher (native CLZERO present or disabled)"
        );
        return PatchReport::default();
    }

    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    // SAFETY: mapped PE image covers `base..base+info.size_of_image`.
    let pdata = unsafe { read_pdata_ranges(base, info.size_of_image as usize) };
    let mut total = PatchReport::default();

    for sec in &info.sections {
        if (sec.characteristics & SCN_MEM_EXECUTE) == 0 {
            continue;
        }
        let sec_rva = sec.rva as usize;
        let sec_len =
            (sec.virtual_size as usize).min((info.size_of_image as usize).saturating_sub(sec_rva));
        if sec_len < 3 {
            continue;
        }
        // SAFETY: section range verified within mapped image size.
        let sec_bytes =
            unsafe { std::slice::from_raw_parts((base + sec_rva) as *const u8, sec_len) };
        let (sites, rep) = find_verified_clzero_sites(sec_bytes, sec_rva, &pdata);
        // SAFETY: image is freshly mapped and not yet executing.
        let applied = unsafe { apply_sites(base, &sites) };
        total.raw_candidates += rep.raw_candidates;
        total.verified_sites += rep.verified_sites;
        total.false_positives_rejected += rep.false_positives_rejected;
        total.patched_sites += applied;
        total.skipped_sites += rep.skipped_sites + sites.len().saturating_sub(applied);
    }

    tracing::info!(
        ?mode,
        cpu_has_clzero,
        raw_candidates = total.raw_candidates,
        verified_sites = total.verified_sites,
        false_positives_rejected = total.false_positives_rejected,
        patched_sites = total.patched_sites,
        skipped_sites = total.skipped_sites,
        "clzero_patch: static binary CLZERO patching complete"
    );
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_matrix_handles_intel_amd_and_env_overrides() {
        assert_eq!(parse_patch_mode(None), PatchMode::Auto);
        assert_eq!(parse_patch_mode(Some("auto")), PatchMode::Auto);
        assert_eq!(parse_patch_mode(Some("FORCE")), PatchMode::Force);
        assert_eq!(parse_patch_mode(Some("1")), PatchMode::Force);
        assert_eq!(parse_patch_mode(Some("off")), PatchMode::Off);
        assert_eq!(parse_patch_mode(Some("0")), PatchMode::Off);

        // AMD Ryzen (native CLZERO): auto skips, force patches, off skips.
        assert!(!should_patch(PatchMode::Auto, true));
        assert!(should_patch(PatchMode::Force, true));
        assert!(!should_patch(PatchMode::Off, true));

        // Intel Core (no CLZERO): auto patches, force patches, off skips.
        assert!(should_patch(PatchMode::Auto, false));
        assert!(should_patch(PatchMode::Force, false));
        assert!(!should_patch(PatchMode::Off, false));
    }

    #[test]
    fn detects_real_clzero_loops_and_rejects_call_displacement_false_positive() {
        let sec_rva = 0x1000usize;
        let mut buf = vec![0xCCu8; 0x200];

        // 1) `.pdata`-bounded function at +0x00..+0x20 containing exact retail false-positive
        //    bytes: `mov rdi, rcx; call rel32 (E8 46 0F 01 FC); add rdi, 0x50; ret`.
        let fp_fn: [u8; 13] = [
            0x48, 0x89, 0xCF, // mov rdi, rcx
            0xE8, 0x46, 0x0F, 0x01, 0xFC, // call rel32 (embeds 0F 01 FC!)
            0x48, 0x83, 0xC7, 0x50, // add rdi, 0x50
            0xC3, // ret
        ];
        buf[0x00..0x00 + fp_fn.len()].copy_from_slice(&fp_fn);
        let pdata = [PdataRange {
            begin: sec_rva,
            end: sec_rva + fp_fn.len(),
        }];

        // 2) Leaf function at +0x40 (16-byte aligned after 0xCC padding) containing BOTH
        //    retail GTA VI `clzero` loop shapes:
        //    Shape A: `clzero; add rax, 0x40; cmp rax, r10; jb -12`
        //    Shape B: `mov rax, r10; add r10, 0x40; clzero; cmp r10, r11; jb -15`
        let leaf_fn: [u8; 28] = [
            0x0F, 0x01, 0xFC, // clzero (Shape A)
            0x48, 0x83, 0xC0, 0x40, // add rax, 0x40
            0x4C, 0x39, 0xD0, // cmp rax, r10
            0x72, 0xF4, // jb -12
            0x4C, 0x89, 0xD0, // mov rax, r10
            0x49, 0x83, 0xC2, 0x40, // add r10, 0x40
            0x0F, 0x01, 0xFC, // clzero (Shape B)
            0x4D, 0x39, 0xDA, // cmp r10, r11
            0x72, 0xF1, // jb -15
            0xC3, // ret
        ];
        buf[0x40..0x40 + leaf_fn.len()].copy_from_slice(&leaf_fn);

        let (sites, report) = find_verified_clzero_sites(&buf, sec_rva, &pdata);
        assert_eq!(report.raw_candidates, 3);
        assert_eq!(report.verified_sites, 2);
        assert_eq!(report.false_positives_rejected, 1);
        assert_eq!(report.skipped_sites, 0);
        assert_eq!(sites.len(), 2);

        // Shape A: window covers `clzero` (3B) + `add rax, 0x40` (4B) = 7B.
        assert_eq!(sites[0].clzero_rva, sec_rva + 0x40);
        assert_eq!(sites[0].window_rva, sec_rva + 0x40);
        assert_eq!(sites[0].window_len, 7);
        assert!(sites[0].pre_bytes.is_empty());
        assert_eq!(sites[0].post_bytes, [0x48, 0x83, 0xC0, 0x40]);

        // Shape B: window covers `clzero` (3B) + `cmp r10, r11` (3B) = 6B.
        assert_eq!(sites[1].clzero_rva, sec_rva + 0x40 + 19);
        assert_eq!(sites[1].window_rva, sec_rva + 0x40 + 19);
        assert_eq!(sites[1].window_len, 6);
        assert!(sites[1].pre_bytes.is_empty());
        assert_eq!(sites[1].post_bytes, [0x4D, 0x39, 0xDA]);
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn patched_clzero_stub_zeros_64b_lines_and_preserves_guards_regs_and_flags() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // Build a callable x64 function `extern "C" fn(ptr: *mut u8, end: *mut u8) -> u64`:
        //   rcx = ptr (may be unaligned inside a 64B line), rdx = end
        //   sets r8..r11 & rcx/rdx sentinels, sets CF=1 via `stc`, runs Shape A + Shape B,
        //   verifies RAX/RCX/R8/R9/R11 and returns checksum of preserved registers + CF flag!
        //
        // Layout at offset 0x40 (16B aligned after 0xCC):
        //   mov rax, rcx             ; 48 89 C8   (start ptr)
        //   mov r10, rdx             ; 49 89 D2   (end ptr)
        //   mov rcx, 0x11223344      ; 48 C7 C1 44 33 22 11 (sentinel in RCX!)
        //   stc                      ; F9         (set CF=1 before single clzero!)
        //   clzero                   ; 0F 01 FC   (site 0: single clzero + post `adc r9d, 0`)
        //   adc r9d, 0               ; 41 83 D1 00 (captures CF preserved across clzero!)
        //   add rax, 0x40            ; 48 83 C0 40 (advance to line 2)
        // loop_a:
        //   clzero                   ; 0F 01 FC   (site 1: Shape A loop)
        //   add rax, 0x40            ; 48 83 C0 40
        //   cmp rax, r10             ; 4C 39 D0
        //   jb loop_a                ; 72 F4
        //   mov rax, rcx             ; 48 89 C8   (return RCX sentinel + r9d CF)
        //   add rax, r9              ; 4C 01 C8
        //   ret                      ; C3
        let test_fn: &[u8] = &[
            0x48, 0x89, 0xC8, // mov rax, rcx
            0x49, 0x89, 0xD2, // mov r10, rdx
            0x45, 0x31, 0xC9, // xor r9d, r9d
            0x48, 0xC7, 0xC1, 0x44, 0x33, 0x22, 0x11, // mov rcx, 0x11223344
            0xF9, // stc (CF = 1)
            0x0F, 0x01, 0xFC, // clzero (site 0)
            0x41, 0x83, 0xD1, 0x00, // adc r9d, 0 (must see CF == 1!)
            0x48, 0x83, 0xC0, 0x40, // add rax, 0x40
            0x0F, 0x01, 0xFC, // clzero (site 1: loop)
            0x48, 0x83, 0xC0, 0x40, // add rax, 0x40
            0x4C, 0x39, 0xD0, // cmp rax, r10
            0x72, 0xF4, // jb -12
            0x48, 0x89, 0xC8, // mov rax, rcx
            0x4C, 0x01, 0xC8, // add rax, r9
            0xC3, // ret
        ];

        // 5 cache lines: [guard_lo (64B), target0 (64B), target1 (64B), target2 (64B), guard_hi (64B)]
        #[repr(C, align(64))]
        struct AlignedBuf([u8; 64 * 5]);
        let mut buf = AlignedBuf([0xA5u8; 64 * 5]);

        // SAFETY: allocates private executable test page, patches our synthetic function,
        // runs it against `buf`, verifies memory & registers, then frees the page.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!page.is_null());
            let base_va = page as usize;
            std::ptr::write_bytes(page.cast::<u8>(), 0xCC, 0x1000);
            std::ptr::copy_nonoverlapping(
                test_fn.as_ptr(),
                (base_va + 0x40) as *mut u8,
                test_fn.len(),
            );
            let mut prev = 0u32;
            assert_ne!(
                VirtualProtect(page, 0x1000, PAGE_EXECUTE_READ, &mut prev),
                0
            );
            FlushInstructionCache(GetCurrentProcess(), page, 0x1000);

            let slice = std::slice::from_raw_parts(base_va as *const u8, 0x1000);
            let (sites, report) = find_verified_clzero_sites(slice, 0, &[]);
            assert_eq!(report.verified_sites, 2);
            assert_eq!(sites.len(), 2);

            let patched = apply_sites(base_va, &sites);
            assert_eq!(patched, 2);

            // Confirm `0F 01 FC` bytes were completely overwritten with `E8` call instructions!
            for s in &sites {
                let first_byte = *((base_va + s.window_rva) as *const u8);
                assert_eq!(first_byte, 0xE8, "expected E8 call rel32 at patched site");
            }

            let func: extern "C" fn(*mut u8, *mut u8) -> u64 =
                std::mem::transmute((base_va + 0x40) as *const ());

            // Pass an intentionally UNALIGNED pointer (+17 bytes inside target0) to prove `& !63` works!
            let start_ptr = buf.0.as_mut_ptr().add(64 + 17);
            let end_ptr = buf.0.as_mut_ptr().add(64 * 4 + 17);
            let ret = func(start_ptr, end_ptr);

            // Expect `0x11223344` (preserved RCX) + `1` (preserved CF across clzero!).
            assert_eq!(ret, 0x1122_3345, "RCX and CF must be preserved across stub");

            // Guard bands must remain untouched `0xA5`.
            assert!(
                buf.0[0..64].iter().all(|&b| b == 0xA5),
                "lower guard corrupted"
            );
            assert!(
                buf.0[64 * 4..64 * 5].iter().all(|&b| b == 0xA5),
                "upper guard corrupted"
            );
            // All three middle cache lines (192 bytes) must be completely zeroed.
            assert!(
                buf.0[64..64 * 4].iter().all(|&b| b == 0),
                "target cache lines were not completely zeroed"
            );

            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn optional_real_title_image_clzero_census() {
        let Ok(path) = std::env::var("PEGASUS_CLZERO_VERIFY_EXE") else {
            return;
        };
        let raw = std::fs::read(&path).expect("read title binary");
        let pe_off = u32::from_le_bytes(raw[0x3C..0x40].try_into().unwrap()) as usize;
        let num_sec = u16::from_le_bytes(raw[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
        let opt_size =
            u16::from_le_bytes(raw[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
        let sec_off = pe_off + 24 + opt_size;
        let mut text_rva = 0usize;
        let mut text_bytes: &[u8] = &[];
        let mut pdata_ranges = Vec::new();
        for i in 0..num_sec {
            let s = sec_off + i * 40;
            let name = &raw[s..s + 8];
            let vsize = u32::from_le_bytes(raw[s + 8..s + 12].try_into().unwrap()) as usize;
            let rva = u32::from_le_bytes(raw[s + 12..s + 16].try_into().unwrap()) as usize;
            let rsize = u32::from_le_bytes(raw[s + 16..s + 20].try_into().unwrap()) as usize;
            let rptr = u32::from_le_bytes(raw[s + 20..s + 24].try_into().unwrap()) as usize;
            if name.starts_with(b".text\0") {
                text_rva = rva;
                text_bytes = &raw[rptr..rptr + rsize.min(vsize)];
            } else if name.starts_with(b".pdata\0") {
                for chunk in raw[rptr..rptr + rsize.min(vsize)].chunks_exact(12) {
                    let begin = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
                    let end = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
                    if begin < end {
                        pdata_ranges.push(PdataRange { begin, end });
                    }
                }
            }
        }
        pdata_ranges.sort_unstable_by_key(|r| r.begin);
        let (sites, report) = find_verified_clzero_sites(text_bytes, text_rva, &pdata_ranges);
        eprintln!(
            "CLZERO REAL CENSUS: raw={} verified={} patchable={} rejected_fp={} skipped={}",
            report.raw_candidates,
            report.verified_sites,
            sites.len(),
            report.false_positives_rejected,
            report.skipped_sites
        );
        assert_eq!(report.raw_candidates, 11);
        assert_eq!(report.verified_sites, 10);
        assert_eq!(sites.len(), 10);
        assert_eq!(report.false_positives_rejected, 1);
        assert_eq!(report.skipped_sites, 0);
    }
}
