//! Static data table relocation out of a mapped PE32+ image.
//!
//! Expands fixed-size global arrays in `.data` by copying their initial contents
//! into a newly allocated zero-extended block within +/-2 GiB of the image,
//! preserving address alignment modulo 64 bytes, and retargeting every verified
//! RIP-relative instruction displacement across executable sections.

use std::ops::Range as ByteRange;

use iced_x86::{Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;

type ImageRva = u32;
type ByteLen = u32;
type SiteCount = u32;
type RangeIdx = usize;
type AllocBytes = usize;
type DispFieldEntry = (u32, i32);

/// Descriptor for one static data region in the mapped title image to relocate.
#[derive(Clone, Copy, Debug)]
pub struct RelocRegion {
    /// Original RVA inside the mapped PE image.
    pub rva: ImageRva,
    /// Original byte length inside `.data`.
    pub len: ByteLen,
    /// Target allocation size in bytes (`>= len`; extra trailing bytes are zeroed).
    pub room: ByteLen,
    /// Expected number of RIP-relative instruction references in the verified build.
    pub sites: SiteCount,
    /// Additional instruction RVAs addressing this range indirectly outside `[rva, rva + len)`.
    pub extra: &'static [ImageRva],
    /// Direct 32-bit displacement field RVAs `(field_rva, expected_disp)` for register-based accesses.
    pub fields: &'static [DispFieldEntry],
}

/// Public alias preserving the legacy descriptor name for callers.
pub type Moved = RelocRegion;

/// Failure modes for PE header inspection, reference verification, or relocation.
#[derive(Debug, thiserror::Error)]
pub enum RelocError {
    #[error("unable to parse PE32+ headers of mapped image")]
    Headers, // PE32+ signature or optional header mismatch
    #[error("range {0} (image+{1:#x}) matched {2} sites instead of expected {3}")]
    Sites(RangeIdx, ImageRva, SiteCount, SiteCount),
    #[error("relocated 64-bit pointer at image+{0:#x} targets range {1}")]
    Pointer(ImageRva, RangeIdx),
    #[error("base-relative displacement at image+{0:#x} aliases range {1}")]
    ImageRelative(ImageRva, RangeIdx),
    #[error("explicit extra site at image+{0:#x} for range {1} failed validation")]
    Extra(ImageRva, RangeIdx),
    #[error("unable to reserve {0:#x} bytes within rel32 distance of image")]
    NoRoom(AllocBytes),
    #[error("relocated target out of signed 32-bit displacement range from image+{0:#x}")]
    Reach(ImageRva),
    #[error("VirtualProtect failed for executable section at image+{0:#x}")]
    Protect(ImageRva),
}

/// Public alias preserving the legacy relocation error enum name.
pub use RelocError as MoveError;

/// One validated 32-bit displacement field in code targeting a relocated range.
#[derive(Clone, Copy, Debug)]
pub struct PatchFieldSite {
    pub field: ImageRva,
    pub range: RangeIdx,
}

/// Public alias preserving the legacy patch-site struct name.
pub type Site = PatchFieldSite;

struct MappedPeMetadata {
    exec_sections: Vec<ByteRange<u32>>,
    pdata_funcs: Vec<(u32, u32)>,
    dir64_relocs: Vec<u32>,
}

/// Reads executable section ranges, sorted `.pdata` function bounds, and
/// `IMAGE_REL_BASED_DIR64` relocation offsets from a live mapped PE32+ image.
unsafe fn parse_pe_metadata(image_base: usize) -> Option<MappedPeMetadata> {
    // SAFETY: caller guarantees `image_base` points to a mapped PE32+ module.
    unsafe {
        let rd16 = |off: usize| ((image_base + off) as *const u16).read_unaligned();
        let rd32 = |off: usize| ((image_base + off) as *const u32).read_unaligned();

        if rd16(0) != 0x5A4D {
            return None;
        }
        let nt_off = rd32(0x3C) as usize;
        if rd32(nt_off) != 0x4550 || rd16(nt_off + 24) != 0x20B {
            return None;
        }
        let num_secs = rd16(nt_off + 6) as usize;
        let opt_off = nt_off + 24;
        let sec_table_off = opt_off + rd16(nt_off + 20) as usize;
        let data_dir = |idx: usize| {
            let entry = opt_off + 112 + idx * 8;
            (rd32(entry), rd32(entry + 4))
        };

        let mut exec_sections = Vec::new();
        for idx in 0..num_secs {
            let hdr = sec_table_off + idx * 40;
            let chars = rd32(hdr + 36);
            if chars & 0x2000_0000 != 0 {
                let va = rd32(hdr + 12);
                let vsz = rd32(hdr + 8);
                exec_sections.push(va..va.saturating_add(vsz));
            }
        }

        let (exc_rva, exc_sz) = data_dir(3);
        let pdata_count = exc_sz as usize / 12;
        let mut pdata_funcs = Vec::with_capacity(pdata_count);
        for idx in 0..pdata_count {
            let entry = exc_rva as usize + idx * 12;
            let start = rd32(entry);
            let finish = rd32(entry + 4);
            if start < finish {
                pdata_funcs.push((start, finish));
            }
        }
        pdata_funcs.sort_unstable();

        let (reloc_rva, reloc_sz) = data_dir(5);
        let mut dir64_relocs = Vec::new();
        let mut cursor = reloc_rva as usize;
        let limit = cursor + reloc_sz as usize;
        while cursor + 8 <= limit {
            let page_rva = rd32(cursor);
            let blk_len = rd32(cursor + 4) as usize;
            if blk_len < 8 {
                break;
            }
            let mut item = cursor + 8;
            while item + 2 <= cursor + blk_len {
                let raw_entry = rd16(item);
                if (raw_entry >> 12) == 10 {
                    dir64_relocs.push(page_rva + u32::from(raw_entry & 0x0FFF));
                }
                item += 2;
            }
            cursor += blk_len;
        }

        Some(MappedPeMetadata {
            exec_sections,
            pdata_funcs,
            dir64_relocs,
        })
    }
}

fn find_containing_range(sorted_ranges: &[(u32, u32, usize)], target_rva: u32) -> Option<usize> {
    let pos = sorted_ranges.partition_point(|&(start, _, _)| start <= target_rva);
    let &(start, len, orig_idx) = sorted_ranges.get(pos.checked_sub(1)?)?;
    if target_rva - start < len {
        Some(orig_idx)
    } else {
        None
    }
}

unsafe fn scan_decoded_region(
    image_base: usize,
    start_rva: u32,
    end_rva: u32,
    mut visit: impl FnMut(&Instruction, &Decoder<'_>),
) {
    // SAFETY: caller guarantees `[start_rva, end_rva)` lies inside a mapped code section.
    let raw = unsafe {
        std::slice::from_raw_parts(
            (image_base + start_rva as usize) as *const u8,
            (end_rva - start_rva) as usize,
        )
    };
    let mut off = 0usize;
    let mut inst = Instruction::default();
    while off < raw.len() {
        if raw[off] == 0xCC {
            off += 1;
            continue;
        }
        let ip = (image_base + start_rva as usize + off) as u64;
        let mut dec = Decoder::with_ip(64, &raw[off..], ip, DecoderOptions::NONE);
        let mut advanced = 0usize;
        while dec.can_decode() {
            dec.decode_out(&mut inst);
            if inst.is_invalid() {
                break;
            }
            visit(&inst, &dec);
            advanced = dec.position();
        }
        off += advanced.max(1);
    }
}

/// Scans executable sections of `base` to locate and verify every instruction reference
/// targeting `moved`, returning all patch sites, the spanned RVA bounds, and code sections.
///
/// # Safety
/// `base` must point to a mapped PE32+ image.
pub unsafe fn search(
    base: usize,
    moved: &[Moved],
) -> Result<(Vec<Site>, u32, u32, Vec<ByteRange<u32>>), MoveError> {
    // SAFETY: mapped PE32+ image by caller contract.
    let meta = unsafe { parse_pe_metadata(base) }.ok_or(MoveError::Headers)?;
    let mut sorted: Vec<(u32, u32, usize)> = moved
        .iter()
        .enumerate()
        .map(|(idx, m)| (m.rva, m.len, idx))
        .collect();
    sorted.sort_unstable();
    let (Some(&(min_rva, _, _)), Some(&(last_rva, last_len, _))) = (sorted.first(), sorted.last())
    else {
        return Ok((Vec::new(), 0, 0, meta.exec_sections));
    };
    let max_rva = last_rva + last_len;

    // Reject if any static DIR64 relocation pointer points inside a moved region.
    for &ptr_rva in &meta.dir64_relocs {
        // SAFETY: relocated pointer slot inside the mapped image.
        let val = unsafe { ((base + ptr_rva as usize) as *const u64).read_unaligned() };
        if let Some(rel_off) = val.checked_sub(base as u64)
            && let Ok(rel_u32) = u32::try_from(rel_off)
            && let Some(hit_idx) = find_containing_range(&sorted, rel_u32)
        {
            return Err(MoveError::Pointer(ptr_rva, hit_idx));
        }
    }

    // Fast byte-window pre-filter to collect candidate 4-byte displacement locations.
    let span_width = max_rva - min_rva;
    let mut hit_rvas = Vec::new();
    for sec in &meta.exec_sections {
        // SAFETY: executable section range inside the mapped image.
        let bytes = unsafe {
            std::slice::from_raw_parts((base + sec.start as usize) as *const u8, sec.len())
        };
        for (rel, quad) in bytes.windows(4).enumerate() {
            let disp = u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
            let rip_target = sec.start.wrapping_add(rel as u32 + 4).wrapping_add(disp);
            let near_rip = rip_target.wrapping_sub(min_rva.wrapping_sub(4)) < span_width + 4;
            let near_rva = disp.wrapping_sub(min_rva) < span_width;
            if !near_rip && !near_rva {
                continue;
            }
            let hits_rip = [0u32, 1, 2, 4].iter().any(|&imm_tail| {
                find_containing_range(&sorted, rip_target.wrapping_add(imm_tail)).is_some()
            });
            if hits_rip || find_containing_range(&sorted, disp).is_some() {
                hit_rvas.push(sec.start + rel as u32);
            }
        }
    }

    // Decode each covering function (or inter-function gap) once to validate real operands.
    let mut validated_sites = Vec::new();
    let mut per_range_hits = vec![0u32; moved.len()];
    let mut watermark = 0u32;
    for &cand_rva in &hit_rvas {
        if cand_rva < watermark {
            continue;
        }
        let Some(sec) = meta.exec_sections.iter().find(|s| s.contains(&cand_rva)) else {
            continue;
        };
        let fn_pos = meta.pdata_funcs.partition_point(|&(b, _)| b <= cand_rva);
        let (fn_start, fn_end) = match fn_pos.checked_sub(1).map(|i| meta.pdata_funcs[i]) {
            Some((b, e)) if cand_rva < e => (b, e),
            prev => (
                prev.map_or(sec.start, |(_, e)| e.max(sec.start)),
                meta.pdata_funcs
                    .get(fn_pos)
                    .map_or(sec.end, |&(b, _)| b.min(sec.end)),
            ),
        };

        let mut bad_base_rel: Option<(u32, usize)> = None;
        // SAFETY: `[fn_start, fn_end)` lies inside `sec` of the mapped image.
        unsafe {
            scan_decoded_region(base, fn_start, fn_end, |inst, dec| {
                let has_mem = (0..inst.op_count()).any(|op| inst.op_kind(op) == OpKind::Memory);
                if !has_mem {
                    return;
                }
                let inst_rva = (inst.ip() - base as u64) as u32;
                let const_off = dec.get_constant_offsets(inst);
                if inst.is_ip_rel_memory_operand() {
                    let target_off = inst.ip_rel_memory_address().wrapping_sub(base as u64);
                    if let Ok(target_u32) = u32::try_from(target_off)
                        && let Some(r_idx) = find_containing_range(&sorted, target_u32)
                        && const_off.displacement_size() == 4
                    {
                        validated_sites.push(Site {
                            field: inst_rva + const_off.displacement_offset() as u32,
                            range: r_idx,
                        });
                        per_range_hits[r_idx] += 1;
                    }
                } else if inst.memory_base() != Register::None
                    || inst.memory_index() != Register::None
                {
                    if const_off.displacement_size() == 4 {
                        let disp32 = inst.memory_displacement64() as u32;
                        if let Some(r_idx) = find_containing_range(&sorted, disp32) {
                            bad_base_rel.get_or_insert((inst_rva, r_idx));
                        }
                    }
                }
            });
        }
        if let Some((rva, r_idx)) = bad_base_rel {
            return Err(MoveError::ImageRelative(rva, r_idx));
        }
        watermark = fn_end;
    }

    for (idx, desc) in moved.iter().enumerate() {
        let found = per_range_hits[idx];
        if found != desc.sites {
            return Err(MoveError::Sites(idx, desc.rva, found, desc.sites));
        }
    }

    // Validate caller-supplied indirect / base-relative extra sites.
    for (r_idx, desc) in moved.iter().enumerate() {
        for &ins_rva in desc.extra {
            // SAFETY: caller-verified instruction offset inside the mapped image.
            let field_rva = unsafe {
                let slice = std::slice::from_raw_parts((base + ins_rva as usize) as *const u8, 15);
                let mut dec = Decoder::with_ip(
                    64,
                    slice,
                    (base + ins_rva as usize) as u64,
                    DecoderOptions::NONE,
                );
                let inst = dec.decode();
                let const_off = dec.get_constant_offsets(&inst);
                if !inst.is_invalid()
                    && inst.is_ip_rel_memory_operand()
                    && const_off.displacement_size() == 4
                {
                    Some(ins_rva + const_off.displacement_offset() as u32)
                } else {
                    None
                }
            };
            let field = field_rva.ok_or(MoveError::Extra(ins_rva, r_idx))?;
            validated_sites.push(Site {
                field,
                range: r_idx,
            });
        }
        for &(field_rva, expected_val) in desc.fields {
            // SAFETY: caller-verified 4-byte displacement slot inside the mapped image.
            let actual = unsafe { ((base + field_rva as usize) as *const i32).read_unaligned() };
            if actual != expected_val {
                return Err(MoveError::Extra(field_rva, r_idx));
            }
            validated_sites.push(Site {
                field: field_rva,
                range: r_idx,
            });
        }
    }

    Ok((validated_sites, min_rva, max_rva, meta.exec_sections))
}

/// Allocates a near zero-extended buffer for every `regions` entry, copies their
/// initial bytes while preserving address alignment modulo 64, and rewrites all
/// verified code displacements. Returns the new base address of each region.
///
/// # Safety
/// `image_base` must be the mapped title image before any title threads execute.
#[cfg(windows)]
pub unsafe fn move_data(
    image_base: usize,
    regions: &[RelocRegion],
) -> Result<Vec<usize>, RelocError> {
    // SAFETY: mapped image contract forwarded from caller.
    let (sites, min_rva, max_rva, exec_sections) = unsafe { search(image_base, regions) }?;
    if regions.is_empty() {
        return Ok(Vec::new());
    }

    let padded_stride = |desc: &RelocRegion| -> usize {
        ((desc.rva & 63) as usize + desc.room.max(desc.len) as usize).next_multiple_of(64)
    };
    let total_bytes: usize = regions.iter().map(padded_stride).sum();
    let alloc_base = crate::tls::alloc_near_region(
        image_base + min_rva as usize,
        (max_rva - min_rva) as usize,
        total_bytes,
    )
    .map_err(|_| RelocError::NoRoom(total_bytes))? as usize;

    let mut destinations = Vec::with_capacity(regions.len());
    let mut cursor = alloc_base;
    for desc in regions {
        destinations.push(cursor + (desc.rva & 63) as usize);
        cursor += padded_stride(desc);
    }

    let mut patch_plan: Vec<(u32, i32)> = Vec::with_capacity(sites.len());
    for entry in &sites {
        let delta = destinations[entry.range] as i64
            - (image_base + regions[entry.range].rva as usize) as i64;
        // SAFETY: validated displacement field in executable section.
        let orig_disp =
            unsafe { ((image_base + entry.field as usize) as *const i32).read_unaligned() };
        let updated = i32::try_from(i64::from(orig_disp) + delta)
            .map_err(|_| RelocError::Reach(entry.field))?;
        patch_plan.push((entry.field, updated));
    }

    // SAFETY: title is suspended/not yet running; copy initial data before retargeting code.
    unsafe {
        for (desc, &dst_va) in regions.iter().zip(&destinations) {
            std::ptr::copy_nonoverlapping(
                (image_base + desc.rva as usize) as *const u8,
                dst_va as *mut u8,
                desc.len as usize,
            );
        }
        for sec in &exec_sections {
            let sec_va = image_base + sec.start as usize;
            let mut prev_prot = 0u32;
            let (at, len) = (sec_va as *const _, sec.len());
            if VirtualProtect(at, len, PAGE_EXECUTE_READWRITE, &mut prev_prot) == 0 {
                return Err(RelocError::Protect(sec.start));
            }
            for &(field_rva, new_disp) in &patch_plan {
                if sec.contains(&field_rva) {
                    ((image_base + field_rva as usize) as *mut i32).write_unaligned(new_disp);
                }
            }
            VirtualProtect(sec_va as *const _, sec.len(), prev_prot, &mut prev_prot);
            FlushInstructionCache(GetCurrentProcess(), sec_va as *const _, sec.len());
        }
    }

    tracing::debug!(
        tables = regions.len(),
        patched_sites = patch_plan.len(),
        alloc_va = format_args!("{alloc_base:#x}"),
        alloc_bytes = total_bytes,
        "relocated static title data regions"
    );
    Ok(destinations)
}

/// Resolves the end RVA for each function start in `fn_rvas` using `.pdata`
/// `RUNTIME_FUNCTION` bounds, falling back to decoding up to the first `ret`
/// for short leaf functions absent from `.pdata`.
///
/// # Safety
/// `image_base` must point to a mapped PE32+ image.
pub unsafe fn function_ends(image_base: usize, fn_rvas: &[u32]) -> Vec<Option<u32>> {
    // SAFETY: mapped PE32+ image by caller contract.
    let Some(meta) = (unsafe { parse_pe_metadata(image_base) }) else {
        return vec![None; fn_rvas.len()];
    };
    fn_rvas
        .iter()
        .map(|&fn_rva| {
            let idx = meta.pdata_funcs.partition_point(|&(b, _)| b < fn_rva);
            if let Some(&(b, e)) = meta.pdata_funcs.get(idx)
                && b == fn_rva
            {
                return Some(e);
            }
            if let Some(&(_, prev_end)) = idx.checked_sub(1).and_then(|p| meta.pdata_funcs.get(p))
                && prev_end > fn_rva
            {
                return None;
            }
            let scan_limit = meta
                .pdata_funcs
                .get(idx)
                .map_or(u32::MAX, |&(next_b, _)| next_b)
                .min(fn_rva.saturating_add(256));
            // SAFETY: caller guarantees `fn_rva` starts mapped code.
            let slice = unsafe {
                std::slice::from_raw_parts(
                    (image_base + fn_rva as usize) as *const u8,
                    (scan_limit - fn_rva) as usize,
                )
            };
            let mut dec = Decoder::with_ip(64, slice, u64::from(fn_rva), DecoderOptions::NONE);
            while dec.can_decode() {
                let inst = dec.decode();
                if inst.is_invalid() {
                    return None;
                }
                if inst.mnemonic() == Mnemonic::Ret {
                    return Some(inst.next_ip() as u32);
                }
            }
            None
        })
        .collect()
}
