//! Clean-room PE64 scanner for `game_scarlett_master.exe` (Xbox Series 1.0.2.1):
//! - Resolves title base via `PegasusModHostApi` or `EnumProcessModules` CodeView PDB check.
//! - Scans `.pdata` (`RUNTIME_FUNCTION`) + `.text` for RAGE native handlers (`6,820+`).
//! - Resolves wildcard byte patterns (`pin` / `unpin` strong-handle helpers).

use std::collections::HashMap;
use std::mem::size_of;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::EnumProcessModules;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

pub const BUILD_1021_TIMESTAMP: u32 = 1_794_606_036;
pub const BUILD_1021_IMAGE_SIZE: u32 = 0x0B06_D000;

/// Checks whether `[addr, addr + len)` is committed readable memory without triggering faults.
pub fn is_readable(addr: usize, len: usize) -> bool {
    if addr < 0x10000 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut cur = addr & !0xFFF;
    while cur < end {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: Plain Win32 memory query.
        let ok = unsafe {
            VirtualQuery(
                cur as *const _,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if ok == 0
            || mbi.State != MEM_COMMIT
            || (mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
            || (mbi.Protect & 0xEE) == 0
        {
            return false;
        }
        let next = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if next <= cur {
            return false;
        }
        cur = next;
    }
    true
}

pub fn read_u32(addr: usize) -> Option<u32> {
    if !is_readable(addr, 4) {
        return None;
    }
    // SAFETY: Verified committed and readable.
    Some(unsafe { (addr as *const u32).read_unaligned() })
}

pub fn read_u64(addr: usize) -> Option<u64> {
    if !is_readable(addr, 8) {
        return None;
    }
    // SAFETY: Verified committed and readable.
    Some(unsafe { (addr as *const u64).read_unaligned() })
}

pub fn read_bytes(addr: usize, dst: &mut [u8]) -> bool {
    if !is_readable(addr, dst.len()) {
        return false;
    }
    // SAFETY: Verified committed and readable.
    unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len()) };
    true
}

#[derive(Clone, Debug)]
pub struct PeSection {
    pub name: [u8; 8],
    pub rva: u32,
    pub virtual_size: u32,
    pub characteristics: u32,
}

#[derive(Clone, Debug)]
pub struct TitleImageInfo {
    pub base: usize,
    pub size_of_image: u32,
    pub timestamp: u32,
    pub pdata_rva: u32,
    pub pdata_size: u32,
    pub sections: Vec<PeSection>,
}

impl TitleImageInfo {
    pub fn parse(base: usize) -> Option<Self> {
        if !is_readable(base, 0x400) {
            return None;
        }
        // Check MZ magic
        let mz = read_u32(base)? & 0xFFFF;
        if mz != 0x5A4D {
            return None;
        }
        let lfanew = read_u32(base + 0x3C)? as usize;
        if lfanew < 0x40 || lfanew > 0x1000 || !is_readable(base + lfanew, 0x120) {
            return None;
        }
        let pe_sig = read_u32(base + lfanew)?;
        if pe_sig != 0x0000_4550 {
            return None;
        }
        let file_hdr = base + lfanew + 4;
        let num_sections = (read_u32(file_hdr + 2)? & 0xFFFF) as usize;
        let timestamp = read_u32(file_hdr + 4)?;
        let opt_size = (read_u32(file_hdr + 16)? & 0xFFFF) as usize;
        let opt_hdr = file_hdr + 20;
        let opt_magic = read_u32(opt_hdr)? & 0xFFFF;
        if opt_magic != 0x20B {
            return None; // PE32+ only
        }
        let size_of_image = read_u32(opt_hdr + 0x38)?;
        // Exception Directory (index 3) in PE32+ DataDirectory starts at opt_hdr + 0x70 + 3*8 = +0x88.
        let pdata_rva = read_u32(opt_hdr + 0x88)?;
        let pdata_size = read_u32(opt_hdr + 0x8C)?;

        let sec_base = opt_hdr + opt_size;
        let mut sections = Vec::with_capacity(num_sections.min(64));
        for i in 0..num_sections.min(64) {
            let s = sec_base + i * 40;
            if !is_readable(s, 40) {
                break;
            }
            let mut name = [0u8; 8];
            read_bytes(s, &mut name);
            let virtual_size = read_u32(s + 8).unwrap_or(0);
            let rva = read_u32(s + 12).unwrap_or(0);
            let characteristics = read_u32(s + 36).unwrap_or(0);
            sections.push(PeSection {
                name,
                rva,
                virtual_size,
                characteristics,
            });
        }

        Some(Self {
            base,
            size_of_image,
            timestamp,
            pdata_rva,
            pdata_size,
            sections,
        })
    }

    pub fn is_1021(&self) -> bool {
        self.timestamp == BUILD_1021_TIMESTAMP && self.size_of_image == BUILD_1021_IMAGE_SIZE
    }

    pub fn contains_ptr(&self, addr: usize) -> bool {
        addr >= self.base && addr < self.base.saturating_add(self.size_of_image as usize)
    }

    pub fn text_section(&self) -> Option<&PeSection> {
        self.sections
            .iter()
            .find(|s| &s.name[..5] == b".text" && s.name[5] == 0)
            .or_else(|| {
                self.sections
                    .iter()
                    .find(|s| (s.characteristics & 0x2000_0000) != 0)
            })
    }
}

/// Checks if a mapped PE module carries a CodeView RSDS entry ending in `game_scarlett_master.pdb`.
fn matches_scarlett_pdb(base: usize) -> bool {
    let Some(info) = TitleImageInfo::parse(base) else {
        return false;
    };
    if info.size_of_image < (64 << 20) {
        return false;
    }
    let Some(lfanew) = read_u32(base + 0x3C).map(|v| v as usize) else {
        return false;
    };
    // Debug DataDirectory (index 6): opt_hdr + 0x70 + 6*8 = opt_hdr + 0xA0 -> lfanew + 0x18 + 0xA0.
    let dbg_dir_off = base + lfanew + 0x18 + 0xA0;
    let (Some(dbg_rva), Some(dbg_size)) = (read_u32(dbg_dir_off), read_u32(dbg_dir_off + 4)) else {
        return false;
    };
    if dbg_rva == 0 || dbg_size < 28 || dbg_rva.saturating_add(dbg_size) > info.size_of_image {
        return false;
    }
    let entries = (dbg_size as usize) / 28;
    for i in 0..entries.min(16) {
        let e = base + dbg_rva as usize + i * 28;
        let typ = read_u32(e + 12).unwrap_or(0);
        let size_data = read_u32(e + 16).unwrap_or(0) as usize;
        let raw_rva = read_u32(e + 20).unwrap_or(0) as usize;
        if typ != 2 || raw_rva == 0 || size_data <= 24 {
            continue;
        }
        let rec = base + raw_rva;
        let mut hdr = [0u8; 4];
        if !read_bytes(rec, &mut hdr) || &hdr != b"RSDS" {
            continue;
        }
        let path_len = (size_data - 24).min(260);
        let mut buf = vec![0u8; path_len];
        if read_bytes(rec + 24, &mut buf) {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let s = String::from_utf8_lossy(&buf[..end]).to_ascii_lowercase();
            if s.ends_with("game_scarlett_master.pdb") {
                return true;
            }
        }
    }
    false
}

/// Fallback scanner for `game_scarlett_master.exe` across process modules when host base is 0.
pub fn locate_title_base_fallback() -> Option<usize> {
    let mut mods = [std::ptr::null_mut(); 1024];
    let mut needed = 0u32;
    // SAFETY: Plain Win32 process module enumeration.
    let ok = unsafe {
        EnumProcessModules(
            GetCurrentProcess(),
            mods.as_mut_ptr(),
            (mods.len() * size_of::<*mut core::ffi::c_void>()) as u32,
            &mut needed,
        )
    };
    if ok == 0 {
        return None;
    }
    let count = (needed as usize / size_of::<*mut core::ffi::c_void>()).min(mods.len());
    let mut best: Option<(usize, u32)> = None;
    for &m in &mods[..count] {
        let base = m as usize;
        if base == 0 {
            continue;
        }
        if matches_scarlett_pdb(base) {
            if let Some(info) = TitleImageInfo::parse(base) {
                if best.is_none_or(|(_, sz)| info.size_of_image > sz) {
                    best = Some((base, info.size_of_image));
                }
            }
        }
    }
    best.map(|(b, _)| b)
}

/// Resolved table of RAGE native handlers (`hash -> absolute function address`).
pub struct NativeMap {
    map: HashMap<u64, usize>,
}

impl NativeMap {
    pub fn scan(info: &TitleImageInfo) -> Self {
        let mut map = HashMap::with_capacity(8192);
        let mut seen: HashMap<u64, u32> = HashMap::with_capacity(8192);
        let Some(text) = info.text_section() else {
            return Self { map };
        };
        if info.pdata_rva == 0 || info.pdata_size < 12 {
            return Self { map };
        }
        let t0 = text.rva;
        let t1 = t0.saturating_add(text.virtual_size);
        let text_ptr = info.base + t0 as usize;
        let text_len = text.virtual_size as usize;
        if !is_readable(text_ptr, text_len) {
            return Self { map };
        }
        let pdata_ptr = info.base + info.pdata_rva as usize;
        let pdata_len = info.pdata_size as usize;
        if !is_readable(pdata_ptr, pdata_len) {
            return Self { map };
        }

        // SAFETY: Both `.text` and `.pdata` ranges were validated readable above.
        let text_bytes = unsafe { std::slice::from_raw_parts(text_ptr as *const u8, text_len) };
        let pdata_bytes = unsafe { std::slice::from_raw_parts(pdata_ptr as *const u8, pdata_len) };

        for chunk in pdata_bytes.chunks_exact(12) {
            let begin = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let end = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            if begin < t0 || end > t1 || end <= begin || end - begin < 0x10 {
                continue;
            }
            let fn_off = (begin - t0) as usize;
            let fn_len = (end - begin) as usize;
            let probe_len = fn_len.min(0x50);
            let f = &text_bytes[fn_off..fn_off + fn_len];

            // Look for `cmp dword ptr [rcx + 10h], 0` (`83 79 10 00`) followed by `js` to cold block.
            for o in 0..probe_len.saturating_sub(4) {
                if f[o] != 0x83 || f[o + 1] != 0x79 || f[o + 2] != 0x10 || f[o + 3] != 0x00 {
                    continue;
                }
                let mut target_rel: Option<isize> = None;
                let max_k = (o + 16).min(fn_len.saturating_sub(2));
                for k in (o + 4)..max_k {
                    if f[k] == 0x78 {
                        let disp = f[k + 1] as i8 as isize;
                        target_rel = Some((fn_off + k + 2) as isize + disp);
                        break;
                    }
                    if f[k] == 0x0F && k + 6 <= fn_len && f[k + 1] == 0x88 {
                        let disp = i32::from_le_bytes(f[k + 2..k + 6].try_into().unwrap()) as isize;
                        target_rel = Some((fn_off + k + 6) as isize + disp);
                        break;
                    }
                }
                let Some(t_off) = target_rel.and_then(|v| usize::try_from(v).ok()) else {
                    break;
                };
                if t_off + 24 > text_bytes.len() {
                    break;
                }
                let cold = &text_bytes[t_off..t_off + 24];
                // Cold error path emits `mov r64, imm64` (`48/49 B8..BF <u64>`) for the native's 64-bit ID.
                for k in 0..14 {
                    if (cold[k] == 0x48 || cold[k] == 0x49) && (0xB8..=0xBF).contains(&cold[k + 1])
                    {
                        let hash = u64::from_le_bytes(cold[k + 2..k + 10].try_into().unwrap());
                        let count = seen.entry(hash).or_insert(0);
                        *count += 1;
                        if *count == 1 {
                            map.insert(hash, info.base + begin as usize);
                        } else {
                            map.remove(&hash);
                        }
                        break;
                    }
                }
                break;
            }
        }

        Self { map }
    }

    #[inline]
    pub fn get(&self, hash: u64) -> Option<usize> {
        self.map.get(&hash).copied()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }
}

/// Engine helpers located by unique wildcard byte patterns inside executable sections.
#[derive(Clone, Copy, Debug, Default)]
pub struct EnginePatterns {
    pub pin_fn: usize,
    pub unpin_fn: usize,
}

fn find_unique_pattern(info: &TitleImageInfo, pat: &[Option<u8>]) -> Option<usize> {
    if pat.is_empty() {
        return None;
    }
    // Find longest fixed byte anchor inside pattern for fast scanning.
    let (mut best_off, mut best_len) = (0usize, 0usize);
    let mut i = 0;
    while i < pat.len() {
        let start = i;
        while i < pat.len() && pat[i].is_some() {
            i += 1;
        }
        if i - start > best_len {
            best_off = start;
            best_len = i - start;
        }
        if i == start {
            i += 1;
        }
    }
    let anchor: Vec<u8> = pat[best_off..best_off + best_len]
        .iter()
        .map(|b| b.unwrap())
        .collect();
    if anchor.is_empty() {
        return None;
    }

    let mut found: Option<usize> = None;
    for sec in &info.sections {
        if (sec.characteristics & 0x2000_0000) == 0 {
            continue;
        }
        let sec_ptr = info.base + sec.rva as usize;
        let sec_len = sec.virtual_size as usize;
        if sec_len < pat.len() || !is_readable(sec_ptr, sec_len) {
            continue;
        }
        // SAFETY: Validated committed and readable.
        let bytes = unsafe { std::slice::from_raw_parts(sec_ptr as *const u8, sec_len) };
        let a0 = anchor[0];
        let mut pos = best_off;
        let limit = bytes.len() - pat.len() + best_off;
        while pos <= limit {
            let Some(rel) = bytes[pos..=limit].iter().position(|&b| b == a0) else {
                break;
            };
            let hit = pos + rel;
            pos = hit + 1;
            if &bytes[hit..hit + best_len] != anchor.as_slice() {
                continue;
            }
            let cand = hit - best_off;
            let matched = pat
                .iter()
                .enumerate()
                .all(|(k, want)| want.is_none_or(|b| bytes[cand + k] == b));
            if matched {
                if found.is_some() {
                    return None; // ambiguous
                }
                found = Some(sec_ptr + cand);
            }
        }
    }
    found
}

pub fn resolve_engine_patterns(info: &TitleImageInfo) -> EnginePatterns {
    // Strong-handle pin: `push r15/r14/r12/rsi/rdi/rbx; sub rsp, 38h; mov rdi, rdx; mov eax, [rip+...]`
    const PIN_PAT: &[Option<u8>] = &[
        Some(0x41),
        Some(0x57),
        Some(0x41),
        Some(0x56),
        Some(0x41),
        Some(0x54),
        Some(0x56),
        Some(0x57),
        Some(0x53),
        Some(0x48),
        Some(0x83),
        Some(0xEC),
        Some(0x38),
        Some(0x48),
        Some(0x89),
        Some(0xD7),
        Some(0x8B),
        Some(0x05),
        None,
        None,
        None,
        None,
    ];
    // Strong-handle unpin: `push r15/r14/r12/rsi/rdi/rbx; sub rsp, 28h; cmp dword [rcx], 0; mov rsi, rcx`
    const UNPIN_PAT: &[Option<u8>] = &[
        Some(0x41),
        Some(0x57),
        Some(0x41),
        Some(0x56),
        Some(0x41),
        Some(0x54),
        Some(0x56),
        Some(0x57),
        Some(0x53),
        Some(0x48),
        Some(0x83),
        Some(0xEC),
        Some(0x28),
        Some(0x83),
        Some(0x39),
        Some(0x00),
        Some(0x48),
        Some(0x89),
        Some(0xCE),
    ];
    EnginePatterns {
        pin_fn: find_unique_pattern(info, PIN_PAT).unwrap_or(0),
        unpin_fn: find_unique_pattern(info, UNPIN_PAT).unwrap_or(0),
    }
}
