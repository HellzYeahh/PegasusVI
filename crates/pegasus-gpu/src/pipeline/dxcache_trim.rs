//! Cold GPU shader-cache working-set trimmer (`PEGASUS_DXCACHE_TRIM=0` opt-out).
//!
//! During startup PSO preload and render-phase compilation, NVIDIA (`DXCache` /
//! `GLCache` / `NV_Cache`), AMD (`AMD\DxCache`), Intel (`Intel\ShaderCache`),
//! and disk-backed pipeline blob views get memory-mapped into the process as
//! `MEM_MAPPED` file sections. Once preload completes, hundreds of megabytes to
//! multiple gigabytes of cold shader-cache pages remain pinned in the process
//! working set even though they are never read again during gameplay.
//!
//! Calling Win32 `VirtualUnlock` on an unlocked `MEM_MAPPED` view is documented
//! to release those specific pages from the process working set to the OS
//! Standby list without unmapping the section (so any future driver read simply
//! soft-faults transparently with zero crash risk) and without touching hot
//! `MEM_PRIVATE` title memory or `MEM_IMAGE` code pages.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Summary of one cold shader-cache working-set trim sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TrimReport {
    /// Number of cold shader-cache `MEM_MAPPED` regions trimmed.
    pub(crate) views_trimmed: u64,
    /// Total virtual size of matched cold shader-cache regions (bytes).
    pub(crate) matched_bytes: u64,
    /// Process working-set size before trimming (bytes).
    pub(crate) ws_before_bytes: u64,
    /// Process working-set size immediately after trimming (bytes).
    pub(crate) ws_after_bytes: u64,
    /// System available physical RAM before trimming (bytes).
    pub(crate) free_ram_before_bytes: u64,
    /// System available physical RAM immediately after trimming (bytes).
    pub(crate) free_ram_after_bytes: u64,
}

impl TrimReport {
    /// Working-set bytes reclaimed during this sweep (`ws_before - ws_after`, saturating).
    #[inline]
    pub(crate) const fn ws_reclaimed_bytes(self) -> u64 {
        self.ws_before_bytes.saturating_sub(self.ws_after_bytes)
    }

    /// System free RAM delta observed across this sweep (`free_after - free_before`, saturating).
    #[inline]
    pub(crate) const fn free_ram_gained_bytes(self) -> u64 {
        self.free_ram_after_bytes
            .saturating_sub(self.free_ram_before_bytes)
    }
}

/// Cumulative working-set bytes reclaimed across all sweeps in this process.
static TOTAL_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);
static TOTAL_VIEWS_TRIMMED: AtomicU64 = AtomicU64::new(0);
static TRIM_IN_PROGRESS: AtomicBool = AtomicBool::new(false);

/// Parses `PEGASUS_DXCACHE_TRIM`: enabled by default; `0`, `off`, `false`, `no` disable it.
pub(crate) fn parse_trim_enabled(raw: Option<&str>) -> bool {
    let Some(token) = raw.map(str::trim) else {
        return true;
    };
    !(token == "0"
        || token.eq_ignore_ascii_case("off")
        || token.eq_ignore_ascii_case("false")
        || token.eq_ignore_ascii_case("no"))
}

/// Whether cold DXCache working-set trimming is enabled for this run.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = pegasus_core::env::var("PEGASUS_DXCACHE_TRIM").ok();
        let on = parse_trim_enabled(raw.as_deref());
        tracing::debug!(
            on,
            "dxcache_trim: cold shader-cache working-set trim policy (PEGASUS_DXCACHE_TRIM)"
        );
        on
    })
}

/// Pure eligibility matcher for NT device paths returned by `K32GetMappedFileNameW`.
///
/// Matches ONLY cold GPU driver shader-cache / pipeline-cache mapped sections
/// (NVIDIA `DXCache`/`GLCache`/`NV_Cache`, AMD `DxCache`/`VkCache`, Intel
/// `ShaderCache`, and PegasusVI's own `pipelines/blobs` disk cache) while
/// strictly rejecting executables, DLLs, game archives, and saves.
pub(crate) fn is_cold_shader_cache_path(raw_path: &str) -> bool {
    if raw_path.is_empty() {
        return false;
    }
    let norm: String = raw_path
        .bytes()
        .map(|b| match b {
            b'/' => '\\',
            _ => b.to_ascii_lowercase() as char,
        })
        .collect();

    // Never touch executable binaries, driver DLLs, or game data/save files.
    const REJECT_EXTS: [&str; 8] = [
        ".exe", ".dll", ".sys", ".rpf", ".ini", ".log", ".dmp", ".pdb",
    ];
    if REJECT_EXTS.iter().any(|ext| norm.ends_with(ext)) {
        return false;
    }

    const CACHE_DIR_PATTERNS: [&str; 12] = [
        "\\nvidia\\dxcache\\",
        "\\nvidia\\glcache\\",
        "\\nvidia corporation\\nv_cache\\",
        "\\nv_cache\\",
        "\\dxcache\\",
        "\\glcache\\",
        "\\amd\\dxcache\\",
        "\\ati\\dxcache\\",
        "\\amd\\vkcache\\",
        "\\intel\\shadercache\\",
        "\\d3dscache\\",
        "\\pipelines\\blobs\\",
    ];
    CACHE_DIR_PATTERNS.iter().any(|pat| norm.contains(pat))
}

/// Cumulative working-set bytes reclaimed so far (for diagnostics/tests).
#[allow(dead_code)]
pub(crate) fn total_reclaimed_bytes() -> u64 {
    TOTAL_RECLAIMED_BYTES.load(Ordering::Relaxed)
}

#[cfg(windows)]
fn process_working_set_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    // SAFETY: plain Win32 POD struct filled by `K32GetProcessMemoryInfo`.
    let mut pmc: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 {
        pmc.WorkingSetSize as u64
    } else {
        0
    }
}

#[cfg(not(windows))]
fn process_working_set_bytes() -> u64 {
    0
}

#[cfg(windows)]
fn scan_and_trim_mapped_caches() -> TrimReport {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
        VirtualUnlock,
    };
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let ws_before = process_working_set_bytes();
    let free_before = crate::host::available_physical_ram().unwrap_or(0);

    // SAFETY: pseudo-handle for current process.
    let proc_handle = unsafe { GetCurrentProcess() };
    let mut views_trimmed = 0u64;
    let mut matched_bytes = 0u64;

    // Walk user-mode VA space in region steps returned by `VirtualQuery`.
    let mut cursor: usize = 0;
    const USER_VA_LIMIT: usize = 0x7FFF_FFFF_0000;
    let mut name_buf = [0u16; 1024];

    while cursor < USER_VA_LIMIT {
        // SAFETY: plain POD struct initialized for `VirtualQuery`.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(
                cursor as *const _,
                &mut mbi,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if queried == 0 || mbi.RegionSize == 0 {
            break;
        }

        let region_base = mbi.BaseAddress as usize;
        let region_size = mbi.RegionSize;
        let next = region_base.saturating_add(region_size);

        let readable_mapped = mbi.State == MEM_COMMIT
            && mbi.Type == MEM_MAPPED
            && (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;

        if readable_mapped {
            // SAFETY: `name_buf` is a live writable UTF-16 buffer of `name_buf.len()` code units.
            let chars = unsafe {
                K32GetMappedFileNameW(
                    proc_handle,
                    mbi.BaseAddress,
                    name_buf.as_mut_ptr(),
                    name_buf.len() as u32,
                )
            } as usize;
            if chars > 0 {
                let len = chars.min(name_buf.len());
                let mapped_path = String::from_utf16_lossy(&name_buf[..len]);
                if is_cold_shader_cache_path(&mapped_path) {
                    // SAFETY: calling `VirtualUnlock` on an unlocked committed `MEM_MAPPED`
                    // region is documented on Windows to evict its resident pages from the
                    // process working set without unmapping or invalidating driver pointers.
                    let _ = unsafe { VirtualUnlock(mbi.BaseAddress, region_size) };
                    views_trimmed += 1;
                    matched_bytes = matched_bytes.saturating_add(region_size as u64);
                }
            }
        }

        if next <= cursor {
            break;
        }
        cursor = next;
    }

    let ws_after = process_working_set_bytes();
    let free_after = crate::host::available_physical_ram().unwrap_or(0);

    TrimReport {
        views_trimmed,
        matched_bytes,
        ws_before_bytes: ws_before,
        ws_after_bytes: ws_after,
        free_ram_before_bytes: free_before,
        free_ram_after_bytes: free_after,
    }
}

#[cfg(not(windows))]
fn scan_and_trim_mapped_caches() -> TrimReport {
    TrimReport::default()
}

/// Scans process `MEM_MAPPED` views and trims cold driver shader-cache sections
/// from the working set, logging exact working-set & free RAM deltas at `INFO`.
///
/// Safe to invoke from background threads after PSO preload or render-phase
/// completion; overlapping calls are skipped cleanly via an atomic guard.
pub(crate) fn trim_cold_shader_caches(phase: &'static str) -> Option<TrimReport> {
    if !enabled() {
        return None;
    }
    if TRIM_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        return None;
    }
    let report = scan_and_trim_mapped_caches();
    TRIM_IN_PROGRESS.store(false, Ordering::Release);

    let reclaimed = report.ws_reclaimed_bytes();
    TOTAL_RECLAIMED_BYTES.fetch_add(reclaimed, Ordering::Relaxed);
    TOTAL_VIEWS_TRIMMED.fetch_add(report.views_trimmed, Ordering::Relaxed);

    tracing::info!(
        phase,
        views_trimmed = report.views_trimmed,
        matched_mb = report.matched_bytes >> 20,
        ws_reclaimed_mb = reclaimed >> 20,
        ws_before_mb = report.ws_before_bytes >> 20,
        ws_after_mb = report.ws_after_bytes >> 20,
        free_ram_before_mb = report.free_ram_before_bytes >> 20,
        free_ram_after_mb = report.free_ram_after_bytes >> 20,
        free_ram_gained_mb = report.free_ram_gained_bytes() >> 20,
        total_reclaimed_mb = TOTAL_RECLAIMED_BYTES.load(Ordering::Relaxed) >> 20,
        "dxcache_trim: trimmed cold shader-cache mapped views from working set"
    );
    Some(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_nvidia_amd_intel_shader_cache_paths_and_rejects_game_files() {
        let should_match = [
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\NVIDIA\DXCache\a1b2c3d4e5f6.bin",
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\NVIDIA\DXCache\a1b2c3d4e5f6.toc",
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\NVIDIA\GLCache\deadbeef\shader.bin",
            r"\Device\HarddiskVolume3\ProgramData\NVIDIA Corporation\NV_Cache\abc123.bin",
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\AMD\DxCache\pso_01.bin",
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\AMD\VkCache\vk_01.bin",
            r"\Device\HarddiskVolume3\Users\Player\AppData\LocalLow\Intel\ShaderCache\cache.bin",
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\D3DSCache\123456\blob.val",
            r"\Device\HarddiskVolume4\pegasus-v2\cache\pipelines\blobs\0123456789abcdef.pso",
            "/device/harddiskvolume3/users/player/appdata/local/nvidia/dxcache/mixed_slash.bin",
        ];
        for path in should_match {
            assert!(
                is_cold_shader_cache_path(path),
                "expected shader cache path to match: {path}"
            );
        }

        let should_reject = [
            "",
            r"\Device\HarddiskVolume4\Games\GTA6\game_scarlett_master.exe",
            r"\Device\HarddiskVolume4\Games\GTA6\update\x64\data.rpf",
            r"\Device\HarddiskVolume3\Windows\System32\DriverStore\FileRepository\nv\nvwgf2umx.dll",
            r"\Device\HarddiskVolume3\Users\Player\AppData\Local\NVIDIA\DXCache\helper.dll",
            r"\Device\HarddiskVolume4\pegasus-v2\data\7952987A\settings.ini",
            r"\Device\HarddiskVolume4\pegasus-v2\cache\pipelines\blobs\warm-manifest-pegasus-v1.bin.exe",
            r"\Device\HarddiskVolume3\Windows\System32\ntdll.dll",
            r"\Device\HarddiskVolume4\pegasus-v2\bin\pegasus.pdb",
        ];
        for path in should_reject {
            assert!(
                !is_cold_shader_cache_path(path),
                "expected non-cache path to be rejected: {path}"
            );
        }
    }

    #[test]
    fn parse_trim_enabled_defaults_on_and_respects_off_tokens() {
        assert!(parse_trim_enabled(None));
        assert!(parse_trim_enabled(Some("")));
        assert!(parse_trim_enabled(Some("1")));
        assert!(parse_trim_enabled(Some("on")));
        assert!(parse_trim_enabled(Some("true")));
        for off in ["0", " 0 ", "off", "OFF", "false", "False", "no", "NO"] {
            assert!(!parse_trim_enabled(Some(off)), "token={off:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn scanner_identifies_and_trims_mapped_dxcache_file_from_working_set() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
        };
        use windows_sys::Win32::System::ProcessStatus::{
            K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        const MAP_BYTES: usize = 32 * 1024 * 1024;
        const SAMPLE_PAGES: usize = 64;
        let unique = format!("pegasus-dxcache-trim-test-{}", std::process::id());
        let cache_dir = std::env::temp_dir()
            .join(&unique)
            .join("NVIDIA")
            .join("DXCache");
        std::fs::create_dir_all(&cache_dir).expect("create temp DXCache dir");
        let file_path = cache_dir.join("test_cold_cache.bin");
        std::fs::write(&file_path, vec![0x5Au8; MAP_BYTES]).expect("write 32 MiB test cache");

        let file = std::fs::File::open(&file_path).expect("open temp DXCache file");
        let hfile = file.as_raw_handle();

        // SAFETY: maps our temporary read-only test file, touches every 4 KiB page to bring it
        // into the working set, runs our trimmer, verifies the mapped pages are evicted from the
        // working set via K32QueryWorkingSetEx (immune to concurrent test allocations), then cleans up.
        unsafe {
            let hmap = CreateFileMappingW(
                hfile,
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            assert!(!hmap.is_null());

            let view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
            assert!(!view.Value.is_null());

            // Touch every page so Windows faults all 32 MiB into our process working set.
            let slice = std::slice::from_raw_parts(view.Value.cast::<u8>(), MAP_BYTES);
            let mut acc = 0u64;
            for offset in (0..MAP_BYTES).step_by(4096) {
                acc = acc.wrapping_add(u64::from(std::ptr::read_volatile(&slice[offset])));
            }
            assert_eq!(acc, (MAP_BYTES as u64 / 4096) * 0x5A);

            let count_resident = || -> usize {
                let mut info =
                    [std::mem::zeroed::<PSAPI_WORKING_SET_EX_INFORMATION>(); SAMPLE_PAGES];
                let stride = MAP_BYTES / SAMPLE_PAGES;
                for (i, slot) in info.iter_mut().enumerate() {
                    slot.VirtualAddress = view.Value.cast::<u8>().add(i * stride).cast();
                }
                let ok = K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    info.as_mut_ptr().cast(),
                    std::mem::size_of_val(&info) as u32,
                );
                assert_ne!(ok, 0, "K32QueryWorkingSetEx failed");
                info.iter()
                    .filter(|slot| (slot.VirtualAttributes.Flags & 1) != 0)
                    .count()
            };

            let resident_before = count_resident();
            assert!(
                resident_before >= SAMPLE_PAGES / 2,
                "expected mapped DXCache pages resident before trim, got {resident_before}/{SAMPLE_PAGES}"
            );

            let report = scan_and_trim_mapped_caches();
            assert!(
                report.views_trimmed >= 1,
                "expected temp DXCache view to be matched and trimmed"
            );
            assert!(
                report.matched_bytes >= MAP_BYTES as u64,
                "expected at least 32 MiB matched, got {}",
                report.matched_bytes
            );

            let resident_after = count_resident();
            assert!(
                resident_after == 0,
                "expected mapped DXCache pages evicted after trim, still resident: {resident_after}/{SAMPLE_PAGES}"
            );

            // Confirm the view stays validly mapped and readable after VirtualUnlock.
            assert_eq!(std::ptr::read_volatile(&slice[0]), 0x5A);
            assert_eq!(std::ptr::read_volatile(&slice[MAP_BYTES - 1]), 0x5A);

            assert_ne!(UnmapViewOfFile(view), 0);
            assert_ne!(CloseHandle(hmap), 0);
        }
        drop(file);

        let _ = std::fs::remove_dir_all(std::env::temp_dir().join(&unique));
    }
}
