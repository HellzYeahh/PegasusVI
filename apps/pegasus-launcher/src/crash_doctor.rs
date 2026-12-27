//! Tab 5: Plain-English Crash Doctor & Privacy-Scrubbed Clipboard Diagnostic Report.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail};

use crate::hardware::{GpuVendor, HardwareProfile};
use crate::health::HealthReport;
use crate::settings_io::QuickSettings;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosisSeverity {
    Healthy,
    Historical,
    Warning,
    Critical,
}

impl DiagnosisSeverity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Healthy => "HEALTHY",
            Self::Historical => "HISTORICAL CRASH (RESOLVED SINCE LAST CLEAN RUN)",
            Self::Warning => "ADVISORY",
            Self::Critical => "CRASH FOUND",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoctorAction {
    ApplyNvShaderHeap,
    ClearShaderCache,
    DisableHighVramResident,
    OpenHealthTab,
    OpenSavesFolder,
}

impl DoctorAction {
    pub fn button_label(self) -> &'static str {
        match self {
            Self::ApplyNvShaderHeap => "Fix: Set 2048 MiB Heap",
            Self::ClearShaderCache => "Fix: Clear Shader Cache",
            Self::DisableHighVramResident => "Fix: Disable 24 GB Resident",
            Self::OpenHealthTab => "Open PC Health",
            Self::OpenSavesFolder => "Open Saves Folder",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CrashDiagnosis {
    pub severity: DiagnosisSeverity,
    pub code_tag: String,
    pub title: String,
    pub plain_english: String,
    pub recommendation: String,
    pub evidence: String,
    pub source_file: String,
    pub action: Option<DoctorAction>,
}

#[derive(Debug, Clone)]
pub struct DoctorReport {
    pub primary: CrashDiagnosis,
    pub additional: Vec<CrashDiagnosis>,
    pub dmp_count: usize,
    pub inspected_logs: Vec<String>,
    pub raw_tail_sanitized: String,
}

/// Result of safely clearing `logs\crashes.log` and `data\7952987A\crashes.log`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClearCrashResult {
    pub cleared_files: Vec<String>,
}

/// Formats a Unix timestamp (seconds since 1970-01-01 UTC) as human-readable local time
/// (`YYYY-MM-DD HH:MM`) using Win32 local-timezone conversion (zero external dependencies).
pub fn format_unix_local_datetime(unix_secs: u64) -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct RawFileTime {
            low: u32,
            high: u32,
        }
        #[repr(C)]
        #[derive(Default)]
        struct RawSystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            milliseconds: u16,
        }
        unsafe extern "system" {
            fn FileTimeToLocalFileTime(
                lp_file_time: *const RawFileTime,
                lp_local_file_time: *mut RawFileTime,
            ) -> i32;
            fn FileTimeToSystemTime(
                lp_file_time: *const RawFileTime,
                lp_system_time: *mut RawSystemTime,
            ) -> i32;
        }

        // Windows FILETIME epoch is 1601-01-01 (11644473600 seconds before 1970-01-01) in 100ns ticks.
        const EPOCH_DIFF_SECS: u64 = 11_644_473_600;
        if let Some(ticks) = unix_secs
            .checked_add(EPOCH_DIFF_SECS)
            .and_then(|s| s.checked_mul(10_000_000))
        {
            let utc_ft = RawFileTime {
                low: (ticks & 0xFFFF_FFFF) as u32,
                high: (ticks >> 32) as u32,
            };
            let mut local_ft = RawFileTime { low: 0, high: 0 };
            let mut st = RawSystemTime::default();
            // SAFETY: Plain POD pointers to kernel32 time conversion routines.
            unsafe {
                if FileTimeToLocalFileTime(&utc_ft, &mut local_ft) != 0
                    && FileTimeToSystemTime(&local_ft, &mut st) != 0
                {
                    return format!(
                        "{:04}-{:02}-{:02} {:02}:{:02}",
                        st.year, st.month, st.day, st.hour, st.minute
                    );
                }
            }
        }
    }
    let (y, mo, d, h, mi, _) = pegasus_core::logging::unix_secs_to_utc(unix_secs);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}")
}

/// Replaces raw `unix time <digits>` markers in crash log text with human-readable
/// local timestamps (`YYYY-MM-DD HH:MM`).
pub fn format_unix_timestamps_in_text(input: &str) -> String {
    const NEEDLE: &str = "unix time ";
    let mut out = String::with_capacity(input.len() + 32);
    let mut cursor = 0usize;
    let bytes = input.as_bytes();
    while cursor < bytes.len() {
        if let Some(rel) = input[cursor..].find(NEEDLE) {
            let match_start = cursor + rel;
            out.push_str(&input[cursor..match_start]);
            let num_start = match_start + NEEDLE.len();
            let mut num_end = num_start;
            while num_end < bytes.len() && bytes[num_end].is_ascii_digit() {
                num_end += 1;
            }
            if num_end > num_start
                && let Ok(ts) = input[num_start..num_end].parse::<u64>()
                && ts >= 1_000_000_000
            {
                out.push_str(&format_unix_local_datetime(ts));
                cursor = num_end;
            } else {
                out.push_str(NEEDLE);
                cursor = num_start;
            }
        } else {
            out.push_str(&input[cursor..]);
            break;
        }
    }
    out
}

/// Extracts the most recent `unix time <ts>` integer from a crash log, if present.
fn extract_latest_unix_time(text: &str) -> Option<u64> {
    const NEEDLE: &str = "unix time ";
    let tail = text.rsplit(NEEDLE).next()?;
    if tail.len() == text.len() {
        return None;
    }
    let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok().filter(|&ts| ts >= 1_000_000_000)
}

fn file_mtime_unix_secs(path: &Path) -> Option<u64> {
    fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs())
}

fn is_symlink_or_reparse_point(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    false
}

/// Safely clears `logs\crashes.log` and `data\7952987A\crashes.log` strictly inside
/// `runtime_root`, refusing symlinks, Windows reparse points/junctions, or paths
/// escaping the install directory.
pub fn clear_crash_history(runtime_root: &Path) -> Result<ClearCrashResult> {
    let canon_root = fs::canonicalize(runtime_root)
        .with_context(|| format!("resolving runtime root {}", runtime_root.display()))?;

    let targets: [(&str, &[&str]); 2] = [
        ("logs\\crashes.log", &["logs", "crashes.log"]),
        (
            "data\\7952987A\\crashes.log",
            &["data", "7952987A", "crashes.log"],
        ),
    ];

    let mut cleared_files = Vec::new();
    for (label, components) in targets {
        let mut cur = runtime_root.to_path_buf();
        let mut missing = false;
        for &seg in components {
            cur.push(seg);
            if fs::symlink_metadata(&cur).is_err() {
                missing = true;
                break;
            }
            if is_symlink_or_reparse_point(&cur) {
                bail!("refusing to clear symlink or reparse point at {label}");
            }
        }
        if missing {
            continue;
        }
        let meta =
            fs::symlink_metadata(&cur).with_context(|| format!("inspecting {}", cur.display()))?;
        if !meta.file_type().is_file() {
            bail!("refusing to clear non-regular file at {label}");
        }
        let canon_target =
            fs::canonicalize(&cur).with_context(|| format!("canonicalizing {}", cur.display()))?;
        if !canon_target.starts_with(&canon_root) {
            bail!("refusing to clear path outside install root: {label}");
        }
        fs::remove_file(&cur).with_context(|| format!("clearing {}", cur.display()))?;
        cleared_files.push(label.to_owned());
    }

    Ok(ClearCrashResult { cleared_files })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectiveVendor {
    Nvidia,
    Amd,
    Intel,
    Generic,
}

fn resolve_vendor(gpu_vendor: Option<GpuVendor>, latest_lower: &str) -> EffectiveVendor {
    match gpu_vendor {
        Some(GpuVendor::Nvidia) => EffectiveVendor::Nvidia,
        Some(GpuVendor::Amd) => EffectiveVendor::Amd,
        Some(GpuVendor::Intel) => EffectiveVendor::Intel,
        Some(GpuVendor::Other(_)) | None => {
            if latest_lower.contains("nvidia")
                || latest_lower.contains("geforce")
                || latest_lower.contains("rtx ")
                || latest_lower.contains("nvlddmkm")
            {
                EffectiveVendor::Nvidia
            } else if latest_lower.contains("amd")
                || latest_lower.contains("radeon")
                || latest_lower.contains("amdxc64")
            {
                EffectiveVendor::Amd
            } else if latest_lower.contains("intel")
                || latest_lower.contains("arc ")
                || latest_lower.contains("arc(")
                || latest_lower.contains("0x8086")
                || latest_lower.contains("gpu_family=intel")
                || latest_lower.contains("igd12")
                || latest_lower.contains("igd10")
                || latest_lower.contains("igc64")
                || latest_lower.contains("b580")
                || latest_lower.contains("b570")
                || latest_lower.contains("a770")
                || latest_lower.contains("a750")
            {
                EffectiveVendor::Intel
            } else {
                EffectiveVendor::Generic
            }
        }
    }
}

/// Diagnoses raw crash / runtime log text into structured plain-English findings (10+ real failure modes).
#[cfg(test)]
pub fn diagnose_log_text(source_name: &str, text: &str) -> Vec<CrashDiagnosis> {
    diagnose_log_text_for_vendor(source_name, text, None)
}

/// GPU-vendor-aware log diagnosis so NVIDIA RTX users never receive AMD Adrenalin advice
/// (and AMD/Intel users never receive NVIDIA 512 MiB shader heap advice).
pub fn diagnose_log_text_for_vendor(
    source_name: &str,
    text: &str,
    gpu_vendor: Option<GpuVendor>,
) -> Vec<CrashDiagnosis> {
    let mut found = Vec::new();
    let lower = text.to_ascii_lowercase();

    // Only inspect the most recent crash block if multiple exist in `crashes.log`.
    let latest_slice = text
        .rsplit("unix time ")
        .next()
        .map(|s| {
            if s.len() < text.len() {
                format!("unix time {s}")
            } else {
                s.to_owned()
            }
        })
        .unwrap_or_else(|| text.to_owned());
    let latest_lower = latest_slice.to_ascii_lowercase();
    let recorded_when = extract_latest_unix_time(&latest_slice).map(format_unix_local_datetime);

    let snippet_matching = |needle: &str| -> String {
        let raw: String = latest_slice
            .lines()
            .rev()
            .find(|l| l.to_ascii_lowercase().contains(needle))
            .or_else(|| {
                text.lines()
                    .rev()
                    .find(|l| l.to_ascii_lowercase().contains(needle))
            })
            .map(|s| s.trim().chars().take(130).collect())
            .unwrap_or_default();
        let formatted = format_unix_timestamps_in_text(&raw);
        if let Some(when) = &recorded_when
            && !formatted.contains(when.as_str())
        {
            if formatted.is_empty() {
                format!("Recorded {when}")
            } else {
                format!("[{when}] {formatted}")
            }
        } else {
            formatted
        }
    };

    let vendor = resolve_vendor(gpu_vendor, &latest_lower);
    let is_amd_context = vendor == EffectiveVendor::Amd;
    let is_nvidia_context = vendor == EffectiveVendor::Nvidia;
    let is_intel_context = vendor == EffectiveVendor::Intel;

    // 0. Launcher-synthesized silent exit (`[SILENT_EXIT]`) when `pegasus.exe` died before
    //    writing an unhandled-exception log entry (e.g. driver AV, `__fastfail`, TDR kill).
    if latest_lower.contains("[silent_exit]") {
        let ev = snippet_matching("[silent_exit]");
        let (code_tag, title, plain_english, recommendation, action) = if latest_lower
            .contains("0xc0000005")
            || latest_lower.contains("status_access_violation")
        {
            if is_amd_context {
                (
                    "SILENT EXIT — AMD ACCESS VIOLATION (0xC0000005)".to_owned(),
                    "Game Exited Silently on AMD GPU (0xC0000005)".to_owned(),
                    "pegasus.exe terminated with an access violation (0xC0000005) before a crash stack could be written. On AMD Radeon GPUs this typically happens inside amdxc64.dll (shader/PSO compilation), stale shader caches, or an incompatible FSR DLL."
                        .to_owned(),
                    "Clear the shader cache, update AMD Adrenalin drivers, keep PEGASUS_PSO_SEH_GUARD enabled, and try setting Upscaler to Native TAA2 or XeSS if bin\\fsr\\ DLLs are present."
                        .to_owned(),
                    Some(DoctorAction::ClearShaderCache),
                )
            } else {
                (
                    "SILENT EXIT — ACCESS VIOLATION (0xC0000005)".to_owned(),
                    "Game Exited Silently With Access Violation (0xC0000005)".to_owned(),
                    "pegasus.exe terminated unexpectedly with STATUS_ACCESS_VIOLATION (0xC0000005) without writing a runtime stack trace."
                        .to_owned(),
                    "Clear the shader cache, update your GPU driver, disable third-party overlays (RTSS/Afterburner/Discord), and copy a Safe Report if reproducible."
                        .to_owned(),
                    Some(DoctorAction::ClearShaderCache),
                )
            }
        } else if latest_lower.contains("0xc0000409")
            || latest_lower.contains("status_stack_buffer_overrun")
        {
            (
                "SILENT EXIT — FAST-FAIL ABORT (0xC0000409)".to_owned(),
                "Windows Fast-Fail Security Abort (0xC0000409)".to_owned(),
                "The process terminated immediately via Windows __fastfail (STATUS_STACK_BUFFER_OVERRUN), which bypasses normal crash handlers. Common triggers are GPU driver stack corruption, third-party overlay hooks, or mismatched upscaler DLLs."
                    .to_owned(),
                "Clear the shader cache, disable overlays/injectors, verify GPU drivers are up to date, and test with Upscaler set to Native TAA2."
                    .to_owned(),
                Some(DoctorAction::ClearShaderCache),
            )
        } else if latest_lower.contains("0x887a0005")
            || latest_lower.contains("dxgi_error_device_removed")
        {
            (
                "SILENT EXIT — GPU DEVICE REMOVED (0x887A0005)".to_owned(),
                "GPU Driver Reset / Device Removed (0x887A0005)".to_owned(),
                if is_amd_context {
                    "Windows reset your AMD GPU driver (DXGI_ERROR_DEVICE_REMOVED) and closed pegasus.exe cleanly without a CPU exception. Common causes are stale pipeline caches, VRAM pressure, or unstable GPU clocks/undervolts."
                        .to_owned()
                } else if is_intel_context {
                    "Windows reset your Intel Arc GPU driver (DXGI_ERROR_DEVICE_REMOVED) and closed pegasus.exe. Common causes are outdated Intel Graphics drivers, stale shader caches, or VRAM/RT build pressure."
                        .to_owned()
                } else if is_nvidia_context {
                    "Windows reset your NVIDIA GPU driver (DXGI_ERROR_DEVICE_REMOVED) and closed pegasus.exe. Common causes are NVIDIA's default 512 MiB shader heap limit, VRAM pressure, or unstable GPU overclocks/undervolts."
                        .to_owned()
                } else {
                    "Windows reset your GPU driver (DXGI_ERROR_DEVICE_REMOVED) and closed pegasus.exe. Common causes are stale shader caches, VRAM pressure, outdated GPU drivers, or unstable GPU clocks/undervolts."
                        .to_owned()
                },
                if is_amd_context {
                    "Clear the shader cache, revert any AMD Adrenalin undervolt/OC to stock, update AMD drivers, and lower Ray Tracing or Texture quality if VRAM is tight."
                        .to_owned()
                } else if is_intel_context {
                    "Update Intel Arc Graphics drivers to the latest WHQL release, clear the shader cache, keep PEGASUS_INTEL_RT_SAFE enabled (do not set to 0), try Intel XeSS or Native TAA2, and capture once with PEGASUS_D3D12_DEBUG=1 if filing a report."
                        .to_owned()
                } else if is_nvidia_context {
                    "Click 'Fix: Set 2048 MiB Heap' once (Admin UAC), revert NVIDIA GPU overclocks/undervolts, update NVIDIA Game Ready drivers, or clear the shader cache."
                        .to_owned()
                } else {
                    "Clear the shader cache, update your GPU drivers, revert any GPU overclock/undervolt to stock, and lower Ray Tracing or Texture quality if VRAM is tight."
                        .to_owned()
                },
                Some(if is_nvidia_context {
                    DoctorAction::ApplyNvShaderHeap
                } else {
                    DoctorAction::ClearShaderCache
                }),
            )
        } else if latest_lower.contains("0x887a0006")
            || latest_lower.contains("0x887a0007")
            || latest_lower.contains("dxgi_error_device_hung")
            || latest_lower.contains("dxgi_error_device_reset")
        {
            (
                "SILENT EXIT — GPU HANG / TDR (0x887A0006)".to_owned(),
                "GPU Driver Timed Out (Windows TDR Reset)".to_owned(),
                "A GPU workload exceeded Windows' 2-second timeout and triggered a driver reset (DXGI_ERROR_DEVICE_HUNG)."
                    .to_owned(),
                if is_nvidia_context {
                    "Revert NVIDIA GPU overclocks/undervolts to stock, update NVIDIA Game Ready drivers, clear the shader cache, and check Ray Tracing settings."
                        .to_owned()
                } else if is_amd_context {
                    "Revert any AMD Adrenalin undervolt/OC to stock, update AMD Adrenalin drivers, clear the shader cache, and check Ray Tracing settings."
                        .to_owned()
                } else if is_intel_context {
                    "Update Intel Arc Graphics drivers to the latest WHQL release, clear the shader cache, keep PEGASUS_INTEL_RT_SAFE enabled, try Intel XeSS or Native TAA2, and run once with PEGASUS_D3D12_DEBUG=1 if capturing a bug report."
                        .to_owned()
                } else {
                    "Clear the shader cache, reset GPU clocks/undervolts to stock, and update GPU drivers."
                        .to_owned()
                },
                Some(DoctorAction::ClearShaderCache),
            )
        } else if latest_lower.contains("0xc00000fd")
            || latest_lower.contains("status_stack_overflow")
        {
            (
                "SILENT EXIT — STACK OVERFLOW (0xC00000FD)".to_owned(),
                "Thread Stack Overflow (0xC00000FD)".to_owned(),
                "A runtime or GPU shader-compiler thread exhausted its stack space and Windows terminated the process."
                    .to_owned(),
                "Clear the shader cache and verify you are running the latest PegasusVI build; on Wine/Proton ensure PEGASUS_WORKER_STACK_MB is at least 64."
                    .to_owned(),
                Some(DoctorAction::ClearShaderCache),
            )
        } else if latest_lower.contains("0xc000001d")
            || latest_lower.contains("status_illegal_instruction")
        {
            (
                "SILENT EXIT — ILLEGAL INSTRUCTION (0xC000001D)".to_owned(),
                "Unsupported CPU Instruction (0xC000001D)".to_owned(),
                "pegasus.exe terminated on an unsupported CPU instruction (typically Xbox Zen 2 CLZERO on an Intel CPU when CLZERO patching is disabled)."
                    .to_owned(),
                "Ensure PEGASUS_PATCH_CLZERO is not set to 'off' and inspect PC Health."
                    .to_owned(),
                Some(DoctorAction::OpenHealthTab),
            )
        } else if latest_lower.contains("0x8007000e") || latest_lower.contains("e_outofmemory") {
            (
                "SILENT EXIT — OUT OF MEMORY (0x8007000E)".to_owned(),
                "System RAM or GPU VRAM Exhausted (0x8007000E)".to_owned(),
                "The process exited with E_OUTOFMEMORY after running out of GPU VRAM or Windows commit memory."
                    .to_owned(),
                "Disable High-VRAM Resident Mode, close background apps, and ensure Windows has a 16+ GiB pagefile."
                    .to_owned(),
                Some(DoctorAction::DisableHighVramResident),
            )
        } else if latest_lower.contains("0xc0000374")
            || latest_lower.contains("status_heap_corruption")
        {
            (
                "SILENT EXIT — HEAP CORRUPTION (0xC0000374)".to_owned(),
                "Process Heap Corruption (0xC0000374)".to_owned(),
                "Windows terminated pegasus.exe after detecting native heap corruption (often caused by a mismatched GPU/upscaler DLL or third-party overlay hook)."
                    .to_owned(),
                "Disable overlays/mods, verify bin\\ DLLs in PC Health, and clear the shader cache."
                    .to_owned(),
                Some(DoctorAction::OpenHealthTab),
            )
        } else {
            (
                "SILENT EXIT (UNEXPECTED TERMINATION)".to_owned(),
                "Game Exited Unexpectedly Without Crash Log".to_owned(),
                "pegasus.exe exited with a non-zero exit code before writing a standard crash dump. The launcher captured the exit code and log tail automatically."
                    .to_owned(),
                "Check the captured exit code and log tail below, clear the shader cache, or click 'Copy Safe Report' to share diagnostics."
                    .to_owned(),
                Some(DoctorAction::ClearShaderCache),
            )
        };
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag,
            title,
            plain_english,
            recommendation,
            evidence: ev,
            source_file: source_name.to_owned(),
            action,
        });
    }

    // 1. AMD driver PSO access violation (`0xC0000005` in `amdxc64.dll`)
    if latest_lower.contains("amdxc64.dll")
        && (latest_lower.contains("0xc0000005") || latest_lower.contains("access violation"))
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "AMD PSO CRASH (0xC0000005)".to_owned(),
            title: "AMD Driver Pipeline Compiler Crash (amdxc64.dll)".to_owned(),
            plain_english: "The AMD D3D12 shader compiler crashed while building a graphics pipeline. PegasusVI Pass 9 includes an automatic SEH PSO guard for this."
                .to_owned(),
            recommendation: "Update AMD Adrenalin drivers, clear the shader cache, and verify PEGASUS_PSO_SEH_GUARD is not disabled."
                .to_owned(),
            evidence: snippet_matching("amdxc64.dll"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ClearShaderCache),
        });
    }

    // 2. DXGI_ERROR_DEVICE_REMOVED (`0x887A0005`) — ignore informational `[advisor]` warning lines
    let has_real_device_removed = latest_slice.lines().any(|line| {
        let l = line.to_ascii_lowercase();
        !l.contains("[advisor]")
            && (l.contains("0x887a0005") || l.contains("dxgi_error_device_removed"))
    });
    if has_real_device_removed {
        let ev: String = latest_slice
            .lines()
            .rev()
            .find(|line| {
                let l = line.to_ascii_lowercase();
                !l.contains("[advisor]")
                    && (l.contains("0x887a0005") || l.contains("dxgi_error_device_removed"))
            })
            .map(|s| s.trim().chars().take(130).collect())
            .unwrap_or_default();
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "GPU DEVICE REMOVED (0x887A0005)".to_owned(),
            title: "Graphics Driver Reset / Device Lost".to_owned(),
            plain_english: if is_amd_context {
                "Windows reset your AMD GPU driver mid-session (DXGI_ERROR_DEVICE_REMOVED). Common causes are stale pipeline caches, VRAM exhaustion, or an unstable GPU undervolt/overclock."
                    .to_owned()
            } else if is_intel_context {
                "Windows reset your Intel Arc GPU driver mid-session (DXGI_ERROR_DEVICE_REMOVED). Common causes are outdated Intel Graphics drivers, stale shader caches, or VRAM/RT build pressure."
                    .to_owned()
            } else if is_nvidia_context {
                "Windows reset your NVIDIA GPU driver mid-session. On NVIDIA GPUs, this is most commonly triggered by the default 512 MiB driver shader heap filling up or an unstable GPU overclock/undervolt."
                    .to_owned()
            } else {
                "Windows reset your GPU driver mid-session (DXGI_ERROR_DEVICE_REMOVED). Common causes are stale shader caches, VRAM exhaustion, outdated GPU drivers, or an unstable overclock/undervolt."
                    .to_owned()
            },
            recommendation: if is_amd_context {
                "Clear the shader cache, revert AMD Adrenalin undervolt/OC to stock, update AMD drivers, or lower Ray Tracing quality."
                    .to_owned()
            } else if is_intel_context {
                "Update Intel Arc Graphics drivers to the latest WHQL release, clear the shader cache, keep PEGASUS_INTEL_RT_SAFE enabled, try Intel XeSS or Native TAA2, or run once with PEGASUS_D3D12_DEBUG=1 for diagnostics."
                    .to_owned()
            } else if is_nvidia_context {
                "Click 'Set 2048 MiB Heap' once (Admin UAC), revert NVIDIA GPU overclocks/undervolts, update NVIDIA Game Ready drivers, or lower Ray Tracing settings."
                    .to_owned()
            } else {
                "Clear the shader cache, update GPU drivers, revert any GPU overclock/undervolt to stock, or lower Ray Tracing quality."
                    .to_owned()
            },
            evidence: format_unix_timestamps_in_text(&ev),
            source_file: source_name.to_owned(),
            action: Some(if is_nvidia_context {
                DoctorAction::ApplyNvShaderHeap
            } else {
                DoctorAction::ClearShaderCache
            }),
        });
    }

    // 3. DXGI_ERROR_DEVICE_HUNG (`0x887A0006`) or DEVICE_RESET (`0x887A0007`)
    if latest_lower.contains("0x887a0006")
        || latest_lower.contains("0x887a0007")
        || latest_lower.contains("dxgi_error_device_hung")
        || latest_lower.contains("dxgi_error_device_reset")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "GPU HANG / TDR (0x887A0006)".to_owned(),
            title: "GPU Timed Out (Windows TDR Reset)".to_owned(),
            plain_english: "A GPU command took longer than Windows' 2-second driver timeout and was reset. Often caused by unstable overclocks, VRAM pressure, or stale cached shaders."
                .to_owned(),
            recommendation: if is_nvidia_context {
                "Revert NVIDIA GPU overclocks/undervolts to stock, update NVIDIA Game Ready drivers, clear the shader cache, or lower shadow/RT settings."
                    .to_owned()
            } else if is_amd_context {
                "Revert AMD Adrenalin undervolt/OC to stock, update AMD Adrenalin drivers, clear the shader cache, or lower shadow/RT settings."
                    .to_owned()
            } else if is_intel_context {
                "Update Intel Arc Graphics drivers to the latest WHQL release, clear the shader cache, keep PEGASUS_INTEL_RT_SAFE enabled, try Intel XeSS or Native TAA2, or run once with PEGASUS_D3D12_DEBUG=1 if filing a bug report."
                    .to_owned()
            } else {
                "Revert GPU overclocks to stock, clear shader cache, or lower shadow/RT settings."
                    .to_owned()
            },
            evidence: snippet_matching("887a000"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ClearShaderCache),
        });
    }

    // 4. Out of VRAM / E_OUTOFMEMORY (`0x8007000E`)
    if latest_lower.contains("outofvram")
        || latest_lower.contains("ewarnoutofvram")
        || latest_lower.contains("e_outofmemory")
        || latest_lower.contains("0x8007000e")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "OUT OF VRAM (0x8007000E)".to_owned(),
            title: "Video Memory Exhausted".to_owned(),
            plain_english: "The title exceeded available GPU VRAM. High-VRAM Resident Mode or high shadow/texture quality can overflow cards with under 20 GiB."
                .to_owned(),
            recommendation: "Turn High-VRAM Resident Mode OFF on the Play tab and lower Texture Detail or Ray Tracing in F1."
                .to_owned(),
            evidence: snippet_matching("outof"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::DisableHighVramResident),
        });
    }

    // 5. Illegal instruction (`0xC000001D` — Intel / non-CLZERO CPU)
    if latest_lower.contains("0xc000001d") || latest_lower.contains("status_illegal_instruction") {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "ILLEGAL INSTRUCTION (0xC000001D)".to_owned(),
            title: "CPU Instruction Not Supported (CLZERO / AVX)".to_owned(),
            plain_english: "The Xbox Series binary executed an AMD Zen-specific `CLZERO` instruction on a CPU without hardware support."
                .to_owned(),
            recommendation: "Ensure PEGASUS_PATCH_CLZERO is NOT set to 'off' (Pass 9 auto-patches CLZERO on Intel CPUs)."
                .to_owned(),
            evidence: snippet_matching("c000001d"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::OpenHealthTab),
        });
    }

    // 6. Missing core DLL — require DLL name and failure indicator on the SAME log line
    let missing_dll_line = latest_slice.lines().rev().find(|line| {
        let l = line.to_ascii_lowercase();
        let mentions_dll = l.contains("d3d12core.dll")
            || l.contains("sdl3.dll")
            || l.contains("vcruntime140.dll")
            || l.contains("msvcp140.dll");
        let mentions_err = l.contains("not found")
            || l.contains("could not load")
            || l.contains("failed to load")
            || l.contains("0xc0000135")
            || (l.contains("missing") && !l.contains("0 missing"));
        mentions_dll && mentions_err
    });
    if let Some(ev_line) = missing_dll_line {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "MISSING RUNTIME DLL".to_owned(),
            title: "Required Runtime Library Missing".to_owned(),
            plain_english: "A required runtime library (Agility SDK D3D12Core.dll, SDL3.dll, or Visual C++ Redistributable) failed to load."
                .to_owned(),
            recommendation: "Run PC Health Auto-Fix to inspect missing DLLs or reinstall the runtime package."
                .to_owned(),
            evidence: ev_line.trim().chars().take(130).collect(),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::OpenHealthTab),
        });
    }

    // 7. Save file sharing violation (`0x80070020` / `ERROR_SHARING_VIOLATION`)
    if latest_lower.contains("sharing violation")
        || latest_lower.contains("0x80070020")
        || latest_lower.contains("being used by another process")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Warning,
            code_tag: "FILE LOCK (0x80070020)".to_owned(),
            title: "Save / Storage File Locked by Another Process".to_owned(),
            plain_english: "Windows Defender, an antivirus scanner, or OneDrive temporarily locked a file inside `data\\7952987A\\` while the title wrote to it."
                .to_owned(),
            recommendation: "Add a Windows Security exclusion for your PegasusVI `data\\7952987A\\` folder and pause cloud sync."
                .to_owned(),
            evidence: snippet_matching("sharing"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::OpenSavesFolder),
        });
    }

    // 8. D3D12 XDXR / Root Signature serialization error (`0x887E0003`)
    if latest_lower.contains("0x887e0003")
        || latest_lower.contains("d3d12serializeversionedrootsignature")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Warning,
            code_tag: "D3D12 ROOT SIG (0x887E0003)".to_owned(),
            title: "D3D12 Root Signature / Stale Cache Exception".to_owned(),
            plain_english: "A D3D12 root signature or DXR state object failed validation (commonly seen in older logs before a shader-cache rebuild or Agility SDK update)."
                .to_owned(),
            recommendation: format!(
                "Clear the shader cache and run Pre-Warm Shaders once so all pipelines match v{}.",
                pegasus_core::VERSION
            ),
            evidence: snippet_matching("rootsignature"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ClearShaderCache),
        });
    }

    // 9. NVIDIA 512 MiB shader heap advisor warning (never shown on AMD or Intel GPUs)
    if !is_amd_context
        && !is_intel_context
        && lower.contains("nvidia shader heap is at default 512 mib")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Warning,
            code_tag: "NVIDIA 512 MiB HEAP".to_owned(),
            title: "NVIDIA Driver Shader Heap Still at 512 MiB Default".to_owned(),
            plain_english: "PegasusVI's startup advisor detected NVIDIA's default 512 MiB shader heap, which can cause 0x887A0005 Device Lost crashes after loading many pipelines."
                .to_owned(),
            recommendation: "Click 'Fix: Set 2048 MiB Heap' to apply NVIDIA profile setting 0x001ABC0F once."
                .to_owned(),
            evidence: snippet_matching("512 mib"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ApplyNvShaderHeap),
        });
    }

    // 10. AMD Wave64 / shader translator refusal
    if latest_lower.contains("wave sum of 16-bit floats where not every lane runs")
        || latest_lower.contains("lane mask holding lanes elsewhere read as data")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "WAVE64 SHADER TRANSLATION".to_owned(),
            title: "AMD Wave64 Compute Shader Translation Failure".to_owned(),
            plain_english: "A console Wave64 compute shader failed translation under native AMD Wave64 mode."
                .to_owned(),
            recommendation: "Update to PegasusVI v3.1.0+ (fixes Wave64 convergence lowering) and clear the shader cache."
                .to_owned(),
            evidence: snippet_matching("not supported"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ClearShaderCache),
        });
    }

    // 11. AMD FidelityFX / FSR runtime DLL fault or rejection (e.g. FSR 4 DLL on RDNA 2)
    if latest_lower.contains("pegasus ffx: caught")
        || latest_lower.contains("pegasus fsr: upscaler context creation failed")
        || latest_lower.contains("pegasus fsr: dispatch failed")
    {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Warning,
            code_tag: "AMD FSR RUNTIME FAULT".to_owned(),
            title: "AMD FidelityFX / FSR Upscaler DLL Failed".to_owned(),
            plain_english: "The external FidelityFX upscaler DLL (`bin\\fsr\\amd_fidelityfx_*.dll`) rejected the context or faulted (for example an FSR 4 DLL on an RDNA 2 GPU). PegasusVI automatically falls back to Native TAA2."
                .to_owned(),
            recommendation: "Switch Upscaler to Native TAA2 or Intel XeSS in the Play tab, or replace `bin\\fsr\\` with FSR 3.1.x DLLs compatible with your GPU."
                .to_owned(),
            evidence: snippet_matching("pegasus f"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::OpenHealthTab),
        });
    }

    // 11b. Title Xbox FSR4 fallback (`FFX FSR4 ACO: DeserializeComputePipelineStateX FAILED`)
    // when Series S (or FSR mode) runs without host `bin\fsr\amd_fidelityfx_loader_dx12.dll`.
    if latest_lower.contains("ffx fsr4 aco: deserializecomputepipelinestatex failed") {
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Warning,
            code_tag: "MISSING HOST AMD FSR PACK".to_owned(),
            title: "Xbox Series S FSR4 Fallback Without Host FSR DLLs".to_owned(),
            plain_english: "The title fell back to its internal Xbox FSR4 DLL (`FFX_FSR4_PASS_*` deserialization failed) because the host AMD FSR pack (`bin\\fsr\\amd_fidelityfx_loader_dx12.dll`) is not installed. Without a host upscaler, resolution scaling stays locked at 2160p and Series S can reset the GPU."
                .to_owned(),
            recommendation: "Open PC Health and install the official AMD FSR pack (or switch Console Profile to Series X / Upscaler to Intel XeSS or Native TAA2)."
                .to_owned(),
            evidence: snippet_matching("ffx fsr4 aco"),
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::OpenHealthTab),
        });
    }

    // 12. Standalone fast-fail / stack overflow / heap corruption (when not already covered by `[SILENT_EXIT]`)
    if !latest_lower.contains("[silent_exit]") {
        if latest_lower.contains("0xc0000409")
            || latest_lower.contains("status_stack_buffer_overrun")
        {
            found.push(CrashDiagnosis {
                severity: DiagnosisSeverity::Critical,
                code_tag: "FAST-FAIL ABORT (0xC0000409)".to_owned(),
                title: "Windows Fast-Fail Abort (0xC0000409)".to_owned(),
                plain_english: "A fatal stack-buffer-overrun / __fastfail abort occurred inside the process or a loaded driver DLL."
                    .to_owned(),
                recommendation: "Clear the shader cache, update GPU drivers, and disable third-party overlay injectors."
                    .to_owned(),
                evidence: snippet_matching("c0000409"),
                source_file: source_name.to_owned(),
                action: Some(DoctorAction::ClearShaderCache),
            });
        }
        if latest_lower.contains("0xc00000fd") || latest_lower.contains("status_stack_overflow") {
            found.push(CrashDiagnosis {
                severity: DiagnosisSeverity::Critical,
                code_tag: "STACK OVERFLOW (0xC00000FD)".to_owned(),
                title: "Thread Stack Overflow (0xC00000FD)".to_owned(),
                plain_english:
                    "A thread exhausted its stack space during pipeline compilation or execution."
                        .to_owned(),
                recommendation: "Clear the shader cache and update GPU drivers.".to_owned(),
                evidence: snippet_matching("c00000fd"),
                source_file: source_name.to_owned(),
                action: Some(DoctorAction::ClearShaderCache),
            });
        }
        if latest_lower.contains("0xc0000374") || latest_lower.contains("status_heap_corruption") {
            found.push(CrashDiagnosis {
                severity: DiagnosisSeverity::Critical,
                code_tag: "HEAP CORRUPTION (0xC0000374)".to_owned(),
                title: "Native Heap Corruption (0xC0000374)".to_owned(),
                plain_english: "Windows detected heap corruption in the process or an injected/driver DLL."
                    .to_owned(),
                recommendation: "Disable third-party overlays/mods, verify runtime DLLs in PC Health, and clear the shader cache."
                    .to_owned(),
                evidence: snippet_matching("c0000374"),
                source_file: source_name.to_owned(),
                action: Some(DoctorAction::OpenHealthTab),
            });
        }
    }

    // 13. Generic unhandled exception fallback in `crashes.log`
    if found.is_empty() && latest_lower.contains("unhandled exception") {
        let ev = snippet_matching("unhandled exception");
        found.push(CrashDiagnosis {
            severity: DiagnosisSeverity::Critical,
            code_tag: "UNHANDLED EXCEPTION".to_owned(),
            title: "Unhandled Title / Runtime Exception Recorded".to_owned(),
            plain_english: "An unhandled exception was recorded in the crash log. Review the faulting module below or copy a privacy-scrubbed diagnostic report."
                .to_owned(),
            recommendation: "Try clearing the shader cache, verifying PC Health, and sharing the scrubbed report if reproducible."
                .to_owned(),
            evidence: ev,
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ClearShaderCache),
        });
    }

    found
}

/// Scans runtime logs (`logs\crashes.log`, `data\7952987A\crashes.log`, `logs\play.log`,
/// `logs\pegasus.log`, `pegasus.log`, and `*.dmp`) and produces a structured plain-English `DoctorReport`.
#[cfg(test)]
pub fn analyze_runtime_logs(runtime_root: &Path, game_dir: Option<&Path>) -> DoctorReport {
    analyze_runtime_logs_for_vendor(runtime_root, game_dir, None)
}

/// GPU-vendor-aware runtime log analyzer that formats `unix time <ts>` into local
/// `YYYY-MM-DD HH:MM`, downgrades stale historical crashes when a newer `logs\play.log`
/// completed cleanly, and tailors GPU TDR advice to the user's actual GPU vendor.
pub fn analyze_runtime_logs_for_vendor(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    gpu_vendor: Option<GpuVendor>,
) -> DoctorReport {
    // Wait briefly if a game process just exited so any launcher-synthesized `[SILENT_EXIT]`
    // entry is flushed to `logs\crashes.log` before scanning.
    crate::runtime::wait_for_exited_game_report(std::time::Duration::from_millis(500));

    let candidates: [(&str, PathBuf); 5] = [
        (
            "logs\\crashes.log",
            runtime_root.join("logs").join("crashes.log"),
        ),
        (
            "data\\7952987A\\crashes.log",
            runtime_root
                .join("data")
                .join("7952987A")
                .join("crashes.log"),
        ),
        ("logs\\play.log", runtime_root.join("logs").join("play.log")),
        (
            "logs\\pegasus.log",
            runtime_root.join("logs").join("pegasus.log"),
        ),
        ("pegasus.log", runtime_root.join("pegasus.log")),
    ];

    let mut inspected_logs = Vec::new();
    let mut diagnoses = Vec::new();
    let mut tail_snippets = Vec::new();
    let mut crash_timestamps: Vec<(String, u64)> = Vec::new();
    let mut latest_clean_play_ts: Option<u64> = None;

    for (label, path) in &candidates {
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        if content.trim().is_empty() {
            continue;
        }
        inspected_logs.push((*label).to_owned());
        let file_diags = diagnose_log_text_for_vendor(label, &content, gpu_vendor);

        let is_crash_log = label.ends_with("crashes.log");
        if is_crash_log {
            if let Some(ts) =
                extract_latest_unix_time(&content).or_else(|| file_mtime_unix_secs(path))
            {
                crash_timestamps.push(((*label).to_owned(), ts));
            }
        } else if *label == "logs\\play.log" {
            let play_has_critical = file_diags
                .iter()
                .any(|d| d.severity == DiagnosisSeverity::Critical);
            if !play_has_critical
                && let Some(ts) =
                    extract_latest_unix_time(&content).or_else(|| file_mtime_unix_secs(path))
            {
                latest_clean_play_ts = Some(ts);
            }
        }

        diagnoses.extend(file_diags);

        let last_lines: Vec<&str> = content.lines().rev().take(12).collect();
        if !last_lines.is_empty() {
            let mut block = format!("--- {label} (latest lines) ---\n");
            for line in last_lines.into_iter().rev() {
                block.push_str(&format_unix_timestamps_in_text(line));
                block.push('\n');
            }
            tail_snippets.push(block);
        }
    }

    // Downgrade historical `crashes.log` entries when a newer `logs\play.log` session ran cleanly!
    if let Some(clean_ts) = latest_clean_play_ts {
        for diag in &mut diagnoses {
            if diag.severity == DiagnosisSeverity::Critical
                && diag.source_file.ends_with("crashes.log")
                && let Some((_, crash_ts)) = crash_timestamps
                    .iter()
                    .find(|(src, _)| src == &diag.source_file)
                && clean_ts > *crash_ts
            {
                diag.severity = DiagnosisSeverity::Historical;
                let when = format_unix_local_datetime(*crash_ts);
                diag.plain_english = format!(
                    "Historical crash from {when} — a newer PegasusVI session in logs\\play.log ran cleanly since this event. {}",
                    diag.plain_english
                );
            }
        }
    }

    // Count crash minidumps in runtime root, `logs/`, and `data/7952987A/`.
    let mut dmp_count = 0usize;
    for dir in [
        runtime_root.to_path_buf(),
        runtime_root.join("logs"),
        runtime_root.join("data").join("7952987A"),
    ] {
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                if ent
                    .path()
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("dmp"))
                {
                    dmp_count += 1;
                }
            }
        }
    }

    // Sort active Critical ahead of Warning ahead of Historical ahead of Healthy, deduplicating by code_tag.
    diagnoses.sort_by_key(|d| match d.severity {
        DiagnosisSeverity::Critical => 0,
        DiagnosisSeverity::Warning => 1,
        DiagnosisSeverity::Historical => 2,
        DiagnosisSeverity::Healthy => 3,
    });
    let mut deduped: Vec<CrashDiagnosis> = Vec::new();
    for d in diagnoses {
        if !deduped.iter().any(|x| x.code_tag == d.code_tag) {
            deduped.push(d);
        }
    }

    let primary = if let Some(first) = deduped.first().cloned() {
        first
    } else {
        CrashDiagnosis {
            severity: DiagnosisSeverity::Healthy,
            code_tag: "ALL CLEAR".to_owned(),
            title: "No Crashes Detected — System Healthy!".to_owned(),
            plain_english: "Your recent PegasusVI logs show zero fatal crashes or GPU resets."
                .to_owned(),
            recommendation: "You are ready to play. Use 'Copy Safe Report' anytime you want a scrubbed hardware & config summary."
                .to_owned(),
            evidence: if inspected_logs.is_empty() {
                "No crash logs created yet.".to_owned()
            } else {
                format!("Scanned: {}", inspected_logs.join(", "))
            },
            source_file: "clean".to_owned(),
            action: None,
        }
    };
    let additional = if deduped.len() > 1 {
        deduped.into_iter().skip(1).collect()
    } else {
        Vec::new()
    };

    let raw_tail = tail_snippets.join("\n");
    let raw_tail_sanitized = scrub_privacy_paths(&raw_tail, runtime_root, game_dir);

    DoctorReport {
        primary,
        additional,
        dmp_count,
        inspected_logs,
        raw_tail_sanitized,
    }
}

/// Scrubs Windows usernames, `%USERPROFILE%`, install paths, and `<Drive>:\Users\<name>`
/// patterns case-insensitively so reports are safe to share publicly.
pub fn scrub_privacy_paths(input: &str, runtime_root: &Path, game_dir: Option<&Path>) -> String {
    let mut out = input.to_owned();

    let replace_ci = |haystack: &mut String, needle: &str, replacement: &str| {
        if needle.len() < 3 {
            return;
        }
        let needle_low = needle.to_ascii_lowercase();
        let mut search_from = 0usize;
        while let Some(rel) = haystack[search_from..]
            .to_ascii_lowercase()
            .find(&needle_low)
        {
            let start = search_from + rel;
            let end = start + needle.len();
            haystack.replace_range(start..end, replacement);
            search_from = start + replacement.len();
        }
    };

    // 1. Replace runtime root and game dir first (more specific than user profile).
    let rt_str = runtime_root.to_string_lossy();
    replace_ci(&mut out, &rt_str, "<PEGASUS_DIR>");
    replace_ci(&mut out, &rt_str.replace('\\', "/"), "<PEGASUS_DIR>");

    if let Some(gd) = game_dir {
        let gd_str = gd.to_string_lossy();
        replace_ci(&mut out, &gd_str, "<GAME_DIR>");
        replace_ci(&mut out, &gd_str.replace('\\', "/"), "<GAME_DIR>");
    }

    // 2. Replace `%USERPROFILE%` and `%USERNAME%`.
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = profile.trim();
        replace_ci(&mut out, p, "<USERPROFILE>");
        replace_ci(&mut out, &p.replace('\\', "/"), "<USERPROFILE>");
    }
    if let Ok(user) = std::env::var("USERNAME") {
        let u = user.trim();
        if u.len() >= 2 {
            replace_ci(&mut out, &format!("\\{u}\\"), "\\<USER>\\");
            replace_ci(&mut out, &format!("/{u}/"), "/<USER>/");
        }
    }

    // 3. Generic `X:\Users\<segment>` / `X:/Users/<segment>` pattern scrub.
    out = scrub_generic_users_paths(&out);
    out
}

fn scrub_generic_users_paths(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let rem = &input[i..];
        let matched = (rem.len() >= 9
            && bytes[i].is_ascii_alphabetic()
            && bytes[i + 1] == b':'
            && (bytes[i + 2] == b'\\' || bytes[i + 2] == b'/')
            && rem[3..].to_ascii_lowercase().starts_with("users")
            && matches!(bytes.get(i + 8), Some(b'\\' | b'/')))
        .then_some(i + 9);

        if let Some(user_start) = matched {
            // Scan ahead to find a path separator (`\`/`/`) or closing quote so usernames
            // containing spaces (e.g. `C:\Users\John Doe\Documents`) are scrubbed intact
            // without consuming unrelated prose after a bare unquoted path.
            let mut seg_end = user_start;
            while seg_end < bytes.len()
                && !matches!(
                    bytes[seg_end],
                    b'\\' | b'/' | b'\t' | b'\r' | b'\n' | b'"' | b'\'' | b')' | b',' | b':'
                )
            {
                seg_end += 1;
            }
            let user_end = if matches!(bytes.get(seg_end), Some(b'\\' | b'/' | b'"' | b'\'')) {
                seg_end
            } else {
                let mut end = user_start;
                while end < seg_end && bytes[end] != b' ' {
                    end += 1;
                }
                end
            };
            out.push_str("<USERPROFILE>");
            i = user_end;
        } else {
            let ch = rem.chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Builds a concise, privacy-scrubbed diagnostic report ready to paste into a bug report.
pub fn build_safe_diagnostic_report(
    runtime_root: &Path,
    game_dir: Option<&Path>,
    hw: &HardwareProfile,
    qs: &QuickSettings,
    health: &HealthReport,
    doctor: &DoctorReport,
) -> String {
    let parity_label = if qs.is_console_parity() {
        "1:1".to_owned()
    } else {
        format!("custom(+{})", qs.fidelity_override_count())
    };
    let raw = format!(
        "=== PegasusVI v{} Safe Diagnostic Report ===\n\
         GPU        : {} ({:.1} GiB VRAM, budget={:.1} GiB, used={:.1} GiB, tier={}, ReBAR={:?})\n\
         CPU        : {} [{}] ({} threads, CLZERO={}, AVX-512={})\n\
         Memory     : {:.0} GiB RAM, {:.1} GiB disk free\n\
         Settings   : profile={}, parity={}, resident={}, upscaler={}, mode={}, generator={}, fg={}, hud={}\n\
         PC Health  : {} OK, {} WARN, {} MISSING\n\
         Crash Doc  : [{}] {} — {}\n\
         Evidence   : {}\n\
         Minidumps  : {}\n\n\
         {}",
        pegasus_core::VERSION,
        hw.gpu_name,
        hw.vram_gib(),
        hw.vram_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.vram_usage_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.vram_tier.badge_label(),
        hw.rebar_gpu_upload,
        hw.cpu_brand,
        hw.cpu_vendor,
        hw.cpu_threads,
        hw.has_clzero,
        hw.has_avx512,
        hw.ram_gib(),
        hw.disk_free_gib(),
        qs.console_profile.label(),
        parity_label,
        if qs.high_vram_resident { "on" } else { "off" },
        qs.upscaler.label(),
        qs.upscaler_mode.unwrap_or("custom"),
        qs.frame_generator.label(),
        qs.frame_gen.label(),
        qs.hud_mode.label(),
        health.ok_count,
        health.warn_count,
        health.missing_count,
        doctor.primary.code_tag,
        doctor.primary.title,
        doctor.primary.plain_english,
        doctor.primary.evidence,
        doctor.dmp_count,
        doctor.raw_tail_sanitized,
    );
    scrub_privacy_paths(&raw, runtime_root, game_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnoses_all_major_crash_modes() {
        let amd = diagnose_log_text(
            "crashes.log",
            "unhandled exception 0xc0000005 at amdxc64.dll+0x1234",
        );
        assert!(amd.iter().any(|d| d.code_tag.contains("AMD PSO")));

        let dev_lost = diagnose_log_text(
            "play.log",
            "ERROR: DXGI_ERROR_DEVICE_REMOVED (0x887A0005) during present",
        );
        assert!(dev_lost.iter().any(|d| d.code_tag.contains("0x887A0005")));

        let vram = diagnose_log_text("play.log", "WARN eWarnOutOfVRAM budget exceeded");
        assert!(vram.iter().any(|d| d.code_tag.contains("OUT OF VRAM")));

        let clzero = diagnose_log_text(
            "crashes.log",
            "unhandled exception 0xc000001d STATUS_ILLEGAL_INSTRUCTION",
        );
        assert!(clzero.iter().any(|d| d.code_tag.contains("0xC000001D")));

        let heap = diagnose_log_text(
            "play.log",
            "[advisor] NVIDIA shader heap is at default 512 MiB (can cause 0x887A0005)\nbound game_scarlett_master.exe: 0 missing\nVCRUNTIME140.dll+0x55a9",
        );
        assert!(heap.iter().any(|d| d.code_tag.contains("512 MiB")));
        assert!(
            !heap.iter().any(|d| d.code_tag.contains("0x887A0005")),
            "advisor line must not trigger false critical Device Lost"
        );
        assert!(
            !heap
                .iter()
                .any(|d| d.code_tag.contains("MISSING RUNTIME DLL")),
            "0 missing must not trigger false missing DLL"
        );
    }

    #[test]
    fn privacy_scrubber_strips_usernames_and_install_dirs() {
        let rt = Path::new(r"E:\SecretGames\pegasus-v2");
        let gd = Path::new(r"E:\SecretGames\TitleRoot");
        let dirty = r#"Loaded E:\SecretGames\pegasus-v2\bin\pegasus.exe for C:\Users\AliceSmith\Documents\test.log and E:/SecretGames/TitleRoot/game.exe and C:\Users\John Doe\Documents\save.dat and "C:\Users\Jane Mary Doe" and Dir C:\Users\BobSmith failed"#;
        let clean = scrub_privacy_paths(dirty, rt, Some(gd));
        assert!(!clean.contains("AliceSmith"));
        assert!(!clean.contains("John"));
        assert!(!clean.contains("Doe"));
        assert!(!clean.contains("Jane"));
        assert!(!clean.contains("BobSmith"));
        assert!(!clean.contains("SecretGames"));
        assert!(clean.contains("<PEGASUS_DIR>"));
        assert!(clean.contains("<GAME_DIR>"));
        assert!(clean.contains(r"<USERPROFILE>\Documents\save.dat"));
        assert!(clean.contains("\"<USERPROFILE>\""));
        assert!(clean.contains("Dir <USERPROFILE> failed"));
    }

    #[test]
    fn diagnoses_silent_exit_wave64_fsr_and_amd_device_removed() {
        let silent_amd = diagnose_log_text(
            "logs\\crashes.log",
            "unix time 1750000100, process 9001\n\
             [SILENT_EXIT] pegasus.exe exited unexpectedly with code 0xc0000005 (STATUS_ACCESS_VIOLATION — invalid memory)\n\
             \x20 duration: 31.2s\n\
             \x20 gpu: AMD — AMD Radeon RX 6700 XT (PCI 0x1002)\n",
        );
        assert!(
            silent_amd
                .iter()
                .any(|d| d.code_tag.contains("SILENT EXIT") && d.code_tag.contains("AMD"))
        );

        let silent_fastfail = diagnose_log_text(
            "logs\\crashes.log",
            "unix time 1750000200, process 9002\n\
             [SILENT_EXIT] pegasus.exe exited unexpectedly with code 0xc0000409 (STATUS_STACK_BUFFER_OVERRUN — fastfail)\n",
        );
        assert!(
            silent_fastfail
                .iter()
                .any(|d| d.code_tag.contains("0xC0000409"))
        );

        let silent_tdr = diagnose_log_text(
            "logs\\crashes.log",
            "unix time 1750000300, process 9003\n\
             [SILENT_EXIT] pegasus.exe exited unexpectedly with code 0x887a0006 (DXGI_ERROR_DEVICE_HUNG — TDR)\n",
        );
        assert!(silent_tdr.iter().any(|d| d.code_tag.contains("0x887A0006")));

        let wave64 = diagnose_log_text(
            "logs\\play.log",
            "error: a wave sum of 16-bit floats where not every lane runs is not supported",
        );
        assert!(wave64.iter().any(|d| d.code_tag.contains("WAVE64 SHADER")));

        let fsr_fault = diagnose_log_text(
            "logs\\play.log",
            "pegasus ffx: caught SEH exception 0xc0000005 during ffxCreateContext(upscale)",
        );
        assert!(
            fsr_fault
                .iter()
                .any(|d| d.code_tag.contains("AMD FSR RUNTIME FAULT"))
        );

        let amd_dev_lost = diagnose_log_text(
            "logs\\play.log",
            "gpu: AMD Radeon RX 6900 XT\nDXGI_ERROR_DEVICE_REMOVED (0x887A0005)",
        );
        let dev_diag = amd_dev_lost
            .iter()
            .find(|d| d.code_tag.contains("0x887A0005"))
            .expect("device removed diagnosis");
        assert_eq!(dev_diag.action, Some(DoctorAction::ClearShaderCache));
        assert!(dev_diag.plain_english.contains("AMD"));
    }

    #[test]
    fn analyze_runtime_logs_picks_up_synthesized_logs_crashes_file() {
        let base =
            std::env::temp_dir().join(format!("pegasus-doctor-silent-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("logs")).unwrap();
        fs::write(
            base.join("logs").join("crashes.log"),
            "unix time 1750000500, process 777\n\
             [SILENT_EXIT] pegasus.exe exited unexpectedly with code 0xc0000005 (STATUS_ACCESS_VIOLATION — memory fault)\n\
             \x20 duration: 22.0s\n\
             \x20 gpu: AMD — AMD Radeon RX 6700 XT (PCI 0x1002)\n",
        )
        .unwrap();

        let report = analyze_runtime_logs(&base, None);
        assert_eq!(report.primary.severity, DiagnosisSeverity::Critical);
        assert!(report.primary.code_tag.contains("SILENT EXIT"));
        assert!(
            report
                .inspected_logs
                .iter()
                .any(|l| l == "logs\\crashes.log")
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn vendor_aware_tdr_advice_never_gives_amd_adrenalin_advice_to_nvidia_users() {
        // Even if an old log mentioned AMD somewhere or is generic, explicit NVIDIA hardware
        // must get NVIDIA advice and NEVER AMD Adrenalin advice.
        let tdr_log = "unix time 1750000300, process 9003\n\
             [SILENT_EXIT] pegasus.exe exited unexpectedly with code 0x887a0006 (DXGI_ERROR_DEVICE_HUNG — TDR)\n\
             DXGI_ERROR_DEVICE_REMOVED (0x887A0005)\n";

        let nv =
            diagnose_log_text_for_vendor("logs\\crashes.log", tdr_log, Some(GpuVendor::Nvidia));
        assert!(!nv.is_empty());
        for d in &nv {
            let combined = format!("{} {}", d.plain_english, d.recommendation).to_ascii_lowercase();
            assert!(
                !combined.contains("adrenalin") && !combined.contains("amd "),
                "NVIDIA user must NEVER see AMD/Adrenalin advice: {combined}"
            );
            assert!(
                combined.contains("nvidia"),
                "NVIDIA user should get NVIDIA-specific advice: {combined}"
            );
        }

        let amd = diagnose_log_text_for_vendor("logs\\crashes.log", tdr_log, Some(GpuVendor::Amd));
        assert!(
            amd.iter()
                .any(|d| d.recommendation.to_ascii_lowercase().contains("adrenalin"))
        );

        let intel =
            diagnose_log_text_for_vendor("logs\\crashes.log", tdr_log, Some(GpuVendor::Intel));
        for d in &intel {
            let combined = format!("{} {}", d.plain_english, d.recommendation).to_ascii_lowercase();
            assert!(!combined.contains("adrenalin"));
            assert!(combined.contains("intel"));
        }
    }

    #[test]
    fn formats_unix_time_to_human_local_datetime_and_demotes_historical_crashes() {
        let formatted = format_unix_timestamps_in_text("unix time 1750000500, process 777");
        assert!(
            !formatted.contains("unix time 1750000500"),
            "raw unix time must be converted: {formatted}"
        );
        assert!(
            formatted.len() >= 16
                && formatted.as_bytes()[4] == b'-'
                && formatted.as_bytes()[7] == b'-',
            "expected YYYY-MM-DD HH:MM prefix: {formatted}"
        );

        let base = std::env::temp_dir().join(format!(
            "pegasus-doctor-historical-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("logs")).unwrap();
        // Old crash at unix time 1700000000 (2023)
        fs::write(
            base.join("logs").join("crashes.log"),
            "unix time 1700000000, process 100\n\
             [SILENT_EXIT] pegasus.exe exited unexpectedly with code 0x887a0006 (DXGI_ERROR_DEVICE_HUNG)\n",
        )
        .unwrap();
        // Clean session in logs\play.log written NOW (mtime > 1700000000) with zero crashes
        fs::write(
            base.join("logs").join("play.log"),
            "PegasusVI startup complete\npresented 2400 frames cleanly\n",
        )
        .unwrap();

        let report = analyze_runtime_logs_for_vendor(&base, None, Some(GpuVendor::Nvidia));
        assert_eq!(report.primary.severity, DiagnosisSeverity::Historical);
        assert_eq!(
            report.primary.severity.label(),
            "HISTORICAL CRASH (RESOLVED SINCE LAST CLEAN RUN)"
        );
        assert!(!report.raw_tail_sanitized.contains("unix time 1700000000"));
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn clear_crash_history_removes_regular_logs_and_refuses_reparse_points() {
        let base =
            std::env::temp_dir().join(format!("pegasus-doctor-clear-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("logs")).unwrap();
        fs::create_dir_all(base.join("data").join("7952987A")).unwrap();
        fs::write(
            base.join("logs").join("crashes.log"),
            "unix time 1750000500\nDXGI_ERROR_DEVICE_HUNG (0x887A0006)\n",
        )
        .unwrap();
        fs::write(
            base.join("data").join("7952987A").join("crashes.log"),
            "unix time 1750000500\nunhandled exception 0xc0000005\n",
        )
        .unwrap();

        let cleared = clear_crash_history(&base).expect("clear regular crash logs");
        assert_eq!(cleared.cleared_files.len(), 2);
        assert!(!base.join("logs").join("crashes.log").exists());
        assert!(
            !base
                .join("data")
                .join("7952987A")
                .join("crashes.log")
                .exists()
        );

        let report = analyze_runtime_logs_for_vendor(&base, None, Some(GpuVendor::Nvidia));
        assert_eq!(report.primary.severity, DiagnosisSeverity::Healthy);

        // Verify directory-junction / reparse-point refusal (`mklink /J` works unprivileged on Windows).
        #[cfg(windows)]
        {
            let outside = std::env::temp_dir().join(format!(
                "pegasus-doctor-outside-target-{}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&outside);
            fs::create_dir_all(&outside).unwrap();
            fs::write(outside.join("crashes.log"), "DO NOT DELETE").unwrap();
            let _ = fs::remove_dir_all(base.join("logs"));
            let junction = base.join("logs");
            let status = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &junction.to_string_lossy(),
                    &outside.to_string_lossy(),
                ])
                .output();
            if status.is_ok_and(|o| o.status.success()) {
                let err =
                    clear_crash_history(&base).expect_err("junction in logs\\ must be refused");
                assert!(
                    err.to_string().contains("reparse") || err.to_string().contains("symlink"),
                    "unexpected error: {err}"
                );
                assert!(
                    outside.join("crashes.log").exists(),
                    "target outside install root must remain untouched"
                );
                let _ = fs::remove_dir(&junction);
            }
            let _ = fs::remove_dir_all(&outside);
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn issue4_amd_rdna2_series_s_missing_fsr_never_suggests_nvidia_heap_and_flags_fsr_pack() {
        let log = "\
unix time 1797960612, process 14288
pegasus: host GPU failure: host command list failed to reset (0x887A0005); device removed: (0x887A0006)
  title said: FFX FSR4 ACO: DeserializeComputePipelineStateX FAILED hr=0x80004001 for 'FFX_FSR4_PASS_21' -- falling back to NewBE
  title said: FFX FSR4 ACO: DeserializeComputePipelineStateX FAILED hr=0x80004001 for 'FFX_FSR4_RCAS_PASS' -- falling back to NewBE
";
        let diags = diagnose_log_text_for_vendor("logs\\crashes.log", log, Some(GpuVendor::Amd));
        assert!(
            diags
                .iter()
                .all(|d| d.action != Some(DoctorAction::ApplyNvShaderHeap)),
            "AMD GPU must never be shown NVIDIA 2048 MiB shader heap action: {diags:?}"
        );
        assert!(
            diags
                .iter()
                .any(|d| d.code_tag == "MISSING HOST AMD FSR PACK"
                    && d.action == Some(DoctorAction::OpenHealthTab)),
            "missing host FSR pack under Series S fallback must be flagged: {diags:?}"
        );
    }

    #[test]
    fn issue5_intel_arc_b580_and_generic_vendor_never_show_nvidia_512_mib_advice() {
        let arc_log = "\
unix time 1798000100, process 8192
host device: high-performance adapter chosen adapter=\"Intel(R) Arc(TM) B580 Graphics\" vendor=\"0x8086\" vram_mb=12288
pegasus: host GPU failure: host GPU device removed while waiting for pipeline build (0x887A0006)
pegasus: host GPU failure: host command list failed to reset (0x887A0005); device removed: 0x887A0006
";
        // 1. Explicit Intel vendor (0x8086) AND log-inferred vendor (None) must both give Intel Arc guidance
        //    and NEVER suggest NVIDIA 512 MiB shader heap or ApplyNvShaderHeap!
        for vendor in [Some(GpuVendor::Intel), None] {
            let diags = diagnose_log_text_for_vendor("logs\\play.log", arc_log, vendor);
            assert!(
                diags.iter().any(|d| d.code_tag.contains("0x887A0006")),
                "expected 0x887A0006 diagnosis for vendor={vendor:?}"
            );
            for d in &diags {
                let text = format!("{} {}", d.plain_english, d.recommendation).to_ascii_lowercase();
                assert_ne!(
                    d.action,
                    Some(DoctorAction::ApplyNvShaderHeap),
                    "Intel Arc must never suggest ApplyNvShaderHeap: {d:?}"
                );
                assert!(
                    !text.contains("512 mib") && !text.contains("nvidia"),
                    "Intel Arc must never receive NVIDIA 512 MiB advice: {text}"
                );
                assert!(
                    text.contains("intel") && text.contains("pegasus_intel_rt_safe"),
                    "Intel Arc must receive Intel-specific RT-safe guidance: {text}"
                );
            }
        }

        // 2. Generic unknown vendor (`None` + vendor-free log) must NEVER fall through to NVIDIA 512 MiB advice!
        let generic_log = "\
pegasus: host GPU failure: host command list failed to reset (0x887A0005); device removed: 0x887A0006
";
        let generic_diags = diagnose_log_text_for_vendor("logs\\play.log", generic_log, None);
        assert!(
            generic_diags
                .iter()
                .any(|d| d.code_tag.contains("0x887A0005"))
        );
        for d in &generic_diags {
            let text = format!("{} {}", d.plain_english, d.recommendation).to_ascii_lowercase();
            assert_ne!(d.action, Some(DoctorAction::ApplyNvShaderHeap));
            assert!(
                !text.contains("512 mib") && !text.contains("nvidia"),
                "unknown vendor must never fall through to NVIDIA 512 MiB text: {text}"
            );
        }
    }
}
