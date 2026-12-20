//! Tab 5: Plain-English Crash Doctor & Privacy-Scrubbed Clipboard Diagnostic Report.

use std::fs;
use std::path::{Path, PathBuf};

use crate::hardware::HardwareProfile;
use crate::health::HealthReport;
use crate::settings_io::QuickSettings;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosisSeverity {
    Healthy,
    Warning,
    Critical,
}

impl DiagnosisSeverity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Healthy => "HEALTHY",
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

/// Diagnoses raw crash / runtime log text into structured plain-English findings (10+ real failure modes).
pub fn diagnose_log_text(source_name: &str, text: &str) -> Vec<CrashDiagnosis> {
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

    let snippet_matching = |needle: &str| -> String {
        latest_slice
            .lines()
            .rev()
            .find(|l| l.to_ascii_lowercase().contains(needle))
            .or_else(|| {
                text.lines()
                    .rev()
                    .find(|l| l.to_ascii_lowercase().contains(needle))
            })
            .map(|s| s.trim().chars().take(130).collect())
            .unwrap_or_default()
    };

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
        let ev = latest_slice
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
            plain_english: "Windows reset your GPU driver mid-session. On NVIDIA GPUs, this is most commonly triggered by the default 512 MiB driver shader heap filling up or an unstable GPU overclock."
                .to_owned(),
            recommendation: "Click 'Set 2048 MiB Heap' once (Admin UAC), remove aggressive GPU undervolt/OC, or lower Ray Tracing settings."
                .to_owned(),
            evidence: ev,
            source_file: source_name.to_owned(),
            action: Some(DoctorAction::ApplyNvShaderHeap),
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
            recommendation: "Revert GPU overclocks to stock, clear shader cache, or lower shadow/RT settings."
                .to_owned(),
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

    // 9. NVIDIA 512 MiB shader heap advisor warning
    if lower.contains("nvidia shader heap is at default 512 mib") {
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

    // 10. Generic unhandled exception fallback in `crashes.log`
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

/// Scans runtime logs (`data\7952987A\crashes.log`, `logs\play.log`, `pegasus.log`, and `*.dmp`)
/// and produces a structured plain-English `DoctorReport`.
pub fn analyze_runtime_logs(runtime_root: &Path, game_dir: Option<&Path>) -> DoctorReport {
    let candidates: [(&str, PathBuf); 3] = [
        (
            "data\\7952987A\\crashes.log",
            runtime_root
                .join("data")
                .join("7952987A")
                .join("crashes.log"),
        ),
        ("logs\\play.log", runtime_root.join("logs").join("play.log")),
        ("pegasus.log", runtime_root.join("pegasus.log")),
    ];

    let mut inspected_logs = Vec::new();
    let mut diagnoses = Vec::new();
    let mut tail_snippets = Vec::new();

    for (label, path) in &candidates {
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        inspected_logs.push((*label).to_owned());
        diagnoses.extend(diagnose_log_text(label, &content));

        let last_lines: Vec<&str> = content.lines().rev().take(12).collect();
        if !last_lines.is_empty() {
            let mut block = format!("--- {label} (latest lines) ---\n");
            for line in last_lines.into_iter().rev() {
                block.push_str(line);
                block.push('\n');
            }
            tail_snippets.push(block);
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

    // Sort Critical findings ahead of Warning findings, deduplicating by code_tag.
    diagnoses.sort_by_key(|d| match d.severity {
        DiagnosisSeverity::Critical => 0,
        DiagnosisSeverity::Warning => 1,
        DiagnosisSeverity::Healthy => 2,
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
    let raw = format!(
        "=== PegasusVI v{} Safe Diagnostic Report ===\n\
         GPU        : {} ({:.1} GiB VRAM, budget={:.1} GiB, used={:.1} GiB, tier={}, ReBAR={:?})\n\
         CPU        : {} [{}] ({} threads, CLZERO={}, AVX-512={})\n\
         Memory     : {:.0} GiB RAM, {:.1} GiB disk free\n\
         Settings   : profile={}, resident={}, upscaler={}, mode={}, generator={}, fg={}, hud={}\n\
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
}
